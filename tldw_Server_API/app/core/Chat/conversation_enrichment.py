from __future__ import annotations

import hashlib
import os
import re
import threading
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone

from loguru import logger

from tldw_Server_API.app.core.Chat import sync_outbox_arming
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    ConflictError,
)
from tldw_Server_API.app.core.Notes.organization_capture import (
    conversation_keyword_update,
)
from tldw_Server_API.app.core.testing import is_test_mode

AUTO_TAG_MIN_NEW_MESSAGES = 3
AUTO_TAG_MAX_KEYWORDS = 6
AUTO_TAG_MESSAGE_WINDOW = 200

CLUSTER_ID_OPT_OUT = "opt-out"
CLUSTER_ID_UNCLUSTERED = "unclustered"

_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "your",
    "you",
    "are",
    "was",
    "were",
    "have",
    "has",
    "had",
    "not",
    "but",
    "can",
    "could",
    "should",
    "would",
    "about",
    "into",
    "when",
    "then",
    "than",
    "them",
    "they",
    "their",
    "our",
    "out",
    "who",
    "what",
    "where",
    "why",
    "how",
    "use",
    "using",
    "used",
    "any",
    "all",
    "via",
    "per",
    "just",
    "more",
    "most",
    "some",
    "such",
    "each",
    "will",
    "also",
    "able",
    "like",
}


@dataclass(frozen=True)
class AutoTagResult:
    conversation_id: str
    updated: bool
    reason: str
    topic_label: str | None
    keywords: list[str]


@dataclass(frozen=True)
class ClusterResult:
    updated_conversations: int
    skipped_opt_out: int
    clusters_written: int


_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]{3,}")


def _should_run_inline() -> bool:
    return is_test_mode() or os.getenv("PYTEST_CURRENT_TEST") is not None


def _normalize_topic_label(label: str) -> str:
    return re.sub(r"\s+", " ", label.strip().lower())


def _cluster_id_for_label(label: str) -> str:
    normalized = _normalize_topic_label(label)
    slug = re.sub(r"[^a-z0-9]+", "-", normalized).strip("-")
    slug = slug[:32] or "topic"
    digest = hashlib.sha1(normalized.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]
    return f"topic-{slug}-{digest}"


def _extract_keywords(texts: list[str], max_keywords: int) -> list[str]:
    counts: Counter[str] = Counter()
    for text in texts:
        for token in _TOKEN_PATTERN.findall(text.lower()):
            if token in _STOPWORDS:
                continue
            counts[token] += 1

    if not counts:
        return []
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [token for token, _ in ranked[:max_keywords]]


def auto_tag_conversation(
    db: CharactersRAGDB,
    conversation_id: str,
    *,
    owner_user_id: int | str,
    force: bool = False,
    min_new_messages: int = AUTO_TAG_MIN_NEW_MESSAGES,
    trigger_clustering: bool = True,
) -> AutoTagResult:
    """Re-read the conversation and its messages on each optimistic retry."""
    for _ in range(3):
        result = _auto_tag_snapshot(db, conversation_id, owner_user_id, force, min_new_messages)
        if result.reason != "update_failed":
            break
    if result.updated and trigger_clustering:
        schedule_conversation_clustering(db)
    return result


def _drain_committed_updates(
    db: CharactersRAGDB,
    arming: sync_outbox_arming.SyncOutboxArming | None,
) -> None:
    """Leave inline jobs inside a caller's open transaction to the next sweep."""
    if arming is not None and not db.get_connection().in_transaction:
        sync_outbox_arming.start_owner_drain(db, arming)


def _auto_tag_snapshot(
    db: CharactersRAGDB,
    conversation_id: str,
    owner_user_id: int | str,
    force: bool,
    min_new_messages: int,
) -> AutoTagResult:
    conversation = db.get_conversation_by_id(conversation_id)
    if not conversation:
        return AutoTagResult(conversation_id, False, "missing_conversation", None, [])

    # The watermark belongs to this ordered window. Reading IDs and text together
    # keeps the cutoff and the derived label on the same message snapshot.
    messages = db.message_store.get_recent_tagging_messages(conversation_id, max(min_new_messages, AUTO_TAG_MESSAGE_WINDOW))
    watermark = conversation.get("topic_last_tagged_message_id")
    new_messages = next((i for i, row in enumerate(messages) if row["id"] == watermark), len(messages))
    if not force and new_messages < min_new_messages:
        return AutoTagResult(conversation_id, False, "insufficient_new_messages", None, [])
    if not messages:
        return AutoTagResult(conversation_id, False, "no_messages", None, [])

    topic_source = (conversation.get("topic_label_source") or "").strip().lower()
    manual_override = topic_source == "manual"

    now = datetime.now(timezone.utc).isoformat()
    last_message_id = messages[0]["id"]
    owner_id = str(owner_user_id)
    arming = None
    if conversation.get("scope_type") == "global" and conversation.get("client_id") == owner_id:
        arming = sync_outbox_arming.arm_owner_save_blocking(db, owner_id)

    if manual_override and not force:
        try:
            with db.transaction() as conn:
                updated = db.update_conversation(conversation_id, {
                    "topic_last_tagged_at": now,
                    "topic_last_tagged_message_id": last_message_id,
                }, conversation["version"])
                if updated and arming is not None and db.conversation_store.lock_owned_global_conversation(
                    conversation_id, owner_id, conn=conn
                ):
                    arming.enqueue_update(db, conn, domain="chat.conversation", object_id=conversation_id)
                else:
                    arming = None
        except ConflictError:
            return AutoTagResult(conversation_id, False, "update_failed", None, [])
        _drain_committed_updates(db, arming)
        return AutoTagResult(conversation_id, False, "manual_override", None, [])

    texts = [row["content"] for row in messages[:AUTO_TAG_MESSAGE_WINDOW] if isinstance(row["content"], str)]
    keywords = _extract_keywords(texts, AUTO_TAG_MAX_KEYWORDS)

    title = conversation.get("title")
    topic_label = title.strip() if isinstance(title, str) and title.strip() else None
    if not topic_label and keywords:
        topic_label = keywords[0].replace("-", " ").title()

    try:
        with conversation_keyword_update(
            db, conversation_id, {
                "topic_label": topic_label,
                "topic_label_source": "auto",
                "topic_last_tagged_at": now,
                "topic_last_tagged_message_id": last_message_id,
            }, conversation["version"], keywords, owner_user_id=owner_user_id, source="conversation-enrichment",
            arming=arming,
        ):
            update_ok = True
    except ConflictError:
        update_ok = False
    else:
        _drain_committed_updates(db, arming)

    return AutoTagResult(conversation_id, update_ok, "updated" if update_ok else "update_failed", topic_label, keywords)


def cluster_conversations_for_user(
    db: CharactersRAGDB,
    *,
    client_id: str | None = None,
    allow_opt_out: bool = True,
) -> ClusterResult:
    # Narrow projection: clustering only needs id/topic_label/cluster_id —
    # never full conversation rows (content-bearing columns).
    conversations = db.search_conversations(
        None,
        client_id=client_id,
        projection=["id", "topic_label", "cluster_id"],
    )
    cluster_titles: dict[str, str] = {}
    changed_by_cluster: dict[str, list[str]] = {}
    updated = 0

    for conversation in conversations:
        conv_id = conversation.get("id")
        if not conv_id:
            continue
        current_cluster_id = conversation.get("cluster_id")
        if allow_opt_out and current_cluster_id == CLUSTER_ID_OPT_OUT:
            continue

        label = conversation.get("topic_label")
        if isinstance(label, str) and label.strip():
            normalized_label = label.strip()
            cluster_id = _cluster_id_for_label(normalized_label)
            cluster_title = normalized_label
        else:
            cluster_id = CLUSTER_ID_UNCLUSTERED
            cluster_title = "Unclustered"

        cluster_titles.setdefault(cluster_id, cluster_title)

        # A forced pass must also catch a late opt-out from the target cluster.
        if not allow_opt_out or current_cluster_id != cluster_id:
            changed_by_cluster.setdefault(cluster_id, []).append(conv_id)

    # Batched writes: one chunked transactional UPDATE per cluster inside a
    # single transaction instead of one CAS round-trip per conversation.
    if changed_by_cluster:
        owner_id = db.client_id if client_id is None else client_id
        arming = sync_outbox_arming.arm_owner_save_blocking(db, owner_id)
        updated_ids: list[str] = []
        with db.transaction() as conn:
            for cluster_id, conv_ids in changed_by_cluster.items():
                updated += db.conversation_store.assign_cluster_to_conversations(
                    conv_ids,
                    cluster_id,
                    allow_opt_out=allow_opt_out,
                    opt_out_value=CLUSTER_ID_OPT_OUT,
                    global_owner_id=owner_id,
                    updated_ids_out=updated_ids if arming is not None else None,
                    conn=conn,
                )
            if arming is not None:
                for conversation_id in updated_ids:
                    arming.enqueue_update(db, conn, domain="chat.conversation", object_id=conversation_id)
        if updated_ids:
            _drain_committed_updates(db, arming)

    # The batched UPDATE respects opt-outs committed since discovery. Count actual
    # membership once, including opt-outs from rows that needed no assignment.
    sizes = db.conversation_store.global_cluster_sizes(client_id=client_id)
    # The last member can leave before discovery, so its old topic has no title here.
    empty = [
        key for key, size in sizes.items()
        if size == 0 and (key == CLUSTER_ID_UNCLUSTERED or key.startswith("topic-"))
    ]
    written = db.conversation_store.clear_empty_cluster_sizes(empty)
    for cluster_id, title in cluster_titles.items():
        if sizes.get(cluster_id, 0) > 0 and db.upsert_conversation_cluster(
            cluster_id, title=title, centroid=None, size=sizes[cluster_id]
        ):
            written += 1

    return ClusterResult(updated, sizes.get(CLUSTER_ID_OPT_OUT, 0) if allow_opt_out else 0, written)


@dataclass
class _EnrichmentJob:
    db: CharactersRAGDB
    conversation_id: str | None = None
    owner_user_id: int | str | None = None
    force: bool = False
    min_new_messages: int = AUTO_TAG_MIN_NEW_MESSAGES
    client_id: str | None = None

    def run(self) -> None:
        if self.conversation_id is None:
            cluster_conversations_for_user(self.db, client_id=self.client_id)
        else:
            assert self.owner_user_id is not None  # nosec B101 - set by schedule_auto_tagging
            auto_tag_conversation(
                self.db, self.conversation_id, owner_user_id=self.owner_user_id,
                force=self.force, min_new_messages=self.min_new_messages,
            )

    @property
    def scope(self) -> tuple[str, str | int]:
        # A writer may change independently of the owner while a pass is running.
        return self.db.owner_user_id, id(self.db) if self.db.is_memory_db else self.db.db_path_str

    @property
    def key(self) -> tuple[str | None, str | None]:
        return self.conversation_id, str(self.owner_user_id) if self.conversation_id is not None else self.client_id


_MAX_ENRICHMENT_WORKERS = 4
_dispatch_lock = threading.Lock()
_pending: dict[tuple[str, str | int], dict[tuple[str | None, str | None], _EnrichmentJob]] = {}
_busy: set[tuple[str, str | int]] = set()


def _take_job() -> _EnrichmentJob | None:
    """Select the next available owner while the dispatch lock is held."""
    for scope in _pending:
        if scope not in _busy:
            queue = _pending.pop(scope)
            job = queue.pop(next(iter(queue)))
            if queue:
                _pending[scope] = queue
            _busy.add(scope)
            return job
    return None


def _drain_jobs(job: _EnrichmentJob) -> None:
    """Release each operation's connections before moving to another owner."""
    while True:
        try:
            with chacha_operation(independent=True):
                job.run()
        except Exception as exc:  # noqa: BLE001 - background failures must release the worker
            logger.warning("Conversation enrichment failed for {}: {}", job.conversation_id, exc)
        finally:
            with _dispatch_lock:
                _busy.remove(job.scope)
                following = _take_job()
        if following is None:
            return
        job = following


def _schedule(job: _EnrichmentJob) -> None:
    if _should_run_inline():
        job.run()
        return

    # A running job may have already taken its snapshot. Retain one pending
    # rerun, including the strongest force/threshold requested during the burst.
    with _dispatch_lock:
        queue = _pending.setdefault(job.scope, {})
        previous = queue.get(job.key)
        if previous is not None:
            job.force |= previous.force
            job.min_new_messages = min(job.min_new_messages, previous.min_new_messages)
        queue[job.key] = job
        next_job = _take_job() if len(_busy) < _MAX_ENRICHMENT_WORKERS else None
        if next_job is not None:
            try:
                threading.Thread(target=lambda: _drain_jobs(next_job), daemon=True).start()
            except RuntimeError:
                _busy.remove(next_job.scope)
                remaining = _pending.get(next_job.scope, {})
                _pending[next_job.scope] = {next_job.key: next_job, **remaining}
                raise


def schedule_auto_tagging(
    db: CharactersRAGDB,
    conversation_id: str,
    *,
    owner_user_id: int | str,
    force: bool = False,
    min_new_messages: int = AUTO_TAG_MIN_NEW_MESSAGES,
) -> None:
    _schedule(_EnrichmentJob(db, conversation_id, owner_user_id, force, min_new_messages))


def schedule_conversation_clustering(
    db: CharactersRAGDB,
    *,
    client_id: str | None = None,
) -> None:
    # Match the conversation store's default filter so explicit and implicit
    # requests for the same client share one pending pass.
    _schedule(_EnrichmentJob(db, client_id=db.client_id if client_id is None else client_id))
