from __future__ import annotations

import hashlib
import os
import re
import threading
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone

from loguru import logger

from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import (
    ConversationWriteTarget,
    NativeAdmission,
)
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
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
    admission: NativeAdmission | None = None,
    target: ConversationWriteTarget | None = None,
) -> AutoTagResult:
    """Re-read the conversation and its messages on each optimistic retry."""
    if str(owner_user_id) != db.client_id:
        raise ConflictError("native_owner_mismatch", entity="conversations")
    if admission is None:
        admission = db.capture_chat_write_admission()
    if target is None:
        target = db.conversation_store.capture_write_target(conversation_id)
    if target.conversation_id != conversation_id:
        raise ConflictError("native_source_incarnation_stale", entity="conversations")
    for _ in range(3):
        result = _auto_tag_snapshot(db, conversation_id, owner_user_id, force, min_new_messages, admission, target)
        if result.reason != "update_failed":
            break
    if result.updated and trigger_clustering:
        schedule_conversation_clustering(db, admission=admission, target=target)
    return result


def _auto_tag_snapshot(
    db: CharactersRAGDB,
    conversation_id: str,
    owner_user_id: int | str,
    force: bool,
    min_new_messages: int,
    admission: NativeAdmission,
    target: ConversationWriteTarget,
) -> AutoTagResult:
    conversation = db.get_conversation_by_id(conversation_id)
    if not target.source_incarnation_id or not conversation or conversation.get("client_id") != db.client_id:
        return AutoTagResult(conversation_id, False, "missing_conversation", None, [])

    if conversation["source_incarnation_id"] != target.source_incarnation_id:
        raise ConflictError("native_source_incarnation_stale", entity="conversations")

    # The watermark belongs to this ordered window. Reading IDs and text together
    # keeps the cutoff and the derived label on the same message snapshot.
    messages = db.get_recent_tagging_messages(conversation_id, max(min_new_messages, AUTO_TAG_MESSAGE_WINDOW))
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

    if manual_override and not force:
        with db.transaction(preserve_existing=True) as conn:
            db.require_chat_write_admission(admission, conn=conn)
            db.conversation_store.require_write_target(target, conn=conn)
            try:
                db.update_conversation(conversation_id, {
                    "topic_last_tagged_at": now,
                    "topic_last_tagged_message_id": last_message_id,
                }, conversation["version"])
            except ConflictError:
                return AutoTagResult(conversation_id, False, "update_failed", None, [])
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
            admission=admission, target=target,
        ):
            update_ok = True
    except ConflictError as exc:
        if exc.args and str(exc.args[0]).startswith("native_"):
            raise
        update_ok = False

    return AutoTagResult(conversation_id, update_ok, "updated" if update_ok else "update_failed", topic_label, keywords)


def cluster_conversations_for_user(
    db: CharactersRAGDB,
    *,
    client_id: str | None = None,
    allow_opt_out: bool = True,
    admission: NativeAdmission | None = None,
    triggers: frozenset[ConversationWriteTarget] | None = None,
) -> ClusterResult:
    if client_id is not None and client_id != db.client_id:
        raise ConflictError("native_owner_mismatch", entity="conversations")
    if admission is None:
        admission = db.capture_chat_write_admission()
    with db.savepoint_transaction() as conn:
        db.require_chat_write_admission(admission, conn=conn)
        conversations = db.conversation_store.lock_cluster_candidates(conn=conn)
        if triggers is not None and not any(
            ConversationWriteTarget(row["id"], row["source_incarnation_id"]) in triggers for row in conversations
        ):
            raise ConflictError("native_source_incarnation_stale", entity="conversations")
        clusters: dict[str, dict[str, object]] = {}
        changed_by_cluster: dict[str, list[str]] = {}
        updated = 0
        skipped_opt_out = 0

        for conversation in conversations:
            conv_id = conversation.get("id")
            if not conv_id:
                continue
            current_cluster_id = conversation.get("cluster_id")
            if allow_opt_out and current_cluster_id == CLUSTER_ID_OPT_OUT:
                skipped_opt_out += 1
                continue

            label = conversation.get("topic_label")
            if isinstance(label, str) and label.strip():
                normalized_label = label.strip()
                cluster_id = _cluster_id_for_label(normalized_label)
                cluster_title = normalized_label
            else:
                cluster_id = CLUSTER_ID_UNCLUSTERED
                cluster_title = "Unclustered"

            bucket = clusters.setdefault(cluster_id, {"title": cluster_title, "members": []})
            bucket["members"].append(conv_id)

            if current_cluster_id != cluster_id:
                changed_by_cluster.setdefault(cluster_id, []).append(conv_id)

        for cluster_id, conv_ids in changed_by_cluster.items():
            updated += db.conversation_store.assign_cluster_to_conversations(
                conv_ids,
                cluster_id,
                allow_opt_out=allow_opt_out,
                opt_out_value=CLUSTER_ID_OPT_OUT,
                conn=conn,
            )

        for cluster_id, data in clusters.items():
            title = data.get("title") if isinstance(data.get("title"), str) else None
            members = data.get("members") if isinstance(data.get("members"), list) else []
            if not db.upsert_conversation_cluster(cluster_id, title=title, centroid=None, size=len(members)):
                raise CharactersRAGDBError("conversation_cluster_write_failed")

    return ClusterResult(updated, skipped_opt_out, len(clusters))


@dataclass
class _EnrichmentJob:
    db: CharactersRAGDB
    admission: NativeAdmission
    target: ConversationWriteTarget | None
    conversation_id: str | None = None
    owner_user_id: int | str | None = None
    force: bool = False
    min_new_messages: int = AUTO_TAG_MIN_NEW_MESSAGES
    client_id: str | None = None
    triggers: frozenset[ConversationWriteTarget] | None = None

    def run(self) -> None:
        if self.conversation_id is None:
            cluster_conversations_for_user(self.db, client_id=self.client_id, admission=self.admission, triggers=self.triggers)
        else:
            assert self.owner_user_id is not None  # nosec B101 - set by schedule_auto_tagging
            auto_tag_conversation(
                self.db, self.conversation_id, owner_user_id=self.owner_user_id,
                force=self.force, min_new_messages=self.min_new_messages, admission=self.admission, target=self.target,
            )

    @property
    def scope(self) -> tuple[str, str | int]:
        return self.db.client_id, id(self.db) if self.db.is_memory_db else self.db.db_path_str

    @property
    def key(self) -> tuple[NativeAdmission, ConversationWriteTarget | None, str | None, str | None]:
        owner = str(self.owner_user_id) if self.conversation_id is not None else self.client_id
        return self.admission, self.target, self.conversation_id, owner


_MAX_ENRICHMENT_WORKERS = 4
_dispatch_lock = threading.Lock()
_pending: dict[tuple[str, str | int], dict[tuple[NativeAdmission, ConversationWriteTarget | None, str | None, str | None], _EnrichmentJob]] = {}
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
            if job.conversation_id is None:
                if previous.triggers is None:
                    job.triggers = None
                elif job.triggers is not None:
                    job.triggers |= previous.triggers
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
    admission: NativeAdmission | None = None,
    target: ConversationWriteTarget | None = None,
) -> None:
    if admission is None:
        with chacha_operation():
            admission = db.capture_chat_write_admission()
    if target is None:
        with chacha_operation():
            target = db.conversation_store.capture_write_target(conversation_id)
    _schedule(_EnrichmentJob(db, admission, target, conversation_id, owner_user_id, force, min_new_messages))


def schedule_conversation_clustering(
    db: CharactersRAGDB,
    *,
    client_id: str | None = None,
    admission: NativeAdmission | None = None,
    target: ConversationWriteTarget | None = None,
) -> None:
    if admission is None:
        with chacha_operation():
            admission = db.capture_chat_write_admission()
    triggers = frozenset({target}) if target is not None else None
    _schedule(_EnrichmentJob(db, admission, None, client_id=client_id, triggers=triggers))
