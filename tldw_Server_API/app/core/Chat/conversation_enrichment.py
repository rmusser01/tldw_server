from __future__ import annotations

import hashlib
import os
import re
import threading
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.keyword_publication import tagging_read_snapshot
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
    KeywordPublicationBusyError,
    KeywordPublicationCommittedCleanupError,
    NotFoundError,
)
from tldw_Server_API.app.core.Notes.organization_capture import (
    active_coordinator,
    conversation_keyword_update,
)
from tldw_Server_API.app.core.Sync.v2.workspace_tag_capture import capture_workspace_tags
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




def _replace_local_workspace_keywords(
    db: CharactersRAGDB, conn: Any, conversation_id: str, keywords: list[str],
) -> list[str]:
    """Resolve aliases before changing any links and return the actual survivor names."""
    rows = db.keyword_store.resolve_desired_keywords(conn, keywords)
    if rows is None:
        raise CharactersRAGDBError("Keyword resolution failed")
    desired = {row["id"] for row in rows}
    existing = {row["id"] for row in db.get_keywords_for_conversation(conversation_id)}
    for key in sorted(existing - desired):
        if not db.unlink_conversation_from_keyword(conversation_id, key):
            raise CharactersRAGDBError("Keyword unlink failed")
    for key in sorted(desired - existing):
        if not db.link_conversation_to_keyword(conversation_id, key):
            raise CharactersRAGDBError("Keyword link failed")
    return [row["keyword"] for row in rows]


def _available_workspace(db: CharactersRAGDB, parent: dict | None) -> bool:
    """Deletion closes chat admission before the parent and children are trashed."""
    return bool(
        parent and not parent["native_chat_admission_closed"]
        and (db.backend_type == BackendType.SQLITE or parent["client_id"] == db.owner_user_id)
    )


def _publish_local_tags(
    db: CharactersRAGDB, conversation: dict, update: dict, keywords: list[str] | None,
    checkout: object, projected: set[str] | None = None,
) -> AutoTagResult:
    """Revalidate the snapshot under parent-first locks and publish one local unit."""
    cid = conversation["id"]

    def skipped(reason: str) -> AutoTagResult:
        return AutoTagResult(cid, False, reason, None, [])

    if db.get_connection().in_transaction or db._connection_state().conn is not checkout:
        return skipped("borrowed_transaction")
    try:
        with db._keyword_publication() as conn:
            if conversation.get("scope_type") == "workspace":
                parent = db.workspace_store.get_workspace(conversation["workspace_id"], conn=conn, for_update=True)
                if not _available_workspace(db, parent):
                    return skipped("workspace_unavailable")
            state = db.conversation_resume_store.get_roleplay_resume_state(
                cid, conn=conn, lock_for_update=True,
                owner_client_id=db.owner_user_id if db.backend_type == BackendType.POSTGRESQL else None,
            )
            current = db.get_conversation_by_id(cid)
            if not current or any(
                current[k] != conversation[k] for k in ("scope_type", "workspace_id", "client_id", "source_incarnation_id")
            ):
                return skipped("identity_changed")
            if state["history_version"] != conversation["history_version"]:
                return skipped("stale_history")
            if (
                current["version"] != conversation["version"]
                or current.get("topic_label_source") != conversation.get("topic_label_source")
            ):
                return skipped("stale_conversation")
            if projected is not None:
                rows = db.get_keywords_for_conversation(cid)
                if {row["sync_id"] for row in rows} != projected:
                    return skipped("stale_projection")
                keywords = [row["keyword"] for row in rows]
            if not db.update_conversation(cid, update, current["version"]):
                raise CharactersRAGDBError("Topic update failed")
            if keywords is not None and projected is None:
                keywords = _replace_local_workspace_keywords(db, conn, cid, keywords)
    except KeywordPublicationBusyError:
        return skipped("publication_busy")
    except NotFoundError:
        return skipped("identity_changed")
    except KeywordPublicationCommittedCleanupError:
        logger.warning("Tagging committed but the checkout was discarded for {}", cid)
    except (CharactersRAGDBError, InputError) as exc:
        logger.warning("Local tagging failed for {}: {}", cid, type(exc).__name__)
        return skipped("publication_failed")
    if keywords is None:
        return skipped("manual_override")
    return AutoTagResult(cid, True, "updated", update.get("topic_label"), keywords)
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
        try:
            schedule_conversation_clustering(db)
        except Exception as exc:
            logger.warning("Postcommit clustering failed for {}: {}", conversation_id, type(exc).__name__)
    return result


def _auto_tag_snapshot(
    db: CharactersRAGDB,
    conversation_id: str,
    owner_user_id: int | str,
    force: bool,
    min_new_messages: int,
) -> AutoTagResult:
    """Read a stable input, compute outside the transaction, then publish through the appropriate authority."""
    with tagging_read_snapshot(db) as checkout:
        if checkout is None:
            return AutoTagResult(conversation_id, False, "borrowed_transaction", None, [])
        conversation = db.get_conversation_by_id(conversation_id)
        if not conversation:
            return AutoTagResult(conversation_id, False, "missing_conversation", None, [])
        workspace = conversation.get("scope_type") == "workspace"
        # SQLite client_id is writer attribution, not account identity.
        if workspace and (
            db.owner_user_id != str(owner_user_id)
            or (db.backend_type == BackendType.POSTGRESQL and conversation["client_id"] != db.owner_user_id)
        ):
            return AutoTagResult(conversation_id, False, "identity_changed", None, [])
        if workspace and not _available_workspace(
            db, db.workspace_store.get_workspace(conversation["workspace_id"]),
        ):
            return AutoTagResult(conversation_id, False, "workspace_unavailable", None, [])

        limit = max(min_new_messages, AUTO_TAG_MESSAGE_WINDOW)
        messages = db.message_store.get_recent_tagging_messages(conversation_id, limit)
    watermark = conversation.get("topic_last_tagged_message_id")
    new_messages = next((i for i, row in enumerate(messages) if row["id"] == watermark), len(messages))
    if not force and new_messages < min_new_messages:
        return AutoTagResult(conversation_id, False, "insufficient_new_messages", None, [])
    if not messages:
        return AutoTagResult(conversation_id, False, "no_messages", None, [])
    update: dict[str, str | None] = {
        "topic_last_tagged_at": datetime.now(timezone.utc).isoformat(),
        "topic_last_tagged_message_id": messages[0]["id"],
    }
    if not force and (conversation.get("topic_label_source") or "").strip().lower() == "manual":
        if workspace:
            return _publish_local_tags(db, conversation, update, None, checkout)
        try:
            db.update_conversation(conversation_id, update, conversation["version"])
        except ConflictError:
            return AutoTagResult(conversation_id, False, "update_failed", None, [])
        return AutoTagResult(conversation_id, False, "manual_override", None, [])

    texts = [row["content"] for row in messages[:AUTO_TAG_MESSAGE_WINDOW] if isinstance(row["content"], str)]
    keywords = _extract_keywords(texts, AUTO_TAG_MAX_KEYWORDS)
    title = conversation.get("title")
    topic_label = title.strip() if isinstance(title, str) and title.strip() else None
    if not topic_label and keywords:
        topic_label = keywords[0].replace("-", " ").title()
    update.update(topic_label=topic_label, topic_label_source="auto")
    keyword_coordinator = None if workspace else active_coordinator(db, user_id=owner_user_id)
    if keyword_coordinator is None:
        if db.get_connection().in_transaction or db._connection_state().conn is not checkout:
            return AutoTagResult(conversation_id, False, "borrowed_transaction", None, [])
        projected = capture_workspace_tags(db, str(owner_user_id), conversation, keywords) if workspace else None
        result = _publish_local_tags(db, conversation, update, keywords, checkout, projected)
        if not workspace and result.reason == "stale_conversation":
            return AutoTagResult(conversation_id, False, "update_failed", None, [])
        return result

    try:
        with conversation_keyword_update(
            db, conversation_id, update, conversation["version"], keywords,
            owner_user_id=owner_user_id, source="conversation-enrichment",
        ):
            update_ok = True
    except ConflictError:
        update_ok = False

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
        with db.transaction() as conn:
            for cluster_id, conv_ids in changed_by_cluster.items():
                updated += db.conversation_store.assign_cluster_to_conversations(
                    conv_ids,
                    cluster_id,
                    allow_opt_out=allow_opt_out,
                    opt_out_value=CLUSTER_ID_OPT_OUT,
                    conn=conn,
                )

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
