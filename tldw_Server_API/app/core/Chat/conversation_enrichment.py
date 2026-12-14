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
    replace_keywords,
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


def _load_recent_message_texts(
    db: CharactersRAGDB,
    conversation_id: str,
    message_window: int,
) -> list[str]:
    total_messages = db.count_messages_for_conversation(conversation_id)
    offset = max(total_messages - message_window, 0)
    messages = db.get_messages_for_conversation(
        conversation_id,
        limit=message_window,
        offset=offset,
        order_by_timestamp="ASC",
    )
    texts: list[str] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            texts.append(content.strip())
    return texts


def _update_conversation_with_retry(
    db: CharactersRAGDB,
    conversation_id: str,
    update_data: dict[str, str | None],
    max_attempts: int = 3,
) -> bool:
    for attempt in range(1, max_attempts + 1):
        conversation = db.get_conversation_by_id(conversation_id)
        if not conversation:
            return False
        expected_version = conversation.get("version")
        if not isinstance(expected_version, int):
            return False
        try:
            return bool(db.update_conversation(conversation_id, update_data, expected_version))
        except ConflictError:
            if attempt >= max_attempts:
                return False
        except (InputError, Exception):
            return False
    return False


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
    """Read a stable input, compute outside the transaction, then publish through the appropriate authority."""
    with db._tagging_read_snapshot() as checkout:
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
        new_messages = db.count_messages_since(conversation_id, conversation.get("topic_last_tagged_message_id"))
        if not force and new_messages < min_new_messages:
            return AutoTagResult(conversation_id, False, "insufficient_new_messages", None, [])
        latest_message = db.get_latest_message_for_conversation(conversation_id)
        if not latest_message:
            return AutoTagResult(conversation_id, False, "no_messages", None, [])
        manual = not force and (conversation.get("topic_label_source") or "").strip().lower() == "manual"
        texts = [] if manual else _load_recent_message_texts(db, conversation_id, AUTO_TAG_MESSAGE_WINDOW)

    update = {
        "topic_last_tagged_at": datetime.now(timezone.utc).isoformat(),
        "topic_last_tagged_message_id": str(latest_message["id"]) if latest_message.get("id") else None,
    }
    if manual:
        if workspace:
            return _publish_local_tags(db, conversation, update, None, checkout)
        _update_conversation_with_retry(db, conversation_id, update)
        return AutoTagResult(conversation_id, False, "manual_override", None, [])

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
        if result.updated and trigger_clustering:
            try:
                schedule_conversation_clustering(db)
            except Exception as exc:
                logger.warning("Postcommit clustering failed for {}: {}", conversation_id, type(exc).__name__)
        return result

    update_ok = _update_conversation_with_retry(db, conversation_id, update)

    if update_ok:
        replace_keywords(
            keyword_coordinator,
            subject_type="conversation",
            subject_id=conversation_id,
            keywords=keywords,
            source="conversation-enrichment",
        )

    if trigger_clustering and update_ok:
        schedule_conversation_clustering(db)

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

    for cluster_id, data in clusters.items():
        title = data.get("title") if isinstance(data.get("title"), str) else None
        members = data.get("members") if isinstance(data.get("members"), list) else []
        db.upsert_conversation_cluster(cluster_id, title=title, centroid=None, size=len(members))

    return ClusterResult(updated, skipped_opt_out, len(clusters))


def schedule_auto_tagging(
    db: CharactersRAGDB,
    conversation_id: str,
    *,
    owner_user_id: int | str,
    force: bool = False,
    min_new_messages: int = AUTO_TAG_MIN_NEW_MESSAGES,
) -> None:
    if _should_run_inline():
        auto_tag_conversation(
            db,
            conversation_id,
            owner_user_id=owner_user_id,
            force=force,
            min_new_messages=min_new_messages,
        )
        return

    def _runner() -> None:
        try:
            with chacha_operation(independent=True):
                auto_tag_conversation(
                    db,
                    conversation_id,
                    owner_user_id=owner_user_id,
                    force=force,
                    min_new_messages=min_new_messages,
                )
        except Exception as exc:
            logger.warning("Auto-tagging job failed for {}: {}", conversation_id, exc)

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()


def schedule_conversation_clustering(
    db: CharactersRAGDB,
    *,
    client_id: str | None = None,
) -> None:
    if _should_run_inline():
        cluster_conversations_for_user(db, client_id=client_id)
        return

    def _runner() -> None:
        try:
            with chacha_operation(independent=True):
                cluster_conversations_for_user(db, client_id=client_id)
        except Exception as exc:
            logger.warning("Conversation clustering job failed: {}", exc)

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
