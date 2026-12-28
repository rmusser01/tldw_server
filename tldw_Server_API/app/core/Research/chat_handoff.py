"""Best-effort chat completion handoff for deep research runs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from loguru import logger

from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
)
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import (
    ResearchChatHandoffRow,
    ResearchSessionRow,
    ResearchSessionsDB,
)
from tldw_Server_API.app.core.Research.artifact_store import ResearchArtifactStore


def _open_chat_db_for_user(owner_user_id: str) -> CharactersRAGDB:
    return CharactersRAGDB(str(DatabasePaths.get_chacha_db_path(int(owner_user_id))), client_id=str(owner_user_id))


def _open_notifications_db_for_user(owner_user_id: str) -> CollectionsDatabase:
    return CollectionsDatabase.for_user(user_id=int(owner_user_id))


def _build_completion_message(*, query: str, session_id: str, bundle: dict[str, Any]) -> str:
    source_count = len(bundle.get("source_inventory", [])) if isinstance(bundle.get("source_inventory"), list) else 0
    claim_count = len(bundle.get("claims", [])) if isinstance(bundle.get("claims"), list) else 0
    counter_bits: list[str] = []
    if source_count > 0:
        counter_bits.append(f"{source_count} source{'s' if source_count != 1 else ''}")
    if claim_count > 0:
        counter_bits.append(f"{claim_count} claim{'s' if claim_count != 1 else ''}")
    summary = ""
    if counter_bits:
        summary = " " + ", ".join(counter_bits) + "."
    return f'Deep research finished for "{query}".{summary} Open the full report: /research?run={session_id}'


def _store_completion(
    chat_db: CharactersRAGDB,
    conn: Any,
    session: ResearchSessionRow,
    chat_id: str,
    content: str,
) -> str:
    """Commit message and metadata together or recognize the previous commit."""
    message_id = str(uuid5(NAMESPACE_URL, f"research-chat-completion-v1:{session.owner_user_id}:{session.id}"))
    message = {
        "id": message_id,
        "conversation_id": chat_id,
        "sender": "assistant",
        "content": content,
        "client_id": session.owner_user_id,
    }
    completion = {"run_id": session.id, "query": session.query, "kind": "completion_handoff"}
    messages = chat_db.message_store
    existing = messages.get_message_by_id(message_id, include_deleted=True)
    if existing is not None:
        metadata = messages.get_message_metadata(message_id, conn=conn)
        if (
            any(existing.get(key) != value for key, value in message.items())
            or existing["deleted"]
            or not metadata
            or (metadata.get("extra") or {}).get("deep_research_completion") != completion
        ):
            raise CharactersRAGDBError("Research completion message identity mismatch")
        return message_id

    if messages.add_message(message, conn=conn) != message_id or not messages.set_message_metadata_extra(
        message_id, {"deep_research_completion": completion}, merge=True, conn=conn
    ):
        raise CharactersRAGDBError("Failed to store research chat completion")
    return message_id


def _attempt_chat_delivery(
    db: ResearchSessionsDB,
    session: ResearchSessionRow,
    handoff: ResearchChatHandoffRow,
    content: str,
    chat_db_factory: Callable[[str], CharactersRAGDB],
) -> tuple[str, str | None]:
    """Serialize chat writers and pin the channel before either effect is visible."""
    with chacha_operation(independent=True):
        chat_db = chat_db_factory(session.owner_user_id)
        try:
            with chat_db.transaction() as conn:
                chat = chat_db.workspace_chat_startups.lock_conversation(handoff.chat_id, conn=conn)
                available = bool(chat and not chat["deleted"] and chat["client_id"] == session.owner_user_id)
                status = db.reserve_chat_handoff(handoff, chat_available=available)
                if status != "pending_chat":
                    return status, None
                if not available:
                    # A previous chat commit may have succeeded before the chat disappeared.
                    raise CharactersRAGDBError("Reserved research chat is no longer available")
                return status, _store_completion(chat_db, conn, session, handoff.chat_id, content)
        finally:
            try:
                chat_db.close_connection()
            except Exception:
                logger.debug("research chat handoff: failed to close chat db for session {}", session.id)


def deliver_research_chat_handoff(
    *,
    db: ResearchSessionsDB,
    artifact_store: ResearchArtifactStore,
    session_id: str,
    chat_db_factory: Callable[[str], CharactersRAGDB] | None = None,
    notifications_db_factory: Callable[[str], CollectionsDatabase] | None = None,
) -> dict[str, Any] | None:
    """Deliver once, leaving interrupted writes reserved for same-channel retry."""
    session = db.get_session(session_id)
    if session is None:
        raise KeyError(session_id)
    handoff = db.get_chat_handoff(session_id)
    if handoff is None:
        return None
    if handoff.owner_user_id != session.owner_user_id:
        raise ValueError("Research chat handoff owner mismatch")
    if handoff.handoff_status not in {"pending", "pending_chat", "pending_notification"}:
        return None

    bundle = artifact_store.read_json(session_id=session_id, artifact_name="bundle.json") or {}
    message_content = _build_completion_message(
        query=session.query,
        session_id=session_id,
        bundle=bundle if isinstance(bundle, dict) else {},
    )

    if handoff.handoff_status != "pending_notification":
        status, message_id = _attempt_chat_delivery(
            db, session, handoff, message_content, chat_db_factory or _open_chat_db_for_user
        )
        if message_id is not None:
            db.mark_chat_handoff_chat_inserted(session_id, delivered_chat_message_id=message_id)
            return {"delivery": "chat_inserted", "message_id": message_id}
        if status != "pending_notification":
            return None

    notifications_db = None
    try:
        notifications_db = (notifications_db_factory or _open_notifications_db_for_user)(session.owner_user_id)
        notification = notifications_db.create_user_notification(
            kind="deep_research_completed",
            title="Deep research completed",
            message=message_content,
            severity="info",
            source_domain="research",
            source_job_type="research_phase",
            link_type="deep_research_run",
            link_id=session_id,
            link_url=f"/research?run={session_id}",
            dedupe_key=f"deep_research_completed:{session_id}",
        )
        db.mark_chat_handoff_notification_only(
            session_id,
            delivered_notification_id=notification.id,
        )
        return {
            "delivery": "notification_only",
            "notification_id": notification.id,
        }
    finally:
        if notifications_db is not None:
            try:
                notifications_db.close()
            except Exception:
                logger.debug("research chat handoff: failed to close notifications db for session {}", session_id)


__all__ = ["deliver_research_chat_handoff"]
