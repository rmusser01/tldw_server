"""Best-effort chat completion handoff for deep research runs."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
)
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_errors import NotFoundError
from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import (
    ResearchChatHandoffRow,
    ResearchPhaseChangedError,
    ResearchSessionRow,
    ResearchSessionsDB,
)
from tldw_Server_API.app.core.Research.artifact_store import ResearchArtifactStore

from .handoff_authority import (
    OriginalResearchChat,
    ResearchHandoffRejected,
    open_original_research_chat,
    read_original_research_chat,
)


class ChatUnavailableError(RuntimeError):
    """Raised when the originating chat can no longer accept completion delivery."""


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
    return (
        f'Deep research finished for "{query}".{summary} '
        f"Open the full report: /research?run={session_id}"
    )


def _store_chat_completion(
    chat_db: CharactersRAGDB,
    *,
    session: ResearchSessionRow,
    handoff: ResearchChatHandoffRow,
    message_content: str,
    conn: Any,
    require_lease: Callable[[], None],
) -> str:
    """Write one completion within the guarded Chat transaction."""
    message_id = str(uuid5(NAMESPACE_URL, f"research-chat-completion-v1:{session.owner_user_id}:{session.id}"))
    message = {
        "id": message_id,
        "conversation_id": handoff.chat_id,
        "sender": "assistant",
        "content": message_content,
        "client_id": session.owner_user_id,
    }
    completion = {
        "deep_research_completion": {
            "run_id": session.id,
            "query": session.query,
            "kind": "completion_handoff",
        }
    }
    try:
        chat_db.message_store._lock_history_owner(conn, handoff.chat_id, session.owner_user_id)
    except NotFoundError as exc:
        origin = chat_db.get_conversation_by_id(handoff.chat_id, include_deleted=True)
        if origin is not None and origin["client_id"] != session.owner_user_id:
            raise ResearchHandoffRejected("research_chat_original_unavailable") from exc
        if chat_db.get_message_conversation_id(message_id, include_deleted=True, conn=conn) is not None:
            raise ResearchHandoffRejected("research_chat_completion_replay_mismatch") from exc
        raise ChatUnavailableError("originating chat is unavailable to the research run owner") from exc

    existing = chat_db.get_message_by_id(message_id, include_deleted=True, strict_images=True)
    if existing is not None:
        metadata = chat_db.get_message_metadata(message_id, conn=conn, strict=True)
        if (
            any(existing.get(key) != value for key, value in message.items())
            or existing["deleted"]
            or existing["images"]
            or any(
                existing[key] is not None for key in ("parent_message_id", "ranking", "image_data", "image_mime_type")
            )
            or metadata is None
            or metadata["tool_calls"] is not None
            or metadata["extra"] != completion
        ):
            raise ResearchHandoffRejected("research_chat_completion_replay_mismatch")
    else:
        require_lease()
        if chat_db.add_message(message, conn=conn) != message_id or not chat_db.set_message_metadata_extra(
            message_id, completion, merge=True, conn=conn
        ):
            raise CharactersRAGDBError("research_chat_completion_write_failed")
    return message_id


def _deliver_verified_research_chat(
    *,
    db: ResearchSessionsDB,
    artifact_store: ResearchArtifactStore,
    session: ResearchSessionRow,
    handoff: ResearchChatHandoffRow,
    job_id: str,
    require_lease: Callable[[], None],
    chat_db: CharactersRAGDB,
    original: OriginalResearchChat,
    notifications_db_factory: Callable[[str], CollectionsDatabase] = _open_notifications_db_for_user,
) -> dict[str, Any]:
    bundle = artifact_store.read_json(session_id=session.id, artifact_name="bundle.json")
    if bundle is None:
        raise ResearchHandoffRejected("research_chat_completion_artifact_missing")
    message_content = _build_completion_message(query=session.query, session_id=session.id, bundle=bundle)
    message_id = None
    notification_id = None

    @contextmanager
    def guarded_chat(expected: ResearchChatHandoffRow) -> Iterator[Any]:
        with chacha_operation(independent=True), chat_db.transaction() as conn:
            require_lease()
            try:
                chat_db.require_chat_write_admission(original.admission, conn=conn)
            except ConflictError:
                raise ResearchHandoffRejected("research_chat_original_unavailable") from None
            if db.get_terminal_chat_handoff(session, job_id=job_id) != expected:
                raise ResearchPhaseChangedError("research_chat_terminal_handoff_changed")
            yield conn
            require_lease()

    with guarded_chat(handoff) as conn:
        if handoff.handoff_status == "pending":
            try:
                message_id = _store_chat_completion(
                    chat_db,
                    session=session,
                    handoff=handoff,
                    message_content=message_content,
                    conn=conn,
                    require_lease=require_lease,
                )
            except ChatUnavailableError:
                handoff = db.transition_terminal_chat_handoff(session, handoff, status="pending_notification")

    if handoff.handoff_status == "pending_notification":
        # Initialize Collections only after reserving the channel and releasing the
        # first checkout. Revalidate the original before using the shared PG connection.
        link_url = f"/research?run={session.id}"
        dedupe_key = f"deep_research_completed:{session.id}"
        with notifications_db_factory(session.owner_user_id) as notifications:
            with guarded_chat(handoff) as conn:
                notice = notifications.create_user_notification(
                    kind="deep_research_completed",
                    title="Deep research completed",
                    message=message_content,
                    severity="info",
                    source_domain="research",
                    source_job_type="research_phase",
                    link_type="deep_research_run",
                    link_id=session.id,
                    link_url=link_url,
                    dedupe_key=dedupe_key,
                    chat_connection=conn,
                )
                if (
                    notice.user_id != session.owner_user_id
                    or notice.dedupe_key != dedupe_key
                    or notice.kind != "deep_research_completed"
                    or notice.source_domain != "research"
                    or notice.source_job_type != "research_phase"
                    or notice.link_type != "deep_research_run"
                    or notice.link_id != session.id
                    or notice.link_url != link_url
                    or notice.message != message_content
                ):
                    raise ResearchHandoffRejected("research_notification_replay_mismatch")
                notification_id = notice.id

    status = "chat_inserted" if message_id is not None else "notification_only"
    try:
        db.transition_terminal_chat_handoff(
            session,
            handoff,
            status=status,
            message_id=message_id,
            notification_id=notification_id,
        )
    except sqlite3.Error:
        # An ambiguous acknowledgement may already have committed both its effect and the dispatch clear.
        require_lease()
        stored = db.get_chat_handoff(session.id)
        current = db.get_session(session.id)
        if (
            stored is None
            or current is None
            or current.phase_dispatch_json
            or (current.owner_user_id, current.phase, current.status)
            != (session.owner_user_id, "completed", "completed")
            or stored.chat_admission_json != handoff.chat_admission_json
            or stored.chat_subject_json != handoff.chat_subject_json
            or (stored.handoff_status, stored.delivered_chat_message_id, stored.delivered_notification_id)
            != (status, message_id, notification_id)
        ):
            raise
    if message_id is not None:
        return {"delivery": "chat_inserted", "message_id": message_id}
    return {"delivery": "notification_only", "notification_id": notification_id}


async def deliver_research_chat_handoff(
    *,
    db: ResearchSessionsDB,
    artifact_store: ResearchArtifactStore,
    session: ResearchSessionRow,
    handoff: ResearchChatHandoffRow,
    job_id: str,
    require_lease: Callable[[], None],
) -> None:
    """Resolve original authority on the worker loop and publish with its owned connection."""
    original = read_original_research_chat(handoff)
    chat_db = await open_original_research_chat(original)
    await asyncio.to_thread(
        _deliver_verified_research_chat,
        db=db,
        artifact_store=artifact_store,
        session=session,
        handoff=handoff,
        job_id=job_id,
        require_lease=require_lease,
        chat_db=chat_db,
        original=original,
    )
