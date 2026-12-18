"""Persistence operations for study assistant conversation turns."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.DB_Management.backends.base import (
    DatabaseError as BackendDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError, ConflictError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


class StudyAssistantStore:
    """Focused persistence seam for study assistant turns."""

    def __init__(self, db: CharactersRAGDB) -> None:
        self._db = db

    def append_study_assistant_turn(
        self,
        *,
        thread_id: int,
        action: str,
        input_modality: str,
        user_content: str,
        context_snapshot: dict[str, Any],
        provider: str | None,
        model: str | None,
        expected_thread_version: int | None,
        reply: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Publish a generated pair and its thread version together after inference."""
        structured_payload = reply.get("structured_payload") or {}
        try:
            with self._db.transaction(preserve_existing=True) as conn:
                # A caller can catch a failed turn and continue its own transaction.
                conn.execute("SAVEPOINT study_assistant_turn")
                try:
                    user_message = self._db.append_study_assistant_message(
                        thread_id=thread_id,
                        role="user",
                        action_type=action,
                        input_modality=input_modality,
                        content=user_content,
                        structured_payload={"action": action},
                        context_snapshot=context_snapshot,
                        provider=provider,
                        model=model,
                        expected_thread_version=expected_thread_version,
                    )
                    assistant_message = self._db.append_study_assistant_message(
                        thread_id=thread_id,
                        role="assistant",
                        action_type=action,
                        input_modality="text",
                        content=str(reply.get("assistant_text") or "").strip(),
                        structured_payload=structured_payload,
                        context_snapshot=context_snapshot,
                        provider=str(reply.get("provider") or provider or "default"),
                        model=reply.get("model") or model,
                    )
                    thread = self._db.get_study_assistant_thread(thread_id)
                    if thread is None:
                        raise ConflictError(
                            "Study assistant thread not found", entity="study_assistant_threads", identifier=thread_id
                        )
                except BaseException:
                    conn.execute("ROLLBACK TO SAVEPOINT study_assistant_turn")
                    raise
                finally:
                    conn.execute("RELEASE SAVEPOINT study_assistant_turn")
        except (sqlite3.Error, BackendDatabaseError) as exc:
            raise CharactersRAGDBError("Failed to save study assistant turn") from exc
        return {
            "thread": thread,
            "user_message": user_message,
            "assistant_message": assistant_message,
            "structured_payload": structured_payload,
            "context_snapshot": context_snapshot,
        }
