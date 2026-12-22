"""Voice session turns and user voice command deletion for ChaChaNotes."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError
from tldw_Server_API.app.core.Utils.iso_datetime import utc_iso_sort_key

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext


class VoiceStore:
    """Owner-scoped voice writes that must not overwrite a newer turn."""

    def __init__(self, ctx: ChaChaContext) -> None:
        self._ctx = ctx

    def _last_activity_expr(self) -> str:
        """Normalize SQLite's stored offsets; PostgreSQL uses native TIMESTAMPTZ."""
        return "tldw_utc_timestamp(last_activity)" if self._ctx.backend_type == BackendType.SQLITE else "last_activity"

    def discard_voice_confirmation(
        self, session_id: str, user_id: int, pending: dict[str, Any], history: list[dict[str, Any]]
    ) -> None:
        """Clear only the failed confirmation, leaving a newer or already claimed turn intact."""
        with self._ctx.transaction() as conn:
            row = conn.execute(
                """SELECT pending_intent, conversation_history, last_activity FROM voice_sessions
                   WHERE session_id = ? AND user_id = ? AND state = 'awaiting_confirmation'""",
                (session_id, user_id),
            ).fetchone()
            if not row or not row["pending_intent"]:
                return
            # Older saves and resumed sessions can encode the same JSON with different whitespace.
            if json.loads(row["pending_intent"]) != pending or json.loads(row["conversation_history"]) != history:
                return
            conn.execute(
                """UPDATE voice_sessions SET state = 'idle', pending_intent = NULL
                   WHERE session_id = ? AND user_id = ? AND state = 'awaiting_confirmation'
                     AND last_activity = ? AND pending_intent = ?""",
                (session_id, user_id, row["last_activity"], row["pending_intent"]),
            )

    def delete_owned_voice_command(
        self, command_id: str, user_id: int, *, persona_id: str | None = None, hard_delete: bool = False
    ) -> dict[str, Any] | None:
        """Delete one live user command and return the actual registry bucket in the same statement."""
        if user_id == 0:
            return None
        params: list[Any] = []
        if hard_delete:
            query = "DELETE FROM voice_commands"
        else:
            query = "UPDATE voice_commands SET deleted = ?, updated_at = ?"
            params.extend((1, self._ctx.utc_now_iso()))
        query += " WHERE id = ? AND user_id = ? AND deleted = ?"
        params.extend((command_id, user_id, 0))
        if persona_id is not None:
            query += " AND persona_id = ?"
            params.append(persona_id)
        with self._ctx.transaction() as conn:
            row = conn.execute(query + " RETURNING id, persona_id", tuple(params)).fetchone()
            return dict(row) if row else None

    def transition_voice_session(
        self, session_id: str, user_id: int, *, activity: str, previous: str, target: str
    ) -> bool:
        """Claim a specific snapshot for a command or cancel its pending confirmation."""
        # Older SQLite rows can spell the same instant with different UTC offsets.
        observed = self._last_activity_expr()
        with self._ctx.transaction() as conn:
            row = conn.execute(
                f"""UPDATE voice_sessions SET state = ?, pending_intent = NULL
                   WHERE session_id = ? AND user_id = ? AND {observed} = ? AND state = ?
                   RETURNING session_id""",  # nosec B608 - fixed last_activity expression, all values bound
                (target, session_id, user_id, utc_iso_sort_key(activity), previous),
            ).fetchone()
            return row is not None

    def complete_voice_turn(
        self, session_id: str, user_id: int, *, activity: str, state: str, context: str,
        history: str, pending: str | None, result: str | None, last_activity: str,
    ) -> None:
        """Finish a claimed turn without recreating a session deleted during the action."""
        # Older SQLite rows can spell the same instant with different UTC offsets.
        observed = self._last_activity_expr()
        with self._ctx.transaction() as conn:
            row = conn.execute(
                f"""UPDATE voice_sessions SET state = ?, context = ?, conversation_history = ?,
                          pending_intent = ?, last_action_result = ?, last_activity = ?
                   WHERE session_id = ? AND user_id = ? AND {observed} = ? AND state = 'processing'
                   RETURNING session_id""",  # nosec B608 - fixed last_activity expression, all values bound
                (state, context, history, pending, result, last_activity, session_id, user_id, utc_iso_sort_key(activity)),
            ).fetchone()
            if row is None:
                raise CharactersRAGDBError("Voice session changed during command")
