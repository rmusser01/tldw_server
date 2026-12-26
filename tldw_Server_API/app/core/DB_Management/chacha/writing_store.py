"""Persistence operations for Writing Playground sessions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


class WritingStore:
    """Focused persistence seam for writing sessions."""

    def __init__(self, db: CharactersRAGDB) -> None:
        self._db = db

    def get_writing_sessions_by_ids(self, session_ids: list[str]) -> list[dict[str, Any]]:
        """Fetch many writing sessions in batched queries (absent ids omitted).

        Mirrors ``get_writing_session`` row handling (payload_json deserialized).
        """
        unique_ids = list(dict.fromkeys(session_ids))
        if not unique_ids:
            return []
        try:
            items: list[dict[str, Any]] = []
            for chunk_start in range(0, len(unique_ids), 500):
                chunk = unique_ids[chunk_start:chunk_start + 500]
                placeholders = ",".join("?" * len(chunk))
                query = (
                    "SELECT * FROM writing_sessions WHERE id IN (" + placeholders + ") AND deleted = 0"  # nosec B608 - placeholders only; values bound
                )
                cursor = self._db.execute_query(query, tuple(chunk), read_only=True)
                for row in cursor.fetchall():
                    item = self._db.ctx.deserialize_row_fields(row, ["payload_json"])
                    if item:
                        item["payload"] = item.pop("payload_json", None)
                        items.append(item)
            return items
        except CharactersRAGDBError as exc:
            logger.error(f"Database error batch-fetching writing sessions: {exc}")
            raise
