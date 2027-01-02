"""Persistence operations for Writing Playground sessions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


class WritingStore:
    """Focused persistence seam for writing sessions."""

    def __init__(self, db: CharactersRAGDB) -> None:
        self._db = db

    def read_snapshot(
        self,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """Read active sessions, templates and themes from one statement snapshot."""
        # Separate SELECTs can observe different commits even inside a PostgreSQL
        # READ COMMITTED transaction. Keep one cursor and break timestamp ties by ID.
        # SQLite uses a per-user file, where client IDs can be device labels.
        scope = (self._db.backend_type == BackendType.SQLITE, self._db.client_id)
        cursor = self._db.execute_query(
            """
            SELECT 'session' AS kind, id, name, payload_json, schema_version,
                   version_parent_id, NULL AS is_default, NULL AS class_name,
                   NULL AS css, 0 AS order_index, last_modified AS modified
              FROM writing_sessions WHERE deleted = FALSE AND (? OR client_id = ?)
            UNION ALL
            SELECT 'template', NULL, name, payload_json, schema_version,
                   version_parent_id, is_default, NULL, NULL, 0, NULL
              FROM writing_templates WHERE deleted = FALSE AND (? OR client_id = ?)
            UNION ALL
            SELECT 'theme', NULL, name, NULL, schema_version,
                   version_parent_id, is_default, class_name, css, order_index, NULL
              FROM writing_themes WHERE deleted = FALSE AND (? OR client_id = ?)
            ORDER BY kind, modified DESC, id, order_index, name
            """,
            scope * 3,
            read_only=True,
        )
        groups: dict[str, list[dict[str, Any]]] = {"session": [], "template": [], "theme": []}
        try:
            while rows := cursor.fetchmany(500):
                for row in rows:
                    item = self._db.ctx.deserialize_row_fields(row, ["payload_json"])
                    if item is None:
                        raise CharactersRAGDBError("Invalid writing snapshot row")
                    kind = item.pop("kind")
                    item["payload"] = item.pop("payload_json", None)
                    groups[kind].append(item)
        finally:
            cursor.close()
        return groups["session"], groups["template"], groups["theme"]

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
