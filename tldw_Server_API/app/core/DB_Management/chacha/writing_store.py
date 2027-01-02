"""Persistence operations for Writing Playground sessions and wordclouds."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


WORDCLOUD_LEASE = timedelta(minutes=5)


def _as_utc(value: datetime | str) -> datetime:
    """Normalize native PostgreSQL timestamps and SQLite UTC strings."""
    stamp = value if isinstance(value, datetime) else datetime.fromisoformat(value.replace("Z", "+00:00"))
    return stamp if stamp.tzinfo is not None else stamp.replace(tzinfo=timezone.utc)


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
                cursor = self._db.execute_query(query, tuple(chunk))
                for row in cursor.fetchall():
                    item = self._db.ctx.deserialize_row_fields(row, ["payload_json"])
                    if item:
                        item["payload"] = item.pop("payload_json", None)
                        items.append(item)
            return items
        except CharactersRAGDBError as exc:
            logger.error(f"Database error batch-fetching writing sessions: {exc}")
            raise

    def wordcloud_storage_id(self, public_id: str) -> str:
        """Keep the original digest on per-user SQLite and qualify new shared keys."""
        if self._db.backend_type == BackendType.POSTGRESQL:
            return f"{self._db.client_id}:{public_id}"
        return public_id

    def next_wordcloud_version(self, previous: datetime | str) -> str:
        """Advance even when multiple transitions fall in the same clock tick."""
        now = _as_utc(self._db.ctx.utc_now_iso())
        stamp = max(now, _as_utc(previous) + timedelta(milliseconds=1))
        return stamp.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")

    def claim_wordcloud(self, public_id: str, options: dict[str, Any], *, input_chars: int) -> str | dict[str, Any]:
        """Return the winning queued version or the row to serve without scheduling.

        A loser only rereads. A concurrent winner may already have failed, and
        only a subsequent explicit submission should retry that failure.
        """
        db = self._db
        row = db.get_writing_wordcloud(public_id)
        if row is None:
            version = db.add_writing_wordcloud_job(public_id, options, input_chars=input_chars)
            if version:
                return version
        else:
            state = row["status"]
            previous = row["last_modified"]
            if state in ("queued", "running"):
                if _as_utc(db.ctx.utc_now_iso()) - _as_utc(previous) < WORDCLOUD_LEASE:
                    return row
            elif state != "failed":
                return row
            version = self.next_wordcloud_version(previous)
            owner_sql, owner_params = db.ctx.owner_filter(db.client_id, table="writing_wordclouds")
            cursor = db.execute_query(
                "UPDATE writing_wordclouds SET status = 'queued', last_modified = ?, error = NULL, "
                "words_json = NULL, meta_json = NULL "
                f"WHERE id IN (?, ?){owner_sql} AND status = ? AND last_modified = ?",  # nosec B608 - static owner filter
                (version, self.wordcloud_storage_id(public_id), public_id, *owner_params, state, previous),
                commit=True,
            )
            if cursor.rowcount == 1:
                return version

        winner = db.get_writing_wordcloud(public_id)
        if winner is None:
            raise CharactersRAGDBError("Wordcloud claim was lost without a readable result.")
        return winner
