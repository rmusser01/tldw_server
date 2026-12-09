"""Repository for document workspace storage."""

from __future__ import annotations

from collections.abc import Iterator
import json
import sqlite3
try:
    from itertools import batched
except ImportError:  # Python < 3.12 compatibility
    from itertools import islice

    def batched(iterable: Any, n: int) -> Iterator[tuple[Any, ...]]:
        it = iter(iterable)
        while batch := tuple(islice(it, n)):
            yield batch
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.errors import ConflictError

_UNSET = object()
# document_annotations.deleted is INTEGER on both backends. The Postgres query
# transform rewrites a literal "deleted = 0" to "deleted = FALSE", which fails on
# an integer column, so the flag is always bound as a parameter here.
_ACTIVE = 0
_DELETED = 1


def _normalize_reference_list(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    normalized: list[str] = []
    for item in raw:
        if isinstance(item, str):
            text = item
        elif isinstance(item, dict):
            text = str(item.get("raw_text", ""))
        else:
            text = str(item)
        cleaned = text.strip()
        if cleaned:
            normalized.append(cleaned)
    return normalized


class DocumentWorkspaceRepository:
    """Storage access for reading progress, annotations, and parsed reference cache."""

    def __init__(self, db: Any) -> None:
        self.db = db

    @classmethod
    def from_media_db(cls, db: Any) -> "DocumentWorkspaceRepository":
        """Create a document workspace repository for a Media DB session."""
        return cls(db)

    def _is_postgres(self) -> bool:
        return getattr(self.db, "backend_type", None) == BackendType.POSTGRESQL

    def get_reading_progress(self, *, media_id: int, user_id: str) -> dict[str, Any] | None:
        """Return one reading-progress row for a media item and user."""
        query = """
        SELECT media_id, user_id, current_page, total_pages, zoom_level, view_mode, cfi, percentage, last_read_at
        FROM document_reading_progress
        WHERE media_id = ? AND user_id = ?
        """
        with self.db.transaction() as conn:
            progress: dict[str, Any] | None = self.db._fetchone_with_connection(conn, query, (media_id, user_id))
        return progress

    def get_reading_progress_batch(
        self, *, media_ids: list[int], user_id: str
    ) -> dict[int, dict[str, Any]]:
        """Return reading-progress rows for active media keyed by media_id in bounded chunks."""
        unique_ids = sorted({int(mid) for mid in media_ids if int(mid) > 0})
        if not unique_ids:
            return {}
        false_literal = "FALSE" if self._is_postgres() else "0"
        results: dict[int, dict[str, Any]] = {}
        with self.db.transaction() as conn:
            for start in range(0, len(unique_ids), 100):
                chunk = unique_ids[start : start + 100]
                placeholders = ", ".join("?" for _ in chunk)
                query = (
                    "SELECT p.media_id, p.user_id, p.current_page, p.total_pages, p.zoom_level, "
                    "p.view_mode, p.cfi, p.percentage, p.last_read_at "
                    "FROM document_reading_progress p "
                    "INNER JOIN Media m ON m.id = p.media_id "
                    f"WHERE p.user_id = ? AND p.media_id IN ({placeholders}) "
                    f"AND m.deleted = {false_literal} AND m.is_trash = {false_literal} "
                    "AND m.system_operation_id IS NULL"  # nosec B608
                )
                rows = self.db._fetchall_with_connection(conn, query, (user_id, *chunk))
                for row in rows or []:
                    row_dict = dict(row)
                    try:
                        results[int(row_dict["media_id"])] = row_dict
                    except (KeyError, TypeError, ValueError):
                        continue
        return results

    def upsert_reading_progress(
        self,
        *,
        media_id: int,
        user_id: str,
        current_page: int,
        total_pages: int,
        zoom_level: int,
        view_mode: str,
        cfi: str | None,
        percentage: float | None,
        last_read_at: str,
    ) -> dict[str, Any]:
        """Insert or replace reading progress and return the saved row."""
        if self._is_postgres():
            upsert_sql = """
            INSERT INTO document_reading_progress
            (media_id, user_id, current_page, total_pages, zoom_level, view_mode, cfi, percentage, last_read_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (media_id, user_id) DO UPDATE SET
                current_page = EXCLUDED.current_page,
                total_pages = EXCLUDED.total_pages,
                zoom_level = EXCLUDED.zoom_level,
                view_mode = EXCLUDED.view_mode,
                cfi = EXCLUDED.cfi,
                percentage = EXCLUDED.percentage,
                last_read_at = EXCLUDED.last_read_at
            """
        else:
            upsert_sql = """
            INSERT OR REPLACE INTO document_reading_progress
            (media_id, user_id, current_page, total_pages, zoom_level, view_mode, cfi, percentage, last_read_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
        with self.db.transaction() as conn:
            self.db._execute_with_connection(
                conn,
                upsert_sql,
                (
                    media_id,
                    user_id,
                    current_page,
                    total_pages,
                    zoom_level,
                    view_mode,
                    cfi,
                    percentage,
                    last_read_at,
                ),
            )
        saved = self.get_reading_progress(media_id=media_id, user_id=user_id)
        if saved is None:
            raise RuntimeError("Reading progress upsert did not produce a row")
        return saved

    def delete_reading_progress(self, *, media_id: int, user_id: str) -> bool:
        """Delete reading progress for a media item and user."""
        delete_sql = """
        DELETE FROM document_reading_progress
        WHERE media_id = ? AND user_id = ?
        """
        with self.db.transaction() as conn:
            cursor = self.db._execute_with_connection(conn, delete_sql, (media_id, user_id))
            return bool(cursor.rowcount > 0)

    def list_annotations(self, *, media_id: int, user_id: str) -> list[dict[str, Any]]:
        """Return active annotations for a media item and user."""
        query = """
        SELECT id, location, text, color, note, annotation_type, chapter_title, percentage, created_at, updated_at
        FROM document_annotations
        WHERE media_id = ? AND user_id = ? AND deleted = ?
        ORDER BY created_at DESC, id ASC
        """
        with self.db.transaction() as conn:
            rows: list[dict[str, Any]] = self.db._fetchall_with_connection(conn, query, (media_id, user_id, _ACTIVE))
        return rows

    def list_annotations_for_export(self, *, media_id: int, user_id: str) -> list[dict[str, Any]]:
        """Bound rows and text before materializing the canonical export payload."""
        # SQLite SUBSTR stops at NUL; PostgreSQL TEXT cannot contain NUL.
        if self._is_postgres():
            query = """
        SELECT 0 AS invalid_text, SUBSTR(location, 1, 65) AS location, SUBSTR(text, 1, 6001) AS text,
               SUBSTR(color, 1, 16) AS color, SUBSTR(note, 1, 6001) AS note,
               SUBSTR(annotation_type, 1, 32) AS annotation_type
        FROM document_annotations
        WHERE media_id = ? AND user_id = ? AND deleted = ?
        ORDER BY created_at ASC, id ASC
        LIMIT 501
        """
        else:
            query = """
        SELECT CASE WHEN
            INSTR(CAST(location AS BLOB), X'00') > 0 OR INSTR(CAST(text AS BLOB), X'00') > 0 OR
            INSTR(CAST(note AS BLOB), X'00') > 0 OR INSTR(CAST(color AS BLOB), X'00') > 0 OR
            INSTR(CAST(annotation_type AS BLOB), X'00') > 0 THEN 1 ELSE 0 END AS invalid_text, SUBSTR(location, 1, 65) AS location, SUBSTR(text, 1, 6001) AS text,
               SUBSTR(color, 1, 16) AS color, SUBSTR(note, 1, 6001) AS note,
               SUBSTR(annotation_type, 1, 32) AS annotation_type
        FROM document_annotations
        WHERE media_id = ? AND user_id = ? AND deleted = ?
        ORDER BY created_at ASC, id ASC
        LIMIT 501
        """
        with self.db.transaction() as conn:
            return self.db._fetchall_with_connection(conn, query, (media_id, user_id, 0))

    def create_annotation(
        self,
        *,
        annotation_id: str,
        media_id: int,
        user_id: str,
        location: str,
        text: str,
        color: str,
        note: str | None,
        annotation_type: str,
        chapter_title: str | None,
        percentage: float | None,
        created_at: str,
        updated_at: str,
    ) -> dict[str, Any]:
        """Insert an annotation row and return it."""
        insert_sql = """
        INSERT INTO document_annotations
        (id, media_id, user_id, location, text, color, note, annotation_type, chapter_title, percentage, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        with self.db.transaction() as conn:
            self.db._execute_with_connection(
                conn,
                insert_sql,
                (
                    annotation_id,
                    media_id,
                    user_id,
                    location,
                    text,
                    color,
                    note,
                    annotation_type,
                    chapter_title,
                    percentage,
                    created_at,
                    updated_at,
                ),
            )
        row = self.get_annotation(annotation_id=annotation_id, media_id=media_id, user_id=user_id)
        if row is None:
            raise RuntimeError("Annotation insert did not produce a row")
        return row

    def get_annotation(self, *, annotation_id: str, media_id: int, user_id: str) -> dict[str, Any] | None:
        """Return one active annotation row."""
        query = """
        SELECT id, location, text, color, note, annotation_type, chapter_title, percentage, created_at, updated_at
        FROM document_annotations
        WHERE id = ? AND media_id = ? AND user_id = ? AND deleted = ?
        """
        with self.db.transaction() as conn:
            row: dict[str, Any] | None = self.db._fetchone_with_connection(
                conn, query, (annotation_id, media_id, user_id, _ACTIVE)
            )
        return row

    def update_annotation(
        self,
        *,
        annotation_id: str,
        media_id: int,
        user_id: str,
        text: Any = _UNSET,
        color: Any = _UNSET,
        note: Any = _UNSET,
        updated_at: str,
    ) -> dict[str, Any] | None:
        """Update mutable annotation fields and return the active row."""
        existing = self.get_annotation(annotation_id=annotation_id, media_id=media_id, user_id=user_id)
        if existing is None:
            return None

        updates: list[str] = []
        params: list[Any] = []
        if text is not _UNSET:
            updates.append("text = ?")
            params.append(text)
        if color is not _UNSET:
            updates.append("color = ?")
            params.append(color)
        if note is not _UNSET:
            updates.append("note = ?")
            params.append(note)

        if not updates:
            return existing

        updates.append("updated_at = ?")
        params.append(updated_at)
        params.extend([annotation_id, media_id, user_id, _ACTIVE])
        update_sql = f"""
        UPDATE document_annotations
        SET {", ".join(updates)}
        WHERE id = ? AND media_id = ? AND user_id = ? AND deleted = ?
        """  # nosec B608
        with self.db.transaction() as conn:
            self.db._execute_with_connection(conn, update_sql, tuple(params))
        return self.get_annotation(annotation_id=annotation_id, media_id=media_id, user_id=user_id)

    def _sync_acknowledgements(
        self, conn: Any, media_id: int, user_id: str, annotation_rows: list[dict[str, Any]], allow_replay: bool
    ) -> list[dict[str, Any]]:
        """Read active rows on the writer connection and restore the caller's order."""
        keys = [
            ("client_id", row["client_id"]) if row.get("client_id") else ("id", row["id"]) for row in annotation_rows
        ]
        # Leave room for the three scope parameters, including on connections
        # whose SQLite variable limit was lowered below the usual default.
        chunk_size = 500
        if isinstance(conn, sqlite3.Connection):
            chunk_size = min(chunk_size, conn.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER) - 3)
        # Direct callers of the legacy mode receive its original public columns.
        projection = (
            "*"
            if allow_replay
            else (
                "id, client_id, location, text, color, note, annotation_type, chapter_title, percentage, created_at, updated_at"
            )
        )
        found: dict[tuple[str, str], dict[str, Any]] = {}
        for column in ("id", "client_id"):
            values = dict.fromkeys(value for key, value in keys if key == column)
            for chunk in batched(values, chunk_size):
                placeholders = ", ".join("?" for _ in chunk)
                query = (
                    f"SELECT {projection} FROM document_annotations "  # nosec B608 -- fixed projection/columns, bound values.
                    f"WHERE media_id = ? AND user_id = ? AND deleted = ? AND {column} IN ({placeholders})"
                )
                for stored in self.db._fetchall_with_connection(conn, query, (media_id, user_id, _ACTIVE, *chunk)):
                    found[column, stored[column]] = dict(stored)

        result = []
        seen_ids = set()
        intent_fields = ("location", "text", "color", "note", "annotation_type", "chapter_title", "percentage")
        for row, key in zip(annotation_rows, keys, strict=True):
            saved = found.get(key)
            if allow_replay:
                if saved is None or any(saved.get(field) != row.get(field) for field in intent_fields):
                    raise ConflictError("Annotation creation intent conflicts")
                result.append(saved)
            elif saved is not None:
                if saved["id"] not in seen_ids:
                    result.append(saved)
                    seen_ids.add(saved["id"])
            elif key[0] == "id":
                # A legacy client-ID conflict can designate a soft-deleted row.
                # A freshly inserted anonymous row must always be acknowledged.
                raise RuntimeError("Inserted annotation could not be acknowledged")
        return result

    def sync_annotations(
        self,
        *,
        media_id: int,
        user_id: str,
        annotation_rows: list[dict[str, Any]],
        allow_replay: bool = False,
    ) -> list[dict[str, Any]]:
        """Atomically insert and acknowledge a batch, scoped by user and document.

        With replay enabled, a client ID must match its active stored creation.
        Legacy callers receive the matching active row for an existing client
        ID. Rows without client IDs remain independent creations.
        """
        if not annotation_rows:
            return []
        insert_sql = """
        INSERT INTO document_annotations
        (id, media_id, user_id, location, text, color, note, annotation_type, chapter_title, percentage,
         created_at, updated_at, client_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (user_id, media_id, client_id) DO NOTHING
        """
        if allow_replay:
            insert_sql = insert_sql.replace("ON CONFLICT (user_id, media_id, client_id)", "ON CONFLICT")
        inserts = annotation_rows
        if self._is_postgres() and any(row.get("client_id") for row in inserts):
            # Overlapping offline batches must acquire their unique keys in the same order.
            inserts = sorted(inserts, key=lambda row: row.get("client_id") or "")
        with self.db.transaction() as conn:
            for row in inserts:
                self.db._execute_with_connection(
                    conn,
                    insert_sql,
                    (
                        row["id"],
                        media_id,
                        user_id,
                        row["location"],
                        row["text"],
                        row["color"],
                        row.get("note"),
                        row["annotation_type"],
                        row.get("chapter_title"),
                        row.get("percentage"),
                        row["created_at"],
                        row["updated_at"],
                        row.get("client_id") or None,
                    ),
                )
            return self._sync_acknowledgements(conn, media_id, user_id, annotation_rows, allow_replay)

    def soft_delete_annotation(
        self,
        *,
        annotation_id: str,
        media_id: int,
        user_id: str,
        updated_at: str,
    ) -> bool:
        """Mark an annotation deleted."""
        delete_sql = """
        UPDATE document_annotations
        SET deleted = ?, updated_at = ?
        WHERE id = ? AND media_id = ? AND user_id = ? AND deleted = ?
        """
        with self.db.transaction() as conn:
            cursor = self.db._execute_with_connection(
                conn,
                delete_sql,
                (_DELETED, updated_at, annotation_id, media_id, user_id, _ACTIVE),
            )
            return bool(cursor.rowcount > 0)

    def get_parsed_references_cache(
        self,
        *,
        media_id: int,
        user_id: str,
        parser_version: str,
        content_hash: str,
    ) -> tuple[list[str], int] | None:
        """Return parsed-reference cache payload for a content hash."""
        query = """
        SELECT references_json, total_detected
        FROM document_parsed_references_cache
        WHERE media_id = ? AND user_id = ? AND parser_version = ? AND content_hash = ?
        LIMIT 1
        """
        with self.db.transaction() as conn:
            row = self.db._fetchone_with_connection(
                conn,
                query,
                (media_id, user_id, parser_version, content_hash),
            )
        if not row:
            return None
        payload = row.get("references_json")
        if not isinstance(payload, str) or not payload:
            return None
        parsed_refs = _normalize_reference_list(json.loads(payload))
        total_detected = int(row.get("total_detected") or len(parsed_refs))
        if not parsed_refs and total_detected <= 0:
            return None
        return parsed_refs, max(total_detected, len(parsed_refs))

    def upsert_parsed_references_cache(
        self,
        *,
        media_id: int,
        user_id: str,
        parser_version: str,
        content_hash: str,
        references: list[str],
        total_detected: int,
        updated_at: str,
    ) -> None:
        """Replace parsed-reference cache rows for the parser version."""
        delete_sql = """
        DELETE FROM document_parsed_references_cache
        WHERE media_id = ? AND user_id = ? AND parser_version = ?
        """
        insert_sql = """
        INSERT INTO document_parsed_references_cache
        (media_id, user_id, parser_version, content_hash, references_json, total_detected, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """
        references_json = json.dumps(references, ensure_ascii=False)
        with self.db.transaction() as conn:
            self.db._execute_with_connection(
                conn,
                delete_sql,
                (media_id, user_id, parser_version),
            )
            self.db._execute_with_connection(
                conn,
                insert_sql,
                (
                    media_id,
                    user_id,
                    parser_version,
                    content_hash,
                    references_json,
                    int(total_detected),
                    updated_at,
                ),
            )


__all__ = ["DocumentWorkspaceRepository"]
