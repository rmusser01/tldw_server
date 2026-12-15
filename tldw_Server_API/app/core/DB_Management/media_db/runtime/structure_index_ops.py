"""Package-owned DocumentStructureIndex write helpers."""

from __future__ import annotations

import heapq
import logging
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.errors import InputError
from tldw_Server_API.app.core.DB_Management.media_db.runtime.noncritical import (
    MEDIA_NONCRITICAL_EXCEPTIONS,
)
from tldw_Server_API.app.core.DB_Management.media_db.section_paths import chunk_section_path

_MEDIA_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = MEDIA_NONCRITICAL_EXCEPTIONS


def _insert_record(db, conn, media_id: int, record: dict[str, Any], now: str, *, return_id: bool = False) -> int | None:
    """Write one section or paragraph on the caller's connection."""
    sql = """
        INSERT INTO DocumentStructureIndex (
            media_id, parent_id, kind, level, title, start_char, end_char,
            order_index, path, created_at, last_modified, version, client_id, deleted
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
    if return_id and db.backend_type == BackendType.POSTGRESQL:
        sql += " RETURNING id"
    cursor = db._execute_with_connection(
        conn,
        sql,
        (
            media_id,
            record.get("parent_id"),
            record.get("kind") or "section",
            record.get("level"),
            record.get("title"),
            record.get("start_char"),
            record.get("end_char"),
            record.get("order_index"),
            record.get("path"),
            now,
            now,
            1,
            db.client_id,
            0 if db.backend_type == BackendType.SQLITE else False,
        ),
    )
    if not return_id:
        return None
    return int(cursor.fetchone()["id"] if db.backend_type == BackendType.POSTGRESQL else cursor.lastrowid)


def _structure_from_chunks(
    chunks: list[dict[str, Any]], text_field: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect each canonical heading prefix and preserve original paragraph order."""
    sections: dict[tuple[str, ...], dict[str, Any]] = {}
    paragraphs: list[dict[str, Any]] = []
    for chunk in chunks:
        if not isinstance(chunk, dict) or chunk.get(text_field) is None:
            continue
        try:
            start, end = int(chunk["start_char"]), int(chunk["end_char"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        metadata = chunk.get("metadata")
        parts = chunk_section_path(metadata)
        key: tuple[str, ...] = ()
        for depth, title in enumerate(parts, 1):
            key += (title,)
            if key in sections:
                section = sections[key]
                section["start_char"] = min(start, section["start_char"])
                section["end_char"] = max(end, section["end_char"])
            else:
                sections[key] = {
                    "level": depth,
                    "title": title,
                    "path": " / ".join(key),
                    "parts": key,
                    "start_char": start,
                    "end_char": end,
                    "order_index": len(sections),
                }
        kind = chunk.get("chunk_type") or (metadata.get("chunk_type") if isinstance(metadata, dict) else None)
        if kind is None or (
            isinstance(kind, str) and kind.strip().lower() in ("", "text", "paragraph", "list", "code", "quote")
        ):
            paragraphs.append(
                {
                    "kind": "paragraph",
                    "path": sections[key]["path"] if key else None,
                    "order_index": len(paragraphs),
                    "start_char": start,
                    "end_char": end,
                }
            )
    return sorted(sections.values(), key=lambda section: section["level"]), paragraphs


def _parents_at_offsets(ranked_sections, offsets: Iterable[int]) -> dict[int, int]:
    """Sweep half-open ranges once. The first covering row in RAG navigation priority order wins."""
    by_start = sorted(enumerate(ranked_sections), key=lambda item: item[1]["start_char"])
    active: list[tuple[int, int, int]] = []
    parents: dict[int, int] = {}
    next_section = 0
    for offset in sorted(set(offsets)):
        while next_section < len(by_start) and by_start[next_section][1]["start_char"] <= offset:
            rank, row = by_start[next_section]
            heapq.heappush(active, (rank, row["end_char"], row["id"]))
            next_section += 1
        while active and active[0][1] <= offset:
            heapq.heappop(active)
        if active:
            parents[offset] = active[0][2]
    return parents


@contextmanager
def chunk_snapshot_transaction(db) -> Iterator[Any]:
    """Keep a rejected replacement isolated when the caller continues its outer transaction."""
    current_connection = getattr(db, "_get_txn_conn", None)
    conn = current_connection() if current_connection else None
    if conn is None:
        with db.transaction() as conn:
            yield conn
        return
    db._execute_with_connection(conn, "SAVEPOINT media_chunk_snapshot")
    try:
        yield conn
    except BaseException:
        db._execute_with_connection(conn, "ROLLBACK TO SAVEPOINT media_chunk_snapshot")
        raise
    finally:
        db._execute_with_connection(conn, "RELEASE SAVEPOINT media_chunk_snapshot")


def lock_chunk_snapshot(db, conn, media_id: int) -> None:
    """Serialize replacement even when there are no child rows for PostgreSQL to lock."""
    if db.backend_type == BackendType.POSTGRESQL:
        db._execute_with_connection(conn, "SELECT id FROM Media WHERE id = ? FOR UPDATE", (media_id,))


def replace_chunk_structure(db, conn, media_id: int, chunks: list[dict[str, Any]], *, text_field: str = "text") -> None:
    """Publish the enabled derived index inside the transaction that replaces the chunks."""
    try:
        from tldw_Server_API.app.core.config import rag_enable_structure_index

        enabled = rag_enable_structure_index()
    except _MEDIA_NONCRITICAL_EXCEPTIONS:
        enabled = True
    if not enabled:
        return
    sections, paragraphs = _structure_from_chunks(chunks, text_field)
    db._execute_with_connection(conn, "DELETE FROM DocumentStructureIndex WHERE media_id = ?", (media_id,))
    now = db._get_current_utc_timestamp_str()
    section_ids: dict[tuple[str, ...], int] = {}
    for section in sections:
        parts = section["parts"]
        section["parent_id"] = section_ids.get(parts[:-1])
        section["id"] = _insert_record(db, conn, media_id, section, now, return_id=True)
        section_ids[parts] = section["id"]
    ranked = sorted(sections, key=lambda row: (-row["level"], -row["start_char"], row["id"]))
    parents = _parents_at_offsets(ranked, (p["start_char"] for p in paragraphs)) if ranked else {}
    for paragraph in paragraphs:
        paragraph["parent_id"] = parents.get(paragraph["start_char"])
        _insert_record(db, conn, media_id, paragraph, now)


def _write_structure_index_records(
    self,
    conn,
    media_id: int,
    records: list[dict[str, Any]],
) -> int:
    """Clear and rewrite derived structure-index rows for a media item."""
    try:
        self._execute_with_connection(
            conn,
            "DELETE FROM DocumentStructureIndex WHERE media_id = ?",
            (media_id,),
        )
    except _MEDIA_NONCRITICAL_EXCEPTIONS as exc:
        logging.warning("Failed to clear old structure index for media_id=%s: %s", media_id, exc)
    if not records:
        return 0
    now = self._get_current_utc_timestamp_str()
    inserted = 0
    for rec in records:
        try:
            _insert_record(self, conn, media_id, rec, now)
            inserted += 1
        except _MEDIA_NONCRITICAL_EXCEPTIONS as exc:
            logging.warning("Skipping invalid structure record for media_id=%s: %s", media_id, exc)
    return inserted


def write_document_structure_index(
    self,
    media_id: int,
    records: list[dict[str, Any]],
) -> int:
    """Replace DocumentStructureIndex rows for the supplied media item."""
    if not media_id:
        raise InputError("media_id required for structure index write")  # noqa: TRY003
    with self.transaction() as conn:
        return self._write_structure_index_records(conn, media_id, records)


def delete_document_structure_for_media(self, media_id: int) -> int:
    """Delete all structure-index rows for the supplied media item."""
    if not media_id:
        return 0
    with self.transaction() as conn:
        cur = self._execute_with_connection(
            conn,
            "DELETE FROM DocumentStructureIndex WHERE media_id = ?",
            (media_id,),
        )
        return int(getattr(cur, "rowcount", 0) or 0)


__all__ = [
    "_write_structure_index_records",
    "write_document_structure_index",
    "delete_document_structure_for_media",
]
