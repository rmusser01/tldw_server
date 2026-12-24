"""Bootstrap and repair the external-content SQLite chunk index."""

from __future__ import annotations

import sqlite3
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.runtime.noncritical import (
    MEDIA_NONCRITICAL_EXCEPTIONS,
)

# Deleting an unindexed row from external-content FTS5 can raise SQLITE_CORRUPT.
# Legacy stores can have rows written after the last manual index rebuild.
_REMOVE_OLD = """
    INSERT INTO unvectorized_chunks_fts(unvectorized_chunks_fts, rowid, chunk_text)
    SELECT 'delete', OLD.id, OLD.chunk_text
    WHERE EXISTS (SELECT 1 FROM unvectorized_chunks_fts_docsize WHERE id = OLD.id);
"""
_INDEX_NEW = """
    INSERT INTO unvectorized_chunks_fts(rowid, chunk_text)
    SELECT NEW.id, NEW.chunk_text WHERE NEW.deleted = 0;
"""
_CHUNK_DDL = (
    """CREATE VIRTUAL TABLE IF NOT EXISTS unvectorized_chunks_fts
       USING fts5(chunk_text, content='UnvectorizedMediaChunks', content_rowid='id')""",
    f"""CREATE TRIGGER IF NOT EXISTS unvectorized_chunks_ai AFTER INSERT ON UnvectorizedMediaChunks
        BEGIN {_INDEX_NEW} END""",
    f"""CREATE TRIGGER IF NOT EXISTS unvectorized_chunks_ad AFTER DELETE ON UnvectorizedMediaChunks
        BEGIN {_REMOVE_OLD} END""",
    f"""CREATE TRIGGER IF NOT EXISTS unvectorized_chunks_au
        AFTER UPDATE OF id, chunk_text, deleted ON UnvectorizedMediaChunks
        WHEN NEW.id IS NOT OLD.id OR NEW.chunk_text IS NOT OLD.chunk_text OR NEW.deleted IS NOT OLD.deleted
        BEGIN {_REMOVE_OLD} {_INDEX_NEW} END""",
)


def _needs_rebuild(conn: sqlite3.Connection, installed: bool) -> bool:
    """Probe indexed documents, since external-content reads see all source rows.

    Without triggers, rows written after the last rebuild are missing beside indexed ones.
    So one hit proves nothing until the triggers are installed.
    """
    # This single-column FTS5 index keeps the default columnsize setting.
    # A zero token count is encoded as one zero byte in the docsize table.
    posting = conn.execute(
        """SELECT 1 FROM unvectorized_chunks_fts_docsize AS d
           WHERE d.sz <> X'00' AND EXISTS (
               SELECT 1 FROM UnvectorizedMediaChunks WHERE id = d.id AND deleted = 0
           ) LIMIT 1"""
    ).fetchone()
    if posting and installed:
        return False
    # Already indexed punctuation-only rows should not cause another rebuild.
    missing = conn.execute(
        """SELECT 1 FROM UnvectorizedMediaChunks AS c
           WHERE c.deleted = 0 AND trim(c.chunk_text) <> ''
             AND NOT EXISTS (SELECT 1 FROM unvectorized_chunks_fts_docsize WHERE id = c.id)
           LIMIT 1"""
    ).fetchone()
    return missing is not None


def ensure_sqlite_chunk_fts(db: Any, conn: sqlite3.Connection) -> None:
    """Install write-through triggers and repair missing postings during schema setup."""
    objects = {
        row[0]
        for row in conn.execute(
            """SELECT lower(name) FROM sqlite_master
               WHERE lower(name) IN ('unvectorizedmediachunks', 'unvectorized_chunks_fts',
                                     'unvectorized_chunks_ai', 'unvectorized_chunks_ad',
                                     'unvectorized_chunks_au')"""
        )
    }
    if "unvectorizedmediachunks" not in objects:
        # Supported older stores can omit the source table entirely.
        return
    installed = len(objects) == len(_CHUNK_DDL) + 1
    if installed and not _needs_rebuild(conn, installed):
        return

    with db.backend.transaction(connection=conn):
        if not installed:
            for statement in _CHUNK_DDL:
                conn.execute(statement)
        # A competing opener can populate the index while we wait for the writer.
        if _needs_rebuild(conn, installed):
            conn.execute("INSERT INTO unvectorized_chunks_fts(unvectorized_chunks_fts) VALUES('rebuild')")


def ensure_chunk_fts(self: Any) -> None:
    """Explicitly repair SQLite chunk search without committing an outer transaction."""
    if self.backend_type != BackendType.SQLITE:
        return
    try:
        ensure_sqlite_chunk_fts(self, self.get_connection())
    except MEDIA_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning("Could not repair the SQLite chunk index: {}", exc)


def maybe_rebuild_chunk_fts_if_empty(self: Any) -> None:
    """Compatibility entry point for explicit repair of missing or unprimed indexes."""
    ensure_chunk_fts(self)


__all__ = ["ensure_chunk_fts", "ensure_sqlite_chunk_fts", "maybe_rebuild_chunk_fts_if_empty"]
