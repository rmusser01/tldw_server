"""Maintain the SQLite external-content FTS index for media chunk searches."""

from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.runtime.noncritical import MEDIA_NONCRITICAL_EXCEPTIONS

_READY = """
SELECT count(*) FROM sqlite_master
WHERE (type = 'table' AND name = 'unvectorized_chunks_fts')
   OR (type = 'trigger' AND tbl_name = 'UnvectorizedMediaChunks' COLLATE NOCASE
       AND name IN ('chunk_fts_ai', 'chunk_fts_ad', 'chunk_fts_au'))
"""
_CREATE = """
CREATE VIRTUAL TABLE IF NOT EXISTS unvectorized_chunks_fts
USING fts5(chunk_text, content='UnvectorizedMediaChunks', content_rowid='id')
"""
_SYNC = (
    """CREATE TRIGGER IF NOT EXISTS chunk_fts_ai AFTER INSERT ON UnvectorizedMediaChunks BEGIN
        INSERT INTO unvectorized_chunks_fts(rowid, chunk_text) VALUES(new.id, new.chunk_text);
    END""",
    """CREATE TRIGGER IF NOT EXISTS chunk_fts_ad AFTER DELETE ON UnvectorizedMediaChunks BEGIN
        INSERT INTO unvectorized_chunks_fts(unvectorized_chunks_fts, rowid, chunk_text)
        VALUES('delete', old.id, old.chunk_text);
    END""",
    """CREATE TRIGGER IF NOT EXISTS chunk_fts_au AFTER UPDATE OF id, chunk_text ON UnvectorizedMediaChunks
    WHEN old.chunk_text IS NOT new.chunk_text OR old.id IS NOT new.id BEGIN
        INSERT INTO unvectorized_chunks_fts(unvectorized_chunks_fts, rowid, chunk_text)
        VALUES('delete', old.id, old.chunk_text);
        INSERT INTO unvectorized_chunks_fts(rowid, chunk_text) VALUES(new.id, new.chunk_text);
    END""",
)
_REBUILD = "INSERT INTO unvectorized_chunks_fts(unvectorized_chunks_fts) VALUES('rebuild')"


def ensure_chunk_fts(self: Any) -> None:
    """Install change tracking and backfill older unsynchronized indexes once."""
    if self.backend_type != BackendType.SQLITE:
        return
    try:
        if self.execute_query(_READY).fetchone()[0] == 4:
            return
        with self.transaction() as conn:
            # A competing first search may have finished while we waited for the writer.
            if conn.execute(_READY).fetchone()[0] == 4:
                return
            conn.execute(_CREATE)
            for statement in _SYNC:
                conn.execute(statement)
            conn.execute(_REBUILD)
    except MEDIA_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning("Chunk FTS setup unavailable ({})", type(exc).__name__)


def maybe_rebuild_chunk_fts_if_empty(self: Any) -> None:
    """Check the actual index. An external-content table scan reads the source rows."""
    if self.backend_type != BackendType.SQLITE:
        return
    try:
        query = (
            "SELECT EXISTS (SELECT 1 FROM UnvectorizedMediaChunks) "
            "AND NOT EXISTS (SELECT 1 FROM unvectorized_chunks_fts_docsize)"
        )
        try:
            empty = self.execute_query(query).fetchone()[0]
        except MEDIA_NONCRITICAL_EXCEPTIONS:
            self.ensure_chunk_fts()
            empty = self.execute_query(query).fetchone()[0]
        if empty:
            self.execute_query(_REBUILD, commit=True)
    except MEDIA_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug("Chunk index check unavailable ({})", type(exc).__name__)


__all__ = ["ensure_chunk_fts", "maybe_rebuild_chunk_fts_if_empty"]
