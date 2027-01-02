"""Bootstrap and repair the external-content SQLite chunk index."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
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
# SQLite keeps this comment in the stored trigger, committed together with the check it records.
# From then on the triggers keep the index complete, so later starts need not compare every chunk.
_CHECKED = "/* every live chunk indexed */"
_CHUNK_DDL = (
    """CREATE VIRTUAL TABLE IF NOT EXISTS unvectorized_chunks_fts
       USING fts5(chunk_text, content='UnvectorizedMediaChunks', content_rowid='id')""",
    f"""CREATE TRIGGER IF NOT EXISTS unvectorized_chunks_ad AFTER DELETE ON UnvectorizedMediaChunks
        BEGIN {_REMOVE_OLD} END""",
    f"""CREATE TRIGGER IF NOT EXISTS unvectorized_chunks_au
        AFTER UPDATE OF id, chunk_text, deleted ON UnvectorizedMediaChunks
        WHEN NEW.id IS NOT OLD.id OR NEW.chunk_text IS NOT OLD.chunk_text OR NEW.deleted IS NOT OLD.deleted
        BEGIN {_REMOVE_OLD} {_INDEX_NEW} END""",
)
_INSERT_TRIGGER = f"""CREATE TRIGGER unvectorized_chunks_ai AFTER INSERT ON UnvectorizedMediaChunks
    BEGIN {_CHECKED} {_INDEX_NEW} END"""


def _needs_rebuild(conn: sqlite3.Connection, *, compare_all: bool) -> bool:
    """Probe indexed documents, since external-content reads see all source rows.

    Args:
        conn: Connection to a database with the source table and index installed.
        compare_all: Compare every live chunk. Otherwise one indexed live chunk
            is enough, which only holds once the index is known to be complete.
            Either way this checks that an entry exists, not that its text matches.
    """
    if not compare_all:
        # This single-column FTS5 index keeps the default columnsize setting.
        # A zero token count is encoded as one zero byte in the docsize table.
        posting = conn.execute(
            """SELECT 1 FROM unvectorized_chunks_fts_docsize AS d
               WHERE d.sz <> X'00' AND EXISTS (
                   SELECT 1 FROM UnvectorizedMediaChunks WHERE id = d.id AND deleted = 0
               ) LIMIT 1"""
        ).fetchone()
        if posting:
            return False
    # Leaving chunk_text out lets the index on deleted answer this without reading the text.
    # A rebuild also records blank and punctuation-only rows, so they cannot cause another one.
    missing = conn.execute(
        """SELECT 1 FROM UnvectorizedMediaChunks AS c
           WHERE c.deleted = 0
             AND NOT EXISTS (SELECT 1 FROM unvectorized_chunks_fts_docsize WHERE id = c.id)
           LIMIT 1"""
    ).fetchone()
    return missing is not None


def _chunk_fts_state(conn: sqlite3.Connection) -> tuple[bool, bool]:
    """Return ``(has_source_table, checked)`` for the SQLite chunk FTS objects."""
    objects = {
        row[0]: row[1]
        for row in conn.execute(
            """SELECT lower(name), sql FROM sqlite_master
               WHERE type IN ('table', 'trigger')
                 AND lower(name) IN ('unvectorizedmediachunks', 'unvectorized_chunks_fts',
                                     'unvectorized_chunks_ai', 'unvectorized_chunks_ad',
                                     'unvectorized_chunks_au')"""
        )
    }
    if "unvectorizedmediachunks" not in objects:
        return False, False
    checked = (
        len(objects) == len(_CHUNK_DDL) + 2
        and _CHECKED in (objects.get("unvectorized_chunks_ai") or "")
    )
    return True, checked


@contextmanager
def _atomic_repair(db: Any, conn: sqlite3.Connection) -> Iterator[None]:
    """Run DDL and rebuild atomically, using a SAVEPOINT when nested in a caller transaction."""
    if getattr(conn, "in_transaction", False):
        savepoint = "sp_ensure_sqlite_chunk_fts"
        conn.execute(f"SAVEPOINT {savepoint}")
        try:
            yield
        except BaseException:
            conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
            conn.execute(f"RELEASE SAVEPOINT {savepoint}")
            raise
        else:
            conn.execute(f"RELEASE SAVEPOINT {savepoint}")
        return
    with db.backend.transaction(connection=conn):
        yield


def ensure_sqlite_chunk_fts(db: Any, conn: sqlite3.Connection, *, compare_all: bool = False) -> None:
    """Install write-through triggers and repair missing postings during schema setup.

    Every live chunk is compared with the index once per database, or whenever
    ``compare_all`` is set. Other starts only probe for an unprimed index.
    """
    has_source, checked = _chunk_fts_state(conn)
    if not has_source:
        # Supported older stores can omit the source table entirely.
        return
    if checked and not _needs_rebuild(conn, compare_all=compare_all):
        return

    with _atomic_repair(db, conn):
        # A competing opener can install triggers and populate the index while we wait for the writer.
        has_source, checked = _chunk_fts_state(conn)
        if not has_source:
            return
        if checked and not _needs_rebuild(conn, compare_all=compare_all):
            return
        if not checked:
            conn.execute("DROP TRIGGER IF EXISTS unvectorized_chunks_ai")
            for statement in _CHUNK_DDL:
                conn.execute(statement)
        if _needs_rebuild(conn, compare_all=compare_all or not checked):
            conn.execute("INSERT INTO unvectorized_chunks_fts(unvectorized_chunks_fts) VALUES('rebuild')")
        if not checked:
            conn.execute(_INSERT_TRIGGER)


def ensure_chunk_fts(self: Any) -> None:
    """Explicitly repair SQLite chunk search without committing an outer transaction."""
    if self.backend_type != BackendType.SQLITE:
        return
    try:
        ensure_sqlite_chunk_fts(self, self.get_connection(), compare_all=True)
    except MEDIA_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning("Could not repair the SQLite chunk index: {}", exc)


def maybe_rebuild_chunk_fts_if_empty(self: Any) -> None:
    """Compatibility entry point for explicit repair of missing or unprimed indexes."""
    ensure_chunk_fts(self)


__all__ = ["ensure_chunk_fts", "ensure_sqlite_chunk_fts", "maybe_rebuild_chunk_fts_if_empty"]
