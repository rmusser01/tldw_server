"""Catalog probes and bounded statistics reads for ChaCha world books."""

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseError
from tldw_Server_API.app.core.DB_Management.chacha.quiz_evidence_read import evidence_cursor
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError

try:
    import psycopg

    _PSYCOPG_DRIVER_EXCEPTIONS: tuple[type[BaseException], ...] = (psycopg.Error,)
except ImportError:
    _PSYCOPG_DRIVER_EXCEPTIONS = ()

_STATISTICS_READ_EXCEPTIONS: tuple[type[BaseException], ...] = (
    sqlite3.Error,
    DatabaseError,
    *_PSYCOPG_DRIVER_EXCEPTIONS,
)


def sqlite_schema_ready(conn: Any) -> bool:
    """Check the current file, including indexes added to older installations."""
    row = conn.execute("""
        SELECT count(*) AS objects FROM sqlite_master
        WHERE (type = 'table' AND name COLLATE NOCASE IN ('world_books', 'world_book_entries', 'character_world_books'))
           OR (type = 'index' AND name COLLATE NOCASE IN (
               'idx_wb_entries_book_id', 'idx_wb_entries_priority', 'idx_wb_entries_book_enabled_priority',
               'idx_char_wb_char_id', 'idx_char_wb_book_id', 'idx_char_wb_char_enabled_priority'
           ))
    """).fetchone()
    return bool(row and row["objects"] == 9)


def postgres_schema_ready(conn: Any, validate_runtime: Callable[[Any], None]) -> bool:
    """Keep ordinary roles on validation only. Serialize owners only when migration is needed."""
    probe = """
        SELECT CASE WHEN to_regclass('public.world_books') IS NULL
                   THEN has_schema_privilege(current_user,'public','CREATE')
                   ELSE pg_has_role(current_user,(SELECT relowner FROM pg_class
                        WHERE oid=to_regclass('public.world_books')),'USAGE') END AS can_migrate,
               to_regclass('public.world_books') IS NOT NULL
               AND to_regclass('public.world_book_entries') IS NOT NULL
               AND to_regclass('public.character_world_books') IS NOT NULL
               AND to_regclass('public.idx_world_books_owner_name') IS NOT NULL
               AND to_regclass('public.idx_wb_entries_book_id') IS NOT NULL
               AND to_regclass('public.idx_wb_entries_priority') IS NOT NULL
               AND to_regclass('public.idx_wb_entries_book_enabled_priority') IS NOT NULL
               AND to_regclass('public.idx_char_wb_char_id') IS NOT NULL
               AND to_regclass('public.idx_char_wb_book_id') IS NOT NULL
               AND to_regclass('public.idx_char_wb_char_enabled_priority') IS NOT NULL
               AND EXISTS (SELECT FROM pg_attribute WHERE attrelid = to_regclass('public.world_books')
                           AND attname = 'client_id' AND NOT attisdropped)
               AND NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid = to_regclass('public.world_books')
                               AND conname = 'world_books_name_key') AS ready
    """

    def ready() -> bool:
        row = conn.execute(probe).fetchone()
        if not row or type(row.get("can_migrate")) is not bool:
            raise CharactersRAGDBError("World Book schema authority is unavailable")
        if not row["can_migrate"]:
            validate_runtime(conn)
            return True
        return row.get("ready") is True

    if ready():
        return True
    conn.execute("SELECT pg_advisory_xact_lock(hashtext('world_books'), hashtext('public'))")
    return ready()


@contextmanager
def statistics_cursor(db: CharactersRAGDB, book_id: int) -> Iterator[Any]:
    """Read a single snapshot of visible entries, including disabled rows, in bounded pages."""
    query = """
        SELECT e.keywords, e.content, e.priority, e.enabled, e.regex_match, e.case_sensitive
        FROM world_book_entries e JOIN world_books wb ON wb.id = e.world_book_id
        WHERE wb.id = ? AND wb.deleted = FALSE
    """
    params: tuple[Any, ...] = (book_id,)
    if db.backend_type == BackendType.POSTGRESQL:
        query += " AND wb.client_id = ?"
        params = (book_id, str(db.client_id))
    # The regular ChaCha PostgreSQL cursor materializes all rows before the first fetchmany.
    try:
        with evidence_cursor(db, query, params) as cursor:
            yield cursor
    except CharactersRAGDBError:
        raise
    except _STATISTICS_READ_EXCEPTIONS:
        raise CharactersRAGDBError("Failed to read world book statistics") from None
