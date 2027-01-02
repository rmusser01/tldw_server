"""Package-owned FTS schema helpers."""

from __future__ import annotations

import sqlite3
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import (
    BackendType,
)
from tldw_Server_API.app.core.DB_Management.backends.base import (
    DatabaseError as BackendDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.media_db.errors import SchemaError
from tldw_Server_API.app.core.DB_Management.media_db.runtime.fts_ops import (
    sqlite_fts_content,
    sqlite_fts_synonyms,
)

try:
    from loguru import logger
except ImportError:  # pragma: no cover - defensive fallback
    import logging

    logger = logging.getLogger("media_db_fts_structures")


def ensure_fts_structures(db: Any, conn: Any) -> None:
    """Ensure backend-specific FTS structures exist."""

    if db.backend_type == BackendType.SQLITE:
        ensure_sqlite_fts(db, conn)
    elif db.backend_type == BackendType.POSTGRESQL:
        ensure_postgres_fts(db, conn)
    else:
        raise NotImplementedError(
            f"FTS bootstrap not implemented for backend {db.backend_type}"
        )


def _sqlite_fts_stores_content(conn: sqlite3.Connection) -> bool:
    """Check for the FTS5 content tables that hold the exact indexed inputs."""
    # External-content indexes have no such tables and cannot recover old aliases.
    count = conn.execute(
        "SELECT count(*) FROM sqlite_master WHERE type='table' "
        "AND name IN ('media_fts_content', 'keyword_fts_content')"
    ).fetchone()[0]
    return int(count) == 2


def ensure_sqlite_media_keyword_fts(db: Any, conn: sqlite3.Connection) -> None:
    """Install stored-content indexes, repairing both legacy indexes atomically."""
    try:
        if _sqlite_fts_stores_content(conn):
            return
        with db.backend.transaction(connection=conn):
            # Another opener can finish the rebuild while we wait for its write lock.
            if _sqlite_fts_stores_content(conn):
                return
            conn.execute("DROP TABLE IF EXISTS media_fts")
            conn.execute("DROP TABLE IF EXISTS keyword_fts")
            conn.execute("CREATE VIRTUAL TABLE media_fts USING fts5(title, content)")
            conn.execute("CREATE VIRTUAL TABLE keyword_fts USING fts5(keyword)")

            synonyms = sqlite_fts_synonyms()
            media_rows = (
                "SELECT id, title, coalesce(content, '') FROM Media "
                "WHERE deleted = 0 AND system_operation_id IS NULL"
            )
            if synonyms:
                rows = conn.execute(media_rows)
                conn.executemany(
                    "INSERT INTO media_fts(rowid, title, content) VALUES (?, ?, ?)",
                    ((mid, title, sqlite_fts_content(title, body, synonyms)) for mid, title, body in rows),
                )
            else:
                conn.execute("INSERT INTO media_fts(rowid, title, content) " + media_rows)
            conn.execute(
                "INSERT INTO keyword_fts(rowid, keyword) SELECT id, keyword FROM Keywords WHERE deleted = 0"
            )
    except (sqlite3.Error, BackendDatabaseError) as exc:
        raise SchemaError("Failed to install SQLite media and keyword search indexes") from exc


# FTS5's own 'rebuild' would index deleted claims too.
_SQLITE_CLAIMS_FTS_REPAIR_SQL = """
INSERT INTO claims_fts(claims_fts) VALUES ('delete-all');
INSERT INTO claims_fts(rowid, claim_text) SELECT id, claim_text FROM Claims WHERE deleted = 0;
"""


def _sqlite_claims_fts_repaired(conn: sqlite3.Connection) -> bool:
    """Tell whether the stored update trigger came from a version that deletes claims from the index once.

    Earlier versions deleted them twice, which corrupts the index. The comment in the trigger
    is the marker: it is stored with the repair, and an earlier version overwrites it.
    The triggers outlive a dropped index, so a missing index counts as not repaired.
    """
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='trigger' AND name='claims_au' "
        "AND instr(sql, 'Only this trigger removes updated claims from the index') "
        "AND EXISTS (SELECT 1 FROM sqlite_master WHERE type='table' AND name='claims_fts')"
    ).fetchone() is not None


def ensure_sqlite_fts(db: Any, conn: sqlite3.Connection) -> None:
    """Install Media, Keywords and Claims search structures for a SQLite schema."""
    ensure_sqlite_media_keyword_fts(db, conn)
    repair = "" if _sqlite_claims_fts_repaired(conn) else _SQLITE_CLAIMS_FTS_REPAIR_SQL
    try:
        with conn:  # Rolls back if the script fails part-way.
            conn.executescript(
                f"BEGIN IMMEDIATE;{db._CLAIMS_FTS_TABLE_SQL}{repair}{db._CLAIMS_FTS_TRIGGERS_SQL}COMMIT;"
            )
    except sqlite3.DatabaseError as exc:
        if not repair or isinstance(exc, sqlite3.OperationalError):
            raise
        # A broken file must not take the other media down with the claims index. The next open retries.
        logger.warning("Could not repair the SQLite claims search index (error_type={})", type(exc).__name__)


def ensure_postgres_fts(db: Any, conn: Any) -> None:
    """Ensure PostgreSQL FTS tables exist for core content surfaces."""

    backend = db.backend
    backend.create_fts_table(
        table_name="media_fts",
        source_table="media",
        columns=["title", "content"],
        connection=conn,
    )
    backend.create_fts_table(
        table_name="keyword_fts",
        source_table="keywords",
        columns=["keyword"],
        connection=conn,
    )
    backend.create_fts_table(
        table_name="claims_fts",
        source_table="claims",
        columns=["claim_text"],
        connection=conn,
    )
    try:
        backend.create_fts_table(
            table_name="unvectorized_chunks_fts",
            source_table="unvectorizedmediachunks",
            columns=["chunk_text"],
            connection=conn,
        )
    except BackendDatabaseError as exc:
        logger.warning(f"Failed to ensure Postgres chunk-level FTS: {exc}")


__all__ = [
    "ensure_fts_structures",
    "ensure_postgres_fts",
    "ensure_sqlite_fts",
    "ensure_sqlite_media_keyword_fts",
]
