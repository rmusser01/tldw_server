"""Package-owned email schema helpers."""

from __future__ import annotations

import sqlite3
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import (
    DatabaseError as BackendDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.media_db.errors import SchemaError

try:
    from loguru import logger
except ImportError:  # pragma: no cover - defensive fallback
    import logging

    logger = logging.getLogger("media_db_email_schema_structures")


_EMAIL_SEARCH_LOOKUP_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_email_participant_reverse
    ON email_message_participants(participant_id, role, email_message_id);
CREATE INDEX IF NOT EXISTS idx_email_label_reverse
    ON email_message_labels(label_id, email_message_id);
CREATE INDEX IF NOT EXISTS idx_email_messages_identity_cover ON email_messages(id, tenant_id, media_id);
CREATE INDEX IF NOT EXISTS idx_email_media_visibility ON Media(id, deleted, is_trash);
"""

_EMAIL_SEARCH_TEXT_COLUMNS = (
    "subject", "body_text", "from_text", "to_text", "cc_text", "bcc_text", "label_text",
)

_EMAIL_FTS_INSERT = """
    INSERT INTO email_fts(rowid, subject, body_text, from_text, to_text, cc_text, bcc_text, label_text)
    VALUES (new.id, new.subject, new.body_text, new.from_text, new.to_text,
            new.cc_text, new.bcc_text, new.label_text);
"""
_EMAIL_FTS_DELETE = """
    INSERT INTO email_fts(email_fts, rowid, subject, body_text, from_text, to_text, cc_text, bcc_text, label_text)
    VALUES ('delete', old.id, old.subject, old.body_text, old.from_text, old.to_text,
            old.cc_text, old.bcc_text, old.label_text);
"""


class EmailSearchIndexError(SchemaError):
    """A supported SQLite index could not be synchronized with the email rows."""


def sqlite_email_fts_current(conn: sqlite3.Connection) -> bool:
    """The complete trigger set is installed atomically with the initial rebuild."""
    count: int = conn.execute(
        "SELECT count(*) FROM sqlite_master WHERE (type='table' AND name='email_fts') "
        "OR (type='trigger' AND tbl_name='email_messages' "
        "AND name IN ('email_fts_ai', 'email_fts_au', 'email_fts_ad'))"
    ).fetchone()[0]
    return count == 4


def _ensure_sqlite_email_fts(db: Any, conn: sqlite3.Connection) -> None:
    """Install row triggers and rebuild legacy postings in one write transaction."""
    if sqlite_email_fts_current(conn):
        return
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        if sqlite_email_fts_current(conn):
            return
        conn.execute(db._EMAIL_SQLITE_FTS_SQL)
        conn.execute(
            "CREATE TRIGGER IF NOT EXISTS email_fts_ai AFTER INSERT ON email_messages "
            f"BEGIN {_EMAIL_FTS_INSERT} END"
        )
        conn.execute(
            "CREATE TRIGGER IF NOT EXISTS email_fts_au AFTER UPDATE OF "
            "id, subject, body_text, from_text, to_text, cc_text, bcc_text, label_text ON email_messages "
            "WHEN (old.id, old.subject, old.body_text, old.from_text, old.to_text, "
            "old.cc_text, old.bcc_text, old.label_text) IS NOT "
            "(new.id, new.subject, new.body_text, new.from_text, new.to_text, "
            "new.cc_text, new.bcc_text, new.label_text) "
            f"BEGIN {_EMAIL_FTS_DELETE} {_EMAIL_FTS_INSERT} END"
        )
        conn.execute(
            "CREATE TRIGGER IF NOT EXISTS email_fts_ad AFTER DELETE ON email_messages "
            f"BEGIN {_EMAIL_FTS_DELETE} END"
        )
        conn.execute("INSERT INTO email_fts(email_fts) VALUES ('rebuild')")


def _ensure_postgres_email_search_acceleration(db: Any, conn: Any) -> None:
    """Install optional native substring indexes/statistics without aborting bootstrap.

    Every expression is a fixed schema column. The existing ILIKE predicates
    remain functional when an extension or optional DDL privilege is absent.
    """
    text_expressions = [f"(COALESCE({column}, ''))" for column in _EMAIL_SEARCH_TEXT_COLUMNS]
    groups = (
        ("visibility_statistics", (
            "CREATE STATISTICS IF NOT EXISTS email_media_visibility_stats "
            "ON (COALESCE(visibility, 'personal')), "
            "(COALESCE(owner_user_id::text, client_id)), deleted, is_trash FROM Media",
        )),
        ("text_statistics", (
            "CREATE STATISTICS IF NOT EXISTS email_text_condition_stats ON "
            + ", ".join(text_expressions) + " FROM email_messages",
        )),
        ("trigram_index", (
            "CREATE EXTENSION IF NOT EXISTS pg_trgm",
            "CREATE INDEX IF NOT EXISTS idx_email_text_trigram ON email_messages USING gin ("
            + ", ".join(f"{expression} gin_trgm_ops" for expression in text_expressions) + ")",
        )),
    )
    for name, statements in groups:
        db.backend.execute("SAVEPOINT email_search_acceleration", connection=conn)
        try:
            for statement in statements:
                db.backend.execute(statement, connection=conn)
        except BackendDatabaseError as exc:
            db.backend.execute("ROLLBACK TO SAVEPOINT email_search_acceleration", connection=conn)
            logger.warning(
                "Optional email PostgreSQL acceleration unavailable (step={}, error_type={})",
                name, type(exc).__name__[:80],
            )
        finally:
            db.backend.execute("RELEASE SAVEPOINT email_search_acceleration", connection=conn)


def ensure_sqlite_email_schema(db: Any, conn: sqlite3.Connection) -> None:
    """Ensure SQLite email-native schema, indexes, and FTS objects exist."""

    try:
        conn.executescript(db._EMAIL_SCHEMA_SQL)
        conn.executescript(db._EMAIL_INDICES_SQL)
        conn.executescript(_EMAIL_SEARCH_LOOKUP_INDEXES)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_email_message_count_cover "
            "ON email_messages(tenant_id, internal_date, id, media_id, has_attachments, subject)"
        )
    except sqlite3.Error as exc:
        logger.warning("Could not ensure email-native SQLite schema (error_type={})", type(exc).__name__[:80])
        raise EmailSearchIndexError("Failed to synchronize the SQLite email search index") from exc
    try:
        _ensure_sqlite_email_fts(db, conn)
    except sqlite3.Error as exc:
        if isinstance(exc, sqlite3.OperationalError) and str(exc) == "no such module: fts5":
            logger.warning("SQLite FTS5 is unavailable for email search")
            return
        raise EmailSearchIndexError("Failed to synchronize the SQLite email search index") from exc


def ensure_postgres_email_schema(db: Any, conn: Any) -> None:
    """Ensure PostgreSQL email-native schema and lookup indexes exist."""

    schema_statements = db._convert_sqlite_sql_to_postgres_statements(
        db._EMAIL_SCHEMA_SQL
    )
    index_statements = db._convert_sqlite_sql_to_postgres_statements(
        db._EMAIL_INDICES_SQL + _EMAIL_SEARCH_LOOKUP_INDEXES
    )
    index_statements.append(
        "CREATE INDEX IF NOT EXISTS idx_email_message_count_cover "
        "ON email_messages(tenant_id, internal_date, id, media_id, has_attachments)"
    )
    for stmt in schema_statements + index_statements:
        try:
            db.backend.execute(stmt, connection=conn)
        except BackendDatabaseError as exc:
            logger.warning(
                "Could not ensure email-native PostgreSQL schema (error_type={})",
                type(exc).__name__[:80],
            )
    _ensure_postgres_email_search_acceleration(db, conn)


__all__ = [
    "ensure_postgres_email_schema",
    "ensure_sqlite_email_schema",
]
