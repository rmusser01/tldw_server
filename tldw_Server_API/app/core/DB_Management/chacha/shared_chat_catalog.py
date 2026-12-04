"""Qualify deployed SQLite shared-chat receipts before startup repairs."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from functools import cache

from .schema_sql import _MIGRATION_SQL_V60_TO_V61

_SQLITE_ADMISSION_STATEMENTS = (
    "ALTER TABLE main.shared_workspace_chat_requests ADD COLUMN chat_admission_json TEXT",
    """
    CREATE TRIGGER main.shared_chat_request_admission_identity
    BEFORE UPDATE ON shared_workspace_chat_requests
    WHEN NEW.recipient_user_id IS NOT OLD.recipient_user_id
      OR NEW.share_id IS NOT OLD.share_id
      OR NEW.request_id IS NOT OLD.request_id
      OR NEW.request_fingerprint IS NOT OLD.request_fingerprint
      OR NEW.conversation_id IS NOT OLD.conversation_id
      OR NEW.rowid IS NOT OLD.rowid
      OR NEW.chat_admission_json IS NOT OLD.chat_admission_json
    BEGIN
      SELECT RAISE(ABORT, 'shared_chat_request_admission_immutable');
    END
    """,
    """
    CREATE TRIGGER main.shared_chat_request_admission_no_replace
    BEFORE INSERT ON shared_workspace_chat_requests
    WHEN EXISTS (
        SELECT 1 FROM shared_workspace_chat_requests AS receipt
        WHERE receipt.rowid = NEW.rowid
           OR (receipt.recipient_user_id = NEW.recipient_user_id
               AND receipt.share_id = NEW.share_id
               AND receipt.request_id = NEW.request_id)
    )
    BEGIN
      SELECT RAISE(ABORT, 'shared_chat_request_admission_immutable');
    END
    """,
)


def _catalog(conn: sqlite3.Connection) -> tuple[tuple[str, str, str], ...]:
    rows = conn.execute(
        """
        SELECT name, type, sql FROM main.sqlite_master
        WHERE lower(tbl_name) IN ('shared_workspace_chat_threads', 'shared_workspace_chat_requests')
           OR lower(name) GLOB 'idx_shared_workspace_chat_*'
        ORDER BY name
        """
    )
    return tuple((row[0], row[1], " ".join((row[2] or "").split())) for row in rows)


@cache
def _installed_catalog(*, require_admission: bool) -> tuple[tuple[str, str, str], ...]:
    """Compile the normal migration chain against the same SQLite engine."""
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript(
            """
            CREATE TABLE conversations(id TEXT PRIMARY KEY);
            CREATE TABLE messages(id TEXT PRIMARY KEY);
            CREATE TABLE db_schema_version(schema_name TEXT PRIMARY KEY, version INTEGER NOT NULL);
            """
        )
        conn.executescript(_MIGRATION_SQL_V60_TO_V61)
        if require_admission:
            for statement in _SQLITE_ADMISSION_STATEMENTS:
                conn.execute(statement)
        return _catalog(conn)


def require_shared_chat_catalog(
    conn: sqlite3.Connection,
    *,
    version: int,
    allow_empty_marker: bool = False,
    require_admission: bool = False,
) -> None:
    """Refuse missing or modified receipt storage on a deployed SQLite database."""
    if conn.execute(
        """
        SELECT 1 FROM temp.sqlite_master
        WHERE lower(tbl_name) IN ('shared_workspace_chat_threads', 'shared_workspace_chat_requests')
           OR lower(name) GLOB 'idx_shared_workspace_chat_*'
        LIMIT 1
        """
    ).fetchone():
        raise ValueError("shared_workspace_chat_catalog_invalid")

    actual = _catalog(conn)
    if not actual and version < 61 and not require_admission:
        return
    if actual == _installed_catalog(require_admission=require_admission):
        return
    if not actual and allow_empty_marker and not conn.execute(
        """
        SELECT 1 FROM main.sqlite_master
        WHERE type = 'table' AND name NOT GLOB 'sqlite_*' AND name != 'db_schema_version'
        LIMIT 1
        """
    ).fetchone():
        # Keep the existing marker-only bootstrap recovery for a store without data.
        return
    raise ValueError("shared_workspace_chat_catalog_invalid")


def migrate_shared_chat_admission_sqlite(conn: sqlite3.Connection) -> None:
    """Freeze the recipient receipt's original admission in the caller's migration."""
    if not conn.in_transaction:
        raise ValueError("shared_chat_admission_requires_transaction")
    require_shared_chat_catalog(conn, version=61)
    for statement in _SQLITE_ADMISSION_STATEMENTS:
        conn.execute(statement)
    require_shared_chat_catalog(conn, version=61, require_admission=True)
