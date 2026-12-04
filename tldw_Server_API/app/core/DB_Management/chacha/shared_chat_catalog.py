"""Qualify deployed SQLite shared-chat receipts before startup repairs."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from functools import cache

from .schema_sql import _MIGRATION_SQL_V60_TO_V61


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
def _installed_catalog() -> tuple[tuple[str, str, str], ...]:
    """Compile the original migration against the same SQLite engine."""
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript(
            """
            CREATE TABLE conversations(id TEXT PRIMARY KEY);
            CREATE TABLE messages(id TEXT PRIMARY KEY);
            CREATE TABLE db_schema_version(schema_name TEXT PRIMARY KEY, version INTEGER NOT NULL);
            """
        )
        conn.executescript(_MIGRATION_SQL_V60_TO_V61)
        return _catalog(conn)


def require_shared_chat_catalog(
    conn: sqlite3.Connection, *, version: int, allow_empty_marker: bool = False,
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
    if not actual and version < 61:
        return
    if actual == _installed_catalog():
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
