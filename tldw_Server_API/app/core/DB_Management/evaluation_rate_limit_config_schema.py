"""Schema-owner helpers for per-user configuration generations."""

import sqlite3
from contextlib import closing
from pathlib import Path


def _ready(conn: sqlite3.Connection) -> bool:
    if not conn.execute(
        "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='user_rate_limit_config_generations'"
    ).fetchone():
        return False
    return not conn.execute("""SELECT 1 FROM user_rate_limits l WHERE NOT EXISTS
        (SELECT 1 FROM user_rate_limit_config_generations g WHERE g.user_id=l.user_id) LIMIT 1""").fetchone()


def provision_config_generations(conn: sqlite3.Connection) -> None:
    """Leave the transaction with the schema owner; verified stores need no lock."""
    if _ready(conn):
        return
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
    conn.execute("""CREATE TABLE IF NOT EXISTS user_rate_limit_config_generations(
        user_id TEXT PRIMARY KEY NOT NULL,
        reserved_generation INTEGER NOT NULL DEFAULT 0 CHECK(typeof(reserved_generation)='integer'),
        applied_generation INTEGER NOT NULL DEFAULT 0 CHECK(typeof(applied_generation)='integer'),
        reserved_until REAL NOT NULL DEFAULT 0,
        CHECK(applied_generation BETWEEN 0 AND reserved_generation))""")
    conn.execute("""INSERT INTO user_rate_limit_config_generations(user_id)
        SELECT user_id FROM user_rate_limits WHERE 1 ON CONFLICT(user_id) DO NOTHING""")


def migrate_config_generations(db_path: str) -> None:
    """Upgrade only an existing SQLite store."""
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=rw", uri=True)) as conn, conn:
        provision_config_generations(conn)
