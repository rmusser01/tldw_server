"""Bootstrap-only evaluations configuration ledger migration and backfill."""

import sqlite3
from contextlib import closing
from pathlib import Path


def provision_config_generations(conn: sqlite3.Connection) -> None:
    """Provision metadata without creating configuration or resetting tokens.

    The existing schema owner supplies the transaction. Runtime repository
    callbacks deliberately never call this function.
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS user_rate_limit_config_generations (
            user_id TEXT PRIMARY KEY,
            reserved_generation INTEGER NOT NULL DEFAULT 0
                CHECK(typeof(reserved_generation)='integer' AND reserved_generation >= 0),
            applied_generation INTEGER NOT NULL DEFAULT 0
                CHECK(typeof(applied_generation)='integer' AND applied_generation >= 0),
            CHECK(applied_generation <= reserved_generation)
        )
    """)
    conn.execute("""
        INSERT INTO user_rate_limit_config_generations(user_id, reserved_generation, applied_generation)
        SELECT user_id, 0, 0 FROM user_rate_limits WHERE 1
        ON CONFLICT(user_id) DO NOTHING
    """)


def migrate_config_generations(db_path: str) -> None:
    """Migrate a provisioned evaluations store during its schema lifecycle."""
    uri = Path(db_path).resolve().as_uri() + "?mode=rw"
    with closing(sqlite3.connect(uri, uri=True, timeout=2.0)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        provision_config_generations(conn)
