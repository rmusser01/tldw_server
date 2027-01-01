"""SQLite AuthNZ migration for recipient links to ordinary share tokens."""

from __future__ import annotations

import sqlite3

from loguru import logger


def create_share_library_links(conn: sqlite3.Connection) -> None:
    """Keep existing share handles and extend their scope to imported tokens."""
    original = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='shared_workspaces'").fetchone()
    if not original:
        # Like migrations 104-110: a database that never had the tables has nothing to extend.
        logger.info("Migration 111: shared_workspaces table not present; skipping")
        return

    conn.execute("SAVEPOINT recipient_library_schema")
    try:
        before = "share_scope_type IN ('team', 'org')"
        after = "share_scope_type IN ('team', 'org', 'token')"
        if after not in original[0]:
            # Preserve the table's original constraints and every explicit index/trigger.
            if before not in original[0]:
                raise RuntimeError("Unrecognized SQLite workspace share scope constraint")
            definition = original[0].replace(before, after)
            objects = conn.execute(
                "SELECT sql FROM sqlite_master WHERE tbl_name='shared_workspaces' "
                "AND type IN ('index', 'trigger') AND sql IS NOT NULL"
            ).fetchall()
            sequence = conn.execute("SELECT seq FROM sqlite_sequence WHERE name='shared_workspaces'").fetchone()
            conn.execute(definition.replace("shared_workspaces", "shared_workspaces_recipient_migration", 1))
            conn.execute("INSERT INTO shared_workspaces_recipient_migration SELECT * FROM shared_workspaces")
            conn.execute("DROP TABLE shared_workspaces")
            conn.execute("ALTER TABLE shared_workspaces_recipient_migration RENAME TO shared_workspaces")
            for (sql,) in objects:
                conn.execute(sql)
            if sequence:
                conn.execute(
                    "UPDATE sqlite_sequence SET seq=MAX(seq, ?) WHERE name='shared_workspaces'", (sequence[0],)
                )
        conn.execute("""
            CREATE TABLE IF NOT EXISTS share_token_recipients (
                recipient_user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                token_id INTEGER NOT NULL REFERENCES share_tokens(id) ON DELETE CASCADE,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (recipient_user_id, token_id)
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_share_token_recipients_token ON share_token_recipients(token_id)")
    except Exception:
        conn.execute("ROLLBACK TO recipient_library_schema")
        raise
    finally:
        conn.execute("RELEASE recipient_library_schema")
