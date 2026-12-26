"""SQLite schema upgrades for workspace grants, recipient links and sharing settings."""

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
            _rebuild_shared_workspaces(conn, definition)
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


def _rebuild_shared_workspaces(conn: sqlite3.Connection, definition: str) -> None:
    """Preserve existing identifiers, sequence, local indexes and triggers."""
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


_WORKSPACE_INDEX = """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_shared_workspaces_scope
    ON shared_workspaces(workspace_id, owner_user_id, share_scope_type, share_scope_id)
    WHERE revoked_at IS NULL OR share_scope_type = 'token'
"""
_CONFIG_INDEX = """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_sharing_config_global_key
    ON sharing_config(scope_type, config_key)
    WHERE scope_id IS NULL
"""
SHARING_CATALOG_SQL = """
    SELECT name, sql FROM sqlite_master
    WHERE (type='table' AND name IN (
        'shared_workspaces', 'share_tokens', 'share_token_recipients', 'share_audit_log', 'sharing_config'
    )) OR (type='index' AND name IN ('uq_shared_workspaces_scope', 'uq_sharing_config_global_key'))
"""
_LEGACY_SCOPE = "UNIQUE(workspace_id, owner_user_id, share_scope_type, share_scope_id)"


def _index_sql(sql: str) -> str:
    """SQLite omits IF NOT EXISTS when saving the index definition."""
    return "".join(sql.replace("IF NOT EXISTS", "").split())


def validate_sqlite_sharing_schema(catalog: dict[str, str]) -> None:
    """Check the sharing tables and partial keys used for writes at startup."""
    tables = {"shared_workspaces", "share_tokens", "share_token_recipients", "share_audit_log", "sharing_config"}
    missing = tables - catalog.keys()
    if missing:
        raise RuntimeError(f"Sharing tables are missing. Run AuthNZ migrations. Missing: {sorted(missing)}")
    for name, sql in (("uq_shared_workspaces_scope", _WORKSPACE_INDEX), ("uq_sharing_config_global_key", _CONFIG_INDEX)):
        if _index_sql(catalog.get(name, "")) != _index_sql(sql):
            raise RuntimeError(f"Missing or invalid sharing index {name}. Run AuthNZ migrations.")
    if _LEGACY_SCOPE in catalog["shared_workspaces"]:
        raise RuntimeError("Legacy sharing constraint prevents regrants. Run AuthNZ migrations.")


def migrate_sharing_keys(conn: sqlite3.Connection) -> None:
    """Use one NULL-scope setting and one live grant per scope in migration 114."""
    catalog = dict(conn.execute(SHARING_CATALOG_SQL))
    definition = catalog.get("shared_workspaces")
    if definition:
        if _LEGACY_SCOPE in definition:
            # The inline UNIQUE in migrations 077 and 111 cannot be dropped directly.
            before, _, after = definition.partition(_LEGACY_SCOPE)
            if not before.rstrip().endswith(","):
                raise RuntimeError("Unrecognized SQLite workspace share constraint")
            _rebuild_shared_workspaces(conn, before.rstrip()[:-1] + after)
        conn.execute(_WORKSPACE_INDEX)
    if "sharing_config" in catalog:
        conn.execute("""
            DELETE FROM sharing_config WHERE id IN (
                SELECT id FROM (
                    SELECT id, ROW_NUMBER() OVER (
                        PARTITION BY scope_type, config_key
                        ORDER BY julianday(updated_at) DESC, id DESC
                    ) AS position
                    FROM sharing_config WHERE scope_id IS NULL
                ) WHERE position > 1
            )
        """)
        conn.execute(_CONFIG_INDEX)
