"""Scoped volume provisioning and ordered Sandbox schema upgrades."""

from __future__ import annotations

from typing import Any

_SCOPE_INDEX = """
CREATE UNIQUE INDEX idx_workspace_volumes_idempotency
ON workspace_volumes(workspace_id, user_id, idempotency_key)
WHERE idempotency_key IS NOT NULL
"""


def lock_postgres_schema(cursor: Any) -> None:
    """Serialize first startup as well as upgrades until the caller commits."""
    cursor.execute("SELECT pg_advisory_xact_lock(hashtext('tldw_sandbox_schema'))")


def _current_index(cursor: Any, *, postgres: bool) -> bool:
    """Recognize a current pre-migration index without rebuilding it."""
    if postgres:
        cursor.execute(
            """
            SELECT i.indisunique AND i.indisvalid AND i.indnkeyatts = 3
               AND pg_get_indexdef(i.indexrelid, 1, true) = 'workspace_id'
               AND pg_get_indexdef(i.indexrelid, 2, true) = 'user_id'
               AND pg_get_indexdef(i.indexrelid, 3, true) = 'idempotency_key'
               AND pg_get_expr(i.indpred, i.indrelid) = '(idempotency_key IS NOT NULL)' AS current_scope
            FROM pg_index i
            WHERE i.indrelid = 'workspace_volumes'::regclass
              AND i.indexrelid = to_regclass('idx_workspace_volumes_idempotency')
            """
        )
        row = cursor.fetchone()
        return bool(row and row["current_scope"])
    cursor.execute(
        "SELECT sql FROM sqlite_master WHERE type='index' AND tbl_name='workspace_volumes' "
        "AND name='idx_workspace_volumes_idempotency'"
    )
    row = cursor.fetchone()
    return bool(row and "".join(row[0].lower().split()) == "".join(_SCOPE_INDEX.lower().split()))


def migrate_volume_scope(cursor: Any, *, postgres: bool) -> None:
    """Install scope v1 once, after column backfills and under the store's schema lock."""
    cursor.execute("CREATE TABLE IF NOT EXISTS sandbox_schema_migrations (version TEXT PRIMARY KEY)")
    cursor.execute("SELECT 1 FROM sandbox_schema_migrations WHERE version='workspace_volume_scope_v1'")
    if cursor.fetchone():
        return
    if not _current_index(cursor, postgres=postgres):
        cursor.execute("DROP INDEX IF EXISTS idx_workspace_volumes_idempotency")
        cursor.execute(_SCOPE_INDEX)
    cursor.execute("INSERT INTO sandbox_schema_migrations(version) VALUES ('workspace_volume_scope_v1')")


def provision_volume(cursor: Any, values: tuple[Any, ...], *, postgres: bool) -> Any:
    """Claim a scoped key or return its owner without rewriting the owner's lifecycle state."""
    statement = """
        INSERT INTO workspace_volumes(
            id, workspace_id, user_id, state, root_id, runtime, display_name, mount_path,
            diagnostics, idempotency_key, idempotency_fingerprint, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(workspace_id, user_id, idempotency_key)
        WHERE idempotency_key IS NOT NULL DO NOTHING
    """
    cursor.execute(statement.replace("?", "%s") if postgres else statement, values)
    # A fresh statement sees a competing insert that won while PostgreSQL waited.
    lookup = "SELECT * FROM workspace_volumes WHERE workspace_id=? AND user_id=? AND idempotency_key=?"
    cursor.execute(lookup.replace("?", "%s") if postgres else lookup, (values[1], values[2], values[9]))
    row = cursor.fetchone()
    if row is None:
        raise RuntimeError("Workspace volume key has no owner after provisioning")
    return row
