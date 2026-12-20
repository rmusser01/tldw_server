"""Persist and repair immutable Prompt Studio family identities."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.Prompts_DB import InputError


def ensure_lineage_columns(conn: Any, *, postgres: bool) -> None:
    """Install additive family columns before any tenant tries to backfill."""
    if postgres:
        rows = conn.execute(
            "SELECT attname FROM pg_attribute WHERE attrelid = 'prompt_studio_prompts'::regclass AND NOT attisdropped"
        ).fetchall()
        columns = {row[0] for row in rows}
    else:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(prompt_studio_prompts)").fetchall()}
    for column in ("family_uuid", "lineage_error"):
        if column not in columns:
            modifier = "IF NOT EXISTS " if postgres else ""
            conn.execute(f"ALTER TABLE prompt_studio_prompts ADD COLUMN {modifier}{column} TEXT")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_ps_prompt_family ON prompt_studio_prompts(project_id, family_uuid, id)"
    )


def inherited_family(db: Any, conn: Any, project_id: int, parent_id: int) -> str:
    """Require a live same-project parent and hold it until the child is inserted."""
    query = "SELECT family_uuid FROM prompt_studio_prompts WHERE id = ? AND project_id = ? AND deleted = FALSE"
    if db.backend_type == BackendType.POSTGRESQL:
        query += " FOR SHARE"
    parent = db._cursor_exec(conn, query, (parent_id, project_id)).fetchone()
    if not parent or not parent[0]:
        raise InputError("Prompt parent is unavailable or has no verified family.")
    return str(parent[0])


def _backfill_project(db: Any, conn: Any, project_id: int) -> None:
    """Resolve each edge once, including links through archived versions."""
    cursor = db._cursor_exec(
        conn,
        """SELECT p.id, p.uuid, p.parent_version_id, p.family_uuid, p.lineage_error,
                  parent.project_id AS parent_project
           FROM prompt_studio_prompts p LEFT JOIN prompt_studio_prompts parent ON parent.id = p.parent_version_id
           WHERE p.project_id = ?""",
        (project_id,),
    )
    rows = [db._row_to_dict(cursor, row) for row in cursor.fetchall()]
    prompts = {row["id"]: row for row in rows}
    resolved = {
        row["id"]: (row["family_uuid"], row["lineage_error"])
        for row in rows
        if row["family_uuid"] or row["lineage_error"]
    }
    updates = []
    for prompt_id in prompts:
        current = prompt_id
        outcome: tuple[str | None, str | None]
        path: set[int] = set()
        while current not in resolved:
            if current in path:
                outcome = (None, "cycle")
                break
            path.add(current)
            row = prompts[current]
            if row["parent_version_id"] is None:
                try:
                    outcome = (str(UUID(str(row["uuid"]))), None)
                except ValueError:
                    outcome = (None, "invalid_root_uuid")
                break
            if row["parent_project"] != project_id:
                outcome = (None, "missing_parent" if row["parent_project"] is None else "cross_project_parent")
                break
            current = row["parent_version_id"]
        else:
            outcome = resolved[current]
        for member in path:
            resolved[member] = outcome
            updates.append((*outcome, member))

    if updates:
        conn.executemany(
            "UPDATE prompt_studio_prompts SET family_uuid = ?, lineage_error = ? "
            "WHERE id = ? AND family_uuid IS NULL AND lineage_error IS NULL",
            updates,
        )


def lock_repair_projects(db: Any, conn: Any) -> None:
    """Match projects-first RLS installation before a repair opens prompts."""
    if db.backend_type == BackendType.POSTGRESQL:
        conn.execute("LOCK TABLE prompt_studio_projects IN ACCESS SHARE MODE")


def backfill_lineage(db: Any) -> None:
    """Migrate pending components after repairing legacy public identifiers."""
    tenant = getattr(db, "tenant_user_id", None)
    query = "SELECT DISTINCT project_id FROM prompt_studio_prompts WHERE family_uuid IS NULL AND lineage_error IS NULL"
    params: tuple[str, ...] = ()
    if tenant is not None:
        query += " AND project_id IN (SELECT id FROM prompt_studio_projects WHERE user_id = ?)"
        params = (str(tenant),)
    with db._write_lock, db.transaction() as conn:
        lock_repair_projects(db, conn)
        for project in db._cursor_exec(conn, query, params).fetchall():
            _backfill_project(db, conn, project[0])
