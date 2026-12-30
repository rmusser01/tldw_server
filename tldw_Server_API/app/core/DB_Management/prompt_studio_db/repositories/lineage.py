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
    query = (
        "SELECT family_uuid FROM prompt_studio_prompts "
        "WHERE id = ? AND project_id = ? AND deleted = FALSE AND lineage_error IS NULL"
    )
    if db.backend_type == BackendType.POSTGRESQL:
        query += " FOR SHARE"
    parent = db._cursor_exec(conn, query, (parent_id, project_id)).fetchone()
    if not parent or not parent[0]:
        raise InputError("Prompt parent is unavailable or has no verified family.")
    return str(parent[0])


def history_families(db: Any, conn: Any, project_id: int, family: str | None) -> tuple[str, ...]:
    """Expand only an unambiguous run of legacy, unlinked versions.

    Old rows with no parent were each assigned their own root UUID. A run
    must start at one and have no gaps. A revert from an older anchor creates
    a descendant after the run. A preexisting or overlapping branch instead
    makes that root ambiguous. Keep reviewed-case family identities intact.
    """
    if not family:
        raise InputError("Prompt has no verified family.")
    rows = db._cursor_exec(
        conn,
        """
        SELECT peer.family_uuid, peer.version_number, peer.uuid, peer.lineage_error,
               peer.id, MIN(child.id) AS first_child_id, MIN(child.version_number) AS lowest_child_version
        FROM prompt_studio_prompts root
        JOIN prompt_studio_prompts peer ON peer.project_id = root.project_id AND peer.name = root.name
        LEFT JOIN prompt_studio_prompts child ON child.project_id = peer.project_id
          AND child.family_uuid = peer.family_uuid AND child.id <> peer.id
        WHERE root.project_id = ? AND root.family_uuid = ? AND root.parent_version_id IS NULL
          AND REPLACE(LOWER(root.uuid), '-', '') = REPLACE(LOWER(root.family_uuid), '-', '')
          AND peer.parent_version_id IS NULL
        GROUP BY peer.id, peer.family_uuid, peer.version_number, peer.uuid, peer.lineage_error
        ORDER BY peer.version_number
        """,
        (project_id, family),
    ).fetchall()
    if len(rows) < 2:
        return (family,)
    last_root_id = max(row[4] for row in rows)
    for number, row in enumerate(rows, start=1):
        identity, version, prompt_uuid, error, _, first_child_id, lowest_child_version = row
        # A hard-deleted ancestor can leave an unlinked descendant. Its own
        # UUID differs from the preserved family and it is not a legacy root.
        if (
            version != number
            or not identity
            or error
            or str(identity).replace("-", "").lower() != str(prompt_uuid).replace("-", "").lower()
            or (
                first_child_id is not None
                and (first_child_id <= last_root_id or lowest_child_version <= len(rows))
            )
        ):
            return (family,)
    return tuple(str(row[0]) for row in rows)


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
