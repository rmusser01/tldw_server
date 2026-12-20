"""Read VZ repair candidates and delete only controls still safe to remove."""

from __future__ import annotations

import sqlite3
from typing import Any


def list_vz_session_controls_with_activity(connection: Any) -> list[dict[str, Any]]:
    """Read controls and active counts in one statement without an ID parameter limit."""
    rows = connection.execute(
        """
        SELECT control.id, control.vm_id, control.template_id, COUNT(run.id) AS active_runs
        FROM sandbox_vz_sessions AS control
        LEFT JOIN sandbox_runs AS run ON run.session_id = control.id
          AND run.phase IN ('queued', 'starting', 'running')
        GROUP BY control.id, control.vm_id, control.template_id
        ORDER BY control.id
        """
    )
    return [dict(row) for row in rows]


def delete_idle_vz_control_sqlite(connection: sqlite3.Connection, session_id: str, vm_id: str) -> bool | None:
    """Exclude competing writers across the activity check and conditional deletion."""
    connection.execute("BEGIN IMMEDIATE")
    active = connection.execute(
        "SELECT 1 FROM sandbox_runs WHERE session_id = ? AND phase IN ('queued', 'starting', 'running') LIMIT 1",
        (session_id,),
    ).fetchone()
    if active:
        return None
    cursor = connection.execute("DELETE FROM sandbox_vz_sessions WHERE id = ? AND vm_id = ?", (session_id, vm_id))
    return cursor.rowcount > 0


def delete_idle_vz_control_postgres(connection: Any, session_id: str, vm_id: str) -> bool | None:
    """Check active runs and conditionally delete the observed VM in one statement."""
    result = connection.execute(
        """
        WITH active AS (
            SELECT 1 FROM sandbox_runs
            WHERE session_id = %s AND phase IN ('queued', 'starting', 'running')
            LIMIT 1
        ), removed AS (
            DELETE FROM sandbox_vz_sessions
            WHERE id = %s AND vm_id = %s AND NOT EXISTS (SELECT 1 FROM active)
            RETURNING id
        )
        SELECT EXISTS (SELECT 1 FROM active) AS busy, EXISTS (SELECT 1 FROM removed) AS deleted
        """,
        (session_id, session_id, vm_id),
    ).fetchone()
    return None if result["busy"] else result["deleted"]
