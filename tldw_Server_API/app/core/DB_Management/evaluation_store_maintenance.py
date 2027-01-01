"""Offline inspection and retention for explicitly selected evaluation SQLite stores."""

import sqlite3
from contextlib import closing
from pathlib import Path


def evaluation_store_status(db_path: Path) -> dict[str, str | int]:
    """Report the selected file's health and connection counts at the time of the CLI probe."""
    path = db_path.resolve()
    report: dict[str, str | int] = {
        "database_path": str(path),
        "connection_health": "unhealthy",
        "metrics_source": "CLI read-only connection during the probe",
        "total_connections": 0,
        "active_connections": 0,
        "idle_connections": 0,
        "checkout_count": 0,
        "connection_errors": 0,
    }
    try:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
            report.update(total_connections=1, active_connections=1, checkout_count=1)
            conn.execute("SELECT id FROM evaluations LIMIT 0")
            conn.execute("SELECT id FROM evaluation_runs LIMIT 0")
            report["connection_health"] = "healthy"
    except sqlite3.Error as exc:
        report.update(connection_errors=1, error=str(exc))
    return report


def clean_evaluation_audit_events(db_path: Path, days: int, *, dry_run: bool) -> int:
    """Preview or commit retention in the evaluation store without creating or migrating it."""
    if days < 1:
        raise ValueError("The retention window must be at least one day")
    mode = "ro" if dry_run else "rw"
    with closing(sqlite3.connect(f"{db_path.resolve().as_uri()}?mode={mode}", uri=True)) as conn, conn:
        conn.execute("BEGIN" if dry_run else "BEGIN IMMEDIATE")
        # Older evaluation audit files can stand alone. The unified audit table has a different schema.
        conn.execute("SELECT id, action, outcome FROM audit_events LIMIT 0")
        statement = "SELECT COUNT(*) FROM audit_events" if dry_run else "DELETE FROM audit_events"
        statement += " WHERE julianday(timestamp) < julianday('now', ?)"
        result = conn.execute(statement, (f"-{days} days",))
        return result.fetchone()[0] if dry_run else result.rowcount
