"""Offline inspection and retention for explicitly selected evaluation SQLite stores."""

import sqlite3
import stat
from contextlib import closing
from pathlib import Path


def has_evaluation_accounting(db_path: Path, user_id: str) -> bool:
    """Require a persisted owner entitlement or usage row before CLI accounting operations."""
    try:
        mode = db_path.stat().st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(mode):
        raise ValueError("Expected an evaluation database file")
    with closing(sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ('user_rate_limits', 'daily_usage')"
            )
        }
        if (
            "user_rate_limits" in tables
            and conn.execute("SELECT 1 FROM user_rate_limits WHERE user_id = ?", (user_id,)).fetchone()
        ):
            return True
        return (
            "daily_usage" in tables
            and conn.execute("SELECT 1 FROM daily_usage WHERE user_id = ? LIMIT 1", (user_id,)).fetchone() is not None
        )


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


def _sqlite_table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def evaluation_rate_limit_status(db_path: Path) -> dict[str, str | int]:
    """Inspect rate-limit storage read-only without DDL, writes, or AuthNZ calls."""
    path = db_path.resolve()
    try:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
            has_limits = _sqlite_table_exists(conn, "user_rate_limits")
            has_usage = _sqlite_table_exists(conn, "daily_usage")
            if not has_limits and not has_usage:
                return {"status": "not_configured", "message": "Rate limit tables not initialized"}
            configured_users = 0
            if has_limits:
                row = conn.execute("SELECT COUNT(*) FROM user_rate_limits").fetchone()
                configured_users = int(row[0]) if row else 0
            if has_usage:
                conn.execute("SELECT COUNT(*) FROM daily_usage").fetchone()
            return {
                "status": "ok",
                "configured_users": configured_users,
                "message": "Rate limit storage readable",
            }
    except sqlite3.Error as exc:
        return {"status": "error", "error": str(exc)}


def evaluation_webhook_status(db_path: Path) -> dict[str, str | int]:
    """Inspect webhook registrations read-only across all users without DDL or delivery."""
    path = db_path.resolve()
    try:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
            if not _sqlite_table_exists(conn, "webhook_registrations"):
                return {
                    "status": "not_configured",
                    "registrations": 0,
                    "message": "Webhook registration table not initialized",
                }
            row = conn.execute("SELECT COUNT(*) FROM webhook_registrations").fetchone()
            count = int(row[0]) if row else 0
            return {
                "status": "ok" if count > 0 else "not_configured",
                "registrations": count,
                "message": "Registration storage readable. Delivery not tested.",
            }
    except sqlite3.Error as exc:
        return {"status": "error", "error": str(exc)}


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
