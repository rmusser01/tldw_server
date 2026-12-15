"""Owner-local admission state for Chatbook jobs and synchronous operations."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from .chacha.operation_scope import chacha_operation

if TYPE_CHECKING:
    from .ChaChaNotes_DB import CharactersRAGDB

LEASE_SECONDS = 120
RENEW_SECONDS = 30


def utc_day() -> str:
    """Use one UTC day throughout an admission, including a later enqueue refund."""
    return datetime.now(timezone.utc).date().isoformat()


def initialize(db: CharactersRAGDB, owner: str) -> None:
    """Seed surviving pre-upgrade jobs once, before history can be deleted."""
    db.execute_query("""CREATE TABLE IF NOT EXISTS chatbook_daily_usage (
            user_id TEXT PRIMARY KEY, usage_day TEXT NOT NULL,
            exports BIGINT NOT NULL, imports BIGINT NOT NULL
        )""")
    db.execute_query("""CREATE TABLE IF NOT EXISTS chatbook_sync_leases (
            user_id TEXT NOT NULL, lease_id TEXT NOT NULL, expires_at DOUBLE PRECISION NOT NULL,
            PRIMARY KEY (user_id, lease_id)
        )""")
    db.execute_query("""CREATE TABLE IF NOT EXISTS chatbook_dispatches (
            user_id TEXT NOT NULL, job_id TEXT NOT NULL, source_uuid TEXT NOT NULL,
            operation TEXT NOT NULL, usage_day TEXT NOT NULL, check_after DOUBLE PRECISION NOT NULL,
            PRIMARY KEY (user_id, job_id)
        )""")
    today = utc_day()
    db.execute_query(
        """INSERT INTO chatbook_daily_usage (user_id, usage_day, exports, imports)
           SELECT ?, ?,
              (SELECT COUNT(*) FROM export_jobs WHERE user_id = ? AND created_at >= ?),
              (SELECT COUNT(*) FROM import_jobs WHERE user_id = ? AND created_at >= ?)
           WHERE NOT EXISTS (SELECT 1 FROM chatbook_daily_usage WHERE user_id = ?)
           ON CONFLICT (user_id) DO NOTHING""",
        (owner, today, owner, today, owner, today, owner),
    )


def start_day(db: CharactersRAGDB, owner: str) -> str:
    """Rotate counters under the same transaction lock as the quota decision."""
    day = utc_day()
    db.execute_query(
        "UPDATE chatbook_daily_usage SET usage_day = ?, exports = 0, imports = 0 "
        "WHERE user_id = ? AND usage_day <> ?",
        (day, owner, day),
    )
    db.execute_query("DELETE FROM chatbook_sync_leases WHERE user_id = ? AND expires_at <= ?", (owner, time.time()))
    return day


def daily_count(db: CharactersRAGDB, owner: str, operation: str) -> Any:
    """Read the selected counter after start_day has aligned it with the admission."""
    return db.execute_query(
        "SELECT CASE WHEN ? = 'export' THEN exports ELSE imports END AS c "
        "FROM chatbook_daily_usage WHERE user_id = ?",
        (operation, owner),
    )


def active_count(db: CharactersRAGDB, owner: str) -> Any:
    """Count durable queued/running jobs and live synchronous work in one snapshot."""
    return db.execute_query(
        """SELECT
           (SELECT COUNT(*) FROM export_jobs WHERE user_id = ? AND status IN ('pending', 'in_progress')) +
           (SELECT COUNT(*) FROM import_jobs WHERE user_id = ? AND status IN ('pending', 'validating', 'in_progress')) +
           (SELECT COUNT(*) FROM chatbook_sync_leases WHERE user_id = ? AND expires_at > ?) AS c""",
        (owner, owner, owner, time.time()),
    )


def record(db: CharactersRAGDB, owner: str, operation: str, day: str, *, refund: bool = False) -> None:
    """Charge admission or undo a failed dispatch without touching a later day's usage."""
    delta = -1 if refund else 1
    db.execute_query(
        "UPDATE chatbook_daily_usage SET exports = exports + ?, imports = imports + ? "
        "WHERE user_id = ? AND usage_day = ?",
        (delta if operation == "export" else 0, delta if operation == "import" else 0, owner, day),
    )


def hold(db: CharactersRAGDB, owner: str, lease_id: str) -> None:
    """Reserve a synchronous slot inside the admission transaction."""
    db.execute_query(
        "INSERT INTO chatbook_sync_leases (user_id, lease_id, expires_at) VALUES (?, ?, ?)",
        (owner, lease_id, time.time() + LEASE_SECONDS),
    )


def renew(db: CharactersRAGDB, owner: str, lease_id: str) -> None:
    """Keep a long operation alive without sharing its import or export transaction."""
    with chacha_operation(independent=True):
        db.execute_query(
            "UPDATE chatbook_sync_leases SET expires_at = ? WHERE user_id = ? AND lease_id = ?",
            (time.time() + LEASE_SECONDS, owner, lease_id),
            commit=True,
        )


def release(db: CharactersRAGDB, owner: str, lease_id: str) -> None:
    """Release only the caller's slot, even if it expired and another worker was admitted."""
    db.execute_query(
        "DELETE FROM chatbook_sync_leases WHERE user_id = ? AND lease_id = ?", (owner, lease_id), commit=True
    )


def dispatch_started(db: CharactersRAGDB, owner: str, job_id: str, source: str, operation: str, day: str) -> None:
    """Track the interval between committing local admission and confirming publication."""
    db.execute_query(
        "INSERT INTO chatbook_dispatches (user_id, job_id, source_uuid, operation, usage_day, check_after) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (owner, job_id, source, operation, day, time.time() + LEASE_SECONDS),
    )


def unconfirmed(db: CharactersRAGDB, owner: str) -> Any:
    """Read a bounded batch of interrupted submissions for one owner."""
    return db.execute_query(
        "SELECT job_id, source_uuid, operation, usage_day FROM chatbook_dispatches "
        "WHERE user_id = ? AND check_after <= ? ORDER BY check_after, job_id LIMIT 100",
        (owner, time.time()),
    )


def acknowledge(db: CharactersRAGDB, owner: str, job_id: str) -> None:
    """Keep the durable job as the active slot once Jobs owns the work."""
    db.execute_query("DELETE FROM chatbook_dispatches WHERE user_id = ? AND job_id = ?", (owner, job_id), commit=True)


def fail_dispatch(db: CharactersRAGDB, owner: str, job_id: str, operation: str, day: str, message: str) -> bool:
    """Refund a pending reservation at most once. Never rewrite work a worker already claimed."""
    if operation == "export":
        query = (
            "UPDATE export_jobs SET status = 'failed', completed_at = ?, error_message = ? "
            "WHERE user_id = ? AND job_id = ? AND status = 'pending'"
        )
    else:
        query = (
            "UPDATE import_jobs SET status = 'failed', completed_at = ?, error_message = ? "
            "WHERE user_id = ? AND job_id = ? AND status = 'pending'"
        )
    now = datetime.now(timezone.utc).isoformat(sep=" ")
    with db.transaction():
        receipt = db.execute_query("DELETE FROM chatbook_dispatches WHERE user_id = ? AND job_id = ?", (owner, job_id))
        if receipt.rowcount == 1 and db.execute_query(query, (now, message, owner, job_id)).rowcount == 1:
            record(db, owner, operation, day, refund=True)
            return True
        return False
