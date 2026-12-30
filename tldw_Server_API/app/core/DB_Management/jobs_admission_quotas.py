"""Quota queries on the transaction already locked by Jobs admission."""

from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core.DB_Management.jobs_exception_policy import _JOB_NONCRITICAL_EXCEPTIONS
from tldw_Server_API.app.core.exceptions import DailyJobQuotaCheckError


def count_daily_job_admissions(
    executor: Any, *, domain: str, owner_user_id: str, sqlite_created_at: str | None = None
) -> int:
    """Use the same UTC day as the insert (PostgreSQL NOW() or SQLite's bound timestamp)."""
    try:
        if sqlite_created_at is not None:
            row = executor.execute(
                "SELECT COUNT(*) FROM jobs WHERE domain=? AND owner_user_id=? "
                "AND created_at >= datetime(?, 'start of day') AND created_at < datetime(?, 'start of day', '+1 day')",
                (domain, owner_user_id, sqlite_created_at, sqlite_created_at),
            ).fetchone()
            return int(row[0])
        executor.execute(
            "SELECT COUNT(*) AS c FROM jobs WHERE domain=%s AND owner_user_id=%s "
            "AND created_at >= date_trunc('day', NOW(), 'UTC') "
            "AND created_at < date_trunc('day', NOW(), 'UTC') + interval '24 hours'",
            (domain, owner_user_id),
        )
        return int(executor.fetchone()["c"])
    except _JOB_NONCRITICAL_EXCEPTIONS as exc:
        raise DailyJobQuotaCheckError("Daily admission count unavailable") from exc
