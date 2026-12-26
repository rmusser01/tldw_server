"""Read only active jobs whose enabled policy thresholds have been crossed."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc, utc_iso_sort_key

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Jobs.manager import JobManager


# Keep the policies on the outside of SQLite's join, so an empty policy
# set does no job work. PostgreSQL can choose its own join order.
_MATCHING_JOBS = """
    SELECT j.id, j.domain, j.queue, j.job_type, j.status,
           j.created_at, j.acquired_at, j.started_at,
           p.max_queue_latency_seconds, p.max_duration_seconds
    FROM job_sla_policies p CROSS JOIN jobs j
    WHERE p.enabled = TRUE AND j.status IN ('queued', 'processing')
      AND j.domain = p.domain AND j.queue = p.queue AND j.job_type = p.job_type
      AND p.domain = COALESCE(%s, p.domain)
      AND p.queue = COALESCE(%s, p.queue)
      AND p.job_type = COALESCE(%s, p.job_type)
"""
_ORDER = " ORDER BY j.created_at, j.id"
_POSTGRES = (
    _MATCHING_JOBS
    + """
    AND (
        (p.max_queue_latency_seconds IS NOT NULL AND j.created_at IS NOT NULL AND
         GREATEST(0, EXTRACT(EPOCH FROM (
             CASE WHEN j.status = 'queued' THEN %s ELSE COALESCE(j.acquired_at, j.created_at) END
             - j.created_at
         ))) > p.max_queue_latency_seconds)
        OR
        (p.max_duration_seconds IS NOT NULL AND j.status = 'processing' AND
         COALESCE(j.started_at, j.acquired_at) IS NOT NULL AND
         GREATEST(0, EXTRACT(EPOCH FROM (%s - COALESCE(j.started_at, j.acquired_at)))) > p.max_duration_seconds)
    )
"""
    + _ORDER
)
_SQLITE_ORDER = " ORDER BY sla_utc_sort(j.created_at) NULLS LAST, j.id"
_SQLITE = (
    _MATCHING_JOBS.replace("%s", "?")
    + """
    AND (
        (p.max_queue_latency_seconds IS NOT NULL AND
         sla_elapsed(j.created_at, CASE WHEN j.status = 'queued' THEN ? ELSE j.acquired_at END)
             > p.max_queue_latency_seconds)
        OR
        (p.max_duration_seconds IS NOT NULL AND j.status = 'processing' AND
         COALESCE(sla_elapsed(j.started_at, ?), sla_elapsed(j.acquired_at, ?)) > p.max_duration_seconds)
    )
"""
    + _SQLITE_ORDER
)


def _sqlite_elapsed(start: str | None, end: str | None) -> float | None:
    """Keep UTC offsets and microseconds that SQLite's date functions would round."""
    beginning = parse_iso_utc(start)
    if beginning is None:
        return None
    finish = parse_iso_utc(end)
    return max(0.0, (finish - beginning).total_seconds()) if finish else 0.0


def list_sla_breach_candidates(
    manager: JobManager,
    *,
    now: datetime,
    domain: str | None,
    queue: str | None,
    job_type: str | None,
) -> list[dict[str, Any]]:
    """Join enabled policies and active jobs at the report's single clock instant."""
    now_utc = parse_iso_utc(now)
    if now_utc is None:
        raise ValueError("now must be a valid datetime")
    filters = (domain or None, queue or None, job_type or None)
    with closing(manager._connect()) as conn:
        if manager.backend == "postgres":
            with manager._pg_transaction(conn), manager._pg_cursor(conn) as cursor:
                cursor.execute(_POSTGRES, (*filters, now_utc, now_utc))
                return [dict(row) for row in cursor]
        conn.create_function("sla_elapsed", 2, _sqlite_elapsed, deterministic=True)
        conn.create_function("sla_utc_sort", 1, utc_iso_sort_key, deterministic=True)
        instant = now_utc.isoformat()
        return [dict(row) for row in conn.execute(_SQLITE, (*filters, instant, instant, instant))]
