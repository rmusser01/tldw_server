"""Read-only aggregate queries over one (domain, queue[, owner]) slice of the jobs table.

Owns the SQL and connection handling behind ``core/Jobs/queue_stats.py``; that module
turns the raw values returned here into typed numbers. Both backends are supported: the
dialect differs only in placeholders and time arithmetic, and every caller-supplied value
(including the lease warning window) is bound as a parameter.
"""

from __future__ import annotations

import contextlib
import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Jobs.manager import JobManager


class JobsQueueStatsRepository:
    """Aggregate reads over the ``jobs`` table through a JobManager's connection.

    Rows are returned as plain dicts (both the SQLite ``Row`` and psycopg ``dict_row``
    shapes convert losslessly); values are passed through unconverted so the caller
    decides how to treat NULLs and unexpected types.
    """

    def __init__(self, jm: JobManager) -> None:
        """Bind the repository to ``jm``, whose backend and connection helpers it uses."""
        self._jm = jm

    @property
    def _pg(self) -> bool:
        return self._jm.backend == "postgres"

    def _filters(self, domain: str, queue: str, owner_user_id: str | None) -> tuple[str, list[Any]]:
        token = "%s" if self._pg else "?"
        clauses = [f"domain = {token}", f"queue = {token}"]
        params: list[Any] = [domain, queue]
        if owner_user_id is not None:
            clauses.append(f"owner_user_id = {token}")
            params.append(owner_user_id)
        return " AND ".join(clauses), params

    def _fetch_all(self, sql: str, params: list[Any]) -> list[dict[str, Any]]:
        conn = self._jm._connect()
        try:
            if self._pg:
                with self._jm._pg_cursor(conn) as cur:
                    cur.execute(sql, params)
                    return [dict(row) for row in cur.fetchall() or []]
            return [dict(row) for row in conn.execute(sql, params).fetchall() or []]
        finally:
            with contextlib.suppress(Exception):
                conn.close()

    def _fetch_one(self, sql: str, params: list[Any]) -> dict[str, Any]:
        rows = self._fetch_all(sql, params)
        return rows[0] if rows else {}

    def count_processing_for_owners(self, *, domain: str, owner_user_ids: set[str]) -> int:
        """Count processing jobs across queues, bounded below SQLite's bind limit."""
        owners = list(owner_user_ids)
        token = "%s" if self._pg else "?"
        total = 0
        for start in range(0, len(owners), 500):
            batch = owners[start:start + 500]
            bindings = ", ".join([token] * len(batch))
            # Only driver placeholders are interpolated. All inputs are bound.
            sql = (
                f"SELECT COUNT(*) AS active FROM jobs WHERE domain = {token} "  # nosec B608
                f"AND status = 'processing' AND owner_user_id IN ({bindings})"
            )
            total += int(self._fetch_one(sql, [domain, *batch])["active"])
        return total

    def count_live_claims(self, claims: set[tuple[int, str]]) -> int:
        """Count exact local job and lease pairs that are still live on the database clock."""
        if not claims:
            return 0
        ids = list({job_id for job_id, _ in claims})
        if self._pg:
            rows = self._fetch_all(
                """SELECT id, lease_id FROM jobs
                   WHERE id = ANY(%s) AND status = 'processing' AND leased_until > clock_timestamp()""",
                [ids],
            )
        else:
            rows = self._fetch_all(
                """SELECT id, lease_id FROM jobs
                   WHERE id IN (SELECT value FROM json_each(?)) AND status = 'processing'
                     AND julianday(leased_until) > julianday('now')""",
                [json.dumps(ids)],
            )
        return sum((row["id"], row["lease_id"]) in claims for row in rows)

    def daily_throughput(
        self, *, domain: str | None, queue: str | None, job_type: str | None,
    ) -> dict[str, Any]:
        """Count distinct completed jobs in the last 24 hours across live and archive records."""
        if self._pg:
            window = "completed_at BETWEEN CURRENT_TIMESTAMP - INTERVAL '24 hours' AND CURRENT_TIMESTAMP"
            duration = "EXTRACT(EPOCH FROM (completed_at - started_at))"
            placeholder = "%s"
        else:
            window = "julianday(completed_at) BETWEEN julianday('now', '-24 hours') AND julianday('now')"
            duration = "(julianday(completed_at) - julianday(started_at)) * 86400.0"
            placeholder = "?"
        conditions = ["status = 'completed'", window]
        params = []
        for column, value in (("domain", domain), ("queue", queue), ("job_type", job_type)):
            if value is not None:
                conditions.append(f"{column} = {placeholder}")
                params.append(value)
        where = " AND ".join(conditions)
        # A job may be present in both tables, or have multiple archive snapshots.
        # SQL fragments below are fixed. Filter values are bound for both tables.
        sql = f"""WITH completions AS (
            SELECT id, uuid, started_at, completed_at FROM jobs WHERE {where}
            UNION ALL
            SELECT id, uuid, started_at, completed_at FROM jobs_archive WHERE {where}
        ), ranked AS (
            SELECT {duration} AS seconds,
                   ROW_NUMBER() OVER (PARTITION BY id, uuid ORDER BY completed_at DESC,
                       CASE WHEN started_at IS NULL THEN 1 ELSE 0 END, started_at DESC) AS position
            FROM completions
        )
        SELECT COUNT(*) AS completed, AVG(CASE WHEN seconds >= 0 THEN seconds END) AS average_processing_seconds
        FROM ranked WHERE position = 1"""  # nosec B608
        return self._fetch_one(sql, params + params)

    def count_by_status(self, *, domain: str, queue: str, owner_user_id: str | None) -> list[dict[str, Any]]:
        """Count jobs per status.

        Returns:
            One ``{"status", "c"}`` row per status present in the slice.
        """
        where_sql, params = self._filters(domain, queue, owner_user_id)
        sql = f"SELECT status, COUNT(*) AS c FROM jobs WHERE {where_sql} GROUP BY status"  # nosec B608
        return self._fetch_all(sql, params)

    def count_by_type_and_status(
        self, *, domain: str, queue: str, owner_user_id: str | None
    ) -> list[dict[str, Any]]:
        """Count jobs per (job_type, status).

        Returns:
            One ``{"job_type", "status", "c"}`` row per pair present in the slice.
        """
        where_sql, params = self._filters(domain, queue, owner_user_id)
        sql = (
            "SELECT job_type, status, COUNT(*) AS c FROM jobs "  # nosec B608
            f"WHERE {where_sql} GROUP BY job_type, status"
        )
        return self._fetch_all(sql, params)

    def queued_owners_for_types(self, *, domain: str, queue: str, job_types: tuple[str, ...]) -> list[Any]:
        """Sample owners in claim order after excluding jobs handled by other workers."""
        if not job_types:
            return []
        where, params = self._filters(domain, queue, None)
        placeholders = ", ".join(["%s" if self._pg else "?"] * len(job_types))
        rows = self._fetch_all(
            f"SELECT owner_user_id FROM jobs WHERE {where} AND status='queued' "  # nosec B608 - bound values
            f"AND owner_user_id IS NOT NULL AND job_type IN ({placeholders}) "
            "ORDER BY priority ASC, COALESCE(available_at, created_at) ASC, created_at ASC LIMIT 50",
            [*params, *job_types],
        )
        return [row["owner_user_id"] for row in rows]

    def avg_processing_seconds(self, *, domain: str, queue: str, owner_user_id: str | None) -> Any:
        """Average ``completed_at - started_at`` in seconds over completed jobs.

        Returns:
            The raw aggregate, or None when no completed job has both timestamps.
        """
        where_sql, params = self._filters(domain, queue, owner_user_id)
        if self._pg:
            expr = "AVG(EXTRACT(EPOCH FROM (completed_at - started_at)))"
        else:
            expr = "AVG((julianday(completed_at) - julianday(started_at)) * 86400.0)"
        sql = (
            f"SELECT {expr} AS avg_seconds FROM jobs WHERE {where_sql} "  # nosec B608
            "AND status = 'completed' AND started_at IS NOT NULL AND completed_at IS NOT NULL"
        )
        return self._fetch_one(sql, params).get("avg_seconds")

    def success_rate(self, *, domain: str, queue: str, owner_user_id: str | None) -> Any:
        """Percentage of finished (completed or failed) jobs that completed.

        Returns:
            The raw aggregate, or None when no job has finished.
        """
        where_sql, params = self._filters(domain, queue, owner_user_id)
        if self._pg:
            ratio = (
                "COUNT(*) FILTER (WHERE status = 'completed') * 100.0 / "
                "NULLIF(COUNT(*) FILTER (WHERE status IN ('completed', 'failed')), 0)"
            )
        else:
            ratio = (
                "SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) * 100.0 / "
                "NULLIF(SUM(CASE WHEN status IN ('completed', 'failed') THEN 1 ELSE 0 END), 0)"
            )
        sql = (
            f"SELECT {ratio} AS success_rate FROM jobs "  # nosec B608
            f"WHERE {where_sql} AND status IN ('completed', 'failed')"
        )
        return self._fetch_one(sql, params).get("success_rate")

    def lease_counts(self, *, domain: str, queue: str, owner_user_id: str | None, warn_seconds: int) -> dict[str, Any]:
        """Count processing jobs by lease health.

        Args:
            warn_seconds: A lease ending within this many seconds counts as expiring soon.
                Bound as a parameter, never interpolated.

        Returns:
            Raw ``active``, ``expiring_soon`` and ``stale_processing`` aggregates
            (SQLite yields None for an empty slice).
        """
        where_sql, params = self._filters(domain, queue, owner_user_id)
        columns, warn_param = self._lease_columns(warn_seconds)
        sql = f"SELECT {columns} FROM jobs WHERE {where_sql}"  # nosec B608
        return self._fetch_one(sql, [warn_param, *params])

    def _lease_columns(self, warn_seconds: int) -> tuple[str, int | str]:
        """Return the three lease aggregates and their bound warning interval."""
        if self._pg:
            now = "NOW()"
            warn_until = "NOW() + (CAST(%s AS INTEGER) * INTERVAL '1 second')"
            warn_param: Any = int(warn_seconds)
            count = "COUNT(*) FILTER (WHERE {})"
        else:
            now = "DATETIME('now')"
            warn_until = "DATETIME('now', ?)"
            warn_param = f"+{int(warn_seconds)} seconds"
            count = "SUM(CASE WHEN {} THEN 1 ELSE 0 END)"
        leased = f"status = 'processing' AND leased_until IS NOT NULL AND leased_until > {now}"
        expiring = f"{leased} AND leased_until <= {warn_until}"
        stale = f"status = 'processing' AND (leased_until IS NULL OR leased_until <= {now})"
        columns = (
            f"{count.format(leased)} AS active, "
            f"{count.format(expiring)} AS expiring_soon, "
            f"{count.format(stale)} AS stale_processing"
        )
        return columns, warn_param

    def snapshot_rows(
        self, *, domain: str, queue: str, owner_user_id: str | None, warn_seconds: int, active_only: bool
    ) -> list[dict[str, Any]]:
        """Return one row per type and status from a single statement snapshot."""
        where, params = self._filters(domain, queue, owner_user_id)
        if active_only:
            where += " AND status IN ('queued', 'processing')"
        leases, warning = self._lease_columns(warn_seconds)
        elapsed = (
            "EXTRACT(EPOCH FROM (completed_at - started_at))"
            if self._pg
            else "(julianday(completed_at) - julianday(started_at)) * 86400.0"
        )
        # Count only actual duration samples. A completed job with missing
        # timestamps still contributes to success rate and total job counts.
        duration = f"CASE WHEN status = 'completed' THEN {elapsed} END"
        sql = f"""SELECT job_type, status, COUNT(*) AS c, {leases},
                         SUM({duration}) AS seconds, COUNT({duration}) AS samples
                  FROM jobs WHERE {where}
                  GROUP BY job_type, status"""  # nosec B608
        return self._fetch_all(sql, [warning, *params])

    def slo_percentiles(
        self, window_hours: int, limit: int, after: tuple[str, ...] | None
    ) -> list[dict[str, Any]]:
        """Return six exact duration/queue percentiles for at most one ordered page.

        The ranks count each metric's non-NULL samples independently. A missing
        metric stays NULL for the publisher, including groups with no timings.
        """
        if limit <= 0:
            return []
        if self._pg:
            recent = "completed_at >= NOW() - ? * INTERVAL '1 hour'"
            latency = "EXTRACT(EPOCH FROM (j.acquired_at - j.created_at))"
            duration = "EXTRACT(EPOCH FROM (j.completed_at - COALESCE(j.started_at, j.acquired_at)))"
            window: int | str = window_hours
        else:
            recent = "julianday(completed_at) >= julianday('now', ?)"
            latency = "strftime('%s', j.acquired_at) - strftime('%s', j.created_at)"
            duration = "strftime('%s', j.completed_at) - strftime('%s', COALESCE(j.started_at, j.acquired_at))"
            window = f"{-window_hours:+d} hours"
        keys = "domain, queue, job_type, COALESCE(owner_user_id, '')"
        seek = f"AND ({keys}) > (?, ?, ?, ?)" if after is not None else ""
        # Only fixed dialect expressions enter the query. All window and page values are bound.
        sql = f"""
            WITH selected AS (
                SELECT DISTINCT domain, queue, job_type, COALESCE(owner_user_id, '') AS owner
                FROM jobs WHERE status = 'completed' AND {recent} {seek}
                ORDER BY domain, queue, job_type, owner LIMIT ?
            ), samples AS (
                SELECT g.*, {latency} AS latency, {duration} AS duration
                FROM selected g JOIN jobs j
                  ON (j.domain, j.queue, j.job_type, COALESCE(j.owner_user_id, '')) =
                     (g.domain, g.queue, g.job_type, g.owner)
                WHERE j.status = 'completed' AND {recent}
            ), ranked AS (
                SELECT samples.*,
                    ROW_NUMBER() OVER (grp ORDER BY latency NULLS LAST) AS latency_rank,
                    ROW_NUMBER() OVER (grp ORDER BY duration NULLS LAST) AS duration_rank,
                    COUNT(latency) OVER grp AS latency_count, COUNT(duration) OVER grp AS duration_count
                FROM samples WINDOW grp AS (PARTITION BY domain, queue, job_type, owner)
            )
            SELECT domain, queue, job_type, owner AS owner_user_id,
                MAX(latency) FILTER (WHERE latency_rank = 1 + (latency_count - 1) * 50 / 100) AS latency_p50,
                MAX(latency) FILTER (WHERE latency_rank = 1 + (latency_count - 1) * 90 / 100) AS latency_p90,
                MAX(latency) FILTER (WHERE latency_rank = 1 + (latency_count - 1) * 99 / 100) AS latency_p99,
                MAX(duration) FILTER (WHERE duration_rank = 1 + (duration_count - 1) * 50 / 100) AS duration_p50,
                MAX(duration) FILTER (WHERE duration_rank = 1 + (duration_count - 1) * 90 / 100) AS duration_p90,
                MAX(duration) FILTER (WHERE duration_rank = 1 + (duration_count - 1) * 99 / 100) AS duration_p99
            FROM ranked GROUP BY domain, queue, job_type, owner ORDER BY domain, queue, job_type, owner
        """  # nosec B608
        if self._pg:
            sql = sql.replace("?", "%s")
        return self._fetch_all(sql, [window, *(after or ()), limit, window])
