from __future__ import annotations

"""
Jobs Metrics Service

Periodic reconcile of job_counters and gauges with group caps to avoid heavy scans.

This service is intentionally light-weight and opt-in via environment flags.

Env vars:
  - JOBS_METRICS_RECONCILE_ENABLE: truthy to enable service loop (off by default)
  - JOBS_METRICS_RECONCILE_INTERVAL_SEC: sleep interval between passes (default 10)
  - JOBS_METRICS_RECONCILE_GROUPS_PER_TICK: max distinct (domain,queue,job_type)
    groups to reconcile per pass (default 100)

Usage:
  from tldw_Server_API.app.services.jobs_metrics_service import JobsMetricsService
  svc = JobsMetricsService(); await svc.run()  # or call reconcile_once() manually

Tests can call reconcile_once(limit) directly for determinism.
"""

import asyncio
import contextlib
import os
import time
from sqlite3 import Error as SQLiteError
from threading import Event
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.jobs_exception_policy import _PG_ERRORS
from tldw_Server_API.app.core.Jobs.metrics import set_queue_gauges
from tldw_Server_API.app.core.testing import is_truthy

try:
    # JobManager path in this repository
    from tldw_Server_API.app.core.Jobs.manager import JobManager
except ImportError:  # Fallback path for historical imports
    from tldw_Server_API.app.core.Jobs.manager import JobManager  # type: ignore


_JOBS_METRICS_BEST_EFFORT_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AttributeError,
    ConnectionError,
    LookupError,
    OSError,
    RuntimeError,
    SQLiteError,
    TimeoutError,
    TypeError,
    ValueError,
    *_PG_ERRORS,
)

_PROMPT_STUDIO_METRICS_EXCEPTIONS: tuple[type[BaseException], ...] = (
    ImportError,
    *_JOBS_METRICS_BEST_EFFORT_EXCEPTIONS,
)


def _is_truthy(v: str | None) -> bool:
    return is_truthy(v)


async def _wait_for_stop_or_timeout(stop_event: asyncio.Event, timeout: float) -> None:
    """Sleep until timeout elapses or a stop_event is set, whichever comes first."""
    timeout = max(float(timeout), 0.0)
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=timeout)
    except asyncio.TimeoutError:
        return


class JobsMetricsService:
    def __init__(self) -> None:
        self.interval = float(os.getenv("JOBS_METRICS_RECONCILE_INTERVAL_SEC", "10") or "10")
        self.group_cap = int(os.getenv("JOBS_METRICS_RECONCILE_GROUPS_PER_TICK", "100") or "100")
        db_url = os.getenv("JOBS_DB_URL")
        backend = "postgres" if (db_url and db_url.startswith("postgres")) else None
        self.jm = JobManager(backend=backend, db_url=db_url)

    def reconcile_once(self, *, limit_groups: int | None = None) -> int:
        """Recompute job_counters for up to limit_groups groups.

        Strategy:
          - Select distinct (domain,queue,job_type) from jobs, left join job_counters
            to get last updated_at when available.
          - Order by counters.updated_at ASC NULLS FIRST to prioritize stale/missing rows.
          - Limit by `limit_groups` (defaults to configured cap).
          - For each group: compute queued-ready, queued-scheduled, processing counts
            and upsert into job_counters, then set the queue gauges from the same counts
            (no second scan per group). A scheduled job whose available_at has passed counts
            as ready, as in job_counters; JOBS_GAUGES_DEBOUNCE_MS does not apply here.

        Returns number of groups reconciled.
        """
        cap = int(limit_groups if limit_groups is not None else self.group_cap)
        if cap <= 0:
            return 0
        jm = self.jm
        conn = jm._connect()
        repairs: dict[tuple[str, str, str], tuple[int, int, int]] = {}
        try:
            if jm.backend == "postgres":
                with jm._pg_transaction(conn):
                    # Reject a stale aggregate if admission or lifecycle updates raced the tick.
                    conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
                    with jm._pg_cursor(conn) as cur:
                        cur.execute(
                            (
                                "SELECT j.domain, j.queue, j.job_type, c.updated_at AS cnt_updated "
                                "FROM (SELECT DISTINCT domain, queue, job_type FROM jobs) j "
                                "LEFT JOIN job_counters c ON (c.domain=j.domain AND c.queue=j.queue AND c.job_type=j.job_type) "
                                "ORDER BY c.updated_at ASC NULLS FIRST, j.domain, j.queue, j.job_type LIMIT %s"
                            ),
                            (cap,),
                        )
                        groups = cur.fetchall() or []
                        # One aggregate for every active group (was 3 COUNTs per group).
                        cur.execute(
                            "SELECT domain, queue, job_type, "
                            "SUM(CASE WHEN status='queued' AND (available_at IS NULL OR available_at <= NOW()) THEN 1 ELSE 0 END) AS ready, "
                            "SUM(CASE WHEN status='queued' AND (available_at IS NOT NULL AND available_at > NOW()) THEN 1 ELSE 0 END) AS sched, "
                            "SUM(CASE WHEN status='processing' THEN 1 ELSE 0 END) AS proc "
                            "FROM jobs WHERE status IN ('queued', 'processing') GROUP BY domain, queue, job_type"
                        )
                        aggregate_by_key: dict[tuple[Any, Any, Any], tuple[int, int, int]] = {}
                        for g in (cur.fetchall() or []):
                            if isinstance(g, dict):
                                key = (g["domain"], g["queue"], g["job_type"])
                                vals = (int(g["ready"] or 0), int(g["sched"] or 0), int(g["proc"] or 0))
                            else:
                                key = (g[0], g[1], g[2])
                                vals = (int(g[3] or 0), int(g[4] or 0), int(g[5] or 0))
                            aggregate_by_key[key] = vals
                        for g in groups:
                            d = g["domain"] if isinstance(g, dict) else g[0]
                            q = g["queue"] if isinstance(g, dict) else g[1]
                            jt = g["job_type"] if isinstance(g, dict) else g[2]
                            r_ready, r_sched, r_proc = aggregate_by_key.get((d, q, jt), (0, 0, 0))
                            # Upsert counters
                            cur.execute(
                                (
                                    "INSERT INTO job_counters(domain,queue,job_type,ready_count,scheduled_count,processing_count,quarantined_count,updated_at) "
                                    "VALUES(%s,%s,%s,%s,%s,%s,0,NOW()) "
                                    "ON CONFLICT(domain,queue,job_type) DO UPDATE SET ready_count=EXCLUDED.ready_count, scheduled_count=EXCLUDED.scheduled_count, processing_count=EXCLUDED.processing_count, updated_at=NOW()"
                                ),
                                (d, q, jt, int(r_ready), int(r_sched), int(r_proc)),
                            )
                            repairs[(d, q, jt)] = (r_ready, r_sched, r_proc)
            else:
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    groups = conn.execute(
                        (
                            "SELECT j.domain, j.queue, j.job_type, c.updated_at AS cnt_updated "
                            "FROM (SELECT DISTINCT domain, queue, job_type FROM jobs) j "
                            "LEFT JOIN job_counters c ON (c.domain=j.domain AND c.queue=j.queue AND c.job_type=j.job_type) "
                            "ORDER BY c.updated_at ASC, j.domain, j.queue, j.job_type LIMIT ?"
                        ),
                        (cap,),
                    ).fetchall() or []
                    # One aggregate for every active group (was 3 COUNTs per group).
                    aggregate_rows = conn.execute(
                        "SELECT domain, queue, job_type, "
                        "SUM(CASE WHEN status='queued' AND (available_at IS NULL OR available_at <= DATETIME('now')) THEN 1 ELSE 0 END) AS ready, "
                        "SUM(CASE WHEN status='queued' AND (available_at IS NOT NULL AND available_at > DATETIME('now')) THEN 1 ELSE 0 END) AS sched, "
                        "SUM(CASE WHEN status='processing' THEN 1 ELSE 0 END) AS proc "
                        "FROM jobs WHERE status IN ('queued', 'processing') GROUP BY domain, queue, job_type"
                    ).fetchall()
                    aggregate_by_key = {
                        (d, q, jt): (int(r or 0), int(s or 0), int(pc or 0))
                        for d, q, jt, r, s, pc in aggregate_rows
                    }
                    for d, q, jt, _ in groups:
                        q_ready, q_sched, p = aggregate_by_key.get((d, q, jt), (0, 0, 0))
                        conn.execute(
                            (
                                "INSERT INTO job_counters(domain,queue,job_type,ready_count,scheduled_count,processing_count,quarantined_count,updated_at) VALUES(?,?,?,?,?,?,0, DATETIME('now')) "
                                "ON CONFLICT(domain,queue,job_type) DO UPDATE SET ready_count=excluded.ready_count, scheduled_count=excluded.scheduled_count, processing_count=excluded.processing_count, updated_at=DATETIME('now')"
                            ),
                            (d, q, jt, int(q_ready), int(q_sched), int(p)),
                        )
                        repairs[(d, q, jt)] = (q_ready, q_sched, p)
        finally:
            with contextlib.suppress(_JOBS_METRICS_BEST_EFFORT_EXCEPTIONS):
                conn.close()

        for (domain, queue, job_type), (ready, scheduled, processing) in repairs.items():
            with contextlib.suppress(_JOBS_METRICS_BEST_EFFORT_EXCEPTIONS):
                set_queue_gauges(
                    domain, queue, job_type, ready, processing,
                    backlog=ready + scheduled, scheduled=scheduled,
                )
        try:
            self._refresh_prompt_studio_gauges()
        except _PROMPT_STUDIO_METRICS_EXCEPTIONS as exc:
            logger.bind(error_type=type(exc).__name__).debug("Prompt Studio queue collection failed")
        return len(repairs)

    def _refresh_prompt_studio_gauges(self) -> None:
        """Collect the configured Studio queue across owners only from this internal service."""
        from tldw_Server_API.app.core.Jobs.queue_stats import get_queue_snapshot
        from tldw_Server_API.app.core.Prompt_Management.prompt_studio.jobs_adapter import (
            _PROMPT_STUDIO_DOMAIN,
            _jobs_queue,
        )
        from tldw_Server_API.app.core.Prompt_Management.prompt_studio.monitoring import prompt_studio_metrics

        with JobManager.scoped_rls_context(is_admin=True, domain_allowlist=_PROMPT_STUDIO_DOMAIN, owner_user_id=None):
            snapshot = get_queue_snapshot(
                self.jm,
                domain=_PROMPT_STUDIO_DOMAIN,
                queue=_jobs_queue(),
                owner_user_id=None,
                warn_seconds=30,
                active_only=True,
            )
        prompt_studio_metrics.publish_job_queue(self.jm.backend or "unknown", snapshot)

    def run_forever(self) -> None:
        """Blocking loop for environments that prefer threads/processes over asyncio."""
        if not _is_truthy(os.getenv("JOBS_METRICS_RECONCILE_ENABLE")):
            logger.debug("Jobs metrics reconcile service disabled")
            return
        logger.info("Jobs metrics reconcile service started")
        while True:
            try:
                n = self.reconcile_once()
                logger.debug(f"Jobs metrics reconcile tick: updated {n} group(s)")
            except _JOBS_METRICS_BEST_EFFORT_EXCEPTIONS as e:
                logger.bind(error_type=type(e).__name__).warning("Jobs metrics reconcile error")
            time.sleep(self.interval)


# --- Async wrappers compatible with app/main startup expectations ---
async def run_jobs_metrics_reconcile(stop_event) -> None:
    """Async reconcile loop that respects a stop_event (asyncio.Event)."""
    if not _is_truthy(os.getenv("JOBS_METRICS_RECONCILE_ENABLE")):
        return
    svc = await asyncio.to_thread(JobsMetricsService)
    interval = svc.interval
    while not stop_event.is_set():
        try:
            await asyncio.to_thread(svc.reconcile_once)
        except _JOBS_METRICS_BEST_EFFORT_EXCEPTIONS as e:
            logger.bind(error_type=type(e).__name__).debug("Jobs reconcile loop error")
        await _wait_for_stop_or_timeout(stop_event, interval)


async def run_jobs_metrics_gauges(stop_event: asyncio.Event) -> None:
    """Compute SLO percentile gauges for queue latency and duration per owner.

    Controlled by env:
      - JOBS_SLO_ENABLE: truthy to enable (default false)
      - JOBS_SLO_WINDOW_HOURS: window to consider (default 24)
      - JOBS_METRICS_INTERVAL_SEC: interval between computations (default 60)
      - JOBS_SLO_MAX_GROUPS: max owner groups per window (default 100)
    """
    if not _is_truthy(os.getenv("JOBS_SLO_ENABLE")):
        return
    try:
        from tldw_Server_API.app.core.DB_Management.jobs_queue_stats_repository import JobsQueueStatsRepository
        from tldw_Server_API.app.core.Jobs.metrics import ensure_jobs_metrics_registered
        from tldw_Server_API.app.core.Metrics.metrics_manager import get_metrics_registry
    except ImportError:
        return
    with contextlib.suppress(_JOBS_METRICS_BEST_EFFORT_EXCEPTIONS):
        ensure_jobs_metrics_registered()
    reg = get_metrics_registry()
    if not reg:
        return
    db_url = os.getenv("JOBS_DB_URL")
    backend = "postgres" if (db_url and db_url.startswith("postgres")) else None
    try:
        interval = float(os.getenv("JOBS_METRICS_INTERVAL_SEC", "60") or "60")
    except (TypeError, ValueError):
        interval = 60.0
    try:
        window_h = int(os.getenv("JOBS_SLO_WINDOW_HOURS", "24") or "24")
    except (TypeError, ValueError):
        window_h = 24
    try:
        max_groups = int(os.getenv("JOBS_SLO_MAX_GROUPS", "100") or "100")
    except (TypeError, ValueError):
        max_groups = 100

    if max_groups <= 0 or stop_event.is_set():
        return

    group_labels = ("domain", "queue", "job_type", "owner_user_id")
    repository = None
    stopping = Event()

    def read_page(after: tuple[str, ...] | None) -> list[dict[str, Any]]:
        # JobManager initializes the schema. The worker owns both initialization
        # and the connection used for the read. It never publishes gauges.
        nonlocal repository
        if stopping.is_set():
            return []
        if repository is None:
            repository = JobsQueueStatsRepository(JobManager(backend=backend, db_url=db_url))
        if stopping.is_set():
            return []
        rows = repository.slo_percentiles(window_h, max_groups, after)
        if not rows and after is not None and not stopping.is_set():
            rows = repository.slo_percentiles(window_h, max_groups, None)
        return rows

    async def poll() -> None:
        after = None
        while not stop_event.is_set():
            try:
                rows = await asyncio.to_thread(read_page, after)
                if stop_event.is_set():
                    return
                for row in rows:
                    labels = {key: row[key] for key in group_labels}
                    for p in (50, 90, 99):
                        reg.set_gauge(f"jobs.queue_latency_p{p}_seconds", float(row[f"latency_p{p}"] or 0), labels)
                        reg.set_gauge(f"jobs.duration_p{p}_seconds", float(row[f"duration_p{p}"] or 0), labels)
                after = tuple(rows[-1][key] for key in group_labels) if len(rows) == max_groups else None
            except _JOBS_METRICS_BEST_EFFORT_EXCEPTIONS as e:
                logger.bind(error_type=type(e).__name__).debug("Jobs SLO gauges loop error")
            await _wait_for_stop_or_timeout(stop_event, interval)

    async with asyncio.TaskGroup() as tasks:
        poller = tasks.create_task(poll())
        try:
            await stop_event.wait()
        finally:
            stopping.set()
            poller.cancel()
