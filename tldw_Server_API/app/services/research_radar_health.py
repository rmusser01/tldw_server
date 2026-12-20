"""Watch for missed Research Radar occurrences independently of cron delivery."""

from __future__ import annotations

import asyncio
from datetime import date

from loguru import logger

from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import JobRow, WatchlistsDatabase
from tldw_Server_API.app.core.Scheduler import get_global_scheduler
from tldw_Server_API.app.core.Scheduler.handlers.watchlists import RADAR_HANDLER, RADAR_QUEUE
from tldw_Server_API.app.core.testing import env_flag_enabled
from tldw_Server_API.app.core.Watchlists.pipeline import academic_job_enabled
from tldw_Server_API.app.services.lifecycle_worker_specs import (
    WorkerLifecycleContext,
    WorkerSpec,
    stop_event_worker_spec,
)
from tldw_Server_API.app.services.lifecycle_workers import ShutdownPhase
from tldw_Server_API.app.services.startup_cleanup_workers import maintenance_worker_default
from tldw_Server_API.app.services.watchlist_output_enrichment_recovery import _owners
from tldw_Server_API.app.services.workflows_scheduler import ensure_schedule_queue_worker


async def submit_catchup(db: WatchlistsDatabase, job: JobRow, slot: str) -> str:
    """Queue one reserved recovery attempt without turning it into a scheduled send."""
    from tldw_Server_API.app.core.Watchlists.academic_monitor import freeze_occurrence

    if (
        str(job.user_id) != db.user_id
        or not job.schedule_expr
        or date.fromisoformat(slot).isoformat() != slot
        or not academic_job_enabled(db, job)
    ):
        raise ValueError("invalid_radar_catchup")
    core = await get_global_scheduler()
    await ensure_schedule_queue_worker(core, RADAR_QUEUE)
    return await core.submit(
        handler=RADAR_HANDLER,
        queue_name=RADAR_QUEUE,
        payload={
            "user_id": db.user_id,
            "inputs": {"watchlist_job_id": job.id},
            "watchlist_schedule_id": job.wf_schedule_id,
            "watchlist_schedule_cron": job.schedule_expr,
            "watchlist_job_revision": job.updated_at,
            "radar_occurrence": freeze_occurrence(job, slot, "catchup"),
        },
        metadata={"user_id": db.user_id},
    )


async def run_health_worker(stop: asyncio.Event) -> None:
    """Scan existing SQLite catalogs or paged Postgres owners with per-owner isolation."""
    from tldw_Server_API.app.core.Watchlists import academic_monitor

    while not stop.is_set() and academic_monitor.enabled():
        try:
            async for owner, _, _ in _owners():
                if stop.is_set() or not academic_monitor.enabled():
                    return
                try:
                    if await blocked_owners.owner_blocked_async(owner):
                        continue
                    with scoped_context(user_id=owner, is_admin=False):
                        db = await asyncio.to_thread(WatchlistsDatabase.for_user, owner)
                        summary = await academic_monitor.check_health(db)
                        if summary:
                            logger.bind(user_id=owner, **summary).debug("Radar collection health")
                except Exception as exc:  # noqa: BLE001 - one inaccessible catalog must not block later owners.
                    logger.bind(user_id=owner, error_type=type(exc).__name__).warning("Radar health check deferred")
        except Exception as exc:  # noqa: BLE001 - retry owner inventory failures next pass.
            logger.bind(error_type=type(exc).__name__).warning("Radar catalog discovery deferred")
        try:
            await asyncio.wait_for(stop.wait(), timeout=60)
        except asyncio.TimeoutError:
            continue


def _health_enabled(context: WorkerLifecycleContext) -> bool:
    """Run only on a capability-enabled server with background maintenance."""
    if not maintenance_worker_default(context) or not env_flag_enabled("RESEARCH_RADAR_ENABLED"):
        return False
    from tldw_Server_API.app.core.Watchlists import academic_monitor

    return academic_monitor.enabled()


def provide_radar_health_specs(_context: WorkerLifecycleContext) -> tuple[WorkerSpec, ...]:
    """Register a stop-aware worker independent of the optional Workflows scheduler."""
    return (
        stop_event_worker_spec(
            name="research_radar_health",
            category="watchlists",
            phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
            worker_service=run_health_worker,
            enabled=_health_enabled,
        ),
    )
