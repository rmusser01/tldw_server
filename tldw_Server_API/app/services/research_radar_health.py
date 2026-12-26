"""Watch for missed Research Radar occurrences independently of cron delivery."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from loguru import logger

from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.config_sections import research_radar as radar_settings
from tldw_Server_API.app.core.DB_Management.research_radar import radar_activity
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import JobRow, WatchlistsDatabase
from tldw_Server_API.app.core.Scheduler import Scheduler, get_existing_global_scheduler, get_global_scheduler
from tldw_Server_API.app.core.Scheduler.base.exceptions import SchedulerError
from tldw_Server_API.app.core.Scheduler.handlers.watchlists import RADAR_HANDLER, RADAR_QUEUE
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


async def _radar_queue() -> Scheduler:
    """Return the Scheduler once the Radar queue has a worker, or raise SchedulerError.

    A submit-only Scheduler has no local workers to check. Its external workers must serve this queue.
    """
    core = await get_global_scheduler()
    await ensure_schedule_queue_worker(core, RADAR_QUEUE)
    return core


async def submit_catchup(db: WatchlistsDatabase, job: JobRow, slot: str) -> str:
    """Queue one reserved recovery attempt. Only today's slot can still publish its briefing.

    The selection is unique per slot, so a second attempt never sends again. Papers from an
    earlier day join the next briefing instead of arriving as old news.
    """
    from tldw_Server_API.app.core.Watchlists.academic_monitor import freeze_occurrence, now

    if (
        str(job.user_id) != db.user_id
        or not job.schedule_expr
        or date.fromisoformat(slot).isoformat() != slot
        or not academic_job_enabled(db, job)
    ):
        raise ValueError("invalid_radar_catchup")
    today = now().astimezone(ZoneInfo(job.schedule_timezone or "UTC")).date().isoformat()
    core = await _radar_queue()
    return await core.submit(
        handler=RADAR_HANDLER,
        queue_name=RADAR_QUEUE,
        payload={
            "user_id": db.user_id,
            "inputs": {"watchlist_job_id": job.id},
            "watchlist_schedule_id": job.wf_schedule_id,
            "watchlist_schedule_cron": job.schedule_expr,
            "watchlist_job_revision": job.updated_at,
            "radar_occurrence": freeze_occurrence(job, slot, "scheduled" if slot == today else "catchup"),
        },
        metadata={"user_id": db.user_id},
    )


async def check_health(db: WatchlistsDatabase) -> dict[str, Any]:
    """Repair pending links and reserve one catch-up per overdue slot, independently of cron."""
    from ..core.DB_Management.research_radar import RadarStore
    from ..core.DB_Management.research_radar_briefings import BriefingStore
    from ..core.Watchlists import academic_monitor
    from .research_radar_monitors import attach_monitor

    if not academic_monitor.enabled():
        return {}
    store = RadarStore(db)
    at = academic_monitor.now()
    queued = 0
    offset = 0
    lag = 0
    grace = timedelta(minutes=radar_settings.grace_minutes())
    while True:
        rows = await asyncio.to_thread(store.list_monitors, 50, offset)
        for row in rows:
            if row["status"] == "pending":
                try:
                    await asyncio.to_thread(attach_monitor, store, row)
                except (KeyError, RuntimeError):
                    logger.warning("Radar attachment changed while reconciling job {}", row["job_id"])
            # An archived Watchlist keeps its monitors. They become due again when it is restored.
            if row["status"] != "active" or not row["runnable"] or not row["next_run_at"]:
                continue
            schedule = row["spec"]["schedule"]
            zone = ZoneInfo(schedule["timezone"])
            due = datetime.fromisoformat(row["next_run_at"])
            lag = max(lag, int((at - due).total_seconds()))
            skipped = []
            while (following := academic_monitor.next_due(schedule, due)) <= at:
                skipped.append(due.astimezone(zone).date().isoformat())
                due = following
            try:
                if skipped:
                    # One check covers the whole gap, so do not replay every missed day before today's.
                    if not await asyncio.to_thread(store.skip_to, row, skipped, at, due.isoformat()):
                        continue
                    row["next_run_at"] = due.isoformat()
                if at < due + grace or queued >= 10:
                    continue
                slot = due.astimezone(zone).date().isoformat()
                # Reserving counts as an attempt, so wait for a local worker first.
                await _radar_queue()
                if await asyncio.to_thread(store.reserve_overdue, row, slot, at, following.isoformat()):
                    job = await asyncio.to_thread(db.get_job, row["job_id"])
                    if job.wf_schedule_id == row["generation"]:
                        queued += 1
                        await submit_catchup(db, job, slot)
            except (KeyError, RuntimeError, ValueError, OSError, SchedulerError):
                logger.warning("Radar catch-up deferred for job {}", row["job_id"])
        if len(rows) < 50:
            break
        offset += len(rows)
    for key in await asyncio.to_thread(BriefingStore(db).pending, at):
        await academic_monitor.publish_selection(db, key)
    return {"lag_seconds": lag, "queued": queued, **await asyncio.to_thread(store.intent_summary)}


async def _restore_queue_workers() -> None:
    """Resume persisted work after restart without starting a disabled Scheduler."""
    core = await get_existing_global_scheduler()
    if core is None or core.worker_pool is None:
        return
    # Worker assignments are process-local. A delivery can outlive the cron task
    # that created its consumer, and the next submission may be a day away.
    # Selected audio waits on "workflows" and blocks the delivery that depends on it.
    workers = core.worker_pool.get_status()["workers_by_queue"]
    for queue in (RADAR_QUEUE, "watchlists", "workflows"):
        if workers.get(queue):
            continue
        try:
            if (await core.get_queue_status(queue))["size"] > 0:
                await ensure_schedule_queue_worker(core, queue)
        except Exception as exc:  # noqa: BLE001 - a full queue must not prevent owner reconciliation.
            logger.bind(error_type=type(exc).__name__).warning("Radar worker recovery deferred for {}", queue)


async def run_health_worker(stop: asyncio.Event) -> None:
    """Scan existing SQLite catalogs or paged Postgres owners with per-owner isolation."""
    from tldw_Server_API.app.core.Watchlists import academic_monitor

    while not stop.is_set() and academic_monitor.enabled():
        restored = False
        try:
            async for owner, place, _ in _owners():
                if stop.is_set() or not academic_monitor.enabled():
                    return
                try:
                    if await blocked_owners.owner_blocked_async(owner):
                        continue
                    with scoped_context(user_id=owner, is_admin=False):
                        used, busy = await asyncio.to_thread(radar_activity, owner, place, academic_monitor.now())
                        if used and not restored:
                            restored = True
                            await _restore_queue_workers()
                        if not busy:
                            continue
                        db = await asyncio.to_thread(WatchlistsDatabase.for_user, owner)
                        summary = await check_health(db)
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
    if not maintenance_worker_default(context) or not radar_settings.radar_on():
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
