from __future__ import annotations

import asyncio
import contextlib
import os
import time
from datetime import datetime, timezone
from typing import Any

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.Ingestion_Sources.attempt import jobs_scope, terminal_job
from tldw_Server_API.app.core.Ingestion_Sources.jobs import DOMAIN, ingestion_sources_queue, schedule_command
from tldw_Server_API.app.core.Ingestion_Sources.service import (
    finish_source_sync_job,
    get_schedule_occurrence,
    get_source_by_id,
    list_sources_for_scheduler,
    lock_source_state,
    reserve_schedule_occurrence,
)
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.operations.contracts import IdempotentOperationCommand
from tldw_Server_API.app.core.testing import env_flag_enabled

_NONCRITICAL_EXCEPTIONS = (
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)


def _scan_interval_seconds() -> int:
    try:
        value = int(os.getenv("INGESTION_SOURCES_SCHEDULER_SCAN_SEC", "300") or "300")
    except _NONCRITICAL_EXCEPTIONS:
        value = 300
    return max(30, value)


def _now_seconds() -> int:
    return int(time.time())


def _cadence_seconds(config: Any) -> int:
    minutes = config.get("interval_minutes") if isinstance(config, dict) else None
    return minutes * 60 if type(minutes) is int and minutes > 0 else _scan_interval_seconds()


_TERMINAL = {"completed", "failed", "cancelled", "quarantined"}
# Leave room for Jobs' minimum 30-day receipt lifetime even for very large user intervals.
_LAST_DISPATCH_SECOND = 253402300799 - 30 * 86400


async def _reserve_due(pool, jm, source_id: int, user_id: int) -> IdempotentOperationCommand | None:
    """Choose one slot under the source lock, then publish to Jobs after catalog commit."""
    async with pool.transaction() as db:
        state = await lock_source_state(db, source_id)
        source = await get_source_by_id(db, source_id=source_id, user_id=user_id, for_update=True)
        if not source or not source["enabled"] or not source["schedule_enabled"]:
            return None
        previous = state.get("active_job_id")
        if previous:
            if not await asyncio.to_thread(terminal_job, jm, previous):
                return None
            await finish_source_sync_job(db, source_id=source_id, job_id=previous, outcome="interrupted")

        now = _now_seconds()
        cadence = _cadence_seconds(source["schedule_config"])
        last = await get_schedule_occurrence(db, source_id)
        anchor = None
        if last:
            command = schedule_command(source_id=source_id, user_id=user_id, **last)
            admitted = await asyncio.to_thread(jm.replay_idempotent_operation, command)
            if admitted is None and now <= last["dispatch_until"]:
                return command
            if admitted and admitted.job["status"] not in _TERMINAL:
                return None
            anchor = last["due_at"]
        else:
            active, latest = await asyncio.to_thread(
                jm.get_keyed_job_activity,
                idempotency_key=f"ingestion_source_schedule:{source_id}",
                domain=DOMAIN,
                job_type="scheduled_sync",
                owner_user_id=str(user_id),
            )
            if active:
                return None
            if latest is not None:
                created = datetime.fromisoformat(str(latest))
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
                anchor = int(created.timestamp())
        due_at = now
        if anchor is not None:
            elapsed = now - anchor
            if elapsed < cadence:
                return None
            due_at = anchor + elapsed // cadence * cadence
        queue = ingestion_sources_queue()
        dispatch_until = min(_LAST_DISPATCH_SECOND, now + max(86400, cadence))
        await reserve_schedule_occurrence(db, source_id, due_at, queue, dispatch_until)
        return schedule_command(
            source_id=source_id,
            user_id=user_id,
            due_at=due_at,
            queue=queue,
            dispatch_until=dispatch_until,
        )


class _IngestionSourcesScheduler:
    def __init__(self) -> None:
        self._aps: AsyncIOScheduler | None = None
        self._lock = asyncio.Lock()
        self._started = False

    async def start(self) -> None:
        async with self._lock:
            if self._started:
                return
            self._aps = AsyncIOScheduler(timezone="UTC")
            self._aps.start()
            self._aps.add_job(
                self._scan_once,
                trigger=IntervalTrigger(seconds=_scan_interval_seconds(), timezone="UTC"),
                id="ingestion_sources_scan",
                max_instances=1,
                coalesce=True,
                misfire_grace_time=_scan_interval_seconds(),
            )
            self._started = True
            logger.info("Ingestion sources scheduler started")

    async def stop(self) -> None:
        async with self._lock:
            try:
                if self._aps:
                    self._aps.shutdown(wait=False)
            except _NONCRITICAL_EXCEPTIONS:
                pass
            self._aps = None
            self._started = False
            logger.info("Ingestion sources scheduler stopped")

    async def _scan_once(self) -> None:
        pool = await get_db_pool()
        async with pool.acquire() as db:
            rows = await list_sources_for_scheduler(db)

        jm: JobManager | None = None
        for source in rows:
            source_id = int(source["id"])
            user_id = int(source["user_id"])
            try:
                with jobs_scope(user_id):
                    if jm is None:
                        jm = await asyncio.to_thread(JobManager)
                    previous = source.get("active_job_id")
                    if previous and not await asyncio.to_thread(terminal_job, jm, previous):
                        continue
                    command = await _reserve_due(pool, jm, source_id, user_id)
                    if command is not None:
                        await asyncio.to_thread(jm.admit_idempotent_operation, command)
            except Exception as exc:  # noqa: BLE001 - isolate each source after a catalog or Jobs failure
                logger.warning(
                    "Ingestion sources scheduler enqueue failed for source_id={} ({})",
                    source_id,
                    type(exc).__name__,
                )


_INSTANCE: _IngestionSourcesScheduler | None = None


def get_ingestion_sources_scheduler() -> _IngestionSourcesScheduler:
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = _IngestionSourcesScheduler()
    return _INSTANCE


async def start_ingestion_sources_scheduler() -> asyncio.Task | None:
    if not env_flag_enabled("INGESTION_SOURCES_SCHEDULER_ENABLED"):
        return None
    scheduler = get_ingestion_sources_scheduler()
    await scheduler.start()

    async def _noop() -> None:
        while True:
            await asyncio.sleep(60)

    return asyncio.create_task(_noop(), name="ingestion-sources-scheduler")


async def stop_ingestion_sources_scheduler(task: asyncio.Task | None) -> None:
    try:
        if task:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
    except _NONCRITICAL_EXCEPTIONS:
        pass
    with contextlib.suppress(*_NONCRITICAL_EXCEPTIONS):
        await get_ingestion_sources_scheduler().stop()
