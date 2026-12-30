"""
Reading Digest Scheduler service.

Cron-based scheduler that enqueues reading digest jobs into the core Jobs
pipeline and persists schedules in the per-user Collections database.

Env:
  READING_DIGEST_SCHEDULER_ENABLED=true -> start service at app startup
  READING_DIGEST_SCHEDULER_TZ=<IANA>    -> default timezone (e.g., UTC)
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sqlite3
import threading
from collections import Counter
from collections.abc import AsyncIterator, Iterator
from datetime import datetime, timedelta, timezone
from typing import Any

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.session_manager import get_session_manager
from tldw_Server_API.app.core.Collections.reading_digest_jobs import (
    READING_DIGEST_DOMAIN,
    READING_DIGEST_JOB_TYPE,
    reading_digest_queue,
)
from tldw_Server_API.app.core.config import load_comprehensive_config
from tldw_Server_API.app.core.config import settings as core_settings
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseError
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase, ReadingDigestScheduleRow
from tldw_Server_API.app.core.DB_Management.content_backend import load_content_db_settings
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.exceptions import StoragePathValidationError
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.testing import env_flag_enabled

try:
    from psycopg import Error as PsycopgError
except ImportError:
    _DRIVER_ERRORS: tuple[type[Exception], ...] = (sqlite3.Error,)
else:
    _DRIVER_ERRORS = (sqlite3.Error, PsycopgError)

_PAGE_SIZE = 250
_READING_DIGEST_NONCRITICAL_EXCEPTIONS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
    ConnectionError,
    TimeoutError,
)
_INVENTORY_ERRORS: tuple[type[BaseException], ...] = (
    *_READING_DIGEST_NONCRITICAL_EXCEPTIONS,
    DatabaseError,
    StoragePathValidationError,
    *_DRIVER_ERRORS,
)
_READING_DIGEST_RUN_LOCKS: dict[tuple[str, str], asyncio.Lock] = {}
_RUN_USERS: Counter[tuple[str, str]] = Counter()


@contextlib.asynccontextmanager
async def _reading_digest_run_slot(schedule_id: str, user_id: int) -> AsyncIterator[None]:
    """Count waiters before yielding so a lock survives cancellation and handoff."""
    key = (str(user_id), schedule_id)
    lock = _READING_DIGEST_RUN_LOCKS.setdefault(key, asyncio.Lock())
    _RUN_USERS[key] += 1
    try:
        async with lock:
            yield
    finally:
        _RUN_USERS[key] -= 1
        if not _RUN_USERS[key]:
            del _RUN_USERS[key]
            del _READING_DIGEST_RUN_LOCKS[key]


class _ReadingDigestScheduler:
    def __init__(self) -> None:
        self._aps: AsyncIOScheduler | None = None
        self._db_cache: dict[int, CollectionsDatabase] = {}
        self._db_cache_lock = threading.Lock()
        self._db_users: Counter[CollectionsDatabase] = Counter()
        self._lock = asyncio.Lock()
        self._scan_lock = asyncio.Lock()
        self._started = False
        self._rescan_task: asyncio.Task | None = None
        self._jobs = JobManager()
        self._edited_during_scan: set[tuple[int, str]] | None = None

    async def start(self) -> None:
        async with self._lock:
            if self._started:
                return
            tz = os.getenv("READING_DIGEST_SCHEDULER_TZ", "UTC")
            self._aps = AsyncIOScheduler(timezone=tz)
            self._aps.start()
            try:
                await self._load_all()
            except BaseException:
                await self._shutdown_timers()
                raise
            try:
                interval = int(os.getenv("READING_DIGEST_SCHEDULER_RESCAN_SEC", "600") or 600)
            except _READING_DIGEST_NONCRITICAL_EXCEPTIONS:
                interval = 600

            async def _rescan_loop() -> None:
                while True:
                    try:
                        await asyncio.sleep(interval)
                        await self._rescan_once()
                    except asyncio.CancelledError:
                        break
                    except _READING_DIGEST_NONCRITICAL_EXCEPTIONS as exc:
                        logger.debug(f"Reading digest scheduler rescan error: {exc}")

            self._rescan_task = asyncio.create_task(_rescan_loop(), name="reading_digest_scheduler_rescan")
            self._started = True
            logger.info("Reading digest scheduler started")

    async def _shutdown_timers(self) -> None:
        """Detach this generation. Active readers close their own handles on exit."""
        self._started = False
        rescan, self._rescan_task = self._rescan_task, None
        if rescan:
            rescan.cancel()
        with self._db_cache_lock:
            aps, self._aps = self._aps, None
            idle = [db for db in self._db_cache.values() if db not in self._db_users]
            self._db_cache.clear()
        if aps and aps.running:
            try:
                aps.shutdown(wait=False)
            except _READING_DIGEST_NONCRITICAL_EXCEPTIONS as exc:
                logger.bind(error_type=type(exc).__name__).warning("Reading digest timers failed to stop")
        if idle:
            await asyncio.to_thread(self._close_databases, idle)
        if rescan:
            try:
                with contextlib.suppress(asyncio.CancelledError):
                    await rescan
            except _READING_DIGEST_NONCRITICAL_EXCEPTIONS as exc:
                logger.bind(error_type=type(exc).__name__).warning("Reading digest rescan failed during shutdown")

    async def stop(self) -> None:
        async with self._lock:
            await self._shutdown_timers()
            logger.info("Reading digest scheduler stopped")

    @staticmethod
    def _close_databases(databases: list[CollectionsDatabase]) -> None:
        for db in databases:
            try:
                db.close()
            except _INVENTORY_ERRORS as exc:
                logger.bind(error_type=type(exc).__name__).warning("Reading digest database failed to close")

    @contextlib.contextmanager
    def _get_db(self, user_id: int) -> Iterator[CollectionsDatabase]:
        """Keep a lease until its actual worker returns, even if its awaiter is cancelled."""
        with self._db_cache_lock:
            aps = self._aps
            db = self._db_cache.get(user_id)
            if db is not None:
                self._db_users[db] += 1
        if db is None:
            # Neither a slow open nor a late return may block or undo shutdown.
            db = CollectionsDatabase.for_user(user_id)
            with self._db_cache_lock:
                if aps is not None and self._aps is aps:
                    self._db_cache.setdefault(user_id, db)
                self._db_users[db] += 1
        try:
            yield db
        finally:
            with self._db_cache_lock:
                self._db_users[db] -= 1
                idle = not self._db_users[db]
                if idle:
                    del self._db_users[db]
                close = idle and self._db_cache.get(user_id) is not db
            if close:
                self._close_databases([db])

    @staticmethod
    def _timer_id(user_id: int, schedule_id: str) -> str:
        return f"reading-digest:{user_id}:{schedule_id}"

    def _enumerate_user_ids(self) -> tuple[set[int], bool]:
        """Include PostgreSQL-only owners; retain a partial inventory on discovery failure."""
        owners: set[int] = set()
        try:
            fixed = int(core_settings.get("SINGLE_USER_FIXED_ID", 1))
            owners.add(fixed)
            if load_content_db_settings(load_comprehensive_config()).backend_type == BackendType.POSTGRESQL:
                after = None
                with scoped_context(user_id=None, is_admin=True), self._get_db(fixed) as db:
                    while True:
                        page = db.list_reading_digest_owner_ids_page(after=after, limit=_PAGE_SIZE)
                        for owner in page:
                            if owner.isascii() and owner.isdecimal() and not owner.startswith("0"):
                                owners.add(int(owner))
                        if len(page) < _PAGE_SIZE:
                            break
                        after = page[-1]
            else:
                # Scan directly instead of using enumerate_user_ids_cached, which swallows
                # OSError and returns [] — that would mask incomplete discovery and drop timers.
                for path in DatabasePaths.get_user_db_base_dir().iterdir():
                    if (
                        path.name.isascii()
                        and path.name.isdecimal()
                        and not path.name.startswith("0")
                        and path.is_dir()
                    ):
                        owners.add(int(path.name))
        except _INVENTORY_ERRORS as exc:
            logger.bind(error_type=type(exc).__name__).warning("Reading digest owner discovery was incomplete")
            return owners, False
        return owners, True

    async def _load_all(self) -> None:
        await self._rescan_once()

    async def _rescan_once(self) -> None:
        async with self._scan_lock:
            await self._reconcile()

    async def _reconcile(self) -> None:
        if not self._aps:
            return
        # A route can replace/delete a timer while a storage page is being read.
        # Only existing digest timers are candidates for removal in this pass.
        previous = {}
        for job in self._aps.get_jobs():
            if len(job.args) == 2:
                sid, owner = job.args
                if isinstance(owner, int) and isinstance(sid, str) and job.id == self._timer_id(owner, sid):
                    previous[(owner, sid)] = job.id
        self._edited_during_scan = set()
        incomplete = set()
        try:
            owners, discovery_complete = await asyncio.to_thread(self._enumerate_user_ids)
            for owner in sorted(owners):
                try:
                    after = None
                    while True:
                        page = await asyncio.to_thread(self._read_page, owner, after)
                        for schedule in page:
                            previous.pop((owner, schedule.id), None)
                        await self._register_page(owner, page)
                        if len(page) < _PAGE_SIZE:
                            break
                        after = page[-1].id
                except _INVENTORY_ERRORS as exc:
                    logger.bind(error_type=type(exc).__name__).warning("Reading digest owner scan was incomplete")
                    incomplete.add(owner)
            for key, job_id in previous.items():
                owner, sid = key
                if (
                    owner in incomplete
                    or key in self._edited_during_scan
                    or (owner not in owners and not discovery_complete)
                ):
                    continue
                # A timer can become enabled again behind the keyset cursor.
                # A missing row or an explicit disabled state confirms removal.
                try:
                    current = await asyncio.to_thread(self._find_schedule, owner, sid)
                except _INVENTORY_ERRORS as exc:
                    logger.bind(error_type=type(exc).__name__).warning("Reading digest timer could not be verified")
                    continue
                if key not in self._edited_during_scan:
                    if current is not None and current.enabled:
                        await self._register_page(owner, [current])
                    else:
                        with contextlib.suppress(KeyError):
                            self._aps.remove_job(job_id)
        finally:
            self._edited_during_scan = None

    def _read_page(self, owner: int, after: str | None) -> list[ReadingDigestScheduleRow]:
        with self._get_db(owner) as db:
            return db.list_enabled_reading_digest_schedules_page(after=after, limit=_PAGE_SIZE)

    def _find_schedule(self, owner: int, sid: str) -> ReadingDigestScheduleRow | None:
        with self._get_db(owner) as db:
            return db.find_reading_digest_schedule(sid)

    async def _register_page(self, owner: int, schedules: list[ReadingDigestScheduleRow]) -> None:
        next_runs = []
        for schedule in schedules:
            if self._edited_during_scan is not None and (owner, schedule.id) in self._edited_during_scan:
                continue
            next_run = self._install_timer(schedule, owner)
            if next_run is not None:
                next_runs.append((schedule, next_run))
        if next_runs:
            await asyncio.to_thread(self._record_next_fires, owner, next_runs)

    def _add_job(self, schedule: ReadingDigestScheduleRow, user_id: int) -> bool:
        """Install a timer and report whether its persisted state may have changed."""
        next_run = self._install_timer(schedule, user_id)
        if next_run is None:
            return False
        self._record_next_fires(user_id, [(schedule, next_run)])
        return True

    def _record_next_fires(self, owner: int, timers: list[tuple[ReadingDigestScheduleRow, str]]) -> None:
        try:
            with self._get_db(owner) as db:
                db.record_reading_digest_timer_page(timers)
        except _INVENTORY_ERRORS as exc:
            logger.bind(error_type=type(exc).__name__).warning("Reading digest timer history was not saved")

    def _install_timer(self, schedule: ReadingDigestScheduleRow, user_id: int) -> str | None:
        if not self._aps:
            return None
        try:
            tz = schedule.timezone or os.getenv("READING_DIGEST_SCHEDULER_TZ", "UTC")
            trigger = CronTrigger.from_crontab(schedule.cron, timezone=tz)
            job_id = self._timer_id(user_id, schedule.id)
            existing = self._aps.get_job(job_id)
            if existing and str(existing.trigger) == str(trigger) and existing.trigger.timezone == trigger.timezone:
                return (
                    existing.next_run_time.isoformat() if not schedule.next_run_at and existing.next_run_time else None
                )
            job = self._aps.add_job(
                self._run_schedule,
                trigger=trigger,
                id=job_id,
                args=[schedule.id, user_id],
                replace_existing=True,
                max_instances=1,
                coalesce=True,
                misfire_grace_time=300,
            )
            return job.next_run_time.isoformat() if job.next_run_time is not None else None
        except _INVENTORY_ERRORS as exc:
            logger.bind(error_type=type(exc).__name__).warning("Reading digest scheduler could not register a timer")
            return None

    def _changed(self, user_id: int, schedule_id: str) -> None:
        """Keep an older in-flight page from overriding an immediately applied mutation."""
        if self._edited_during_scan is not None:
            self._edited_during_scan.add((user_id, schedule_id))

    async def _run_schedule(self, schedule_id: str, user_id: int | None = None) -> None:
        owner = user_id if user_id is not None else int(core_settings.get("SINGLE_USER_FIXED_ID", 1))
        async with _reading_digest_run_slot(schedule_id, owner):
            await self._run_schedule_locked(schedule_id, owner)

    async def _run_schedule_locked(self, schedule_id: str, owner: int) -> None:
        with contextlib.ExitStack() as stack:
            try:
                db = stack.enter_context(self._get_db(owner))
                schedule = db.get_reading_digest_schedule(schedule_id)
            except _READING_DIGEST_NONCRITICAL_EXCEPTIONS:
                return
            await self._enqueue_schedule(db, schedule_id, schedule)

    async def _enqueue_schedule(
        self, db: CollectionsDatabase, schedule_id: str, schedule: ReadingDigestScheduleRow | None
    ) -> None:
        if not schedule or not schedule.enabled:
            return

        try:
            tz = schedule.timezone or os.getenv("READING_DIGEST_SCHEDULER_TZ", "UTC")
            trigger = CronTrigger.from_crontab(schedule.cron, timezone=tz)
        except _READING_DIGEST_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning("Reading digest scheduler invalid cron for {}: {}", schedule_id, exc)
            return

        now = datetime.now(trigger.timezone)
        expected_next_raw = schedule.next_run_at or None
        scheduled_dt = None
        if expected_next_raw:
            try:
                scheduled_dt = datetime.fromisoformat(expected_next_raw)
                if scheduled_dt.tzinfo is None:
                    scheduled_dt = scheduled_dt.replace(tzinfo=trigger.timezone)
            except _READING_DIGEST_NONCRITICAL_EXCEPTIONS:
                scheduled_dt = None
        if scheduled_dt is None:
            scheduled_dt = trigger.get_next_fire_time(None, now)
        if scheduled_dt is None:
            logger.warning("Reading digest scheduler could not determine run slot for {}", schedule_id)
            return

        now_for_next = max(now, scheduled_dt + timedelta(seconds=1))
        next_dt = trigger.get_next_fire_time(scheduled_dt, now_for_next)
        next_iso = next_dt.isoformat() if next_dt else None
        claimed = False
        try:
            claimed = db.try_claim_reading_digest_run(
                schedule_id,
                expected_next_run_at=expected_next_raw,
                next_run_at=next_iso,
                last_run_at=datetime.now(timezone.utc).isoformat(),
                last_status="pending",
                disallow_statuses=("pending", "queued", "running"),
            )
        except _READING_DIGEST_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("Reading digest scheduler claim failed for {}: {}", schedule_id, exc)
        if not claimed:
            logger.info("Reading digest schedule already claimed: schedule_id={}", schedule_id)
            return

        try:
            latest = db.get_reading_digest_schedule(schedule_id)
        except _READING_DIGEST_NONCRITICAL_EXCEPTIONS:
            latest = None
        if not latest or not latest.enabled:
            with contextlib.suppress(_READING_DIGEST_NONCRITICAL_EXCEPTIONS):
                db.set_reading_digest_history(schedule_id, last_status="skipped_disabled")
            return
        schedule = latest

        try:
            if schedule.require_online:
                sm = await get_session_manager()
                sessions = await sm.get_active_sessions(int(schedule.user_id))
                if not sessions:
                    try:
                        db.set_reading_digest_history(
                            schedule_id,
                            last_status="skipped_offline",
                            next_run_at=next_iso,
                        )
                    except _READING_DIGEST_NONCRITICAL_EXCEPTIONS:
                        db.set_reading_digest_history(schedule_id, last_status="skipped_offline")
                    return
        except _READING_DIGEST_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("Reading digest presence gating failed for {}: {}", schedule_id, exc)

        payload = {
            "schedule_id": schedule.id,
            "user_id": schedule.user_id,
            "tenant_id": schedule.tenant_id,
        }
        try:
            run_slot = expected_next_raw or scheduled_dt.isoformat()
            job = self._jobs.create_job(
                domain=READING_DIGEST_DOMAIN,
                queue=reading_digest_queue(),
                job_type=READING_DIGEST_JOB_TYPE,
                payload=payload,
                owner_user_id=int(schedule.user_id),
                idempotency_key=f"reading_digest:{schedule.user_id}:{schedule.id}:{run_slot}",
            )
            logger.info("Reading digest schedule queued: schedule_id={} job_id={}", schedule_id, job.get("id"))
            with contextlib.suppress(_READING_DIGEST_NONCRITICAL_EXCEPTIONS):
                db.set_reading_digest_history(schedule_id, last_status="queued")
        except _READING_DIGEST_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning("Reading digest schedule enqueue failed: {}", exc)
            with contextlib.suppress(_READING_DIGEST_NONCRITICAL_EXCEPTIONS):
                db.set_reading_digest_history(schedule_id, last_status="error")

    # CRUD wrappers
    def create(
        self,
        *,
        tenant_id: str,
        user_id: str,
        name: str | None,
        cron: str,
        timezone: str | None,
        enabled: bool,
        require_online: bool,
        filters: dict[str, Any],
        template_id: int | None,
        template_name: str | None,
        format: str,
        retention_days: int | None,
    ) -> str:
        sid = __import__("uuid").uuid4().hex
        with self._get_db(int(user_id)) as db:
            db.create_reading_digest_schedule(
                id=sid,
                tenant_id=tenant_id,
                name=name,
                cron=cron,
                timezone=timezone,
                enabled=enabled,
                require_online=require_online,
                filters=filters,
                template_id=template_id,
                template_name=template_name,
                format=format,
                retention_days=retention_days,
            )
            self._changed(int(user_id), sid)
            schedule = db.get_reading_digest_schedule(sid)
            if schedule and schedule.enabled:
                self._add_job(schedule, int(user_id))
        return sid

    def update(self, schedule_id: str, patch: dict[str, Any], *, user_id: int | None = None) -> bool:
        schedule = self.get(schedule_id, user_id=user_id)
        if not schedule:
            return False
        self.update_existing(schedule, patch)
        return True

    def update_existing(
        self, schedule: ReadingDigestScheduleRow, patch: dict[str, Any]
    ) -> ReadingDigestScheduleRow:
        """Use the row returned by the owner-scoped write to update the timer."""
        schedule_id = schedule.id
        owner = int(schedule.user_id)
        with self._get_db(owner) as db:
            schedule = db.update_reading_digest_schedule(schedule_id, patch)
            self._changed(owner, schedule_id)
        if schedule.enabled:
            if self._add_job(schedule, owner):
                # Saving the next fire also changes updated_at and can lose a revision race.
                with self._get_db(owner) as db:
                    return db.get_reading_digest_schedule(schedule_id)
        else:
            try:
                if self._aps:
                    self._aps.remove_job(self._timer_id(int(schedule.user_id), schedule_id))
            except _READING_DIGEST_NONCRITICAL_EXCEPTIONS:
                pass
        return schedule

    def delete(self, schedule_id: str, *, user_id: int | None = None) -> bool:
        schedule = self.get(schedule_id, user_id=user_id)
        return schedule is not None and self.delete_existing(schedule)

    def delete_existing(self, schedule: ReadingDigestScheduleRow) -> bool:
        """Delete the authorized digest without a second owner lookup."""
        schedule_id = schedule.id
        owner = int(schedule.user_id)
        with self._get_db(owner) as db:
            removed = db.delete_reading_digest_schedule(schedule_id)
        if removed:
            self._changed(owner, schedule_id)
            if self._aps:
                with contextlib.suppress(_READING_DIGEST_NONCRITICAL_EXCEPTIONS):
                    self._aps.remove_job(self._timer_id(owner, schedule_id))
        return removed

    def get(self, schedule_id: str, *, user_id: int | None = None) -> ReadingDigestScheduleRow | None:
        owners = [user_id] if user_id is not None else sorted(self._enumerate_user_ids()[0])
        for owner in owners:
            try:
                with self._get_db(owner) as db:
                    return db.get_reading_digest_schedule(schedule_id)
            except _READING_DIGEST_NONCRITICAL_EXCEPTIONS:
                continue
        return None

    def list(self, *, tenant_id: str, user_id: str, limit: int = 50, offset: int = 0) -> list[ReadingDigestScheduleRow]:
        try:
            with self._get_db(int(user_id)) as db:
                rows, _total = db.list_reading_digest_schedules(tenant_id=tenant_id, limit=limit, offset=offset)
                return rows
        except _READING_DIGEST_NONCRITICAL_EXCEPTIONS:
            return []


_INSTANCE: _ReadingDigestScheduler | None = None


def get_reading_digest_scheduler() -> _ReadingDigestScheduler:
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = _ReadingDigestScheduler()
    return _INSTANCE


async def start_reading_digest_scheduler(enabled: bool | None = None) -> asyncio.Task | None:
    if enabled is None:
        enabled = env_flag_enabled("READING_DIGEST_SCHEDULER_ENABLED")
    if not enabled:
        return None
    svc = get_reading_digest_scheduler()
    await svc.start()

    async def _noop() -> None:
        while True:
            await asyncio.sleep(60)

    task = asyncio.create_task(_noop(), name="reading_digest_scheduler")
    return task


async def stop_reading_digest_scheduler(task: asyncio.Task | None) -> None:
    try:
        if task:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
    except _READING_DIGEST_NONCRITICAL_EXCEPTIONS:
        pass
    with contextlib.suppress(_READING_DIGEST_NONCRITICAL_EXCEPTIONS):
        await get_reading_digest_scheduler().stop()
