"""
Workflows Scheduler service

Provides a lightweight recurring scheduler (cron-based) that enqueues
`workflow_run` tasks into the core Scheduler and persists definitions
in the Workflows Scheduler DB. Watchlist jitter belongs to the active trigger.
Skipped runs report that timer's next occurrence, including its actual delay.

Env:
  WORKFLOWS_SCHEDULER_ENABLED=false  -> opt out of startup (enabled by default)
  WORKFLOWS_SCHEDULER_TZ=<IANA>      -> default timezone (e.g., UTC)
  WATCHLISTS_SCHEDULER_JITTER_SEC=90 -> maximum watchlist delay in seconds (0 disables)
"""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import datetime as dt
import json
import os
import threading
from collections.abc import Awaitable, Callable
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, TypeGuard
from uuid import uuid4

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.schedulers.base import STATE_PAUSED, STATE_RUNNING
from apscheduler.triggers.cron import CronTrigger
from loguru import logger

from tldw_Server_API.app.core.Agent_Client_Protocol.run_controls import RunControlError, sandbox_required
from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError as AuthNZDatabaseError
from tldw_Server_API.app.core.AuthNZ.exceptions import SessionError
from tldw_Server_API.app.core.AuthNZ.session_manager import get_session_manager
from tldw_Server_API.app.core.config import settings as core_settings
from tldw_Server_API.app.core.config_sections.workflows import scheduled_virtual_keys_enabled
from tldw_Server_API.app.core.DB_Management.backends.base import (
    BackendType,
)
from tldw_Server_API.app.core.DB_Management.backends.base import (
    DatabaseError as BackendDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import (
    WorkflowSchedule,
    WorkflowsSchedulerDB,
)
from tldw_Server_API.app.core.Scheduler import Scheduler, SchedulerError, get_global_scheduler
from tldw_Server_API.app.core.Scheduler.handlers import (
    acp as _ensure_acp_handlers,  # noqa: F401 - importing the handler registers acp_run
)
from tldw_Server_API.app.core.Scheduler.handlers import (
    watchlists as _ensure_watchlists,  # noqa: F401 - importing the handler registers watchlist_run
)
from tldw_Server_API.app.core.Scheduler.handlers import (
    workflows as workflow_handler,
)
from tldw_Server_API.app.core.Scheduler.recurring_skip import (
    RecurringOverlap,
    RecurringScheduleChanged,
    RecurringSkip,
)
from tldw_Server_API.app.core.testing import env_flag_enabled
from tldw_Server_API.app.services._scheduler_common import enumerate_user_ids_with_status_cached
from tldw_Server_API.app.services.recurring_schedule_inventory import ScheduleStoreInventory

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import JobRow, WatchlistsDatabase

from .recurring_cron import RecurringCronExecutor, RecurringCronTrigger, occurrence_key

_WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS = (
    asyncio.TimeoutError,
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    builtins.TimeoutError,
    TypeError,
    ValueError,
    UnicodeDecodeError,
    BackendDatabaseError,
    SchedulerError,
)


class InvalidScheduleTarget(ValueError):
    """A recurring schedule cannot deliver a runnable task to its worker."""


class ScheduleDisappearedAfterUpdate(RuntimeError):
    """A schedule update succeeded, but the row disappeared or changed scope before timer sync."""


def _is_saved_target(workflow_id: int, tenant_id: str, user_id: str) -> bool:
    """Look up the active, owned definition in the workflow worker's store."""
    db = workflow_handler._get_wf_db()
    try:
        definition = db.get_definition(workflow_id)
        if not (
            definition
            and definition.is_active
            and definition.tenant_id == tenant_id
            and str(definition.owner_id) == user_id
        ):
            return False
        try:
            return isinstance(json.loads(definition.definition_json), dict)
        except (TypeError, ValueError):
            return False
    finally:
        # PostgreSQL uses the shared content pool. Only the local handle is ours.
        if db.backend is None:
            db.close()


def _requires_workflow_id(workflow_id: int | None, inputs: dict[str, Any]) -> TypeGuard[int]:
    """Validate the discriminator before storing or submitting a schedule."""
    if not isinstance(inputs, dict):
        raise InvalidScheduleTarget("Schedule inputs must be an object")
    job_id = inputs.get("watchlist_job_id")
    if job_id:
        if isinstance(job_id, str) and job_id.isascii() and job_id.isdecimal() and len(job_id) <= 19:
            job_id = int(job_id)
        if type(job_id) is not int or not 0 < job_id < 2**63:
            raise InvalidScheduleTarget("A positive watchlist_job_id is required")
        return False
    if type(workflow_id) is not int or not 0 < workflow_id < 2**63:
        raise InvalidScheduleTarget("A saved workflow_id is required for a recurring workflow")
    return True


async def validate_schedule_target(
    workflow_id: int | None, inputs: dict[str, Any], tenant_id: str, user_id: str
) -> None:
    """Match the worker's owner and tenant checks before admitting a saved workflow."""
    if _requires_workflow_id(workflow_id, inputs) and not await asyncio.to_thread(
        _is_saved_target, workflow_id, tenant_id, user_id
    ):
        raise InvalidScheduleTarget("Saved workflow unavailable for this schedule")


def build_schedule_payload(schedule: WorkflowSchedule) -> dict[str, Any]:
    """Build the Scheduler payload for a recurring workflow schedule.

    The returned payload preserves the workflow id, user/tenant routing fields,
    execution mode, validation mode, and decoded inputs. Malformed persisted
    ``inputs_json`` is treated as an empty dict so one corrupt schedule row does
    not abort a scheduler fire.
    """
    try:
        inputs = json.loads(schedule.inputs_json or "{}")
    except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(
            "Workflows scheduler: malformed inputs_json for schedule {}: {}",
            schedule.id,
            exc,
        )
        inputs = {}
    if schedule.managed_watchlist_job_id is not None:
        inputs = {
            **(inputs if isinstance(inputs, dict) else {}),
            "watchlist_job_id": schedule.managed_watchlist_job_id,
        }
    return {
        "workflow_id": schedule.workflow_id,
        "inputs": inputs,
        "user_id": schedule.user_id,
        "tenant_id": schedule.tenant_id,
        "mode": schedule.run_mode,
        "validation_mode": schedule.validation_mode,
    }


def resolve_schedule_submission_target(payload: dict[str, Any]) -> tuple[str, str]:
    """Return the Scheduler handler and queue for a schedule payload.

    Watchlist-backed schedules are identified by ``inputs.watchlist_job_id`` and
    route to the watchlists queue; all other schedules route to the workflows
    queue as standard workflow runs.
    """
    inputs = payload.get("inputs")
    if isinstance(inputs, dict) and inputs.get("watchlist_job_id"):
        return "watchlist_run", "watchlists"
    return "workflow_run", "workflows"


async def ensure_schedule_queue_worker(core: Scheduler, queue_name: str) -> None:
    """Require capacity on local worker pools and respect submit-only deployments."""
    pool = core.worker_pool
    if pool is None:
        # start_workers=False delegates consumption to a separate worker process.
        return
    workers = pool.get_status().get("workers_by_queue", {})
    if workers.get(queue_name, 0) < 1:
        if await core.scale_workers(1, queue_name) < 1:
            raise SchedulerError(f"No worker capacity for queue {queue_name}")


_CRON_LEASE = "workflows:recurring-cron"


class InvalidScheduleTiming(ValueError):
    """The effective cron expression or time zone is invalid."""


def schedule_tenant_id(current_user: Any) -> str:
    """Match Workflows routing for absent or blank tenant claims."""
    tenant_id = getattr(current_user, "tenant_id", None)
    if tenant_id is None:
        return "default"
    return str(tenant_id).strip() or "default"


def schedule_cron_trigger(cron: str, timezone: str | None) -> RecurringCronTrigger:
    """Build the trigger used to validate and run a recurring schedule."""
    zone = os.getenv("WORKFLOWS_SCHEDULER_TZ", "UTC") if timezone is None else timezone
    if not zone:
        raise InvalidScheduleTiming("Invalid cron or timezone. Timezone must be an IANA name.")
    try:
        return RecurringCronTrigger.from_crontab(cron, timezone=zone)
    except (LookupError, TypeError, ValueError) as exc:
        raise InvalidScheduleTiming(f"Invalid cron or timezone. Timezone must be an IANA name. Details: {exc}") from exc


def _next_run_iso(schedule: WorkflowSchedule, scheduler: AsyncIOScheduler | None = None) -> str | None:
    """Use the registered fire time, including jitter, or estimate for a direct run."""
    try:
        job = scheduler.get_job(schedule.id) if scheduler is not None else None
        if job is not None:
            return job.next_run_time.isoformat() if job.next_run_time else None
        trigger = schedule_cron_trigger(schedule.cron, schedule.timezone or None)
        nxt = trigger.get_next_fire_time(None, datetime.now(trigger.timezone))
        return nxt.isoformat() if nxt else None
    except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS:
        return None


class _WFRecurringScheduler:
    _cron_heartbeat: float = 5
    _draining_confirmations = False

    def __init__(self) -> None:
        self._core_scheduler: Scheduler | None = None
        self._aps: AsyncIOScheduler | None = None
        self._cron_executor: RecurringCronExecutor | None = None
        self._db = WorkflowsSchedulerDB()
        self._lock = asyncio.Lock()
        self._scan_lock = asyncio.Lock()
        self._started = False
        self._db_cache: dict[int, WorkflowsSchedulerDB] = {}
        self._sqlite_stores: dict[str | None, WorkflowsSchedulerDB] = {}
        self._rescan_task: asyncio.Task | None = None
        self._confirmations: set[asyncio.Task[None]] = set()
        self._research_wait_cursor: str | None = None
        self._schedule_sources: dict[str, int] = {}
        self._changes_during_scan: set[str] | None = None

    async def start(self) -> None:
        async with self._lock:
            if self._started:
                return
            # Rebuild DB handles on each cold start to pick up env/path changes.
            self._db_cache.clear()
            self._sqlite_stores.clear()
            previous_db = self._db
            self._db = WorkflowsSchedulerDB()
            if previous_db.backend.config.backend_type == BackendType.POSTGRESQL:
                previous_db.backend.get_pool().close_all()
            # Start or reuse the global core job scheduler (workers)
            self._core_scheduler = await get_global_scheduler()
            # Start APScheduler for cron
            tz = os.getenv("WORKFLOWS_SCHEDULER_TZ", "UTC")
            self._cron_executor = RecurringCronExecutor(self._confirm_cron_batch)
            self._aps = AsyncIOScheduler(timezone=tz, executors={"default": self._cron_executor})
            self._aps.start(paused=True)
            await self._refresh_cron_owner()
            # Periodic rescan to pick up new/removed schedules
            try:
                interval = max(1, int(os.getenv("WORKFLOWS_SCHEDULER_RESCAN_SEC", "30") or 30))
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS:
                interval = 30
            leadership = self._core_scheduler.leader_election
            self._cron_heartbeat = max(1, min(5, leadership.config.leader_ttl_seconds // 3)) if leadership else 5

            async def _rescan_loop():
                loop = asyncio.get_running_loop()
                next_scan = loop.time() + interval
                while True:
                    try:
                        await asyncio.sleep(min(interval, self._cron_heartbeat))
                        if await self._refresh_cron_owner() and loop.time() >= next_scan:
                            await self._rescan_once()
                            await self._recover_research_waits()
                            next_scan = loop.time() + interval
                    except asyncio.CancelledError:
                        break
                    except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                        logger.debug(f"Workflows scheduler: rescan error: {e}")
            self._rescan_task = asyncio.create_task(_rescan_loop(), name="workflows_scheduler_rescan")
            self._started = True
            logger.info("Workflows recurring scheduler started")

    async def _refresh_cron_owner(self) -> bool:
        """Resume only the APScheduler holding the shared recurring-dispatch lease."""
        leadership = self._core_scheduler.leader_election if self._core_scheduler else None
        if self._aps is None or leadership is None:
            return False
        if self._aps.state == STATE_RUNNING:
            if await leadership.is_leader(_CRON_LEASE):
                return True
            self._aps.pause()
        if not await leadership.acquire_leadership(_CRON_LEASE):
            return False
        if self._aps.state == STATE_PAUSED:
            self._aps.remove_all_jobs()
            await self._load_all()
            await self._recover_research_waits()
            self._aps.resume()
        return True

    async def _may_submit_cron(self) -> bool:
        if self._aps is None or self._aps.state != STATE_RUNNING:
            return False
        return await self._holds_cron_lease()

    async def _holds_cron_lease(self) -> bool:
        leadership = self._core_scheduler.leader_election if self._core_scheduler else None
        return leadership is not None and await leadership.is_leader(_CRON_LEASE)

    async def stop(self) -> None:
        async with self._lock:
            try:
                if self._rescan_task:
                    self._rescan_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await self._rescan_task
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Workflows scheduler: rescan task cancel failed: {e}")
            self._rescan_task = None
            async with self._scan_lock:
                try:
                    if self._aps:
                        self._aps.pause()
                        self._aps.shutdown(wait=False)
                except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                    logger.debug(f"Workflows scheduler: APS shutdown failed: {e}")
                pending = tuple(self._confirmations)
                if pending:
                    # Pausing stops new submissions, but skips already decided by
                    # APS must reach the cursor before we surrender the lease.
                    self._draining_confirmations = True
                    try:
                        await asyncio.gather(*pending, return_exceptions=True)
                    finally:
                        self._draining_confirmations = False
                try:
                    if self._core_scheduler:
                        leadership = self._core_scheduler.leader_election
                        if leadership is not None:
                            await leadership.release_leadership(_CRON_LEASE)
                        await self._core_scheduler.stop()
                except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                    logger.debug(f"Workflows scheduler: core scheduler stop failed: {e}")
                self._aps = None
                self._core_scheduler = None
                # Ensure per-user DB handles are rebuilt on next start so tests/env
                # changes (e.g. USER_DB_BASE_DIR) do not leak stale scheduler paths.
                self._db_cache.clear()
                self._sqlite_stores.clear()
                self._started = False
                logger.info("Workflows recurring scheduler stopped")

    async def _load_all(self) -> None:
        """Register schedules from the available durable stores."""
        try:
            await self._reconcile_schedules(remove_missing=False)
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"Workflows scheduler load_all failed: {e}")

    def _schedule_scan_user_ids(self) -> list[int]:
        return sorted(self._schedule_store_inventory().owners)

    def _schedule_store_inventory(self) -> ScheduleStoreInventory:
        if self._db.backend.config.backend_type == BackendType.POSTGRESQL:
            return ScheduleStoreInventory({DatabasePaths.get_single_user_id()})
        return self._local_schedule_store_inventory()

    def _local_schedule_user_ids(self) -> list[int]:
        return sorted(self._local_schedule_store_inventory().owners)

    @staticmethod
    def _local_schedule_store_inventory() -> ScheduleStoreInventory:
        inventory = ScheduleStoreInventory({DatabasePaths.get_single_user_id()})
        try:
            # The generic local inventory creates its base directory; discovery here must not.
            base = DatabasePaths.resolve_user_db_base_dir()
            owners, inventory.complete = enumerate_user_ids_with_status_cached(base)
            inventory.owners.update(owners)
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS:
            inventory.complete = False
        if not inventory.complete:
            logger.warning("Workflows scheduler owner discovery was incomplete")
        return inventory

    def _get_db(self, user_id: int) -> WorkflowsSchedulerDB:
        """Reuse one handle per physical scheduler database."""
        config = self._db.backend.config
        if config.backend_type == BackendType.POSTGRESQL:
            return self._db
        cached = self._db_cache.get(user_id)
        if cached is not None:
            return cached
        path = WorkflowsSchedulerDB.resolve_config(user_id).sqlite_path
        db: WorkflowsSchedulerDB | None
        if path == config.sqlite_path:
            db = self._db
        else:
            db = self._sqlite_stores.get(path)
            if db is None:
                db = self._sqlite_stores.setdefault(path, WorkflowsSchedulerDB(user_id=user_id))
        return self._db_cache.setdefault(user_id, db)

    def _existing_schedule_store(self, user_id: int) -> contextlib.AbstractContextManager[WorkflowsSchedulerDB | None]:
        if self._db.backend.config.backend_type == BackendType.POSTGRESQL:
            return contextlib.nullcontext(self._db)
        return WorkflowsSchedulerDB.open_existing_sqlite(user_id)

    def _list_registered_schedules(self, user_id: int) -> list[WorkflowSchedule]:
        """Return every persisted schedule visible in a user's scheduler DB.

        Shared backends can expose schedules for more than one owner through a
        single DB handle, so this intentionally uses ``user_id=None`` and pages
        until the DB returns a short page.
        """
        page_size = 1000
        offset = 0
        schedules: list[WorkflowSchedule] = []
        with self._existing_schedule_store(user_id) as db:
            if db is None:
                return schedules
            while True:
                page = db.list_all_schedules(user_id=None, limit=page_size, offset=offset)
                schedules.extend(page)
                if len(page) < page_size:
                    return schedules
                offset += len(page)

    @staticmethod
    def _resolve_schedule_owner_id(schedule: WorkflowSchedule, *, fallback_user_id: int) -> int:
        """Resolve the owner user id stored on a schedule.

        Older rows can contain malformed owner values; in that case the caller's
        enumerated user id is used so scheduling can continue.
        """
        try:
            return int(schedule.user_id)
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS:
            return fallback_user_id

    async def _recover_research_waits(self) -> None:
        from tldw_Server_API.app.core.Workflows.research_wait_bridge import schedule_research_wait_recovery

        try:
            self._research_wait_cursor = await schedule_research_wait_recovery(self._research_wait_cursor)
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS:
            logger.exception("Workflow research wait recovery scan failed")

    async def _rescan_once(self) -> None:
        if not self._aps:
            return
        if await self._may_submit_cron():
            await self._recover_schedule_retirements()
        await self._reconcile_schedules(remove_missing=True)

    def _read_schedule_stores(self) -> tuple[ScheduleStoreInventory, dict[int, list[WorkflowSchedule]]]:
        """Discover stores and read one paginated snapshot of each physical database."""
        inventory = self._schedule_store_inventory()
        postgres = self._db.backend.config.backend_type == BackendType.POSTGRESQL
        sources: dict[str | None, int] = {}
        schedules: dict[int, list[WorkflowSchedule]] = {}
        for uid in sorted(inventory.owners):
            try:
                cached = self._db_cache.get(uid)
                if postgres:
                    path = None
                elif cached is not None:
                    path = cached.backend.config.sqlite_path
                else:
                    path = WorkflowsSchedulerDB.resolve_config(uid).sqlite_path
                if path in sources:
                    if sources[path] in inventory.failed_reads:
                        inventory.failed_reads.add(uid)
                    continue
                sources[path] = uid
                schedules[uid] = self._list_registered_schedules(uid)
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Workflows scheduler: list_schedules failed for user {uid}: {e}")
                inventory.failed_reads.add(uid)
        # A previously discovered owner can disappear while another owner
        # still maps to its temporarily unreadable SQLite store.
        failed_paths = {path for path, uid in sources.items() if uid in inventory.failed_reads}
        if failed_paths and not postgres:
            inventory.failed_reads.update(
                uid for uid, db in self._db_cache.copy().items()
                if db.backend.config.sqlite_path in failed_paths
            )
        return inventory, schedules

    async def _reconcile_schedules(self, *, remove_missing: bool) -> None:
        async with self._scan_lock:
            aps = self._aps
            if remove_missing and aps is None:
                return
            changed: set[str] = set()
            self._changes_during_scan = changed
            read = asyncio.create_task(asyncio.to_thread(self._read_schedule_stores))
            try:
                inventory, schedules = await asyncio.shield(read)
            except asyncio.CancelledError:
                # Join the reader before shutdown can clear its DB handles.
                with contextlib.suppress(*_WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS):
                    await read
                raise
            finally:
                self._changes_during_scan = None
            if aps is not self._aps:
                return

            desired = changed.copy()
            for uid, items in schedules.items():
                for schedule in items:
                    if not schedule.enabled or schedule.id in desired:
                        continue
                    desired.add(schedule.id)
                    self._schedule_sources[schedule.id] = uid
                    owner = self._resolve_schedule_owner_id(schedule, fallback_user_id=uid)
                    if schedule.acp_config_json:
                        self._add_acp_job(schedule, owner)
                    else:
                        self._add_job(schedule, owner)
            if remove_missing and aps is not None:
                self._remove_missing_jobs(aps, inventory, desired)
            elif loaded := len(desired) - len(changed):
                logger.info("Workflows scheduler: registered {} schedule(s)", loaded)

    def _remove_missing_jobs(
        self, aps: AsyncIOScheduler, inventory: ScheduleStoreInventory, desired: set[str]
    ) -> None:
        # Remove jobs that no longer exist or are disabled
        try:
            jobs = {job.id: job for job in aps.get_jobs()}
            # A legacy SQLite store can contain another user's schedules. Use
            # the physical source from the last scan while keeping callback ownership intact.
            self._schedule_sources = {sid: uid for sid, uid in self._schedule_sources.items() if sid in jobs}
            shared_owner = (
                DatabasePaths.get_single_user_id() if self._db.backend.config.backend_type == BackendType.POSTGRESQL else None
            )
            for jid in jobs.keys() - desired:
                args = jobs[jid].args
                source = self._schedule_sources.get(jid, args[1] if len(args) > 1 else None)
                if shared_owner is not None:
                    source = shared_owner
                if not inventory.can_remove_missing(source):
                    continue
                try:
                    aps.remove_job(jid)
                    self._schedule_sources.pop(jid, None)
                except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                    logger.debug(f"Workflows scheduler: failed to remove job {jid}: {e}")
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"Workflows scheduler: failed to reconcile jobs: {e}")

    async def _recover_schedule_retirements(self) -> None:
        """Keep store contexts on one worker and lease renewal on the scheduler loop."""
        loop = asyncio.get_running_loop()
        stopped = threading.Event()

        def still_leader() -> bool:
            if stopped.is_set():
                return False
            check = asyncio.run_coroutine_threadsafe(self._may_submit_cron(), loop)
            return check.result() and not stopped.is_set()

        worker = asyncio.create_task(asyncio.to_thread(self._retire_pending_schedules, still_leader))
        try:
            # Discovery can outlast the lease before the first per-row check.
            while not worker.done():
                done, _ = await asyncio.wait({worker}, timeout=self._cron_heartbeat)
                if not done and not await self._may_submit_cron():
                    stopped.set()
                    if self._aps and self._aps.state == STATE_RUNNING:
                        self._aps.pause()
                    break
            await asyncio.shield(worker)
        except asyncio.CancelledError:
            stopped.set()
            with contextlib.suppress(*_WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS):
                await worker
            raise

    def _retire_pending_schedules(self, still_leader: Callable[[], bool]) -> None:
        """Discover retirement journals and check leadership before each retirement."""
        from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

        shared_scheduler = self._db.backend.config.backend_type == BackendType.POSTGRESQL
        try:
            content = WatchlistsDatabase.shared_retirement_backend()
            if content is not None:
                with scoped_context(user_id=None, is_admin=True):
                    known = WatchlistsDatabase.list_shared_retirement_owners(content)
                owners = [int(owner) for owner in known if owner.isascii() and owner.isdecimal() and not owner.startswith("0")]
            else:
                owners = self._local_schedule_user_ids() if shared_scheduler else self._schedule_scan_user_ids()
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS:
            logger.warning("Watchlist schedule retirement discovery unavailable")
            return

        for owner in owners:
            try:
                with scoped_context(user_id=owner), WatchlistsDatabase.open_retirement_store(
                    owner, shared_backend=content,
                ) as db:
                    if db is None or not (pending := db.list_schedule_retirements()):
                        continue
                    with self._existing_schedule_store(owner) as store:
                        if store is None:
                            continue
                        delete = partial(store.delete_schedule, user_id=str(owner))
                        for job_id, schedule_id in pending:
                            if not still_leader():
                                return
                            _retire_watchlist_schedule(db, job_id, schedule_id, store, delete)
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS:
                logger.warning("Watchlist schedule retirement remains pending for owner {}", owner)

    def _add_job(self, schedule: WorkflowSchedule, user_id: int | None = None) -> None:
        """Register an APScheduler job for a recurring workflow schedule."""
        if not self._aps:
            return
        try:
            try:
                trigger = schedule_cron_trigger(schedule.cron, schedule.timezone or None)
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                logger.warning(f"Invalid cron for schedule {schedule.id}: {e}")
                if self._aps.get_job(schedule.id) is not None:
                    self._aps.remove_job(schedule.id)
                return

            # Per-job concurrency: skip vs queue
            # - skip: max_instances=1, coalesce=True
            # - queue: allow overlap (max_instances>1), coalesce=False
            if (schedule.concurrency_mode or "skip").lower() == "queue":
                max_instances = 3
                coalesce = False if schedule.coalesce is None else bool(schedule.coalesce)
            else:
                max_instances = 1
                coalesce = True if schedule.coalesce is None else bool(schedule.coalesce)

            misfire_grace_time = 300 if schedule.misfire_grace_sec is None else int(schedule.misfire_grace_sec)
            # Pass user_id so run handler can pick correct per-user DB
            effective_uid = user_id if user_id is not None else int(schedule.user_id)
            # Determine jitter: prefer enabling for watchlist jobs to avoid the "on the hour" thundering herd
            jitter_sec = 0
            try:
                raw_inputs = __import__("json").loads(schedule.inputs_json or "{}")
                is_watchlist = isinstance(raw_inputs, dict) and bool(raw_inputs.get("watchlist_job_id"))
                if is_watchlist:
                    try:
                        jitter_env = os.getenv("WATCHLISTS_SCHEDULER_JITTER_SEC", "90")
                        jitter_sec = int(jitter_env) if str(jitter_env).strip() else 90
                        if jitter_sec < 0:
                            jitter_sec = 0
                    except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                        logger.debug(f"Workflows scheduler: invalid WATCHLISTS_SCHEDULER_JITTER_SEC: {e}")
                        jitter_sec = 90
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Workflows scheduler: watchlist jitter parse failed: {e}")
                jitter_sec = 0

            # Persist jitter metadata for watchlist schedules
            try:
                if jitter_sec != schedule.jitter_sec:
                    self._get_db(self._schedule_sources.get(schedule.id, effective_uid)).update_schedule(
                        schedule.id, {"jitter_sec": jitter_sec}, expected=schedule,
                    )
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Workflows scheduler: failed to persist jitter for {schedule.id}: {e}")

            trigger.spread(schedule.id, jitter_sec)
            self._register_cron_job(
                schedule, effective_uid, self._run_schedule, trigger,
                max_instances=max_instances, coalesce=coalesce, misfire_grace_time=misfire_grace_time,
            )
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
            logger.warning(f"Failed to add schedule job {schedule.id}: {e}")

    def _add_acp_job(self, schedule: WorkflowSchedule, user_id: int | None = None) -> None:
        """Register an APScheduler job for an ACP agent schedule.

        Similar to ``_add_job`` but submits an ``acp_run`` task instead of
        ``workflow_run``, using the ACP-specific configuration stored in
        ``acp_config_json``.
        """

        if not self._aps:
            return
        try:

            try:
                trigger = schedule_cron_trigger(schedule.cron, schedule.timezone or None)
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                logger.warning(f"Invalid cron for ACP schedule {schedule.id}: {e}")
                if self._aps.get_job(schedule.id) is not None:
                    self._aps.remove_job(schedule.id)
                return

            # Concurrency settings -- ACP jobs default to skip
            if (schedule.concurrency_mode or "skip").lower() == "queue":
                max_instances = 3
                coalesce = False if schedule.coalesce is None else bool(schedule.coalesce)
            else:
                max_instances = 1
                coalesce = True if schedule.coalesce is None else bool(schedule.coalesce)

            misfire_grace_time = 300 if schedule.misfire_grace_sec is None else int(schedule.misfire_grace_sec)
            effective_uid = user_id if user_id is not None else int(schedule.user_id)

            self._register_cron_job(
                schedule, effective_uid, self._run_acp_schedule, trigger,
                max_instances=max_instances, coalesce=coalesce, misfire_grace_time=misfire_grace_time,
            )
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
            logger.warning(f"Failed to add ACP schedule job {schedule.id}: {e}")

    @staticmethod
    def _cron_definition(schedule: WorkflowSchedule) -> tuple[str, str | None, bool, str]:
        return schedule.cron, schedule.timezone, bool(schedule.acp_config_json), schedule.tenant_id

    def _register_cron_job(
        self, schedule: WorkflowSchedule, user_id: int, callback: Callable[..., Awaitable[bool | None]],
        trigger: RecurringCronTrigger, *, max_instances: int, coalesce: bool, misfire_grace_time: int,
    ) -> None:
        if self._aps is None:
            return
        job = self._aps.get_job(schedule.id)
        args = (schedule.id, user_id)
        kwargs = {"expected_cron": self._cron_definition(schedule)}
        # APScheduler rejects zero. Disable its elapsed-time check only for
        # zero grace, which RecurringCronExecutor checks at cron resolution.
        options = {
            "max_instances": max_instances,
            "coalesce": coalesce,
            "misfire_grace_time": misfire_grace_time or None,
        }
        db = self._get_db(self._schedule_sources.get(schedule.id, user_id))
        cursor = schedule.dispatch_cursor
        now = datetime.now(dt.timezone.utc)
        due = trigger.delivery_time(datetime.fromisoformat(cursor)) if cursor else None
        if due is None:
            # Pre-upgrade non-jittered schedules already stored an exact APS
            # due time. Random legacy jitter has no recoverable nominal slot.
            earliest = now
            if not trigger.jitter and schedule.next_run_at:
                with contextlib.suppress(ValueError):
                    stored = datetime.fromisoformat(schedule.next_run_at)
                    if stored.tzinfo is not None:
                        earliest = stored
            due = trigger.get_next_fire_time(None, earliest)
        if misfire_grace_time == 0:
            now = trigger.delivery_second(now)
        # Bound restart enumeration by the delivery window. Older slots have
        # already missed their grace period. Persist UTC for cross-store CAS.
        if due is not None and due < now - dt.timedelta(seconds=misfire_grace_time):
            due = trigger.get_next_fire_time(None, now - dt.timedelta(seconds=misfire_grace_time))
        if due is not None:
            restored = trigger.nominal_time(due).isoformat()
            if cursor != restored and not db.advance_dispatch_cursor(schedule, cursor, restored):
                # A concurrent registration, edit or acknowledgement owns the
                # cursor. Reconciliation will reload its authoritative value.
                return
        if (
            job is not None
            and job.args == args
            and job.kwargs == kwargs
            and isinstance(job.trigger, CronTrigger)
            and job.trigger.timezone == trigger.timezone
            and job.trigger.jitter == trigger.jitter
        ):
            # Preserve the pending occurrence whenever the trigger is unchanged.
            if any(getattr(job, key) != value for key, value in options.items()):
                job.modify(**options)
            if (due is not None and due <= now and job.next_run_time > now and self._cron_executor
                    and not self._cron_executor.active(schedule.id)):
                job.modify(next_run_time=due)
        else:
            job = self._aps.add_job(
                callback, trigger=trigger, id=schedule.id, args=args, kwargs=kwargs,
                replace_existing=True, **options, **({"next_run_time": due} if due is not None else {}),
            )
        try:
            next_run = job.next_run_time
            stored_next: str | datetime | None = schedule.next_run_at
            if isinstance(stored_next, str):
                with contextlib.suppress(ValueError):
                    stored_next = datetime.fromisoformat(stored_next)
            if next_run is not None and next_run != stored_next:
                db.set_history(schedule.id, expected=schedule, next_run_at=next_run.isoformat())
                schedule.next_run_at = next_run.isoformat()
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"Workflows scheduler: failed to set next_run_at for {schedule.id}: {e}")

    def _confirm_cron_batch(self, job, expected: datetime, following: datetime) -> None:
        """Bridge synchronous APS callbacks (including max-instance skips) to the lease check."""
        if self._draining_confirmations:
            return
        schedule_id, user_id = job.args
        expected_cron = job.kwargs["expected_cron"]

        async def confirm() -> None:
            try:
                check = self._holds_cron_lease if self._draining_confirmations else self._may_submit_cron
                if not await check():
                    return
                db = self._get_db(self._schedule_sources.get(schedule_id, user_id))
                schedule = db.get_schedule(schedule_id)
                if schedule and self._cron_definition(schedule) == expected_cron:
                    db.confirm_dispatch_batch(
                        schedule, expected.astimezone(dt.timezone.utc).isoformat(),
                        following.astimezone(dt.timezone.utc).isoformat(),
                    )
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS:
                logger.exception("Workflow cron confirmation failed for {}", schedule_id)

        task = asyncio.create_task(confirm())
        self._confirmations.add(task)
        task.add_done_callback(self._confirmations.discard)

    @staticmethod
    def _admission(schedule: WorkflowSchedule, owner: int, scheduled_for: datetime | None) -> dict[str, Any]:
        metadata = {"user_id": str(owner)}
        if scheduled_for is None:
            return {"metadata": metadata}
        metadata.update(tenant_id=schedule.tenant_id, schedule_id=schedule.id,
                        scheduled_for=scheduled_for.astimezone(dt.timezone.utc).isoformat())
        return {
            "metadata": metadata,
            "recurring_occurrence": occurrence_key(schedule.tenant_id, owner, schedule.id, scheduled_for),
        }

    async def _run_acp_schedule(
        self, schedule_id: str, user_id: int, *, expected_cron: tuple[str, str | None, bool, str] | None = None,
        scheduled_for: datetime | None = None,
    ) -> bool | None:
        """Execute an ACP schedule by submitting an ``acp_run`` task."""
        import json as _json

        db = self._get_db(self._schedule_sources.get(schedule_id, user_id))
        s = db.get_schedule(schedule_id)
        if not s or str(s.user_id) != str(user_id):
            return None
        if expected_cron is not None and expected_cron != self._cron_definition(s):
            return None
        if scheduled_for is not None and db.dispatch_already_confirmed(s, scheduled_for.astimezone(dt.timezone.utc).isoformat()):
            return None
        if not s.enabled:
            try:
                db.set_history(schedule_id, expected=s, last_status="skipped_disabled")
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Workflows scheduler: failed to set skipped status for ACP schedule {schedule_id}: {e}")
            return None

        if await blocked_owners.owner_blocked_async(user_id):
            logger.debug("Workflows scheduler: ACP schedule {} skipped, owner {} is {}", schedule_id, user_id, blocked_owners.OWNER_BLOCKED_REASON)
            try:
                db.set_history(schedule_id, expected=s, last_status="skipped_owner_blocked", next_run_at=_next_run_iso(s, self._aps))
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Workflows scheduler: failed to set skipped status for ACP schedule {schedule_id}: {e}")
            return None

        from datetime import timezone as _tz

        try:
            raw = s.acp_config_json
            acp_config = _json.loads(raw) if isinstance(raw, str) else raw
            if not isinstance(acp_config, dict):
                raise RunControlError("invalid_acp_config")
            sandbox = sandbox_required(acp_config)
        except (ValueError, TypeError) as exc:
            reason = str(exc) if isinstance(exc, RunControlError) else "invalid_acp_config"
            logger.warning(f"Workflows scheduler: rejecting ACP schedule {schedule_id} ({reason})")
            try:
                db.set_history(
                    schedule_id,
                    expected=s,
                    last_run_at=datetime.now(_tz.utc).isoformat(),
                    last_status=f"rejected_{reason}",
                    next_run_at=_next_run_iso(s, self._aps),
                )
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Workflows scheduler: failed to set rejected status for ACP schedule {schedule_id}: {e}")
            return None

        # Record last_run_at and pending status
        try:
            db.set_history(schedule_id, expected=s, last_run_at=datetime.now(_tz.utc).isoformat(), last_status="pending")
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"Workflows scheduler: failed to set pending status for ACP schedule {schedule_id}: {e}")

        payload = {
            "user_id": user_id,
            "tenant_id": s.tenant_id,
            "prompt": acp_config.get("prompt", ""),
            "cwd": acp_config.get("cwd", "."),
            "agent_type": acp_config.get("agent_type"),
            "persona_id": acp_config.get("persona_id"),
            "workspace_id": acp_config.get("workspace_id"),
            "sandbox_enabled": sandbox,
        }

        try:
            if self._core_scheduler is None:
                logger.warning("Core Scheduler not initialized; skipping ACP schedule run")
                return False
            await ensure_schedule_queue_worker(self._core_scheduler, "acp")
            if expected_cron is not None and not await self._may_submit_cron():
                return False
            task_id = await self._core_scheduler.submit(
                recurring_skip=RecurringSkip(db, s.id, expected_schedule=s) if (s.concurrency_mode or "skip").lower() == "skip" else None,
                handler="acp_run",
                payload=payload,
                queue_name="acp",
                **self._admission(s, user_id, scheduled_for),
            )
            logger.info(f"Scheduled acp_run submitted: task_id={task_id} schedule_id={s.id}")
            try:
                db.set_history(schedule_id, expected=s, last_status="queued")
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Workflows scheduler: failed to set queued status for ACP schedule {schedule_id}: {e}")
        except RecurringScheduleChanged:
            return None
        except RecurringOverlap:
            try:
                await asyncio.to_thread(
                    db.set_history,
                    schedule_id,
                    expected=s,
                    last_status="skipped_overlap",
                    next_run_at=_next_run_iso(s, self._aps),
                )
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Workflows scheduler: failed to set overlap status for ACP schedule {schedule_id}: {e}")
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
            logger.warning(f"Failed to submit scheduled acp_run: {e}")
            try:
                db.set_history(schedule_id, expected=s, last_status="error")
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e2:
                logger.debug(f"Workflows scheduler: failed to set error status for ACP schedule {schedule_id}: {e2}")
            return False
        return None

    async def _run_schedule(
        self, schedule_id: str, user_id: int | None = None, *, expected_cron: tuple[str, str | None, bool, str] | None = None,
        scheduled_for: datetime | None = None,
    ) -> bool | None:
        # Fetch latest schedule in case it was modified
        # Backward compatibility: determine user_id from stored schedule when not provided
        db = None
        if user_id is not None:
            db = self._get_db(self._schedule_sources.get(schedule_id, int(user_id)))
            s = db.get_schedule(schedule_id)
        else:
            s = self.get(schedule_id)
            if s is None:
                return None
            try:
                db = self._get_db(int(s.user_id))
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS:
                db = self._db
        if not s or not s.enabled or (expected_cron is not None and expected_cron != self._cron_definition(s)):
            return None
        if scheduled_for is not None and db.dispatch_already_confirmed(s, scheduled_for.astimezone(dt.timezone.utc).isoformat()):
            return None
        try:
            fallback_owner_id = (
                int(user_id)
                if user_id is not None
                else int(core_settings.get("SINGLE_USER_FIXED_ID", 1))
            )
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS:
            fallback_owner_id = 1
        owner_user_id = self._resolve_schedule_owner_id(s, fallback_user_id=fallback_owner_id)
        if user_id is not None and owner_user_id != int(user_id):
            return None
        # A shared database cannot identify the owner of a malformed legacy row.
        if isinstance(db, WorkflowsSchedulerDB) and (
            db.backend.config.backend_type == BackendType.POSTGRESQL
            or os.getenv("WORKFLOWS_SCHEDULER_DATABASE_URL")
            or os.getenv("WORKFLOWS_SCHEDULER_SQLITE_PATH")
        ) and str(s.user_id) != str(owner_user_id):
            return None
        if await blocked_owners.owner_blocked_async(owner_user_id):
            logger.debug("Workflows scheduler: schedule {} skipped, owner {} is {}", schedule_id, owner_user_id, blocked_owners.OWNER_BLOCKED_REASON)
            try:
                db.set_history(schedule_id, expected=s, last_status="skipped_owner_blocked", next_run_at=_next_run_iso(s, self._aps))
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Workflows scheduler: failed to set skipped status for {schedule_id}: {e}")
            return None
        payload = build_schedule_payload(s)
        payload["user_id"] = str(owner_user_id)
        try:
            await validate_schedule_target(s.workflow_id, payload["inputs"], s.tenant_id, str(owner_user_id))
        except InvalidScheduleTarget:
            try:
                db.set_history(
                    schedule_id,
                    expected=s,
                    last_status="skipped_invalid_target",
                    next_run_at=_next_run_iso(s, self._aps),
                )
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Workflows scheduler: failed to set invalid-target status for {schedule_id}: {e}")
            return None
        # Record last_run_at and pending status
        try:
            from datetime import timezone
            db.set_history(schedule_id, expected=s, last_run_at=datetime.now(timezone.utc).isoformat(), last_status="pending")
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"Workflows scheduler: failed to set pending status for {schedule_id}: {e}")
        if getattr(s, "require_online", False):
            skipped_status: str | None
            try:
                manager = await get_session_manager()
                sessions = await manager.get_active_sessions(owner_user_id, strict=True)
            except (AuthNZDatabaseError, SessionError, *_WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS) as exc:
                logger.debug("Presence check unavailable for schedule {} ({})", schedule_id, type(exc).__name__)
                skipped_status = "skipped_presence_unavailable"
            else:
                skipped_status = None if sessions else "skipped_offline"
            if skipped_status is not None:
                try:
                    db.set_history(
                        schedule_id, expected=s, last_status=skipped_status, next_run_at=_next_run_iso(s, self._aps),
                    )
                except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as exc:
                    logger.debug("Failed to record {} for schedule {} ({})", skipped_status, schedule_id, type(exc).__name__)
                return None
        try:
            if self._core_scheduler is None:
                logger.warning("Core Scheduler not initialized; skipping schedule run")
                return False
            handler_name, queue_name = resolve_schedule_submission_target(payload)
            if handler_name == "watchlist_run" and expected_cron is not None and s.workflow_id is None:
                target_id = payload["inputs"]["watchlist_job_id"]
                from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
                from tldw_Server_API.app.core.Watchlists.pipeline import _normalize_tz

                managed_name = (s.name or "").startswith(f"watchlist:{target_id}:")
                try:
                    job = WatchlistsDatabase.for_user(owner_user_id).get_job(int(target_id))
                except KeyError:
                    job = None
                if s.managed_watchlist_job_id is not None or managed_name or (job is not None and job.wf_schedule_id == s.id):
                    if (
                        s.user_id != str(owner_user_id)
                        or job is None or not job.active or job.wf_schedule_id != s.id
                        or job.schedule_expr != s.cron
                        or _normalize_tz(job.schedule_timezone) != (s.timezone or "UTC")
                    ):
                        return None
                    payload["watchlist_schedule_id"] = s.id
                    payload["watchlist_schedule_cron"] = s.cron
                    payload["watchlist_job_revision"] = job.updated_at
                else:
                    # Rotation can mark or delete a legacy row after the first read.
                    latest = db.get_schedule(s.id)
                    if latest is None or latest.managed_watchlist_job_id is not None:
                        return None
            # The worker verifies the live schedule after both queue waits.
            if (
                handler_name == "workflow_run"
                and s.workflow_id is not None
                and not s.acp_config_json
                and scheduled_virtual_keys_enabled()
            ):
                payload["virtual_key_schedule_id"] = s.id
            await ensure_schedule_queue_worker(self._core_scheduler, queue_name)
            if expected_cron is not None and not await self._may_submit_cron():
                return False
            task_id = await self._core_scheduler.submit(
                recurring_skip=RecurringSkip(db, s.id, expected_schedule=s) if (s.concurrency_mode or "skip").lower() == "skip" else None,
                handler=handler_name,
                payload=payload,
                queue_name=queue_name,
                **self._admission(s, owner_user_id, scheduled_for),
            )
            logger.info(f"Scheduled {handler_name} submitted: task_id={task_id} schedule_id={s.id}")
            try:
                db.set_history(schedule_id, expected=s, last_status="queued")
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Workflows scheduler: failed to set queued status for {schedule_id}: {e}")
        except RecurringScheduleChanged:
            return None
        except RecurringOverlap:
            try:
                await asyncio.to_thread(
                    db.set_history,
                    schedule_id,
                    expected=s,
                    last_status="skipped_overlap",
                    next_run_at=_next_run_iso(s, self._aps),
                )
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Workflows scheduler: failed to set overlap status for {schedule_id}: {e}")
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
            logger.warning(f"Failed to submit scheduled workflow: {e}")
            try:
                db.set_history(schedule_id, expected=s, last_status="error")
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Workflows scheduler: failed to set error status for {schedule_id}: {e}")
            return False
        return None

    # CRUD wrappers
    def _note_schedule_change(self, schedule_id: str) -> None:
        """Prevent an in-flight snapshot from replacing a local change."""
        if self._changes_during_scan is not None:
            self._changes_during_scan.add(schedule_id)

    def create(self, *, tenant_id: str, user_id: str, workflow_id: int | None, name: str | None, cron: str, timezone: str | None, inputs: dict[str, Any], run_mode: str, validation_mode: str, enabled: bool, concurrency_mode: str = "skip", misfire_grace_sec: int = 300, coalesce: bool = True, require_online: bool = False, acp_config_json: str | None = None, schedule_id: str | None = None, managed_watchlist_job_id: int | None = None) -> str:
        if not acp_config_json:
            _requires_workflow_id(workflow_id, inputs)
        sid = schedule_id or uuid4().hex
        db = self._get_db(int(user_id))
        db.create_schedule(
            id=sid,
            tenant_id=tenant_id,
            user_id=user_id,
            workflow_id=workflow_id,
            name=name,
            cron=cron,
            timezone=timezone,
            inputs=inputs,
            run_mode=run_mode,
            validation_mode=validation_mode,
            enabled=enabled,
            require_online=require_online,
            concurrency_mode=concurrency_mode,
            misfire_grace_sec=int(misfire_grace_sec),
            coalesce=bool(coalesce),
            acp_config_json=acp_config_json,
            managed_watchlist_job_id=managed_watchlist_job_id,
        )
        self._note_schedule_change(sid)
        s = db.get_schedule(sid)
        if s and s.enabled:
            if s.acp_config_json:
                self._add_acp_job(s, int(user_id))
            else:
                self._add_job(s, int(user_id))
        return sid

    def _schedule_for_mutation(
        self, schedule_id: str, user_id: int | None, expected: WorkflowSchedule | None = None
    ) -> WorkflowSchedule | None:
        """Keep owner-scoped store errors visible to internal writers."""
        if expected is not None:
            if user_id is not None and str(expected.user_id) != str(user_id):
                return None
            return expected
        if user_id is None:
            return self.get(schedule_id)
        schedule = self._get_db(user_id).get_schedule(schedule_id)
        if schedule is None or str(schedule.user_id) != str(user_id):
            return None
        return schedule

    def update(
        self, schedule_id: str, update: dict[str, Any], *, user_id: int | None = None,
        expected: WorkflowSchedule | None = None,
    ) -> bool:
        """Update a schedule only while it keeps the owner and tenant that were read."""
        schedule = self._schedule_for_mutation(schedule_id, user_id, expected)
        if schedule is None:
            return False
        try:
            return self.update_existing(schedule, update) is not None
        except ScheduleDisappearedAfterUpdate:
            return False

    def update_existing(self, schedule: WorkflowSchedule, update: dict[str, Any]) -> WorkflowSchedule | None:
        """Apply a patch to an already authorized row and return the saved timer state."""
        schedule_id = schedule.id
        db = self._get_db(int(schedule.user_id))
        cron = update.get("cron", schedule.cron)
        stored_zone = schedule.timezone or None  # Older rows can store an empty default.
        timezone = update.get("timezone", stored_zone)
        if "cron" in update or "timezone" in update or update.get("enabled") is True:
            schedule_cron_trigger(cron, timezone)
        if (cron, timezone) != (schedule.cron, stored_zone) or (update and not update.get("enabled", schedule.enabled)):
            # The active timer publishes its next occurrence after the new definition is saved.
            update = {**update, "next_run_at": None, "dispatch_cursor": None}
        if not db.update_schedule(schedule_id, update, expected=schedule):
            return None
        self._note_schedule_change(schedule_id)
        saved = db.get_schedule(schedule_id)
        if saved is None or (saved.tenant_id, saved.user_id) != (schedule.tenant_id, schedule.user_id):
            raise ScheduleDisappearedAfterUpdate(schedule_id)
        if saved.enabled:
            if saved.acp_config_json:
                self._add_acp_job(saved, int(saved.user_id))
            else:
                self._add_job(saved, int(saved.user_id))
        else:
            try:
                if self._aps:
                    self._aps.remove_job(schedule_id)
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Workflows scheduler: failed to remove job {schedule_id}: {e}")
        return saved

    def delete(
        self, schedule_id: str, *, user_id: int | None = None, managed_watchlist_job_id: int | None = None,
        expected: WorkflowSchedule | None = None,
    ) -> bool:
        """Delete a schedule only while it keeps the owner and tenant that were read."""
        schedule = self._schedule_for_mutation(schedule_id, user_id, expected)
        return schedule is not None and self.delete_existing(schedule, managed_watchlist_job_id=managed_watchlist_job_id)

    def delete_existing(self, schedule: WorkflowSchedule, *, managed_watchlist_job_id: int | None = None) -> bool:
        """Remove the timer only after deleting the matching schedule from its owner's store."""
        schedule_id = schedule.id
        db = self._get_db(int(schedule.user_id))
        deleted = db.delete_schedule(
            schedule_id, user_id=str(schedule.user_id), managed_watchlist_job_id=managed_watchlist_job_id, expected=schedule,
        )
        try:
            if deleted and self._aps:
                self._aps.remove_job(schedule_id)
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"Workflows scheduler: failed to remove job {schedule_id}: {e}")
        if deleted:
            self._note_schedule_change(schedule_id)
        return deleted

    def get(self, schedule_id: str, *, user_id: int | None = None) -> WorkflowSchedule | None:
        """Select an owner's store or locate an unscoped admin/internal request.

        A shared store can return a foreign row. Callers still authorize its owner.
        """
        if user_id is not None:
            try:
                return self._get_db(user_id).get_schedule(schedule_id)
            except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as exc:
                logger.bind(error_type=type(exc).__name__).debug("Workflow schedule lookup failed")
                return None

        # Check default DB first
        try:
            found = self._db.get_schedule(schedule_id)
            if found or self._db.backend.config.backend_type == BackendType.POSTGRESQL:
                return found
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(
                f"Workflows scheduler: default DB lookup failed for schedule {schedule_id}: {e}"
            )
        # Scan existing stores only. Multiple owners can share a single SQLite handle.
        seen = {id(self._db)}
        try:
            base = DatabasePaths.get_user_db_base_dir()
            for p in base.iterdir():
                if not p.is_dir():
                    continue
                try:
                    uid = int(p.name)
                except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS:
                    continue
                try:
                    if uid not in self._db_cache:
                        path = WorkflowsSchedulerDB.resolve_config(uid).sqlite_path
                        if path and not Path(path).is_file():
                            continue
                    db = self._get_db(uid)
                    if id(db) in seen:
                        continue
                    seen.add(id(db))
                    s = db.get_schedule(schedule_id)
                except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
                    logger.debug(
                        f"Workflows scheduler: user DB lookup failed for schedule {schedule_id} in user {uid}: {e}"
                    )
                    continue
                if s:
                    return s
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"Workflows scheduler: failed to locate schedule {schedule_id}: {e}")
        return None

    def list(
        self, *, tenant_id: str, user_id: str | None = None, limit: int = 50,
        offset: int = 0, acp_only: bool = False,
    ) -> builtins.list[WorkflowSchedule]:
        # Require user_id to select correct per-user DB
        if not user_id:
            return []
        try:
            db = self._get_db(int(user_id))
            return db.list_schedules(
                tenant_id=tenant_id, user_id=user_id, limit=limit, offset=offset, acp_only=acp_only,
            )
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"Workflows scheduler: list failed for user {user_id}: {e}")
            return []


_INSTANCE: _WFRecurringScheduler | None = None


def get_workflows_scheduler() -> _WFRecurringScheduler:
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = _WFRecurringScheduler()
    return _INSTANCE


def delete_linked_watchlist_schedule(job: JobRow) -> None:
    """Retire only this monitor's cron, not a same-user stale link."""
    sid = job.wf_schedule_id
    if not sid:
        return
    scheduler = get_workflows_scheduler()
    owner = int(job.user_id)
    if scheduler.delete(sid, user_id=owner, managed_watchlist_job_id=job.id):
        return
    # Pre-ownership cron rows must also name this job before adoption.
    store = scheduler._get_db(owner)
    row = store.get_schedule(sid)
    if row is None or row.user_id != str(owner) or row.managed_watchlist_job_id is not None:
        return
    inputs = build_schedule_payload(row)["inputs"]
    if not isinstance(inputs, dict) or str(inputs.get("watchlist_job_id")) != str(job.id):
        return
    if store.bind_managed_watchlist(sid, user_id=str(owner), job_id=job.id):
        scheduler.delete(sid, user_id=owner, managed_watchlist_job_id=job.id)


def delete_retired_watchlist_schedule(job: JobRow, replacement_cron: str | None) -> None:
    """Remove a cleared job's old schedule before replacement drops its link."""
    if replacement_cron and not (job.schedule_expr or "").strip() and job.wf_schedule_id:
        delete_linked_watchlist_schedule(job)


def bind_linked_watchlist_schedule(job: JobRow) -> bool:
    """Record the owning job on an existing scheduler row before detaching it."""
    if not job.wf_schedule_id:
        return False
    return WorkflowsSchedulerDB(user_id=int(job.user_id)).bind_managed_watchlist(
        job.wf_schedule_id, user_id=str(job.user_id), job_id=job.id,
    )


def retry_watchlist_schedule_retirements(db: WatchlistsDatabase, job: JobRow) -> None:
    try:
        retired_ids = db.list_retired_job_schedule_ids(job.id)
    except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS:
        logger.warning("Watchlist schedule retirement journal unavailable")
        return
    if not retired_ids:
        return
    owner = int(job.user_id)
    try:
        scheduler = get_workflows_scheduler()
        store = scheduler._get_db(owner)
    except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS:
        try:
            store = WorkflowsSchedulerDB(user_id=owner)
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS:
            logger.warning("Watchlist schedule retirement store unavailable")
            return
        delete = partial(store.delete_schedule, user_id=str(owner))
    else:
        delete = partial(scheduler.delete, user_id=owner)
    for schedule_id in retired_ids:
        _retire_watchlist_schedule(db, job.id, schedule_id, store, delete)


def _retire_watchlist_schedule(
    db: WatchlistsDatabase, job_id: int, schedule_id: str, store: WorkflowsSchedulerDB, delete: Callable[..., bool],
) -> None:
    try:
        if db.has_job_schedule(job_id, schedule_id):
            return
        row = store.get_schedule(schedule_id)
        if row is None or (
            row.user_id == db.user_id and row.managed_watchlist_job_id == job_id
            and delete(schedule_id, managed_watchlist_job_id=job_id)
        ):
            db.acknowledge_job_schedule_retirement(job_id, schedule_id)
    except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS:
        logger.warning("Watchlist schedule retirement remains pending for job {}", job_id)


class _WatchlistSchedule(TypedDict):
    """Arguments shared by live registration and the durable fallback."""

    tenant_id: str
    user_id: str
    workflow_id: int | None
    managed_watchlist_job_id: int
    name: str | None
    cron: str
    timezone: str
    inputs: dict[str, Any]
    run_mode: str
    validation_mode: str
    enabled: bool
    concurrency_mode: str
    misfire_grace_sec: int
    coalesce: bool
    require_online: bool


def register_watchlist_schedule(
    db: WatchlistsDatabase, job: JobRow, *, timezone: str,
    tenant_id: str | None = None, force: bool = True,
) -> None:
    """Attach an immutable schedule generation to the job snapshot that requested it."""
    if not job.schedule_expr:
        return
    retry_watchlist_schedule_retirements(db, job)
    owner = int(job.user_id)
    previous = None
    if job.wf_schedule_id:
        store = WorkflowsSchedulerDB(user_id=owner)
        old = store.get_schedule(job.wf_schedule_id)
        if old is not None and old.user_id == str(owner):
            if not store.bind_managed_watchlist(old.id, user_id=str(owner), job_id=job.id):
                return
            previous = old
            if not force and (old.cron, old.timezone or "UTC", old.enabled) == (
                job.schedule_expr, timezone, bool(job.active),
            ):
                return
    sid = uuid4().hex
    definition = _WatchlistSchedule(
        tenant_id=previous.tenant_id if previous else tenant_id or "default",
        user_id=str(owner), workflow_id=None, managed_watchlist_job_id=job.id,
        name=previous.name if previous else f"watchlist:{job.id}:{job.name}",
        cron=job.schedule_expr, timezone=timezone, inputs={"watchlist_job_id": job.id},
        run_mode=previous.run_mode if previous else "async",
        validation_mode=previous.validation_mode if previous else "block",
        enabled=bool(job.active), concurrency_mode=previous.concurrency_mode if previous else "queue",
        misfire_grace_sec=previous.misfire_grace_sec if previous else 300,
        coalesce=previous.coalesce if previous else True,
        require_online=previous.require_online if previous else False,
    )
    if previous:
        inputs = build_schedule_payload(previous)["inputs"]
        if isinstance(inputs, dict):
            definition["inputs"] = {**inputs, "watchlist_job_id": job.id}
    try:
        scheduler = get_workflows_scheduler()
        scheduler.create(schedule_id=sid, **definition)
    except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS:
        logger.debug("Watchlist schedule registration failed")
        try:
            store = WorkflowsSchedulerDB(user_id=owner)
            # The live registration can fail after persisting this exact ID.
            persisted = store.get_schedule(sid)
            if persisted is None:
                store.create_schedule(id=sid, **definition)
            elif persisted.user_id != str(owner) or persisted.managed_watchlist_job_id != job.id:
                return
        except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS:
            logger.debug("Watchlist schedule DB fallback failed")
            return
        delete = partial(store.delete_schedule, user_id=str(owner))
    else:
        delete = partial(scheduler.delete, user_id=owner)

    # Keep attach and cleanup errors out of the create fallback.
    if not db.set_job_schedule_id(job.id, sid, expected_job=job, retire_previous=previous is not None):
        delete(sid, managed_watchlist_job_id=job.id)
    elif previous:
        retry_watchlist_schedule_retirements(db, job)


async def start_workflows_scheduler() -> asyncio.Task | None:
    if not env_flag_enabled("WORKFLOWS_SCHEDULER_ENABLED", default=True):
        return None
    svc = get_workflows_scheduler()
    await svc.start()
    # return a dummy task to integrate with lifespan management
    async def _noop():
        while True:
            await asyncio.sleep(60)
    task = asyncio.create_task(_noop(), name="workflows_recurring_scheduler")
    return task


async def stop_workflows_scheduler(task: asyncio.Task | None) -> None:
    try:
        if task:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
    except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
        logger.debug(f"Workflows scheduler: stop task cancel failed: {e}")
    try:
        await get_workflows_scheduler().stop()
    except _WORKFLOWS_SCHED_NONCRITICAL_EXCEPTIONS as e:
        logger.debug(f"Workflows scheduler: stop failed: {e}")
