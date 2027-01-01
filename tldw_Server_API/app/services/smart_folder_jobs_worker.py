"""Run recoverable Smart Folder scans without blocking the request loop."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from typing import Any
from uuid import uuid4

from loguru import logger

from ..core.AuthNZ.exceptions import DatabaseError
from ..core.DB_Management.Collections_DB import CollectionsDatabase
from ..core.DB_Management.smart_folders import CandidateChanged, FolderConflict
from ..core.DB_Management.Watchlists_DB import WatchlistsDatabase
from ..core.Jobs.manager import JobManager
from ..core.Jobs.worker_sdk import WorkerConfig, WorkerLeaseLost, WorkerSDK
from ..core.Watchlists.folder_access import owner_check
from ..core.Watchlists.folder_jobs import (
    DOMAIN,
    JOB_ERRORS,
    JOB_TYPE,
    QUEUE,
    SEMANTIC_JOB,
    FolderJobs,
    InvalidFolderJob,
    LeaseLost,
    ScanCancelled,
    ScanClaim,
    dispatch_pending,
)
from ..core.Watchlists.folder_scan import InterruptedPage
from .watchlist_delivery_recovery import active_reader_owners

WORKER_ERRORS: tuple[type[BaseException], ...] = (*JOB_ERRORS, DatabaseError)
MAX_OWNER_SCANS = 2


class ScanError(ValueError):
    """A safe terminal reason for Jobs, never a string from the evaluator or driver."""

    retryable = False

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.failure_code = code


class _FolderWorker(WorkerSDK):
    """Make termination of the independent SDK renewer observable by in-flight threads."""

    _last_owner: str | None = None

    async def _acquire(self, **kwargs: Any) -> dict[str, Any] | None:
        """Cycle through currently eligible owners with one cursor per worker."""
        job = await super()._acquire(owner_limit=MAX_OWNER_SCANS, owner_after=self._last_owner, **kwargs)
        if job and job.get("owner_user_id"):
            self._last_owner = job["owner_user_id"]
        return job

    async def _auto_renew(self, job: dict[str, Any], progress_cb: Callable[[], dict[str, Any]] | None = None) -> None:
        """An exited renewal loop cannot keep authorizing writes until the next lease check."""
        lost = job.setdefault("_lease_lost", threading.Event())
        try:
            await super()._auto_renew(job, progress_cb)
        finally:
            lost.set()


def _start(owner: int, job: dict[str, Any], manager: JobManager, lost: threading.Event) -> ScanClaim | None:
    """Open only the authenticated Jobs owner's stores, on a worker thread."""
    jobs = FolderJobs(WatchlistsDatabase.for_user(owner), manager)
    row = jobs.job_record(job)
    if row["job_uid"] == str(job["uuid"]):
        if row["state"] == "completed":
            # A process may exit after publication but before the Jobs acknowledgement.
            return None
        if row["state"] == "cancelled":
            raise ScanCancelled("cancelled")
    return jobs.claim(job, lost=lost)


def _step(claim: ScanClaim, owner: int) -> bool:
    """Run a bounded transaction. No Collections handle crosses threads."""
    with CollectionsDatabase.for_user(owner) as collections:
        page = claim.batch(collections, progress_only=True)
    claim.report(page)
    if page.state == "pending":
        raise ScanError(page.reason_code or "evaluation_pending")
    return page.state == "published" or (page.state == "ready" and claim.request.mode in {"sample", "preview"})


async def handle_folder_job(job: dict[str, Any]) -> dict[str, Any]:
    """Resolve an authenticated reference, checkpoint bounded pages and report safe results."""
    raw = str(job.get("owner_user_id") or "")
    if not raw.isdecimal() or str(int(raw)) != raw:
        raise ScanError("missing_owner_user_id")
    if (job.get("domain"), job.get("queue")) != (DOMAIN, QUEUE) or job.get("job_type") not in (JOB_TYPE, SEMANTIC_JOB):
        raise ScanError("invalid_folder_job")
    owner = int(raw)
    lost = job.setdefault("_lease_lost", threading.Event())
    claim = None
    try:
        active_owner = owner_check(owner)
        if not await active_owner():
            raise ScanError("owner_inactive")
        manager = await asyncio.to_thread(JobManager, enforce_leases=True)
        claim = await asyncio.to_thread(_start, owner, job, manager, lost)
        if claim is not None:
            claim.active_owner = active_owner
            claim.retry_interrupted_page = True
        retried_page = False
        while claim is not None:
            try:
                if await asyncio.to_thread(_step, claim, owner):
                    break
                retried_page = False
            except InterruptedPage:
                # The transaction rolled back. Recheck the owner below, then read
                # the committed cursor under a live lease. Allow one replay per claim.
                claim.retry_interrupted_page = False
                logger.warning("Smart Folder comparison interrupted. Retrying the uncommitted page once.")
            except CandidateChanged:
                # A correction can land while the provider is answering.
                # Discard that page and re-enter every authorization and
                # lease check once from the last committed checkpoint.
                if retried_page or claim.request.mode not in {"rebuild", "incremental"}:
                    raise
                retried_page = True
            if not await active_owner():
                raise ScanError("owner_inactive")
        return {"scan_uid": job["payload"]["scan_uid"], "state": "completed"}
    except asyncio.CancelledError:
        lost.set()
        raise
    except ScanCancelled:
        await asyncio.to_thread(
            manager.finalize_cancelled,
            job["id"],
            expected_uuid=str(job["uuid"]),
            reason="requested",
            worker_id=job["worker_id"],
            lease_id=job["lease_id"],
        )
        return {"state": "cancelled"}
    except LeaseLost:
        # The old attempt is not entitled to fail or complete the new one.
        raise
    except InvalidFolderJob:
        raise ScanError("invalid_folder_job") from None
    except (KeyError, FolderConflict, ScanError) as exc:
        reason = exc.failure_code if isinstance(exc, ScanError) else "stale_folder_scan"
        if isinstance(exc, FolderConflict) and str(exc) in {
            "folder_permission_required",
            "folder_provider_unavailable",
        }:
            reason = str(exc)
        if claim is not None:
            await asyncio.to_thread(claim.fail, reason)
        raise ScanError(reason) from None
    except WORKER_ERRORS as exc:
        logger.warning("Smart Folder page deferred ({})", type(exc).__name__)
        raise RuntimeError("folder_scan_interrupted") from None


def _recover(owner: int) -> None:
    """Drain one bounded page per owner to avoid monopolizing the inventory."""
    dispatch_pending(WatchlistsDatabase.for_user(owner))


async def recover_pending(stop_event: asyncio.Event, *, interval: float = 60) -> None:
    """Reconcile the outbox on startup and periodically, even with no feed arrivals."""
    while not stop_event.is_set():
        try:
            async for owner in active_reader_owners():
                if stop_event.is_set():
                    return
                try:
                    await asyncio.to_thread(_recover, owner)
                except WORKER_ERRORS as exc:
                    logger.warning("Smart Folder owner recovery deferred ({})", type(exc).__name__)
        except WORKER_ERRORS as exc:
            logger.warning("Smart Folder owner inventory unavailable ({})", type(exc).__name__)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
        except TimeoutError:
            continue


async def run_smart_folder_worker(stop_event: asyncio.Event | None = None) -> None:
    """Quiesce the poller and inventory together, releasing an interrupted lease once."""
    stop = stop_event or asyncio.Event()
    if stop.is_set():
        return
    manager = await asyncio.to_thread(JobManager, enforce_leases=True)
    config = WorkerConfig(
        domain=DOMAIN, queue=QUEUE, worker_id=f"smart-folders-{uuid4()}", lease_seconds=120, offload_db_calls=True
    )
    sdk = _FolderWorker(manager, config)

    async def watch_stop() -> None:
        """Wake an idle SDK immediately on shutdown."""
        await stop.wait()
        sdk.stop()

    async def run(job: dict[str, Any]) -> dict[str, Any]:
        """Fencing blocks a worker thread racing cancellation of its parent coroutine."""
        try:
            return await handle_folder_job(job)
        except (asyncio.CancelledError, LeaseLost) as exc:
            await asyncio.to_thread(
                manager.release_job,
                job["id"],
                worker_id=config.worker_id,
                lease_id=job["lease_id"],
                reason="interrupted",
                enforce=True,
            )
            if isinstance(exc, LeaseLost):
                raise WorkerLeaseLost from exc
            raise

    watcher = asyncio.create_task(watch_stop())
    recovery = asyncio.create_task(recover_pending(stop))
    try:
        # Both dedicated types share the same bounded owner queue and lease fences.
        await sdk.run(handler=run)
    finally:
        watcher.cancel()
        recovery.cancel()
        await asyncio.gather(watcher, recovery, return_exceptions=True)
