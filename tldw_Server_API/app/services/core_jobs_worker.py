from __future__ import annotations

import asyncio
import contextlib
import math
import os
import signal
from dataclasses import dataclass
from time import monotonic
from typing import Any, TypedDict

from loguru import logger

from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Metrics import get_metrics_registry
from tldw_Server_API.app.core.Utils.jobs_errors import JobClaimRolledBack

_CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS = (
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
    TypeError,
    UnicodeDecodeError,
    ValueError,
)

_LEASE_RENEW_EXCEPTIONS: tuple[type[Exception], ...]
try:
    from psycopg.errors import LockNotAvailable, QueryCanceled
except ImportError:
    _LEASE_RENEW_EXCEPTIONS = _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS
else:
    _LEASE_RENEW_EXCEPTIONS = (*_CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS, LockNotAvailable, QueryCanceled)


class _JobAuthority(TypedDict):
    worker_id: str
    lease_id: str
    completion_token: str
    expected_uuid: str | None
    enforce: bool


@dataclass
class _LeaseBudget:
    deadline: float | None

    def remaining(self) -> float:
        return 0.0 if self.deadline is None else self.deadline - monotonic()


def _build_chacha_db_for_user(user_id: str) -> CharactersRAGDB:
    # Use the same logic as the dependency util to locate per-user DB
    try:
        db_path = DatabasePaths.get_chacha_db_path(user_id)
        return CharactersRAGDB(db_path=str(db_path), client_id=str(user_id))
    except (TypeError, ValueError) as e:
        logger.debug(f"Core Jobs Worker: invalid user_id {user_id}: {e}")
        try:
            get_metrics_registry().increment(
                "app_warning_events_total",
                labels={"component": "core_jobs_worker", "event": "invalid_user_id"},
            )
        except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS:
            logger.debug("metrics increment failed for invalid_user_id")
        raise


async def _run_hydration(
    svc: ChatbookService, payload: dict, job: dict, jm: JobManager,
    worker_id: str, lease_id: str, start_renewal, lease_budget: _LeaseBudget,
) -> None:
    from tldw_Server_API.app.core.Chatbooks.services.jobs_worker import (
        _handle_openwebui_attachment_hydration,
    )

    _renew_task = None
    result, failure = None, None
    try:
        current = jm.get_job(int(job["id"])) or {}
        if str(current.get("status") or "").lower() != "processing":
            return
        if not current.get("cancel_requested_at"):
            _renew_task = await start_renewal(int(job["id"]))
            try:
                result = await _handle_openwebui_attachment_hydration(svc, payload, job)
            except Exception as exc:  # noqa: BLE001 -- Finalize one leased job; never swallow worker cancellation.
                failure = exc
        if lease_budget.remaining() <= 0:
            return
        current = jm.get_job(int(job["id"])) or {}
        if current.get("cancel_requested_at"):
            jm.finalize_cancelled(
                int(job["id"]),
                reason="cancel requested during processing",
                expected_uuid=str(job["uuid"]),
                worker_id=worker_id,
                lease_id=str(lease_id),
            )
        elif str(current.get("status") or "").lower() != "processing":
            return
        elif failure is not None:
            jm.fail_job(
                int(job["id"]),
                error=str(failure),
                retryable=bool(getattr(failure, "retryable", True)),
                backoff_seconds=getattr(failure, "backoff_seconds", 1) or 1,
                worker_id=worker_id,
                lease_id=str(lease_id),
                completion_token=str(lease_id),
                enforce=True,
            )
        else:
            jm.complete_job(
                int(job["id"]),
                result=result,
                worker_id=worker_id,
                lease_id=str(lease_id),
                completion_token=str(lease_id),
                enforce=True,
            )
    finally:
        if _renew_task is not None:
            _renew_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await _renew_task


async def _acquire_chatbooks_job(jm: JobManager, *, lease_seconds: int, worker_id: str) -> dict[str, object] | None:
    """Acquire the next chatbooks job off the event loop: the acquire is fully synchronous."""
    return await asyncio.to_thread(
        jm.acquire_next_job,
        domain="chatbooks",
        queue="default",
        lease_seconds=lease_seconds,
        worker_id=worker_id,
        cooperative=True,
    )


def _poll_backoff_bounds() -> tuple[float, float]:
    """Read and clamp (poll_sleep, max_backoff) for the core jobs worker."""
    try:
        raw_poll_sleep = float(os.getenv("JOBS_POLL_INTERVAL_SECONDS", "1.0") or "1.0")
    except (TypeError, ValueError):
        raw_poll_sleep = 1.0
    if not math.isfinite(raw_poll_sleep):
        raw_poll_sleep = 1.0
    poll_sleep = max(0.05, raw_poll_sleep)
    try:
        raw_max_backoff = float(os.getenv("JOBS_EMPTY_POLL_MAX_SLEEP_SEC", "5") or "5")
    except (TypeError, ValueError):
        raw_max_backoff = 5.0
    if not math.isfinite(raw_max_backoff):
        raw_max_backoff = 5.0
    max_backoff = max(poll_sleep, raw_max_backoff)
    return poll_sleep, max_backoff


async def _wait_for_backoff_or_stop(stop_event: asyncio.Event | None, timeout: float) -> None:
    """Wait up to ``timeout`` seconds, waking immediately when ``stop_event`` is set."""
    if stop_event is not None:
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(stop_event.wait(), timeout=timeout)
    else:
        await asyncio.sleep(timeout)


async def run_chatbooks_core_jobs_worker(stop_event: asyncio.Event | None = None) -> None:
    """Shared background worker for Chatbooks when using core Jobs backend.

    Processes jobs for all users by acquiring next job from the global Jobs table.
    Shutdown stops polling, not an in-flight claim or the job it returns.
    """
    logger.info("Starting Core Jobs worker for Chatbooks domain")
    jm = JobManager()
    worker_id = "cb-core-worker"
    poll_sleep, max_backoff = _poll_backoff_bounds()
    backoff = poll_sleep
    import random
    while True:
        if stop_event and stop_event.is_set():
            logger.info("Stopping Core Jobs worker on shutdown signal")
            return
        job_scope = contextlib.ExitStack()  # closed after every iteration, however it ends
        job = None
        claiming = False
        try:
            lease_seconds = int(os.getenv("JOBS_LEASE_SECONDS", "60") or "60")
            renew_interval = int(os.getenv("JOBS_LEASE_RENEW_SECONDS", "30") or "30")
            renew_jitter = int(os.getenv("JOBS_LEASE_RENEW_JITTER_SECONDS", "5") or "5")
            claiming = True
            try:
                job = await _acquire_chatbooks_job(jm, lease_seconds=lease_seconds, worker_id=worker_id)
            except JobClaimRolledBack:
                if stop_event is not None and stop_event.is_set():
                    logger.info("Core Jobs worker stopped after in-flight claim rolled back")
                    return
                raise
            claiming = False
            if not job:
                await _wait_for_backoff_or_stop(stop_event, backoff)
                backoff = min(max_backoff, backoff * 2)
                continue
            backoff = poll_sleep

            deadline = job.get("lease_deadline_monotonic")
            lease_budget = _LeaseBudget(float(deadline) if isinstance(deadline, (int, float)) else None)
            if lease_budget.remaining() <= 0:
                logger.warning("Core Jobs worker: claim has no live lease budget for job {}", job["id"])
                continue

            raw_id = job["id"]
            if not isinstance(raw_id, (int, str)):
                raise ValueError("Invalid Chatbooks job ID")
            job_id = int(raw_id)
            payload = job.get("payload") or {}
            if not isinstance(payload, dict):
                raise ValueError("Invalid Chatbooks job payload")
            owner = job.get("owner_user_id") or payload.get("user_id")
            if not owner or not isinstance(owner, (int, str)):
                jm.fail_job(job_id, error="missing owner_user_id", retryable=False, worker_id=worker_id, lease_id=str(job.get("lease_id")))
                continue
            lease_id = str(job.get("lease_id"))
            # Build a per-user service
            # This job owns the ChaCha checkouts it takes, on whichever thread.
            job_scope.enter_context(chacha_operation(independent=True))
            try:
                db = _build_chacha_db_for_user(str(owner))
            except (TypeError, ValueError) as e:
                err_msg = f"invalid owner_user_id: {e}"
                logger.warning(f"Core Jobs Worker: {err_msg}")
                jm.fail_job(
                    job_id,
                    error=err_msg,
                    retryable=False,
                    worker_id=worker_id,
                    lease_id=lease_id,
                )
                continue
            owner_int: int | None = None
            try:
                owner_int = int(owner)
            except (TypeError, ValueError):
                owner_int = None
            svc = ChatbookService(owner, db, user_id_int=owner_int)

            action = payload.get("action") or job.get("job_type")

            async def _start_renewal(
                job_id: int, _lease_seconds=lease_seconds, _lease_id=lease_id,
                _renew_interval=renew_interval, _renew_jitter=renew_jitter,
                _budget=lease_budget,
            ):
                async def _loop():
                    # This job owns renewal until its terminalization or cleanup.
                    while True:
                        if _budget.remaining() <= 0:
                            logger.warning("Core Jobs worker: lease expired for job {}", job_id)
                            return
                        try:
                            confirmed = jm.renew_owned_job_lease(
                                job_id, seconds=_lease_seconds, worker_id=worker_id, lease_id=str(_lease_id),
                            )
                        except _LEASE_RENEW_EXCEPTIONS as e:
                            logger.debug(f"Core Jobs Worker: lease renew failed for job {job_id}: {e}")
                            try:
                                get_metrics_registry().increment(
                                    "app_warning_events_total",
                                    labels={"component": "core_jobs_worker", "event": "lease_renew_failed"},
                                )
                            except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS:
                                logger.debug("metrics increment failed for lease_renew_failed")
                            # A failed renewal does not buy another heartbeat interval.
                            delay = 0.5
                        else:
                            _budget.deadline = confirmed
                            if confirmed is None:
                                logger.warning("Core Jobs worker: lease no longer owned for job {}", job_id)
                                return
                            # Spread successful renewal wake-ups across workers.
                            delay = max(1.0, _renew_interval + random.uniform(-_renew_jitter, _renew_jitter))  # nosec B311
                        remaining = _budget.remaining()
                        # Avoid ever-smaller retries as the lease runs out.
                        if remaining <= 0.05:
                            return
                        await asyncio.sleep(min(delay, remaining / 2))
                return asyncio.create_task(_loop())

            # Every import format needs the same durable result before Jobs acknowledgment.
            if action == "openwebui_attachment_hydration":
                await _run_hydration(
                    svc, payload, job, jm, worker_id, lease_id, _start_renewal, lease_budget,
                )
                continue
            if not isinstance(action, str) or action not in {"export", "import"}:
                jm.fail_job(job_id, error="unknown action", retryable=False, worker_id=worker_id, lease_id=lease_id, completion_token=lease_id)
                continue
            from tldw_Server_API.app.core.Chatbooks.leased_execution import (
                CancelledChatbook,
                LostChatbookLease,
                execute,
            )
            from tldw_Server_API.app.core.Chatbooks.services.jobs_worker import _handle_export, _handle_import
            if action == "import" and (payload.get("source_format") or "chatbook") == "chatbook":
                # Historical managed Jobs omitted these flags. Preserve their restore policy.
                job = {**job, "payload": {"import_media": False, "import_embeddings": False, **payload}}
            renewal = await _start_renewal(job_id)
            authority: _JobAuthority = {"worker_id": worker_id, "lease_id": lease_id, "completion_token": lease_id,
                         "expected_uuid": str(job["uuid"]) if job.get("uuid") is not None else None, "enforce": True}
            try:
                outcome = await execute(jm, svc, job, action, _handle_export if action == "export" else _handle_import)
            except LostChatbookLease:
                continue
            except CancelledChatbook:
                if lease_budget.remaining() <= 0:
                    continue
                expected_uuid = authority["expected_uuid"]
                if expected_uuid is None:
                    continue
                jm.finalize_cancelled(
                    job_id,
                    reason="cancel requested during processing",
                    expected_uuid=expected_uuid,
                    worker_id=worker_id,
                    lease_id=lease_id,
                )
            except Exception as exc:  # noqa: BLE001 -- Preserve the worker handler retry contract.
                if lease_budget.remaining() <= 0:
                    continue
                jm.fail_job(job_id, error=str(exc), retryable=bool(getattr(exc, "retryable", True)),
                            backoff_seconds=getattr(exc, "backoff_seconds", 1) or 1, **authority)
            else:
                if lease_budget.remaining() <= 0:
                    continue
                source_format = str(payload.get("source_format") or "chatbook").strip().lower()
                result: dict[str, Any] | None = {"path": outcome["path"]} if action == "export" and "path" in outcome else outcome
                if action == "import" and source_format == "chatbook":
                    result = None
                jm.complete_job(job_id, result=result, **authority)
            finally:
                renewal.cancel()
                await asyncio.gather(renewal, return_exceptions=True)
        except asyncio.CancelledError:
            logger.info("Core Jobs worker cancellation received; exiting worker loop")
            raise
        except Exception as exc:  # noqa: BLE001 - nothing restarts this worker, so a database outage must not end it
            if claiming and stop_event is not None and stop_event.is_set():
                raise
            # Type only: the standalone log prints variable values, and a traceback here holds the database password.
            logger.error("Core Jobs worker loop error ({})", type(exc).__name__)
            try:
                get_metrics_registry().increment(
                    "app_exception_events_total",
                    labels={"component": "core_jobs_worker", "event": "worker_loop_error"},
                )
            except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS:
                logger.debug("metrics increment failed for worker_loop_error")
            await _wait_for_backoff_or_stop(stop_event, poll_sleep)
        finally:
            try:
                job_scope.close()
            except Exception as exc:  # noqa: BLE001 - nothing restarts this worker; log and take the next job
                logger.warning(
                    "Core Jobs worker: ChaCha operation cleanup failed for job {} ({})",
                    (job or {}).get("id"),
                    type(exc).__name__,
                )


async def _run_standalone() -> None:
    """Translate process signals into a cooperative worker drain."""
    loop = asyncio.get_running_loop()
    stop_requested = False
    previous_acquire_gate = JobManager._ACQUIRE_GATE_ENABLED

    class _StopEvent(asyncio.Event):
        def is_set(self) -> bool:
            return stop_requested or super().is_set()

    stop_event = _StopEvent()

    def request_stop(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        # A claim already queued on the executor still has to pass the Jobs gate.
        JobManager.set_acquire_gate(True)
        # Stop admission even during synchronous cleanup, and wake waiters on the loop.
        stop_requested = True
        loop.call_soon_threadsafe(stop_event.set)

    previous_handlers = {}
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[sig] = signal.signal(sig, request_stop)
        await run_chatbooks_core_jobs_worker(stop_event)
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        if stop_requested:
            JobManager.set_acquire_gate(previous_acquire_gate)


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(_run_standalone())
