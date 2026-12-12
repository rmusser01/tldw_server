from __future__ import annotations

import asyncio
import contextlib
import math
import os

from loguru import logger

from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Metrics import get_metrics_registry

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
    worker_id: str, lease_id: str, start_renewal,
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
            )
        else:
            jm.complete_job(
                int(job["id"]),
                result=result,
                worker_id=worker_id,
                lease_id=str(lease_id),
                completion_token=str(lease_id),
            )
    finally:
        if _renew_task is not None:
            _renew_task.cancel()
            await asyncio.gather(_renew_task, return_exceptions=True)


async def _acquire_chatbooks_job(jm: JobManager, *, lease_seconds: int, worker_id: str) -> dict[str, object] | None:
    """Acquire the next chatbooks job off the event loop: the acquire is fully synchronous."""
    return await asyncio.to_thread(
        jm.acquire_next_job,
        domain="chatbooks",
        queue="default",
        lease_seconds=lease_seconds,
        worker_id=worker_id,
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
        try:
            lease_seconds = int(os.getenv("JOBS_LEASE_SECONDS", "60") or "60")
            renew_interval = int(os.getenv("JOBS_LEASE_RENEW_SECONDS", "30") or "30")
            renew_jitter = int(os.getenv("JOBS_LEASE_RENEW_JITTER_SECONDS", "5") or "5")
            job = await _acquire_chatbooks_job(jm, lease_seconds=lease_seconds, worker_id=worker_id)
            if not job:
                await _wait_for_backoff_or_stop(stop_event, backoff)
                backoff = min(max_backoff, backoff * 2)
                continue
            backoff = poll_sleep

            owner = job.get("owner_user_id") or (job.get("payload") or {}).get("user_id")
            if not owner:
                jm.fail_job(int(job["id"]), error="missing owner_user_id", retryable=False, worker_id=worker_id, lease_id=str(job.get("lease_id")))
                continue
            lease_id = job.get("lease_id")
            # Build a per-user service
            # This job owns the ChaCha checkouts it takes, on whichever thread.
            job_scope.enter_context(chacha_operation(independent=True))
            try:
                db = _build_chacha_db_for_user(str(owner))
            except (TypeError, ValueError) as e:
                err_msg = f"invalid owner_user_id: {e}"
                logger.warning(f"Core Jobs Worker: {err_msg}")
                jm.fail_job(
                    int(job["id"]),
                    error=err_msg,
                    retryable=False,
                    worker_id=worker_id,
                    lease_id=str(lease_id),
                )
                continue
            owner_int: int | None = None
            try:
                owner_int = int(owner)
            except (TypeError, ValueError):
                owner_int = None
            svc = ChatbookService(owner, db, user_id_int=owner_int)

            payload: dict = job.get("payload") or {}
            action = payload.get("action") or job.get("job_type")
            async def _start_renewal(job_id: int, _lease_seconds=lease_seconds, _lease_id=lease_id, _renew_interval=renew_interval, _renew_jitter=renew_jitter):
                async def _loop():
                    while True:
                        try:
                            if stop_event and stop_event.is_set():
                                return
                            if not jm.renew_live_lease(int(job_id), str(_lease_id), seconds=_lease_seconds):
                                return
                        except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS as e:
                            logger.debug(f"Core Jobs Worker: lease renew failed for job {job_id}: {e}")
                            try:
                                get_metrics_registry().increment(
                                    "app_warning_events_total",
                                    labels={"component": "core_jobs_worker", "event": "lease_renew_failed"},
                                )
                            except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS:
                                logger.debug("metrics increment failed for lease_renew_failed")
                        # Apply jitter to renewal interval to avoid thundering herd
                        # Lease jitter only spreads renewal wake-ups; it is not security-sensitive.
                        slp = _renew_interval + random.uniform(-float(_renew_jitter), float(_renew_jitter))  # nosec B311
                        await asyncio.sleep(max(1.0, slp))
                return asyncio.create_task(_loop())


            if action == "openwebui_attachment_hydration":
                await _run_hydration(
                    svc, payload, job, jm, worker_id, lease_id, _start_renewal,
                )
                continue
            if action not in {"export", "import"}:
                jm.fail_job(int(job["id"]), error="unknown action", retryable=False, worker_id=worker_id, lease_id=str(lease_id), completion_token=str(lease_id))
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
            renewal = await _start_renewal(int(job["id"]))
            authority = {"worker_id": worker_id, "lease_id": str(lease_id), "completion_token": str(lease_id),
                         "expected_uuid": str(job["uuid"]), "enforce": True}
            try:
                outcome = await execute(jm, svc, job, action, _handle_export if action == "export" else _handle_import)
            except LostChatbookLease:
                continue
            except CancelledChatbook:
                jm.finalize_cancelled(int(job["id"]), reason="cancel requested during processing", expected_uuid=str(job["uuid"]),
                                      worker_id=worker_id, lease_id=str(lease_id))
            except Exception as exc:  # noqa: BLE001 -- Preserve the worker handler retry contract.
                jm.fail_job(int(job["id"]), error=str(exc), retryable=bool(getattr(exc, "retryable", True)),
                            backoff_seconds=getattr(exc, "backoff_seconds", 1) or 1, **authority)
            else:
                source_format = str(payload.get("source_format") or "chatbook").strip().lower()
                result = {"path": outcome["path"]} if action == "export" and "path" in outcome else outcome
                if action == "import" and source_format == "chatbook":
                    result = None
                jm.complete_job(int(job["id"]), result=result, **authority)
            finally:
                renewal.cancel()
                await asyncio.gather(renewal, return_exceptions=True)
        except asyncio.CancelledError:
            logger.info("Core Jobs worker cancellation received; exiting worker loop")
            raise
        except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS:
            logger.exception("Core Jobs worker loop error")
            try:
                get_metrics_registry().increment(
                    "app_exception_events_total",
                    labels={"component": "core_jobs_worker", "event": "worker_loop_error"},
                )
            except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS:
                logger.debug("metrics increment failed for worker_loop_error")
            await asyncio.sleep(poll_sleep)
        finally:
            try:
                job_scope.close()
            except Exception as exc:  # noqa: BLE001 - nothing restarts this worker; log and take the next job
                logger.warning(
                    "Core Jobs worker: ChaCha operation cleanup failed for job {} ({})",
                    (job or {}).get("id"),
                    type(exc).__name__,
                )


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run_chatbooks_core_jobs_worker())
