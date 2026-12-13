from __future__ import annotations

import asyncio
import contextlib
import math
import os
import signal
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from loguru import logger

from tldw_Server_API.app.core.Chatbooks.chatbook_models import (
    FULL_ACCOUNT_EXPORT_MODE,
    ConflictResolution,
    ContentType,
    ExportStatus,
    ImportStatus,
    coerce_chatbook_export_version,
    queued_import_content_selections,
)
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService, record_failed_import_result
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

try:
    from psycopg.errors import LockNotAvailable, QueryCanceled
except ImportError:
    _LEASE_RENEW_EXCEPTIONS = _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS
else:
    _LEASE_RENEW_EXCEPTIONS = (*_CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS, LockNotAvailable, QueryCanceled)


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


def _count_result_items(counts: object) -> int:
    """Return the non-negative item total from redacted result counts."""
    if not isinstance(counts, dict):
        return 0
    total = 0
    for value in counts.values():
        if isinstance(value, bool):
            continue
        try:
            total += max(0, int(value or 0))
        except (TypeError, ValueError):
            continue
    return total


def _safe_remove_export_file(export_dir: str | Path, path_value: str | None) -> None:
    """Best-effort cleanup for export archives created after cancellation."""
    if not path_value:
        return
    try:
        export_path = Path(path_value).resolve()
        export_dir = Path(export_dir).resolve()
        if os.path.commonpath([str(export_path), str(export_dir)]) != str(export_dir):
            logger.warning(f"Refusing to delete export outside export dir: {export_path}")
            return
        if export_path.exists() and export_path.is_file():
            export_path.unlink()
    except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS as cleanup_err:
        logger.debug(f"Core Jobs Worker: failed to remove cancelled export file {path_value}: {cleanup_err}")


async def _run_foreign_import(
    svc: ChatbookService, payload: dict, job: dict, jm: JobManager,
    worker_id: str, lease_id: str, chatbooks_job_id: str | None,
    action: str, start_renewal, lease_budget: _LeaseBudget,
) -> None:
    from tldw_Server_API.app.core.Chatbooks.services.jobs_worker import (
        _handle_import,
        _handle_openwebui_attachment_hydration,
        _OpenWebUIImportFinalization,
    )

    _renew_task = None
    result, failure = None, None
    finalization = _OpenWebUIImportFinalization() if action == "import" else None
    terminal_ack = False
    publish_import_result = True
    try:
        current = jm.get_job(int(job["id"])) or {}
        if str(current.get("status") or "").lower() != "processing":
            return
        ij = svc._get_import_job(chatbooks_job_id) if action == "import" else None
        if not current.get("cancel_requested_at") and not (ij and ij.status == ImportStatus.CANCELLED):
            _renew_task = await start_renewal(int(job["id"]))
            try:
                if action == "import":
                    result = await _handle_import(svc, payload, chatbooks_job_id, finalization=finalization)
                else:
                    result = await _handle_openwebui_attachment_hydration(svc, payload, job)
            except Exception as exc:  # noqa: BLE001 -- Finalize one leased job; never swallow worker cancellation.
                failure = exc
        if lease_budget.remaining() <= 0:
            return
        current = jm.get_job(int(job["id"])) or {}
        # Public cancellation persists the linked import before its core cancel request.
        ij = svc._get_import_job(chatbooks_job_id) if action == "import" else None
        if current.get("cancel_requested_at") or (ij and ij.status == ImportStatus.CANCELLED):
            publish_import_result = False
            terminal_ack = jm.finalize_cancelled(
                int(job["id"]),
                reason="cancel requested during processing",
                expected_uuid=str(job["uuid"]),
                worker_id=worker_id,
                lease_id=str(lease_id),
            )
            if terminal_ack and ij:
                ij.status = ImportStatus.CANCELLED
                ij.completed_at = datetime.now(timezone.utc)
                svc._save_import_job(ij)
        elif str(current.get("status") or "").lower() != "processing":
            return
        elif failure is not None:
            retryable = bool(getattr(failure, "retryable", True))
            accepted = jm.fail_job(
                int(job["id"]),
                error=str(failure),
                retryable=retryable,
                backoff_seconds=getattr(failure, "backoff_seconds", 1) or 1,
                worker_id=worker_id,
                lease_id=str(lease_id),
                completion_token=str(lease_id),
                enforce=True,
            )
            terminal_ack = accepted and not retryable
            if accepted and retryable and finalization is not None:
                # Jobs can exhaust retries or quarantine even on a retryable failure.
                committed = jm.get_job(int(job["id"])) or {}
                terminal_ack = (
                    committed.get("status") in {"failed", "quarantined"}
                    and committed.get("uuid") == job.get("uuid")
                    and committed.get("completion_token") == str(lease_id)
                )
        else:
            terminal_ack = jm.complete_job(
                int(job["id"]),
                result=result,
                worker_id=worker_id,
                lease_id=str(lease_id),
                completion_token=str(lease_id),
                enforce=True,
            )
    finally:
        try:
            if _renew_task is not None:
                _renew_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await _renew_task
        finally:
            if terminal_ack and finalization is not None:
                finalization.finish(publish=publish_import_result)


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
            chatbooks_job_id = payload.get("chatbooks_job_id")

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


            source_format = str(payload.get("source_format") or "chatbook").strip().lower()
            if action == "openwebui_attachment_hydration" or (action == "import" and source_format != "chatbook"):
                await _run_foreign_import(
                    svc, payload, job, jm, worker_id, lease_id, chatbooks_job_id, action, _start_renewal, lease_budget,
                )
                continue

            if action == "export":
                _renew_task = None
                file_path: str | None = None
                try:
                    ej = svc._get_export_job(chatbooks_job_id)
                except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS as e:
                    logger.debug(f"Core Jobs Worker: get export job failed {chatbooks_job_id}: {e}")
                    try:
                        get_metrics_registry().increment(
                            "app_warning_events_total",
                            labels={"component": "core_jobs_worker", "event": "get_export_job_failed"},
                        )
                    except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS:
                        logger.debug("metrics increment failed for get_export_job_failed")
                    ej = None
                if ej:
                    ej.status = ExportStatus.IN_PROGRESS
                    ej.started_at = datetime.now(timezone.utc)
                    svc._save_export_job(ej)
                # Pre-flight cancel check
                cur = jm.get_job(int(job["id"])) or {}
                if cur.get("cancel_requested_at"):
                    if ej:
                        ej.status = ExportStatus.CANCELLED
                        ej.completed_at = datetime.now(timezone.utc)
                        svc._save_export_job(ej)
                    jm.finalize_cancelled(
                        int(job["id"]),
                        reason="cancel requested before start",
                        expected_uuid=str(job["uuid"]),
                        worker_id=worker_id,
                        lease_id=str(lease_id),
                    )
                    continue
                try:
                    # Build selections
                    raw_selections = payload.get("content_selections")
                    selection_mode = str(
                        payload.get("selection_mode")
                        or (FULL_ACCOUNT_EXPORT_MODE if raw_selections is None or raw_selections == {} else "allowlist")
                    )
                    cs = None if selection_mode == FULL_ACCOUNT_EXPORT_MODE else {}
                    if cs is not None:
                        for k, v in (raw_selections or {}).items():
                            with contextlib.suppress(_CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS):
                                cs[ContentType(k)] = v
                        if sum(len(ids or []) for ids in cs.values()) == 0:
                            err_msg = "Export allowlist contains no exportable items."
                            if ej:
                                ej.status = ExportStatus.FAILED
                                ej.completed_at = datetime.now(timezone.utc)
                                ej.error_message = err_msg
                                svc._save_export_job(ej)
                            jm.fail_job(
                                int(job["id"]),
                                error=err_msg,
                                retryable=False,
                                worker_id=worker_id,
                                lease_id=str(lease_id),
                                completion_token=str(lease_id),
                            )
                            continue
                    try:
                        format_version = coerce_chatbook_export_version(payload.get("format_version"))
                    except ValueError as exc:
                        err_msg = str(exc)
                        if ej:
                            ej.status = ExportStatus.FAILED
                            ej.completed_at = datetime.now(timezone.utc)
                            ej.error_message = err_msg
                            svc._save_export_job(ej)
                        jm.fail_job(
                            int(job["id"]),
                            error=err_msg,
                            retryable=False,
                            worker_id=worker_id,
                            lease_id=str(lease_id),
                            completion_token=str(lease_id),
                        )
                        continue
                    # Start periodic lease renewal during heavy processing
                    _renew_task = await _start_renewal(int(job["id"]))
                    ok, msg, file_path = await svc._create_chatbook_sync_wrapper(
                        name=payload.get("name"),
                        description=payload.get("description"),
                        content_selections=cs,
                        author=payload.get("author"),
                        include_media=bool(payload.get("include_media")),
                        media_quality=str(payload.get("media_quality", "compressed")),
                        include_embeddings=bool(payload.get("include_embeddings")),
                        include_generated_content=bool(payload.get("include_generated_content", True)),
                        tags=payload.get("tags") or [],
                        categories=payload.get("categories") or [],
                        format_version=format_version,
                        selection_mode=selection_mode,
                    )
                    if lease_budget.remaining() <= 0:
                        _safe_remove_export_file(svc.export_dir, file_path)
                        continue
                    if ok:
                        # Mid-flight cancel check (honor cancellation request or terminal state)
                        cur = jm.get_job(int(job["id"])) or {}
                        if cur.get("cancel_requested_at") or (cur.get("status") and str(cur.get("status")).lower() != "processing"):
                            if ej:
                                ej.status = ExportStatus.CANCELLED
                                ej.completed_at = datetime.now(timezone.utc)
                                svc._save_export_job(ej)
                            _safe_remove_export_file(svc.export_dir, file_path)
                            jm.finalize_cancelled(
                                int(job["id"]),
                                reason="cancel requested during processing",
                                expected_uuid=str(job["uuid"]),
                                worker_id=worker_id,
                                lease_id=str(lease_id),
                            )
                            continue
                        try:
                            ej = svc._get_export_job(chatbooks_job_id)
                        except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS:
                            ej = None
                        if ej and ej.status != ExportStatus.CANCELLED:
                            ej.status = ExportStatus.COMPLETED
                            ej.completed_at = datetime.now(timezone.utc)
                            ej.output_path = file_path
                            terminal_metadata = svc.build_export_job_metadata(file_path)
                            inventory_summary = terminal_metadata.get("account_inventory_summary")
                            counts = (
                                inventory_summary.get("counts")
                                if isinstance(inventory_summary, dict)
                                else None
                            )
                            total_items = _count_result_items(counts)
                            ej.progress_percentage = 100
                            ej.total_items = total_items
                            ej.processed_items = total_items
                            ej.metadata = {
                                **(ej.metadata if isinstance(ej.metadata, dict) else {}),
                                **terminal_metadata,
                            }
                            try:
                                ej.file_size_bytes = Path(file_path).stat().st_size if file_path else None
                            except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS as e:
                                logger.debug(f"Core Jobs Worker: stat exported file failed: {e}")
                                try:
                                    get_metrics_registry().increment(
                                        "app_warning_events_total",
                                        labels={"component": "core_jobs_worker", "event": "export_stat_failed"},
                                    )
                                except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS:
                                    logger.debug("metrics increment failed for export_stat_failed")
                            now_utc = datetime.now(timezone.utc)
                            ej.expires_at = svc._get_export_expiry(now_utc)
                            download_expires_at = svc._get_download_expiry(now_utc, ej.expires_at)
                            ej.download_url = svc._build_download_url(ej.job_id, download_expires_at)
                            svc._save_export_job(ej)
                        jm.complete_job(
                            int(job["id"]), result={"path": file_path}, worker_id=worker_id,
                            lease_id=str(lease_id), completion_token=str(lease_id), enforce=True,
                        )
                    else:
                        try:
                            ej = svc._get_export_job(chatbooks_job_id)
                        except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS as e:
                            logger.debug(f"Core Jobs Worker: get export job (post-fail) failed {chatbooks_job_id}: {e}")
                            ej = None
                        if ej:
                            ej.status = ExportStatus.FAILED
                            ej.completed_at = datetime.now(timezone.utc)
                            ej.error_message = msg
                            svc._save_export_job(ej)
                        jm.fail_job(
                            int(job["id"]), error=str(msg), retryable=False, worker_id=worker_id,
                            lease_id=str(lease_id), completion_token=str(lease_id), enforce=True,
                        )
                finally:
                    if _renew_task is not None:
                        try:
                            _renew_task.cancel()
                        except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS as e:
                            logger.debug(f"Core Jobs Worker: failed to cancel renew task: {e}")
                            try:
                                get_metrics_registry().increment(
                                    "app_warning_events_total",
                                    labels={"component": "core_jobs_worker", "event": "renew_task_cancel_failed"},
                                )
                            except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS:
                                logger.debug("metrics increment failed for renew_task_cancel_failed")
            elif action == "import":
                result = None
                file_ref = payload.get("file_token") or payload.get("file_path")
                archive_consumed = False
                _renew_task = None
                try:
                    ij = svc._get_import_job(chatbooks_job_id)
                    if ij:
                        ij.status = ImportStatus.IN_PROGRESS
                        ij.started_at = datetime.now(timezone.utc)
                        svc._save_import_job(ij)
                    # Pre-flight cancel check
                    cur = jm.get_job(int(job["id"])) or {}
                    if cur.get("cancel_requested_at"):
                        if ij:
                            ij.status = ImportStatus.CANCELLED
                            ij.completed_at = datetime.now(timezone.utc)
                            svc._save_import_job(ij)
                        archive_consumed = jm.finalize_cancelled(
                            int(job["id"]),
                            reason="cancel requested before start",
                            expected_uuid=str(job["uuid"]),
                            worker_id=worker_id,
                            lease_id=str(lease_id),
                        )
                        continue
                    raw_content_selections = queued_import_content_selections(payload)
                    cs = None if raw_content_selections is None else {}
                    if cs is not None:
                        for k, v in raw_content_selections.items():
                            try:
                                cs[ContentType(k)] = v
                            except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS as e:
                                logger.debug(f"Core Jobs Worker: invalid content type {k}: {e}")
                                try:
                                    get_metrics_registry().increment(
                                        "app_warning_events_total",
                                        labels={"component": "core_jobs_worker", "event": "invalid_content_type"},
                                    )
                                except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS:
                                    logger.debug("metrics increment failed for invalid_content_type")
                    conf_val = payload.get("conflict_resolution", "skip")
                    try:
                        conf = ConflictResolution(conf_val)
                    except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS as e:
                        logger.debug(f"Core Jobs Worker: invalid conflict_resolution {conf_val}: {e}; defaulting to SKIP")
                        conf = ConflictResolution.SKIP
                    import_media = bool(payload.get("import_media", False))
                    import_embeddings = bool(payload.get("import_embeddings", False))
                    unsupported_conflicts = {ConflictResolution.OVERWRITE, ConflictResolution.MERGE, ConflictResolution.ASK}
                    if conf in unsupported_conflicts:
                        ok = False
                        msg = (
                            f"Conflict resolution '{conf.value}' is not supported yet. "
                            "Use 'skip' or 'rename'."
                        )
                    else:
                        _renew_task = await _start_renewal(int(job["id"]))
                        ok, msg, result = await asyncio.to_thread(
                            svc._import_chatbook_sync,
                            file_ref, cs,
                            conf,
                            bool(payload.get("prefix_imported", False)),
                            import_media,
                            import_embeddings,
                        )
                        if lease_budget.remaining() <= 0:
                            continue
                        ok, msg, result = await svc.finalize_account_restore(ok, msg, result)
                    if lease_budget.remaining() <= 0:
                        continue
                    ij = svc._get_import_job(chatbooks_job_id)
                    if ok:
                        # Mid-flight cancel check (honor cancellation request or terminal state)
                        cur = jm.get_job(int(job["id"])) or {}
                        if cur.get("cancel_requested_at") or (cur.get("status") and str(cur.get("status")).lower() != "processing"):
                            if ij:
                                ij.status = ImportStatus.CANCELLED
                                ij.completed_at = datetime.now(timezone.utc)
                                svc._save_import_job(ij)
                            archive_consumed = jm.finalize_cancelled(
                                int(job["id"]),
                                reason="cancel requested during processing",
                                expected_uuid=str(job["uuid"]),
                                worker_id=worker_id,
                                lease_id=str(lease_id),
                            )
                            continue
                        if ij and ij.status != ImportStatus.CANCELLED:
                            ij.status = ImportStatus.COMPLETED
                            ij.completed_at = datetime.now(timezone.utc)
                            ij.progress_percentage = 100
                            if isinstance(result, dict):
                                imported_items = (
                                    result.get("imported_items")
                                    if isinstance(result.get("imported_items"), dict)
                                    else {}
                                )
                                skipped_non_restorable = (
                                    result.get("skipped_non_restorable")
                                    if isinstance(result.get("skipped_non_restorable"), dict)
                                    else {}
                                )
                                successful_count = _count_result_items(imported_items)
                                skipped_count = _count_result_items(skipped_non_restorable)
                                total_items = successful_count + skipped_count
                                ij.total_items = total_items
                                ij.processed_items = total_items
                                ij.successful_items = successful_count
                                ij.skipped_items = skipped_count
                                result_warnings = (
                                    result.get("warnings")
                                    if isinstance(result.get("warnings"), list)
                                    else []
                                )
                                ij.warnings = list(ij.warnings or []) + [
                                    warning
                                    for warning in result_warnings
                                    if warning not in (ij.warnings or [])
                                ]
                                ij.metadata = {
                                    **(ij.metadata if isinstance(ij.metadata, dict) else {}),
                                    "imported_items": imported_items,
                                    "inventory_summary": result.get("inventory_summary"),
                                    "skipped_non_restorable": skipped_non_restorable,
                                    **({"id_maps": result["id_maps"]} if isinstance(result.get("id_maps"), dict) else {}),
                                }
                            else:
                                ij.total_items = 0
                                ij.processed_items = 0
                            svc._save_import_job(ij)
                        archive_consumed = jm.complete_job(
                            int(job["id"]), worker_id=worker_id, lease_id=str(lease_id), completion_token=str(lease_id),
                            enforce=True,
                        )
                    else:
                        if ij and ij.status != ImportStatus.CANCELLED:
                            record_failed_import_result(ij, result)
                            ij.status = ImportStatus.FAILED
                            ij.completed_at = datetime.now(timezone.utc)
                            ij.error_message = msg
                            svc._save_import_job(ij)
                        archive_consumed = jm.fail_job(
                            int(job["id"]), error=str(msg), retryable=False, worker_id=worker_id,
                            lease_id=str(lease_id), completion_token=str(lease_id), enforce=True,
                        )
                finally:
                    if _renew_task is not None:
                        try:
                            _renew_task.cancel()
                        except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS as e:
                            logger.debug(f"Core Jobs Worker: failed to cancel renew task (import): {e}")
                            try:
                                get_metrics_registry().increment(
                                    "app_warning_events_total",
                                    labels={"component": "core_jobs_worker", "event": "renew_task_cancel_failed"},
                                )
                            except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS:
                                logger.debug("metrics increment failed for renew_task_cancel_failed")
                    if file_ref and archive_consumed:
                        try:
                            cleanup_path = svc._resolve_import_archive_path(file_ref)
                            if cleanup_path.exists() and cleanup_path.is_file():
                                cleanup_path.unlink()
                        except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS as cleanup_err:
                            logger.debug(f"Core Jobs Worker: failed to remove import archive {file_ref}: {cleanup_err}")
            else:
                jm.fail_job(int(job["id"]), error="unknown action", retryable=False, worker_id=worker_id, lease_id=str(lease_id), completion_token=str(lease_id))
        except asyncio.CancelledError:
            logger.info("Core Jobs worker cancellation received; exiting worker loop")
            raise
        except _CORE_JOBS_WORKER_NONCRITICAL_EXCEPTIONS:
            if claiming and stop_event is not None and stop_event.is_set():
                raise
            logger.exception("Core Jobs worker loop error")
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
