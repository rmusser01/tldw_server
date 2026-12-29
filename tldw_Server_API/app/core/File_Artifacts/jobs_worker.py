"""
File Artifacts Jobs worker.

- Consumes core Jobs entries for file artifact exports.
- domain = "files"
- queue = os.getenv("FILES_JOBS_QUEUE", "default")
- job_type = "file_artifact_export"

Payload fields:
- file_id (required)
- user_id (optional, must match the required queue owner)
- export_format (required)
- max_bytes (optional)
- export_ttl_seconds (optional)

Usage:
  python -m tldw_Server_API.app.core.File_Artifacts.jobs_worker
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from typing import Any
from uuid import UUID

from loguru import logger

from tldw_Server_API.app.core.config import load_comprehensive_config
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase, FileExportChanged
from tldw_Server_API.app.core.DB_Management.content_backend import get_content_backend
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.file_export_handoffs import FileExportHandoffs
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.exceptions import (
    FileArtifactsError,
    FileArtifactsJobError,
    FileArtifactsValidationError,
)
from tldw_Server_API.app.core.File_Artifacts.file_artifacts_schemas import FileCreateOptions
from tldw_Server_API.app.core.File_Artifacts.file_artifacts_service import FileArtifactsService
from tldw_Server_API.app.core.Jobs.worker_owner import resolve_worker_owner
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK
from tldw_Server_API.app.core.Jobs.worker_utils import coerce_int as _coerce_int
from tldw_Server_API.app.core.Jobs.worker_utils import jobs_manager_from_env as _jobs_manager

FILES_DOMAIN = "files"
FILES_JOB_TYPE = "file_artifact_export"

_NON_RETRYABLE_FILE_ARTIFACT_CODES = {
    "unsupported_file_type",
    "persist_required",
    "unsupported_export_format",
    "invalid_export_mode",
    "invalid_async_mode",
    "export_size_exceeded",
    "row_limit_exceeded",
    "cell_limit_exceeded",
    "storage_quota_exceeded",
    "reference_image_invalid",
    "reference_image_not_found",
    "reference_image_unsupported_by_backend",
    "reference_image_unsupported_by_model",
}


def _resolve_user_id(job: dict[str, Any], payload: dict[str, Any]) -> str:
    """Reject orphaned exports before accessing a user's files."""
    if not str(job.get("owner_user_id") or "").strip():
        raise FileArtifactsJobError("missing owner_user_id", retryable=False)
    try:
        return resolve_worker_owner(job, payload)
    except ValueError:
        raise FileArtifactsJobError("invalid export owner", retryable=False) from None


def _job_failure_from_exception(exc: Exception) -> FileArtifactsJobError:
    """Convert export failures into sanitized job errors with retry metadata."""
    if isinstance(exc, FileArtifactsValidationError):
        return FileArtifactsJobError(exc.code, retryable=False)
    if isinstance(exc, FileArtifactsError):
        retryable = exc.code not in _NON_RETRYABLE_FILE_ARTIFACT_CODES
        return FileArtifactsJobError(exc.code, retryable=retryable)
    return FileArtifactsJobError("file_artifact_export_failed", retryable=True)


async def _handle_export_job(job: dict[str, Any]) -> dict[str, Any]:
    payload = job.get("payload") or {}
    job_type = str(job.get("job_type") or payload.get("job_type") or "").strip().lower()
    if job_type and job_type != FILES_JOB_TYPE:
        raise FileArtifactsJobError(f"unsupported job_type: {job_type}", retryable=False)

    user_id = _resolve_user_id(job, payload)
    if job.get("uuid") is not None and str(job.get("owner_user_id")) != user_id:
        raise FileArtifactsJobError("file_artifact_owner_mismatch", retryable=False)
    file_id_raw = payload.get("file_id")
    try:
        file_id = int(file_id_raw)
    except (TypeError, ValueError):
        raise FileArtifactsJobError("invalid file_id", retryable=False) from None

    export_format = str(payload.get("export_format") or "").strip().lower()
    if not export_format:
        raise FileArtifactsJobError("missing export_format", retryable=False)

    with scoped_context(user_id=int(user_id), is_admin=False), CollectionsDatabase.for_user(user_id=user_id) as cdb:
        service = FileArtifactsService(cdb, user_id=user_id)
        try:
            row = cdb.get_file_artifact(file_id)
        except KeyError:
            raise FileArtifactsJobError("file_artifact_not_found", retryable=False) from None

        job_uuid = job.get("uuid")
        intent = None
        store = FileExportHandoffs(cdb)
        if job_uuid is not None:
            generation = str(UUID(str(job_uuid)))
            job_id = str(job["id"])
            intent = store.get(file_id)
            supplied = payload.get("export_generation")
            if supplied is None and intent is None and row.export_status == "pending":
                options = FileCreateOptions(
                    persist=True, max_bytes=payload.get("max_bytes"), export_ttl_seconds=payload.get("export_ttl_seconds"),
                )
                intent = store.adopt_legacy(file_id, generation, job_id, {
                    "format": export_format, "file_type": "data_table" if row.file_type in {"csv_table", "json_table"} else row.file_type, "max_bytes": service._resolve_max_bytes(options),
                    "ttl": service._resolve_export_ttl_seconds(options),
                })
            if supplied is None and intent is None and row.export_status == "none" and row.export_job_id is None:
                # A still-running legacy submitter has not attached its numeric Jobs receipt.
                raise FileArtifactsJobError("file_artifact_handoff_pending", retryable=True)
            if intent is None or generation != intent.generation or (supplied is not None and supplied != generation):
                return {"skipped": True, "status": row.export_status}
            store.attach_job(intent, job_id)
            if not intent.published and row.export_status == "none" and job.get("lease_id"):
                if await service.reopen_admin_retry(intent, str(job["lease_id"])):
                    row = cdb.get_file_artifact(file_id)
            if intent.published or row.export_status == "ready":
                return {"skipped": True, "status": row.export_status}
            if row.export_status != "pending":
                raise FileArtifactsJobError("file_artifact_publication_pending", retryable=True)

        if row.export_status == "ready" and row.export_storage_path:
            return {"skipped": True, "status": "ready"}

        file_type = row.file_type
        if file_type in {"csv_table", "json_table"}:
            file_type = "data_table"
        adapter = service.get_adapter(file_type)
        if adapter is None:
            raise FileArtifactsJobError(f"adapter_missing:{file_type}", retryable=False)

        try:
            structured = json.loads(row.structured_json)
        except (json.JSONDecodeError, TypeError) as exc:
            raise FileArtifactsJobError(f"structured_json_invalid:{exc}", retryable=False) from exc

        options = FileCreateOptions(
            persist=True,
            max_bytes=payload.get("max_bytes"),
            export_ttl_seconds=payload.get("export_ttl_seconds"),
        )
        if intent is not None:
            try:
                if not await service.publish_export_job(intent, adapter, structured):
                    latest = store.get(file_id)
                    if latest is None or latest.generation != intent.generation or not latest.published:
                        raise FileArtifactsError("file_artifact_publication_pending")
                saved = cdb.get_file_artifact(file_id)
                return {"status": saved.export_status, "bytes": saved.export_bytes, "expires_at": saved.export_expires_at}
            except Exception as exc:
                failure = _job_failure_from_exception(exc)
                logger.error("file_artifacts worker: export failed error_type={}", type(exc).__name__)
                raise failure from exc
        try:
            export_info = await service.export_artifact_for_job(
                adapter=adapter,
                structured=structured,
                file_id=file_id,
                export_format=export_format,
                options=options,
                expected_generation=row.export_generation,
            )
            return {
                "status": export_info.status,
                "bytes": export_info.bytes,
                "expires_at": export_info.expires_at.isoformat() if export_info.expires_at else None,
            }
        except FileExportChanged:
            return {"skipped": True, "status": cdb.get_file_artifact(file_id).export_status}
        except Exception as exc:
            logger.error("file_artifacts worker: export failed error_type={}", type(exc).__name__)
            try:
                cdb.update_file_artifact_export(
                    file_id,
                    export_status="none",
                    expected_generation=row.export_generation,
                    export_format=row.export_format or export_format,
                    export_storage_path=None,
                    export_bytes=row.export_bytes,
                    export_content_type=row.export_content_type,
                    export_job_id=row.export_job_id,
                    export_expires_at=None,
                    export_consumed_at=None,
                )
            except Exception as reset_exc:
                logger.warning(
                    "file_artifacts worker: failed to reset export status error_type={}",
                    type(reset_exc).__name__,
                )
            raise _job_failure_from_exception(exc) from exc


async def _record_terminal_failure(job: dict[str, Any], _error: Exception) -> None:
    """WorkerSDK invokes this only after the exact Job became terminal."""
    payload = job.get("payload") or {}
    user = _resolve_user_id(job, payload)
    if str(job.get("owner_user_id")) != user:
        return
    with scoped_context(user_id=int(user)), CollectionsDatabase.for_user(user_id=user) as cdb:
        store = FileExportHandoffs(cdb)
        intent = store.get(int(payload["file_id"]))
        if intent and intent.generation == str(job["uuid"]):
            service = FileArtifactsService(cdb, user_id=user)
            await asyncio.to_thread(service.apply_terminal_job, intent)
            await service.clean_abandoned_exports()


def _owners_with_handoffs() -> list[str]:
    """Probe existing stores without creating new owner databases."""
    backend = get_content_backend(load_comprehensive_config())
    if backend is not None:
        return FileExportHandoffs.pending_shared_owners(backend)
    root = DatabasePaths.get_user_db_base_dir()
    owners = []
    for directory in root.iterdir() if root.is_dir() else ():
        if not directory.is_dir() or not directory.name.isdecimal():
            continue
        try:
            path = DatabasePaths.get_media_db_path(int(directory.name))
            if path.is_file() and FileExportHandoffs.sqlite_has_work(path):
                owners.append(directory.name)
        except Exception as exc:
            logger.warning("file_artifacts: owner handoff scan failed error_type={}", type(exc).__name__)
    return owners


async def _reconcile_owner(owner: str) -> None:
    with scoped_context(user_id=int(owner)), CollectionsDatabase.for_user(user_id=owner) as cdb:
        service = FileArtifactsService(cdb, user_id=owner)
        await asyncio.to_thread(service.recover_pending_exports)
        await service.clean_abandoned_exports()


async def _recover_handoffs() -> None:
    while True:
        try:
            for owner in await asyncio.to_thread(_owners_with_handoffs):
                try:
                    operation = asyncio.create_task(_reconcile_owner(owner))
                    try:
                        await asyncio.shield(operation)
                    except asyncio.CancelledError:
                        # Finish using the native handle before closing it during shutdown.
                        await operation
                        raise
                except Exception as exc:
                    logger.warning("file_artifacts: handoff recovery failed error_type={}", type(exc).__name__)
        except Exception as exc:
            logger.warning("file_artifacts: could not scan export handoffs error_type={}", type(exc).__name__)
        await asyncio.sleep(30)


async def run_file_artifacts_jobs_worker(stop_event: asyncio.Event | None = None) -> None:
    """Run the file artifacts jobs worker until stopped."""
    worker_id = (os.getenv("FILES_JOBS_WORKER_ID") or f"files-jobs-{os.getpid()}").strip()
    queue = (os.getenv("FILES_JOBS_QUEUE") or "default").strip() or "default"
    lease_seconds = _coerce_int(os.getenv("FILES_JOBS_LEASE_SECONDS") or os.getenv("JOBS_LEASE_SECONDS"), 60)
    renew_jitter = _coerce_int(os.getenv("FILES_JOBS_RENEW_JITTER_SECONDS") or os.getenv("JOBS_LEASE_RENEW_JITTER_SECONDS"), 5)
    renew_threshold = _coerce_int(os.getenv("FILES_JOBS_RENEW_THRESHOLD_SECONDS") or os.getenv("JOBS_LEASE_RENEW_THRESHOLD_SECONDS"), 10)
    cfg = WorkerConfig(
        domain=FILES_DOMAIN,
        queue=queue,
        worker_id=worker_id,
        lease_seconds=lease_seconds,
        renew_jitter_seconds=renew_jitter,
        renew_threshold_seconds=renew_threshold,
    )
    sdk = WorkerSDK(_jobs_manager(), cfg)
    _stop_watcher_task: asyncio.Task[None] | None = None

    if stop_event is not None:
        async def _watch_stop() -> None:
            await stop_event.wait()
            sdk.stop()

        _stop_watcher_task = asyncio.create_task(_watch_stop())

    logger.info("File Artifacts Jobs worker starting (queue={}, worker_id={})", queue, worker_id)
    recovery = asyncio.create_task(_recover_handoffs())
    try:
        await sdk.run(handler=_handle_export_job, on_failed=_record_terminal_failure)
    finally:
        recovery.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await recovery
        if _stop_watcher_task is not None and not _stop_watcher_task.done():
            _stop_watcher_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await _stop_watcher_task


if __name__ == "__main__":
    asyncio.run(run_file_artifacts_jobs_worker())
