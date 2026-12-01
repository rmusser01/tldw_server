"""Service layer for file artifacts validation, persistence, and exports."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from functools import partial
from http import HTTPStatus
from typing import Any
from uuid import UUID, uuid4

import aiofiles
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.exceptions import QuotaExceededError, StorageError
from tldw_Server_API.app.core.config import get_config_value
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.file_export_handoffs import FileExportHandoffs, FileExportIntent
from tldw_Server_API.app.core.exceptions import FileArtifactsError, FileArtifactsValidationError
from tldw_Server_API.app.core.File_Artifacts.adapter_registry import get_registry
from tldw_Server_API.app.core.File_Artifacts.adapters.base import ExportResult, FileAdapter, ValidationIssue
from tldw_Server_API.app.core.File_Artifacts.adapters.image_adapter import (
    reset_image_adapter_request_context,
    set_image_adapter_request_context,
)
from tldw_Server_API.app.core.File_Artifacts.export_job_storage import (
    abandon_job_export,
    install_export_file,
    job_filename,
    registered_export,
    save_job_export,
)
from tldw_Server_API.app.core.File_Artifacts.file_artifacts_schemas import (
    FileArtifact,
    FileCreateOptions,
    FileCreateRequest,
    FileExportInfo,
    FileExportRequest,
    FileValidationResult,
)
from tldw_Server_API.app.core.File_Artifacts.metrics import register_file_artifacts_metrics
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_utils import jobs_manager_from_env
from tldw_Server_API.app.core.Metrics import get_metrics_registry
from tldw_Server_API.app.core.Storage.generated_file_helpers import (
    save_and_register_file_export,
    save_and_register_image,
    save_and_register_spreadsheet,
)
from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc
from tldw_Server_API.app.services.storage_quota_service import get_storage_service

DEFAULT_MAX_BYTES = 10 * 1024 * 1024
DEFAULT_MAX_ROWS = 5000
DEFAULT_MAX_CELLS = 200000
DEFAULT_ASYNC_ROWS = 2000
DEFAULT_ASYNC_CELLS = 100000
INLINE_MAX_BYTES = 256 * 1024
INLINE_MAX_BYTES_UPPER_BOUND = 10 * 1024 * 1024
DEFAULT_EXPORT_TTL_SECONDS = 900
DEFAULT_MAX_EXPORT_TTL_SECONDS = DEFAULT_EXPORT_TTL_SECONDS

EXPORT_MIME_TYPES = {
    "ics": "text/calendar",
    "md": "text/markdown",
    "html": "text/html",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "csv": "text/csv",
    "json": "application/json",
    "png": "image/png",
    "jpg": "image/jpeg",
    "webp": "image/webp",
}


class FileArtifactsService:
    def __init__(
        self,
        cdb: CollectionsDatabase,
        *,
        user_id: int | str,
        job_manager: JobManager | None = None,
    ) -> None:
        self._cdb = cdb
        try:
            uid_int = int(user_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid user_id: must be integer or numeric string") from exc
        self._user_id_int = uid_int
        self._user_id = str(uid_int)
        self._registry = get_registry()
        self._jobs_manager: JobManager | None = job_manager
        register_file_artifacts_metrics()

    def get_adapter(self, file_type: str) -> FileAdapter | None:
        """Return the adapter for the requested file type, if available."""
        return self._registry.get_adapter(file_type)

    async def create_artifact(
        self,
        request: FileCreateRequest,
        *,
        request_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> tuple[FileArtifact, int]:
        """Create a file artifact and optionally enqueue an export."""
        adapter = self.get_adapter(request.file_type)
        if adapter is None:
            self._emit_metric("create", "failure", file_type=request.file_type, reason="unsupported_file_type")
            raise FileArtifactsError("unsupported_file_type")

        options = request.options
        if options.persist is not True:
            self._log_validation_failure(request_id, request.file_type, "persist_required")
            self._emit_metric("create", "failure", file_type=request.file_type, reason="validation")
            raise FileArtifactsError("persist_required")

        image_context_token = None
        if request.file_type == "image":
            image_context_token = set_image_adapter_request_context(collections_db=self._cdb, user_id=self._user_id)
        try:
            structured = adapter.normalize(request.payload)
        except FileArtifactsValidationError as exc:
            self._log_validation_failure(request_id, request.file_type, exc.code)
            self._emit_metric("create", "failure", file_type=request.file_type, reason="validation")
            raise
        except ValueError as exc:
            self._log_validation_failure(request_id, request.file_type, str(exc))
            self._emit_metric("create", "failure", file_type=request.file_type, reason="validation")
            raise FileArtifactsValidationError(str(exc)) from exc
        finally:
            if image_context_token is not None:
                reset_image_adapter_request_context(image_context_token)

        issues = adapter.validate(structured)
        errors, warnings = self._split_issues(issues)
        if errors:
            self._log_validation_failure(
                request_id,
                request.file_type,
                {"errors": [issue.code for issue in errors]},
            )
            self._emit_metric("create", "failure", file_type=request.file_type, reason="validation")
            raise FileArtifactsValidationError(
                "validation_errors",
                detail={"errors": [self._issue_to_payload(issue) for issue in errors]},
            )

        try:
            self._enforce_limits(request.file_type, structured, options)
            if request.export is not None:
                self._validate_export_request(adapter=adapter, export_req=request.export)
                validate_export = getattr(adapter, "validate_export", None)
                if callable(validate_export):
                    export_errors = validate_export(structured, format=request.export.format)
                    if export_errors:
                        raise FileArtifactsValidationError(
                            "validation_errors", detail={"errors": [self._issue_to_payload(item) for item in export_errors]},
                        )
        except FileArtifactsValidationError as exc:
            self._log_validation_failure(request_id, request.file_type, exc.code)
            self._emit_metric("create", "failure", file_type=request.file_type, reason="validation")
            raise

        validation = FileValidationResult(
            ok=True,
            warnings=[self._issue_to_payload(issue) for issue in warnings],
        )
        validation_json = json.dumps(validation.model_dump())
        structured_json = json.dumps(structured)
        title = request.title or self._default_title(request.file_type)
        retention_until = self._normalize_retention_until(options.retention_until)

        artifact_values = {
            "file_type": request.file_type, "title": title, "structured_json": structured_json,
            "validation_json": validation_json, "retention_until": retention_until,
        }
        export = request.export
        if export is not None and (
            export.async_mode == "async" or (
                export.async_mode == "auto" and self._should_export_async(adapter.file_type, structured, options, export.format)
            )
        ):
            if idempotency_key is not None and (not idempotency_key.strip() or len(idempotency_key) > 256):
                raise FileArtifactsValidationError("invalid_idempotency_key")
            key = None if idempotency_key is None else hashlib.sha256(idempotency_key.encode()).hexdigest()
            requested = json.dumps(request.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
            intent = FileExportHandoffs(self._cdb).reserve(
                artifact_values, request_key=key, request_digest=hashlib.sha256(requested.encode()).hexdigest(),
                settings={
                    "format": export.format, "file_type": adapter.file_type, "max_bytes": self._resolve_max_bytes(options),
                    "ttl": self._resolve_export_ttl_seconds(options), "request_id": request_id,
                    "queue": (os.getenv("FILES_JOBS_QUEUE") or "default").strip() or "default",
                },
            )
            job_id = self.dispatch_export(intent)
            row = self._cdb.get_file_artifact(intent.file_id)
            artifact = self._build_artifact_from_row(row)
            artifact.export.job_id = job_id
            self._emit_metric("export", "enqueued", file_type=adapter.file_type, export_format=export.format)
            self._emit_metric("create", "success", file_type=request.file_type)
            return artifact, HTTPStatus.ACCEPTED

        row = self._cdb.create_file_artifact(**artifact_values)

        export_info = FileExportInfo(status="none")
        status_code = HTTPStatus.OK

        if request.export is not None:
            try:
                export_info, status_code = await self._handle_export(
                    adapter=adapter,
                    structured=structured,
                    file_id=row.id,
                    export_req=request.export,
                    options=options,
                    request_id=request_id,
                )
            except FileArtifactsError as exc:
                self._rollback_artifact(row.id)
                self._log_export_failure(request_id, request.file_type, request.export.format, exc.detail or exc.code)
                self._emit_metric("create", "failure", file_type=request.file_type, reason="export")
                self._emit_metric(
                    "export",
                    "failure",
                    file_type=request.file_type,
                    export_format=request.export.format,
                )
                raise
            except Exception as exc:
                self._rollback_artifact(row.id)
                self._log_export_failure(request_id, request.file_type, request.export.format, str(exc))
                self._emit_metric("create", "failure", file_type=request.file_type, reason="export")
                self._emit_metric(
                    "export",
                    "failure",
                    file_type=request.file_type,
                    export_format=request.export.format,
                )
                raise
            row = self._cdb.get_file_artifact(row.id)

        artifact = self._build_artifact_from_row(row, export_override=export_info)
        self._emit_metric("create", "success", file_type=request.file_type)
        return artifact, status_code

    def get_artifact(self, file_id: int) -> FileArtifact:
        """Fetch a file artifact by id."""
        row = self._cdb.get_file_artifact(file_id)
        return self._build_artifact_from_row(row)

    async def export_artifact_for_job(
        self,
        *,
        adapter: FileAdapter,
        structured: dict[str, Any],
        file_id: int,
        export_format: str,
        options: FileCreateOptions,
    ) -> FileExportInfo:
        """Export and persist a file artifact for the jobs worker."""
        if export_format not in adapter.export_formats:
            raise FileArtifactsValidationError("unsupported_export_format")
        export_req = FileExportRequest(format=export_format, mode="url", async_mode="async")
        export_result = await self._export_sync(adapter, structured, export_format)
        if adapter.file_type == "image" and structured.get("reference_file_id") is not None:
            self._persist_structured_json(file_id, structured)
        return await self._finalize_export(file_id, export_req, export_result, options, file_type=adapter.file_type)

    def dispatch_export(self, intent: FileExportIntent) -> str:
        """Admit or find this immutable job, then attach its numeric receipt."""
        if intent.job_id:
            return intent.job_id
        settings = intent.settings
        try:
            manager = self._get_jobs_manager()
            job = self._export_job(intent)
            if job is None:
                try:
                    job = manager.create_job(
                        domain="files", queue=settings["queue"], job_type="file_artifact_export",
                        payload={
                            "file_id": intent.file_id, "file_type": settings["file_type"], "export_format": settings["format"],
                            "user_id": self._user_id, "max_bytes": settings["max_bytes"],
                            "export_ttl_seconds": settings["ttl"], "export_generation": intent.generation,
                        },
                        owner_user_id=self._user_id, priority=5, max_retries=3, request_id=settings["request_id"],
                        idempotency_key=f"file-export:{intent.generation}", job_uuid=UUID(intent.generation),
                    )
                except Exception:
                    job = self._export_job(intent)
                    if job is None:
                        raise
            if str(job.get("uuid")) != intent.generation or not job.get("id"):
                raise ValueError("file_export_receipt_mismatch")
            job_id = str(job["id"])
            FileExportHandoffs(self._cdb).attach_job(intent, job_id)
            return job_id
        except Exception as exc:
            logger.error("file_artifacts: failed to enqueue export job error_type={}", type(exc).__name__)
            raise FileArtifactsError("export_job_enqueue_failed") from exc

    def _export_job(self, intent: FileExportIntent) -> dict[str, Any] | None:
        return self._get_jobs_manager().get_job_or_archived_by_uuid(
            intent.generation, domain="files", owner_user_id=self._user_id,
        )

    def apply_terminal_job(self, intent: FileExportIntent) -> None:
        FileExportHandoffs(self._cdb).sync_job_state(intent, partial(self._export_job, intent))

    async def reopen_admin_retry(self, intent: FileExportIntent, lease_id: str) -> bool:
        """A newly acquired, operator-requeued Job can reopen its own unconsumed export."""
        service = await get_storage_service()
        async with service.file_export_transaction(self._user_id_int):
            return await asyncio.to_thread(
                FileExportHandoffs(self._cdb).sync_job_state, intent, partial(self._export_job, intent), lease_id=lease_id,
            )

    def recover_pending_exports(self) -> int:
        """Resume every unpublished admission for this owner; an unavailable Job cannot starve later IDs."""
        store = FileExportHandoffs(self._cdb)
        after_id = recovered = 0
        while file_ids := store.pending_dispatches(after_id):
            for file_id in file_ids:
                intent = store.get(file_id)
                if intent is None:
                    continue
                try:
                    if intent.job_id is None:
                        self.dispatch_export(intent)
                        recovered += 1
                    else:
                        job = self._export_job(intent)
                        if job and job.get("status") in {"failed", "cancelled", "quarantined"}:
                            self.apply_terminal_job(intent)
                except Exception as exc:
                    logger.warning("file_artifacts: dispatch reconciliation failed error_type={}", type(exc).__name__)
            after_id = file_ids[-1]
        return recovered

    async def clean_abandoned_exports(self) -> None:
        """Recover interrupted terminal cleanup independently of the submitting HTTP connection."""
        store = FileExportHandoffs(self._cdb)
        after = ""
        while abandoned := await asyncio.to_thread(store.abandoned, after):
            for generation, settings in abandoned:
                try:
                    await abandon_job_export(self._user_id_int, generation, settings, partial(store.needs_retirement, generation))
                    await asyncio.to_thread(store.mark_retired, generation)
                except Exception as exc:
                    logger.warning("file_artifacts: terminal cleanup failed error_type={}", type(exc).__name__)
            after = abandoned[-1][0]
        await asyncio.to_thread(store.forget_detached)

    async def publish_export_job(self, intent: FileExportIntent, adapter: FileAdapter, structured: dict[str, Any]) -> bool:
        """Resume from the charged bytes before re-running an adapter or touching the download."""
        settings = intent.settings
        fmt = settings["format"]
        if fmt not in adapter.export_formats:
            raise FileArtifactsValidationError("unsupported_export_format")
        record = await registered_export(self._user_id_int, intent.generation)
        if record is None:
            if not isinstance(structured, dict):
                raise FileArtifactsValidationError("structured_json_invalid")
            errors, _ = self._split_issues(adapter.validate(structured))
            if errors:
                raise FileArtifactsValidationError("validation_errors")
            result = await self._export_sync(adapter, structured, fmt)
            if result.status != "ready" or not result.content:
                raise FileArtifactsError("export_failed")
            if len(result.content) > settings["max_bytes"]:
                raise FileArtifactsValidationError("export_size_exceeded")
            expires = datetime.now(timezone.utc) + timedelta(seconds=settings["ttl"])
            record = await self._register_generated_file_export(
                file_id=intent.file_id, file_type=adapter.file_type, export_format=fmt, content=result.content,
                content_type=result.content_type or EXPORT_MIME_TYPES.get(fmt), expires_at=expires, generation=intent.generation,
                structured_json=json.dumps(structured) if adapter.file_type == "image" and structured.get("reference_file_id") is not None else None,
            )
        filename = self._cdb.resolve_temp_output_storage_path(job_filename(intent.generation, fmt))
        destination = DatabasePaths.get_user_temp_outputs_dir(self._user_id_int) / filename
        source = DatabasePaths.get_user_outputs_dir(self._user_id_int) / record["storage_path"]
        expiry = parse_iso_utc(record["expires_at"])
        if expiry is None:
            raise FileArtifactsError("storage_persist_failed")
        updated = datetime.now(timezone.utc).isoformat()
        publication = asyncio.create_task(asyncio.to_thread(
            FileExportHandoffs(self._cdb).publish, intent,
            install=lambda: install_export_file(destination, source=source),
            storage_path=filename, byte_count=record["file_size_bytes"], content_type=record["mime_type"],
            expires_at=expiry.isoformat(), updated_at=updated,
        ))
        try:
            return await asyncio.shield(publication)
        except asyncio.CancelledError:
            # The worker owns the Collections handle until its thread finishes publication.
            await publication
            raise

    async def _handle_export(
        self,
        *,
        adapter,
        structured: dict[str, Any],
        file_id: int,
        export_req: FileExportRequest,
        options: FileCreateOptions,
        request_id: str | None = None,
    ) -> tuple[FileExportInfo, int]:
        self._validate_export_request(adapter=adapter, export_req=export_req)
        export_result = await self._export_sync(adapter, structured, export_req.format)
        if adapter.file_type == "image" and structured.get("reference_file_id") is not None:
            self._persist_structured_json(file_id, structured)
        if adapter.file_type == "image" and export_result.content:
            inline_max_bytes = self._resolve_inline_max_bytes_for_file_type(adapter.file_type)
            if len(export_result.content) > inline_max_bytes:
                raise FileArtifactsValidationError("export_size_exceeded")
        export_info = await self._finalize_export(file_id, export_req, export_result, options, file_type=adapter.file_type)
        self._emit_metric("export", "success", file_type=adapter.file_type, export_format=export_req.format)
        return export_info, HTTPStatus.OK

    async def _export_sync(self, adapter, structured: dict[str, Any], export_format: str) -> ExportResult:
        image_context_token = None
        if getattr(adapter, "file_type", None) == "image":
            image_context_token = set_image_adapter_request_context(collections_db=self._cdb, user_id=self._user_id)
        try:
            if export_format == "xlsx" or getattr(adapter, "file_type", None) == "image":
                return await asyncio.to_thread(adapter.export, structured, format=export_format)
            return adapter.export(structured, format=export_format)
        finally:
            if image_context_token is not None:
                reset_image_adapter_request_context(image_context_token)

    def _persist_structured_json(self, file_id: int, structured: dict[str, Any]) -> None:
        """Persist updated structured metadata back onto a file artifact row."""
        updated_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        q = (
            "UPDATE file_artifacts SET structured_json = ?, updated_at = ? "
            "WHERE id = ? AND user_id = ? AND deleted = 0"
        )
        params = (json.dumps(structured), updated_at, file_id, self._cdb.user_id)
        try:
            res = self._cdb.backend.execute(q, params)
        except Exception as exc:
            raise FileArtifactsError("storage_persist_failed", detail=str(exc)) from exc
        if res.rowcount <= 0:
            raise FileArtifactsError("storage_persist_failed", detail="file_artifact_not_found")

    def _get_jobs_manager(self) -> JobManager:
        if self._jobs_manager is None:
            self._jobs_manager = jobs_manager_from_env()
        return self._jobs_manager

    async def _finalize_export(
        self,
        file_id: int,
        export_req: FileExportRequest,
        export_result: ExportResult,
        options: FileCreateOptions,
        *,
        file_type: str,
    ) -> FileExportInfo:
        if export_result.status != "ready" or not export_result.content:
            raise FileArtifactsError("export_failed")

        byte_count = len(export_result.content)
        max_bytes = self._resolve_max_bytes(options)
        if byte_count > max_bytes:
            raise FileArtifactsValidationError("export_size_exceeded")

        content_type = export_result.content_type or EXPORT_MIME_TYPES.get(export_req.format)
        content_b64 = None
        inline_max_bytes = self._resolve_inline_max_bytes_for_file_type(file_type)
        inline_ready = export_req.mode == "inline" and inline_max_bytes > 0 and byte_count <= inline_max_bytes
        if inline_ready:
            content_b64 = base64.b64encode(export_result.content).decode("ascii")
        url = None
        expires_at = None
        storage_path: str | None = None
        export_updated = False
        try:
            if export_req.mode == "url" or not inline_ready:
                storage_path, _ = await self._write_export_file(file_id, export_req.format, export_result.content)
                ttl_seconds = self._resolve_export_ttl_seconds(options)
                expires_at = datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)
                self._cdb.update_file_artifact_export(
                    file_id,
                    export_status="ready",
                    export_format=export_req.format,
                    export_storage_path=storage_path,
                    export_bytes=byte_count,
                    export_content_type=content_type,
                    export_job_id=export_result.job_id,
                    export_expires_at=expires_at.replace(microsecond=0).isoformat(),
                    export_consumed_at=None,
                )
                export_updated = True
                url = self._build_export_url(file_id, export_req.format)
            else:
                consumed_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
                self._cdb.update_file_artifact_export(
                    file_id,
                    export_status="none",
                    export_format=export_req.format,
                    export_storage_path=None,
                    export_bytes=byte_count,
                    export_content_type=content_type,
                    export_job_id=export_result.job_id,
                    export_expires_at=None,
                    export_consumed_at=consumed_at,
                )
                export_updated = True
            if export_req.mode == "url" or not inline_ready:
                # Register generated files for storage/quota tracking.
                await self._register_generated_file_export(
                    file_id=file_id,
                    file_type=file_type,
                    export_format=export_req.format,
                    content=export_result.content,
                    content_type=content_type,
                    expires_at=expires_at,
                )
        except Exception:
            if storage_path:
                self._delete_temp_export_file(storage_path)
            if export_updated:
                try:
                    self._cdb.update_file_artifact_export(
                        file_id,
                        export_status="none",
                        export_format=export_req.format,
                        export_storage_path=None,
                        export_bytes=byte_count,
                        export_content_type=content_type,
                        export_job_id=export_result.job_id,
                        export_expires_at=None,
                        export_consumed_at=None,
                    )
                except Exception as reset_exc:
                    logger.warning(
                        "file_artifacts: failed to reset export state error_type={}",
                        type(reset_exc).__name__,
                    )
            raise
        return FileExportInfo(
            status="ready" if export_req.mode == "url" or not inline_ready else "none",
            format=export_req.format,
            url=url,
            content_type=content_type,
            bytes=byte_count,
            job_id=export_result.job_id,
            content_b64=content_b64,
            expires_at=expires_at,
        )

    async def _register_generated_file_export(
        self,
        *,
        file_id: int,
        file_type: str,
        export_format: str,
        content: bytes,
        content_type: str | None = None,
        expires_at: datetime | None = None,
        generation: str | None = None,
        structured_json: str | None = None,
    ) -> dict[str, Any] | None:
        """Persist export outputs into generated files storage for quota tracking."""
        try:
            if generation is not None:
                return await save_job_export(
                    user_id=self._user_id_int, generation=generation, file_id=file_id, file_type=file_type,
                    export_format=export_format, content=content, content_type=content_type, expires_at=expires_at,
                    authorize=partial(FileExportHandoffs(self._cdb).authorize_registration, generation, structured_json),
                )
            if file_type == "image":
                await save_and_register_image(
                    user_id=self._user_id_int,
                    image_bytes=content,
                    image_format=export_format,
                    source_prompt=None,
                    model_name=None,
                    is_transient=True,
                    expires_at=expires_at,
                    check_quota=True,
                )
            elif file_type == "data_table" and export_format in {"xlsx", "csv", "xls"}:
                await save_and_register_spreadsheet(
                    user_id=self._user_id_int,
                    spreadsheet_bytes=content,
                    spreadsheet_format=export_format,
                    original_filename=f"file_{file_id}.{export_format}",
                    source_ref=f"file_artifact:{file_id}",
                    is_transient=True,
                    expires_at=expires_at,
                    check_quota=True,
                )
            else:
                await save_and_register_file_export(
                    user_id=self._user_id_int,
                    file_bytes=content,
                    file_format=export_format,
                    original_filename=f"file_{file_id}.{export_format}",
                    source_ref=f"file_artifact:{file_id}",
                    content_type=content_type or EXPORT_MIME_TYPES.get(export_format),
                    is_transient=True,
                    expires_at=expires_at,
                    check_quota=True,
                )
        except QuotaExceededError as exc:
            raise FileArtifactsError("storage_quota_exceeded", detail=str(exc)) from exc
        except StorageError as exc:
            raise FileArtifactsError("storage_persist_failed", detail=str(exc)) from exc

    async def _write_export_file(self, file_id: int, export_format: str, content: bytes) -> tuple[str, int]:
        filename = f"file_{file_id}_{uuid4().hex}.{export_format}"
        storage_path = self._cdb.resolve_temp_output_storage_path(filename)
        outputs_dir = DatabasePaths.get_user_temp_outputs_dir(self._user_id_int).resolve(strict=False)
        await asyncio.to_thread(outputs_dir.mkdir, parents=True, exist_ok=True)
        file_path = (outputs_dir / storage_path).resolve(strict=False)
        try:
            file_path.relative_to(outputs_dir)
        except ValueError as exc:
            raise FileArtifactsError("storage_persist_failed", detail="invalid_export_storage_path") from exc
        created = False
        try:
            async with aiofiles.open(file_path, "xb") as handle:
                created = True
                await handle.write(content)
        except BaseException:
            if created:
                self._delete_temp_export_file(storage_path)
            raise
        return storage_path, len(content)

    def _delete_temp_export_file(self, storage_path: str) -> None:
        try:
            safe_name = self._cdb.resolve_temp_output_storage_path(storage_path)
            outputs_dir = DatabasePaths.get_user_temp_outputs_dir(self._user_id_int).resolve(strict=False)
            file_path = (outputs_dir / safe_name).resolve(strict=False)
            file_path.relative_to(outputs_dir)
            if file_path.exists():
                file_path.unlink()
        except Exception as exc:
            logger.warning("file_artifacts: failed to delete export file error_type={}", type(exc).__name__)

    @staticmethod
    def _default_title(file_type: str) -> str:
        return f"{file_type}_artifact"

    @staticmethod
    def _build_export_url(file_id: int, export_format: str) -> str:
        return f"/api/v1/files/{file_id}/export?format={export_format}"

    @staticmethod
    def _issue_to_payload(issue: ValidationIssue) -> dict[str, Any]:
        return {
            "code": issue.code,
            "message": issue.message,
            "path": issue.path,
        }

    @staticmethod
    def _log_validation_failure(request_id: str | None, file_type: str, detail: Any) -> None:
        logger.warning(
            "file_artifacts.create validation failed file_type={} detail_type={}",
            file_type,
            type(detail).__name__,
        )

    @staticmethod
    def _log_export_failure(request_id: str | None, file_type: str, export_format: str, detail: Any) -> None:
        logger.warning(
            "file_artifacts.export failed file_type={} format={} detail_type={}",
            file_type,
            export_format,
            type(detail).__name__,
        )

    @staticmethod
    def _emit_metric(
        operation: str,
        status: str,
        *,
        file_type: str | None = None,
        export_format: str | None = None,
        reason: str | None = None,
    ) -> None:
        labels = {"operation": operation, "status": status}
        if file_type:
            labels["file_type"] = file_type
        if export_format:
            labels["export_format"] = export_format
        if reason:
            labels["reason"] = reason
        try:
            get_metrics_registry().increment("file_artifacts_operations_total", labels=labels)
        except Exception:
            logger.debug("metrics increment failed for file_artifacts_operations_total")

    def _rollback_artifact(self, file_id: int) -> None:
        try:
            row = self._cdb.get_file_artifact(file_id, include_deleted=True)
        except KeyError:
            return
        if getattr(row, "export_storage_path", None):
            self._delete_temp_export_file(row.export_storage_path)
        try:
            self._cdb.delete_file_artifact(file_id, hard=True)
        except Exception as exc:
            logger.warning("file_artifacts: failed to rollback file artifact error_type={}", type(exc).__name__)

    @staticmethod
    def _validate_export_request(*, adapter: FileAdapter, export_req: FileExportRequest) -> None:
        if export_req.format not in adapter.export_formats:
            raise FileArtifactsValidationError("unsupported_export_format")
        async_mode = export_req.async_mode
        if async_mode not in {"auto", "sync", "async"}:
            raise FileArtifactsValidationError("invalid_async_mode")
        if adapter.file_type == "image":
            if export_req.mode != "inline":
                raise FileArtifactsValidationError("invalid_export_mode")
            if async_mode != "sync":
                raise FileArtifactsValidationError("invalid_async_mode")

    @staticmethod
    def _split_issues(issues: list[ValidationIssue]) -> tuple[list[ValidationIssue], list[ValidationIssue]]:
        errors: list[ValidationIssue] = []
        warnings: list[ValidationIssue] = []
        for issue in issues:
            if getattr(issue, "level", "error") == "warning":
                warnings.append(issue)
            else:
                errors.append(issue)
        return errors, warnings

    @staticmethod
    def _normalize_retention_until(value: datetime | None) -> str | None:
        if value is None:
            return None
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).replace(microsecond=0).isoformat()

    @staticmethod
    def _resolve_export_ttl_seconds(options: FileCreateOptions) -> int:
        """Resolve the requested export TTL while enforcing the server cap."""
        max_ttl = FileArtifactsService._resolve_limit_setting(
            "FILES_EXPORT_TTL_MAX_SECONDS",
            "export_ttl_max_seconds",
            DEFAULT_MAX_EXPORT_TTL_SECONDS,
        )
        raw = options.export_ttl_seconds
        if raw is None:
            return min(DEFAULT_EXPORT_TTL_SECONDS, max_ttl)
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return min(DEFAULT_EXPORT_TTL_SECONDS, max_ttl)
        return min(max(1, value), max_ttl)

    @staticmethod
    def _resolve_limit_setting(env_name: str, config_key: str, default: int) -> int:
        """Read a positive integer limit from environment or file config."""
        raw = os.getenv(env_name)
        if raw is None:
            raw = get_config_value("Files", config_key)
        if raw is None:
            return default
        try:
            value = int(str(raw).strip())
        except (TypeError, ValueError):
            logger.warning("Invalid Files.{} limit; using default {}.", config_key, default)
            return default
        if value <= 0:
            logger.warning("Non-positive Files.{} limit; using default {}.", config_key, default)
            return default
        return value

    @staticmethod
    def _cap_requested_limit(requested: int | None, server_max: int) -> int:
        """Clamp a caller-provided limit to the configured server maximum."""
        if requested is None:
            return server_max
        try:
            value = int(requested)
        except (TypeError, ValueError):
            return server_max
        return min(max(1, value), server_max)

    @staticmethod
    def _resolve_max_bytes(options: FileCreateOptions) -> int:
        """Resolve the byte limit for a create request."""
        server_max = FileArtifactsService._resolve_limit_setting("FILES_MAX_BYTES", "max_bytes", DEFAULT_MAX_BYTES)
        return FileArtifactsService._cap_requested_limit(options.max_bytes, server_max)

    @staticmethod
    def _resolve_max_rows(options: FileCreateOptions) -> int:
        """Resolve the row limit for a create request."""
        server_max = FileArtifactsService._resolve_limit_setting("FILES_MAX_ROWS", "max_rows", DEFAULT_MAX_ROWS)
        return FileArtifactsService._cap_requested_limit(options.max_rows, server_max)

    @staticmethod
    def _resolve_max_cells(options: FileCreateOptions) -> int:
        """Resolve the cell limit for a create request."""
        server_max = FileArtifactsService._resolve_limit_setting("FILES_MAX_CELLS", "max_cells", DEFAULT_MAX_CELLS)
        return FileArtifactsService._cap_requested_limit(options.max_cells, server_max)

    @staticmethod
    def _resolve_inline_max_bytes() -> int:
        raw = os.getenv("FILES_INLINE_MAX_BYTES")
        if raw is None:
            raw = get_config_value("Files", "inline_max_bytes")
        if raw is None:
            return INLINE_MAX_BYTES
        try:
            value = int(str(raw).strip())
        except (TypeError, ValueError):
            return INLINE_MAX_BYTES
        if value <= 0:
            logger.warning(
                "Invalid inline_max_bytes: {}. Using default {} bytes.",
                value,
                INLINE_MAX_BYTES,
            )
            return INLINE_MAX_BYTES
        if value > INLINE_MAX_BYTES_UPPER_BOUND:
            logger.warning(
                "inline_max_bytes capped at {} bytes (configured {}).",
                INLINE_MAX_BYTES_UPPER_BOUND,
                value,
            )
            return INLINE_MAX_BYTES_UPPER_BOUND
        return value

    @staticmethod
    def _resolve_inline_max_bytes_for_file_type(file_type: str) -> int:
        if file_type != "image":
            return FileArtifactsService._resolve_inline_max_bytes()
        raw = get_config_value("Image-Generation", "inline_max_bytes")
        if raw is None:
            return FileArtifactsService._resolve_inline_max_bytes()
        try:
            value = int(str(raw).strip())
        except (TypeError, ValueError):
            return FileArtifactsService._resolve_inline_max_bytes()
        if value <= 0:
            logger.warning(
                "Invalid image inline_max_bytes: {}. Using default {} bytes.",
                value,
                INLINE_MAX_BYTES,
            )
            return FileArtifactsService._resolve_inline_max_bytes()
        if value > INLINE_MAX_BYTES_UPPER_BOUND:
            logger.warning(
                "image inline_max_bytes capped at {} bytes (configured {}).",
                INLINE_MAX_BYTES_UPPER_BOUND,
                value,
            )
            return INLINE_MAX_BYTES_UPPER_BOUND
        return value

    @staticmethod
    def _parse_iso_datetime(value: str | None) -> datetime | None:
        if not value:
            return None
        try:
            dt = datetime.fromisoformat(value)
        except Exception:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt

    def _build_artifact_from_row(self, row, *, export_override: FileExportInfo | None = None) -> FileArtifact:
        structured = json.loads(row.structured_json)
        validation_data = json.loads(row.validation_json)
        validation = FileValidationResult.model_validate(validation_data)
        export = export_override or self._build_export_info_from_row(row)
        retention = None
        if getattr(row, "retention_until", None):
            try:
                retention = datetime.fromisoformat(row.retention_until)
            except Exception:
                retention = None
        file_type = row.file_type
        if file_type in {"csv_table", "json_table"}:
            file_type = "data_table"
        return FileArtifact(
            file_id=row.id,
            file_type=file_type,
            title=row.title,
            structured=structured,
            validation=validation,
            export=export,
            retention_until=retention,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    def _build_export_info_from_row(self, row) -> FileExportInfo:
        status_value = row.export_status or "none"
        if status_value == "ready":
            consumed_at = self._parse_iso_datetime(getattr(row, "export_consumed_at", None))
            if consumed_at is not None:
                return FileExportInfo(status="none")
            expires_at = self._parse_iso_datetime(getattr(row, "export_expires_at", None))
            if expires_at is not None and expires_at <= datetime.now(timezone.utc):
                return FileExportInfo(status="none")
            url = None
            if row.export_format and row.export_storage_path:
                url = self._build_export_url(row.id, row.export_format)
            return FileExportInfo(
                status="ready",
                format=row.export_format,
                url=url,
                content_type=row.export_content_type,
                bytes=row.export_bytes,
                job_id=row.export_job_id,
                expires_at=expires_at,
            )
        if status_value == "pending":
            return FileExportInfo(status="pending", format=row.export_format, job_id=row.export_job_id)
        return FileExportInfo(status="none")

    def _enforce_limits(self, file_type: str, structured: dict[str, Any], options: FileCreateOptions) -> None:
        max_rows = self._resolve_max_rows(options)
        max_cells = self._resolve_max_cells(options)
        rows, cells = self._extract_table_shape(file_type, structured)
        if rows > max_rows:
            raise FileArtifactsValidationError("row_limit_exceeded")
        if cells > max_cells:
            raise FileArtifactsValidationError("cell_limit_exceeded")

    def _should_export_async(
        self,
        file_type: str,
        structured: dict[str, Any],
        options: FileCreateOptions,
        export_format: str,
    ) -> bool:
        hard_rows = self._resolve_max_rows(options)
        hard_cells = self._resolve_max_cells(options)
        max_rows = min(hard_rows, DEFAULT_ASYNC_ROWS)
        max_cells = min(hard_cells, DEFAULT_ASYNC_CELLS)
        rows, cells = self._extract_table_shape(file_type, structured)
        if rows > max_rows or cells > max_cells:
            return True
        estimated = self._estimate_export_size(file_type, structured, export_format)
        if estimated is None:
            return False
        max_bytes = self._resolve_max_bytes(options)
        return estimated > max_bytes

    def _estimate_export_size(
        self,
        _file_type: str,
        structured: dict[str, Any],
        export_format: str,
    ) -> int | None:
        if export_format == "ics":
            return self._estimate_ical_bytes(structured)
        if export_format == "xlsx":
            return self._estimate_xlsx_bytes(structured)
        if export_format in {"csv", "md", "html", "json"}:
            return self._estimate_table_bytes(structured, export_format)
        return None

    def _estimate_table_bytes(self, structured: dict[str, Any], export_format: str) -> int:
        tables = list(self._iter_tables(structured))
        total_bytes = 0
        if export_format == "csv":
            for columns, rows in tables:
                total_bytes += self._estimate_csv_bytes(columns, rows)
            return total_bytes
        if export_format == "md":
            for columns, rows in tables:
                total_bytes += self._estimate_markdown_bytes(columns, rows)
            return total_bytes
        if export_format == "html":
            for columns, rows in tables:
                total_bytes += self._estimate_html_bytes(columns, rows)
            return total_bytes
        if export_format == "json":
            for columns, rows in tables:
                total_bytes += self._estimate_json_bytes(columns, rows)
            return total_bytes
        return total_bytes

    def _estimate_csv_bytes(self, columns: list[Any], rows: list[Any]) -> int:
        total_chars = 0
        quote_escape = 0
        formula_prefix = 0
        cell_count = 0
        rows_all = [columns, *rows]
        for row in rows_all:
            if not isinstance(row, list):
                continue
            for cell in row:
                text = self._stringify_cell(cell)
                total_chars += len(text)
                quote_escape += text.count('"')
                if text.lstrip().startswith(("=", "+", "-", "@")):
                    formula_prefix += 1
                cell_count += 1
        sep_count = 0
        if columns:
            sep_count = (len(rows_all)) * max(len(columns) - 1, 0)
        newline_count = len(rows_all)
        quote_wrap = cell_count * 2
        return total_chars + quote_escape + formula_prefix + sep_count + newline_count + quote_wrap

    def _estimate_markdown_bytes(self, columns: list[Any], rows: list[Any]) -> int:
        total_chars = 0
        escape_extra = 0
        row_overhead = 0
        rows_all = [columns, *rows]
        for row in rows_all:
            if not isinstance(row, list):
                continue
            col_count = len(row)
            if col_count:
                row_overhead += 4 + 3 * (col_count - 1)
            for cell in row:
                text = self._stringify_cell(cell)
                total_chars += len(text)
                escape_extra += text.count("|")
        sep_row_overhead = 3 * len(columns) + 4 + 3 * (len(columns) - 1) if columns else 0
        newline_count = len(rows_all) + (1 if columns else 0)
        return total_chars + escape_extra + row_overhead + sep_row_overhead + newline_count

    def _estimate_html_bytes(self, columns: list[Any], rows: list[Any]) -> int:
        total_chars = 0
        escape_extra = 0
        cell_count = 0
        row_count = 0
        rows_all = [columns, *rows]
        for row in rows_all:
            if not isinstance(row, list):
                continue
            row_count += 1
            for cell in row:
                text = self._stringify_cell(cell)
                total_chars += len(text)
                escape_extra += self._count_html_escape_chars(text)
                cell_count += 1
        cell_wrap = cell_count * len("<td></td>")
        header_wrap = len("<table><thead><tr></tr></thead><tbody></tbody></table>")
        row_wrap = row_count * len("<tr></tr>")
        return total_chars + escape_extra + cell_wrap + row_wrap + header_wrap

    def _estimate_json_bytes(self, columns: list[Any], rows: list[Any]) -> int:
        total = len("[]")
        if not isinstance(columns, list):
            columns = []
        key_lengths = [len(self._stringify_cell(c)) for c in columns]
        for row_idx, row in enumerate(rows):
            if not isinstance(row, list):
                continue
            total += len("{}")
            field_count = min(len(columns), len(row))
            for idx in range(field_count):
                key_len = key_lengths[idx]
                value_text = self._stringify_cell(row[idx])
                total += key_len + 3  # quotes around key + colon
                total += len(value_text) + 2  # quoted value
                total += value_text.count('"') + value_text.count("\\")
            if field_count > 1:
                total += field_count - 1
            if row_idx < len(rows) - 1:
                total += 1
        return total

    def _estimate_xlsx_bytes(self, structured: dict[str, Any]) -> int:
        tables = list(self._iter_tables(structured))
        total_chars = 0
        cell_count = 0
        for columns, rows in tables:
            rows_all = [columns, *rows]
            for row in rows_all:
                if not isinstance(row, list):
                    continue
                for cell in row:
                    text = self._stringify_cell(cell)
                    total_chars += len(text)
                    cell_count += 1
        sheet_count = max(len(tables), 1)
        base_overhead = 2048 + sheet_count * 512
        return base_overhead + (cell_count * 12) + (total_chars * 2)

    def _estimate_ical_bytes(self, structured: dict[str, Any]) -> int:
        calendar = structured.get("calendar") or {}
        prodid = self._stringify_cell(calendar.get("prodid") or "-//tldw//files//EN")
        version = self._stringify_cell(calendar.get("version") or "2.0")
        tz = calendar.get("timezone")
        total = len("BEGIN:VCALENDAR\r\nEND:VCALENDAR\r\n")
        total += len("PRODID:") + len(prodid) + len("\r\n")
        total += len("VERSION:") + len(version) + len("\r\n")
        if tz:
            total += len("X-WR-TIMEZONE:") + len(self._stringify_cell(tz)) + len("\r\n")
        events = calendar.get("events") or []
        for event in events:
            if not isinstance(event, dict):
                continue
            total += len("BEGIN:VEVENT\r\nEND:VEVENT\r\n")
            for key in ("uid", "summary", "start", "end", "description", "location"):
                value = event.get(key)
                if value is None:
                    continue
                label = key.upper() if key not in {"start", "end"} else ("DTSTART" if key == "start" else "DTEND")
                total += len(label) + 1 + len(self._stringify_cell(value)) + len("\r\n")
        return total

    @staticmethod
    def _stringify_cell(value: Any) -> str:
        if value is None:
            return ""
        return str(value)

    @staticmethod
    def _count_html_escape_chars(text: str) -> int:
        extras = {
            "&": 4,   # & -> &amp;
            "<": 3,   # < -> &lt;
            ">": 3,   # > -> &gt;
            "\"": 5,  # " -> &quot;
            "'": 4,   # ' -> &#x27;
        }
        return sum(text.count(ch) * extra for ch, extra in extras.items())

    @staticmethod
    def _iter_tables(structured: dict[str, Any]):
        if "sheets" in structured:
            for sheet in structured.get("sheets") or []:
                yield sheet.get("columns") or [], sheet.get("rows") or []
            return
        yield structured.get("columns") or [], structured.get("rows") or []

    @staticmethod
    def _extract_table_shape(file_type: str, structured: dict[str, Any]) -> tuple[int, int]:
        if "columns" in structured and "rows" in structured:
            rows = structured.get("rows") or []
            columns = structured.get("columns") or []
            return len(rows), len(rows) * len(columns)
        if "sheets" in structured:
            total_rows = 0
            total_cells = 0
            for sheet in structured.get("sheets") or []:
                rows = sheet.get("rows") or []
                cols = sheet.get("columns") or []
                total_rows += len(rows)
                total_cells += len(rows) * len(cols)
            return total_rows, total_cells
        if file_type == "ical":
            events = (structured.get("calendar") or {}).get("events") or []
            return len(events), len(events)
        return 0, 0
