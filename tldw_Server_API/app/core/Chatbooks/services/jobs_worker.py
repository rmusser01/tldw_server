"""
Chatbooks Jobs worker (Phase 2):

- Consumes core Jobs entries for chatbooks export/import.
- Executes chatbook operations via ChatbookService.
- Updates Jobs status via the core JobManager.

Job contract (domain/queue/job_type):
- domain = "chatbooks"
- queue = os.getenv("CHATBOOKS_JOBS_QUEUE", "default")
- job_type = "export" | "import" | "openwebui_attachment_hydration"

Payload fields:
- action: "export" | "import" (legacy; job_type preferred)
- chatbooks_job_id: str (required)
- name, description, author, tags, categories
- selection_mode: "full_account" (export), "all" (import), or "allowlist"
- content_selections: null for all items, or {content_type: [ids]} for allowlist.
  Older import jobs used an unmarked empty object for all manifest items.
- include_media, media_quality, include_embeddings, include_generated_content, format_version
- file_token (preferred) or file_path (legacy), source_format, selected_openwebui_user_id,
  conflict_resolution, prefix_imported, import_media, import_embeddings

Idle resource retention:
  CHATBOOKS_JOBS_MAX_IDLE_SERVICES defaults to 8. Set 0 to close after each job.
  Active attempts have exclusive services and do not count toward this limit.

Usage:
  python -m tldw_Server_API.app.core.Chatbooks.services.jobs_worker
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
from collections import Counter, OrderedDict
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

from anyio import CancelScope
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import resolve_user_id_value
from tldw_Server_API.app.core.Chatbooks.chatbook_models import (
    FULL_ACCOUNT_EXPORT_MODE,
    ConflictResolution,
    ContentType,
    ExportStatus,
    ImportStatus,
    coerce_chatbook_export_version,
    queued_import_content_selections,
)
from tldw_Server_API.app.core.Chatbooks.chatbook_service import (
    ChatbookService,
    record_failed_import_result,
    run_upload_operation,
)
from tldw_Server_API.app.core.Chatbooks.leased_execution import (
    CancelledChatbook,
    LostChatbookLease,
    execute,
    remove_read_archive,
)
from tldw_Server_API.app.core.Chatbooks.openwebui_hydration_jobs import (
    OPENWEBUI_ATTACHMENT_HYDRATION_JOB_TYPE,
)
from tldw_Server_API.app.core.config_sections.jobs import chatbooks_jobs_max_idle_services
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import reset_managed_sqlite_backends
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import owns_chacha_checkouts
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_owner import resolve_worker_owner
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK
from tldw_Server_API.app.core.Jobs.worker_utils import coerce_int as _coerce_int
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker

_CHATBOOKS_DOMAIN = "chatbooks"
_MAX_HYDRATION_JOB_WARNINGS = 100
_POSIX_ABS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:[^\s,;:)\"']+/?)+")
_WINDOWS_ABS_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/](?:[^\s,;:)\"']+[\\/]?)+"
)
_UNC_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])\\\\[^\\/\s,;:)\"']+(?:[\\/][^\s,;:)\"']+)+"
)

# Ensure worker runs in core backend mode.
if os.getenv("CHATBOOKS_JOBS_BACKEND") not in {"", "core"}:
    logger.warning("CHATBOOKS_JOBS_BACKEND is not core; forcing core backend for chatbooks jobs worker")
    os.environ["CHATBOOKS_JOBS_BACKEND"] = "core"


class ChatbooksJobError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = False, backoff_seconds: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        if backoff_seconds is not None:
            self.backoff_seconds = backoff_seconds


def _jobs_manager() -> JobManager:
    db_url = (os.getenv("JOBS_DB_URL") or "").strip()
    if not db_url:
        return JobManager()
    backend = "postgres" if db_url.startswith("postgres") else None
    return JobManager(backend=backend, db_url=db_url)


def _normalize_user_id(value: Any) -> str:
    # Fail rather than silently substituting user 1. resolve_user_id_value
    # still falls back to the fixed id in single-user mode, where that is
    # correct; in multi-user mode a job with no owner raises instead of
    # opening another account's database.
    return str(resolve_user_id_value(value, allow_none=False))


def _get_db(user_id: str) -> CharactersRAGDB:
    user_id_int: int | None
    try:
        user_id_int = int(user_id)
    except (TypeError, ValueError):
        user_id_int = None
    if user_id_int is None:
        raise ChatbooksJobError("Chatbooks worker requires numeric user_id", retryable=False)
    db_path = DatabasePaths.get_chacha_db_path(user_id_int)
    return CharactersRAGDB(db_path=str(db_path), client_id=str(user_id))


def _get_service(user_id: str) -> ChatbookService:
    """Construct one service and release its database if setup fails."""
    db = _get_db(user_id)
    try:
        return ChatbookService(user_id, db, user_id_int=_coerce_int(user_id, 0) or None)
    except Exception:
        db.close_all_connections()
        raise


def _close_service(service: ChatbookService, *, evict_sqlite_media_backend: bool = False) -> None:
    """Retire initialized handles without opening unused stores or closing shared pools."""
    # EvaluationsDatabase uses per-operation connections. Some facade versions
    # also provide a close method, so honor it when available.
    for name in ("_prompts_db", "_media_db", "_evaluations_db", "_explainer_db", "_chroma_manager", "db"):
        handle = getattr(service, name, None)
        if handle is None:
            continue
        for method in ("close_all_connections", "close_connection", "close"):
            close = getattr(handle, method, None)
            if callable(close):
                try:
                    close()
                except Exception as exc:
                    logger.warning("Chatbook worker could not release {} ({})", name, type(exc).__name__)
                break
    if evict_sqlite_media_backend:
        media_db = getattr(service, "_media_db", None)
        media_backend = getattr(media_db, "backend", None)
        if (
            media_db is not None
            and getattr(media_db, "backend_type", None) == BackendType.SQLITE
            and media_backend is not None
        ):
            try:
                reset_managed_sqlite_backends(mode="hard", backends=[media_backend])
            except Exception as exc:
                logger.warning("Chatbook worker could not evict SQLite media backend ({})", type(exc).__name__)


class _WorkerServices:
    """One event loop's idle services. A borrowed service cannot be evicted."""

    def __init__(self, capacity: int) -> None:
        self._capacity = max(0, capacity)
        self._idle: OrderedDict[str, ChatbookService] = OrderedDict()
        self._active: Counter[str] = Counter()

    @contextlib.asynccontextmanager
    async def borrow(self, owner: str) -> AsyncIterator[ChatbookService]:
        """Concurrent attempts, even for the same owner, never share mutable handles."""
        service = self._idle.pop(owner, None)
        if service is None:
            service = await asyncio.to_thread(_get_service, owner)
        self._active[owner] += 1
        try:
            yield service
        finally:
            self._active[owner] -= 1
            if self._active[owner] <= 0:
                self._active.pop(owner, None)
            to_close: list[tuple[str, ChatbookService]] = []
            if not self._capacity or owner in self._idle:
                to_close.append((owner, service))
            else:
                self._idle[owner] = service
                while len(self._idle) > self._capacity:
                    to_close.append(self._idle.popitem(last=False))
            if to_close:
                with CancelScope(shield=True):
                    for close_owner, close_service in to_close:
                        evict = close_owner not in self._active and close_owner not in self._idle
                        await asyncio.to_thread(
                            _close_service, close_service, evict_sqlite_media_backend=evict
                        )

    def close(self) -> None:
        """Drain idle handles synchronously and retire any outstanding borrowers on return."""
        self._capacity = 0
        while self._idle:
            owner, service = self._idle.popitem()
            _close_service(service, evict_sqlite_media_backend=owner not in self._active)

    async def aclose(self) -> None:
        """Drain idle handles off the event loop and retire any outstanding borrowers on return."""
        self._capacity = 0
        drained: list[tuple[str, ChatbookService]] = []
        while self._idle:
            drained.append(self._idle.popitem())
        for owner, service in drained:
            await asyncio.to_thread(
                _close_service, service, evict_sqlite_media_backend=owner not in self._active
            )


def _map_content_selections(raw: Any) -> dict[ContentType, list]:
    selections: dict[ContentType, list] = {}
    if not isinstance(raw, dict):
        return selections
    for key, value in raw.items():
        try:
            selections[ContentType(key)] = list(value or [])
        except (TypeError, ValueError) as exc:
            logger.debug(f"Ignoring invalid Chatbooks content selection key {key!r}: {exc}")
            continue
    return selections


def _payload_bool_or_default(payload: dict[str, Any], key: str, default: bool) -> bool:
    """Return a boolean payload value while preserving source-aware omitted defaults."""
    if key not in payload or payload.get(key) is None:
        return default
    return bool(payload.get(key))


def _parse_conflict_resolution(raw: Any) -> ConflictResolution:
    if isinstance(raw, ConflictResolution):
        return raw
    try:
        return ConflictResolution(str(raw))
    except Exception:
        return ConflictResolution.SKIP


def _mark_import_job_failed(service: ChatbookService, job_id: str, message: str) -> None:
    """Persist a claimed import job failure before raising a worker error."""
    ij = service._get_import_job(job_id)
    if ij and ij.status != ImportStatus.CANCELLED:
        ij.status = ImportStatus.FAILED
        ij.completed_at = datetime.now(timezone.utc)
        ij.error_message = message
        service._save_import_job(ij)


def _redact_hydration_warning(value: object) -> str:
    """Redact local absolute paths before persisting hydration warnings to Jobs."""
    text = str(value)
    text = _POSIX_ABS_PATH_RE.sub("[redacted-path]", text)
    text = _WINDOWS_ABS_PATH_RE.sub("[redacted-path]", text)
    return _UNC_PATH_RE.sub("[redacted-path]", text)


def _hydration_job_id(job: dict[str, Any]) -> str | None:
    """Return a stable job identifier for hydration metadata."""
    raw_job_id = job.get("uuid") or job.get("id") or job.get("job_id")
    text = str(raw_job_id or "").strip()
    return text or None


def _openwebui_hydration_job_summary(result: Any) -> dict[str, Any]:
    """Normalize a hydration service result into a JSON-safe core Jobs result."""
    payload = result if isinstance(result, dict) else {}
    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    warnings = payload.get("warnings") if isinstance(payload.get("warnings"), list) else []
    return {
        "referenced_files": int(summary.get("referenced_files") or 0),
        "resolved_files": int(summary.get("resolved_files") or 0),
        "hydrated_images": int(summary.get("hydrated_images") or 0),
        "registered_media_files": int(summary.get("registered_media_files") or 0),
        "already_hydrated": int(summary.get("already_hydrated") or 0),
        "missing_files": int(summary.get("missing_files") or 0),
        "unsupported_files": int(summary.get("unsupported_files") or 0),
        "failed_files": int(summary.get("failed_files") or 0),
        "processed_files": int(summary.get("processed_files") or 0),
        "warnings": [
            _redact_hydration_warning(warning)
            for warning in warnings[:_MAX_HYDRATION_JOB_WARNINGS]
        ],
    }


async def _handle_openwebui_attachment_hydration(
    service: ChatbookService,
    payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    """Run one OpenWebUI attachment hydration job."""
    openwebui_data_root = str(payload.get("openwebui_data_root") or "").strip()
    if not openwebui_data_root:
        raise ChatbooksJobError("Missing openwebui_data_root", retryable=False)
    scope = payload.get("scope")
    if scope is None:
        scope = {}
    if not isinstance(scope, dict):
        raise ChatbooksJobError("OpenWebUI hydration scope must be an object", retryable=False)

    try:
        result = await asyncio.to_thread(
            service.run_openwebui_attachment_hydration,
            openwebui_data_root=openwebui_data_root,
            scope=scope,
            process_supported_files=bool(payload.get("process_supported_files", False)),
            job_id=_hydration_job_id(job),
        )
    except ValueError as exc:
        raise ChatbooksJobError(str(exc), retryable=False) from exc

    return _openwebui_hydration_job_summary(result)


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


async def _handle_export(service: ChatbookService, payload: dict[str, Any], job_id: str) -> dict[str, Any]:
    if not service._claim_export_job(job_id):
        existing = service._get_export_job(job_id)
        if existing and existing.status in {ExportStatus.COMPLETED, ExportStatus.FAILED, ExportStatus.CANCELLED}:
            return {"skipped": True, "status": existing.status.value}
        raise ChatbooksJobError("export job already claimed", retryable=True, backoff_seconds=5)

    raw_selections = payload.get("content_selections")
    selection_mode = str(
        payload.get("selection_mode")
        or (FULL_ACCOUNT_EXPORT_MODE if raw_selections is None or raw_selections == {} else "allowlist")
    )
    selections = None if selection_mode == FULL_ACCOUNT_EXPORT_MODE else _map_content_selections(raw_selections or {})
    if selection_mode != FULL_ACCOUNT_EXPORT_MODE and sum(len(ids or []) for ids in selections.values()) == 0:
        message = "Export allowlist contains no exportable items."
        ej = None
        try:
            ej = service._get_export_job(job_id)
        except Exception as lookup_err:
            logger.debug(f"Chatbooks Jobs worker: failed to load export job {job_id}: {lookup_err}")
        if ej:
            ej.status = ExportStatus.FAILED
            ej.completed_at = datetime.now(timezone.utc)
            ej.error_message = message
            service._save_export_job(ej)
        raise ChatbooksJobError(message, retryable=False)
    try:
        format_version = coerce_chatbook_export_version(payload.get("format_version"))
    except ValueError as exc:
        ej = None
        try:
            ej = service._get_export_job(job_id)
        except Exception as lookup_err:
            logger.debug(f"Chatbooks Jobs worker: failed to load export job {job_id}: {lookup_err}")
        if ej:
            ej.status = ExportStatus.FAILED
            ej.completed_at = datetime.now(timezone.utc)
            ej.error_message = str(exc)
            service._save_export_job(ej)
        raise ChatbooksJobError(str(exc), retryable=False) from exc
    ok, msg, file_path = await service._create_chatbook_sync_wrapper(
        name=payload.get("name"),
        description=payload.get("description"),
        content_selections=selections,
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

    if not ok:
        ej = service._get_export_job(job_id)
        if ej:
            ej.status = ExportStatus.FAILED
            ej.completed_at = datetime.now(timezone.utc)
            ej.error_message = msg
            service._save_export_job(ej)
        raise ChatbooksJobError(str(msg), retryable=False)

    ej = service._get_export_job(job_id)
    download_url = None
    if ej and ej.status != ExportStatus.CANCELLED:
        ej.status = ExportStatus.COMPLETED
        ej.completed_at = datetime.now(timezone.utc)
        ej.output_path = file_path
        with contextlib.suppress(Exception):
            ej.file_size_bytes = Path(file_path).stat().st_size if file_path else None
        terminal_metadata = service.build_export_job_metadata(file_path)
        inventory = terminal_metadata.get("account_inventory_summary") or {}
        ej.total_items = _count_result_items(inventory.get("counts"))
        ej.processed_items = ej.total_items
        ej.progress_percentage = 100
        ej.metadata = {**(ej.metadata or {}), **terminal_metadata}
        now_utc = datetime.now(timezone.utc)
        ej.expires_at = service._get_export_expiry(now_utc)
        download_expires_at = service._get_download_expiry(now_utc, ej.expires_at)
        download_url = service._build_download_url(ej.job_id, download_expires_at)
        ej.download_url = download_url
        service._save_export_job(ej)

    return {"path": file_path, "download_url": download_url}


def _record_openwebui_import_result(service: ChatbookService, job_id: str, ok: bool, message: str, result: Any) -> None:
    """Persist chat-unit progress without exposing private source payloads."""
    job = service._get_import_job(job_id)
    if job is None or job.status == ImportStatus.CANCELLED:
        return
    data = result if isinstance(result, dict) else {}
    successful = max(0, _coerce_int(data.get("imported_chats"), 0))
    failed = max(0, _coerce_int(data.get("failed_chats"), 0))
    skipped = max(0, _coerce_int(data.get("skipped_chats"), 0))
    record_failed_import_result(
        job,
        {
            "total_items": successful + failed + skipped,
            "processed_items": successful + failed + skipped,
            "successful_items": successful,
            "failed_items": failed,
            "skipped_items": skipped,
            "warnings": data.get("warnings", []),
            "imported_items": {"conversation": successful},
        },
    )
    job.status = ImportStatus.COMPLETED if ok else ImportStatus.FAILED
    job.completed_at = datetime.now(timezone.utc)
    job.progress_percentage = 100
    job.error_message = None if ok else message
    service._save_import_job(job)


async def _handle_import(service: ChatbookService, payload: dict[str, Any], job_id: str) -> dict[str, Any]:
    """Prepare one import result for publication by the current lease holder."""
    if not service._claim_import_job(job_id):
        existing = service._get_import_job(job_id)
        if existing and existing.status in {ImportStatus.COMPLETED, ImportStatus.FAILED, ImportStatus.CANCELLED}:
            return {"skipped": True, "status": existing.status.value}
        raise ChatbooksJobError("import job already claimed", retryable=True, backoff_seconds=5)

    def report_validation_failure(message: str) -> ChatbooksJobError:
        _mark_import_job_failed(service, job_id, message)
        return ChatbooksJobError(message, retryable=False)

    raw_content_selections = queued_import_content_selections(payload)
    selections = None if raw_content_selections is None else _map_content_selections(raw_content_selections)
    conflict_resolution = _parse_conflict_resolution(payload.get("conflict_resolution", "skip"))
    source_format = str(payload.get("source_format") or "chatbook").strip().lower()
    file_ref = payload.get("file_token") or payload.get("file_path")
    if not file_ref or not str(file_ref).strip():
        raise report_validation_failure("Missing file reference for import job")
    if source_format in {"openwebui_db", "openwebui_json"}:
        is_database = source_format == "openwebui_db"
        selected_user_id = str(payload.get("selected_openwebui_user_id") or "").strip()
        if is_database and not selected_user_id:
            raise report_validation_failure("selected_openwebui_user_id is required for OpenWebUI DB imports")
        try:
            resolved_path = service._resolve_import_upload_path(file_ref)
        except Exception as exc:
            raise report_validation_failure("Invalid or potentially malicious import file") from exc
        resolved_file_path = str(resolved_path or "").strip()
        if not resolved_file_path:
            raise report_validation_failure("Invalid or potentially malicious import file")
        try:
            if is_database:
                ok, msg, result = await run_upload_operation(
                    service.import_openwebui_db,
                    resolved_file_path,
                    selected_user_id=selected_user_id,
                    conflict_resolution=conflict_resolution,
                    prefix_imported=bool(payload.get("prefix_imported", False)),
                )
            else:
                ok, msg, result = await run_upload_operation(
                    service.import_openwebui_json,
                    resolved_file_path,
                    conflict_resolution,
                    bool(payload.get("prefix_imported", False)),
                )
        finally:
            try:
                if resolved_path.is_file():
                    remove_read_archive(service, resolved_path)
            except OSError as cleanup_err:
                logger.debug(
                    "Chatbooks Jobs worker: failed to remove OpenWebUI upload ({})",
                    type(cleanup_err).__name__,
                )

        _record_openwebui_import_result(service, job_id, ok, msg, result)
        if ok:
            key = "openwebui_db_result" if is_database else "openwebui_result"
            return {key: result or {}}
        raise ChatbooksJobError(str(msg), retryable=False)

    if source_format != "chatbook":
        raise report_validation_failure(f"Unsupported import source format: {source_format}")
    if conflict_resolution in {ConflictResolution.OVERWRITE, ConflictResolution.MERGE, ConflictResolution.ASK}:
        raise report_validation_failure(f"Conflict resolution '{conflict_resolution.value}' is not supported yet. Use 'skip' or 'rename'.")
    try:
        resolved_path = service._resolve_import_archive_path(file_ref)
    except Exception as exc:
        raise report_validation_failure("Invalid or potentially malicious archive file") from exc
    resolved_file_path = str(resolved_path or "").strip()
    if not resolved_file_path:
        raise report_validation_failure("Invalid or potentially malicious archive file")
    try:
        ok, msg, result = await run_upload_operation(
            service._import_chatbook_sync,
            resolved_file_path,
            selections,
            conflict_resolution,
            bool(payload.get("prefix_imported", False)),
            _payload_bool_or_default(payload, "import_media", True),
            _payload_bool_or_default(payload, "import_embeddings", True),
        )
        ok, msg, result = await service.finalize_account_restore(ok, msg, result)
    finally:
        try:
            if resolved_path.exists() and resolved_path.is_file():
                remove_read_archive(service, resolved_path)
        except Exception as cleanup_err:
            logger.debug(f"Chatbooks Jobs worker: failed to remove import archive {resolved_path}: {cleanup_err}")

    ij = service._get_import_job(job_id)
    if ok:
        if ij and ij.status != ImportStatus.CANCELLED:
            result_data = result if isinstance(result, dict) else {}
            imported_items = result_data.get("imported_items") if isinstance(result_data, dict) else {}
            imported_items = imported_items if isinstance(imported_items, dict) else {}
            warnings = result_data.get("warnings") if isinstance(result_data, dict) else []
            warnings = warnings if isinstance(warnings, list) else []
            skipped_non_restorable = result_data.get("skipped_non_restorable") if isinstance(result_data, dict) else {}
            skipped_non_restorable = skipped_non_restorable if isinstance(skipped_non_restorable, dict) else {}
            successful_count = sum(
                int(count or 0)
                for count in imported_items.values()
                if isinstance(count, int) or str(count).isdigit()
            )
            skipped_count = sum(
                int(count or 0)
                for count in skipped_non_restorable.values()
                if isinstance(count, int) or str(count).isdigit()
            )
            ij.status = ImportStatus.COMPLETED
            ij.completed_at = datetime.now(timezone.utc)
            ij.progress_percentage = 100
            ij.successful_items = successful_count
            ij.skipped_items = max(int(getattr(ij, "skipped_items", 0) or 0), skipped_count)
            ij.processed_items = max(
                int(getattr(ij, "processed_items", 0) or 0),
                successful_count + skipped_count,
            )
            ij.total_items = max(
                int(getattr(ij, "total_items", 0) or 0),
                successful_count + skipped_count,
            )
            prior_warnings = getattr(ij, "warnings", None) or []
            ij.warnings = prior_warnings + [w for w in warnings if w not in prior_warnings]
            ij.metadata = {
                **(ij.metadata if isinstance(ij.metadata, dict) else {}),
                "imported_items": imported_items,
                "inventory_summary": result_data.get("inventory_summary"),
                "skipped_non_restorable": skipped_non_restorable,
            }
            service._save_import_job(ij)
        if isinstance(result, dict):
            worker_result = {
                "imported_items": result.get("imported_items") or {},
                "warnings": result.get("warnings") or [],
            }
            if result.get("inventory_summary") is not None:
                worker_result["inventory_summary"] = result.get("inventory_summary")
            if result.get("skipped_non_restorable"):
                worker_result["skipped_non_restorable"] = result.get("skipped_non_restorable") or {}
            return worker_result
        return {"imported_items": {}, "warnings": result or []}

    if ij and ij.status != ImportStatus.CANCELLED:
        record_failed_import_result(ij, result)
        ij.status = ImportStatus.FAILED
        ij.completed_at = datetime.now(timezone.utc)
        ij.error_message = msg
        service._save_import_job(ij)
    raise ChatbooksJobError(str(msg), retryable=False)


@owns_chacha_checkouts
async def _handle_job(job: dict[str, Any], *, services: _WorkerServices | None = None) -> dict[str, Any]:
    payload = job.get("payload") or {}
    if not isinstance(payload, dict):
        payload = {}

    try:
        user_id = resolve_worker_owner(job, payload)
    except ValueError as exc:
        raise ChatbooksJobError(str(exc), retryable=False) from exc
    pool = services if services is not None else _WorkerServices(0)
    with scoped_context(user_id=int(user_id), is_admin=False):
        async with pool.borrow(user_id) as service:
            return await _dispatch_job(service, job, payload)


async def _dispatch_job(service: ChatbookService, job: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """Dispatch only while the attempt owns its handles."""
    action = str(payload.get("action") or job.get("job_type") or "").lower()
    if action == OPENWEBUI_ATTACHMENT_HYDRATION_JOB_TYPE:
        # A cancelled to_thread call continues running. Drain it before releasing
        # the attempt, as leased_execution.execute does for imports and exports.
        return await await_owned_worker(_handle_openwebui_attachment_hydration(service, payload, job))

    chatbooks_job_id = str(payload.get("chatbooks_job_id") or "").strip()
    if not chatbooks_job_id:
        raise ChatbooksJobError("Missing chatbooks_job_id", retryable=False)

    if action in {"export", "import"}:
        if not job.get("lease_id") or not job.get("uuid"):
            raise ChatbooksJobError("Chatbooks delivery requires a Jobs lease and UUID")
        manager = _jobs_manager()
        try:
            return await execute(manager, service, job, action, _handle_export if action == "export" else _handle_import)
        except CancelledChatbook as exc:
            manager.finalize_cancelled(int(job["id"]), reason=str(exc), expected_uuid=str(job["uuid"]),
                                       worker_id=job["worker_id"], lease_id=job["lease_id"])
            raise LostChatbookLease("Cancellation already finalized") from exc

    raise ChatbooksJobError(f"Unsupported chatbooks job action: {action}", retryable=False)


async def main() -> None:
    worker_id = (os.getenv("CHATBOOKS_JOBS_WORKER_ID") or f"chatbooks-jobs-{os.getpid()}").strip()
    queue = (os.getenv("CHATBOOKS_JOBS_QUEUE") or "default").strip() or "default"

    cfg = WorkerConfig(
        domain=_CHATBOOKS_DOMAIN,
        queue=queue,
        worker_id=worker_id,
        lease_seconds=_coerce_int(os.getenv("CHATBOOKS_JOBS_LEASE_SECONDS"), 60),
        renew_jitter_seconds=_coerce_int(os.getenv("CHATBOOKS_JOBS_RENEW_JITTER_SECONDS"), 5),
        renew_threshold_seconds=_coerce_int(os.getenv("CHATBOOKS_JOBS_RENEW_THRESHOLD_SECONDS"), 10),
        backoff_base_seconds=_coerce_int(os.getenv("CHATBOOKS_JOBS_BACKOFF_BASE_SECONDS"), 2),
        backoff_max_seconds=_coerce_int(os.getenv("CHATBOOKS_JOBS_BACKOFF_MAX_SECONDS"), 30),
        retry_on_exception=True,
        bind_completion_token=True,
        retry_backoff_seconds=_coerce_int(os.getenv("CHATBOOKS_JOBS_RETRY_BACKOFF_SECONDS"), 10),
    )

    jm = _jobs_manager()
    sdk = WorkerSDK(jm, cfg)
    logger.info(f"Chatbooks Jobs worker starting (queue={queue}, worker_id={worker_id})")
    services = _WorkerServices(chatbooks_jobs_max_idle_services())
    try:
        await sdk.run(handler=partial(_handle_job, services=services))
    finally:
        await services.aclose()


if __name__ == "__main__":
    asyncio.run(main())
