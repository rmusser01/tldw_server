"""
Chatbooks Jobs worker (Phase 2):

- Consumes core Jobs entries for chatbooks export/import.
- Executes chatbook operations via ChatbookService.
- Updates Jobs status via the core JobManager.

Job contract (domain/queue/job_type):
- domain = "chatbooks"
- queue = os.getenv("CHATBOOKS_JOBS_QUEUE", "default")
- job_type = "export" | "import" | "openwebui_attachment_hydration"

Import and hydration deliveries carry an opaque Chatbooks job ID and the
original owner namespace. The accepted operation and input are read from
the owner's configured database.

Export payload fields:
- action: "export" (legacy; job_type preferred)
- chatbooks_job_id: str (required)
- name, description, author, tags, categories
- selection_mode: "full_account" or "allowlist"
- content_selections: null for all items, or {content_type: [ids]} for allowlist.
- include_media, media_quality, include_embeddings, include_generated_content, format_version

Usage:
  python -m tldw_Server_API.app.core.Chatbooks.services.jobs_worker
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import resolve_user_id_value
from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import (
    get_chacha_db_for_owner,
    resolve_chat_copy_authority,
)
from tldw_Server_API.app.core.Chatbooks.chatbook_models import (
    FULL_ACCOUNT_EXPORT_MODE,
    ConflictResolution,
    ContentType,
    ExportStatus,
    ImportJob,
    ImportStatus,
    coerce_chatbook_export_version,
    queued_import_content_selections,
)
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService, record_failed_import_result
from tldw_Server_API.app.core.Chatbooks.exceptions import ChatbookException
from tldw_Server_API.app.core.Chatbooks.import_media_inventory import (
    CHATBOOK_ARCHIVE_MEDIA_INVENTORY_KEY,
    OPENWEBUI_MEDIA_INVENTORY_KEY,
    ImportMediaInventory,
)
from tldw_Server_API.app.core.Chatbooks.managed_import_uploads import (
    MANAGED_IMPORT_PREFIX,
    MANAGED_UPLOAD_KEY,
    ManagedImportUpload,
    read_managed_import,
)
from tldw_Server_API.app.core.Chatbooks.openwebui_hydration_jobs import (
    OPENWEBUI_ATTACHMENT_HYDRATION_JOB_TYPE,
)
from tldw_Server_API.app.core.DB_Management.chacha.chat_copy_authority import ChatCopyAuthority
from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import NativeAdmission
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation, owns_chacha_checkouts
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError, ConflictError
from tldw_Server_API.app.core.DB_Management.chat_assets_jobs_repository import (
    FENCED,
    LEASE_UNAVAILABLE,
    ChatJobsCopyError,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerLeaseLost, WorkerSDK

_CHATBOOKS_DOMAIN = "chatbooks"
_ACCEPTED_JOB_TYPES = ("import", OPENWEBUI_ATTACHMENT_HYDRATION_JOB_TYPE)
_TERMINAL_IMPORT_STATUSES = frozenset({ImportStatus.COMPLETED, ImportStatus.FAILED, ImportStatus.CANCELLED})
_MAX_HYDRATION_JOB_WARNINGS = 100
_POSIX_ABS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:[^\s,;:)\"']+/?)+")
_WINDOWS_ABS_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/](?:[^\s,;:)\"']+[\\/]?)+"
)
_UNC_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])\\\\[^\\/\s,;:)\"']+(?:[\\/][^\s,;:)\"']+)+"
)

class ChatbooksJobError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = False, backoff_seconds: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        if backoff_seconds is not None:
            self.backoff_seconds = backoff_seconds


_SERVICE_CACHE: dict[str, ChatbookService] = {}
_DB_CACHE: dict[str, CharactersRAGDB] = {}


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


def _coerce_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _get_db(user_id: str) -> CharactersRAGDB:
    cached = _DB_CACHE.get(user_id)
    if cached is not None:
        return cached
    user_id_int: int | None
    try:
        user_id_int = int(user_id)
    except (TypeError, ValueError):
        user_id_int = None
    if user_id_int is None:
        raise ChatbooksJobError("Chatbooks worker requires numeric user_id", retryable=False)
    db_path = DatabasePaths.get_chacha_db_path(user_id_int)
    db = CharactersRAGDB(db_path=str(db_path), client_id=str(user_id))
    _DB_CACHE[user_id] = db
    return db


def _get_service(user_id: str) -> ChatbookService:
    cached = _SERVICE_CACHE.get(user_id)
    if cached is not None:
        return cached
    db = _get_db(user_id)
    user_id_int = _coerce_int(user_id, 0) or None
    service = ChatbookService(user_id, db, user_id_int=user_id_int)
    _SERVICE_CACHE[user_id] = service
    return service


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
    parameters: dict[str, Any],
    job: dict[str, Any],
    *,
    admission: NativeAdmission,
    media_inventory: ImportMediaInventory,
) -> dict[str, Any]:
    """Run one OpenWebUI attachment hydration job."""
    openwebui_data_root = str(parameters.get("openwebui_data_root") or "").strip()
    if not openwebui_data_root:
        raise ValueError("Missing openwebui_data_root")
    scope = parameters.get("scope")
    if scope is None:
        scope = {}
    if not isinstance(scope, dict):
        raise ValueError("OpenWebUI hydration scope must be an object")

    result = await asyncio.to_thread(
        chacha_operation(independent=True)(service.run_openwebui_attachment_hydration),
        openwebui_data_root=openwebui_data_root,
        scope=scope,
        process_supported_files=bool(parameters.get("process_supported_files", False)),
        job_id=_hydration_job_id(job),
        admission=admission,
        media_inventory=media_inventory,
    )
    return _openwebui_hydration_job_summary(result)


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
        ej.metadata = service.build_export_job_metadata(file_path)
        now_utc = datetime.now(timezone.utc)
        ej.expires_at = service._get_export_expiry(now_utc)
        download_expires_at = service._get_download_expiry(now_utc, ej.expires_at)
        download_url = service._build_download_url(ej.job_id, download_expires_at)
        ej.download_url = download_url
        service._save_export_job(ej)

    return {"path": file_path, "download_url": download_url}


@chacha_operation(independent=True)
def _set_import_status(
    service: ChatbookService,
    accepted: ImportJob,
    status: ImportStatus,
    *,
    error: str | None = None,
) -> bool:
    """Settle the same acceptance that authorized the leased work."""
    accepted.status = status
    accepted.completed_at = datetime.now(timezone.utc)
    accepted.error_message = error
    return service._save_import_job(accepted)


def _terminal_import_result(accepted: ImportJob) -> dict[str, Any]:
    """Report the original carrier's settled outcome without reopening its work."""
    if accepted.status is ImportStatus.FAILED:
        raise ChatbooksJobError(accepted.error_message or "native_import_failed")
    if accepted.status in _TERMINAL_IMPORT_STATUSES:
        return {"skipped": True, "status": accepted.status.value}
    raise WorkerLeaseLost("The original import acceptance is unsettled")


@chacha_operation(independent=True)
def _settled_import_result(
    service: ChatbookService, accepted: ImportJob, kind: str,
) -> dict[str, Any]:
    """Read a racing terminal outcome without taking a replacement acceptance."""
    current = service._get_import_job(accepted.job_id)
    if current is None:
        raise WorkerLeaseLost("The original import acceptance is unavailable")
    service._require_same_import_acceptance(current, accepted)
    service.restore_import_admission(current, owner_user_id=service.user_id, kind=kind)
    return _terminal_import_result(current)


def _record_openwebui_import_result(accepted: ImportJob, result: Any) -> None:
    """Record chat-unit progress without persisting source payloads."""
    data = result if isinstance(result, dict) else {}
    successful = max(0, _coerce_int(data.get("imported_chats"), 0))
    failed = max(0, _coerce_int(data.get("failed_chats"), 0))
    skipped = max(0, _coerce_int(data.get("skipped_chats"), 0))
    record_failed_import_result(
        accepted,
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
    accepted.progress_percentage = 100


def _count_items(counts: dict[str, Any]) -> int:
    """Count non-negative item totals from the redacted archive result."""
    return sum(
        max(0, _coerce_int(value, 0))
        for value in counts.values()
        if not isinstance(value, bool)
    )


def _record_archive_import_result(accepted: ImportJob, result: Any) -> dict[str, Any]:
    """Record completion counts and preserve warnings already on the acceptance."""
    data = result if isinstance(result, dict) else {}
    imported = data.get("imported_items")
    imported = imported if isinstance(imported, dict) else {}
    skipped = data.get("skipped_non_restorable")
    skipped = skipped if isinstance(skipped, dict) else {}
    successful_count = _count_items(imported)
    skipped_count = _count_items(skipped)
    total = successful_count + skipped_count
    warnings = data.get("warnings") if isinstance(result, dict) else result
    record_failed_import_result(
        accepted,
        {
            "total_items": max(accepted.total_items, total),
            "processed_items": max(accepted.processed_items, total),
            "successful_items": successful_count,
            "skipped_items": max(accepted.skipped_items, skipped_count),
            "warnings": warnings,
            "imported_items": imported,
            "inventory_summary": data.get("inventory_summary"),
            "skipped_non_restorable": skipped,
        },
    )
    worker_result = {"imported_items": imported, "warnings": warnings or []}
    if data.get("inventory_summary") is not None:
        worker_result["inventory_summary"] = data["inventory_summary"]
    if skipped:
        worker_result["skipped_non_restorable"] = skipped
    return worker_result


async def _handle_import(
    service: ChatbookService,
    parameters: dict[str, Any],
    authority: ChatCopyAuthority,
    *,
    staged_upload: object = None,
    media_inventory: ImportMediaInventory | None = None,
) -> tuple[str, bool, str, Any]:
    """Run the accepted import with its stored options and source."""
    source_format = str(parameters.get("source_format") or "chatbook").strip().lower()
    file_ref = parameters.get("file_token")
    if not isinstance(file_ref, str) or not file_ref.strip():
        raise ValueError("Missing file reference for import job")
    try:
        resolved_path = service._resolve_import_upload_path(file_ref)
    except (ChatbookException, OSError, ValueError) as exc:
        file_kind = "archive" if source_format == "chatbook" else "import"
        raise ValueError(f"Invalid or potentially malicious {file_kind} file") from exc
    if service._build_import_file_token(resolved_path) != file_ref:
        raise ValueError("native_import_source_reference_mismatch")
    upload = None
    if staged_upload is not None or file_ref.startswith(MANAGED_IMPORT_PREFIX):
        upload = ManagedImportUpload.from_metadata(staged_upload, token=file_ref)
        if upload.source_format != source_format:
            raise ValueError("native_import_source_reference_mismatch")

    @chacha_operation(independent=True)
    def read(operation: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        guard = read_managed_import(service.user_id, upload) if upload is not None else contextlib.nullcontext()
        with guard as staged_path:
            return operation(str(staged_path or resolved_path), *args, **kwargs)

    conflict_resolution = _parse_conflict_resolution(parameters.get("conflict_resolution", "skip"))
    prefix_imported = bool(parameters.get("prefix_imported", False))
    admission = authority.admission
    if source_format == "openwebui_db":
        selected_user_id = str(parameters.get("selected_openwebui_user_id") or "").strip()
        if not selected_user_id:
            raise ValueError("selected_openwebui_user_id is required for OpenWebUI DB imports")
        ok, message, result = await asyncio.to_thread(
            read, service.import_openwebui_db,
            selected_user_id=selected_user_id,
            conflict_resolution=conflict_resolution,
            prefix_imported=prefix_imported,
            admission=admission,
            authority=authority,
        )
    elif source_format == "openwebui_json":
        ok, message, result = await asyncio.to_thread(
            read, service.import_openwebui_json,
            conflict_resolution,
            prefix_imported,
            admission=admission,
        )
    elif source_format == "chatbook":
        unsupported_conflicts = {ConflictResolution.OVERWRITE, ConflictResolution.MERGE, ConflictResolution.ASK}
        if conflict_resolution in unsupported_conflicts:
            raise ValueError(
                f"Conflict resolution '{conflict_resolution.value}' is not supported yet. Use 'skip' or 'rename'."
            )
        raw_selections = queued_import_content_selections(parameters)
        selections = None if raw_selections is None else _map_content_selections(raw_selections)
        ok, message, result = await asyncio.to_thread(
            read, service._import_chatbook_sync,
            selections,
            conflict_resolution,
            prefix_imported,
            _payload_bool_or_default(parameters, "import_media", True),
            _payload_bool_or_default(parameters, "import_embeddings", True),
            admission=admission,
            **({"media_inventory": media_inventory} if media_inventory is not None else {}),
        )
        ok, message, result = await service.finalize_account_restore(ok, message, result)
    else:
        raise ValueError(f"Unsupported import source format: {source_format}")
    return source_format, ok, message, result


async def _load_accepted_job(
    job: dict[str, Any], jobs_manager: JobManager,
) -> tuple[ChatbookService, ImportJob, ChatCopyAuthority, dict[str, Any]]:
    """Qualify a leased delivery against the configured owner and durable acceptance."""
    owner = job.get("owner_user_id")
    payload = job.get("payload")
    kind = job.get("job_type")
    if (
        job.get("domain") != _CHATBOOKS_DOMAIN
        or not isinstance(kind, str)
        or kind not in _ACCEPTED_JOB_TYPES
        or not isinstance(payload, dict)
        or payload.get("action", kind) != kind
    ):
        raise ChatbooksJobError("native_import_delivery_kind_mismatch")
    accepted_id = payload.get("chatbooks_job_id")
    if not isinstance(accepted_id, str) or not accepted_id.strip():
        raise ChatbooksJobError("native_import_acceptance_reference_required")
    reference = payload.get("owner_namespace_ref")
    if not isinstance(reference, str) or not reference:
        raise ChatbooksJobError("native_import_namespace_reference_required")
    owner_text = str(owner) if type(owner) in {str, int} else ""
    if not owner_text.isascii() or not owner_text.isdecimal():
        raise ChatbooksJobError("native_import_owner_mismatch")
    try:
        owner_id = int(owner_text)
        if owner_id <= 0:
            raise ValueError("native_import_owner_mismatch")
        db = await get_chacha_db_for_owner(owner_id, expected_owner_namespace_id=reference)
        with chacha_operation(independent=True):
            service = ChatbookService(str(owner_id), db, user_id_int=owner_id)
            accepted = service._get_import_job(accepted_id)
            admission = service.restore_import_admission(
                accepted, owner_user_id=service.user_id, kind=kind, require_current=False,
            )
        if payload != service._import_delivery_payload(accepted.job_id, kind, admission):
            raise ValueError("native_import_delivery_mismatch")
        parameters_key = "import_parameters" if kind == "import" else "hydration_parameters"
        parameters = accepted.metadata.get(parameters_key)
        if not isinstance(parameters, dict):
            raise ValueError(f"native_{parameters_key}_required")
        authority = await resolve_chat_copy_authority(admission)
    except (ValueError, CharactersRAGDBError) as exc:
        raise ChatbooksJobError(str(exc)) from exc

    try:
        await asyncio.to_thread(jobs_manager.verify_chat_copy_delivery, job, authority, require_live_lease=True)
    except ChatJobsCopyError as exc:
        if str(exc) == LEASE_UNAVAILABLE:
            raise WorkerLeaseLost(str(exc)) from exc
        if str(exc) == FENCED and kind == "import" and accepted.status is not ImportStatus.IN_PROGRESS:
            service.cleanup_accepted_import_upload(accepted, owner_user_id=service.user_id)
        raise ChatbooksJobError(str(exc)) from exc
    return service, accepted, authority, parameters


async def _handle_accepted_job(
    job: dict[str, Any],
    jobs_manager: JobManager,
    *,
    cancel_requested: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Claim and execute one original import or hydration delivery."""
    service, accepted, authority, parameters = await _load_accepted_job(job, jobs_manager)
    kind = job["job_type"]
    lease_id = job["lease_id"]
    already_claimed = accepted.status is ImportStatus.IN_PROGRESS

    cleanup = False
    try:
        if accepted.status in _TERMINAL_IMPORT_STATUSES:
            with chacha_operation(independent=True):
                service.restore_import_admission(accepted, owner_user_id=service.user_id, kind=kind)
            return _terminal_import_result(accepted)

        if already_claimed:
            previous_lease = accepted.metadata.get("claim_lease_id")
            if previous_lease == lease_id:
                raise WorkerLeaseLost("The active lease already claimed this import")
            if not isinstance(previous_lease, str) or not previous_lease:
                raise ChatbooksJobError("native_import_claim_unqualified")

        if cancel_requested is not None and cancel_requested():
            cleanup = not already_claimed
            if not _set_import_status(service, accepted, ImportStatus.CANCELLED):
                return _settled_import_result(service, accepted, kind)
            return _terminal_import_result(accepted)

        if already_claimed:
            # The previous lease may have published some of the accepted work.
            message = "native_import_interrupted"
            if not _set_import_status(service, accepted, ImportStatus.FAILED, error=message):
                return _settled_import_result(service, accepted, kind)
            raise ChatbooksJobError(message)

        with chacha_operation(independent=True):
            claimed = service._claim_import_job(
                accepted.job_id, admission=authority.admission, accepted=accepted, lease_id=lease_id,
                verify_lease=partial(
                    jobs_manager.verify_chat_copy_delivery, job, authority, require_live_lease=True,
                ),
            )
        if not claimed:
            raise WorkerLeaseLost("Another worker or cancellation settled this import claim")

        media_inventory = ImportMediaInventory()
        if kind == OPENWEBUI_ATTACHMENT_HYDRATION_JOB_TYPE:
            inventory_key = OPENWEBUI_MEDIA_INVENTORY_KEY
            result = await _handle_openwebui_attachment_hydration(
                service, parameters, job, admission=authority.admission,
                media_inventory=media_inventory,
            )
            ok, message = True, None
        else:
            inventory_key = CHATBOOK_ARCHIVE_MEDIA_INVENTORY_KEY
            source_format, ok, message, result = await _handle_import(
                service, parameters, authority, staged_upload=accepted.metadata.get(MANAGED_UPLOAD_KEY),
                media_inventory=media_inventory,
            )
        if media_inventory.finished:
            accepted.metadata[inventory_key] = media_inventory.to_metadata(
                job_id=accepted.job_id, admission=authority.admission, lease_id=lease_id,
            )
            if kind == OPENWEBUI_ATTACHMENT_HYDRATION_JOB_TYPE:
                media_inventory.confirm_hydration_cleanup(accepted.metadata, result["registered_media_files"])

        cleanup = True
        if cancel_requested is not None and cancel_requested():
            if not _set_import_status(service, accepted, ImportStatus.CANCELLED):
                return _settled_import_result(service, accepted, kind)
            return _terminal_import_result(accepted)

        if kind != OPENWEBUI_ATTACHMENT_HYDRATION_JOB_TYPE:
            if source_format == "chatbook":
                if ok:
                    result = _record_archive_import_result(accepted, result)
                    media_inventory.confirm_archive_library_retention(accepted.metadata)
                else:
                    record_failed_import_result(accepted, result)
            else:
                _record_openwebui_import_result(accepted, result)
                key = "openwebui_db_result" if source_format == "openwebui_db" else "openwebui_result"
                result = {key: result or {}}
        saved = _set_import_status(
            service, accepted, ImportStatus.COMPLETED if ok else ImportStatus.FAILED, error=None if ok else message,
        )
        if not saved:
            return _settled_import_result(service, accepted, kind)
        if not ok:
            raise ChatbooksJobError(str(message))
        return result
    except ConflictError as exc:
        cleanup = not already_claimed
        raise ChatbooksJobError(str(exc)) from exc
    except ChatJobsCopyError as exc:
        cleanup = str(exc) == FENCED and not already_claimed
        if str(exc) == LEASE_UNAVAILABLE:
            raise WorkerLeaseLost(str(exc)) from exc
        raise ChatbooksJobError(str(exc)) from exc
    except (ChatbookException, ValueError) as exc:
        cleanup = True
        message = _redact_hydration_warning(exc) if kind == OPENWEBUI_ATTACHMENT_HYDRATION_JOB_TYPE else str(exc)
        try:
            saved = _set_import_status(service, accepted, ImportStatus.FAILED, error=message)
        except ConflictError as refusal:
            raise ChatbooksJobError(str(refusal)) from refusal
        if not saved:
            return _settled_import_result(service, accepted, kind)
        raise ChatbooksJobError(message) from exc
    finally:
        if cleanup and kind == "import":
            service.cleanup_accepted_import_upload(accepted, owner_user_id=service.user_id)


@owns_chacha_checkouts
async def _handle_job(job: dict[str, Any], *, jobs_manager: JobManager) -> dict[str, Any]:
    payload = job.get("payload") or {}
    if not isinstance(payload, dict):
        payload = {}

    action = str(payload.get("action") or job.get("job_type") or "").lower()
    if action in _ACCEPTED_JOB_TYPES or job.get("job_type") in _ACCEPTED_JOB_TYPES:
        result = await _handle_accepted_job(job, jobs_manager)
        if result.get("status") == ImportStatus.CANCELLED.value:
            await asyncio.to_thread(
                jobs_manager.finalize_cancelled,
                int(job["id"]),
                reason="Chatbook acceptance cancelled",
                expected_uuid=str(job["uuid"]),
                worker_id=job["worker_id"],
                lease_id=job["lease_id"],
            )
            raise WorkerLeaseLost("The Chatbook acceptance was cancelled")
        return result

    user_id = _normalize_user_id(job.get("owner_user_id") or payload.get("user_id"))
    service = _get_service(user_id)
    chatbooks_job_id = str(payload.get("chatbooks_job_id") or "").strip()
    if not chatbooks_job_id:
        raise ChatbooksJobError("Missing chatbooks_job_id", retryable=False)

    if action == "export":
        return await _handle_export(service, payload, chatbooks_job_id)

    raise ChatbooksJobError(f"Unsupported chatbooks job action: {action}", retryable=False)


async def main() -> None:
    if os.getenv("CHATBOOKS_JOBS_BACKEND") not in {None, "", "core"}:
        logger.warning("CHATBOOKS_JOBS_BACKEND is not core; forcing core backend for chatbooks jobs worker")
        os.environ["CHATBOOKS_JOBS_BACKEND"] = "core"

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
        retry_backoff_seconds=_coerce_int(os.getenv("CHATBOOKS_JOBS_RETRY_BACKOFF_SECONDS"), 10),
    )

    jm = _jobs_manager()
    sdk = WorkerSDK(jm, cfg)
    logger.info(f"Chatbooks Jobs worker starting (queue={queue}, worker_id={worker_id})")
    await sdk.run(handler=partial(_handle_job, jobs_manager=jm))


if __name__ == "__main__":
    asyncio.run(main())
