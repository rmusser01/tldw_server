# chatbooks.py
# Description: API endpoints for chatbook import/export operations
#
"""
Chatbook API Endpoints
----------------------

Provides REST API endpoints for creating, importing, and managing chatbooks.
"""

import asyncio
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Optional
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from loguru import logger

import tldw_Server_API.app.core.Metrics.metrics_manager as _metrics_manager

# Unified audit service
from tldw_Server_API.app.api.v1.API_Deps.Audit_DB_Deps import get_audit_service_for_user
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_auth_principal, get_request_user, rbac_rate_limit
from tldw_Server_API.app.api.v1.API_Deps.jobs_deps import get_job_manager
from tldw_Server_API.app.api.v1.utils.download_headers import content_disposition
from tldw_Server_API.app.api.v1.utils.http_errors import map_db_error_to_http
from tldw_Server_API.app.api.v1.utils.pagination import build_offset_pagination_meta
from tldw_Server_API.app.core.Audit.unified_audit_service import AuditContext, AuditEventType
from tldw_Server_API.app.core.AuthNZ.platform_admin import PLATFORM_ADMIN_PERMISSIONS
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal, is_single_user_principal
from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import (
    capture_owner_chat_write_admission,
    resolve_chat_copy_authority,
)
from tldw_Server_API.app.core.Chatbooks.import_media_inventory import (
    CHATBOOK_ARCHIVE_MEDIA_INVENTORY_KEY,
    HYDRATION_MEDIA_METADATA_KEY,
    HYDRATION_MEDIA_RETIREMENT_KEY,
    OPENWEBUI_MEDIA_COUNT_KEY,
    OPENWEBUI_MEDIA_INVENTORY_KEY,
)
from tldw_Server_API.app.core.Chatbooks.managed_import_uploads import (
    MANAGED_UPLOAD_KEY,
    RETIRED_UPLOAD_ROOT_KEY,
    managed_import_supported,
    read_managed_import,
    stage_managed_import,
)
from tldw_Server_API.app.core.Chatbooks.openwebui_hydration_jobs import (
    OPENWEBUI_ATTACHMENT_HYDRATION_JOB_TYPE,
    get_openwebui_hydration_job,
)
from tldw_Server_API.app.core.DB_Management.chacha.native_import_residuals import discard_unaccepted_import_upload
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Logging.log_context import ensure_request_id, ensure_traceparent, get_ps_logger

from ....core.Chatbooks.chatbook_models import ContentType, ExportJob, ExportStatus, ImportJob
from ....core.Chatbooks.chatbook_service import ChatbookService
from ....core.Chatbooks.chatbook_validators import ChatbookValidator
from ....core.Chatbooks.exceptions import ExportError, JobError, QuotaExceededError
from ....core.Chatbooks.quota_manager import QuotaManager
from ....core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError, ConflictError
from ....core.DB_Management.db_path_utils import DatabasePaths
from ....core.Utils.path_utils import safe_join
from ..API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user as get_chacha_db
from ..schemas.chatbook_schemas import (
    CancelJobResponse,
    ChatbookAccountScopeResponse,
    ChatbookImportSourceFormat,
    ChatbookManifestResponse,
    CleanupExpiredExportsResponse,
    ContinueExportRequest,
    CreateChatbookRequest,
    CreateChatbookResponse,
    ExportJobResponse,
    ImportChatbookRequest,
    ImportChatbookResponse,
    ImportJobResponse,
    ListExportJobsResponse,
    ListImportJobsResponse,
    OpenWebUIHydrationJobRequest,
    OpenWebUIHydrationJobResponse,
    OpenWebUIHydrationPreviewRequest,
    OpenWebUIHydrationPreviewResponse,
    OpenWebUIImportScopesResponse,
    PreviewChatbookResponse,
    RemoveFinishedJobsResponse,
    RemoveJobResponse,
)
from ..schemas.chatbook_schemas import (
    ChatbookVersion as SchemaChatbookVersion,
)
from ..schemas.chatbook_schemas import (
    ConflictResolution as APIConflictResolution,
)

_CHATBOOKS_NONCRITICAL_EXCEPTIONS = (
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
    ValueError,
    UnicodeDecodeError,
    HTTPException,
)

router = APIRouter(prefix="/chatbooks", tags=["chatbooks"])

# Use central limiter instance

_ADMIN_CLAIM_PERMISSIONS = PLATFORM_ADMIN_PERMISSIONS  # see core/AuthNZ/platform_admin.py
_IMPORT_UPLOAD_PREFIX_RE = re.compile(r"^import_[0-9a-fA-F]{32}_(.+)$")
_QUOTED_ABSOLUTE_PATH_RE = re.compile(
    r"([\"'])((?:[A-Za-z]:\\|\\\\|/)[^\"'\r\n]+)\1"
)
_CONTEXTUAL_ABSOLUTE_PATH_RE = re.compile(
    r"(?P<prefix>\b(?:at|from|path|file)\s+)"
    r"(?P<path>(?:[A-Za-z]:\\|\\\\|/).+?)"
    r"(?=\s+(?:and|because|but|failed|was|is|for|with|from)\b|[,;:)\"']|$)",
    re.IGNORECASE,
)
_UNC_ABSOLUTE_PATH_RE = re.compile(r"\\\\[^\r\n,;:)\"']+")
_WINDOWS_ABSOLUTE_PATH_RE = re.compile(r"\b[A-Za-z]:\\[^\r\n,;:)\"']+")
_ABSOLUTE_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])/[^\r\n,;:)\"']+")


def _redact_server_paths(value: object) -> str:
    """Replace absolute server paths before returning text to API clients."""
    text = str(value)
    if Path(text).is_absolute() or PureWindowsPath(text).is_absolute():
        return "[redacted-path]"
    redacted = _QUOTED_ABSOLUTE_PATH_RE.sub("[redacted-path]", text)
    redacted = _CONTEXTUAL_ABSOLUTE_PATH_RE.sub(
        lambda match: f"{match.group('prefix')}[redacted-path]",
        redacted,
    )
    redacted = _UNC_ABSOLUTE_PATH_RE.sub("[redacted-path]", redacted)
    redacted = _ABSOLUTE_PATH_RE.sub("[redacted-path]", redacted)
    return _WINDOWS_ABSOLUTE_PATH_RE.sub("[redacted-path]", redacted)


def _redact_server_path_values(value: object) -> object:
    """Recursively redact absolute paths from an API response value."""
    if isinstance(value, str):
        return _redact_server_paths(value)
    if isinstance(value, list):
        return [_redact_server_path_values(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_server_path_values(item) for item in value]
    if isinstance(value, dict):
        return {
            (
                _redact_server_paths(key)
                if isinstance(key, str)
                else str(key)
            ): _redact_server_path_values(item)
            for key, item in value.items()
        }
    return value


def _safe_import_source_filename(job: ImportJob, metadata: dict) -> str | None:
    """Return a display-safe archive filename without exposing server paths."""
    raw_value = metadata.get("source_filename") or getattr(job, "chatbook_path", "")
    filename = Path(str(raw_value).replace("\\", "/")).name
    prefix_match = _IMPORT_UPLOAD_PREFIX_RE.match(filename)
    if prefix_match:
        filename = prefix_match.group(1)
    filename = re.sub(r"[\x00-\x1f\x7f]", "", filename).strip()
    return filename if filename and filename not in {".", ".."} else None


def _safe_import_chatbook_name(metadata: dict) -> str | None:
    """Return a bounded, control-character-free manifest name for display."""
    value = metadata.get("chatbook_name")
    if not isinstance(value, str):
        return None
    value = re.sub(r"[\x00-\x1f\x7f]", "", value).strip()
    value = _redact_server_paths(value)
    return value[:200] or None


def _safe_increment_metric(metric_name: str, labels: dict, error_context: str = "") -> None:
    """Safely increment a metric, logging failures without raising."""
    try:
        _metrics_manager.increment_counter(metric_name, labels=labels)
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        logger.debug("metrics increment failed")


def _import_job_response(job: ImportJob) -> ImportJobResponse:
    """Build an API import job response including structured async result metadata."""
    metadata = job.metadata if isinstance(getattr(job, "metadata", None), dict) else {}
    source_filename = _safe_import_source_filename(job, metadata)
    chatbook_name = _safe_import_chatbook_name(metadata)
    safe_metadata = _redact_server_path_values({
        key: value for key, value in metadata.items()
        if key not in {
            "acceptance_kind",
            "chat_erasure_terminal",
            "chat_write_admission",
            "claim_lease_id",
            "hydration_parameters",
            "import_parameters",
            CHATBOOK_ARCHIVE_MEDIA_INVENTORY_KEY,
            HYDRATION_MEDIA_METADATA_KEY,
            HYDRATION_MEDIA_RETIREMENT_KEY,
            MANAGED_UPLOAD_KEY,
            OPENWEBUI_MEDIA_INVENTORY_KEY,
            OPENWEBUI_MEDIA_COUNT_KEY,
            RETIRED_UPLOAD_ROOT_KEY,
        }
    })
    if not isinstance(safe_metadata, dict):
        safe_metadata = {}
    if source_filename:
        safe_metadata["source_filename"] = source_filename
    if chatbook_name:
        safe_metadata["chatbook_name"] = chatbook_name
    return ImportJobResponse(
        job_id=job.job_id,
        status=job.status,
        chatbook_path=source_filename or "",
        source_filename=source_filename,
        chatbook_name=chatbook_name,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
        error_message=(
            _redact_server_paths(job.error_message)
            if job.error_message is not None
            else None
        ),
        progress_percentage=job.progress_percentage,
        total_items=job.total_items,
        processed_items=job.processed_items,
        successful_items=job.successful_items,
        failed_items=job.failed_items,
        skipped_items=job.skipped_items,
        conflicts=_redact_server_path_values(job.conflicts),
        warnings=_redact_server_path_values(job.warnings),
        imported_items=safe_metadata.get("imported_items"),
        inventory_summary=safe_metadata.get("inventory_summary"),
        skipped_non_restorable=safe_metadata.get("skipped_non_restorable"),
        metadata=safe_metadata,
    )


def _principal_has_admin_claims(principal: AuthPrincipal | None) -> bool:
    """Return whether the principal carries explicit admin-style claims."""
    if principal is None:
        return False
    if bool(getattr(principal, "is_admin", False)):
        return True
    roles = {
        str(role).strip().lower()
        for role in (principal.roles or [])
        if str(role).strip()
    }
    if "admin" in roles:
        return True
    permissions = {
        str(permission).strip().lower()
        for permission in (principal.permissions or [])
        if str(permission).strip()
    }
    return bool(permissions & _ADMIN_CLAIM_PERMISSIONS)


def _require_openwebui_hydration_access(principal: AuthPrincipal) -> None:
    """Allow local single-user access and explicit admin claims for server-local hydration."""
    if is_single_user_principal(principal) or _principal_has_admin_claims(principal):
        return
    raise HTTPException(status_code=403, detail="OpenWebUI attachment hydration requires admin access")


def _redact_hydration_warning(value: object) -> str:
    """Redact absolute filesystem paths from hydration warning strings."""
    return _redact_server_paths(value)


def _redact_hydration_value(value: object) -> object:
    """Redact absolute filesystem paths in nested hydration response values."""
    return _redact_server_path_values(value)


def _hydration_preview_response(
    request_model: OpenWebUIHydrationPreviewRequest,
    payload: dict,
) -> OpenWebUIHydrationPreviewResponse:
    """Normalize a service preview payload into the public response model."""
    scope = payload.get("scope") if isinstance(payload.get("scope"), dict) else request_model.scope.model_dump()
    return OpenWebUIHydrationPreviewResponse(
        scope=scope,
        process_supported_files=bool(payload.get("process_supported_files", request_model.process_supported_files)),
        summary=payload.get("summary") or {},
        items=list(payload.get("items") or []),
        warnings=[_redact_hydration_warning(warning) for warning in (payload.get("warnings") or [])],
    )


def _job_to_openwebui_hydration_response(job: dict) -> OpenWebUIHydrationJobResponse:
    """Convert a core Jobs row to the public OpenWebUI hydration job response."""
    job_id = str(job.get("id") or job.get("job_id") or "")
    result = _redact_hydration_value(job.get("result")) if isinstance(job.get("result"), dict) else None
    status = str(job.get("status") or "unknown")
    error = job.get("error")
    if error is None and status in {"failed", "quarantined"}:
        error = job.get("error_message") or job.get("last_error")
    return OpenWebUIHydrationJobResponse(
        job_id=job_id,
        job_uuid=str(job.get("uuid")) if job.get("uuid") is not None else None,
        status=status,
        domain=str(job.get("domain") or "chatbooks"),
        queue=str(job.get("queue") or "default"),
        job_type=str(job.get("job_type") or OPENWEBUI_ATTACHMENT_HYDRATION_JOB_TYPE),
        owner_user_id=str(job.get("owner_user_id")) if job.get("owner_user_id") is not None else None,
        created_at=job.get("created_at"),
        updated_at=job.get("updated_at"),
        result=result if isinstance(result, dict) else None,
        error=_redact_hydration_warning(error) if error is not None else None,
    )


def _setup_secure_temp_directory(user_id: str) -> Path:
    """
    Set up a secure temporary directory for file uploads.

    This function creates a per-user temporary directory with proper security
    checks to prevent path traversal and symlink attacks.

    Args:
        user_id: The user identifier (will be hashed for directory name)

    Returns:
        Path to the secure user-specific temporary directory

    Raises:
        HTTPException: If directory setup fails or security checks fail
    """
    temp_dir = DatabasePaths.get_user_chatbooks_temp_dir(user_id)
    if temp_dir.is_symlink():
        raise HTTPException(status_code=400, detail="Insecure chatbooks temp directory")
    temp_dir = temp_dir.resolve(strict=True)
    base_dir = DatabasePaths.get_user_chatbooks_dir(user_id).resolve(strict=True)
    try:
        temp_dir.relative_to(base_dir)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid chatbooks temp directory path") from None

    return temp_dir


def _resolve_chatbook_temp_file(temp_dir: Path, safe_filename: str, *, prefix: str) -> Path:
    """Resolve a sanitized upload filename under the checked chatbooks temp directory."""
    # lgtm[py/path-injection]: temp_dir is normalized by _setup_secure_temp_directory.
    temp_dir_resolved = temp_dir.resolve(strict=True)
    joined = safe_join(
        str(temp_dir_resolved),
        f"{prefix}_{uuid4().hex}_{safe_filename}",
        error_factory=lambda _exc: HTTPException(status_code=400, detail="Invalid file path"),
    )
    return Path(joined)


def _coerce_content_type_key(value: object) -> ContentType:
    """Convert a raw API content type key into the core enum."""
    raw_value = value.value if hasattr(value, "value") else value
    if not isinstance(raw_value, str):
        raise HTTPException(status_code=400, detail="content_selections keys must be content type strings")
    try:
        return ContentType(raw_value)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Unsupported content type in content_selections: {raw_value}") from None


def _coerce_import_content_selections(value: object | None) -> dict[ContentType, list[str]] | None:
    """Validate content selections before passing them to import code."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise HTTPException(status_code=400, detail="content_selections must be a JSON object")

    coerced: dict[ContentType, list[str]] = {}
    for raw_key, raw_ids in value.items():
        content_type = _coerce_content_type_key(raw_key)
        if not isinstance(raw_ids, list) or not all(isinstance(item, str) for item in raw_ids):
            raise HTTPException(status_code=400, detail="content_selections values must be lists of strings")
        coerced[content_type] = list(raw_ids)
    return coerced


def _parse_import_content_selections_field(value: str | None) -> dict[ContentType, list[str]] | None:
    """Parse multipart content_selections JSON, preserving omitted fields as None."""
    if value is None or value == "":
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="content_selections must be valid JSON") from None
    if parsed is None:
        return None
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=400, detail="content_selections must be a JSON object")
    return _coerce_import_content_selections(parsed)


def _default_import_chatbook_request() -> ImportChatbookRequest:
    """Return default import options; multipart fields are parsed explicitly."""
    return ImportChatbookRequest()


def _persist_completed_sync_export_job(
    service: ChatbookService,
    user_id: str,
    chatbook_name: str,
    output_path: str | Path,
) -> tuple[str, str, Path, int]:
    """Persist a sync export result as a completed job for job-backed downloads."""
    service_user_id = str(getattr(service, "user_id", user_id))
    if service_user_id != str(user_id):
        logger.warning("Rejected sync export job persistence with mismatched user ownership")
        raise HTTPException(status_code=500, detail="Export job ownership validation failed")
    job_id = str(uuid4())
    file_path = Path(output_path).resolve()
    expected_base = Path(service.export_dir).resolve()
    try:
        file_path.relative_to(expected_base)
    except ValueError:
        raise HTTPException(status_code=500, detail="Export path validation failed") from None

    try:
        if not file_path.exists() or not file_path.is_file():
            raise HTTPException(status_code=500, detail="Export archive was not created")
        file_size = file_path.stat().st_size
    except HTTPException:
        raise
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        raise HTTPException(status_code=500, detail="Export archive validation failed") from None

    now_utc = datetime.now(timezone.utc)
    expires_at = service._get_export_expiry(now_utc)
    download_expires_at = service._get_download_expiry(now_utc, expires_at)
    download_url = service._build_download_url(job_id, download_expires_at)
    metadata_builder = getattr(service, "build_export_job_metadata", None)
    metadata = metadata_builder(file_path) if callable(metadata_builder) else {}

    job = ExportJob(
        job_id=job_id,
        user_id=service_user_id,
        status=ExportStatus.COMPLETED,
        chatbook_name=chatbook_name,
        output_path=str(file_path),
        created_at=now_utc,
        started_at=now_utc,
        completed_at=now_utc,
        error_message=None,
        progress_percentage=100,
        total_items=0,
        processed_items=0,
        file_size_bytes=file_size,
        download_url=download_url,
        expires_at=expires_at,
        metadata=metadata,
    )
    try:
        service._save_export_job(job)  # noqa: SLF001 (internal helper is appropriate here)
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        logger.warning("Failed to persist completed export job for sync path")
        try:
            if file_path.exists():
                file_path.unlink()
        except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
            logger.warning("Failed to remove export archive after job persistence failure")
        raise HTTPException(
            status_code=500,
            detail="Export completed but failed to persist job metadata",
        ) from None

    return job_id, download_url, file_path, file_size


def get_chatbook_service(
    user: User = Depends(get_request_user), db: CharactersRAGDB = Depends(get_chacha_db)
) -> ChatbookService:
    """Get chatbook service for the current user."""
    user_int = user.id_int if hasattr(user, "id_int") else None
    return ChatbookService(user.id, db, user_id_int=user_int, user_tier=getattr(user, "tier", "free"))


@router.get("/health", summary="Chatbooks service health")
async def chatbooks_health():
    """Lightweight health endpoint for the Chatbooks subsystem."""
    from datetime import datetime, timezone

    health = {
        "service": "chatbooks",
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "components": {},
    }

    try:
        base_data_dir = DatabasePaths.get_user_db_base_dir()

        def _check_storage() -> tuple[bool, bool]:
            _exists = base_data_dir.exists()
            _writable = False
            if _exists:
                try:
                    test_file = base_data_dir / ".chatbooks_health_check"
                    test_file.parent.mkdir(parents=True, exist_ok=True)
                    with open(test_file, "w") as f:
                        f.write("ok")
                    os.remove(test_file)
                    _writable = True
                except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
                    pass
            return _exists, _writable

        exists, writable = await asyncio.to_thread(_check_storage)

        health["components"]["storage_base"] = {"path": str(base_data_dir), "exists": exists, "writable": writable}

        if not exists or not writable:
            health["status"] = "degraded"
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        health["status"] = "unhealthy"
        health["error"] = "Chatbooks health check failed"

    return health


@router.get(
    "/export/scope",
    response_model=ChatbookAccountScopeResponse,
    dependencies=[Depends(rbac_rate_limit("chatbooks.export"))],
)
async def get_chatbook_export_scope(
    service: ChatbookService = Depends(get_chatbook_service),
) -> ChatbookAccountScopeResponse:
    """Return a redacted full-account export scope summary."""
    try:
        scope = await asyncio.to_thread(service.get_full_account_export_scope)
        return ChatbookAccountScopeResponse(**scope)
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        logger.exception("Failed to build chatbook export scope")
        raise HTTPException(status_code=500, detail="An error occurred while building the export scope") from None


@router.post(
    "/export",
    response_model=CreateChatbookResponse,
    dependencies=[Depends(rbac_rate_limit("chatbooks.export"))],
)
async def create_chatbook(
    request_data: CreateChatbookRequest,
    background_tasks: BackgroundTasks,
    request: Request,
    service: ChatbookService = Depends(get_chatbook_service),
    user: User = Depends(get_request_user),
    audit_service=Depends(get_audit_service_for_user),
):
    """
    Create a chatbook from selected content.

    This endpoint allows users to export their content (conversations, notes, characters, etc.)
    into a portable chatbook format. The operation can be run synchronously or asynchronously.

    Args:
        request: Chatbook creation parameters
        background_tasks: FastAPI background tasks
        service: Chatbook service instance
        user: Current authenticated user

    Returns:
        CreateChatbookResponse with job ID (async) or job-backed download metadata (sync)
    """
    try:
        # Validate metadata
        valid, error = ChatbookValidator.validate_chatbook_metadata(
            request_data.name, request_data.description, request_data.tags, request_data.categories
        )
        if not valid:
            raise HTTPException(status_code=400, detail=error)

        # Convert explicit allowlists to core ContentType enums. None/{} is full-account mode.
        content_selections = None
        if request_data.content_selections:
            content_selections = {}
            for content_type, ids in request_data.content_selections.items():
                # Handle both schema enums and strings robustly
                ct_val = content_type.value if hasattr(content_type, "value") else str(content_type)
                content_selections[ContentType(ct_val)] = ids

        # Create chatbook
        rid = ensure_request_id(request)
        ensure_traceparent(request)
        success, message, result = await service.create_chatbook(
            name=request_data.name,
            description=request_data.description,
            content_selections=content_selections,
            author=request_data.author,
            include_media=request_data.include_media,
            media_quality=request_data.media_quality,
            include_embeddings=request_data.include_embeddings,
            include_generated_content=request_data.include_generated_content,
            tags=request_data.tags,
            categories=request_data.categories,
            format_version=request_data.format_version,
            async_mode=request_data.async_mode,
            request_id=rid,
        )

        if success:
            if request_data.async_mode:
                # Async mode - return job ID
                # Audit export job creation
                try:
                    context = AuditContext(
                        user_id=str(user.id),
                        endpoint="/chatbooks/export",
                        method="POST",
                        ip_address=request.client.host if request and hasattr(request, "client") else None,
                    )
                    await audit_service.log_event(
                        event_type=AuditEventType.DATA_EXPORT,
                        context=context,
                        resource_type="chatbook_export_job",
                        resource_id=result,
                        action="chatbook_export_started",
                        metadata={
                            "name": request_data.name,
                            "tags": request_data.tags,
                        },
                    )
                except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as audit_err:
                    logger.warning(f"Failed to log audit event for export start: {audit_err}")

                return CreateChatbookResponse(success=True, message=message, job_id=result)
            else:
                job_id, download_url, file_path, file_size = _persist_completed_sync_export_job(
                    service=service,
                    user_id=str(user.id),
                    chatbook_name=request_data.name,
                    output_path=result,
                )

                # Audit completed export in sync path
                try:
                    context = AuditContext(
                        user_id=str(user.id),
                        endpoint="/chatbooks/export",
                        method="POST",
                        ip_address=request.client.host if request and hasattr(request, "client") else None,
                    )
                    await audit_service.log_event(
                        event_type=AuditEventType.DATA_EXPORT,
                        context=context,
                        resource_type="chatbook_export_job",
                        resource_id=job_id,
                        action="chatbook_export_completed_sync",
                        metadata={"filename": file_path.name if file_path else None, "file_size": file_size},
                    )
                except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as audit_err:
                    logger.warning(f"Failed to log audit event for export completion: {audit_err}")

                return CreateChatbookResponse(success=True, message=message, job_id=job_id, download_url=download_url)
        else:
            # For async jobs, return a failure response with job_id so clients can inspect status.
            if request_data.async_mode and result:
                return CreateChatbookResponse(success=False, message=message, job_id=result)
            raise HTTPException(status_code=400, detail=message)

    except HTTPException:
        raise
    except QuotaExceededError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from None
    except ExportError:
        get_ps_logger(
            request_id=ensure_request_id(request),
            ps_component="endpoint",
            ps_job_kind="chatbooks",
            traceparent=ensure_traceparent(request),
        ).exception("Chatbook export failed")
        raise HTTPException(status_code=500, detail="An error occurred while creating the chatbook") from None
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        # Log full traceback to aid debugging intermittent 500s in CI
        get_ps_logger(
            request_id=ensure_request_id(request),
            ps_component="endpoint",
            ps_job_kind="chatbooks",
            traceparent=ensure_traceparent(request),
        ).exception(f"Unhandled exception creating chatbook for user {user.id}")
        raise HTTPException(status_code=500, detail="An error occurred while creating the chatbook") from None


@router.post(
    "/export/continue",
    response_model=CreateChatbookResponse,
    dependencies=[Depends(rbac_rate_limit("chatbooks.export"))],
)
async def continue_chatbook_export(
    request_data: ContinueExportRequest,
    request: Request,
    service: ChatbookService = Depends(get_chatbook_service),
    user: User = Depends(get_request_user),
    audit_service=Depends(get_audit_service_for_user),
):
    """
    Continue a truncated chatbook export using continuation tokens.

    When an export is truncated (e.g. evaluation runs exceed the max row limit),
    the manifest includes continuation tokens. This endpoint produces a new linked
    chatbook containing the next batch of data.
    """
    try:
        if not request_data.continuations:
            raise HTTPException(status_code=400, detail="No continuation tokens provided")
        if request_data.async_mode:
            raise HTTPException(status_code=400, detail="Async continuation exports are not supported")

        rid = ensure_request_id(request)
        ensure_traceparent(request)
        success, message, result = await service.continue_chatbook_export(
            export_id=request_data.export_id,
            continuations=request_data.continuations,
            name=request_data.name,
            async_mode=request_data.async_mode,
            request_id=rid,
        )
        if success:
            _safe_increment_metric(
                "chatbooks_continuation_exports_total",
                {"user_id": str(user.id), "status": "success"},
            )
            job_id, download_url, file_path, file_size = _persist_completed_sync_export_job(
                service=service,
                user_id=str(user.id),
                chatbook_name=request_data.name or f"Continuation of {request_data.export_id}",
                output_path=result,
            )
            try:
                context = AuditContext(
                    user_id=str(user.id),
                    endpoint="/chatbooks/export/continue",
                    method="POST",
                    ip_address=request.client.host if request and hasattr(request, "client") else None,
                )
                await audit_service.log_event(
                    event_type=AuditEventType.DATA_EXPORT,
                    context=context,
                    resource_type="chatbook_export_job",
                    resource_id=job_id,
                    action="chatbook_export_completed_sync",
                    metadata={"filename": file_path.name, "file_size": file_size},
                )
            except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as audit_err:
                logger.warning(f"Failed to log audit event for continuation export completion: {audit_err}")
            return CreateChatbookResponse(
                success=True,
                message=message,
                job_id=job_id,
                download_url=download_url,
            )
        raise HTTPException(status_code=500, detail="An error occurred while continuing the chatbook export")

    except HTTPException:
        raise
    except ExportError:
        get_ps_logger(
            request_id=ensure_request_id(request),
            ps_component="endpoint",
            ps_job_kind="chatbooks",
            traceparent=ensure_traceparent(request),
        ).exception("Chatbook continuation export failed")
        raise HTTPException(status_code=500, detail="An error occurred while continuing the chatbook export") from None
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        get_ps_logger(
            request_id=ensure_request_id(request),
            ps_component="endpoint",
            ps_job_kind="chatbooks",
            traceparent=ensure_traceparent(request),
        ).exception(f"Unhandled exception continuing chatbook export for user {user.id}")
        raise HTTPException(status_code=500, detail="An error occurred while continuing the chatbook export") from None


@router.post(
    "/import",
    response_model=ImportChatbookResponse,
    dependencies=[Depends(rbac_rate_limit("chatbooks.import"))],
)
async def import_chatbook(
    background_tasks: BackgroundTasks,
    request: Request,
    file: UploadFile = File(...),
    import_request: ImportChatbookRequest = Depends(_default_import_chatbook_request),
    source_format: ChatbookImportSourceFormat | None = Form(None),
    conflict_resolution: APIConflictResolution | None = Form(None),
    prefix_imported: bool | None = Form(None),
    import_media: bool | None = Form(None),
    import_embeddings: bool | None = Form(None),
    async_mode: bool | None = Form(None),
    async_mode_query: bool | None = Query(None, alias="async_mode"),
    content_selections: str | None = Form(
        None, description="JSON object of content IDs by type. Omit for all manifest items or send {} for none."
    ),
    selected_openwebui_user_id: str | None = Form(None),
    service: ChatbookService = Depends(get_chatbook_service),
    user: User = Depends(get_request_user),
    audit_service=Depends(get_audit_service_for_user),
):
    """
    Import a chatbook file.

    This endpoint allows users to import content from a chatbook file. The operation
    can handle conflicts through various resolution strategies and can be run
    synchronously or asynchronously.

    Args:
        file: The chatbook file to import (ZIP format)
        request: Import configuration
        background_tasks: FastAPI background tasks
        service: Chatbook service instance
        user: Current authenticated user

    Returns:
        ImportChatbookResponse with job ID (async) or import results (sync)
    """
    temp_file: Optional[Path] = None
    staged_upload = None
    handed_off = False
    try:
        source_format_value = source_format or import_request.source_format
        import_request.source_format = source_format_value
        if conflict_resolution is not None:
            import_request.conflict_resolution = conflict_resolution
        if prefix_imported is not None:
            import_request.prefix_imported = prefix_imported
        if import_media is not None:
            import_request.import_media = import_media
        if import_embeddings is not None:
            import_request.import_embeddings = import_embeddings
        resolved_async_mode = async_mode if async_mode is not None else async_mode_query
        if resolved_async_mode is not None:
            import_request.async_mode = resolved_async_mode
        if selected_openwebui_user_id is not None:
            import_request.selected_openwebui_user_id = selected_openwebui_user_id
        parsed_content_selections = _parse_import_content_selections_field(content_selections)
        if parsed_content_selections is not None:
            import_request.content_selections = parsed_content_selections
        elif import_request.content_selections is not None:
            import_request.content_selections = _coerce_import_content_selections(import_request.content_selections)

        source_format_text = (
            source_format_value.value
            if hasattr(source_format_value, "value")
            else str(source_format_value or ChatbookImportSourceFormat.CHATBOOK.value)
        )
        effective_import_media = (
            import_request.import_media
            if import_request.import_media is not None
            else source_format_text == ChatbookImportSourceFormat.CHATBOOK.value
        )
        effective_import_embeddings = (
            import_request.import_embeddings
            if import_request.import_embeddings is not None
            else source_format_text == ChatbookImportSourceFormat.CHATBOOK.value
        )
        import_request.import_media = bool(effective_import_media)
        import_request.import_embeddings = bool(effective_import_embeddings)

        if (
            import_request.source_format == ChatbookImportSourceFormat.OPENWEBUI_DB
            and not (import_request.selected_openwebui_user_id or "").strip()
        ):
            raise HTTPException(
                status_code=400,
                detail="selected_openwebui_user_id is required for OpenWebUI DB imports",
            )

        quota_manager = QuotaManager(str(user.id), getattr(user, "tier", "free"), db=service.db)

        if (
            import_request.source_format
            in {ChatbookImportSourceFormat.OPENWEBUI_JSON, ChatbookImportSourceFormat.OPENWEBUI_DB}
            and (import_request.import_media or import_request.import_embeddings)
        ):
            raise HTTPException(
                status_code=400,
                detail="OpenWebUI imports do not use archive media or embedding restore options.",
            )

        # Validate file
        if not file.filename:
            raise HTTPException(status_code=400, detail="No filename provided")

        normalized_filename = file.filename.replace("\\", "/")
        if Path(normalized_filename).name != normalized_filename or ChatbookValidator._is_path_traversal(
            normalized_filename
        ):
            raise HTTPException(status_code=400, detail="Invalid filename")

        # Validate and sanitize filename for the selected source format.
        if import_request.source_format == ChatbookImportSourceFormat.OPENWEBUI_JSON:
            valid, error, safe_filename = ChatbookValidator.validate_json_filename(file.filename)
        elif import_request.source_format == ChatbookImportSourceFormat.OPENWEBUI_DB:
            valid, error, safe_filename = ChatbookValidator.validate_sqlite_filename(file.filename)
        else:
            valid, error, safe_filename = ChatbookValidator.validate_filename(file.filename)
        if not valid:
            raise HTTPException(status_code=400, detail=error)
        if Path(safe_filename).name != safe_filename or "/" in safe_filename or "\\" in safe_filename:
            raise HTTPException(status_code=400, detail="Invalid file path")

        admission = await capture_owner_chat_write_admission(user.id_int, service.db)

        # Check file size
        file.file.seek(0, 2)  # Seek to end
        file_size = file.file.tell()
        file.file.seek(0)  # Reset to beginning

        # Check file size quota
        allowed, message = await quota_manager.check_file_size(file_size)
        if not allowed:
            raise HTTPException(status_code=413, detail=message)

        if import_request.async_mode and managed_import_supported():
            temp_file, staged_upload = stage_managed_import(
                service.db, admission, file.file, source_format=import_request.source_format.value,
            )
        else:
            temp_dir = _setup_secure_temp_directory(str(user.id))
            temp_file = _resolve_chatbook_temp_file(temp_dir, safe_filename, prefix="import")
            # lgtm[py/path-injection] temp_file is resolved under the checked temp dir.
            with open(temp_file, "wb") as f:
                shutil.copyfileobj(file.file, f)

        # Validate chatbook archives before extraction. JSON sources are parsed by the adapter.
        if import_request.source_format == ChatbookImportSourceFormat.CHATBOOK:
            if staged_upload is None:
                valid, error = ChatbookValidator.validate_zip_file(str(temp_file))
            else:
                with read_managed_import(admission.client_id, staged_upload) as archive:
                    valid, error = ChatbookValidator.validate_zip_file(str(archive))
            if not valid:
                if staged_upload is not None:
                    raise HTTPException(status_code=400, detail=error)
                try:
                    # lgtm[py/path-injection] temp_file is resolved by _resolve_chatbook_temp_file.
                    temp_file.unlink()
                except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as e:
                    logger.warning(
                        f"Failed to remove invalid uploaded file during import: path={temp_file}, user={user.id}, error={e}"
                    )
                _safe_increment_metric(
                    "app_warning_events_total",
                    labels={"component": "chatbooks", "event": "import_invalid_upload_cleanup_failed"},
                    error_context="chatbooks import_invalid_upload_cleanup_failed",
                )
                raise HTTPException(status_code=400, detail=error)

        # Import chatbook
        rid = ensure_request_id(request)
        ensure_traceparent(request)
        # A cancelled request can lose the response after durable submission.
        handed_off = import_request.async_mode
        success, message, result = await service.import_chatbook(
            file_path=str(temp_file),
            admission=admission,
            source_filename=safe_filename,
            content_selections=import_request.content_selections,
            conflict_resolution=import_request.conflict_resolution,
            prefix_imported=import_request.prefix_imported,
            import_media=import_request.import_media,
            import_embeddings=import_request.import_embeddings,
            async_mode=import_request.async_mode,
            request_id=rid,
            source_format=import_request.source_format.value,
            selected_openwebui_user_id=import_request.selected_openwebui_user_id,
            **({"staged_upload": staged_upload} if staged_upload is not None else {}),
        )
        handed_off = import_request.async_mode and success
        if staged_upload is None and handed_off and isinstance(result, str):
            try:
                accepted = service._get_import_job(result)
                if accepted is not None:
                    handed_off = accepted.chatbook_path == service._build_import_file_token(temp_file)
            except (*_CHATBOOKS_NONCRITICAL_EXCEPTIONS, CharactersRAGDBError):
                logger.debug("Could not confirm whether the accepted import references the staged upload")

        if success:
            if import_request.async_mode:
                # Async mode - return job ID
                try:
                    context = AuditContext(
                        user_id=str(user.id),
                        endpoint="/chatbooks/import",
                        method="POST",
                        ip_address=request.client.host if request and hasattr(request, "client") else None,
                    )
                    await audit_service.log_event(
                        event_type=AuditEventType.DATA_IMPORT,
                        context=context,
                        resource_type="chatbook_import_job",
                        resource_id=result,
                        action="chatbook_import_started",
                        metadata={"filename": file.filename},
                    )
                except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as audit_err:
                    logger.warning(f"Failed to log audit event for import start: {audit_err}")
                return ImportChatbookResponse(
                    success=True,
                    message=message,
                    source_format=import_request.source_format,
                    job_id=result,
                    warnings=[],
                )
            else:
                # Sync mode - return the structured import result from the service wrapper.
                try:
                    context = AuditContext(
                        user_id=str(user.id),
                        endpoint="/chatbooks/import",
                        method="POST",
                        ip_address=request.client.host if request and hasattr(request, "client") else None,
                    )
                    await audit_service.log_event(
                        event_type=AuditEventType.DATA_IMPORT,
                        context=context,
                        action="chatbook_import_completed_sync",
                        metadata={"filename": file.filename},
                    )
                except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as audit_err:
                    logger.warning(f"Failed to log audit event for import completion: {audit_err}")
                result_data = result if isinstance(result, dict) else {"imported_items": {}, "warnings": result or []}
                if import_request.source_format == ChatbookImportSourceFormat.OPENWEBUI_JSON:
                    return ImportChatbookResponse(
                        success=True,
                        message=message,
                        source_format=import_request.source_format,
                        openwebui_result=result_data,
                        warnings=result_data.get("warnings") or [],
                    )
                if import_request.source_format == ChatbookImportSourceFormat.OPENWEBUI_DB:
                    return ImportChatbookResponse(
                        success=True,
                        message=message,
                        source_format=import_request.source_format,
                        openwebui_db_result=result_data,
                        warnings=result_data.get("warnings") or [],
                    )
                return ImportChatbookResponse(
                    success=True,
                    message=message,
                    source_format=import_request.source_format,
                    imported_items=result_data.get("imported_items") or {},
                    warnings=result_data.get("warnings") or [],
                    inventory_summary=result_data.get("inventory_summary"),
                    skipped_non_restorable=result_data.get("skipped_non_restorable"),
                )
        else:
            # For async jobs, return a failure response with job_id so clients can inspect status.
            if import_request.async_mode and result:
                return ImportChatbookResponse(
                    success=False,
                    message=message,
                    source_format=import_request.source_format,
                    job_id=result,
                )
            raise HTTPException(status_code=400, detail=message)

    except ConflictError as exc:
        raise map_db_error_to_http(exc) from exc
    except HTTPException:
        raise
    except QuotaExceededError as exc:
        handed_off = False
        raise HTTPException(status_code=429, detail=str(exc)) from None
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        get_ps_logger(
            request_id=ensure_request_id(request),
            ps_component="endpoint",
            ps_job_kind="chatbooks",
            traceparent=ensure_traceparent(request),
        ).exception(f"Error importing chatbook for user {user.id}")
        raise HTTPException(status_code=500, detail="An error occurred while importing the chatbook") from None
    finally:
        if staged_upload is not None:
            try:
                discard_unaccepted_import_upload(service.db, admission, staged_upload)
            except (*_CHATBOOKS_NONCRITICAL_EXCEPTIONS, CharactersRAGDBError):
                logger.warning("Managed import staging cleanup could not be verified")
        elif temp_file is not None and not handed_off and temp_file.exists():
            try:
                # lgtm[py/path-injection] temp_file is resolved by _resolve_chatbook_temp_file.
                temp_file.unlink()
            except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as e:
                logger.warning(f"Cleanup of temp import file failed: path={temp_file}, user={user.id}, error={e}")
                _safe_increment_metric(
                    "app_warning_events_total",
                    labels={"component": "chatbooks", "event": "import_cleanup_failed"},
                    error_context="chatbooks import_cleanup_failed",
                )


@router.post(
    "/preview",
    response_model=PreviewChatbookResponse,
    dependencies=[Depends(rbac_rate_limit("chatbooks.preview"))],
)
async def preview_chatbook(
    request: Request,
    file: UploadFile = File(...),
    source_format: ChatbookImportSourceFormat = Form(ChatbookImportSourceFormat.CHATBOOK),
    service: ChatbookService = Depends(get_chatbook_service),
    user: User = Depends(get_request_user),
    audit_service=Depends(get_audit_service_for_user),
):
    """
    Preview a chatbook without importing it.

    This endpoint allows users to examine the contents of a chatbook file
    before deciding whether to import it.

    Args:
        file: The chatbook file to preview (ZIP format)
        service: Chatbook service instance
        user: Current authenticated user

    Returns:
        PreviewChatbookResponse with manifest information
    """
    temp_file: Optional[Path] = None
    try:
        # Validate file
        if not file.filename:
            raise HTTPException(status_code=400, detail="No filename provided")

        normalized_filename = file.filename.replace("\\", "/")
        if Path(normalized_filename).name != normalized_filename or ChatbookValidator._is_path_traversal(
            normalized_filename
        ):
            raise HTTPException(status_code=400, detail="Invalid filename")

        # Validate and sanitize filename for the selected source format.
        if source_format == ChatbookImportSourceFormat.OPENWEBUI_JSON:
            valid, error, safe_filename = ChatbookValidator.validate_json_filename(file.filename)
        elif source_format == ChatbookImportSourceFormat.OPENWEBUI_DB:
            valid, error, safe_filename = ChatbookValidator.validate_sqlite_filename(file.filename)
        else:
            valid, error, safe_filename = ChatbookValidator.validate_filename(file.filename)
        if not valid:
            raise HTTPException(status_code=400, detail=error)
        if Path(safe_filename).name != safe_filename or "/" in safe_filename or "\\" in safe_filename:
            raise HTTPException(status_code=400, detail="Invalid file path")

        # Initialize quota manager (DB-backed) for consistent rate limiting
        quota_manager = QuotaManager(str(user.id), getattr(user, "tier", "free"), db=service.db)

        # Check file size (limit to 100MB for preview)
        file.file.seek(0, 2)
        file_size = file.file.tell()
        file.file.seek(0)

        # Check file size against user's quota
        allowed, message = await quota_manager.check_file_size(file_size)
        if not allowed:
            raise HTTPException(status_code=413, detail=message)

        # Save uploaded file to secure temp location with sanitized name
        temp_dir = _setup_secure_temp_directory(str(user.id))

        temp_file = _resolve_chatbook_temp_file(temp_dir, safe_filename, prefix="preview")

        # lgtm[py/path-injection] temp_file is resolved by _resolve_chatbook_temp_file under the checked temp dir.
        with open(temp_file, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # Validate chatbook archives before extraction. JSON sources are parsed by the adapter.
        if source_format == ChatbookImportSourceFormat.CHATBOOK:
            ok, err = ChatbookValidator.validate_zip_file(str(temp_file))
            if not ok:
                try:
                    # lgtm[py/path-injection] temp_file is resolved by _resolve_chatbook_temp_file.
                    temp_file.unlink()
                except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as e:
                    logger.warning(
                        f"Failed to remove invalid uploaded file during preview: path={temp_file}, user={user.id}, error={e}"
                    )
                _safe_increment_metric(
                    "app_warning_events_total",
                    labels={"component": "chatbooks", "event": "preview_invalid_upload_cleanup_failed"},
                    error_context="chatbooks preview_invalid_upload_cleanup_failed",
                )
                raise HTTPException(status_code=400, detail=err or "Invalid archive")

        if source_format == ChatbookImportSourceFormat.OPENWEBUI_JSON:
            preview_data, error = await asyncio.to_thread(service.preview_openwebui_json, str(temp_file))
            try:
                # lgtm[py/path-injection] temp_file is resolved by _resolve_chatbook_temp_file.
                temp_file.unlink()
            except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as e:
                logger.warning(f"Cleanup of preview temp file failed: path={temp_file}, user={user.id}, error={e}")
                _safe_increment_metric(
                    "app_warning_events_total",
                    labels={"component": "chatbooks", "event": "preview_cleanup_failed"},
                    error_context="chatbooks preview_cleanup_failed",
                )
            if preview_data is None:
                raise HTTPException(status_code=400, detail=error or "Invalid OpenWebUI JSON export")
            return PreviewChatbookResponse(
                source_format=source_format,
                manifest=None,
                openwebui_preview=preview_data,
            )

        if source_format == ChatbookImportSourceFormat.OPENWEBUI_DB:
            preview_data, error = await asyncio.to_thread(service.preview_openwebui_db, str(temp_file))
            try:
                temp_file.unlink()
            except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as e:
                logger.warning(f"Cleanup of preview temp file failed: path={temp_file}, user={user.id}, error={e}")
                _safe_increment_metric(
                    "app_warning_events_total",
                    labels={"component": "chatbooks", "event": "preview_cleanup_failed"},
                    error_context="chatbooks preview_cleanup_failed",
                )
            if preview_data is None:
                raise HTTPException(status_code=400, detail=error or "Invalid OpenWebUI SQLite database")
            return PreviewChatbookResponse(
                source_format=source_format,
                manifest=None,
                openwebui_db_preview=preview_data,
            )

        # Preview chatbook. Prefer the v1.1 report helper, but keep fallback
        # support for service doubles that only implement the legacy two-tuple.
        preview_with_report = getattr(service, "preview_chatbook_with_report", None)
        if callable(preview_with_report):
            manifest, error, preview_report = preview_with_report(str(temp_file))
        else:
            manifest, error = service.preview_chatbook(str(temp_file))
            preview_report = None

        # Cleanup temp file
        try:
            # lgtm[py/path-injection] temp_file is resolved by _resolve_chatbook_temp_file.
            temp_file.unlink()
        except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as e:
            logger.warning(f"Cleanup of preview temp file failed: path={temp_file}, user={user.id}, error={e}")
            _safe_increment_metric(
                "app_warning_events_total",
                labels={"component": "chatbooks", "event": "preview_cleanup_failed"},
                error_context="chatbooks preview_cleanup_failed",
            )

        if manifest is None:
            raise HTTPException(status_code=400, detail=error or "Invalid chatbook")

        # Convert manifest to response model
        # Coerce model enum to schema enum value safely, map legacy 1.0 -> 1.0.0
        ver_str = getattr(manifest.version, "value", str(manifest.version))
        if ver_str == "1.0":
            ver_str = "1.0.0"
        try:
            schema_version = SchemaChatbookVersion(ver_str)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Unsupported chatbook version: {ver_str}") from None
        metadata_payload = dict(manifest.metadata or {})
        if manifest.binary_limits:
            metadata_payload.setdefault("binary_limits", manifest.binary_limits)
        manifest_response = ChatbookManifestResponse(
            version=schema_version,
            name=manifest.name,
            description=manifest.description,
            author=manifest.author,
            created_at=manifest.created_at,
            updated_at=manifest.updated_at,
            export_id=manifest.export_id,
            content_items=[],  # Simplified for preview
            account_inventory=[
                dict(row)
                for row in (manifest.account_inventory or [])
                if isinstance(row, dict)
            ],
            account_inventory_summary=(
                dict(manifest.account_inventory_summary)
                if isinstance(manifest.account_inventory_summary, dict)
                else {}
            ),
            include_media=manifest.include_media,
            include_embeddings=manifest.include_embeddings,
            include_generated_content=manifest.include_generated_content,
            media_quality=manifest.media_quality,
            max_file_size_mb=manifest.max_file_size_mb,
            total_conversations=manifest.total_conversations,
            total_notes=manifest.total_notes,
            total_characters=manifest.total_characters,
            total_media_items=manifest.total_media_items,
            total_prompts=manifest.total_prompts,
            total_evaluations=manifest.total_evaluations,
            total_embeddings=manifest.total_embeddings,
            total_world_books=manifest.total_world_books,
            total_dictionaries=manifest.total_dictionaries,
            total_documents=manifest.total_documents,
            total_size_bytes=manifest.total_size_bytes,
            tags=manifest.tags,
            categories=manifest.categories,
            language=manifest.language,
            license=manifest.license,
            metadata=metadata_payload,
            truncation=manifest.truncation or {},
        )
        # Audit successful preview
        try:
            context = AuditContext(
                user_id=str(user.id),
                endpoint="/chatbooks/preview",
                method="POST",
                ip_address=request.client.host if request and hasattr(request, "client") else None,
            )
            await audit_service.log_event(
                event_type=AuditEventType.DATA_READ,
                context=context,
                resource_type="chatbook_preview",
                action="chatbook_preview",
                metadata={"filename": file.filename},
            )
        except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as audit_err:
            logger.warning(f"Failed to log audit event for preview: {audit_err}")
        response_payload = {"source_format": source_format, "manifest": manifest_response}
        if preview_report:
            response_payload.update(
                {key: value for key, value in preview_report.items() if key != "manifest"}
            )
        return PreviewChatbookResponse(**response_payload)

    except HTTPException:
        raise
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        get_ps_logger(
            request_id=ensure_request_id(request),
            ps_component="endpoint",
            ps_job_kind="chatbooks",
            traceparent=ensure_traceparent(request),
        ).exception(f"Error previewing chatbook for user {user.id}")
        raise HTTPException(status_code=500, detail="An error occurred while previewing the chatbook") from None
    finally:
        # Ensure preview upload cleanup on all paths
        # lgtm[py/path-injection]: temp_file is resolved by _resolve_chatbook_temp_file.
        if temp_file is not None and temp_file.exists():
            try:
                # lgtm[py/path-injection] temp_file is resolved by _resolve_chatbook_temp_file.
                temp_file.unlink()
            except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as e:
                logger.warning(f"Cleanup of preview temp file failed: path={temp_file}, user={user.id}, error={e}")
                _safe_increment_metric(
                    "app_warning_events_total",
                    labels={"component": "chatbooks", "event": "preview_cleanup_failed"},
                    error_context="chatbooks preview_cleanup_failed",
                )


@router.get(
    "/openwebui/import-scopes",
    response_model=OpenWebUIImportScopesResponse,
    dependencies=[Depends(rbac_rate_limit("chatbooks.openwebui_import_scopes.list"))],
)
async def list_openwebui_import_scopes(
    request: Request,
    service: ChatbookService = Depends(get_chatbook_service),
    user: User = Depends(get_request_user),
):
    """List imported OpenWebUI conversation scopes available for hydration."""
    try:
        scopes = await asyncio.to_thread(service.list_openwebui_import_scopes)
        return OpenWebUIImportScopesResponse(scopes=scopes)
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        get_ps_logger(
            request_id=ensure_request_id(request),
            ps_component="endpoint",
            ps_job_kind="chatbooks",
            traceparent=ensure_traceparent(request),
        ).exception(f"Error listing OpenWebUI import scopes for user {user.id}")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while listing OpenWebUI import scopes",
        ) from None


@router.post(
    "/openwebui/hydration/preview",
    response_model=OpenWebUIHydrationPreviewResponse,
    dependencies=[Depends(rbac_rate_limit("chatbooks.openwebui_hydration.preview"))],
)
async def preview_openwebui_attachment_hydration(
    hydration_request: OpenWebUIHydrationPreviewRequest,
    request: Request,
    service: ChatbookService = Depends(get_chatbook_service),
    user: User = Depends(get_request_user),
    principal: AuthPrincipal = Depends(get_auth_principal),
):
    """Preview hydration of OpenWebUI attachments preserved during DB import."""
    _require_openwebui_hydration_access(principal)
    try:
        payload = await asyncio.to_thread(
            service.preview_openwebui_attachment_hydration,
            openwebui_data_root=hydration_request.openwebui_data_root,
            scope=hydration_request.scope.model_dump(),
            process_supported_files=hydration_request.process_supported_files,
        )
        return _hydration_preview_response(hydration_request, payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except HTTPException:
        raise
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        get_ps_logger(
            request_id=ensure_request_id(request),
            ps_component="endpoint",
            ps_job_kind="chatbooks",
            traceparent=ensure_traceparent(request),
        ).exception(f"Error previewing OpenWebUI attachment hydration for user {user.id}")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while previewing OpenWebUI attachment hydration",
        ) from None


@router.post(
    "/openwebui/hydration/jobs",
    response_model=OpenWebUIHydrationJobResponse,
    dependencies=[Depends(rbac_rate_limit("chatbooks.openwebui_hydration.jobs.create"))],
)
async def create_openwebui_attachment_hydration_job(
    hydration_request: OpenWebUIHydrationJobRequest,
    request: Request,
    user: User = Depends(get_request_user),
    principal: AuthPrincipal = Depends(get_auth_principal),
    jobs_manager: JobManager = Depends(get_job_manager),
    service: ChatbookService = Depends(get_chatbook_service),
):
    """Enqueue an OpenWebUI attachment hydration job."""
    _require_openwebui_hydration_access(principal)
    try:
        admission = await capture_owner_chat_write_admission(user.id_int, service.db)
        authority = await resolve_chat_copy_authority(admission)
        job = service.enqueue_openwebui_attachment_hydration(
            jobs_manager,
            openwebui_data_root=hydration_request.openwebui_data_root,
            scope=hydration_request.scope.model_dump(),
            process_supported_files=hydration_request.process_supported_files,
            authority=authority,
            request_id=ensure_request_id(request),
        )
        return _job_to_openwebui_hydration_response(job)
    except ConflictError as exc:
        raise map_db_error_to_http(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        get_ps_logger(
            request_id=ensure_request_id(request),
            ps_component="endpoint",
            ps_job_kind="chatbooks",
            traceparent=ensure_traceparent(request),
        ).exception(f"Error enqueueing OpenWebUI attachment hydration job for user {user.id}")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while enqueueing OpenWebUI attachment hydration",
        ) from None


@router.get(
    "/openwebui/hydration/jobs/{job_id}",
    response_model=OpenWebUIHydrationJobResponse,
    dependencies=[Depends(rbac_rate_limit("chatbooks.openwebui_hydration.jobs.get"))],
)
async def get_openwebui_attachment_hydration_job(
    job_id: str,
    user: User = Depends(get_request_user),
    principal: AuthPrincipal = Depends(get_auth_principal),
    jobs_manager: JobManager = Depends(get_job_manager),
):
    """Return one OpenWebUI attachment hydration job visible to the current caller."""
    _require_openwebui_hydration_access(principal)
    job = get_openwebui_hydration_job(jobs_manager, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="OpenWebUI hydration job not found")
    is_admin = _principal_has_admin_claims(principal) or is_single_user_principal(principal)
    if not is_admin and str(job.get("owner_user_id") or "") != str(user.id):
        raise HTTPException(status_code=404, detail="OpenWebUI hydration job not found")
    return _job_to_openwebui_hydration_response(job)


@router.get("/export/jobs", response_model=ListExportJobsResponse)
async def list_export_jobs(
    request: Request,  # Required for rate limiting
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    service: ChatbookService = Depends(get_chatbook_service),
    user: User = Depends(get_request_user),
):
    """
    List all export jobs for the current user.

    Args:
        limit: Maximum number of results
        offset: Offset for pagination
        service: Chatbook service instance
        user: Current authenticated user

    Returns:
        ListExportJobsResponse with list of export jobs
    """
    try:
        total = service.count_export_jobs()
        jobs = service.list_export_jobs(limit=limit, offset=offset)

        # Convert to response models
        job_responses = []
        now_utc = datetime.now(timezone.utc)
        for job in jobs:
            # Generate secure download URL based on job_id
            secure_download_url = None
            if job.status == ExportStatus.COMPLETED:
                export_expires_at = job.expires_at or service._get_export_expiry(now_utc)
                download_expires_at = service._get_download_expiry(now_utc, export_expires_at)
                secure_download_url = service._build_download_url(job.job_id, download_expires_at)

            job_responses.append(
                ExportJobResponse(
                    job_id=job.job_id,
                    status=job.status,
                    chatbook_name=job.chatbook_name,
                    output_path=None,  # Don't expose internal file paths
                    created_at=job.created_at,
                    started_at=job.started_at,
                    completed_at=job.completed_at,
                    error_message=job.error_message,
                    progress_percentage=job.progress_percentage,
                    total_items=job.total_items,
                    processed_items=job.processed_items,
                    file_size_bytes=job.file_size_bytes,
                    download_url=secure_download_url,  # Use secure URL based on job_id
                    expires_at=job.expires_at,
                    metadata=job.metadata or {},
                )
            )

        return ListExportJobsResponse(
            jobs=job_responses,
            total=total,
            pagination=build_offset_pagination_meta(
                total=total,
                limit=limit,
                offset=offset,
                count=len(job_responses),
            ),
        )

    except HTTPException:
        raise
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        logger.error("Failed to list chatbook export jobs")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while retrieving export jobs",
        ) from None


@router.get("/export/jobs/{job_id}", response_model=ExportJobResponse)
async def get_export_job(
    job_id: str, service: ChatbookService = Depends(get_chatbook_service), user: User = Depends(get_request_user)
):
    """
    Get status of a specific export job.

    Args:
        job_id: The export job ID
        service: Chatbook service instance
        user: Current authenticated user

    Returns:
        ExportJobResponse with job details
    """
    try:
        job = service.get_export_job(job_id)

        if not job:
            raise HTTPException(status_code=404, detail="Export job not found")

        # Generate secure download URL based on job_id
        secure_download_url = None
        if job.status == ExportStatus.COMPLETED:
            now_utc = datetime.now(timezone.utc)
            export_expires_at = job.expires_at or service._get_export_expiry(now_utc)
            download_expires_at = service._get_download_expiry(now_utc, export_expires_at)
            secure_download_url = service._build_download_url(job.job_id, download_expires_at)

        return ExportJobResponse(
            job_id=job.job_id,
            status=job.status,
            chatbook_name=job.chatbook_name,
            output_path=None,  # Don't expose internal file paths
            created_at=job.created_at,
            started_at=job.started_at,
            completed_at=job.completed_at,
            error_message=job.error_message,
            progress_percentage=job.progress_percentage,
            total_items=job.total_items,
            processed_items=job.processed_items,
            file_size_bytes=job.file_size_bytes,
            download_url=secure_download_url,  # Use secure URL based on job_id
            expires_at=job.expires_at,
            metadata=job.metadata or {},
        )

    except HTTPException:
        raise
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        logger.error("Failed to get chatbook export job")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while retrieving the export job",
        ) from None


@router.get("/import/jobs", response_model=ListImportJobsResponse)
async def list_import_jobs(
    request: Request,  # Required for rate limiting
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    service: ChatbookService = Depends(get_chatbook_service),
    user: User = Depends(get_request_user),
):
    """
    List all import jobs for the current user.

    Args:
        limit: Maximum number of results
        offset: Offset for pagination
        service: Chatbook service instance
        user: Current authenticated user

    Returns:
        ListImportJobsResponse with list of import jobs
    """
    try:
        total = service.count_import_jobs()
        jobs = service.list_import_jobs(limit=limit, offset=offset)

        # Convert to response models
        job_responses = []
        for job in jobs:
            job_responses.append(_import_job_response(job))

        return ListImportJobsResponse(
            jobs=job_responses,
            total=total,
            pagination=build_offset_pagination_meta(
                total=total,
                limit=limit,
                offset=offset,
                count=len(job_responses),
            ),
        )

    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        logger.error("Failed to list chatbook import jobs")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while retrieving import jobs",
        ) from None


@router.get("/import/jobs/{job_id}", response_model=ImportJobResponse)
async def get_import_job(
    job_id: str, service: ChatbookService = Depends(get_chatbook_service), user: User = Depends(get_request_user)
):
    """
    Get status of a specific import job.

    Args:
        job_id: The import job ID
        service: Chatbook service instance
        user: Current authenticated user

    Returns:
        ImportJobResponse with job details
    """
    try:
        job = service.get_import_job(job_id)

        if not job:
            raise HTTPException(status_code=404, detail="Import job not found")

        return _import_job_response(job)

    except HTTPException:
        raise
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        logger.error("Failed to get chatbook import job")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while retrieving the import job",
        ) from None


@router.get(
    "/download/{job_id}",
    response_class=FileResponse,
    responses={
        200: {
            "description": "Exported chatbook zip file",
            "content": {"application/zip": {}},
        },
    },
)
async def download_chatbook(
    job_id: str,
    request: Request,
    service: ChatbookService = Depends(get_chatbook_service),
    user: User = Depends(get_request_user),
    audit_service=Depends(get_audit_service_for_user),
):
    """
    Download an exported chatbook file by job ID.

    Args:
        job_id: The export job ID
        service: Chatbook service instance
        user: Current authenticated user

    Returns:
        FileResponse with the chatbook file
    """
    try:
        # Validate job_id format
        # Accept UUIDs. If using Prompt Studio backend, also accept numeric IDs.
        backend = getattr(service, "_jobs_backend", "core")
        is_uuid = ChatbookValidator.validate_job_id(job_id)
        is_ps_valid = backend == "prompt_studio" and job_id.isdigit()
        if not (is_uuid or is_ps_valid):
            raise HTTPException(status_code=400, detail="Invalid job ID format")

        # Get job from service (validates ownership)
        job = service.get_export_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Export job not found")

        # Verify job belongs to current user (double check)
        if job.user_id != str(user.id):
            raise HTTPException(status_code=403, detail="Access denied")

        # Verify job is completed
        if job.status != ExportStatus.COMPLETED:
            raise HTTPException(status_code=400, detail=f"Export job is {job.status.value}, not completed")

        # Enforce expiration (config-gated)
        enforce_expiry = str(os.getenv("CHATBOOKS_ENFORCE_EXPIRY", "true")).lower() in {"1", "true", "yes"}
        if enforce_expiry and getattr(job, "expires_at", None) is not None:
            from datetime import datetime as _dt
            from datetime import timezone as _tz

            now_utc = _dt.now(_tz.utc)
            expires_at = job.expires_at
            # Handle naive datetime from database by assuming UTC
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=_tz.utc)
            if now_utc > expires_at:
                raise HTTPException(status_code=410, detail="Download link has expired")

        # Validate signed URL if configured
        use_signed = str(os.getenv("CHATBOOKS_SIGNED_URLS", "false")).lower() in {"1", "true", "yes"}
        secret = os.getenv("CHATBOOKS_SIGNING_SECRET", "")
        if use_signed and secret:
            token = request.query_params.get("token")
            exp = request.query_params.get("exp")
            if not token or not exp:
                raise HTTPException(status_code=403, detail="Missing signature")
            try:
                exp_int = int(exp)
            except ValueError as e:
                logger.warning(f"Invalid exp parameter in signed URL: exp={exp!r}, error={e}")
                raise HTTPException(status_code=400, detail="Invalid exp") from e
            # Check exp against current time
            import time

            if time.time() > exp_int:
                raise HTTPException(status_code=410, detail="Signed URL expired")
            # Verify signature
            import hashlib
            import hmac

            # The owner is part of the signed message, so a token minted for one
            # account cannot be replayed by another even if it leaks.
            msg = f"{job_id}:{exp_int}:{job.user_id}".encode()
            expected = hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(expected, token):
                raise HTTPException(status_code=403, detail="Invalid signature")

        # Get secure file path from job
        if not job.output_path:
            raise HTTPException(status_code=404, detail="Export file not found")

        file_path = Path(job.output_path).resolve()

        # Additional path containment check - ensure file is in expected user directory
        # The file should be within the user's export directory
        expected_base = Path(service.export_dir).resolve()
        try:
            file_path.relative_to(expected_base)
        except ValueError:
            logger.warning(f"Path traversal attempt detected for user {user.id}")
            # Log security event via unified audit service
            try:
                context = AuditContext(
                    user_id=str(user.id),
                    endpoint="/chatbooks/download",
                    method="GET",
                    ip_address=request.client.host if request and hasattr(request, "client") else None,
                )
                await audit_service.log_event(
                    event_type=AuditEventType.SECURITY_VIOLATION,
                    context=context,
                    action="chatbook_download_path_traversal",
                    result="failure",
                    metadata={"job_id": job_id, "attempted_path": str(file_path)[:100]},
                )
            except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as audit_err:
                logger.warning(f"Failed to log audit event for path traversal: {audit_err}")
            raise HTTPException(status_code=403, detail="Access denied") from None

        # Verify file exists (containment already validated above)
        if not file_path.exists() or not file_path.is_file():
            raise HTTPException(status_code=404, detail="Export file no longer exists")

        # Get filename from path
        filename = file_path.name

        # Log successful download via unified audit service
        try:
            context = AuditContext(
                user_id=str(user.id),
                endpoint="/chatbooks/download",
                method="GET",
                ip_address=request.client.host if request and hasattr(request, "client") else None,
            )
            await audit_service.log_event(
                event_type=AuditEventType.DATA_EXPORT,
                context=context,
                resource_type="chatbook",
                resource_id=job_id,
                action="chatbook_download",
                metadata={"filename": filename, "file_size": file_path.stat().st_size},
            )
        except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as audit_err:
            logger.warning(f"Failed to log audit event for download: {audit_err}")

        headers = {
            "X-Content-Type-Options": "nosniff",
            "X-Download-Options": "noopen",
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Content-Disposition": content_disposition("attachment", filename, unicode_fallback="download"),
        }

        # Return file with security headers
        return FileResponse(
            path=str(file_path),
            filename=filename,
            media_type="application/zip",
            headers=headers,
        )

    except HTTPException:
        raise
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        logger.error("Failed to download chatbook")
        raise HTTPException(status_code=500, detail="An error occurred while downloading the file") from None


@router.post("/cleanup", response_model=CleanupExpiredExportsResponse)
async def cleanup_expired_exports(
    service: ChatbookService = Depends(get_chatbook_service),
    user: User = Depends(get_request_user),
    audit_service=Depends(get_audit_service_for_user),
):
    """
    Clean up expired export files.

    This endpoint removes export files that have passed their expiration date.

    Args:
        service: Chatbook service instance
        user: Current authenticated user

    Returns:
        CleanupExpiredExportsResponse with count of deleted files
    """
    try:
        deleted_count = service.cleanup_expired_exports()

        # Audit cleanup action for traceability
        try:
            context = AuditContext(
                user_id=str(user.id),
                endpoint="/chatbooks/cleanup",
                method="POST",
            )
            await audit_service.log_event(
                event_type=AuditEventType.DATA_DELETE,
                context=context,
                resource_type="chatbook_exports",
                action="chatbook_cleanup_expired_exports",
                metadata={"deleted_count": deleted_count},
            )
        except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as audit_err:
            logger.warning(f"Failed to log audit event for cleanup: {audit_err}")

        return CleanupExpiredExportsResponse(deleted_count=deleted_count)

    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        logger.error("Failed to clean up expired chatbook exports")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while cleaning up expired exports",
        ) from None


@router.delete("/export/jobs/{job_id}", response_model=CancelJobResponse)
async def cancel_export_job(
    job_id: str,
    request: Request,
    service: ChatbookService = Depends(get_chatbook_service),
    user: User = Depends(get_request_user),
    audit_service=Depends(get_audit_service_for_user),
):
    """
    Cancel an export job.

    Args:
        job_id: The export job ID to cancel
        request: FastAPI request object
        service: Chatbook service instance
        user: Current authenticated user

    Returns:
        CancelJobResponse with success status
    """
    try:
        ok = service.cancel_export_job(job_id)
        if not ok:
            raise HTTPException(status_code=400, detail="Cannot cancel completed or failed job")
        try:
            context = AuditContext(
                user_id=str(user.id),
                endpoint="/chatbooks/export/jobs/{job_id}",
                method="DELETE",
                ip_address=request.client.host if request and hasattr(request, "client") else None,
            )
            await audit_service.log_event(
                event_type=AuditEventType.DATA_DELETE,
                context=context,
                resource_type="chatbook_export_job",
                resource_id=job_id,
                action="chatbook_export_job_cancelled",
            )
        except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as audit_err:
            logger.warning(f"Failed to log audit event for export job cancellation: {audit_err}")
        return CancelJobResponse(
            success=True,
            message=f"Export job {job_id} cancelled",
            job_id=job_id,
        )

    except HTTPException:
        raise
    except JobError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        logger.error("Failed to cancel chatbook export job")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while cancelling the export job",
        ) from None


@router.delete("/import/jobs/{job_id}", response_model=CancelJobResponse)
async def cancel_import_job(
    job_id: str,
    request: Request,
    service: ChatbookService = Depends(get_chatbook_service),
    user: User = Depends(get_request_user),
    audit_service=Depends(get_audit_service_for_user),
):
    """
    Cancel an import job.

    Args:
        job_id: The import job ID to cancel
        request: FastAPI request object
        service: Chatbook service instance
        user: Current authenticated user

    Returns:
        CancelJobResponse with success status
    """
    try:
        ok = service.cancel_import_job(job_id)
        if not ok:
            raise HTTPException(status_code=400, detail="Cannot cancel completed or failed job")
        try:
            context = AuditContext(
                user_id=str(user.id),
                endpoint="/chatbooks/import/jobs/{job_id}",
                method="DELETE",
                ip_address=request.client.host if request and hasattr(request, "client") else None,
            )
            await audit_service.log_event(
                event_type=AuditEventType.DATA_DELETE,
                context=context,
                resource_type="chatbook_import_job",
                resource_id=job_id,
                action="chatbook_import_job_cancelled",
            )
        except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as audit_err:
            logger.warning(f"Failed to log audit event for import job cancellation: {audit_err}")
        return CancelJobResponse(
            success=True,
            message=f"Import job {job_id} cancelled",
            job_id=job_id,
        )

    except HTTPException:
        raise
    except JobError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except ConflictError as exc:
        raise map_db_error_to_http(exc) from exc
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        logger.error("Failed to cancel chatbook import job")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while cancelling the import job",
        ) from None


@router.delete("/jobs/finished", response_model=RemoveFinishedJobsResponse)
async def remove_finished_jobs(
    request: Request,
    service: ChatbookService = Depends(get_chatbook_service),
    user: User = Depends(get_request_user),
    audit_service=Depends(get_audit_service_for_user),
):
    """Remove all terminal Chatbook job history and saved export archives."""
    try:
        result = await asyncio.to_thread(service.delete_finished_jobs)
        export_jobs_removed = int(result.get("export_jobs_removed") or 0)
        import_jobs_removed = int(result.get("import_jobs_removed") or 0)
        total_removed = export_jobs_removed + import_jobs_removed
        try:
            context = AuditContext(
                user_id=str(user.id),
                endpoint="/chatbooks/jobs/finished",
                method="DELETE",
                ip_address=request.client.host if request and hasattr(request, "client") else None,
            )
            await audit_service.log_event(
                event_type=AuditEventType.DATA_DELETE,
                context=context,
                resource_type="chatbook_job_history",
                action="chatbook_finished_jobs_removed",
                metadata={
                    "export_jobs_removed": export_jobs_removed,
                    "import_jobs_removed": import_jobs_removed,
                },
            )
        except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as audit_err:
            logger.warning(f"Failed to log finished Chatbook job removal: {audit_err}")
        return RemoveFinishedJobsResponse(
            success=True,
            message=f"Removed {total_removed} finished Chatbook job records",
            export_jobs_removed=export_jobs_removed,
            import_jobs_removed=import_jobs_removed,
        )
    except JobError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        logger.error("Failed to remove finished Chatbook jobs")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while removing finished Chatbook jobs",
        ) from None


@router.delete("/export/jobs/{job_id}/remove", response_model=RemoveJobResponse)
async def remove_export_job(
    job_id: str,
    request: Request,
    service: ChatbookService = Depends(get_chatbook_service),
    user: User = Depends(get_request_user),
    audit_service=Depends(get_audit_service_for_user),
):
    """
    Remove a terminal export job.

    Completed, cancelled, failed, or expired export jobs can be removed.

    Args:
        job_id: The export job ID to remove
    """
    try:
        ok = service.delete_export_job(job_id)
        if not ok:
            raise HTTPException(status_code=400, detail="Only terminal export jobs can be removed")
        try:
            context = AuditContext(
                user_id=str(user.id),
                endpoint="/chatbooks/export/jobs/{job_id}/remove",
                method="DELETE",
                ip_address=request.client.host if request and hasattr(request, "client") else None,
            )
            await audit_service.log_event(
                event_type=AuditEventType.DATA_DELETE,
                context=context,
                resource_type="chatbook_export_job",
                resource_id=job_id,
                action="chatbook_export_job_removed",
            )
        except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as audit_err:
            logger.warning(f"Failed to log audit event for export job removal: {audit_err}")
        return RemoveJobResponse(
            success=True,
            message=f"Export job {job_id} removed",
            job_id=job_id,
        )
    except HTTPException:
        raise
    except JobError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        logger.error("Failed to remove chatbook export job")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while removing the export job",
        ) from None


@router.delete("/import/jobs/{job_id}/remove", response_model=RemoveJobResponse)
async def remove_import_job(
    job_id: str,
    request: Request,
    service: ChatbookService = Depends(get_chatbook_service),
    user: User = Depends(get_request_user),
    audit_service=Depends(get_audit_service_for_user),
):
    """
    Remove a terminal import job.

    Completed, cancelled, or failed import jobs can be removed.

    Args:
        job_id: The import job ID to remove
    """
    try:
        ok = service.delete_import_job(job_id)
        if not ok:
            raise HTTPException(status_code=400, detail="Only terminal import jobs can be removed")
        try:
            context = AuditContext(
                user_id=str(user.id),
                endpoint="/chatbooks/import/jobs/{job_id}/remove",
                method="DELETE",
                ip_address=request.client.host if request and hasattr(request, "client") else None,
            )
            await audit_service.log_event(
                event_type=AuditEventType.DATA_DELETE,
                context=context,
                resource_type="chatbook_import_job",
                resource_id=job_id,
                action="chatbook_import_job_removed",
            )
        except _CHATBOOKS_NONCRITICAL_EXCEPTIONS as audit_err:
            logger.warning(f"Failed to log audit event for import job removal: {audit_err}")
        return RemoveJobResponse(
            success=True,
            message=f"Import job {job_id} removed",
            job_id=job_id,
        )
    except HTTPException:
        raise
    except JobError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except _CHATBOOKS_NONCRITICAL_EXCEPTIONS:
        logger.error("Failed to remove chatbook import job")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while removing the import job",
        ) from None
