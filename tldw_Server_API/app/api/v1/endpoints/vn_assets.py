"""VN asset pack metadata endpoints."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import os
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from functools import partial, wraps
from pathlib import Path
from typing import Annotated, Any, ParamSpec, TypeVar

import aiofiles
import aiofiles.os
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile, status
from fastapi import Path as PathParam
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from loguru import logger
from pydantic import BaseModel, Field

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    User,
    get_request_user,
    rbac_rate_limit,
    require_expected_user_if_present,
)
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.schemas.vn_asset_schemas import (
    VNAssetBulkReviewRequest,
    VNAssetCleanupHistoryResponse,
    VNAssetCleanupRequest,
    VNAssetCleanupResponse,
    VNAssetGenerationPreflightResponse,
    VNAssetGenerationRequest,
    VNAssetGenerationStatusResponse,
    VNAssetItemResponse,
    VNAssetManifestResponse,
    VNAssetPackCreate,
    VNAssetPackResponse,
    VNAssetPackUpdate,
    VNAssetPromptPreviewRequest,
    VNAssetPromptPreviewResponse,
    VNAssetReadinessResponse,
    VNAssetReviewRequest,
    VNAssetSlotCreate,
    VNAssetSlotResponse,
    VNAssetSlotUpdate,
    VNAssetStarterMatricesResponse,
    VNAssetStorageOrphanReport,
    VNOperationsResponse,
    VNPackExportRequest,
    VNPackExportResponse,
    VNPackImportCommitRequest,
    VNPackImportCommitStartResponse,
    VNPackImportJobResponse,
    VNPackImportPreviewResponse,
    VNPackImportPreviewStartResponse,
    VNPackPortabilityJobResponse,
    VNStorageScanSource,
)
from tldw_Server_API.app.core.AuthNZ.database import await_cancellation_safe_cleanup
from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import AuthnzGeneratedFilesRepo
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.vn_asset_constants import DEFAULT_VN_ASSET_UPLOAD_MAX_BYTES
from tldw_Server_API.app.core.DB_Management.vn_asset_contracts import VNAssetApprovalFile
from tldw_Server_API.app.core.DB_Management.VNAssetPacks_DB import pack_worker_connection
from tldw_Server_API.app.core.exceptions import VNAssetApprovalConflict, VNAssetGenerationError
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Utils.path_utils import safe_join
from tldw_Server_API.app.core.VN_Assets.cleanup_audit import CleanupAudit, cleanup_audit_selection, cleanup_history
from tldw_Server_API.app.core.VN_Assets.cleanup_blockers import VNAssetCleanupBlockerProvider
from tldw_Server_API.app.core.VN_Assets.jobs import (
    VN_ASSETS_DOMAIN,
    VN_PACK_EXPORT_JOB_TYPE,
    VN_PACK_IMPORT_COMMIT_JOB_TYPE,
    VN_PACK_IMPORT_PREVIEW_JOB_TYPE,
    create_pack_export_job,
    create_pack_import_commit_job,
    create_pack_import_preview_job,
)
from tldw_Server_API.app.core.VN_Assets.matrix import expand_starter_matrix
from tldw_Server_API.app.core.VN_Assets.portability.archive import DEFAULT_MAX_ARCHIVE_SIZE_BYTES
from tldw_Server_API.app.core.VN_Assets.portability.bindings import destination_cast
from tldw_Server_API.app.core.VN_Assets.portability.constants import VNPACK_EXTENSION
from tldw_Server_API.app.core.VN_Assets.portability.recovery import ImportCleanupConflict, discard_import_checkpoint
from tldw_Server_API.app.core.VN_Assets.preflight import (
    generation_preflight,
    local_generation_workers_enabled,
    populate_preflight_storage,
)
from tldw_Server_API.app.core.VN_Assets.runtime_integrity import (
    VNAssetRuntimeIssue,
    VNAssetRuntimeReference,
    inspect_runtime_assets,
    manifest_runtime_references,
)
from tldw_Server_API.app.core.VN_Assets.service import VNAssetPackService
from tldw_Server_API.app.core.VN_Assets.storage import (
    VN_ASSET_CONTENT_NOT_FOUND,
    image_format_from_mime_type,
    resolve_registered_vn_asset_content,
)
from tldw_Server_API.app.core.VN_Assets.storage_diagnostics import storage_diagnostics
from tldw_Server_API.app.core.VN_Assets.storage_inventory import inspect_storage_orphans
from tldw_Server_API.app.core.VN_Assets.worker_diagnostics import worker_diagnostics
from tldw_Server_API.app.core.VN_Platform.errors import (
    ERROR_IDEMPOTENCY_KEY_CONFLICT,
    ERROR_POLICY_BLOCKED,
    vn_error_detail,
)
from tldw_Server_API.app.core.VN_Platform.idempotency import (
    canonical_multipart_payload_hash,
    canonical_payload_hash,
)
from tldw_Server_API.app.services.storage_quota_service import get_storage_service

router = APIRouter(
    prefix="/vn-assets", tags=["vn-assets"], dependencies=[Depends(require_expected_user_if_present)]
)
CONFLICT_ERROR_CODES = {
    "slot_already_exists",
    "slot_has_dependents",
    "slot_has_active_generation",
}
GENERATION_RECIPE_CONFLICTS = {
    "vn_asset_recipe_unavailable": "Original generation settings are unavailable. Start generation to use current settings.",
    "vn_asset_recipe_invalid": "Original generation settings cannot be read. Start generation to use current settings.",
    "vn_asset_recipe_slot_mismatch": "This slot was not in the selected batch. Refresh generation status and retry the failed slot.",
    "vn_asset_retry_source_unavailable": "No failed generation batch is available for Retry. Refresh generation status or start generation.",
    "vn_asset_retry_source_active": "Original generation work is still queued or running. Wait for it to finish, then refresh generation status before Retry.",
    "vn_asset_retry_override_conflict": "Retry uses the original settings. Use Regenerate or Start generation for changed settings.",
    "vn_asset_execution_recipe_invalid": "The original backend selection cannot be read. Start generation to use current settings.",
}
TERMINAL_JOB_STATUSES = {"completed", "failed", "cancelled", "quarantined"}
UPLOAD_CHUNK_SIZE_BYTES = 1024 * 1024


class VNAssetMatrixApplyRequest(BaseModel):
    """Request body for applying a starter matrix to a pack."""

    matrix_key: str = "starter"
    overrides: dict[str, Any] = Field(default_factory=dict)


def _job_manager() -> JobManager:
    return JobManager()


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _pack_worker(handler: Callable[_P, _R]) -> Callable[_P, _R]:
    """Release the SQLite connection in the FastAPI thread that ran this sync route."""

    @wraps(handler)
    def run(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        # FastAPI passes resolved dependencies by name.
        service = kwargs.get("service")
        if not isinstance(service, VNAssetPackService):
            return handler(*args, **kwargs)
        with pack_worker_connection(service.repo.db):
            return handler(*args, **kwargs)

    return run


def _service(
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
    jobs_manager: JobManager = Depends(_job_manager),
) -> VNAssetPackService:
    owner_user_id = current_user.id_int
    if owner_user_id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="invalid_user_id",
        )
    with pack_worker_connection(db):
        return VNAssetPackService(db, owner_user_id=owner_user_id, jobs_manager=jobs_manager)


async def _generated_files_repo() -> AuthnzGeneratedFilesRepo:
    storage_service = await get_storage_service()
    return await storage_service.get_generated_files_repo()


async def _storage_service() -> Any:
    return await get_storage_service()


async def _run_generation_operation(
    service: VNAssetPackService,
    operation: Callable[[], VNAssetGenerationStatusResponse],
) -> VNAssetGenerationStatusResponse:
    """Await complete submission work and transfer only materialized response data.

    Args:
        service: Initialized repository whose schema setup remains caller-owned.
        operation: Synchronous generation/retry/regeneration service operation;
            it finishes its transactions before returning a status response.

    Returns:
        The response reconstructed on the caller from a plain JSON-compatible dict.

    Raises:
        Native service errors unchanged unless caller cancellation was observed.
        Cancellation drains commit/rollback/owned close before propagation; a linked
        pending receipt remains available for normal recovery. Private-memory and
        active caller transactions retain the repository's owner-thread fallback,
        not a universally asynchronous database guarantee.
    """
    def materialize_response() -> dict[str, Any]:
        """Finish service work and serialize its response on the owning thread."""
        return operation().model_dump(mode="json")

    response = await service.repo.run_worker_replay_operation(materialize_response)
    return VNAssetGenerationStatusResponse.model_validate(response)


async def _run_generation_receipt_operation(
    service: VNAssetPackService,
    operation: Callable[[], BaseModel | None],
) -> VNAssetGenerationStatusResponse | None:
    """Await one complete generation receipt phase with owned resources.

    Args:
        service: Initialized repository; schema setup remains caller-owned.
        operation: Existing synchronous claim/recovery, completion or release
            helper, including its original HTTP mapping and acknowledgement seam.

    Returns:
        A caller-reconstructed replay response, or None for claim/write completion.
        The operation serializes any replay model on its owning thread; only a
        plain dict/None crosses the repository boundary.

    Raises:
        Native helper errors unchanged unless caller cancellation was observed.
        Cancellation drains the exact operation and owned close before propagation;
        it does not release a committed linked receipt. Private-memory and active
        caller transactions retain the synchronous owner-thread fallback, not a
        universally asynchronous database guarantee.
    """
    def materialize_receipt() -> dict[str, Any] | None:
        """Finish the existing helper and detach its response on the owning thread."""
        response = operation()
        return response.model_dump(mode="json") if response is not None else None

    response = await service.repo.run_worker_replay_operation(materialize_receipt)
    return VNAssetGenerationStatusResponse.model_validate(response) if response is not None else None


def _cleanup_blocker_provider(
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> VNAssetCleanupBlockerProvider:
    with pack_worker_connection(db):
        return VNAssetCleanupBlockerProvider(db)


def _handle_value_error(exc: ValueError) -> HTTPException:
    detail = str(exc) or "invalid_request"
    if detail == "idempotency_key_in_progress":
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=vn_error_detail(detail, "An identical VN operation is already in progress.", retryable=True),
        )
    if isinstance(exc, VNAssetApprovalConflict):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=vn_error_detail(
                detail, "The VN asset file changed during approval. Refresh the item and try again.",
                details={"item_id": exc.item_id}, retryable=True,
            ),
        )
    if detail in GENERATION_RECIPE_CONFLICTS:
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=vn_error_detail(detail, GENERATION_RECIPE_CONFLICTS[detail]),
        )
    if "not_found" in detail:
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail)
    if detail in CONFLICT_ERROR_CODES:
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=detail)
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)


def _idempotency_conflict(
    *,
    scope: str,
    resource_id: str,
) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail=vn_error_detail(
            ERROR_IDEMPOTENCY_KEY_CONFLICT,
            "Idempotency key was already used with a different payload.",
            details={"scope": scope, "resource_id": resource_id},
        ),
    )


def _require_idempotency_key(idempotency_key: str | None) -> str:
    if idempotency_key:
        return idempotency_key
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail=vn_error_detail(
            "idempotency_key_required",
            "idempotency_key is required for this mutating VN operation.",
        ),
    )


def _operation_idempotency_key(
    idempotency_key: str | None,
    legacy_request_id: str | None = None,
) -> str:
    return _require_idempotency_key(idempotency_key or legacy_request_id)


def _claim_or_replay_idempotency(
    service: VNAssetPackService,
    *,
    owner_user_id: int,
    scope: str,
    resource_id: str,
    idempotency_key: str | None,
    payload_hash: str,
    response_model: type[BaseModel],
    storage_token: str | None = None,
    generation_pack_id: int | None = None,
    jobs_manager: JobManager | None = None,
) -> BaseModel | None:
    """Validate a core receipt response and map domain failures to HTTP."""
    try:
        response = service.claim_or_replay_idempotency(
            owner_user_id=owner_user_id,
            scope=scope,
            resource_id=resource_id,
            idempotency_key=idempotency_key,
            payload_hash=payload_hash,
            storage_token=storage_token,
            generation_pack_id=generation_pack_id,
            jobs_manager=jobs_manager,
        )
    except ValueError as exc:
        if str(exc) == "idempotency_key_conflict":
            raise _idempotency_conflict(scope=scope, resource_id=resource_id) from exc
        if str(exc) == "idempotency_key_in_progress":
            raise _handle_value_error(exc) from exc
        if isinstance(exc, VNAssetGenerationError):
            raise _handle_value_error(exc) from exc
        raise
    return response_model.model_validate(response) if response is not None else None


def _record_idempotency_response(
    service: VNAssetPackService,
    *,
    owner_user_id: int,
    scope: str,
    resource_id: str,
    idempotency_key: str | None,
    payload_hash: str,
    response: BaseModel,
) -> None:
    """Serialize the validated HTTP response for core receipt persistence."""
    service.complete_idempotency_response(
        owner_user_id=owner_user_id,
        scope=scope,
        resource_id=resource_id,
        idempotency_key=idempotency_key,
        payload_hash=payload_hash,
        response=response.model_dump(mode="json"),
    )


def _release_idempotency_claim(
    service: VNAssetPackService,
    *,
    owner_user_id: int,
    scope: str,
    resource_id: str,
    idempotency_key: str | None,
    storage_token: str | None = None,
) -> None:
    if not idempotency_key:
        return
    service.repo.release_idempotency_claim(
        owner_user_id=owner_user_id,
        scope=scope,
        resource_id=resource_id,
        idempotency_key=idempotency_key,
        storage_token=storage_token,
    )


def _current_user_id(current_user: User) -> int:
    user_id = current_user.id_int
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="invalid_user_id",
        )
    return user_id


def _get_vn_asset_upload_max_bytes() -> int:
    raw_value = os.getenv("VN_ASSET_UPLOAD_MAX_BYTES")
    if raw_value is None:
        return DEFAULT_VN_ASSET_UPLOAD_MAX_BYTES
    try:
        max_bytes = int(raw_value)
    except ValueError:
        return DEFAULT_VN_ASSET_UPLOAD_MAX_BYTES
    return max_bytes if max_bytes > 0 else DEFAULT_VN_ASSET_UPLOAD_MAX_BYTES


def _json_field(row: dict[str, Any], key: str, default: Any) -> Any:
    value = row.get(key)
    if value in (None, ""):
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(str(value))
    except json.JSONDecodeError:
        return default


_PORTABILITY_JOB_REFERENCE_FIELDS = {
    VN_PACK_EXPORT_JOB_TYPE: "pack_id",
    VN_PACK_IMPORT_COMMIT_JOB_TYPE: "import_id",
    VN_PACK_IMPORT_PREVIEW_JOB_TYPE: "preview_id",
}


def _job_for_portability(
    jobs_manager: JobManager,
    job_id: str,
    job_type: str,
    reference_id: int,
    *,
    owner_user_id: int,
) -> dict[str, Any] | None:
    try:
        numeric_id = int(job_id)
    except (TypeError, ValueError):
        return None
    job = jobs_manager.get_job(numeric_id, owner_user_id=str(owner_user_id))
    if job is None or job.get("domain") != VN_ASSETS_DOMAIN or job.get("job_type") != job_type:
        return None
    payload = job.get("payload")
    if not isinstance(payload, dict) or payload.get(_PORTABILITY_JOB_REFERENCE_FIELDS[job_type]) != reference_id:
        return None
    return job


def _cancel_portability_job(jobs_manager: JobManager, job: dict[str, Any] | None, *, reason: str) -> bool:
    if not job or not job.get("uuid"):
        return False
    return jobs_manager.cancel_job(
        int(job["id"]),
        reason=reason,
        expected_uuid=str(job["uuid"]),
        expected_domain=VN_ASSETS_DOMAIN,
        expected_job_type=str(job["job_type"]),
    )


def _portability_export_or_404(
    service: VNAssetPackService,
    *,
    job_id: str,
    owner_user_id: int,
) -> dict[str, Any]:
    row = service.repo.get_portability_job_by_job_id(str(job_id), owner_user_id=owner_user_id)
    if row is None or row.get("operation") != "export":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="export_job_not_found")
    return row


def _portability_import_preview_or_404(
    service: VNAssetPackService,
    *,
    preview_id: int,
    owner_user_id: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    preview = service.repo.get_import_preview(preview_id, owner_user_id=owner_user_id)
    if preview is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="import_preview_not_found")
    portability_job = service.repo.get_portability_job_by_job_id(
        str(preview["job_id"]),
        owner_user_id=owner_user_id,
    )
    if portability_job is None or portability_job.get("operation") != "import_preview":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="import_preview_job_not_found")
    return preview, portability_job


def _portability_import_commit_or_404(
    service: VNAssetPackService,
    *,
    job_id: str,
    owner_user_id: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    portability_job = service.repo.get_portability_job_by_job_id(
        str(job_id),
        owner_user_id=owner_user_id,
    )
    if portability_job is None or portability_job.get("operation") != "import_commit":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="import_commit_job_not_found")
    import_id = portability_job.get("import_id")
    if import_id is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="import_journal_not_found")
    journal = service.repo.get_import_journal(int(import_id), owner_user_id=owner_user_id)
    if journal is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="import_journal_not_found")
    return journal, portability_job


def _compose_portability_response(
    service: VNAssetPackService,
    *,
    portability_job: dict[str, Any],
    job: dict[str, Any] | None,
    owner_user_id: int,
) -> VNPackPortabilityJobResponse:
    job_status = str((job or {}).get("status") or portability_job["status"])
    vn_status = str(portability_job["status"])
    if job_status in TERMINAL_JOB_STATUSES and vn_status not in TERMINAL_JOB_STATUSES:
        updated = service.repo.update_portability_job(
            str(portability_job["job_id"]),
            {"status": job_status},
            owner_user_id=owner_user_id,
        )
        if updated is not None:
            portability_job = updated
            vn_status = str(portability_job["status"])

    return VNPackPortabilityJobResponse(
        job_id=str(portability_job["job_id"]),
        portability_job_id=int(portability_job["id"]),
        operation=str(portability_job["operation"]),
        pack_id=portability_job.get("pack_id"),
        status=job_status,
        vn_status=vn_status,
        stage=str(portability_job["stage"]),
        progress=_json_field(portability_job, "progress_json", {}),
        warnings=_json_field(portability_job, "warnings_json", []),
        archive_sha256=portability_job.get("archive_sha256"),
        canonical_payload_fingerprint=portability_job.get("canonical_payload_fingerprint"),
        download_url=portability_job.get("download_url"),
        error_code=portability_job.get("error_code"),
        error_message=portability_job.get("error_message"),
        expires_at=portability_job.get("expires_at"),
    )


def _compose_import_preview_response(
    service: VNAssetPackService,
    *,
    preview: dict[str, Any],
    portability_job: dict[str, Any],
    job: dict[str, Any] | None,
    owner_user_id: int,
) -> VNPackImportPreviewResponse:
    job_status = str((job or {}).get("status") or portability_job["status"])
    preview_status = str(preview["status"])
    if job_status in TERMINAL_JOB_STATUSES:
        if str(portability_job["status"]) not in TERMINAL_JOB_STATUSES:
            updated_job = service.repo.update_portability_job(
                str(portability_job["job_id"]),
                {"status": job_status},
                owner_user_id=owner_user_id,
            )
            if updated_job is not None:
                portability_job = updated_job
        if preview_status not in TERMINAL_JOB_STATUSES | {"expired", "deleting", "deleted"}:
            updated_preview = service.repo.update_import_preview(
                int(preview["id"]),
                {"status": job_status},
                owner_user_id=owner_user_id,
            )
            if updated_preview is not None:
                preview = updated_preview
                preview_status = str(preview["status"])

    return VNPackImportPreviewResponse(
        preview_id=int(preview["id"]),
        job_id=str(preview["job_id"]),
        portability_job_id=int(portability_job["id"]),
        operation=str(portability_job["operation"]),
        status=job_status,
        vn_status=preview_status,
        stage=str(portability_job["stage"]),
        archive_sha256=preview.get("archive_sha256") or portability_job.get("archive_sha256"),
        canonical_payload_fingerprint=(
            preview.get("canonical_payload_fingerprint")
            or portability_job.get("canonical_payload_fingerprint")
        ),
        schema_version=preview.get("schema_version"),
        bundle_summary=_json_field(preview, "bundle_summary_json", {}),
        validation_warnings=_json_field(preview, "validation_warnings_json", []),
        conflicts=_json_field(preview, "conflicts_json", []),
        proposed_plan=_json_field(preview, "proposed_plan_json", {}),
        quota_estimate=_json_field(preview, "quota_estimate_json", {}),
        required_choices=_json_field(preview, "required_choices_json", []),
        error_code=portability_job.get("error_code"),
        error_message=portability_job.get("error_message"),
        expires_at=preview.get("expires_at") or portability_job.get("expires_at"),
    )


def _compose_import_commit_response(
    service: VNAssetPackService,
    *,
    journal: dict[str, Any],
    portability_job: dict[str, Any],
    job: dict[str, Any] | None,
    owner_user_id: int,
) -> VNPackImportJobResponse:
    job_status = str((job or {}).get("status") or portability_job["status"])
    journal_status = str(journal["status"])
    # A Jobs status alone cannot publish the owner database's import receipt.
    if job_status in TERMINAL_JOB_STATUSES and (job_status != "completed" or journal_status == "completed"):
        if str(portability_job["status"]) not in TERMINAL_JOB_STATUSES:
            updated_job = service.repo.update_portability_job(
                str(portability_job["job_id"]),
                {"status": job_status},
                owner_user_id=owner_user_id,
            )
            if updated_job is not None:
                portability_job = updated_job
        if journal_status not in TERMINAL_JOB_STATUSES:
            updated_journal = service.repo.update_import_journal(
                int(journal["id"]),
                {"status": job_status},
                owner_user_id=owner_user_id,
            )
            if updated_journal is not None:
                journal = updated_journal
                journal_status = str(journal["status"])

    records = _json_field(journal, "created_records_json", {})
    cleanup = _json_field(journal, "cleanup_status_json", {})
    interrupted = (
        job_status in {"failed", "cancelled", "quarantined"}
        and not journal.get("completed_at")
        and records.get("checkpoint_version") == 1
        and cleanup.get("status") not in {"completed", "discarded"}
    )
    return VNPackImportJobResponse(
        job_id=str(portability_job["job_id"]),
        portability_job_id=int(portability_job["id"]),
        operation=str(portability_job["operation"]),
        preview_id=int(journal["preview_id"]),
        import_id=int(journal["id"]),
        status=job_status,
        vn_status=journal_status,
        stage=str(journal.get("stage") or portability_job["stage"]),
        pack_id=journal.get("target_pack_id") or portability_job.get("pack_id"),
        id_maps=_json_field(journal, "id_maps_json", {}),
        created_records=records,
        cleanup_status=cleanup,
        warnings=_json_field(journal, "warnings_json", _json_field(portability_job, "warnings_json", [])),
        archive_sha256=journal.get("archive_sha256") or portability_job.get("archive_sha256"),
        canonical_payload_fingerprint=(
            journal.get("canonical_payload_fingerprint")
            or portability_job.get("canonical_payload_fingerprint")
        ),
        error_code="import_interrupted" if interrupted else journal.get("error_code") or portability_job.get("error_code"),
        error_message=(
            "The restore stopped with staged assets. Job redelivery can resume the restore, or you can discard its staged assets."
            if interrupted else journal.get("error_message") or portability_job.get("error_message")
        ),
        completed_at=journal.get("completed_at"),
    )


def _vn_pack_export_staging_root(owner_user_id: int) -> Path:
    configured = (os.getenv("VN_PACK_EXPORT_STAGING_ROOT") or "").strip()
    if configured:
        joined = safe_join(
            str(Path(configured).expanduser().resolve(strict=False)),
            str(owner_user_id),
            error_factory=lambda _exc: ValueError("VN export staging path escapes configured root"),
        )
        if joined is None:
            raise ValueError("VN export staging path escapes configured root")
        return Path(joined)
    return DatabasePaths.get_user_temp_outputs_dir(owner_user_id) / "vn_pack_exports"


def _vn_pack_import_preview_staging_root(owner_user_id: int) -> Path:
    configured = (os.getenv("VN_PACK_IMPORT_PREVIEW_STAGING_ROOT") or "").strip()
    if configured:
        joined = safe_join(
            str(Path(configured).expanduser().resolve(strict=False)),
            str(owner_user_id),
            error_factory=lambda _exc: ValueError("VN import-preview staging path escapes configured root"),
        )
        if joined is None:
            raise ValueError("VN import-preview staging path escapes configured root")
        return Path(joined)
    return DatabasePaths.get_user_temp_outputs_dir(owner_user_id) / "vn_pack_import_previews"


def _validated_export_archive_path(owner_user_id: int, archive_path: str | None) -> Path:
    if not archive_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="export_archive_not_found")
    root = _vn_pack_export_staging_root(owner_user_id).resolve()
    # lgtm[py/path-injection] persisted archive_path is accepted only after root containment and suffix checks.
    path = Path(archive_path).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="export_archive_outside_user_root") from exc
    if path.suffix != VNPACK_EXTENSION:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="invalid_export_archive_type")
    if not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="export_archive_not_found")
    return path


async def _save_import_preview_archive(archive: UploadFile, archive_path: Path) -> int:
    total_bytes = 0
    try:
        # lgtm[py/path-injection] archive_path is generated under the user's import-preview staging root.
        await aiofiles.os.makedirs(archive_path.parent, exist_ok=True)
        # lgtm[py/path-injection] archive_path is generated under the user's import-preview staging root.
        async with aiofiles.open(archive_path, "wb") as output:
            while True:
                chunk = await archive.read(UPLOAD_CHUNK_SIZE_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > DEFAULT_MAX_ARCHIVE_SIZE_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail="import_archive_too_large",
                    )
                await output.write(chunk)
    except Exception:
        await _remove_file_if_exists(archive_path)
        raise

    if total_bytes <= 0:
        await _remove_file_if_exists(archive_path)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="import_archive_empty")
    return total_bytes


async def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    # lgtm[py/path-injection] path is generated under the user's import-preview staging root.
    async with aiofiles.open(path, "rb") as input_file:
        while True:
            chunk = await input_file.read(UPLOAD_CHUNK_SIZE_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


async def _read_upload_file_with_limit(
    upload: UploadFile,
    *,
    max_bytes: int,
    empty_detail: str,
    too_large_detail: str,
) -> bytes:
    total_bytes = 0
    chunks: list[bytes] = []
    while True:
        chunk = await upload.read(UPLOAD_CHUNK_SIZE_BYTES)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=too_large_detail,
            )
        chunks.append(chunk)
    if total_bytes <= 0:
        raise ValueError(empty_detail)
    return b"".join(chunks)


async def _remove_file_if_exists(path: Path) -> None:
    try:
        # lgtm[py/path-injection] callers pass paths validated/generated under VN staging or storage roots.
        await aiofiles.os.remove(path)
    except FileNotFoundError:
        return


def _import_preview_expired(preview: dict[str, Any]) -> bool:
    expires_at = preview.get("expires_at")
    value = expires_at or preview.get("created_at")
    if not value:
        return False
    try:
        expiration = datetime.fromisoformat(str(value))
    except ValueError:
        return False
    if expiration.tzinfo is None:
        expiration = expiration.replace(tzinfo=timezone.utc)
    if expires_at is None:
        expiration += timedelta(days=7)
    return expiration <= datetime.now(timezone.utc)


def _import_preview_has_active_commit(
    service: VNAssetPackService, jobs_manager: JobManager, *, preview_id: int, owner_user_id: int,
) -> bool:
    for entry in service.repo.list_import_jobs_for_preview(preview_id, owner_user_id=owner_user_id):
        job_id = str(entry["job_id"])
        job = _job_for_portability(
            jobs_manager, job_id, VN_PACK_IMPORT_COMMIT_JOB_TYPE, int(entry["id"]), owner_user_id=owner_user_id,
        )
        if job and job["status"] not in TERMINAL_JOB_STATUSES:
            return True
        if job is None and not job_id.isdecimal() and entry["status"] not in TERMINAL_JOB_STATUSES:
            return True
    return False


def _owned_import_archive_path(archive_path: str, *, owner_user_id: int) -> Path:
    root = _vn_pack_import_preview_staging_root(owner_user_id).resolve()
    # lgtm[py/path-injection] The stored path must still resolve under the owner's staging root.
    path = Path(archive_path).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError("import_preview_archive_outside_user_root")
    return path


async def _expire_import_preview(
    service: VNAssetPackService, jobs_manager: JobManager, *, preview_id: int, owner_user_id: int,
) -> None:
    """Claim an idle expired preview before removing its owner-local staging file."""
    await service.repo.run_pack_operation(
        _remove_expired_preview, service, jobs_manager, preview_id=preview_id, owner_user_id=owner_user_id,
    )


def _remove_expired_preview(
    service: VNAssetPackService, jobs_manager: JobManager, *, preview_id: int, owner_user_id: int,
) -> None:
    """Keep the expiry claim, unlink and metadata update in one worker."""
    with service.repo.db.transaction():
        preview = service.repo.get_import_preview(preview_id, owner_user_id=owner_user_id)
        if not preview or preview["status"] in {"deleted", "deleting"} or not _import_preview_expired(preview):
            return
        if not preview["archive_path"]:
            return
        preview_job = _job_for_portability(
            jobs_manager, str(preview["job_id"]), VN_PACK_IMPORT_PREVIEW_JOB_TYPE, preview_id,
            owner_user_id=owner_user_id,
        )
        if preview_job and preview_job.get("status") not in TERMINAL_JOB_STATUSES:
            return
        if _import_preview_has_active_commit(service, jobs_manager, preview_id=preview_id, owner_user_id=owner_user_id):
            return
        try:
            path = _owned_import_archive_path(preview["archive_path"], owner_user_id=owner_user_id)
        except ValueError:
            return
        service.repo.update_import_preview(preview_id, {"status": "expired"}, owner_user_id=owner_user_id)
    path.unlink(missing_ok=True)
    service.repo.update_import_preview(preview_id, {"status": "expired", "archive_path": ""}, owner_user_id=owner_user_id)


def _content_not_found() -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=VN_ASSET_CONTENT_NOT_FOUND)


async def _touch_generated_file(files_repo: Any, file_id: int) -> None:
    update_accessed_at = getattr(files_repo, "update_accessed_at", None)
    if not callable(update_accessed_at):
        return
    result = update_accessed_at(file_id)
    if inspect.isawaitable(result):
        await result


async def _load_runtime_file_records(file_ids: list[int]) -> list[dict[str, Any]]:
    files_repo = await _generated_files_repo()
    return await files_repo.get_files_by_ids(file_ids)


def _runtime_file_records_loader() -> Callable[[list[int]], Awaitable[list[dict[str, Any]]]]:
    return _load_runtime_file_records


def _raise_runtime_asset_conflict(issues: list[VNAssetRuntimeIssue]) -> None:
    if issues:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=vn_error_detail(
                "vn_asset_runtime_integrity_failed",
                "Some VN assets are unavailable for runtime use. Check the affected items and try again.",
                details={"issues": issues},
            ),
        )


async def _validate_approval_assets(
    service: VNAssetPackService,
    pack_id: int,
    item_ids: list[int],
    *,
    load_file_records: Callable[[list[int]], Awaitable[list[dict[str, Any]]]] = _load_runtime_file_records,
) -> dict[int, VNAssetApprovalFile]:
    items = await service.repo.run_pack_operation(
        lambda: [service.get_item_for_pack(pack_id, item_id) for item_id in dict.fromkeys(item_ids)]
    )
    references = [VNAssetRuntimeReference(item.id, item.generated_file_id, item.mime_type) for item in items]
    issues = await inspect_runtime_assets(
        references, user_id=service.owner_user_id, load_file_records=load_file_records,
    )
    _raise_runtime_asset_conflict(issues)
    return {ref.item_id: (ref.file_id, ref.mime_type) for ref in references if ref.file_id is not None}


async def _item_file_response(
    *,
    pack_id: int,
    item_id: int,
    service: VNAssetPackService,
    current_user: User,
    files_repo: AuthnzGeneratedFilesRepo,
    require_image: bool = True,
) -> FileResponse:
    try:
        item = await service.repo.run_pack_operation(service.get_item_for_pack, pack_id, item_id)
    except ValueError as exc:
        raise _handle_value_error(exc) from exc

    if item.generated_file_id is None:
        raise _content_not_found()

    user_id = _current_user_id(current_user)
    file_record = await files_repo.get_file_by_id(item.generated_file_id)
    if not file_record:
        raise _content_not_found()

    try:
        full_path, media_type = await run_in_threadpool(
            resolve_registered_vn_asset_content, file_record, user_id=user_id, item_id=item_id, fallback_mime_type=item.mime_type,
            require_image=require_image,
        )
    except ValueError as exc:
        if str(exc) == ERROR_POLICY_BLOCKED:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=vn_error_detail(
                    ERROR_POLICY_BLOCKED,
                    "VN asset item content is blocked by policy.",
                    details={"pack_id": item.pack_id, "item_id": item.id},
                ),
            ) from exc
        raise _content_not_found() from exc

    await _touch_generated_file(files_repo, item.generated_file_id)

    raw_filename = file_record.get("original_filename") or file_record.get("filename") or f"vn_asset_item_{item_id}"
    filename = Path(str(raw_filename)).name
    # lgtm[py/path-injection] full_path is resolved by resolve_registered_vn_asset_content.
    return FileResponse(path=str(full_path), filename=filename, media_type=media_type)


async def _require_vn_operator(current_user: User = Depends(get_request_user)) -> None:
    """Protect global queue counts before opening storage or resolving pack data."""
    if not current_user.is_admin:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="vn_operator_required")


@router.get("/operations", dependencies=[Depends(_require_vn_operator)])
async def get_operations(
    service: VNAssetPackService = Depends(_service),
    files_repo: AuthnzGeneratedFilesRepo = Depends(_generated_files_repo),
) -> VNOperationsResponse:
    """Inspect shared queues and the signed-in operator's VN storage."""
    queues = await worker_diagnostics()
    storage = await storage_diagnostics(service, files_repo)
    return VNOperationsResponse(
        local_workers_enabled=local_generation_workers_enabled(), **queues, **storage,
    )


@router.post(
    "/packs",
    response_model=VNAssetPackResponse,
    status_code=status.HTTP_201_CREATED,
)
@_pack_worker
def create_pack(
    request: VNAssetPackCreate,
    service: VNAssetPackService = Depends(_service),
) -> VNAssetPackResponse:
    try:
        return service.create_pack(request)
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.get("/packs", response_model=list[VNAssetPackResponse])
@_pack_worker
def list_packs(
    service: VNAssetPackService = Depends(_service),
) -> list[VNAssetPackResponse]:
    return service.list_packs()


@router.get("/packs/{pack_id}", response_model=VNAssetPackResponse)
@_pack_worker
def get_pack(
    pack_id: int,
    service: VNAssetPackService = Depends(_service),
) -> VNAssetPackResponse:
    try:
        return service.get_pack(pack_id)
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.patch("/packs/{pack_id}", response_model=VNAssetPackResponse)
@_pack_worker
def update_pack(
    pack_id: int,
    request: VNAssetPackUpdate,
    service: VNAssetPackService = Depends(_service),
) -> VNAssetPackResponse:
    try:
        return service.update_pack(pack_id, request)
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.delete("/packs/{pack_id}", status_code=status.HTTP_204_NO_CONTENT)
@_pack_worker
def delete_pack(
    pack_id: int,
    service: VNAssetPackService = Depends(_service),
) -> Response:
    try:
        service.soft_delete_pack(pack_id)
    except ValueError as exc:
        raise _handle_value_error(exc) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/packs/{pack_id}/cleanup", response_model=VNAssetCleanupResponse)
async def cleanup_pack(
    pack_id: int,
    request: VNAssetCleanupRequest,
    service: VNAssetPackService = Depends(_service),
    files_repo: AuthnzGeneratedFilesRepo = Depends(_generated_files_repo),
    storage_service: Any = Depends(_storage_service),
    blocker_provider: Any | None = Depends(_cleanup_blocker_provider),
) -> VNAssetCleanupResponse:
    if request.retention_only and not request.dry_run:
        raise _handle_value_error(ValueError("retention_preview_requires_dry_run"))

    scope = "vn_asset_cleanup"
    resource_id = f"pack:{pack_id}"
    idempotency_key = None
    storage_token = uuid.uuid4().hex
    if not request.dry_run:
        idempotency_key = _require_idempotency_key(request.idempotency_key)
        payload_hash = canonical_payload_hash(
            {
                "pack_id": pack_id,
                # Retention previews never write a receipt. Keep old cleanup request identities.
                "request": request.model_dump(mode="json", exclude={"idempotency_key", "retention_only"}),
            }
        )
        replay = await service.repo.run_pack_operation(
            _claim_or_replay_idempotency, service,
            owner_user_id=service.owner_user_id,
            scope=scope,
            resource_id=resource_id,
            idempotency_key=idempotency_key,
            payload_hash=payload_hash,
            response_model=VNAssetCleanupResponse,
            storage_token=storage_token,
        )
        if replay is not None:
            return replay

    try:
        audit = None
        if idempotency_key is not None:
            receipt = await service.repo.run_pack_operation(
                service.repo.get_idempotency_record,
                owner_user_id=service.owner_user_id,
                scope=scope,
                resource_id=resource_id,
                idempotency_key=idempotency_key,
            )
            if receipt is None:
                raise RuntimeError("cleanup_audit_claim_not_found")
            if receipt["storage_token"] != storage_token:
                raise ValueError("idempotency_key_in_progress")
            audit = CleanupAudit(
                repo=service.repo,
                owner_user_id=service.owner_user_id,
                pack_id=pack_id,
                audit_id=int(receipt["id"]),
                selection=cleanup_audit_selection(request),
                storage_token=storage_token,
                progress=json.loads(receipt["storage_progress_json"] or "{}"),
                prior_snapshot=json.loads(receipt["response_json"]),
            )
        response = await service.cleanup_pack(
            pack_id,
            request,
            files_repo=files_repo,
            unregister_generated_file=storage_service.unregister_generated_file,
            blocker_provider=blocker_provider,
            audit=audit,
        )
        if audit is not None:
            await audit.save(response, None, complete=True)
    except Exception as exc:
        await service.repo.run_pack_operation(
            _release_idempotency_claim, service,
            owner_user_id=service.owner_user_id,
            scope=scope,
            resource_id=resource_id,
            idempotency_key=idempotency_key,
            storage_token=storage_token,
        )
        if isinstance(exc, ValueError):
            raise _handle_value_error(exc) from exc
        raise
    return response


@router.get(
    "/packs/{pack_id}/cleanup/history",
    response_model=VNAssetCleanupHistoryResponse,
    dependencies=[Depends(get_request_user), Depends(rbac_rate_limit("vn_assets.cleanup_history", per_user=True))],
)
@_pack_worker
def get_cleanup_history(
    pack_id: Annotated[int, PathParam(ge=1, le=2**63 - 1)],
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    before_id: Annotated[int | None, Query(ge=1, le=2**63 - 1)] = None,
    service: VNAssetPackService = Depends(_service),
) -> VNAssetCleanupHistoryResponse:
    """List the authenticated owner's confirmed cleanup attempts for a pack."""
    try:
        return cleanup_history(
            service.repo, owner_user_id=service.owner_user_id, pack_id=pack_id,
            before_id=before_id, limit=limit,
        )
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.get(
    "/storage/orphans",
    response_model=VNAssetStorageOrphanReport,
    dependencies=[Depends(rbac_rate_limit("vn_assets.preflight", per_user=True))],
)
async def get_storage_orphans(
    source: VNStorageScanSource = "registrations",
    offset: int = Query(default=0, ge=0, le=2_147_483_647),
    limit: int = Query(default=50, ge=1, le=100),
    service: VNAssetPackService = Depends(_service),
    files_repo: AuthnzGeneratedFilesRepo = Depends(_generated_files_repo),
    blocker_provider: VNAssetCleanupBlockerProvider = Depends(_cleanup_blocker_provider),
) -> VNAssetStorageOrphanReport:
    """Inspect owner-local VN storage without deleting files or changing metadata."""
    try:
        return await inspect_storage_orphans(
            service.repo, files_repo, blocker_provider, owner_user_id=service.owner_user_id,
            source=source, offset=offset, limit=limit, jobs_manager=service.jobs_manager,
        )
    except OSError as exc:
        logger.warning("VN storage scan unavailable for user {} ({})", service.owner_user_id, type(exc).__name__)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="vn_storage_scan_unavailable") from exc


@router.post(
    "/packs/{pack_id}/export",
    response_model=VNPackExportResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(rbac_rate_limit("vn_assets.export"))],
)
@_pack_worker
def start_pack_export(
    pack_id: int,
    request: VNPackExportRequest | None = None,
    service: VNAssetPackService = Depends(_service),
    current_user: User = Depends(get_request_user),
    jobs_manager: JobManager = Depends(_job_manager),
) -> VNPackExportResponse:
    owner_user_id = _current_user_id(current_user)
    export_request = request or VNPackExportRequest()
    idempotency_key = export_request.idempotency_key or export_request.request_id
    options = export_request.model_dump(exclude={"idempotency_key", "request_id"})
    payload_hash = canonical_payload_hash({"pack_id": pack_id, "options": options})
    if idempotency_key:
        replay = _claim_or_replay_idempotency(
            service,
            owner_user_id=owner_user_id,
            scope="vn_asset_export",
            resource_id=f"pack:{pack_id}",
            idempotency_key=idempotency_key,
            payload_hash=payload_hash,
            response_model=VNPackExportResponse,
        )
        if replay is not None:
            return replay
    try:
        try:
            if service.get_pack(pack_id).cast and export_request.include_character_payload:
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="vn_cast_character_payload_unsupported")
        except ValueError as exc:
            raise _handle_value_error(exc) from exc
        idempotency_key = _require_idempotency_key(idempotency_key)
        request_id = export_request.request_id or idempotency_key
        job = create_pack_export_job(
            jobs_manager,
            pack_id=pack_id,
            portability_job_id=0,
            request_id=request_id,
            user_id=owner_user_id,
            options=options,
        )
        job_id = str(job["id"])
        portability_job = service.repo.get_portability_job_by_job_id(job_id, owner_user_id=owner_user_id)
        if portability_job is None:
            portability_job = service.repo.create_portability_job(
                owner_user_id=owner_user_id,
                job_id=job_id,
                operation="export",
                status=str(job.get("status") or "queued"),
                stage="queued",
                pack_id=pack_id,
                progress={"request_id": request_id},
            )
        response = _compose_portability_response(
            service,
            portability_job=portability_job,
            job=job,
            owner_user_id=owner_user_id,
        )
        queued_response = VNPackExportResponse(
            job_id=response.job_id,
            portability_job_id=response.portability_job_id,
            operation=response.operation,
            pack_id=response.pack_id,
            status=response.status,
            stage=response.stage,
            download_url=response.download_url,
        )
    except Exception:
        _release_idempotency_claim(
            service,
            owner_user_id=owner_user_id,
            scope="vn_asset_export",
            resource_id=f"pack:{pack_id}",
            idempotency_key=idempotency_key,
        )
        raise
    _record_idempotency_response(
        service,
        owner_user_id=owner_user_id,
        scope="vn_asset_export",
        resource_id=f"pack:{pack_id}",
        idempotency_key=idempotency_key,
        payload_hash=payload_hash,
        response=queued_response,
    )
    return queued_response


@router.get(
    "/portability/exports/{job_id}",
    response_model=VNPackPortabilityJobResponse,
)
@_pack_worker
def get_pack_export_status(
    job_id: str,
    service: VNAssetPackService = Depends(_service),
    current_user: User = Depends(get_request_user),
    jobs_manager: JobManager = Depends(_job_manager),
) -> VNPackPortabilityJobResponse:
    owner_user_id = _current_user_id(current_user)
    portability_job = _portability_export_or_404(
        service,
        job_id=job_id,
        owner_user_id=owner_user_id,
    )
    job = _job_for_portability(
        jobs_manager, job_id, VN_PACK_EXPORT_JOB_TYPE, int(portability_job["pack_id"]), owner_user_id=owner_user_id,
    )
    return _compose_portability_response(
        service,
        portability_job=portability_job,
        job=job,
        owner_user_id=owner_user_id,
    )


@router.get("/portability/exports/{job_id}/download")
@_pack_worker
def download_pack_export(
    job_id: str,
    service: VNAssetPackService = Depends(_service),
    current_user: User = Depends(get_request_user),
    jobs_manager: JobManager = Depends(_job_manager),
) -> FileResponse:
    owner_user_id = _current_user_id(current_user)
    portability_job = _portability_export_or_404(
        service,
        job_id=job_id,
        owner_user_id=owner_user_id,
    )
    response = _compose_portability_response(
        service,
        portability_job=portability_job,
        job=_job_for_portability(
            jobs_manager, job_id, VN_PACK_EXPORT_JOB_TYPE, int(portability_job["pack_id"]), owner_user_id=owner_user_id,
        ),
        owner_user_id=owner_user_id,
    )
    if response.status != "completed":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="export_not_completed")

    archive_path = _validated_export_archive_path(owner_user_id, portability_job.get("archive_path"))
    # lgtm[py/path-injection] archive_path is validated under the user's export staging root.
    return FileResponse(
        path=str(archive_path),
        filename=archive_path.name,
        media_type="application/zip",
    )


@router.post(
    "/portability/exports/{job_id}/cancel",
    response_model=VNPackPortabilityJobResponse,
)
@_pack_worker
def cancel_pack_export(
    job_id: str,
    service: VNAssetPackService = Depends(_service),
    current_user: User = Depends(get_request_user),
    jobs_manager: JobManager = Depends(_job_manager),
) -> VNPackPortabilityJobResponse:
    owner_user_id = _current_user_id(current_user)
    portability_job = _portability_export_or_404(
        service,
        job_id=job_id,
        owner_user_id=owner_user_id,
    )
    reference_id = int(portability_job["pack_id"])
    job = _job_for_portability(
        jobs_manager, job_id, VN_PACK_EXPORT_JOB_TYPE, reference_id, owner_user_id=owner_user_id,
    )
    if not _cancel_portability_job(jobs_manager, job, reason="vn_pack_export_cancel_requested"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="export_job_not_found")

    updated = service.repo.update_portability_job(
        job_id,
        {"status": "cancelled", "stage": "cancelled"},
        owner_user_id=owner_user_id,
    )
    return _compose_portability_response(
        service,
        portability_job=updated or portability_job,
        job=_job_for_portability(
            jobs_manager, job_id, VN_PACK_EXPORT_JOB_TYPE, reference_id, owner_user_id=owner_user_id,
        ),
        owner_user_id=owner_user_id,
    )


@router.post(
    "/import/previews",
    response_model=VNPackImportPreviewStartResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(rbac_rate_limit("vn_assets.import"))],
)
async def start_pack_import_preview(
    archive: UploadFile = File(...),
    idempotency_key: str | None = Form(None, min_length=1, max_length=160),
    request_id: str | None = Form(None, min_length=1, max_length=160),
    service: VNAssetPackService = Depends(_service),
    current_user: User = Depends(get_request_user),
    jobs_manager: JobManager = Depends(_job_manager),
) -> VNPackImportPreviewStartResponse:
    owner_user_id = _current_user_id(current_user)
    operation_idempotency_key = _operation_idempotency_key(idempotency_key, request_id)
    operation_request_id = request_id or operation_idempotency_key
    expired_previews = await service.repo.run_pack_operation(
        service.repo.list_expired_import_previews, owner_user_id=owner_user_id,
    )
    for expired in expired_previews:
        try:
            await _expire_import_preview(service, jobs_manager, preview_id=int(expired["id"]), owner_user_id=owner_user_id)
        except OSError as exc:
            logger.warning("Expired VN preview {} could not be removed ({})", expired["id"], type(exc).__name__)
    archive_path = await run_in_threadpool(_new_preview_archive_path, owner_user_id)
    handed_off = False

    def submit_preview() -> VNPackImportPreviewStartResponse:
        """Transfer archive ownership before the queue can publish a job."""
        nonlocal handed_off
        handed_off = True
        return _queue_import_preview(
            service, jobs_manager, owner_user_id=owner_user_id,
            operation_request_id=operation_request_id, operation_idempotency_key=operation_idempotency_key,
            archive_path=archive_path, uploaded_bytes=uploaded_bytes, payload_hash=payload_hash,
        )

    try:
        uploaded_bytes = await _save_import_preview_archive(archive, archive_path)
        archive_sha256 = await _file_sha256(archive_path)
        payload_hash = canonical_multipart_payload_hash(
            {},
            file_sha256=archive_sha256,
            file_size=uploaded_bytes,
            filename=archive.filename,
            content_type=archive.content_type,
        )
        return await service.repo.run_pack_operation(submit_preview)
    except asyncio.CancelledError:
        if not handed_off:
            await await_cancellation_safe_cleanup(_remove_file_if_exists(archive_path))
        raise


def _new_preview_archive_path(owner_user_id: int) -> Path:
    """Resolve an archive target in the owner's staging directory."""
    archive_token = uuid.uuid4().hex
    archive_root = _vn_pack_import_preview_staging_root(owner_user_id)
    archive_path_str = safe_join(
        # lgtm[py/path-injection]: archive_root is a per-user import-preview staging root.
        str(archive_root.resolve(strict=False)),
        f"{archive_token}{VNPACK_EXTENSION}",
        error_factory=lambda _exc: HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="invalid_archive_path"),
    )
    if archive_path_str is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="invalid_archive_path")
    return Path(archive_path_str)


def _queue_import_preview(
    service: VNAssetPackService, jobs_manager: JobManager, *, owner_user_id: int,
    operation_request_id: str, operation_idempotency_key: str, archive_path: Path,
    uploaded_bytes: int, payload_hash: str,
) -> VNPackImportPreviewStartResponse:
    """Keep the receipt, queue admission and disposal of duplicate archives together."""
    try:
        replay = _claim_or_replay_idempotency(
            service,
            owner_user_id=owner_user_id,
            scope="vn_asset_import_preview",
            resource_id="import_preview",
            idempotency_key=operation_idempotency_key,
            payload_hash=payload_hash,
            response_model=VNPackImportPreviewStartResponse,
        )
    except HTTPException:
        archive_path.unlink(missing_ok=True)
        raise
    if replay is not None:
        archive_path.unlink(missing_ok=True)
        return replay

    try:
        preview = service.repo.create_import_preview(
            owner_user_id=owner_user_id,
            job_id=f"pending:{operation_request_id}",
            status="queued",
            archive_path=str(archive_path),
            expires_at=(datetime.now(timezone.utc) + timedelta(days=7)).isoformat(),
        )
        job = create_pack_import_preview_job(
            jobs_manager,
            preview_id=int(preview["id"]),
            archive_path=str(archive_path),
            request_id=operation_request_id,
            user_id=owner_user_id,
        )
        job_id = str(job["id"])
        preview = service.repo.update_import_preview(
            int(preview["id"]),
            {"job_id": job_id, "status": str(job.get("status") or "queued")},
            owner_user_id=owner_user_id,
        ) or preview
        portability_job = service.repo.create_portability_job(
            owner_user_id=owner_user_id,
            job_id=job_id,
            operation="import_preview",
            status=str(job.get("status") or "queued"),
            stage="queued",
            preview_id=int(preview["id"]),
            archive_path=str(archive_path),
            progress={"request_id": operation_request_id, "uploaded_bytes": uploaded_bytes},
        )

        queued_response = VNPackImportPreviewStartResponse(
            job_id=job_id,
            portability_job_id=int(portability_job["id"]),
            operation=str(portability_job["operation"]),
            preview_id=int(preview["id"]),
            status=str(job.get("status") or portability_job["status"]),
            stage=str(portability_job["stage"]),
        )
    except Exception:
        _release_idempotency_claim(
            service,
            owner_user_id=owner_user_id,
            scope="vn_asset_import_preview",
            resource_id="import_preview",
            idempotency_key=operation_idempotency_key,
        )
        archive_path.unlink(missing_ok=True)
        raise
    _record_idempotency_response(
        service,
        owner_user_id=owner_user_id,
        scope="vn_asset_import_preview",
        resource_id="import_preview",
        idempotency_key=operation_idempotency_key,
        payload_hash=payload_hash,
        response=queued_response,
    )
    return queued_response


@router.get(
    "/import/previews/{preview_id}",
    response_model=VNPackImportPreviewResponse,
)
@_pack_worker
def get_pack_import_preview(
    preview_id: int,
    service: VNAssetPackService = Depends(_service),
    current_user: User = Depends(get_request_user),
    jobs_manager: JobManager = Depends(_job_manager),
) -> VNPackImportPreviewResponse:
    owner_user_id = _current_user_id(current_user)
    preview, portability_job = _portability_import_preview_or_404(
        service,
        preview_id=preview_id,
        owner_user_id=owner_user_id,
    )
    return _compose_import_preview_response(
        service,
        preview=preview,
        portability_job=portability_job,
        job=_job_for_portability(
            jobs_manager, str(preview["job_id"]), VN_PACK_IMPORT_PREVIEW_JOB_TYPE, preview_id,
            owner_user_id=owner_user_id,
        ),
        owner_user_id=owner_user_id,
    )


@router.post(
    "/import/previews/{preview_id}/cancel",
    response_model=VNPackImportPreviewResponse,
)
@_pack_worker
def cancel_pack_import_preview(
    preview_id: int,
    service: VNAssetPackService = Depends(_service),
    current_user: User = Depends(get_request_user),
    jobs_manager: JobManager = Depends(_job_manager),
) -> VNPackImportPreviewResponse:
    owner_user_id = _current_user_id(current_user)
    preview, portability_job = _portability_import_preview_or_404(
        service,
        preview_id=preview_id,
        owner_user_id=owner_user_id,
    )
    job_id = str(preview["job_id"])
    job = _job_for_portability(
        jobs_manager, job_id, VN_PACK_IMPORT_PREVIEW_JOB_TYPE, preview_id, owner_user_id=owner_user_id,
    )
    if not _cancel_portability_job(jobs_manager, job, reason="vn_pack_import_preview_cancel_requested"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="import_preview_job_not_found")

    updated_preview = service.repo.update_import_preview(
        preview_id,
        {"status": "cancelled"},
        owner_user_id=owner_user_id,
    )
    updated_job = service.repo.update_portability_job(
        job_id,
        {"status": "cancelled", "stage": "cancelled"},
        owner_user_id=owner_user_id,
    )
    return _compose_import_preview_response(
        service,
        preview=updated_preview or preview,
        portability_job=updated_job or portability_job,
        job=_job_for_portability(
            jobs_manager, job_id, VN_PACK_IMPORT_PREVIEW_JOB_TYPE, preview_id, owner_user_id=owner_user_id,
        ),
        owner_user_id=owner_user_id,
    )


@router.delete("/import/previews/{preview_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_pack_import_preview(
    preview_id: int,
    service: VNAssetPackService = Depends(_service),
    current_user: User = Depends(get_request_user),
    jobs_manager: JobManager = Depends(_job_manager),
) -> Response:
    owner_user_id = _current_user_id(current_user)

    def claim_deletion() -> tuple[Path, str] | None:
        """Fence new restore admission before removing the archive."""
        with service.repo.db.transaction():
            preview, portability_job = _portability_import_preview_or_404(
                service, preview_id=preview_id, owner_user_id=owner_user_id,
            )
            if preview["status"] == "deleted" or (preview["status"] == "expired" and not preview["archive_path"]):
                return None
            job_id = str(preview["job_id"])
            validation_job = _job_for_portability(
                jobs_manager, job_id, VN_PACK_IMPORT_PREVIEW_JOB_TYPE, preview_id, owner_user_id=owner_user_id,
            )
            if preview["status"] == "processing" or (validation_job or {}).get("status") == "processing":
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="import_preview_processing")
            if _import_preview_has_active_commit(service, jobs_manager, preview_id=preview_id, owner_user_id=owner_user_id):
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="import_preview_has_active_import")
            try:
                path = _owned_import_archive_path(str(preview["archive_path"]), owner_user_id=owner_user_id)
            except (OSError, ValueError) as exc:
                raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="import_preview_archive_outside_user_root") from exc
            # Fence new restore admission before unlinking. A failed unlink can be retried.
            service.repo.update_import_preview(preview_id, {"status": "deleting"}, owner_user_id=owner_user_id)
        _cancel_portability_job(jobs_manager, validation_job, reason="vn_pack_import_preview_delete_requested")
        return path, str(portability_job["job_id"])

    def mark_deleted(job_id: str) -> None:
        service.repo.update_import_preview(
            preview_id,
            {"status": "deleted"},
            owner_user_id=owner_user_id,
        )
        service.repo.update_portability_job(
            job_id,
            {"status": "cancelled", "stage": "deleted"},
            owner_user_id=owner_user_id,
        )

    claimed = await service.repo.run_pack_operation(claim_deletion)
    if claimed is not None:
        path, job_id = claimed
        await _remove_file_if_exists(path)
        await service.repo.run_pack_operation(mark_deleted, job_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/import/commit",
    response_model=VNPackImportCommitStartResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(rbac_rate_limit("vn_assets.import"))],
)
@_pack_worker
def start_pack_import_commit(
    request: VNPackImportCommitRequest,
    service: VNAssetPackService = Depends(_service),
    current_user: User = Depends(get_request_user),
    jobs_manager: JobManager = Depends(_job_manager),
) -> VNPackImportCommitStartResponse:
    owner_user_id = _current_user_id(current_user)
    resource_id = f"preview:{request.preview_id}"
    idempotency_key = request.idempotency_key or request.request_id
    payload = request.model_dump(mode="json", exclude={"idempotency_key", "request_id"})
    if request.target_guest_character_id is None:
        # Preserve hashes for v1 receipts issued before two-actor support.
        payload.pop("target_guest_character_id")
    payload_hash = canonical_payload_hash({"preview_id": request.preview_id, "request": payload})
    if idempotency_key:
        replay = _claim_or_replay_idempotency(
            service,
            owner_user_id=owner_user_id,
            scope="vn_asset_import_commit",
            resource_id=resource_id,
            idempotency_key=idempotency_key,
            payload_hash=payload_hash,
            response_model=VNPackImportCommitStartResponse,
        )
        if replay is not None:
            return replay
    journal = None
    try:
        if request.target_mode == "update_existing":
            if request.target_pack_id is None:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="target_pack_required")
            try:
                if service.get_pack(int(request.target_pack_id)).cast:
                    raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="vn_cast_requires_v2_archive")
            except ValueError as exc:
                raise _handle_value_error(exc) from exc
        if request.character_action == "fail_import":
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="primary_character_unresolved")
        if request.character_action == "link_existing_character":
            if request.target_character_id is None:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="target_character_required")
            if service.repo.get_character(int(request.target_character_id)) is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="target_character_not_found")

        # Staged archive deletion and new restore admission serialize on this database.
        with service.repo.db.transaction():
            preview = service.repo.get_import_preview(request.preview_id, owner_user_id=owner_user_id)
            if preview is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="import_preview_not_found")
            if preview["status"] == "expired" or (
                preview["status"] == "completed" and _import_preview_expired(preview)
            ):
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="import_preview_expired")
            if preview["status"] != "completed":
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="import_preview_not_completed")
            idempotency_key = _require_idempotency_key(idempotency_key)
            request_id = request.request_id or idempotency_key
            try:
                destination_cast(
                    service.repo, version=preview.get("schema_version"), mode=request.target_mode,
                    action=request.character_action, lead=request.target_character_id,
                    guest=request.target_guest_character_id, target_pack_id=request.target_pack_id,
                )
            except ValueError as exc:
                code = 404 if str(exc) == "target_character_not_found" else 400
                raise HTTPException(status_code=code, detail=str(exc)) from exc
            journal = service.repo.create_import_journal(
                owner_user_id=owner_user_id,
                preview_id=request.preview_id,
                job_id=f"pending:{request_id}",
                status="queued",
                stage="queued",
                trust_mode=request.trust_mode,
                target_mode=request.target_mode,
                archive_path=preview.get("archive_path"),
                archive_sha256=preview.get("archive_sha256"),
                canonical_payload_fingerprint=preview.get("canonical_payload_fingerprint"),
                created_records={"writes_started": False},
            )
        job = create_pack_import_commit_job(
            jobs_manager,
            import_id=int(journal["id"]),
            preview_id=request.preview_id,
            request_id=request_id,
            user_id=owner_user_id,
            trust_mode=request.trust_mode,
            target_mode=request.target_mode,
            character_action=request.character_action,
            target_character_id=request.target_character_id,
            target_guest_character_id=request.target_guest_character_id,
            target_pack_id=request.target_pack_id,
            conflict_decisions=request.conflict_decisions,
        )
        job_id = str(job["id"])
        # A runnable binding and its replay receipt commit together in the owner database.
        with service.repo.db.transaction():
            service.repo.update_import_journal(
                int(journal["id"]),
                {"job_id": job_id, "status": str(job.get("status") or "queued")},
                owner_user_id=owner_user_id,
            )
            portability_job = service.repo.create_portability_job(
                owner_user_id=owner_user_id,
                job_id=job_id,
                operation="import_commit",
                status=str(job.get("status") or "queued"),
                stage="queued",
                preview_id=request.preview_id,
                import_id=int(journal["id"]),
                archive_path=preview.get("archive_path"),
                archive_sha256=preview.get("archive_sha256"),
                canonical_payload_fingerprint=preview.get("canonical_payload_fingerprint"),
                progress={"request_id": request_id},
            )
            queued_response = VNPackImportCommitStartResponse(
                job_id=job_id,
                portability_job_id=int(portability_job["id"]),
                operation=str(portability_job["operation"]),
                preview_id=request.preview_id,
                import_id=int(journal["id"]),
                status=str(job.get("status") or portability_job["status"]),
                stage=str(portability_job["stage"]),
            )
            _record_idempotency_response(
                service,
                owner_user_id=owner_user_id,
                scope="vn_asset_import_commit",
                resource_id=resource_id,
                idempotency_key=idempotency_key,
                payload_hash=payload_hash,
                response=queued_response,
            )
    except Exception as exc:
        if journal is not None:
            service.repo.update_import_journal(
                int(journal["id"]),
                {
                    "status": "failed",
                    "stage": "failed",
                    "error_code": "import_job_create_failed",
                    "error_message": str(exc),
                },
                owner_user_id=owner_user_id,
            )
        _release_idempotency_claim(
            service,
            owner_user_id=owner_user_id,
            scope="vn_asset_import_commit",
            resource_id=resource_id,
            idempotency_key=idempotency_key,
        )
        if isinstance(exc, ValueError) and str(exc) == "import_preview_unavailable":
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="import_preview_not_completed") from exc
        raise
    return queued_response


@router.get(
    "/portability/imports/{job_id}",
    response_model=VNPackImportJobResponse,
)
@_pack_worker
def get_pack_import_commit_status(
    job_id: str,
    service: VNAssetPackService = Depends(_service),
    current_user: User = Depends(get_request_user),
    jobs_manager: JobManager = Depends(_job_manager),
) -> VNPackImportJobResponse:
    owner_user_id = _current_user_id(current_user)
    journal, portability_job = _portability_import_commit_or_404(
        service,
        job_id=job_id,
        owner_user_id=owner_user_id,
    )
    job = _job_for_portability(
        jobs_manager, job_id, VN_PACK_IMPORT_COMMIT_JOB_TYPE, int(journal["id"]), owner_user_id=owner_user_id,
    )
    if (
        job is None
        and job_id.isdecimal()
        and not journal.get("completed_at")
        and str(portability_job["status"]) not in TERMINAL_JOB_STATUSES
        and _json_field(journal, "created_records_json", {}).get("checkpoint_version") == 1
    ):
        job = {"status": "failed"}
    return _compose_import_commit_response(
        service,
        journal=journal,
        portability_job=portability_job,
        job=job,
        owner_user_id=owner_user_id,
    )


@router.post(
    "/portability/imports/{job_id}/cancel",
    response_model=VNPackImportJobResponse,
)
@_pack_worker
def cancel_pack_import_commit(
    job_id: str,
    service: VNAssetPackService = Depends(_service),
    current_user: User = Depends(get_request_user),
    jobs_manager: JobManager = Depends(_job_manager),
) -> VNPackImportJobResponse:
    owner_user_id = _current_user_id(current_user)
    journal, portability_job = _portability_import_commit_or_404(
        service,
        job_id=job_id,
        owner_user_id=owner_user_id,
    )
    import_id = int(journal["id"])
    job = _job_for_portability(
        jobs_manager, job_id, VN_PACK_IMPORT_COMMIT_JOB_TYPE, import_id, owner_user_id=owner_user_id,
    )
    if not _cancel_portability_job(jobs_manager, job, reason="vn_pack_import_commit_cancel_requested"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="import_commit_job_not_found")

    updated_journal = service.repo.update_import_journal(
        import_id,
        {"status": "cancelled", "stage": "cancelled"},
        owner_user_id=owner_user_id,
    )
    updated_job = service.repo.update_portability_job(
        job_id,
        {"status": "cancelled", "stage": "cancelled"},
        owner_user_id=owner_user_id,
    )
    return _compose_import_commit_response(
        service,
        journal=updated_journal or journal,
        portability_job=updated_job or portability_job,
        job=_job_for_portability(
            jobs_manager, job_id, VN_PACK_IMPORT_COMMIT_JOB_TYPE, import_id, owner_user_id=owner_user_id,
        ),
        owner_user_id=owner_user_id,
    )


@router.post(
    "/portability/imports/{import_id}/cleanup",
    response_model=VNPackImportJobResponse,
)
async def cleanup_pack_import_commit(
    import_id: int,
    service: VNAssetPackService = Depends(_service),
    current_user: User = Depends(get_request_user),
    jobs_manager: JobManager = Depends(_job_manager),
) -> VNPackImportJobResponse:
    owner_user_id = _current_user_id(current_user)

    def load_failed_import() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
        """Check the owner and terminal failure before discarding a checkpoint."""
        journal = service.repo.get_import_journal(import_id, owner_user_id=owner_user_id)
        if journal is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="import_journal_not_found")
        portability_job = service.repo.get_portability_job_by_job_id(
            str(journal["job_id"]),
            owner_user_id=owner_user_id,
        )
        if portability_job is None or portability_job.get("operation") != "import_commit" or portability_job["import_id"] != import_id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="import_commit_job_not_found")
        job = _job_for_portability(
            jobs_manager, str(journal["job_id"]), VN_PACK_IMPORT_COMMIT_JOB_TYPE, import_id,
            owner_user_id=owner_user_id,
        )
        if job is not None and job.get("status") not in {"failed", "cancelled", "quarantined"}:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="import_cleanup_requires_terminal_failure")
        # A bound numeric job that is absent from the owner's active Jobs table cannot hold a live lease.
        if job is None and not str(journal["job_id"]).isdecimal():
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="import_cleanup_requires_terminal_failure")
        return journal, portability_job, job

    journal, portability_job, job = await service.repo.run_pack_operation(load_failed_import)
    records = _json_field(journal, "created_records_json", {})
    try:
        await discard_import_checkpoint(
            service.repo, import_id=import_id, owner_user_id=owner_user_id, abandoned=True,
            storage=await _storage_service() if records.get("checkpoint_version") == 1 else None,
        )
    except ImportCleanupConflict as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    refreshed = await service.repo.run_pack_operation(
        service.repo.get_import_journal, import_id, owner_user_id=owner_user_id,
    )
    journal = refreshed or journal
    try:
        await _expire_import_preview(
            service, jobs_manager, preview_id=int(journal["preview_id"]), owner_user_id=owner_user_id,
        )
    except OSError as exc:
        logger.warning("Expired VN preview {} could not be removed ({})", journal["preview_id"], type(exc).__name__)
    effective_job = (
        job
        if job is not None
        else ({"status": "failed"} if str(portability_job["status"]) not in TERMINAL_JOB_STATUSES else None)
    )
    return await service.repo.run_pack_operation(
        _compose_import_commit_response, service,
        journal=journal,
        portability_job=portability_job,
        job=effective_job,
        owner_user_id=owner_user_id,
    )


@router.get(
    "/starter-matrices",
    response_model=VNAssetStarterMatricesResponse,
    dependencies=[Depends(get_request_user)],
)
async def list_starter_matrices() -> VNAssetStarterMatricesResponse:
    slots = expand_starter_matrix(primary_character_id=1, variant_count=1)
    return VNAssetStarterMatricesResponse(
        matrices=[
            {
                "key": "starter",
                "title": "Starter",
                "slot_count": len(slots),
                "planned_output_count": sum(slot.variant_count for slot in slots),
                "asset_types": sorted({slot.asset_type for slot in slots}),
            }
        ]
    )


@router.post("/packs/{pack_id}/matrix/apply", response_model=list[VNAssetSlotResponse])
@_pack_worker
def apply_matrix(
    pack_id: int,
    request: VNAssetMatrixApplyRequest,
    service: VNAssetPackService = Depends(_service),
) -> list[VNAssetSlotResponse]:
    try:
        return service.apply_matrix(pack_id, request.matrix_key, request.overrides)
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.get("/packs/{pack_id}/slots", response_model=list[VNAssetSlotResponse])
@_pack_worker
def list_slots(
    pack_id: int,
    service: VNAssetPackService = Depends(_service),
) -> list[VNAssetSlotResponse]:
    try:
        return service.list_slots(pack_id)
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.post(
    "/packs/{pack_id}/slots",
    response_model=VNAssetSlotResponse,
    status_code=status.HTTP_201_CREATED,
)
@_pack_worker
def create_slot(
    pack_id: int,
    request: VNAssetSlotCreate,
    service: VNAssetPackService = Depends(_service),
) -> VNAssetSlotResponse:
    try:
        return service.create_slot(pack_id, request)
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.patch("/packs/{pack_id}/slots/{slot_id}", response_model=VNAssetSlotResponse)
@_pack_worker
def update_slot(
    pack_id: int,
    slot_id: int,
    request: VNAssetSlotUpdate,
    service: VNAssetPackService = Depends(_service),
) -> VNAssetSlotResponse:
    try:
        return service.update_slot_for_pack(pack_id, slot_id, request)
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.delete("/packs/{pack_id}/slots/{slot_id}", status_code=status.HTTP_204_NO_CONTENT)
@_pack_worker
def delete_slot(
    pack_id: int,
    slot_id: int,
    service: VNAssetPackService = Depends(_service),
) -> Response:
    try:
        service.delete_slot(pack_id, slot_id)
    except ValueError as exc:
        raise _handle_value_error(exc) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/packs/{pack_id}/items", response_model=list[VNAssetItemResponse])
@_pack_worker
def list_items(
    pack_id: int,
    service: VNAssetPackService = Depends(_service),
) -> list[VNAssetItemResponse]:
    try:
        return service.list_items(pack_id)
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.patch("/packs/{pack_id}/items/{item_id}/review", response_model=VNAssetItemResponse)
async def review_item(
    pack_id: int,
    item_id: int,
    request: VNAssetReviewRequest,
    service: VNAssetPackService = Depends(_service),
    load_file_records: Callable[[list[int]], Awaitable[list[dict[str, Any]]]] = Depends(
        _runtime_file_records_loader
    ),
) -> VNAssetItemResponse:
    try:
        verified_file = None
        if request.review_status == "approved":
            verified_file = (
                await _validate_approval_assets(
                    service, pack_id, [item_id], load_file_records=load_file_records
                )
            )[item_id]
        return await service.repo.run_pack_operation(
            service.review_item_for_pack, pack_id, item_id, request, verified_file=verified_file,
        )
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.get(
    "/packs/{pack_id}/items/{item_id}/content",
    response_class=FileResponse,
    responses={
        200: {
            "description": "VN asset item content.",
            "content": {
                "image/jpeg": {},
                "image/png": {},
                "image/webp": {},
                "application/octet-stream": {},
            },
        },
    },
)
async def get_item_content(
    pack_id: int,
    item_id: int,
    service: VNAssetPackService = Depends(_service),
    current_user: User = Depends(get_request_user),
    files_repo: AuthnzGeneratedFilesRepo = Depends(_generated_files_repo),
) -> FileResponse:
    return await _item_file_response(
        pack_id=pack_id,
        item_id=item_id,
        service=service,
        current_user=current_user,
        files_repo=files_repo,
        require_image=False,
    )


@router.get(
    "/packs/{pack_id}/items/{item_id}/preview",
    response_class=FileResponse,
    responses={
        200: {
            "description": "VN asset item preview content.",
            "content": {
                "image/jpeg": {},
                "image/png": {},
                "image/webp": {},
            },
        },
    },
)
async def get_item_preview(
    pack_id: int,
    item_id: int,
    service: VNAssetPackService = Depends(_service),
    current_user: User = Depends(get_request_user),
    files_repo: AuthnzGeneratedFilesRepo = Depends(_generated_files_repo),
) -> FileResponse:
    return await _item_file_response(
        pack_id=pack_id,
        item_id=item_id,
        service=service,
        current_user=current_user,
        files_repo=files_repo,
        require_image=True,
    )


@router.post("/packs/{pack_id}/items/bulk-review", response_model=list[VNAssetItemResponse])
async def bulk_review_items(
    pack_id: int,
    request: VNAssetBulkReviewRequest,
    service: VNAssetPackService = Depends(_service),
    load_file_records: Callable[[list[int]], Awaitable[list[dict[str, Any]]]] = Depends(
        _runtime_file_records_loader
    ),
) -> list[VNAssetItemResponse]:
    try:
        verified_files = None
        if request.review_status == "approved":
            verified_files = await _validate_approval_assets(
                service, pack_id, request.item_ids, load_file_records=load_file_records
            )
        return await service.repo.run_pack_operation(
            service.bulk_review_items_for_pack, pack_id, request, verified_files=verified_files,
        )
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.post(
    "/packs/{pack_id}/items/upload",
    response_model=VNAssetItemResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rbac_rate_limit("vn_assets.upload"))],
)
async def upload_item(
    pack_id: int,
    slot_id: int = Form(...),
    file: UploadFile = File(...),
    variant_index: int = Form(0),
    parent_item_id: int | None = Form(None, gt=0),
    sprite_cutout: bool = Form(False),
    idempotency_key: str | None = Form(None, min_length=1, max_length=160),
    service: VNAssetPackService = Depends(_service),
) -> VNAssetItemResponse:
    try:
        idempotency_key = _require_idempotency_key(idempotency_key)
        mime_type = file.content_type or "application/octet-stream"
        image_format_from_mime_type(mime_type)
        image_bytes = await _read_upload_file_with_limit(
            file,
            max_bytes=_get_vn_asset_upload_max_bytes(),
            empty_detail="vn_asset_upload_empty",
            too_large_detail="vn_asset_upload_too_large",
        )
    except ValueError as exc:
        raise _handle_value_error(exc) from exc

    payload_hash = canonical_multipart_payload_hash(
        {
            "pack_id": pack_id,
            "slot_id": slot_id,
            "variant_index": variant_index,
            **({"parent_item_id": parent_item_id} if parent_item_id is not None else {}),
            **({"sprite_cutout": True} if sprite_cutout else {}),
        },
        file_sha256=await run_in_threadpool(lambda: hashlib.sha256(image_bytes).hexdigest()),
        file_size=len(image_bytes),
        filename=file.filename,
        content_type=mime_type,
    )

    storage_token = uuid.uuid4().hex
    claimed = False

    def claim_upload() -> BaseModel | None:
        """Remember whether this request owns a claim if cancelled during the write."""
        nonlocal claimed
        replay = _claim_or_replay_idempotency(
            service,
            owner_user_id=service.owner_user_id,
            scope="vn_asset_item_upload",
            resource_id=f"pack:{pack_id}:slot:{slot_id}",
            idempotency_key=idempotency_key,
            payload_hash=payload_hash,
            response_model=VNAssetItemResponse,
            storage_token=storage_token,
        )
        claimed = replay is None
        return replay

    try:
        replay = await service.repo.run_pack_operation(claim_upload)
    except asyncio.CancelledError:
        # An unstarted or competing upload has no receipt to release.
        if claimed:
            await await_cancellation_safe_cleanup(service.repo.run_pack_operation(
                _release_idempotency_claim, service,
                owner_user_id=service.owner_user_id,
                scope="vn_asset_item_upload",
                resource_id=f"pack:{pack_id}:slot:{slot_id}",
                idempotency_key=idempotency_key,
                storage_token=storage_token,
            ))
        raise
    if replay is not None:
        return replay

    # A disconnected client can retry with the same key. Finish the receipt
    # even when cancellation arrives during item reservation or attachment.
    completed: VNAssetItemResponse = await await_cancellation_safe_cleanup(
        _persist_upload(
            service, pack_id=pack_id, slot_id=slot_id, variant_index=variant_index,
            image_bytes=image_bytes, mime_type=mime_type, idempotency_key=idempotency_key,
            storage_token=storage_token, parent_item_id=parent_item_id, sprite_cutout=sprite_cutout,
        )
    )
    return completed


async def _persist_upload(
    service: VNAssetPackService, *, pack_id: int, slot_id: int, variant_index: int,
    image_bytes: bytes, mime_type: str, idempotency_key: str,
    storage_token: str, parent_item_id: int | None, sprite_cutout: bool,
) -> VNAssetItemResponse:
    """Own an admitted upload through registration and receipt completion."""
    try:
        return await service.upload_item(
            pack_id,
            slot_id=slot_id,
            image_bytes=image_bytes,
            mime_type=mime_type,
            variant_index=variant_index,
            storage_token=storage_token,
            parent_item_id=parent_item_id,
            sprite_cutout=sprite_cutout,
        )
    except Exception as exc:
        if isinstance(exc, VNAssetGenerationError) and exc.code == "vn_asset_storage_handoff_retryable":
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=vn_error_detail(exc.code, "Retry this upload with the same idempotency key.", retryable=True),
            ) from exc
        await service.repo.run_pack_operation(
            _release_idempotency_claim, service,
            owner_user_id=service.owner_user_id,
            scope="vn_asset_item_upload",
            resource_id=f"pack:{pack_id}:slot:{slot_id}",
            idempotency_key=idempotency_key,
            storage_token=storage_token,
        )
        if isinstance(exc, ValueError):
            raise _handle_value_error(exc) from exc
        raise


@router.post("/packs/{pack_id}/items/{item_id}/preferred", response_model=VNAssetItemResponse)
@_pack_worker
def set_preferred_item(
    pack_id: int,
    item_id: int,
    service: VNAssetPackService = Depends(_service),
) -> VNAssetItemResponse:
    try:
        return service.set_preferred_item(pack_id, item_id)
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.get("/packs/{pack_id}/manifest", response_model=VNAssetManifestResponse)
async def get_manifest(
    pack_id: int,
    service: VNAssetPackService = Depends(_service),
    load_file_records: Callable[[list[int]], Awaitable[list[dict[str, Any]]]] = Depends(
        _runtime_file_records_loader
    ),
) -> VNAssetManifestResponse:
    try:
        manifest = await service.repo.run_pack_operation(service.build_manifest, pack_id)
    except ValueError as exc:
        raise _handle_value_error(exc) from exc
    issues = await inspect_runtime_assets(
        manifest_runtime_references(manifest.assets),
        user_id=service.owner_user_id,
        load_file_records=load_file_records,
    )
    _raise_runtime_asset_conflict(issues)
    return manifest


@router.get(
    "/packs/{pack_id}/generation/preflight",
    response_model=VNAssetGenerationPreflightResponse,
    dependencies=[Depends(get_request_user), Depends(rbac_rate_limit("vn_assets.preflight", per_user=True))],
)
async def get_generation_preflight(
    pack_id: int,
    service: VNAssetPackService = Depends(_service),
) -> VNAssetGenerationPreflightResponse:
    """Return owner-scoped configuration and storage estimates for generation."""

    def read_pack_data() -> tuple[VNAssetGenerationPreflightResponse, list[VNAssetItemResponse]]:
        pack = service.get_pack(pack_id)
        slots = service.list_slots(pack_id)
        return generation_preflight(pack, slots), service.list_items(pack_id)

    try:
        preflight, items = await service.repo.run_pack_operation(read_pack_data)
    except ValueError as exc:
        raise _handle_value_error(exc) from exc

    return await populate_preflight_storage(
        preflight,
        items,
        owner_user_id=service.owner_user_id,
        pack_id=pack_id,
    )


@router.get("/packs/{pack_id}/readiness", response_model=VNAssetReadinessResponse)
async def get_readiness(
    pack_id: int,
    service: VNAssetPackService = Depends(_service),
    load_file_records: Callable[[list[int]], Awaitable[list[dict[str, Any]]]] = Depends(
        _runtime_file_records_loader
    ),
) -> VNAssetReadinessResponse:
    try:
        return await service.get_runtime_readiness(pack_id, load_file_records=load_file_records)
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.post("/packs/{pack_id}/prompt-preview", response_model=VNAssetPromptPreviewResponse)
@_pack_worker
def prompt_preview(
    pack_id: int,
    request: VNAssetPromptPreviewRequest,
    service: VNAssetPackService = Depends(_service),
) -> VNAssetPromptPreviewResponse:
    try:
        return service.preview_prompt(pack_id, request)
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.post(
    "/packs/{pack_id}/generate",
    response_model=VNAssetGenerationStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(rbac_rate_limit("vn_assets.generate"))],
)
async def start_generation(
    pack_id: int,
    request: VNAssetGenerationRequest | None = None,
    service: VNAssetPackService = Depends(_service),
    current_user: User = Depends(get_request_user),
    jobs_manager: JobManager = Depends(_job_manager),
) -> VNAssetGenerationStatusResponse:
    generation_request = request or VNAssetGenerationRequest()
    idempotency_key = _require_idempotency_key(generation_request.idempotency_key)
    owner_user_id = _current_user_id(current_user)
    payload_hash = canonical_payload_hash(
        {
            "pack_id": pack_id,
            "request": generation_request.model_dump(mode="json", exclude={"idempotency_key"}),
        }
    )
    receipt = {
        "scope": "vn_asset_generate",
        "resource_id": f"pack:{pack_id}",
        "idempotency_key": idempotency_key,
        "payload_hash": payload_hash,
    }
    replay = await _run_generation_receipt_operation(service, partial(
        _claim_or_replay_idempotency,
        service,
        owner_user_id=owner_user_id,
        **receipt,
        response_model=VNAssetGenerationStatusResponse,
        generation_pack_id=pack_id,
        jobs_manager=jobs_manager,
    ))
    if replay is not None:
        return replay
    try:
        response = await _run_generation_operation(service, partial(
            service.start_generation,
            pack_id,
            generation_request,
            user_id=owner_user_id,
            jobs_manager=jobs_manager,
            idempotency_receipt=receipt,
        ))
    except ValueError as exc:
        await _run_generation_receipt_operation(service, partial(
            _release_idempotency_claim,
            service,
            owner_user_id=owner_user_id,
            scope="vn_asset_generate",
            resource_id=f"pack:{pack_id}",
            idempotency_key=idempotency_key,
        ))
        raise _handle_value_error(exc) from exc
    except Exception:
        await _run_generation_receipt_operation(service, partial(
            _release_idempotency_claim,
            service,
            owner_user_id=owner_user_id,
            scope="vn_asset_generate",
            resource_id=f"pack:{pack_id}",
            idempotency_key=idempotency_key,
        ))
        raise
    await _run_generation_receipt_operation(service, partial(
        _record_idempotency_response,
        service,
        owner_user_id=owner_user_id,
        scope="vn_asset_generate",
        resource_id=f"pack:{pack_id}",
        idempotency_key=idempotency_key,
        payload_hash=payload_hash,
        response=response,
    ))
    return response


@router.get("/packs/{pack_id}/generation", response_model=VNAssetGenerationStatusResponse)
@_pack_worker
def get_generation_status(
    pack_id: int,
    service: VNAssetPackService = Depends(_service),
) -> VNAssetGenerationStatusResponse:
    try:
        return service.get_generation_status(pack_id)
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.post("/packs/{pack_id}/generation/cancel", response_model=VNAssetGenerationStatusResponse)
@_pack_worker
def cancel_generation(
    pack_id: int,
    service: VNAssetPackService = Depends(_service),
) -> VNAssetGenerationStatusResponse:
    try:
        return service.cancel_generation(pack_id)
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.post(
    "/packs/{pack_id}/slots/{slot_id}/retry",
    response_model=VNAssetGenerationStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(rbac_rate_limit("vn_assets.generate"))],
)
async def retry_slot_generation(
    pack_id: int,
    slot_id: int,
    request: VNAssetGenerationRequest | None = None,
    service: VNAssetPackService = Depends(_service),
    current_user: User = Depends(get_request_user),
    jobs_manager: JobManager = Depends(_job_manager),
) -> VNAssetGenerationStatusResponse:
    generation_request = request or VNAssetGenerationRequest()
    idempotency_key = _require_idempotency_key(generation_request.idempotency_key)
    owner_user_id = _current_user_id(current_user)
    payload_hash = canonical_payload_hash(
        {
            "pack_id": pack_id,
            "slot_id": slot_id,
            "request": generation_request.model_dump(mode="json", exclude={"idempotency_key"}),
        }
    )
    receipt = {
        "scope": "vn_asset_slot_retry",
        "resource_id": f"pack:{pack_id}:slot:{slot_id}",
        "idempotency_key": idempotency_key,
        "payload_hash": payload_hash,
    }
    replay = await _run_generation_receipt_operation(service, partial(
        _claim_or_replay_idempotency,
        service,
        owner_user_id=owner_user_id,
        **receipt,
        response_model=VNAssetGenerationStatusResponse,
        generation_pack_id=pack_id,
        jobs_manager=jobs_manager,
    ))
    if replay is not None:
        return replay
    try:
        response = await _run_generation_operation(service, partial(
            service.retry_slot,
            pack_id,
            slot_id,
            generation_request,
            user_id=owner_user_id,
            jobs_manager=jobs_manager,
            idempotency_receipt=receipt,
        ))
    except ValueError as exc:
        await _run_generation_receipt_operation(service, partial(
            _release_idempotency_claim,
            service,
            owner_user_id=owner_user_id,
            scope="vn_asset_slot_retry",
            resource_id=f"pack:{pack_id}:slot:{slot_id}",
            idempotency_key=idempotency_key,
        ))
        raise _handle_value_error(exc) from exc
    except Exception:
        await _run_generation_receipt_operation(service, partial(
            _release_idempotency_claim,
            service,
            owner_user_id=owner_user_id,
            scope="vn_asset_slot_retry",
            resource_id=f"pack:{pack_id}:slot:{slot_id}",
            idempotency_key=idempotency_key,
        ))
        raise
    await _run_generation_receipt_operation(service, partial(
        _record_idempotency_response,
        service,
        owner_user_id=owner_user_id,
        scope="vn_asset_slot_retry",
        resource_id=f"pack:{pack_id}:slot:{slot_id}",
        idempotency_key=idempotency_key,
        payload_hash=payload_hash,
        response=response,
    ))
    return response


@router.post(
    "/packs/{pack_id}/items/{item_id}/regenerate",
    response_model=VNAssetGenerationStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def regenerate_item(
    pack_id: int,
    item_id: int,
    request: VNAssetGenerationRequest | None = None,
    service: VNAssetPackService = Depends(_service),
    current_user: User = Depends(get_request_user),
    jobs_manager: JobManager = Depends(_job_manager),
) -> VNAssetGenerationStatusResponse:
    generation_request = request or VNAssetGenerationRequest()
    idempotency_key = _require_idempotency_key(generation_request.idempotency_key)
    owner_user_id = _current_user_id(current_user)
    payload_hash = canonical_payload_hash(
        {
            "pack_id": pack_id,
            "item_id": item_id,
            "request": generation_request.model_dump(mode="json", exclude={"idempotency_key"}),
        }
    )
    receipt = {
        "scope": "vn_asset_item_regenerate",
        "resource_id": f"pack:{pack_id}:item:{item_id}",
        "idempotency_key": idempotency_key,
        "payload_hash": payload_hash,
    }
    replay = await _run_generation_receipt_operation(service, partial(
        _claim_or_replay_idempotency,
        service,
        owner_user_id=owner_user_id,
        **receipt,
        response_model=VNAssetGenerationStatusResponse,
        generation_pack_id=pack_id,
        jobs_manager=jobs_manager,
    ))
    if replay is not None:
        return replay
    try:
        response = await _run_generation_operation(service, partial(
            service.regenerate_item,
            pack_id,
            item_id,
            generation_request,
            user_id=owner_user_id,
            jobs_manager=jobs_manager,
            idempotency_receipt=receipt,
        ))
    except ValueError as exc:
        await _run_generation_receipt_operation(service, partial(
            _release_idempotency_claim,
            service,
            owner_user_id=owner_user_id,
            scope="vn_asset_item_regenerate",
            resource_id=f"pack:{pack_id}:item:{item_id}",
            idempotency_key=idempotency_key,
        ))
        raise _handle_value_error(exc) from exc
    except Exception:
        await _run_generation_receipt_operation(service, partial(
            _release_idempotency_claim,
            service,
            owner_user_id=owner_user_id,
            scope="vn_asset_item_regenerate",
            resource_id=f"pack:{pack_id}:item:{item_id}",
            idempotency_key=idempotency_key,
        ))
        raise
    await _run_generation_receipt_operation(service, partial(
        _record_idempotency_response,
        service,
        owner_user_id=owner_user_id,
        scope="vn_asset_item_regenerate",
        resource_id=f"pack:{pack_id}:item:{item_id}",
        idempotency_key=idempotency_key,
        payload_hash=payload_hash,
        response=response,
    ))
    return response
