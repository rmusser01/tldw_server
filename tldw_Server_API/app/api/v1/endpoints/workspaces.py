"""Workspace lifecycle CRUD endpoints."""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
from collections.abc import Callable, Coroutine
from datetime import datetime, timezone
from pathlib import Path, PurePath, PureWindowsPath
from typing import Any
from urllib.parse import quote

from fastapi import (
    APIRouter,
    Depends,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
    WebSocketException,
    status,
)
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from loguru import logger
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders
from starlette.types import Message, Receive, Scope, Send

import tldw_Server_API.app.api.v1.API_Deps.jobs_deps as _jobs_deps
import tldw_Server_API.app.core.Sharing.workspace_deletion_hook as _workspace_deletion_hook
import tldw_Server_API.app.core.Workspaces.service_capabilities as _service_capabilities
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    User,
    get_auth_principal,
    get_request_user,
    rbac_rate_limit,
    require_api_key_scope,
    require_expected_user,
    require_expected_user_if_present,
    require_permissions,
)
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import try_get_media_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.notes_recovery import NotesPublicationRoute
from tldw_Server_API.app.api.v1.API_Deps.Prompts_DB_Deps import try_get_prompts_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.Watchlists_DB_Deps import try_get_watchlists_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.Workflows_DB_Deps import try_get_workflows_db_for_user
from tldw_Server_API.app.api.v1.schemas.research_workspace_outputs import (
    ResearchWorkspaceOutputStatusResponse,
    ResearchWorkspaceOutputSubmitRequest,
    ResearchWorkspaceOutputSubmitResponse,
)
from tldw_Server_API.app.api.v1.schemas.workspace_schemas import (
    StatusResponse,
    VectorIndexCommand,
    VectorIndexCommandResponse,
    VectorIndexErrorResponse,
    WorkspaceArtifactCreateRequest,
    WorkspaceArtifactExportRequest,
    WorkspaceArtifactExportResponse,
    WorkspaceArtifactResponse,
    WorkspaceArtifactUpdateRequest,
    WorkspaceAssistantDefaults,
    WorkspaceCapabilitiesResponse,
    WorkspaceContextResponse,
    WorkspaceDeletionStatusResponse,
    WorkspaceEffectiveAssistantDefault,
    WorkspaceFileInventoryEntryKind,
    WorkspaceFileInventoryItemsResponse,
    WorkspaceFileInventoryScanRequest,
    WorkspaceFileInventoryStatusResponse,
    WorkspaceIndexResponse,
    WorkspaceListResponse,
    WorkspaceMembershipCreateRequest,
    WorkspaceMembershipListResponse,
    WorkspaceMembershipResponse,
    WorkspaceNoteCreateRequest,
    WorkspaceNoteResponse,
    WorkspaceNoteUpdateRequest,
    WorkspaceOperationResponse,
    WorkspacePatchRequest,
    WorkspacePrimaryRootAttachRequest,
    WorkspaceResponse,
    WorkspaceRootResponse,
    WorkspaceRootsResponse,
    WorkspaceRuntimeBindingDescriptorListResponse,
    WorkspaceRuntimeBindingDescriptorResponse,
    WorkspaceRuntimeBindingDescriptorUpsertRequest,
    WorkspaceSandboxRootProvisionRequest,
    WorkspaceSandboxRootProvisionResponse,
    WorkspaceSourceCreateRequest,
    WorkspaceSourceLayoutRequest,
    WorkspaceSourcePreviewResponse,
    WorkspaceSourceReorderRequest,
    WorkspaceSourceResponse,
    WorkspaceSourceReviewStateBatchRequest,
    WorkspaceSourceSavedViewConflictResponse,
    WorkspaceSourceSavedViewCreateRequest,
    WorkspaceSourceSavedViewListResponse,
    WorkspaceSourceSavedViewNotFoundResponse,
    WorkspaceSourceSavedViewPatchRequest,
    WorkspaceSourceSavedViewResponse,
    WorkspaceSourceSavedViewStateV1,
    WorkspaceSourceSelectionRequest,
    WorkspaceSourceStatusListResponse,
    WorkspaceSourceUpdateRequest,
    WorkspaceUpsertRequest,
)
from tldw_Server_API.app.api.v1.utils.http_errors import map_db_error_to_http
from tldw_Server_API.app.api.v1.utils.workspace_memberships import (
    membership_databases,
    membership_service_error_to_http,
)
from tldw_Server_API.app.api.v1.utils.workspaces_rate_limit_policy import (
    WORKSPACES_DELETE_RATE_LIMIT,
    WORKSPACES_READ_RATE_LIMIT,
    WORKSPACES_WRITE_RATE_LIMIT,
)
from tldw_Server_API.app.core.AuthNZ.permissions import WORKSPACES_SOURCES_INDEX
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import BookmarkConflict, BookmarkSelectionError
from tldw_Server_API.app.core.config_sections.workspaces import workspace_pty_enabled
from tldw_Server_API.app.core.DB_Management import research_studio_exchange, research_studio_history
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation, current_connection_state
from tldw_Server_API.app.core.DB_Management.chacha.research_quick_notes import ResearchQuickNoteCheckpointPending
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
    KeywordPublicationCommittedCleanupError,
    WorkspaceSourceSavedViewConflictError,
    WorkspaceSourceSavedViewNotFoundError,
)
from tldw_Server_API.app.core.DB_Management.db_errors import NotFoundError
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.exceptions import ResearchWorkspaceOutputJobError, WorkspaceArtifactExportStateError
from tldw_Server_API.app.core.feature_flags import is_persona_enabled
from tldw_Server_API.app.core.Jobs.manager import _JOB_NONCRITICAL_EXCEPTIONS, JobManager
from tldw_Server_API.app.core.Research_Workspace.output_jobs import (
    get_research_workspace_output_job_status,
    submit_research_workspace_output_job,
)
from tldw_Server_API.app.core.Sandbox.store import get_store as get_sandbox_store
from tldw_Server_API.app.core.Sandbox.workspace_volumes import SandboxWorkspaceVolumeService
from tldw_Server_API.app.core.Sync_Contracts.research_studio_files import MAX_FILE_BYTES
from tldw_Server_API.app.core.testing import is_truthy
from tldw_Server_API.app.core.Workspaces.activity_index import WorkspaceActivityIndexService
from tldw_Server_API.app.core.Workspaces.assistant_defaults import (
    WorkspacePersonaProfileCache,
    get_workspace_persona_profile,
    parse_workspace_assistant_defaults,
    resolve_effective_workspace_assistant_default,
)
from tldw_Server_API.app.core.Workspaces.context import build_workspace_core_context
from tldw_Server_API.app.core.Workspaces.file_inventory_ignore import build_inventory_ignore_policy
from tldw_Server_API.app.core.Workspaces.file_inventory_jobs import (
    WorkspaceFileInventoryEnqueueError,
    enqueue_workspace_file_inventory_scan_job,
)
from tldw_Server_API.app.core.Workspaces.job_status import (
    read_workspace_ingest_snapshot,
)
from tldw_Server_API.app.core.Workspaces.membership_request_metadata import (
    build_workspace_membership_request_metadata,
)
from tldw_Server_API.app.core.Workspaces.membership_service import (
    WorkspaceMembershipService,
    WorkspaceMembershipServiceError,
)
from tldw_Server_API.app.core.Workspaces.models import (
    normalize_project_root_state,
    workspace_file_inventory_available,
)
from tldw_Server_API.app.core.Workspaces.operations import workspace_operation_response_payload
from tldw_Server_API.app.core.Workspaces.root_binding_service import (
    WorkspaceRootAttachRequest,
    WorkspaceRootServiceError,
    attach_primary_workspace_root,
)
from tldw_Server_API.app.core.Workspaces.runtime_bindings import (
    WORKSPACE_RUNTIME_BINDING_KINDS,
    WORKSPACE_RUNTIME_BINDING_OWNER_DOMAINS,
    record_runtime_binding_activity_event,
    runtime_binding_payload_changed,
    runtime_binding_response_payload,
)
from tldw_Server_API.app.core.Workspaces.sandbox_root_provisioning import (
    WORKSPACE_SANDBOX_ROOT_COMMAND,
    provision_and_attach_sandbox_root,
    reconcile_sandbox_root_operation,
)
from tldw_Server_API.app.core.Workspaces.source_jobs import (
    enqueue_workspace_source_ingest_job,
)
from tldw_Server_API.app.core.Workspaces.source_preview import (
    build_workspace_source_preview,
)
from tldw_Server_API.app.core.Workspaces.status_projection import (
    build_source_status_projection,
    build_workspace_capability_projection,
)
from tldw_Server_API.app.core.Workspaces.workspace_artifact_exports import (
    export_workspace_artifact_version,
)

router = APIRouter(route_class=NotesPublicationRoute)


class _WorkspaceDeletionStatusRoute(APIRoute):
    """Prevent caching of deletion-state responses, including dependency errors."""

    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def no_store_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["Cache-Control"] = "no-store"
            await send(message)

        # Let Starlette dispatch registered exception handlers before decorating their responses.
        await super().handle(scope, receive, no_store_send)


JOB_ERROR_CODE_ALLOWED_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
)


def get_workspace_sandbox_volume_service() -> SandboxWorkspaceVolumeService:
    """Return the Sandbox-owned workspace-volume service for Workspace commands."""
    return SandboxWorkspaceVolumeService(store=get_sandbox_store())


def _user_id_for_workspace_scope(current_user: User) -> str:
    """Return the canonical string user id used by Workspace-scoped Persona APIs."""
    return str(current_user.id)


def _parse_workspace_assistant_defaults(
    raw: Any,
    *,
    workspace_id: str | None = None,
) -> tuple[WorkspaceAssistantDefaults | None, bool]:
    """Keep the endpoint parsing adapter backed by the shared value rules."""
    return parse_workspace_assistant_defaults(raw, workspace_id=workspace_id)


def _get_workspace_persona_profile(
    *,
    db: CharactersRAGDB,
    assistant_id: str,
    user_id: str,
    include_deleted: bool,
    cache: WorkspacePersonaProfileCache | None = None,
) -> dict[str, Any] | None:
    """Map shared profile lookup errors at the management HTTP boundary."""
    try:
        return get_workspace_persona_profile(
            db=db,
            assistant_id=assistant_id,
            user_id=user_id,
            include_deleted=include_deleted,
            cache=cache,
        )
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to resolve workspace assistant default",
        ) from exc


def _effective_workspace_assistant_default(
    *,
    db: CharactersRAGDB,
    stored: WorkspaceAssistantDefaults | None,
    user_id: str,
    invalid_stored_default: bool = False,
    persona_profile_cache: WorkspacePersonaProfileCache | None = None,
    assistant_defaults_explicit_none: bool = False,
) -> WorkspaceEffectiveAssistantDefault:
    """Adapt existing endpoint callers to shared resolution and HTTP error mapping."""
    try:
        return resolve_effective_workspace_assistant_default(
            db,
            workspace={
                "assistant_defaults_json": stored,
                "_assistant_defaults_invalid": invalid_stored_default,
                "assistant_defaults_explicit_none": assistant_defaults_explicit_none,
            },
            user_id=user_id,
            persona_profile_cache=persona_profile_cache,
        )
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to resolve workspace assistant default",
        ) from exc


def _validate_workspace_assistant_default_reference(
    *,
    db: CharactersRAGDB,
    stored: WorkspaceAssistantDefaults,
    user_id: str,
) -> None:
    """Reject writes that would store an unusable Persona default reference."""
    if stored.assistant_kind != "persona":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="assistant_defaults.assistant_kind is not supported",
        )
    if not is_persona_enabled():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Persona module is disabled",
        )
    profile = _get_workspace_persona_profile(
        db=db,
        assistant_id=stored.assistant_id,
        user_id=user_id,
        include_deleted=False,
    )
    if profile is None or not bool(profile.get("is_active", True)):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="assistant_defaults.assistant_id must reference an active Persona available to the current user",
        )


def _ws_to_response(
    ws: dict,
    *,
    db: CharactersRAGDB,
    current_user: User,
    persona_profile_cache: WorkspacePersonaProfileCache | None = None,
) -> WorkspaceResponse:
    """Convert a workspace DB row dict to a WorkspaceResponse schema."""
    assistant_defaults, invalid_stored_default = _parse_workspace_assistant_defaults(
        ws.get("assistant_defaults_json"),
        workspace_id=str(ws.get("id") or ""),
    )
    return WorkspaceResponse.model_validate(
        {
            "id": ws["id"],
            "source_selection_explicit": bool(ws.get("source_selection_explicit")),
            "source_revision": ws.get("source_revision"),
            "name": ws.get("name"),
            "description": ws.get("description"),
            "archived": bool(ws.get("archived", False)),
            "study_materials_policy": str(ws.get("study_materials_policy") or "general"),
            "workspace_profile": str(ws.get("workspace_profile") or "research"),
            "deleted": bool(ws.get("deleted", False)),
            "banner_title": ws.get("banner_title"),
            "banner_subtitle": ws.get("banner_subtitle"),
            "banner_color": ws.get("banner_color"),
            "audio_provider": ws.get("audio_provider"),
            "audio_model": ws.get("audio_model"),
            "audio_voice": ws.get("audio_voice"),
            "audio_speed": ws.get("audio_speed"),
            "assistant_defaults": assistant_defaults,
            "assistant_defaults_explicit_none": ws.get("assistant_defaults_explicit_none", False),
            "effective_assistant_default": _effective_workspace_assistant_default(
                db=db,
                stored=assistant_defaults,
                user_id=_user_id_for_workspace_scope(current_user),
                invalid_stored_default=invalid_stored_default or bool(ws.get("_assistant_defaults_invalid")),
                persona_profile_cache=persona_profile_cache,
                assistant_defaults_explicit_none=ws.get("assistant_defaults_explicit_none", False),
            ),
            "created_at": str(ws.get("created_at", "")),
            "last_modified": str(ws.get("last_modified", "")),
            "version": ws.get("version", 1),
        }
    )


def _src_to_response(src: dict) -> WorkspaceSourceResponse:
    """Convert a workspace source DB row dict to a WorkspaceSourceResponse schema."""
    return WorkspaceSourceResponse(
        id=src["id"],
        workspace_id=src["workspace_id"],
        media_id=src["media_id"],
        title=src["title"],
        source_type=src["source_type"],
        url=src.get("url"),
        position=src.get("position", 0),
        selected=bool(src.get("selected", True)),
        added_at=str(src.get("added_at", "")),
        review_state=src.get("review_state") or "unset",
        review_state_updated_at=src.get("review_state_updated_at"),
        reviewed_at=src.get("reviewed_at"),
        reviewed_by_user_id=src.get("reviewed_by_user_id"),
        version=src.get("version", 1),
    )


def _root_to_response(root: dict[str, Any]) -> WorkspaceRootResponse:
    """Convert a project root DB row to a redacted public response."""
    return WorkspaceRootResponse.model_validate(
        {
            "workspace_id": root.get("workspace_id"),
            "root_id": root.get("root_id") or root.get("id"),
            "backend": _root_backend(root.get("backend")),
            "state": normalize_project_root_state(root.get("root_state") or root.get("state")),
            "display_name": root.get("display_name"),
            "path_hint": _root_path_hint(root),
            "git_state": root.get("git_state"),
            "file_inventory_state": root.get("file_inventory_state"),
            "file_inventory": _workspace_file_inventory_summary(root),
            "indexing_state": root.get("indexing_state"),
            "sandbox_mount_state": root.get("sandbox_mount_state"),
            "mcp_trust_state": root.get("mcp_trust_state"),
            "is_primary": bool(root.get("is_primary", True)),
            "version": root.get("version"),
            "updated_at": str(root["updated_at"]) if root.get("updated_at") else None,
        }
    )


def _workspace_roots_response(
    *,
    workspace_id: str,
    workspace: dict[str, Any],
    roots: list[dict[str, Any]],
) -> WorkspaceRootsResponse:
    primary_root = next((root for root in roots if bool(root.get("is_primary"))), None)
    return WorkspaceRootsResponse.model_validate(
        {
            "workspace_id": workspace_id,
            "workspace_profile": str(workspace.get("workspace_profile") or "research"),
            "primary_root": _root_to_response(primary_root) if primary_root else None,
            "roots": [_root_to_response(root) for root in roots],
        }
    )


def _operation_to_response(operation: dict[str, Any]) -> WorkspaceOperationResponse:
    return WorkspaceOperationResponse(**workspace_operation_response_payload(operation))


def _runtime_binding_to_response(binding: dict[str, Any]) -> WorkspaceRuntimeBindingDescriptorResponse:
    return WorkspaceRuntimeBindingDescriptorResponse(**runtime_binding_response_payload(binding))


def _root_path_hint(root: dict[str, Any]) -> str | None:
    explicit_hint = root.get("path_hint")
    if explicit_hint:
        return _redacted_path_hint(explicit_hint)
    if root.get("sandbox_volume_id"):
        return str(root["sandbox_volume_id"])
    if root.get("display_name"):
        return _redacted_path_hint(root["display_name"])
    absolute_root = root.get("absolute_root")
    if absolute_root:
        return _basename_path_hint(absolute_root)
    return None


def _root_backend(value: Any) -> str | None:
    backend = str(value or "").strip().lower()
    if backend in {"host_local", "sandbox_volume"}:
        return backend
    return None


def _redacted_path_hint(value: Any) -> str:
    raw_value = str(value)
    windows_path = PureWindowsPath(raw_value)
    if raw_value.startswith(("/", "~", "\\\\")) or windows_path.is_absolute():
        if windows_path.is_absolute() or raw_value.startswith("\\\\"):
            return windows_path.name or "project_root"
        return PurePath(raw_value).name or "project_root"
    if "/" in raw_value or "\\" in raw_value:
        return windows_path.name or PurePath(raw_value).name or "project_root"
    return raw_value


def _basename_path_hint(value: Any) -> str:
    raw_value = str(value).strip()
    if not raw_value:
        return "project_root"
    windows_path = PureWindowsPath(raw_value)
    windows_name = windows_path.name
    if windows_name and windows_name not in {".", "..", "/", "\\"}:
        return windows_name
    if windows_path.drive or windows_path.root:
        return "project_root"
    posix_name = PurePath(raw_value).name
    if posix_name and posix_name not in {".", "..", "/", "\\"}:
        return posix_name
    return "project_root"


def _utc_now_iso() -> str:
    """Return a UTC timestamp suitable for read-projection responses."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _source_preview_href(workspace_id: str, source_id: str) -> str:
    """Return the API-relative source preview URL for a workspace source."""
    return (
        f"/api/v1/workspaces/{quote(workspace_id, safe='')}"
        f"/sources/{quote(source_id, safe='')}/preview"
    )


def _find_source_in_workspace(
    sources: list[dict[str, Any]],
    source_id: str,
) -> dict[str, Any] | None:
    for source in sources:
        if str(source.get("id")) == source_id:
            return source
    return None


def _source_preview_summary(
    workspace_id: str,
    source_status: dict[str, Any],
) -> dict[str, Any]:
    readiness = source_status.get("readiness") or {}
    available = bool(
        readiness.get("citation_ready") or readiness.get("text_extracted")
    )
    return {
        "available": available,
        "detail_href": _source_preview_href(
            workspace_id,
            str(source_status.get("id") or ""),
        ),
        "snippet_count": None,
        "total_chars": None,
        "unavailable_reason": None
        if available
        else str(source_status.get("status_reason") or "source_unavailable"),
    }


def _context_source_payload(
    *,
    workspace_id: str,
    source: dict[str, Any],
    source_status: dict[str, Any],
) -> dict[str, Any]:
    return {
        **_src_to_response(source).model_dump(),
        **source_status,
        "preview": _source_preview_summary(workspace_id, source_status),
    }


def _job_status_payload(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": job.get("id"),
        "uuid": job.get("uuid"),
        "status": job.get("status"),
        "job_type": job.get("job_type"),
        "progress_percent": job.get("progress_percent"),
        "progress_message": job.get("progress_message"),
        "error_code": _safe_job_error_code(job.get("error_code")),
        "error_message": job.get("error_message"),
    }


def _safe_job_error_code(value: Any) -> str | None:
    """Return an API-safe Jobs error code for workspace job summaries.

    Error codes are public identifiers, not free-form error text. Only
    non-empty `[A-Za-z0-9_.-]` values are exposed, capped to 128 characters.
    """
    raw = str(value or "").strip()
    if not raw:
        return None
    if any(char not in JOB_ERROR_CODE_ALLOWED_CHARS for char in raw):
        return None
    return raw[:128]


def _workspace_file_inventory_job_status(job: dict[str, Any] | None) -> dict[str, Any] | None:
    if not job:
        return None
    payload = _job_status_payload(job)
    payload["error_message"] = None
    return payload


def _safe_get_job(jm: JobManager | None, job_id: Any) -> dict[str, Any] | None:
    if jm is None or job_id is None:
        return None
    try:
        return jm.get_job(int(job_id))
    except _JOB_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning("Workspace file inventory job lookup failed for id {}: {}", job_id, exc)
        return None


def _workspace_file_inventory_status_response(
    status_payload: dict[str, Any],
    *,
    job: dict[str, Any] | None = None,
) -> WorkspaceFileInventoryStatusResponse:
    return WorkspaceFileInventoryStatusResponse.model_validate(
        {
            "workspace_id": str(status_payload.get("workspace_id") or ""),
            "root_id": status_payload.get("root_id"),
            "state": str(status_payload.get("state") or "not_started"),
            "durable_state": status_payload.get("durable_state"),
            "stale": bool(status_payload.get("stale", False)),
            "last_scan_id": status_payload.get("scan_id"),
            "last_scan_started_at": status_payload.get("started_at"),
            "last_scan_completed_at": status_payload.get("completed_at"),
            "root_version": status_payload.get("root_version"),
            "scan_root_version": status_payload.get("scan_root_version"),
            "ignore_policy_fingerprint": status_payload.get("ignore_policy_fingerprint"),
            "root_snapshot_token": status_payload.get("root_snapshot_token"),
            "counts": status_payload.get("counts") or {},
            "diagnostics": status_payload.get("diagnostics") or [],
            "job": _workspace_file_inventory_job_status(job),
            "updated_at": status_payload.get("updated_at"),
        }
    )


def _workspace_file_inventory_no_root_conflict() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={
            "code": "workspace_project_root_missing",
            "message": "Workspace has no primary project root.",
        },
    )


def _art_to_response(art: dict) -> WorkspaceArtifactResponse:
    """Convert a workspace artifact DB row dict to a WorkspaceArtifactResponse schema."""
    version = art.get("version") or 1
    return WorkspaceArtifactResponse.model_validate(
        {
            "id": art["id"],
            "workspace_id": art["workspace_id"],
            "artifact_type": art["artifact_type"],
            "title": art["title"],
            "status": art.get("status", "pending"),
            "content": art.get("content"),
            "content_type": art.get("content_type") or "text/markdown",
            "preview_text": art.get("preview_text"),
            "summary": art.get("summary"),
            "review_state": art.get("review_state") or "draft",
            "owner_scope": art.get("owner_scope") or "user",
            "owner_id": art.get("owner_id"),
            "project_id": art.get("project_id"),
            "task_id": art.get("task_id"),
            "source_collection_id": art.get("source_collection_id"),
            "root_artifact_id": art.get("root_artifact_id") or art["id"],
            "artifact_version_id": art.get("artifact_version_id") or f"{art['id']}:v{version}",
            "previous_version_id": art.get("previous_version_id"),
            "producer_metadata": art.get("producer_metadata") or {},
            "source_lineage": art.get("source_lineage") or {},
            "review_metadata": art.get("review_metadata") or {},
            "version_metadata": art.get("version_metadata") or {},
            "export_refs": art.get("export_refs") or [],
            "redaction": art.get("redaction") or {"support_safe": True, "redacted": False},
            "schema_version": art.get("schema_version") or 1,
            "total_tokens": art.get("total_tokens"),
            "total_cost_usd": art.get("total_cost_usd"),
            "created_at": str(art.get("created_at", "")),
            "completed_at": str(art["completed_at"]) if art.get("completed_at") else None,
            "version": version,
        }
    )


def _workspace_artifact_version_for_export(
    db: CharactersRAGDB,
    workspace_id: str,
    artifact_id: str,
    artifact_version_id: str | None,
) -> dict:
    """Fetch the current artifact or a version snapshot for export."""
    artifact = db.workspace_store.get_workspace_artifact(workspace_id, artifact_id)
    if artifact is None:
        raise HTTPException(status_code=404, detail="Workspace artifact not found")
    if artifact_version_id is None:
        return artifact

    version = db.workspace_store.get_workspace_artifact_version(workspace_id, artifact_id, artifact_version_id)
    if version is None:
        raise HTTPException(status_code=404, detail="Workspace artifact version not found")
    merged = {**artifact, **version}
    merged["id"] = artifact_id
    merged["workspace_id"] = workspace_id
    merged["artifact_type"] = artifact.get("artifact_type")
    merged["content_type"] = artifact.get("content_type") or "text/markdown"
    merged["status"] = artifact.get("status")
    merged["owner_scope"] = artifact.get("owner_scope")
    merged["owner_id"] = artifact.get("owner_id")
    merged["project_id"] = artifact.get("project_id")
    merged["task_id"] = artifact.get("task_id")
    merged["source_collection_id"] = artifact.get("source_collection_id")
    merged["schema_version"] = artifact.get("schema_version") or 1
    return merged


def _note_to_response(note: dict) -> WorkspaceNoteResponse:
    """Convert a workspace note DB row dict to a WorkspaceNoteResponse schema."""
    return WorkspaceNoteResponse(
        canonical_note_id=note.get("canonical_note_id"),
        canonical_version=note.get("canonical_version"),
        id=note["id"],
        workspace_id=note["workspace_id"],
        title=note["title"],
        content=note["content"],
        keywords_json=note.get("keywords_json", "[]"),
        created_at=str(note.get("created_at", "")),
        last_modified=str(note.get("last_modified", "")),
        version=note.get("version", 1),
    )


def _require_workspace(db: CharactersRAGDB, workspace_id: str) -> dict:
    """Fetch a workspace or raise 404 if not found."""
    ws = db.workspace_store.get_workspace(workspace_id)
    if not ws:
        raise HTTPException(status_code=404, detail="Workspace not found")
    return ws


def _membership_service(db: CharactersRAGDB) -> WorkspaceMembershipService:
    return WorkspaceMembershipService(db)


def _request_user_id(current_user: User) -> str:
    return str(current_user.id)


def _serialize_source_saved_view_state(state_model: WorkspaceSourceSavedViewStateV1) -> str:
    """Return the deterministic UTF-8 JSON persisted for a canonical V1 state."""
    return json.dumps(
        state_model.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _source_saved_view_response(
    row: dict[str, Any],
) -> WorkspaceSourceSavedViewResponse:
    """Convert one raw row without allowing corrupt state to fail a list."""
    state_model: WorkspaceSourceSavedViewStateV1 | None = None
    invalid_reason: str | None = None
    schema_version = int(row["schema_version"])
    if schema_version != 1:
        invalid_reason = "unsupported_schema_version"
    else:
        try:
            parsed_state = json.loads(row["state_json"])
        except (RecursionError, TypeError, ValueError):
            invalid_reason = "invalid_json"
        else:
            try:
                state_model = WorkspaceSourceSavedViewStateV1.model_validate(parsed_state)
            except ValueError:
                invalid_reason = "invalid_state"

    return WorkspaceSourceSavedViewResponse.model_validate(
        {
            "id": str(row["id"]),
            "workspace_id": str(row["workspace_id"]),
            "name": str(row["name"]),
            "schema_version": schema_version,
            "state": state_model,
            "valid": invalid_reason is None,
            "invalid_reason": invalid_reason,
            "version": int(row["version"]),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }
    )


def _source_saved_view_error(exc: Exception, *, default_detail: str) -> HTTPException:
    """Map focused saved-view failures without exposing another tenant's metadata."""
    if isinstance(exc, WorkspaceSourceSavedViewNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Source view not found")
    if isinstance(exc, WorkspaceSourceSavedViewConflictError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": exc.code, **exc.metadata},
        )
    return map_db_error_to_http(
        exc,
        input_status=status.HTTP_422_UNPROCESSABLE_ENTITY,
        default_detail=default_detail,
    )


def _workspace_membership_not_found(resource_type: str, resource_id: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail={
            "code": "workspace_membership_not_found",
            "message": "Workspace membership was not found.",
            "details": {
                "resource_type": resource_type,
                "resource_id": resource_id,
            },
        },
    )


def _workspace_runtime_binding_not_found(binding_id: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail={
            "code": "workspace_runtime_binding_not_found",
            "message": "Workspace runtime binding was not found.",
            "details": {"binding_id": binding_id},
        },
    )


def _workspace_runtime_binding_archived_conflict(workspace_id: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={
            "code": "workspace_archived",
            "message": "Archived workspaces cannot be modified.",
            "details": {"workspace_id": workspace_id},
        },
    )


def _validate_runtime_binding_query_filter(
    value: str | None,
    field_name: str,
    allowed: frozenset[str],
) -> str | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized not in allowed:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "workspace_runtime_binding_filter_invalid",
                "message": f"{field_name} is not supported.",
                "details": {
                    "field": field_name,
                    "allowed": sorted(allowed),
                },
            },
        )
    return normalized


def _list_workspace_runtime_bindings_sync(
    db: CharactersRAGDB,
    workspace_id: str,
    *,
    binding_kind: str | None,
    owner_domain: str | None,
    include_archived: bool,
    limit: int,
) -> list[dict[str, Any]]:
    """Check workspace visibility before rejecting unsupported binding filters."""
    _require_workspace(db, workspace_id)
    normalized_kind = _validate_runtime_binding_query_filter(
        binding_kind, "binding_kind", WORKSPACE_RUNTIME_BINDING_KINDS
    )
    normalized_owner = _validate_runtime_binding_query_filter(
        owner_domain, "owner_domain", WORKSPACE_RUNTIME_BINDING_OWNER_DOMAINS
    )
    return db.workspace_store.list_workspace_runtime_bindings(
        workspace_id,
        binding_kind=normalized_kind,
        owner_domain=normalized_owner,
        include_deleted=include_archived,
        limit=limit,
    )


def _upsert_workspace_runtime_binding_sync(
    db: CharactersRAGDB,
    workspace_id: str,
    body: WorkspaceRuntimeBindingDescriptorUpsertRequest,
    user_id: str,
) -> dict[str, Any]:
    """Create or update a runtime binding using synchronous DB APIs."""
    workspace = _require_workspace(db, workspace_id)
    if bool(workspace.get("archived", False)):
        raise _workspace_runtime_binding_archived_conflict(workspace_id)
    payload = body.persistence_payload()
    before = db.workspace_store.get_workspace_runtime_binding(
        workspace_id,
        str(payload.get("binding_id") or ""),
        include_deleted=True,
    )
    should_record_activity = runtime_binding_payload_changed(before, payload)
    binding = db.workspace_store.upsert_workspace_runtime_binding(
        workspace_id,
        payload,
        user_id=user_id,
    )
    if should_record_activity:
        record_runtime_binding_activity_event(
            db,
            workspace_id,
            "runtime_binding.upserted",
            binding,
            user_id=user_id,
        )
    return binding


def _get_workspace_runtime_binding_sync(
    db: CharactersRAGDB,
    workspace_id: str,
    binding_id: str,
) -> dict[str, Any] | None:
    """Fetch one runtime binding using synchronous DB APIs."""
    _require_workspace(db, workspace_id)
    return db.workspace_store.get_workspace_runtime_binding(workspace_id, binding_id)


def _archive_workspace_runtime_binding_sync(
    db: CharactersRAGDB,
    workspace_id: str,
    binding_id: str,
    user_id: str,
) -> None:
    """Archive one runtime binding using synchronous DB APIs."""
    workspace = _require_workspace(db, workspace_id)
    if bool(workspace.get("archived", False)):
        raise _workspace_runtime_binding_archived_conflict(workspace_id)
    archived = db.workspace_store.archive_workspace_runtime_binding(
        workspace_id,
        binding_id,
        user_id=user_id,
    )
    if archived is not None:
        record_runtime_binding_activity_event(
            db,
            workspace_id,
            "runtime_binding.archived",
            archived,
            user_id=user_id,
        )
    if archived is None:
        existing = db.workspace_store.get_workspace_runtime_binding(
            workspace_id,
            binding_id,
            include_deleted=True,
        )
        if existing is None:
            raise _workspace_runtime_binding_not_found(binding_id)


def _workspace_with_primary_root(
    db: CharactersRAGDB,
    workspace_id: str,
    workspace: dict,
) -> dict:
    """Attach the primary project root to a workspace row for read-model projection."""
    primary_root = db.workspace_store.get_workspace_primary_root(workspace_id)
    if primary_root is None:
        return workspace
    enriched = dict(workspace)
    enriched["primary_root"] = _workspace_primary_root_with_file_inventory_status(
        db,
        workspace_id,
        primary_root,
    )
    return enriched


def _workspace_primary_root_with_file_inventory_status(
    db: CharactersRAGDB,
    workspace_id: str,
    primary_root: dict[str, Any],
) -> dict[str, Any]:
    enriched_root = dict(primary_root)
    status_payload = db.workspace_store.get_workspace_file_inventory_status(workspace_id)
    enriched_root["file_inventory"] = _workspace_file_inventory_summary(status_payload)
    enriched_root["file_inventory_state"] = status_payload.get("state") or primary_root.get("file_inventory_state")
    enriched_root["file_inventory"]["available"] = workspace_file_inventory_available(
        project_root_state=primary_root.get("root_state") or primary_root.get("state"),
        root_id=primary_root.get("root_id") or primary_root.get("id"),
        backend=primary_root.get("backend"),
        sandbox_mount_state=primary_root.get("sandbox_mount_state"),
        inventory_state=enriched_root["file_inventory"]["state"],
    )
    return enriched_root


def _workspace_file_inventory_summary(source: dict[str, Any]) -> dict[str, Any]:
    raw_inventory = source.get("file_inventory")
    if isinstance(raw_inventory, dict):
        inventory_state = raw_inventory.get("state") or source.get("file_inventory_state") or "not_started"
        return {
            "state": inventory_state,
            "indexed_file_count": _non_negative_int(raw_inventory.get("indexed_file_count"), default=0),
            "total_file_count": _non_negative_int(raw_inventory.get("total_file_count"), default=0),
            "updated_at": str(raw_inventory["updated_at"]) if raw_inventory.get("updated_at") else None,
            "available": workspace_file_inventory_available(
                project_root_state=source.get("root_state") or source.get("state"),
                root_id=source.get("root_id") or source.get("id"),
                backend=source.get("backend"),
                sandbox_mount_state=source.get("sandbox_mount_state"),
                inventory_state=inventory_state,
            ),
        }

    raw_counts = source.get("counts")
    counts = raw_counts if isinstance(raw_counts, dict) else {}
    inventory_state = source.get("file_inventory_state") or source.get("state") or "not_started"
    return {
        "state": inventory_state,
        "indexed_file_count": 0,
        "total_file_count": _non_negative_int(counts.get("files"), default=0),
        "updated_at": _workspace_file_inventory_updated_at(source),
        "available": workspace_file_inventory_available(
            project_root_state=source.get("root_state"),
            root_id=source.get("root_id"),
            backend=source.get("backend"),
            sandbox_mount_state=source.get("sandbox_mount_state"),
            inventory_state=inventory_state,
        ),
    }


def _workspace_file_inventory_updated_at(source: dict[str, Any]) -> str | None:
    for key in ("updated_at", "completed_at", "last_scan_completed_at", "started_at", "last_scan_started_at"):
        value = source.get(key)
        if value:
            return str(value)
    return None


def _non_negative_int(value: Any, *, default: int) -> int:
    try:
        coerced = int(value)
    except (TypeError, ValueError):
        return default
    return max(0, coerced)


def try_get_workspace_job_manager() -> JobManager | None:
    """Resolve the Jobs manager for workspace views without blocking workspace reads/writes."""
    try:
        return _jobs_deps.try_get_job_manager()
    except _JOB_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning("Workspace Jobs manager unavailable: {}", exc)
        return None


def _enqueue_workspace_source_ingest_job(
    *,
    jm: JobManager | None,
    current_user: User,
    workspace_id: str,
    src: dict[str, Any],
) -> None:
    """Submit a user-visible lifecycle job after the workspace source row exists."""
    enqueue_workspace_source_ingest_job(
        jm=jm,
        owner_user_id=current_user.id,
        workspace_id=workspace_id,
        src=src,
    )


# ── Workspace CRUD ──────────────────────────────────────────────

@router.get(
    "/",
    response_model=WorkspaceListResponse,
    dependencies=[Depends(require_expected_user), Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="List workspaces",
)
async def list_workspaces(
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """List non-deleted workspaces for the current user."""
    try:
        items = db.workspace_store.list_workspaces()
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to fetch workspaces") from exc
    persona_profile_cache: WorkspacePersonaProfileCache = {}
    return WorkspaceListResponse(
        items=[
            _ws_to_response(
                w,
                db=db,
                current_user=current_user,
                persona_profile_cache=persona_profile_cache,
            )
            for w in items
        ],
        total=len(items),
    )


@router.get(
    "/{workspace_id}",
    response_model=WorkspaceResponse,
    dependencies=[Depends(require_expected_user), Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="Get workspace",
)
async def get_workspace(
    workspace_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Fetch a workspace by ID."""
    try:
        ws = _require_workspace(db, workspace_id)
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to fetch workspace") from exc
    return _ws_to_response(ws, db=db, current_user=current_user)


@router.put(
    "/{workspace_id}",
    response_model=WorkspaceResponse,
    dependencies=[Depends(require_expected_user_if_present), Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Create or update workspace",
)
async def upsert_workspace(
    workspace_id: str,
    body: WorkspaceUpsertRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Create or update a workspace (idempotent)."""
    try:
        workspace_profile = (
            body.workspace_profile
            if "workspace_profile" in body.model_fields_set
            else None
        )
        ws = db.workspace_store.upsert_workspace(
            workspace_id,
            body.name,
            description=body.description,
            archived=body.archived if "archived" in body.model_fields_set else None,
            study_materials_policy=body.study_materials_policy,
            workspace_profile=workspace_profile,
        )
    except (ConflictError, InputError, CharactersRAGDBError, NotFoundError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to create or update workspace") from exc
    return _ws_to_response(ws, db=db, current_user=current_user)


@router.patch(
    "/{workspace_id}",
    response_model=WorkspaceResponse,
    dependencies=[Depends(require_expected_user), Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Update workspace",
)
async def patch_workspace(
    workspace_id: str,
    body: WorkspacePatchRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Update workspace fields with optimistic locking."""
    updates = body.model_dump(exclude_unset=True, exclude={"version"})
    if "assistant_defaults" in updates:
        if body.assistant_defaults is not None:
            _validate_workspace_assistant_default_reference(
                db=db,
                stored=body.assistant_defaults,
                user_id=_user_id_for_workspace_scope(current_user),
            )
        updates["assistant_defaults_json"] = updates.pop("assistant_defaults")
    updates.pop("confirm_read_write_assistant_default", None)
    if not updates:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No fields to update",
        )
    try:
        ws = db.workspace_store.update_workspace(workspace_id, updates, body.version)
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to update workspace") from exc
    return _ws_to_response(ws, db=db, current_user=current_user)


@router.delete(
    "/{workspace_id}",
    status_code=204,
    dependencies=[Depends(require_expected_user), Depends(WORKSPACES_DELETE_RATE_LIMIT)],
    summary="Delete workspace",
)
async def delete_workspace(
    workspace_id: str,
    expected_version: int | None = Query(
        default=None, ge=1, le=2_147_483_646,
        description="Observed version; reserves a signed 32-bit successor for the tombstone.",
    ),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Soft-delete a workspace and cascade soft-delete its conversations."""
    owner_user_id = current_user.id_int
    if owner_user_id is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="invalid_user_id")

    def delete_operation() -> None:
        # A cancelled request may retire its checkout between the two commits.
        # Give the worker its own lifetime, but never escape a caller transaction.
        state = current_connection_state(db) if db.backend_type == BackendType.POSTGRESQL else None
        if state is not None and (state.borrowed or state.tx_depth or (state.conn is not None and chacha_in_transaction(db))):
            raise ConflictError("Workspace deletion requires an outermost transaction boundary.",
                                entity="workspaces", entity_id=workspace_id)
        try:
            with chacha_operation(independent=True) if state is not None else contextlib.nullcontext():
                ws = _require_workspace(db, workspace_id)
                version = ws["version"] if expected_version is None else expected_version
                db.workspace_store.delete_workspace(workspace_id, version)
        finally:
            if state is None:
                db.close_connection()

    try:
        await run_in_threadpool(delete_operation)
    except KeywordPublicationCommittedCleanupError:
        # The store only exposes this after the final cascade commits, not after admission closure.
        logger.warning("Workspace {} was deleted but database checkout cleanup failed", workspace_id)
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to delete workspace") from exc
    try:
        await _workspace_deletion_hook.on_workspace_deleted(workspace_id, owner_user_id)
    except (ImportError, OSError, RuntimeError):
        logger.warning(
            "Workspace sharing cleanup hook failed after workspace deletion; "
            "workspace_id={} owner_user_id={}",
            workspace_id,
            current_user.id,
        )


async def get_workspace_deletion_status(
    workspace_id: str,
    response: Response,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Read owner-only canonical state, not attribution of who caused deletion."""
    response.headers["Cache-Control"] = "no-store"

    def status_operation() -> dict[str, Any] | None:
        request_owned = db.backend_type == BackendType.POSTGRESQL and current_connection_state(db) is not None
        try:
            return db.workspace_store.get_workspace(workspace_id, include_deleted=True)
        finally:
            if not request_owned:
                db.close_connection()

    try:
        ws = await run_in_threadpool(status_operation)
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        error = map_db_error_to_http(exc, default_detail="Failed to fetch workspace deletion status")
        error.headers = {**(error.headers or {}), "Cache-Control": "no-store"}
        raise error from exc
    if ws is None:
        raise HTTPException(status_code=404, detail="Workspace not found", headers={"Cache-Control": "no-store"})
    return WorkspaceDeletionStatusResponse(
        workspace_id=workspace_id, deleted=ws["deleted"], version=ws["version"],
    )


router.add_api_route(
    "/{workspace_id}/deletion-status",
    get_workspace_deletion_status,
    methods=["GET"],
    response_model=WorkspaceDeletionStatusResponse,
    dependencies=[Depends(require_expected_user), Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="Get owner workspace deletion state",
    route_class_override=_WorkspaceDeletionStatusRoute,
)


# ── Memberships ─────────────────────────────────────────────────

@router.get(
    "/{workspace_id}/index",
    response_model=WorkspaceIndexResponse,
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="Get workspace contained-resource index",
)
async def get_workspace_index(
    workspace_id: str,
    group_limit: int = Query(default=5, ge=1, le=25),
    activity_limit: int = Query(default=25, ge=1, le=100),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    media_db: Any | None = Depends(try_get_media_db_for_user),
    prompts_db: Any | None = Depends(try_get_prompts_db_for_user),
    workflows_db: WorkflowsDatabase | None = Depends(try_get_workflows_db_for_user),
    watchlists_db: Any | None = Depends(try_get_watchlists_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceIndexResponse:
    """Return a lightweight inspection/navigation index for one workspace."""
    try:
        payload = await run_in_threadpool(
            lambda: WorkspaceActivityIndexService(db).build_index(
                workspace_id,
                group_limit=group_limit,
                activity_limit=activity_limit,
                media_db=media_db,
                prompts_db=prompts_db,
                workflows_db=workflows_db,
                watchlists_db=watchlists_db,
                user_id=_request_user_id(current_user),
                request_metadata=build_workspace_membership_request_metadata(current_user),
            )
        )
    except WorkspaceMembershipServiceError as exc:
        raise membership_service_error_to_http(exc) from exc
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to fetch workspace index") from exc
    payload["workspace"] = _ws_to_response(payload["workspace"], db=db, current_user=current_user)
    return WorkspaceIndexResponse(**payload)


@router.get(
    "/{workspace_id}/memberships",
    response_model=WorkspaceMembershipListResponse,
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="List workspace resource memberships",
)
async def list_workspace_memberships(
    request: Request,
    workspace_id: str,
    resource_type: str | None = Query(default=None),
    role: str | None = Query(default=None),
    include_deleted: bool = Query(default=False),
    resolve: bool = Query(default=False),
    limit: int = Query(default=100, ge=1, le=1000),
    cursor: str | None = Query(default=None),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceMembershipListResponse:
    """List memberships for one workspace."""
    try:
        service = _membership_service(db)
        user_id = _request_user_id(current_user)
        payload = service.list_workspace_memberships(
            workspace_id,
            resource_type=resource_type,
            role=role,
            include_deleted=include_deleted,
            resolve=False,
            user_id=user_id,
            limit=limit,
            cursor=cursor,
        )
        if resolve and payload["items"]:
            resource_types = {item["resource_type"] for item in payload["items"]}
            async with membership_databases(request, current_user, resource_types) as handles:
                service.resolve_workspace_membership_summaries(
                    workspace_id,
                    payload["items"],
                    user_id=user_id,
                    request_metadata=build_workspace_membership_request_metadata(current_user),
                    **handles,
                )
    except WorkspaceMembershipServiceError as exc:
        raise membership_service_error_to_http(exc) from exc
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to fetch workspace memberships") from exc
    return WorkspaceMembershipListResponse(**payload)


@router.post(
    "/{workspace_id}/memberships",
    response_model=WorkspaceMembershipResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Create workspace resource membership",
)
async def create_workspace_membership(
    workspace_id: str,
    body: WorkspaceMembershipCreateRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    media_db: Any | None = Depends(try_get_media_db_for_user),
    prompts_db: Any | None = Depends(try_get_prompts_db_for_user),
    workflows_db: WorkflowsDatabase | None = Depends(try_get_workflows_db_for_user),
    watchlists_db: Any | None = Depends(try_get_watchlists_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceMembershipResponse:
    """Link a resource to a workspace, idempotently for matching active rows."""
    try:
        payload = _membership_service(db).link_membership(
            workspace_id,
            body,
            media_db=media_db,
            prompts_db=prompts_db,
            workflows_db=workflows_db,
            watchlists_db=watchlists_db,
            user_id=_request_user_id(current_user),
            request_metadata=build_workspace_membership_request_metadata(current_user),
            resolve=True,
        )
    except WorkspaceMembershipServiceError as exc:
        raise membership_service_error_to_http(exc) from exc
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to create workspace membership") from exc
    return WorkspaceMembershipResponse(**payload)


@router.get(
    "/{workspace_id}/memberships/{resource_type}/{resource_id}",
    response_model=WorkspaceMembershipResponse,
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="Get workspace resource membership",
)
async def get_workspace_membership(
    workspace_id: str,
    resource_type: str,
    resource_id: str,
    resolve: bool = Query(default=True),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    media_db: Any | None = Depends(try_get_media_db_for_user),
    prompts_db: Any | None = Depends(try_get_prompts_db_for_user),
    workflows_db: WorkflowsDatabase | None = Depends(try_get_workflows_db_for_user),
    watchlists_db: Any | None = Depends(try_get_watchlists_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceMembershipResponse:
    """Fetch one active workspace membership by resource."""
    try:
        payload = _membership_service(db).get_membership(
            workspace_id,
            resource_type,
            resource_id,
            media_db=media_db,
            prompts_db=prompts_db,
            workflows_db=workflows_db,
            watchlists_db=watchlists_db,
            user_id=_request_user_id(current_user),
            request_metadata=build_workspace_membership_request_metadata(current_user),
            resolve=resolve,
        )
    except WorkspaceMembershipServiceError as exc:
        raise membership_service_error_to_http(exc) from exc
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to fetch workspace membership") from exc
    if payload is None:
        raise _workspace_membership_not_found(resource_type, resource_id)
    return WorkspaceMembershipResponse(**payload)


@router.delete(
    "/{workspace_id}/memberships/{resource_type}/{resource_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(WORKSPACES_DELETE_RATE_LIMIT)],
    summary="Delete workspace resource membership",
)
async def delete_workspace_membership(
    workspace_id: str,
    resource_type: str,
    resource_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    media_db: Any | None = Depends(try_get_media_db_for_user),
    prompts_db: Any | None = Depends(try_get_prompts_db_for_user),
    workflows_db: WorkflowsDatabase | None = Depends(try_get_workflows_db_for_user),
    watchlists_db: Any | None = Depends(try_get_watchlists_db_for_user),
    current_user: User = Depends(get_request_user),
) -> Response:
    """Soft-delete a workspace membership; missing rows are idempotent no-ops."""
    try:
        _membership_service(db).unlink_membership(
            workspace_id,
            resource_type,
            resource_id,
            media_db=media_db,
            prompts_db=prompts_db,
            workflows_db=workflows_db,
            watchlists_db=watchlists_db,
            user_id=_request_user_id(current_user),
            request_metadata=build_workspace_membership_request_metadata(current_user),
        )
    except WorkspaceMembershipServiceError as exc:
        raise membership_service_error_to_http(exc) from exc
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to delete workspace membership") from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ── Runtime Bindings ─────────────────────────────────────────────────

@router.get(
    "/{workspace_id}/runtime-bindings",
    response_model=WorkspaceRuntimeBindingDescriptorListResponse,
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="List workspace runtime binding descriptors",
)
async def list_workspace_runtime_bindings(
    workspace_id: str,
    binding_kind: str | None = Query(default=None),
    owner_domain: str | None = Query(default=None),
    include_archived: bool = Query(default=False),
    limit: int = Query(default=100, ge=1, le=1000),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceRuntimeBindingDescriptorListResponse:
    """List descriptor-only runtime bindings for a workspace."""
    _ = current_user
    try:
        bindings = await run_in_threadpool(
            _list_workspace_runtime_bindings_sync,
            db,
            workspace_id,
            binding_kind=binding_kind,
            owner_domain=owner_domain,
            include_archived=include_archived,
            limit=limit,
        )
    except HTTPException:
        raise
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(
            exc,
            input_status=status.HTTP_422_UNPROCESSABLE_ENTITY,
            default_detail="Failed to fetch workspace runtime bindings",
        ) from exc
    items = [_runtime_binding_to_response(binding) for binding in bindings]
    return WorkspaceRuntimeBindingDescriptorListResponse(
        workspace_id=workspace_id,
        items=items,
        total=len(items),
    )


@router.post(
    "/{workspace_id}/runtime-bindings",
    response_model=WorkspaceRuntimeBindingDescriptorResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Create or update a workspace runtime binding descriptor",
)
async def upsert_workspace_runtime_binding(
    workspace_id: str,
    body: WorkspaceRuntimeBindingDescriptorUpsertRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceRuntimeBindingDescriptorResponse:
    """Persist descriptor metadata for an external runtime binding."""
    try:
        binding = await run_in_threadpool(
            _upsert_workspace_runtime_binding_sync,
            db,
            workspace_id,
            body,
            _request_user_id(current_user),
        )
    except HTTPException:
        raise
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(
            exc,
            input_status=status.HTTP_422_UNPROCESSABLE_ENTITY,
            default_detail="Failed to create workspace runtime binding",
        ) from exc
    return _runtime_binding_to_response(binding)


@router.get(
    "/{workspace_id}/runtime-bindings/{binding_id}",
    response_model=WorkspaceRuntimeBindingDescriptorResponse,
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="Get a workspace runtime binding descriptor",
)
async def get_workspace_runtime_binding(
    workspace_id: str,
    binding_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceRuntimeBindingDescriptorResponse:
    """Fetch one active runtime binding descriptor."""
    _ = current_user
    try:
        binding = await run_in_threadpool(
            _get_workspace_runtime_binding_sync,
            db,
            workspace_id,
            binding_id,
        )
    except HTTPException:
        raise
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(
            exc,
            input_status=status.HTTP_422_UNPROCESSABLE_ENTITY,
            default_detail="Failed to fetch workspace runtime binding",
        ) from exc
    if binding is None:
        raise _workspace_runtime_binding_not_found(binding_id)
    return _runtime_binding_to_response(binding)


@router.delete(
    "/{workspace_id}/runtime-bindings/{binding_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(WORKSPACES_DELETE_RATE_LIMIT)],
    summary="Archive a workspace runtime binding descriptor",
)
async def archive_workspace_runtime_binding(
    workspace_id: str,
    binding_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> Response:
    """Archive one runtime binding descriptor without affecting the runtime itself."""
    try:
        await run_in_threadpool(
            _archive_workspace_runtime_binding_sync,
            db,
            workspace_id,
            binding_id,
            _request_user_id(current_user),
        )
    except HTTPException:
        raise
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(
            exc,
            input_status=status.HTTP_422_UNPROCESSABLE_ENTITY,
            default_detail="Failed to archive workspace runtime binding",
        ) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ── Source Saved Views ──────────────────────────────────────────

@router.get(
    "/{workspace_id}/source-views",
    response_model=WorkspaceSourceSavedViewListResponse,
    responses={404: {"model": WorkspaceSourceSavedViewNotFoundResponse}},
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="List workspace source saved views",
)
def list_source_saved_views(
    workspace_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceSourceSavedViewListResponse:
    """List the current user's source views for one active owned workspace."""
    owner_user_id = _request_user_id(current_user)
    try:
        rows = db.workspace_store.list_workspace_source_saved_views(owner_user_id, workspace_id)
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise _source_saved_view_error(
            exc, default_detail="Failed to fetch workspace source saved views"
        ) from exc
    return WorkspaceSourceSavedViewListResponse(
        items=[_source_saved_view_response(row) for row in rows]
    )


@router.post(
    "/{workspace_id}/source-views",
    response_model=WorkspaceSourceSavedViewResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        404: {"model": WorkspaceSourceSavedViewNotFoundResponse},
        409: {"model": WorkspaceSourceSavedViewConflictResponse},
    },
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Create a workspace source saved view",
)
def create_source_saved_view(
    workspace_id: str,
    body: WorkspaceSourceSavedViewCreateRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceSourceSavedViewResponse:
    """Create one canonical V1 source view."""
    owner_user_id = _request_user_id(current_user)
    try:
        row = db.workspace_store.create_workspace_source_saved_view(
            owner_user_id,
            workspace_id,
            name=body.name,
            schema_version=body.schema_version,
            state_json=_serialize_source_saved_view_state(body.state),
        )
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise _source_saved_view_error(
            exc, default_detail="Failed to create workspace source saved view"
        ) from exc
    return _source_saved_view_response(row)


@router.patch(
    "/{workspace_id}/source-views/{view_id}",
    response_model=WorkspaceSourceSavedViewResponse,
    responses={
        404: {"model": WorkspaceSourceSavedViewNotFoundResponse},
        409: {"model": WorkspaceSourceSavedViewConflictResponse},
    },
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Update a workspace source saved view",
)
def update_source_saved_view(
    workspace_id: str,
    view_id: str,
    body: WorkspaceSourceSavedViewPatchRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceSourceSavedViewResponse:
    """Replace a saved view name and/or state with optimistic locking."""
    owner_user_id = _request_user_id(current_user)
    patch = body.root
    state_model = getattr(patch, "state", None)
    try:
        row = db.workspace_store.update_workspace_source_saved_view(
            owner_user_id,
            workspace_id,
            view_id,
            expected_version=patch.version,
            name=getattr(patch, "name", None),
            schema_version=getattr(patch, "schema_version", None),
            state_json=(
                _serialize_source_saved_view_state(state_model) if state_model is not None else None
            ),
        )
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise _source_saved_view_error(
            exc, default_detail="Failed to update workspace source saved view"
        ) from exc
    return _source_saved_view_response(row)


@router.delete(
    "/{workspace_id}/source-views/{view_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={404: {"model": WorkspaceSourceSavedViewNotFoundResponse}},
    dependencies=[Depends(WORKSPACES_DELETE_RATE_LIMIT)],
    summary="Delete a workspace source saved view",
)
def delete_source_saved_view(
    workspace_id: str,
    view_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> Response:
    """Unconditionally delete one owned source view."""
    owner_user_id = _request_user_id(current_user)
    try:
        db.workspace_store.delete_workspace_source_saved_view(owner_user_id, workspace_id, view_id)
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise _source_saved_view_error(
            exc, default_detail="Failed to delete workspace source saved view"
        ) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ── Sources ─────────────────────────────────────────────────────

@router.get(
    "/{workspace_id}/sources",
    response_model=list[WorkspaceSourceResponse],
    dependencies=[Depends(require_expected_user), Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="List workspace sources",
)
async def list_sources(
    workspace_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> list[WorkspaceSourceResponse]:
    """List all sources belonging to a workspace."""
    _require_workspace(db, workspace_id)
    try:
        sources = db.workspace_store.list_workspace_sources(workspace_id)
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to fetch workspace sources") from exc
    return [_src_to_response(s) for s in sources]


class _VectorCommandRoute(NotesPublicationRoute):
    """Keep invalid input, including unknown field names and discriminators, out of errors."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError:
                raise HTTPException(422, detail={"code": "vector_invalid_command"}) from None
            except HTTPException as exc:
                if isinstance(exc.detail, dict) and "code" in exc.detail:
                    raise
                reason = {
                    400: "vector_invalid_command",
                    401: "authentication_required",
                    403: "vector_permission_denied",
                    404: "vector_source_unavailable",
                    429: "vector_rate_limited",
                }.get(exc.status_code, "vector_unavailable")
                raise HTTPException(exc.status_code, detail={"code": reason}, headers=exc.headers) from None

        return handle


async def _require_vector_user(
    expected_user_id: str = Header(alias="X-TLDW-Expected-User-ID"),
    principal: AuthPrincipal = Depends(get_auth_principal),
) -> None:
    """Unlike legacy reads, commands require the caller's account assertion."""
    await require_expected_user(expected_user_id, principal)


def _has_vector_grant(principal: AuthPrincipal) -> bool:
    """Match the explicit, reproducible user authority required by vector policy."""
    return (
        principal.kind == "user" and not principal.impersonation and principal.api_key_id is None
        and principal.user_id is not None and principal.user_id > 0
        and WORKSPACES_SOURCES_INDEX in principal.permissions
    )


def _active_vector_owner(
    principal: AuthPrincipal, db: CharactersRAGDB, workspace: dict[str, Any],
) -> bool:
    """Only the open, active owner namespace can authorize source commands."""
    return (
        str(principal.user_id) == db.owner_user_id
        and workspace.get("access_level", "owner") == "owner"
        and not workspace.get("archived")
        and not workspace.get("native_chat_admission_closed")
    )


async def _workspace_source_projection(
    principal: AuthPrincipal | None,
    workspace_id: str,
    workspace: dict[str, Any],
    sources: list[dict[str, Any]],
    *,
    db: CharactersRAGDB,
    current_user: User,
    media_db: Any,
    jm: JobManager | None,
    allow_paid: bool = True,
    complete_selection: bool = True,
) -> dict[str, Any]:
    """Enrich the existing selection once, without requiring indexing rights for coverage."""
    from tldw_Server_API.app.core.Workspaces import vector_status

    # Legacy implicit-all workspaces can have no stored selection flags.
    # Missing mode metadata and an explicit empty selection must stay empty.
    mode = workspace.get("source_selection_explicit")
    if mode is not None and not mode and not any(source.get("selected") for source in sources):
        # A command only projects its target. Check the other flags before inferring all.
        if complete_selection or not any(
            item.get("selected") for item in db.workspace_store.list_workspace_sources(workspace_id)
        ):
            sources = [{**source, "selected": True} for source in sources]
    projection = build_source_status_projection(
        workspace_id=workspace_id,
        sources=sources,
        media_db=media_db,
        jobs=read_workspace_ingest_snapshot(jm, owner_user_id=current_user.id),
    )
    # Direct calls outside FastAPI may not have resolved the dependency.
    if not isinstance(principal, AuthPrincipal):
        principal = None
    enriched = await vector_status.enrich_vector_status(
        principal, workspace_id, sources, projection,
        media_db=media_db, jm=jm, workspace=workspace, allow_paid=allow_paid,
    )
    may_offer = (
        is_truthy(os.getenv("WORKSPACE_VECTOR_INDEX_ENABLED"))
        and principal is not None
        and _has_vector_grant(principal)
        and str(principal.user_id) == str(current_user.id)
        and _active_vector_owner(principal, db, workspace)
    )
    if not may_offer:
        for source in enriched["sources"]:
            vector = source.get("vector_index")
            if vector:
                source["vector_index"] = {
                    key: vector[key] for key in ("availability", "activity", "reason", "verified_at") if key in vector
                }
    return enriched


def _require_vector_source(
    db: CharactersRAGDB, principal: AuthPrincipal, workspace_id: str, source_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve the exact visible binding before submission and again for the response."""
    workspace = _require_workspace(db, workspace_id)
    if not _active_vector_owner(principal, db, workspace):
        raise HTTPException(404, detail={"code": "vector_source_unavailable"})
    source = db.workspace_store.get_workspace_source(workspace_id, source_id)
    if not source or source.get("workspace_id") != workspace_id or source.get("id") != source_id:
        raise HTTPException(404, detail={"code": "vector_source_unavailable"})
    return workspace, source


async def index_workspace_source(
    workspace_id: str,
    source_id: str,
    body: VectorIndexCommand,
    response: Response,
    principal: AuthPrincipal = Depends(get_auth_principal),
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    media_db: Any | None = Depends(try_get_media_db_for_user),
    jm: JobManager | None = Depends(try_get_workspace_job_manager),
) -> VectorIndexCommandResponse:
    """Submit an explicit source command and return current status, even on receipt replay."""
    from tldw_Server_API.app.core.Workspaces import vector_commands

    if not _has_vector_grant(principal):
        raise HTTPException(403, detail={"code": "vector_permission_denied"})
    if str(principal.user_id) != str(current_user.id):
        raise HTTPException(404, detail={"code": "vector_source_unavailable"})
    if not is_truthy(os.getenv("WORKSPACE_VECTOR_INDEX_ENABLED")):
        raise HTTPException(503, detail={"code": "vector_disabled"})
    try:
        _require_vector_source(db, principal, workspace_id, source_id)
        result = await vector_commands.submit_vector_command(
            principal, workspace_id, source_id, body.model_dump(),
        )
        workspace, source = _require_vector_source(db, principal, workspace_id, source_id)
        projection = await _workspace_source_projection(
            principal, workspace_id, workspace, [source],
            db=db, current_user=current_user, media_db=media_db, jm=jm,
            allow_paid=result.outcome != "replayed" and body.root.action != "recheck",
            complete_selection=False,
        )
        response.status_code = status.HTTP_202_ACCEPTED if result.active else status.HTTP_200_OK
        response.headers["Cache-Control"] = "no-store"
        return VectorIndexCommandResponse(
            outcome=result.outcome, job_uuid=result.job_uuid, source=projection["sources"][0],
        )
    except vector_commands.VectorCommandError as exc:
        raise HTTPException(exc.status_code, detail={"code": exc.code}) from None
    except (CharactersRAGDBError, ConflictError, InputError, RuntimeError, OSError, ValueError):
        raise HTTPException(503, detail={"code": "vector_unavailable"}) from None


router.add_api_route(
    "/{workspace_id}/sources/{source_id}/vector-index",
    index_workspace_source,
    methods=["POST"],
    dependencies=[
        Depends(_require_vector_user),
        Depends(require_permissions(WORKSPACES_SOURCES_INDEX)),
        # Grants nothing: _has_vector_grant refuses every account API key. It only stops an
        # under-scoped key with 403 before the rate limits and body validation can answer.
        Depends(require_api_key_scope("write", allow_admin_bypass=False)),
        Depends(WORKSPACES_WRITE_RATE_LIMIT),
        Depends(rbac_rate_limit("embeddings.create")),
    ],
    response_model=VectorIndexCommandResponse,
    responses={
        202: {"model": VectorIndexCommandResponse, "description": "Active admission or replay"},
        **{code: {"model": VectorIndexErrorResponse} for code in (401, 403, 404, 409, 412, 413, 422, 429, 503)},
    },
    route_class_override=_VectorCommandRoute,
    summary="Index or check an owned workspace source",
)


@router.get(
    "/{workspace_id}/sources/status",
    response_model=WorkspaceSourceStatusListResponse,
    dependencies=[Depends(require_expected_user), Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="Get workspace source ingestion and indexing status",
)
async def get_sources_status(
    workspace_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    media_db: Any | None = Depends(try_get_media_db_for_user),
    jm: JobManager | None = Depends(try_get_workspace_job_manager),
    current_user: User = Depends(get_request_user),
    principal: AuthPrincipal = Depends(get_auth_principal),
) -> WorkspaceSourceStatusListResponse:
    """Return read-computed ingestion, extraction, chunking, and indexing status."""
    workspace = _require_workspace(db, workspace_id)
    try:
        sources = db.workspace_store.list_workspace_sources(workspace_id)
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to fetch workspace source status") from exc
    payload = await _workspace_source_projection(
        principal, workspace_id, workspace, sources,
        db=db, current_user=current_user, media_db=media_db, jm=jm,
    )
    return WorkspaceSourceStatusListResponse(**payload)


@router.get(
    "/{workspace_id}/capabilities",
    response_model=WorkspaceCapabilitiesResponse,
    dependencies=[Depends(require_expected_user), Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="Get workspace capability gates",
)
async def get_workspace_capabilities(
    workspace_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    media_db: Any | None = Depends(try_get_media_db_for_user),
    jm: JobManager | None = Depends(try_get_workspace_job_manager),
    current_user: User = Depends(get_request_user),
) -> WorkspaceCapabilitiesResponse:
    """Return conservative UI capability gates for the workspace model."""
    workspace = _require_workspace(db, workspace_id)
    try:
        sources = db.workspace_store.list_workspace_sources(workspace_id)
        workspace_projection = _workspace_with_primary_root(db, workspace_id, workspace)
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to fetch workspace capabilities") from exc
    status_payload = build_source_status_projection(
        workspace_id=workspace_id,
        sources=sources,
        media_db=media_db,
        jobs=read_workspace_ingest_snapshot(
            jm,
            owner_user_id=current_user.id,
        ),
    )
    payload = build_workspace_capability_projection(
        workspace=workspace_projection,
        status_projection=status_payload,
        service_capabilities=await _service_capabilities.collect_workspace_service_capabilities(
            workspace_id=workspace_id,
            user_id=getattr(current_user, "id", None),
        ),
    )
    return WorkspaceCapabilitiesResponse(**payload)


@router.get(
    "/{workspace_id}/context",
    response_model=WorkspaceContextResponse,
    dependencies=[Depends(require_expected_user), Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="Get workspace page context",
)
async def get_workspace_context(
    workspace_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    media_db: Any | None = Depends(try_get_media_db_for_user),
    jm: JobManager | None = Depends(try_get_workspace_job_manager),
    current_user: User = Depends(get_request_user),
    principal: AuthPrincipal = Depends(get_auth_principal),
) -> WorkspaceContextResponse:
    """Return the canonical read model for the workspace page shell."""
    workspace = _require_workspace(db, workspace_id)
    try:
        sources = db.workspace_store.list_workspace_sources(workspace_id)
        workspace_projection = _workspace_with_primary_root(db, workspace_id, workspace)
        active_operations = [
            workspace_operation_response_payload(operation)
            for operation in db.workspace_store.list_active_workspace_operations(workspace_id)
        ]
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to fetch workspace context") from exc

    status_payload = await _workspace_source_projection(
        principal, workspace_id, workspace, sources,
        db=db, current_user=current_user, media_db=media_db, jm=jm,
    )
    capability_payload = build_workspace_capability_projection(
        workspace=workspace_projection,
        status_projection=status_payload,
        service_capabilities=await _service_capabilities.collect_workspace_service_capabilities(
            workspace_id=workspace_id,
            user_id=getattr(current_user, "id", None),
        ),
    )
    core_context_payload = build_workspace_core_context(
        workspace=workspace_projection,
        primary_root=workspace_projection.get("primary_root") or workspace_projection.get("project_root"),
        source_summary=status_payload.get("summary") or {},
        service_capabilities={
            "workspace_services": capability_payload.get("workspace_services") or {},
            "allowed_actions": capability_payload.get("allowed_actions") or {},
        },
        partial_errors=capability_payload.get("resolution", {}).get("partial_errors") or [],
        active_operations=active_operations,
    )
    statuses_by_id = {
        str(source_status.get("id")): source_status
        for source_status in status_payload.get("sources", [])
    }
    partial_errors: list[dict[str, str]] = []
    if media_db is None and sources:
        partial_errors.append(
            {
                "scope": "sources",
                "code": "media_db_unavailable",
                "message": "Media database is unavailable; source readiness is conservative.",
            }
        )
    if jm is None and sources:
        partial_errors.append(
            {
                "scope": "jobs",
                "code": "jobs_unavailable",
                "message": "Jobs service is unavailable; in-flight ingestion progress may be incomplete.",
            }
        )
    membership_summary = {"total": 0, "by_resource_type": {}, "by_role": {}}
    try:
        membership_summary = WorkspaceMembershipService(db).workspace_membership_summary(workspace_id)
    except (CharactersRAGDBError, WorkspaceMembershipServiceError, RuntimeError, TypeError, ValueError):
        logger.warning("Workspace membership summary unavailable for workspace {}", workspace_id)
        partial_errors.append(
            {
                "scope": "memberships",
                "code": "membership_summary_unavailable",
                "message": "Workspace membership summary is unavailable.",
            }
        )

    context_sources = [
        _context_source_payload(
            workspace_id=workspace_id,
            source=source,
            source_status=statuses_by_id.get(str(source["id"]), {}),
        )
        for source in sources
    ]
    active_jobs = status_payload["active_jobs"]
    return WorkspaceContextResponse.model_validate(
        {
            "workspace_id": workspace_id,
            "workspace_profile": str(capability_payload.get("workspace_profile") or "research"),
            "workspace_kind": str(capability_payload.get("workspace_kind") or "research_workspace"),
            "schema_version": 2,
            "generated_at": _utc_now_iso(),
            "workspace": _ws_to_response(workspace, db=db, current_user=current_user),
            "attention_state": str(core_context_payload.get("attention_state") or "needs_attention"),
            "resolution": capability_payload.get("resolution") or {},
            "project_root": capability_payload.get("project_root") or {},
            "sources": {
                "items": context_sources,
                "summary": status_payload.get("summary") or {},
            },
            "capabilities": WorkspaceCapabilitiesResponse(**capability_payload),
            "services": capability_payload.get("workspace_services") or {},
            "allowed_actions": capability_payload.get("allowed_actions") or {},
            "active_jobs": active_jobs,
            "active_operations": core_context_payload.get("active_operations") or [],
            "memberships": membership_summary,
            "partial_errors": partial_errors,
        }
    )


@router.get(
    "/{workspace_id}/roots",
    response_model=WorkspaceRootsResponse,
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="List workspace project roots",
)
async def list_workspace_roots(
    workspace_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceRootsResponse:
    """Return the read-only project root contract for a workspace."""
    _ = current_user
    try:
        workspace = _require_workspace(db, workspace_id)
        roots = db.workspace_store.list_workspace_project_roots(workspace_id)
    except HTTPException:
        raise
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to fetch workspace roots") from exc

    return _workspace_roots_response(workspace_id=workspace_id, workspace=workspace, roots=roots)


_PROJECT_INSTRUCTION_FILENAMES: tuple[str, ...] = ("AGENTS.md", "CLAUDE.md", "INSTRUCTIONS.md")
_PROJECT_INSTRUCTION_MAX_BYTES = 16_384


def _collect_workspace_instructions(
    workspace_id: str,
    roots: list[dict[str, Any]],
) -> dict[str, Any]:
    """Discover bounded read-only instruction files strictly inside verified primary host_local root."""
    primary = next(
        (
            root
            for root in roots
            if root.get("is_primary") or root.get("role") == "primary"
        ),
        roots[0] if roots else None,
    )
    if not primary:
        return {
            "workspace_id": workspace_id,
            "root_id": None,
            "root_kind": None,
            "root_path": None,
            "authority": "none",
            "items": [],
        }

    root_id = str(primary.get("root_id") or primary.get("id") or "") or None
    root_kind = (
        str(primary.get("backend") or primary.get("kind") or primary.get("root_kind") or "") or None
    )
    raw_path = (
        str(primary.get("absolute_root") or primary.get("host_path") or primary.get("path") or "").strip()
        or None
    )

    if root_kind != "host_local" or not raw_path:
        return {
            "workspace_id": workspace_id,
            "root_id": root_id,
            "root_kind": root_kind,
            "root_path": raw_path,
            "authority": "workspace_primary_root_unreadable",
            "items": [],
        }

    items: list[dict[str, Any]] = []
    resolved_root: Path | None
    try:
        resolved_root = Path(raw_path).resolve(strict=True)
        if not resolved_root.is_dir():
            resolved_root = None
    except OSError:
        resolved_root = None

    if resolved_root is not None:
        for filename in _PROJECT_INSTRUCTION_FILENAMES:
            candidate = resolved_root / filename
            try:
                resolved_file = candidate.resolve(strict=True)
                if not resolved_file.is_file() or not resolved_file.is_relative_to(resolved_root):
                    continue
                raw_bytes = resolved_file.read_bytes()
            except OSError:
                continue
            truncated = len(raw_bytes) > _PROJECT_INSTRUCTION_MAX_BYTES
            bounded = raw_bytes[:_PROJECT_INSTRUCTION_MAX_BYTES]
            items.append(
                {
                    "filename": filename,
                    "relative_path": filename,
                    "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                    "bytes": len(raw_bytes),
                    "excerpt": bounded.decode("utf-8", errors="replace"),
                    "truncated": truncated,
                }
            )

    return {
        "workspace_id": workspace_id,
        "root_id": root_id,
        "root_kind": root_kind,
        "root_path": str(resolved_root) if resolved_root is not None else raw_path,
        "authority": "workspace_primary_root",
        "items": items,
    }


@router.get(
    "/{workspace_id}/instructions",
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="Read bounded project instruction provenance for a workspace",
)
async def get_workspace_instructions(
    workspace_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Return bounded read-only project instructions provenance strictly within workspace root (X04)."""
    _ = current_user
    try:
        _require_workspace(db, workspace_id)
        roots = db.workspace_store.list_workspace_project_roots(workspace_id)
    except HTTPException:
        raise
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to fetch workspace instructions",
        ) from exc

    return _collect_workspace_instructions(workspace_id, roots)


@router.put(
    "/{workspace_id}/roots/primary",
    response_model=WorkspaceRootsResponse,
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Attach or replace the workspace primary project root",
)
async def attach_workspace_primary_root(
    workspace_id: str,
    body: WorkspacePrimaryRootAttachRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceRootsResponse:
    """Attach or replace a workspace primary project root through the root-binding service."""
    try:
        _require_workspace(db, workspace_id)
        attach_primary_workspace_root(
            db=db,
            workspace_id=workspace_id,
            user_id=str(getattr(current_user, "id", "")),
            request=WorkspaceRootAttachRequest(**body.model_dump()),
        )
        workspace = _require_workspace(db, workspace_id)
        roots = db.workspace_store.list_workspace_project_roots(workspace_id)
    except WorkspaceRootServiceError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": str(exc)},
        ) from exc
    except HTTPException:
        raise
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to attach workspace primary root",
        ) from exc

    return _workspace_roots_response(workspace_id=workspace_id, workspace=workspace, roots=roots)


@router.post(
    "/{workspace_id}/roots/primary/sandbox-volume",
    response_model=WorkspaceSandboxRootProvisionResponse,
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Provision and attach a sandbox-managed workspace root",
)
async def provision_workspace_primary_sandbox_root(
    workspace_id: str,
    body: WorkspaceSandboxRootProvisionRequest,
    response: Response,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    sandbox_volume_service: SandboxWorkspaceVolumeService = Depends(get_workspace_sandbox_volume_service),
    current_user: User = Depends(get_request_user),
) -> WorkspaceSandboxRootProvisionResponse:
    """Provision a Sandbox-owned durable volume and attach it as the primary project root."""
    key = str(idempotency_key or "").strip()
    if not key:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "workspace_idempotency_key_required",
                "message": "Idempotency-Key header is required for sandbox root provisioning.",
            },
        )
    try:
        _require_workspace(db, workspace_id)
        result = provision_and_attach_sandbox_root(
            db=db,
            sandbox_volume_service=sandbox_volume_service,
            workspace_id=workspace_id,
            user_id=str(getattr(current_user, "id", "")),
            request=body,
            idempotency_key=key,
        )
    except WorkspaceRootServiceError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": str(exc)},
        ) from exc
    except HTTPException:
        raise
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to provision workspace sandbox root",
        ) from exc

    response.status_code = result.http_status_code
    return WorkspaceSandboxRootProvisionResponse.model_validate(
        {
            "workspace_id": result.workspace_id,
            "workspace_profile": result.workspace_profile,
            "operation": WorkspaceOperationResponse(**result.operation),
            "primary_root": (_root_to_response(result.primary_root) if result.primary_root else None),
        }
    )


@router.get(
    "/{workspace_id}/operations/{operation_id}",
    response_model=WorkspaceOperationResponse,
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="Get workspace operation status",
)
async def get_workspace_operation_status(
    workspace_id: str,
    operation_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    sandbox_volume_service: SandboxWorkspaceVolumeService = Depends(get_workspace_sandbox_volume_service),
    current_user: User = Depends(get_request_user),
) -> WorkspaceOperationResponse:
    """Return a Workspace operation envelope for polling command progress."""
    try:
        _require_workspace(db, workspace_id)
        operation = db.workspace_store.get_workspace_operation(workspace_id, operation_id)
        if operation and operation["command"] == WORKSPACE_SANDBOX_ROOT_COMMAND:
            if operation["user_id"] != _user_id_for_workspace_scope(current_user):
                operation = None
            else:
                operation, _ = reconcile_sandbox_root_operation(
                    db=db, sandbox_volume_service=sandbox_volume_service, operation=operation,
                )
    except HTTPException:
        raise
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to fetch workspace operation") from exc
    if operation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "workspace_operation_not_found", "message": "Workspace operation was not found."},
        )
    return _operation_to_response(operation)


@router.post(
    "/{workspace_id}/file-inventory/scan",
    response_model=WorkspaceFileInventoryStatusResponse,
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Queue a workspace project-root file inventory scan",
)
async def queue_workspace_file_inventory_scan(
    workspace_id: str,
    body: WorkspaceFileInventoryScanRequest,
    response: Response,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    jm: JobManager | None = Depends(try_get_workspace_job_manager),
    current_user: User = Depends(get_request_user),
) -> WorkspaceFileInventoryStatusResponse:
    """Queue a metadata-only inventory scan for the workspace primary root."""
    _require_workspace(db, workspace_id)
    root = db.workspace_store.get_workspace_primary_root(workspace_id)
    if root is None:
        raise _workspace_file_inventory_no_root_conflict()
    if body.expected_root_version is not None and int(root.get("version") or 0) != body.expected_root_version:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "root_version_mismatch",
                "message": "Workspace project root version does not match expected_root_version.",
            },
        )

    policy = build_inventory_ignore_policy()
    try:
        current_status = db.workspace_store.get_workspace_file_inventory_status(
            workspace_id,
            policy_fingerprint=policy.fingerprint,
        )
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to fetch workspace file inventory status",
        ) from exc
    if not body.force and current_status.get("state") == "current":
        response.status_code = status.HTTP_200_OK
        return _workspace_file_inventory_status_response(current_status)

    if jm is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "jobs_unavailable",
                "message": "Jobs unavailable for workspace file inventory scans.",
            },
        )

    try:
        result = enqueue_workspace_file_inventory_scan_job(
            db=db,
            workspace_id=workspace_id,
            root_id=str(root["root_id"]),
            root_version=int(root["version"]),
            policy_fingerprint=policy.fingerprint,
            requested_by=str(getattr(current_user, "id", "")),
            owner_user_id=str(getattr(current_user, "id", "")),
            job_manager=jm,
        )
    except WorkspaceFileInventoryEnqueueError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": exc.error_code,
                "message": "Jobs unavailable for workspace file inventory scans.",
            },
        ) from exc
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(
            exc,
            input_status=status.HTTP_422_UNPROCESSABLE_ENTITY,
            default_detail="Failed to queue workspace file inventory scan",
        ) from exc

    response.status_code = status.HTTP_202_ACCEPTED
    return _workspace_file_inventory_status_response(
        result["status"],
        job=result.get("job"),
    )


@router.get(
    "/{workspace_id}/file-inventory/status",
    response_model=WorkspaceFileInventoryStatusResponse,
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="Get workspace project-root file inventory status",
)
async def get_workspace_file_inventory_status(
    workspace_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    jm: JobManager | None = Depends(try_get_workspace_job_manager),
    current_user: User = Depends(get_request_user),
) -> WorkspaceFileInventoryStatusResponse:
    """Return the latest durable file inventory scan status."""
    _ = current_user
    _require_workspace(db, workspace_id)
    try:
        status_payload = db.workspace_store.get_workspace_file_inventory_status(
            workspace_id,
            policy_fingerprint=build_inventory_ignore_policy().fingerprint,
        )
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to fetch workspace file inventory status",
        ) from exc
    job = _safe_get_job(jm, status_payload.get("job_id"))
    return _workspace_file_inventory_status_response(status_payload, job=job)


@router.get(
    "/{workspace_id}/file-inventory/items",
    response_model=WorkspaceFileInventoryItemsResponse,
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="List workspace project-root file inventory items",
)
async def list_workspace_file_inventory_items(
    workspace_id: str,
    prefix: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    cursor: str | None = Query(default=None),
    include_ignored: bool = Query(default=False),
    entry_kind: WorkspaceFileInventoryEntryKind | None = Query(default=None),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceFileInventoryItemsResponse:
    """Return redacted, project-root-relative inventory items."""
    _ = current_user
    _require_workspace(db, workspace_id)
    root = db.workspace_store.get_workspace_primary_root(workspace_id)
    if root is None:
        raise _workspace_file_inventory_no_root_conflict()
    try:
        page = db.workspace_store.list_workspace_file_inventory_items(
            workspace_id,
            prefix=prefix,
            cursor=cursor,
            limit=limit,
            include_ignored=include_ignored,
            entry_kind=entry_kind,
        )
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(
            exc,
            input_status=status.HTTP_422_UNPROCESSABLE_ENTITY,
            default_detail="Failed to list workspace file inventory items",
        ) from exc
    return WorkspaceFileInventoryItemsResponse(
        workspace_id=workspace_id,
        root_id=root.get("root_id"),
        items=page.get("items") or [],
        next_cursor=page.get("next_cursor"),
        limit=limit,
    )


@router.get(
    "/{workspace_id}/sources/{source_id}/preview",
    response_model=WorkspaceSourcePreviewResponse,
    dependencies=[Depends(require_expected_user), Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="Preview workspace source content and evidence",
)
async def get_source_preview(
    workspace_id: str,
    source_id: str,
    max_chars: int = Query(default=3000, ge=1, le=12000),
    chunk_limit: int = Query(default=3, ge=0, le=10),
    version_number: int | None = Query(default=None, ge=1),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    media_db: Any | None = Depends(try_get_media_db_for_user),
    jm: JobManager | None = Depends(try_get_workspace_job_manager),
    current_user: User = Depends(get_request_user),
) -> WorkspaceSourcePreviewResponse:
    """Return bounded captured text and chunk evidence for one workspace source."""
    _require_workspace(db, workspace_id)
    try:
        sources = db.workspace_store.list_workspace_sources(workspace_id)
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to fetch workspace source preview") from exc
    source = _find_source_in_workspace(sources, source_id)
    if source is None:
        raise HTTPException(status_code=404, detail="Workspace source not found")

    status_payload = build_source_status_projection(
        workspace_id=workspace_id,
        sources=[source],
        media_db=media_db,
        jobs=read_workspace_ingest_snapshot(
            jm,
            owner_user_id=current_user.id,
        ),
    )
    source_status = (status_payload.get("sources") or [{}])[0]
    payload = build_workspace_source_preview(
        workspace_id=workspace_id,
        source=source,
        source_status=source_status,
        media_db=media_db,
        max_chars=max_chars,
        chunk_limit=chunk_limit,
        version_number=version_number,
    )
    if version_number is not None and not payload["content_available"]:
        raise HTTPException(status_code=404, detail="Workspace source document version unavailable")
    return WorkspaceSourcePreviewResponse(**payload)


@router.post(
    "/{workspace_id}/sources",
    response_model=WorkspaceSourceResponse,
    status_code=201,
    dependencies=[Depends(require_expected_user_if_present), Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Add source to workspace",
)
async def add_source(
    workspace_id: str,
    body: WorkspaceSourceCreateRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    jm: JobManager | None = Depends(try_get_workspace_job_manager),
    current_user: User = Depends(get_request_user),
) -> WorkspaceSourceResponse:
    """Add a media source to a workspace."""
    _require_workspace(db, workspace_id)
    try:
        src = db.workspace_store.add_workspace_source(workspace_id, body.model_dump(exclude_unset=True))
        _enqueue_workspace_source_ingest_job(
            jm=jm,
            current_user=current_user,
            workspace_id=workspace_id,
            src=src,
        )
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to add workspace source") from exc
    return _src_to_response(src)


@router.put(
    "/{workspace_id}/sources/selection",
    response_model=StatusResponse,
    dependencies=[Depends(require_expected_user_if_present), Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Batch-update source selection",
)
async def update_source_selection(
    workspace_id: str,
    body: WorkspaceSourceSelectionRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> StatusResponse:
    """Set which sources are selected in a workspace (batch operation)."""
    _require_workspace(db, workspace_id)
    try:
        db.workspace_store.update_workspace_source_selection(workspace_id, **body.model_dump(exclude_unset=True))
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(
            exc, default_detail="Failed to update workspace source selection"
        ) from exc
    return StatusResponse()


@router.patch(
    "/{workspace_id}/sources/layout",
    response_model=StatusResponse,
    dependencies=[Depends(require_expected_user_if_present), Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Conditionally reorder and unlink workspace sources",
)
async def edit_source_layout(
    workspace_id: str,
    body: WorkspaceSourceLayoutRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> StatusResponse:
    """Apply the browser's explicit edits against its observed native source revision."""
    _require_workspace(db, workspace_id)
    try:
        db.workspace_store.apply_source_layout(workspace_id, body.expected_revision, body.ordered_ids, body.remove_ids)
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to update source layout") from exc
    return StatusResponse()


@router.put(
    "/{workspace_id}/sources/reorder",
    response_model=StatusResponse,
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Reorder workspace sources",
)
async def reorder_sources(
    workspace_id: str,
    body: WorkspaceSourceReorderRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> StatusResponse:
    """Reorder workspace sources by providing an ordered list of IDs."""
    _require_workspace(db, workspace_id)
    try:
        db.workspace_store.reorder_workspace_sources(workspace_id, body.ordered_ids)
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to reorder workspace sources") from exc
    return StatusResponse()


@router.put(
    "/{workspace_id}/sources/review-state",
    response_model=list[WorkspaceSourceResponse],
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Batch-update workspace source review state",
)
async def update_source_review_states(
    workspace_id: str,
    body: WorkspaceSourceReviewStateBatchRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> list[WorkspaceSourceResponse]:
    """Set the review state for selected workspace sources atomically."""
    _require_workspace(db, workspace_id)
    try:
        sources = db.workspace_store.update_workspace_source_review_states(
            workspace_id,
            body.source_ids,
            body.review_state,
            str(getattr(current_user, "id", "")),
        )
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to update workspace source review state",
        ) from exc
    return [_src_to_response(source) for source in sources]


@router.put(
    "/{workspace_id}/sources/{source_id}",
    response_model=WorkspaceSourceResponse,
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Update workspace source",
)
async def update_source(
    workspace_id: str,
    source_id: str,
    body: WorkspaceSourceUpdateRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceSourceResponse:
    """Update a workspace source with optimistic locking."""
    _require_workspace(db, workspace_id)
    updates = body.model_dump(exclude_unset=True, exclude={"version"})
    if updates.get("review_state") is None:
        updates.pop("review_state", None)
    actor_kwargs = (
        {"actor_user_id": str(getattr(current_user, "id", ""))}
        if "review_state" in updates
        else {}
    )
    try:
        src = db.workspace_store.update_workspace_source(
            workspace_id,
            source_id,
            updates,
            expected_version=body.version,
            **actor_kwargs,
        )
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to update workspace source") from exc
    return _src_to_response(src)


@router.delete(
    "/{workspace_id}/sources/{source_id}",
    status_code=204,
    dependencies=[Depends(WORKSPACES_DELETE_RATE_LIMIT)],
    summary="Delete workspace source",
)
async def delete_source(
    workspace_id: str,
    source_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Remove a source from a workspace."""
    _require_workspace(db, workspace_id)
    try:
        db.workspace_store.delete_workspace_source(workspace_id, source_id)
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to delete workspace source") from exc


# ── Outputs ─────────────────────────────────────────────────────

@router.post(
    "/{workspace_id}/outputs",
    response_model=ResearchWorkspaceOutputSubmitResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Generate a Research Workspace media output",
)
async def submit_workspace_output(
    workspace_id: str,
    body: ResearchWorkspaceOutputSubmitRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    jm: JobManager | None = Depends(try_get_workspace_job_manager),
    current_user: User = Depends(get_request_user),
) -> ResearchWorkspaceOutputSubmitResponse:
    try:
        _require_workspace(db, workspace_id)
        if jm is None:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="jobs_unavailable")
        return submit_research_workspace_output_job(
            workspace_id=workspace_id,
            request=body,
            workspace_db=db,
            job_manager=jm,
            user_id=current_user.id,
        )
    except ResearchWorkspaceOutputJobError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.public_code) from exc
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to submit workspace output job") from exc


@router.get(
    "/{workspace_id}/outputs/{job_id}",
    response_model=ResearchWorkspaceOutputStatusResponse,
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="Get a Research Workspace media output job",
)
async def get_workspace_output_status(
    workspace_id: str,
    job_id: int,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    jm: JobManager | None = Depends(try_get_workspace_job_manager),
    current_user: User = Depends(get_request_user),
) -> ResearchWorkspaceOutputStatusResponse:
    try:
        _require_workspace(db, workspace_id)
        if jm is None:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="jobs_unavailable")
        return get_research_workspace_output_job_status(
            workspace_id=workspace_id,
            job_id=job_id,
            workspace_db=db,
            job_manager=jm,
            user_id=current_user.id,
        )
    except ResearchWorkspaceOutputJobError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.public_code) from exc
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to fetch workspace output job") from exc


# ── Artifacts ───────────────────────────────────────────────────

@router.get(
    "/{workspace_id}/artifacts",
    response_model=list[WorkspaceArtifactResponse],
    dependencies=[Depends(require_expected_user), Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="List workspace artifacts",
)
async def list_artifacts(
    workspace_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> list[WorkspaceArtifactResponse]:
    """List all artifacts belonging to a workspace."""
    _require_workspace(db, workspace_id)
    try:
        artifacts = db.workspace_store.list_workspace_artifacts(workspace_id)
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to fetch workspace artifacts") from exc
    return [_art_to_response(a) for a in artifacts]


@router.post(
    "/{workspace_id}/artifacts",
    response_model=WorkspaceArtifactResponse,
    status_code=201,
    dependencies=[Depends(require_expected_user), Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Add artifact to workspace",
)
async def add_artifact(
    workspace_id: str,
    body: WorkspaceArtifactCreateRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceArtifactResponse:
    """Add an artifact to a workspace."""
    _require_workspace(db, workspace_id)
    if "studioFile" in body.version_metadata:
        raise HTTPException(status_code=422, detail="Attach the Studio original through the file endpoint")
    try:
        art = db.workspace_store.add_workspace_artifact(workspace_id, body.model_dump())
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to add workspace artifact") from exc
    return _art_to_response(art)


@router.put(
    "/{workspace_id}/artifacts/{artifact_id}",
    response_model=WorkspaceArtifactResponse,
    dependencies=[Depends(require_expected_user), Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Update workspace artifact",
)
async def update_artifact(
    workspace_id: str,
    artifact_id: str,
    body: WorkspaceArtifactUpdateRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceArtifactResponse:
    """Update a workspace artifact with optimistic locking."""
    _require_workspace(db, workspace_id)
    updates = body.model_dump(exclude_unset=True, exclude={"version"})
    try:
        if "version_metadata" in updates:
            # A metadata-only editor may predate file support. Carry the verified
            # manifest forward, and never let metadata select different bytes.
            prior = db.workspace_store.get_workspace_artifact(workspace_id, artifact_id)
            if prior and prior["version"] == body.version:
                metadata = updates["version_metadata"] or {}
                original = prior["version_metadata"].get("studioFile")
                if "studioFile" in metadata and (original is None or metadata["studioFile"] != original):
                    raise HTTPException(status_code=422, detail="Replace the Studio original through the file endpoint")
                if original is not None:
                    updates["version_metadata"] = {**metadata, "studioFile": original}
        art = await run_in_threadpool(
            db.workspace_store.update_workspace_artifact,
            workspace_id,
            artifact_id,
            updates,
            expected_version=body.version,
        )
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to update workspace artifact") from exc
    return _art_to_response(art)


def _require_artifact_owner(db: CharactersRAGDB, current_user: User) -> None:
    if _request_user_id(current_user) != db.owner_user_id:
        raise HTTPException(status_code=403, detail="Workspace owner required")


@router.get(
    "/{workspace_id}/artifacts/{artifact_id}/studio-history",
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT), Depends(require_expected_user_if_present)],
    summary="List saved Studio versions",
)
def get_studio_history(
    workspace_id: str,
    artifact_id: str,
    response: Response,
    version: int = Query(ge=1),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> dict:
    """Return passive versions up to the exact draft opened by the owner."""
    _require_artifact_owner(db, current_user)
    try:
        versions = research_studio_history.versions(db, workspace_id, artifact_id, version)
    except BookmarkSelectionError:
        raise HTTPException(status_code=404, detail="Studio history unavailable") from None
    except (BookmarkConflict, ConflictError):
        raise HTTPException(status_code=409, detail="Review the latest Studio draft before opening history") from None
    except (ValueError, InputError):
        raise HTTPException(status_code=422, detail="Invalid Studio history") from None
    response.headers["Cache-Control"] = "private, no-store"
    return {"workspace_id": workspace_id, "artifact_id": artifact_id, "version": version, "versions": versions}


@router.post(
    "/{workspace_id}/artifacts/{artifact_id}/studio-history/{number}/restore",
    response_model=WorkspaceArtifactResponse,
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT), Depends(require_expected_user_if_present)],
    summary="Restore a saved Studio version",
)
def restore_studio_version(
    workspace_id: str,
    artifact_id: str,
    number: int,
    version: int = Query(ge=1),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceArtifactResponse:
    """Save a prior Studio snapshot as a new draft without losing intervening versions."""
    _require_artifact_owner(db, current_user)
    try:
        restored = research_studio_history.restore_version(db, workspace_id, artifact_id, version, number)
    except BookmarkSelectionError:
        raise HTTPException(status_code=404, detail="Studio version unavailable") from None
    except (BookmarkConflict, ConflictError):
        raise HTTPException(status_code=409, detail="Review the latest Studio draft before restoring") from None
    except (ValueError, InputError):
        raise HTTPException(status_code=422, detail="Invalid Studio history") from None
    return _art_to_response(restored)


@router.put(
    "/{workspace_id}/artifacts/{artifact_id}/file",
    response_model=WorkspaceArtifactResponse,
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT), Depends(require_expected_user_if_present)],
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
        }
    },
)
async def put_artifact_file(
    workspace_id: str,
    artifact_id: str,
    request: Request,
    version: int = Query(ge=0),
    filename: str = Query(min_length=1, max_length=255),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceArtifactResponse:
    """Create a JSON presentation at version zero or replace the current Studio draft file."""
    _require_artifact_owner(db, current_user)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_FILE_BYTES:
            raise HTTPException(status_code=413, detail="Studio file exceeds the size limit")
        body.extend(chunk)
    try:
        artifact = await run_in_threadpool(
            research_studio_exchange.save_native_file, db, workspace_id, artifact_id, version, filename, bytes(body)
        )
    except BookmarkSelectionError:
        raise HTTPException(status_code=404, detail="Workspace artifact unavailable") from None
    except (BookmarkConflict, ConflictError):
        raise HTTPException(status_code=409, detail="Review the latest Studio draft before saving") from None
    except (ValueError, InputError):
        raise HTTPException(status_code=422, detail="Invalid Studio file") from None
    return _art_to_response(artifact)


@router.get(
    "/{workspace_id}/artifacts/{artifact_id}/file",
    response_class=Response,
    responses={200: {"content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}}},
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT), Depends(require_expected_user_if_present)],
)
def get_artifact_file(
    workspace_id: str,
    artifact_id: str,
    version: int = Query(ge=1),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> Response:
    """Download only the owner's verified original for the requested current version."""
    _require_artifact_owner(db, current_user)
    try:
        descriptor, data = research_studio_exchange.read_native_file(db, workspace_id, artifact_id, version)
    except BookmarkConflict:
        raise HTTPException(status_code=409, detail="Workspace artifact revision unavailable") from None
    except ValueError:
        raise HTTPException(status_code=404, detail="Workspace artifact file unavailable") from None
    return Response(
        data,
        media_type=descriptor["mime_type"],
        headers={
            "Content-Disposition": "attachment; filename*=UTF-8''" + quote(descriptor["display_name"], safe=""),
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, no-store",
        },
    )


@router.post(
    "/{workspace_id}/artifacts/{artifact_id}/exports",
    response_model=WorkspaceArtifactExportResponse,
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Export accepted workspace artifact version",
)
async def export_artifact(
    workspace_id: str,
    artifact_id: str,
    body: WorkspaceArtifactExportRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceArtifactExportResponse:
    """Export an accepted workspace artifact version as Markdown, HTML, or JSON."""
    try:
        _require_workspace(db, workspace_id)
        artifact = _workspace_artifact_version_for_export(
            db,
            workspace_id,
            artifact_id,
            body.artifact_version_id,
        )
        payload = export_workspace_artifact_version(artifact, export_format=body.format)
        db.workspace_store.append_workspace_artifact_export_ref(workspace_id, artifact_id, payload["export_ref"])
    except WorkspaceArtifactExportStateError as exc:
        logger.warning(
            "Workspace artifact export rejected: workspace_id={} artifact_id={} artifact_version_id={} "
            "format={} reason={}",
            workspace_id,
            artifact_id,
            body.artifact_version_id,
            body.format,
            str(exc),
        )
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        logger.exception(
            "Workspace artifact export failed: workspace_id={} artifact_id={} artifact_version_id={} format={}",
            workspace_id,
            artifact_id,
            body.artifact_version_id,
            body.format,
        )
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to export workspace artifact",
            log_error=False,
        ) from exc
    return WorkspaceArtifactExportResponse(**payload)


@router.delete(
    "/{workspace_id}/artifacts/{artifact_id}",
    status_code=204,
    dependencies=[Depends(WORKSPACES_DELETE_RATE_LIMIT)],
    summary="Delete workspace artifact",
)
async def delete_artifact(
    workspace_id: str,
    artifact_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Remove an artifact from a workspace."""
    _require_workspace(db, workspace_id)
    try:
        db.workspace_store.delete_workspace_artifact(workspace_id, artifact_id)
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to delete workspace artifact") from exc


# ── Notes ───────────────────────────────────────────────────────

@router.get(
    "/{workspace_id}/notes",
    response_model=list[WorkspaceNoteResponse],
    dependencies=[Depends(require_expected_user), Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="List workspace notes",
)
async def list_notes(
    workspace_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> list[WorkspaceNoteResponse]:
    """List all notes belonging to a workspace."""
    _require_workspace(db, workspace_id)
    try:
        notes = db.workspace_store.list_workspace_notes(workspace_id)
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to fetch workspace notes") from exc
    return [_note_to_response(n) for n in notes]


@router.post(
    "/{workspace_id}/notes",
    response_model=WorkspaceNoteResponse,
    status_code=201,
    dependencies=[Depends(require_expected_user), Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Add note to workspace",
)
async def add_note(
    workspace_id: str,
    body: WorkspaceNoteCreateRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceNoteResponse:
    """Add a note to a workspace."""
    _require_workspace(db, workspace_id)
    try:
        note = db.workspace_store.add_workspace_note(workspace_id, body.model_dump())
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to add workspace note") from exc
    return _note_to_response(note)


@router.put(
    "/{workspace_id}/notes/{note_id}",
    response_model=WorkspaceNoteResponse,
    dependencies=[Depends(require_expected_user), Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Update workspace note",
)
async def update_note(
    workspace_id: str,
    note_id: int,
    body: WorkspaceNoteUpdateRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> WorkspaceNoteResponse:
    """Update a workspace note with optimistic locking."""
    _require_workspace(db, workspace_id)
    updates = body.model_dump(exclude_unset=True, exclude={"version", "keywords"})
    if "keywords" in body.model_fields_set and "keywords_json" not in updates:
        updates["keywords_json"] = json.dumps(body.keywords)
    try:
        note = db.workspace_store.update_workspace_note(workspace_id, note_id, updates, expected_version=body.version)
    except ResearchQuickNoteCheckpointPending as exc:
        raise HTTPException(status_code=503, detail="Research Note checkpoint pending. Retry the same update.") from exc
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to update workspace note") from exc
    return _note_to_response(note)


@router.delete(
    "/{workspace_id}/notes/{note_id}",
    status_code=204,
    dependencies=[Depends(require_expected_user), Depends(WORKSPACES_DELETE_RATE_LIMIT)],
    summary="Delete workspace note",
)
async def delete_note(
    workspace_id: str,
    note_id: int,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Remove a note from a workspace."""
    _require_workspace(db, workspace_id)
    try:
        db.workspace_store.delete_workspace_note(workspace_id, note_id)
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to delete workspace note") from exc


@router.delete(
    "/{workspace_id}/notes/{note_id}/versions/{expected_version}", status_code=204,
    dependencies=[Depends(require_expected_user_if_present), Depends(WORKSPACES_DELETE_RATE_LIMIT)], summary="Remove the observed workspace note association",
)
async def unlink_workspace_note_version(
    workspace_id: str, note_id: int, expected_version: int,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    _require_workspace(db, workspace_id)
    try:
        db.workspace_store.delete_workspace_note(workspace_id, note_id, expected_version=expected_version)
    except (ConflictError, InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Workspace note changed") from exc


# ── Horizon 3: Scratch, Files, Turn Diffs, Persistent PTY & Worktrees ────────


from tldw_Server_API.app.core.DB_Management.chacha.keyword_publication import chacha_in_transaction
from tldw_Server_API.app.core.Workspaces.pty_terminal_manager import (
    HOST_PTY_UNAVAILABLE,
    PTYQuotaExceededError,
    PTYSessionManager,
    host_pty_supported,
)
from tldw_Server_API.app.core.Workspaces.scratch_workspace_service import ScratchWorkspaceService
from tldw_Server_API.app.core.Workspaces.subagent_worktree_service import (
    SubagentWorktreeService,
    WorktreeConflictError,
)
from tldw_Server_API.app.core.Workspaces.turn_diff_service import (
    TurnDiffConflictError,
    TurnDiffService,
)

_PTY_MANAGER = PTYSessionManager()
_PTY_UNSUPPORTED_CODE = "workspace_pty_unsupported_platform"


def _is_workspace_pty_enabled() -> bool:
    """Host-local workspace PTY terminals require explicit server opt-in."""
    return workspace_pty_enabled()


def _is_user_admin_principal(current_user: Any) -> bool:
    if bool(getattr(current_user, "is_admin", False)):
        return True
    role = str(getattr(current_user, "role", "") or "").strip().lower()
    if role == "admin":
        return True
    roles = getattr(current_user, "roles", None) or []
    return any(str(r or "").strip().lower() == "admin" for r in roles)


def _require_workspace_pty_access(current_user: User) -> None:
    """Enforce explicit opt-in AND single-user or admin authorization for host PTY shells."""
    if not _is_workspace_pty_enabled():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "workspace_pty_disabled",
                "message": "Workspace host PTY terminals are disabled on this server.",
            },
        )
    from tldw_Server_API.app.core.AuthNZ.settings import is_single_user_mode

    if is_single_user_mode() or _is_user_admin_principal(current_user):
        return
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail={
            "code": "workspace_pty_admin_required",
            "message": "Workspace host PTY terminals require single-user mode or administrator privileges.",
        },
    )


def _require_workspace_pty_platform() -> None:
    if not host_pty_supported():
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail={"code": _PTY_UNSUPPORTED_CODE, "message": HOST_PTY_UNAVAILABLE},
        )


def get_pty_session_manager() -> PTYSessionManager:
    """Return the process-wide persistent PTY session manager."""
    return _PTY_MANAGER


def _workspace_user_id_int(current_user: User) -> int:
    uid = getattr(current_user, "id_int", None)
    if uid is not None:
        return int(uid)
    try:
        return int(current_user.id)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Numeric user ID required") from exc


def _require_workspace_open(db: CharactersRAGDB, workspace_id: str) -> dict[str, Any]:
    """Enforce ADR-050 close fence on mutating workspace operations."""
    ws = _require_workspace(db, workspace_id)
    if bool(ws.get("native_chat_admission_closed")) or bool(ws.get("deleted")):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "workspace_closing",
                "message": "Workspace is closing or deleted; mutating operations are fenced.",
            },
        )
    return ws


def _resolve_workspace_root_path(db: CharactersRAGDB, workspace_id: str) -> Path:
    root = db.workspace_store.get_workspace_primary_root(workspace_id)
    if not isinstance(root, dict):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "workspace_no_root", "message": "Workspace has no primary project root."},
        )
    raw = str(root.get("absolute_root") or root.get("host_path") or "").strip()
    if not raw:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "workspace_root_unresolved", "message": "Workspace primary root path is empty."},
        )
    resolved = Path(raw).resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "workspace_root_missing", "message": "Workspace primary root directory does not exist."},
        )
    return resolved


class ScratchWorkspaceCreateRequest(BaseModel):
    session_key: str = Field(..., min_length=1, max_length=256)
    ttl_hours: int = Field(default=72, ge=1, le=720)


class ScratchWorkspacePromoteRequest(BaseModel):
    workspace_name: str = Field(default="Promoted Scratch", min_length=1, max_length=200)
    workspace_id: str | None = None


class TurnDiffRecordRequest(BaseModel):
    before_contents: dict[str, str | None] = Field(default_factory=dict)


class TurnDiffFeedbackRequest(BaseModel):
    file_path: str = Field(..., min_length=1)
    hunk_index: int = Field(default=0, ge=0)
    line_number: int | None = Field(default=None, ge=1)
    comment: str = Field(..., min_length=1, max_length=4000)


class TurnDiffUndoRequest(BaseModel):
    paths: list[str] | None = None
    expected_new_sha256_by_path: dict[str, str | None] | None = None


class WorkspaceTerminalCreateRequest(BaseModel):
    authority_lane: str = Field(default="user_cli")
    cols: int = Field(default=120, ge=20, le=500)
    rows: int = Field(default=32, ge=5, le=200)


class WorkspaceWorktreeCreateRequest(BaseModel):
    parent_session_id: str = Field(..., min_length=1)
    child_session_id: str = Field(..., min_length=1)


class WorkspaceWorktreeApplyRequest(BaseModel):
    expected_base_commit: str | None = None


@router.post(
    "/scratch",
    status_code=201,
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Create or retrieve isolated per-session scratch workspace",
)
async def create_scratch_workspace(
    body: ScratchWorkspaceCreateRequest,
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    svc = ScratchWorkspaceService(user_id=_workspace_user_id_int(current_user))
    try:
        return await run_in_threadpool(
            lambda: svc.get_or_create(session_key=body.session_key, ttl_hours=body.ttl_hours)
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/scratch/{scratch_id}/promote",
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Promote a private scratch workspace to a canonical Workspace",
)
async def promote_scratch_workspace(
    scratch_id: str,
    body: ScratchWorkspacePromoteRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    svc = ScratchWorkspaceService(user_id=_workspace_user_id_int(current_user))
    try:
        return await run_in_threadpool(
            lambda: svc.promote_to_workspace(
                scratch_id=scratch_id,
                chacha_db=db,
                workspace_name=body.workspace_name,
                workspace_id=body.workspace_id,
            )
        )
    except WorkspaceRootServiceError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": str(exc)},
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete(
    "/scratch/{scratch_id}",
    dependencies=[Depends(WORKSPACES_DELETE_RATE_LIMIT)],
    summary="Clean up a private scratch workspace",
)
async def delete_scratch_workspace(
    scratch_id: str,
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    svc = ScratchWorkspaceService(user_id=_workspace_user_id_int(current_user))
    return await run_in_threadpool(lambda: svc.cleanup_scratch(scratch_id))


@router.get(
    "/{workspace_id}/files/read",
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="Read a workspace-confined file",
)
async def read_workspace_file(
    workspace_id: str,
    path: str = Query(..., min_length=1),
    max_bytes: int = Query(default=131072, ge=1, le=1048576),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    _ = current_user
    _require_workspace(db, workspace_id)
    root_dir = _resolve_workspace_root_path(db, workspace_id)
    target = (root_dir / path).resolve()
    if not target.is_relative_to(root_dir):
        raise HTTPException(status_code=403, detail={"code": "path_escape", "message": "Path escapes workspace root."})
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    raw = target.read_bytes()
    truncated = len(raw) > max_bytes
    sliced = raw[:max_bytes]
    return {
        "workspace_id": workspace_id,
        "path": str(target.relative_to(root_dir)),
        "content": sliced.decode("utf-8", errors="replace"),
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "truncated": truncated,
    }


@router.get(
    "/{workspace_id}/files/search",
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="Search text inside workspace-confined files",
)
async def search_workspace_files(
    workspace_id: str,
    q: str = Query(..., min_length=1, max_length=256),
    max_results: int = Query(default=50, ge=1, le=200),
    max_file_bytes: int = Query(default=262144, ge=1024, le=1048576),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    _ = current_user
    _require_workspace(db, workspace_id)
    root_dir = _resolve_workspace_root_path(db, workspace_id)
    needle = q.lower()

    def _scan() -> list[dict[str, Any]]:
        matches: list[dict[str, Any]] = []
        skip_dirs = {".git", "node_modules", ".venv", "__pycache__", ".next"}
        for candidate in sorted(root_dir.rglob("*")):
            if len(matches) >= max_results:
                break
            if any(part in skip_dirs for part in candidate.parts):
                continue
            if not candidate.is_file() or candidate.is_symlink():
                continue
            try:
                resolved = candidate.resolve()
                if not resolved.is_relative_to(root_dir):
                    continue
                if resolved.stat().st_size > max_file_bytes:
                    continue
                text = resolved.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = str(resolved.relative_to(root_dir))
            for line_no, line in enumerate(text.splitlines(), start=1):
                if needle in line.lower():
                    matches.append({"path": rel, "line": line_no, "text": line[:300]})
                    if len(matches) >= max_results:
                        break
        return matches

    results = await run_in_threadpool(_scan)
    return {"workspace_id": workspace_id, "query": q, "matches": results}


@router.get(
    "/{workspace_id}/turns/{attempt_id}/diff",
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="Get persisted per-turn unified diff and anchored feedback",
)
async def get_workspace_turn_diff(
    workspace_id: str,
    attempt_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    _require_workspace(db, workspace_id)
    svc = TurnDiffService(user_id=_workspace_user_id_int(current_user))
    diff_doc = await run_in_threadpool(lambda: svc.get_turn_diff(workspace_id=workspace_id, attempt_id=attempt_id))
    if diff_doc is None:
        raise HTTPException(status_code=404, detail="Turn diff not found")
    return diff_doc


@router.post(
    "/{workspace_id}/turns/{attempt_id}/diff",
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Record a per-turn diff snapshot",
)
async def record_workspace_turn_diff(
    workspace_id: str,
    attempt_id: str,
    body: TurnDiffRecordRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    _require_workspace_open(db, workspace_id)
    root_dir = _resolve_workspace_root_path(db, workspace_id)
    svc = TurnDiffService(user_id=_workspace_user_id_int(current_user))
    try:
        return await run_in_threadpool(
            lambda: svc.record_turn_diff(
                workspace_id=workspace_id,
                attempt_id=attempt_id,
                root_path=root_dir,
                before_contents=body.before_contents,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/{workspace_id}/turns/{attempt_id}/feedback",
    status_code=201,
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Attach anchored hunk/line review feedback to a turn diff",
)
async def add_workspace_turn_diff_feedback(
    workspace_id: str,
    attempt_id: str,
    body: TurnDiffFeedbackRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    _require_workspace_open(db, workspace_id)
    svc = TurnDiffService(user_id=_workspace_user_id_int(current_user))
    try:
        return await run_in_threadpool(
            lambda: svc.add_feedback(
                workspace_id=workspace_id,
                attempt_id=attempt_id,
                file_path=body.file_path,
                hunk_index=body.hunk_index,
                line_number=body.line_number,
                comment=body.comment,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/{workspace_id}/turns/{attempt_id}/undo",
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Execute sha256-guarded undo for a turn diff",
)
async def undo_workspace_turn_diff(
    workspace_id: str,
    attempt_id: str,
    body: TurnDiffUndoRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    _require_workspace_open(db, workspace_id)
    svc = TurnDiffService(user_id=_workspace_user_id_int(current_user))
    try:
        return await run_in_threadpool(
            lambda: svc.guarded_undo(
                workspace_id=workspace_id,
                attempt_id=attempt_id,
                paths=body.paths,
                expected_new_sha256_by_path=body.expected_new_sha256_by_path,
            )
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except TurnDiffConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": exc.code,
                "message": str(exc),
                "path": exc.path,
                "expected_sha256": exc.expected_sha256,
                "actual_sha256": exc.actual_sha256,
            },
        ) from exc


@router.get(
    "/{workspace_id}/terminals",
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="List persistent PTY terminals for a workspace",
)
async def list_workspace_terminals(
    workspace_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    _require_workspace_pty_access(current_user)
    _require_workspace(db, workspace_id)
    _require_workspace_pty_platform()
    uid = _workspace_user_id_int(current_user)
    return {
        "workspace_id": workspace_id,
        "terminals": _PTY_MANAGER.list_terminals(user_id=uid, workspace_id=workspace_id),
    }


@router.post(
    "/{workspace_id}/terminals",
    status_code=201,
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Spawn a persistent reattachable PTY terminal for a workspace",
)
async def create_workspace_terminal(
    workspace_id: str,
    body: WorkspaceTerminalCreateRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    _require_workspace_pty_access(current_user)
    _require_workspace_open(db, workspace_id)
    root_dir = _resolve_workspace_root_path(db, workspace_id)
    _require_workspace_pty_platform()
    uid = _workspace_user_id_int(current_user)
    try:
        return await run_in_threadpool(
            lambda: _PTY_MANAGER.create_terminal(
                user_id=uid,
                workspace_id=workspace_id,
                cwd=root_dir,
                authority_lane=body.authority_lane,
                cols=body.cols,
                rows=body.rows,
            )
        )
    except PTYQuotaExceededError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={"code": exc.code, "message": exc.message},
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete(
    "/{workspace_id}/terminals/{terminal_id}",
    dependencies=[Depends(WORKSPACES_DELETE_RATE_LIMIT)],
    summary="Explicitly close a workspace PTY terminal",
)
async def close_workspace_terminal(
    workspace_id: str,
    terminal_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    _require_workspace_pty_access(current_user)
    _require_workspace(db, workspace_id)
    _require_workspace_pty_platform()
    uid = _workspace_user_id_int(current_user)
    try:
        return await run_in_threadpool(
            lambda: _PTY_MANAGER.close_terminal(
                terminal_id=terminal_id,
                user_id=uid,
                workspace_id=workspace_id,
            )
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.websocket("/{workspace_id}/terminals/{terminal_id}/stream")
async def stream_workspace_terminal(
    websocket: WebSocket,
    workspace_id: str,
    terminal_id: str,
    from_seq: int = Query(default=0, ge=0),
) -> None:
    """Bidirectional persistent PTY stream with scrollback replay and detach-safe lifecycle."""
    from tldw_Server_API.app.core.AuthNZ.settings import is_single_user_mode
    from tldw_Server_API.app.core.AuthNZ.websocket_principal import (
        auth_subprotocol,
        resolve_ws_principal,
    )

    try:
        principal = await resolve_ws_principal(websocket, required_scope="write")
    except WebSocketException as exc:
        with contextlib.suppress(Exception):
            await websocket.close(code=exc.code)
        return

    if principal.user_id is None:
        with contextlib.suppress(Exception):
            await websocket.close(code=4401)
        return
    user_id = int(principal.user_id)

    if not _is_workspace_pty_enabled():
        with contextlib.suppress(Exception):
            await websocket.close(code=4403)
        return

    if not (is_single_user_mode() or _is_user_admin_principal(principal)):
        with contextlib.suppress(Exception):
            await websocket.close(code=4403)
        return

    if not host_pty_supported():
        with contextlib.suppress(Exception):
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason=_PTY_UNSUPPORTED_CODE)
        return

    try:
        sub_id, queue, meta = _PTY_MANAGER.subscribe(
            terminal_id=terminal_id,
            user_id=user_id,
            workspace_id=workspace_id,
            from_seq=from_seq,
        )
    except KeyError:
        with contextlib.suppress(Exception):
            await websocket.close(code=4404)
        return

    await websocket.accept(subprotocol=auth_subprotocol(websocket))
    await websocket.send_json({"type": "state", "terminal": meta})

    # Derive caller authority lane server-side from connection headers/context;
    # never trust client-supplied JSON message fields to elevate into user_cli.
    ws_headers = {k.lower(): v for k, v in websocket.headers.items()}
    server_caller_lane = (
        "agent_shell"
        if (
            ws_headers.get("x-acp-agent-session")
            or ws_headers.get("x-tldw-agent-session")
            or str(ws_headers.get("x-tldw-principal-type") or "").strip().lower() == "agent"
        )
        else "user_cli"
    )

    async def _pump_out() -> None:
        while True:
            frame = await queue.get()
            await websocket.send_json(frame)

    pump_task = asyncio.create_task(_pump_out())
    try:
        while True:
            msg = await websocket.receive_json()
            msg_type = str(msg.get("type") or "").strip().lower()
            if msg_type == "stdin":
                data = str(msg.get("data") or "")
                try:
                    await run_in_threadpool(
                        _PTY_MANAGER.write_input,
                        terminal_id=terminal_id,
                        user_id=int(user_id),
                        workspace_id=workspace_id,
                        data=data,
                        caller_lane=server_caller_lane,
                    )
                except (PermissionError, RuntimeError, KeyError) as exc:
                    await websocket.send_json({"type": "error", "code": str(exc)})
            elif msg_type == "resize":
                cols_val = int(msg.get("cols") or 120)
                rows_val = int(msg.get("rows") or 32)
                updated = await run_in_threadpool(
                    _PTY_MANAGER.resize,
                    terminal_id=terminal_id,
                    user_id=int(user_id),
                    workspace_id=workspace_id,
                    cols=cols_val,
                    rows=rows_val,
                )
                await websocket.send_json({"type": "state", "terminal": updated})
            elif msg_type == "signal":
                sig_val = str(msg.get("signal") or "SIGINT")
                try:
                    await run_in_threadpool(
                        _PTY_MANAGER.send_signal,
                        terminal_id=terminal_id,
                        user_id=int(user_id),
                        workspace_id=workspace_id,
                        sig_name=sig_val,
                    )
                except (ValueError, KeyError) as exc:
                    await websocket.send_json({"type": "error", "code": str(exc)})
            elif msg_type == "close":
                res = await run_in_threadpool(
                    lambda: _PTY_MANAGER.close_terminal(
                        terminal_id=terminal_id,
                        user_id=int(user_id),
                        workspace_id=workspace_id,
                    )
                )
                if not res.get("cleanup_complete"):
                    await websocket.send_json({"type": "cleanup_warning", **res})
                else:
                    await websocket.send_json({"type": "closed", **res})
                break
    except WebSocketDisconnect:
        pass
    finally:
        pump_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await pump_task
        # Detach observer ONLY — PTY process continues running for later reattach (W06).
        _PTY_MANAGER.unsubscribe(
            terminal_id=terminal_id,
            user_id=int(user_id),
            workspace_id=workspace_id,
            subscriber_id=sub_id,
        )


@router.get(
    "/{workspace_id}/worktrees",
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="List survivor subagent Git worktrees for a workspace",
)
async def list_workspace_worktrees(
    workspace_id: str,
    parent_session_id: str | None = Query(default=None),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    _require_workspace(db, workspace_id)
    svc = SubagentWorktreeService(user_id=_workspace_user_id_int(current_user))
    items = await run_in_threadpool(
        lambda: svc.list_worktrees(workspace_id=workspace_id, parent_session_id=parent_session_id)
    )
    return {"workspace_id": workspace_id, "worktrees": items}


@router.post(
    "/{workspace_id}/worktrees",
    status_code=201,
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Create an isolated survivor Git worktree for a subagent run",
)
async def create_workspace_worktree(
    workspace_id: str,
    body: WorkspaceWorktreeCreateRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    _require_workspace_open(db, workspace_id)
    root_dir = _resolve_workspace_root_path(db, workspace_id)
    svc = SubagentWorktreeService(user_id=_workspace_user_id_int(current_user))
    try:
        return await run_in_threadpool(
            lambda: svc.create_worktree(
                workspace_id=workspace_id,
                repo_root=root_dir,
                parent_session_id=body.parent_session_id,
                child_session_id=body.child_session_id,
            )
        )
    except WorktreeConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": exc.code, "message": exc.message},
        ) from exc


@router.get(
    "/{workspace_id}/worktrees/{worktree_id}/diff",
    dependencies=[Depends(WORKSPACES_READ_RATE_LIMIT)],
    summary="Preview diff of a survivor subagent worktree",
)
async def diff_workspace_worktree(
    workspace_id: str,
    worktree_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    _require_workspace(db, workspace_id)
    svc = SubagentWorktreeService(user_id=_workspace_user_id_int(current_user))
    try:
        return await run_in_threadpool(
            lambda: svc.diff_worktree(worktree_id, workspace_id=workspace_id)
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post(
    "/{workspace_id}/worktrees/{worktree_id}/apply",
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Apply a survivor subagent worktree onto the primary workspace root",
)
async def apply_workspace_worktree(
    workspace_id: str,
    worktree_id: str,
    body: WorkspaceWorktreeApplyRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    _require_workspace_open(db, workspace_id)
    root_dir = _resolve_workspace_root_path(db, workspace_id)
    svc = SubagentWorktreeService(user_id=_workspace_user_id_int(current_user))
    try:
        return await run_in_threadpool(
            lambda: svc.apply_worktree(
                worktree_id=worktree_id,
                workspace_id=workspace_id,
                repo_root=root_dir,
                expected_base_commit=body.expected_base_commit,
            )
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except WorktreeConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": exc.code, "message": exc.message},
        ) from exc


@router.post(
    "/{workspace_id}/worktrees/{worktree_id}/discard",
    dependencies=[Depends(WORKSPACES_WRITE_RATE_LIMIT)],
    summary="Discard a survivor subagent worktree and its dedicated branch",
)
async def discard_workspace_worktree(
    workspace_id: str,
    worktree_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    _require_workspace(db, workspace_id)
    root_dir = _resolve_workspace_root_path(db, workspace_id)
    svc = SubagentWorktreeService(user_id=_workspace_user_id_int(current_user))
    try:
        return await run_in_threadpool(
            lambda: svc.discard_worktree(
                worktree_id=worktree_id,
                workspace_id=workspace_id,
                repo_root=root_dir,
            )
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
