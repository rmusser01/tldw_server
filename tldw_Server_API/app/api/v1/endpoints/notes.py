# app/api/v1/endpoints/notes.py
#
#
# Imports
import asyncio
import base64
import hashlib
import hmac
import json
import mimetypes
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Any, Callable, Literal, NoReturn, Optional, TypedDict, TypeVar, cast, get_args
from urllib.parse import quote
from uuid import uuid4

#
# 3rd-party Libraries
from anyio import CancelScope, to_thread
from fastapi import (
    APIRouter,
    Body,
    Depends,
    File,
    Header,  # Keep Header for expected_version
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from loguru import logger
from pydantic import BaseModel, Field

import tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps as _ChaCha_Notes_DB_Deps
import tldw_Server_API.app.api.v1.API_Deps.Prompts_DB_Deps as _Prompts_DB_Deps
import tldw_Server_API.app.core.config as _config
import tldw_Server_API.app.core.Notes.organization_capture as _organization_capture
import tldw_Server_API.app.core.Notes.studio_service as _studio_service
import tldw_Server_API.app.core.Prompt_Management.service_prompts as _service_prompts
import tldw_Server_API.app.core.Sync.v2.server_origin as _server_origin
import tldw_Server_API.app.core.Writing.note_title as _note_title
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    RateLimiter,
    User,
    get_rate_limiter_dep,
    get_request_user,
    rbac_rate_limit,
    require_expected_user,
    require_expected_user_if_present,
)

# Dependency to get user-specific ChaChaNotes_DB instance
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import (
    get_chacha_db_for_user,
)
from tldw_Server_API.app.api.v1.API_Deps.notes_recovery import NotesRecoveryRoute, require_product_notes_admission
from tldw_Server_API.app.api.v1.schemas.notes_attachments import (
    NotesAttachmentFromUploadRequest,
    NotesAttachmentItem,
    NotesAttachmentMutationResponse,
    NotesAttachmentPage,
    NotesAttachmentReasonRequest,
    NotesAttachmentRenameRequest,
    format_notes_attachment_etag,
    parse_notes_attachment_if_match,
    validate_notes_attachment_idempotency_key,
    validate_notes_attachment_keyset_cursor,
)
from tldw_Server_API.app.api.v1.schemas.notes_moodboards import (
    MoodboardCreate,
    MoodboardListResponse,
    MoodboardNotesListResponse,
    MoodboardNoteSummary,
    MoodboardPinResponse,
    MoodboardResponse,
    MoodboardUpdate,
)

#
# Schemas for notes
from tldw_Server_API.app.api.v1.schemas.notes_schemas import (
    CollectionKeywordLinkResponse,
    CollectionKeywordLinksResponse,
    ConversationKeywordLinkResponse,
    ConversationKeywordLinksResponse,
    DetailResponse,
    KeywordCollectionCreate,
    KeywordCollectionResponse,
    KeywordCollectionsListResponse,
    KeywordCollectionUpdate,
    KeywordCreate,
    KeywordMergeRequest,
    KeywordMergeResponse,
    KeywordResponse,
    KeywordsForNoteResponse,
    KeywordUpdate,
    NoteAttachmentResponse,
    NoteAttachmentsListResponse,
    NoteBulkCreateItemResult,
    NoteBulkCreateRequest,
    NoteBulkCreateResponse,
    NoteCreate,
    NoteFolderCreate,
    NoteFolderResponse,
    NoteFoldersListResponse,
    NoteKeywordLinkResponse,
    NoteListSortBy,
    NoteListSortOrder,
    NotePinResponse,
    NotePinsImportRequest,
    NotePinsImportResponse,
    NoteProvenanceRestore,
    NoteResponse,
    NoteSearchSortBy,
    NotesExportRequest,
    NotesExportResponse,
    NotesForKeywordResponse,
    NotesImportFileResult,
    NotesImportItem,
    NotesImportRequest,
    NotesImportResponse,
    NotesListResponse,
    NotesSearchResponse,
    NotesTrashListResponse,
    NoteUpdate,
    ResearchQuickNoteResult,
    TitleSuggestRequest,
    TitleSuggestResponse,
    WikilinkIdResolution,
    WikilinkReferrerNote,
    WikilinkReferrersRequest,
    WikilinkReferrersResponse,
    WikilinkResolveRequest,
    WikilinkResolveResponse,
    WikilinkRewriteNoteResult,
    WikilinkRewriteRequest,
    WikilinkRewriteResponse,
    WikilinkRewriteUndoNoteResult,
    WikilinkRewriteUndoRequest,
    WikilinkRewriteUndoResponse,
    WikilinkTitleResolution,
)
from tldw_Server_API.app.api.v1.schemas.notes_schemas import (
    WikilinkTokenReplacement as WikilinkTokenReplacementSchema,
)
from tldw_Server_API.app.api.v1.schemas.notes_studio import (
    NoteStudioDeriveRequest,
    NoteStudioDiagramRequest,
    NoteStudioDiagramResponse,
    NoteStudioRegenerateRequest,
    NoteStudioStateResponse,
)
from tldw_Server_API.app.api.v1.utils.notes_sync_errors import (
    NOTES_SYNC_EXCEPTIONS,
    notes_sync_http_error,
)
from tldw_Server_API.app.api.v1.utils.pagination import build_offset_pagination_meta
from tldw_Server_API.app.core.config_sections.notes import notes_trash_retention_days

#
# Local Imports
from tldw_Server_API.app.core.DB_Management.backends.base import UniqueConstraintError
from tldw_Server_API.app.core.DB_Management.chacha.note_attachment_store import (
    NoteAttachment,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (  # Corrected import path if needed
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.legacy_attachment_source import (
    LEGACY_ATTACHMENT_META_SUFFIX as _NOTES_ATTACHMENT_META_SUFFIX,
)
from tldw_Server_API.app.core.DB_Management.legacy_attachment_source import (
    legacy_attachment_base_directory,
    legacy_attachment_has_ambiguous_sidecar,
    legacy_attachment_is_payload_name,
    legacy_attachment_metadata_path,
    legacy_attachment_note_directory,
    safe_legacy_note_attachment_dirname,
)
from tldw_Server_API.app.core.exceptions import (
    NoteAttachmentPolicyError,
    NotesAttachmentMutationError,
    NotesAttachmentSyncNotReadyError,
)
from tldw_Server_API.app.core.Monitoring.topic_monitoring_service import get_topic_monitoring_service
from tldw_Server_API.app.core.Notes.attachment_policy import (
    NOTE_ATTACHMENT_DEFAULT_MAX_BYTES as _NOTES_ATTACHMENT_MAX_BYTES,
)
from tldw_Server_API.app.core.Notes.attachment_policy import (
    NOTE_ATTACHMENT_MAX_FILENAME_LEN as _NOTES_ATTACHMENT_MAX_FILENAME_LEN,
)
from tldw_Server_API.app.core.Notes.attachment_policy import (
    note_attachment_max_bytes,
    sanitize_note_attachment_file_name,
    validate_note_attachment_content_type,
    validate_note_attachment_original_file_name,
    validate_note_attachment_upload_content,
)
from tldw_Server_API.app.core.Notes.organization_capture import (
    compound_note_id,
    compound_note_request_fingerprint,
)
from tldw_Server_API.app.core.Notes.provenance import provenance_response, save_local_note
from tldw_Server_API.app.core.Notes.studio_service import NotesStudioService as NotesStudioService
from tldw_Server_API.app.core.Notes.trash_purge import empty_trash as _empty_notes_trash
from tldw_Server_API.app.core.Notes.trash_purge import (
    purge_sync_service_for_user as _purge_sync_service_for_user,
)
from tldw_Server_API.app.core.Notes.trash_purge import purge_trashed_note as _purge_trashed_note
from tldw_Server_API.app.core.Notes.wikilink_rename import (
    SaveNoteContent,
    WikilinkRestoreTarget,
    WikilinkRewriteTarget,
    plan_renamed_note_link,
    restore_title_links,
    rewrite_title_links,
)
from tldw_Server_API.app.core.Notes.wikilinks import (
    WikilinkTokenReplacement,
    canonical_wikilink_note_id,
    normalize_wikilink_title,
)
from tldw_Server_API.app.core.Notes_Tasks import NotesTaskService, TaskActor
from tldw_Server_API.app.core.Personalization import (
    build_note_bulk_import_activity,
    record_companion_activity_events_bulk,
    record_note_created,
    record_note_deleted,
    record_note_restored,
    record_note_updated,
)
from tldw_Server_API.app.core.Prompt_Management.service_prompts import (
    ResolvedServicePrompt,
)
from tldw_Server_API.app.core.Sync.v2.errors import (
    SyncHeadConflictError,
    SyncIdempotencyConflictError,
    SyncNoteAlreadyExistsError,
    SyncStoreError,
)
from tldw_Server_API.app.core.Sync.v2.materializers.guarded_product_mutation import (
    GuardedProductMutation,
    ResearchNoteMembershipConflict,
)
from tldw_Server_API.app.core.Sync.v2.models import NOTE_CREATE_ONLY_ROUTING_KEY, SyncDataset, SyncDomain, SyncEnvelope
from tldw_Server_API.app.core.Sync.v2.notes_attachment_coordinator import (
    NotesAttachmentCoordinator,
    NotesAttachmentMutationPlan,
    NotesAttachmentMutationResult,
    ReadyAttachmentDataset,
)
from tldw_Server_API.app.core.Sync.v2.notes_organization_coordinator import (
    NotesKeywordMergeUnsynchronizedDependencyError,
    NotesOrganizationCoordinator,
    NotesOrganizationDomainsIncompleteError,
    NotesOrganizationNotReadyError,
    NotesOrganizationPreflightError,
    NotesOrganizationResourceNotFoundError,
    NotesOrganizationVersionConflictError,
    PlannedNotesMutation,
)
from tldw_Server_API.app.core.Sync.v2.notes_provenance import require_notes_provenance_read_policy
from tldw_Server_API.app.core.Sync.v2.notes_provenance_contract import (
    read_notes_provenance,
    validate_notes_provenance_payload,
)
from tldw_Server_API.app.core.Sync.v2.server_origin import (
    NOTES_WIKILINK_REWRITE_SOURCE,
    SyncServerOriginIdempotencyConflictError,
    SyncServerOriginMaterializationError,
    SyncServerOriginMutationNotSupportedError,
    SyncServerOriginRestoreConflictError,
    capture_server_origin_mutation,
    capture_server_origin_note_restore,
    server_origin_object_id,
    server_origin_stable_key,
    stable_server_origin_envelope_id,
)
from tldw_Server_API.app.core.Sync.v2.server_origin_batch import (
    SyncServerOriginBatchAppendError,
    SyncServerOriginBatchIdempotencyConflictError,
    SyncServerOriginBatchMaterializationError,
    capture_server_origin_mutation_batch,
)
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service
from tldw_Server_API.app.core.Utils.base64url import verify_signed_token
from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc
from tldw_Server_API.app.core.Utils.keyword_identity import normalize_keyword_identity
from tldw_Server_API.app.core.Writing.note_title import TitleGenOptions

#
#
#######################################################################################################################
#
# Functions:

_NOTES_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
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
    CharactersRAGDBError,
    ConflictError,
    InputError,
    SyncStoreError,
)

router = APIRouter(route_class=NotesRecoveryRoute)

_NOTES_TITLE_SERVICE_PROMPT_ID = "notes.title.generate"

_NOTES_ATTACHMENT_COMPATIBILITY_LIST_LIMIT = 1000
_NOTES_ATTACHMENT_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)\Z")


def get_notes_task_service() -> NotesTaskService:
    """Provide the stateless notes task service for note-save reconciliation."""
    return NotesTaskService()


async def _resolve_note_title_service_prompt(
    request: Request,
    current_user: User,
    options: TitleGenOptions,
) -> ResolvedServicePrompt | None:
    """Resolve the title prompt only for an active LLM title strategy."""

    if options.strategy not in ("llm", "llm_fallback"):
        return None
    db = await _Prompts_DB_Deps.get_prompts_db_for_user(request, current_user)

    def resolve_and_close() -> ResolvedServicePrompt:
        try:
            return _service_prompts.resolve_service_prompt(db, _NOTES_TITLE_SERVICE_PROMPT_ID)
        finally:
            db.close_connection()

    return await asyncio.to_thread(resolve_and_close)


def _generate_note_title_with_service_prompt(
    content: str,
    *,
    options: TitleGenOptions,
    service_prompt: ResolvedServicePrompt | None,
) -> str:
    """Preserve the legacy generator call shape for heuristic titles."""

    if options.strategy == "heuristic" or service_prompt is None:
        return _note_title.generate_note_title(content, options=options)
    return _note_title.generate_note_title(
        content,
        options=options,
        service_prompt=service_prompt,
    )


NoteStudioStateResponse.model_rebuild(_types_namespace={"NoteResponse": NoteResponse})
NoteStudioDiagramResponse.model_rebuild(_types_namespace={"NoteResponse": NoteResponse})


def _ensure_note_exists_or_404(db: CharactersRAGDB, note_id: str) -> None:
    note_data = db.get_note_by_id(note_id=note_id)
    if not note_data:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found")


def _note_sync_http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, SyncNoteAlreadyExistsError):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Note ID already exists.")
    if isinstance(exc, SyncStoreError) and str(exc) == "note_purged":
        return HTTPException(status_code=409, detail={"error_code": "note_purged", "message": "Note was permanently deleted."})
    if isinstance(exc, SyncHeadConflictError) or (isinstance(exc, SyncStoreError) and str(exc) == "notes_first_link_source_changed"):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"error_code": str(exc), "message": "The Note changed or requires first-link review."},
        )
    if isinstance(exc, SyncStoreError) and str(exc).startswith(("notes_provenance_", "notes_note_")):
        return HTTPException(
            status_code=409,
            detail={
                "error_code": str(exc),
                "message": "Knowledge provenance could not be saved; refresh its state and retry.",
            },
        )
    if isinstance(exc, NotesKeywordMergeUnsynchronizedDependencyError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": exc.error_code,
                "message": "The keyword has a dependency that is not synchronized.",
            },
        )
    if isinstance(exc, NotesOrganizationResourceNotFoundError):
        return HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "error_code": exc.error_code,
                "message": "The Notes organization resource was not found.",
            },
        )
    if isinstance(exc, NotesOrganizationVersionConflictError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": exc.error_code,
                "message": "The Notes organization resource has changed; refresh and retry.",
            },
        )
    if isinstance(exc, NotesOrganizationDomainsIncompleteError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": exc.error_code,
                "message": "The active Sync dataset lacks the complete Notes organization domain group.",
                "missing_domains": list(exc.missing_domains),
            },
        )
    if isinstance(exc, NotesOrganizationNotReadyError):
        detail: dict[str, object] = {
            "error_code": exc.error_code,
            "message": "Notes organization Sync is not ready for writes.",
            "state": exc.state,
        }
        if exc.repair_error_code:
            detail["repair_error_code"] = exc.repair_error_code
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=detail)
    if isinstance(exc, NotesOrganizationPreflightError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": exc.error_code,
                "message": "The Notes organization change conflicts with canonical state.",
            },
        )
    if isinstance(exc, SyncServerOriginBatchIdempotencyConflictError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": exc.error_code,
                "message": "The idempotency key was already used for a different Notes organization change.",
                "mutation_group_id": exc.mutation_group_id,
            },
        )
    if isinstance(exc, SyncServerOriginBatchMaterializationError):
        if any(event.apply_error_code == SyncNoteAlreadyExistsError.error_code for event in exc.result.envelopes):
            return HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Note ID already exists.")
        if any(envelope.apply_error_code == "research_note_membership_changed" for envelope in exc.result.envelopes):
            return _research_note_conflict()
        group_id = (
            exc.result.envelopes[0].mutation_group_id
            if exc.result.envelopes
            else None
        )
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": exc.error_code,
                "message": "The canonical Notes organization change is durable but its projection is incomplete.",
                "mutation_group_id": group_id,
                "retryable": exc.retryable,
            },
        )
    if isinstance(exc, SyncServerOriginBatchAppendError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": exc.error_code,
                "message": "Sync could not durably append the complete Notes organization change.",
                "mutation_group_id": exc.mutation_group_id,
            },
        )
    if isinstance(exc, SyncServerOriginRestoreConflictError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": exc.error_code,
                "message": str(exc),
                "object_id": exc.object_id,
            },
        )
    if isinstance(exc, SyncServerOriginIdempotencyConflictError):
        envelope = exc.envelope
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "sync_server_origin_idempotency_conflict",
                "message": "The idempotency key was already used for a different note change.",
                "server_cursor": envelope.server_cursor,
                "apply_status": envelope.apply_status,
            },
        )
    if isinstance(exc, SyncServerOriginMaterializationError):
        envelope = exc.envelope
        if envelope.apply_error_code == SyncNoteAlreadyExistsError.error_code:
            return HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Note ID already exists.")
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "sync_server_origin_materialization_failed",
                "message": "Sync accepted the server-origin note change but projection apply failed.",
                "server_cursor": envelope.server_cursor,
                "apply_status": envelope.apply_status,
                "apply_error_code": envelope.apply_error_code,
                "apply_error_message": envelope.apply_error_message,
            },
        )
    if isinstance(exc, SyncServerOriginMutationNotSupportedError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": exc.error_code,
                "message": str(exc),
                "dataset_id": exc.dataset.dataset_id,
                "domain": exc.domain,
            },
        )
    if isinstance(exc, SyncStoreError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "sync_server_origin_append_failed",
                "message": "Sync could not record the server-origin note change.",
            },
        )
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail={
            "error_code": "sync_server_origin_failed",
            "message": "Sync failed while recording the server-origin note change.",
        },
    )


def _note_keywords_sync_unsupported_error() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail={
            "error_code": "sync_v2_keywords_not_supported",
            "message": "Sync v2 M1 does not support note keyword mutations.",
        },
    )


def _note_payload_from_row(note: dict[str, Any]) -> dict[str, object]:
    return {
        "title": str(note.get("title") or ""),
        "content": str(note.get("content") or ""),
        "conversation_id": note.get("conversation_id"),
        "message_id": note.get("message_id"),
    }


def _require_quick_note_workspace(db: CharactersRAGDB, workspace_id: str | None, user: User) -> None:
    if workspace_id is None:
        return
    workspace = db.workspace_store.get_workspace(workspace_id)
    if (str(user.id) != db.owner_user_id or not workspace or workspace.get("deleted")
            or workspace.get("system_operation_state") is not None
            or (db.backend_type.value == "postgresql" and workspace.get("client_id") != db.owner_user_id)):
        raise HTTPException(status_code=404, detail="Research workspace unavailable")


def _research_note_conflict() -> HTTPException:
    return HTTPException(status_code=409, detail="Research Note membership changed. Reload the workspace note.")


def _apply_quick_note_attachment(db, note_in, note_id, key, *, validate_only=False, receipt_only=False, conn=None):
    from tldw_Server_API.app.core.DB_Management.chacha.research_quick_notes import browser_attachment

    if not key or not key.strip():
        raise HTTPException(status_code=422, detail="Research Quick Notes require an Idempotency-Key")
    try:
        return browser_attachment(
            db.workspace_store,
            note_in.research_workspace_id,
            note_id,
            key.strip(),
            note_in.research_workspace_tags,
            note_in.expected_workspace_link_version,
            message_ids=note_in.research_workspace_message_ids,
            validate_only=validate_only,
            receipt_only=receipt_only,
            conn=conn,
        )
    except ConflictError as exc:
        if conn is not None:
            raise ResearchNoteMembershipConflict() from exc
        raise _research_note_conflict() from exc


def _quick_note_product_guard(db, note_in, note_id, key):
    if not note_in.research_workspace_id:
        return None
    from tldw_Server_API.app.core.DB_Management.chacha.research_quick_notes import browser_receipt_committed

    # Reject an already stale request before Sync appends a mutation. The
    # callbacks repeat the fence on the canonical writer's own connection.
    _apply_quick_note_attachment(db, note_in, note_id, key, validate_only=True)
    return GuardedProductMutation(
        "notes.note", note_id,
        lambda conn: _apply_quick_note_attachment(db, note_in, note_id, key, validate_only=True, conn=conn),
        lambda conn, saved: _apply_quick_note_attachment(db, note_in, saved, key, conn=conn),
        committed_receipt=lambda conn: browser_receipt_committed(
            conn, db.owner_user_id, key, note_in.research_workspace_id, note_id,
        ),
    )


def _quick_note_request_fields(note_in) -> dict:
    if not note_in.research_workspace_id:
        return {}
    fields = {"research_workspace_id", "research_workspace_tags", "expected_workspace_link_version"}
    if note_in.research_workspace_message_ids is not None:
        fields.add("research_workspace_message_ids")
    workspace_fields: dict[str, Any] = note_in.model_dump(include=fields)
    return workspace_fields


def _active_notes_sync_service(current_user: User) -> SyncV2Service | None:
    return _server_origin.get_active_server_origin_sync_service_for_user(str(current_user.id))


def _active_notes_attachment_coordinator(
    db: CharactersRAGDB,
    current_user: User,
) -> NotesAttachmentCoordinator | None:
    """Return the active owner-bound attachment coordinator when rollout is on."""

    service = _active_notes_sync_service(current_user)
    if service is None:
        return None
    return NotesAttachmentCoordinator(service=service, note_db=db)


def _notes_attachment_http_error(exc: Exception) -> HTTPException:
    """Map internal attachment failures to stable nondisclosing HTTP errors."""

    if isinstance(exc, NotesAttachmentSyncNotReadyError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "notes_attachment_sync_not_ready",
                "message": "Notes attachment Sync is not ready for this operation.",
            },
        )
    if isinstance(exc, NotesAttachmentMutationError):
        message = str(exc).lower()
        status_code = (
            status.HTTP_503_SERVICE_UNAVAILABLE
            if "projection" in message or "append" in message
            else status.HTTP_409_CONFLICT
        )
        return HTTPException(
            status_code=status_code,
            detail={
                "error_code": "notes_attachment_mutation_failed",
                "message": "The attachment mutation could not be completed.",
            },
        )
    if isinstance(exc, SyncStoreError):
        message = str(exc).lower()
        if "not found" in message:
            status_code = status.HTTP_404_NOT_FOUND
        elif "not complete" in message or "intent" in message:
            status_code = status.HTTP_422_UNPROCESSABLE_ENTITY
        elif "unavailable" in message:
            status_code = status.HTTP_409_CONFLICT
        else:
            status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HTTPException(
            status_code=status_code,
            detail={
                "error_code": "notes_attachment_upload_invalid",
                "message": "The attachment upload is unavailable for this operation.",
            },
        )
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail={
            "error_code": "notes_attachment_failed",
            "message": "The attachment operation failed.",
        },
    )


def _require_attachment_context(
    db: CharactersRAGDB,
    current_user: User,
    *,
    dataset_id: str | None,
    writable: bool,
) -> tuple[NotesAttachmentCoordinator, ReadyAttachmentDataset]:
    """Resolve one authorized canonical attachment dataset context."""

    coordinator = _active_notes_attachment_coordinator(db, current_user)
    if coordinator is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "notes_attachment_sync_inactive",
                "message": "Canonical Notes attachments are not active.",
            },
        )
    try:
        ready = (
            coordinator.require_mutation_ready(
                owner_id=str(current_user.id),
                dataset_id=dataset_id,
            )
            if writable
            else coordinator.resolve_canonical_dataset(
                owner_id=str(current_user.id),
                dataset_id=dataset_id,
            )
        )
    except Exception as exc:  # noqa: BLE001 - mapped to a stable public error.
        raise _notes_attachment_http_error(exc) from exc
    if ready is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "notes_attachment_dataset_unavailable",
                "message": "The canonical Notes attachment dataset is unavailable.",
            },
        )
    return coordinator, ready


def _require_attachment_idempotency_key(raw_value: str | None) -> str:
    """Require and validate a canonical attachment idempotency key."""

    if raw_value is None:
        raise HTTPException(
            status_code=status.HTTP_428_PRECONDITION_REQUIRED,
            detail={
                "error_code": "notes_attachment_idempotency_key_required",
                "message": "Idempotency-Key is required.",
            },
        )
    try:
        return validate_notes_attachment_idempotency_key(raw_value)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


def _reject_inactive_attachment_dataset(dataset_id: str | None) -> None:
    """Reject canonical dataset selection while the rollout is inactive."""

    if dataset_id is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "notes_attachment_sync_inactive",
                "message": "Canonical Notes attachments are not active.",
            },
        )


def _require_attachment_if_match(
    raw_value: str | None,
    attachment: NoteAttachment,
) -> tuple[int, str]:
    """Require the caller's strong ETag to match the current attachment."""

    if raw_value is None:
        raise HTTPException(
            status_code=status.HTTP_428_PRECONDITION_REQUIRED,
            detail={
                "error_code": "notes_attachment_if_match_required",
                "message": "If-Match is required.",
            },
        )
    try:
        attachment_id, version, object_hash = parse_notes_attachment_if_match(raw_value)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    if (
        attachment_id != attachment.attachment_id
        or version != attachment.version
        or object_hash != attachment.object_hash
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "notes_attachment_base_conflict",
                "message": "The attachment has changed; refresh and retry.",
            },
        )
    return version, object_hash


def _require_replay_if_match(
    raw_value: str | None,
    result: NotesAttachmentMutationResult,
) -> None:
    """Require an exact optimistic base for mutation replay."""

    if raw_value is None:
        raise HTTPException(
            status_code=status.HTTP_428_PRECONDITION_REQUIRED,
            detail={
                "error_code": "notes_attachment_if_match_required",
                "message": "If-Match is required.",
            },
        )
    try:
        attachment_id, version, object_hash = parse_notes_attachment_if_match(raw_value)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    envelope = result.envelope
    if (
        attachment_id != envelope.object_id
        or version != envelope.base_object_revision
        or object_hash != envelope.base_object_hash
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Idempotency-Key was reused with a different optimistic base",
        )


def _optional_attachment_idempotency_key(raw_value: str | None) -> str:
    """Validate a supplied compatibility key or create a private request key."""

    if raw_value is None:
        return uuid4().hex
    try:
        return validate_notes_attachment_idempotency_key(raw_value)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _require_attachment_record(
    db: CharactersRAGDB,
    *,
    dataset_id: str,
    note_id: str,
    attachment_id: str,
    include_tombstone: bool,
) -> NoteAttachment:
    """Return one note-bound attachment or a nondisclosing public error."""

    _ensure_note_exists_or_404(db, note_id)
    try:
        attachment = db.note_attachment_store.get(dataset_id, attachment_id)
    except (InputError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid attachment identity",
        ) from exc
    if (
        attachment is None
        or attachment.note_id != note_id
        or (attachment.deleted and not include_tombstone)
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Attachment not found",
        )
    return attachment


def _attachment_availability(
    service: SyncV2Service,
    attachment: NoteAttachment,
    availability_by_hash: Mapping[str, str] | None = None,
) -> str:
    """Return the public availability state for an attachment blob."""

    if attachment.deleted:
        return "deleted"
    if availability_by_hash is not None:
        status_value = availability_by_hash.get(attachment.blob_hash)
        if status_value is None:
            return "missing"
        return "metadata_only" if status_value == "uploading" else status_value
    blob = service.store.get_blob_object(
        attachment.dataset_id,
        payload_hash=attachment.blob_hash,
        owner_user_id=attachment.client_id,
    )
    if blob is None:
        return "missing"
    if blob.status == "uploading":
        return "metadata_only"
    return blob.status


def _attachment_item(
    service: SyncV2Service,
    attachment: NoteAttachment,
    *,
    availability_by_hash: Mapping[str, str] | None = None,
) -> NotesAttachmentItem:
    """Build a strict public attachment item from the product projection."""

    return NotesAttachmentItem.model_validate(
        {
            "dataset_id": attachment.dataset_id,
            "note_id": attachment.note_id,
            "attachment_id": attachment.attachment_id,
            "file_name": attachment.file_name,
            "original_file_name": attachment.original_file_name,
            "content_type": attachment.content_type,
            "size_bytes": attachment.size_bytes,
            "blob_hash": attachment.blob_hash,
            "version": attachment.version,
            "object_hash": attachment.object_hash,
            "state": "tombstoned" if attachment.deleted else "live",
            "deleted_at": attachment.deleted_at,
            "delete_reason": attachment.delete_reason,
            "created_at": attachment.created_at,
            "last_modified": attachment.last_modified,
            "created_by": attachment.created_by,
            "source_kind": attachment.source_kind,
            "availability": _attachment_availability(
                service,
                attachment,
                availability_by_hash,
            ),
            "etag": format_notes_attachment_etag(
                attachment.attachment_id,
                attachment.version,
                attachment.object_hash,
            ),
        }
    )


def _attachment_mutation_response(
    service: SyncV2Service,
    result: NotesAttachmentMutationResult,
) -> NotesAttachmentMutationResponse:
    """Build a strict mutation response with replay evidence."""

    item = _attachment_item(service, result.attachment)
    return NotesAttachmentMutationResponse.model_validate(
        {**item.model_dump(), "idempotent_replay": result.idempotent_replay}
    )


def _attachment_cursor_secret() -> bytes:
    """Return the configured secret used to authenticate attachment cursors."""

    value = str(_config.settings.get("JWT_SECRET_KEY") or "").strip()
    if not value:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Attachment pagination is unavailable",
        )
    return value.encode("utf-8")


def _encode_attachment_cursor(
    *,
    owner_id: str,
    dataset_id: str,
    note_id: str,
    state_filter: str,
    after_attachment_id: str,
) -> str:
    """Encode an owner- and query-bound attachment keyset cursor."""

    payload = json.dumps(
        {
            "v": 1,
            "owner": owner_id,
            "dataset": dataset_id,
            "note": note_id,
            "state": state_filter,
            "after": after_attachment_id,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    signature = hmac.digest(_attachment_cursor_secret(), payload, "sha256")
    return ".".join(
        base64.urlsafe_b64encode(part).decode("ascii").rstrip("=")
        for part in (payload, signature)
    )


def _decode_attachment_cursor(
    raw_cursor: str | None,
    *,
    owner_id: str,
    dataset_id: str,
    note_id: str,
    state_filter: str,
) -> str | None:
    """Decode and authorize an opaque attachment keyset cursor."""

    if raw_cursor is None:
        return None
    try:
        validate_notes_attachment_keyset_cursor(raw_cursor)
        payload = verify_signed_token(
            raw_cursor, _attachment_cursor_secret(), max_encoded_len=512
        )
        decoded = json.loads(payload)
    except (UnicodeError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid cursor",
        ) from exc
    if not isinstance(decoded, dict) or decoded != {
        "v": 1,
        "owner": owner_id,
        "dataset": dataset_id,
        "note": note_id,
        "state": state_filter,
        "after": decoded.get("after"),
    }:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid cursor",
        )
    after = decoded.get("after")
    if not isinstance(after, str):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid cursor",
        )
    return after


def _attachment_payload_from_record(
    attachment: NoteAttachment,
    *,
    last_modified: str,
    file_name: str | None = None,
    blob_hash: str | None = None,
    content_type: str | None = None,
    size_bytes: int | None = None,
) -> dict[str, object]:
    """Build the next canonical attachment-ref payload from a projection row."""

    return {
        "attachment_id": attachment.attachment_id,
        "parent_domain": "notes.note",
        "parent_object_id": attachment.note_id,
        "file_name": file_name or attachment.file_name,
        "original_file_name": attachment.original_file_name,
        "content_type": content_type or attachment.content_type,
        "size_bytes": size_bytes or attachment.size_bytes,
        "blob_hash": blob_hash or attachment.blob_hash,
        "created_at": attachment.created_at,
        "last_modified": last_modified,
        "created_by": attachment.created_by,
    }


def _attachment_current_head(
    service: SyncV2Service,
    attachment: NoteAttachment,
) -> Any:
    """Return the attachment Sync head when it matches the product projection."""

    head = service.store.get_current_head(
        attachment.dataset_id,
        "attachment.ref",
        attachment.attachment_id,
    )
    if (
        head is None
        or head.server_cursor is None
        or head.object_revision != attachment.version
        or head.payload_hash != attachment.object_hash
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "notes_attachment_head_inconsistent",
                "message": "The attachment head is not ready for mutation.",
            },
        )
    return head


def _parse_attachment_range(raw_range: str, size_bytes: int) -> tuple[int, int]:
    """Parse one RFC 9110 byte range into inclusive bounds."""

    match = _NOTES_ATTACHMENT_RANGE_RE.fullmatch(raw_range)
    if match is None or "," in raw_range:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only one valid bytes range is supported",
        )
    raw_start, raw_end = match.groups()
    if not raw_start and not raw_end:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only one valid bytes range is supported",
        )
    if raw_start:
        start = int(raw_start)
        end = int(raw_end) if raw_end else size_bytes - 1
        if start >= size_bytes or end < start:
            raise HTTPException(
                status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
                detail="Requested range is not satisfiable",
                headers={"Content-Range": f"bytes */{size_bytes}"},
            )
        end = min(end, size_bytes - 1)
        return start, end
    suffix_length = int(raw_end)
    if suffix_length <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only a positive suffix byte range is supported",
        )
    return max(size_bytes - suffix_length, 0), size_bytes - 1


def _active_notes_organization_coordinator(
    db: CharactersRAGDB,
    current_user: User,
) -> NotesOrganizationCoordinator | None:
    service = _active_notes_sync_service(current_user)
    if service is None:
        return None
    return NotesOrganizationCoordinator(
        service=service,
        note_db=db,
        user_id=str(current_user.id),
    )


def _organization_request_key(idempotency_key: str | None) -> str:
    normalized = str(idempotency_key or "").strip()
    return normalized or uuid4().hex


def _require_notes_organization_ready(
    coordinator: NotesOrganizationCoordinator,
) -> None:
    try:
        coordinator.require_ready()
    except Exception as exc:  # noqa: BLE001 - all Sync failures receive a safe HTTP map.
        raise _note_sync_http_error(exc) from exc


def _replay_notes_organization_plan(
    coordinator: NotesOrganizationCoordinator,
    *,
    idempotency_key: str | None,
    request_fingerprint: str,
    result_domain: SyncDomain | None,
    relationship_result: bool = False,
    require_organization: bool = True,
) -> PlannedNotesMutation | None:
    try:
        return coordinator.replay_request_plan(
            source="notes-api",
            idempotency_key=idempotency_key,
            request_fingerprint=request_fingerprint,
            result_domain=result_domain,
            relationship_result=relationship_result,
            require_organization=require_organization,
        )
    except Exception as exc:  # noqa: BLE001 - all Sync failures receive a safe HTTP map.
        raise _note_sync_http_error(exc) from exc


class _MutationGuardArgs(TypedDict, total=False):
    guarded_mutation: GuardedProductMutation


def _capture_notes_organization_plan(
    coordinator: NotesOrganizationCoordinator,
    plan: PlannedNotesMutation,
    *,
    idempotency_key: str,
    source: str,
    product_guard: GuardedProductMutation | None = None,
) -> object:
    try:
        require_notes_provenance_read_policy(service=coordinator.service, user_id=coordinator.user_id)
        result = None
        if plan.steps:
            # Plain evidence pairs need only their own capability, not organization enrollment.
            plain_pair = any(step.domain == "notes.provenance" for step in plan.steps) and all(
                step.domain in {"notes.note", "notes.provenance"} for step in plan.steps
            )
            guarded_core = product_guard is not None and all(
                step.domain in {"notes.note", "notes.provenance"} for step in plan.steps
            )
            guard_args: _MutationGuardArgs = {"guarded_mutation": product_guard} if product_guard is not None else {}
            result = (
                capture_server_origin_mutation_batch(
                    service=coordinator.service,
                    user_id=coordinator.user_id,
                    steps=plan.steps,
                    source=source,
                    idempotency_key=idempotency_key,
                    **guard_args,
                )
                if plain_pair or guarded_core
                else coordinator.capture(steps=plan.steps, source=source, idempotency_key=idempotency_key, **guard_args)
            )
            if not result.fully_applied:
                raise SyncStoreError("Notes organization projection is incomplete")
        response = plan.load_result()
        if isinstance(response, dict) and result is not None:
            child = next(
                (
                    item
                    for item in result.envelopes
                    if item.domain == "notes.provenance" and item.object_id == response.get("id")
                ),
                None,
            )
            if child is None:
                parent = next(
                    (
                        item
                        for item in result.envelopes
                        if item.domain == "notes.note" and item.object_id == response.get("id")
                    ),
                    None,
                )
                if parent is not None:
                    if parent.object_id is None:
                        raise SyncStoreError("notes_provenance_projection_incomplete")
                    # Omission retains the child or its absence at this group's ACK boundary.
                    child = coordinator.service.store.get_envelope_for_entity_at_or_before(
                        parent.dataset_id,
                        "notes.provenance",
                        entity_id=parent.object_id,
                        server_sequence=max(int(item.server_cursor or 0) for item in result.envelopes),
                    )
                    if (
                        parent.apply_status != "applied"
                        or parent.object_revision != response.get("version")
                        or str(coordinator.note_db.owner_user_id) != coordinator.user_id
                        or (
                            child is not None
                            and (child.apply_status != "applied" or child.parent_id != parent.object_id)
                        )
                    ):
                        raise SyncStoreError("notes_provenance_projection_incomplete")
                    if child is None:
                        provenance_response(
                            response, None, supported=getattr(coordinator.note_db, "note_provenance_store", None) is not None
                        )
            if child is not None:
                provenance_response(
                    response,
                    {
                        "payload": child.payload,
                        "version": child.object_revision,
                        "object_hash": child.payload_hash,
                        "deleted": child.operation == "tombstone",
                    },
                )
        return response
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - all Sync failures receive a safe HTTP map.
        raise _note_sync_http_error(exc) from exc


_CREATE_REQUEST_FINGERPRINT_KEY = "notes_create_request_fingerprint"


@dataclass(frozen=True)
class _SyncNoteCreate:
    """Read historical create receipts and reserve one append identity across request shapes."""

    coordinator: NotesOrganizationCoordinator
    item: NoteCreate
    note_id: str
    operation: Literal["note.create", "note.bulk_create"]
    key: str | None
    request_key: str
    product_guard: GuardedProductMutation | None = None

    @cached_property
    def keywords(self) -> list[str] | None:
        return (self.item.normalized_keywords or []) if _field_supplied(self.item, "keywords") else None

    @cached_property
    def folders(self) -> list[str] | None:
        return self.item.normalized_folder_paths if _field_supplied(self.item, "folder_paths") else None

    @property
    def organized(self) -> bool:
        return _field_supplied(self.item, "keywords") or _field_supplied(self.item, "folder_paths")

    @property
    def compound(self) -> bool:
        return self.organized or self.item.knowledge_provenance is not None or self.product_guard is not None

    @cached_property
    def raw_note(self) -> dict[str, object]:
        return {
            "title": (self.item.title or "").strip(),
            "content": self.item.content,
            "conversation_id": _normalize_optional_id(self.item.conversation_id),
            "message_id": _normalize_optional_id(self.item.message_id),
        }

    @cached_property
    def fingerprint(self) -> str:
        fields = {
            **self.raw_note,
            "auto_title": self.item.auto_title,
            "title_strategy": self.item.title_strategy,
            "title_max_len": self.item.title_max_len,
            "language": self.item.language,
            **_quick_note_request_fields(self.item),
        }
        return compound_note_request_fingerprint(
            self.coordinator,
            operation=self.operation,
            note_id=self.note_id,
            note_fields=fields,
            keywords=self.keywords,
            folder_paths=self.folders,
            provenance=self.item.knowledge_provenance,
            expected_provenance_version=self.item.expected_provenance_version,
        )

    @cached_property
    def plain_stable_key(self) -> str | None:
        return server_origin_stable_key(
            source="server_api" if self.operation == "note.create" else "notes-api-bulk",
            domain="notes.note",
            operation="upsert",
            idempotency_key=self.key,
        )

    def _plain_receipt(self, envelope: SyncEnvelope) -> dict[str, Any]:
        created_at = last_modified = envelope.server_timestamp
        if not envelope.routing_metadata.get(NOTE_CREATE_ONLY_ROUTING_KEY):
            # Markerless upserts used a separate product clock and could overwrite a pre-journal row.
            row = self.coordinator.note_db.get_note_by_id(self.note_id, include_deleted=True)
            if row is not None:
                created_at = row["created_at"]
                if (
                    not row["deleted"]
                    and row["version"] == envelope.object_revision
                    and _note_payload_from_row(row) == envelope.payload
                ):
                    last_modified = row["last_modified"]
                elif envelope.object_revision == 1:
                    born = parse_iso_utc(created_at)
                    accepted = parse_iso_utc(envelope.server_timestamp)
                    # A first projection created after acceptance used creation time for both fields.
                    # Compare at the historical product clock's millisecond precision.
                    if born is not None and accepted is not None and (
                        born.isoformat(timespec="milliseconds") >= accepted.isoformat(timespec="milliseconds")
                    ):
                        last_modified = created_at
        return provenance_response(
            {
                **envelope.payload,
                "id": envelope.object_id,
                "created_at": created_at,
                "last_modified": last_modified,
                "version": envelope.object_revision,
                "client_id": self.coordinator.note_db.client_id,
                "deleted": False,
                "keywords": [],
                "folders": [],
            },
            None,
            supported=getattr(self.coordinator.note_db, "note_provenance_store", None) is not None,
        )

    def _replay_plain(self, envelope: SyncEnvelope) -> dict[str, Any]:
        if envelope.object_id != self.note_id or envelope.stable_key != self.plain_stable_key:
            raise SyncServerOriginIdempotencyConflictError(envelope)
        fingerprint = envelope.routing_metadata.get(_CREATE_REQUEST_FINGERPRINT_KEY)
        if fingerprint is None:
            # Legacy captures stored normalized payload only, including the generated title.
            fields = dict(self.raw_note)
            if not fields["title"] and self.item.auto_title:
                fields["title"] = envelope.payload.get("title")
            if fields != envelope.payload:
                raise SyncServerOriginIdempotencyConflictError(envelope)
        elif self.fingerprint != fingerprint:
            raise SyncServerOriginIdempotencyConflictError(envelope)
        result = self._capture_plain(dict(envelope.payload))
        return self._plain_receipt(result)

    def _capture_plain(self, payload: dict[str, object]) -> SyncEnvelope:
        metadata: dict[str, object] = {NOTE_CREATE_ONLY_ROUTING_KEY: True}
        if self.plain_stable_key:
            metadata[_CREATE_REQUEST_FINGERPRINT_KEY] = self.fingerprint
        try:
            result = capture_server_origin_mutation(
                self.coordinator.service,
                user_id=self.coordinator.user_id,
                domain="notes.note",
                operation="upsert",
                object_id=self.note_id,
                payload=payload,
                source="server_api",
                stable_key=self.plain_stable_key,
                routing_metadata=metadata,
            )
        except SyncStoreError:
            raise
        except Exception as exc:  # Keep unexpected backend failures out of bulk item responses.
            raise _note_sync_http_error(exc) from exc
        previous = result.envelope.routing_metadata.get(_CREATE_REQUEST_FINGERPRINT_KEY)
        if previous is not None and previous != self.fingerprint:
            raise SyncServerOriginIdempotencyConflictError(result.envelope)
        return result.envelope

    def _group_receipt(self, plan: PlannedNotesMutation) -> dict[str, Any]:
        note = _capture_notes_organization_plan(
            self.coordinator, plan, idempotency_key=self.request_key, source="notes-api", product_guard=self.product_guard
        )
        if not isinstance(note, dict):
            raise SyncStoreError("Compound note projection did not return a note")
        if "knowledge_provenance_state" not in note:
            provenance_response(note, None, supported=getattr(self.coordinator.note_db, "note_provenance_store", None) is not None)
        return note

    def replay(self) -> dict[str, Any] | None:
        """Resolve accepted raw request identity before auto-title generation or link validation."""
        if self.plain_stable_key is None or self.key is None:
            return None
        try:
            dataset = require_notes_provenance_read_policy(
                service=self.coordinator.service, user_id=self.coordinator.user_id
            )
            parent = self.coordinator.service.store.get_envelope_by_client_id(
                dataset.dataset_id,
                stable_server_origin_envelope_id(dataset.dataset_id, "notes.note", self.plain_stable_key),
            )
            if not self.compound and parent is not None and parent.mutation_group_id is None:
                return self._replay_plain(parent)
            # Historical organized creates used a separate client ID, but the group ID is unchanged.
            group = _replay_notes_organization_plan(
                self.coordinator,
                idempotency_key=self.key,
                request_fingerprint=self.fingerprint,
                result_domain="notes.note",
                require_organization=self.organized,
            )
            if group is not None:
                return self._group_receipt(group)
            if parent is not None:
                raise SyncServerOriginIdempotencyConflictError(parent)
            return None
        except SyncStoreError as exc:
            raise _note_sync_http_error(exc) from exc

    def capture(self, note_payload: dict[str, object]) -> dict[str, Any]:
        """After a racing create, compare the winner's stored request before returning its receipt."""
        try:
            if (
                self.item.id is not None
                and self.coordinator.note_db.get_note_by_id(self.note_id, include_deleted=True) is not None
            ):
                raise SyncNoteAlreadyExistsError()
            if not self.compound:
                return self._plain_receipt(self._capture_plain(note_payload))
            parent_id = (
                stable_server_origin_envelope_id(
                    self.coordinator.active_dataset().dataset_id, "notes.note", self.plain_stable_key
                )
                if self.plain_stable_key is not None
                else None
            )
            plan = _organization_capture.plan_compound_note(
                self.coordinator,
                create_only=True,
                note_client_envelope_id=parent_id,
                note_id=self.note_id,
                note_payload=note_payload,
                keywords=self.keywords,
                folder_paths=self.folders,
                request_key=self.request_key,
                request_fingerprint=self.fingerprint,
                provenance=self.item.knowledge_provenance,
                expected_provenance_version=self.item.expected_provenance_version,
            )
            return self._group_receipt(plan)
        except (SyncStoreError, ConflictError, HTTPException) as exc:
            cause = exc.__cause__ if isinstance(exc, HTTPException) else exc
            if isinstance(
                cause,
                (
                    SyncIdempotencyConflictError,
                    SyncServerOriginIdempotencyConflictError,
                    SyncNoteAlreadyExistsError,
                    NotesOrganizationPreflightError,
                    ConflictError,
                ),
            ):
                replay = self.replay()
                if replay is not None:
                    return replay
            if isinstance(exc, SyncStoreError):
                raise _note_sync_http_error(exc) from exc
            raise


def _provenance_read_context(db: CharactersRAGDB) -> tuple[SyncV2Service | None, SyncDataset | None]:
    """Check the active read policy before accessing canonical evidence."""
    service = _server_origin.get_active_server_origin_sync_service_for_user(str(db.owner_user_id))
    try:
        dataset = (
            require_notes_provenance_read_policy(service=service, user_id=str(db.owner_user_id)) if service else None
        )
    except SyncStoreError as exc:
        raise _note_sync_http_error(exc) from exc
    return service, dataset


def _attach_note_provenance(db: CharactersRAGDB, note: dict[str, Any], *, portable: bool = False) -> dict[str, Any]:
    """Read canonical evidence; preserve acknowledged pair snapshots on retries."""
    # Gate even already-acknowledged snapshots and editable historical markers.
    service, dataset = _provenance_read_context(db)
    if "knowledge_provenance_state" in note and not portable:
        return note
    store = getattr(db, "note_provenance_store", None)
    record = store.get(str(note["id"]), include_deleted=True) if store is not None else None
    _check_provenance_heads(note, record, service, dataset)
    return provenance_response(note, record, supported=store is not None, portable=portable)


def _validate_provenance_head_pair(
    note: dict[str, Any],
    record: dict[str, Any] | None,
    head: Any,
    parent: Any,
) -> None:
    """Refuse mixed product and Sync snapshots when a provenance head exists."""
    if head is None:
        return
    # Acceptance precedes product projection; checkpoint failures can also
    # leave products ahead of both applied heads. Never mix these snapshots.
    if (
        head.apply_status != "applied"
        or parent is None
        or parent.apply_status != "applied"
        or parent.object_revision != note["version"]
        or (parent.operation == "tombstone") != bool(note.get("deleted"))
        or record is None
        or record["version"] != head.object_revision
        or record["object_hash"] != head.payload_hash
        or record["deleted"] != (head.operation == "tombstone")
    ):
        raise _note_sync_http_error(SyncStoreError("notes_provenance_projection_incomplete"))


def _check_provenance_heads(
    note: dict[str, Any],
    record: dict[str, Any] | None,
    service: SyncV2Service | None,
    dataset: SyncDataset | None,
) -> None:
    """Refuse mixed product and Sync snapshots for either read path."""
    if service is not None and dataset is not None:
        head = service.store.get_current_head(dataset.dataset_id, "notes.provenance", str(note["id"]))
        if head is not None:
            parent = service.store.get_current_head(dataset.dataset_id, "notes.note", str(note["id"]))
            _validate_provenance_head_pair(note, record, head, parent)


def _replay_local_provenance(
    db: CharactersRAGDB, *, key: str | None, operation: str, fields: dict[str, Any]
) -> tuple[str | None, dict[str, Any] | None]:
    """Look up immutable raw request identity before title work or version checks."""
    if not key or not key.strip():
        return None, None
    fingerprint = NotesOrganizationCoordinator.request_fingerprint(operation, fields)
    return fingerprint, db.note_provenance_store.read_receipt(key.strip(), fingerprint)


def _save_local_provenance_note(
    db: CharactersRAGDB,
    *,
    note_id: str,
    fields: dict[str, Any],
    provenance: dict[str, Any] | None,
    provenance_version: int | None,
    expected_version: int = 0,
    keywords: list[str] | None = None,
    folder_paths: list[str] | None = None,
    receipt_key: str | None = None,
    request_fingerprint: str | None = None,
    restore: bool = False,
    product_guard: GuardedProductMutation | None = None,
) -> dict[str, Any]:
    """Include organization and the validated acknowledgment in the shared local save."""

    def load_result(saved_id: str) -> dict[str, Any]:
        summary = _sync_note_keywords(db, note_id=saved_id, keywords=keywords) if keywords is not None else None
        if folder_paths is not None:
            db.sync_note_folders(saved_id, folder_paths)
        note = db.get_note_by_id(saved_id)
        if note is None:
            raise CharactersRAGDBError("Created note could not be retrieved.")
        response = _attach_folders_inline(db, _attach_keywords_inline(db, note))
        if summary and summary.get("failed_count", 0):
            response["keyword_sync"] = {key: summary[key] for key in ("failed_count", "failed_keywords")}
        return NoteResponse.model_validate(response).model_dump(mode="json")

    try:
        return save_local_note(
            db,
            note_id=note_id,
            fields=fields,
            expected_note_version=expected_version,
            provenance=provenance,
            expected_provenance_version=provenance_version,
            receipt_key=receipt_key.strip() if receipt_key and receipt_key.strip() else None,
            request_fingerprint=request_fingerprint,
            load_result=load_result,
            restore=restore,
            product_guard=product_guard,
        )
    except ResearchNoteMembershipConflict as exc:
        raise _research_note_conflict() from exc


def _attach_provenance_bulk(db: CharactersRAGDB, notes: list[dict[str, Any]], *, portable: bool = False) -> None:
    """Use the same canonical read/portable policy on every collection surface."""
    for note in notes:
        _attach_note_provenance(db, note, portable=portable)


def _reconcile_note_tasks_after_save(
    *,
    db: CharactersRAGDB,
    note_data: dict[str, Any],
    current_user: User,
    task_service: NotesTaskService,
) -> None:
    """Synchronize markdown checklist tasks for a note row that was just saved."""
    note_id = str(note_data["id"])
    note_version = int(note_data["version"])
    try:
        task_service.reconcile_note(
            db=db,
            note_id=note_id,
            note_version=note_version,
            content=str(note_data.get("content") or ""),
            actor=TaskActor(actor_type="user", actor_id=str(current_user.id)),
        )
    except Exception:  # noqa: BLE001 - saved notes must survive task reconciliation failure.
        logger.warning("notes_task_reconciliation_failed")


def _safe_note_attachment_dirname(note_id: str) -> str:
    return safe_legacy_note_attachment_dirname(note_id)


def _get_note_attachments_base_dir(user_id: int | str) -> Path:
    user_root = DatabasePaths.get_user_base_directory(user_id)
    base_dir = legacy_attachment_base_directory(user_id, user_root=user_root)
    user_root_resolved = user_root.resolve()
    base_dir_resolved = base_dir.resolve()
    try:
        base_dir_resolved.relative_to(user_root_resolved)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Invalid attachment storage path",
        ) from exc
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir_resolved


def _get_note_attachments_dir(user_id: int | str, note_id: str, *, create: bool = False) -> Path:
    base_dir = _get_note_attachments_base_dir(user_id)
    note_dir = legacy_attachment_note_directory(
        user_id,
        note_id,
        user_root=base_dir.parent,
    ).resolve()
    try:
        note_dir.relative_to(base_dir)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid note attachment path") from exc
    if create:
        note_dir.mkdir(parents=True, exist_ok=True)
    return note_dir


def _sanitize_attachment_file_name(raw_name: str) -> str:
    try:
        return sanitize_note_attachment_file_name(raw_name)
    except NoteAttachmentPolicyError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


def _publish_legacy_attachment(staged: Path, note_dir: Path, file_name: str, metadata_json: str) -> Path:
    """Link a completed sidecar first, then expose its data without replacing any other upload."""
    # Uploads whose names resemble internal sidecars must still get listable filenames.
    reserved_name = file_name.casefold().endswith(_NOTES_ATTACHMENT_META_SUFFIX)
    extension = Path(file_name).suffix if reserved_name else "".join(Path(file_name).suffixes)
    stem = file_name[: -len(extension)] if extension else file_name
    staged_metadata = _attachment_metadata_path(staged)
    for index in range(1 if reserved_name else 0, 1000):
        suffix = f"-{index}" if index else ""
        stem_limit = max(1, _NOTES_ATTACHMENT_MAX_FILENAME_LEN - len(extension) - len(suffix))
        target = note_dir / f"{stem[:stem_limit]}{suffix}{extension}"
        if target.exists() or legacy_attachment_has_ambiguous_sidecar(target):
            continue  # Preserve historical files and any ambiguous sidecars.
        metadata = _attachment_metadata_path(target)
        _write_attachment_metadata(staged, serialized=metadata_json)
        try:
            os.link(staged_metadata, metadata)
        except FileExistsError:
            continue
        try:
            # A Web Clipper slot can update its sidecar in place. A new attempt
            # must rebuild our metadata on a private inode.
            staged_metadata.unlink()
            os.link(staged, target)
        except FileExistsError:
            # A named-slot writer won the data path and owns its adjacent sidecar.
            continue
        except BaseException:
            metadata.unlink()
            raise
        return target
    raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Unable to allocate unique attachment filename")


async def _store_legacy_attachment(
    file: UploadFile,
    note_dir: Path,
    file_name: str,
    original_name: str,
    max_bytes: int,
    dataset_id: str | None,
) -> Path:
    """Keep bounded writes private until both the data and its metadata are complete."""
    with TemporaryDirectory(dir=note_dir, prefix=".upload-") as staging:
        staged = Path(staging) / "payload"
        size = 0
        with staged.open("wb") as stream:
            while chunk := await file.read(min(64 * 1024, max_bytes - size + 1)):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"Attachment exceeds maximum size of {max_bytes} bytes",
                    )
                if await to_thread.run_sync(stream.write, chunk) != len(chunk):
                    raise OSError("Incomplete attachment write")
        if not size:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Attachment file is empty")
        _reject_inactive_attachment_dataset(dataset_id)
        metadata_json = json.dumps(
            {
                "original_file_name": original_name,
                "content_type": file.content_type or mimetypes.guess_type(file_name)[0],
                "size_bytes": size,
                "uploaded_at": datetime.now(timezone.utc).isoformat(),
            },
            ensure_ascii=False,
        )
        return _publish_legacy_attachment(staged, note_dir, file_name, metadata_json)


def _attachment_metadata_path(file_path: Path) -> Path:
    return legacy_attachment_metadata_path(file_path)


def _parse_uploaded_at(value: Any, fallback: datetime) -> datetime:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, str):
        text = value.strip()
        if text:
            if text.endswith("Z"):
                text = f"{text[:-1]}+00:00"
            try:
                parsed = datetime.fromisoformat(text)
                if parsed.tzinfo is None:
                    return parsed.replace(tzinfo=timezone.utc)
                return parsed.astimezone(timezone.utc)
            except _NOTES_NONCRITICAL_EXCEPTIONS:
                return fallback
    return fallback


def _read_attachment_metadata(file_path: Path) -> dict[str, Any]:
    metadata_path = _attachment_metadata_path(file_path)
    if not metadata_path.exists() or legacy_attachment_has_ambiguous_sidecar(file_path):
        return {}
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except _NOTES_NONCRITICAL_EXCEPTIONS:
        return {}
    if isinstance(payload, dict):
        return payload
    return {}


def _write_attachment_metadata(file_path: Path, *, serialized: str) -> None:
    metadata_path = _attachment_metadata_path(file_path)
    if metadata_path.write_text(serialized, encoding="utf-8") != len(serialized):
        raise OSError("Incomplete attachment metadata write")


def _to_attachment_response(note_id: str, file_path: Path) -> dict[str, Any]:
    file_stat = file_path.stat()
    uploaded_fallback = datetime.fromtimestamp(file_stat.st_mtime, tz=timezone.utc)
    metadata = _read_attachment_metadata(file_path)
    original_file_name = str(metadata.get("original_file_name") or file_path.name)
    content_type = metadata.get("content_type")
    if content_type is None:
        content_type = mimetypes.guess_type(file_path.name)[0]
    uploaded_at = _parse_uploaded_at(metadata.get("uploaded_at"), uploaded_fallback)
    size_bytes = metadata.get("size_bytes")
    if not isinstance(size_bytes, int) or size_bytes < 0:
        size_bytes = int(file_stat.st_size)
    encoded_note_id = quote(str(note_id), safe="")
    encoded_file_name = quote(file_path.name, safe="")
    return {
        "file_name": file_path.name,
        "original_file_name": original_file_name,
        "content_type": content_type,
        "size_bytes": int(size_bytes),
        "uploaded_at": uploaded_at,
        "url": f"/api/v1/notes/{encoded_note_id}/attachments/{encoded_file_name}",
    }


def _canonical_to_legacy_attachment_response(
    attachment: NoteAttachment,
) -> dict[str, object]:
    """Translate a canonical projection row to the legacy filename response."""

    encoded_note_id = quote(attachment.note_id, safe="")
    encoded_file_name = quote(attachment.file_name, safe="")
    return {
        "file_name": attachment.file_name,
        "original_file_name": attachment.original_file_name,
        "content_type": attachment.content_type,
        "size_bytes": attachment.size_bytes,
        "uploaded_at": datetime.fromisoformat(
            attachment.created_at.replace("Z", "+00:00")
        ),
        "url": (
            f"/api/v1/notes/{encoded_note_id}/attachments/{encoded_file_name}"
        ),
    }

# --- Title options helper -----------------------------------------------------
def _field_supplied(model_obj: Any, field_name: str) -> bool:
    """Return True if the incoming model explicitly supplied the field.

    Works across Pydantic v2 (model_fields_set) and v1 (__fields_set__).
    Falls back to checking a best-effort dump with exclude_unset.
    """
    try:
        s = getattr(model_obj, "model_fields_set", None)
        if isinstance(s, set):
            return field_name in s
    except _NOTES_NONCRITICAL_EXCEPTIONS:
        pass
    try:
        s = getattr(model_obj, "__fields_set__", None)  # pydantic v1
        if isinstance(s, set):
            return field_name in s
    except _NOTES_NONCRITICAL_EXCEPTIONS:
        pass
    try:
        from tldw_Server_API.app.core.Utils.pydantic_compat import model_dump_compat as _dump
        data = _dump(model_obj, exclude_unset=True)
        return field_name in (data or {})
    except _NOTES_NONCRITICAL_EXCEPTIONS:
        return False


def _build_title_opts(note_in: Any) -> TitleGenOptions:
    """Build TitleGenOptions from request payload with sane defaults and clamping.

    - Strategy: use client-provided value if supplied; otherwise fall back to default setting.
    - LLM gating: downgrade to heuristic when LLM strategies are disabled.
    - Max length: coerce to int, default 250, clamp to [min_len, max_len_bound].
    """
    # Resolve strategy honoring client intent when provided
    default_strategy = str(_config.settings.get("NOTES_TITLE_DEFAULT_STRATEGY", "heuristic")).lower()
    if _field_supplied(note_in, "title_strategy"):
        strategy = getattr(note_in, "title_strategy", default_strategy) or default_strategy
    else:
        strategy = default_strategy

    # Apply LLM enabled gate after resolving strategy
    if strategy in ("llm", "llm_fallback") and not bool(_config.settings.get("NOTES_TITLE_LLM_ENABLED", False)):
        strategy = "heuristic"

    # Resolve and clamp max length
    try:
        raw_len = getattr(note_in, "title_max_len", None)
        max_len_val = int(raw_len) if raw_len is not None else 250
    except _NOTES_NONCRITICAL_EXCEPTIONS:
        max_len_val = 250
    try:
        max_bound = int(_config.settings.get("NOTES_TITLE_MAX_LEN", 1000))
        if max_bound <= 0:
            max_bound = 1000
    except _NOTES_NONCRITICAL_EXCEPTIONS:
        max_bound = 1000
    min_bound = 10
    # Clamp to API schema max for titles (NoteBase.title max_length=255).
    schema_max = 255
    max_bound = min(max_bound, schema_max)
    if max_bound < min_bound:
        max_bound = min_bound
    if max_len_val < min_bound:
        max_len_val = min_bound
    if max_len_val > max_bound:
        max_len_val = max_bound

    opts = TitleGenOptions()
    if strategy == "llm":
        opts.strategy = "llm"
    elif strategy == "llm_fallback":
        opts.strategy = "llm_fallback"
    else:
        opts.strategy = "heuristic"
    opts.max_len = max_len_val
    try:
        opts.language = getattr(note_in, "language", None)
    except _NOTES_NONCRITICAL_EXCEPTIONS:
        opts.language = None
    return opts

# --- Note link validation -----------------------------------------------------
def _normalize_optional_id(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return str(value).strip() or None


def _validate_note_links(
    db: CharactersRAGDB,
    conversation_id: Optional[str],
    message_id: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    normalized_conversation_id = _normalize_optional_id(conversation_id)
    normalized_message_id = _normalize_optional_id(message_id)

    if normalized_conversation_id:
        conv = db.conversation_store.get_conversation_by_id(normalized_conversation_id)
        if not conv:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")

    message_conversation_id = None
    if normalized_message_id:
        message_conversation_id = db.get_message_conversation_id(normalized_message_id)
        if not message_conversation_id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Message not found")

    if normalized_conversation_id and normalized_message_id:
        if message_conversation_id != normalized_conversation_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Message not found in conversation",
            )

    return normalized_conversation_id, normalized_message_id


# --- CSV export helper --------------------------------------------------------
def _notes_csv_response(notes_data: list[dict[str, Any]], include_keywords: bool) -> StreamingResponse:
    import csv
    import io
    output = io.StringIO()
    writer = csv.writer(output)
    headers = ["id", "title", "content", "created_at", "last_modified", "version", "client_id"]
    if include_keywords:
        headers.append("keywords")
    writer.writerow(headers)
    for n in notes_data:
        row = [
            n.get("id"),
            n.get("title"),
            n.get("content"),
            n.get("created_at"),
            n.get("last_modified") or n.get("updated_at"),
            n.get("version"),
            n.get("client_id"),
        ]
        if include_keywords:
            kws = n.get("keywords") or []
            row.append(",".join([str(k.get("keyword")) for k in kws if isinstance(k, dict) and k.get("keyword") is not None]))
        writer.writerow(row)
    output.seek(0)
    from datetime import datetime as _dt
    from datetime import timezone
    headers_map = {"Content-Disposition": f"attachment; filename=notes_export_{_dt.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.csv"}
    return StreamingResponse(output, media_type="text/csv; charset=utf-8", headers=headers_map)


def _parse_keyword_tokens_inline(value: str) -> list[str]:
    raw = value.strip()
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    if not raw:
        return []
    out: list[str] = []
    for part in raw.split(","):
        token = part.strip().strip('"').strip("'")
        if token:
            out.append(token)
    return out


def _normalize_import_keywords(raw_keywords: Any) -> list[str]:
    if raw_keywords is None:
        return []
    tokens: list[str] = []
    if isinstance(raw_keywords, str):
        tokens.extend(_parse_keyword_tokens_inline(raw_keywords))
    elif isinstance(raw_keywords, list):
        for item in raw_keywords:
            text = _keyword_text_from_row(item)
            if text:
                tokens.append(text)
    elif isinstance(raw_keywords, dict):
        maybe = raw_keywords.get("keywords")
        if maybe is not None:
            return _normalize_import_keywords(maybe)
    deduped: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        key = normalize_keyword_identity(token)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(token)
    return deduped


def _fallback_title_from_filename(file_name: str | None) -> str | None:
    if not file_name:
        return None
    stem = Path(file_name).stem.strip()
    if not stem:
        return None
    stem = stem.replace("_", " ").replace("-", " ").strip()
    return stem[:255] if stem else None


def _extract_json_note_rows(payload: Any) -> list[Any]:
    """Keep every source row so the importer can report failures by position."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("notes", "data", "items", "results"):
            candidate = payload.get(key)
            if isinstance(candidate, list):
                return candidate
        if any(key in payload for key in ("title", "content", "id", "metadata", "keywords")):
            return [payload]
    raise InputError(  # noqa: TRY003
        "JSON import must be a note object, a note array, or an export wrapper containing notes/data/items/results."
    )


def _normalize_import_note_row(row: dict[str, Any], fallback_title: str | None = None) -> dict[str, Any]:
    """Normalize one JSON row while preserving the intent of its keyword fields.

    Default exports leave membership unspecified. A missing or null top-level
    value falls back to historical `metadata.keywords`. An empty list requests
    removal of existing links.
    """
    raw_id = row.get("id")
    note_id = str(raw_id).strip() if raw_id is not None else None
    if note_id == "":
        note_id = None

    title = _normalize_keyword_text(row.get("title"))
    raw_content = row.get("content")
    content = "" if raw_content is None else str(raw_content)

    raw_keywords = row.get("keywords")
    metadata = row.get("metadata")
    if raw_keywords is None and isinstance(metadata, dict):
        raw_keywords = metadata.get("keywords")

    if not title:
        title = _normalize_keyword_text(fallback_title)
    if not title:
        first_line = next((line.strip() for line in content.splitlines() if line.strip()), "")
        title = first_line[:255] if first_line else None
    if not title:
        raise InputError("Imported note is missing a title and usable content.")  # noqa: TRY003
    if not content:
        content = title

    provenance = row.get("knowledge_provenance")
    provenance = (
        validate_notes_provenance_payload(provenance) if provenance is not None else read_notes_provenance(content)
    )
    provenance_version = row.get("expected_provenance_version", row.get("knowledge_provenance_version"))
    if provenance_version is not None and (
        type(provenance_version) is not int or not 0 <= provenance_version <= 9_007_199_254_740_991
    ):
        raise InputError("Invalid expected_provenance_version")
    # A row's `pinned_at` is ignored on purpose (NL-10): JSON exports carry it, but an
    # imported note starts unpinned and an overwritten note keeps its own pin. Pins move
    # between devices through POST /notes/pins/import, not through note import.
    return {
        "knowledge_provenance": provenance,
        "expected_provenance_version": provenance_version,
        "provenance_explicit": row.get("knowledge_provenance") is not None,
        "id": note_id,
        "title": title[:255],
        "content": content,
        "keywords": _normalize_import_keywords(raw_keywords),
        "keywords_provided": raw_keywords is not None,
    }


def _extract_markdown_frontmatter_keywords(text: str) -> tuple[list[str], str]:
    normalized = text.replace("\r\n", "\n").lstrip("\ufeff")
    lines = normalized.split("\n")
    if not lines or lines[0].strip() != "---":
        return [], normalized

    end_index = None
    for idx in range(1, min(len(lines), 2000)):
        if lines[idx].strip() == "---":
            end_index = idx
            break
    if end_index is None:
        return [], normalized

    keywords: list[str] = []
    frontmatter_lines = lines[1:end_index]
    idx = 0
    while idx < len(frontmatter_lines):
        stripped = frontmatter_lines[idx].strip()
        lower = stripped.lower()
        if lower.startswith("tags:") or lower.startswith("keywords:"):
            _, _, value = stripped.partition(":")
            inline_value = value.strip()
            if inline_value:
                keywords.extend(_parse_keyword_tokens_inline(inline_value))
            else:
                idx += 1
                while idx < len(frontmatter_lines):
                    nested = frontmatter_lines[idx].strip()
                    if not nested.startswith("-"):
                        idx -= 1
                        break
                    token = nested[1:].strip().strip('"').strip("'")
                    if token:
                        keywords.append(token)
                    idx += 1
        idx += 1

    deduped = _normalize_import_keywords(keywords)
    body = "\n".join(lines[end_index + 1 :])
    return deduped, body


def _parse_markdown_import_note(content: str, fallback_title: str | None = None) -> dict[str, Any]:
    keywords, body = _extract_markdown_frontmatter_keywords(content)
    lines = body.replace("\r\n", "\n").split("\n")

    title: str | None = None
    content_lines = lines
    first_non_empty_index = None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        first_non_empty_index = idx
        if stripped.startswith("# "):
            title = stripped[2:].strip()
            content_lines = lines[idx + 1 :]
        break

    if not title:
        title = _normalize_keyword_text(fallback_title)
    if not title and first_non_empty_index is not None:
        title = lines[first_non_empty_index].strip()[:255]
        content_lines = lines[first_non_empty_index + 1 :]
    if not title:
        title = "Imported note"

    note_content = "\n".join(content_lines).strip("\n")
    if not note_content:
        note_content = title

    return {
        "id": None,
        "title": title[:255],
        "content": note_content,
        "keywords": keywords,
        "keywords_provided": len(keywords) > 0,
    }


# --- Keyword attach helper ----------------------------------------------------
def _attach_keywords_bulk(db: CharactersRAGDB, notes_data: list[dict[str, Any]]) -> list[dict[str, Any]]:
    note_ids = [
        note_id for nd in notes_data if isinstance(nd, dict) and isinstance(note_id := nd.get("id"), str) and note_id
    ]
    if not note_ids:
        return notes_data
    try:
        kw_map = db.get_keywords_for_notes(note_ids)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        logger.warning(f"Bulk keyword lookup failed: {e}")
        return notes_data
    for nd in notes_data:
        if isinstance(nd, dict):
            nid = nd.get("id")
            if nid:
                nd["keywords"] = kw_map.get(nid, [])
    return notes_data


def _attach_folders_bulk(db: CharactersRAGDB, notes_data: list[dict[str, Any]]) -> list[dict[str, Any]]:
    _attach_provenance_bulk(db, notes_data)
    note_ids = [
        note_id for nd in notes_data if isinstance(nd, dict) and isinstance(note_id := nd.get("id"), str) and note_id
    ]
    if not note_ids:
        return notes_data
    try:
        folder_map = db.get_note_folders_for_notes(note_ids)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        logger.warning(f"Bulk folder lookup failed: {e}")
        return notes_data
    for nd in notes_data:
        if isinstance(nd, dict):
            nid = nd.get("id")
            if nid:
                nd["folders"] = folder_map.get(nid, [])
    return notes_data


# --- Keyword attach helper ----------------------------------------------------
def _attach_keywords_inline(db: CharactersRAGDB, note_dict: dict[str, Any]) -> dict[str, Any]:
    try:
        if note_dict and note_dict.get('id'):
            note_dict['keywords'] = db.get_keywords_for_note(note_id=note_dict['id'])
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        logger.warning(f"Failed to attach keywords to note {note_dict.get('id')}: {e}")
    return note_dict


def _attach_folders_inline(db: CharactersRAGDB, note_dict: dict[str, Any]) -> dict[str, Any]:
    _attach_note_provenance(db, note_dict)
    try:
        if note_dict and note_dict.get("id"):
            note_dict["folders"] = db.get_note_folders_for_note(note_id=note_dict["id"])
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        logger.warning(f"Failed to attach folders to note {note_dict.get('id')}: {e}")
    return note_dict


def _normalize_keyword_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _keyword_text_from_row(row: Any) -> Optional[str]:
    if isinstance(row, dict):
        for key in ("keyword", "keyword_text", "text"):
            if key in row:
                return _normalize_keyword_text(row.get(key))
    return _normalize_keyword_text(row)


def _get_or_create_keyword_row(db: CharactersRAGDB, keyword_text: Any) -> Optional[dict[str, Any]]:
    """Return existing keyword row or create one, handling concurrent creation."""
    text = _normalize_keyword_text(keyword_text)
    if not text:
        return None
    kw_row = db.get_keyword_by_text(text)
    if kw_row:
        return kw_row
    try:
        kw_id = db.add_keyword(text)
    except (ConflictError, UniqueConstraintError):
        # Created concurrently (PostgreSQL reports a unique violation): use that row.
        kw_row = db.get_keyword_by_text(text)
        if kw_row:
            return kw_row
        raise
    if kw_id is None:
        return None
    return db.get_keyword_by_id(kw_id)


def _desired_note_keywords(keywords: list[str]) -> dict[str, str]:
    """Map each requested tag's identity to its first display text."""
    desired: dict[str, str] = {}
    for kw in keywords:
        text = _normalize_keyword_text(kw)
        if text:
            desired.setdefault(normalize_keyword_identity(text), text)
    return desired


def _resolve_note_keyword_rows(
    db: CharactersRAGDB, desired: dict[str, str]
) -> dict[str, Optional[dict[str, Any]]]:
    """Get or create the keyword row for each requested tag (None when that fails).

    Creation is idempotent by identity, so it needs no lock. Run it outside any
    transaction: on PostgreSQL a concurrent insert of the same tag fails with a unique
    violation, which would abort the whole enclosing transaction.
    """
    resolved: dict[str, Optional[dict[str, Any]]] = {}
    for key, text in desired.items():
        try:
            row = _get_or_create_keyword_row(db, text)
        except _NOTES_NONCRITICAL_EXCEPTIONS as err:
            logger.warning(f"Keyword lookup or creation failed for '{text}': {err}")
            row = None
        resolved[key] = row if row and row.get("id") is not None else None
    return resolved


def _relink_note_keywords(
    db: CharactersRAGDB,
    note_id: str,
    desired: dict[str, str],
    resolved: dict[str, Optional[dict[str, Any]]],
) -> dict[str, Any]:
    """Link and unlink a note's keywords to match ``desired``, using resolved rows only."""
    try:
        existing_rows = db.get_keywords_for_note(note_id=note_id)
    except _NOTES_NONCRITICAL_EXCEPTIONS as err:
        logger.warning(f"Keyword sync lookup failed for note {note_id}: {err}")
        existing_rows = []

    existing_by_key: dict[str, dict[str, Any]] = {}
    for row in existing_rows:
        text = _keyword_text_from_row(row)
        if not text:
            continue
        existing_by_key[normalize_keyword_identity(text)] = row

    failed_keywords: list[str] = []
    attached_count = 0

    for key, row in existing_by_key.items():
        if key in desired:
            attached_count += 1
            continue
        kw_id = row.get("id") if isinstance(row, dict) else None
        if kw_id is None:
            continue
        try:
            db.unlink_note_from_keyword(note_id=note_id, keyword_id=int(kw_id))
        except _NOTES_NONCRITICAL_EXCEPTIONS as err:
            logger.warning(f"Keyword unlink failed for note {note_id}, keyword {kw_id}: {err}")

    for key, text in desired.items():
        if key in existing_by_key:
            continue
        kw_row = resolved.get(key)
        if kw_row is None:
            failed_keywords.append(text)
            continue
        try:
            db.link_note_to_keyword(note_id=note_id, keyword_id=int(kw_row["id"]))
            attached_count += 1
        except _NOTES_NONCRITICAL_EXCEPTIONS as err:
            failed_keywords.append(text)
            logger.warning(f"Keyword attach failed for '{text}' on note {note_id}: {err}")

    return {
        "failed_count": len(failed_keywords),
        "failed_keywords": failed_keywords,
        "requested_count": len(desired),
        "attached_count": attached_count,
    }


def _sync_note_keywords(db: CharactersRAGDB, note_id: str, keywords: list[str]) -> dict[str, Any]:
    """Sync note keywords and return a summary of attachment failures.

    The note save itself should succeed even if one or more keyword operations fail.
    This summary allows clients to surface a partial-success warning.
    """
    desired = _desired_note_keywords(keywords)
    return _relink_note_keywords(db, note_id, desired, _resolve_note_keyword_rows(db, desired))


def _note_organization_ids(db: CharactersRAGDB, note_id: str) -> tuple[set[Any], set[Any]]:
    keyword_ids = {row.get("id") for row in db.get_keywords_for_note(note_id=note_id)}
    folder_ids = {row.get("id") for row in db.get_note_folders_for_note(note_id)}
    return keyword_ids, folder_ids


def _sync_note_organization(
    db: CharactersRAGDB,
    *,
    note_id: str,
    keywords: list[str] | None,
    folder_paths: list[str] | None,
    bump_from_version: int | None,
) -> dict[str, Any] | None:
    """Relink a note's tags and folders, and return the keyword sync summary.

    With ``bump_from_version`` set, nothing else saved the note in this request, so a
    relink that changes the links also advances the note's version (#3157). Without
    that, two clients at the same version could both replace the tags. The relink and
    the version check share one transaction: a stale version rolls the relink back.
    Keyword rows are resolved or created before it opens (see
    ``_resolve_note_keyword_rows``), so it only links, unlinks and bumps.
    """
    if bump_from_version is None:
        summary = _sync_note_keywords(db, note_id=note_id, keywords=keywords) if keywords is not None else None
        if folder_paths is not None:
            db.sync_note_folders(note_id, folder_paths)
        return summary
    desired = _desired_note_keywords(keywords) if keywords is not None else None
    resolved = _resolve_note_keyword_rows(db, desired) if desired is not None else {}
    with db.transaction():
        before = _note_organization_ids(db, note_id)
        summary = _relink_note_keywords(db, note_id, desired, resolved) if desired is not None else None
        if folder_paths is not None:
            db.sync_note_folders(note_id, folder_paths)
        if _note_organization_ids(db, note_id) != before:
            db.note_store.bump_note_version(note_id, bump_from_version)
    return summary


def _relink_one_note_keyword(
    db: CharactersRAGDB,
    *,
    note_id: str,
    keyword_id: int,
    link: bool,
) -> bool:
    """Link or unlink one tag; when the link set changed, advance the note's version.

    A tag change is an edit, so other clients' expected-version must see it, as with a
    tags-only PATCH (#3157, W5-6). These routes take no expected-version, so the version
    is incremented in place, in the relink's transaction: an edit that lands at the same
    time moves it on too, and neither fails. Only the routes' non-Sync path calls this:
    under Sync v2 a note's version is its ``notes.note`` revision, and those routes
    capture a ``notes.keyword_link`` relationship instead.
    """
    with db.transaction():
        if link:
            changed = db.link_note_to_keyword(note_id=note_id, keyword_id=keyword_id)
        else:
            changed = db.unlink_note_from_keyword(note_id=note_id, keyword_id=keyword_id)
        if changed:
            db.note_store.advance_note_version(note_id)
    return changed


def _build_import_note_companion_event(
    *,
    db: CharactersRAGDB,
    note_id: str | int,
    operation: str,
    patch: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reload an imported note and build a stable companion activity payload."""
    reloaded_note = db.get_note_by_id(str(note_id))
    if not reloaded_note:
        raise CharactersRAGDBError(
            f"Imported {str(operation).replace('_', ' ')} note could not be reloaded."
        )
    reloaded_note = _attach_keywords_inline(db, reloaded_note)
    reloaded_note = _attach_folders_inline(db, reloaded_note)
    return build_note_bulk_import_activity(
        note=reloaded_note,
        operation=operation,
        route="/api/v1/notes/import",
        surface="api.notes.import",
        patch=patch,
    )


_NOTES_KEYWORD_TOKEN_MAX_COUNT = 20
_NOTES_KEYWORD_TOKEN_MAX_RAW_COUNT = 100
_NOTES_KEYWORD_TOKEN_MAX_LENGTH = 100


def _normalize_keyword_tokens(tokens: Optional[list[str]], name: str = "tokens") -> list[str]:
    """Trim and dedupe keyword tokens; ``name`` is the query list a 400 names."""
    if not tokens:
        return []
    if len(tokens) > _NOTES_KEYWORD_TOKEN_MAX_RAW_COUNT:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Too many keyword tokens in {name}; maximum raw tokens is {_NOTES_KEYWORD_TOKEN_MAX_RAW_COUNT}.",
        )
    seen: set[str] = set()
    out: list[str] = []
    for token in tokens:
        if token is None:
            continue
        text = str(token).strip()
        if not text:
            continue
        if len(text) > _NOTES_KEYWORD_TOKEN_MAX_LENGTH:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Keyword tokens must be {_NOTES_KEYWORD_TOKEN_MAX_LENGTH} characters or fewer.",
            )
        key = normalize_keyword_identity(text)
        if key in seen:
            continue
        if len(out) >= _NOTES_KEYWORD_TOKEN_MAX_COUNT:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Too many keyword tokens in {name}; maximum is {_NOTES_KEYWORD_TOKEN_MAX_COUNT}.",
            )
        seen.add(key)
        out.append(text)
    return out


def _attach_collection_keywords_inline(
    db: CharactersRAGDB,
    collection_dict: dict[str, Any],
) -> dict[str, Any]:
    try:
        collection_id_raw = collection_dict.get("id")
        if collection_id_raw is None:
            return collection_dict
        collection_id = int(collection_id_raw)
        collection_dict["keywords"] = db.get_keywords_for_collection(collection_id=collection_id)
    except _NOTES_NONCRITICAL_EXCEPTIONS as err:
        logger.warning(
            "Failed to attach keywords for collection {}: {}",
            collection_dict.get("id"),
            err,
        )
    return collection_dict


def _sync_collection_keywords(
    db: CharactersRAGDB,
    collection_id: int,
    keywords: list[str],
) -> dict[str, Any]:
    """Sync keyword links for a collection using desired keyword texts."""
    desired: dict[str, str] = {}
    for kw in keywords:
        text = _normalize_keyword_text(kw)
        if not text:
            continue
        key = normalize_keyword_identity(text)
        if key not in desired:
            desired[key] = text

    try:
        existing_rows = db.get_keywords_for_collection(collection_id=collection_id)
    except _NOTES_NONCRITICAL_EXCEPTIONS as err:
        logger.warning("Collection keyword lookup failed for {}: {}", collection_id, err)
        existing_rows = []

    existing_by_key: dict[str, dict[str, Any]] = {}
    for row in existing_rows:
        text = _keyword_text_from_row(row)
        if not text:
            continue
        existing_by_key[normalize_keyword_identity(text)] = row

    desired_keys = set(desired.keys())
    failed_keywords: list[str] = []
    linked_count = 0

    for key, row in existing_by_key.items():
        if key in desired_keys:
            linked_count += 1
            continue
        kw_id = row.get("id") if isinstance(row, dict) else None
        if kw_id is None:
            continue
        try:
            db.unlink_collection_from_keyword(collection_id=collection_id, keyword_id=int(kw_id))
        except _NOTES_NONCRITICAL_EXCEPTIONS as err:
            logger.warning(
                "Collection keyword unlink failed for collection {}, keyword {}: {}",
                collection_id,
                kw_id,
                err,
            )

    for key, text in desired.items():
        if key in existing_by_key:
            continue
        try:
            kw_row = _get_or_create_keyword_row(db, text)
            if kw_row and kw_row.get("id") is not None:
                db.link_collection_to_keyword(collection_id=collection_id, keyword_id=int(kw_row["id"]))
                linked_count += 1
            else:
                failed_keywords.append(text)
        except _NOTES_NONCRITICAL_EXCEPTIONS as err:
            failed_keywords.append(text)
            logger.warning(
                "Collection keyword link failed for collection {}, keyword '{}': {}",
                collection_id,
                text,
                err,
            )

    return {
        "failed_count": len(failed_keywords),
        "failed_keywords": failed_keywords,
        "requested_count": len(desired),
        "linked_count": linked_count,
    }


# --- Helper for Exception Handling (largely the same) ---
def handle_db_errors(e: Exception, entity_type: str = "resource") -> NoReturn:
    from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import LedgerUnavailable

    if isinstance(e, LedgerUnavailable):
        from tldw_Server_API.app.api.v1.API_Deps.notes_recovery import _detail

        raise HTTPException(status_code=503, detail=_detail(e)) from None
    if isinstance(e, ConflictError) and e.args and e.args[0] == "note_purged":
        raise HTTPException(status_code=409, detail={"error_code": "note_purged", "message": "Note was permanently deleted."})
    if isinstance(e, SyncStoreError):
        raise _note_sync_http_error(e)
    if isinstance(e, HTTPException):  # If it's already an HTTPException, re-raise
        raise e
    if isinstance(
        e,
        (
            NotesOrganizationResourceNotFoundError,
            NotesOrganizationVersionConflictError,
        ),
    ):
        raise _note_sync_http_error(e)

    log_level = "WARNING"  # Default to warning for known DB operational errors
    http_status_code = status.HTTP_500_INTERNAL_SERVER_ERROR  # Default
    detail_message = f"An unexpected error occurred while processing your request for {entity_type}."

    if isinstance(e, InputError):
        http_status_code = status.HTTP_400_BAD_REQUEST
        detail_message = str(e)
    elif isinstance(e, ConflictError):
        http_status_code = status.HTTP_409_CONFLICT
        # Prioritize version mismatch and not-found semantics
        exception_message_str = str(e.args[0]) if e.args else str(e)  # Get the primary message
        lowered_msg = exception_message_str.lower()
        if "version mismatch" in lowered_msg:
            detail_message = "The resource has been modified since you last fetched it. Please refresh and try again."
        elif "not found" in lowered_msg or "soft-deleted" in lowered_msg or "soft deleted" in lowered_msg:
            http_status_code = status.HTTP_404_NOT_FOUND
            if "conversation" in lowered_msg or "message" in lowered_msg:
                detail_message = exception_message_str
            else:
                resource_name = entity_type or "resource"
                detail_message = f"{resource_name.capitalize()} not found."
        elif hasattr(e, 'entity') and e.entity and hasattr(e, 'entity_id') and e.entity_id:
            detail_message = f"A conflict occurred with {e.entity} (ID: {e.entity_id}). It might have been modified or deleted, or a unique constraint was violated."
        elif "already exists" in lowered_msg:
            detail_message = f"A {entity_type} with the provided identifier already exists."
        else:  # Generic conflict based on the exception's original message
            detail_message = exception_message_str
    elif isinstance(e, CharactersRAGDBError):  # General DB Error from our library
        log_level = "ERROR"
        detail_message = f"A database error occurred while processing your request for {entity_type}."
    elif isinstance(e, ValueError):  # Catch generic ValueErrors that might not be InputError
        http_status_code = status.HTTP_400_BAD_REQUEST
        detail_message = str(e)
    else:  # Truly unexpected errors
        log_level = "ERROR"

    # Positional args, not an f-string: loguru str.format()s the message when kwargs
    # are present, so braces in str(e) (e.g. pydantic input dicts) raised KeyError here.
    include_traceback = not isinstance(e, (InputError, ConflictError, ValueError))
    logger.opt(exception=e if include_traceback else None).log(
        log_level, "Error for {}: {} - {}", entity_type, type(e).__name__, e
    )
    raise HTTPException(status_code=http_status_code, detail=detail_message)


_T = TypeVar("_T")


async def _run_db_call(func: Callable[..., _T], /, *args: Any, **kwargs: Any) -> _T:
    """Run synchronous Notes DB calls off the event loop thread."""
    return await asyncio.to_thread(func, *args, **kwargs)


async def _moodboard_payloads(db: CharactersRAGDB, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expose persisted rule references using the same local IDs accepted by create and update."""
    sync_ids = {
        sync_id for row in rows for sync_id in ((row.get("smart_rule") or {}).get("collection_sync_ids") or [])
    }
    local_ids = (
        await _run_db_call(db.moodboard_sync_store.moodboard_local_collection_ids, sync_ids) if sync_ids else {}
    )
    responses = []
    for row in rows:
        rule = row.get("smart_rule")
        if rule:
            collection_ids = [
                *(rule.get("notebook_collection_ids") or []),
                *(rule.get("collection_ids") or []),
                *(local_ids[key] for key in (rule.get("collection_sync_ids") or []) if key in local_ids),
            ]
            rule = {**rule, "notebook_collection_ids": collection_ids}
            if rule.get("updated_after") or rule.get("updated_before"):
                updated = rule.get("updated") or {}
                rule["updated"] = {key: updated.get(key) or rule.get(f"updated_{key}") for key in ("after", "before")}
        responses.append({**row, "smart_rule": rule})
    return responses


def _build_moodboard_update_data(moodboard_in: MoodboardUpdate) -> dict[str, Any]:
    """Serialize moodboard update inputs into DB-ready partial update fields."""
    data = moodboard_in.model_dump(exclude_unset=True, mode="json")
    if "smart_rule" in data and data["smart_rule"] is None:
        data["smart_rule"] = None
    return data


# --- Notes Endpoints ---

@router.get(
    "/health",
    summary="Notes service health",
    tags=["notes"],
    openapi_extra={"security": []},
)
async def notes_health() -> dict[str, Any]:
    """Unauthenticated health endpoint for Notes storage."""
    import os
    base_dir: Optional[Path] = None
    health = {
        "service": "notes",
        "status": "healthy",
        "timestamp": __import__("datetime").datetime.utcnow().isoformat(),
        "components": {}
    }
    storage_info: dict[str, Any] = {
        "base_dir": None,
        "db_path": None,
        "exists": False,
        "writable": False,
    }

    try:
        base_dir = _ChaCha_Notes_DB_Deps.resolve_chacha_user_base_dir()
        exists = base_dir.exists()
        writable = False
        if exists:
            try:
                test_path = base_dir / ".health_check"
                with open(test_path, "w") as f:
                    f.write("ok")
                os.remove(test_path)
                writable = True
            except _NOTES_NONCRITICAL_EXCEPTIONS:
                writable = False

        storage_info.update(
            {
                "base_dir": str(base_dir),
                "db_path": None,
                "exists": exists,
                "writable": writable,
            }
        )

        if not exists or not writable:
            health["status"] = "degraded"
    except _NOTES_NONCRITICAL_EXCEPTIONS:
        health["status"] = "unhealthy"
        health["error"] = "Notes health check failed"
        if base_dir:
            storage_info["base_dir"] = str(base_dir)

    health["components"]["storage"] = storage_info
    return health

# The public health endpoint above carries no owner content. Subsequent routes require owner admission.
router.dependencies.append(Depends(require_product_notes_admission))


@router.post(
    "/",
    response_model=NoteResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new note",
    dependencies=[Depends(require_expected_user)],
    tags=["notes"]
)
async def create_note(
        request: Request,
        note_in: NoteCreate,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),  # Use the user-specific DB instance
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        task_service: NotesTaskService = Depends(get_notes_task_service),
        _: None = Depends(rbac_rate_limit("notes.create")),
):
    try:
        # Centralized rate limit for notes.create
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.create")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for notes.create",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})

        # The user context (user_id) is implicitly handled by `get_chacha_db_for_user`
        # The `db` instance is already specific to the authenticated user.
        _require_quick_note_workspace(db, note_in.research_workspace_id, current_user)
        logger.info("notes_create_requested")
        sync_service = _active_notes_sync_service(current_user)
        idempotency_key = request.headers.get("Idempotency-Key")
        keywords_supplied = _field_supplied(note_in, "keywords")
        folders_supplied = _field_supplied(note_in, "folder_paths")
        kw_list = (note_in.normalized_keywords or []) if keywords_supplied else None
        folder_paths = (
            note_in.normalized_folder_paths if folders_supplied else None
        )
        provenance = note_in.knowledge_provenance
        provenance_version = note_in.expected_provenance_version
        organization_supplied = keywords_supplied or folders_supplied
        compound_supplied = organization_supplied or provenance is not None or note_in.research_workspace_id is not None
        request_key = _organization_request_key(idempotency_key)
        note_id = (
            note_in.id
            or (compound_note_id(request_key) if note_in.research_workspace_id and idempotency_key else None)
            or (
                compound_note_id(request_key)
                if sync_service is not None and compound_supplied
                else server_origin_object_id("notes.note", idempotency_key) if sync_service is not None else None
            )
            or str(uuid4())
        )
        product_guard = _quick_note_product_guard(db, note_in, note_id, idempotency_key)
        compound_note: dict[str, Any] | None = None
        compound_replayed = False
        receipt = (
            _SyncNoteCreate(
                coordinator=NotesOrganizationCoordinator(service=sync_service, note_db=db, user_id=str(current_user.id)),
                product_guard=product_guard,
                item=note_in, note_id=note_id, operation="note.create", key=idempotency_key, request_key=request_key,
            )
            if sync_service is not None else None
        )
        request_fingerprint: str | None = None
        if sync_service is None:
            request_fingerprint, compound_note = _replay_local_provenance(
                db,
                key=idempotency_key,
                operation="note.create",
                fields=note_in.model_dump(exclude_unset=True),
            )
            if compound_note is not None:
                note_id = compound_note["id"]
                compound_replayed = True
        if receipt is not None:
            compound_note = receipt.replay()
            compound_replayed = compound_note is not None

        # Nondeterministic title work follows durable raw-request manifest lookup.
        effective_title = (
            str(compound_note["title"])
            if compound_note is not None
            else (note_in.title or "").strip()
        )
        if not effective_title:
            if getattr(note_in, "auto_title", False):
                opts = _build_title_opts(note_in)
                service_prompt = await _resolve_note_title_service_prompt(
                    request,
                    current_user,
                    opts,
                )
                effective_title = await asyncio.to_thread(
                    _generate_note_title_with_service_prompt,
                    note_in.content,
                    options=opts,
                    service_prompt=service_prompt,
                )
            else:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Title is required unless auto_title=true",
                )

        if compound_note is None:
            conversation_id, message_id = _validate_note_links(
                db,
                note_in.conversation_id,
                note_in.message_id,
            )
        else:
            conversation_id = _normalize_optional_id(note_in.conversation_id)
            message_id = _normalize_optional_id(note_in.message_id)
        note_payload: dict[str, object] = {
            "title": effective_title,
            "content": note_in.content,
            "conversation_id": conversation_id,
            "message_id": message_id,
        }
        if receipt is not None and compound_note is None:
            compound_note = receipt.capture(note_payload)
        elif (
            sync_service is None
            and compound_note is None
            and (provenance is not None or request_fingerprint is not None)
        ):
            compound_note = _save_local_provenance_note(
                db,
                note_id=note_id,
                fields=note_payload,
                provenance=provenance,
                provenance_version=provenance_version,
                keywords=kw_list,
                folder_paths=folder_paths,
                receipt_key=idempotency_key,
                product_guard=product_guard,
                request_fingerprint=request_fingerprint,
            )
            note_id = compound_note["id"]
        elif sync_service is None and compound_note is None:
            note_id = save_local_note(
                db,
                note_id=note_id,
                fields=note_payload,
                provenance=provenance,
                expected_provenance_version=provenance_version,
            )
            if note_id is None:  # Should be caught by exceptions
                raise CharactersRAGDBError("Note creation failed to return an ID.")

        # Topic monitoring (non-blocking) for title and content
        try:
            mon = get_topic_monitoring_service()
            uid = getattr(db, 'client_id', None)
            src_id = str(note_id)
            if effective_title:
                mon.schedule_evaluate_and_alert(
                    user_id=str(uid) if uid else None,
                    text=effective_title,
                    source="notes.create",
                    scope_type="user",
                    scope_id=str(uid) if uid else None,
                    source_id=src_id,
                )
            if note_in.content:
                mon.schedule_evaluate_and_alert(
                    user_id=str(uid) if uid else None,
                    text=note_in.content,
                    source="notes.create",
                    scope_type="user",
                    scope_id=str(uid) if uid else None,
                    source_id=src_id,
                )
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            pass

        keyword_sync_summary: dict[str, Any] | None = None
        # Handle optional keywords without failing note creation on partial errors.
        try:
            if sync_service is None and compound_note is None and kw_list:
                keyword_sync_summary = _sync_note_keywords(db, note_id=note_id, keywords=kw_list)
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            logger.warning("notes_create_keywords_unavailable")

        if sync_service is None and compound_note is None and folders_supplied:
            db.sync_note_folders(note_id, folder_paths or [])

        created_note_data = compound_note or db.get_note_by_id(note_id=note_id)
        if not created_note_data:
            logger.error("notes_create_readback_failed")
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                                detail="Note created but could not be retrieved.")
        if not compound_replayed:
            _reconcile_note_tasks_after_save(
                db=db,
                note_data=created_note_data,
                current_user=current_user,
                task_service=task_service,
            )
        if compound_note is None:
            created_note_data = _attach_keywords_inline(db, created_note_data)
            created_note_data = _attach_folders_inline(db, created_note_data)
        if keyword_sync_summary and keyword_sync_summary.get("failed_count", 0) > 0:
            created_note_data["keyword_sync"] = {
                "failed_count": int(keyword_sync_summary.get("failed_count", 0)),
                "failed_keywords": list(keyword_sync_summary.get("failed_keywords", [])),
            }

        if note_in.research_workspace_id:
            created_note_data["research_workspace_link"] = _apply_quick_note_attachment(db, note_in, note_id, idempotency_key, receipt_only=True)
        record_note_created(user_id=current_user.id, note=created_note_data)
        logger.info("notes_create_completed")
        return _attach_note_provenance(
            db, created_note_data
        )  # Pydantic will convert dict to NoteResponse (including keywords)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note")


_LEGACY_ALIASES_DESCRIPTION = (
    "If true (the default), also return the page in the deprecated `notes` and `results` arrays, "
    "which repeat `items`. Pass false to leave them out and cut the response to about a third."
)


_NOTES_CONTENT_PREVIEW_MAX_CHARS = 10_000
_CONTENT_PREVIEW_DESCRIPTION = (
    "If set, each note's `content` holds at most this many characters of its body (0: an empty "
    "string), for lists and pickers that don't need whole bodies. The body is cut, not summarized, "
    "and each item's `content_truncated` says whether it was: fetch the note to read, edit or save "
    "all of it, never save a cut body back. Omitted: whole bodies, and `content_truncated` is false."
)


def _cut_note_bodies(notes_data: list[dict[str, Any]], max_chars: int | None) -> None:
    """Cut each note's ``content`` to ``max_chars`` characters and flag the cut ones (W7-9c).

    ``None`` keeps bodies whole; ``_notes_list_payload`` then marks them not cut.
    """
    if max_chars is None:
        return
    for note in notes_data:
        body = str(note.get("content") or "")
        note["content"] = body[:max_chars]
        note["content_truncated"] = len(body) > max_chars


def _attach_search_snippets(db: CharactersRAGDB, query_term: str, notes_data: list[dict[str, Any]]) -> None:
    """Attach each note's highlighted body excerpt for the query (NL-07); best effort."""
    if not notes_data:
        return
    try:
        snippets = db.note_store.note_search_snippets(query_term, [str(note.get("id")) for note in notes_data])
    except _NOTES_NONCRITICAL_EXCEPTIONS as err:
        logger.warning(f"Building notes search snippets failed: {err}")
        return
    for note in notes_data:
        note["snippet"] = snippets.get(str(note.get("id")))


def _notes_list_payload(
    notes_data: list[dict[str, Any]],
    *,
    limit: int,
    offset: int,
    total: int | None,
    legacy_aliases: bool,
) -> dict[str, Any]:
    """Build a notes list response (NS-04).

    ``items`` always carries the page. ``notes`` and ``results`` repeat it for
    older clients and are ``null`` when ``legacy_aliases`` is false. Each note
    says whether its body was cut; one ``_cut_note_bodies`` left alone is whole.
    """
    for note in notes_data:
        note.setdefault("content_truncated", False)
    alias_rows = notes_data if legacy_aliases else None
    return {
        "notes": alias_rows,
        "items": notes_data,
        "results": alias_rows,
        "count": len(notes_data),
        "limit": limit,
        "offset": offset,
        "total": total,
        "pagination": build_offset_pagination_meta(
            limit=limit,
            offset=offset,
            total=total,
            count=len(notes_data),
        ),
    }


@router.get(
    "/",
    response_model=NotesListResponse,
    summary="List all notes for the current user",
    tags=["notes"],
    dependencies=[Depends(require_expected_user)],
)
async def list_notes(
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        limit: int = Query(100, ge=1, le=1000, description="Number of notes to return"),
        offset: int = Query(0, ge=0, description="Offset for pagination"),
        include_keywords: bool = Query(False, description="If true, include linked keywords inline per note"),
        legacy_aliases: Annotated[
            bool, Query(description=_LEGACY_ALIASES_DESCRIPTION)
        ] = True,
        # Annotated keeps real Python defaults, so direct calls (tests, internal
        # callers) that omit the sort get "last_modified"/"desc", not a Query object.
        sort_by: Annotated[
            NoteListSortBy,
            Query(description="Order the whole list by this field before paging (title is case-insensitive)"),
        ] = "last_modified",
        sort_order: Annotated[NoteListSortOrder, Query(description="Sort direction")] = "desc",
        pinned_first: Annotated[
            bool,
            Query(
                description=(
                    "If true, pinned notes come first, then the rest, each in the requested order. "
                    "The whole list is ordered before paging."
                )
            ),
        ] = False,
        content_preview_chars: Annotated[
            int | None,
            Query(ge=0, le=_NOTES_CONTENT_PREVIEW_MAX_CHARS, description=_CONTENT_PREVIEW_DESCRIPTION),
        ] = None,
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.list")),
):
    """Always returns a consistent object with a `notes` array and pagination fields."""
    try:
        # Rate limit: notes.list
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.list")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for notes.list",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        logger.debug(
            f"User (DB client_id: {db.client_id}) listing notes: limit={limit}, offset={offset}, "
            f"sort_by={sort_by}, sort_order={sort_order}, pinned_first={pinned_first}")
        notes_data = db.list_notes(
            limit=limit, offset=offset, sort_by=sort_by, sort_order=sort_order, pinned_first=pinned_first
        )
        _attach_folders_bulk(db, notes_data)
        # Attach keywords inline for each note (optional for performance)
        if include_keywords:
            try:
                _attach_keywords_bulk(db, notes_data)
            except _NOTES_NONCRITICAL_EXCEPTIONS as outer_err:
                logger.warning(f"Attaching keywords for notes list failed: {outer_err}")
        # Lightweight total count
        total = None
        try:
            total = db.count_notes()
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            total = None
        _cut_note_bodies(notes_data, content_preview_chars)
        return _notes_list_payload(
            notes_data, limit=limit, offset=offset, total=total, legacy_aliases=legacy_aliases
        )
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "notes list")


@router.get(
    "/trash",
    response_model=NotesTrashListResponse,
    summary="List soft-deleted notes for the current user",
    tags=["notes"]
)
async def list_deleted_notes(
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        limit: int = Query(100, ge=1, le=1000, description="Number of trashed notes to return"),
        offset: int = Query(0, ge=0, description="Offset for pagination"),
        query: Optional[str] = Query(
            None,
            max_length=200,
            description=(
                "Only trashed notes whose title or content contains this text, ignoring case. "
                "The total counts only matching notes."
            ),
        ),
        include_keywords: bool = Query(False, description="If true, include linked keywords inline per note"),
        legacy_aliases: Annotated[
            bool, Query(description=_LEGACY_ALIASES_DESCRIPTION)
        ] = True,
        # Annotated keeps real Python defaults, so direct calls (tests, internal
        # callers) that omit the sort get "last_modified"/"desc", not a Query object.
        sort_by: Annotated[
            NoteListSortBy,
            Query(description="Order the whole trash by this field before paging (title is case-insensitive)"),
        ] = "last_modified",
        sort_order: Annotated[NoteListSortOrder, Query(description="Sort direction")] = "desc",
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.list")),
):
    """Returns only soft-deleted notes with the same list payload shape as `/notes/`.

    With ``query``, only trashed notes whose title or content contains that text
    (case-insensitive; ``%`` and ``_`` match literally) are listed and counted.
    """
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.list")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for notes.list",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})

        text_query = (query or "").strip() or None
        logger.debug(
            f"User (DB client_id: {db.client_id}) listing deleted notes: limit={limit}, offset={offset}, "
            f"sort_by={sort_by}, sort_order={sort_order}, filtered={text_query is not None}")
        notes_data = db.note_store.list_deleted_notes(
            limit=limit, offset=offset, sort_by=sort_by, sort_order=sort_order, text_query=text_query
        )
        _attach_folders_bulk(db, notes_data)
        if include_keywords:
            try:
                _attach_keywords_bulk(db, notes_data)
            except _NOTES_NONCRITICAL_EXCEPTIONS as outer_err:
                logger.warning(f"Attaching keywords for deleted notes list failed: {outer_err}")

        total = None
        try:
            total = db.note_store.count_deleted_notes(text_query=text_query)
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            total = None

        payload = _notes_list_payload(
            notes_data, limit=limit, offset=offset, total=total, legacy_aliases=legacy_aliases
        )
        payload["trash_retention_days"] = notes_trash_retention_days()
        return payload
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "deleted notes list")


_SYNC_RETENTION_ACTIVE_DESCRIPTION = (
    "Deprecated: whether Sync v2 is active for the owner. A purge no longer keeps anything "
    "beyond the Sync log's earlier revisions; read sync_tombstone_published instead."
)


class NotePurgeResponse(BaseModel):
    purged: bool
    note_id: str
    sync_retention_active: bool = Field(
        False,
        description=_SYNC_RETENTION_ACTIVE_DESCRIPTION,
        json_schema_extra={"deprecated": True},
    )
    sync_tombstone_published: bool = Field(
        False,
        description=(
            "True when the purge published a Sync v2 tombstone, so synced devices delete their copies. "
            "False without Sync, when the note was already tombstoned when it went to Trash, for a note "
            "another dataset holds, and when Sync could not take the tombstone now (a blocked dataset or "
            "a Sync failure). In that last case the tombstone is queued with the purge and published "
            "later, once Sync can take it; message says so."
        ),
    )
    message: str


class NotesTrashEmptyResponse(BaseModel):
    purged_count: int
    skipped_count: int = Field(
        0,
        description=(
            "Notes left in Trash because they changed while Trash was being emptied "
            "(restored, edited on a synced device, or already deleted)."
        ),
    )
    failed_count: int = Field(
        0,
        description="Notes left in Trash because their permanent delete failed; emptying Trash again retries them.",
    )
    sync_retention_active: bool = Field(
        False,
        description=_SYNC_RETENTION_ACTIVE_DESCRIPTION,
        json_schema_extra={"deprecated": True},
    )
    sync_tombstone_published: bool = Field(
        False,
        description=(
            "True when the purge published a Sync v2 tombstone for at least one note. A tombstone Sync "
            "could not take now is queued with its purge and published later; message counts them."
        ),
    )
    message: str


def _purge_sync_service(current_user: User) -> SyncV2Service | None:
    """Return the owner's active Sync service for a purge; a lookup failure purges without Sync."""
    return _purge_sync_service_for_user(current_user.id)


def _empty_trash_message(
    purged_count: int, *, published: bool, skipped_count: int, failed_count: int, queued_count: int = 0
) -> str:
    """Say what Empty Trash did, including the notes it left in Trash and the deletions Sync will publish later."""
    if purged_count == 0 and skipped_count == 0 and failed_count == 0:
        return "Trash is already empty."
    parts = [f"Permanently deleted {purged_count} note(s) from Trash." if purged_count else "No notes were deleted."]
    if published:
        parts.append("Synced devices will delete their copies.")
    if queued_count:
        parts.append(
            f"The deletion of {queued_count} note(s) is queued for Sync: synced devices will delete their "
            "copies once Sync can publish it."
        )
    if skipped_count:
        parts.append(f"{skipped_count} note(s) changed while Trash was being emptied and were left in Trash.")
    if failed_count:
        parts.append(f"{failed_count} note(s) could not be deleted; try again.")
    return " ".join(parts)


@router.post(
    "/trash/empty",
    dependencies=[Depends(require_expected_user_if_present)],
    response_model=NotesTrashEmptyResponse,
    summary="Permanently delete all soft-deleted notes in Trash",
    tags=["notes"],
)
async def empty_notes_trash(
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
    current_user: User = Depends(get_request_user),
    _: None = Depends(rbac_rate_limit("notes.delete")),
) -> NotesTrashEmptyResponse:
    """Permanently remove all soft-deleted notes in the owner's Trash.

    With Sync v2 active, each note is purged under decision 28 of #3101: a note
    Sync never saw is published as an id-only tombstone, a note the log already
    tombstoned publishes nothing, and Sync never makes the purge fail; a
    tombstone Sync cannot take now is queued with its purge and published later
    (decision 35). Earlier revisions stay in the Sync log (ADR-142 §5). A note that changed meanwhile
    is left in Trash (`skipped_count`), and so is one whose delete failed
    (`failed_count`); the others are still deleted.
    """
    try:
        allowed, meta = await _check_note_rate_limit(rate_limiter, current_user, "notes.delete")
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.delete",
                headers={"Retry-After": str(meta.get("retry_after", 60))},
            )
        sync_service = await _run_db_call(_purge_sync_service, current_user)
        result = await _run_db_call(_empty_notes_trash, db, user_id=str(current_user.id), sync_service=sync_service)
        published = bool(result.published_ids)
        return NotesTrashEmptyResponse(
            purged_count=len(result.purged_ids),
            skipped_count=len(result.skipped_ids),
            failed_count=len(result.failed_ids),
            sync_retention_active=sync_service is not None,
            sync_tombstone_published=published,
            message=_empty_trash_message(
                len(result.purged_ids),
                published=published,
                skipped_count=len(result.skipped_ids),
                failed_count=len(result.failed_ids),
                queued_count=len(result.queued_ids),
            ),
        )
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "notes trash")


async def _check_note_rate_limit(
        rate_limiter: RateLimiter,
        current_user: User,
        action: str,
) -> tuple[bool, dict[str, Any]]:
    """Check a notes rate limit and log fail-open limiter outages."""
    try:
        return await rate_limiter.check_user_rate_limit(int(current_user.id), action)
    except _NOTES_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(
            "Rate limiter check failed for notes action '{}' and user '{}': {}",
            action,
            current_user.id,
            exc,
        )
        return True, {}


@router.get(
    "/folders",
    response_model=NoteFoldersListResponse,
    summary="List note folders for the current user",
    tags=["notes"],
)
@router.get(
    "/folders/",
    response_model=NoteFoldersListResponse,
    summary="List note folders for the current user",
    tags=["notes"],
)
async def list_note_folders(
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        limit: int = Query(1000, ge=1, le=1000, description="Number of folders to return"),
        offset: int = Query(0, ge=0, description="Offset for pagination"),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.list")),
) -> NoteFoldersListResponse:
    """List active note folders for the authenticated user's notes UI."""
    try:
        allowed, meta = await _check_note_rate_limit(rate_limiter, current_user, "notes.list")
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.list",
                headers={"Retry-After": str(meta.get("retry_after", 60))},
            )

        folders = await _run_db_call(db.list_note_folders, limit=limit, offset=offset)
        folder_items = [NoteFolderResponse.model_validate(folder) for folder in folders]
        return NoteFoldersListResponse(
            items=folder_items,
            folders=folder_items,
            count=len(folder_items),
        )
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note folders list")


@router.post(
    "/folders",
    response_model=NoteFolderResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create or reuse a note folder path",
    tags=["notes"],
)
@router.post(
    "/folders/",
    response_model=NoteFolderResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create or reuse a note folder path",
    tags=["notes"],
)
async def create_note_folder(
        folder_in: NoteFolderCreate,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.create")),
) -> NoteFolderResponse | JSONResponse:
    """Create a note folder path or return the existing matching folder."""
    try:
        allowed, meta = await _check_note_rate_limit(rate_limiter, current_user, "notes.create")
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.create",
                headers={"Retry-After": str(meta.get("retry_after", 60))},
            )

        coordinator = _active_notes_organization_coordinator(db, current_user)
        if coordinator is not None:
            _require_notes_organization_ready(coordinator)
        existing = await _run_db_call(db.get_note_folder_by_path, folder_in.path)
        if coordinator is None and existing is not None:
            existing_response = NoteFolderResponse.model_validate(existing)
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content=jsonable_encoder(existing_response),
            )
        if coordinator is not None:
            request_key = _organization_request_key(idempotency_key)
            normalized_path = coordinator.normalize_folder_path(folder_in.path)
            request_fingerprint = coordinator.request_fingerprint(
                "folder.create",
                {"path": normalized_path},
            )
            plan = _replay_notes_organization_plan(
                coordinator,
                idempotency_key=idempotency_key,
                request_fingerprint=request_fingerprint,
                result_domain="notes.folder",
            )
            if plan is None:
                plan = coordinator.bind_response_status(
                    coordinator.bind_request(
                        coordinator.plan_folder_path(
                            normalized_path,
                            idempotency_key=request_key,
                        ),
                        request_fingerprint,
                    ),
                    status.HTTP_200_OK
                    if existing is not None
                    else status.HTTP_201_CREATED,
                )
            folder = _capture_notes_organization_plan(
                coordinator,
                plan,
                idempotency_key=request_key,
                source="notes-api",
            )
            folder_response = NoteFolderResponse.model_validate(folder)
            if plan.response_status == status.HTTP_200_OK:
                return JSONResponse(
                    status_code=status.HTTP_200_OK,
                    content=jsonable_encoder(folder_response),
                )
            return folder_response
        try:
            folder = await _run_db_call(db.create_note_folder_path, folder_in.path)
        except ConflictError:
            existing_after_conflict = await _run_db_call(db.get_note_folder_by_path, folder_in.path)
            if existing_after_conflict is not None:
                existing_response = NoteFolderResponse.model_validate(existing_after_conflict)
                return JSONResponse(
                    status_code=status.HTTP_200_OK,
                    content=jsonable_encoder(existing_response),
                )
            raise
        return NoteFolderResponse.model_validate(folder)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note folder")


# Search sorts (NL-07). Other values fall back to relevance and desc instead of
# a 422: the endpoint once accepted and ignored any sort, and older clients
# still send their own values.
_NOTE_SEARCH_SORTS: frozenset[str] = frozenset(get_args(NoteSearchSortBy))
_NOTE_SEARCH_SORT_ORDERS: frozenset[str] = frozenset(get_args(NoteListSortOrder))
_NOTE_SEARCH_DEFAULT_SORT_ORDER: NoteListSortOrder = "desc"


def _normalize_note_search_sort(
    sort_by: Optional[str], sort_order: Optional[str]
) -> tuple[Optional[NoteListSortBy], NoteListSortOrder]:
    """Return the ``(sort_by, sort_order)`` a note search applies.

    Known values match ignoring case. ``None`` for ``sort_by`` means relevance:
    omitted, ``relevance`` or an unknown value. An unknown ``sort_order`` uses
    desc. Unknown values are logged at debug level only, since a client that
    sends one sends it on every request.
    """
    column = (sort_by or "").strip().lower()
    direction = (sort_order or "").strip().lower()
    if column and column not in _NOTE_SEARCH_SORTS:
        logger.debug("Notes search: unknown sort_by {!r}, ordering by relevance", str(sort_by)[:64])
    if direction and direction not in _NOTE_SEARCH_SORT_ORDERS:
        logger.debug("Notes search: unknown sort_order {!r}, using desc", str(sort_order)[:64])
    applied_sort_by = (
        cast(NoteListSortBy, column) if column in _NOTE_SEARCH_SORTS and column != "relevance" else None
    )
    applied_sort_order = (
        cast(NoteListSortOrder, direction)
        if direction in _NOTE_SEARCH_SORT_ORDERS
        else _NOTE_SEARCH_DEFAULT_SORT_ORDER
    )
    return applied_sort_by, applied_sort_order


@router.get(
    "/research-workspace/{workspace_id}", response_model=list[ResearchQuickNoteResult],
    dependencies=[Depends(require_expected_user)], summary="Find canonical Quick Notes for a Research workspace",
)
async def research_quick_notes(
    workspace_id: str, tag: str = Query("", max_length=255), query: str = Query("", max_length=4096),
    limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user), current_user: User = Depends(get_request_user),
    rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
):
    _require_quick_note_workspace(db, workspace_id, current_user)
    await _require_note_rate_limit(rate_limiter, current_user, "notes.search")
    rows = db.workspace_store.search_research_quick_notes(workspace_id, tag, query, limit, offset)
    _attach_keywords_bulk(db, rows)
    _attach_provenance_bulk(db, rows)
    return rows


@router.get(
    "/search",
    response_model=NotesSearchResponse,
    dependencies=[Depends(require_expected_user)],
    summary="Search notes for the current user",
    tags=["notes"],
)
@router.get(
    "/search/",
    response_model=NotesSearchResponse,
    dependencies=[Depends(require_expected_user)],
    summary="Search notes for the current user",
    tags=["notes"],
)
async def search_notes_endpoint(  # Renamed to avoid conflict with imported search_notes
        query: Optional[str] = Query(
            None,
            min_length=1,
            description=(
                "Search text for notes. A note matches when it holds every word, in any order and any word form "
                "(design, designs); \"quoted words\" must appear together. The last word also matches as the "
                "start of a word, so 'videogame n' finds 'videogame notes' while it is being typed. When no note "
                "matches that way, every word matches as any part of the title or body."
            ),
        ),
        tokens: Optional[list[str]] = Query(
            None,
            description="Keyword tokens to filter notes. Each token matches a keyword exactly, ignoring case.",
        ),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        limit: int = Query(10, ge=1, le=100, description="Number of results to return"),
        offset: int = Query(0, ge=0, description="Result offset for pagination"),
        include_keywords: bool = Query(False, description="If true, include linked keywords inline per note"),
        include_snippets: Annotated[
            bool,
            Query(
                description=(
                    "If false, skip the match excerpts (`snippet` is null): for callers that need only ids "
                    "and titles, such as selecting or exporting every match."
                )
            ),
        ] = True,
        legacy_aliases: Annotated[
            bool, Query(description=_LEGACY_ALIASES_DESCRIPTION)
        ] = True,
        tokens_match: Annotated[
            Literal["all", "any"],
            Query(
                description=(
                    "With several tokens: 'all' (default) keeps notes that have every token, "
                    "'any' keeps notes that have at least one."
                )
            ),
        ] = "all",
        required_tokens: Annotated[
            Optional[list[str]],
            Query(
                description=(
                    "Keyword tokens a note must have, every one of them, whatever tokens_match says: the tags "
                    "a view implies, such as the Inbox's 'captured'. Matched like tokens."
                )
            ),
        ] = None,
        title_only: bool = Query(
            False,
            description=(
                "If true, match the query against note titles only: a case-insensitive substring match with "
                "titles that start with the query first, then the most recently modified. Used for [[wikilink]] "
                "autocomplete across the whole library. Ignored when tokens or required_tokens are given."
            ),
        ),
        sort_by: Annotated[
            Optional[str],
            Query(
                description=(
                    "Order of the whole result before paging: 'relevance', 'last_modified', 'created_at' or "
                    "'title', ignoring case. Omitted, 'relevance' or any other value: best match first for a "
                    "query (most recently modified for tags alone). Title sorts ignore case. Ignored by "
                    "title_only searches."
                ),
            ),
        ] = None,
        sort_order: Annotated[
            Optional[str],
            Query(
                description=(
                    "Sort direction for a sort_by other than relevance: 'asc' or 'desc', ignoring case. "
                    "Omitted or any other value: 'desc'."
                ),
            ),
        ] = None,
        pinned_first: Annotated[
            bool,
            Query(
                description=(
                    "Pinned notes first, then the rest, each in the result's order, across pages. Applies to "
                    "a sort_by other than relevance and to tags alone (newest-modified first). Ignored by "
                    "best-match order (a query without sort_by) and by title_only searches."
                ),
            ),
        ] = False,
        content_preview_chars: Annotated[
            int | None,
            Query(ge=0, le=_NOTES_CONTENT_PREVIEW_MAX_CHARS, description=_CONTENT_PREVIEW_DESCRIPTION),
        ] = None,
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.search")),
):
    """Search the current user's notes by text, keyword tokens, or both.

    Each item carries ``snippet``: a short excerpt of the body around the text
    match, as runs of plain text with ``match`` marking the matched terms.
    """
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.search")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for notes.search",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        token_list = _normalize_keyword_tokens(tokens)
        required_list = _normalize_keyword_tokens(required_tokens, "required_tokens")
        query_term = query.strip() if query else ""
        if not query_term and not token_list and not required_list:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                                detail="query or tokens is required")
        search_sort_by, search_sort_order = _normalize_note_search_sort(sort_by, sort_order)
        logger.debug(
            f"User (DB client_id: {db.client_id}) searching notes: query='{query_term}', limit={limit}, offset={offset}, "
            f"tokens={token_list}, required_tokens={required_list}")
        total = None
        if token_list or required_list:
            notes_data = db.search_notes_with_keywords(
                search_term=query_term or None,
                keyword_tokens=token_list,
                limit=limit,
                offset=offset,
                match=tokens_match,
                sort_by=search_sort_by,
                sort_order=search_sort_order,
                required_tokens=required_list,
                pinned_first=pinned_first,
            )
            try:
                total = db.count_notes_matching_keywords(
                    search_term=query_term or None,
                    keyword_tokens=token_list,
                    match=tokens_match,
                    required_tokens=required_list,
                )
            except _NOTES_NONCRITICAL_EXCEPTIONS:
                total = offset + len(notes_data)
        elif title_only:
            notes_data = db.search_note_titles(search_term=query_term, limit=limit, offset=offset)
            try:
                total = db.count_note_titles_matching(query_term)
            except _NOTES_NONCRITICAL_EXCEPTIONS:
                total = offset + len(notes_data)
        else:
            notes_data = db.search_notes(
                search_term=query_term,
                limit=limit,
                offset=offset,
                sort_by=search_sort_by,
                sort_order=search_sort_order,
                pinned_first=pinned_first,
            )
            try:
                total = db.count_notes_matching(query_term)
            except _NOTES_NONCRITICAL_EXCEPTIONS:
                total = offset + len(notes_data)
        if include_snippets and query_term and (token_list or required_list or not title_only):  # title_only matches titles alone
            _attach_search_snippets(db, query_term, notes_data)
        _attach_folders_bulk(db, notes_data)
        # Attach keywords inline (optional)
        if include_keywords:
            try:
                _attach_keywords_bulk(db, notes_data)
            except _NOTES_NONCRITICAL_EXCEPTIONS as outer_err:
                logger.warning(f"Attaching keywords for notes search failed: {outer_err}")
        # Snippets above came from whole bodies; only the returned body is cut.
        _cut_note_bodies(notes_data, content_preview_chars)
        return _notes_list_payload(
            notes_data, limit=limit, offset=offset, total=total, legacy_aliases=legacy_aliases
        )
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "notes search")


@router.post(
    "/wikilinks/resolve",
    response_model=WikilinkResolveResponse,
    dependencies=[Depends(require_expected_user)],
    summary="Resolve [[Title]] and [[id:UUID]] wikilinks for the current user",
    tags=["notes"],
)
async def resolve_note_wikilinks(
        payload: WikilinkResolveRequest,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.search")),
) -> WikilinkResolveResponse:
    """Resolve wikilink texts the same way the Notes graph projects them.

    ``[[Title]]`` links match the current user's live notes, ignoring case and
    extra whitespace. The linking note (``source_note_id``) never matches its
    own title. When several notes share a title, an exact title match wins,
    then the oldest note, then the lowest id. ``[[id:UUID]]`` links resolve
    only to a live note with that id. Unresolved links return a null
    ``note_id``; the WebUI offers to create the note.
    """
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.search")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for notes.search",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        store = db.note_graph_projection_store
        title_matches = store.resolve_wikilink_titles(
            payload.titles,
            exclude_note_id=(payload.source_note_id or "").strip() or None,
        )
        titles = [
            WikilinkTitleResolution(
                title=title,
                note_id=title_matches[title].note_id if title in title_matches else None,
                note_title=title_matches[title].note_title if title in title_matches else None,
                candidate_count=title_matches[title].candidate_count if title in title_matches else 0,
            )
            for title in dict.fromkeys(payload.titles)
        ]
        canonical_ids = {raw_id: canonical_wikilink_note_id(raw_id) for raw_id in dict.fromkeys(payload.ids)}
        live_titles = store.get_live_note_titles(
            [note_id for note_id in canonical_ids.values() if note_id is not None]
        )
        ids = [
            WikilinkIdResolution(
                id=raw_id,
                note_id=note_id if note_id in live_titles else None,
                note_title=live_titles.get(note_id) if note_id is not None else None,
            )
            for raw_id, note_id in canonical_ids.items()
        ]
        return WikilinkResolveResponse(titles=titles, ids=ids)
    except HTTPException:
        raise
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "wikilink resolution")


async def _require_note_rate_limit(rate_limiter: RateLimiter, current_user: User, action: str) -> None:
    allowed, meta = await _check_note_rate_limit(rate_limiter, current_user, action)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded for {action}",
            headers={"Retry-After": str(meta.get("retry_after", 60))},
        )


def _wikilink_rename_saver(db: CharactersRAGDB, current_user: User) -> SaveNoteContent:
    """Write one rewritten note the way ``PUT /notes/{id}`` writes a content edit.

    Without Sync the write is one version-checked transaction. With Sync v2
    active the owner-bound product-version guard survives capture and replay.
    A capture that fails after acceptance remains a recorded Sync mutation;
    it is not reported as a pre-accept version skip.
    """

    sync_service = _active_notes_sync_service(current_user)

    def save(note: dict[str, Any], content: str) -> None:
        note_id = str(note["id"])
        if sync_service is not None:
            payload = _note_payload_from_row(note)
            payload["content"] = content
            _server_origin.capture_server_origin_mutation(
                sync_service,
                user_id=str(current_user.id),
                domain="notes.note",
                operation="upsert",
                object_id=note_id,
                payload=payload,
                source=NOTES_WIKILINK_REWRITE_SOURCE,
                expected_product_version=int(note["version"]),
            )
            return
        db.update_note(
            note_id=note_id,
            update_data={"content": content},
            expected_version=int(note["version"]),
        )

    return save


def _reconcile_tasks_for_rewritten_notes(
    *,
    db: CharactersRAGDB,
    note_ids: list[str],
    current_user: User,
    task_service: NotesTaskService,
) -> None:
    """Reconcile checklist tasks for notes a wikilink rewrite or undo just saved."""

    for note_id in note_ids:
        try:
            saved = db.get_note_by_id(note_id=note_id)
        except _NOTES_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning("Could not re-read note {} for task reconciliation: {}", note_id, exc)
            continue
        if saved:
            _reconcile_note_tasks_after_save(
                db=db,
                note_data=saved,
                current_user=current_user,
                task_service=task_service,
            )


@router.post(
    "/wikilinks/referrers",
    response_model=WikilinkReferrersResponse,
    summary="Count the notes that link to a title with [[Title]]",
    dependencies=[Depends(require_expected_user)],
    tags=["notes"],
)
async def list_note_wikilink_referrers(
        payload: WikilinkReferrersRequest,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.search")),
) -> WikilinkReferrersResponse:
    """List the current user's live notes whose text holds a ``[[Title]]`` link to ``title``.

    The WebUI calls this after a rename, with the old title and
    ``unresolved_only``, to offer "Update links": links follow titles, so a
    rename leaves them unresolved. Notes in the trash are never listed. Pass
    each note's ``version`` to ``POST /notes/wikilinks/rewrite``.
    """
    try:
        await _require_note_rate_limit(rate_limiter, current_user, "notes.search")
        page = db.note_graph_projection_store.list_title_referrers(
            payload.title,
            exclude_note_id=(payload.exclude_note_id or "").strip() or None,
            unresolved_only=payload.unresolved_only,
            after_note_id=(payload.after_note_id or "").strip() or None,
            limit=payload.limit,
        )
        return WikilinkReferrersResponse(
            title=payload.title,
            count=page.total,
            notes=[
                WikilinkReferrerNote(id=note.note_id, title=note.title, version=note.version)
                for note in page.notes
            ],
            next_after_note_id=page.notes[-1].note_id if page.has_more and page.notes else None,
        )
    except HTTPException:
        raise
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "wikilink referrers")


@router.post(
    "/wikilinks/rewrite",
    response_model=WikilinkRewriteResponse,
    summary="Rewrite [[Old title]] links to a renamed note",
    dependencies=[Depends(require_expected_user)],
    tags=["notes"],
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": DetailResponse},
        status.HTTP_404_NOT_FOUND: {"model": DetailResponse},
    },
)
async def rewrite_note_wikilinks(
        payload: WikilinkRewriteRequest,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        task_service: NotesTaskService = Depends(get_notes_task_service),
        _: None = Depends(rbac_rate_limit("notes.update")),
) -> WikilinkRewriteResponse:
    """Rewrite ``[[old_title]]`` links in the named notes to point at the renamed note.

    Nothing is rewritten unless this is called. Only whole links to the old
    title change, matched like the graph matches them (ignoring case and
    extra whitespace); ``[[id:UUID]]`` links and all other text are untouched.
    Each note is saved on its own under optimistic locking, so a note edited
    since ``expected_version`` is skipped and reported, never overwritten.

    The new link is ``[[New title]]``. If another live note shares the new
    title, that link could resolve to the other note, so the links are written
    as ``[[id:<UUID>]]`` instead (``link_form`` is ``id``). A link that would
    open another note is never written: the request is refused with 400 when
    no link form can name the renamed note. Each updated note returns
    ``replacements``: send them to ``/wikilinks/rewrite/undo`` to restore the
    previous text.
    """
    try:
        await _require_note_rate_limit(rate_limiter, current_user, "notes.update")
        plan = plan_renamed_note_link(db, payload.note_id.strip())
        if plan is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found")
        if normalize_wikilink_title(payload.old_title) == normalize_wikilink_title(plan.new_title):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The note still has this title, so links to it already resolve.",
            )
        if plan.replacement is None or plan.link_form is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "Another note has the same title, so a link to this title would open that note."
                    if plan.new_title_shared
                    else "The note's title cannot be written as a wikilink."
                ),
            )
        results = rewrite_title_links(
            db,
            old_title=payload.old_title,
            replacement=plan.replacement,
            targets=[WikilinkRewriteTarget(note.id.strip(), note.expected_version) for note in payload.notes],
            save=_wikilink_rename_saver(db, current_user),
        )
        _reconcile_tasks_for_rewritten_notes(
            db=db,
            note_ids=[result.note_id for result in results if result.status == "updated"],
            current_user=current_user,
            task_service=task_service,
        )
        updated_count = sum(1 for result in results if result.status == "updated")
        logger.info(
            "User (DB client_id: {}) rewrote wikilinks to note {} in {} of {} notes.",
            db.client_id,
            plan.note_id,
            updated_count,
            len(results),
        )
        return WikilinkRewriteResponse(
            old_title=payload.old_title,
            new_title=plan.new_title,
            link_form=plan.link_form,
            replacement=plan.replacement,
            new_title_shared=plan.new_title_shared,
            updated_count=updated_count,
            skipped_count=len(results) - updated_count,
            results=[
                WikilinkRewriteNoteResult(
                    id=result.note_id,
                    title=result.title,
                    status=result.status,
                    version=result.version,
                    replaced_count=len(result.replacements),
                    replacements=[
                        WikilinkTokenReplacementSchema(token_index=item.token_index, original=item.original)
                        for item in result.replacements
                    ],
                )
                for result in results
            ],
        )
    except HTTPException:
        raise
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "wikilink rewrite")


@router.post(
    "/wikilinks/rewrite/undo",
    response_model=WikilinkRewriteUndoResponse,
    summary="Undo a wikilink rewrite",
    dependencies=[Depends(require_expected_user)],
    tags=["notes"],
)
async def undo_note_wikilink_rewrite(
        payload: WikilinkRewriteUndoRequest,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        task_service: NotesTaskService = Depends(get_notes_task_service),
        _: None = Depends(rbac_rate_limit("notes.update")),
) -> WikilinkRewriteUndoResponse:
    """Restore the links ``POST /notes/wikilinks/rewrite`` replaced.

    The server keeps no undo state: send back the rewrite's ``replacement``
    and each updated note's ``version`` and ``replacements``. A note edited
    since the rewrite is skipped and reported. Undo can only turn the
    rewritten links back into links to ``old_title``; no other text changes.
    """
    try:
        await _require_note_rate_limit(rate_limiter, current_user, "notes.update")
        results = restore_title_links(
            db,
            old_title=payload.old_title,
            replacement=payload.replacement,
            targets=[
                WikilinkRestoreTarget(
                    note.id.strip(),
                    note.expected_version,
                    tuple(
                        WikilinkTokenReplacement(item.token_index, item.original)
                        for item in note.replacements
                    ),
                )
                for note in payload.notes
            ],
            save=_wikilink_rename_saver(db, current_user),
        )
        _reconcile_tasks_for_rewritten_notes(
            db=db,
            note_ids=[result.note_id for result in results if result.status == "restored"],
            current_user=current_user,
            task_service=task_service,
        )
        restored_count = sum(1 for result in results if result.status == "restored")
        logger.info(
            "User (DB client_id: {}) undid a wikilink rewrite in {} of {} notes.",
            db.client_id,
            restored_count,
            len(results),
        )
        return WikilinkRewriteUndoResponse(
            restored_count=restored_count,
            skipped_count=len(results) - restored_count,
            results=[
                WikilinkRewriteUndoNoteResult(
                    id=result.note_id,
                    title=result.title,
                    status=result.status,
                    version=result.version,
                )
                for result in results
            ],
        )
    except HTTPException:
        raise
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "wikilink rewrite undo")


@router.get(
    "/export",
    response_model=NotesExportResponse,
    summary="Export notes as JSON",
    tags=["notes"]
)
async def export_notes(
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        q: Optional[str] = Query(None, description="Optional search query to filter notes"),
        limit: int = Query(1000, ge=1, le=10000, description="Max notes to export"),
        offset: int = Query(0, ge=0, description="Offset for pagination"),
        include_keywords: bool = Query(False, description="If true, include linked keywords inline per note"),
        format: str = Query("json", description="Export format. Only json here; use /export.csv for CSV."),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.export")),
):
    """Simple JSON export for notes. If `q` is provided, uses FTS search; otherwise lists notes."""
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.export")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for notes.export",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        if str(format).lower() != "json":
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                                detail="CSV export is available at /api/v1/notes/export.csv")
        total = None
        if q:
            notes_data = db.search_notes(search_term=q, limit=limit, offset=offset)
            try:
                total = db.count_notes_matching(q)
            except _NOTES_NONCRITICAL_EXCEPTIONS:
                total = None
        else:
            notes_data = db.list_notes(limit=limit, offset=offset)
            try:
                total = db.count_notes()
            except _NOTES_NONCRITICAL_EXCEPTIONS:
                total = None
        for nd in notes_data:
            if isinstance(nd, dict):
                nd.pop("bm25_score", None)
                nd.pop("rank", None)
        if include_keywords:
            _attach_keywords_bulk(db, notes_data)

        _attach_provenance_bulk(db, notes_data, portable=True)
        return {
            "notes": notes_data,
            "data": notes_data,
            "items": notes_data,
            "results": notes_data,
            "count": len(notes_data),
            "total": total,
            "limit": limit,
            "offset": offset,
            "pagination": build_offset_pagination_meta(
                limit=limit,
                offset=offset,
                total=total,
                count=len(notes_data),
            ),
            "exported_at": __import__("datetime").datetime.utcnow().isoformat()
        }
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "notes export")


@router.get(
    "/export.csv",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": "Notes CSV export download.",
            "content": {"text/csv; charset=utf-8": {}},
        },
    },
    summary="Export notes as CSV",
    tags=["notes"]
)
async def export_notes_csv(
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        q: Optional[str] = Query(None, description="Optional search query to filter notes"),
        limit: int = Query(1000, ge=1, le=10000, description="Max notes to export"),
        offset: int = Query(0, ge=0, description="Offset for pagination"),
        include_keywords: bool = Query(False, description="If true, include linked keywords inline per note"),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.export")),
):
    """CSV export for notes. If `q` is provided, uses FTS search; otherwise lists notes."""
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.export")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for notes.export",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        if q:
            notes_data = db.search_notes(search_term=q, limit=limit, offset=offset)
        else:
            notes_data = db.list_notes(limit=limit, offset=offset)
        for nd in notes_data:
            if isinstance(nd, dict):
                nd.pop("bm25_score", None)
                nd.pop("rank", None)
        if include_keywords:
            _attach_keywords_bulk(db, notes_data)
        _attach_provenance_bulk(db, notes_data, portable=True)
        return _notes_csv_response(notes_data, include_keywords)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "notes export (csv)")


def _selected_export_rows(db: CharactersRAGDB, note_ids: list[str], include_keywords: bool) -> list[dict[str, Any]]:
    """Read each active note once, then restore the requested order and duplicates."""
    if not note_ids:
        return []
    requested_ids = [str(nid) for nid in note_ids]
    notes = db.get_notes_by_ids(list(dict.fromkeys(requested_ids)))
    if not notes:
        return []
    by_id = {str(note["id"]): note for note in notes}
    ids = list(by_id)
    service, dataset = _provenance_read_context(db)
    store = getattr(db, "note_provenance_store", None)
    records = store.get_retained_for_notes(ids) if store is not None else {}
    keywords = db.get_keywords_for_notes(ids) if include_keywords else {}
    prov_heads = (
        service.store.get_current_heads_for_objects(dataset.dataset_id, "notes.provenance", ids)
        if service is not None and dataset is not None
        else {}
    )
    parent_heads = (
        service.store.get_current_heads_for_objects(dataset.dataset_id, "notes.note", list(prov_heads))
        if service is not None and dataset is not None and prov_heads
        else {}
    )
    for note_id, note in by_id.items():
        record = records.get(note_id)
        if service is not None and dataset is not None:
            _validate_provenance_head_pair(note, record, prov_heads.get(note_id), parent_heads.get(note_id))
        provenance_response(note, record, supported=store is not None, portable=True)
        if include_keywords:
            note["keywords"] = keywords.get(note_id, [])
    if include_keywords:
        return [
            {**by_id[nid], "keywords": list(by_id[nid]["keywords"])}
            for nid in requested_ids
            if nid in by_id
        ]
    return [dict(by_id[nid]) for nid in requested_ids if nid in by_id]


@router.post(
    "/export",
    response_model=NotesExportResponse,
    summary="Export selected notes by ID",
    tags=["notes"]
)
async def export_notes_post(
        payload: NotesExportRequest,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.export")),
):
    """Export notes by explicit IDs (parity with E2E scaffold)."""
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.export")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for notes.export",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        note_ids = payload.note_ids
        include_keywords = bool(payload.include_keywords)
        fmt = str(payload.format).lower()
        if fmt != "json":
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                                detail="CSV export is available at /api/v1/notes/export.csv")

        results = await _run_db_call(_selected_export_rows, db, note_ids, include_keywords)
        return {
            "notes": results,
            "data": results,
            "items": results,
            "results": results,
            "count": len(results),
            "exported_at": __import__("datetime").datetime.utcnow().isoformat()
        }
    except HTTPException:
        raise
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "notes export (POST)")


@router.post(
    "/export.csv",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": "Selected notes CSV export download.",
            "content": {"text/csv; charset=utf-8": {}},
        },
    },
    summary="Export selected notes as CSV",
    tags=["notes"]
)
async def export_notes_post_csv(
        payload: NotesExportRequest,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.export")),
):
    """CSV export for notes by explicit IDs."""
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.export")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for notes.export",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        note_ids = payload.note_ids
        include_keywords = bool(payload.include_keywords)

        results = await _run_db_call(_selected_export_rows, db, note_ids, include_keywords)
        return _notes_csv_response(results, include_keywords)
    except HTTPException:
        raise
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "notes export (POST csv)")


def _parse_notes_import_file(
    item: NotesImportItem, file_result: NotesImportFileResult,
) -> list[dict[str, Any]]:
    """Parse one upload, retaining per-row failures for the import result."""
    fallback_title = _fallback_title_from_filename(item.file_name)
    parsed_notes: list[dict[str, Any]] = []

    try:
        if item.format == "json":
            raw_payload = json.loads(item.content)
            raw_rows = _extract_json_note_rows(raw_payload)
            file_result.detected_notes = len(raw_rows)
            for row_index, row in enumerate(raw_rows, start=1):
                try:
                    if not isinstance(row, dict):
                        raise InputError("A note row must be a JSON object.")
                    parsed_notes.append(_normalize_import_note_row(row, fallback_title=fallback_title))
                except _NOTES_NONCRITICAL_EXCEPTIONS as row_err:
                    file_result.failed_count += 1
                    file_result.errors.append(f"Row {row_index}: {row_err}")
        else:
            file_result.detected_notes = 1
            parsed_notes = [_parse_markdown_import_note(item.content, fallback_title=fallback_title)]
    except json.JSONDecodeError as decode_err:
        file_result.failed_count += 1
        file_result.errors.append(f"JSON parse error: {decode_err.msg}")
    except _NOTES_NONCRITICAL_EXCEPTIONS as parse_err:
        file_result.failed_count += 1
        file_result.errors.append(f"Could not parse import content: {parse_err}")

    return parsed_notes


@router.post(
    "/import",
    response_model=NotesImportResponse,
    summary="Import notes from JSON or Markdown",
    description="JSON row counts include invalid entries. Per-file validation errors use one-based row positions, and valid siblings can still be imported.",
    tags=["notes"],
)
async def import_notes(
        request: Request,
        payload: NotesImportRequest,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        task_service: NotesTaskService = Depends(get_notes_task_service),
        _: None = Depends(rbac_rate_limit("notes.bulk_create")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.bulk_create")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.import",
                headers={"Retry-After": str(meta.get("retry_after", 60))}
            )

        files: list[NotesImportFileResult] = []
        totals = {
            "detected_notes": 0,
            "created_count": 0,
            "updated_count": 0,
            "skipped_count": 0,
            "failed_count": 0,
        }
        companion_events: list[dict[str, Any]] = []
        sync_service = _active_notes_sync_service(current_user)
        coordinator = (
            NotesOrganizationCoordinator(
                service=sync_service,
                note_db=db,
                user_id=str(current_user.id),
            )
            if sync_service is not None
            else None
        )
        request_base = _organization_request_key(
            request.headers.get("Idempotency-Key")
        )

        for file_index, item in enumerate(payload.items):
            file_result = NotesImportFileResult(
                file_name=item.file_name,
                source_format=item.format,
            )
            parsed_notes = _parse_notes_import_file(item, file_result)

            for note_index, parsed_note in enumerate(parsed_notes, start=1):
                try:
                    request_key = f"{request_base}:{file_index}:{note_index}"
                    keywords = (
                        list(parsed_note.get("keywords", []))
                        if parsed_note.get("keywords_provided")
                        else None
                    )
                    imported_id = parsed_note.get("id")
                    provenance = parsed_note.get("knowledge_provenance") or read_notes_provenance(
                        parsed_note["content"]
                    )
                    provenance_version = parsed_note.get("expected_provenance_version")
                    local_provenance_save = coordinator is None and (
                        provenance is not None or bool(request.headers.get("Idempotency-Key", "").strip())
                    )
                    raw_note_payload = {
                        "title": parsed_note["title"],
                        "content": parsed_note["content"],
                        "conversation_id": None,
                        "message_id": None,
                    }
                    request_fingerprint = None
                    local_receipt_key = request_key if request.headers.get("Idempotency-Key", "").strip() else None
                    if coordinator is None:
                        request_fingerprint, local_replayed_note = _replay_local_provenance(
                            db,
                            key=local_receipt_key,
                            operation=f"note.import.{payload.duplicate_strategy}",
                            fields={"item": item.model_dump(), "note_index": note_index},
                        )
                        if local_replayed_note is not None:
                            _attach_note_provenance(db, local_replayed_note)
                            if local_replayed_note["version"] == 1:
                                file_result.created_count += 1
                            else:
                                file_result.updated_count += 1
                            continue
                    if coordinator is not None:
                        request_note_id = str(
                            imported_id
                            if imported_id
                            and payload.duplicate_strategy != "create_copy"
                            else compound_note_id(request_key)
                        )
                        request_fingerprint = compound_note_request_fingerprint(
                            coordinator,
                            operation=f"note.import.{payload.duplicate_strategy}",
                            note_id=request_note_id,
                            note_fields=raw_note_payload,
                            keywords=keywords,
                            folder_paths=None,
                            provenance=provenance,
                            expected_provenance_version=provenance_version,
                        )
                        replay = _replay_notes_organization_plan(
                            coordinator,
                            idempotency_key=request_key,
                            request_fingerprint=request_fingerprint,
                            result_domain="notes.note",
                            require_organization=keywords is not None,
                        )
                        if replay is not None:
                            replayed_note = _capture_notes_organization_plan(
                                coordinator,
                                replay,
                                idempotency_key=request_key,
                                source="notes-api",
                            )
                            if not isinstance(replayed_note, dict):
                                raise SyncStoreError(
                                    "Imported note replay did not return a note"
                                )
                            if replay.response_status == status.HTTP_201_CREATED or (
                                replay.response_status is None
                                and int(replayed_note.get("version", 0)) == 1
                            ):
                                file_result.created_count += 1
                            else:
                                file_result.updated_count += 1
                            continue
                    existing_note = db.get_note_by_id(imported_id) if imported_id else None

                    if existing_note and payload.duplicate_strategy == "skip":
                        file_result.skipped_count += 1
                        continue

                    if existing_note and payload.duplicate_strategy == "overwrite":
                        current_provenance = db.note_provenance_store.get(str(imported_id), include_deleted=True)
                        if provenance is not None:
                            if not parsed_note.get("provenance_explicit") and current_provenance is not None:
                                provenance = None
                            elif current_provenance is not None and provenance_version is None:
                                raise InputError(
                                    "Overwriting Knowledge provenance requires expected_provenance_version"
                                )
                            elif provenance_version is None:
                                provenance_version = 0
                        update_patch = {
                            "title": parsed_note["title"],
                            "content": parsed_note["content"],
                        }
                        if coordinator is not None:
                            projected_note = dict(existing_note)
                            projected_note.update(update_patch)
                            note_payload = _note_payload_from_row(projected_note)
                            overwrite_plan = _organization_capture.plan_compound_note(
                                coordinator,
                                note_id=str(imported_id),
                                note_payload=note_payload,
                                keywords=keywords,
                                folder_paths=None,
                                request_key=request_key,
                                request_fingerprint=request_fingerprint or "",
                                response_status=status.HTTP_200_OK,
                                provenance=provenance,
                                expected_provenance_version=provenance_version,
                                expected_note_version=int(existing_note["version"]),
                            )
                            overwrite_result = _capture_notes_organization_plan(
                                coordinator,
                                overwrite_plan,
                                idempotency_key=request_key,
                                source="notes-api",
                            )
                            if not isinstance(overwrite_result, dict):
                                raise SyncStoreError(
                                    "Compound note projection did not return a note"
                                )
                            overwritten_note: dict[str, Any] | None = overwrite_result
                        elif local_provenance_save:
                            overwritten_note = _save_local_provenance_note(
                                db,
                                note_id=str(imported_id),
                                fields=update_patch,
                                expected_version=int(existing_note["version"]),
                                provenance=provenance,
                                provenance_version=provenance_version,
                                keywords=keywords,
                                receipt_key=local_receipt_key,
                                request_fingerprint=request_fingerprint,
                            )
                        else:
                            expected_version = int(existing_note.get("version", 1))
                            save_local_note(
                                db,
                                note_id=str(imported_id),
                                fields=update_patch,
                                expected_note_version=expected_version,
                                provenance=provenance,
                                expected_provenance_version=provenance_version,
                            )
                            overwritten_note = db.get_note_by_id(str(imported_id))
                        if not overwritten_note:
                            raise CharactersRAGDBError("Import overwrite note could not be retrieved.")  # noqa: TRY003
                        _reconcile_note_tasks_after_save(
                            db=db,
                            note_data=overwritten_note,
                            current_user=current_user,
                            task_service=task_service,
                        )
                        if coordinator is None and not local_provenance_save and parsed_note.get("keywords_provided"):
                            _sync_note_keywords(
                                db,
                                note_id=str(imported_id),
                                keywords=parsed_note.get("keywords", []),
                            )
                        companion_events.append(
                            _build_import_note_companion_event(
                                db=db,
                                note_id=str(imported_id),
                                operation="import_overwrite",
                                patch=update_patch,
                            )
                        )
                        file_result.updated_count += 1
                        continue

                    create_with_id = None if payload.duplicate_strategy == "create_copy" else imported_id
                    if coordinator is not None:
                        created_note_id = str(
                            create_with_id or compound_note_id(request_key)
                        )
                        note_payload = raw_note_payload
                        request_fingerprint = (
                            request_fingerprint
                            or compound_note_request_fingerprint(
                                coordinator,
                                operation=f"note.import.{payload.duplicate_strategy}",
                                note_id=created_note_id,
                                note_fields=note_payload,
                                keywords=keywords,
                                folder_paths=None,
                            )
                        )
                        create_plan = _organization_capture.plan_compound_note(
                            coordinator,
                            note_id=created_note_id,
                            note_payload=note_payload,
                            keywords=keywords,
                            folder_paths=None,
                            request_key=request_key,
                            request_fingerprint=request_fingerprint,
                            response_status=status.HTTP_201_CREATED,
                            provenance=provenance,
                            expected_provenance_version=0,
                        )
                        create_result = _capture_notes_organization_plan(
                            coordinator,
                            create_plan,
                            idempotency_key=request_key,
                            source="notes-api",
                        )
                        if not isinstance(create_result, dict):
                            raise SyncStoreError(
                                "Compound note projection did not return a note"
                            )
                        created_note: dict[str, Any] | None = create_result
                    elif local_provenance_save:
                        created_note = _save_local_provenance_note(
                            db,
                            note_id=str(create_with_id or uuid4()),
                            fields=raw_note_payload,
                            provenance=provenance,
                            provenance_version=0,
                            keywords=keywords,
                            receipt_key=local_receipt_key,
                            request_fingerprint=request_fingerprint,
                        )
                        created_note_id = created_note["id"]
                    else:
                        created_note_id = save_local_note(
                            db,
                            note_id=create_with_id,
                            fields=raw_note_payload,
                            provenance=provenance,
                            expected_provenance_version=0,
                        )
                        created_note = (
                            db.get_note_by_id(str(created_note_id))
                            if created_note_id
                            else None
                        )
                    if not created_note_id:
                        raise CharactersRAGDBError("Import create returned no note ID.")  # noqa: TRY003
                    if not created_note:
                        raise CharactersRAGDBError("Import created note could not be retrieved.")  # noqa: TRY003
                    _reconcile_note_tasks_after_save(
                        db=db,
                        note_data=created_note,
                        current_user=current_user,
                        task_service=task_service,
                    )
                    if coordinator is None and not local_provenance_save and parsed_note.get("keywords"):
                        _sync_note_keywords(
                            db,
                            note_id=str(created_note_id),
                            keywords=parsed_note.get("keywords", []),
                        )
                    companion_events.append(
                        _build_import_note_companion_event(
                            db=db,
                            note_id=str(created_note_id),
                            operation="import_create",
                        )
                    )
                    file_result.created_count += 1
                except ConflictError as conflict_err:
                    # If "create_copy" still conflicts (for example, stale imported ID edge case),
                    # retry once without imported ID before surfacing a failure.
                    if (
                        payload.duplicate_strategy == "create_copy"
                        and coordinator is None
                        and local_receipt_key is None
                    ):
                        try:
                            created_note_id = save_local_note(
                                db,
                                note_id=None,
                                fields=raw_note_payload,
                                provenance=provenance,
                                expected_provenance_version=0,
                            )
                            if not created_note_id:
                                raise CharactersRAGDBError("Import create-copy returned no note ID.")  # noqa: TRY003
                            created_note = db.get_note_by_id(str(created_note_id))
                            if not created_note:
                                raise CharactersRAGDBError("Import created note could not be retrieved.")  # noqa: TRY003
                            _reconcile_note_tasks_after_save(
                                db=db,
                                note_data=created_note,
                                current_user=current_user,
                                task_service=task_service,
                            )
                            if parsed_note.get("keywords"):
                                _sync_note_keywords(
                                    db,
                                    note_id=str(created_note_id),
                                    keywords=parsed_note.get("keywords", []),
                                )
                            companion_events.append(
                                _build_import_note_companion_event(
                                    db=db,
                                    note_id=str(created_note_id),
                                    operation="import_create",
                                )
                            )
                            file_result.created_count += 1
                            continue
                        except _NOTES_NONCRITICAL_EXCEPTIONS as retry_err:
                            file_result.failed_count += 1
                            file_result.errors.append(f"Note {note_index}: {retry_err}")
                            continue
                    file_result.failed_count += 1
                    file_result.errors.append(f"Note {note_index}: {conflict_err}")
                except HTTPException:
                    raise
                except _NOTES_NONCRITICAL_EXCEPTIONS as note_err:
                    file_result.failed_count += 1
                    file_result.errors.append(f"Note {note_index}: {note_err}")

            totals["detected_notes"] += file_result.detected_notes
            totals["created_count"] += file_result.created_count
            totals["updated_count"] += file_result.updated_count
            totals["skipped_count"] += file_result.skipped_count
            totals["failed_count"] += file_result.failed_count
            files.append(file_result)

        await _run_db_call(
            record_companion_activity_events_bulk,
            user_id=current_user.id,
            events=companion_events,
        )
        return NotesImportResponse(files=files, **totals)
    except HTTPException:
        raise
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "notes import")


@router.get(
    "/keywords",
    dependencies=[Depends(require_expected_user)],
    response_model=list[KeywordResponse],
    summary="List all keywords for the current user",
    tags=["Keywords (for Notes)"],
    include_in_schema=False,
)
async def list_keywords_endpoint_no_trailing_slash(
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        limit: int = Query(100, ge=1, le=1000),
        offset: int = Query(0, ge=0),
        include_note_counts: bool = Query(
            False,
            description="If true, include the active note count linked to each keyword"
        ),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("keywords.list")),
):
    # Keep this alias ahead of "/{note_id}" so "/notes/keywords" never binds
    # to get_note(note_id="keywords").
    return await _list_keywords_impl(
        db=db,
        limit=limit,
        offset=offset,
        include_note_counts=include_note_counts,
        rate_limiter=rate_limiter,
        current_user=current_user,
    )


@router.get(
    "/collections",
    dependencies=[Depends(require_expected_user)],
    response_model=KeywordCollectionsListResponse,
    summary="List keyword collections for the current user",
    tags=["Notes Collections"],
)
@router.get(
    "/collections/",
    dependencies=[Depends(require_expected_user)],
    response_model=KeywordCollectionsListResponse,
    summary="List keyword collections for the current user",
    tags=["Notes Collections"],
    include_in_schema=False,
)
async def list_keyword_collections_endpoint(
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        limit: int = Query(100, ge=1, le=1000),
        offset: int = Query(0, ge=0),
        include_keywords: bool = Query(
            False,
            description="If true, include linked keywords inline per collection."
        ),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.list")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.list")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.list",
                headers={"Retry-After": str(meta.get("retry_after", 60))}
            )

        collections_data = db.list_keyword_collections(limit=limit, offset=offset)
        total = None
        try:
            total = db.count_keyword_collections()
        except _NOTES_NONCRITICAL_EXCEPTIONS as count_exc:
            logger.warning("Counting keyword collections failed: {}", count_exc)
        if include_keywords:
            collections_data = [
                _attach_collection_keywords_inline(db, dict(row))
                for row in collections_data
            ]
        response_total = total if total is not None else offset + len(collections_data)

        return {
            "collections": collections_data,
            "count": len(collections_data),
            "limit": limit,
            "offset": offset,
            "total": response_total,
            "pagination": build_offset_pagination_meta(
                total=total,
                limit=limit,
                offset=offset,
                count=len(collections_data),
            ),
        }
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "collection")


@router.post(
    "/collections",
    dependencies=[Depends(require_expected_user)],
    response_model=KeywordCollectionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a keyword collection",
    tags=["Notes Collections"],
)
@router.post(
    "/collections/",
    dependencies=[Depends(require_expected_user)],
    response_model=KeywordCollectionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a keyword collection",
    tags=["Notes Collections"],
    include_in_schema=False,
)
async def create_keyword_collection_endpoint(
        collection_in: KeywordCollectionCreate,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.create")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.create")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.create",
                headers={"Retry-After": str(meta.get("retry_after", 60))}
            )

        collection_name = str(collection_in.name or "").strip()
        if not collection_name:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Collection name cannot be empty.")

        coordinator = _active_notes_organization_coordinator(db, current_user)
        if coordinator is not None:
            request_key = _organization_request_key(idempotency_key)
            kw_list = collection_in.normalized_keywords or []
            if kw_list:
                plan = coordinator.plan_collection_with_keywords(
                    collection_id=None,
                    name=collection_name,
                    parent_id=collection_in.parent_id,
                    keywords=kw_list,
                    idempotency_key=request_key,
                )
            else:
                plan = coordinator.plan_collection_change(
                    None,
                    collection_name,
                    collection_in.parent_id,
                    idempotency_key=request_key,
                )
            collection_data = _capture_notes_organization_plan(
                coordinator,
                plan,
                idempotency_key=request_key,
                source="notes-api",
            )
            if not isinstance(collection_data, Mapping):
                raise SyncStoreError("Notes collection projection did not return a collection")
            return _attach_collection_keywords_inline(db, dict(collection_data))

        collection_id = db.add_keyword_collection(
            name=collection_name,
            parent_id=collection_in.parent_id,
        )
        if collection_id is None:
            raise CharactersRAGDBError("Collection creation failed to return an ID.")

        kw_list = collection_in.normalized_keywords or []
        if kw_list:
            _sync_collection_keywords(db, collection_id=int(collection_id), keywords=kw_list)

        collection_data = db.get_keyword_collection_by_id(collection_id=int(collection_id))
        if not collection_data:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Collection created but could not be retrieved."
            )

        return _attach_collection_keywords_inline(db, collection_data)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "collection")


@router.get(
    "/collections/keyword-links",
    dependencies=[Depends(require_expected_user)],
    response_model=CollectionKeywordLinksResponse,
    summary="List collection-keyword links",
    tags=["Notes Collections"],
)
async def list_collection_keyword_links_endpoint(
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        limit: int = Query(1000, ge=1, le=5000),
        offset: int = Query(0, ge=0),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.list")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.list")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.list",
                headers={"Retry-After": str(meta.get("retry_after", 60))}
            )

        rows = db.list_collection_keyword_links(limit, offset)
        links = [
            {
                "collection_id": int(row["collection_id"]),
                "keyword_id": int(row["keyword_id"]),
            }
            for row in rows
        ]
        total = int(db.count_collection_keyword_links())
        pagination = build_offset_pagination_meta(
            limit=limit,
            offset=offset,
            total=total,
            count=len(links),
        )
        return {
            "links": links,
            "count": len(links),
            "limit": limit,
            "offset": offset,
            "total": total,
            "pagination": pagination,
            "has_more": pagination.has_more,
            "next_offset": pagination.next_offset,
        }
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "collection")


@router.patch(
    "/collections/{collection_id}",
    dependencies=[Depends(require_expected_user)],
    response_model=KeywordCollectionResponse,
    summary="Update a keyword collection",
    tags=["Notes Collections"],
    responses={
        status.HTTP_404_NOT_FOUND: {"model": DetailResponse},
        status.HTTP_409_CONFLICT: {"model": DetailResponse},
    },
)
async def update_keyword_collection_endpoint(
        collection_id: int,
        collection_in: KeywordCollectionUpdate,
        expected_version: int | None = Header(
            default=None,
            description="Expected collection version for optimistic locking.",
        ),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        task_service: NotesTaskService = Depends(get_notes_task_service),
        _: None = Depends(rbac_rate_limit("notes.update")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.update")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.update",
                headers={"Retry-After": str(meta.get("retry_after", 60))}
            )

        update_data: dict[str, Any] = {}
        if _field_supplied(collection_in, "name"):
            normalized_name = str(collection_in.name or "").strip()
            if not normalized_name:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Collection name cannot be empty.")
            update_data["name"] = normalized_name
        if _field_supplied(collection_in, "parent_id"):
            update_data["parent_id"] = collection_in.parent_id

        keywords_supplied = _field_supplied(collection_in, "keywords")
        kw_list = collection_in.normalized_keywords if keywords_supplied else None

        coordinator = _active_notes_organization_coordinator(db, current_user)
        if coordinator is not None:
            request_key = _organization_request_key(idempotency_key)
            request_fingerprint = coordinator.request_fingerprint(
                "collection.update",
                {
                    "collection_id": collection_id,
                    "expected_version": expected_version,
                    "name_supplied": "name" in update_data,
                    "name": update_data.get("name"),
                    "parent_supplied": "parent_id" in update_data,
                    "parent_id": update_data.get("parent_id"),
                    "keywords_supplied": keywords_supplied,
                    "keywords": kw_list,
                },
            )
            replay = _replay_notes_organization_plan(
                coordinator,
                idempotency_key=idempotency_key,
                request_fingerprint=request_fingerprint,
                result_domain="notes.keyword_collection",
            )
            if replay is not None:
                updated_collection = _capture_notes_organization_plan(
                    coordinator,
                    replay,
                    idempotency_key=request_key,
                    source="notes-api",
                )
                if not isinstance(updated_collection, Mapping):
                    raise SyncStoreError("Notes collection projection did not return a collection")
                return _attach_collection_keywords_inline(
                    db, dict(updated_collection)
                )

        if not update_data and not keywords_supplied:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No changes provided.")

        current_collection = db.get_keyword_collection_by_id(collection_id=collection_id)
        if not current_collection:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Collection not found")

        if coordinator is not None:
            target_name = str(update_data.get("name", current_collection["name"]))
            target_parent = (
                update_data["parent_id"]
                if "parent_id" in update_data
                else current_collection.get("parent_id")
            )
            version_to_use = (
                expected_version
                if expected_version is not None
                else int(current_collection.get("version", 1))
            )
            if keywords_supplied:
                plan = coordinator.plan_collection_with_keywords(
                    collection_id=collection_id,
                    name=target_name,
                    parent_id=target_parent,
                    keywords=kw_list or [],
                    idempotency_key=request_key,
                    expected_version=version_to_use,
                )
            else:
                plan = coordinator.plan_collection_change(
                    collection_id,
                    target_name,
                    target_parent,
                    expected_version=version_to_use,
                )
            plan = coordinator.bind_request(plan, request_fingerprint)
            updated_collection = _capture_notes_organization_plan(
                coordinator,
                plan,
                idempotency_key=request_key,
                source="notes-api",
            )
            if not isinstance(updated_collection, Mapping):
                raise SyncStoreError("Notes collection projection did not return a collection")
            return _attach_collection_keywords_inline(db, dict(updated_collection))

        if update_data:
            version_to_use = (
                expected_version
                if expected_version is not None
                else int(current_collection.get("version", 1))
            )
            db.update_keyword_collection(
                collection_id=collection_id,
                update_data=update_data,
                expected_version=version_to_use,
            )

        if keywords_supplied:
            _sync_collection_keywords(db, collection_id=collection_id, keywords=kw_list or [])

        updated_collection = db.get_keyword_collection_by_id(collection_id=collection_id)
        if not updated_collection:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Collection not found")
        return _attach_collection_keywords_inline(db, updated_collection)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "collection")


@router.delete(
    "/collections/{collection_id}",
    dependencies=[Depends(require_expected_user)],
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    summary="Soft-delete a keyword collection",
    tags=["Notes Collections"],
    responses={
        status.HTTP_404_NOT_FOUND: {"model": DetailResponse},
        status.HTTP_409_CONFLICT: {"model": DetailResponse},
    },
)
async def delete_keyword_collection_endpoint(
        collection_id: int,
        expected_version: int | None = Header(
            default=None,
            description="Expected collection version for optimistic locking.",
        ),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.delete")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.delete")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.delete",
                headers={"Retry-After": str(meta.get("retry_after", 60))}
            )

        coordinator = _active_notes_organization_coordinator(db, current_user)
        if coordinator is not None:
            request_key = _organization_request_key(idempotency_key)
            request_fingerprint = coordinator.request_fingerprint(
                "collection.delete",
                {
                    "collection_id": collection_id,
                    "expected_version": expected_version,
                },
            )
            replay = _replay_notes_organization_plan(
                coordinator,
                idempotency_key=idempotency_key,
                request_fingerprint=request_fingerprint,
                result_domain=None,
            )
            if replay is not None:
                _capture_notes_organization_plan(
                    coordinator,
                    replay,
                    idempotency_key=request_key,
                    source="notes-api",
                )
                return Response(status_code=status.HTTP_204_NO_CONTENT)

        current_collection = db.get_keyword_collection_by_id(collection_id=collection_id)
        if not current_collection:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Collection not found")

        version_to_use = (
            expected_version
            if expected_version is not None
            else int(current_collection.get("version", 1))
        )
        if coordinator is not None:
            plan = coordinator.plan_resource_delete(
                "notes.keyword_collection",
                collection_id,
                expected_version=version_to_use,
            )
            plan = coordinator.bind_request(plan, request_fingerprint)
            _capture_notes_organization_plan(
                coordinator,
                plan,
                idempotency_key=request_key,
                source="notes-api",
            )
            return Response(status_code=status.HTTP_204_NO_CONTENT)
        db.soft_delete_keyword_collection(
            collection_id=collection_id,
            expected_version=version_to_use,
        )
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "collection")


@router.post(
    "/collections/{collection_id}/keywords/{keyword_id}",
    dependencies=[Depends(require_expected_user)],
    response_model=CollectionKeywordLinkResponse,
    summary="Link a keyword to a collection",
    tags=["Notes Collections"],
)
async def link_collection_to_keyword_endpoint(
        collection_id: int,
        keyword_id: int,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.link_keyword")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.link_keyword")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.link_keyword",
                headers={"Retry-After": str(meta.get("retry_after", 60))}
            )

        collection = db.get_keyword_collection_by_id(collection_id=collection_id)
        if not collection:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Collection not found")
        keyword = db.get_keyword_by_id(keyword_id=keyword_id)
        if not keyword:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Keyword not found")

        coordinator = _active_notes_organization_coordinator(db, current_user)
        if coordinator is not None:
            request_key = _organization_request_key(idempotency_key)
            plan = coordinator.plan_relationship(
                "notes.keyword_collection_link",
                {
                    "collection_sync_id": str(collection["sync_id"]),
                    "keyword_sync_id": str(keyword["sync_id"]),
                },
                True,
                source="notes-api",
                idempotency_key=idempotency_key,
            )
            _capture_notes_organization_plan(
                coordinator,
                plan,
                idempotency_key=request_key,
                source="notes-api",
            )
            return CollectionKeywordLinkResponse(
                success=True,
                message="Keyword linked to collection.",
            )

        linked = db.link_collection_to_keyword(collection_id=collection_id, keyword_id=keyword_id)
        msg = "Keyword linked to collection." if linked else "Link already exists or was created."
        return CollectionKeywordLinkResponse(success=True, message=msg)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "collection")


@router.delete(
    "/collections/{collection_id}/keywords/{keyword_id}",
    dependencies=[Depends(require_expected_user)],
    response_model=CollectionKeywordLinkResponse,
    summary="Unlink a keyword from a collection",
    tags=["Notes Collections"],
)
async def unlink_collection_from_keyword_endpoint(
        collection_id: int,
        keyword_id: int,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.unlink_keyword")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.unlink_keyword")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.unlink_keyword",
                headers={"Retry-After": str(meta.get("retry_after", 60))}
            )
        coordinator = _active_notes_organization_coordinator(db, current_user)
        if coordinator is not None:
            collection = db.get_keyword_collection_by_id(collection_id=collection_id)
            keyword = db.get_keyword_by_id(keyword_id=keyword_id)
            if not collection:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Collection not found")
            if not keyword:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Keyword not found")
            request_key = _organization_request_key(idempotency_key)
            plan = coordinator.plan_relationship(
                "notes.keyword_collection_link",
                {
                    "collection_sync_id": str(collection["sync_id"]),
                    "keyword_sync_id": str(keyword["sync_id"]),
                },
                False,
                source="notes-api",
                idempotency_key=idempotency_key,
            )
            present = _capture_notes_organization_plan(
                coordinator,
                plan,
                idempotency_key=request_key,
                source="notes-api",
            )
            return CollectionKeywordLinkResponse(
                success=not bool(present),
                message="Keyword unlinked from collection.",
            )
        success = db.unlink_collection_from_keyword(collection_id=collection_id, keyword_id=keyword_id)
        msg = "Keyword unlinked from collection." if success else "Link not found or no action taken."
        return CollectionKeywordLinkResponse(success=success, message=msg)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "collection")


@router.get(
    "/collections/{collection_id}/keywords",
    dependencies=[Depends(require_expected_user)],
    response_model=list[KeywordResponse],
    summary="List keywords linked to a collection",
    tags=["Notes Collections"],
)
@router.get(
    "/collections/{collection_id}/keywords/",
    dependencies=[Depends(require_expected_user)],
    response_model=list[KeywordResponse],
    summary="List keywords linked to a collection",
    tags=["Notes Collections"],
    include_in_schema=False,
)
async def list_keywords_for_collection_endpoint(
        collection_id: int,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.keywords.list")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.keywords.list")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.keywords.list",
                headers={"Retry-After": str(meta.get("retry_after", 60))}
            )
        collection = db.get_keyword_collection_by_id(collection_id=collection_id)
        if not collection:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Collection not found")
        return db.get_keywords_for_collection(collection_id=collection_id)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "collection")


@router.get(
    "/conversations/keyword-links",
    dependencies=[Depends(require_expected_user)],
    response_model=ConversationKeywordLinksResponse,
    summary="List conversation-keyword links",
    tags=["Notes Linking"],
)
async def list_conversation_keyword_links_endpoint(
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        ids: str | None = Query(
            default=None,
            description="Optional comma-separated conversation IDs.",
        ),
        limit: int = Query(1000, ge=1, le=5000),
        offset: int = Query(0, ge=0),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.list")),
):
    try:
        # Normalize Query-default objects to ints when invoked outside FastAPI
        # (direct/test calls receive the Query instances as defaults).
        limit = int(getattr(limit, "default", limit))
        offset = int(getattr(offset, "default", offset))
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.list")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.list",
                headers={"Retry-After": str(meta.get("retry_after", 60))}
            )

        conversation_ids = []
        if ids:
            conversation_ids = [
                token.strip()
                for token in ids.split(",")
                if token and token.strip()
            ]

        links: list[dict[str, Any]] = []
        if conversation_ids:
            rows = db.list_conversation_keyword_links_for_ids(conversation_ids, limit, offset)
            links = [
                {
                    "conversation_id": str(row["conversation_id"]),
                    "keyword_id": int(row["keyword_id"]),
                }
                for row in rows
            ]
            total = int(db.count_conversation_keyword_links_for_ids(conversation_ids))
        else:
            rows = db.list_conversation_keyword_links(limit, offset)
            links = [
                {
                    "conversation_id": str(row["conversation_id"]),
                    "keyword_id": int(row["keyword_id"]),
                }
                for row in rows
            ]
            total = int(db.count_conversation_keyword_links())
        pagination = build_offset_pagination_meta(
            limit=limit,
            offset=offset,
            total=total,
            count=len(links),
        )
        return {
            "links": links,
            "count": len(links),
            "limit": limit,
            "offset": offset,
            "total": total,
            "pagination": pagination,
            "has_more": pagination.has_more,
            "next_offset": pagination.next_offset,
        }
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "conversation-keyword link")


@router.post(
    "/conversations/{conversation_id}/keywords/{keyword_id}",
    dependencies=[Depends(require_expected_user)],
    response_model=ConversationKeywordLinkResponse,
    summary="Link a keyword to a conversation",
    tags=["Notes Linking"],
    responses={status.HTTP_404_NOT_FOUND: {"model": DetailResponse}},
)
async def link_conversation_to_keyword_endpoint(
        conversation_id: str,
        keyword_id: int,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.link_keyword")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.link_keyword")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.link_keyword",
                headers={"Retry-After": str(meta.get("retry_after", 60))}
            )

        conv = db.conversation_store.get_conversation_by_id(conversation_id)
        if not conv:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")
        keyword = db.get_keyword_by_id(keyword_id)
        if not keyword:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Keyword not found")

        coordinator = _active_notes_organization_coordinator(db, current_user)
        if coordinator is not None:
            request_key = _organization_request_key(idempotency_key)
            plan = coordinator.plan_relationship(
                "notes.keyword_link",
                {
                    "subject_type": "conversation",
                    "subject_id": conversation_id,
                    "keyword_sync_id": str(keyword["sync_id"]),
                },
                True,
                source="notes-api",
                idempotency_key=idempotency_key,
            )
            _capture_notes_organization_plan(
                coordinator,
                plan,
                idempotency_key=request_key,
                source="notes-api",
            )
            return ConversationKeywordLinkResponse(
                success=True,
                message="Keyword linked to conversation.",
            )

        linked = db.link_conversation_to_keyword(conversation_id=conversation_id, keyword_id=keyword_id)
        msg = "Keyword linked to conversation." if linked else "Link already exists or was created."
        return ConversationKeywordLinkResponse(success=True, message=msg)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "conversation-keyword link")


@router.delete(
    "/conversations/{conversation_id}/keywords/{keyword_id}",
    dependencies=[Depends(require_expected_user)],
    response_model=ConversationKeywordLinkResponse,
    summary="Unlink a keyword from a conversation",
    tags=["Notes Linking"],
)
async def unlink_conversation_from_keyword_endpoint(
        conversation_id: str,
        keyword_id: int,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.unlink_keyword")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.unlink_keyword")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.unlink_keyword",
                headers={"Retry-After": str(meta.get("retry_after", 60))}
            )
        coordinator = _active_notes_organization_coordinator(db, current_user)
        if coordinator is not None:
            conv = db.conversation_store.get_conversation_by_id(conversation_id)
            keyword = db.get_keyword_by_id(keyword_id)
            if not conv:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")
            if not keyword:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Keyword not found")
            request_key = _organization_request_key(idempotency_key)
            plan = coordinator.plan_relationship(
                "notes.keyword_link",
                {
                    "subject_type": "conversation",
                    "subject_id": conversation_id,
                    "keyword_sync_id": str(keyword["sync_id"]),
                },
                False,
                source="notes-api",
                idempotency_key=idempotency_key,
            )
            present = _capture_notes_organization_plan(
                coordinator,
                plan,
                idempotency_key=request_key,
                source="notes-api",
            )
            return ConversationKeywordLinkResponse(
                success=not bool(present),
                message="Keyword unlinked from conversation.",
            )
        success = db.unlink_conversation_from_keyword(conversation_id=conversation_id, keyword_id=keyword_id)
        msg = "Keyword unlinked from conversation." if success else "Link not found or no action taken."
        return ConversationKeywordLinkResponse(success=success, message=msg)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "conversation-keyword link")


@router.get(
    "/conversations/{conversation_id}/keywords",
    dependencies=[Depends(require_expected_user)],
    response_model=list[KeywordResponse],
    summary="List keywords linked to a conversation",
    tags=["Notes Linking"],
)
@router.get(
    "/conversations/{conversation_id}/keywords/",
    dependencies=[Depends(require_expected_user)],
    response_model=list[KeywordResponse],
    summary="List keywords linked to a conversation",
    tags=["Notes Linking"],
    include_in_schema=False,
)
async def list_keywords_for_conversation_endpoint(
        conversation_id: str,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.keywords.list")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.keywords.list")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.keywords.list",
                headers={"Retry-After": str(meta.get("retry_after", 60))}
            )

        conv = db.conversation_store.get_conversation_by_id(conversation_id=conversation_id)
        if not conv:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")
        return db.get_keywords_for_conversation(conversation_id=conversation_id)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "conversation-keyword link")


@router.post(
    "/moodboards",
    response_model=MoodboardResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a moodboard",
    tags=["Moodboards"],
)
@router.post(
    "/moodboards/",
    response_model=MoodboardResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a moodboard",
    tags=["Moodboards"],
    include_in_schema=False,
)
async def create_moodboard(
    moodboard_in: MoodboardCreate,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
    current_user: User = Depends(get_request_user),
    _: None = Depends(rbac_rate_limit("moodboards.create")),
) -> MoodboardResponse:
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "moodboards.create")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for moodboards.create",
                headers={"Retry-After": str(meta.get("retry_after", 60))},
            )
        moodboard_id = await _run_db_call(
            db.add_moodboard,
            name=moodboard_in.name,
            description=moodboard_in.description,
            smart_rule=moodboard_in.smart_rule.model_dump(mode="json") if moodboard_in.smart_rule else None,
        )
        if moodboard_id is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Moodboard created but could not be retrieved.",
            )
        moodboard_row = await _run_db_call(db.get_moodboard_by_id, int(moodboard_id))
        if not moodboard_row:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Moodboard created but could not be retrieved.",
            )
        (moodboard_payload,) = await _moodboard_payloads(db, [moodboard_row])
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "moodboard")
    return MoodboardResponse.model_validate(moodboard_payload)


@router.get(
    "/moodboards",
    response_model=MoodboardListResponse,
    summary="List moodboards",
    tags=["Moodboards"],
)
@router.get(
    "/moodboards/",
    response_model=MoodboardListResponse,
    summary="List moodboards",
    tags=["Moodboards"],
    include_in_schema=False,
)
async def list_moodboards_endpoint(
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    include_deleted: bool = Query(False),
    rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
    current_user: User = Depends(get_request_user),
    _: None = Depends(rbac_rate_limit("moodboards.list")),
) -> MoodboardListResponse:
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "moodboards.list")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for moodboards.list",
                headers={"Retry-After": str(meta.get("retry_after", 60))},
            )
        rows = await _run_db_call(db.list_moodboards, limit=limit, offset=offset, include_deleted=include_deleted)
        total = None
        try:
            total = await _run_db_call(db.count_moodboards, include_deleted=include_deleted)
        except _NOTES_NONCRITICAL_EXCEPTIONS as count_exc:
            logger.warning("Counting moodboards failed: {}", count_exc)
        payload = [MoodboardResponse.model_validate(row) for row in await _moodboard_payloads(db, rows)]
        return MoodboardListResponse(
            items=payload,
            moodboards=payload,
            count=len(payload),
            limit=limit,
            offset=offset,
            total=total,
            pagination=build_offset_pagination_meta(
                total=total,
                limit=limit,
                offset=offset,
                count=len(payload),
            ),
        )
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "moodboard")


@router.get(
    "/moodboards/{moodboard_id}",
    response_model=MoodboardResponse,
    summary="Get a moodboard",
    tags=["Moodboards"],
    responses={status.HTTP_404_NOT_FOUND: {"model": DetailResponse}},
)
async def get_moodboard_endpoint(
    moodboard_id: int,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
    current_user: User = Depends(get_request_user),
    _: None = Depends(rbac_rate_limit("moodboards.get")),
) -> MoodboardResponse:
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "moodboards.get")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for moodboards.get",
                headers={"Retry-After": str(meta.get("retry_after", 60))},
            )
        row = await _run_db_call(db.get_moodboard_by_id, moodboard_id=moodboard_id)
        if not row:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Moodboard not found")
        (moodboard_payload,) = await _moodboard_payloads(db, [row])
    except HTTPException:
        raise
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "moodboard")
    return MoodboardResponse.model_validate(moodboard_payload)


@router.patch(
    "/moodboards/{moodboard_id}",
    response_model=MoodboardResponse,
    summary="Update a moodboard",
    tags=["Moodboards"],
    responses={
        status.HTTP_404_NOT_FOUND: {"model": DetailResponse},
        status.HTTP_409_CONFLICT: {"model": DetailResponse},
    },
)
async def update_moodboard_endpoint(
    moodboard_id: int,
    moodboard_in: MoodboardUpdate,
    expected_version: int = Header(..., description="Expected moodboard version for optimistic locking"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
    current_user: User = Depends(get_request_user),
    _: None = Depends(rbac_rate_limit("moodboards.update")),
) -> MoodboardResponse:
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "moodboards.update")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for moodboards.update",
                headers={"Retry-After": str(meta.get("retry_after", 60))},
            )
        update_data = _build_moodboard_update_data(moodboard_in)
        if not update_data:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No data provided for update.")

        await _run_db_call(
            db.update_moodboard,
            moodboard_id=moodboard_id,
            update_data=update_data,
            expected_version=expected_version,
        )
        row = await _run_db_call(db.get_moodboard_by_id, moodboard_id=moodboard_id)
        if not row:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Moodboard not found")
        (moodboard_payload,) = await _moodboard_payloads(db, [row])
    except HTTPException:
        raise
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "moodboard")
    return MoodboardResponse.model_validate(moodboard_payload)


@router.delete(
    "/moodboards/{moodboard_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    summary="Soft-delete a moodboard",
    tags=["Moodboards"],
    responses={
        status.HTTP_404_NOT_FOUND: {"model": DetailResponse},
        status.HTTP_409_CONFLICT: {"model": DetailResponse},
    },
)
async def delete_moodboard_endpoint(
    moodboard_id: int,
    expected_version: int = Header(..., description="Expected moodboard version for optimistic locking"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
    current_user: User = Depends(get_request_user),
    _: None = Depends(rbac_rate_limit("moodboards.delete")),
) -> Response:
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "moodboards.delete")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for moodboards.delete",
                headers={"Retry-After": str(meta.get("retry_after", 60))},
            )
        deleted = await _run_db_call(
            db.delete_moodboard,
            moodboard_id=moodboard_id,
            expected_version=expected_version,
        )
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Moodboard not found")
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    except HTTPException:
        raise
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "moodboard")


@router.post(
    "/moodboards/{moodboard_id}/notes/{note_id}",
    response_model=MoodboardPinResponse,
    summary="Pin a note to a moodboard",
    tags=["Moodboards"],
)
async def pin_note_to_moodboard_endpoint(
    moodboard_id: int,
    note_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
    current_user: User = Depends(get_request_user),
    _: None = Depends(rbac_rate_limit("moodboards.pin")),
) -> MoodboardPinResponse:
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "moodboards.pin")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for moodboards.pin",
                headers={"Retry-After": str(meta.get("retry_after", 60))},
            )
        success = await _run_db_call(db.link_note_to_moodboard, moodboard_id=moodboard_id, note_id=note_id)
        return MoodboardPinResponse(success=success, moodboard_id=moodboard_id, note_id=note_id)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "moodboard")


@router.delete(
    "/moodboards/{moodboard_id}/notes/{note_id}",
    response_model=MoodboardPinResponse,
    summary="Unpin a note from a moodboard",
    tags=["Moodboards"],
)
async def unpin_note_from_moodboard_endpoint(
    moodboard_id: int,
    note_id: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
    current_user: User = Depends(get_request_user),
    _: None = Depends(rbac_rate_limit("moodboards.unpin")),
) -> MoodboardPinResponse:
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "moodboards.unpin")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for moodboards.unpin",
                headers={"Retry-After": str(meta.get("retry_after", 60))},
            )
        success = await _run_db_call(db.unlink_note_from_moodboard, moodboard_id=moodboard_id, note_id=note_id)
        return MoodboardPinResponse(success=success, moodboard_id=moodboard_id, note_id=note_id)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "moodboard")


@router.get(
    "/moodboards/{moodboard_id}/notes",
    response_model=MoodboardNotesListResponse,
    summary="List moodboard notes",
    tags=["Moodboards"],
    responses={status.HTTP_404_NOT_FOUND: {"model": DetailResponse}},
)
@router.get(
    "/moodboards/{moodboard_id}/notes/",
    response_model=MoodboardNotesListResponse,
    summary="List moodboard notes",
    tags=["Moodboards"],
    include_in_schema=False,
)
async def list_moodboard_notes_endpoint(
    moodboard_id: int,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
    current_user: User = Depends(get_request_user),
    _: None = Depends(rbac_rate_limit("moodboards.notes.list")),
) -> MoodboardNotesListResponse:
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "moodboards.notes.list")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for moodboards.notes.list",
                headers={"Retry-After": str(meta.get("retry_after", 60))},
            )
        board = await _run_db_call(db.get_moodboard_by_id, moodboard_id=moodboard_id)
        if not board:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Moodboard not found")
        notes = await _run_db_call(db.list_moodboard_notes, moodboard_id=moodboard_id, limit=limit, offset=offset)
        total = await _run_db_call(db.count_moodboard_notes, moodboard_id=moodboard_id)
        _attach_provenance_bulk(db, notes)
        note_summaries = [MoodboardNoteSummary.model_validate(note) for note in notes]
        return MoodboardNotesListResponse(
            items=note_summaries,
            notes=note_summaries,
            count=len(notes),
            limit=limit,
            offset=offset,
            total=total,
            pagination=build_offset_pagination_meta(
                limit=limit,
                offset=offset,
                total=total,
                count=len(notes),
            ),
        )
    except HTTPException:
        raise
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "moodboard")


@router.get(
    "/{note_id}/studio",
    response_model=NoteStudioStateResponse,
    summary="Fetch Notes Studio state for a note",
    tags=["notes"],
    responses={status.HTTP_404_NOT_FOUND: {"model": DetailResponse}},
)
async def get_note_studio_state_endpoint(
        note_id: str,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.get")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.get")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.get",
                headers={"Retry-After": str(meta.get("retry_after", 60))},
            )

        studio_state = await _studio_service.NotesStudioService(db=db, user_id=current_user.id).get_note_studio_state(note_id=note_id)
        studio_state["note"] = _attach_keywords_inline(db, studio_state["note"])
        studio_state["note"] = _attach_folders_inline(db, studio_state["note"])
        return studio_state
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note studio")


@router.post(
    "/studio/derive",
    response_model=NoteStudioStateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a derived Notes Studio note from a source excerpt",
    tags=["notes"],
)
async def derive_note_studio_endpoint(
        studio_in: NoteStudioDeriveRequest,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.create")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.create")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.create",
                headers={"Retry-After": str(meta.get("retry_after", 60))},
            )

        studio_state = await _studio_service.NotesStudioService(db=db, user_id=current_user.id).derive_from_excerpt(
            source_note_id=studio_in.source_note_id,
            excerpt_text=studio_in.excerpt_text,
            template_type=studio_in.template_type,
            handwriting_mode=studio_in.handwriting_mode,
            provider=studio_in.provider,
            model=studio_in.model,
        )
        studio_state["note"] = _attach_keywords_inline(db, studio_state["note"])
        studio_state["note"] = _attach_folders_inline(db, studio_state["note"])
        record_note_created(user_id=current_user.id, note=studio_state["note"])
        return studio_state
    except NOTES_SYNC_EXCEPTIONS as e:
        raise notes_sync_http_error(e) from e
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note studio")


@router.post(
    "/{note_id}/studio/regenerate",
    response_model=NoteStudioStateResponse,
    summary="Regenerate the Markdown companion from the current Notes Studio Markdown",
    tags=["notes"],
    responses={status.HTTP_404_NOT_FOUND: {"model": DetailResponse}},
)
async def regenerate_note_studio_endpoint(
        note_id: str,
        regenerate_in: NoteStudioRegenerateRequest = Body(...),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.update")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.update")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.update",
                headers={"Retry-After": str(meta.get("retry_after", 60))},
            )

        studio_state = await _studio_service.NotesStudioService(db=db, user_id=current_user.id).regenerate_note_markdown(
            note_id=note_id,
            expected_version=regenerate_in.expected_version,
            current_markdown=regenerate_in.current_markdown,
        )
        studio_state["note"] = _attach_keywords_inline(db, studio_state["note"])
        studio_state["note"] = _attach_folders_inline(db, studio_state["note"])
        record_note_updated(
            user_id=current_user.id,
            note=studio_state["note"],
            route=f"/api/v1/notes/{note_id}/studio/regenerate",
            action="regenerate",
            patch={"regenerated": True},
        )
        return studio_state
    except NOTES_SYNC_EXCEPTIONS as e:
        raise notes_sync_http_error(e) from e
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note studio")


@router.post(
    "/{note_id}/studio/diagrams",
    response_model=NoteStudioDiagramResponse,
    summary="Store a Notes Studio diagram manifest",
    tags=["notes"],
    responses={status.HTTP_404_NOT_FOUND: {"model": DetailResponse}},
)
async def update_note_studio_diagram_endpoint(
        note_id: str,
        diagram_in: NoteStudioDiagramRequest,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.update")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.update")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.update",
                headers={"Retry-After": str(meta.get("retry_after", 60))},
            )

        studio_state = await _studio_service.NotesStudioService(db=db, user_id=current_user.id).update_diagram_manifest(
            note_id=note_id,
            diagram_type=diagram_in.diagram_type,
            source_section_ids=diagram_in.source_section_ids,
            provider=diagram_in.provider,
            model=diagram_in.model,
        )
        studio_state["note"] = _attach_keywords_inline(db, studio_state["note"])
        studio_state["note"] = _attach_folders_inline(db, studio_state["note"])
        return studio_state
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note studio")


@router.get(
    "/{note_id}",
    response_model=NoteResponse,
    summary="Get a specific note by ID",
    dependencies=[Depends(require_expected_user)],
    tags=["notes"],
    responses={status.HTTP_404_NOT_FOUND: {"model": DetailResponse}}
)
async def get_note(
        note_id: str,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.get")),
):
    logger.debug("notes_read_requested")
    try:  # Added try block here to catch DB errors during fetch
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.get")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for notes.get",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        note_data = db.get_note_by_id(note_id=note_id, include_studio_summary=True)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:  # Catch DB errors from get_note_by_id
        handle_db_errors(e, "note")  # This will reraise appropriately

    if not note_data:
        logger.warning("notes_read_missing")
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found")

    # If note_data is found, it's a dict from the DB. Pydantic will validate it on return.
    # No need for an explicit try-except for Pydantic here, FastAPI handles it.
    note_data = _attach_keywords_inline(db, note_data)
    note_data = _attach_folders_inline(db, note_data)
    return note_data


@router.post(
    "/{note_id}/attachments",
    response_model=NoteAttachmentResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_expected_user_if_present)],
    summary="Upload an attachment for a note",
    tags=["notes"],
)
async def upload_note_attachment(
        note_id: str,
        file: UploadFile = File(...),
        dataset_id: str | None = Query(default=None),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.attachments.upload")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.attachments.upload")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.attachments.upload",
                headers={"Retry-After": str(meta.get("retry_after", 60))}
            )
        _ensure_note_exists_or_404(db, note_id)
        file_name = file.filename
        if not file_name:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Attachment filename is required")
        safe_file_name = _sanitize_attachment_file_name(file_name)
        coordinator = _active_notes_attachment_coordinator(db, current_user)
        ready: ReadyAttachmentDataset | None = None
        original_file_name = safe_file_name
        active_content_type: str | None = None
        attachment_max_bytes = note_attachment_max_bytes(
            coordinator.service.settings if coordinator is not None else None,
            default=_NOTES_ATTACHMENT_MAX_BYTES,
        )
        if coordinator is not None:
            _context_coordinator, ready = _require_attachment_context(
                db,
                current_user,
                dataset_id=dataset_id,
                writable=True,
            )
            try:
                original_file_name = validate_note_attachment_original_file_name(file_name)
                active_content_type = validate_note_attachment_content_type(
                    file.content_type
                    or mimetypes.guess_type(safe_file_name)[0]
                    or "application/octet-stream"
                )
            except NoteAttachmentPolicyError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=str(exc),
                ) from exc
        else:
            attachment_dir = _get_note_attachments_dir(current_user.id, note_id, create=True)
            target = await _store_legacy_attachment(
                file, attachment_dir, safe_file_name, file_name, attachment_max_bytes, dataset_id,
            )
            logger.info("User {} uploaded attachment '{}' for note '{}'", current_user.id, target.name, note_id)
            return _to_attachment_response(note_id, target)
        payload = await file.read(attachment_max_bytes + 1)
        if len(payload) == 0:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Attachment file is empty")
        if len(payload) > attachment_max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Attachment exceeds maximum size of {attachment_max_bytes} bytes",
            )
        if coordinator is not None:
            if ready is None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail={
                        "error_code": "notes_attachment_dataset_unavailable",
                        "message": "The canonical Notes attachment dataset is unavailable.",
                    },
                )
            if active_content_type is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Attachment content type is required",
                )
            try:
                active_content_type = validate_note_attachment_upload_content(
                    file_name=safe_file_name,
                    declared_content_type=active_content_type,
                    payload=payload,
                )
            except NoteAttachmentPolicyError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=str(exc),
                ) from exc
            request_key = _optional_attachment_idempotency_key(
                idempotency_key
            )
            content_type = active_content_type
            payload_hash = "sha256:" + hashlib.sha256(payload).hexdigest()
            if idempotency_key is not None:
                replay = coordinator.replay_by_idempotency_key(
                    owner_id=str(current_user.id),
                    dataset_id=ready.dataset.dataset_id,
                    idempotency_key=request_key,
                )
                if replay is not None:
                    replay_payload = replay.envelope.payload
                    if (
                        replay.envelope.operation != "upsert"
                        or replay.envelope.parent_id != note_id
                        or replay_payload.get("original_file_name")
                        != original_file_name
                        or replay_payload.get("content_type") != content_type
                        or replay_payload.get("size_bytes") != len(payload)
                        or replay_payload.get("blob_hash") != payload_hash
                    ):
                        raise HTTPException(
                            status_code=status.HTTP_409_CONFLICT,
                            detail="Idempotency-Key was reused with different content",
                        )
                    return _canonical_to_legacy_attachment_response(
                        replay.attachment
                    )
            attachment_id = str(uuid4())
            chunk_size = min(
                len(payload),
                coordinator.service.settings.max_chunk_bytes,
            )
            chunk_count = (len(payload) + chunk_size - 1) // chunk_size
            session = None
            try:
                session = coordinator.service.create_blob_upload_session(
                    user_id=str(current_user.id),
                    dataset_id=ready.dataset.dataset_id,
                    device_id=None,
                    domain="attachment.ref",
                    entity_id=attachment_id,
                    attachment_id=attachment_id,
                    content_type=content_type,
                    size_bytes=len(payload),
                    payload_hash=payload_hash,
                    chunk_size=chunk_size,
                    chunk_count=chunk_count,
                    idempotency_key=(
                        "notes-api:"
                        + hashlib.sha256(request_key.encode("utf-8")).hexdigest()
                    ),
                    metadata={
                        "notes_attachment_intent": {
                            "intent": "create",
                            "note_id": note_id,
                            "attachment_id": attachment_id,
                            "file_name": safe_file_name,
                        }
                    },
                )
                for chunk_index in range(chunk_count):
                    offset = chunk_index * chunk_size
                    chunk = payload[offset : offset + chunk_size]
                    coordinator.service.upload_blob_chunk(
                        user_id=str(current_user.id),
                        dataset_id=ready.dataset.dataset_id,
                        upload_id=session.upload_id,
                        chunk_index=chunk_index,
                        offset_bytes=offset,
                        chunk_payload=chunk,
                        chunk_hash="sha256:" + hashlib.sha256(chunk).hexdigest(),
                    )
                coordinator.service.complete_blob_upload(
                    user_id=str(current_user.id),
                    dataset_id=ready.dataset.dataset_id,
                    upload_id=session.upload_id,
                )
                now = coordinator.service.clock() or datetime.now(timezone.utc).isoformat()
                result = coordinator.capture(
                    NotesAttachmentMutationPlan(
                        owner_id=str(current_user.id),
                        dataset_id=ready.dataset.dataset_id,
                        operation="upsert",
                        attachment_id=attachment_id,
                        payload={
                            "attachment_id": attachment_id,
                            "parent_domain": "notes.note",
                            "parent_object_id": note_id,
                            "file_name": safe_file_name,
                            "original_file_name": original_file_name,
                            "content_type": content_type,
                            "size_bytes": len(payload),
                            "blob_hash": payload_hash,
                            "created_at": now,
                            "last_modified": now,
                            "created_by": "server-origin",
                        },
                        idempotency_key=request_key,
                        source="notes-api-compat-upload",
                        require_available_blob=True,
                        allocate_unique_file_name=True,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - mapped to a stable public error.
                # Release the session before surfacing the failure. Without this the
                # sequence had no compensation at all: sessions are capped at
                # max_active_blob_uploads, and the upload_id is minted server-side and
                # never returned to the client, so the cancel endpoint could not reach
                # an orphan. Eight transient failures -- a flaky network on one large
                # attachment suffices -- permanently disabled attachment upload for
                # that user, through this endpoint and the sync API alike, with no
                # self-service recovery, each orphan also holding reserved_quota_bytes.
                if session is not None:
                    try:
                        coordinator.service.cancel_blob_upload(
                            user_id=str(current_user.id),
                            dataset_id=ready.dataset.dataset_id,
                            upload_id=session.upload_id,
                        )
                    except Exception:  # noqa: BLE001 - compensation must not mask exc.
                        logger.bind(
                            operation="notes_attachment_upload_compensation",
                            dataset_id=ready.dataset.dataset_id,
                            upload_id=session.upload_id,
                        ).warning(
                            "Failed to release blob upload session after upload error"
                        )
                raise _notes_attachment_http_error(exc) from exc
            return _canonical_to_legacy_attachment_response(result.attachment)

    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note attachment")
    finally:
        try:
            with CancelScope(shield=True):
                await file.close()
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            pass


@router.get(
    "/{note_id}/attachments",
    response_model=NoteAttachmentsListResponse,
    dependencies=[Depends(require_expected_user_if_present)],
    summary="List attachments for a note",
    tags=["notes"],
)
async def list_note_attachments(
        note_id: str,
        dataset_id: str | None = Query(default=None),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.attachments.list")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.attachments.list")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.attachments.list",
                headers={"Retry-After": str(meta.get("retry_after", 60))}
            )
        _ensure_note_exists_or_404(db, note_id)
        coordinator = _active_notes_attachment_coordinator(db, current_user)
        if coordinator is not None:
            _context_coordinator, ready = _require_attachment_context(
                db,
                current_user,
                dataset_id=dataset_id,
                writable=False,
            )
            canonical_attachments: list[NoteAttachment] = []
            after_attachment_id: str | None = None
            while len(canonical_attachments) <= _NOTES_ATTACHMENT_COMPATIBILITY_LIST_LIMIT:
                page = db.note_attachment_store.list_page(
                    ready.dataset.dataset_id,
                    note_id,
                    after_attachment_id=after_attachment_id,
                    limit=min(
                        200,
                        _NOTES_ATTACHMENT_COMPATIBILITY_LIST_LIMIT + 1 - len(canonical_attachments),
                    ),
                    state="live",
                )
                canonical_attachments.extend(page)
                if len(page) < 200:
                    break
                after_attachment_id = page[-1].attachment_id
            if len(canonical_attachments) > _NOTES_ATTACHMENT_COMPATIBILITY_LIST_LIMIT:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail={
                        "error_code": "notes_attachment_list_requires_pagination",
                        "message": "Use the canonical attachment list endpoint.",
                    },
                )
            return {
                "note_id": note_id,
                "attachments": [_canonical_to_legacy_attachment_response(item) for item in canonical_attachments],
                "count": len(canonical_attachments),
            }
        _reject_inactive_attachment_dataset(dataset_id)
        attachment_dir = _get_note_attachments_dir(current_user.id, note_id, create=False)
        if not attachment_dir.exists():
            return {"note_id": note_id, "attachments": [], "count": 0}
        attachments: list[dict[str, Any]] = []
        for item in sorted(attachment_dir.iterdir(), key=lambda p: p.name.lower()):
            if not item.is_file() or not legacy_attachment_is_payload_name(item):
                continue
            attachments.append(_to_attachment_response(note_id, item))
        return {
            "note_id": note_id,
            "attachments": attachments,
            "count": len(attachments),
        }
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note attachment")


@router.get(
    "/{note_id}/attachments/canonical",
    response_model=NotesAttachmentPage,
    dependencies=[Depends(require_expected_user_if_present)],
    summary="List canonical attachments for a note",
    tags=["notes"],
)
async def list_canonical_note_attachments(
    note_id: str,
    dataset_id: str | None = Query(default=None),
    state_filter: Literal["live", "tombstoned", "all"] = Query(
        default="live",
        alias="state",
    ),
    cursor: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
    _: None = Depends(rbac_rate_limit("notes.attachments.list")),
) -> NotesAttachmentPage:
    """List one owner-bound keyset page of canonical note attachments."""

    _ensure_note_exists_or_404(db, note_id)
    coordinator, ready = _require_attachment_context(
        db,
        current_user,
        dataset_id=dataset_id,
        writable=False,
    )
    after_attachment_id = _decode_attachment_cursor(
        cursor,
        owner_id=str(current_user.id),
        dataset_id=ready.dataset.dataset_id,
        note_id=note_id,
        state_filter=state_filter,
    )
    try:
        page = db.note_attachment_store.list_page(
            ready.dataset.dataset_id,
            note_id,
            after_attachment_id=after_attachment_id,
            limit=limit,
            state=state_filter,
        )
        has_more = False
        if len(page) == limit:
            has_more = bool(
                db.note_attachment_store.list_page(
                    ready.dataset.dataset_id,
                    note_id,
                    after_attachment_id=page[-1].attachment_id,
                    limit=1,
                    state=state_filter,
                )
            )
    except (CharactersRAGDBError, InputError, ValueError) as exc:
        raise _notes_attachment_http_error(exc) from exc
    next_cursor = (
        _encode_attachment_cursor(
            owner_id=str(current_user.id),
            dataset_id=ready.dataset.dataset_id,
            note_id=note_id,
            state_filter=state_filter,
            after_attachment_id=page[-1].attachment_id,
        )
        if has_more
        else None
    )
    availability_by_hash = coordinator.service.store.list_blob_availability_by_hashes(
        ready.dataset.dataset_id,
        [item.blob_hash for item in page],
        owner_user_id=str(current_user.id),
    )
    return NotesAttachmentPage(
        items=[
            _attachment_item(
                coordinator.service,
                item,
                availability_by_hash=availability_by_hash,
            )
            for item in page
        ],
        next_cursor=next_cursor,
        has_more=has_more,
    )


@router.post(
    "/{note_id}/attachments/from-upload",
    response_model=NotesAttachmentMutationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Attach a completed canonical upload to a note",
    tags=["notes"],
)
async def create_note_attachment_from_upload(
    note_id: str,
    request: NotesAttachmentFromUploadRequest,
    response: Response,
    dataset_id: str | None = Query(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    if_match: str | None = Header(default=None, alias="If-Match"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
    _: None = Depends(rbac_rate_limit("notes.attachments.upload")),
) -> NotesAttachmentMutationResponse:
    """Attach one completed, intent-bound upload to a canonical note."""

    _ensure_note_exists_or_404(db, note_id)
    key = _require_attachment_idempotency_key(idempotency_key)
    coordinator, ready = _require_attachment_context(
        db,
        current_user,
        dataset_id=dataset_id,
        writable=True,
    )
    service = coordinator.service
    try:
        session = service.get_blob_upload_session(
            user_id=str(current_user.id),
            dataset_id=ready.dataset.dataset_id,
            upload_id=request.upload_id,
        )
        binding = session.metadata.get("_notes_attachment_binding")
        if not isinstance(binding, Mapping):
            raise SyncStoreError("Notes attachment upload intent does not match")
        intent = binding.get("intent")
        attachment_id = str(binding.get("attachment_id") or "")
        if binding.get("note_id") != note_id or intent not in {"create", "replace"}:
            raise SyncStoreError("Notes attachment upload intent does not match")
        replay = coordinator.replay_by_idempotency_key(
            owner_id=str(current_user.id),
            dataset_id=ready.dataset.dataset_id,
            idempotency_key=key,
        )
        if replay is not None:
            if intent == "create" and if_match is not None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="If-Match is forbidden for attachment create",
                )
            if intent == "replace":
                _require_replay_if_match(if_match, replay)
            if (
                replay.envelope.object_id != attachment_id
                or replay.envelope.parent_id != note_id
                or replay.envelope.operation != "upsert"
                or replay.envelope.payload.get("blob_hash") != session.payload_hash
            ):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Idempotency-Key was reused with different content",
                )
            body = _attachment_mutation_response(service, replay)
            response.headers["ETag"] = body.etag
            return body
        _upload_session, blob = service.require_completed_notes_attachment_upload(
            user_id=str(current_user.id),
            dataset_id=ready.dataset.dataset_id,
            upload_id=request.upload_id,
            note_id=note_id,
            attachment_id=attachment_id,
        )
        now = service.clock() or datetime.now(timezone.utc).isoformat()
        if intent == "create":
            if if_match is not None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="If-Match is forbidden for attachment create",
                )
            payload = {
                "attachment_id": attachment_id,
                "parent_domain": "notes.note",
                "parent_object_id": note_id,
                "file_name": binding.get("file_name"),
                "original_file_name": binding.get("original_file_name"),
                "content_type": session.content_type,
                "size_bytes": session.size_bytes,
                "blob_hash": session.payload_hash,
                "created_at": now,
                "last_modified": now,
                "created_by": "server-origin",
            }
            plan = NotesAttachmentMutationPlan(
                owner_id=str(current_user.id),
                dataset_id=ready.dataset.dataset_id,
                operation="upsert",
                attachment_id=attachment_id,
                payload=payload,
                idempotency_key=key,
                source="notes-api-from-upload",
                require_available_blob=True,
                allocate_unique_file_name=True,
            )
        else:
            attachment = _require_attachment_record(
                db,
                dataset_id=ready.dataset.dataset_id,
                note_id=note_id,
                attachment_id=attachment_id,
                include_tombstone=False,
            )
            _require_attachment_if_match(if_match, attachment)
            head = _attachment_current_head(service, attachment)
            intent_metadata = session.metadata.get("notes_attachment_intent")
            expected_base = (
                intent_metadata.get("base_server_cursor"),
                intent_metadata.get("base_object_revision"),
                intent_metadata.get("base_object_hash"),
            ) if isinstance(intent_metadata, Mapping) else (None, None, None)
            if expected_base != (
                head.server_cursor,
                head.object_revision,
                head.payload_hash,
            ):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Attachment replacement base is stale",
                )
            plan = NotesAttachmentMutationPlan(
                owner_id=str(current_user.id),
                dataset_id=ready.dataset.dataset_id,
                operation="upsert",
                attachment_id=attachment_id,
                payload=_attachment_payload_from_record(
                    attachment,
                    last_modified=now,
                    blob_hash=blob.payload_hash,
                    content_type=blob.content_type,
                    size_bytes=blob.size_bytes,
                ),
                idempotency_key=key,
                source="notes-api-from-upload",
                base_server_cursor=head.server_cursor,
                base_object_revision=head.object_revision,
                base_object_hash=head.payload_hash,
                require_available_blob=True,
            )
        result = coordinator.capture(plan)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - all core failures receive a safe map.
        raise _notes_attachment_http_error(exc) from exc
    body = _attachment_mutation_response(service, result)
    response.headers["ETag"] = body.etag
    return body


@router.get(
    "/{note_id}/attachments/by-id/{attachment_id}/content",
    summary="Download canonical attachment content",
    tags=["notes"],
)
async def download_canonical_note_attachment(
    note_id: str,
    attachment_id: str,
    dataset_id: str | None = Query(default=None),
    range_header: str | None = Header(default=None, alias="Range"),
    if_none_match: str | None = Header(default=None, alias="If-None-Match"),
    if_range: str | None = Header(default=None, alias="If-Range"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
    _: None = Depends(rbac_rate_limit("notes.attachments.get")),
) -> Response:
    """Stream verified canonical attachment bytes with range semantics."""

    coordinator, ready = _require_attachment_context(
        db,
        current_user,
        dataset_id=dataset_id,
        writable=False,
    )
    if coordinator.resolve_mutation_ready(
        owner_id=str(current_user.id),
        dataset_id=ready.dataset.dataset_id,
    ) is None:
        raise HTTPException(status_code=404, detail="Attachment not found")
    attachment = _require_attachment_record(
        db,
        dataset_id=ready.dataset.dataset_id,
        note_id=note_id,
        attachment_id=attachment_id,
        include_tombstone=False,
    )
    service = coordinator.service
    etag = format_notes_attachment_etag(
        attachment.attachment_id,
        attachment.version,
        attachment.object_hash,
    )
    binding = service.store.get_attachment_revision_binding(
        ready.dataset.dataset_id,
        attachment.attachment_id,
        attachment.version,
        owner_user_id=str(current_user.id),
    )
    blob = service.store.get_blob_object(
        ready.dataset.dataset_id,
        payload_hash=attachment.blob_hash,
        owner_user_id=str(current_user.id),
    )
    if (
        binding is None
        or binding.resolved_blob_id is None
        or binding.retention_released_at is not None
        or binding.blob_hash != attachment.blob_hash
        or binding.size_bytes != attachment.size_bytes
        or blob is None
        or blob.blob_id != binding.resolved_blob_id
        or blob.status != "available"
        or blob.size_bytes != attachment.size_bytes
        or blob.content_type != attachment.content_type
        or service.blob_store is None
    ):
        raise HTTPException(status_code=404, detail="Attachment not found")
    try:
        service._validate_blob_storage_metadata(blob_store=service.blob_store, blob=blob)
    except SyncStoreError as exc:
        raise HTTPException(status_code=404, detail="Attachment not found") from exc
    if if_none_match is not None:
        try:
            parse_notes_attachment_if_match(if_none_match)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if hmac.compare_digest(if_none_match, etag):
            return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers={"ETag": etag})
    start = 0
    end = attachment.size_bytes - 1
    partial = range_header is not None
    if if_range is not None:
        try:
            parse_notes_attachment_if_match(if_range)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        partial = partial and hmac.compare_digest(if_range, etag)
    if partial and range_header is not None:
        start, end = _parse_attachment_range(range_header, attachment.size_bytes)
    content_length = end - start + 1
    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(content_length if partial else attachment.size_bytes),
        "ETag": etag,
        "Content-Disposition": (
            "inline; filename*=UTF-8''"
            + quote(attachment.original_file_name, safe="")
        ),
    }
    if partial:
        headers["Content-Range"] = f"bytes {start}-{end}/{attachment.size_bytes}"
    iterator = service.blob_store.iter_blob(
        blob.storage_key,
        offset=start if partial else 0,
        size=content_length if partial else None,
        chunk_size=service.settings.max_chunk_bytes,
    )
    return StreamingResponse(
        iterator,
        status_code=(
            status.HTTP_206_PARTIAL_CONTENT if partial else status.HTTP_200_OK
        ),
        media_type=attachment.content_type,
        headers=headers,
    )


@router.get(
    "/{note_id}/attachments/by-id/{attachment_id}",
    response_model=NotesAttachmentItem,
    summary="Get canonical attachment metadata",
    tags=["notes"],
)
async def get_canonical_note_attachment(
    note_id: str,
    attachment_id: str,
    response: Response,
    dataset_id: str | None = Query(default=None),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
    _: None = Depends(rbac_rate_limit("notes.attachments.get")),
) -> NotesAttachmentItem:
    """Return canonical metadata for one stable attachment identity."""

    coordinator, ready = _require_attachment_context(
        db,
        current_user,
        dataset_id=dataset_id,
        writable=False,
    )
    attachment = _require_attachment_record(
        db,
        dataset_id=ready.dataset.dataset_id,
        note_id=note_id,
        attachment_id=attachment_id,
        include_tombstone=True,
    )
    body = _attachment_item(coordinator.service, attachment)
    response.headers["ETag"] = body.etag
    return body


@router.patch(
    "/{note_id}/attachments/by-id/{attachment_id}",
    response_model=NotesAttachmentMutationResponse,
    summary="Rename a canonical attachment",
    tags=["notes"],
)
async def rename_canonical_note_attachment(
    note_id: str,
    attachment_id: str,
    request: NotesAttachmentRenameRequest,
    response: Response,
    dataset_id: str | None = Query(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    if_match: str | None = Header(default=None, alias="If-Match"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
    _: None = Depends(rbac_rate_limit("notes.attachments.upload")),
) -> NotesAttachmentMutationResponse:
    """Rename one canonical attachment under optimistic concurrency."""

    key = _require_attachment_idempotency_key(idempotency_key)
    coordinator, ready = _require_attachment_context(
        db,
        current_user,
        dataset_id=dataset_id,
        writable=True,
    )
    replay = coordinator.replay_by_idempotency_key(
        owner_id=str(current_user.id),
        dataset_id=ready.dataset.dataset_id,
        idempotency_key=key,
    )
    if replay is not None:
        _require_replay_if_match(if_match, replay)
        if (
            replay.envelope.object_id != attachment_id
            or replay.envelope.operation != "upsert"
            or replay.envelope.routing_metadata.get("restore_intent") is True
            or replay.envelope.payload.get("file_name") != request.file_name
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Idempotency-Key was reused with different content",
            )
        body = _attachment_mutation_response(coordinator.service, replay)
        response.headers["ETag"] = body.etag
        return body
    attachment = _require_attachment_record(
        db,
        dataset_id=ready.dataset.dataset_id,
        note_id=note_id,
        attachment_id=attachment_id,
        include_tombstone=False,
    )
    _require_attachment_if_match(if_match, attachment)
    head = _attachment_current_head(coordinator.service, attachment)
    try:
        result = coordinator.capture(
            NotesAttachmentMutationPlan(
                owner_id=str(current_user.id),
                dataset_id=ready.dataset.dataset_id,
                operation="upsert",
                attachment_id=attachment_id,
                payload=_attachment_payload_from_record(
                    attachment,
                    file_name=request.file_name,
                    last_modified=(
                        coordinator.service.clock()
                        or datetime.now(timezone.utc).isoformat()
                    ),
                ),
                idempotency_key=key,
                source="notes-api-rename",
                base_server_cursor=head.server_cursor,
                base_object_revision=head.object_revision,
                base_object_hash=head.payload_hash,
                require_available_blob=True,
            )
        )
    except Exception as exc:  # noqa: BLE001 - all core failures receive a safe map.
        raise _notes_attachment_http_error(exc) from exc
    body = _attachment_mutation_response(coordinator.service, result)
    response.headers["ETag"] = body.etag
    return body


@router.delete(
    "/{note_id}/attachments/by-id/{attachment_id}",
    response_model=NotesAttachmentMutationResponse,
    summary="Tombstone a canonical attachment",
    tags=["notes"],
)
async def tombstone_canonical_note_attachment(
    note_id: str,
    attachment_id: str,
    response: Response,
    request: NotesAttachmentReasonRequest | None = Body(default=None),
    dataset_id: str | None = Query(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    if_match: str | None = Header(default=None, alias="If-Match"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
    _: None = Depends(rbac_rate_limit("notes.attachments.delete")),
) -> NotesAttachmentMutationResponse:
    """Tombstone one canonical attachment under optimistic concurrency."""

    key = _require_attachment_idempotency_key(idempotency_key)
    coordinator, ready = _require_attachment_context(
        db,
        current_user,
        dataset_id=dataset_id,
        writable=True,
    )
    replay = coordinator.replay_by_idempotency_key(
        owner_id=str(current_user.id),
        dataset_id=ready.dataset.dataset_id,
        idempotency_key=key,
    )
    if replay is not None:
        _require_replay_if_match(if_match, replay)
        replay_reason = replay.envelope.payload.get("reason")
        if (
            replay.envelope.object_id != attachment_id
            or replay.envelope.operation != "tombstone"
            or replay_reason != (request.reason if request else None)
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Idempotency-Key was reused with different content",
            )
        body = _attachment_mutation_response(coordinator.service, replay)
        response.headers["ETag"] = body.etag
        return body
    attachment = _require_attachment_record(
        db,
        dataset_id=ready.dataset.dataset_id,
        note_id=note_id,
        attachment_id=attachment_id,
        include_tombstone=True,
    )
    _require_attachment_if_match(if_match, attachment)
    if attachment.deleted:
        raise HTTPException(status_code=409, detail="Attachment is already tombstoned")
    head = _attachment_current_head(coordinator.service, attachment)
    now = coordinator.service.clock() or datetime.now(timezone.utc).isoformat()
    payload = _attachment_payload_from_record(attachment, last_modified=now)
    payload.update({"deleted_at": now, "reason": request.reason if request else None})
    try:
        result = coordinator.capture(
            NotesAttachmentMutationPlan(
                owner_id=str(current_user.id),
                dataset_id=ready.dataset.dataset_id,
                operation="tombstone",
                attachment_id=attachment_id,
                payload=payload,
                idempotency_key=key,
                source="notes-api-delete",
                base_server_cursor=head.server_cursor,
                base_object_revision=head.object_revision,
                base_object_hash=head.payload_hash,
            )
        )
    except Exception as exc:  # noqa: BLE001 - all core failures receive a safe map.
        raise _notes_attachment_http_error(exc) from exc
    body = _attachment_mutation_response(coordinator.service, result)
    response.headers["ETag"] = body.etag
    return body


@router.post(
    "/{note_id}/attachments/by-id/{attachment_id}/restore",
    response_model=NotesAttachmentMutationResponse,
    summary="Restore a canonical attachment tombstone",
    tags=["notes"],
)
async def restore_canonical_note_attachment(
    note_id: str,
    attachment_id: str,
    response: Response,
    request: NotesAttachmentReasonRequest | None = Body(default=None),
    dataset_id: str | None = Query(default=None),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    if_match: str | None = Header(default=None, alias="If-Match"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
    _: None = Depends(rbac_rate_limit("notes.attachments.upload")),
) -> NotesAttachmentMutationResponse:
    """Restore one canonical attachment under optimistic concurrency."""

    key = _require_attachment_idempotency_key(idempotency_key)
    coordinator, ready = _require_attachment_context(
        db,
        current_user,
        dataset_id=dataset_id,
        writable=True,
    )
    replay = coordinator.replay_by_idempotency_key(
        owner_id=str(current_user.id),
        dataset_id=ready.dataset.dataset_id,
        idempotency_key=key,
    )
    if replay is not None:
        _require_replay_if_match(if_match, replay)
        if (
            replay.envelope.object_id != attachment_id
            or replay.envelope.operation != "upsert"
            or replay.envelope.routing_metadata.get("restore_intent") is not True
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Idempotency-Key was reused with different content",
            )
        body = _attachment_mutation_response(coordinator.service, replay)
        response.headers["ETag"] = body.etag
        return body
    del request
    attachment = _require_attachment_record(
        db,
        dataset_id=ready.dataset.dataset_id,
        note_id=note_id,
        attachment_id=attachment_id,
        include_tombstone=True,
    )
    _require_attachment_if_match(if_match, attachment)
    if not attachment.deleted:
        raise HTTPException(status_code=409, detail="Attachment is not tombstoned")
    head = _attachment_current_head(coordinator.service, attachment)
    try:
        result = coordinator.capture(
            NotesAttachmentMutationPlan(
                owner_id=str(current_user.id),
                dataset_id=ready.dataset.dataset_id,
                operation="upsert",
                attachment_id=attachment_id,
                payload=_attachment_payload_from_record(
                    attachment,
                    last_modified=(
                        coordinator.service.clock()
                        or datetime.now(timezone.utc).isoformat()
                    ),
                ),
                idempotency_key=key,
                source="notes-api-restore",
                base_server_cursor=head.server_cursor,
                base_object_revision=head.object_revision,
                base_object_hash=head.payload_hash,
                routing_metadata={"restore_intent": True},
                require_available_blob=True,
            )
        )
    except Exception as exc:  # noqa: BLE001 - all core failures receive a safe map.
        raise _notes_attachment_http_error(exc) from exc
    body = _attachment_mutation_response(coordinator.service, result)
    response.headers["ETag"] = body.etag
    return body


@router.get(
    "/{note_id}/attachments/{file_name}",
    response_class=FileResponse,
    responses={
        200: {
            "description": "Raw note attachment file.",
            "content": {"application/octet-stream": {}},
        },
    },
    summary="Download an attachment for a note",
    tags=["notes"],
)
async def download_note_attachment(
        note_id: str,
        file_name: str,
        dataset_id: str | None = Query(default=None),
        range_header: str | None = Header(default=None, alias="Range"),
        if_none_match: str | None = Header(default=None, alias="If-None-Match"),
        if_range: str | None = Header(default=None, alias="If-Range"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.attachments.get")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.attachments.get")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.attachments.get",
                headers={"Retry-After": str(meta.get("retry_after", 60))}
            )
        _ensure_note_exists_or_404(db, note_id)
        safe_name = _sanitize_attachment_file_name(file_name)
        if safe_name != file_name:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid attachment filename")
        coordinator = _active_notes_attachment_coordinator(db, current_user)
        if coordinator is not None:
            _context_coordinator, ready = _require_attachment_context(
                db,
                current_user,
                dataset_id=dataset_id,
                writable=False,
            )
            attachment = db.note_attachment_store.get_live_by_name(
                ready.dataset.dataset_id,
                note_id,
                safe_name,
            )
            if attachment is None:
                raise HTTPException(status_code=404, detail="Attachment not found")
            return await download_canonical_note_attachment(
                note_id=note_id,
                attachment_id=attachment.attachment_id,
                dataset_id=ready.dataset.dataset_id,
                range_header=range_header,
                if_none_match=if_none_match,
                if_range=if_range,
                db=db,
                current_user=current_user,
                _=None,
            )
        _reject_inactive_attachment_dataset(dataset_id)
        attachment_dir = _get_note_attachments_dir(current_user.id, note_id, create=False)
        file_path = (attachment_dir / safe_name).resolve()
        try:
            file_path.relative_to(attachment_dir)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid attachment path") from exc
        if not file_path.is_file() or not legacy_attachment_is_payload_name(file_path):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Attachment not found")

        metadata = _read_attachment_metadata(file_path)
        content_type = metadata.get("content_type") or mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
        download_name = str(metadata.get("original_file_name") or file_path.name)
        return FileResponse(
            path=str(file_path),
            filename=download_name,
            media_type=content_type,
            content_disposition_type="inline",
        )
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note attachment")


@router.delete(
    "/{note_id}/attachments/{file_name}",
    response_model=DetailResponse,
    summary="Delete an attachment from a note",
    tags=["notes"],
)
async def delete_note_attachment(
        note_id: str,
        file_name: str,
        dataset_id: str | None = Query(default=None),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.attachments.delete")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.attachments.delete")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.attachments.delete",
                headers={"Retry-After": str(meta.get("retry_after", 60))}
            )
        _ensure_note_exists_or_404(db, note_id)
        safe_name = _sanitize_attachment_file_name(file_name)
        if safe_name != file_name:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid attachment filename")
        coordinator = _active_notes_attachment_coordinator(db, current_user)
        if coordinator is not None:
            _context_coordinator, ready = _require_attachment_context(
                db,
                current_user,
                dataset_id=dataset_id,
                writable=True,
            )
            key = _optional_attachment_idempotency_key(idempotency_key)
            if idempotency_key is not None:
                replay = coordinator.replay_by_idempotency_key(
                    owner_id=str(current_user.id),
                    dataset_id=ready.dataset.dataset_id,
                    idempotency_key=key,
                )
                if replay is not None:
                    if (
                        replay.envelope.operation != "tombstone"
                        or replay.envelope.parent_id != note_id
                        or replay.envelope.payload.get("file_name") != safe_name
                    ):
                        raise HTTPException(
                            status_code=status.HTTP_409_CONFLICT,
                            detail="Idempotency-Key was reused with different content",
                        )
                    return DetailResponse(detail="Attachment deleted")
            attachment = db.note_attachment_store.get_live_by_name(
                ready.dataset.dataset_id,
                note_id,
                safe_name,
            )
            if attachment is None:
                return DetailResponse(detail="Attachment deleted")
            await tombstone_canonical_note_attachment(
                note_id=note_id,
                attachment_id=attachment.attachment_id,
                response=Response(),
                request=None,
                dataset_id=ready.dataset.dataset_id,
                idempotency_key=key,
                if_match=format_notes_attachment_etag(
                    attachment.attachment_id,
                    attachment.version,
                    attachment.object_hash,
                ),
                db=db,
                current_user=current_user,
                _=None,
            )
            return DetailResponse(detail="Attachment deleted")
        _reject_inactive_attachment_dataset(dataset_id)
        attachment_dir = _get_note_attachments_dir(current_user.id, note_id, create=False)
        file_path = (attachment_dir / safe_name).resolve()
        try:
            file_path.relative_to(attachment_dir)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid attachment path") from exc
        if not file_path.is_file() or not legacy_attachment_is_payload_name(file_path):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Attachment not found")

        metadata_path = _attachment_metadata_path(file_path).resolve(strict=False)
        try:
            metadata_path.relative_to(attachment_dir)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid attachment metadata path") from exc
        if metadata_path.exists() and legacy_attachment_has_ambiguous_sidecar(file_path):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Ambiguous historical attachment metadata prevents deletion",
            )
        file_path.unlink(missing_ok=False)
        if metadata_path.exists():
            metadata_path.unlink(missing_ok=True)
        logger.info("User {} deleted attachment '{}' for note '{}'", current_user.id, safe_name, note_id)
        return DetailResponse(detail="Attachment deleted")
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note attachment")


async def _list_keywords_impl(
        *,
        db: CharactersRAGDB,
        limit: int,
        offset: int,
        include_note_counts: bool,
        rate_limiter: RateLimiter,
        current_user: User,
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "keywords.list")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for keywords.list",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        logger.debug(f"User (DB client_id: {db.client_id}) listing keywords: limit={limit}, offset={offset}")
        keywords_data = db.list_keywords(limit=limit, offset=offset)
        if include_note_counts and keywords_data:
            keyword_ids: list[int] = []
            for row in keywords_data:
                try:
                    raw_id = row.get("id")
                    if raw_id is None:
                        continue
                    keyword_ids.append(int(raw_id))
                except (TypeError, ValueError, AttributeError):
                    continue
            counts = db.get_note_counts_for_keywords(keyword_ids)
            for row in keywords_data:
                try:
                    raw_id = row.get("id")
                    if raw_id is None:
                        continue
                    keyword_id = int(raw_id)
                except (TypeError, ValueError, AttributeError):
                    continue
                row["note_count"] = counts.get(keyword_id, 0)
        return keywords_data
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "keywords list")


async def _search_keywords_impl(
        *,
        query: str,
        db: CharactersRAGDB,
        limit: int,
        rate_limiter: RateLimiter,
        current_user: User,
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "keywords.search")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for keywords.search",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        logger.debug(f"User (DB client_id: {db.client_id}) searching keywords: query='{query}', limit={limit}")
        return db.search_keywords(search_term=query, limit=limit)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "keywords search")


@router.put(
    "/{note_id}",
    response_model=NoteResponse,
    summary="Update an existing note",
    dependencies=[Depends(require_expected_user)],
    tags=["notes"],
    responses={
        status.HTTP_404_NOT_FOUND: {"model": DetailResponse},
        status.HTTP_409_CONFLICT: {"model": DetailResponse}
    }
)
async def update_note(
        note_id: str,
        note_in: NoteUpdate,
        expected_version: int = Header(..., description="The expected version of the note for optimistic locking"),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        task_service: NotesTaskService = Depends(get_notes_task_service),
        _: None = Depends(rbac_rate_limit("notes.update")),
):
    _require_quick_note_workspace(db, note_in.research_workspace_id, current_user)
    product_guard = _quick_note_product_guard(db, note_in, note_id, idempotency_key)
    provenance = note_in.knowledge_provenance
    provenance_version = note_in.expected_provenance_version
    if provenance is not None and expected_version is None:
        raise HTTPException(status_code=400, detail="Knowledge provenance replacement requires expected-version")
    keywords_supplied = _field_supplied(note_in, "keywords")
    folders_supplied = _field_supplied(note_in, "folder_paths")
    conversation_supplied = _field_supplied(note_in, "conversation_id")
    message_supplied = _field_supplied(note_in, "message_id")
    kw_list = note_in.normalized_keywords if keywords_supplied else None
    folder_paths = note_in.normalized_folder_paths if folders_supplied else None
    raw_data = note_in.model_dump(exclude_unset=True)
    update_data: dict[str, Any] = {}
    if "title" in raw_data and raw_data["title"] is not None:
        update_data["title"] = raw_data["title"]
    if "content" in raw_data and raw_data["content"] is not None:
        update_data["content"] = raw_data["content"]
    if conversation_supplied:
        update_data["conversation_id"] = raw_data.get("conversation_id")
    if message_supplied:
        update_data["message_id"] = raw_data.get("message_id")
    if "title" in update_data and isinstance(update_data["title"], str):
        stripped_title = update_data["title"].strip()
        if not stripped_title:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                                detail="Title cannot be empty or whitespace.")
        update_data["title"] = stripped_title
    if not update_data and not keywords_supplied and not folders_supplied and provenance is None and product_guard is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No valid fields provided for update.")
    try:
        current_note: Optional[dict[str, Any]] = None

        def _get_current_note() -> dict[str, Any]:
            nonlocal current_note
            if current_note is None:
                current_note = db.get_note_by_id(note_id=note_id)
            if not current_note:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found")
            return current_note

        # Rate limit: notes.update
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.update")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for notes.update",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        sync_service = _active_notes_sync_service(current_user)
        coordinator = (
            NotesOrganizationCoordinator(
                service=sync_service,
                note_db=db,
                user_id=str(current_user.id),
            )
            if sync_service is not None and (keywords_supplied or folders_supplied or provenance is not None or product_guard is not None)
            else None
        )
        request_key = _organization_request_key(idempotency_key)
        request_fingerprint: str | None = None
        compound_note: dict[str, Any] | None = None
        compound_replayed = False
        if sync_service is None:
            request_fingerprint, compound_note = _replay_local_provenance(
                db,
                key=idempotency_key,
                operation="note.update",
                fields={"note_id": note_id, "expected_version": expected_version, "body": raw_data},
            )
            compound_replayed = compound_note is not None
        if coordinator is not None:
            request_fingerprint = compound_note_request_fingerprint(
                coordinator,
                operation="note.update",
                note_id=note_id,
                note_fields={**update_data, **_quick_note_request_fields(note_in)},
                keywords=(kw_list or []) if keywords_supplied else None,
                folder_paths=(folder_paths or []) if folders_supplied else None,
                expected_version=expected_version,
                provenance=provenance,
                expected_provenance_version=provenance_version,
            )
            replay = _replay_notes_organization_plan(
                coordinator,
                idempotency_key=idempotency_key,
                request_fingerprint=request_fingerprint,
                result_domain="notes.note",
                require_organization=keywords_supplied or folders_supplied,
            )
            if replay is not None:
                replayed = _capture_notes_organization_plan(
                    coordinator,
                    replay,
                    idempotency_key=request_key,
                    source="notes-api",
                    product_guard=product_guard,
                )
                if not isinstance(replayed, dict):
                    raise SyncStoreError("Compound note replay did not return a note")
                compound_note = replayed
                compound_replayed = True

        if compound_note is None and not update_data and (keywords_supplied or folders_supplied):
            current_note = _get_current_note()
            current_version = current_note.get("version")
            if current_version is not None and int(current_version) != int(expected_version):
                raise ConflictError(
                    f"Note ID {note_id} update failed: version mismatch (db has {current_version}, client expected {expected_version}).",
                    entity="notes",
                    entity_id=note_id,
                )
        if compound_note is None and (conversation_supplied or message_supplied):
            current_note = _get_current_note()
            current_conversation_id = current_note.get("conversation_id")
            effective_conversation_id = update_data.get("conversation_id") if conversation_supplied else current_conversation_id
            if message_supplied:
                effective_message_id = update_data.get("message_id")
            else:
                # Preserve the existing message_id so a conversation change is validated
                # against the current message linkage rather than silently clearing it.
                effective_message_id = current_note.get("message_id")
            validated_conversation_id, validated_message_id = _validate_note_links(
                db,
                effective_conversation_id,
                effective_message_id,
            )
            if conversation_supplied:
                update_data["conversation_id"] = validated_conversation_id
            if message_supplied:
                update_data["message_id"] = validated_message_id
        logger.info("notes_update_requested")
        # Topic monitoring (non-blocking) for updated fields
        try:
            mon = get_topic_monitoring_service()
            uid = getattr(db, 'client_id', None)
            src_id = str(note_id)
            if 'title' in update_data and update_data['title']:
                mon.schedule_evaluate_and_alert(
                    user_id=str(uid) if uid else None,
                    text=str(update_data['title']),
                    source="notes.update",
                    scope_type="user",
                    scope_id=str(uid) if uid else None,
                    source_id=src_id,
                )
            if 'content' in update_data and update_data['content']:
                mon.schedule_evaluate_and_alert(
                    user_id=str(uid) if uid else None,
                    text=str(update_data['content']),
                    source="notes.update",
                    scope_type="user",
                    scope_id=str(uid) if uid else None,
                    source_id=src_id,
                )
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            pass
        if compound_note is None and coordinator is not None:
            current_note = _get_current_note()
            current_version = current_note.get("version")
            if current_version is not None and int(current_version) != int(expected_version):
                raise ConflictError(
                    f"Note ID {note_id} update failed: version mismatch (db has {current_version}, client expected {expected_version}).",
                    entity="notes",
                    entity_id=note_id,
                )
            projected_note = dict(current_note)
            projected_note.update(update_data)
            compound_plan = _organization_capture.plan_compound_note(
                coordinator,
                note_id=note_id,
                note_payload=_note_payload_from_row(projected_note),
                keywords=(kw_list or []) if keywords_supplied else None,
                folder_paths=(folder_paths or []) if folders_supplied else None,
                request_key=request_key,
                request_fingerprint=request_fingerprint or "",
                provenance=provenance,
                expected_provenance_version=provenance_version,
                expected_note_version=expected_version,
            )
            compound_result = _capture_notes_organization_plan(
                coordinator,
                compound_plan,
                idempotency_key=request_key,
                source="notes-api",
                product_guard=product_guard,
            )
            if not isinstance(compound_result, dict):
                raise SyncStoreError("Compound note projection did not return a note")
            compound_note = compound_result
        elif compound_note is None and (update_data or provenance is not None or product_guard is not None):
            if sync_service is not None:
                current_note = _get_current_note()
                current_version = current_note.get("version")
                if current_version is not None and int(current_version) != int(expected_version):
                    raise ConflictError(
                        f"Note ID {note_id} update failed: version mismatch (db has {current_version}, client expected {expected_version}).",
                        entity="notes",
                        entity_id=note_id,
                    )
                projected_note = dict(current_note)
                projected_note.update(update_data)
                try:
                    capture_server_origin_mutation(
                        sync_service,
                        user_id=str(current_user.id),
                        domain="notes.note",
                        operation="upsert",
                        object_id=note_id,
                        payload=_note_payload_from_row(projected_note),
                        source="server_api",
                        existing_note=current_note,
                    )
                except Exception as sync_exc:
                    raise _note_sync_http_error(sync_exc) from sync_exc
            elif provenance is not None or request_fingerprint is not None:
                compound_note = _save_local_provenance_note(
                    db,
                    note_id=note_id,
                    fields=update_data or _note_payload_from_row(_get_current_note()),
                    expected_version=expected_version,
                    provenance=provenance,
                    provenance_version=provenance_version,
                    keywords=(kw_list or []) if keywords_supplied else None,
                    folder_paths=(folder_paths or []) if folders_supplied else None,
                    receipt_key=idempotency_key,
                    product_guard=product_guard,
                    request_fingerprint=request_fingerprint,
                )
            else:
                success = save_local_note(
                    db,
                    note_id=note_id,
                    fields=update_data or _note_payload_from_row(_get_current_note()),
                    expected_note_version=expected_version,
                    provenance=provenance,
                    expected_provenance_version=provenance_version,
                )
                if not success:
                    raise CharactersRAGDBError("Note update reported non-success without specific exception.")

        keyword_sync_summary: dict[str, Any] | None = None
        if sync_service is None and compound_note is None and keywords_supplied:
            keyword_sync_summary = _sync_note_keywords(db, note_id=note_id, keywords=kw_list or [])

        if sync_service is None and compound_note is None and folders_supplied:
            db.sync_note_folders(note_id, folder_paths or [])

        updated_note_data = compound_note or db.get_note_by_id(note_id=note_id)
        if not updated_note_data:
            logger.error("notes_update_readback_failed")
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found after update.")
        if not compound_replayed:
            _reconcile_note_tasks_after_save(
                db=db,
                note_data=updated_note_data,
                current_user=current_user,
                task_service=task_service,
            )
        if compound_note is None:
            updated_note_data = _attach_keywords_inline(db, updated_note_data)
            updated_note_data = _attach_folders_inline(db, updated_note_data)
        if keyword_sync_summary and keyword_sync_summary.get("failed_count", 0) > 0:
            updated_note_data["keyword_sync"] = {
                "failed_count": int(keyword_sync_summary.get("failed_count", 0)),
                "failed_keywords": list(keyword_sync_summary.get("failed_keywords", [])),
            }
        if note_in.research_workspace_id:
            updated_note_data["research_workspace_link"] = _apply_quick_note_attachment(db, note_in, note_id, idempotency_key, receipt_only=True)
        record_note_updated(
            user_id=current_user.id,
            note=updated_note_data,
            route=f"/api/v1/notes/{note_id}",
            action="update",
            patch=raw_data,
        )
        logger.info("notes_update_completed")
        return _attach_note_provenance(db, updated_note_data)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note")


@router.patch(
    "/{note_id}",
    response_model=NoteResponse,
    summary="Partially update an existing note",
    tags=["notes"],
    responses={
        status.HTTP_404_NOT_FOUND: {"model": DetailResponse},
        status.HTTP_409_CONFLICT: {"model": DetailResponse}
    }
)
async def patch_note(
        note_id: str,
        note_in: NoteUpdate,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        expected_version: Optional[int] = Header(None, description="Optional expected version for optimistic locking"),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        task_service: NotesTaskService = Depends(get_notes_task_service),
        _: None = Depends(rbac_rate_limit("notes.update")),
):
    """PATCH variant that allows updates without an explicit expected-version header.
    If header is not provided, it fetches current version and applies the update.

    A tags- or folders-only body that changes the note's tags or folders advances its
    `version` and `last_modified`, like any other edit, so a stale expected-version gets 409.
    """
    provenance = note_in.knowledge_provenance
    provenance_version = note_in.expected_provenance_version
    if provenance is not None and expected_version is None:
        raise HTTPException(status_code=400, detail="Knowledge provenance replacement requires expected-version")
    keywords_supplied = _field_supplied(note_in, "keywords")
    folders_supplied = _field_supplied(note_in, "folder_paths")
    conversation_supplied = _field_supplied(note_in, "conversation_id")
    message_supplied = _field_supplied(note_in, "message_id")
    kw_list = note_in.normalized_keywords if keywords_supplied else None
    folder_paths = note_in.normalized_folder_paths if folders_supplied else None
    raw_data = note_in.model_dump(exclude_unset=True)
    update_data: dict[str, Any] = {}
    if "title" in raw_data and raw_data["title"] is not None:
        update_data["title"] = raw_data["title"]
    if "content" in raw_data and raw_data["content"] is not None:
        update_data["content"] = raw_data["content"]
    if conversation_supplied:
        update_data["conversation_id"] = raw_data.get("conversation_id")
    if message_supplied:
        update_data["message_id"] = raw_data.get("message_id")
    if "title" in update_data and isinstance(update_data["title"], str):
        stripped_title = update_data["title"].strip()
        if not stripped_title:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                                detail="Title cannot be empty or whitespace.")
        update_data["title"] = stripped_title
    if not update_data and not keywords_supplied and not folders_supplied and provenance is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No valid fields provided for update.")
    try:
        current_note: Optional[dict[str, Any]] = None

        def _get_current_note() -> dict[str, Any]:
            nonlocal current_note
            if current_note is None:
                current_note = db.get_note_by_id(note_id=note_id)
            if not current_note:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found")
            return current_note

        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(
                int(current_user.id), "notes.update"
            )
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.update",
                headers={"Retry-After": str(meta.get("retry_after", 60))},
            )

        sync_service = _active_notes_sync_service(current_user)
        coordinator = (
            NotesOrganizationCoordinator(
                service=sync_service,
                note_db=db,
                user_id=str(current_user.id),
            )
            if sync_service is not None and (keywords_supplied or folders_supplied or provenance is not None)
            else None
        )
        request_key = _organization_request_key(idempotency_key)
        request_fingerprint: str | None = None
        compound_note: dict[str, Any] | None = None
        compound_replayed = False
        if sync_service is None:
            request_fingerprint, compound_note = _replay_local_provenance(
                db,
                key=idempotency_key,
                operation="note.patch",
                fields={"note_id": note_id, "expected_version": expected_version, "body": raw_data},
            )
            compound_replayed = compound_note is not None
        if coordinator is not None:
            request_fingerprint = compound_note_request_fingerprint(
                coordinator,
                operation="note.patch",
                note_id=note_id,
                note_fields=update_data,
                keywords=(kw_list or []) if keywords_supplied else None,
                folder_paths=(folder_paths or []) if folders_supplied else None,
                expected_version=expected_version,
                provenance=provenance,
                expected_provenance_version=provenance_version,
            )
            replay = _replay_notes_organization_plan(
                coordinator,
                idempotency_key=idempotency_key,
                request_fingerprint=request_fingerprint,
                result_domain="notes.note",
                require_organization=keywords_supplied or folders_supplied,
            )
            if replay is not None:
                replayed = _capture_notes_organization_plan(
                    coordinator,
                    replay,
                    idempotency_key=request_key,
                    source="notes-api",
                )
                if not isinstance(replayed, dict):
                    raise SyncStoreError("Compound note replay did not return a note")
                compound_note = replayed
                compound_replayed = True

        if expected_version is None:
            # Fallback to current version if not provided
            if compound_note is None:
                current = _get_current_note()
                expected_version = int(current.get("version", 1))
        elif compound_note is None and not update_data and (keywords_supplied or folders_supplied):
            current = _get_current_note()
            current_version = current.get("version")
            if current_version is not None and int(current_version) != int(expected_version):
                raise ConflictError(
                    f"Note ID {note_id} update failed: version mismatch (db has {current_version}, client expected {expected_version}).",
                    entity="notes",
                    entity_id=note_id,
                )

        if compound_note is None and (conversation_supplied or message_supplied):
            current = _get_current_note()
            current_conversation_id = current.get("conversation_id")
            effective_conversation_id = update_data.get("conversation_id") if conversation_supplied else current_conversation_id
            if message_supplied:
                effective_message_id = update_data.get("message_id")
            else:
                # Preserve the existing message_id so a conversation change is validated
                # against the current message linkage rather than silently clearing it.
                effective_message_id = current.get("message_id")
            validated_conversation_id, validated_message_id = _validate_note_links(
                db,
                effective_conversation_id,
                effective_message_id,
            )
            if conversation_supplied:
                update_data["conversation_id"] = validated_conversation_id
            if message_supplied:
                update_data["message_id"] = validated_message_id
        logger.info("notes_patch_requested")
        if compound_note is None:
            if expected_version is None:
                raise ConflictError("Note version mismatch")
            if coordinator is not None:
                current = _get_current_note()
                current_version = current.get("version")
                if current_version is not None and int(current_version) != int(expected_version):
                    raise ConflictError(
                        f"Note ID {note_id} update failed: version mismatch (db has {current_version}, client expected {expected_version}).",
                        entity="notes",
                        entity_id=note_id,
                    )
                payload = _note_payload_from_row(current)
                payload.update(update_data)
                compound_plan = _organization_capture.plan_compound_note(
                    coordinator,
                    note_id=note_id,
                    note_payload=payload,
                    keywords=(kw_list or []) if keywords_supplied else None,
                    folder_paths=(folder_paths or []) if folders_supplied else None,
                    request_key=request_key,
                    request_fingerprint=request_fingerprint or "",
                    provenance=provenance,
                    expected_provenance_version=provenance_version,
                    expected_note_version=expected_version,
                )
                compound_result = _capture_notes_organization_plan(
                    coordinator,
                    compound_plan,
                    idempotency_key=request_key,
                    source="notes-api",
                )
                if not isinstance(compound_result, dict):
                    raise SyncStoreError("Compound note projection did not return a note")
                compound_note = compound_result
            elif update_data or provenance is not None:
                if sync_service is not None:
                    current = _get_current_note()
                    current_version = current.get("version")
                    if current_version is not None and int(current_version) != int(expected_version):
                        raise ConflictError(
                            f"Note ID {note_id} update failed: version mismatch (db has {current_version}, client expected {expected_version}).",
                            entity="notes",
                            entity_id=note_id,
                        )
                    payload = _note_payload_from_row(current)
                    payload.update(update_data)
                    try:
                        capture_server_origin_mutation(
                            sync_service,
                            user_id=str(current_user.id),
                            domain="notes.note",
                            operation="upsert",
                            object_id=note_id,
                            payload=payload,
                            source="server_api",
                            existing_note=current,
                        )
                    except Exception as sync_exc:
                        raise _note_sync_http_error(sync_exc) from sync_exc
                elif provenance is not None or request_fingerprint is not None:
                    compound_note = _save_local_provenance_note(
                        db,
                        note_id=note_id,
                        fields=update_data or _note_payload_from_row(_get_current_note()),
                        expected_version=expected_version,
                        provenance=provenance,
                        provenance_version=provenance_version,
                        keywords=(kw_list or []) if keywords_supplied else None,
                        folder_paths=(folder_paths or []) if folders_supplied else None,
                        receipt_key=idempotency_key,
                        request_fingerprint=request_fingerprint,
                    )
                else:
                    success = save_local_note(
                        db,
                        note_id=note_id,
                        fields=update_data or _note_payload_from_row(_get_current_note()),
                        expected_note_version=expected_version,
                        provenance=provenance,
                        expected_provenance_version=provenance_version,
                    )
                    if not success:
                        raise CharactersRAGDBError("Note update reported non-success without specific exception.")

        keyword_sync_summary: dict[str, Any] | None = None
        if sync_service is None and compound_note is None and (keywords_supplied or folders_supplied):
            keyword_sync_summary = _sync_note_organization(
                db,
                note_id=note_id,
                keywords=(kw_list or []) if keywords_supplied else None,
                folder_paths=(folder_paths or []) if folders_supplied else None,
                # Nothing above saved a tags/folders-only body, so the relink advances the version.
                bump_from_version=None if update_data else expected_version,
            )

        updated_note_data = compound_note or db.get_note_by_id(note_id=note_id)
        if not updated_note_data:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found after update.")
        if not compound_replayed:
            _reconcile_note_tasks_after_save(
                db=db,
                note_data=updated_note_data,
                current_user=current_user,
                task_service=task_service,
            )
        if compound_note is None:
            updated_note_data = _attach_keywords_inline(db, updated_note_data)
            updated_note_data = _attach_folders_inline(db, updated_note_data)
        if keyword_sync_summary and keyword_sync_summary.get("failed_count", 0) > 0:
            updated_note_data["keyword_sync"] = {
                "failed_count": int(keyword_sync_summary.get("failed_count", 0)),
                "failed_keywords": list(keyword_sync_summary.get("failed_keywords", [])),
            }
        record_note_updated(
            user_id=current_user.id,
            note=updated_note_data,
            route=f"/api/v1/notes/{note_id}",
            action="patch",
            patch=raw_data,
        )
        return _attach_note_provenance(db, updated_note_data)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note")


@router.delete(
    "/{note_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    summary="Soft-delete a note",
    tags=["notes"],
    responses={
        status.HTTP_404_NOT_FOUND: {"model": DetailResponse},
        status.HTTP_409_CONFLICT: {"model": DetailResponse}
    }
)
async def delete_note(
        note_id: str,
        expected_version: int = Header(..., description="The expected version of the note for optimistic locking"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.delete")),
) -> Response:
    try:
        existing_note = db.get_note_by_id(note_id=note_id, include_deleted=True)
        was_active = bool(existing_note and not existing_note.get("deleted"))
        note_for_activity = (
            _attach_folders_inline(db, _attach_keywords_inline(db, dict(existing_note)))
            if was_active and existing_note
            else None
        )
        # Rate limit: notes.delete
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.delete")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for notes.delete",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        logger.info("notes_trash_requested")
        sync_service = _active_notes_sync_service(current_user)
        if sync_service is not None:
            if not existing_note:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found")
            current_version = existing_note.get("version")
            if current_version is not None and int(current_version) != int(expected_version):
                raise ConflictError(
                    f"Note ID {note_id} delete failed: version mismatch (db has {current_version}, client expected {expected_version}).",
                    entity="notes",
                    entity_id=note_id,
                )
            try:
                capture_server_origin_mutation(
                    sync_service,
                    user_id=str(current_user.id),
                    domain="notes.note",
                    operation="tombstone",
                    object_id=note_id,
                    payload={
                        "deleted_at": sync_service.clock()
                        or datetime.now(timezone.utc).isoformat(),
                        "reason": "user_deleted",
                    },
                    source="server_api",
                    existing_note=existing_note,
                )
            except Exception as sync_exc:
                raise _note_sync_http_error(sync_exc) from sync_exc
        else:
            success = db.soft_delete_note(
                note_id=note_id,
                expected_version=expected_version
            )
            if not success:
                raise CharactersRAGDBError("Note soft delete reported non-success without specific exception.")
        if note_for_activity is not None:
            record_note_deleted(
                user_id=current_user.id,
                note=note_for_activity,
                deleted_version=expected_version + 1,
            )
        logger.info("notes_trash_completed")
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note")


@router.delete(
    "/{note_id}/purge",
    dependencies=[Depends(require_expected_user_if_present)],
    response_model=NotePurgeResponse,
    summary="Permanently delete a soft-deleted note from Trash",
    tags=["notes"],
    responses={
        status.HTTP_404_NOT_FOUND: {"model": DetailResponse},
        status.HTTP_409_CONFLICT: {"model": DetailResponse},
    },
)
async def purge_note(
    note_id: str,
    expected_version: int = Header(..., description="The expected version of the trashed note for optimistic locking"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
    current_user: User = Depends(get_request_user),
    _: None = Depends(rbac_rate_limit("notes.delete")),
) -> NotePurgeResponse:
    """Permanently purge a single soft-deleted note with optimistic concurrency.

    Requires the note to already be in Trash (`deleted = 1`); otherwise, and for
    a stale `expected-version`, it answers 409. With Sync v2 active, the purge
    follows decision 28 of #3101: a note Sync never saw, or one the log still
    holds live, is published as a tombstone; a note the log already tombstoned
    publishes nothing; Sync never makes the purge fail. A tombstone Sync cannot
    take now (a blocked dataset, a Sync failure) is queued with the purge and
    published later (decision 35 of #3101). Earlier revisions stay in the Sync
    log (ADR-142 §5).
    """
    try:
        allowed, meta = await _check_note_rate_limit(rate_limiter, current_user, "notes.delete")
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for notes.delete",
                headers={"Retry-After": str(meta.get("retry_after", 60))},
            )
        sync_service = await _run_db_call(_purge_sync_service, current_user)
        result = await _run_db_call(
            _purge_trashed_note,
            db,
            user_id=str(current_user.id),
            note_id=note_id,
            expected_version=expected_version,
            reason="user_purged",
            sync_service=sync_service,
        )
        if not result.purged:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found")
        msg = "Note permanently deleted."
        if result.tombstone_published:
            msg += " Synced devices will delete their copies."
        elif result.tombstone_queued:
            msg += (
                " Its deletion is queued for Sync: synced devices will delete their copies once Sync can publish it."
            )
        return NotePurgeResponse(
            purged=True,
            note_id=note_id,
            sync_retention_active=sync_service is not None,
            sync_tombstone_published=result.tombstone_published,
            message=msg,
        )
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note")


async def _set_note_pin(
    db: CharactersRAGDB, rate_limiter: RateLimiter, current_user: User, note_id: str, pinned: bool
) -> dict[str, Any]:
    """Pin or unpin one note for the pin endpoints (NL-10)."""
    try:
        await _require_note_rate_limit(rate_limiter, current_user, "notes.update")
        return await _run_db_call(db.note_store.set_note_pinned, note_id, pinned)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note")


@router.put(
    "/{note_id}/pin",
    response_model=NotePinResponse,
    summary="Pin a note",
    dependencies=[Depends(require_expected_user)],
    tags=["notes"],
    responses={status.HTTP_404_NOT_FOUND: {"model": DetailResponse}},
)
async def pin_note(
        note_id: str,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.update")),
) -> dict[str, Any]:
    """Pin an active note. Pinning a pinned note keeps its `pinned_at`. A note in Trash is 404.

    No expected-version is needed: a pin changes neither `version` nor
    `last_modified`, so an editor holding the note keeps saving at its version.
    Pins are not synced through Sync v2 yet (#3182).
    """
    return await _set_note_pin(db, rate_limiter, current_user, note_id, True)


@router.delete(
    "/{note_id}/pin",
    response_model=NotePinResponse,
    summary="Unpin a note",
    dependencies=[Depends(require_expected_user)],
    tags=["notes"],
    responses={status.HTTP_404_NOT_FOUND: {"model": DetailResponse}},
)
async def unpin_note(
        note_id: str,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.update")),
) -> dict[str, Any]:
    """Unpin an active note; unpinning an unpinned note is a no-op. `version` is unchanged.

    A note in Trash keeps its pin but cannot be unpinned there (404): restore
    it first, and it comes back pinned.
    """
    return await _set_note_pin(db, rate_limiter, current_user, note_id, False)


@router.post(
    "/pins/import",
    response_model=NotePinsImportResponse,
    summary="Import a device's local note pins",
    dependencies=[Depends(require_expected_user)],
    tags=["notes"],
)
async def import_note_pins(
        payload: NotePinsImportRequest,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.update")),
) -> dict[str, Any]:
    """Pin up to 500 notes from a device's local pins, given newest first.

    The first id gets the newest `pinned_at`, so `pinned_at` keeps the device's
    pin order. Notes that are pinned already keep their `pinned_at`; nothing is unpinned.
    Missing and trashed notes are skipped. No note's `version` changes.
    """
    try:
        await _require_note_rate_limit(rate_limiter, current_user, "notes.update")
        return await _run_db_call(db.note_store.import_note_pins, payload.note_ids)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note pins")


@router.post(
    "/{note_id}/restore",
    response_model=NoteResponse,
    summary="Restore a soft-deleted note",
    tags=["notes"],
    responses={
        status.HTTP_404_NOT_FOUND: {"model": DetailResponse},
        status.HTTP_409_CONFLICT: {"model": DetailResponse}
    }
)
async def restore_note(
        note_id: str,
        expected_version: int = Query(..., description="The expected version of the note for optimistic locking"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.restore")),
) -> NoteResponse:
    """
    Restores a soft-deleted note.

    Requires the `expected_version` query parameter for optimistic locking.
    Returns the restored note on success.
    """
    try:
        existing_note = await _run_db_call(
            db.get_note_by_id,
            note_id=note_id,
            include_deleted=True,
        )
        was_deleted = bool(existing_note and existing_note.get("deleted"))
        # Rate limit: notes.restore
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.restore")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for notes.restore",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})

        logger.info("notes_restore_requested")

        sync_service = _active_notes_sync_service(current_user)
        if sync_service is not None:
            if not existing_note:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found")
            try:
                capture_server_origin_note_restore(
                    sync_service,
                    user_id=str(current_user.id),
                    object_id=note_id,
                    note=existing_note,
                    expected_version=expected_version,
                    source="server_api",
                )
            except Exception as sync_exc:
                raise _note_sync_http_error(sync_exc) from sync_exc
        else:
            success = await _run_db_call(
                db.restore_note,
                note_id=note_id,
                expected_version=expected_version,
            )
            if not success:
                raise CharactersRAGDBError("Note restore reported non-success without specific exception.")

        logger.info("notes_restore_completed")

        # Fetch the restored note to return it
        restored_note = await _run_db_call(db.get_note_by_id, note_id)
        if not restored_note:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                                detail=f"Note '{note_id}' not found after restore.")

        keywords = await _run_db_call(db.get_keywords_for_note, note_id)
        folders = await _run_db_call(db.get_note_folders_for_note, note_id)
        if was_deleted:
            restored_note_for_activity = dict(restored_note)
            restored_note_for_activity["keywords"] = list(keywords or [])
            restored_note_for_activity["folders"] = list(folders or [])
            record_note_restored(user_id=current_user.id, note=restored_note_for_activity)
        keyword_responses = [
            KeywordResponse(
                id=kw['id'],
                sync_id=kw['sync_id'],
                keyword=kw['keyword'],
                created_at=kw['created_at'],
                last_modified=kw['last_modified'],
                version=kw['version'],
                client_id=kw['client_id'],
                deleted=kw.get('deleted', False),
            )
            for kw in keywords
        ] if keywords else []

        _attach_note_provenance(db, restored_note)
        return NoteResponse.model_validate(
            dict(
                **{key: value for key, value in restored_note.items() if key.startswith("knowledge_provenance")},
                id=str(restored_note["id"]),
                title=restored_note.get("title", ""),
                content=restored_note.get("content", ""),
                created_at=restored_note.get("created_at"),
                last_modified=restored_note.get("last_modified"),
                version=restored_note.get("version", 1),
                client_id=restored_note.get("client_id", ""),
                deleted=bool(restored_note.get("deleted", False)),
                pinned_at=restored_note.get("pinned_at"),
                keywords=keyword_responses,
                folders=list(folders or []),
                conversation_id=restored_note.get("conversation_id"),
                message_id=restored_note.get("message_id"),
            )
        )
    except HTTPException:
        raise
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note")


@router.post(
    "/{note_id}/provenance/restore",
    response_model=NoteResponse,
    summary="Restore retained Knowledge source history after restoring its note",
    tags=["notes"],
    dependencies=[Depends(require_expected_user)],
)
async def restore_note_provenance(
    note_id: str,
    restore_in: NoteProvenanceRestore,
    expected_version: int = Header(..., ge=1),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
    rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
    _: None = Depends(rbac_rate_limit("notes.restore")),
):
    """Restore the exact retained payload; submitted replacement evidence is forbidden."""
    try:
        allowed, meta = await _check_note_rate_limit(rate_limiter, current_user, "notes.restore")
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded for notes.restore",
                headers={"Retry-After": str(meta.get("retry_after", 60))},
            )
        service = _active_notes_sync_service(current_user)
        coordinator = (
            NotesOrganizationCoordinator(service=service, note_db=db, user_id=str(current_user.id)) if service else None
        )
        key = _organization_request_key(idempotency_key)
        fingerprint = None
        if service is None:
            fingerprint, local_replay = _replay_local_provenance(
                db,
                key=idempotency_key,
                operation="note.provenance.restore",
                fields={"note_id": note_id, "expected_version": expected_version, **restore_in.model_dump()},
            )
            if local_replay is not None:
                return _attach_note_provenance(db, local_replay)
        if coordinator is not None:
            sync_fingerprint = coordinator.request_fingerprint(
                "note.provenance.restore",
                {"note_id": note_id, "expected_version": expected_version, **restore_in.model_dump()},
            )
            replay = _replay_notes_organization_plan(
                coordinator,
                idempotency_key=idempotency_key,
                request_fingerprint=sync_fingerprint,
                result_domain="notes.note",
                require_organization=False,
            )
            if replay is not None:
                return _capture_notes_organization_plan(coordinator, replay, idempotency_key=key, source="notes-api")
        current = db.get_note_by_id(note_id)
        if current is None:
            raise HTTPException(status_code=404, detail="Active owned note required before restoring source history")
        if current["version"] != expected_version:
            raise ConflictError("Note version mismatch")
        retained = db.note_provenance_store.get(note_id, include_deleted=True)
        if (
            retained is None
            or not retained["deleted"]
            or retained["version"] != restore_in.expected_provenance_version
            or retained["object_hash"] != restore_in.expected_provenance_hash
        ):
            raise ConflictError("Knowledge provenance retained head conflict")
        if coordinator is not None:
            plan = _organization_capture.plan_compound_note(
                coordinator,
                note_id=note_id,
                note_payload=_note_payload_from_row(current),
                keywords=None,
                folder_paths=None,
                request_key=key,
                request_fingerprint=sync_fingerprint,
                provenance=retained["payload"],
                expected_provenance_version=restore_in.expected_provenance_version,
                expected_note_version=expected_version,
                restore=True,
            )
            return _capture_notes_organization_plan(coordinator, plan, idempotency_key=key, source="notes-api")
        return _save_local_provenance_note(
            db,
            note_id=note_id,
            fields=_note_payload_from_row(current),
            expected_version=expected_version,
            provenance=retained["payload"],
            provenance_version=restore_in.expected_provenance_version,
            receipt_key=idempotency_key,
            request_fingerprint=fingerprint,
            restore=True,
        )
    except _NOTES_NONCRITICAL_EXCEPTIONS as exc:
        handle_db_errors(exc, "note provenance")


# --- Keyword Endpoints (related to Notes) ---

@router.post(
    "/title/suggest",
    response_model=TitleSuggestResponse,
    summary="Suggest a title for provided content",
    tags=["notes"],
)
async def suggest_note_title(
        request: Request,
        payload: TitleSuggestRequest,
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.title.suggest")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.title.suggest")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for notes.title.suggest",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})

        opts = _build_title_opts(payload)
        service_prompt = await _resolve_note_title_service_prompt(
            request,
            current_user,
            opts,
        )
        title = await asyncio.to_thread(
            _generate_note_title_with_service_prompt,
            payload.content,
            options=opts,
            service_prompt=service_prompt,
        )
        return TitleSuggestResponse(title=title)
    except HTTPException:
        raise
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "title suggestion")

@router.post(
    "/bulk",
    response_model=NoteBulkCreateResponse,
    summary="Bulk create notes with optional keywords",
    tags=["notes"],
    dependencies=[Depends(rbac_rate_limit("notes.bulk_create"))]
)
async def bulk_create_notes(
        request: NoteBulkCreateRequest,
        http_request: Request,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        task_service: NotesTaskService = Depends(get_notes_task_service),
):
    results: list[NoteBulkCreateItemResult] = []
    companion_events: list[dict[str, Any]] = []
    created = 0
    failed = 0
    title_service_prompt: ResolvedServicePrompt | None = None
    # Enforce centralized per-request rate limit (notes.bulk_create)
    try:
        allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.bulk_create")
    except _NOTES_NONCRITICAL_EXCEPTIONS:
        allowed, meta = True, {}
    if not allowed:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                            detail="Rate limit exceeded for notes.bulk_create",
                            headers={"Retry-After": str(meta.get("retry_after", 60))})

    sync_service = _active_notes_sync_service(current_user)
    idempotency_key = http_request.headers.get("Idempotency-Key", "").strip()
    bulk_request_key = _organization_request_key(idempotency_key)

    for item_index, item in enumerate(request.notes):
        try:
            keywords_supplied = _field_supplied(item, "keywords")
            folders_supplied = _field_supplied(item, "folder_paths")
            kw_list = (item.normalized_keywords or []) if keywords_supplied else None
            folder_paths = (
                item.normalized_folder_paths if folders_supplied else None
            )
            provenance = item.knowledge_provenance
            provenance_version = item.expected_provenance_version
            organization_supplied = keywords_supplied or folders_supplied
            compound_supplied = organization_supplied or provenance is not None
            item_key = f"{bulk_request_key}:{item_index}"
            note_id = item.id or (
                compound_note_id(item_key) if sync_service is not None and (compound_supplied or idempotency_key) else str(uuid4())
            )
            compound_note: dict[str, Any] | None = None
            request_fingerprint: str | None = None
            compound_replayed = False
            local_receipt_key = item_key if idempotency_key else None
            receipt = (
                _SyncNoteCreate(
                    coordinator=NotesOrganizationCoordinator(service=sync_service, note_db=db, user_id=str(current_user.id)),
                    item=item, note_id=note_id, operation="note.bulk_create", key=local_receipt_key, request_key=item_key,
                )
                if sync_service is not None else None
            )
            if sync_service is None:
                request_fingerprint, compound_note = _replay_local_provenance(
                    db,
                    key=local_receipt_key,
                    operation="note.bulk_create",
                    fields=item.model_dump(exclude_unset=True),
                )
                if compound_note is not None:
                    note_id = compound_note["id"]
                    compound_replayed = True
            if receipt is not None:
                compound_note = receipt.replay()
                compound_replayed = compound_note is not None

            effective_title = (
                str(compound_note["title"])
                if compound_note is not None
                else (getattr(item, "title", None) or "").strip()
            )
            if not effective_title:
                if getattr(item, "auto_title", False):
                    opts = _build_title_opts(item)
                    if title_service_prompt is None:
                        title_service_prompt = await _resolve_note_title_service_prompt(
                            http_request,
                            current_user,
                            opts,
                        )
                    effective_title = await asyncio.to_thread(
                        _generate_note_title_with_service_prompt,
                        item.content,
                        options=opts,
                        service_prompt=title_service_prompt,
                    )
                else:
                    raise InputError(
                        "Title is required for bulk item unless auto_title=true."
                    )

            if compound_note is None:
                conversation_id, message_id = _validate_note_links(
                    db,
                    item.conversation_id,
                    item.message_id,
                )
            else:
                conversation_id = _normalize_optional_id(item.conversation_id)
                message_id = _normalize_optional_id(item.message_id)

            note_payload = {
                "title": effective_title,
                "content": item.content,
                "conversation_id": conversation_id,
                "message_id": message_id,
            }
            if receipt is not None and compound_note is None:
                compound_note = receipt.capture(note_payload)
            elif (
                sync_service is None
                and compound_note is None
                and (provenance is not None or request_fingerprint is not None)
            ):
                compound_note = _save_local_provenance_note(
                    db,
                    note_id=note_id,
                    fields=note_payload,
                    provenance=provenance,
                    provenance_version=provenance_version,
                    keywords=kw_list,
                    folder_paths=folder_paths,
                    receipt_key=local_receipt_key,
                    request_fingerprint=request_fingerprint,
                )
                note_id = compound_note["id"]
            elif sync_service is None and compound_note is None:
                note_id = save_local_note(
                    db,
                    note_id=note_id,
                    fields=note_payload,
                    provenance=provenance,
                    expected_provenance_version=provenance_version,
                )
                if not note_id:
                    raise CharactersRAGDBError("Failed to create note (no ID returned)")

            # Topic monitoring (non-blocking) per item
            try:
                mon = get_topic_monitoring_service()
                uid = getattr(db, 'client_id', None)
                src_id = str(note_id)
                if effective_title:
                    mon.schedule_evaluate_and_alert(
                        user_id=str(uid) if uid else None,
                        text=effective_title,
                        source="notes.bulk_create",
                        scope_type="user",
                        scope_id=str(uid) if uid else None,
                        source_id=src_id,
                    )
                if getattr(item, 'content', None):
                    mon.schedule_evaluate_and_alert(
                        user_id=str(uid) if uid else None,
                        text=item.content,
                        source="notes.bulk_create",
                        scope_type="user",
                        scope_id=str(uid) if uid else None,
                        source_id=src_id,
                    )
            except _NOTES_NONCRITICAL_EXCEPTIONS:
                pass

            # Attach keywords if provided
            if sync_service is None and compound_note is None:
                try:
                    if kw_list:
                        for kw in kw_list:
                            try:
                                kw_row = _get_or_create_keyword_row(db, kw)
                                if kw_row and kw_row.get('id') is not None:
                                    db.link_note_to_keyword(note_id=note_id, keyword_id=int(kw_row['id']))
                            except _NOTES_NONCRITICAL_EXCEPTIONS as kw_err:
                                logger.warning(f"[Bulk] Keyword attach failed for '{kw}' on note {note_id}: {kw_err}")
                except _NOTES_NONCRITICAL_EXCEPTIONS as kw_outer_err:
                    logger.warning(f"[Bulk] Keyword processing issue for note {note_id}: {kw_outer_err}")

                if folders_supplied:
                    db.sync_note_folders(note_id, folder_paths or [])

            nd = compound_note or db.get_note_by_id(note_id=note_id)
            if not nd:
                raise CharactersRAGDBError("Created note could not be retrieved.")
            if not compound_replayed:
                _reconcile_note_tasks_after_save(
                    db=db, note_data=nd, current_user=current_user, task_service=task_service
                )
            if compound_note is None:
                nd = _attach_keywords_inline(db, nd)
                nd = _attach_folders_inline(db, nd)
            companion_events.append(
                build_note_bulk_import_activity(
                    note=nd,
                    operation="bulk_create",
                    route="/api/v1/notes/bulk",
                    surface="api.notes.bulk",
                )
            )
            results.append(
                NoteBulkCreateItemResult(
                    success=True, note=NoteResponse.model_validate(_attach_note_provenance(db, nd))
                )
            )
            created += 1
        except _NOTES_NONCRITICAL_EXCEPTIONS as e:
            logger.warning("notes_bulk_create_item_failed")
            results.append(NoteBulkCreateItemResult(success=False, error=str(e)))
            failed += 1

    await _run_db_call(
        record_companion_activity_events_bulk,
        user_id=current_user.id,
        events=companion_events,
    )
    response_payload = NoteBulkCreateResponse(results=results, created_count=created, failed_count=failed)
    response_status = status.HTTP_200_OK if failed == 0 else status.HTTP_207_MULTI_STATUS
    return JSONResponse(content=jsonable_encoder(response_payload), status_code=response_status)


@router.post(
    "/keywords/",
    dependencies=[Depends(require_expected_user)],
    response_model=KeywordResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new keyword",
    tags=["Keywords (for Notes)"]
)
async def create_keyword(
        keyword_in: KeywordCreate,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("keywords.create")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "keywords.create")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for keywords.create",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        coordinator = _active_notes_organization_coordinator(db, current_user)
        if coordinator is not None:
            request_key = _organization_request_key(idempotency_key)
            plan = coordinator.plan_keyword_create(
                keyword_in.keyword,
                idempotency_key=request_key,
            )
            return _capture_notes_organization_plan(
                coordinator,
                plan,
                idempotency_key=request_key,
                source="notes-api",
            )
        logger.info(f"User (DB client_id: {db.client_id}) creating keyword: Text='{keyword_in.keyword}'")
        keyword_id = db.add_keyword(keyword_text=keyword_in.keyword)
        if keyword_id is None:
            raise CharactersRAGDBError("Keyword creation failed to return an ID.")

        created_keyword_data = db.get_keyword_by_id(keyword_id=keyword_id)
        if not created_keyword_data:
            logger.error(
                f"Failed to retrieve keyword '{keyword_id}' after creation for user (DB client_id: {db.client_id}).")
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                                detail="Keyword created but could not be retrieved.")
        logger.info(f"Keyword '{keyword_id}' created successfully for user (DB client_id: {db.client_id}).")
        return created_keyword_data
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "keyword")


@router.get(
    "/keywords/search",
    response_model=list[KeywordResponse],
    summary="Search keywords for the current user",
    tags=["Keywords (for Notes)"],
    include_in_schema=False,
)
async def search_keywords_no_slash_endpoint(
        query: str = Query(..., min_length=1, description="Search term for keywords"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        limit: int = Query(10, ge=1, le=100),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("keywords.search")),
):
    return await _search_keywords_impl(
        query=query,
        db=db,
        limit=limit,
        rate_limiter=rate_limiter,
        current_user=current_user,
    )


@router.get(
    "/keywords/{keyword_id}",
    response_model=KeywordResponse,
    summary="Get a keyword by its ID",
    tags=["Keywords (for Notes)"],
    responses={status.HTTP_404_NOT_FOUND: {"model": DetailResponse}}
)
async def get_keyword(
        keyword_id: int,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("keywords.get")),
):
    logger.debug(f"User (DB client_id: {db.client_id}) fetching keyword by ID: {keyword_id}")
    try: # Added try block
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "keywords.get")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for keywords.get",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        keyword_data = db.get_keyword_by_id(keyword_id=keyword_id)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "keyword")
        return

    if not keyword_data:
        logger.warning(f"Keyword ID '{keyword_id}' not found for user (DB client_id: {db.client_id}).")
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Keyword not found")
    return keyword_data


@router.get(
    "/keywords/text/{keyword_text}",
    response_model=KeywordResponse,
    summary="Get a keyword by its text content",
    tags=["Keywords (for Notes)"],
    responses={status.HTTP_404_NOT_FOUND: {"model": DetailResponse}}
)
async def get_keyword_by_text(
        keyword_text: str,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("keywords.get")),
):
    try:
        logger.debug(f"User (DB client_id: {db.client_id}) fetching keyword by text: '{keyword_text}'")
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "keywords.get")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for keywords.get",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        keyword_data = db.get_keyword_by_text(keyword_text=keyword_text)
        if not keyword_data:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Keyword not found")
        return keyword_data
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "keyword")


@router.get(
    "/keywords/",
    dependencies=[Depends(require_expected_user)],
    response_model=list[KeywordResponse],
    summary="List all keywords for the current user",
    tags=["Keywords (for Notes)"]
)
async def list_keywords_endpoint(  # Renamed to avoid conflict
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        limit: int = Query(100, ge=1, le=1000),
        offset: int = Query(0, ge=0),
        include_note_counts: bool = Query(
            False,
            description="If true, include the active note count linked to each keyword"
        ),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("keywords.list")),
):
    return await _list_keywords_impl(
        db=db,
        limit=limit,
        offset=offset,
        include_note_counts=include_note_counts,
        rate_limiter=rate_limiter,
        current_user=current_user,
    )


@router.patch(
    "/keywords/{keyword_id}",
    response_model=KeywordResponse,
    summary="Rename a keyword",
    tags=["Keywords (for Notes)"],
    responses={
        status.HTTP_404_NOT_FOUND: {"model": DetailResponse},
        status.HTTP_409_CONFLICT: {"model": DetailResponse},
    },
)
async def rename_keyword(
        keyword_id: int,
        keyword_in: KeywordUpdate,
        expected_version: int = Header(..., description="Expected keyword version for optimistic locking"),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("keywords.update")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "keywords.update")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for keywords.update",
                headers={"Retry-After": str(meta.get("retry_after", 60))}
            )
        logger.info(
            "User (DB client_id: {}) renaming keyword {} to '{}'",
            db.client_id,
            keyword_id,
            keyword_in.keyword,
        )
        coordinator = _active_notes_organization_coordinator(db, current_user)
        if coordinator is not None:
            request_key = _organization_request_key(idempotency_key)
            request_fingerprint = coordinator.request_fingerprint(
                "keyword.rename",
                {
                    "keyword_id": keyword_id,
                    "expected_version": expected_version,
                    "keyword": str(keyword_in.keyword or "").strip(),
                },
            )
            replay = _replay_notes_organization_plan(
                coordinator,
                idempotency_key=idempotency_key,
                request_fingerprint=request_fingerprint,
                result_domain="notes.keyword",
            )
            if replay is not None:
                return _capture_notes_organization_plan(
                    coordinator,
                    replay,
                    idempotency_key=request_key,
                    source="notes-api",
                )
            plan = coordinator.plan_keyword_rename(
                keyword_id,
                keyword_in.keyword,
                expected_version=expected_version,
            )
            plan = coordinator.bind_request(plan, request_fingerprint)
            return _capture_notes_organization_plan(
                coordinator,
                plan,
                idempotency_key=request_key,
                source="notes-api",
            )
        return db.rename_keyword(
            keyword_id=keyword_id,
            new_keyword_text=keyword_in.keyword,
            expected_version=expected_version,
        )
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "keyword")


@router.post(
    "/keywords/{keyword_id}/merge",
    response_model=KeywordMergeResponse,
    summary="Merge keyword into another keyword",
    tags=["Keywords (for Notes)"],
    responses={
        status.HTTP_404_NOT_FOUND: {"model": DetailResponse},
        status.HTTP_409_CONFLICT: {"model": DetailResponse},
    },
)
async def merge_keyword(
        keyword_id: int,
        merge_in: KeywordMergeRequest,
        expected_version: int = Header(..., description="Expected source keyword version for optimistic locking"),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("keywords.merge")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "keywords.merge")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for keywords.merge",
                headers={"Retry-After": str(meta.get("retry_after", 60))}
            )
        logger.info(
            "User (DB client_id: {}) merging keyword {} into {}",
            db.client_id,
            keyword_id,
            merge_in.target_keyword_id,
        )
        coordinator = _active_notes_organization_coordinator(db, current_user)
        if coordinator is not None:
            request_key = _organization_request_key(idempotency_key)
            request_fingerprint = coordinator.request_fingerprint(
                "keyword.merge",
                {
                    "source_keyword_id": keyword_id,
                    "target_keyword_id": merge_in.target_keyword_id,
                    "expected_source_version": expected_version,
                    "expected_target_version": merge_in.expected_target_version,
                },
            )
            replay = _replay_notes_organization_plan(
                coordinator,
                idempotency_key=idempotency_key,
                request_fingerprint=request_fingerprint,
                result_domain=None,
            )
            if replay is not None:
                replay = coordinator.restore_keyword_merge_result(replay)
                return _capture_notes_organization_plan(
                    coordinator,
                    replay,
                    idempotency_key=request_key,
                    source="notes-api",
                )
            try:
                plan = coordinator.plan_keyword_merge(
                    source_keyword_id=keyword_id,
                    target_keyword_id=merge_in.target_keyword_id,
                    expected_source_version=expected_version,
                    expected_target_version=merge_in.expected_target_version,
                )
            except NotesKeywordMergeUnsynchronizedDependencyError as exc:
                raise _note_sync_http_error(exc) from exc
            plan = coordinator.bind_request(plan, request_fingerprint)
            return _capture_notes_organization_plan(
                coordinator,
                plan,
                idempotency_key=request_key,
                source="notes-api",
            )
        return db.merge_keywords(
            source_keyword_id=keyword_id,
            target_keyword_id=merge_in.target_keyword_id,
            expected_source_version=expected_version,
            expected_target_version=merge_in.expected_target_version,
        )
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "keyword")


@router.delete(
    "/keywords/{keyword_id}",
    dependencies=[Depends(require_expected_user)],
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    summary="Soft-delete a keyword",
    tags=["Keywords (for Notes)"],
    responses={
        status.HTTP_404_NOT_FOUND: {"model": DetailResponse},
        status.HTTP_409_CONFLICT: {"model": DetailResponse}
    }
)
async def delete_keyword(
        keyword_id: int,
        expected_version: int = Header(..., description="The expected version of the keyword for optimistic locking"),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("keywords.delete")),
) -> Response:
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "keywords.delete")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for keywords.delete",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        logger.info(
            f"User (DB client_id: {db.client_id}) soft-deleting keyword: ID='{keyword_id}', Version={expected_version}")
        coordinator = _active_notes_organization_coordinator(db, current_user)
        if coordinator is not None:
            request_key = _organization_request_key(idempotency_key)
            request_fingerprint = coordinator.request_fingerprint(
                "keyword.delete",
                {
                    "keyword_id": keyword_id,
                    "expected_version": expected_version,
                },
            )
            replay = _replay_notes_organization_plan(
                coordinator,
                idempotency_key=idempotency_key,
                request_fingerprint=request_fingerprint,
                result_domain=None,
            )
            if replay is not None:
                _capture_notes_organization_plan(
                    coordinator,
                    replay,
                    idempotency_key=request_key,
                    source="notes-api",
                )
                return Response(status_code=status.HTTP_204_NO_CONTENT)
            plan = coordinator.plan_resource_delete(
                "notes.keyword",
                keyword_id,
                expected_version=expected_version,
            )
            plan = coordinator.bind_request(plan, request_fingerprint)
            _capture_notes_organization_plan(
                coordinator,
                plan,
                idempotency_key=request_key,
                source="notes-api",
            )
            return Response(status_code=status.HTTP_204_NO_CONTENT)
        success = db.soft_delete_keyword(
            keyword_id=keyword_id,
            expected_version=expected_version
        )
        if not success:
            raise CharactersRAGDBError("Keyword soft delete reported non-success without specific exception.")
        logger.info(
            f"Keyword '{keyword_id}' soft-deleted successfully (or was already deleted) for user (DB client_id: {db.client_id}).")
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "keyword")


@router.get(
    "/keywords/search/",
    response_model=list[KeywordResponse],
    summary="Search keywords for the current user",
    tags=["Keywords (for Notes)"]
)
async def search_keywords_endpoint(  # Renamed
        query: str = Query(..., min_length=1, description="Search term for keywords"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        limit: int = Query(10, ge=1, le=100),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("keywords.search")),
):
    return await _search_keywords_impl(
        query=query,
        db=db,
        limit=limit,
        rate_limiter=rate_limiter,
        current_user=current_user,
    )


# --- Note-Keyword Linking Endpoints ---
@router.post(
    "/{note_id}/keywords/{keyword_id}",
    response_model=NoteKeywordLinkResponse,
    summary="Link a note to a keyword",
    tags=["Notes Linking"],
    responses={status.HTTP_404_NOT_FOUND: {"model": DetailResponse}}
)
async def link_note_to_keyword_endpoint(
        note_id: str,
        keyword_id: int,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.link_keyword")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.link_keyword")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for notes.link_keyword",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        logger.info(f"User (DB client_id: {db.client_id}) linking note '{note_id}' to keyword '{keyword_id}'")
        # Check if note and keyword exist in the user's DB
        note_data = db.get_note_by_id(note_id)
        if not note_data:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Note with ID '{note_id}' not found.")
        keyword_data = db.get_keyword_by_id(keyword_id)
        if not keyword_data:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                                detail=f"Keyword with ID '{keyword_id}' not found.")

        coordinator = _active_notes_organization_coordinator(db, current_user)
        if coordinator is not None:
            request_key = _organization_request_key(idempotency_key)
            plan = coordinator.plan_relationship(
                "notes.keyword_link",
                {
                    "subject_type": "note",
                    "subject_id": note_id,
                    "keyword_sync_id": str(keyword_data["sync_id"]),
                },
                True,
                source="notes-api",
                idempotency_key=idempotency_key,
            )
            _capture_notes_organization_plan(
                coordinator,
                plan,
                idempotency_key=request_key,
                source="notes-api",
            )
            return NoteKeywordLinkResponse(
                success=True,
                message="Note linked to keyword successfully.",
            )

        success = _relink_one_note_keyword(db, note_id=note_id, keyword_id=keyword_id, link=True)
        msg = "Note linked to keyword successfully." if success else "Link already exists or was created."
        return NoteKeywordLinkResponse(success=True, message=msg)  # True even if already exists
    except HTTPException:
        raise
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note-keyword link")


@router.delete(
    "/{note_id}/keywords/{keyword_id}",
    response_model=NoteKeywordLinkResponse,
    summary="Unlink a note from a keyword",
    tags=["Notes Linking"]
)
async def unlink_note_from_keyword_endpoint(
        note_id: str,
        keyword_id: int,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.unlink_keyword")),
):
    try:
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.unlink_keyword")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for notes.unlink_keyword",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        logger.info(f"User (DB client_id: {db.client_id}) unlinking note '{note_id}' from keyword '{keyword_id}'")
        coordinator = _active_notes_organization_coordinator(db, current_user)
        if coordinator is not None:
            note_data = db.get_note_by_id(note_id)
            keyword_data = db.get_keyword_by_id(keyword_id)
            if not note_data:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Note not found")
            if not keyword_data:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Keyword not found")
            request_key = _organization_request_key(idempotency_key)
            plan = coordinator.plan_relationship(
                "notes.keyword_link",
                {
                    "subject_type": "note",
                    "subject_id": note_id,
                    "keyword_sync_id": str(keyword_data["sync_id"]),
                },
                False,
                source="notes-api",
                idempotency_key=idempotency_key,
            )
            present = _capture_notes_organization_plan(
                coordinator,
                plan,
                idempotency_key=request_key,
                source="notes-api",
            )
            return NoteKeywordLinkResponse(
                success=not bool(present),
                message="Note unlinked from keyword successfully.",
            )
        success = _relink_one_note_keyword(db, note_id=note_id, keyword_id=keyword_id, link=False)
        msg = "Note unlinked from keyword successfully." if success else "Link not found or no action taken."
        return NoteKeywordLinkResponse(success=success, message=msg)
    except HTTPException:
        raise
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "note-keyword unlink")


@router.get(
    "/{note_id}/keywords/",
    response_model=KeywordsForNoteResponse,
    summary="Get all keywords linked to a note",
    tags=["Notes Linking"],
    responses={status.HTTP_404_NOT_FOUND: {"model": DetailResponse}}
)
async def get_keywords_for_note_endpoint(
        note_id: str,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("notes.keywords.list")),
):
    try:
        logger.debug(f"User (DB client_id: {db.client_id}) fetching keywords for note '{note_id}'")
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "notes.keywords.list")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for notes.keywords.list",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        note_check = db.get_note_by_id(note_id=note_id)
        if not note_check:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Note with ID '{note_id}' not found.")

        keywords_list = db.get_keywords_for_note(note_id=note_id)
        return KeywordsForNoteResponse(
            note_id=note_id,
            keywords=[KeywordResponse.model_validate(keyword) for keyword in keywords_list],
        )
    except HTTPException:
        raise
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "keywords for note")


@router.get(
    "/keywords/{keyword_id}/notes/",
    response_model=NotesForKeywordResponse,
    summary="Get all notes linked to a keyword",
    tags=["Notes Linking"],
    responses={status.HTTP_404_NOT_FOUND: {"model": DetailResponse}}
)
async def get_notes_for_keyword_endpoint(
        keyword_id: int,
        db: CharactersRAGDB = Depends(get_chacha_db_for_user),
        limit: int = Query(50, ge=1, le=200),
        offset: int = Query(0, ge=0),
        rate_limiter: RateLimiter = Depends(get_rate_limiter_dep),
        current_user: User = Depends(get_request_user),
        _: None = Depends(rbac_rate_limit("keywords.notes.list")),
):
    try:
        logger.debug(f"User (DB client_id: {db.client_id}) fetching notes for keyword '{keyword_id}'")
        try:
            allowed, meta = await rate_limiter.check_user_rate_limit(int(current_user.id), "keywords.notes.list")
        except _NOTES_NONCRITICAL_EXCEPTIONS:
            allowed, meta = True, {}
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                                detail="Rate limit exceeded for keywords.notes.list",
                                headers={"Retry-After": str(meta.get("retry_after", 60))})
        keyword_check = db.get_keyword_by_id(keyword_id=keyword_id)
        if not keyword_check:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                                detail=f"Keyword with ID '{keyword_id}' not found.")

        notes_list = db.get_notes_for_keyword(keyword_id=keyword_id, limit=limit, offset=offset)
        note_counts = db.get_note_counts_for_keywords([keyword_id])
        total = int(note_counts.get(int(keyword_id), len(notes_list)))
        pagination = build_offset_pagination_meta(
            limit=limit,
            offset=offset,
            total=total,
            count=len(notes_list),
        )
        _attach_provenance_bulk(db, notes_list)
        return NotesForKeywordResponse(
            keyword_id=keyword_id,
            notes=[NoteResponse.model_validate(note) for note in notes_list],
            count=len(notes_list),
            limit=limit,
            offset=offset,
            total=total,
            pagination=pagination,
        )
    except HTTPException:
        raise
    except _NOTES_NONCRITICAL_EXCEPTIONS as e:
        handle_db_errors(e, "notes for keyword")

#
# --- End of Notes and Keywords Endpoints ---
########################################################################################################################
