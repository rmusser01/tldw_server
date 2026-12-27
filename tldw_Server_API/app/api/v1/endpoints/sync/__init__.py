# Server_API/app/api/v1/endpoints/sync-endpoint.py
# Description: This code provides a FastAPI endpoint for all Sync operations.
#
# Imports
import asyncio
import json
from dataclasses import asdict
from typing import Annotated, Any

#
# 3rd-party imports
from fastapi import (
    APIRouter,
    Body,
    Depends,
    Header,
    HTTPException,
    Query,
    Request,
    status,
)
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BeforeValidator, ValidationError

import tldw_Server_API.app.core.Sync.v2.factory as _factory
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    User,
    check_rate_limit,
    get_request_user,
)

#
#
#######################################################################################################################
#
# Functions:
# All functions below are endpoints callable via HTTP requests and the corresponding code executed as a result of it.
#
# The router is a FastAPI object that allows us to define multiple endpoints under a single prefix.
# Create a new router instance
from tldw_Server_API.app.api.v1.API_Deps.notes_recovery import NotesPublicationRoute

#
# Local Imports
from tldw_Server_API.app.api.v1.schemas.sync_v2_models import (
    ConflictStatus,
    SyncAttachmentUploadRequest,
    SyncAttachmentUploadResponse,
    SyncBackgroundLeaseRequest,
    SyncBackgroundLeaseResponse,
    SyncBackgroundPolicyPatchRequest,
    SyncBackgroundPolicyResponse,
    SyncBackgroundStatusResponse,
    SyncBlobChunkUploadResponse,
    SyncBlobDownloadManifestResponse,
    SyncBlobUploadCompleteResponse,
    SyncBlobUploadCreateRequest,
    SyncBlobUploadSessionResponse,
    SyncCapabilitiesResponse,
    SyncChatFirstLinkCapturePage,
    SyncChatFirstLinkCaptureRequest,
    SyncChatFrontier,
    SyncConflictListResponse,
    SyncConflictRecord,
    SyncConflictResolveRejectedItem,
    SyncConflictResolveRequest,
    SyncConflictResolveResolvedItem,
    SyncConflictResolveResponse,
    SyncDatasetEnrollRequest,
    SyncDatasetEnrollResponse,
    SyncDeviceAcknowledgmentsRequest,
    SyncDeviceAcknowledgmentsResponse,
    SyncDeviceAuthorizationApproveRequest,
    SyncDeviceAuthorizationCreateRequest,
    SyncDeviceAuthorizationResponse,
    SyncDeviceRegisterRequest,
    SyncDeviceRegisterResponse,
    SyncDeviceResponse,
    SyncDeviceRevokeRequest,
    SyncDeviceUpdateRequest,
    SyncDiagnosticsResponse,
    SyncDomain,
    SyncKeyRecoveryBundleListResponse,
    SyncKeyRecoveryBundleRecord,
    SyncKeyRecoveryBundleRequest,
    SyncKeyRotationCommitRequest,
    SyncKeyRotationPreviewRequest,
    SyncKeyRotationResponse,
    SyncNotesAttachmentBootstrapDiagnosticsResponse,
    SyncNotesFirstLinkCapturePage,
    SyncNotesFirstLinkCaptureRequest,
    SyncNotesFirstLinkPage,
    SyncPersonalContextActivationAcknowledgeRequest,
    SyncPersonalContextActivationAcknowledgeResponse,
    SyncPersonalContextBootstrapErrorDetail,
    SyncPersonalContextBootstrapErrorResponse,
    SyncPersonalContextBootstrapRequest,
    SyncPersonalContextBootstrapResponse,
    SyncPersonalContextLinkCompleteRequest,
    SyncPersonalContextPurgeRequest,
    SyncPersonalContextPurgeResponse,
    SyncProfileBootstrapRequest,
    SyncProfileBootstrapResponse,
    SyncProfileDeviceStatusResponse,
    SyncProfileResponse,
    SyncPullResponse,
    SyncPushAcceptedEnvelope,
    SyncPushConflictEnvelope,
    SyncPushRejectedEnvelope,
    SyncPushRequest,
    SyncPushResponse,
    SyncRepairRequest,
    SyncRepairResponse,
    SyncRestoreManifestResponse,
    SyncRestorePreviewRequest,
    SyncRestorePreviewResponse,
    SyncRetentionCompactRequest,
    SyncRetentionCompactResponse,
    SyncRetentionDryRunRequest,
    SyncRetentionDryRunResponse,
    SyncV2Envelope,
    SyncV2EnvelopeResponse,
)
from tldw_Server_API.app.core.DB_Management.notes_deletion_home import (
    NotesDeletionCleanupPending,
    require_unconfigured_default,
)
from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import LedgerUnavailable
from tldw_Server_API.app.core.DB_Management.Personal_Context_Repository import PurgeRequestIdentity
from tldw_Server_API.app.core.Sync.server_sync_processor import (
    ServerSyncProcessor,  # noqa: F401 - re-exported for callers of the old path
)
from tldw_Server_API.app.core.Sync.v2.errors import (
    SyncIdempotencyConflictError,
    SyncInvalidDomainError,
    SyncStoreError,
)
from tldw_Server_API.app.core.Sync.v2.factory import (
    default_sync_v2_registry,
)
from tldw_Server_API.app.core.Sync.v2.notes_purge_receipts import PurgeError
from tldw_Server_API.app.core.Sync.v2.personal_context_ongoing_contract import (
    PersonalContextExchangeProof,
)
from tldw_Server_API.app.core.Sync.v2.profile import PersonalContextBootstrapError
from tldw_Server_API.app.core.Sync.v2.security import (
    server_trusted_encryption_status_from_env,
)
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service
from tldw_Server_API.app.core.Sync_Contracts.models import (
    SyncDeviceBlobAckCreate,
    SyncDeviceBlobIdAckCreate,
    SyncDeviceDomainAckCreate,
    SyncEnvelopeCreate,
)
from tldw_Server_API.app.core.Utils.pydantic_compat import model_dump_compat

from .notes_purge_routes import install_notes_purge_routes
from .owned_workspace_sync import install as install_owned_workspaces
from .personal_collections import install_exchange as install_personal_collections
from .prompt_artifact_sync import install as install_prompt_artifacts
from .reading_bookmark_sync import install as install_reading_bookmarks
from .research_quick_note_sync import install as install_quick_notes
from .research_source_sync import install as install_research_sources

router = APIRouter(route_class=NotesPublicationRoute)


def _sync_user_id(user: User) -> str:
    user_id = getattr(user, "id_str", "") or str(getattr(user, "id", "") or "")
    return user_id or user.username


_default_sync_v2_registry = default_sync_v2_registry


def get_sync_v2_service(
    user: User = Depends(get_request_user),
) -> SyncV2Service:
    """Build the per-user Sync v2 service dependency."""

    return _factory.sync_v2_service_for_user(_sync_user_id(user))


def get_sync_v2_profile_service(
    user: User = Depends(get_request_user),
) -> SyncV2Service | None:
    """Build a profile service only when Sync v2 storage already exists."""

    user_id = _sync_user_id(user)
    service = _factory.existing_sync_v2_service_for_user(user_id)
    if service is None:
        try:
            require_unconfigured_default(user_id)
        except LedgerUnavailable as exc:
            raise _safe_sync_v2_http_error(exc, user_id=user_id) from exc
        return None
    return service


install_reading_bookmarks(router, get_sync_v2_service, _sync_user_id)
install_owned_workspaces(router, get_sync_v2_service, _sync_user_id)
install_research_sources(router, get_sync_v2_service, _sync_user_id)
install_quick_notes(router, get_sync_v2_service, _sync_user_id)
install_personal_collections(router, get_sync_v2_service, _sync_user_id)
install_prompt_artifacts(router, get_sync_v2_service, _sync_user_id)


def _personal_context_http_error(exc: PersonalContextBootstrapError) -> HTTPException:
    personal_context_errors = {
        "personal_context_bootstrap_unavailable": (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Personal Context bootstrap is unavailable.",
        ),
        "personal_context_device_unavailable": (
            status.HTTP_404_NOT_FOUND,
            "Requested Sync device was not found or is not accessible.",
        ),
        "personal_context_authority_invalid": (
            status.HTTP_400_BAD_REQUEST,
            "Personal Context authority identifier is invalid.",
        ),
        "personal_context_capability_unavailable": (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Personal Context bootstrap capability is unavailable.",
        ),
        "personal_context_schema_incompatible": (
            status.HTTP_409_CONFLICT,
            "Personal Context schema is incompatible with this server.",
        ),
        "personal_context_quota_incompatible": (
            status.HTTP_409_CONFLICT,
            "Personal Context quotas are incompatible with this server.",
        ),
        "personal_context_key_custody_unavailable": (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Personal Context key custody is unavailable.",
        ),
        "personal_context_snapshot_unavailable": (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Personal Context bootstrap snapshot is unavailable.",
        ),
        "personal_context_snapshot_unstable": (
            status.HTTP_409_CONFLICT,
            "Personal Context changed during bootstrap; retry the request.",
        ),
        "personal_context_projection_incomplete": (
            status.HTTP_409_CONFLICT,
            "Personal Context Sync projection is incomplete; repair Sync and retry bootstrap.",
        ),
        "personal_context_purge_generation_stale": (
            status.HTTP_409_CONFLICT,
            "Personal Context purge generation is stale.",
        ),
        "personal_context_purge_acknowledgment_required": (
            status.HTTP_409_CONFLICT,
            "Personal Context purge must be acknowledged before linking.",
        ),
        "personal_context_link_unavailable": (
            status.HTTP_409_CONFLICT,
            "Personal Context bootstrap link is unavailable.",
        ),
        "personal_context_link_binding_stale": (
            status.HTTP_409_CONFLICT,
            "Personal Context bootstrap link binding is stale.",
        ),
        "personal_context_bootstrap_cursor_stale": (
            status.HTTP_409_CONFLICT,
            "Personal Context bootstrap cursor is stale.",
        ),
        "personal_context_authority_mismatch": (
            status.HTTP_409_CONFLICT,
            "Personal Context authority does not match the existing profile.",
        ),
    }
    reason_code = exc.reason_code
    status_code, message = personal_context_errors.get(
        reason_code,
        (
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "Personal Context bootstrap failed.",
        ),
    )
    detail: dict[str, object] = {
        "error_code": reason_code,
        "message": message,
    }
    if exc.attention is not None:
        try:
            validated = SyncPersonalContextBootstrapErrorDetail.model_validate(
                {**detail, "attention": exc.attention}
            )
        except ValidationError as validation_error:
            logger.bind(
                reason_code=reason_code,
                exception_type=type(validation_error).__name__,
            ).warning("Discarded invalid Personal Context attention metadata")
        else:
            validated_attention = validated.attention
            if validated_attention is not None:
                detail["attention"] = validated_attention.model_dump(mode="json")
    return HTTPException(status_code=status_code, detail=detail)


def _signed_purge_http_error(lowered: str) -> HTTPException | None:
    """Map one fixed purge or activation refusal to its public error, or None for any other failure."""

    if lowered in {
        "personal_context_purge_ack_signature_invalid",
        "personal_context_purge_ack_signature_malformed",
        "personal_context_purge_ack_signature_required",
    }:
        return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail={"code": lowered})
    if lowered in {
        "personal_context_purge_barrier_unavailable",
        "personal_context_purge_relay_active",
        "personal_context_purge_retention_pending",
    }:
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": lowered, "retryable": True},
        )
    purge_refusals = {
        "personal context purge acknowledgment does not match a barrier": (409, "personal_context_purge_ack_mismatch"),
        "personal context purge acknowledgment identity changed": (409, "personal_context_purge_ack_identity_changed"),
        "personal context purge requires an isolated acknowledgment": (400, "personal_context_purge_ack_not_isolated"),
        "personal_context_purge_backend_unsupported": (409, "personal_context_purge_backend_unsupported"),
    }
    if lowered in purge_refusals:
        status_code, code = purge_refusals[lowered]
        return HTTPException(status_code=status_code, detail={"code": code})
    if lowered in {
        "personal_context_ongoing_sync_unavailable",
        "personal_context_purge_acknowledgment_required",
    }:
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail={"code": lowered})
    return None


def _safe_sync_v2_http_error(exc: Exception, **context: object) -> HTTPException:
    safe_context = {
        key: value
        for key, value in context.items()
        if value not in (None, "")
    }
    logger.bind(error_type=type(exc).__name__, **safe_context).warning(
        "Sync v2 request failed"
    )
    if isinstance(exc, LedgerUnavailable):
        pending = isinstance(exc, NotesDeletionCleanupPending)
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "notes_purge_cleanup_pending" if pending else "notes_purge_recovery_unavailable",
                "message": "Notes Sync is paused pending cleanup." if pending else "Notes Sync is paused for recovery.",
            },
        )
    if isinstance(exc, SyncIdempotencyConflictError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "sync_idempotency_conflict",
                "message": "Sync idempotency key was reused with different content.",
            },
        )
    if isinstance(exc, SyncInvalidDomainError):
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error_code": "sync_invalid_domain",
                "message": "Sync domain is not valid for the requested dataset.",
            },
        )
    if isinstance(exc, PersonalContextBootstrapError):
        return _personal_context_http_error(exc)
    if isinstance(exc, PurgeError):
        return HTTPException(status_code=exc.http, detail={"error_code": exc.code})
    if isinstance(exc, SyncStoreError):
        lowered = str(exc).lower()
        if lowered == "notes_first_link_source_changed":
            return HTTPException(status_code=409, detail={"error_code": "notes_first_link_source_changed"})
        if lowered in {"notes_inventory_unavailable", "notes_first_link_unavailable"}:
            return HTTPException(status_code=503, detail={"error_code": lowered})
        if (purge_error := _signed_purge_http_error(lowered)) is not None:
            return purge_error
        if "personal_context_activation_required" in lowered:
            return HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "error_code": "personal_context_activation_required",
                    "message": "An active Personal Context exchange is required.",
                },
            )
        notes_task_activation_errors = {
            "notes_task_sync_domains_incomplete": (
                status.HTTP_400_BAD_REQUEST,
                "Both Notes task Sync domains must be requested together.",
            ),
            "notes_task_sync_enrollment_invalid": (
                status.HTTP_400_BAD_REQUEST,
                "Notes task Sync requires the default personal Notes dataset.",
            ),
            "notes_task_sync_disable_forbidden": (
                status.HTTP_409_CONFLICT,
                "Active Notes task Sync domains cannot be removed by re-enrollment.",
            ),
            "notes_task_activation_unavailable": (
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "Notes task Sync activation components are unavailable.",
            ),
            "notes_task_sync_not_ready": (
                status.HTTP_409_CONFLICT,
                "Notes task Sync is not ready for this dataset.",
            ),
        }
        for error_code, (status_code, message) in notes_task_activation_errors.items():
            if error_code in lowered:
                return HTTPException(
                    status_code=status_code,
                    detail={"error_code": error_code, "message": message},
                )
        pull_errors = {
            "chat_attachment_upgrade_required": (409, "Update this client to sync saved Chat attachments."),
            "sync_pull_token_invalid": (
                status.HTTP_400_BAD_REQUEST,
                "The Sync pull token is invalid.",
            ),
            "sync_pull_token_too_large": (
                status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                "The Sync pull token exceeds the server size limit.",
            ),
            "sync_pull_restart_required": (
                status.HTTP_409_CONFLICT,
                "Sync negotiation changed; restart the pull from a stable cursor.",
            ),
            "sync_device_adapter_version_not_supported": (
                status.HTTP_400_BAD_REQUEST,
                "The device and server have no mutually supported adapter version.",
            ),
        }
        for error_code, (status_code, message) in pull_errors.items():
            if error_code in lowered:
                return HTTPException(
                    status_code=status_code,
                    detail={"error_code": error_code, "message": message},
                )
        if lowered == "sync domain acknowledgment exceeds the delivered watermark":
            return HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "error_code": "sync_ack_exceeds_delivered_watermark",
                    "message": "Pull the requested changes on this device before acknowledging them.",
                },
            )
        if lowered == "sync blob upload session has expired":
            return HTTPException(
                status_code=status.HTTP_410_GONE,
                detail={
                    "error_code": "sync_blob_upload_expired",
                    "message": "The upload session expired. Start a new upload.",
                },
            )
        blob_id_ack_errors = {
            "sync_blob_id_ack_adapter_v2_required": (
                status.HTTP_400_BAD_REQUEST,
                "Blob-ID acknowledgment requires negotiated attachment adapter v2.",
            ),
            "sync_blob_id_ack_not_authorized": (
                status.HTTP_404_NOT_FOUND,
                "Requested Sync blob was not found or is not accessible.",
            ),
            "sync_blob_id_ack_digest_mismatch": (
                status.HTTP_400_BAD_REQUEST,
                "Blob-ID acknowledgment digest does not match immutable blob metadata.",
            ),
            "sync_blob_id_ack_digest_immutable": (
                status.HTTP_409_CONFLICT,
                "Stored Blob-ID acknowledgment digest is immutable.",
            ),
        }
        for error_code, (status_code, message) in blob_id_ack_errors.items():
            if error_code in lowered:
                return HTTPException(
                    status_code=status_code,
                    detail={"error_code": error_code, "message": message},
                )
        if "reserved device identifier" in lowered:
            return HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "reserved_device_id",
                    "message": "The requested Sync device identifier is reserved.",
                },
            )
        if "sync_reserved_dataset_enrollment" in lowered:
            return HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "sync_reserved_dataset_enrollment",
                    "message": "Reserved Sync dataset capabilities require profile bootstrap.",
                },
            )
        if "sync_blob_transfer_not_supported" in lowered:
            return HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail={
                    "error_code": "sync_blob_transfer_not_supported",
                    "message": "Sync v2 M1 does not support binary blob transfer.",
                },
            )
        if "sync_encryption_attestation_required" in lowered:
            return HTTPException(
                status_code=status.HTTP_412_PRECONDITION_FAILED,
                detail={
                    "error_code": "sync_encryption_attestation_required",
                    "message": (
                        "Sync v2 M1 requires deployment-level at-rest encryption "
                        "coverage before profile bootstrap or dataset enrollment."
                    ),
                },
            )
        restore_limit_messages = {
            "sync_restore_candidate_limit_exceeded": (
                "Sync restore preview exceeds the server candidate limit."
            ),
            "sync_restore_action_limit_exceeded": (
                "Sync restore preview exceeds the server action limit."
            ),
            "sync_restore_group_limit_exceeded": (
                "Sync restore mutation group exceeds the server size limit."
            ),
        }
        for error_code, message in restore_limit_messages.items():
            if error_code in lowered:
                return HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail={"error_code": error_code, "message": message},
                )
        if "sync_attachment_bootstrap_sample_limit_exceeded" in lowered:
            return HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail={
                    "error_code": "sync_attachment_bootstrap_sample_limit_exceeded",
                    "message": "Attachment bootstrap diagnostics exceed the sample limit.",
                },
            )
        if "sync_attachment_bootstrap_sample_limit_invalid" in lowered:
            return HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "sync_attachment_bootstrap_sample_limit_invalid",
                    "message": "Attachment bootstrap diagnostics parameters are invalid.",
                },
            )
        attachment_diagnostic_limits = {
            "sync_attachment_diagnostic_category_sample_limit_exceeded": (
                "Attachment diagnostics exceed the per-category sample limit."
            ),
            "sync_attachment_diagnostic_total_sample_limit_exceeded": (
                "Attachment diagnostics exceed the total response sample limit."
            ),
        }
        for error_code, message in attachment_diagnostic_limits.items():
            if error_code in lowered:
                return HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail={"error_code": error_code, "message": message},
                )
        if "attachment payload exceeds" in lowered:
            return HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail={
                    "error_code": "sync_attachment_too_large",
                    "message": "Sync attachment exceeds the server size limit.",
                },
            )
        if "blob chunk exceeds" in lowered:
            return HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail={
                    "error_code": "sync_blob_chunk_too_large",
                    "message": "Sync blob chunk exceeds the server size limit.",
                },
            )
        if "quota" in lowered:
            return HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail={
                    "error_code": "sync_blob_quota_exceeded",
                    "message": "Sync blob quota would be exceeded.",
                },
            )
        if (
            "invalid sync cursor" in lowered
            or "page_size" in lowered
            or "resolution envelope" in lowered
            or "payload exceeds" in lowered
            or "chunk" in lowered
            or "hash" in lowered
            or "bootstrap mode" in lowered
            or "requested unsupported domains" in lowered
            or "client_family" in lowered
            or "client_profile_id" in lowered
            or "adapter version capabilities" in lowered
            or "key recovery bundle" in lowered
            or "key rotation" in lowered
            or "wrapping metadata" in lowered
            or "key purpose" in lowered
        ):
            return HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "sync_validation_failed",
                    "message": "Sync request parameters are invalid.",
                },
            )
        if "already belongs" in lowered:
            return HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "error_code": "sync_resource_conflict",
                    "message": "Sync resource conflicts with an existing registration.",
                },
            )
        not_found_markers = (
            "not found or is not accessible",
            "not found:",
            "was not found",
            "not accessible",
        )
        if any(marker in lowered for marker in not_found_markers):
            return HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "error_code": "sync_resource_not_found",
                    "message": "Requested sync resource was not found or is not accessible.",
                },
            )
        return HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error_code": "sync_store_error",
                "message": "Internal sync storage error while processing request.",
            },
        )
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail={
            "error_code": "sync_internal_error",
            "message": "Internal server error while processing sync request.",
        },
    )


async def _read_limited_sync_blob_chunk(raw_request: Request, *, max_bytes: int) -> bytes:
    """Read a raw blob chunk without unbounded request-body buffering."""

    if max_bytes < 1:
        raise SyncStoreError("Sync blob chunk exceeds the server size limit")
    content_length = raw_request.headers.get("content-length")
    if content_length is not None:
        try:
            declared_size = int(content_length)
        except ValueError as exc:
            raise SyncStoreError("Sync blob chunk size is invalid") from exc
        if declared_size > max_bytes:
            raise SyncStoreError("Sync blob chunk exceeds the server size limit")

    chunks: list[bytes] = []
    total_size = 0
    async for chunk in raw_request.stream():
        if not chunk:
            continue
        total_size += len(chunk)
        if total_size > max_bytes:
            raise SyncStoreError("Sync blob chunk exceeds the server size limit")
        chunks.append(chunk)
    return b"".join(chunks)


def _parse_sync_key_rotation_commit_request(
    payload: Any = Body(...),
) -> SyncKeyRotationCommitRequest:
    try:
        request: SyncKeyRotationCommitRequest = SyncKeyRotationCommitRequest.model_validate(payload)
        return request
    except ValidationError as exc:
        logger.bind(error_type=type(exc).__name__, endpoint="sync_key_rotation_commit").warning(
            "Sync v2 request validation failed"
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "error_code": "sync_validation_failed",
                "message": "Sync request parameters are invalid.",
            },
        ) from exc


def _core_envelope_from_api(envelope: SyncV2Envelope) -> SyncEnvelopeCreate:
    payload = model_dump_compat(
        envelope,
        exclude={
            "envelope_id",
            "server_cursor",
            "server_sequence",
            "received_at_server",
            "server_timestamp",
            "status",
            "apply_status",
            "encryption_policy",
            "authority",
        },
    )
    return SyncEnvelopeCreate(**payload)


def _api_envelope_from_core(
    envelope: Any,
    *,
    encryption_policy: str = "client_private_v1",
) -> SyncV2EnvelopeResponse:
    payload = asdict(envelope)
    routing_metadata = dict(payload.get("routing_metadata") or {})
    for key in (
        "notes_folder_origin_provenance",
        "notes_ingestion_expected_product_version",
        "notes_keyword_merge_response",
    ):
        routing_metadata.pop(key, None)
    payload["routing_metadata"] = routing_metadata
    payload["encryption_policy"] = encryption_policy
    return SyncV2EnvelopeResponse(**payload)


def _api_conflict_from_core(conflict: Any) -> SyncConflictRecord:
    return SyncConflictRecord(**asdict(conflict))


def _api_capabilities_from_core(capabilities: Any) -> SyncCapabilitiesResponse:
    return SyncCapabilitiesResponse(**asdict(capabilities))


def _validate_personal_context_query_proof(
    activation_epoch: str | None,
    continuity_token: str | None,
) -> PersonalContextExchangeProof | None:
    """Reject incomplete version-one exchange proofs before service access."""

    if activation_epoch is None and continuity_token is None:
        return None
    if activation_epoch is not None and continuity_token is not None:
        try:
            return PersonalContextExchangeProof(
                ongoing_sync_version=1,
                activation_epoch=activation_epoch,
                continuity_token=continuity_token,
            )
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={
                    "error_code": "personal_context_exchange_invalid",
                    "message": "Personal Context exchange proof is invalid.",
                },
            ) from exc
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail={
            "error_code": "personal_context_exchange_incomplete",
            "message": "Personal Context activation epoch and continuity token must appear together.",
        },
    )


def _api_profile_from_core(profile: Any) -> SyncProfileResponse:
    return SyncProfileResponse(**asdict(profile))


def _api_bootstrap_profile_from_core(profile: Any) -> SyncProfileBootstrapResponse:
    return SyncProfileBootstrapResponse(**asdict(profile))


def _api_attachment_bootstrap_diagnostics_from_core(
    diagnostics: Any,
) -> SyncNotesAttachmentBootstrapDiagnosticsResponse:
    return SyncNotesAttachmentBootstrapDiagnosticsResponse(**asdict(diagnostics))


def _api_empty_attachment_bootstrap_diagnostics(
    *,
    dry_run: bool,
) -> SyncNotesAttachmentBootstrapDiagnosticsResponse:
    """Return diagnostics without initializing Sync v2 storage."""

    diagnostics: SyncNotesAttachmentBootstrapDiagnosticsResponse = (
        SyncNotesAttachmentBootstrapDiagnosticsResponse.model_validate({"state": "not_started", "dry_run": dry_run})
    )
    return diagnostics


def _api_blob_session_from_core(session: Any) -> SyncBlobUploadSessionResponse:
    return SyncBlobUploadSessionResponse(**asdict(session))


def _api_device_from_core(device: Any) -> SyncDeviceResponse:
    return SyncDeviceResponse(**asdict(device))


def _api_device_authorization_from_core(
    authorization: Any,
) -> SyncDeviceAuthorizationResponse:
    return SyncDeviceAuthorizationResponse(**asdict(authorization))


def _api_device_acknowledgments_from_core(
    acknowledgments: Any,
) -> SyncDeviceAcknowledgmentsResponse:
    return SyncDeviceAcknowledgmentsResponse(**asdict(acknowledgments))


def _api_background_policy_from_core(policy: Any) -> SyncBackgroundPolicyResponse:
    return SyncBackgroundPolicyResponse(**asdict(policy))


def _api_background_lease_from_core(lease: Any) -> SyncBackgroundLeaseResponse:
    return SyncBackgroundLeaseResponse(**asdict(lease))


def _api_background_status_from_core(status: Any) -> SyncBackgroundStatusResponse:
    return SyncBackgroundStatusResponse(**asdict(status))


def _api_retention_dry_run_from_core(result: Any) -> SyncRetentionDryRunResponse:
    return SyncRetentionDryRunResponse(**asdict(result))


def _api_retention_compact_from_core(result: Any) -> SyncRetentionCompactResponse:
    return SyncRetentionCompactResponse(**asdict(result))


def _api_diagnostics_from_core(result: Any) -> SyncDiagnosticsResponse:
    return SyncDiagnosticsResponse(**asdict(result))


def _api_empty_profile(user_id: str, device_id: str | None) -> SyncProfileResponse:
    encryption_status = server_trusted_encryption_status_from_env()
    device = None
    if device_id is not None:
        device = SyncProfileDeviceStatusResponse(device_id=device_id, registered=False)
    return SyncProfileResponse(
        protocol_version="sync-v2-m1",
        min_supported_protocol_version="sync-v2-m1",
        profile_bootstrapped=False,
        user_id=user_id,
        active_dataset_id=None,
        device=device,
        dataset=None,
        server_cursor=0,
        capabilities=SyncCapabilitiesResponse.model_validate(
            {"encryption": encryption_status.encryption, "warnings": encryption_status.warnings}
        ),
        domain_status=[],
        warnings=list(encryption_status.warnings),
    )


def _api_key_record_metadata(record: Any) -> dict[str, Any]:
    return {
        "key_record_id": record.key_record_id,
        "dataset_id": record.dataset_id,
        "device_id": record.device_id,
        "key_purpose": record.key_purpose,
        "recovery_hint": record.recovery_hint,
        "rotation_of_key_record_id": record.rotation_of_key_record_id,
        "encryption_policy": record.encryption_policy,
        "key_epoch": record.key_epoch,
        "active_from_server_sequence": record.active_from_server_sequence,
        "superseded_at": record.superseded_at,
        "wrapped_for": record.wrapped_for,
        "rewrap_status": record.rewrap_status,
        "created_at": record.created_at,
    }


def _api_key_record_export(record: Any) -> SyncKeyRecoveryBundleRecord:
    return SyncKeyRecoveryBundleRecord(
        key_record_id=record.key_record_id,
        dataset_id=record.dataset_id,
        device_id=record.device_id,
        key_purpose=record.key_purpose,
        wrapped_key_blob=record.wrapped_key_blob,
        kdf_metadata=record.kdf_metadata,
        recovery_hint=record.recovery_hint,
        rotation_of_key_record_id=record.rotation_of_key_record_id,
        created_at=record.created_at,
        revoked_at=record.revoked_at,
        encryption_policy=record.encryption_policy,
        key_epoch=record.key_epoch,
        active_from_server_sequence=record.active_from_server_sequence,
        superseded_at=record.superseded_at,
        wrapped_for=record.wrapped_for,
        rewrap_status=record.rewrap_status,
    )


@router.get(
    "/capabilities",
    response_model=SyncCapabilitiesResponse,
    summary="Return Sync v2 protocol capabilities",
)
def get_sync_v2_capabilities(
    dataset_id: str | None = Query(None),
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
) -> SyncCapabilitiesResponse:
    user_id = _sync_user_id(user)
    try:
        capabilities = service.capabilities(
            user_id=user_id,
            dataset_id=dataset_id,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=user_id,
            dataset_id=dataset_id,
        ) from exc
    return _api_capabilities_from_core(capabilities)


@router.get(
    "/profile",
    response_model=SyncProfileResponse,
    summary="Return Sync v2 M1 profile state",
)
def get_sync_v2_profile(
    device_id: str | None = Query(None),
    user: User = Depends(get_request_user),
    service: SyncV2Service | None = Depends(get_sync_v2_profile_service),
):
    user_id = _sync_user_id(user)
    if service is None:
        return _api_empty_profile(user_id, device_id)
    try:
        profile = service.profile(
            user_id=user_id,
            device_id=device_id,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=user_id,
            device_id=device_id,
        ) from exc
    return _api_profile_from_core(profile)


@router.get(
    "/profile/attachment-bootstrap",
    response_model=SyncNotesAttachmentBootstrapDiagnosticsResponse,
    summary="Return bounded Notes attachment bootstrap diagnostics",
    dependencies=[Depends(check_rate_limit)],
)
def get_sync_v2_attachment_bootstrap_diagnostics(
    dataset_id: str | None = Query(None),
    sample_limit: int = Query(0),
    dry_run: bool = Query(False),
    user: User = Depends(get_request_user),
    service: SyncV2Service | None = Depends(get_sync_v2_profile_service),
) -> SyncNotesAttachmentBootstrapDiagnosticsResponse:
    user_id = _sync_user_id(user)
    if sample_limit < 0:
        raise _safe_sync_v2_http_error(
            SyncStoreError("sync_attachment_bootstrap_sample_limit_invalid"),
            user_id=user_id,
            dataset_id=dataset_id,
        )
    if sample_limit > 100:
        raise _safe_sync_v2_http_error(
            SyncStoreError("sync_attachment_bootstrap_sample_limit_exceeded"),
            user_id=user_id,
            dataset_id=dataset_id,
        )
    if service is None:
        return _api_empty_attachment_bootstrap_diagnostics(dry_run=dry_run)
    try:
        diagnostics = service.notes_attachment_bootstrap_diagnostics(
            user_id=user_id,
            dataset_id=dataset_id,
            sample_limit=sample_limit,
            dry_run=dry_run,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=user_id,
            dataset_id=dataset_id,
        ) from exc
    return _api_attachment_bootstrap_diagnostics_from_core(diagnostics)


@router.post(
    "/profile/bootstrap",
    response_model=SyncProfileBootstrapResponse,
    summary="Bootstrap a Sync v2 M1 Chatbook profile",
)
def bootstrap_sync_v2_profile(
    request: SyncProfileBootstrapRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        profile = service.bootstrap_profile(
            user_id=_sync_user_id(user),
            mode=request.mode,
            device_id=request.device_id,
            device_name=request.device_name,
            client_profile_id=request.client_profile_id,
            client_family=request.client_family,
            client_instance=request.client_instance,
            requested_domains=request.requested_domains,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            device_id=request.device_id,
            mode=request.mode,
        ) from exc
    return _api_bootstrap_profile_from_core(profile)


@router.post(
    "/personal-context/bootstrap",
    response_model=SyncPersonalContextBootstrapResponse,
    responses={409: {"model": SyncPersonalContextBootstrapErrorResponse}},
    summary="Bootstrap canonical Personal Context for one registered device",
    dependencies=[Depends(check_rate_limit)],
)
def bootstrap_sync_v2_personal_context(
    request: SyncPersonalContextBootstrapRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
) -> SyncPersonalContextBootstrapResponse:
    """Return the canonical profile snapshot and wrapped Sync integrity key."""

    user_id = _sync_user_id(user)
    try:
        snapshot = service.bootstrap_personal_context(
            user_id=user_id,
            device_id=request.device_id,
            required_schema_version=request.required_schema_version,
            required_quotas=request.required_quotas,
            expected_purge_generation=request.expected_purge_generation,
            ongoing_sync_version=request.ongoing_sync_version,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(exc, user_id=user_id, device_id=request.device_id) from exc
    return SyncPersonalContextBootstrapResponse(
        dataset_id=snapshot.dataset_id,
        authority_id=snapshot.authority_id,
        manifest=snapshot.manifest.model_dump(mode="json"),
        scopes=[item.model_dump(mode="json") for item in snapshot.scopes],
        records=[item.model_dump(mode="json") for item in snapshot.records],
        proposals=[item.model_dump(mode="json") for item in snapshot.proposals],
        purge_generation=snapshot.purge_generation,
        schema_version=snapshot.schema_version,
        quotas=snapshot.quotas,
        cursor=snapshot.cursor,
        sync_transport_cursor=snapshot.sync_transport_cursor,
        integrity_key_id=snapshot.integrity_key.integrity_key_id,
        key_record_id=snapshot.integrity_key.key_record_id,
        wrapped_key_blob=snapshot.integrity_key.wrapped_key_blob,
        activation=snapshot.activation,
        personal_context_exchange=snapshot.personal_context_exchange,
    )


@router.post(
    "/personal-context/complete",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Record one device's completed Personal Context reconciliation",
    dependencies=[Depends(check_rate_limit)],
)
def complete_sync_v2_personal_context(
    request: SyncPersonalContextLinkCompleteRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
) -> None:
    """Commit one device's receipt for the exact reconciled profile snapshot."""

    user_id = _sync_user_id(user)
    try:
        service.complete_personal_context_link(
            user_id=user_id,
            device_id=request.device_id,
            dataset_id=request.dataset_id,
            bootstrap_cursor=request.bootstrap_cursor,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc, user_id=user_id, dataset_id=request.dataset_id, device_id=request.device_id
        ) from exc


@router.post(
    "/devices/register",
    response_model=SyncDeviceRegisterResponse,
    summary="Register or refresh a Sync v2 device",
)
def register_sync_v2_device(
    request: SyncDeviceRegisterRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        registration = service.register_device(
            user_id=_sync_user_id(user),
            device_id=request.device_id,
            display_name=request.display_name,
            client_type=request.client_type,
            client_version=request.client_version,
            capabilities=request.capabilities,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            device_id=request.device_id,
        ) from exc
    return SyncDeviceRegisterResponse(
        device_id=registration.device.device_id,
        server_capabilities=_api_capabilities_from_core(registration.server_capabilities),
        required_actions=registration.required_actions,
        registered_at=registration.device.registered_at,
        last_seen_at=registration.device.last_seen_at,
    )


@router.get(
    "/devices",
    response_model=list[SyncDeviceResponse],
    summary="List Sync v2 devices for the authenticated user",
)
def list_sync_v2_devices(
    include_revoked: bool = Query(False),
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        devices = service.list_devices(
            user_id=_sync_user_id(user),
            include_revoked=include_revoked,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            include_revoked=include_revoked,
        ) from exc
    return [_api_device_from_core(device) for device in devices]


@router.patch(
    "/devices/{device_id}",
    response_model=SyncDeviceResponse,
    summary="Update Sync v2 device metadata",
)
def update_sync_v2_device(
    device_id: str,
    request: SyncDeviceUpdateRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        device = service.update_device(
            user_id=_sync_user_id(user),
            device_id=device_id,
            display_name=request.display_name,
            user_label=request.user_label,
            client_version=request.client_version,
            capabilities=request.capabilities,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            device_id=device_id,
        ) from exc
    return _api_device_from_core(device)


@router.post(
    "/devices/{device_id}/pause",
    response_model=SyncDeviceResponse,
    summary="Pause a Sync v2 device",
)
def pause_sync_v2_device(
    device_id: str,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        device = service.pause_device(
            user_id=_sync_user_id(user),
            device_id=device_id,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            device_id=device_id,
        ) from exc
    return _api_device_from_core(device)


@router.post(
    "/devices/{device_id}/resume",
    response_model=SyncDeviceResponse,
    summary="Resume a paused Sync v2 device",
)
def resume_sync_v2_device(
    device_id: str,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        device = service.resume_device(
            user_id=_sync_user_id(user),
            device_id=device_id,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            device_id=device_id,
        ) from exc
    return _api_device_from_core(device)


@router.post(
    "/devices/{device_id}/revoke",
    response_model=SyncDeviceResponse,
    summary="Revoke a Sync v2 device",
)
def revoke_sync_v2_device(
    device_id: str,
    request: SyncDeviceRevokeRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        device = service.revoke_device(
            user_id=_sync_user_id(user),
            device_id=device_id,
            reason=request.reason,
            revoke_key_records=request.revoke_key_records,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            device_id=device_id,
        ) from exc
    return _api_device_from_core(device)


@router.post(
    "/device-authorizations",
    response_model=SyncDeviceAuthorizationResponse,
    summary="Create a pending Sync v2 device authorization",
)
def create_sync_v2_device_authorization(
    request: SyncDeviceAuthorizationCreateRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        authorization = service.create_device_authorization(
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            device_id=request.device_id,
            authorization_method=request.authorization_method,
            idempotency_key=request.idempotency_key,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            device_id=request.device_id,
        ) from exc
    return _api_device_authorization_from_core(authorization)


@router.post(
    "/device-authorizations/{authorization_id}/approve",
    response_model=SyncDeviceAuthorizationResponse,
    summary="Approve a pending Sync v2 device authorization",
)
def approve_sync_v2_device_authorization(
    authorization_id: str,
    request: SyncDeviceAuthorizationApproveRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        authorization = service.approve_device_authorization(
            authorization_id,
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            approving_device_id=request.approving_device_id,
            idempotency_key=request.idempotency_key,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            authorization_id=authorization_id,
        ) from exc
    return _api_device_authorization_from_core(authorization)


@router.post(
    "/device-acknowledgments",
    response_model=SyncDeviceAcknowledgmentsResponse,
    summary="Record Sync v2 device application and blob acknowledgments",
    responses={403: {"description": "Signed Personal Context purge acknowledgment proof was refused."}},
)
def acknowledge_sync_v2_device_state(
    request: SyncDeviceAcknowledgmentsRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
    purge_signature: Annotated[str | None, Header(alias="X-TLDW-Personal-Context-Purge-Ack")] = None,
):
    try:
        acknowledgments = service.acknowledge_device_state(
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            device_id=request.device_id,
            domain_acks=[
                SyncDeviceDomainAckCreate(
                    dataset_id=request.dataset_id,
                    device_id=request.device_id,
                    domain=ack.domain,
                    adapter_version=ack.adapter_version,
                    through_server_sequence=ack.through_server_sequence,
                    applied_at=ack.applied_at,
                    idempotency_key=ack.idempotency_key,
                )
                for ack in request.domain_acks
            ],
            blob_acks=[
                SyncDeviceBlobAckCreate(
                    dataset_id=request.dataset_id,
                    device_id=request.device_id,
                    attachment_id=ack.attachment_id,
                    payload_hash=ack.payload_hash,
                    verified_at=ack.verified_at,
                    idempotency_key=ack.idempotency_key,
                )
                for ack in request.blob_acks
            ],
            blob_id_acks=[
                SyncDeviceBlobIdAckCreate(
                    dataset_id=request.dataset_id,
                    device_id=request.device_id,
                    blob_id=ack.blob_id,
                    payload_hash=ack.payload_hash,
                    verified_at=ack.verified_at,
                    idempotency_key=ack.idempotency_key,
                )
                for ack in request.blob_id_acks
            ],
            **({"purge_signature": purge_signature} if purge_signature is not None else {}),
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            device_id=request.device_id,
        ) from exc
    return _api_device_acknowledgments_from_core(acknowledgments)


@router.get(
    "/background-policy",
    response_model=SyncBackgroundPolicyResponse,
    summary="Return Sync v2 background sync policy for a dataset/device",
)
def get_sync_v2_background_policy(
    dataset_id: str = Query(...),
    device_id: str = Query(...),
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        policy = service.get_background_policy(
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            device_id=device_id,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            device_id=device_id,
        ) from exc
    return _api_background_policy_from_core(policy)


@router.patch(
    "/background-policy",
    response_model=SyncBackgroundPolicyResponse,
    summary="Update Sync v2 background sync policy for a dataset/device",
)
def update_sync_v2_background_policy(
    request: SyncBackgroundPolicyPatchRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        policy = service.update_background_policy(
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            device_id=request.device_id,
            enabled=request.enabled,
            minimum_interval_seconds=request.minimum_interval_seconds,
            backoff_floor_seconds=request.backoff_floor_seconds,
            max_batch_size=request.max_batch_size,
            max_blob_bytes_per_run=request.max_blob_bytes_per_run,
            respect_metered_networks=request.respect_metered_networks,
            maintenance_window=request.maintenance_window,
            paused_reason=request.paused_reason,
            pending_local_changes=request.pending_local_changes,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            device_id=request.device_id,
        ) from exc
    return _api_background_policy_from_core(policy)


@router.post(
    "/background-leases",
    response_model=SyncBackgroundLeaseResponse,
    summary="Acquire or refresh a Sync v2 background sync lease",
)
def acquire_sync_v2_background_lease(
    request: SyncBackgroundLeaseRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        lease = service.acquire_background_lease(
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            device_id=request.device_id,
            lease_id=request.lease_id,
            ttl_seconds=request.ttl_seconds,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            device_id=request.device_id,
        ) from exc
    return _api_background_lease_from_core(lease)


@router.get(
    "/background-status",
    response_model=SyncBackgroundStatusResponse,
    summary="Return Sync v2 background sync status for a dataset/device",
)
def get_sync_v2_background_status(
    dataset_id: str = Query(...),
    device_id: str = Query(...),
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        background_status = service.background_status(
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            device_id=device_id,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            device_id=device_id,
        ) from exc
    return _api_background_status_from_core(background_status)


@router.get(
    "/diagnostics",
    response_model=SyncDiagnosticsResponse,
    summary="Return redacted Sync v2 diagnostics for a dataset",
)
def get_sync_v2_diagnostics(
    dataset_id: str = Query(...),
    device_id: str | None = Query(None),
    retention_limit: int | None = Query(None, ge=1),
    attachment_sample_limit: int = Query(0, ge=0),
    attachment_total_sample_limit: int = Query(500, ge=0),
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        diagnostics = service.diagnostics(
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            device_id=device_id,
            retention_limit=retention_limit,
            attachment_sample_limit=attachment_sample_limit,
            attachment_total_sample_limit=attachment_total_sample_limit,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            device_id=device_id,
        ) from exc
    return _api_diagnostics_from_core(diagnostics)


@router.post(
    "/retention/dry-run",
    response_model=SyncRetentionDryRunResponse,
    summary="Return read-only Sync v2 retention and GC candidates",
)
def dry_run_sync_v2_retention(
    request: SyncRetentionDryRunRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        result = service.retention_dry_run(
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            device_id=request.device_id,
            domains=request.domains,
            audit_mode=request.audit_mode,
            minimum_envelope_age_seconds=request.minimum_envelope_age_seconds,
            minimum_tombstone_age_seconds=request.minimum_tombstone_age_seconds,
            offline_restore_window_seconds=request.offline_restore_window_seconds,
            limit=request.limit,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            device_id=request.device_id,
        ) from exc
    return _api_retention_dry_run_from_core(result)


@router.post(
    "/retention/compact",
    response_model=SyncRetentionCompactResponse,
    summary="Apply guarded Sync v2 retention compaction and blob GC",
)
def compact_sync_v2_retention(
    request: SyncRetentionCompactRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        result = service.retention_compact(
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            device_id=request.device_id,
            domains=request.domains,
            confirm=request.confirm,
            apply_envelope_compaction=request.apply_envelope_compaction,
            apply_tombstone_prune=request.apply_tombstone_prune,
            apply_binding_release=request.apply_binding_release,
            apply_blob_gc=request.apply_blob_gc,
            minimum_envelope_age_seconds=request.minimum_envelope_age_seconds,
            minimum_tombstone_age_seconds=request.minimum_tombstone_age_seconds,
            offline_restore_window_seconds=request.offline_restore_window_seconds,
            limit=request.limit,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            device_id=request.device_id,
        ) from exc
    return _api_retention_compact_from_core(result)


@router.post(
    "/datasets/enroll",
    response_model=SyncDatasetEnrollResponse,
    summary="Create or join a Sync v2 dataset",
)
def enroll_sync_v2_dataset(
    request: SyncDatasetEnrollRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        enrollment = service.enroll_dataset(
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            scope_type=request.scope_type,
            domains=request.domains,
            encryption_policy=request.encryption_policy,
            workspace_id=request.workspace_id,
            metadata=request.metadata,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            workspace_id=request.workspace_id,
        ) from exc
    dataset = enrollment.dataset
    return SyncDatasetEnrollResponse.model_validate(
        {
            "dataset_id": dataset.dataset_id,
            "scope_type": dataset.scope_type,
            "encryption_policy": dataset.encryption_policy,
            "domains": dataset.domains,
            "workspace_id": dataset.workspace_id,
            "cursors": enrollment.cursors,
            "key_setup_required": enrollment.key_setup_required,
            "created_at": dataset.created_at,
            "updated_at": dataset.updated_at,
            "metadata": dataset.metadata,
        }
    )


from .media_original_sync import install as install_media_originals

install_media_originals(router, get_sync_v2_service, _sync_user_id, _safe_sync_v2_http_error)
install_notes_purge_routes(router, get_sync_v2_service, _sync_user_id, _safe_sync_v2_http_error)


@router.get("/chat/frontier", response_model=SyncChatFrontier, response_model_exclude_unset=True)
def get_chat_frontier(
    dataset_id: str, device_id: str,
    witness_cursor: int | None = Query(default=None, ge=1, le=2**63 - 1),
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
) -> dict[str, object]:
    """Return the accepted non-echo cursor for both explicitly selected Chat domains."""
    from tldw_Server_API.app.core.Sync.v2.chat_first_link import chat_frontier

    user_id = _sync_user_id(user)
    try:
        return chat_frontier(service, user_id=user_id, dataset_id=dataset_id, device_id=device_id, witness_cursor=witness_cursor)
    except Exception as exc:
        raise _safe_sync_v2_http_error(exc, user_id=user_id, dataset_id=dataset_id) from exc


@router.post("/chat/first-link-capture", response_model=SyncChatFirstLinkCapturePage, response_model_exclude_unset=True)
def capture_chat_first_link_page(
    request: SyncChatFirstLinkCaptureRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
) -> dict[str, object]:
    """Publish an explicitly enrolled page of the authenticated owner's personal Chat history."""
    from tldw_Server_API.app.core.Sync.v2.chat_first_link import capture_page

    user_id = _sync_user_id(user)
    try:
        return capture_page(service, user_id=user_id, **request.model_dump())
    except Exception as exc:
        raise _safe_sync_v2_http_error(exc, user_id=user_id, dataset_id=request.dataset_id) from exc


@router.get("/notes/first-link-inventory", response_model=SyncNotesFirstLinkPage, response_model_exclude_unset=True)
def get_notes_first_link_inventory(
    dataset_id: str = Query(..., min_length=1),
    device_id: str = Query(..., min_length=1),
    offset: int = Query(0, ge=0, le=2**63 - 1),
    limit: int = Query(50, ge=1, le=100),
    include_retired_cursor: bool = Query(False),
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
) -> dict[str, object]:
    """Compare one page of existing personal Notes with their Sync projections."""
    try:
        return service.notes_first_link_inventory(
            user_id=_sync_user_id(user), dataset_id=dataset_id, device_id=device_id, offset=offset, limit=limit,
            include_retired_cursor=include_retired_cursor,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(exc, user_id=_sync_user_id(user), dataset_id=dataset_id) from exc


@router.post("/notes/first-link-capture", response_model=SyncNotesFirstLinkCapturePage, response_model_exclude_unset=True)
def capture_notes_first_link_page(
    request: SyncNotesFirstLinkCaptureRequest,
    include_retired_cursor: bool = Query(False),
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
) -> dict[str, object]:
    """Publish current owned Notes into their existing default personal journal."""
    user_id = _sync_user_id(user)
    try:
        result = service.capture_notes_first_link_page(
            user_id=user_id,
            dataset_id=request.dataset_id,
            device_id=request.device_id,
            after_note_id=request.after_note_id,
            limit=request.limit,
            include_retired_cursor=include_retired_cursor,
        )
        service.verify_notes_sync_output(user_id, [request.dataset_id])
        return result
    except Exception as exc:
        raise _safe_sync_v2_http_error(exc, user_id=user_id, dataset_id=request.dataset_id) from exc


@router.get(
    "/restore-manifest",
    response_model=SyncRestoreManifestResponse,
    summary="Return Sync v2 restore inventory metadata",
)
def get_sync_v2_restore_manifest(
    dataset_ids: list[str] | None = Query(None, alias="dataset_id"),
    domains: list[SyncDomain] | None = Query(None, alias="domain"),
    device_id: str | None = Query(None),
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        manifest = service.restore_manifest(
            user_id=_sync_user_id(user),
            device_id=device_id,
            dataset_ids=dataset_ids,
            domains=domains,
        )
        service.verify_notes_sync_output(_sync_user_id(user), [item.dataset_id for item in manifest.datasets])
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            device_id=device_id,
            dataset_ids=dataset_ids,
            domains=domains,
        ) from exc
    return SyncRestoreManifestResponse.model_validate(asdict(manifest))


@router.post(
    "/restore/preview",
    response_model=SyncRestorePreviewResponse,
    summary="Preview a Sync v2 M1 restore plan",
)
def preview_sync_v2_restore(
    request: SyncRestorePreviewRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        preview = service.restore_preview(
            user_id=_sync_user_id(user),
            device_id=request.device_id,
            dataset_ids=request.dataset_ids,
            domains=request.domains,
            selected_object_ids=request.selected_object_ids,
            selected_attachment_ids=request.selected_attachment_ids,
            metadata_only=request.metadata_only,
            local_inventory=[model_dump_compat(item) for item in request.local_inventory],
            attachment_availability=request.attachment_availability,
        )
        service.verify_notes_sync_output(_sync_user_id(user), [item.dataset_id for item in preview.datasets])
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            device_id=request.device_id,
            dataset_ids=request.dataset_ids,
            domains=request.domains,
        ) from exc
    return SyncRestorePreviewResponse(**asdict(preview))


@router.post(
    "/repair",
    response_model=SyncRepairResponse,
    summary="Replay accepted Sync v2 envelopes into server projections",
)
def repair_sync_v2_projections(
    request: SyncRepairRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        result = service.repair(
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            device_id=request.device_id,
            domains=request.domains,
            since_cursor=request.since_cursor,
            failed_only=request.failed_only,
            limit=request.limit,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            device_id=request.device_id,
            domains=request.domains,
        ) from exc
    return SyncRepairResponse(**asdict(result))


@router.post(
    "/push",
    response_model=SyncPushResponse,
    summary="Push Sync v2 envelopes",
)
def push_sync_v2_envelopes(
    request: SyncPushRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        result = service.push(
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            device_id=request.device_id,
            envelopes=[_core_envelope_from_api(envelope) for envelope in request.envelopes],
            base_server_cursor=request.base_server_cursor,
            stop_on_conflict=request.options.stop_on_conflict,
            personal_context_exchange=request.personal_context_exchange,
        )
        service.verify_notes_sync_output(_sync_user_id(user), [request.dataset_id])
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            device_id=request.device_id,
            envelope_count=len(request.envelopes),
        ) from exc
    return SyncPushResponse(
        dataset_id=result.dataset_id,
        accepted=[SyncPushAcceptedEnvelope(**asdict(item)) for item in result.accepted],
        rejected=[SyncPushRejectedEnvelope(**asdict(item)) for item in result.rejected],
        conflicts=[
            SyncPushConflictEnvelope(
                **{
                    **asdict(item),
                    "authority_candidate": (
                        SyncV2EnvelopeResponse(
                            **{
                                **asdict(item.authority_candidate),
                                "authority": item.authority_candidate.authority,
                                "encryption_policy": "server_trusted_v1",
                            }
                        )
                        if item.authority_candidate is not None
                        else None
                    ),
                }
            )
            for item in result.conflicts
        ],
        next_cursor=result.next_cursor,
        personal_context_exchange=result.personal_context_exchange,
    )


@router.get(
    "/pull",
    response_model=SyncPullResponse,
    summary="Pull Sync v2 envelopes",
)
def pull_sync_v2_envelopes(
    dataset_id: str,
    device_id: str,
    cursor: str | None = None,
    domains: list[SyncDomain] | None = Query(None, alias="domain"),
    limit: int | None = Query(None, ge=1),
    include_same_device_echoes: bool | None = Query(None),
    page_size: int | None = Query(None, ge=1, include_in_schema=False),
    include_own_changes: bool | None = Query(None, include_in_schema=False),
    personal_context_activation_epoch: str | None = Query(None, min_length=16, max_length=256),
    personal_context_continuity_token: str | None = Query(None, min_length=16, max_length=256),
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
) -> SyncPullResponse:
    """Return one authorized envelope page with verified Personal Context progress.

    Args:
        dataset_id: Dataset owned by the authenticated user.
        device_id: Registered device receiving the page.
        cursor: Opaque checkpoint from the previous pull.
        domains: Optional domain selection.
        limit: Maximum envelopes requested in this page.
        include_same_device_echoes: Include envelopes from the requesting device.
        page_size: Legacy alias used when limit is absent.
        include_own_changes: Legacy alias for same-device echoes.
        personal_context_activation_epoch: Activation identity, paired with token.
        personal_context_continuity_token: Continuity proof, paired with epoch.
        user: Authenticated request principal.
        service: User-bound Sync service supplied by dependency injection.

    Returns:
        Envelopes, next cursor, continuation status, and verified exchange metadata.

    Raises:
        HTTPException: If proof, access, cursor, or service validation fails.
    """

    personal_context_exchange = _validate_personal_context_query_proof(
        personal_context_activation_epoch,
        personal_context_continuity_token,
    )
    effective_page_size = limit if limit is not None else page_size
    effective_include_own_changes = (
        include_same_device_echoes
        if include_same_device_echoes is not None
        else bool(include_own_changes)
    )
    try:
        result = service.pull(
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            device_id=device_id,
            cursor=cursor,
            domains=domains,
            page_size=effective_page_size,
            include_own_changes=effective_include_own_changes,
            personal_context_exchange=personal_context_exchange,
        )
        # The exemption applies only when the actual response also stays within the explicit filter.
        scoped = domains if domains and all(item.domain in domains for item in result.envelopes) else None
        service.verify_notes_sync_output(_sync_user_id(user), [dataset_id], explicit_pull_domains=scoped)
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            device_id=device_id,
            cursor=cursor,
            limit=limit,
            page_size=page_size,
        ) from exc
    return SyncPullResponse(
        dataset_id=result.dataset_id,
        envelopes=[
            _api_envelope_from_core(
                envelope,
                encryption_policy=result.encryption_policy,
            )
            for envelope in result.envelopes
        ],
        next_cursor=result.next_cursor,
        has_more=result.has_more,
        personal_context_relay=result.personal_context_relay,
        personal_context_exchange=result.personal_context_exchange,
    )


@router.get(
    "/conflicts",
    response_model=list[SyncConflictRecord] | SyncConflictListResponse,
    summary="List Sync v2 conflicts",
)
def list_sync_v2_conflicts(
    dataset_id: str,
    conflict_status: ConflictStatus | None = Query(None, alias="status"),
    domain: SyncDomain | None = Query(None),
    device_id: str | None = Query(None, min_length=1),
    limit: int = Query(
        20, ge=1, le=20,
        description="Page size; advance offset until a short or empty page is returned.",
    ),
    offset: int = Query(
        0, ge=0, description="Number of matching conflicts to skip in stable creation/ID order.",
    ),
    personal_context_activation_epoch: str | None = Query(None, min_length=16, max_length=256),
    personal_context_continuity_token: str | None = Query(None, min_length=16, max_length=256),
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
) -> list[SyncConflictRecord] | SyncConflictListResponse:
    """Return a bounded conflict page after verifying selected Personal Context.

    Returns:
        A bare list for pages without Personal Context; otherwise conflicts,
        dataset ID, and the verified exchange in SyncConflictListResponse.

    Raises:
        HTTPException: If access, query proof, or selected-page authorization fails.
    """

    personal_context_exchange = _validate_personal_context_query_proof(
        personal_context_activation_epoch,
        personal_context_continuity_token,
    )
    try:
        conflicts, verified_exchange = service.list_conflicts_with_exchange(
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            status=conflict_status,
            domain=domain,
            limit=limit,
            offset=offset,
            device_id=device_id,
            personal_context_exchange=personal_context_exchange,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            device_id=device_id,
            domain=domain,
            conflict_status=conflict_status,
        ) from exc
    api_conflicts = [_api_conflict_from_core(conflict) for conflict in conflicts]
    if verified_exchange is None:
        return api_conflicts
    return SyncConflictListResponse(
        dataset_id=dataset_id,
        conflicts=api_conflicts,
        personal_context_exchange=verified_exchange,
    )


@router.post(
    "/conflicts/resolve",
    response_model=SyncConflictResolveResponse,
    summary="Resolve Sync v2 conflicts",
)
def resolve_sync_v2_conflicts(
    request: SyncConflictResolveRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    user_id = _sync_user_id(user)
    resolved: list[SyncConflictResolveResolvedItem] = []
    rejected: list[SyncConflictResolveRejectedItem] = []
    server_cursors: list[int] = []
    try:
        decisions = [
            (
                resolution.conflict_id,
                resolution.action,
                (
                    _core_envelope_from_api(resolution.resolution_envelope)
                    if resolution.resolution_envelope is not None
                    else None
                ),
                resolution.expected_local_envelope_id,
                resolution.expected_remote_envelope_id,
                resolution.idempotency_key,
            )
            for resolution in request.resolutions
        ]
        resolution_results, rejected_indexes, verified_exchange = (
            service.resolve_conflicts_batch(
                user_id=user_id,
                dataset_id=request.dataset_id,
                device_id=request.device_id,
                resolutions=decisions,
                personal_context_exchange=request.personal_context_exchange,
            )
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=user_id,
            dataset_id=request.dataset_id,
            device_id=request.device_id,
        ) from exc
    for index in rejected_indexes:
        resolution = request.resolutions[index]
        logger.bind(
            user_id=user_id,
            dataset_id=request.dataset_id,
            device_id=request.device_id,
            conflict_id=resolution.conflict_id,
        ).warning("Sync v2 conflict resolution item failed")
        rejected.append(
            SyncConflictResolveRejectedItem(
                conflict_id=resolution.conflict_id,
                action=resolution.action,
                error_code="sync_conflict_resolution_failed",
                message="Conflict resolution could not be applied.",
                retryable=False,
            )
        )
    for index, conflict in resolution_results:
        resolution = request.resolutions[index]
        if conflict.server_cursor is not None:
            server_cursors.append(conflict.server_cursor)
        resolved.append(
            SyncConflictResolveResolvedItem(
                conflict_id=conflict.conflict_id,
                action=resolution.action,
                status=conflict.status,
                envelope_id=conflict.resolved_by_envelope_id,
                server_cursor=conflict.server_cursor,
            )
        )
    return SyncConflictResolveResponse(
        dataset_id=request.dataset_id,
        server_cursor=max(server_cursors, default=None),
        resolved=resolved,
        rejected=rejected,
        personal_context_exchange=verified_exchange,
    )


@router.post(
    "/personal-context/activation/acknowledge",
    response_model=SyncPersonalContextActivationAcknowledgeResponse,
    summary="Acknowledge a Personal Context ongoing-sync activation",
    dependencies=[Depends(check_rate_limit)],
)
def acknowledge_personal_context_activation(
    request: SyncPersonalContextActivationAcknowledgeRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
) -> SyncPersonalContextActivationAcknowledgeResponse:
    """Acknowledge an exact installed baseline when ongoing rollout is ready."""

    user_id = _sync_user_id(user)
    if service.capabilities(user_id=user_id).personal_context.ongoing_sync_version != 1:
        raise HTTPException(status_code=409, detail={"code": "personal_context_ongoing_sync_unavailable"})
    try:
        receipt, proof = service.acknowledge_personal_context_activation(
            user_id=user_id,
            dataset_id=request.dataset_id,
            device_id=request.device_id,
            activation_id=request.activation_id,
            baseline_digest=request.baseline_digest,
            local_receipt_id=request.local_receipt_id,
            exchange=request.personal_context_exchange,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc, user_id=user_id, dataset_id=request.dataset_id, device_id=request.device_id
        ) from exc
    return SyncPersonalContextActivationAcknowledgeResponse(receipt=receipt, personal_context_exchange=proof)


def _require_ascii_purge_signature(payload: Any) -> Any:
    # Reject malformed encoding before model validation can echo the signature.
    signature = payload.get("signature") if isinstance(payload, dict) else None
    if isinstance(signature, str) and not signature.isascii():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": "personal_context_purge_signature_invalid"},
        )
    return payload


@router.post(
    "/personal-context/purge",
    response_model=SyncPersonalContextPurgeResponse,
    summary="Purge Personal Context through Sync v2",
    responses={
        403: {"description": "Device authorization or signature verification failed."},
        409: {"description": "Purge lineage is stale or the signed request identity conflicts."},
        503: {"description": "Relay or retention cleanup is busy; retry the exact request."},
    },
    dependencies=[Depends(check_rate_limit)],
)
def purge_personal_context_everywhere(
    request: Annotated[
        SyncPersonalContextPurgeRequest, Body(), BeforeValidator(_require_ascii_purge_signature)
    ],
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
) -> SyncPersonalContextPurgeResponse:
    """Submit an explicit signed delete-everywhere request to the Sync owner."""

    user_id = _sync_user_id(user)
    identity = PurgeRequestIdentity(
        dataset_id=request.dataset_id,
        device_id=request.device_id,
        request_id=request.request_id,
        expected_purge_generation=request.expected_purge_generation,
        expected_manifest_version=request.expected_manifest_version,
        idempotency_key=request.idempotency_key,
    )
    try:
        receipt = service.purge_personal_context_everywhere(
            user_id=user_id, identity=identity, signature=request.signature,
        )
    except SyncStoreError as exc:
        code = str(exc)
        if code in {
            "personal_context_purge_signature_invalid",
            "personal_context_purge_device_key_unavailable",
            "personal_context_purge_device_not_linked",
        }:
            raise HTTPException(status_code=403, detail={"code": code}) from None
        if code == "personal_context_purge_dataset_invalid":
            raise HTTPException(status_code=404, detail={"code": code}) from None
        if code == "personal_context_purge_generation_stale":
            raise HTTPException(status_code=409, detail={"code": code}) from None
        if code == "personal_context_purge_multiple_bindings":
            raise HTTPException(
                status_code=409,
                detail={"code": code, "message": "Use confirmed server deletion for multiple retained datasets."},
            ) from None
        if code == "personal_context_purge_replica_upgrade_required":
            raise HTTPException(
                status_code=409,
                detail={
                    "code": code,
                    "message": "Upgrade or revoke replicas that cannot acknowledge signed deletion.",
                },
            ) from None
        if code == "personal_context_purge_reconfirmation_required":
            raise HTTPException(
                status_code=409,
                detail={
                    "code": code,
                    "retryable": False,
                    "message": "Refresh Personal Context and explicitly reconfirm delete-everywhere.",
                },
            ) from None
        raise _safe_sync_v2_http_error(exc, user_id=user_id, dataset_id=request.dataset_id) from exc
    except Exception as exc:  # noqa: BLE001 - sanitize unexpected canonical/store errors
        raise _safe_sync_v2_http_error(exc, user_id=user_id, dataset_id=request.dataset_id) from exc
    response: SyncPersonalContextPurgeResponse = SyncPersonalContextPurgeResponse.model_validate(
        {"receipt": asdict(receipt)}
    )
    return response


@router.get(
    "/keys/recovery-bundle",
    response_model=SyncKeyRecoveryBundleListResponse,
    summary="List Sync v2 encrypted key recovery material",
)
def list_sync_v2_key_recovery_bundles(
    dataset_id: str = Query(...),
    device_id: str | None = Query(None),
    key_purpose: str | None = Query("dataset_recovery"),
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        records = service.list_key_recovery_bundles(
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            device_id=device_id,
            key_purpose=key_purpose,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            device_id=device_id,
            key_purpose=key_purpose,
        ) from exc
    return SyncKeyRecoveryBundleListResponse(
        dataset_id=dataset_id,
        key_records=[_api_key_record_export(record) for record in records],
    )


@router.post(
    "/key-rotation/preview",
    response_model=SyncKeyRotationResponse,
    summary="Preview a Sync v2 key rotation",
)
def preview_sync_v2_key_rotation(
    request: SyncKeyRotationPreviewRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        result = service.preview_key_rotation(
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            target_encryption_policy=request.target_encryption_policy,
            source_key_record_ids=request.source_key_record_ids,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            target_encryption_policy=request.target_encryption_policy,
        ) from exc
    return SyncKeyRotationResponse.model_validate(asdict(result))


@router.post(
    "/key-rotation/commit",
    response_model=SyncKeyRotationResponse,
    summary="Commit a Sync v2 key rotation",
)
def commit_sync_v2_key_rotation(
    request: SyncKeyRotationCommitRequest = Depends(_parse_sync_key_rotation_commit_request),
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        result = service.commit_key_rotation(
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            rotation_id=request.rotation_id,
            target_encryption_policy=request.target_encryption_policy,
            wrapped_key_blob=request.wrapped_key_blob,
            kdf_metadata=request.kdf_metadata,
            source_key_record_ids=request.source_key_record_ids,
            wrapped_for=request.wrapped_for,
            rewrap_status=request.rewrap_status,
            recovery_hint=request.recovery_hint,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            rotation_id=request.rotation_id,
            target_encryption_policy=request.target_encryption_policy,
        ) from exc
    return SyncKeyRotationResponse.model_validate(asdict(result))


@router.post(
    "/blob-uploads",
    response_model=SyncBlobUploadSessionResponse,
    summary="Create or resume a Sync v2 M2 blob upload session",
)
def create_sync_v2_blob_upload(
    request: SyncBlobUploadCreateRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        session = service.create_blob_upload_session(
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            device_id=request.device_id,
            domain=request.domain,
            entity_id=request.entity_id,
            attachment_id=request.attachment_id,
            content_type=request.content_type,
            size_bytes=request.size_bytes,
            payload_hash=request.payload_hash,
            chunk_size=request.chunk_size,
            chunk_count=request.chunk_count,
            idempotency_key=request.idempotency_key,
            encryption_policy=request.encryption_policy,
            metadata=request.metadata,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            domain=request.domain,
            attachment_id=request.attachment_id,
        ) from exc
    return _api_blob_session_from_core(session)


@router.get(
    "/blob-uploads/{upload_id}",
    response_model=SyncBlobUploadSessionResponse,
    summary="Return Sync v2 M2 blob upload session status",
)
def get_sync_v2_blob_upload(
    upload_id: str,
    dataset_id: str = Query(...),
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        session = service.get_blob_upload_session(
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            upload_id=upload_id,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            upload_id=upload_id,
        ) from exc
    return _api_blob_session_from_core(session)


@router.put(
    "/blob-uploads/{upload_id}/chunks/{chunk_index}",
    response_model=SyncBlobChunkUploadResponse,
    summary="Upload one raw Sync v2 M2 blob chunk",
)
async def upload_sync_v2_blob_chunk(
    raw_request: Request,
    upload_id: str,
    chunk_index: int,
    dataset_id: str = Query(...),
    offset_bytes: int = Query(..., ge=0),
    chunk_hash: str = Query(...),
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        payload = await _read_limited_sync_blob_chunk(
            raw_request,
            max_bytes=service.settings.max_chunk_bytes,
        )
        chunk = await asyncio.to_thread(
            service.upload_blob_chunk,
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            upload_id=upload_id,
            chunk_index=chunk_index,
            offset_bytes=offset_bytes,
            chunk_payload=payload,
            chunk_hash=chunk_hash,
        )
        session = await asyncio.to_thread(
            service.get_blob_upload_session,
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            upload_id=upload_id,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            upload_id=upload_id,
            chunk_index=chunk_index,
        ) from exc
    return SyncBlobChunkUploadResponse(
        upload_id=chunk.upload_id,
        chunk_index=chunk.chunk_index,
        accepted=True,
        size_bytes=chunk.size_bytes,
        chunk_hash=chunk.chunk_hash,
        missing_chunks=session.missing_chunks,
    )


@router.post(
    "/blob-uploads/{upload_id}/complete",
    response_model=SyncBlobUploadCompleteResponse,
    summary="Complete and verify a Sync v2 M2 blob upload",
)
def complete_sync_v2_blob_upload(
    upload_id: str,
    dataset_id: str = Query(...),
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    user_id = _sync_user_id(user)
    try:
        blob = service.complete_blob_upload(
            user_id=user_id,
            dataset_id=dataset_id,
            upload_id=upload_id,
        )
        quota = service.store.summarize_blob_quota(user_id, dataset_id=dataset_id)
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=user_id,
            dataset_id=dataset_id,
            upload_id=upload_id,
        ) from exc
    return SyncBlobUploadCompleteResponse.model_validate(
        {
            "upload_id": upload_id,
            "dataset_id": blob.dataset_id,
            "attachment_id": blob.attachment_id,
            "blob_id": blob.blob_id,
            "status": blob.status,
            "stored": blob.status == "available",
            "size_bytes": blob.size_bytes,
            "payload_hash": blob.payload_hash,
            "download_url": f"/api/v1/sync/attachments/{blob.attachment_id}?dataset_id={blob.dataset_id}",
            "quota": asdict(quota),
        }
    )


@router.delete(
    "/blob-uploads/{upload_id}",
    response_model=SyncBlobUploadSessionResponse,
    summary="Cancel a Sync v2 M2 blob upload session",
)
def cancel_sync_v2_blob_upload(
    upload_id: str,
    dataset_id: str = Query(...),
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        session = service.cancel_blob_upload(
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            upload_id=upload_id,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            upload_id=upload_id,
        ) from exc
    return _api_blob_session_from_core(session)


@router.post(
    "/attachments",
    response_model=SyncAttachmentUploadResponse,
    summary="Upload a small encrypted Sync v2 attachment",
)
async def upload_sync_v2_attachment(
    raw_request: Request,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    """Validate and persist a small encrypted Sync v2 attachment upload."""

    if not service.settings.supports_attachments:
        raise _safe_sync_v2_http_error(
            SyncStoreError(
                "sync_blob_transfer_not_supported: Sync v2 M1 does not support binary blob transfer"
            ),
            user_id=_sync_user_id(user),
        )

    try:
        request = SyncAttachmentUploadRequest.model_validate(await raw_request.json())
    except (json.JSONDecodeError, ValidationError) as exc:
        logger.bind(error_type=type(exc).__name__).warning(
            "Sync v2 attachment request validation failed"
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "error_code": "sync_validation_failed",
                "message": "Sync attachment request is invalid.",
            },
        ) from exc
    try:
        attachment = await asyncio.to_thread(
            service.store_attachment,
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            domain=request.domain,
            entity_id=request.entity_id,
            attachment_id=request.attachment_id,
            content_type=request.content_type,
            size_bytes=request.size_bytes,
            payload_ciphertext=request.payload_ciphertext,
            payload_hash=request.payload_hash,
            encryption_policy=request.encryption_policy,
            metadata=request.metadata,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            domain=request.domain,
            attachment_id=request.attachment_id,
        ) from exc
    return SyncAttachmentUploadResponse(
        attachment_id=attachment.attachment_id,
        dataset_id=attachment.dataset_id,
        stored=attachment.stored,
        size_bytes=attachment.size_bytes,
        payload_hash=attachment.payload_hash,
    )


@router.get(
    "/attachments/{attachment_id}/manifest",
    response_model=SyncBlobDownloadManifestResponse,
    summary="Return a Sync v2 M2 attachment blob download manifest",
)
def get_sync_v2_attachment_download_manifest(
    attachment_id: str,
    dataset_id: str = Query(...),
    chunk_size: int | None = Query(None, ge=1),
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        manifest = service.blob_download_manifest(
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            attachment_id=attachment_id,
            chunk_size=chunk_size,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            attachment_id=attachment_id,
        ) from exc
    return SyncBlobDownloadManifestResponse.model_validate(asdict(manifest))


@router.get(
    "/attachments/{attachment_id}",
    summary="Download a Sync v2 attachment blob",
)
def download_sync_v2_attachment(
    attachment_id: str,
    dataset_id: str = Query(...),
    offset: int = Query(0, ge=0),
    size: int | None = Query(None, ge=1),
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        blob = service.blob_download_metadata(
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            attachment_id=attachment_id,
        )
        payload = service.iter_blob_bytes(
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            attachment_id=attachment_id,
            offset=offset,
            size=size,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=dataset_id,
            attachment_id=attachment_id,
        ) from exc
    return StreamingResponse(
        payload,
        media_type=blob.content_type,
        headers={
            "Accept-Ranges": "bytes",
            "X-Sync-Payload-Hash": blob.payload_hash,
        },
    )


@router.post(
    "/keys/recovery-bundle",
    summary="Store Sync v2 encrypted key recovery material",
)
def store_sync_v2_key_recovery_bundle(
    request: SyncKeyRecoveryBundleRequest,
    user: User = Depends(get_request_user),
    service: SyncV2Service = Depends(get_sync_v2_service),
):
    try:
        record = service.store_key_recovery_bundle(
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            device_id=request.device_id,
            key_purpose=request.key_purpose,
            wrapped_key_blob=request.wrapped_key_blob,
            kdf_metadata=request.kdf_metadata,
            recovery_hint=request.recovery_hint,
            rotation_of_key_record_id=request.rotation_of_key_record_id,
            encryption_policy=request.encryption_policy,
            key_epoch=request.key_epoch,
            active_from_server_sequence=request.active_from_server_sequence,
            superseded_at=request.superseded_at,
            wrapped_for=request.wrapped_for,
            rewrap_status=request.rewrap_status,
        )
    except Exception as exc:
        raise _safe_sync_v2_http_error(
            exc,
            user_id=_sync_user_id(user),
            dataset_id=request.dataset_id,
            device_id=request.device_id,
            key_purpose=request.key_purpose,
        ) from exc
    return _api_key_record_metadata(record)


def _legacy_sync_replaced_error(replacement: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_410_GONE,
        detail={
            "error_code": "sync_legacy_endpoint_replaced",
            "message": (
                "The legacy sync endpoint has been replaced by the Sync v2 M1 "
                "envelope API."
            ),
            "replacement": replacement,
        },
    )


@router.post("/send",
             status_code=status.HTTP_410_GONE,
             summary="Legacy sync send endpoint replaced by Sync v2 push")
async def receive_changes_from_client(
    request: Request,
    user_id: User = Depends(get_request_user),
):
    """Return a stable replacement response for the removed legacy sync send API."""

    del request, user_id
    raise _legacy_sync_replaced_error("/api/v1/sync/push")


@router.get("/get",
            status_code=status.HTTP_410_GONE,
            summary="Legacy sync get endpoint replaced by Sync v2 pull")
async def send_changes_to_client(
    request: Request,
    user_id: User = Depends(get_request_user),
):
    """Return a stable replacement response for the removed legacy sync get API."""

    del request, user_id
    raise _legacy_sync_replaced_error("/api/v1/sync/pull")


#
# End of sync-endpoint.py
#######################################################################################################################
