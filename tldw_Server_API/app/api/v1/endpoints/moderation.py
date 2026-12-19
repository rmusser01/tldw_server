# moderation.py
# Description: Moderation configuration endpoints gated by admin role +
# SYSTEM_CONFIGURE permission (per-user overrides and blocklist)

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from collections.abc import Callable
from functools import partial
from typing import Any, TypeVar

from anyio.lowlevel import RunVar
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps import Audit_DB_Deps
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    CurrentPrincipal,
    RequirePermission,
    RequireRole,
    User,
    get_request_user,
)
from tldw_Server_API.app.api.v1.schemas.moderation_schemas import (
    BlocklistAppendRequest,
    BlocklistAppendResponse,
    BlocklistDeleteResponse,
    BlocklistLintItem,
    BlocklistLintRequest,
    BlocklistLintResponse,
    BlocklistManagedItem,
    BlocklistManagedResponse,
    ModerationBlocklistUpdate,
    ModerationClassificationRequest,
    ModerationReviewAuditResponse,
    ModerationReviewBulkDecisionRequest,
    ModerationReviewBulkDecisionResponse,
    ModerationReviewDecisionRequest,
    ModerationReviewDecisionResponse,
    ModerationReviewItem,
    ModerationReviewListResponse,
    ModerationReviewUndoRequest,
    ModerationSettingsResponse,
    ModerationSettingsUpdate,
    ModerationTestRequest,
    ModerationTestResponse,
    ModerationUserOverride,
    ModerationUserOverrideLookupResponse,
    ModerationUserOverridesResponse,
)
from tldw_Server_API.app.core.Audit.unified_audit_service import (
    AuditContext,
    AuditEventCategory,
    AuditEventType,
)
from tldw_Server_API.app.core.AuthNZ.permissions import (
    MODERATION_AUDIT_READ,
    MODERATION_REVIEW_BULK_DECIDE,
    MODERATION_REVIEW_DECIDE,
    MODERATION_REVIEW_READ,
    SYSTEM_CONFIGURE,
)
from tldw_Server_API.app.core.Chat.bounded_daemon import await_owned_worker
from tldw_Server_API.app.core.Moderation.classification import (
    ClassificationError,
    classify_sample,
    saved_classification,
)
from tldw_Server_API.app.core.exception_types import ModerationExecutionError
from tldw_Server_API.app.core.Moderation.async_execution import run_moderation_async
from tldw_Server_API.app.core.Moderation.execution_models import FailureMetadata, execution_scope
from tldw_Server_API.app.core.Moderation.moderation_service import ModerationService, get_moderation_service
from tldw_Server_API.app.core.Moderation.review_service import ModerationReviewService, get_moderation_review_service
from tldw_Server_API.app.core.Moderation.supervised_policy import (
    GuardianModerationProxy,
)
from tldw_Server_API.app.core.Provider_Credentials.byok_helpers import (
    derive_trusted_credential_scope,
)
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError
from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import capture_provider_override_call_snapshot
from tldw_Server_API.app.core.Slides.generation_disconnect import generation_disconnected
import tldw_Server_API.app.core.Moderation.classification as _classification
import tldw_Server_API.app.core.Moderation.supervised_policy as _supervised_policy
import tldw_Server_API.app.core.Provider_Credentials.byok_helpers as _byok_helpers
import tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime as _provider_credential_runtime

router = APIRouter()

rules_router = APIRouter(
    dependencies=[
        Depends(RequireRole("admin")),
        Depends(RequirePermission(SYSTEM_CONFIGURE)),
    ]
)

review_router = APIRouter()


async def _audit_rules_action(
    request: Request,
    principal: CurrentPrincipal,
    action: str,
    metadata: dict[str, Any],
    *,
    evaluation: bool = False,
) -> None:
    """Persist attributed Rules activity without copying rule or sample contents."""
    try:
        audit = await Audit_DB_Deps.get_or_create_audit_service_for_user_id_optional(principal.user_id)
        event_id = await audit.log_event(
            event_type=AuditEventType.SECURITY_SCAN if evaluation else AuditEventType.CONFIG_CHANGED,
            category=AuditEventCategory.SECURITY if evaluation else AuditEventCategory.SYSTEM,
            context=AuditContext(
                user_id=str(principal.user_id) if principal.user_id is not None else None,
                endpoint=request.url.path,
                method=request.method,
                request_id=getattr(request.state, "request_id", None),
            ),
            resource_type="moderation_rules",
            resource_id="global",
            action=action,
            metadata={**metadata, "actor_id": principal.principal_id},
        )
        await audit.flush_event(event_id)
    except Exception as exc:
        logger.bind(audit_error_type=type(exc).__name__).error("Moderation Rules audit persistence failed")
        detail = (
            "Moderation audit persistence failed; the test result was not accepted."
            if evaluation
            else "Moderation audit persistence failed. The change may already be applied; "
            "read the current rules/settings before retrying."
        )
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail) from exc


def _normalize_etag_list(value: str | None) -> list[str]:
    if not value:
        return []
    tokens: list[str] = []
    for raw in value.split(","):
        token = raw.strip()
        if not token:
            continue
        # RFC 7232 wildcard token for If-Match.
        if token == "*":  # nosec B105
            tokens.append(token)
            continue
        if token.lower().startswith("w/"):
            token = token[2:].strip()
        if len(token) >= 2 and token[0] == token[-1] == '"':
            token = token[1:-1]
        if token:
            tokens.append(token)
    return tokens


def _normalize_optional_identifier(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _normalize_chat_type(value: str | None) -> str:
    normalized = str(value or "regular").strip().lower()
    return normalized or "regular"


async def _run_review_store_call(func: Any, /, *args: Any, **kwargs: Any) -> Any:
    return await asyncio.to_thread(partial(func, *args, **kwargs))


_T = TypeVar("_T")
_policy_slots: RunVar[asyncio.Lock] = RunVar("moderation_policy_slot")


def _policy_slot() -> asyncio.Lock:
    """Queue before offload so bursts cannot tie up executor threads waiting for the service lock."""
    slot: asyncio.Lock | None = _policy_slots.get(None)
    if slot is None:
        slot = asyncio.Lock()
        _policy_slots.set(slot)
    return slot


async def _read_policy(call: Callable[[], _T]) -> _T:
    """Offload the complete read, including lazy service initialization and compilation."""
    async with _policy_slot():
        return await await_owned_worker(asyncio.to_thread(call))


async def _edit_policy(
    request: Request,
    principal: CurrentPrincipal,
    action: str,
    edit: Callable[[], tuple[_T, dict[str, Any]]],
) -> _T:
    """Allow cancellation in the queue, then own an admitted write through its audit."""

    async def commit() -> _T:
        result, metadata = await asyncio.to_thread(edit)
        await _audit_rules_action(request, principal, action, metadata)
        return result

    async with _policy_slot():
        return await await_owned_worker(commit())


@rules_router.get(
    "/moderation/users",
    response_model=ModerationUserOverridesResponse,
    summary="List all per-user moderation overrides",
    tags=["moderation"],
)
async def list_user_overrides() -> ModerationUserOverridesResponse:
    """List all per-user moderation override entries."""
    return {"overrides": await _read_policy(lambda: get_moderation_service().list_user_overrides())}


@rules_router.get(
    "/moderation/users/{user_id}",
    response_model=ModerationUserOverrideLookupResponse,
    summary="Get per-user moderation override",
    tags=["moderation"],
)
async def get_user_override(user_id: str) -> ModerationUserOverrideLookupResponse:
    """Return the per-user moderation override for the given user id."""
    data = await _read_policy(lambda: get_moderation_service().list_user_overrides().get(str(user_id)))
    if data is None:
        return ModerationUserOverrideLookupResponse(exists=False, override={})
    return ModerationUserOverrideLookupResponse(exists=True, override=data)


@rules_router.put(
    "/moderation/users/{user_id}", response_model=dict, summary="Set per-user moderation override", tags=["moderation"]
)
async def set_user_override(
    user_id: str, override: ModerationUserOverride, request: Request, principal: CurrentPrincipal
) -> dict[str, Any]:
    """Set or replace a per-user moderation override entry."""
    return await _edit_policy(request, principal, "moderation.override.set", partial(_set_override, user_id, override))


def _set_override(user_id: str, override: ModerationUserOverride) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate and persist one override and report the exact saved values."""
    svc = get_moderation_service()
    status_info = svc.set_user_override(user_id, override.model_dump(exclude_none=True))
    status_dict = status_info if isinstance(status_info, dict) else {}
    if not status_dict.get("ok"):
        error_detail = status_dict.get("error", "Failed to persist override")
        logger.error("Moderation override persist failed")
        error_type = str(status_dict.get("error_type", "")).strip().lower()
        if error_type == "validation":
            status_code = status.HTTP_400_BAD_REQUEST
        elif error_type == "persistence":
            status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
        else:
            # Backward-compatible fallback for older service responses.
            err_text = str(error_detail).lower()
            is_validation_like = any(token in err_text for token in ("invalid", "dangerous", "required"))
            status_code = status.HTTP_400_BAD_REQUEST if is_validation_like else status.HTTP_500_INTERNAL_SERVER_ERROR
        raise HTTPException(
            status_code=status_code,
            detail=error_detail if status_code == status.HTTP_400_BAD_REQUEST else "Failed to persist override",
        )
    data = status_dict.get("override")
    if data is None:
        data = svc.list_user_overrides().get(str(user_id), {})
    # Surface whether the change was persisted
    if isinstance(data, dict):
        data = {**data, "persisted": bool(status_dict.get("persisted", False))}
    return data, {"target_user_id": user_id, "persisted": bool(status_dict.get("persisted", False))}


@rules_router.delete("/moderation/users/{user_id}", summary="Delete per-user moderation override", tags=["moderation"])
async def delete_user_override(user_id: str, request: Request, principal: CurrentPrincipal) -> dict[str, Any]:
    """Delete a per-user moderation override entry."""
    return await _edit_policy(request, principal, "moderation.override.delete", partial(_delete_override, user_id))


def _delete_override(user_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Map missing entries and persistence failures to the existing HTTP errors."""
    svc = get_moderation_service()
    status_info = svc.delete_user_override(user_id)
    status_dict = status_info if isinstance(status_info, dict) else {}
    if not status_dict.get("ok"):
        detail = status_dict.get("error", "Override not found or failed to delete")
        code = (
            status.HTTP_404_NOT_FOUND
            if status_dict.get("error") == "not found"
            else status.HTTP_500_INTERNAL_SERVER_ERROR
        )
        raise HTTPException(status_code=code, detail=detail)
    persisted = bool(status_dict.get("persisted", False))
    return {"status": "deleted", "persisted": persisted}, {"target_user_id": user_id, "persisted": persisted}


@rules_router.get(
    "/moderation/blocklist", response_model=list, summary="Get current blocklist lines", tags=["moderation"]
)
async def get_blocklist() -> list[str]:
    """Return the current moderation blocklist lines."""
    return await _read_policy(lambda: get_moderation_service().get_blocklist_lines())


@rules_router.put("/moderation/blocklist", summary="Replace blocklist with provided lines", tags=["moderation"])
async def update_blocklist(
    data: ModerationBlocklistUpdate, request: Request, principal: CurrentPrincipal
) -> dict[str, Any]:
    """Replace the entire blocklist with the provided lines."""
    return await _edit_policy(request, principal, "moderation.blocklist.replace", partial(_replace_blocklist, data))


def _replace_blocklist(data: ModerationBlocklistUpdate) -> tuple[dict[str, Any], dict[str, Any]]:
    """Lint and publish the list and audit the submitted version even if another writer follows."""
    svc = get_moderation_service()
    lines = data.lines or []
    try:
        lint = svc.lint_blocklist_lines(lines)
    except Exception as exc:
        logger.exception("Failed to lint blocklist lines")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to lint blocklist lines",
        ) from exc
    if int(lint.get("invalid_count", 0)) > 0:
        invalid_items = [it for it in (lint.get("items") or []) if not it.get("ok")]
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Invalid blocklist lines", "invalid_items": invalid_items},
        )
    ok = svc.set_blocklist_lines(lines)
    if not ok:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to persist blocklist")
    return {"status": "ok", "count": len(lines)}, {
        "count": len(lines),
        "version": ModerationService.replacement_version(lines),
        "persisted": True,
    }


@rules_router.get(
    "/moderation/policy/effective",
    summary="Inspect effective moderation policy for a user",
    tags=["moderation"],
)
async def get_effective_policy(
    user_id: str | None = Query(None, description="User ID to compute effective policy; optional"),
) -> dict[str, Any]:
    """Return the effective moderation policy snapshot for an optional user."""
    try:
        snapshot = await _read_policy(lambda: get_moderation_service().effective_policy_snapshot(user_id))
    except Exception as exc:
        logger.exception("Failed to compute effective moderation policy")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to compute effective policy",
        ) from exc
    else:
        return snapshot


@rules_router.post(
    "/moderation/reload",
    summary="Reload moderation configuration from disk",
    tags=["moderation"],
)
async def reload_moderation(request: Request, principal: CurrentPrincipal) -> dict[str, Any]:
    """Reload moderation configuration from disk."""
    return await _edit_policy(request, principal, "moderation.reload", _reload_policy)


def _reload_policy() -> tuple[dict[str, Any], dict[str, Any]]:
    """Reload policy files before recording a successful reload."""
    svc = get_moderation_service()
    try:
        svc.reload()
    except Exception as exc:
        logger.exception("Failed to reload moderation configuration")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to reload moderation",
        ) from exc
    else:
        return {"status": "ok"}, {}


@rules_router.get(
    "/moderation/settings",
    response_model=ModerationSettingsResponse,
    summary="Get runtime moderation settings and effective state",
    tags=["moderation"],
)
async def get_moderation_settings() -> ModerationSettingsResponse:
    """Return runtime moderation settings and effective state."""
    try:
        data = await _read_policy(lambda: get_moderation_service().get_settings())
    except Exception as exc:
        logger.exception("Failed to get moderation settings")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get moderation settings",
        ) from exc
    else:
        return data


@rules_router.put(
    "/moderation/settings",
    response_model=ModerationSettingsResponse,
    summary="Update runtime moderation settings (non-persistent)",
    tags=["moderation"],
)
async def update_moderation_settings(
    body: ModerationSettingsUpdate, request: Request, principal: CurrentPrincipal
) -> dict[str, Any]:
    """Update runtime moderation settings without persisting by default."""
    return await _edit_policy(request, principal, "moderation.settings.update", partial(_update_settings, body))


def _update_settings(body: ModerationSettingsUpdate) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply runtime settings, preserving the persistence request for the audit."""
    svc = get_moderation_service()
    try:
        fields_set = getattr(body, "model_fields_set", set())
        clear_pii = "pii_enabled" in fields_set and body.pii_enabled is None
        clear_categories = "categories_enabled" in fields_set and body.categories_enabled is None
        data = svc.update_settings(
            pii_enabled=body.pii_enabled,
            categories_enabled=body.categories_enabled,
            persist=bool(body.persist),
            clear_pii=clear_pii,
            clear_categories=clear_categories,
        )
        if isinstance(data, dict) and data.get("ok") is False:
            error_detail = str(data.get("error", "Failed to update moderation settings"))
            error_type = str(data.get("error_type", "")).strip().lower()
            if error_type == "validation":
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=error_detail,
                )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to update moderation settings",
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to update moderation settings")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update moderation settings",
        ) from exc
    else:
        return data, {"persist_requested": bool(body.persist)}


@rules_router.get(
    "/moderation/blocklist/managed",
    response_model=BlocklistManagedResponse,
    summary="Managed blocklist listing with version",
    tags=["moderation"],
)
async def get_blocklist_managed(response: Response) -> BlocklistManagedResponse:
    """Return the managed blocklist with version metadata for concurrency control."""
    state = await _read_policy(lambda: get_moderation_service().get_blocklist_state())
    # Set ETag header for clients to use with If-Match
    version = state.get("version", "")
    response.headers["ETag"] = f'"{version}"' if version else ""
    items = [BlocklistManagedItem(**it) for it in (state.get("items") or [])]
    return BlocklistManagedResponse(version=state.get("version", ""), items=items)


@rules_router.post(
    "/moderation/blocklist/append",
    response_model=BlocklistAppendResponse,
    summary="Append a blocklist line (optimistic concurrency)",
    tags=["moderation"],
)
async def append_blocklist_line(
    payload: BlocklistAppendRequest,
    response: Response,
    request: Request,
    principal: CurrentPrincipal,
    if_match: str | None = Header(None, alias="If-Match"),
) -> BlocklistAppendResponse:
    """Append a blocklist line using optimistic concurrency via If-Match."""
    tokens = _normalize_etag_list(if_match)
    if not tokens:
        raise HTTPException(status_code=428, detail="If-Match header is required")
    result = await _edit_policy(
        request, principal, "moderation.blocklist.append", partial(_append_blocklist, payload, tokens)
    )
    response.headers["ETag"] = f'"{result.version}"' if result.version else ""
    return result


def _append_blocklist(
    payload: BlocklistAppendRequest, tokens: list[str]
) -> tuple[BlocklistAppendResponse, dict[str, Any]]:
    """Validate the entry and return the version established by the conditional append."""
    svc = get_moderation_service()
    try:
        lint = svc.lint_blocklist_lines([payload.line])
    except Exception as exc:
        logger.exception("Failed to lint blocklist line")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to lint blocklist line",
        ) from exc
    if int(lint.get("invalid_count", 0)) > 0:
        invalid_items = [it for it in (lint.get("items") or []) if not it.get("ok")]
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Invalid blocklist line", "invalid_items": invalid_items},
        )
    expected_version = ""
    if "*" not in tokens:
        current_state = svc.get_blocklist_state()
        current_version = str(current_state.get("version", ""))
        if current_version not in tokens:
            raise HTTPException(status_code=status.HTTP_412_PRECONDITION_FAILED, detail="Version conflict")
        expected_version = current_version
    ok, state = svc.append_blocklist_line(expected_version, payload.line)
    if not ok:
        if state.get("conflict"):
            raise HTTPException(status_code=status.HTTP_412_PRECONDITION_FAILED, detail="Version conflict")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to append blocklist line")
    version = str(state.get("version", ""))
    items = state.get("items") or []
    # New index is last
    index = len(items) - 1
    return BlocklistAppendResponse(version=version, index=index, count=len(items)), {
        "version": version,
        "count": len(items),
        "persisted": True,
    }


@rules_router.delete(
    "/moderation/blocklist/{item_id}",
    response_model=BlocklistDeleteResponse,
    summary="Delete a blocklist entry by index (optimistic concurrency)",
    tags=["moderation"],
)
async def delete_blocklist_item(
    item_id: int,
    response: Response,
    request: Request,
    principal: CurrentPrincipal,
    if_match: str | None = Header(None, alias="If-Match"),
) -> BlocklistDeleteResponse:
    """Delete a blocklist entry by index using optimistic concurrency."""
    tokens = _normalize_etag_list(if_match)
    if not tokens:
        raise HTTPException(status_code=428, detail="If-Match header is required")
    result = await _edit_policy(
        request, principal, "moderation.blocklist.delete", partial(_delete_blocklist, item_id, tokens)
    )
    response.headers["ETag"] = f'"{result.version}"' if result.version else ""
    return result


def _delete_blocklist(item_id: int, tokens: list[str]) -> tuple[BlocklistDeleteResponse, dict[str, Any]]:
    """Return the version and count established by the conditional deletion."""
    svc = get_moderation_service()
    expected_version = ""
    if "*" not in tokens:
        current_state = svc.get_blocklist_state()
        current_version = str(current_state.get("version", ""))
        if current_version not in tokens:
            raise HTTPException(status_code=status.HTTP_412_PRECONDITION_FAILED, detail="Version conflict")
        expected_version = current_version
    ok, state = svc.delete_blocklist_index(expected_version, item_id)
    if not ok:
        if state.get("conflict"):
            raise HTTPException(status_code=status.HTTP_412_PRECONDITION_FAILED, detail="Version conflict")
        detail = state.get("error", "Unknown error")
        code = status.HTTP_400_BAD_REQUEST if detail == "index out of range" else status.HTTP_500_INTERNAL_SERVER_ERROR
        if code == status.HTTP_500_INTERNAL_SERVER_ERROR:
            detail = "Failed to delete blocklist line"
        raise HTTPException(status_code=code, detail=detail)
    version = str(state.get("version", ""))
    items = state.get("items") or []
    return BlocklistDeleteResponse(version=version, count=len(items)), {
        "version": version,
        "count": len(items),
        "persisted": True,
    }


@rules_router.post(
    "/moderation/blocklist/lint",
    response_model=BlocklistLintResponse,
    summary="Validate blocklist lines without persisting",
    tags=["moderation"],
)
async def lint_blocklist(
    payload: BlocklistLintRequest,
) -> BlocklistLintResponse:
    """Validate blocklist lines without persisting changes."""
    lines = []
    if payload.lines:
        lines = payload.lines
    elif payload.line:
        lines = [payload.line]
    else:
        raise HTTPException(status_code=400, detail="Provide 'lines' or 'line'")
    try:
        res = await _read_policy(lambda: get_moderation_service().lint_blocklist_lines(lines))
        items = [BlocklistLintItem(**it) for it in (res.get("items") or [])]
    except Exception as exc:
        logger.exception("Failed to lint blocklist lines")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to lint blocklist lines",
        ) from exc
    else:
        return BlocklistLintResponse(
            items=items,
            valid_count=int(res.get("valid_count", 0)),
            invalid_count=int(res.get("invalid_count", 0)),
        )


@rules_router.post(
    "/moderation/test",
    response_model=ModerationTestResponse,
    summary="Test moderation against sample text for a user",
    tags=["moderation"],
)
async def test_moderation(
    payload: ModerationTestRequest, request: Request, principal: CurrentPrincipal
) -> ModerationTestResponse:
    """Evaluate sample text against the effective moderation policy for a user."""
    with execution_scope():
        try:
            return await _test_moderation_scoped(payload, request, principal)
        except ModerationExecutionError:
            raise HTTPException(
                status_code=503,
                detail={"error_code": "moderation_unavailable", "message": "Moderation is currently unavailable"},
            ) from None


async def _test_moderation_scoped(
    payload: ModerationTestRequest, request: Request, principal: CurrentPrincipal
) -> ModerationTestResponse:
    base_service = await _read_policy(get_moderation_service)
    service = base_service
    user_id = _normalize_optional_identifier(payload.user_id)

    supervised_engine = None
    guardian_chat_type = "regular"
    guardian_dep_uid = None
    if payload.apply_guardian_overlay:
        if user_id is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="user_id is required when apply_guardian_overlay=true",
            )
        dependent_user_id = _normalize_optional_identifier(payload.dependent_user_id) or user_id
        if dependent_user_id != user_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="dependent_user_id must match user_id for live-chat guardian simulation",
            )
        guardian_chat_type = _normalize_chat_type(payload.chat_type)
        runtime = _supervised_policy.bootstrap_guardian_moderation_runtime(
            user_id=user_id,
            dependent_user_id=dependent_user_id,
            chat_type=guardian_chat_type,
        )
        guardian_dep_uid = runtime.dependent_user_id
        if runtime.supervised_engine is not None:
            supervised_engine = runtime.supervised_engine
            service = GuardianModerationProxy(
                base_service,
                runtime.supervised_engine,
                runtime.dependent_user_id,
                chat_type=runtime.chat_type,
            )

    effective_policy = await _read_policy(lambda: service.get_effective_policy(user_id, surface=None))
    result = await run_moderation_async(
        lambda: service.evaluate_text(payload.text, effective_policy, payload.phase),
        metadata=FailureMetadata("evaluate", payload.phase, len(payload.text)),
    )

    action = result.action
    category = result.category

    # When guardian overlay is active, run a direct supervised-engine pass
    # so notify-only rules are preserved (the proxy coerces notify→warn).
    if supervised_engine is not None and guardian_dep_uid is not None:
        supervised_result = await supervised_engine.check_text_async(
            payload.text,
            guardian_dep_uid,
            phase=payload.phase,
            chat_type=guardian_chat_type,
        )
        if supervised_result.action == "notify" and action == "pass":
            # The base pipeline saw nothing actionable but the supervised
            # engine matched a notify-only rule — surface it.
            action = "notify"
            category = supervised_result.matched_category or category
        elif supervised_result.action == "notify" and action == "warn":
            # The proxy coerced notify→warn; restore the original action
            # when the base policy itself didn't produce the warn.
            base_policy = await _read_policy(lambda: base_service.get_effective_policy(user_id, surface=None))
            base_result = await run_moderation_async(
                lambda: base_service.evaluate_text(payload.text, base_policy, payload.phase),
                metadata=FailureMetadata("evaluate", payload.phase, len(payload.text)),
            )
            if base_result.action == "pass":
                action = "notify"
                category = supervised_result.matched_category or category

    snapshot = effective_policy.to_dict()
    response = ModerationTestResponse(
        flagged=action != "pass",
        action=action,
        sample=result.sample,
        redacted_text=result.redacted_text,
        effective=snapshot,
        category=category,
    )
    await _audit_rules_action(
        request,
        principal,
        "moderation.test",
        {
            "flagged": response.flagged,
            "verdict": action,
            "phase": payload.phase,
            "policy_fingerprint": hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode("utf-8")).hexdigest(),
        },
        evaluation=True,
    )
    return response



@rules_router.post(
    "/moderation/classify",
    response_model=ModerationReviewItem,
    tags=["moderation"],
    summary="Classify an explicit sample with a configured model for human review",
)
async def classify_moderation_sample(
    payload: ModerationClassificationRequest,
    request: Request,
    principal: CurrentPrincipal,
    current_user: User = Depends(get_request_user),
    review: ModerationReviewService = Depends(get_moderation_review_service),
) -> ModerationReviewItem:
    """Save advisory model evidence; never change enforcement or make a human decision."""
    runtime = None
    try:
        owner, team_ids, org_ids, trusted_override = derive_trusted_credential_scope(request, current_user)
        current_owner = getattr(current_user, "id_int", None) or getattr(current_user, "id", None)
        if owner is None or principal.user_id != owner or str(current_owner) != str(owner):
            raise HTTPException(status_code=403, detail="Classification requires an authenticated user owner.")
        saved = saved_classification(payload, actor_id=principal.principal_id, review=review)
        if saved is not None:
            return ModerationReviewItem.model_validate(saved)
        if not _classification.audited_transport(payload.provider):
            raise ClassificationError("unsupported_provider")
        runtime = _provider_credential_runtime.ProviderCredentialRuntime(
            user_id=owner,
            team_ids=team_ids,
            org_ids=org_ids,
            trusted_base_url_override=trusted_override,
            server_config_snapshot=copy.deepcopy(_byok_helpers.load_server_config_snapshot()),
            override_snapshot_resolver=capture_provider_override_call_snapshot,
        )
        credentials = await runtime.resolve(payload.provider, model=payload.model)

        async def watch_disconnect() -> None:
            while not await generation_disconnected(request):
                await asyncio.sleep(0.05)

        if await generation_disconnected(request):
            raise HTTPException(status_code=499, detail="Classification stopped before inference.")

        operation = asyncio.create_task(
            classify_sample(
                payload,
                actor_id=principal.principal_id,
                user_id=owner,
                credentials=credentials,
                review=review,
                credential_runtime=runtime,
            )
        )
        monitor = asyncio.create_task(watch_disconnect())
        try:
            await asyncio.wait({operation, monitor}, return_when=asyncio.FIRST_COMPLETED)
            if monitor.done():
                monitor.result()
                raise HTTPException(
                    status_code=499, detail="Classification stopped. Check the saved receipt before retrying."
                )
            return ModerationReviewItem.model_validate(await operation)
        finally:
            operation.cancel()
            monitor.cancel()
            await await_owned_worker(asyncio.gather(operation, monitor, return_exceptions=True))
    except ClassificationError as exc:
        code = str(exc)
        status_code = {"receipt_conflict": 409, "unsupported_provider": 422, "invalid_result": 502}.get(code, 503)
        messages = {
            "receipt_conflict": "This request ID already belongs to a different or redacted sample. Open its Review item.",
            "unsupported_provider": "Model classification currently requires a configured llama.cpp model.",
            "invalid_result": "The model returned an incomplete or ungrounded result. No classification was saved.",
            "provider_not_configured": "The selected model provider is not configured.",
            "provider_failed": "The model request failed or timed out. Check the saved receipt before an explicit retry.",
        }
        raise HTTPException(status_code=status_code, detail={"code": code, "message": messages[code]}) from None
    except ByokResolutionError:
        raise HTTPException(status_code=503, detail="Provider credentials or configuration are unavailable.") from None
    finally:
        if runtime is not None:
            await await_owned_worker(runtime.close())


@review_router.get(
    "/moderation/review/items",
    response_model=ModerationReviewListResponse,
    summary="List sanitized moderation review items",
    tags=["moderation-review"],
    dependencies=[Depends(RequirePermission(MODERATION_REVIEW_READ))],
)
async def list_review_items(
    status_filter: str | None = Query(None, alias="status"),
    category: str | None = Query(None),
    severity: str | None = Query(None),
    source_type: str | None = Query(None),
    source_id: str | None = Query(None),
    user_id: str | None = Query(None),
    q: str | None = Query(None),
    sort: str | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
    cursor: str | None = Query(None),
) -> ModerationReviewListResponse:
    """List sanitized moderation review items with optional filters and pagination."""
    service = get_moderation_review_service()
    return await _run_review_store_call(
        service.list_items,
        status=status_filter,
        category=category,
        severity=severity,
        source_type=source_type,
        source_id=source_id,
        user_id=user_id,
        q=q,
        sort=sort,
        limit=limit,
        cursor=cursor,
    )


@review_router.get(
    "/moderation/review/items/{item_id}",
    response_model=ModerationReviewItem,
    summary="Get sanitized moderation review item detail",
    tags=["moderation-review"],
    dependencies=[Depends(RequirePermission(MODERATION_REVIEW_READ))],
)
async def get_review_item(item_id: str) -> ModerationReviewItem:
    """Return a sanitized moderation review item with decision history."""
    service = get_moderation_review_service()
    item = await _run_review_store_call(service.get_item, item_id)
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Review item not found")
    return item


@review_router.post(
    "/moderation/review/items/{item_id}/decision",
    response_model=ModerationReviewDecisionResponse,
    summary="Record a moderation review decision",
    tags=["moderation-review"],
    dependencies=[Depends(RequirePermission(MODERATION_REVIEW_DECIDE))],
)
async def decide_review_item(
    item_id: str,
    payload: ModerationReviewDecisionRequest,
    principal: CurrentPrincipal,
) -> ModerationReviewDecisionResponse:
    """Record a reviewer decision for a moderation review item."""
    service = get_moderation_review_service()
    try:
        return await _run_review_store_call(
            service.record_decision,
            item_id,
            action=payload.action,
            actor_id=principal.principal_id,
            reason=payload.reason,
            request_actor_id=payload.actor_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Review item not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@review_router.post(
    "/moderation/review/items/{item_id}/undo",
    response_model=ModerationReviewItem,
    summary="Undo a moderation review decision",
    tags=["moderation-review"],
    dependencies=[Depends(RequirePermission(MODERATION_REVIEW_DECIDE))],
)
async def undo_review_decision(
    item_id: str,
    payload: ModerationReviewUndoRequest,
    principal: CurrentPrincipal,
) -> ModerationReviewItem:
    """Undo a recent reviewer decision when its undo token is still valid."""
    service = get_moderation_review_service()
    try:
        return await _run_review_store_call(
            service.undo_decision,
            item_id,
            undo_token=payload.undo_token,
            actor_id=principal.principal_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Undo token not found") from exc
    except ValueError as exc:
        detail = str(exc) or "Undo is no longer available"
        code = status.HTTP_410_GONE if "expired" in detail.casefold() else status.HTTP_409_CONFLICT
        raise HTTPException(status_code=code, detail=detail) from exc


@review_router.post(
    "/moderation/review/bulk-decision",
    response_model=ModerationReviewBulkDecisionResponse,
    summary="Record a bulk moderation review decision",
    tags=["moderation-review"],
    dependencies=[Depends(RequirePermission(MODERATION_REVIEW_BULK_DECIDE))],
)
async def bulk_decide_review_items(
    payload: ModerationReviewBulkDecisionRequest,
    principal: CurrentPrincipal,
) -> ModerationReviewBulkDecisionResponse:
    """Record the same reviewer decision for multiple moderation review items."""
    service = get_moderation_review_service()
    try:
        return await _run_review_store_call(
            service.bulk_decision,
            item_ids=payload.item_ids,
            action=payload.action,
            actor_id=principal.principal_id,
            reason=payload.reason,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@review_router.get(
    "/moderation/review/audit",
    response_model=ModerationReviewAuditResponse,
    summary="List sanitized moderation review audit events",
    tags=["moderation-review"],
    dependencies=[Depends(RequirePermission(MODERATION_AUDIT_READ))],
)
async def list_review_audit(
    item_id: str | None = Query(None),
    decision_id: str | None = Query(None),
    actor_id: str | None = Query(None, alias="actor"),
    action: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
    cursor: str | None = Query(None),
) -> ModerationReviewAuditResponse:
    """List sanitized moderation review audit events."""
    service = get_moderation_review_service()
    return await _run_review_store_call(
        service.list_audit,
        item_id=item_id,
        decision_id=decision_id,
        actor_id=actor_id,
        action=action,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
        cursor=cursor,
    )


router.include_router(rules_router)
router.include_router(review_router)
