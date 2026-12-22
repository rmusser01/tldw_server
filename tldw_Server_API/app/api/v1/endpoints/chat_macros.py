"""REST endpoints for managing chat macros and macro runs."""

from __future__ import annotations

import asyncio
import hashlib
import re
from typing import Any, NoReturn

import yaml
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import CurrentPrincipal, TokenScopeGuard, check_rate_limit
from tldw_Server_API.app.api.v1.API_Deps.Chat_Macros_Deps import (
    get_chat_macros_service,
    try_get_acp_linked_session_service,
    try_get_acp_linked_store,
)
from tldw_Server_API.app.api.v1.API_Deps.jobs_deps import try_get_job_manager
from tldw_Server_API.app.api.v1.schemas.chat_macros import (
    ChatMacroBranchActiveOperationSummary,
    ChatMacroBranchSummary,
    ChatMacroCancelResponse,
    ChatMacroCloneRequest,
    ChatMacroCreateRequest,
    ChatMacroDetail,
    ChatMacroListResponse,
    ChatMacroOpenACPBranchRequest,
    ChatMacroOpenACPBranchResponse,
    ChatMacroOutputProfilesRequest,
    ChatMacroRunDetailResponse,
    ChatMacroRunRecordResponse,
    ChatMacroRunRequest,
    ChatMacroRunResponse,
    ChatMacroSettingsRequest,
    ChatMacroSettingsResponse,
    ChatMacroSummary,
    ChatMacroUpdateRequest,
    ChatMacroValidateRequest,
    ChatMacroValidateResponse,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError
from tldw_Server_API.app.core.Chat_Macros.acp_adapter import (
    capture_source_cut_for_admission,
    normalize_admission_acp_session_id,
)
from tldw_Server_API.app.core.Chat_Macros.acp_restore import (
    is_restore_receipt_ready,
    open_acp_branch,
    project_branch_lifecycle,
)
from tldw_Server_API.app.core.Chat_Macros.context_snapshot import build_macro_context_snapshot
from tldw_Server_API.app.core.Chat_Macros.exceptions import (
    MacroNotFoundError,
    MacroStorageError,
    MacroValidationError,
)
from tldw_Server_API.app.core.Chat_Macros.jobs import enqueue_chat_macro_run_job
from tldw_Server_API.app.core.Chat_Macros.models import MacroBranchRecord, MacroRunRecord
from tldw_Server_API.app.core.Chat_Macros.parser import (
    enforce_background_execution,
    normalize_structured_macro_args_with_presence,
)
from tldw_Server_API.app.core.Chat_Macros.service import ChatMacroCatalogItem, ChatMacrosService
from tldw_Server_API.app.core.Chat_Macros.settings import resolve_retention_intent

router = APIRouter(dependencies=[Depends(check_rate_limit)])

_SECRET_BEARER_RE = re.compile(r"(?i)\b(authorization\s*:\s*bearer\s+|bearer\s+)[^\s,;]+")
_SECRET_JSON_RE = re.compile(
    r"""(?ix)
    (?P<prefix>["'](?:api[_-]?key|x-api-key|token|password|secret)["']\s*:\s*)
    ["'][^"']+["']
    """
)
_SECRET_KV_RE = re.compile(
    r"""(?ix)
    (?P<prefix>\b(?:api[_-]?key|x-api-key|token|password|secret)\b\s*[:=]\s*)
    ["']?[^"'\s,;}]+["']?
    """
)
_OPENAI_KEY_RE = re.compile(r"sk-[A-Za-z0-9_-]{6,}")


def _summary(item: ChatMacroCatalogItem) -> ChatMacroSummary:
    """Map an internal catalog item to its public summary."""
    return ChatMacroSummary(
        name=item.name,
        command=item.command,
        description=item.description,
        enabled=item.enabled,
        source=item.source,
        immutable=item.immutable,
        digest=item.digest,
        builtin_version=item.builtin_version,
        schema_version=item.definition.schema_version,
        validation_status="valid",
        validation_error=None,
    )


async def _detail(service: ChatMacrosService, item: ChatMacroCatalogItem) -> ChatMacroDetail:
    """Load editable source and map one catalog item to API detail."""
    raw = yaml.safe_dump(item.definition.model_dump(mode="json"), sort_keys=False)
    supporting_files: dict[str, str] = {}
    if item.source == "user":
        stored = await asyncio.to_thread(service.storage.read, item.name)
        raw = stored.raw
        supporting_files = stored.supporting_files
    return ChatMacroDetail(
        summary=_summary(item),
        definition=item.definition.model_dump(mode="json"),
        raw=raw,
        supporting_files=supporting_files,
    )


def _macro_http_exception(exc: Exception) -> HTTPException:
    """Translate a typed macro-domain exception to an HTTP response."""
    if isinstance(exc, MacroNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, MacroValidationError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    message = str(exc)
    lowered = message.lower()
    if "already exists" in lowered or "conflict" in lowered:
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=message)
    if "exceeds" in lowered:
        return HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail=message)
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=message)


def _raise_macro_http(exc: Exception) -> None:
    """Raise the HTTP equivalent of a macro-domain exception."""
    raise _macro_http_exception(exc) from exc


def _safe_error(value: str | None) -> str | None:
    """Redact and bound a persisted error before returning it to clients."""
    if not value:
        return None
    redacted = _SECRET_BEARER_RE.sub(r"\1[redacted]", value)
    redacted = _SECRET_JSON_RE.sub(r'\g<prefix>"[redacted]"', redacted)
    redacted = _SECRET_KV_RE.sub(r"\g<prefix>[redacted]", redacted)
    redacted = _OPENAI_KEY_RE.sub("[redacted]", redacted)
    return redacted[:500]


def _run_response(run: MacroRunRecord) -> ChatMacroRunResponse:
    """Map a durable run to the dispatch response shape."""
    return ChatMacroRunResponse(
        run_id=run.run_id,
        status=run.status,
        detail_url=f"/api/v1/chat/macros/runs/{run.run_id}",
        job_id=run.job_id,
    )


def _run_record_response(run: MacroRunRecord) -> ChatMacroRunRecordResponse:
    """Map a durable run to the public status record."""
    return ChatMacroRunRecordResponse(
        run_id=run.run_id,
        macro_name=run.macro_name,
        macro_command=run.macro_command,
        macro_source=run.macro_source,
        macro_version=run.macro_version,
        macro_digest=run.macro_digest,
        normalized_args=run.normalized_args,
        status=run.status,
        surface=run.surface,
        conversation_id=run.conversation_id,
        workspace_id=run.workspace_id,
        acp_session_id=run.acp_session_id,
        job_id=run.job_id,
        output_profile=run.output_profile,
        status_message_id=run.status_message_id,
        final_message_id=run.final_message_id,
        final_output=run.final_output,
        final_output_format=run.final_output_format,
        final_post_status=run.final_post_status,
        cancel_requested_at=run.cancel_requested_at,
        error_code=run.error_code,
        error=_safe_error(run.error_message),
        created_at=run.created_at,
        started_at=run.started_at,
        completed_at=run.completed_at,
        updated_at=run.updated_at,
    )


def _linked_restore_http_status(code: str) -> int:
    if code in {"branch_not_found", "operation_not_found"}:
        return status.HTTP_404_NOT_FOUND
    if code in {"invalid_operation_claim", "invalid_owner_command"}:
        return status.HTTP_400_BAD_REQUEST
    if code == "permission_denied":
        return status.HTTP_403_FORBIDDEN
    if code in {"retention_capacity_exceeded", "runtime_capacity_exceeded", "context_budget_exceeded"}:
        return status.HTTP_429_TOO_MANY_REQUESTS
    if code in {
        "runtime_unavailable",
        "policy_unavailable",
        "inaccessible_owner",
        "owner_timeout",
        "owner_command_failed",
    }:
        return status.HTTP_503_SERVICE_UNAVAILABLE
    return status.HTTP_409_CONFLICT


def _raise_linked_restore_http(code: str) -> NoReturn:
    raise HTTPException(
        status_code=_linked_restore_http_status(code),
        detail={"code": code, "message": code},
    )


async def _check_open_acp_policy_and_requests(
    request: Request,
    *,
    user_id: int,
) -> tuple[Any | None, bool]:
    """Verify fail-closed Resource Governor policy/governor and charge requests once per entity."""
    from tldw_Server_API.app.core.config import rg_enabled, rg_policy_store
    from tldw_Server_API.app.core.Resource_Governance.governor import RGRequest
    from tldw_Server_API.app.core.Resource_Governance.policy_loader import default_policy_loader

    policy_id = "chat_macros.open_acp"
    db_store_mode = rg_policy_store("file").strip().lower() == "db"
    try:
        loader = getattr(request.app.state, "rg_policy_loader", None)
        if db_store_mode and (loader is None or getattr(request.app.state, "rg_policy_store", "db") != "db"):
            _raise_linked_restore_http("policy_unavailable")
        if loader is None:
            if bool(rg_enabled(True)):
                loader = default_policy_loader()
                await loader.load_once()
            else:
                return None, False
        policy = loader.get_policy(policy_id)
        if not isinstance(policy, dict) or not policy:
            _raise_linked_restore_http("policy_unavailable")

        governor = getattr(request.app.state, "rg_governor", None)
        if governor is None:
            if bool(rg_enabled(True)):
                _raise_linked_restore_http("policy_unavailable")
            return None, True

        entity = f"user:{user_id}"
        already_charged_requests = (
            getattr(request.state, "rg_policy_id", None) == policy_id
            and getattr(request.state, "rg_ingress_entity", None) == entity
        )
        if not already_charged_requests:
            decision, req_handle = await governor.reserve(
                RGRequest(
                    entity=entity,
                    categories={"requests": {"units": 1}},
                    tags={"policy_id": policy_id, "endpoint": policy_id},
                ),
                op_id=f"open-acp-req:{user_id}:{id(request)}",
            )
            if not getattr(decision, "allowed", False):
                retry_after = getattr(decision, "retry_after", None)
                headers = {"Retry-After": str(int(retry_after))} if retry_after is not None else None
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail={"code": "runtime_capacity_exceeded", "message": "runtime_capacity_exceeded"},
                    headers=headers,
                )
            if req_handle is not None:
                await governor.commit(req_handle, actuals={"requests": 1})
        return governor, True
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - fail closed on any RG loader/backend failure
        logger.warning("open-acp Resource Governor unavailable: {}", type(exc).__name__)
        _raise_linked_restore_http("policy_unavailable")


def _make_open_acp_jobs_rg_checker(
    governor: Any,
    *,
    user_id: int,
    run_id: str,
    branch_id: str,
    idempotency_key: str,
    expected_generation: int,
    expected_history_revision: int,
) -> Any:
    from tldw_Server_API.app.core.Resource_Governance.governor import RGRequest

    policy_id = "chat_macros.open_acp"
    digest = hashlib.sha256(
        f"{user_id}:{run_id}:{branch_id}:{idempotency_key}:{expected_generation}:{expected_history_revision}".encode()
    ).hexdigest()
    op_id = f"open-acp-job:{digest}"

    async def _reserve_jobs(uid: int, branch_ref: Any) -> tuple[Any, str] | None:
        del branch_ref
        if governor is None:
            return None
        try:
            decision, handle_id = await governor.reserve(
                RGRequest(
                    entity=f"user:{uid}",
                    categories={"jobs": {"units": 1}},
                    tags={"policy_id": policy_id, "endpoint": policy_id},
                ),
                op_id=op_id,
            )
        except Exception as exc:  # noqa: BLE001 - fail closed on any RG reserve failure
            logger.warning("open-acp jobs RG reserve failed: {}", type(exc).__name__)
            raise LinkedACPError("policy_unavailable") from None
        if not getattr(decision, "allowed", False):
            raise LinkedACPError("runtime_capacity_exceeded")
        return (governor, str(handle_id)) if handle_id is not None else None

    return _reserve_jobs


def _branch_summary(
    branch: MacroBranchRecord,
    *,
    user_id: int | None = None,
    run_status: str = "completed",
    linked_store: Any = None,
    retention_days: int = 30,
    max_context_bytes: int | None = None,
) -> ChatMacroBranchSummary:
    """Map a durable branch record to its sanitized public status summary."""
    lifecycle: dict[str, Any] = {}
    if user_id is not None:
        lifecycle = project_branch_lifecycle(
            branch,
            user_id=user_id,
            run_status=run_status,
            linked_store=linked_store,
            retention_days=retention_days,
            max_context_bytes=max_context_bytes,
        )
    raw_active_op = lifecycle.get("active_operation")
    active_op = ChatMacroBranchActiveOperationSummary(**raw_active_op) if isinstance(raw_active_op, dict) else None
    return ChatMacroBranchSummary(
        branch_id=branch.branch_id,
        step_id=branch.step_id,
        label=branch.label,
        output_name=branch.output_name,
        status=branch.status,
        attempt_count=branch.attempt_count,
        output=branch.output_text,
        retained=branch.retained,
        error_code=branch.error_code,
        error=_safe_error(branch.error_message),
        created_at=branch.created_at,
        started_at=branch.started_at,
        finished_at=branch.finished_at,
        execution_strategy=lifecycle.get("execution_strategy", branch.execution_strategy),
        fallback_reason=lifecycle.get("fallback_reason", branch.fallback_reason),
        retention_intent=lifecycle.get("retention_intent", branch.retention_intent),
        retention_source=lifecycle.get("retention_source", branch.retention_source),
        acp_child_session_id=lifecycle.get("acp_child_session_id", branch.acp_child_session_id),
        acp_root_session_id=lifecycle.get("acp_root_session_id", branch.acp_root_session_id),
        acp_latest_session_id=lifecycle.get("acp_latest_session_id", branch.acp_latest_session_id),
        acp_generation=lifecycle.get("acp_generation", branch.acp_generation),
        acp_history_revision=lifecycle.get("acp_history_revision", branch.acp_history_revision),
        acp_history_status=lifecycle.get("acp_history_status", branch.acp_history_status),
        acp_runtime_status=lifecycle.get("acp_runtime_status", branch.acp_runtime_status),
        acp_history_expires_at=lifecycle.get("acp_history_expires_at", branch.acp_history_expires_at),
        acp_active_receipt_id=lifecycle.get("acp_active_receipt_id", branch.acp_active_receipt_id),
        acp_cleanup_receipt_id=lifecycle.get("acp_cleanup_receipt_id", branch.acp_cleanup_receipt_id),
        lifecycle_state=lifecycle.get("lifecycle_state", "none"),
        replay_eligible=bool(lifecycle.get("replay_eligible", False)),
        permitted_actions=list(lifecycle.get("permitted_actions", [])),
        restore_boundary=lifecycle.get("restore_boundary"),
        active_operation=active_op,
    )


def _get_user_run(service: ChatMacrosService, run_id: str) -> MacroRunRecord:
    """Load a user-owned run or raise the domain not-found error."""
    run = service.repository.get_run(run_id)
    if run is None or run.user_id != service.user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Macro run not found")
    return run


@router.get("", response_model=ChatMacroListResponse)
async def list_chat_macros(
    service: ChatMacrosService = Depends(get_chat_macros_service),
) -> ChatMacroListResponse:
    """List built-in and user-defined macros available to the current user."""
    try:
        items = await asyncio.to_thread(service.list_macros)
        macros = [_summary(item) for item in items]
        return ChatMacroListResponse(macros=macros, count=len(macros))
    except (MacroNotFoundError, MacroStorageError, MacroValidationError) as exc:
        _raise_macro_http(exc)
    except Exception as exc:
        logger.exception("Failed to list chat macros for user_id={}", service.user_id)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to list chat macros") from exc


@router.post("", response_model=ChatMacroDetail, status_code=status.HTTP_201_CREATED)
async def create_chat_macro(
    request: ChatMacroCreateRequest,
    service: ChatMacrosService = Depends(get_chat_macros_service),
) -> ChatMacroDetail:
    """Create and persist a user-defined chat macro."""
    try:
        item = await asyncio.to_thread(
            service.create_macro,
            request.name,
            request.raw,
            request.supporting_files,
        )
        return await _detail(service, item)
    except (MacroNotFoundError, MacroStorageError, MacroValidationError) as exc:
        _raise_macro_http(exc)


@router.post("/validate", response_model=ChatMacroValidateResponse)
async def validate_chat_macro(
    request: ChatMacroValidateRequest,
    service: ChatMacrosService = Depends(get_chat_macros_service),
) -> ChatMacroValidateResponse:
    """Validate a macro definition without persisting it."""
    try:
        definition = await asyncio.to_thread(service.validate_macro, request.raw)
        return ChatMacroValidateResponse(valid=True, macro=definition.model_dump(mode="json"), error=None)
    except (MacroValidationError, MacroStorageError) as exc:
        return ChatMacroValidateResponse(valid=False, macro=None, error=str(exc))


@router.get("/settings", response_model=ChatMacroSettingsResponse)
async def get_chat_macro_settings(
    service: ChatMacrosService = Depends(get_chat_macros_service),
) -> ChatMacroSettingsResponse:
    """Return the current user's chat macro settings."""
    try:
        settings_payload = await asyncio.to_thread(service.get_settings)
        return ChatMacroSettingsResponse(settings=settings_payload)
    except MacroStorageError as exc:
        raise _macro_http_exception(exc) from exc


@router.put("/settings", response_model=ChatMacroSettingsResponse)
async def update_chat_macro_settings(
    request: ChatMacroSettingsRequest,
    service: ChatMacrosService = Depends(get_chat_macros_service),
) -> ChatMacroSettingsResponse:
    """Validate and persist the current user's chat macro settings."""
    try:
        settings_payload = await asyncio.to_thread(service.save_settings, request.settings)
        return ChatMacroSettingsResponse(settings=settings_payload)
    except (MacroValidationError, MacroStorageError) as exc:
        _raise_macro_http(exc)


@router.put("/settings/output-profiles", response_model=ChatMacroSettingsResponse)
async def update_chat_macro_output_profiles(
    request: ChatMacroOutputProfilesRequest,
    service: ChatMacrosService = Depends(get_chat_macros_service),
) -> ChatMacroSettingsResponse:
    """Atomically replace profiles while retaining other current user settings."""
    try:
        settings_payload = await asyncio.to_thread(service.save_output_profiles, request.output_profiles)
        return ChatMacroSettingsResponse(settings=settings_payload)
    except (MacroValidationError, MacroStorageError) as exc:
        _raise_macro_http(exc)


@router.post("/run", response_model=ChatMacroRunResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_chat_macro_run(
    request: ChatMacroRunRequest,
    service: ChatMacrosService = Depends(get_chat_macros_service),
    job_manager: Any = Depends(try_get_job_manager),
    acp_linked_store: Any = Depends(try_get_acp_linked_store),
) -> ChatMacroRunResponse:
    """Create a durable macro run and enqueue it for background execution."""
    try:
        item = await asyncio.to_thread(service.get_macro, request.macro_name)
        if not item.enabled:
            raise MacroValidationError("macro is disabled")
        normalized_args, supplied_args = normalize_structured_macro_args_with_presence(
            item.definition,
            request.args,
        )
        enforce_background_execution(normalized_args)
        normalized_args["mode"] = request.mode
        output_profile = request.output_profile or str(normalized_args.get("output_profile") or item.definition.output_profile)
        resolved_profile = await asyncio.to_thread(service.resolve_output_profile, output_profile)
        output_profile = resolved_profile.name
        normalized_args["output_profile"] = output_profile
        if job_manager is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Jobs manager unavailable.",
            )
        user_settings = await asyncio.to_thread(service.get_settings)
        retention_intent, retention_source = resolve_retention_intent(
            normalized_args,
            supplied_args,
            item.definition,
            bool(user_settings.get("retain_scratch_branches", False)),
        )
        raw_context = dict(request.context_snapshot or {})
        acp_session_id = normalize_admission_acp_session_id(request.acp_session_id)
        if acp_session_id is None:
            acp_session_id = normalize_admission_acp_session_id(raw_context.get("acp_session_id"))
        source_cut, source_cut_error = await asyncio.to_thread(
            capture_source_cut_for_admission,
            user_id=service.user_id,
            acp_session_id=acp_session_id,
            acp_linked_store=acp_linked_store,
        )
        snapshot = build_macro_context_snapshot(
            chat_db=None,
            conversation_id=request.conversation_id or raw_context.get("conversation_id"),
            workspace_id=request.workspace_id or raw_context.get("workspace_id"),
            acp_session_id=acp_session_id,
            request_messages=raw_context.get("messages"),
            model_selection=request.model_selection or raw_context.get("model_selection"),
            output_profile=output_profile,
            request_metadata=raw_context,
            supplied_args=supplied_args,
            retention_intent=retention_intent,
            retention_source=retention_source,
            source_cut=source_cut,
            source_cut_error=source_cut_error,
        )
        run = await asyncio.to_thread(
            service.repository.create_run,
            user_id=service.user_id,
            macro_name=item.name,
            macro_command=item.command,
            macro_source=item.source,
            macro_version=item.builtin_version,
            macro_digest=item.digest,
            normalized_args=normalized_args,
            status="pending",
            surface=request.surface,
            conversation_id=snapshot.conversation_id,
            workspace_id=snapshot.workspace_id,
            acp_session_id=snapshot.acp_session_id,
            output_profile=output_profile,
            context_snapshot=snapshot.model_dump(mode="json"),
            model_selection=snapshot.model_selection,
        )
        if job_manager is not None:
            try:
                await asyncio.to_thread(
                    enqueue_chat_macro_run_job,
                    macro_run_id=run.run_id,
                    user_id=service.user_id,
                    macro_digest=item.digest,
                    normalized_args=normalized_args,
                    job_manager=job_manager,
                )
            except (MacroStorageError, TypeError, ValueError, RuntimeError) as exc:
                await asyncio.to_thread(
                    service.repository.update_run_status,
                    run.run_id,
                    status="failed",
                    error_code="job_enqueue_failed",
                    error_message="Failed to enqueue macro run.",
                )
                logger.warning("Failed to enqueue chat macro run {}: {}", run.run_id, type(exc).__name__)
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Failed to enqueue macro run.",
                ) from exc
        return _run_response(run)
    except (MacroNotFoundError, MacroStorageError, MacroValidationError) as exc:
        _raise_macro_http(exc)


@router.get("/runs/{run_id}", response_model=ChatMacroRunDetailResponse)
async def get_chat_macro_run(
    run_id: str,
    service: ChatMacrosService = Depends(get_chat_macros_service),
    acp_linked_store: Any = Depends(try_get_acp_linked_store),
    linked_service: Any = Depends(try_get_acp_linked_session_service),
) -> ChatMacroRunDetailResponse:
    """Return a user-owned macro run and its sanitized, read-only branch lifecycle summaries."""
    try:
        run = await asyncio.to_thread(_get_user_run, service, run_id)
        stored_branches = await asyncio.to_thread(service.repository.list_branches, run_id)
        owner_id = int(service.user_id)
        retention_days = int(linked_service.retention_days) if linked_service is not None else 30
        max_context_bytes = linked_service.max_context_bytes if linked_service is not None else None
        store = linked_service.store if linked_service is not None else acp_linked_store
        branches = [
            _branch_summary(
                branch,
                user_id=owner_id,
                run_status=run.status,
                linked_store=store,
                retention_days=retention_days,
                max_context_bytes=max_context_bytes,
            )
            for branch in stored_branches
        ]
        return ChatMacroRunDetailResponse(run=_run_record_response(run), branches=branches)
    except HTTPException:
        raise
    except MacroStorageError as exc:
        raise _macro_http_exception(exc) from exc


@router.post(
    "/runs/{run_id}/branches/{branch_id}/open-acp",
    response_model=ChatMacroOpenACPBranchResponse,
    responses={
        200: {"description": "Authorized active/restored session ready."},
        202: {"description": "Creation/admission reconciliation in progress."},
    },
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat_macros.open_acp"))],
)
async def open_chat_macro_acp_branch(
    run_id: str,
    branch_id: str,
    payload: ChatMacroOpenACPBranchRequest,
    request: Request,
    response: Response,
    principal: CurrentPrincipal,
    service: ChatMacrosService = Depends(get_chat_macros_service),
    job_manager: Any = Depends(try_get_job_manager),
    linked_service: Any = Depends(try_get_acp_linked_session_service),
) -> ChatMacroOpenACPBranchResponse:
    """Admit or converge a governed Jobs-backed interactive ACP restore for one macro branch."""
    if principal.user_id is None:
        _raise_linked_restore_http("permission_denied")
    owner_id = int(principal.user_id)
    governor, _ = await _check_open_acp_policy_and_requests(request, user_id=owner_id)
    rg_checker = (
        _make_open_acp_jobs_rg_checker(
            governor,
            user_id=owner_id,
            run_id=run_id,
            branch_id=branch_id,
            idempotency_key=payload.idempotency_key,
            expected_generation=payload.expected_generation,
            expected_history_revision=payload.expected_history_revision,
        )
        if governor is not None
        else None
    )
    try:
        receipt = await open_acp_branch(
            owner_id,
            run_id,
            branch_id,
            payload.expected_generation,
            payload.expected_history_revision,
            payload.idempotency_key,
            repository=service.repository,
            linked_service=linked_service,
            job_manager=job_manager,
            rg_checker=rg_checker,
        )
        ready = is_restore_receipt_ready(receipt)
        response.status_code = status.HTTP_200_OK if ready else status.HTTP_202_ACCEPTED
        return ChatMacroOpenACPBranchResponse(
            status="ready" if ready else "pending",
            operation_id=receipt.receipt_id,
            run_id=run_id,
            branch_id=branch_id,
            session_id=receipt.session_id if ready else None,
            generation=receipt.generation,
            history_revision=receipt.history_revision,
            poll_url=f"/api/v1/chat/macros/runs/{run_id}",
            restore_boundary="history_only",
        )
    except PermissionError:
        _raise_linked_restore_http("permission_denied")
    except LinkedACPError as exc:
        _raise_linked_restore_http(exc.code)
    except MacroStorageError as exc:
        raise _macro_http_exception(exc) from exc


@router.post("/runs/{run_id}/cancel", response_model=ChatMacroCancelResponse)
async def cancel_chat_macro_run(
    run_id: str,
    service: ChatMacrosService = Depends(get_chat_macros_service),
) -> ChatMacroCancelResponse:
    """Request cancellation of a user-owned macro run."""
    try:
        await asyncio.to_thread(_get_user_run, service, run_id)
        run = await asyncio.to_thread(service.repository.request_cancel, run_id)
        return ChatMacroCancelResponse(
            run_id=run.run_id,
            status=run.status,
            cancel_requested_at=run.cancel_requested_at,
        )
    except HTTPException:
        raise
    except MacroStorageError as exc:
        raise _macro_http_exception(exc) from exc


@router.post("/{name}/clone", response_model=ChatMacroDetail, status_code=status.HTTP_201_CREATED)
async def clone_chat_macro(
    name: str,
    request: ChatMacroCloneRequest,
    service: ChatMacrosService = Depends(get_chat_macros_service),
) -> ChatMacroDetail:
    """Clone an immutable built-in macro into user storage."""
    try:
        item = await asyncio.to_thread(
            service.clone_builtin,
            name,
            new_name=request.name,
            command=request.command,
        )
        return await _detail(service, item)
    except (MacroNotFoundError, MacroStorageError, MacroValidationError) as exc:
        _raise_macro_http(exc)


@router.get("/{name}", response_model=ChatMacroDetail)
async def get_chat_macro(
    name: str,
    service: ChatMacrosService = Depends(get_chat_macros_service),
) -> ChatMacroDetail:
    """Return one built-in or user-defined macro."""
    try:
        item = await asyncio.to_thread(service.get_macro, name)
        return await _detail(service, item)
    except (MacroNotFoundError, MacroStorageError, MacroValidationError) as exc:
        _raise_macro_http(exc)


@router.put("/{name}", response_model=ChatMacroDetail)
async def update_chat_macro(
    name: str,
    request: ChatMacroUpdateRequest,
    service: ChatMacrosService = Depends(get_chat_macros_service),
) -> ChatMacroDetail:
    """Update a user macro definition or a macro's enabled state."""
    try:
        if request.raw is None:
            item = await asyncio.to_thread(service.set_macro_enabled, name, bool(request.enabled))
        else:
            item = await asyncio.to_thread(
                service.update_macro,
                name,
                request.raw,
                request.supporting_files,
            )
        return await _detail(service, item)
    except (MacroNotFoundError, MacroStorageError, MacroValidationError) as exc:
        _raise_macro_http(exc)


@router.delete("/{name}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_chat_macro(
    name: str,
    service: ChatMacrosService = Depends(get_chat_macros_service),
) -> Response:
    """Delete a mutable user-defined macro."""
    try:
        await asyncio.to_thread(service.delete_macro, name)
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    except (MacroNotFoundError, MacroStorageError, MacroValidationError) as exc:
        _raise_macro_http(exc)
