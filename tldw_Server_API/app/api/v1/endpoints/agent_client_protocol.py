from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
import tempfile
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
    WebSocketException,
    status,
)
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import ValidationError

import tldw_Server_API.app.core.Agent_Client_Protocol.runner_client as _runner_client
import tldw_Server_API.app.core.Streaming.streams as _streams
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import TokenScopeGuard, User, get_request_user
from tldw_Server_API.app.api.v1.schemas.agent_client_protocol import (
    ACP_COMPATIBILITY_DOCS_URL,
    ACPAgentCompatibilityStatus,
    ACPAgentHealthEntry,
    ACPAgentHealthResponse,
    ACPAgentInfo,
    ACPAgentListResponse,
    ACPAgentRegisterRequest,
    ACPAgentRegistrationResponse,
    ACPAgentUpdateRequest,
    ACPAskUserAnswerRequest,
    ACPAsyncPromptRequest,
    ACPAsyncPromptResponse,
    ACPCheckpointListResponse,
    ACPDispatchHoldRequest,
    ACPHealthResponse,
    ACPPermissionDecisionRequest,
    ACPPermissionDecisionResponse,
    ACPPlanUpdateRequest,
    ACPPromptOperationStatusResponse,
    ACPRollbackRequest,
    ACPRollbackResponse,
    ACPSessionCancelRequest,
    ACPSessionCloseRequest,
    ACPSessionDetailResponse,
    ACPSessionForkRequest,
    ACPSessionForkResponse,
    ACPSessionInfo,
    ACPSessionListResponse,
    ACPSessionNewRequest,
    ACPSessionNewResponse,
    ACPSessionPromptRequest,
    ACPSessionPromptResponse,
    ACPSessionUpdatesResponse,
    ACPSessionUsageResponse,
    ACPSetupGuideResponse,
    ACPSteerDirectiveRequest,
    ACPTaskStatusResponse,
    ACPTokenUsage,
)
from tldw_Server_API.app.api.v1.utils.in_memory_limits import SlidingWindowLimiter
from tldw_Server_API.app.api.v1.utils.pagination import build_offset_pagination_meta
from tldw_Server_API.app.core.Agent_Client_Protocol.agent_registry import classify_agent_entrypoint
from tldw_Server_API.app.core.Agent_Client_Protocol.consumers.checkpoint_consumer import CheckpointConsumer
from tldw_Server_API.app.core.Agent_Client_Protocol.consumers.sse_consumer import SSEConsumer
from tldw_Server_API.app.core.Agent_Client_Protocol.event_bus import (
    get_or_create_session_event_bus,
    get_session_event_bus,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.runner_client import (
    ACPGovernanceDeniedError,
    ACPRunnerClient,
    SessionWebSocketSender,
    get_runner_client,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.stdio_client import ACPResponseError
from tldw_Server_API.app.core.AuthNZ.exceptions import InvalidTokenError, TokenExpiredError
from tldw_Server_API.app.core.AuthNZ.websocket_principal import (
    DEPRECATED_WS_CHANNEL,
    WS_UNAUTHENTICATED,
    auth_subprotocol,
    has_ws_credential,
    resolve_ws_principal_or_deprecated_query,
    verify_ws_credential,
)
from tldw_Server_API.app.core.Streaming.streams import WebSocketStream
from tldw_Server_API.app.services.acp_runtime_policy_service import ACPRuntimePolicyService
from tldw_Server_API.app.services.admin_acp_sessions_service import (
    ACPSessionStore,
    SessionRecord,
    get_acp_session_store,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import ACPInteractiveControlHub
    from tldw_Server_API.app.services.acp_linked_session_service import ACPLinkedSessionService


router = APIRouter(prefix="/acp", tags=["acp"])

# ---------------------------------------------------------------------------
# Per-session checkpoint consumer registry
# ---------------------------------------------------------------------------

_CHECKPOINT_CONSUMERS: dict[str, CheckpointConsumer] = {}
_CHECKPOINT_CONSUMERS_LOCK = threading.Lock()
_DETACHED_PROMPT_TASKS: set[asyncio.Task[Any]] = set()


async def _safe_ws_send_json(stream: WebSocketStream | SessionWebSocketSender, payload: dict[str, Any]) -> bool:
    """Send JSON on a WebSocketStream without failing if the observer detached."""
    try:
        await stream.send_json(payload)
        return True
    except Exception:
        return False


async def _enforce_acp_prompt_guards(*, session_id: str, user_id: int) -> None:
    """Unified D5 admission guard shared across REST and WebSocket prompt submission."""
    from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import (
        get_acp_interactive_control_hub,
    )

    hold = get_acp_interactive_control_hub().is_dispatch_held(session_id)
    if hold is not None and hold.get("held"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "dispatch_held",
                "message": hold.get("reason") or "Session dispatches are currently held",
            },
        )
    _acp_enforce_control_rate_limit(user_id=int(user_id), action="prompt")
    try:
        store = await get_acp_session_store()
        token_error = await store.check_token_quota(session_id)
        if token_error:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=token_error,
            )
        rec = await store.get_session_metadata(session_id)
        if rec and rec.budget_exhausted:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "code": "budget_exhausted",
                    "message": "Session token budget has been exhausted",
                    "token_budget": rec.token_budget,
                    "total_tokens": rec.usage.total_tokens,
                },
            )
    except HTTPException:
        raise
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning("ACP prompt admission guard check failed (non-blocking): {}", exc)

_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS = (
    ACPResponseError,
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    json.JSONDecodeError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TokenExpiredError,
    TypeError,
    UnicodeDecodeError,
    InvalidTokenError,
    ValueError,
)

_ACP_WS_QUOTA_LOCK = threading.Lock()
_ACP_WS_ACTIVE_TOTAL = 0
_ACP_WS_ACTIVE_BY_USER: dict[str, int] = {}
_ACP_WS_ACTIVE_BY_PERSONA: dict[str, int] = {}
_ACP_WS_ACTIVE_BY_SESSION: dict[str, int] = {}


_ACP_CONTROL_RATE_LIMITER = SlidingWindowLimiter()
_ACP_AUDIT_LOCK = threading.Lock()
_ACP_AUDIT_EVENTS: deque[dict[str, Any]] = deque(maxlen=5000)
_ACP_RECONCILIATION_LOCK = threading.Lock()
_ACP_RECONCILIATION: OrderedDict[str, dict[str, Any]] = OrderedDict()
_ACP_DIAGNOSTIC_REASON_MAP: dict[str, str] = {
    "acp_governance_blocked": "blocked",
    "governance_blocked": "blocked",
    "blocked": "blocked",
    "acp_timeout": "timed_out",
    "timeout": "timed_out",
    "timed_out": "timed_out",
    "cancelled": "cancelled",
    "cancelled_by_user": "cancelled",
    "validation_error": "failed_validation",
    "failed_validation": "failed_validation",
    "authz_error": "authz_error",
    "authorization_error": "authz_error",
    "permission_denied": "authz_error",
    "session_not_found": "authz_error",
    "retry_exhausted": "retry_exhausted",
    "failed_runtime": "failed_runtime",
    "runtime_error": "failed_runtime",
    "invariant_violation": "invariant_violation",
}
_ACP_SUPPORT_STATES = frozenset({
    "supported",
    "supported_with_caveats",
    "experimental",
    "documented_unverified",
    "unsupported",
})
_ACP_VERIFICATION_LEVELS = frozenset({
    "documented_only",
    "stub_smoke_tested",
    "live_e2e_tested",
    "sandbox_tested",
    "production_supported",
})


def get_acp_runtime_policy_service() -> ACPRuntimePolicyService:
    """Provide the ACP runtime policy service for endpoint dependency injection."""
    return ACPRuntimePolicyService()


def get_acp_linked_session_service() -> ACPLinkedSessionService | None:
    """Return the wired ACPLinkedSessionService for linked sessions, or None (fail-closed)."""
    return None


def _linked_error_http_status(code: str) -> int:
    if code in {"operation_not_found", "session_not_found"}:
        return status.HTTP_404_NOT_FOUND
    if code in {"invalid_operation_claim", "invalid_owner_command"}:
        return status.HTTP_400_BAD_REQUEST
    if code == "permission_denied":
        return status.HTTP_403_FORBIDDEN
    if code in {"retention_capacity_exceeded", "runtime_capacity_exceeded"}:
        return status.HTTP_429_TOO_MANY_REQUESTS
    if code in {"runtime_unavailable", "inaccessible_owner", "owner_timeout", "owner_command_failed"}:
        return status.HTTP_503_SERVICE_UNAVAILABLE
    return status.HTTP_409_CONFLICT


def _raise_linked_http_error(code: str) -> None:
    raise HTTPException(
        status_code=_linked_error_http_status(code),
        detail={"code": code, "message": code},
    )


def _resolve_linked_generation(raw_gen: object, fallback_gen: object) -> int:
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError

    if raw_gen is not None:
        if type(raw_gen) is not int or raw_gen < 1:
            raise LinkedACPError("invalid_operation_claim")
        return raw_gen
    if type(fallback_gen) is not int or fallback_gen < 1:
        raise LinkedACPError("runtime_unavailable")
    return fallback_gen


def _check_linked_dispatch_hold(session_id: str) -> dict[str, Any] | None:
    from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import (
        get_acp_interactive_control_hub,
    )

    hold = get_acp_interactive_control_hub().is_dispatch_held(session_id)
    if hold is not None and hold.get("held"):
        return hold
    return None


async def _send_ws_linked_error(
    stream: WebSocketStream | SessionWebSocketSender,
    session_id: str,
    code: str,
) -> None:
    await _safe_ws_send_json(stream, {
        "type": "error",
        "code": code,
        "message": code,
        "session_id": session_id,
    })


def _validate_linked_key_shape(key: object) -> str:
    if (
        type(key) is not str
        or not key
        or key != key.strip()
        or len(key) > 256
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in key)
    ):
        from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError

        raise LinkedACPError("invalid_operation_claim")
    return key


async def _get_linked_session_context(session_id: str) -> tuple[Any, Any] | None:
    """Return (store, record) for linked sessions; fail closed if metadata lookup errors."""
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError

    try:
        store = await get_acp_session_store()
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning("ACP linked session store lookup failed ({})", type(exc).__name__)
        raise LinkedACPError("runtime_unavailable") from None
    getter = getattr(store, "get_session_metadata", None)
    if not callable(getter):
        return None
    try:
        record = await getter(session_id)
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning("ACP linked session metadata lookup failed ({})", type(exc).__name__)
        raise LinkedACPError("runtime_unavailable") from None
    if record is not None and getattr(record, "linked_run_id", None) is not None:
        return store, record
    return None


async def _get_linked_session_context_http(session_id: str) -> tuple[Any, Any] | None:
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError

    try:
        return await _get_linked_session_context(session_id)
    except LinkedACPError as exc:
        _raise_linked_http_error(exc.code)
        return None  # unreachable; keeps mypy return narrowing explicit


def _resolve_linked_retention_seconds(store: Any) -> int:
    raw_days = getattr(store, "_session_retention_days", 30)
    if type(raw_days) is int:
        return raw_days * 86400 if raw_days >= 0 else -1
    return 30 * 86400


def _extract_linked_http_error_code(exc: HTTPException) -> str:
    if isinstance(exc.detail, dict) and isinstance(exc.detail.get("code"), str):
        return exc.detail["code"]
    if isinstance(exc.detail, str) and exc.detail in {
        "session_not_found",
        "history_expired",
        "permission_denied",
        "linked_session_fork_unsupported",
        "history_not_restorable",
    }:
        return exc.detail
    return "runtime_unavailable"


async def _is_macro_origin_session(store: Any, session_id: str) -> bool:
    get_db = getattr(store, "get_db", None)
    if callable(get_db):
        from tldw_Server_API.app.core.DB_Management.acp_linked_store import ACPLinkedStore

        db = get_db()
        return await asyncio.to_thread(ACPLinkedStore(db).has_macro_origin, session_id)
    getter = getattr(store, "get_session_metadata", None)
    if callable(getter):
        rec = await getter(session_id)
        return rec is not None and getattr(rec, "linked_run_id", None) is not None
    return False


def _ws_close_code_for_http_status(status_code: int) -> int:
    if status_code == status.HTTP_404_NOT_FOUND:
        return 4404
    if status_code == status.HTTP_403_FORBIDDEN:
        return 4403
    if status_code == status.HTTP_409_CONFLICT:
        return 4409
    if status_code == status.HTTP_429_TOO_MANY_REQUESTS:
        return 4429
    return 1011


async def _try_stop_expired_linked_session(store: Any, session_id: str) -> None:
    """Best-effort record stop intent and stop an active expired linked runtime without masking expiry."""
    from tldw_Server_API.app.services.acp_linked_session_service import _bounded_key

    getter = getattr(store, "get_session_metadata", None)
    rec = await getter(session_id) if callable(getter) else None
    if rec is None or getattr(rec, "linked_run_id", None) is None or getattr(rec, "status", None) != "active":
        return
    get_db = getattr(store, "get_db", None)
    if callable(get_db):
        from tldw_Server_API.app.core.DB_Management.acp_linked_store import ACPLinkedStore

        try:
            await asyncio.to_thread(ACPLinkedStore(get_db()).record_stop_intent, session_id, "history_expired")
        except Exception as exc:  # noqa: BLE001 - Preserve history_expired response if stop intent write fails.
            logger.debug("Expired linked session stop intent failed ({})", type(exc).__name__)
    linked_svc = get_acp_linked_session_service()
    linked_gen = getattr(rec, "linked_generation", None)
    if linked_svc is not None and type(linked_gen) is int and linked_gen >= 1:
        op_id = _bounded_key("stop", session_id, f"g{linked_gen}")
        try:
            await linked_svc.stop(None, session_id, linked_gen, op_id, "history_expired")
            return
        except Exception as exc:  # noqa: BLE001 - Preserve history_expired response if teardown needs recovery.
            logger.debug("Expired linked session stop failed ({})", type(exc).__name__)
            return
    stop_fn = getattr(store, "request_linked_session_stop", None)
    if callable(stop_fn):
        try:
            await stop_fn(session_id, reason="history_expired")
        except Exception as exc:  # noqa: BLE001 - Preserve history_expired response when handler is unwired.
            logger.debug("Expired linked session store stop failed ({})", type(exc).__name__)


async def _enforce_linked_content_access(
    user_id: int,
    session_id: str,
    *,
    store: Any,
    allow_metadata_on_expired: bool = False,
) -> bool:
    """Guard macro-linked content reads; return True only when expired metadata is permitted."""
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError

    if not await _is_macro_origin_session(store, session_id):
        return False
    linked_svc = get_acp_linked_session_service()
    try:
        if linked_svc is not None:
            await linked_svc.assert_linked_content_access(int(user_id), session_id)
        else:
            get_db = getattr(store, "get_db", None)
            if not callable(get_db):
                raise LinkedACPError("runtime_unavailable")
            from tldw_Server_API.app.core.DB_Management.acp_linked_store import ACPLinkedStore

            retention_seconds = _resolve_linked_retention_seconds(store)
            clock_fn = getattr(store, "_clock", None)
            now = clock_fn() if callable(clock_fn) else datetime.now(timezone.utc)
            await asyncio.to_thread(
                ACPLinkedStore(get_db()).read_authorized_history,
                int(user_id),
                session_id,
                now,
                retention_seconds,
            )
    except PermissionError:
        _raise_linked_http_error("permission_denied")
    except LinkedACPError as exc:
        if exc.code in {"session_not_found", "operation_not_found"}:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found") from None
        if exc.code == "history_expired":
            await _try_stop_expired_linked_session(store, session_id)
            if allow_metadata_on_expired:
                return True
            _raise_linked_http_error("history_expired")
        _raise_linked_http_error(exc.code)
    return False


async def _assert_generic_fork_supported(store: Any, session_id: str) -> None:
    """Deny generic ACP forks for macro-linked sessions even when linked service is unwired."""
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError

    linked_svc = get_acp_linked_session_service()
    try:
        if linked_svc is not None:
            await asyncio.to_thread(linked_svc.assert_generic_fork_supported, session_id)
        elif await _is_macro_origin_session(store, session_id):
            raise LinkedACPError("linked_session_fork_unsupported")
    except LinkedACPError as exc:
        _raise_linked_http_error(exc.code)


async def _build_initial_runtime_policy_snapshot(
    *,
    session_store: Any,
    session_record: Any,
    user_id: int,
    runtime_policy_service: ACPRuntimePolicyService,
) -> Any:
    """Build and persist the initial ACP runtime policy snapshot for a new session."""
    snapshot = await runtime_policy_service.build_snapshot(
        session_record=session_record,
        user_id=int(user_id),
    )
    return await runtime_policy_service.persist_snapshot(
        session_store=session_store,
        snapshot=snapshot,
    )


def _acp_env_int(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return int(default)
    try:
        return int(raw)
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        return int(default)


def _acp_control_rate_limit_per_minute() -> int:
    return _acp_env_int("ACP_CONTROL_RATE_LIMIT_PER_MINUTE", 240)


def _acp_reconciliation_max_entries() -> int:
    return max(1, _acp_env_int("ACP_RECONCILIATION_MAX_ENTRIES", 5000))


def _acp_enforce_control_rate_limit(*, user_id: int, action: str) -> None:
    limit = max(1, _acp_control_rate_limit_per_minute())
    key = f"acp:control:user:{int(user_id)}:{str(action).strip().lower() or 'unknown'}"
    allowed, retry_after = _ACP_CONTROL_RATE_LIMITER.allow(key, limit)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "code": "rate_limited",
                "message": "ACP control surface rate limit exceeded",
                "retry_after_seconds": retry_after,
                "action": action,
            },
        )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


_ACP_AUDIT_SENSITIVE_KEYS = {
    "api_key",
    "apikey",
    "args",
    "arguments",
    "authorization",
    "bearer",
    "command",
    "content",
    "cwd",
    "env",
    "environment",
    "mcp_servers",
    "message_content",
    "messages",
    "prompt",
    "token",
}
_ACP_AUDIT_SENSITIVE_MARKERS = (
    "api_key",
    "access_token",
    "authorization",
    "bearer ",
    "xoxb-",
    "sk-",
)


def _sanitize_audit_value(key: str, value: Any) -> Any:
    """Return a redacted audit-safe representation for one metadata value."""
    key_l = str(key).strip().lower()
    if key_l in _ACP_AUDIT_SENSITIVE_KEYS:
        return "[redacted]"
    if isinstance(value, dict):
        return {str(k): _sanitize_audit_value(str(k), v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_audit_value(key_l, item) for item in value]
    if isinstance(value, str):
        lowered = value.lower()
        if any(marker in lowered for marker in _ACP_AUDIT_SENSITIVE_MARKERS):
            return "[redacted]"
        if len(value) > 300:
            return f"{value[:300]}..."
    return value


def _sanitize_audit_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Return audit metadata with sensitive keys, payloads, and long strings removed."""
    return {
        str(key): _sanitize_audit_value(str(key), value)
        for key, value in dict(metadata or {}).items()
    }


def _acp_record_audit_event(
    *,
    action: str,
    user_id: int,
    session_id: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sanitized_metadata = _sanitize_audit_metadata(metadata)
    event = {
        "timestamp": _now_iso(),
        "action": str(action),
        "user_id": int(user_id),
        "session_id": str(session_id),
        "metadata": sanitized_metadata,
    }
    # Persist to SQLite audit DB (best-effort)
    try:
        from tldw_Server_API.app.core.DB_Management.ACP_Audit_DB import get_acp_audit_db
        audit_db = get_acp_audit_db()
        event = audit_db.record_event(
            action=action,
            user_id=user_id,
            session_id=session_id,
            metadata=sanitized_metadata,
        )
        # Flush when buffer reaches threshold to balance durability vs performance
        audit_db.flush_if_needed(threshold=10)
    except Exception:
        logger.warning("ACP audit persistence failed")
    # Memory and durable history must use the same timestamp for deduplication.
    with _ACP_AUDIT_LOCK:
        _ACP_AUDIT_EVENTS.append(event)
    logger.info(
        "ACP audit event action={} user_id={} session_id={}",
        event["action"],
        event["user_id"],
        event["session_id"],
    )
    return event


def _acp_list_audit_events(*, session_id: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    retention_days = 30
    now_seconds = time.time()
    try:
        from tldw_Server_API.app.core.DB_Management.ACP_Audit_DB import get_acp_audit_db

        audit_db = get_acp_audit_db()
        retention_days = max(0, int(getattr(audit_db, "_retention_days", retention_days)))
        audit_db.flush()
        events.extend(audit_db.query_events(session_id=session_id, limit=5000))
        events.extend(
            item for item in audit_db.get_hot_cache(session_id=session_id)
            if _acp_audit_event_within_retention(item, retention_days=retention_days, now=now_seconds)
        )
    except Exception:
        logger.warning("ACP audit DB read failed")
    with _ACP_AUDIT_LOCK:
        events.extend(
            dict(item)
            for item in _ACP_AUDIT_EVENTS
            if str(item.get("session_id")) == str(session_id)
            and _acp_audit_event_within_retention(item, retention_days=retention_days, now=now_seconds)
        )

    deduped: dict[tuple[str, str, str, int, str], dict[str, Any]] = {}
    for event in events:
        metadata = event.get("metadata")
        try:
            metadata_key = json.dumps(metadata or {}, sort_keys=True, default=str)
        except TypeError:
            metadata_key = str(metadata)
        key = (
            str(event.get("timestamp") or ""),
            str(event.get("action") or ""),
            str(event.get("session_id") or ""),
            int(event.get("user_id") or 0),
            metadata_key,
        )
        deduped[key] = dict(event)
    return sorted(deduped.values(), key=lambda item: str(item.get("timestamp") or ""))


def _acp_audit_event_timestamp_seconds(event: dict[str, Any]) -> float | None:
    """Best-effort conversion of an audit event timestamp to epoch seconds."""
    value = event.get("timestamp")
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def _acp_audit_event_within_retention(
    event: dict[str, Any],
    *,
    retention_days: int,
    now: float,
) -> bool:
    """Return true when an in-memory audit event is inside the retention window."""
    timestamp_seconds = _acp_audit_event_timestamp_seconds(event)
    if timestamp_seconds is None:
        return True
    cutoff = float(now) - (max(0, int(retention_days)) * 86400)
    return timestamp_seconds >= cutoff


def _is_agent_audit_scope(session_id: str) -> bool:
    """Return true when an audit id names an admin-managed agent resource."""
    return str(session_id).startswith("agent:")


def _acp_mark_reconciliation(
    *,
    session_id: str,
    status_value: str,
    reason_code: str,
    error: str | None = None,
) -> dict[str, Any]:
    key = str(session_id)
    payload = {
        "session_id": key,
        "status": str(status_value),
        "reason_code": str(reason_code),
        "error": str(error) if error else None,
        "updated_at": _now_iso(),
    }
    with _ACP_RECONCILIATION_LOCK:
        _ACP_RECONCILIATION.pop(key, None)
        _ACP_RECONCILIATION[key] = payload
        max_entries = _acp_reconciliation_max_entries()
        while len(_ACP_RECONCILIATION) > max_entries:
            _ACP_RECONCILIATION.popitem(last=False)
    return dict(payload)


def _acp_get_reconciliation(session_id: str) -> dict[str, Any]:
    with _ACP_RECONCILIATION_LOCK:
        existing = _ACP_RECONCILIATION.get(str(session_id))
        if existing:
            return dict(existing)
    return {
        "session_id": str(session_id),
        "status": "not_recorded",
        "reason_code": "not_recorded",
        "error": None,
        "updated_at": None,
    }


def _sanitize_diagnostic_message(message: Any) -> str:
    text = str(message or "").strip()
    if not text:
        return "No diagnostic message available"
    lowered = text.lower()
    redaction_markers = ("api_key", "access_token", "authorization", "bearer ", "xoxb-", "sk-")
    if any(marker in lowered for marker in redaction_markers):
        return "Diagnostic message redacted (sensitive content)"
    if len(text) > 300:
        return f"{text[:300]}..."
    return text


_ACP_REDACTED_VALUE = "[redacted]"
_ACP_REDACTION_SENSITIVE_KEYS = _ACP_AUDIT_SENSITIVE_KEYS | {
    "access_token",
    "api-token",
    "artifact_path",
    "auth",
    "content",
    "file_path",
    "openai_api_key",
    "password",
    "path",
    "payload",
    "raw_data",
    "raw_prompt",
    "raw_result",
    "refresh_token",
    "secret",
    "secrets",
    "text",
    "tool_arguments",
}
_ACP_REDACTION_MARKERS = _ACP_AUDIT_SENSITIVE_MARKERS + (
    "api-key",
    "password=",
    "secret=",
    "token=",
)


def _redact_acp_string(value: str) -> str:
    """Return a support-safe representation of one ACP string value."""
    text = str(value)
    lowered = text.lower()
    if any(marker in lowered for marker in _ACP_REDACTION_MARKERS):
        return _ACP_REDACTED_VALUE
    if (
        text.startswith("/")
        or text.startswith(".")
        or text.startswith("~")
        or text.startswith("\\\\")
        or "/" in text
        or ":\\" in text
        or ":/" in text
    ):
        return _ACP_REDACTED_VALUE
    if len(text) > 300:
        return f"{text[:300]}..."
    return text


def _redact_acp_value(value: Any, *, key: str = "") -> Any:
    """Recursively redact sensitive ACP payload data while preserving shape."""
    key_l = str(key).strip().lower()
    if key_l in _ACP_REDACTION_SENSITIVE_KEYS:
        return _ACP_REDACTED_VALUE
    if isinstance(value, dict):
        return {
            str(child_key): _redact_acp_value(child_value, key=str(child_key))
            for child_key, child_value in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact_acp_value(item, key=key_l) for item in value]
    if isinstance(value, str):
        return _redact_acp_string(value)
    return value


def _redact_acp_message(message: dict[str, Any]) -> dict[str, Any]:
    """Redact transcript-level prompt/result payloads for support-safe views."""
    redacted: dict[str, Any] = {
        "role": message.get("role"),
        "content": _ACP_REDACTED_VALUE if message.get("content") is not None else None,
        "timestamp": message.get("timestamp"),
    }
    for raw_key in ("raw_prompt", "raw_result", "raw_data"):
        if raw_key in message:
            redacted[raw_key] = _ACP_REDACTED_VALUE
    return redacted


def _redact_acp_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return redacted copies of ACP transcript messages."""
    return [
        _redact_acp_message(msg)
        for msg in messages
        if isinstance(msg, dict)
    ]


def _bounded_acp_context_label(
    value: Any,
    *,
    max_length: int = 120,
    redact_paths: bool = False,
) -> str | None:
    """Return a bounded non-secret label for workspace context metadata."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    lowered = text.lower()
    if any(marker in lowered for marker in _ACP_REDACTION_MARKERS):
        return _ACP_REDACTED_VALUE
    if redact_paths and (
        text.startswith("/")
        or text.startswith(".")
        or text.startswith("~")
        or text.startswith("\\\\")
        or "/" in text
        or ":\\" in text
        or ":/" in text
    ):
        return _ACP_REDACTED_VALUE
    if len(text) > max_length:
        return f"{text[:max_length]}..."
    return text


def _redact_acp_adapter_source(value: Any) -> str | None:
    """Return adapter source metadata with local filesystem paths redacted."""
    text = _bounded_acp_context_label(value)
    if text is None:
        return None
    lowered = text.lower()
    if (
        text.startswith(("/", ".", "~", "\\\\"))
        or ":\\" in text
        or (":/" in text and not lowered.startswith(("http://", "https://")))
    ):
        return _ACP_REDACTED_VALUE
    return text


def _bounded_acp_context_error(value: Any) -> str | None:
    """Return a redacted, bounded diagnostic error summary for context metadata."""
    if value is None:
        return None
    text = _redact_acp_string(str(value).strip())
    if not text:
        return None
    if len(text) > 300:
        return f"{text[:300]}..."
    return text


def _acp_mcp_server_names(mcp_servers: Any, *, limit: int = 20) -> list[str]:
    """Extract bounded MCP server names without exposing commands, args, env, or paths."""
    if not isinstance(mcp_servers, list):
        return []
    names: list[str] = []
    for server in mcp_servers:
        if len(names) >= limit:
            break
        raw_name: Any = None
        if isinstance(server, dict):
            raw_name = server.get("name") or server.get("id")
        else:
            raw_name = getattr(server, "name", None) or getattr(server, "id", None)
        name = _redact_acp_string(str(raw_name).strip()) if raw_name is not None else None
        if name:
            names.append(name)
    return names


def _build_acp_workspace_context(rec: Any) -> dict[str, Any] | None:
    """Build a bounded workspace/runtime context envelope for an ACP session."""
    mcp_servers = getattr(rec, "mcp_servers", None)
    mcp_server_count = len(mcp_servers) if isinstance(mcp_servers, list) else 0
    context: dict[str, Any] = {
        "workspace_id": _bounded_acp_context_label(
            getattr(rec, "workspace_id", None),
            redact_paths=True,
        ),
        "workspace_group_id": _bounded_acp_context_label(
            getattr(rec, "workspace_group_id", None),
            redact_paths=True,
        ),
        "scope_snapshot_id": _bounded_acp_context_label(
            getattr(rec, "scope_snapshot_id", None),
            redact_paths=True,
        ),
        "mcp_server_count": mcp_server_count,
        "mcp_server_names": _acp_mcp_server_names(mcp_servers),
        "sandbox_session_id": _bounded_acp_context_label(
            getattr(rec, "sandbox_session_id", None),
            redact_paths=True,
        ),
        "sandbox_run_id": _bounded_acp_context_label(
            getattr(rec, "sandbox_run_id", None),
            redact_paths=True,
        ),
        "policy_snapshot_version": _bounded_acp_context_label(
            getattr(rec, "policy_snapshot_version", None)
        ),
        "policy_snapshot_fingerprint": _bounded_acp_context_label(
            getattr(rec, "policy_snapshot_fingerprint", None)
        ),
        "policy_refresh_error": _bounded_acp_context_error(
            getattr(rec, "policy_refresh_error", None)
        ),
        "agent_type": _bounded_acp_context_label(getattr(rec, "agent_type", None)),
        "runtime_backend": None,
        "entrypoint_strategy": None,
        "adapter_source": None,
        "adapter_package": None,
        "adapter_version": None,
        "support_state": None,
        "verification_level": None,
    }

    try:
        from tldw_Server_API.app.core.Agent_Client_Protocol.agent_registry import get_agent_registry

        entry = get_agent_registry().get_entry(str(getattr(rec, "agent_type", "") or ""))
        if entry is not None:
            context.update(
                {
                    "runtime_backend": _bounded_acp_context_label(entry.runtime_backend),
                    "entrypoint_strategy": _bounded_acp_context_label(entry.entrypoint_strategy),
                    "adapter_source": _redact_acp_adapter_source(entry.adapter_source),
                    "adapter_package": _bounded_acp_context_label(entry.adapter_package),
                    "adapter_version": _bounded_acp_context_label(entry.adapter_version),
                    "support_state": _bounded_acp_context_label(entry.support_state),
                    "verification_level": _bounded_acp_context_label(entry.verification_level),
                }
            )
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(
            "Unable to enrich ACP workspace context from agent registry for session_id={} agent_type={}: {}",
            _bounded_acp_context_label(getattr(rec, "session_id", None), redact_paths=True),
            context["agent_type"],
            _bounded_acp_context_error(exc) or exc.__class__.__name__,
        )

    if (
        mcp_server_count > 0
        or context["mcp_server_names"]
        or any(value for key, value in context.items() if key not in {"mcp_server_count", "mcp_server_names"})
    ):
        return context
    return None


def _normalize_reason_code(raw_reason: Any, raw_message: Any) -> str:
    candidate = str(raw_reason or "").strip().lower()
    if candidate in _ACP_DIAGNOSTIC_REASON_MAP:
        return _ACP_DIAGNOSTIC_REASON_MAP[candidate]
    message_text = str(raw_message or "").strip().lower()
    for marker, normalized in _ACP_DIAGNOSTIC_REASON_MAP.items():
        if marker in message_text:
            return normalized
    return "failed_runtime"


def _extract_session_diagnostics(session_id: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    diagnostics: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, dict):
            continue
        raw_reason = content.get("reason_code") or content.get("error_type") or content.get("status")
        raw_message = content.get("error") or content.get("message") or content.get("detail")
        diagnostic_uri = (
            content.get("diagnostic_uri")
            or content.get("diagnostic_url")
            or content.get("artifact_url")
            or content.get("artifact_uri")
        )
        if raw_reason is None and raw_message is None and diagnostic_uri is None:
            continue
        diagnostics.append(
            {
                "session_id": str(session_id),
                "index": idx,
                "timestamp": msg.get("timestamp"),
                "role": msg.get("role"),
                "reason_code": _normalize_reason_code(raw_reason, raw_message),
                "message": _sanitize_diagnostic_message(raw_message),
                "diagnostic_uri": str(diagnostic_uri) if diagnostic_uri else None,
            }
        )
    return diagnostics


def _acp_ws_limit(env_key: str, default: int) -> int:
    try:
        return int(os.getenv(env_key, str(default)))
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        return int(default)


def _acp_quota_inc(bucket: dict[str, int], key: str | None) -> None:
    if key is None:
        return
    bucket[key] = int(bucket.get(key, 0)) + 1


def _acp_quota_dec(bucket: dict[str, int], key: str | None) -> None:
    if key is None:
        return
    current = int(bucket.get(key, 0))
    if current <= 1:
        bucket.pop(key, None)
    else:
        bucket[key] = current - 1


def _acp_ws_try_acquire_quota(
    *,
    user_id: int,
    session_id: str,
    persona_id: str | None,
) -> tuple[dict[str, str | None] | None, str | None]:
    global _ACP_WS_ACTIVE_TOTAL
    total_limit = _acp_ws_limit("ACP_WS_MAX_CONNECTIONS_TOTAL", 1024)
    per_user_limit = _acp_ws_limit("ACP_WS_MAX_CONNECTIONS_PER_USER", 64)
    per_persona_limit = _acp_ws_limit("ACP_WS_MAX_CONNECTIONS_PER_PERSONA", 32)
    per_session_limit = _acp_ws_limit("ACP_WS_MAX_CONNECTIONS_PER_SESSION", 16)

    user_key = str(user_id)
    session_key = str(session_id).strip() if session_id else None
    persona_key = str(persona_id).strip() if persona_id else None

    with _ACP_WS_QUOTA_LOCK:
        if total_limit > 0 and total_limit <= _ACP_WS_ACTIVE_TOTAL:
            return None, "total_connections_quota_exceeded"
        if per_user_limit > 0 and int(_ACP_WS_ACTIVE_BY_USER.get(user_key, 0)) >= per_user_limit:
            return None, "user_connections_quota_exceeded"
        if persona_key and per_persona_limit > 0 and int(_ACP_WS_ACTIVE_BY_PERSONA.get(persona_key, 0)) >= per_persona_limit:
            return None, "persona_connections_quota_exceeded"
        if session_key and per_session_limit > 0 and int(_ACP_WS_ACTIVE_BY_SESSION.get(session_key, 0)) >= per_session_limit:
            return None, "session_connections_quota_exceeded"

        _ACP_WS_ACTIVE_TOTAL += 1
        _acp_quota_inc(_ACP_WS_ACTIVE_BY_USER, user_key)
        _acp_quota_inc(_ACP_WS_ACTIVE_BY_PERSONA, persona_key)
        _acp_quota_inc(_ACP_WS_ACTIVE_BY_SESSION, session_key)
        return {
            "user_key": user_key,
            "persona_key": persona_key,
            "session_key": session_key,
        }, None


def _acp_ws_release_quota(token: dict[str, str | None] | None) -> None:
    global _ACP_WS_ACTIVE_TOTAL
    if not token:
        return
    with _ACP_WS_QUOTA_LOCK:
        if _ACP_WS_ACTIVE_TOTAL > 0:
            _ACP_WS_ACTIVE_TOTAL -= 1
        _acp_quota_dec(_ACP_WS_ACTIVE_BY_USER, token.get("user_key"))
        _acp_quota_dec(_ACP_WS_ACTIVE_BY_PERSONA, token.get("persona_key"))
        _acp_quota_dec(_ACP_WS_ACTIVE_BY_SESSION, token.get("session_key"))


async def _resolve_acp_session_persona_id(client: Any, session_id: str, user_id: int) -> str | None:
    getter = getattr(client, "get_session_metadata", None)
    if not callable(getter):
        return None
    try:
        metadata = await getter(session_id, user_id=user_id)
    except TypeError:
        metadata = await getter(session_id)
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        return None
    if not isinstance(metadata, dict):
        return None
    persona_id = metadata.get("persona_id")
    if persona_id is None:
        return None
    return str(persona_id)


def _governance_action(decision: dict[str, Any] | None) -> str:
    if not isinstance(decision, dict):
        return ""
    return str(decision.get("action") or decision.get("status") or "").strip().lower()


def _governance_blocked_detail(
    decision: dict[str, Any] | None,
    *,
    message: str = "Prompt blocked by governance policy",
) -> dict[str, Any]:
    payload = dict(decision or {}) if isinstance(decision, dict) else {}
    return {
        "code": "governance_blocked",
        "message": message,
        "governance": payload,
    }


async def _check_prompt_governance(
    client: Any,
    *,
    session_id: str,
    prompt: list[dict[str, Any]],
    user_id: int,
) -> dict[str, Any] | None:
    checker = getattr(client, "check_prompt_governance", None)
    if not callable(checker):
        return None

    decision: Any | None = None
    try:
        decision = checker(
            session_id,
            prompt,
            user_id=int(user_id),
            metadata={"session_id": session_id, "user_id": int(user_id)},
        )
        if inspect.isawaitable(decision):
            decision = await decision
    except TypeError:
        try:
            decision = checker(
                session_id,
                prompt,
                user_id=int(user_id),
            )
            if inspect.isawaitable(decision):
                decision = await decision
        except TypeError:
            try:
                decision = checker(session_id, prompt)
                if inspect.isawaitable(decision):
                    decision = await decision
            except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
                return None
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        return None

    if isinstance(decision, dict):
        return decision
    return None


# -----------------------------------------------------------------------------
# WebSocket Authentication Helper
# -----------------------------------------------------------------------------

# DEPRECATED channels that shipped clients still send (TASK-13950.7): useACPSession,
# ACPWebSocketClient and prompt-studio-stream put the credential in ?token= / ?api_key= (read by
# the shared resolve_ws_principal_or_deprecated_query), and the ACP SSH panel offers
# "x-api-key, <key>". Remove them once those clients send the bearer subprotocol. Nothing here
# parses or verifies a credential: it is handed to verify_ws_credential, the verification
# resolve_ws_principal uses.
_DEPRECATED_KEY_SUBPROTOCOL = "x-api-key"


def _deprecated_subprotocol_key(websocket: WebSocket) -> str | None:
    """Return ``<key>`` from ``Sec-WebSocket-Protocol: x-api-key, <key>``."""
    parts = [part.strip() for part in (websocket.headers.get("sec-websocket-protocol") or "").split(",")]
    if len(parts) >= 2 and parts[0].lower() == _DEPRECATED_KEY_SUBPROTOCOL and parts[1]:
        return parts[1]
    return None


def _acp_ws_subprotocol(websocket: WebSocket) -> str | None:
    """The subprotocol to accept with: the offered marker, never the credential after it.

    Browsers fail a handshake whose offered subprotocol is not echoed.
    """
    deprecated = _DEPRECATED_KEY_SUBPROTOCOL if _deprecated_subprotocol_key(websocket) else None
    return auth_subprotocol(websocket) or deprecated


async def _authenticate_ws(websocket: WebSocket, *, required_scope: str) -> int:
    """Return the user id of an ACP or prompt-studio WebSocket caller; call it before accept.

    ``resolve_ws_principal`` reads the bearer header, the bearer subprotocol, ``X-API-KEY``
    and the single-user cookie. Only when none of the first three is present are the
    deprecated channels read, one warning per connection naming the channel, never the
    credential.

    Raises:
        WebSocketException: as ``resolve_ws_principal``, and 4401 for a principal that is
            not a user (a service token), which owns no ACP session or project.
    """
    api_key = None if has_ws_credential(websocket) else _deprecated_subprotocol_key(websocket)
    if api_key:
        logger.warning(DEPRECATED_WS_CHANNEL, "x-api-key subprotocol", websocket.url.path)
        principal = await verify_ws_credential(websocket, api_key=api_key, required_scope=required_scope)
    else:
        principal = await resolve_ws_principal_or_deprecated_query(websocket, required_scope=required_scope)
    if principal.user_id is None:
        raise WebSocketException(code=WS_UNAUTHENTICATED, reason="user_principal_required")
    return int(principal.user_id)


async def _record_acp_prompt(
    *,
    session_id: str,
    prompt: list[dict[str, Any]],
    result: dict[str, Any],
    assistant_text: str | None = None,
) -> ACPTokenUsage | None:
    try:
        store = await get_acp_session_store()
        turn_usage_data = await store.record_prompt(session_id, prompt, result, assistant_text=assistant_text)
        if turn_usage_data:
            return ACPTokenUsage(
                prompt_tokens=turn_usage_data.prompt_tokens,
                completion_tokens=turn_usage_data.completion_tokens,
                total_tokens=turn_usage_data.total_tokens,
            )
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        logger.warning("Failed to record prompt for session {}", session_id)
    return None


async def _prepare_acp_runtime_prompt(
    *,
    session_id: str,
    prompt: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    used_bootstrap = False
    try:
        store = await get_acp_session_store()
        builder = getattr(store, "build_bootstrap_prompt", None)
        if callable(builder):
            prompt, used_bootstrap = await builder(session_id, prompt)
    except ValueError as exc:
        raise ACPResponseError(str(exc)) from exc
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        logger.warning("Failed to prepare ACP bootstrap prompt for session {}", session_id)

    # Preprocess @tool_name mentions and attach hints to message metadata.
    try:
        from tldw_Server_API.app.core.Agent_Client_Protocol.prompt_utils import preprocess_mentions

        prompt, tool_hints = await preprocess_mentions(prompt)
        if tool_hints and prompt:
            last_msg = prompt[-1]
            meta = last_msg.setdefault("metadata", {})
            meta["tool_hints"] = tool_hints
    except Exception:
        logger.debug("@mention preprocessing failed for session {}", session_id)

    return prompt, used_bootstrap


async def _clear_acp_bootstrap_state(session_id: str) -> None:
    try:
        store = await get_acp_session_store()
        clearer = getattr(store, "clear_bootstrap", None)
        if callable(clearer):
            await clearer(session_id)
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        logger.warning("Failed to clear ACP bootstrap state for session {}", session_id)


async def _execute_acp_prompt(
    *,
    client: Any,
    session_id: str,
    prompt: list[dict[str, Any]],
    user_id: int,
    require_access_check: bool = True,
    attempt_id: str | None = None,
    command_id: str | None = None,
) -> tuple[dict[str, Any], ACPTokenUsage | None]:
    if require_access_check:
        await _require_session_access(client, session_id=session_id, user_id=int(user_id))

    from tldw_Server_API.app.core.Agent_Client_Protocol.prompt_utils import normalize_prompt_content

    normalize_prompt_content(prompt)
    runtime_prompt, used_bootstrap = await _prepare_acp_runtime_prompt(
        session_id=session_id,
        prompt=prompt,
    )
    # Drain any queued safe-boundary steering directives that were not live-forwarded (A09).
    from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import (
        get_acp_interactive_control_hub,
    )

    queued_steers = get_acp_interactive_control_hub().pop_pending_steers(session_id)
    if queued_steers:
        steer_lines = "\n".join(f"- {item.get('content', '')}" for item in queued_steers if item.get("content"))
        if steer_lines:
            runtime_prompt = [
                {"type": "text", "text": f"[User Steering Directives]\n{steer_lines}\n"},
                *runtime_prompt,
            ]

    resolved_attempt_id = attempt_id or f"att_{uuid.uuid4().hex[:16]}"
    attempt_db: Any | None = None
    attempt_inserted = False
    allocated_generation: int | None = None
    try:
        store = await get_acp_session_store()
        db = getattr(store, "_db", None)
        if db is not None and hasattr(db, "record_session_attempt"):
            attempt_db = db
            # Check command_id idempotency BEFORE checking busy state or inserting rows.
            if command_id and hasattr(db, "get_attempt_by_command_id"):
                existing_cmd = db.get_attempt_by_command_id(session_id, command_id)
                if isinstance(existing_cmd, dict):
                    existing_id = str(existing_cmd.get("attempt_id") or "")
                    existing_status = str(existing_cmd.get("status") or "running")
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail={
                            "code": "duplicate_command_id",
                            "attempt_id": existing_id,
                            "status": existing_status,
                            "detail": f"Command '{command_id}' was already accepted as attempt '{existing_id}' ({existing_status}).",
                        },
                    )
            # Check active prompt admission BEFORE persisting a new session_attempts row.
            active_snap = (
                client.get_active_attempt_snapshot(session_id)
                if callable(getattr(client, "get_active_attempt_snapshot", None))
                else None
            )
            if active_snap is not None:
                raise ACPResponseError("A prompt is already active for this session")

            existing_latest = db.get_latest_attempt(session_id) if hasattr(db, "get_latest_attempt") else None
            next_gen = int((existing_latest or {}).get("generation", 0)) + 1
            recorded = db.record_session_attempt(
                attempt_id=resolved_attempt_id,
                session_id=session_id,
                generation=next_gen,
                command_id=command_id,
                status="running",
            )
            if isinstance(recorded, dict) and recorded.get("attempt_id") != resolved_attempt_id:
                existing_id = str(recorded.get("attempt_id") or "")
                existing_status = str(recorded.get("status") or "running")
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail={
                        "code": "duplicate_command_id",
                        "attempt_id": existing_id,
                        "status": existing_status,
                        "detail": f"Command '{command_id}' was already accepted as attempt '{existing_id}' ({existing_status}).",
                    },
                )
            allocated_generation = int((recorded or {}).get("generation") or next_gen)
            attempt_inserted = True
    except (HTTPException, ACPResponseError):
        raise
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        attempt_db = None

    attempt_terminal_status = "failed"
    attempt_stop_reason: str | None = None
    try:
        await _check_prompt_governance(
            client,
            session_id=session_id,
            prompt=prompt,
            user_id=int(user_id),
        )
        native_text: list[str] = []
        prompt_sig = inspect.signature(client.prompt)
        prompt_kwargs: dict[str, Any] = {}
        if "on_native_text" in prompt_sig.parameters:
            prompt_kwargs["on_native_text"] = native_text.append
        if "attempt_id" in prompt_sig.parameters:
            prompt_kwargs["attempt_id"] = resolved_attempt_id
        if "command_id" in prompt_sig.parameters:
            prompt_kwargs["command_id"] = command_id
        if "generation" in prompt_sig.parameters and allocated_generation is not None:
            prompt_kwargs["generation"] = allocated_generation
        result = await client.prompt(session_id, runtime_prompt, **prompt_kwargs)
        attempt_stop_reason = result.get("stopReason") if isinstance(result, dict) else None
        attempt_terminal_status = "cancelled" if attempt_stop_reason == "cancelled" else "completed"
    except ACPGovernanceDeniedError:
        attempt_terminal_status = "blocked"
        _acp_record_audit_event(
            action="prompt_blocked",
            user_id=int(user_id),
            session_id=session_id,
            metadata={"reason_code": "governance_blocked"},
        )
        raise
    except ACPResponseError as exc:
        attempt_terminal_status = "cancelled" if "cancelled" in str(exc).lower() else "failed"
        _acp_record_audit_event(
            action="prompt_failed",
            user_id=int(user_id),
            session_id=session_id,
            metadata={"reason_code": "failed_runtime"},
        )
        raise
    finally:
        if attempt_inserted and attempt_db is not None and hasattr(attempt_db, "settle_session_attempt"):
            with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
                attempt_db.settle_session_attempt(
                    resolved_attempt_id,
                    status=attempt_terminal_status,
                    stop_reason=attempt_stop_reason,
                )

    turn_usage = await _record_acp_prompt(
        session_id=session_id,
        prompt=prompt,
        result=result,
        assistant_text="".join(native_text) if native_text else None,
    )
    if used_bootstrap:
        await _clear_acp_bootstrap_state(session_id)

    # Check token budget after recording usage — auto-terminate DB AND live runner if exceeded
    budget_terminated = False
    try:
        store = await get_acp_session_store()
        budget_terminated = await store.check_and_enforce_budget(session_id)
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        logger.warning("Budget enforcement check failed for session {}", session_id)
    if budget_terminated:
        result["budget_exhausted"] = True
        from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError

        try:
            linked_ctx = await _get_linked_session_context(session_id)
        except LinkedACPError:
            linked_ctx = (None, None)
        if linked_ctx is not None:
            linked_store, _ = linked_ctx
            stopped = False
            stopper = getattr(linked_store, "request_linked_session_stop", None) if linked_store is not None else None
            if callable(stopper):
                with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
                    stopped = bool(await stopper(session_id, reason="budget_exhausted"))
            result["cleanup_pending"] = not stopped
            result["budget_termination_notice"] = (
                "Session stopped: token budget exhausted"
                if stopped
                else "Token budget exhausted; linked session cleanup pending"
            )
        else:
            result["budget_termination_notice"] = (
                "Session auto-terminated: token budget exhausted"
            )
            if hasattr(client, "close_session"):
                with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
                    await client.close_session(session_id)
        _acp_record_audit_event(
            action="budget_terminated",
            user_id=int(user_id),
            session_id=session_id,
            metadata={"reason": "token_budget_exhausted"},
        )

    _acp_record_audit_event(
        action="prompt",
        user_id=int(user_id),
        session_id=session_id,
        metadata={"prompt_items": len(prompt)},
    )
    return result, turn_usage


async def _require_session_access(
    client: Any,
    *,
    session_id: str,
    user_id: int,
) -> None:
    """Require that the authenticated user owns the requested ACP session."""
    verifier = getattr(client, "verify_session_access", None)
    if not callable(verifier):
        logger.warning(
            "ACP session access denied: client {} does not expose verify_session_access()",
            type(client).__name__,
        )
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")

    allowed = await verifier(session_id, user_id)
    if not allowed:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")


async def _authorized_runner(
    runner: Callable[[], Awaitable[ACPRunnerClient]], *, session_id: str, user_id: int
) -> ACPRunnerClient:
    """Resolve the runner and verify session ownership before returning it."""
    client = await runner()
    await _require_session_access(client, session_id=session_id, user_id=user_id)
    return client


async def _authorized_controls(
    runner: Callable[[], Awaitable[ACPRunnerClient]], *, session_id: str, user_id: int
) -> tuple[ACPRunnerClient, ACPInteractiveControlHub]:
    """Only expose interactive controls after verifying the active runner session."""
    client = await _authorized_runner(runner, session_id=session_id, user_id=user_id)
    from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import get_acp_interactive_control_hub

    return client, get_acp_interactive_control_hub()


async def _require_persisted_session_access(
    *, session_id: str, user_id: int, include_messages: bool = False,
) -> tuple[ACPSessionStore, SessionRecord]:
    """Authorize stored reads from the durable owner, without restoring execution."""
    store = await get_acp_session_store()
    read = store.get_session if include_messages else store.get_session_metadata
    record = await read(session_id)
    if record is None or record.user_id != int(user_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")
    return store, record


async def _session_runtime_presence(*, session_id: str, user_id: int) -> tuple[bool, bool]:
    """Project current runtime ownership independently of persisted session status."""
    try:
        client = _runner_client.get_existing_runner_client()
        if client is None or not await client.verify_session_access(session_id, user_id):
            return False, False
        return True, client.has_websocket_connections(session_id)
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        return False, False


# -----------------------------------------------------------------------------
# WebSocket Endpoint
# -----------------------------------------------------------------------------


@router.websocket("/sessions/{session_id}/stream")
async def acp_session_stream(
    websocket: WebSocket,
    session_id: str,
    last_sequence: int = Query(0),
) -> None:
    """
    WebSocket endpoint for real-time ACP session updates.

    Query Parameters:
    - last_sequence: If > 0, replay buffered events from this sequence on
      reconnect before switching to live delivery.

    Message types (Server → Client):
    - connected: Connection established
    - update: Session update from agent
    - permission_request: Permission required for tool execution
    - error: Error occurred
    - prompt_complete: Prompt execution completed
    - update.prompt_active: Server-computed RPC activity; metadata alone does not establish active work
    - prompt_settled: No active prompt remains, including pre-dispatch failure; not a task success signal

    Message types (Client → Server):
    - permission_response: Approve/deny permission request
    - cancel: Cancel current operation
    - prompt: Send a new prompt (alternative to REST endpoint)

    Authentication (write scope for API keys):
    - Authorization: Bearer <token>, X-API-KEY: <key>, or for browsers
      Sec-WebSocket-Protocol: bearer, <token or key>; or the single-user cookie.
    - Deprecated: ?token=<jwt>, ?api_key=<key>, Sec-WebSocket-Protocol: x-api-key, <key>.
    """
    try:
        user_id = await _authenticate_ws(websocket, required_scope="write")
    except WebSocketException as exc:
        with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
            await websocket.close(code=exc.code)
        return

    try:
        client = await _authorized_runner(get_runner_client, session_id=session_id, user_id=user_id)
    except HTTPException:
        with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
            await websocket.close(code=4404)
        return
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
            await websocket.close(code=4404)
        return

    # Set up WebSocket stream wrapper for metrics
    store = await get_acp_session_store()
    is_macro_linked = await _is_macro_origin_session(store, session_id)
    if is_macro_linked:
        try:
            await _enforce_linked_content_access(
                int(user_id),
                session_id,
                store=store,
                allow_metadata_on_expired=False,
            )
        except HTTPException as exc:
            if exc.status_code == status.HTTP_404_NOT_FOUND:
                with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
                    await websocket.close(code=4404)
                return
            deny_code = _extract_linked_http_error_code(exc)
            close_code = _ws_close_code_for_http_status(exc.status_code)
            with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
                await websocket.accept(subprotocol=_acp_ws_subprotocol(websocket))
                await websocket.send_json({
                    "type": "error",
                    "code": deny_code,
                    "message": deny_code,
                    "session_id": session_id,
                })
                await websocket.close(code=close_code)
            return

    persona_id = await _resolve_acp_session_persona_id(client, session_id=session_id, user_id=int(user_id))
    ws_quota_token, _ws_quota_reason = _acp_ws_try_acquire_quota(
        user_id=int(user_id),
        session_id=session_id,
        persona_id=persona_id,
    )
    if ws_quota_token is None:
        with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
            await websocket.close(code=4429)
        return

    stream = _streams.WebSocketStream(
        websocket,
        heartbeat_interval_s=30.0,
        idle_timeout_s=None,  # No idle timeout for ACP sessions
        close_on_done=False,
        labels={"component": "acp", "endpoint": "acp_session_stream"},
    )
    send_callback: Any | None = None
    reconnect_broadcaster: Any | None = None
    reconnect_conn_id: str | None = None
    prompt_task: asyncio.Task | None = None
    delivery_watch: asyncio.Task | None = None

    try:
        await websocket.accept(subprotocol=_acp_ws_subprotocol(websocket))
        await stream.start()

        ws_terminated = False
        ws_guard_lock = asyncio.Lock()

        async def _linked_ws_guard_ok() -> bool:
            nonlocal ws_terminated
            if not is_macro_linked:
                return True
            async with ws_guard_lock:
                if ws_terminated:
                    return False
                try:
                    await _enforce_linked_content_access(
                        int(user_id),
                        session_id,
                        store=store,
                        allow_metadata_on_expired=False,
                    )
                    return True
                except HTTPException as exc:
                    ws_terminated = True
                    deny_code = _extract_linked_http_error_code(exc)
                    close_code = _ws_close_code_for_http_status(exc.status_code)
                    await _send_ws_linked_error(stream, session_id, deny_code)
                    with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
                        await websocket.close(code=close_code)
                    return False
                except Exception:  # noqa: BLE001 - Fail closed without emitting linked content.
                    ws_terminated = True
                    await _send_ws_linked_error(stream, session_id, "runtime_unavailable")
                    with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
                        await websocket.close(code=1011)
                    return False

        # Define send callback for broadcasting
        async def _send_callback(message: dict[str, Any]) -> None:
            if not await _linked_ws_guard_ok():
                return
            await stream.send_json(message)
        send_callback = _send_callback

        outgoing: WebSocketStream | SessionWebSocketSender = stream

        # Register this WebSocket with the session.
        # NOTE: client.register_websocket uses the runner's internal
        # broadcast mechanism which does not currently expose a
        # from_sequence parameter.  Replay of missed events on
        # reconnect requires wiring a WSBroadcaster with the
        # session's shared event bus.  For now we pass
        # last_sequence through when a bus-backed broadcaster is
        # available; otherwise fall back to the existing path.
        bus = get_session_event_bus(session_id)
        if bus is not None and last_sequence > 0:
            from tldw_Server_API.app.core.Agent_Client_Protocol.consumers.ws_broadcaster import (
                start_reconnect_replay,
            )

            async def _ws_send_str(msg: str) -> None:
                if not await _linked_ws_guard_ok():
                    return
                await outgoing.send_json(json.loads(msg))

            reconnect_conn_id = f"ws-{session_id}-{id(stream)}"
            reconnect_broadcaster = await start_reconnect_replay(
                bus,
                conn_id=reconnect_conn_id,
                send_callback=_ws_send_str,
                from_sequence=last_sequence,
            )
        sender = await client.register_websocket(session_id, send_callback)
        outgoing = sender or stream
        if isinstance(sender, SessionWebSocketSender):
            async def close_failed_delivery() -> None:
                await sender.failed.wait()
                with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
                    await websocket.close(code=1013)

            delivery_watch = asyncio.create_task(close_failed_delivery())

        if not await _linked_ws_guard_ok():
            return

        # Send connected message with active attempt & parked pending permissions replay (D5)
        active_attempt = (
            client.get_active_attempt_snapshot(session_id)
            if callable(getattr(client, "get_active_attempt_snapshot", None))
            else None
        )
        pending_permissions = (
            client.list_pending_permissions_snapshot(session_id)
            if callable(getattr(client, "list_pending_permissions_snapshot", None))
            else []
        )
        from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import (
            get_acp_interactive_control_hub,
        )

        control_hub = get_acp_interactive_control_hub()
        pending_ask_user = control_hub.list_pending_ask_user(session_id)
        current_plan = control_hub.get_plan(session_id)
        dispatch_hold = control_hub.is_dispatch_held(session_id)
        connected_payload: dict[str, Any] = {
            "type": "connected",
            "session_id": session_id,
            "last_sequence": bus.current_sequence if bus is not None else last_sequence,
            "agent_capabilities": client.agent_capabilities,
        }
        if active_attempt is not None:
            connected_payload["active_attempt"] = active_attempt
        if pending_permissions:
            connected_payload["pending_permissions"] = pending_permissions
        if pending_ask_user:
            connected_payload["pending_ask_user"] = pending_ask_user
        if current_plan is not None:
            connected_payload["plan"] = current_plan
        if dispatch_hold is not None:
            connected_payload["dispatch_hold"] = dispatch_hold
        await outgoing.send_json(connected_payload)
        for pending_card in pending_permissions:
            await outgoing.send_json(pending_card)
        for ask_card in pending_ask_user:
            await outgoing.send_json(ask_card)

        logger.info("WebSocket connected for ACP session {} (user={})", session_id, user_id)

        async def _run_socket_prompt(data: dict[str, Any]) -> None:
            try:
                await _handle_client_message(client, session_id, data, outgoing, user_id=int(user_id))
            except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
                logger.exception("Error handling WebSocket prompt for session {}", session_id)
                await _safe_ws_send_json(outgoing, {
                    "type": "error", "code": "internal_error", "message": str(exc),
                    "session_id": session_id,
                })

        def _observe_socket_prompt(task: asyncio.Task) -> None:
            _DETACHED_PROMPT_TASKS.discard(task)
            if not task.cancelled() and task.exception() is not None:
                logger.warning("ACP WebSocket prompt response task failed")

        # Main message loop
        while not ws_terminated:
            try:
                data = await stream.receive_json()
                if ws_terminated:
                    break
                if data.get("type") == "prompt":
                    if prompt_task is not None and not prompt_task.done():
                        await outgoing.send_json({
                            "type": "error", "code": "prompt_busy",
                            "message": "A prompt is already active for this session",
                            "session_id": session_id,
                        })
                    else:
                        prompt_task = asyncio.create_task(_run_socket_prompt(data))
                        _DETACHED_PROMPT_TASKS.add(prompt_task)
                        prompt_task.add_done_callback(_observe_socket_prompt)
                else:
                    await _handle_client_message(
                        client,
                        session_id,
                        data,
                        outgoing,
                        user_id=int(user_id),
                    )
            except WebSocketDisconnect:
                logger.info("WebSocket disconnected for ACP session {} (observer detached)", session_id)
                break
            except json.JSONDecodeError as e:
                await outgoing.send_json({
                    "type": "error",
                    "code": "invalid_json",
                    "message": f"Invalid JSON: {e}",
                    "session_id": session_id,
                })
            except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS as e:
                logger.exception("Error handling WebSocket message for session {}", session_id)
                await outgoing.send_json({
                    "type": "error",
                    "code": "internal_error",
                    "message": str(e),
                    "session_id": session_id,
                })

    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        logger.exception("WebSocket error for ACP session {}", session_id)
    finally:
        if delivery_watch is not None:
            delivery_watch.cancel()
            await asyncio.gather(delivery_watch, return_exceptions=True)
        if send_callback is not None:
            with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
                await client.unregister_websocket(session_id, send_callback)
        # D5: Closing a browser socket detaches an observer only. Never cancel an
        # accepted server-owned prompt on disconnect; it settles in _DETACHED_PROMPT_TASKS.
        if reconnect_broadcaster is not None:
            from tldw_Server_API.app.core.Agent_Client_Protocol.consumers.ws_broadcaster import (
                stop_reconnect_replay,
            )

            # logs (never silently suppresses) cleanup failures
            await stop_reconnect_replay(reconnect_broadcaster, reconnect_conn_id)
        await stream.stop()
        _acp_ws_release_quota(ws_quota_token)


@router.websocket("/sessions/{session_id}/ssh")
async def acp_session_ssh(
    websocket: WebSocket,
    session_id: str,
) -> None:
    """WebSocket SSH proxy for an ACP sandbox session; authenticates like the stream route."""
    try:
        user_id = await _authenticate_ws(websocket, required_scope="write")
    except WebSocketException as exc:
        with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
            await websocket.close(code=exc.code)
        return

    try:
        client = await _authorized_runner(get_runner_client, session_id=session_id, user_id=int(user_id))
        if not hasattr(client, "get_ssh_info"):
            await websocket.close(code=4404)
            return
        try:
            ssh_info = await client.get_ssh_info(session_id, user_id=user_id)
        except TypeError:
            ssh_info = await client.get_ssh_info(session_id)
        if not ssh_info:
            await websocket.close(code=4404)
            return
        ssh_host, ssh_port, ssh_user, ssh_key = ssh_info
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
            await websocket.close(code=4404)
        return

    persona_id = await _resolve_acp_session_persona_id(client, session_id=session_id, user_id=int(user_id))
    ws_quota_token, _ws_quota_reason = _acp_ws_try_acquire_quota(
        user_id=int(user_id),
        session_id=session_id,
        persona_id=persona_id,
    )
    if ws_quota_token is None:
        with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
            await websocket.close(code=4429)
        return

    await websocket.accept(subprotocol=_acp_ws_subprotocol(websocket))
    ssh_proc: asyncio.subprocess.Process | None = None
    temp_key_path: str | None = None
    try:
        try:
            import asyncssh  # type: ignore
        except ImportError:
            asyncssh = None  # type: ignore[assignment]

        if asyncssh is not None:
            key = asyncssh.import_private_key(ssh_key)
            async with asyncssh.connect(
                ssh_host,
                port=int(ssh_port),
                username=ssh_user,
                client_keys=[key],
                known_hosts=None,
            ) as conn:
                process = await conn.create_process(term_type="xterm", term_size=(80, 24))

                async def _read_output(reader: Any) -> None:
                    while True:
                        data = await reader.read(4096)
                        if not data:
                            return
                        await websocket.send_bytes(data.encode() if isinstance(data, str) else data)

                async def _write_input() -> None:
                    while True:
                        try:
                            msg = await websocket.receive()
                        except WebSocketDisconnect:
                            return
                        if msg.get("type") == "websocket.disconnect":
                            return
                        if msg.get("text"):
                            text = msg["text"]
                            try:
                                payload = json.loads(text)
                            except json.JSONDecodeError:
                                payload = None
                            if isinstance(payload, dict) and payload.get("type") == "resize":
                                cols = int(payload.get("cols") or 0)
                                rows = int(payload.get("rows") or 0)
                                if cols > 0 and rows > 0:
                                    with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
                                        process.set_term_size(cols, rows)
                                continue
                            process.stdin.write(text)
                            await process.stdin.drain()
                        elif msg.get("bytes"):
                            process.stdin.write(msg["bytes"])
                            await process.stdin.drain()

                await asyncio.gather(
                    _read_output(process.stdout),
                    _read_output(process.stderr),
                    _write_input(),
                )
        else:
            with tempfile.NamedTemporaryFile("w", delete=False, prefix="acp_ssh_", suffix="_key") as tmp_key:
                tmp_key.write(ssh_key)
                temp_key_path = tmp_key.name
            os.chmod(temp_key_path, 0o600)

            ssh_proc = await asyncio.create_subprocess_exec(
                "ssh",
                "-i",
                temp_key_path,
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "UserKnownHostsFile=/dev/null",
                "-o",
                "IdentitiesOnly=yes",
                "-p",
                str(ssh_port),
                f"{ssh_user}@{ssh_host}",
                "-tt",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            async def _read_output(reader: asyncio.StreamReader | None) -> None:
                if reader is None:
                    return
                while True:
                    data = await reader.read(4096)
                    if not data:
                        return
                    await websocket.send_bytes(data)

            async def _write_input() -> None:
                if ssh_proc is None or ssh_proc.stdin is None:
                    return
                while True:
                    try:
                        msg = await websocket.receive()
                    except WebSocketDisconnect:
                        return
                    if msg.get("type") == "websocket.disconnect":
                        return
                    if msg.get("text"):
                        text = msg["text"]
                        # The ssh fallback cannot resize PTY directly; ignore resize control messages.
                        try:
                            payload = json.loads(text)
                        except json.JSONDecodeError:
                            payload = None
                        if isinstance(payload, dict) and payload.get("type") == "resize":
                            continue
                        ssh_proc.stdin.write(text.encode("utf-8"))
                        await ssh_proc.stdin.drain()
                    elif msg.get("bytes"):
                        ssh_proc.stdin.write(msg["bytes"])
                        await ssh_proc.stdin.drain()

            tasks = {
                asyncio.create_task(_read_output(ssh_proc.stdout)),
                asyncio.create_task(_read_output(ssh_proc.stderr)),
                asyncio.create_task(_write_input()),
            }
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            for task in pending:
                with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
                    await task
            for task in done:
                with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
                    _ = task.result()
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
            await websocket.close(code=1011)
    finally:
        if ssh_proc is not None and ssh_proc.returncode is None:
            ssh_proc.terminate()
            with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
                await asyncio.wait_for(ssh_proc.wait(), timeout=2)
        if temp_key_path:
            with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
                os.unlink(temp_key_path)
        _acp_ws_release_quota(ws_quota_token)

async def _handle_client_message(
    client: Any,
    session_id: str,
    data: dict[str, Any],
    stream: WebSocketStream | SessionWebSocketSender,
    user_id: int | None = None,
) -> None:
    """Handle a message from the WebSocket client."""
    msg_type = data.get("type")

    if msg_type == "permission_response":
        request_id = data.get("request_id")
        approved = data.get("approved", False)
        batch_approve_tier = data.get("batch_approve_tier")

        if not request_id:
            await stream.send_json({
                "type": "error",
                "code": "missing_request_id",
                "message": "permission_response requires request_id",
                "session_id": session_id,
            })
            return

        from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError

        try:
            linked_ctx = await _get_linked_session_context(session_id)
        except LinkedACPError as exc:
            await _send_ws_linked_error(stream, session_id, exc.code)
            return
        if linked_ctx is not None:
            _, linked_rec = linked_ctx
            if user_id is None or int(linked_rec.user_id) != int(user_id):
                await _send_ws_linked_error(stream, session_id, "session_not_found")
                return
            linked_svc = get_acp_linked_session_service()
            try:
                linked_gen = _resolve_linked_generation(
                    data.get("generation"),
                    getattr(linked_rec, "linked_generation", None),
                )
            except LinkedACPError as exc:
                await _send_ws_linked_error(stream, session_id, exc.code)
                return
            if linked_svc is None:
                await _send_ws_linked_error(stream, session_id, "runtime_unavailable")
                return
            try:
                await linked_svc.respond_to_permission(
                    int(user_id),
                    session_id,
                    linked_gen,
                    str(request_id),
                    approved=bool(approved),
                    scope=data.get("scope"),
                    batch_approve_tier=batch_approve_tier,
                )
            except PermissionError:
                await _send_ws_linked_error(stream, session_id, "permission_denied")
            except LinkedACPError as exc:
                await _send_ws_linked_error(stream, session_id, exc.code)
            return

        pending_metadata: dict[str, Any] = {}
        metadata_getter = getattr(client, "get_pending_permission_metadata", None)
        if callable(metadata_getter):
            try:
                maybe_metadata = metadata_getter(session_id, request_id)
                if inspect.isawaitable(maybe_metadata):
                    maybe_metadata = await maybe_metadata
                if isinstance(maybe_metadata, dict):
                    pending_metadata = {str(k): v for k, v in maybe_metadata.items()}
            except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
                logger.warning(
                    "Failed to load ACP pending permission metadata for session {} request {}: {}",
                    session_id,
                    request_id,
                    exc,
                )

        respond_sig = inspect.signature(client.respond_to_permission)
        respond_kwargs: dict[str, Any] = {}
        if "scope" in respond_sig.parameters and data.get("scope") is not None:
            respond_kwargs["scope"] = data.get("scope")
        if "attempt_id" in respond_sig.parameters and data.get("attempt_id") is not None:
            respond_kwargs["attempt_id"] = data.get("attempt_id")
        if "generation" in respond_sig.parameters and data.get("generation") is not None:
            respond_kwargs["generation"] = data.get("generation")

        success = await client.respond_to_permission(
            session_id,
            request_id,
            approved,
            batch_approve_tier,
            **respond_kwargs,
        )
        logger.debug(
            "ACP permission response processed: session_id={} request_id={} approved={} success={}",
            session_id,
            request_id,
            approved,
            success,
        )
        if not success:
            # Compatibility fallback for lightweight/mock runner clients that
            # track pending permissions in a simple dict.
            with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
                pending = getattr(client, "_pending_permissions", None)
                if isinstance(pending, dict):
                    sess_pending = pending.get(session_id)
                    if isinstance(sess_pending, dict) and request_id in sess_pending:
                        sess_pending.pop(request_id, None)
                        success = True
        if success and user_id is not None:
            audit_metadata = {
                "approved": bool(approved),
                "request_id": str(request_id),
                "batch_approve_tier": batch_approve_tier,
            }
            audit_metadata.update({k: v for k, v in pending_metadata.items() if v is not None})
            _acp_record_audit_event(
                action="permission_response",
                user_id=int(user_id),
                session_id=session_id,
                metadata=audit_metadata,
            )
        if not success:
            await stream.send_json({
                "type": "error",
                "code": "permission_not_found",
                "message": f"Permission request {request_id} not found",
                "session_id": session_id,
            })

    elif msg_type == "cancel":
        from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
            LinkedACPError,
            can_release_runtime_slot,
        )

        try:
            linked_ctx = await _get_linked_session_context(session_id)
        except LinkedACPError as exc:
            await _send_ws_linked_error(stream, session_id, exc.code)
            return
        if linked_ctx is not None:
            _, linked_rec = linked_ctx
            if user_id is None or int(linked_rec.user_id) != int(user_id):
                await _send_ws_linked_error(stream, session_id, "session_not_found")
                return
            linked_svc = get_acp_linked_session_service()
            try:
                linked_gen = _resolve_linked_generation(
                    data.get("generation"),
                    getattr(linked_rec, "linked_generation", None),
                )
            except LinkedACPError as exc:
                await _send_ws_linked_error(stream, session_id, exc.code)
                return
            if linked_svc is None:
                await _send_ws_linked_error(stream, session_id, "runtime_unavailable")
                return
            try:
                evidence = await linked_svc.cancel(int(user_id), session_id, linked_gen, reason="user_cancel")
                await _safe_ws_send_json(stream, {
                    "type": "update",
                    "session_id": session_id,
                    "update_type": "cancelled",
                    "data": {
                        "message": "Operation cancelled",
                        "runtime_stopped": evidence.runtime_stopped,
                        "resources_destroyed": evidence.resources_destroyed,
                        "cleanup_pending": not can_release_runtime_slot(evidence),
                        "operation_id": evidence.operation_id,
                    },
                })
            except PermissionError:
                await _send_ws_linked_error(stream, session_id, "permission_denied")
            except LinkedACPError as exc:
                await _send_ws_linked_error(stream, session_id, exc.code)
            return

        try:
            cancel_sig = inspect.signature(client.cancel)
            cancel_kwargs: dict[str, Any] = {}
            if "attempt_id" in cancel_sig.parameters and data.get("attempt_id") is not None:
                cancel_kwargs["attempt_id"] = data.get("attempt_id")
            if "generation" in cancel_sig.parameters and data.get("generation") is not None:
                cancel_kwargs["generation"] = data.get("generation")
            await client.cancel(session_id, **cancel_kwargs)
            await _safe_ws_send_json(stream, {
                "type": "update",
                "session_id": session_id,
                "update_type": "cancelled",
                "data": {"message": "Operation cancelled"},
            })
        except ACPResponseError as e:
            await _safe_ws_send_json(stream, {
                "type": "error",
                "code": "cancel_failed",
                "message": str(e),
                "session_id": session_id,
            })

    elif msg_type == "prompt":
        prompt = data.get("prompt", [])
        if not prompt:
            await _safe_ws_send_json(stream, {
                "type": "error",
                "code": "missing_prompt",
                "message": "prompt message requires prompt array",
                "session_id": session_id,
            })
            return

        from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError

        try:
            linked_ctx = await _get_linked_session_context(session_id)
        except LinkedACPError as exc:
            await _send_ws_linked_error(stream, session_id, exc.code)
            return
        if linked_ctx is not None:
            linked_store, linked_rec = linked_ctx
            if user_id is None or int(linked_rec.user_id) != int(user_id):
                await _send_ws_linked_error(stream, session_id, "session_not_found")
                return
            if _check_linked_dispatch_hold(session_id) is not None:
                await _send_ws_linked_error(stream, session_id, "dispatch_held")
                return
            try:
                idem_key = _validate_linked_key_shape(data.get("idempotency_key"))
                linked_gen = _resolve_linked_generation(
                    data.get("generation"),
                    getattr(linked_rec, "linked_generation", None),
                )
            except LinkedACPError as exc:
                await _send_ws_linked_error(stream, session_id, exc.code)
                return
            linked_svc = get_acp_linked_session_service()
            if linked_svc is None:
                await _send_ws_linked_error(stream, session_id, "runtime_unavailable")
                return
            try:
                _acp_enforce_control_rate_limit(user_id=int(user_id), action="prompt")
                receipt = await linked_svc.prompt(int(user_id), session_id, linked_gen, idem_key, prompt)
            except HTTPException as e:
                await _safe_ws_send_json(stream, {
                    "type": "error",
                    "code": "rate_limited" if e.status_code == status.HTTP_429_TOO_MANY_REQUESTS else "prompt_rejected",
                    "message": "Prompt rejected",
                    "session_id": session_id,
                })
                return
            except PermissionError:
                await _send_ws_linked_error(stream, session_id, "permission_denied")
                return
            except LinkedACPError as exc:
                await _send_ws_linked_error(stream, session_id, exc.code)
                return
            raw_result: dict[str, Any] = {
                "receipt_id": receipt.receipt_id,
                "turn_id": receipt.turn_id,
                "receipt_state": receipt.state,
                "generation": receipt.generation,
            }
            refresher = getattr(linked_store, "get_session_metadata", None)
            if callable(refresher):
                with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
                    post_rec = await refresher(session_id)
                    if post_rec is not None and getattr(post_rec, "budget_exhausted", False):
                        raw_result["budget_exhausted"] = True
                        raw_result["cleanup_pending"] = getattr(post_rec, "status", "active") != "closed"
            await _safe_ws_send_json(stream, {
                "type": "prompt_complete",
                "session_id": session_id,
                "stop_reason": receipt.state,
                "receipt_id": receipt.receipt_id,
                "turn_id": receipt.turn_id,
                "receipt_state": receipt.state,
                "generation": receipt.generation,
                "raw_result": raw_result,
            })
            return

        try:
            if user_id is not None:
                await _enforce_acp_prompt_guards(session_id=session_id, user_id=int(user_id))
            result, turn_usage = await _execute_acp_prompt(
                client=client,
                session_id=session_id,
                prompt=prompt,
                user_id=int(user_id) if user_id is not None else 0,
                require_access_check=False,
                attempt_id=data.get("attempt_id"),
                command_id=data.get("command_id"),
            )
            response: dict[str, Any] = {
                "type": "prompt_complete",
                "session_id": session_id,
                "stop_reason": result.get("stopReason"),
                "raw_result": result,
            }
            if turn_usage is not None:
                response["usage"] = turn_usage.model_dump()
            sent = await _safe_ws_send_json(stream, response)
            if not sent and hasattr(client, "_broadcast_to_session"):
                with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
                    await client._broadcast_to_session(session_id, response)
        except HTTPException as e:
            err_code: str | None = "budget_exhausted" if e.status_code == status.HTTP_429_TOO_MANY_REQUESTS else "prompt_rejected"
            err_msg = e.detail.get("message") if isinstance(e.detail, dict) else str(e.detail)
            await _safe_ws_send_json(stream, {
                "type": "error",
                "code": err_code,
                "message": err_msg or "Prompt rejected",
                "session_id": session_id,
            })
        except ACPGovernanceDeniedError as e:
            payload = dict(getattr(e, "governance", {}) or {})
            await _safe_ws_send_json(stream, {
                "type": "error",
                "code": "governance_blocked",
                "message": str(e),
                "session_id": session_id,
                "data": {"governance": payload},
            })
        except ACPResponseError as e:
            code = "prompt_busy" if "already active" in str(e).lower() else "prompt_failed"
            await _safe_ws_send_json(stream, {
                "type": "error",
                "code": code,
                "message": str(e),
                "session_id": session_id,
            })

    elif msg_type == "ask_user_response":
        from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError

        try:
            linked_ctx = await _get_linked_session_context(session_id)
        except LinkedACPError as exc:
            await _send_ws_linked_error(stream, session_id, exc.code)
            return
        if linked_ctx is not None:
            _, linked_rec = linked_ctx
            if user_id is None or int(linked_rec.user_id) != int(user_id):
                await _send_ws_linked_error(stream, session_id, "session_not_found")
                return
            await _send_ws_linked_error(stream, session_id, "unsupported_owner_command")
            return

        from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import (
            get_acp_interactive_control_hub,
        )

        request_id = data.get("request_id")
        if not request_id:
            await _safe_ws_send_json(stream, {
                "type": "error",
                "code": "missing_request_id",
                "message": "ask_user_response requires request_id",
                "session_id": session_id,
            })
            return
        ok, err_code = get_acp_interactive_control_hub().answer_ask_user(
            session_id=session_id,
            request_id=str(request_id),
            selected_option_ids=data.get("selected_option_ids") or [],
            free_text=data.get("free_text"),
            cancelled=bool(data.get("cancelled", False)),
            attempt_id=data.get("attempt_id"),
            generation=data.get("generation"),
        )
        if not ok:
            await _safe_ws_send_json(stream, {
                "type": "error",
                "code": err_code or "ask_user_error",
                "message": f"Unable to answer ask_user {request_id}: {err_code}",
                "session_id": session_id,
            })

    elif msg_type in {"steer", "redirect"}:
        from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError

        try:
            linked_ctx = await _get_linked_session_context(session_id)
        except LinkedACPError as exc:
            await _send_ws_linked_error(stream, session_id, exc.code)
            return
        if linked_ctx is not None:
            _, linked_rec = linked_ctx
            if user_id is None or int(linked_rec.user_id) != int(user_id):
                await _send_ws_linked_error(stream, session_id, "session_not_found")
                return
            await _send_ws_linked_error(stream, session_id, "unsupported_owner_command")
            return

        from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import (
            get_acp_interactive_control_hub,
        )

        content = str(data.get("content") or "").strip()
        if not content:
            await _safe_ws_send_json(stream, {
                "type": "error",
                "code": "missing_content",
                "message": f"{msg_type} requires non-empty content",
                "session_id": session_id,
            })
            return
        directive = get_acp_interactive_control_hub().record_directive(
            session_id=session_id,
            mode=msg_type,
            content=content,
            attempt_id=data.get("attempt_id"),
            generation=int(data.get("generation") or 0),
            command_id=data.get("command_id"),
        )
        forward_info = await _dispatch_session_control_directive(client, session_id, directive)
        await _safe_ws_send_json(stream, {
            "type": "update",
            "session_id": session_id,
            "update_type": f"{msg_type}_accepted",
            "data": {**directive.to_dict(), **forward_info},
        })

    elif msg_type == "dispatch_hold":
        from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import (
            get_acp_interactive_control_hub,
        )

        state = get_acp_interactive_control_hub().set_dispatch_hold(
            session_id,
            held=bool(data.get("held", False)),
            reason=data.get("reason"),
        )
        await _safe_ws_send_json(stream, state)

    else:
        await stream.send_json({
            "type": "error",
            "code": "unknown_message_type",
            "message": f"Unknown message type: {msg_type}",
            "session_id": session_id,
        })


# ---------------------------------------------------------------------------
# Health check & setup-guide helpers
# ---------------------------------------------------------------------------



def _check_runner_binary() -> dict[str, Any]:
    """Check if the ACP runner binary is available."""
    import shutil

    from tldw_Server_API.app.core.Agent_Client_Protocol.config import load_acp_runner_config

    try:
        cfg = load_acp_runner_config()
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning("ACP runner configuration load failed: {}", type(exc).__name__)
        return {"status": "error", "detail": "ACP runner configuration could not be loaded"}

    # Check binary_path shortcut first
    if cfg.binary_path:
        path = os.path.expanduser(cfg.binary_path)
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return {"status": "ok", "path": path, "source": "binary_path"}
        return {
            "status": "missing",
            "detail": f"Binary not found at configured path: {cfg.binary_path}",
            "configured_path": cfg.binary_path,
        }

    # Check command-based config
    if not cfg.command:
        return {
            "status": "missing",
            "detail": "No runner_command or runner_binary_path configured in [ACP] section",
        }

    # If command is an absolute/relative path, check it directly
    if os.sep in cfg.command or cfg.command.startswith("."):
        resolved = cfg.command
        if cfg.cwd:
            resolved = os.path.join(cfg.cwd, cfg.command)
        if os.path.isfile(resolved) and os.access(resolved, os.X_OK):
            return {"status": "ok", "path": resolved, "source": "runner_command"}
        return {
            "status": "missing",
            "detail": f"Runner command not found: {cfg.command}",
            "configured_command": cfg.command,
            "configured_cwd": cfg.cwd,
        }

    # Check if command is on PATH (e.g., "go", "node", or a binary name)
    which_result = shutil.which(cfg.command)
    if which_result:
        return {"status": "ok", "path": which_result, "source": "PATH"}

    return {
        "status": "missing",
        "detail": f"Runner command '{cfg.command}' not found on PATH",
        "configured_command": cfg.command,
    }


_ACP_ENTRYPOINT_STRATEGIES = frozenset({
    "native_acp",
    "external_acp_adapter",
    "documented_candidate",
    "custom_template",
})
_LEGACY_ENTRYPOINT_STRATEGY_ALIASES = {
    "adapter_acp": "external_acp_adapter",
}
_ACP_PROBE_STATES = frozenset({
    "ready_to_probe",
    "blocked",
    "custom_template",
    "documented_only",
})
_ACP_CREDENTIAL_STATES = frozenset({"ready", "missing", "delegated", "unknown"})
_ACP_ENTRYPOINT_STEP_MAP = {
    "adapter_required": "Select and install a concrete ACP adapter command before live certification.",
    "adapter_missing": "Install the configured ACP adapter command and ensure it is on PATH.",
    "agent_binary_missing": "Install the downstream agent binary/CLI that the adapter controls.",
    "binary_missing": "Install the ACP entrypoint command and ensure it is on PATH.",
    "credentials_missing": "Set the required provider credential before live certification.",
    "entrypoint_strategy_missing": "Identify and configure a concrete ACP stdio entrypoint before live certification.",
    "shell_builtin_collision": "Use an executable ACP command, not a shell builtin or alias.",
    "custom_template": "Create a distinct named custom ACP profile instead of certifying the seeded custom template; record command, args, env, workspace policy, and evidence bundle.",
    "live_certification_required": "Run live ACP certification before claiming this agent is supported.",
    "mutable_adapter_invocation": "Install a pinned ACP adapter binary instead of using a mutable package invocation.",
    "adapter_auth_missing": "Authenticate the ACP adapter or configure its accepted credential source.",
    "adapter_auth_failed": "Re-authenticate the ACP adapter; its provider login failed during active probing.",
    "agent_auth_failed": "Re-authenticate the downstream agent; the adapter started but the agent rejected auth.",
}


def _coerce_entrypoint_strategy(value: Any) -> str:
    """Normalize legacy entrypoint strategy aliases before API output."""
    normalized = _LEGACY_ENTRYPOINT_STRATEGY_ALIASES.get(str(value), value)
    if normalized in _ACP_ENTRYPOINT_STRATEGIES:
        return str(normalized)
    return "documented_candidate"


def _normalize_docs_url(value: Any) -> str | None:
    """Return a docs URL using the served docs-static path for repo docs."""
    if value is None:
        return ACP_COMPATIBILITY_DOCS_URL
    docs_url = str(value)
    if docs_url.startswith("Docs/"):
        return f"/docs-static/{docs_url.removeprefix('Docs/')}"
    return docs_url


def _string_list(value: Any) -> list[str]:
    """Normalize arbitrary list-like values into strings."""
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return []


def _optional_bool(value: Any) -> bool | None:
    """Normalize optional boolean metadata without treating absence as false."""
    if value is None:
        return None
    return bool(value)


def _coerce_credential_state(value: Any) -> str:
    """Return a stable credential state for public ACP readiness payloads."""
    normalized = str(value) if value is not None else "unknown"
    return normalized if normalized in _ACP_CREDENTIAL_STATES else "unknown"


def _entrypoint_status_from_entry(reg_entry: Any) -> dict[str, Any]:
    """Build ACP entrypoint status from a registry entry classifier."""
    status = classify_agent_entrypoint(reg_entry).as_dict()
    status["docs_url"] = _normalize_docs_url(status.get("docs_url"))
    return status


def _entrypoint_status_from_dict(item: dict[str, Any]) -> dict[str, Any]:
    """Normalize runner/static ACP entrypoint metadata with conservative defaults."""
    raw_entrypoint = item.get("entrypoint")
    source = raw_entrypoint if isinstance(raw_entrypoint, dict) else item
    profile_key = str(
        source.get("profile_key")
        or item.get("profile_key")
        or item.get("type")
        or item.get("agent_type")
        or ""
    )

    strategy = _coerce_entrypoint_strategy(
        source.get("entrypoint_strategy")
        or item.get("entrypoint_strategy")
        or "documented_candidate"
    )

    default_probe_state = "custom_template" if strategy == "custom_template" else "documented_only"
    if strategy in {"native_acp", "external_acp_adapter"}:
        default_probe_state = "blocked"
    probe_state = str(source.get("probe_state") or item.get("probe_state") or default_probe_state)
    if probe_state not in _ACP_PROBE_STATES:
        probe_state = default_probe_state

    primary_blocker_raw = (
        source.get("primary_blocker")
        if source.get("primary_blocker") is not None
        else item.get("primary_blocker")
    )
    if primary_blocker_raw is None:
        primary_blocker_raw = source.get("certification_blocker") or item.get("certification_blocker")
    if primary_blocker_raw is None and strategy == "custom_template":
        primary_blocker_raw = "custom_template"
    primary_blocker = str(primary_blocker_raw) if primary_blocker_raw else None

    blockers = _string_list(source.get("blockers") or item.get("blockers"))
    if not blockers and primary_blocker:
        blockers = [primary_blocker]

    credential_state = _coerce_credential_state(
        source.get("credential_state")
        or item.get("credential_state")
        or (
            "delegated"
            if (source.get("credential_policy") or item.get("credential_policy")) == "delegated_to_adapter"
            else None
        )
    )

    status_message = str(source.get("status_message") or item.get("status_message") or "")
    if not status_message:
        if primary_blocker == "custom_template":
            status_message = _ACP_ENTRYPOINT_STEP_MAP["custom_template"]
        elif strategy == "documented_candidate":
            status_message = "Agent is documented as a candidate and is not eligible for live ACP probing yet."
        elif probe_state == "blocked":
            status_message = "ACP entrypoint readiness is blocked until setup is complete."
        elif probe_state == "ready_to_probe":
            status_message = "Configured ACP entrypoint is ready for a bounded initialize probe."

    return {
        "profile_key": profile_key,
        "entrypoint_strategy": strategy,
        "probe_state": probe_state,
        "acp_command": str(source.get("acp_command") or item.get("acp_command") or ""),
        "acp_args": _string_list(source.get("acp_args") or item.get("acp_args")),
        "primary_blocker": primary_blocker,
        "blockers": blockers,
        "status_message": status_message,
        "docs_url": _normalize_docs_url(
            source.get("docs_url")
            or item.get("docs_url")
            or item.get("compatibility_docs_url")
            or ACP_COMPATIBILITY_DOCS_URL
        ),
        "display_command": str(source.get("display_command") or item.get("display_command") or item.get("command") or ""),
        "display_binary_found": _optional_bool(
            source.get("display_binary_found")
            if source.get("display_binary_found") is not None
            else item.get("display_binary_found")
        ),
        "adapter_found": _optional_bool(
            source.get("adapter_found")
            if source.get("adapter_found") is not None
            else item.get("adapter_found")
        ),
        "credential_state": credential_state,
        "adapter_source": source.get("adapter_source") or item.get("adapter_source"),
        "adapter_package": source.get("adapter_package") or item.get("adapter_package"),
        "adapter_version": source.get("adapter_version") or item.get("adapter_version"),
        "runtime_backend": str(source.get("runtime_backend") or item.get("runtime_backend") or "acp_downstream"),
    }


def _entrypoint_setup_steps(entrypoint: dict[str, Any]) -> list[str]:
    """Return setup guide steps for ACP entrypoint readiness blockers."""
    keys = []
    primary_blocker = entrypoint.get("primary_blocker")
    if primary_blocker:
        keys.append(str(primary_blocker))
    keys.extend(_string_list(entrypoint.get("blockers")))
    if entrypoint.get("entrypoint_strategy") == "custom_template":
        keys.append("custom_template")

    steps: list[str] = []
    for key in keys:
        step = _ACP_ENTRYPOINT_STEP_MAP.get(key)
        if step and step not in steps:
            steps.append(step)
    return steps


def _entrypoint_ready_to_start(entrypoint: dict[str, Any]) -> bool:
    """Return whether passive readiness says an ACP session can be started."""
    return entrypoint.get("probe_state") == "ready_to_probe"


def _check_agent_availability(agent_type: str) -> dict[str, Any]:
    """Check if a downstream agent binary and API keys are available."""
    from tldw_Server_API.app.core.Agent_Client_Protocol.agent_registry import get_agent_registry

    registry = get_agent_registry()
    entry = registry.get_entry(agent_type)
    if entry is None:
        return {
            "agent_type": agent_type,
            "status": "unknown",
            "binary_found": False,
            "api_key_set": False,
            "support_state": "documented_unverified",
            "verification_level": "documented_only",
            "compatibility_notes": "Agent is not present in the registry; live-agent ACP compatibility has not been certified.",
            "compatibility_docs_url": ACP_COMPATIBILITY_DOCS_URL,
            "entrypoint": _entrypoint_status_from_dict({"agent_type": agent_type}),
        }
    result = entry.check_availability()
    result["agent_type"] = agent_type
    result["entrypoint"] = _entrypoint_status_from_entry(entry)
    return result


def _build_agent_compatibility_status(source: Any) -> ACPAgentCompatibilityStatus:
    """Return ACP compatibility metadata with conservative defaults."""
    get_value = source.get if isinstance(source, dict) else lambda key, default=None: getattr(source, key, default)

    support_state = str(get_value("support_state") or "documented_unverified")
    verification_level = str(get_value("verification_level") or "documented_only")
    if support_state not in _ACP_SUPPORT_STATES:
        support_state = "documented_unverified"
    if verification_level not in _ACP_VERIFICATION_LEVELS:
        verification_level = "documented_only"
    notes = (
        get_value("compatibility_notes")
        or "Configured locally; live-agent ACP compatibility has not been certified."
    )
    docs_url = _normalize_docs_url(get_value("compatibility_docs_url") or ACP_COMPATIBILITY_DOCS_URL)
    return ACPAgentCompatibilityStatus(
        support_state=support_state,
        verification_level=verification_level,
        notes=str(notes),
        docs_url=str(docs_url),
    )


def _compatibility_setup_steps(compatibility: ACPAgentCompatibilityStatus) -> list[str]:
    """Return setup-guide actions for ACP compatibility certification state."""
    support_state = compatibility.support_state
    if support_state == "documented_unverified":
        return [
            "Run the ACP certification checklist before claiming live-agent support.",
            "Record evidence in the ACP compatibility matrix after live verification.",
        ]
    if support_state == "unsupported":
        return [
            "Do not claim ACP support for this agent until the compatibility issue is resolved.",
            "Open or link a follow-up issue before release if this agent must ship.",
        ]
    if support_state == "experimental":
        return ["Treat this ACP integration as experimental and review the compatibility caveats before release."]
    if support_state == "supported_with_caveats":
        return ["Review the ACP compatibility matrix caveats before release claims."]
    return []


@router.get(
    "/health",
    response_model=ACPHealthResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.health"))],
)
async def acp_health(
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """
    ACP dependency chain health check.

    Validates the full stack: runner binary → downstream agent availability → API keys.
    Returns structured diagnostics for debugging ACP setup issues.
    """
    result: dict[str, Any] = {"timestamp": _now_iso()}

    # 1. Check runner binary
    runner_status = _check_runner_binary()
    result["runner"] = runner_status

    # 2. Check downstream agents
    from tldw_Server_API.app.core.Agent_Client_Protocol.agent_registry import get_agent_registry

    registry = get_agent_registry()
    agents_status: list[dict[str, Any]] = []
    for entry in registry.entries:
        avail = entry.check_availability()
        agents_status.append({
            "agent_type": entry.type,
            "name": entry.name,
            "status": avail.get("status", "unknown"),
            "binary_found": avail.get("binary_found", False),
            "api_key_set": avail.get("api_key_set", False),
            "is_configured": avail.get("is_configured", False),
            "support_state": avail.get("support_state", "documented_unverified"),
            "verification_level": avail.get("verification_level", "documented_only"),
            "compatibility_notes": avail.get("compatibility_notes", ""),
            "compatibility_docs_url": avail.get("compatibility_docs_url"),
            "entrypoint": _entrypoint_status_from_entry(entry),
        })
    result["agents"] = agents_status

    # 3. Try to probe the runner (if binary is available)
    runner_probe: dict[str, Any] = {"status": "skipped"}
    if runner_status.get("status") == "ok":
        try:
            client = await get_runner_client()
            if hasattr(client, "is_running") and client.is_running:
                runner_probe = {"status": "ok", "detail": "Runner process is alive"}
                caps = getattr(client, "agent_capabilities", None)
                if caps:
                    runner_probe["agent_capabilities"] = caps
            else:
                runner_probe = {"status": "not_running", "detail": "Runner process is not started"}
        except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning("ACP runner probe failed: {}", type(exc).__name__)
            runner_probe = {"status": "error", "detail": "ACP runner probe failed"}
    result["runner_probe"] = runner_probe

    # 4. Route-gating status
    try:
        from tldw_Server_API.app.core.config import route_enabled as _route_enabled

        _stable_only = False
        try:
            from tldw_Server_API.app.core.config import _route_toggle_policy
            _policy = _route_toggle_policy()
            _stable_only = bool(_policy.get("stable_only", False))
        except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
            pass

        _acp_enabled = _route_enabled("acp", default_stable=False)
        _route_note: str | None = None
        if _stable_only and not _acp_enabled:
            _route_note = (
                "ACP routes are hidden because stable_only is enabled. "
                "Add 'acp' to the enable list in [API-Routes] section of "
                "config.txt, or set ROUTES_STABLE_ONLY=false."
            )
        result["routes"] = {
            "stable_only": _stable_only,
            "acp_enabled": _acp_enabled,
            "note": _route_note,
        }
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        result["routes"] = None

    # 5. Overall status
    any_agent_available = any(a.get("is_configured") for a in agents_status)
    runner_ok = runner_status.get("status") == "ok"
    runner_live = runner_ok and runner_probe.get("status") == "ok"

    if runner_live and any_agent_available:
        result["overall"] = "ok"
    elif runner_live and not any_agent_available:
        result["overall"] = "degraded"
        result["message"] = "Runner binary found but no agents are fully configured"
    elif not runner_ok:
        result["overall"] = "unavailable"
        result["message"] = "ACP runner binary not found or not configured"
    else:
        result["overall"] = "unavailable"
        result["message"] = (
            "ACP runner could not start. Check runner_command, runner_args and "
            "runner_cwd in [ACP] before dispatching tasks."
        )

    return result


@router.get(
    "/setup-guide",
    response_model=ACPSetupGuideResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.setup_guide"))],
)
async def acp_setup_guide(
    agent_type: str | None = Query(default=None, description="Filter to a specific agent type"),
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """
    Return agent-specific setup instructions.

    Checks current system state and returns actionable steps to get ACP working.
    """
    result: dict[str, Any] = {"timestamp": _now_iso(), "guides": []}

    # Runner setup
    runner_status = _check_runner_binary()
    runner_guide: dict[str, Any] = {
        "component": "runner",
        "status": runner_status.get("status", "unknown"),
        "steps": [],
    }
    if runner_status.get("status") != "ok":
        runner_guide["steps"] = [
            "Download the ACP runner binary: run Helper_Scripts/setup_acp.sh",
            "Or build from source: cd ../tldw-agent && go build -o bin/tldw-agent-acp ./cmd/tldw-agent-acp",
            "Set runner_binary_path in config.txt [ACP] section, or set ACP_RUNNER_BINARY_PATH env var",
        ]
    else:
        runner_guide["steps"] = ["Runner binary is available - no action needed"]
    result["runner"] = runner_guide

    # Agent guides from registry
    from tldw_Server_API.app.core.Agent_Client_Protocol.agent_registry import get_agent_registry

    registry = get_agent_registry()
    guides: list[dict[str, Any]] = []

    # Filter to a specific agent if requested and it exists in the registry
    matched_entry = registry.get_entry(agent_type) if agent_type else None
    target_entries = [matched_entry] if matched_entry else registry.entries

    for reg_entry in target_entries:
        avail = reg_entry.check_availability()
        entrypoint = _entrypoint_status_from_entry(reg_entry)
        guide_item: dict[str, Any] = {
            "agent_type": reg_entry.type,
            "name": reg_entry.name,
            "status": avail.get("status", "unknown"),
            "compatibility": _build_agent_compatibility_status(reg_entry),
            "entrypoint": entrypoint,
            "steps": [],
        }

        if not avail.get("binary_found", True):
            steps = list(reg_entry.install_instructions) if reg_entry.install_instructions else []
            if not steps:
                steps = [f"Install {reg_entry.name} and ensure the '{reg_entry.command}' command is available"]
            guide_item["steps"].extend(steps)

        if not avail.get("api_key_set", True) and reg_entry.requires_api_key:
            guide_item["steps"].append(f"Set {reg_entry.requires_api_key} environment variable or add to .env file")

        guide_item["steps"].extend(_entrypoint_setup_steps(entrypoint))
        guide_item["steps"].extend(_compatibility_setup_steps(guide_item["compatibility"]))

        if not guide_item["steps"]:
            guide_item["steps"] = [f"{reg_entry.name} is fully configured"]

        if reg_entry.docs_url:
            guide_item["docs_url"] = reg_entry.docs_url

        guides.append(guide_item)

    result["guides"] = guides
    return result


def _get_static_agents() -> tuple[list[ACPAgentInfo], str]:
    """Fallback list of built-in agents when runner registry is unavailable."""
    import os

    agents: list[ACPAgentInfo] = []

    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
    claude_entrypoint = _entrypoint_status_from_dict({
        "type": "claude_code",
        "entrypoint_strategy": "documented_candidate",
        "certification_blocker": "adapter_required",
    })
    agents.append(
        ACPAgentInfo(
            type="claude_code",
            name="Claude Code",
            description="Anthropic's Claude Code agent for software development tasks",
            is_configured=_entrypoint_ready_to_start(claude_entrypoint),
            requires_api_key="ANTHROPIC_API_KEY" if not anthropic_key else None,
            support_state="documented_unverified",
            verification_level="documented_only",
            compatibility_notes="Static fallback only; live Claude Code ACP compatibility has not been certified.",
            entrypoint=claude_entrypoint,
        )
    )

    codex_entrypoint = _entrypoint_status_from_dict({
        "type": "codex",
        "entrypoint_strategy": "external_acp_adapter",
        "display_command": "codex",
        "acp_command": "codex-acp",
        "credential_state": "delegated",
        "primary_blocker": "live_certification_required",
        "blockers": ["live_certification_required"],
        "adapter_source": "zed-industries/codex-acp",
        "adapter_package": "zed-industries/codex-acp",
        "adapter_version": "0.15.0",
        "runtime_backend": "acp_downstream",
    })
    agents.append(
        ACPAgentInfo(
            type="codex",
            name="OpenAI Codex",
            description="OpenAI's Codex agent through the Codex ACP adapter",
            is_configured=_entrypoint_ready_to_start(codex_entrypoint),
            requires_api_key=None,
            support_state="experimental",
            verification_level="documented_only",
            compatibility_notes=(
                "Static fallback only; Codex uses an external ACP adapter and remains "
                "experimental until live certification passes."
            ),
            entrypoint=codex_entrypoint,
        )
    )

    opencode_entrypoint = _entrypoint_status_from_dict({
        "type": "opencode",
        "entrypoint_strategy": "native_acp",
        "display_command": "opencode",
        "acp_command": "opencode",
        "acp_args": ["acp"],
        "primary_blocker": "binary_missing",
    })
    agents.append(
        ACPAgentInfo(
            type="opencode",
            name="OpenCode",
            description="Open-source coding agent (github.com/sst/opencode)",
            is_configured=_entrypoint_ready_to_start(opencode_entrypoint),
            requires_api_key=None,
            support_state="documented_unverified",
            verification_level="documented_only",
            compatibility_notes="Static fallback only; live OpenCode ACP compatibility has not been certified.",
            entrypoint=opencode_entrypoint,
        )
    )

    custom_entrypoint = _entrypoint_status_from_dict({
        "type": "custom",
        "entrypoint_strategy": "custom_template",
    })
    agents.append(
        ACPAgentInfo(
            type="custom",
            name="Custom Agent",
            description="Configure a custom agent with your own settings",
            is_configured=_entrypoint_ready_to_start(custom_entrypoint),
            requires_api_key=None,
            support_state="documented_unverified",
            verification_level="documented_only",
            compatibility_notes="Custom agent profiles require certification evidence before release claims.",
            entrypoint=custom_entrypoint,
        )
    )

    return agents, "claude_code"


def _get_registry_agents() -> tuple[list[ACPAgentInfo], str] | None:
    """Try to get agents from YAML registry. Returns None if registry is unavailable."""
    try:
        from tldw_Server_API.app.core.Agent_Client_Protocol.agent_registry import get_agent_registry
        registry = get_agent_registry()
        available = registry.get_available_agents()
        if not available:
            return None
        agents: list[ACPAgentInfo] = []
        for item in available:
            compatibility = _build_agent_compatibility_status(item)
            reg_entry = registry.get_entry(str(item["type"]))
            entrypoint = (
                _entrypoint_status_from_entry(reg_entry)
                if reg_entry is not None
                else _entrypoint_status_from_dict(item)
            )
            agents.append(
                ACPAgentInfo(
                    type=str(item["type"]),
                    name=str(item["name"]),
                    description=str(item.get("description", "")),
                    is_configured=_entrypoint_ready_to_start(entrypoint),
                    requires_api_key=item.get("missing_api_key"),
                    support_state=compatibility.support_state,
                    verification_level=compatibility.verification_level,
                    compatibility_notes=compatibility.notes,
                    compatibility_docs_url=compatibility.docs_url,
                    entrypoint=entrypoint,
                )
            )
        return agents, registry.default_type
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        return None


async def _get_available_agents() -> tuple[list[ACPAgentInfo], str]:
    """Get list of available agents: registry → runner → static fallback."""
    # 1. Try YAML registry first
    registry_result = _get_registry_agents()
    if registry_result:
        return registry_result

    # 2. Try runner's agent/list RPC
    try:
        client = await get_runner_client()
        raw = await client.list_agents()
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        return _get_static_agents()

    agents_raw = raw.get("agents", []) if isinstance(raw, dict) else []
    default_agent = raw.get("defaultAgentType") if isinstance(raw, dict) else None

    agents: list[ACPAgentInfo] = []
    for item in agents_raw:
        if not isinstance(item, dict):
            continue
        agent_type = item.get("type")
        name = item.get("name")
        if not agent_type or not name:
            continue
        requires_api_key = item.get("requiresApiKey")
        if requires_api_key is None:
            requires_api_key = item.get("requires_api_key")
        compatibility = _build_agent_compatibility_status(item)
        entrypoint = _entrypoint_status_from_dict(item)
        try:
            agent_info = ACPAgentInfo(
                type=str(agent_type),
                name=str(name),
                description=str(item.get("description") or ""),
                is_configured=_entrypoint_ready_to_start(entrypoint),
                requires_api_key=str(requires_api_key) if requires_api_key else None,
                support_state=compatibility.support_state,
                verification_level=compatibility.verification_level,
                compatibility_notes=compatibility.notes,
                compatibility_docs_url=compatibility.docs_url,
                entrypoint=entrypoint,
            )
        except ValidationError:
            logger.warning("Skipping invalid ACP runner agent entry: {}", agent_type)
            continue
        agents.append(agent_info)

    if not agents:
        return _get_static_agents()

    default_value = str(default_agent) if default_agent else agents[0].type
    return agents, default_value


@router.get(
    "/agents",
    response_model=ACPAgentListResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.agents.list"))],
)
async def acp_list_agents(
    user: User = Depends(get_request_user),
) -> ACPAgentListResponse:
    """
    List available ACP agents and their configuration status.

    Returns information about which agents are available and properly configured.
    """
    agents, default_agent = await _get_available_agents()
    return ACPAgentListResponse(
        agents=agents,
        default_agent=default_agent,
    )


@router.post(
    "/agents/register",
    response_model=ACPAgentRegistrationResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.agents.register"))],
)
async def acp_register_agent(
    request: ACPAgentRegisterRequest,
    user: User = Depends(get_request_user),
) -> ACPAgentRegistrationResponse:
    """Register a new agent type dynamically (admin only)."""
    if not getattr(user, "is_admin", False):
        raise HTTPException(status_code=403, detail="Admin role required for agent registration")

    from tldw_Server_API.app.core.Agent_Client_Protocol.agent_registry import get_agent_registry

    registry = get_agent_registry()
    entry = registry.register_agent(
        type=request.agent_type,
        name=request.name,
        command=request.command,
        description=request.description,
        args=request.args,
        env=request.env,
        requires_api_key=request.requires_api_key,
        install_instructions=request.install_instructions,
        docs_url=request.docs_url,
        mcp_orchestration=request.mcp_orchestration,
        mcp_entry_tool=request.mcp_entry_tool,
        mcp_structured_response=request.mcp_structured_response,
        mcp_llm_provider=request.mcp_llm_provider,
        mcp_llm_model=request.mcp_llm_model,
        mcp_max_iterations=request.mcp_max_iterations,
        mcp_refresh_tools=request.mcp_refresh_tools,
        entrypoint_strategy=request.entrypoint_strategy,
        acp_command=request.acp_command,
        acp_args=request.acp_args,
        adapter_source=request.adapter_source,
        adapter_package=request.adapter_package,
        adapter_version=request.adapter_version,
        adapter_version_policy=request.adapter_version_policy,
        adapter_install_source=request.adapter_install_source,
        adapter_docs_url=request.adapter_docs_url,
        certification_blocker=request.certification_blocker,
        credential_policy=request.credential_policy,
        runtime_backend=request.runtime_backend,
    )
    _acp_record_audit_event(
        action="agent_registered",
        user_id=int(user.id),
        session_id=f"agent:{entry.type}",
        metadata={
            "agent_type": entry.type,
            "mcp_orchestration": request.mcp_orchestration,
            "requires_api_key": bool(request.requires_api_key),
        },
    )
    return ACPAgentRegistrationResponse(status="registered", agent_type=entry.type, name=entry.name)


@router.delete(
    "/agents/{agent_type}",
    response_model=ACPAgentRegistrationResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.agents.manage"))],
)
async def acp_deregister_agent(
    agent_type: str,
    user: User = Depends(get_request_user),
) -> ACPAgentRegistrationResponse:
    """Remove a dynamically registered agent (admin only)."""
    if not getattr(user, "is_admin", False):
        raise HTTPException(status_code=403, detail="Admin role required for agent management")

    from tldw_Server_API.app.core.Agent_Client_Protocol.agent_registry import get_agent_registry

    registry = get_agent_registry()
    removed = registry.deregister_agent(agent_type)
    if not removed:
        raise HTTPException(
            status_code=404,
            detail=f"Agent '{agent_type}' not found or is a YAML-defined agent",
        )
    _acp_record_audit_event(
        action="agent_deregistered",
        user_id=int(user.id),
        session_id=f"agent:{agent_type}",
        metadata={"agent_type": agent_type},
    )
    return ACPAgentRegistrationResponse(status="deregistered", agent_type=agent_type)


@router.put(
    "/agents/{agent_type}",
    response_model=ACPAgentRegistrationResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.agents.manage"))],
)
async def acp_update_agent(
    agent_type: str,
    request: ACPAgentUpdateRequest,
    user: User = Depends(get_request_user),
) -> ACPAgentRegistrationResponse:
    """Update a dynamically registered agent (admin only)."""
    if not getattr(user, "is_admin", False):
        raise HTTPException(status_code=403, detail="Admin role required for agent management")

    from tldw_Server_API.app.core.Agent_Client_Protocol.agent_registry import get_agent_registry

    registry = get_agent_registry()
    updates = request.model_dump(exclude_unset=True)
    entry = registry.update_agent(agent_type, **updates)
    if entry is None:
        raise HTTPException(
            status_code=404,
            detail=f"Agent '{agent_type}' not found in dynamic registry",
        )
    _acp_record_audit_event(
        action="agent_updated",
        user_id=int(user.id),
        session_id=f"agent:{entry.type}",
        metadata={
            "agent_type": entry.type,
            "updated_fields": sorted(updates.keys()),
            "requires_api_key": "requires_api_key" in updates,
        },
    )
    return ACPAgentRegistrationResponse(status="updated", agent_type=entry.type, name=entry.name)


@router.get(
    "/agents/health",
    response_model=ACPAgentHealthResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.agents.health"))],
)
async def acp_agents_health(
    user: User = Depends(get_request_user),
) -> ACPAgentHealthResponse:
    """Get health status for all monitored agents."""
    import asyncio as _asyncio

    from tldw_Server_API.app.core.Agent_Client_Protocol.health_monitor import get_health_monitor

    monitor = get_health_monitor()
    statuses = monitor.get_all_statuses()

    # If no cached statuses, trigger a check on-demand
    if not statuses and monitor._registry is not None:
        loop = _asyncio.get_running_loop()
        await loop.run_in_executor(None, monitor.check_all)
        statuses = monitor.get_all_statuses()

    return ACPAgentHealthResponse(
        agents=[
            ACPAgentHealthEntry(
                agent_type=s.agent_type,
                health=s.health,
                consecutive_failures=s.consecutive_failures,
                last_check=s.last_check,
                last_healthy=s.last_healthy,
                details=s.details,
            )
            for s in statuses
        ]
    )


def _generate_session_name(cwd: str) -> str:
    """Generate a session name from the working directory."""
    from datetime import datetime

    # Extract project name from cwd
    parts = cwd.rstrip("/").split("/")
    project_name = parts[-1] if parts else "Session"

    # Add time stamp
    time_str = datetime.now().strftime("%H:%M")

    return f"{project_name} ({time_str})"


def _get_chacha_db_for_acp_user(user: User) -> Any | None:
    """Best-effort per-user ChaChaNotes DB accessor for ADR-050 workspace close fencing."""
    try:
        from tldw_Server_API.app.core.Character_Chat import chacha_db_provider

        uid = int(user.id)
        return chacha_db_provider.create_and_prepare_chacha_db(
            user_id=uid,
            client_id=chacha_db_provider.tenant_client_id(uid, None),
        )
    except Exception:
        return None


def _assert_workspace_admission_open(user: User, workspace_id: str | None) -> None:
    """Enforce ADR-050 workspace close fence before admitting a workspace-bound ACP session."""
    if not workspace_id:
        return
    db = _get_chacha_db_for_acp_user(user)
    ws_store = getattr(db, "workspace_store", db) if db is not None else None
    if ws_store is None or not hasattr(ws_store, "get_workspace"):
        logger.warning(
            "Workspace close-fence check unavailable (DB missing) for workspace {}",
            workspace_id,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "workspace_admission_check_unavailable",
                "detail": f"Cannot verify admission state for workspace '{workspace_id}'.",
            },
        )
    try:
        workspace = ws_store.get_workspace(workspace_id, include_deleted=True)
    except Exception as exc:
        logger.exception("Workspace close-fence lookup failed for workspace {}", workspace_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "workspace_admission_check_unavailable",
                "detail": f"Failed to verify admission state for workspace '{workspace_id}'.",
            },
        ) from exc
    if workspace is None:
        return
    if bool(workspace.get("native_chat_admission_closed")) or bool(workspace.get("deleted")):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "workspace_closing",
                "detail": f"Workspace '{workspace_id}' is closing or deleted and cannot admit new ACP sessions.",
            },
        )


@router.post(
    "/sessions/new",
    response_model=ACPSessionNewResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.manage"))],
)
async def acp_session_new(
    payload: ACPSessionNewRequest,
    user: User = Depends(get_request_user),
) -> ACPSessionNewResponse:
    """
    Create a new ACP session.

    Optionally specify a session name, agent type, tags, and MCP server configs.
    """
    _assert_workspace_admission_open(user, payload.workspace_id)
    # Quota check: max concurrent sessions per user
    try:
        store = await get_acp_session_store()
        quota_error = await store.check_session_quota(int(user.id))
        if quota_error:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=quota_error,
            )
    except HTTPException:
        raise
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning("Session quota check failed (non-blocking): {}", exc)

    # Generate session name if not provided
    session_name = payload.name or _generate_session_name(payload.cwd)
    runtime_policy_service = get_acp_runtime_policy_service()

    # Convert MCP server configs to dicts for the runner client
    mcp_servers_dicts = None
    if payload.mcp_servers is not None:
        mcp_servers_dicts = [
            server.model_dump(exclude_none=True) for server in payload.mcp_servers
        ]

    try:
        client = await get_runner_client()
        create_session_params = set(inspect.signature(client.create_session).parameters.keys())
        create_session_kwargs: dict[str, Any] = {}
        if payload.agent_type is not None and "agent_type" in create_session_params:
            create_session_kwargs["agent_type"] = payload.agent_type
        if "user_id" in create_session_params:
            create_session_kwargs["user_id"] = user.id
        optional_tenancy_args = (
            ("persona_id", payload.persona_id),
            ("workspace_id", payload.workspace_id),
            ("workspace_group_id", payload.workspace_group_id),
            ("scope_snapshot_id", payload.scope_snapshot_id),
        )
        for field_name, field_value in optional_tenancy_args:
            if field_value is not None and field_name in create_session_params:
                create_session_kwargs[field_name] = field_value
        session_id = await client.create_session(
            payload.cwd,
            mcp_servers_dicts,
            **create_session_kwargs,
        )
    except ACPResponseError as exc:
        logger.error("ACP session/new failed for user {}: {}", user.id, exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to create ACP session",
        ) from exc

    sandbox_meta = None
    try:
        if hasattr(client, "get_session_metadata"):
            try:
                sandbox_meta = await client.get_session_metadata(session_id, user_id=user.id)
            except TypeError:
                sandbox_meta = await client.get_session_metadata(session_id)
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        sandbox_meta = None

    resolved_agent_type = payload.agent_type
    if resolved_agent_type is None:
        try:
            _, default_agent = await _get_available_agents()
            resolved_agent_type = default_agent
        except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
            resolved_agent_type = "custom"
    resolved_persona_id = payload.persona_id
    resolved_workspace_id = payload.workspace_id
    resolved_workspace_group_id = payload.workspace_group_id
    resolved_scope_snapshot_id = payload.scope_snapshot_id
    resolved_sandbox_session_id = None
    resolved_sandbox_run_id = None
    if sandbox_meta:
        resolved_persona_id = resolved_persona_id or sandbox_meta.get("persona_id")
        resolved_workspace_id = resolved_workspace_id or sandbox_meta.get("workspace_id")
        resolved_workspace_group_id = resolved_workspace_group_id or sandbox_meta.get("workspace_group_id")
        resolved_scope_snapshot_id = resolved_scope_snapshot_id or sandbox_meta.get("scope_snapshot_id")
        resolved_sandbox_session_id = sandbox_meta.get("sandbox_session_id")
        resolved_sandbox_run_id = sandbox_meta.get("sandbox_run_id")

    # Resolve model from agent registry for cost tracking
    resolved_model: str | None = None
    try:
        from tldw_Server_API.app.core.Agent_Client_Protocol.agent_registry import get_agent_registry
        _reg = get_agent_registry()
        _agent_entry = _reg.get_entry(resolved_agent_type or "custom")
        if _agent_entry is not None:
            resolved_model = _agent_entry.model or _agent_entry.mcp_llm_model
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        pass

    # Persist session metadata and emit SSE event
    persisted_record = None
    try:
        store = await get_acp_session_store()
        persisted_record = await store.register_session(
            session_id=session_id,
            user_id=int(user.id),
            agent_type=resolved_agent_type or "custom",
            name=session_name,
            cwd=payload.cwd,
            tags=payload.tags,
            mcp_servers=mcp_servers_dicts,
            persona_id=resolved_persona_id,
            workspace_id=resolved_workspace_id,
            workspace_group_id=resolved_workspace_group_id,
            scope_snapshot_id=resolved_scope_snapshot_id,
            sandbox_session_id=resolved_sandbox_session_id,
            sandbox_run_id=resolved_sandbox_run_id,
            model=resolved_model,
        )
        if persisted_record is not None:
            try:
                persisted_record = await _build_initial_runtime_policy_snapshot(
                    session_store=store,
                    session_record=persisted_record,
                    user_id=int(user.id),
                    runtime_policy_service=runtime_policy_service,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to build initial ACP runtime policy snapshot for {}: {}",
                    session_id,
                    exc,
                )
                persisted_record = await store.update_policy_snapshot_state(
                    session_id,
                    policy_snapshot_version=None,
                    policy_snapshot_fingerprint=None,
                    policy_snapshot_refreshed_at=None,
                    policy_summary=None,
                    policy_provenance_summary=None,
                    policy_refresh_error=str(exc),
                )
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        logger.warning("Failed to persist ACP session metadata for {}", session_id)
    try:
        from tldw_Server_API.app.api.v1.endpoints.admin.admin_events_stream import emit_admin_event
        await emit_admin_event("acp_session_created", {
            "session_id": session_id,
            "user_id": int(user.id),
            "agent_type": resolved_agent_type or "custom",
            "name": session_name,
        }, category="acp")
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        pass
    _acp_record_audit_event(
        action="session_created",
        user_id=int(user.id),
        session_id=session_id,
        metadata={
            "agent_type": resolved_agent_type or "custom",
            "mcp_server_count": len(mcp_servers_dicts or []),
            "persona_id": resolved_persona_id,
            "workspace_id": resolved_workspace_id,
            "workspace_group_id": resolved_workspace_group_id,
            "scope_snapshot_id": resolved_scope_snapshot_id,
            "policy_snapshot_version": getattr(persisted_record, "policy_snapshot_version", None),
            "policy_snapshot_fingerprint": getattr(persisted_record, "policy_snapshot_fingerprint", None),
            "policy_refresh_failed": bool(getattr(persisted_record, "policy_refresh_error", None)),
        },
    )

    return ACPSessionNewResponse(
        session_id=session_id,
        name=session_name,
        agent_type=resolved_agent_type,
        agent_capabilities=client.agent_capabilities,
        sandbox_session_id=resolved_sandbox_session_id,
        sandbox_run_id=resolved_sandbox_run_id,
        ssh_ws_url=(sandbox_meta or {}).get("ssh_ws_url") if sandbox_meta else None,
        ssh_user=(sandbox_meta or {}).get("ssh_user") if sandbox_meta else None,
        persona_id=resolved_persona_id,
        workspace_id=resolved_workspace_id,
        workspace_group_id=resolved_workspace_group_id,
        scope_snapshot_id=resolved_scope_snapshot_id,
        policy_snapshot_version=getattr(persisted_record, "policy_snapshot_version", None),
        policy_snapshot_fingerprint=getattr(persisted_record, "policy_snapshot_fingerprint", None),
        policy_snapshot_refreshed_at=getattr(persisted_record, "policy_snapshot_refreshed_at", None),
        policy_summary=getattr(persisted_record, "policy_summary", None),
        policy_provenance_summary=getattr(persisted_record, "policy_provenance_summary", None),
        policy_refresh_error=getattr(persisted_record, "policy_refresh_error", None),
    )


@router.post(
    "/sessions/prompt",
    response_model=ACPSessionPromptResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.manage"))],
)
async def acp_session_prompt(
    payload: ACPSessionPromptRequest,
    user: User = Depends(get_request_user),
) -> ACPSessionPromptResponse:
    linked_ctx = await _get_linked_session_context_http(payload.session_id)
    if linked_ctx is not None:
        from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError

        linked_store, linked_rec = linked_ctx
        if int(linked_rec.user_id) != int(user.id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")
        hold = _check_linked_dispatch_hold(payload.session_id)
        if hold is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "code": "dispatch_held",
                    "message": hold.get("reason") or "Session dispatches are currently held",
                },
            )
        _acp_enforce_control_rate_limit(user_id=int(user.id), action="prompt")
        try:
            idem_key = _validate_linked_key_shape(payload.idempotency_key)
            linked_gen = _resolve_linked_generation(
                payload.generation,
                getattr(linked_rec, "linked_generation", None),
            )
        except LinkedACPError as exc:
            _raise_linked_http_error(exc.code)
        linked_svc = get_acp_linked_session_service()
        if linked_svc is None:
            _raise_linked_http_error("runtime_unavailable")
        try:
            receipt = await linked_svc.prompt(  # type: ignore[union-attr]  # guarded by None check above
                int(user.id),
                payload.session_id,
                linked_gen,
                idem_key,
                payload.prompt,
            )
        except PermissionError:
            _raise_linked_http_error("permission_denied")
        except LinkedACPError as exc:
            _raise_linked_http_error(exc.code)
        raw_result: dict[str, Any] = {
            "receipt_id": receipt.receipt_id,
            "turn_id": receipt.turn_id,
            "receipt_state": receipt.state,
            "generation": receipt.generation,
        }
        refresher = getattr(linked_store, "get_session_metadata", None)
        if callable(refresher):
            with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
                post_rec = await refresher(payload.session_id)
                if post_rec is not None and getattr(post_rec, "budget_exhausted", False):
                    raw_result["budget_exhausted"] = True
                    raw_result["cleanup_pending"] = getattr(post_rec, "status", "active") != "closed"
        return ACPSessionPromptResponse(
            stop_reason=receipt.state,
            raw_result=raw_result,
            attempt_id=receipt.turn_id,
            generation=receipt.generation,
            receipt_id=receipt.receipt_id,
            turn_id=receipt.turn_id,
            receipt_state=receipt.state,
        )

    await _enforce_acp_prompt_guards(session_id=payload.session_id, user_id=int(user.id))
    resolved_attempt_id = payload.attempt_id or f"att_{uuid.uuid4().hex[:16]}"
    try:
        client = await get_runner_client()
        result, turn_usage = await _execute_acp_prompt(
            client=client,
            session_id=payload.session_id,
            prompt=payload.prompt,
            user_id=int(user.id),
            attempt_id=resolved_attempt_id,
            command_id=payload.command_id,
        )
    except ACPGovernanceDeniedError as exc:
        logger.warning("ACP session/prompt blocked by governance for user {}: {}", user.id, exc)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=_governance_blocked_detail(
                getattr(exc, "governance", None),
                message=str(exc) or "Prompt blocked by governance policy",
            ),
        ) from exc
    except HTTPException:
        raise
    except ACPResponseError as exc:
        if "already active" in str(exc).lower():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "code": "prompt_busy",
                    "message": "A prompt is already active for this session",
                },
            ) from exc
        logger.error("ACP session/prompt failed for user {}", user.id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="ACP prompt failed",
        ) from exc
    return ACPSessionPromptResponse(
        stop_reason=result.get("stopReason"),
        raw_result=result,
        usage=turn_usage,
        attempt_id=resolved_attempt_id,
    )


@router.post(
    "/sessions/cancel",
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.manage"))],
)
async def acp_session_cancel(
    payload: ACPSessionCancelRequest,
    user: User = Depends(get_request_user),
) -> dict:
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="cancel")
    linked_ctx = await _get_linked_session_context_http(payload.session_id)
    if linked_ctx is not None:
        from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
            LinkedACPError,
            can_release_runtime_slot,
        )

        _, linked_rec = linked_ctx
        if int(linked_rec.user_id) != int(user.id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")
        try:
            linked_gen = _resolve_linked_generation(
                payload.generation,
                getattr(linked_rec, "linked_generation", None),
            )
        except LinkedACPError as exc:
            _raise_linked_http_error(exc.code)
        linked_svc = get_acp_linked_session_service()
        if linked_svc is None:
            _raise_linked_http_error("runtime_unavailable")
        try:
            evidence = await linked_svc.cancel(int(user.id), payload.session_id, linked_gen, reason="user_cancel")  # type: ignore[union-attr]  # guarded by None check above
        except PermissionError:
            _raise_linked_http_error("permission_denied")
        except LinkedACPError as exc:
            _raise_linked_http_error(exc.code)
        _acp_record_audit_event(action="cancel", user_id=int(user.id), session_id=payload.session_id)
        return {
            "status": "ok" if can_release_runtime_slot(evidence) else "cleanup_pending",
            "cancelled": True,
            "runtime_stopped": evidence.runtime_stopped,
            "resources_destroyed": evidence.resources_destroyed,
            "operation_id": evidence.operation_id,
        }

    try:
        client = await _authorized_runner(get_runner_client, session_id=payload.session_id, user_id=int(user.id))
        cancel_sig = inspect.signature(client.cancel)
        cancel_kwargs: dict[str, Any] = {}
        if "attempt_id" in cancel_sig.parameters and payload.attempt_id is not None:
            cancel_kwargs["attempt_id"] = payload.attempt_id
        if "generation" in cancel_sig.parameters and payload.generation is not None:
            cancel_kwargs["generation"] = payload.generation
        cancelled = await client.cancel(payload.session_id, **cancel_kwargs)
    except ACPResponseError as exc:
        logger.error("ACP session/cancel failed for user {}", user.id)
        _acp_record_audit_event(
            action="cancel_failed",
            user_id=int(user.id),
            session_id=payload.session_id,
            metadata={"reason_code": "failed_runtime", "message": str(exc)},
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="ACP session cancel failed",
        ) from exc
    _acp_record_audit_event(
        action="cancel",
        user_id=int(user.id),
        session_id=payload.session_id,
    )
    return {"status": "ok", "cancelled": bool(cancelled) if cancelled is not None else True}


@router.post(
    "/sessions/{session_id}/permissions/{request_id}/decision",
    response_model=ACPPermissionDecisionResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.manage"))],
)
async def acp_session_permission_decision(
    session_id: str,
    request_id: str,
    payload: ACPPermissionDecisionRequest,
    user: User = Depends(get_request_user),
) -> ACPPermissionDecisionResponse:
    """Resolve a parked ACP permission decision over REST (D5 parity with WS)."""
    linked_ctx = await _get_linked_session_context_http(session_id)
    if linked_ctx is not None:
        from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError

        _, linked_rec = linked_ctx
        if int(linked_rec.user_id) != int(user.id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")
        try:
            linked_gen = _resolve_linked_generation(
                payload.generation,
                getattr(linked_rec, "linked_generation", None),
            )
        except LinkedACPError as exc:
            _raise_linked_http_error(exc.code)
        linked_svc = get_acp_linked_session_service()
        if linked_svc is None:
            _raise_linked_http_error("runtime_unavailable")
        try:
            result = await linked_svc.respond_to_permission(  # type: ignore[union-attr]  # guarded by None check above
                int(user.id),
                session_id,
                linked_gen,
                request_id,
                approved=bool(payload.approved),
                scope=payload.scope,
                batch_approve_tier=payload.batch_approve_tier,
            )
        except PermissionError:
            _raise_linked_http_error("permission_denied")
        except LinkedACPError as exc:
            _raise_linked_http_error(exc.code)
        return ACPPermissionDecisionResponse(
            resolved=bool(result.get("resolved", True)) if isinstance(result, dict) else True,
            request_id=request_id,
            session_id=session_id,
            approved=bool(payload.approved),
            scope=payload.scope or "once",
        )

    client = await _authorized_runner(get_runner_client, session_id=session_id, user_id=int(user.id))

    respond_sig = inspect.signature(client.respond_to_permission)
    respond_kwargs: dict[str, Any] = {}
    if "scope" in respond_sig.parameters and payload.scope is not None:
        respond_kwargs["scope"] = payload.scope
    if "attempt_id" in respond_sig.parameters and payload.attempt_id is not None:
        respond_kwargs["attempt_id"] = payload.attempt_id
    if "generation" in respond_sig.parameters and payload.generation is not None:
        respond_kwargs["generation"] = payload.generation

    resolved = await client.respond_to_permission(
        session_id,
        request_id,
        payload.approved,
        payload.batch_approve_tier,
        **respond_kwargs,
    )
    if not resolved:
        pending_cards = (
            client.list_pending_permissions_snapshot(session_id)
            if callable(getattr(client, "list_pending_permissions_snapshot", None))
            else []
        )
        if any(card.get("request_id") == request_id for card in pending_cards):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={"code": "attempt_stale", "message": "Decision attempt_id/generation did not match active attempt"},
            )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "permission_not_found", "message": f"Permission request {request_id} not found"},
        )

    _acp_record_audit_event(
        action="permission_response",
        user_id=int(user.id),
        session_id=session_id,
        metadata={
            "request_id": request_id,
            "approved": bool(payload.approved),
            "scope": payload.scope or "once",
            "batch_approve_tier": payload.batch_approve_tier,
        },
    )
    return ACPPermissionDecisionResponse(
        resolved=True,
        request_id=request_id,
        session_id=session_id,
        approved=bool(payload.approved),
        scope=payload.scope or "once",
    )


@router.post(
    "/sessions/{session_id}/permissions/revoke",
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.manage"))],
)
async def acp_session_permission_revoke(
    session_id: str,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Revoke in-session exact-input and batch-tier permission grants (A07)."""
    client = await _authorized_runner(get_runner_client, session_id=session_id, user_id=int(user.id))
    revoker = getattr(client, "revoke_session_grants", None)
    counts = revoker(session_id) if callable(revoker) else {"revoked_tiers": 0, "revoked_exact_grants": 0}
    _acp_record_audit_event(
        action="permission_revoked",
        user_id=int(user.id),
        session_id=session_id,
        metadata=counts,
    )
    return {"status": "ok", "session_id": session_id, **counts}


@router.post(
    "/sessions/{session_id}/ask-user/{request_id}",
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.manage"))],
)
async def acp_session_ask_user_answer(
    session_id: str,
    request_id: str,
    payload: ACPAskUserAnswerRequest,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Answer or cancel a structured Ask-User card over REST (A06)."""
    linked_ctx = await _get_linked_session_context_http(session_id)
    if linked_ctx is not None:
        _, linked_rec = linked_ctx
        if int(linked_rec.user_id) != int(user.id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")
        _raise_linked_http_error("unsupported_owner_command")
    await _authorized_runner(get_runner_client, session_id=session_id, user_id=int(user.id))
    from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import (
        get_acp_interactive_control_hub,
    )

    ok, err_code = get_acp_interactive_control_hub().answer_ask_user(
        session_id=session_id,
        request_id=request_id,
        selected_option_ids=payload.selected_option_ids,
        free_text=payload.free_text,
        cancelled=payload.cancelled,
        attempt_id=payload.attempt_id,
        generation=payload.generation,
    )
    if not ok:
        if err_code in {"attempt_stale", "ask_user_expired"}:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail={"code": err_code})
        if err_code in {"explicit_answer_required", "invalid_option_id", "single_select_only", "free_text_not_allowed"}:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"code": err_code})
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail={"code": err_code or "ask_user_not_found"})
    return {"status": "ok", "request_id": request_id, "session_id": session_id, "cancelled": payload.cancelled}


async def _dispatch_session_control_directive(
    client: Any,
    session_id: str,
    directive: Any,
) -> dict[str, Any]:
    """Forward steer/redirect directives to the live ACP runner when supported and mark consumed."""
    forwarder = getattr(client, "forward_session_control", None)
    if not callable(forwarder):
        return {"forwarded": False, "delivery": "queued_for_next_turn"}
    try:
        res = await forwarder(
            session_id,
            mode=str(getattr(directive, "mode", "steer")),
            content=str(getattr(directive, "content", "")),
            attempt_id=getattr(directive, "attempt_id", None),
            generation=int(getattr(directive, "generation", 0) or 0),
            command_id=getattr(directive, "command_id", None),
        )
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning("Failed to forward ACP control directive for session {}: {}", session_id, exc)
        return {"forwarded": False, "delivery": "queued_for_next_turn"}
    if isinstance(res, dict) and res.get("forwarded"):
        directive.consumed = True
    return res if isinstance(res, dict) else {"forwarded": False, "delivery": "queued_for_next_turn"}


@router.post(
    "/sessions/{session_id}/steer",
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.manage"))],
)
async def acp_session_steer(
    session_id: str,
    payload: ACPSteerDirectiveRequest,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Queue or live-forward a safe-boundary steering directive for the active run (A09; never satisfies approval)."""
    linked_ctx = await _get_linked_session_context_http(session_id)
    if linked_ctx is not None:
        _, linked_rec = linked_ctx
        if int(linked_rec.user_id) != int(user.id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")
        _raise_linked_http_error("unsupported_owner_command")
    client = await _authorized_runner(get_runner_client, session_id=session_id, user_id=int(user.id))
    from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import (
        get_acp_interactive_control_hub,
    )

    try:
        directive = get_acp_interactive_control_hub().record_directive(
            session_id=session_id,
            mode="steer",
            content=payload.content,
            attempt_id=payload.attempt_id,
            generation=int(payload.generation or 0),
            command_id=payload.command_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"code": "invalid_steer", "message": str(exc)}) from exc
    forward_info = await _dispatch_session_control_directive(client, session_id, directive)
    return {"status": "accepted", "directive": directive.to_dict(), **forward_info}


@router.post(
    "/sessions/{session_id}/redirect",
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.manage"))],
)
async def acp_session_redirect(
    session_id: str,
    payload: ACPSteerDirectiveRequest,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Record and live-forward an interrupting redirect directive preserving completed tools (A09)."""
    linked_ctx = await _get_linked_session_context_http(session_id)
    if linked_ctx is not None:
        _, linked_rec = linked_ctx
        if int(linked_rec.user_id) != int(user.id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")
        _raise_linked_http_error("unsupported_owner_command")
    client = await _authorized_runner(get_runner_client, session_id=session_id, user_id=int(user.id))
    from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import (
        get_acp_interactive_control_hub,
    )

    try:
        directive = get_acp_interactive_control_hub().record_directive(
            session_id=session_id,
            mode="redirect",
            content=payload.content,
            attempt_id=payload.attempt_id,
            generation=int(payload.generation or 0),
            command_id=payload.command_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"code": "invalid_redirect", "message": str(exc)}) from exc
    forward_info = await _dispatch_session_control_directive(client, session_id, directive)
    return {"status": "accepted", "directive": directive.to_dict(), **forward_info}


@router.post(
    "/sessions/{session_id}/dispatch-hold",
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.manage"))],
)
async def acp_session_dispatch_hold(
    session_id: str,
    payload: ACPDispatchHoldRequest,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Toggle emergency dispatch hold without describing in-flight work as cancelled (A10)."""
    client, hub = await _authorized_controls(get_runner_client, session_id=session_id, user_id=int(user.id))
    state = hub.set_dispatch_hold(
        session_id,
        held=payload.held,
        reason=payload.reason,
    )
    if hasattr(client, "_broadcast_to_session"):
        with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
            await client._broadcast_to_session(session_id, state)
    return state


@router.get(
    "/sessions/{session_id}/plan",
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.read"))],
)
async def acp_session_get_plan(
    session_id: str,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    _, hub = await _authorized_controls(get_runner_client, session_id=session_id, user_id=int(user.id))
    store = await get_acp_session_store()
    await _enforce_linked_content_access(
        int(user.id),
        session_id,
        store=store,
        allow_metadata_on_expired=False,
    )
    plan = hub.get_plan(session_id)
    return plan or {"type": "plan_update", "session_id": session_id, "tasks": []}


@router.post(
    "/sessions/{session_id}/plan",
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.manage"))],
)
async def acp_session_set_plan(
    session_id: str,
    payload: ACPPlanUpdateRequest,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    client, hub = await _authorized_controls(get_runner_client, session_id=session_id, user_id=int(user.id))
    store = await get_acp_session_store()
    await _enforce_linked_content_access(
        int(user.id),
        session_id,
        store=store,
        allow_metadata_on_expired=False,
    )
    snap = hub.update_plan(
        session_id,
        tasks=payload.tasks,
        attempt_id=payload.attempt_id,
        generation=int(payload.generation or 0),
    )
    if hasattr(client, "_broadcast_to_session"):
        with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
            await client._broadcast_to_session(session_id, snap)
    return snap


@router.get(
    "/sessions/{session_id}/prompt-operations/{key}",
    response_model=ACPPromptOperationStatusResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.read"))],
)
async def acp_session_prompt_operation_status(
    session_id: str,
    key: str,
    generation: int = Query(..., ge=1, description="Exact linked session generation bound to the prompt operation"),
    user: User = Depends(get_request_user),
) -> ACPPromptOperationStatusResponse:
    """Return a sanitized, owner-authorized prompt operation receipt without dispatching or rebinding."""
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError

    linked_svc = get_acp_linked_session_service()
    if linked_svc is None:
        _raise_linked_http_error("runtime_unavailable")
    try:
        receipt = await linked_svc.get_prompt_receipt(  # type: ignore[union-attr]  # guarded by None check above
            int(user.id),
            session_id,
            generation,
            key,
        )
    except PermissionError:
        _raise_linked_http_error("permission_denied")
    except LinkedACPError as exc:
        _raise_linked_http_error(exc.code)
    if receipt is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "operation_not_found", "message": "operation_not_found"},
        )
    error_code = "recovery_required" if receipt.state == "recovery_required" else None
    return ACPPromptOperationStatusResponse(
        operation_id=receipt.receipt_id,
        session_id=receipt.session_id or session_id,
        generation=receipt.generation,
        state=receipt.state,
        turn_id=receipt.turn_id,
        error_code=error_code,
        runtime_state=receipt.runtime_state,
        updated_at=receipt.updated_at,
    )


@router.get(
    "/sessions/{session_id}/capabilities-preview",
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.read"))],
)
async def acp_session_capabilities_preview(
    session_id: str,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Return admitted capabilities, supported MCP transports (HTTP/SSE), and dispatch hold status (A11)."""
    client, hub = await _authorized_controls(get_runner_client, session_id=session_id, user_id=int(user.id))
    return {
        "session_id": session_id,
        "agent_capabilities": dict(getattr(client, "agent_capabilities", {}) or {}),
        "supported_mcp_transports": ["http", "sse"],
        "supports_session_load": False,
        "dispatch_hold": hub.is_dispatch_held(session_id),
        "active_attempt": (
            client.get_active_attempt_snapshot(session_id)
            if callable(getattr(client, "get_active_attempt_snapshot", None))
            else None
        ),
    }


@router.post(
    "/sessions/close",
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.manage"))],
)
async def acp_session_close(
    payload: ACPSessionCloseRequest,
    user: User = Depends(get_request_user),
) -> dict:
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="close")
    linked_ctx = await _get_linked_session_context_http(payload.session_id)
    if linked_ctx is not None:
        from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
            LinkedACPError,
            can_release_runtime_slot,
        )
        from tldw_Server_API.app.services.acp_linked_session_service import _bounded_key

        _, linked_rec = linked_ctx
        if int(linked_rec.user_id) != int(user.id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")
        try:
            linked_gen = _resolve_linked_generation(
                payload.generation,
                getattr(linked_rec, "linked_generation", None),
            )
        except LinkedACPError as exc:
            _raise_linked_http_error(exc.code)
        actual_gen = getattr(linked_rec, "linked_generation", None)
        if type(actual_gen) is int and linked_gen != actual_gen:
            _raise_linked_http_error("stale_branch_generation")
        linked_svc = get_acp_linked_session_service()
        if linked_svc is None:
            _raise_linked_http_error("runtime_unavailable")
        close_reason = payload.reason or "user_close"
        op_id = payload.operation_id or _bounded_key("stop", payload.session_id, f"g{linked_gen}")
        _acp_mark_reconciliation(
            session_id=payload.session_id,
            status_value="teardown_started",
            reason_code="teardown_requested",
        )
        try:
            evidence = await linked_svc.stop(  # type: ignore[union-attr]  # guarded by None check above
                int(user.id),
                payload.session_id,
                linked_gen,
                op_id,
                close_reason,
            )
            stopped = can_release_runtime_slot(evidence)
        except PermissionError:
            _acp_mark_reconciliation(
                session_id=payload.session_id,
                status_value="teardown_failed",
                reason_code="authz_error",
                error="permission_denied",
            )
            _raise_linked_http_error("permission_denied")
        except LinkedACPError as exc:
            _acp_mark_reconciliation(
                session_id=payload.session_id,
                status_value="teardown_failed",
                reason_code="failed_runtime",
                error=exc.code,
            )
            _raise_linked_http_error(exc.code)
        if not stopped:
            _acp_mark_reconciliation(
                session_id=payload.session_id,
                status_value="teardown_failed",
                reason_code="failed_runtime",
                error="cleanup_pending",
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"code": "cleanup_pending", "message": "Linked session teardown not yet verified"},
            )
        _acp_mark_reconciliation(
            session_id=payload.session_id,
            status_value="teardown_completed",
            reason_code="success",
        )
        _acp_record_audit_event(action="close", user_id=int(user.id), session_id=payload.session_id)
        return {"status": "ok"}

    _acp_mark_reconciliation(
        session_id=payload.session_id,
        status_value="teardown_started",
        reason_code="teardown_requested",
    )
    try:
        client = await _authorized_runner(get_runner_client, session_id=payload.session_id, user_id=int(user.id))
        await client.close_session(payload.session_id)
    except ACPResponseError as exc:
        logger.error("ACP session/close failed for user {}", user.id)
        _acp_mark_reconciliation(
            session_id=payload.session_id,
            status_value="teardown_failed",
            reason_code="failed_runtime",
            error=str(exc),
        )
        _acp_record_audit_event(
            action="close_failed",
            user_id=int(user.id),
            session_id=payload.session_id,
            metadata={"reason_code": "failed_runtime", "message": str(exc)},
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="ACP session close failed",
        ) from exc
    # Mark session as closed in store and emit SSE event
    try:
        store = await get_acp_session_store()
        await store.close_session(payload.session_id)
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        pass
    try:
        from tldw_Server_API.app.api.v1.endpoints.admin.admin_events_stream import emit_admin_event
        await emit_admin_event("acp_session_closed", {
            "session_id": payload.session_id,
            "user_id": int(user.id),
        }, category="acp")
    except _ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        pass
    _acp_mark_reconciliation(
        session_id=payload.session_id,
        status_value="teardown_completed",
        reason_code="success",
    )
    _acp_record_audit_event(
        action="close",
        user_id=int(user.id),
        session_id=payload.session_id,
    )
    return {"status": "ok"}


@router.post(
    "/sessions/{session_id}/teardown",
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.manage"))],
)
async def acp_session_teardown(
    session_id: str,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="teardown")
    linked_ctx = await _get_linked_session_context_http(session_id)
    if linked_ctx is not None:
        from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
            LinkedACPError,
            can_release_runtime_slot,
        )
        from tldw_Server_API.app.services.acp_linked_session_service import _bounded_key

        _, linked_rec = linked_ctx
        if int(linked_rec.user_id) != int(user.id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")
        try:
            linked_gen = _resolve_linked_generation(
                None,
                getattr(linked_rec, "linked_generation", None),
            )
        except LinkedACPError as exc:
            _raise_linked_http_error(exc.code)
        linked_svc = get_acp_linked_session_service()
        if linked_svc is None:
            _raise_linked_http_error("runtime_unavailable")
        op_id = _bounded_key("stop", session_id, f"g{linked_gen}")
        _acp_mark_reconciliation(
            session_id=session_id,
            status_value="teardown_started",
            reason_code="teardown_requested",
        )
        try:
            evidence = await linked_svc.stop(  # type: ignore[union-attr]  # guarded by None check above
                int(user.id),
                session_id,
                linked_gen,
                op_id,
                "user_teardown",
            )
            stopped = can_release_runtime_slot(evidence)
        except PermissionError:
            _acp_mark_reconciliation(
                session_id=session_id,
                status_value="teardown_failed",
                reason_code="authz_error",
                error="permission_denied",
            )
            _raise_linked_http_error("permission_denied")
        except LinkedACPError as exc:
            record = _acp_mark_reconciliation(
                session_id=session_id,
                status_value="teardown_failed",
                reason_code="failed_runtime",
                error=exc.code,
            )
            _raise_linked_http_error(exc.code)
        if not stopped:
            record = _acp_mark_reconciliation(
                session_id=session_id,
                status_value="teardown_failed",
                reason_code="failed_runtime",
                error="cleanup_pending",
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={"code": "cleanup_pending", "message": "Linked session teardown not yet verified", "reconciliation": record},
            )
        record = _acp_mark_reconciliation(
            session_id=session_id,
            status_value="teardown_completed",
            reason_code="success",
        )
        _acp_record_audit_event(action="teardown", user_id=int(user.id), session_id=session_id)
        return {"status": "ok", "reconciliation": record}

    client = await _authorized_runner(get_runner_client, session_id=session_id, user_id=int(user.id))
    _acp_mark_reconciliation(
        session_id=session_id,
        status_value="teardown_started",
        reason_code="teardown_requested",
    )
    try:
        await client.close_session(session_id)
    except ACPResponseError as exc:
        record = _acp_mark_reconciliation(
            session_id=session_id,
            status_value="teardown_failed",
            reason_code="failed_runtime",
            error="ACP session teardown failed",
        )
        _acp_record_audit_event(
            action="teardown_failed",
            user_id=int(user.id),
            session_id=session_id,
            metadata={"reason_code": "failed_runtime", "message": str(exc)},
        )
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=record) from exc

    with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
        store = await get_acp_session_store()
        await store.close_session(session_id)
    record = _acp_mark_reconciliation(
        session_id=session_id,
        status_value="teardown_completed",
        reason_code="success",
    )
    _acp_record_audit_event(
        action="teardown",
        user_id=int(user.id),
        session_id=session_id,
    )
    return {"status": "ok", "reconciliation": record}


@router.get(
    "/sessions/{session_id}/reconciliation",
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.read"))],
)
async def acp_session_reconciliation(
    session_id: str,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="reconciliation")
    await _require_persisted_session_access(session_id=session_id, user_id=int(user.id))
    _acp_record_audit_event(
        action="reconciliation_query",
        user_id=int(user.id),
        session_id=session_id,
    )
    return {"session_id": session_id, "reconciliation": _acp_get_reconciliation(session_id)}


@router.post(
    "/sessions/{session_id}/reconcile",
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.manage"))],
)
async def acp_session_reconcile(
    session_id: str,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="reconcile")
    linked_ctx = await _get_linked_session_context_http(session_id)
    if linked_ctx is not None:
        from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError

        _, linked_rec = linked_ctx
        if int(linked_rec.user_id) != int(user.id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")
        linked_svc = get_acp_linked_session_service()
        linked_gen = getattr(linked_rec, "linked_generation", None)
        if linked_svc is None or type(linked_gen) is not int or linked_gen < 1:
            _raise_linked_http_error("runtime_unavailable")
        try:
            receipt = await linked_svc.reconcile_session(int(user.id), session_id, linked_gen)  # type: ignore[union-attr, arg-type]  # guarded by checks above
        except PermissionError:
            _raise_linked_http_error("permission_denied")
        except LinkedACPError as exc:
            _raise_linked_http_error(exc.code)
        return {
            "status": "ok" if receipt.state == "completed" else receipt.state,
            "receipt_id": receipt.receipt_id,
            "receipt_state": receipt.state,
            "runtime_state": receipt.runtime_state,
        }

    client = await _authorized_runner(get_runner_client, session_id=session_id, user_id=int(user.id))
    current = _acp_get_reconciliation(session_id)
    if str(current.get("status")) in {"teardown_completed", "reconciled"}:
        _acp_record_audit_event(
            action="reconcile_noop",
            user_id=int(user.id),
            session_id=session_id,
        )
        return {"status": "ok", "reconciliation": current}
    try:
        await client.close_session(session_id)
    except ACPResponseError as exc:
        updated = _acp_mark_reconciliation(
            session_id=session_id,
            status_value="reconcile_failed",
            reason_code="failed_runtime",
            error="ACP session reconcile failed",
        )
        _acp_record_audit_event(
            action="reconcile_failed",
            user_id=int(user.id),
            session_id=session_id,
            metadata={"reason_code": "failed_runtime", "message": str(exc)},
        )
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=updated) from exc

    with contextlib.suppress(*_ACP_ENDPOINT_NONCRITICAL_EXCEPTIONS):
        store = await get_acp_session_store()
        await store.close_session(session_id)
    updated = _acp_mark_reconciliation(
        session_id=session_id,
        status_value="reconciled",
        reason_code="success",
    )
    _acp_record_audit_event(
        action="reconcile",
        user_id=int(user.id),
        session_id=session_id,
    )
    return {"status": "ok", "reconciliation": updated}


@router.get(
    "/sessions/{session_id}/updates",
    response_model=ACPSessionUpdatesResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.read"))],
)
async def acp_session_updates(
    session_id: str,
    limit: int | None = Query(default=100, ge=1, le=1000),
    user: User = Depends(get_request_user),
) -> ACPSessionUpdatesResponse:
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="updates")
    client = await _authorized_runner(get_runner_client, session_id=session_id, user_id=int(user.id))
    store = await get_acp_session_store()
    await _enforce_linked_content_access(
        int(user.id),
        session_id,
        store=store,
        allow_metadata_on_expired=False,
    )
    updates = client.pop_updates(session_id, limit=limit or 100)
    _acp_record_audit_event(
        action="updates_query",
        user_id=int(user.id),
        session_id=session_id,
        metadata={"limit": int(limit or 100)},
    )
    return ACPSessionUpdatesResponse(updates=updates)


# -----------------------------------------------------------------------------
# Session Listing & Detail Endpoints
# -----------------------------------------------------------------------------


@router.get(
    "/sessions",
    response_model=ACPSessionListResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.read"))],
)
async def acp_list_sessions(
    status_filter: str | None = Query(default=None, alias="status"),
    agent_type: str | None = Query(default=None),
    workspace_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    user: User = Depends(get_request_user),
) -> ACPSessionListResponse:
    """List ACP sessions for the authenticated user."""
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="list_sessions")
    store = await get_acp_session_store()
    records, total = await store.list_sessions(
        user_id=int(user.id),
        status=status_filter,
        agent_type=agent_type,
        workspace_id=workspace_id,
        limit=limit,
        offset=offset,
    )
    sessions = []
    for rec in records:
        runtime_available, has_websocket = await _session_runtime_presence(session_id=rec.session_id, user_id=int(user.id))
        info = rec.to_info_dict(
            has_websocket=has_websocket,
        )
        info["runtime_available"] = runtime_available
        info["workspace_context"] = _build_acp_workspace_context(rec)
        sessions.append(ACPSessionInfo(**info))
    return ACPSessionListResponse(
        sessions=sessions,
        total=total,
        pagination=build_offset_pagination_meta(
            total=total,
            offset=offset,
            limit=limit,
            count=len(sessions),
        ),
    )


@router.get(
    "/sessions/{session_id}/detail",
    response_model=ACPSessionDetailResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.read"))],
)
async def acp_session_detail(
    session_id: str,
    redacted: bool = Query(
        default=False,
        description="Return a support-safe redacted transcript view",
    ),
    user: User = Depends(get_request_user),
) -> ACPSessionDetailResponse:
    """Get detailed information about an ACP session."""
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="session_detail")
    store, rec_meta = await _require_persisted_session_access(
        session_id=session_id, user_id=int(user.id), include_messages=False,
    )
    is_linked_expired = await _enforce_linked_content_access(
        int(user.id),
        session_id,
        store=store,
        allow_metadata_on_expired=True,
    )
    if is_linked_expired:
        refreshed = await store.get_session_metadata(session_id)
        rec = refreshed if (refreshed is not None and refreshed.user_id == int(user.id)) else rec_meta
        rec.messages = []
        rec.linked_history_status = "expired"
    else:
        loaded = await store.get_session(session_id)
        if loaded is None or loaded.user_id != int(user.id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")
        rec = loaded
        if rec.linked_history_status == "expired":
            is_linked_expired = True
            await _try_stop_expired_linked_session(store, session_id)
            refreshed = await store.get_session_metadata(session_id)
            if refreshed is not None and refreshed.user_id == int(user.id):
                rec = refreshed
            rec.messages = []
            rec.linked_history_status = "expired"
    runtime_available, has_websocket = await _session_runtime_presence(session_id=session_id, user_id=int(user.id))
    fork_lineage = await store.get_fork_lineage(session_id)
    detail = rec.to_detail_dict(
        has_websocket=has_websocket,
        fork_lineage=fork_lineage,
    )
    detail["runtime_available"] = runtime_available
    detail["workspace_context"] = _build_acp_workspace_context(rec)
    if is_linked_expired:
        detail["messages"] = []
        detail["linked_history_status"] = "expired"
    elif redacted:
        detail["messages"] = _redact_acp_messages(detail.get("messages") or [])
        detail["cwd"] = _ACP_REDACTED_VALUE if detail.get("cwd") else detail.get("cwd")
    return ACPSessionDetailResponse(**detail)


@router.get(
    "/sessions/{session_id}/usage",
    response_model=ACPSessionUsageResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.read"))],
)
async def acp_session_usage(
    session_id: str,
    user: User = Depends(get_request_user),
) -> ACPSessionUsageResponse:
    """Get token usage for an ACP session."""
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="usage")
    _store, rec = await _require_persisted_session_access(session_id=session_id, user_id=int(user.id))
    _acp_record_audit_event(
        action="usage_query",
        user_id=int(user.id),
        session_id=session_id,
    )
    return ACPSessionUsageResponse(
        session_id=rec.session_id,
        user_id=rec.user_id,
        agent_type=rec.agent_type,
        usage=ACPTokenUsage(**rec.usage.to_dict()),
        message_count=rec.message_count,
        created_at=rec.created_at,
        last_activity_at=rec.last_activity_at,
    )


# -----------------------------------------------------------------------------
# Session Events & Artifacts Query
# -----------------------------------------------------------------------------


@router.get(
    "/sessions/{session_id}/events",
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.read"))],
)
async def acp_session_events(
    session_id: str,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    redacted: bool = Query(
        default=False,
        description="Return support-safe redacted event payloads",
    ),
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Query persisted ACP session events/messages."""
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="events")
    store, _meta = await _require_persisted_session_access(
        session_id=session_id, user_id=int(user.id), include_messages=False,
    )
    await _enforce_linked_content_access(
        int(user.id),
        session_id,
        store=store,
        allow_metadata_on_expired=False,
    )
    rec = await store.get_session(session_id)
    if rec is None or rec.user_id != int(user.id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")
    if rec.linked_history_status == "expired":
        await _try_stop_expired_linked_session(store, session_id)
        _raise_linked_http_error("history_expired")

    events: list[dict[str, Any]] = []
    for idx, msg in enumerate(getattr(rec, "messages", []) or []):
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        raw_reason = (
            content.get("reason_code") or content.get("error_type") or content.get("status")
            if isinstance(content, dict)
            else None
        )
        raw_error = (
            content.get("error") if isinstance(content, dict) else None
        ) or (
            content.get("message") if isinstance(content, dict) else None
        )
        data = _redact_acp_value(content, key="data") if redacted else content
        reason_code = _normalize_reason_code(raw_reason, raw_error) if isinstance(content, dict) else None
        if redacted and content is not None and not isinstance(content, dict):
            data = _ACP_REDACTED_VALUE
        event = {
            "index": idx,
            "event_type": "message",
            "role": msg.get("role"),
            "timestamp": msg.get("timestamp"),
            "data": data,
            "reason_code": reason_code,
        }
        events.append(event)

    total = len(events)
    sliced = events[offset:offset + limit]
    _acp_record_audit_event(
        action="events_query",
        user_id=int(user.id),
        session_id=session_id,
        metadata={"limit": int(limit), "offset": int(offset)},
    )
    pagination = build_offset_pagination_meta(
        total=total,
        limit=limit,
        offset=offset,
        count=len(sliced),
    )
    return {
        "session_id": session_id,
        "total": total,
        "limit": limit,
        "offset": offset,
        "pagination": pagination.model_dump(mode="json"),
        "has_more": pagination.has_more,
        "next_offset": pagination.next_offset,
        "events": sliced,
    }


# -----------------------------------------------------------------------------
# Session Events SSE Stream
# -----------------------------------------------------------------------------


@router.get(
    "/sessions/{session_id}/events/stream",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": "ACP session event stream.",
            "content": {"text/event-stream": {}},
        },
    },
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.read"))],
)
async def acp_session_events_stream(
    request: Request,
    session_id: str,
    last_event_id: int = Query(0, description="Replay events from this sequence number"),
    user: User = Depends(get_request_user),
) -> StreamingResponse:
    """Stream ACP session events as Server-Sent Events.

    Events are formatted as typed SSE frames with ``event: {kind}`` and
    ``data: {json}`` fields.  A heartbeat comment is sent every 15 seconds
    to keep the connection alive through proxies and load balancers.

    Use the *last_event_id* query parameter to replay buffered events from
    a given sequence number (e.g. for reconnection catch-up).
    """
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="events_stream")
    await _authorized_runner(get_runner_client, session_id=session_id, user_id=int(user.id))

    # Verify session exists in the store
    store = await get_acp_session_store()
    rec = await store.get_session_metadata(session_id)
    if not rec:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")

    is_macro_linked = await _is_macro_origin_session(store, session_id)
    before_emit = None
    if is_macro_linked:
        await _enforce_linked_content_access(
            int(user.id),
            session_id,
            store=store,
            allow_metadata_on_expired=False,
        )

        async def _recheck_linked_sse_emit() -> str | None:
            try:
                await _enforce_linked_content_access(
                    int(user.id),
                    session_id,
                    store=store,
                    allow_metadata_on_expired=False,
                )
                return None
            except HTTPException as exc:
                return _extract_linked_http_error_code(exc)
            except Exception:  # noqa: BLE001 - Fail closed without emitting linked content.
                return "runtime_unavailable"

        before_emit = _recheck_linked_sse_emit

    bus = get_or_create_session_event_bus(session_id)
    consumer = SSEConsumer(
        from_sequence=max(0, last_event_id),
        heartbeat_interval=15.0,
        before_emit=before_emit,
    )
    await consumer.start(bus)

    _acp_record_audit_event(
        action="events_stream_connect",
        user_id=int(user.id),
        session_id=session_id,
        metadata={"last_event_id": int(last_event_id), "consumer_id": consumer.consumer_id},
    )

    async def _event_generator():
        try:
            async for line in consumer.iter_sse_lines():
                if await request.is_disconnected():
                    break
                yield line
        except (asyncio.CancelledError, GeneratorExit):
            pass
        finally:
            await consumer.stop()

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/sessions/{session_id}/artifacts",
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.read"))],
)
async def acp_session_artifacts(
    session_id: str,
    redacted: bool = Query(
        default=False,
        description="Return support-safe redacted artifact payloads",
    ),
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Query artifacts emitted in ACP session messages."""
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="artifacts")
    store, _meta = await _require_persisted_session_access(
        session_id=session_id, user_id=int(user.id), include_messages=False,
    )
    await _enforce_linked_content_access(
        int(user.id),
        session_id,
        store=store,
        allow_metadata_on_expired=False,
    )
    rec = await store.get_session(session_id)
    if rec is None or rec.user_id != int(user.id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")
    if rec.linked_history_status == "expired":
        await _try_stop_expired_linked_session(store, session_id)
        _raise_linked_http_error("history_expired")

    artifacts: list[dict[str, Any]] = []
    for msg in getattr(rec, "messages", []) or []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, dict):
            continue
        listed = content.get("artifacts")
        if isinstance(listed, list):
            for artifact in listed:
                if isinstance(artifact, dict):
                    artifact_payload = dict(artifact)
                    artifacts.append(
                        _redact_acp_value(artifact_payload, key="artifact")
                        if redacted
                        else artifact_payload
                    )
        single = content.get("artifact")
        if isinstance(single, dict):
            single_payload = dict(single)
            artifacts.append(
                _redact_acp_value(single_payload, key="artifact")
                if redacted
                else single_payload
            )

    _acp_record_audit_event(
        action="artifacts_query",
        user_id=int(user.id),
        session_id=session_id,
    )
    return {
        "session_id": session_id,
        "total": len(artifacts),
        "artifacts": artifacts,
    }


@router.get(
    "/sessions/{session_id}/diagnostics",
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.read"))],
)
async def acp_session_diagnostics(
    session_id: str,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Return normalized, non-sensitive diagnostics for an ACP session."""
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="diagnostics")
    store, _meta = await _require_persisted_session_access(
        session_id=session_id, user_id=int(user.id), include_messages=False,
    )
    await _enforce_linked_content_access(
        int(user.id),
        session_id,
        store=store,
        allow_metadata_on_expired=False,
    )
    rec = await store.get_session(session_id)
    if rec is None or rec.user_id != int(user.id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")
    if rec.linked_history_status == "expired":
        await _try_stop_expired_linked_session(store, session_id)
        _raise_linked_http_error("history_expired")

    diagnostics = _extract_session_diagnostics(session_id, list(getattr(rec, "messages", []) or []))
    reconciliation = _acp_get_reconciliation(session_id)
    _acp_record_audit_event(
        action="diagnostics_query",
        user_id=int(user.id),
        session_id=session_id,
    )
    return {
        "session_id": session_id,
        "total": len(diagnostics),
        "diagnostics": diagnostics,
        "reconciliation": reconciliation,
        "workspace_context": _build_acp_workspace_context(rec),
    }


@router.get(
    "/sessions/{session_id}/audit",
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.read"))],
)
async def acp_session_audit(
    session_id: str,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Return ACP audit trail for a session."""
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="audit")
    if _is_agent_audit_scope(session_id):
        if not getattr(user, "is_admin", False):
            raise HTTPException(status_code=403, detail="Admin role required for agent audit")
    else:
        await _require_persisted_session_access(session_id=session_id, user_id=int(user.id))
    events = _acp_list_audit_events(session_id=session_id)
    return {
        "session_id": session_id,
        "total": len(events),
        "events": events,
    }


# -----------------------------------------------------------------------------
# Session Forking
# -----------------------------------------------------------------------------


@router.post(
    "/sessions/{session_id}/fork",
    response_model=ACPSessionForkResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.manage"))],
)
async def acp_session_fork(
    session_id: str,
    payload: ACPSessionForkRequest,
    user: User = Depends(get_request_user),
) -> ACPSessionForkResponse:
    """Fork an ACP session from a specific message index."""
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="fork")
    store = await get_acp_session_store()
    source_meta = await store.get_session_metadata(session_id)
    if source_meta is not None:
        if int(source_meta.user_id) != int(user.id):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")
        await _assert_generic_fork_supported(store, session_id)
    client = await _authorized_runner(get_runner_client, session_id=session_id, user_id=int(user.id))

    source = await store.get_session(session_id)
    if not source:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="session_not_found")
    if payload.message_index >= len(source.messages):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"message_index {payload.message_index} exceeds message count {len(source.messages)}",
        )

    fork_messages = list(source.messages[:payload.message_index + 1])
    if not source.cwd or any(
        not isinstance(message, dict)
        or not str(message.get("role") or "").strip()
        or not isinstance(message.get("content"), str)
        or not str(message.get("content") or "").strip()
        for message in fork_messages
    ):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="fork_not_resumable")

    create_session_params = set(inspect.signature(client.create_session).parameters.keys())
    create_session_kwargs: dict[str, Any] = {}
    if source.agent_type and "agent_type" in create_session_params:
        create_session_kwargs["agent_type"] = source.agent_type
    if "user_id" in create_session_params:
        create_session_kwargs["user_id"] = int(user.id)
    optional_tenancy_args = (
        ("persona_id", source.persona_id),
        ("workspace_id", source.workspace_id),
        ("workspace_group_id", source.workspace_group_id),
        ("scope_snapshot_id", source.scope_snapshot_id),
    )
    for field_name, field_value in optional_tenancy_args:
        if field_value is not None and field_name in create_session_params:
            create_session_kwargs[field_name] = field_value

    try:
        new_session_id = await client.create_session(
            source.cwd,
            list(source.mcp_servers),
            **create_session_kwargs,
        )
    except ACPResponseError as exc:
        logger.error("ACP session/fork create_session failed for user {}: {}", user.id, exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to create forked ACP session",
        ) from exc

    try:
        forked = await store.fork_session(
            source_session_id=session_id,
            new_session_id=new_session_id,
            message_index=payload.message_index,
            user_id=int(user.id),
            name=payload.name,
        )
        if not forked:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="fork_failed")
    except (Exception, asyncio.CancelledError):
        closer = getattr(client, "close_session", None)
        if callable(closer):
            try:
                await asyncio.shield(closer(new_session_id))
            except Exception as exc:
                logger.warning("Failed to close ACP runtime {} after fork failure ({})", new_session_id, type(exc).__name__)
        raise

    return ACPSessionForkResponse(
        session_id=forked.session_id,
        name=forked.name,
        forked_from=session_id,
        message_count=forked.message_count,
    )


# ---------------------------------------------------------------------------
# Async fire-and-forget API (Scheduler-backed)
# ---------------------------------------------------------------------------


@router.post(
    "/sessions/prompt-async",
    response_model=ACPAsyncPromptResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.prompt_async"))],
)
async def acp_prompt_async(
    body: ACPAsyncPromptRequest,
    user: User = Depends(get_request_user),
) -> ACPAsyncPromptResponse:
    """Submit an ACP prompt for asynchronous execution.

    Returns a ``task_id`` that can be polled via
    ``GET /api/v1/acp/tasks/{task_id}`` for status and results.

    Tasks are submitted to the global Scheduler and persisted in the
    database, so they survive process restarts and are visible from
    any worker.
    """
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="prompt_async")

    payload: dict[str, Any] = {
        "user_id": int(user.id),
        "prompt": body.prompt,
        "cwd": body.cwd,
    }
    if body.agent_type is not None:
        payload["agent_type"] = body.agent_type
    if body.persona_id is not None:
        payload["persona_id"] = body.persona_id
    if body.workspace_id is not None:
        payload["workspace_id"] = body.workspace_id

    from tldw_Server_API.app.core.Scheduler import get_global_scheduler

    scheduler = await get_global_scheduler()
    task_id = await scheduler.submit(
        handler="acp_run",
        payload=payload,
        queue_name="acp",
        metadata={"user_id": str(user.id)},
    )

    poll_url = f"/api/v1/acp/tasks/{task_id}"
    return ACPAsyncPromptResponse(task_id=task_id, poll_url=poll_url, status="queued")


@router.get(
    "/tasks/{task_id}",
    response_model=ACPTaskStatusResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.tasks.status"))],
)
async def acp_task_status(
    task_id: str,
    user: User = Depends(get_request_user),
) -> ACPTaskStatusResponse:
    """Poll for the status and result of an async ACP task."""
    from tldw_Server_API.app.core.Scheduler import get_global_scheduler

    scheduler = await get_global_scheduler()
    task = await scheduler.get_task(task_id)

    if task is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found",
        )

    # Verify ownership via task metadata
    task_user_id = (task.metadata or {}).get("user_id")
    if task_user_id != str(user.id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found",
        )

    # Map scheduler TaskStatus to the API status string
    status_map = {
        "pending": "queued",
        "queued": "queued",
        "running": "running",
        "completed": "completed",
        "failed": "failed",
        "cancelled": "failed",
        "dead": "failed",
    }
    task_status_str = status_map.get(task.status.value, task.status.value)

    result_data = task.result if isinstance(task.result, dict) else None
    return ACPTaskStatusResponse(
        task_id=task_id,
        status=task_status_str,
        result=result_data.get("result") if result_data else None,
        usage=result_data.get("usage", {}) if result_data else {},
        error=task.error or (result_data.get("error") if result_data else None),
        duration_ms=result_data.get("duration_ms") if result_data else None,
    )


# ---------------------------------------------------------------------------
# Run history & cost tracking
# ---------------------------------------------------------------------------


@router.get(
    "/runs",
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.runs.list"))],
)
async def list_acp_runs(
    user: User = Depends(get_request_user),
    status_filter: str | None = Query(None, alias="status", description="Filter by session status (active, closed, error)"),
    agent_type: str | None = Query(None, description="Filter by agent type"),
    from_date: str | None = Query(None, description="ISO date lower bound, e.g. 2026-01-01"),
    to_date: str | None = Query(None, description="ISO date upper bound, e.g. 2026-12-31"),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> dict:
    """Query ACP run history with optional filters."""
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="list_runs")
    store = await get_acp_session_store()
    result = await store.list_runs(
        user_id=int(user.id),
        status=status_filter,
        agent_type=agent_type,
        from_date=from_date,
        to_date=to_date,
        limit=limit,
        offset=offset,
    )
    items = result.get("items", [])
    total = int(result.get("total", len(items)))
    page_limit = int(result.get("limit", limit))
    page_offset = int(result.get("offset", offset))
    pagination = build_offset_pagination_meta(
        total=total,
        limit=page_limit,
        offset=page_offset,
        count=len(items),
    )
    return {
        **result,
        "total": total,
        "limit": page_limit,
        "offset": page_offset,
        "pagination": pagination.model_dump(mode="json"),
        "has_more": pagination.has_more,
        "next_offset": pagination.next_offset,
    }


@router.get(
    "/runs/aggregate",
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.runs.aggregate"))],
)
async def aggregate_acp_runs(
    user: User = Depends(get_request_user),
    from_date: str | None = Query(None, description="ISO date lower bound"),
    to_date: str | None = Query(None, description="ISO date upper bound"),
) -> dict:
    """Aggregate token usage and costs across ACP runs."""
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="aggregate_runs")
    store = await get_acp_session_store()
    return await store.aggregate_runs(
        user_id=int(user.id),
        from_date=from_date,
        to_date=to_date,
    )


# -----------------------------------------------------------------------------
# Checkpoint-based Rollback
# -----------------------------------------------------------------------------


def _get_checkpoint_consumer(session_id: str) -> CheckpointConsumer | None:
    """Return the CheckpointConsumer for *session_id*, if one exists."""
    with _CHECKPOINT_CONSUMERS_LOCK:
        return _CHECKPOINT_CONSUMERS.get(session_id)


async def _ensure_checkpoint_consumer(session_id: str) -> CheckpointConsumer:
    """Return or create a CheckpointConsumer for *session_id*.

    Lazily creates the consumer and starts it on the session's event bus.
    The SandboxService is instantiated on demand so the endpoint module
    does not import it at module level.
    """
    with _CHECKPOINT_CONSUMERS_LOCK:
        consumer = _CHECKPOINT_CONSUMERS.get(session_id)
        if consumer is not None:
            return consumer

    # Build consumer outside the lock (SandboxService init may be expensive)
    try:
        from tldw_Server_API.app.core.Sandbox.service import SandboxService
        svc = SandboxService()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Sandbox service unavailable",
        ) from exc

    consumer = CheckpointConsumer(sandbox_service=svc, session_id=session_id)
    bus = get_or_create_session_event_bus(session_id)
    await consumer.start(bus)

    with _CHECKPOINT_CONSUMERS_LOCK:
        # Double-check: another request may have raced us
        existing = _CHECKPOINT_CONSUMERS.get(session_id)
        if existing is not None:
            await consumer.stop()
            return existing
        _CHECKPOINT_CONSUMERS[session_id] = consumer

    return consumer


@router.post(
    "/sessions/{session_id}/rollback",
    response_model=ACPRollbackResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.manage"))],
)
async def acp_session_rollback(
    session_id: str,
    body: ACPRollbackRequest,
    user: User = Depends(get_request_user),
) -> ACPRollbackResponse:
    """Rollback sandbox state to a checkpoint.

    Provide either ``to_sequence`` (finds nearest checkpoint at or before
    that sequence) or ``to_snapshot_id`` (restores directly).  Only works
    for sandbox-backed sessions with an active CheckpointConsumer.
    """
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="rollback")
    await _authorized_runner(get_runner_client, session_id=session_id, user_id=int(user.id))

    if body.to_sequence is None and body.to_snapshot_id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either to_sequence or to_snapshot_id",
        )

    # Resolve snapshot_id
    snapshot_id: str | None = body.to_snapshot_id
    resolved_sequence: int | None = None

    consumer = _get_checkpoint_consumer(session_id)

    if snapshot_id is None:
        # Must resolve from sequence via the consumer
        if consumer is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No checkpoint consumer active for this session; provide to_snapshot_id directly or ensure checkpointing is enabled",
            )
        if body.to_sequence is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Provide either to_sequence or to_snapshot_id",
            )
        result = consumer.get_nearest_checkpoint(body.to_sequence)
        if result is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No checkpoint found at or before sequence {body.to_sequence}",
            )
        resolved_sequence, snapshot_id = result

    if snapshot_id is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Checkpoint snapshot not found",
        )

    # Perform the restore via SandboxService
    try:
        from tldw_Server_API.app.core.Sandbox.service import SandboxService
        svc = SandboxService()
        restored = svc.restore_snapshot(session_id, snapshot_id)
    except Exception as exc:
        logger.error(
            "Rollback failed for session {} snapshot {}: {}",
            session_id, snapshot_id, exc,
        )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Rollback failed",
        ) from exc

    if not restored:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="restore_snapshot returned False",
        )

    # Emit LIFECYCLE event on the bus
    from tldw_Server_API.app.core.Agent_Client_Protocol.events import AgentEvent, AgentEventKind

    bus = get_or_create_session_event_bus(session_id)
    await bus.publish(AgentEvent(
        session_id=session_id,
        kind=AgentEventKind.LIFECYCLE,
        payload={
            "action": "rollback",
            "snapshot_id": snapshot_id,
            "to_sequence": resolved_sequence,
        },
    ))

    _acp_record_audit_event(
        action="rollback",
        user_id=int(user.id),
        session_id=session_id,
        metadata={"snapshot_id": snapshot_id, "to_sequence": resolved_sequence},
    )

    return ACPRollbackResponse(
        restored=True,
        snapshot_id=snapshot_id,
        sequence=resolved_sequence,
    )


@router.get(
    "/sessions/{session_id}/checkpoints",
    response_model=ACPCheckpointListResponse,
    dependencies=[Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="acp.sessions.manage"))],
)
async def acp_session_checkpoints(
    session_id: str,
    user: User = Depends(get_request_user),
) -> ACPCheckpointListResponse:
    """List available checkpoints for a sandbox-backed session."""
    _acp_enforce_control_rate_limit(user_id=int(user.id), action="list_checkpoints")
    await _authorized_runner(get_runner_client, session_id=session_id, user_id=int(user.id))

    consumer = _get_checkpoint_consumer(session_id)
    checkpoints: dict[int, str] = {}
    if consumer is not None:
        checkpoints = consumer.get_checkpoints()

    return ACPCheckpointListResponse(
        session_id=session_id,
        checkpoints=checkpoints,
    )
