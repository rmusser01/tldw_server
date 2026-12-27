"""ACP Triggers sub-module.

Provides:
- ``POST /acp/triggers/webhook/{trigger_id}`` -- inbound webhook receiver
  (NO auth required; uses HMAC verification instead)
- CRUD endpoints for managing webhook trigger configurations
  (auth required via ``get_request_user``)
"""

from __future__ import annotations

from threading import Lock
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Agent_Client_Protocol.triggers import ACPTriggerManager


_trigger_db_lock = Lock()
router = APIRouter(prefix="/acp/triggers", tags=["acp-triggers"])

_WEBHOOK_ERROR_STATUS = {
    "trigger_not_found": 404,
    "verification_failed": 403,
    "signature_invalid": 403,
    "rate_limit_exceeded": 429,
}

_WEBHOOK_CLIENT_ERROR_CODES = frozenset(
    {
        "trigger_not_found",
        "trigger_disabled",
        "verification_failed",
        "signature_invalid",
        "rate_limit_exceeded",
    }
)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class TriggerCreateRequest(BaseModel):
    name: str = Field(..., description="Human-readable trigger name")
    source_type: str = Field(
        "generic",
        description="Webhook source: 'github', 'slack', or 'generic'",
    )
    secret: str = Field(..., description="HMAC shared secret (will be encrypted at rest)")
    agent_config: dict[str, Any] = Field(
        default_factory=dict,
        description="Agent configuration (cwd, agent_type, model, etc.)",
    )
    prompt_template: str = Field(
        "",
        description="Prompt template with {payload} and {event_type} placeholders",
    )
    enabled: bool = Field(True, description="Whether the trigger is active")


class TriggerUpdateRequest(BaseModel):
    name: str | None = None
    source_type: str | None = None
    secret: str | None = None
    agent_config: dict[str, Any] | None = None
    prompt_template: str | None = None
    enabled: bool | None = None


class TriggerResponse(BaseModel):
    id: str
    name: str
    source_type: str
    owner_user_id: int
    agent_config: dict[str, Any] = Field(default_factory=dict)
    prompt_template: str = ""
    enabled: bool = True
    created_at: str | None = None
    updated_at: str | None = None


class WebhookResult(BaseModel):
    task_id: str | None = None
    status: str
    error: str | None = None


class TriggerDeleteResponse(BaseModel):
    status: str
    id: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _owner_user_id(user: User) -> int:
    """Normalize the authenticated principal ID to an integer owner key."""
    raw_id = user.id
    if isinstance(raw_id, bool):
        raise HTTPException(status_code=403, detail="Invalid user identifier")
    try:
        return int(raw_id)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=403, detail="Invalid user identifier") from exc


def _get_trigger_manager(request: Request | None = None) -> ACPTriggerManager:
    """Keep encryption request-scoped and reuse the app's thread-local SQLite wrapper."""
    from tldw_Server_API.app.core.Agent_Client_Protocol.triggers import (
        ACPTriggerManager,
        TriggerSecretManager,
    )
    from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
    from tldw_Server_API.app.services import admin_acp_sessions_service

    try:
        secret_mgr = TriggerSecretManager()
    except (ImportError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="Webhook trigger encryption not configured") from exc

    store = admin_acp_sessions_service._store
    if store is not None:
        db = store.get_db()
        if request is not None:
            state = request.app.state
            with _trigger_db_lock:
                if hasattr(state, "acp_trigger_db"):
                    delattr(state, "acp_trigger_db")
    elif request is None:
        db = ACPSessionsDB()
    else:
        # Trigger-only apps need no admin cleanup task or health monitor.
        # Lock wrapper creation only. Each worker opens its own connection.
        target_path = ACPSessionsDB.resolve_db_path()
        state = request.app.state
        with _trigger_db_lock:
            cached = getattr(state, "acp_trigger_db", None)
            if cached is None or getattr(cached, "db_path", None) != target_path:
                state.acp_trigger_db = ACPSessionsDB(target_path)
            db = state.acp_trigger_db
    return ACPTriggerManager(db=db, secret_manager=secret_mgr)


def _sanitize_webhook_error_detail(result: dict[str, Any]) -> tuple[int, dict[str, str]]:
    status_value = str(result.get("status") or "error")
    raw_error = str(result.get("error") or "").strip()
    if raw_error in _WEBHOOK_CLIENT_ERROR_CODES:
        error_code = raw_error
        status_code = _WEBHOOK_ERROR_STATUS.get(
            error_code,
            400 if status_value == "rejected" else 503,
        )
    else:
        error_code = "internal_error"
        status_code = 503
    return status_code, {"status": status_value, "error": error_code}


def _sanitize_webhook_success_result(result: dict[str, Any]) -> dict[str, str | None]:
    """Return the minimal public success payload for accepted webhooks."""
    return {
        "status": "accepted",
        "task_id": str(result.get("task_id") or "").strip() or None,
    }


# ---------------------------------------------------------------------------
# Inbound webhook endpoint (NO AUTH -- uses HMAC)
# ---------------------------------------------------------------------------


@router.post("/webhook/{trigger_id}", response_model=WebhookResult)
async def receive_webhook(trigger_id: str, request: Request) -> dict[str, Any]:
    """Receive an inbound webhook and trigger an ACP agent run.

    This endpoint does NOT require authentication.  Instead, the request
    body is verified against the trigger's stored HMAC secret using the
    provider-specific signing scheme.
    """
    payload_body = await request.body()
    # Collect headers as a lowercase dict
    headers = {k.lower(): v for k, v in request.headers.items()}

    mgr = await run_in_threadpool(_get_trigger_manager, request)
    result = await mgr.handle_webhook(trigger_id, payload_body, headers)

    if result.get("status") != "accepted":
        status_code, safe_detail = _sanitize_webhook_error_detail(result)
        raise HTTPException(status_code=status_code, detail=safe_detail)

    return _sanitize_webhook_success_result(result)


# ---------------------------------------------------------------------------
# Synchronous CRUD handlers keep each complete operation on one FastAPI worker.
# ---------------------------------------------------------------------------


@router.post("", response_model=TriggerResponse, status_code=201)
def create_trigger(
    request: Request,
    body: TriggerCreateRequest,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Create a new webhook trigger."""
    if body.source_type not in ("github", "slack", "generic"):
        raise HTTPException(
            status_code=422,
            detail=f"Invalid source_type '{body.source_type}'; must be github, slack, or generic",
        )

    owner_user_id = _owner_user_id(user)
    mgr = _get_trigger_manager(request)
    trigger_id = mgr.create_trigger(
        name=body.name,
        source_type=body.source_type,
        secret=body.secret,
        owner_user_id=owner_user_id,
        agent_config=body.agent_config,
        prompt_template=body.prompt_template,
        enabled=body.enabled,
    )

    trigger = mgr.get_trigger(trigger_id)
    if trigger is None:
        raise HTTPException(status_code=500, detail="Failed to create trigger")
    # Strip secret from response
    trigger.pop("secret_encrypted", None)
    return trigger


@router.get("", response_model=list[TriggerResponse])
def list_triggers(
    request: Request,
    user: User = Depends(get_request_user),
) -> list[dict[str, Any]]:
    """List triggers for the current user."""
    owner_user_id = _owner_user_id(user)
    mgr = _get_trigger_manager(request)
    return mgr.list_triggers(owner_user_id)


@router.get("/{trigger_id}", response_model=TriggerResponse)
def get_trigger(
    request: Request,
    trigger_id: str,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Get trigger details."""
    owner_user_id = _owner_user_id(user)
    mgr = _get_trigger_manager(request)
    trigger = mgr.get_trigger(trigger_id)
    if trigger is None:
        raise HTTPException(status_code=404, detail="Trigger not found")
    if trigger.get("owner_user_id") != owner_user_id:
        raise HTTPException(status_code=403, detail="Not your trigger")
    # Strip secret from response
    trigger.pop("secret_encrypted", None)
    return trigger


@router.put("/{trigger_id}", response_model=TriggerResponse)
def update_trigger(
    request: Request,
    trigger_id: str,
    body: TriggerUpdateRequest,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Update a trigger."""
    owner_user_id = _owner_user_id(user)
    mgr = _get_trigger_manager(request)
    existing = mgr.get_trigger(trigger_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Trigger not found")
    if existing.get("owner_user_id") != owner_user_id:
        raise HTTPException(status_code=403, detail="Not your trigger")

    if body.source_type is not None and body.source_type not in ("github", "slack", "generic"):
        raise HTTPException(
            status_code=422,
            detail=f"Invalid source_type '{body.source_type}'",
        )

    update_kwargs: dict[str, Any] = {}
    if body.name is not None:
        update_kwargs["name"] = body.name
    if body.source_type is not None:
        update_kwargs["source_type"] = body.source_type
    if body.secret is not None:
        update_kwargs["secret"] = body.secret
    if body.agent_config is not None:
        update_kwargs["agent_config"] = body.agent_config
    if body.prompt_template is not None:
        update_kwargs["prompt_template"] = body.prompt_template
    if body.enabled is not None:
        update_kwargs["enabled"] = body.enabled

    if update_kwargs:
        mgr.update_trigger(trigger_id, **update_kwargs)

    updated = mgr.get_trigger(trigger_id)
    if updated is None:
        raise HTTPException(status_code=500, detail="Trigger disappeared after update")
    updated.pop("secret_encrypted", None)
    return updated


@router.delete("/{trigger_id}", response_model=TriggerDeleteResponse)
def delete_trigger(
    request: Request,
    trigger_id: str,
    user: User = Depends(get_request_user),
) -> TriggerDeleteResponse:
    """Delete a trigger."""
    owner_user_id = _owner_user_id(user)
    mgr = _get_trigger_manager(request)
    existing = mgr.get_trigger(trigger_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Trigger not found")
    if existing.get("owner_user_id") != owner_user_id:
        raise HTTPException(status_code=403, detail="Not your trigger")

    mgr.delete_trigger(trigger_id)
    return TriggerDeleteResponse(status="deleted", id=trigger_id)
