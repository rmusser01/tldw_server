"""ACP Schedules sub-module.

Provides CRUD endpoints for scheduled ACP agent runs (cron-style triggers).
Schedules are stored in the same ``workflow_schedules`` table but with an
``acp_config_json`` column that marks them as ACP schedules and carries the
ACP-specific configuration (prompt, cwd, agent_type, etc.).
"""
from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from apscheduler.triggers.cron import CronTrigger
from tldw_Server_API.app.api.v1.API_Deps.acp_run_controls import validate_run_controls
from tldw_Server_API.app.services.workflows_scheduler import schedule_tenant_id
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user, User


if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowSchedule
    from tldw_Server_API.app.services.workflows_scheduler import _WFRecurringScheduler


router = APIRouter(prefix="/acp/schedules", tags=["acp-schedules"])


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class ACPScheduleCreate(BaseModel):
    name: str = Field(..., description="Human-readable schedule name")
    cron: str = Field(..., description="Cron expression (5-field)")
    prompt: Any = Field(..., description="Prompt string or message list for the agent")
    cwd: str = Field(".", description="Working directory for the agent")
    agent_type: str | None = Field(None, description="Agent type identifier")
    model: str | None = Field(None, description="Per-run override unsupported. Omit or pass null.")
    token_budget: int | None = Field(None, description="Per-run override unsupported. Omit or pass null.")
    persona_id: str | None = Field(None, description="Persona context")
    workspace_id: str | None = Field(None, description="Workspace context")
    sandbox_enabled: bool = Field(False, description="Require sandbox execution. False preserves deployment policy.")
    enabled: bool = Field(True, description="Whether the schedule is active")
    timezone: str = Field("UTC", description="IANA timezone for cron evaluation")
    concurrency_mode: str = Field("skip", description="Overlapping run behavior: 'skip' or 'queue'")
    misfire_grace_sec: int = Field(300, ge=0, description="Seconds a missed fire may still enqueue")
    coalesce: bool = Field(True, description="Coalesce missed runs into one execution")


class ACPScheduleUpdate(BaseModel):
    name: str | None = None
    cron: str | None = None
    prompt: Any | None = None
    cwd: str | None = None
    agent_type: str | None = None
    model: str | None = None
    token_budget: int | None = None
    persona_id: str | None = None
    workspace_id: str | None = None
    sandbox_enabled: bool | None = None
    enabled: bool | None = None
    timezone: str | None = None
    concurrency_mode: str | None = None
    misfire_grace_sec: int | None = Field(None, ge=0)
    coalesce: bool | None = None


class ACPScheduleResponse(BaseModel):
    id: str
    name: str | None = None
    cron: str
    acp_config: dict[str, Any]
    enabled: bool
    timezone: str | None = None
    last_run_at: str | None = None
    next_run_at: str | None = None
    last_status: str | None = None
    concurrency_mode: str = "skip"
    misfire_grace_sec: int = 300
    coalesce: bool = True
    created_at: str | None = None


class ACPScheduleDeleteResponse(BaseModel):
    status: str
    id: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_scheduler():
    """Return the global WorkflowsScheduler instance."""
    from tldw_Server_API.app.services.workflows_scheduler import get_workflows_scheduler
    return get_workflows_scheduler()


async def _owned_acp_schedule(
    svc: _WFRecurringScheduler, schedule_id: str, user: User
) -> WorkflowSchedule:
    """Resolve the actor's ACP schedule and check ownership on shared backends."""
    existing = await asyncio.to_thread(svc.get, schedule_id, user_id=int(user.id))
    if existing is None or existing.tenant_id != schedule_tenant_id(user):
        raise HTTPException(status_code=404, detail="Schedule not found")
    if str(existing.user_id) != str(user.id):
        raise HTTPException(status_code=403, detail="Not your schedule")
    if not existing.acp_config_json:
        raise HTTPException(status_code=400, detail="Schedule is not an ACP schedule")
    return existing


def _validate_cron(cron: str, timezone: str = "UTC") -> None:
    """Validate a cron expression; raise HTTPException on failure."""
    try:
        CronTrigger.from_crontab(cron, timezone=timezone)
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid cron expression '{cron}': {exc}",
        )


def _validate_concurrency_mode(mode: str) -> None:
    """Validate ACP schedule overlapping-run behavior."""
    if mode not in {"skip", "queue"}:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid concurrency_mode '{mode}'; must be 'skip' or 'queue'",
        )


def _build_acp_config(body: ACPScheduleCreate | ACPScheduleUpdate) -> dict[str, Any]:
    """Extract ACP-specific fields from the request body into a config dict."""
    cfg: dict[str, Any] = {}
    if getattr(body, "prompt", None) is not None:
        cfg["prompt"] = body.prompt
    if getattr(body, "cwd", None) is not None:
        cfg["cwd"] = body.cwd
    if getattr(body, "agent_type", None) is not None:
        cfg["agent_type"] = body.agent_type
    if getattr(body, "model", None) is not None:
        cfg["model"] = body.model
    if getattr(body, "token_budget", None) is not None:
        cfg["token_budget"] = body.token_budget
    if getattr(body, "persona_id", None) is not None:
        cfg["persona_id"] = body.persona_id
    if getattr(body, "workspace_id", None) is not None:
        cfg["workspace_id"] = body.workspace_id
    if getattr(body, "sandbox_enabled", None) is not None:
        cfg["sandbox_enabled"] = body.sandbox_enabled
    return cfg


def _schedule_to_response(s) -> dict[str, Any]:
    """Convert a WorkflowSchedule dataclass to an ACPScheduleResponse-compatible dict."""
    acp_config: dict[str, Any] = {}
    if s.acp_config_json:
        try:
            parsed = json.loads(s.acp_config_json) if isinstance(s.acp_config_json, str) else s.acp_config_json
            acp_config = parsed if isinstance(parsed, dict) else {}
        except Exception:
            acp_config = {}
    return {
        "id": s.id,
        "name": s.name,
        "cron": s.cron,
        "acp_config": acp_config,
        "enabled": s.enabled,
        "timezone": s.timezone,
        "last_run_at": s.last_run_at,
        "next_run_at": s.next_run_at,
        "last_status": s.last_status,
        "concurrency_mode": s.concurrency_mode,
        "misfire_grace_sec": s.misfire_grace_sec,
        "coalesce": s.coalesce,
        "created_at": s.created_at,
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("", response_model=ACPScheduleResponse, status_code=201)
async def create_acp_schedule(
    body: ACPScheduleCreate,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Create a recurring ACP agent schedule."""
    _validate_cron(body.cron, body.timezone)
    _validate_concurrency_mode(body.concurrency_mode)

    acp_config = _build_acp_config(body)
    validate_run_controls(acp_config)
    acp_config_str = json.dumps(acp_config)

    svc = _get_scheduler()
    sid = svc.create(
        tenant_id=schedule_tenant_id(user),
        user_id=str(user.id),
        workflow_id=None,
        name=body.name,
        cron=body.cron,
        timezone=body.timezone,
        inputs={},
        run_mode="async",
        validation_mode="block",
        enabled=body.enabled,
        concurrency_mode=body.concurrency_mode,
        misfire_grace_sec=body.misfire_grace_sec,
        coalesce=body.coalesce,
        acp_config_json=acp_config_str,
    )

    s = await asyncio.to_thread(svc.get, sid, user_id=int(user.id))
    if s is None:
        raise HTTPException(status_code=500, detail="Failed to create schedule")
    return _schedule_to_response(s)


@router.get("", response_model=list[ACPScheduleResponse])
async def list_acp_schedules(
    user: User = Depends(get_request_user),
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[dict[str, Any]]:
    """List ACP agent schedules for the current user.

    Only returns schedules that have ``acp_config_json`` set (filtering
    out plain workflow schedules).
    """
    svc = _get_scheduler()
    schedules = svc.list(
        tenant_id=schedule_tenant_id(user),
        user_id=str(user.id),
        limit=limit,
        offset=offset,
        acp_only=True,
    )
    return [_schedule_to_response(s) for s in schedules]


@router.put("/{schedule_id}", response_model=ACPScheduleResponse)
async def update_acp_schedule(
    schedule_id: str,
    body: ACPScheduleUpdate,
    user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Update an existing ACP schedule."""
    svc = _get_scheduler()
    existing = await _owned_acp_schedule(svc, schedule_id, user)

    update_dict: dict[str, Any] = {}

    if body.cron is not None:
        update_dict["cron"] = body.cron
    if body.timezone is not None:
        update_dict["timezone"] = body.timezone
    if body.name is not None:
        update_dict["name"] = body.name
    if body.enabled is not None:
        update_dict["enabled"] = body.enabled
    if body.concurrency_mode is not None:
        _validate_concurrency_mode(body.concurrency_mode)
        update_dict["concurrency_mode"] = body.concurrency_mode
    if body.misfire_grace_sec is not None:
        update_dict["misfire_grace_sec"] = body.misfire_grace_sec
    if body.coalesce is not None:
        update_dict["coalesce"] = body.coalesce

    # Operators must still be able to stop an incompatible stored schedule.
    if body.model_fields_set != {"enabled"} or body.enabled is not False:
        try:
            raw = existing.acp_config_json
            current_config = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="invalid_acp_config") from exc
        if not isinstance(current_config, dict):
            raise HTTPException(status_code=422, detail="invalid_acp_config")
        merged = {**current_config, **_build_acp_config(body)}
        for field in ("model", "token_budget"):
            if field in body.model_fields_set and getattr(body, field) is None:
                merged.pop(field, None)
        validate_run_controls(merged)
        if json.dumps(merged, sort_keys=True) != json.dumps(current_config, sort_keys=True):
            update_dict["acp_config_json"] = json.dumps(merged)

    updated = existing
    if update_dict:
        from tldw_Server_API.app.services.workflows_scheduler import (
            InvalidScheduleTiming,
            ScheduleDisappearedAfterUpdate,
        )

        try:
            updated = svc.update_existing(existing, update_dict)
        except InvalidScheduleTiming as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ScheduleDisappearedAfterUpdate as exc:
            raise HTTPException(status_code=500, detail="Schedule disappeared after update") from exc

    if updated is None:
        raise HTTPException(status_code=404, detail="Schedule not found")
    return _schedule_to_response(updated)


@router.delete("/{schedule_id}", response_model=ACPScheduleDeleteResponse)
async def delete_acp_schedule(
    schedule_id: str,
    user: User = Depends(get_request_user),
) -> ACPScheduleDeleteResponse:
    """Delete an ACP schedule."""
    svc = _get_scheduler()
    existing = await _owned_acp_schedule(svc, schedule_id, user)

    if not svc.delete_existing(existing):
        raise HTTPException(status_code=404, detail="Schedule not found")
    return ACPScheduleDeleteResponse(status="deleted", id=schedule_id)
