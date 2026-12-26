"""Authorize a recurring workflow against its live schedule before minting a key."""
from __future__ import annotations

import asyncio
import json
from typing import Any

from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.config_sections.workflows import (
    scheduled_virtual_key_ttl_minutes,
    scheduled_virtual_keys_enabled,
)
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowRun
from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import (
    TERMINAL_DISPATCH_CURSOR,
    WorkflowsSchedulerDB,
)


def _schedule_matches(schedule_id: str, run: WorkflowRun, mode: str, inputs: dict[str, Any]) -> bool:
    """An ID from a queue is a lookup hint. Only the live schedule grants authority."""
    schedule = WorkflowsSchedulerDB.lookup_for_worker(int(run.user_id), schedule_id)
    return bool(
        schedule
        and (schedule.enabled or schedule.dispatch_cursor == TERMINAL_DISPATCH_CURSOR)
        and schedule.id == schedule_id
        and str(schedule.user_id) == str(run.user_id)
        and schedule.tenant_id == run.tenant_id
        and schedule.workflow_id == run.workflow_id
        and run.workflow_id is not None
        and not schedule.acp_config_json
        and schedule.run_mode == mode
        and schedule.validation_mode == run.validation_mode
        and not inputs.get("watchlist_job_id")
        and json.loads(schedule.inputs_json) == inputs
    )


async def scheduled_run_secrets(
    schedule_id: str, run: WorkflowRun, mode: str, inputs: dict[str, Any],
) -> dict[str, str]:
    """Revalidate after queueing and issue a bearer only for the current run."""
    if not scheduled_virtual_keys_enabled():
        return {}
    try:
        from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService
        from tldw_Server_API.app.core.AuthNZ.settings import get_settings

        owner = int(run.user_id)
        if owner <= 0 or await blocked_owners.owner_blocked_async(owner):
            raise ValueError("Unavailable workflow schedule owner")
        if not await asyncio.to_thread(_schedule_matches, schedule_id, run, mode, inputs):
            raise ValueError("Stale workflow schedule")
        token = JWTService(get_settings()).create_virtual_access_token(
            user_id=owner, username=str(owner), role="user", scope="workflows",
            ttl_minutes=scheduled_virtual_key_ttl_minutes(), schedule_id=schedule_id,
        )
    except Exception:  # noqa: BLE001 - never persist an issuer exception in run events or webhooks
        raise RuntimeError("Scheduled workflow credential unavailable") from None
    return {"jwt": token}
