"""
Prompt Studio Status/Health API

Provides lightweight observability for the Prompt Studio job queue,
including queue depth, processing counts, and lease health.
"""

import asyncio

from fastapi import APIRouter, Depends, Query
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps import jobs_deps
from tldw_Server_API.app.api.v1.API_Deps.prompt_studio_deps import (
    get_prompt_studio_user,
)
from tldw_Server_API.app.api.v1.schemas.prompt_studio_base import StandardResponse
from tldw_Server_API.app.core.Jobs import queue_stats
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.jobs_adapter import (
    _PROMPT_STUDIO_DOMAIN,
    _jobs_queue,
    _require_user_id,
)


def _owner_snapshot(owner: str, warn_seconds: int) -> queue_stats.QueueSnapshot:
    """Resolve the manager, scope and read on the same worker thread."""
    with JobManager.scoped_rls_context(is_admin=False, domain_allowlist=_PROMPT_STUDIO_DOMAIN, owner_user_id=owner):
        return queue_stats.get_queue_snapshot(
            jobs_deps.get_job_manager(),
            domain=_PROMPT_STUDIO_DOMAIN,
            queue=_jobs_queue(),
            owner_user_id=owner,
            warn_seconds=warn_seconds,
        )


router = APIRouter(
    prefix="/api/v1/prompt-studio/status",
    tags=["prompt-studio"],
)


@router.get(
    "",
    response_model=StandardResponse,
    openapi_extra={
        "responses": {
            "200": {
                "description": "Prompt Studio queue health and status",
                "content": {
                    "application/json": {
                        "examples": {
                            "ok": {
                                "summary": "Queue health",
                                "value": {
                                    "success": True,
                                    "data": {
                                        "queue_depth": 0,
                                        "processing": 0,
                                        "leases": {"active": 0, "expiring_soon": 0, "stale_processing": 0},
                                        "by_status": {"queued": 0, "processing": 0},
                                        "by_type": {"optimization": 0},
                                        "avg_processing_time_seconds": 0,
                                        "success_rate": 100.0,
                                    },
                                },
                            }
                        }
                    }
                },
            }
        }
    },
)
async def get_prompt_studio_status(
    warn_seconds: int = Query(30, ge=1, le=3600, description="Threshold for expiring leases"),
    user_context: dict = Depends(get_prompt_studio_user),
) -> StandardResponse:
    """Return queue depth, processing count, and lease health stats."""
    try:
        owner = _require_user_id(user_context.get("user_id"))
        snapshot = await asyncio.to_thread(_owner_snapshot, owner, warn_seconds)
        data = {
            "queue_depth": snapshot.by_status.get("queued", 0),
            "processing": snapshot.by_status.get("processing", 0),
            "leases": snapshot.leases,
            "by_status": snapshot.by_status,
            "by_type": snapshot.by_type,
            "avg_processing_time_seconds": snapshot.avg_processing_time_seconds,
            "success_rate": snapshot.success_rate,
        }
        return StandardResponse(success=True, data=data)
    except Exception:  # noqa: BLE001
        logger.error("Failed to compute Prompt Studio status")
        return StandardResponse(success=False, error="Failed to compute Prompt Studio status")
