"""Operator-only queue health for local and separately deployed VN workers."""

from __future__ import annotations

import asyncio
from typing import Any

from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.VN_Assets.jobs import (
    VN_ASSETS_DOMAIN,
    vn_asset_generation_jobs_queue,
    vn_asset_jobs_queue,
)

RECENT_SECONDS = 90


def _queue_summary(manager: JobManager, queue: str) -> dict[str, Any]:
    """Translate shared state into a bounded response without raw job details."""
    row = manager.queue_diagnostics(VN_ASSETS_DOMAIN, queue)
    age = row.get("age")
    if row.get("drain"):
        health = "draining"
    elif row.get("paused"):
        health = "paused"
    elif age is None:
        health = "unknown"
    else:
        health = "recent" if 0 <= age <= RECENT_SECONDS else "stale"

    hint = None
    if row.get("error_class") == "ImageBackendUnavailableError" or row.get("error_code") in {
        "image_adapter_unavailable",
        "image_backend_unavailable",
    }:
        hint = "Check the image backend configuration and availability on the generation worker."
    elif row.get("error_class") == "ImageGenerationError":
        hint = "The image provider failed. Check provider availability and limits before retrying."
    elif row["failed"]:
        hint = "Review the latest failed job in Jobs before retrying."
    return {
        "queue": queue,
        "health": health,
        "queued": row["queued"],
        "active": row["active"],
        "failed": row["failed"],
        "diagnostic": hint,
    }


async def worker_diagnostics() -> dict[str, Any]:
    """Read global VN queue aggregates after operator authorization."""

    def read() -> dict[str, Any]:
        manager = JobManager()
        queues = dict.fromkeys((vn_asset_jobs_queue(), vn_asset_generation_jobs_queue()))
        with manager.scoped_rls_context(is_admin=True, domain_allowlist=VN_ASSETS_DOMAIN, owner_user_id=None):
            return {"queues": [_queue_summary(manager, queue) for queue in queues]}

    return await asyncio.to_thread(read)
