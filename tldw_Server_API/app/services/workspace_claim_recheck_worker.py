"""Authenticated owner execution and exact-completion callbacks for the Research Workspace poller."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import managed_media_db_for_owner
from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import get_chacha_db_for_user_id
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.exceptions import ResearchWorkspaceOutputJobError
from tldw_Server_API.app.core.Research_Workspace import claim_evidence, claim_recheck_jobs, comparison_jobs
from tldw_Server_API.app.core.Research_Workspace.claim_ledger import ReviewUnavailable
from tldw_Server_API.app.core.testing import env_flag_enabled

_MODULES: dict[str, Any] = {module.JOB_TYPE: module for module in (claim_recheck_jobs, comparison_jobs)}
JOB_TYPES = tuple(_MODULES)


async def _authorize(owner: int) -> None:
    """Revalidate durable account authority after queuing, including before publication."""
    if not await claim_evidence.owner_can_read(owner):
        raise ReviewUnavailable


async def run_attempt(job: dict, jobs: Any, *, completed: bool = False) -> dict | None:
    """Keep provider exceptions, inputs, credentials and private reasons out of Jobs errors."""
    module = _MODULES[job["job_type"]]
    try:
        owner = int(job["owner_user_id"])
        if owner <= 0:
            raise ValueError("Invalid owner.")
        await _authorize(owner)
        with scoped_context(user_id=owner, is_admin=False), chacha_operation(independent=True):
            db = await get_chacha_db_for_user_id(owner)
            try:
                with managed_media_db_for_owner(owner) as media:
                    if completed:
                        module.reconcile(job, jobs, db, media)
                        return None
                    result: dict = await module.execute(job, jobs, db, media)
                    return result
            finally:
                db.close_connection()
    except Exception:  # noqa: BLE001 - only a fixed failure code may reach WorkerSDK
        raise ResearchWorkspaceOutputJobError(module.UNAVAILABLE, retryable=False) from None


async def recover_page(
    jobs: Any,
    queue: str,
    module: Any = claim_recheck_jobs,
    cursor: tuple | None = None,
    settled: set[str] | None = None,
) -> tuple | None:
    """Recover a bounded page of finished attempts without admitting work or calling a model again."""
    # Requests expire after 24 hours. The second day removes what an expired one left behind.
    since = datetime.now(timezone.utc) - timedelta(hours=48)
    page = await asyncio.to_thread(
        jobs.list_jobs,
        domain=module.DOMAIN,
        job_type=module.JOB_TYPE,
        queue=queue,
        status=module.RECOVERED[0] if len(module.RECOVERED) == 1 else None,
        created_after=cursor[0] if cursor else since,
        after_id=cursor[1] if cursor else None,
        sort_by="created_at",
        sort_order="asc",
        limit=25,
    )
    for job in page:
        if job["status"] not in module.RECOVERED or (settled is not None and job["uuid"] in settled):
            continue
        try:
            await run_attempt(job, jobs, completed=True)
        except ResearchWorkspaceOutputJobError:
            logger.warning("Research Workspace recovery could not confirm owner access or completion.")
        else:
            if settled is not None:
                if len(settled) >= 1024:
                    settled.clear()
                settled.add(job["uuid"])
    if len(page) == 25:
        return page[-1]["created_at"], page[-1]["id"]
    return None


async def recover_completions(jobs: Any, queue: str) -> None:
    """Share the output poller's lifetime. A restart rechecks the recent window."""
    cursors: dict[str, tuple | None] = {}
    settled: set[str] = set()
    while True:
        await asyncio.sleep(60)
        for job_type, module in _MODULES.items():
            if module is comparison_jobs and not env_flag_enabled(comparison_jobs.SWITCH):
                continue
            try:
                cursors[job_type] = await recover_page(jobs, queue, module, cursors.get(job_type), settled)
            except Exception:  # noqa: BLE001 - retry the next bounded page without logging private Jobs data
                logger.warning("Research Workspace recovery temporarily unavailable.")
                cursors[job_type] = None
