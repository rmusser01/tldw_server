"""Authenticated owner execution and exact-completion callbacks for the Research Workspace poller."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import managed_media_db_for_owner
from tldw_Server_API.app.core.AuthNZ.account_lock import is_security_locked
from tldw_Server_API.app.core.AuthNZ.permissions import MEDIA_READ
from tldw_Server_API.app.core.AuthNZ.rbac import user_has_permission
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import get_chacha_db_for_user_id
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.exceptions import ResearchWorkspaceOutputJobError
from tldw_Server_API.app.core.Research_Workspace import claim_recheck_jobs


async def _authorize(owner: int) -> None:
    """Revalidate durable account authority after queuing, including before publication."""
    repo = await AuthnzUsersRepo.from_pool()
    user = await repo.get_user_by_id(owner)
    if (
        not user
        or not user.get("is_active")
        or is_security_locked(user)
        or user.get("deleted")
        or not await asyncio.to_thread(user_has_permission, owner, MEDIA_READ)
    ):
        raise ResearchWorkspaceOutputJobError("claim_recheck_unavailable")


async def run_attempt(job: dict, jobs: Any, *, completed: bool = False) -> dict | None:
    """Keep provider exceptions, inputs, credentials and private reasons out of Jobs errors."""
    try:
        owner = int(job["owner_user_id"])
        if owner <= 0 or job["job_type"] != claim_recheck_jobs.JOB_TYPE:
            raise ValueError("Invalid owner or operation.")
        await _authorize(owner)
        with scoped_context(user_id=owner, is_admin=False), chacha_operation(independent=True):
            db = await get_chacha_db_for_user_id(owner)
            try:
                with managed_media_db_for_owner(owner) as media:
                    if completed:
                        claim_recheck_jobs.reconcile(job, jobs, db, media)
                        return None
                    return await claim_recheck_jobs.execute(job, jobs, db, media)
            finally:
                db.close_connection()
    except Exception:  # noqa: BLE001 - only a fixed failure code may reach WorkerSDK
        raise ResearchWorkspaceOutputJobError("claim_recheck_unavailable", retryable=False) from None


async def recover_page(
    jobs: Any, queue: str, cursor: tuple | None = None, settled: set[str] | None = None
) -> tuple | None:
    """Recover a bounded page of completed attempts without admitting work or re-running verification."""
    since = datetime.now(timezone.utc) - timedelta(hours=24)
    page = await asyncio.to_thread(
        jobs.list_jobs,
        domain=claim_recheck_jobs.DOMAIN,
        job_type=claim_recheck_jobs.JOB_TYPE,
        queue=queue,
        status="completed",
        created_after=cursor[0] if cursor else since,
        after_id=cursor[1] if cursor else None,
        sort_by="created_at",
        sort_order="asc",
        limit=25,
    )
    for job in page:
        if settled is not None and job["uuid"] in settled:
            continue
        try:
            await run_attempt(job, jobs, completed=True)
        except ResearchWorkspaceOutputJobError:
            logger.warning("Claim Ledger recovery could not confirm owner access or completion.")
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
    cursor = None
    settled: set[str] = set()
    while True:
        await asyncio.sleep(60)
        try:
            cursor = await recover_page(jobs, queue, cursor, settled)
        except Exception:  # noqa: BLE001 - retry the next bounded page without logging private Jobs data
            logger.warning("Claim Ledger recovery temporarily unavailable.")
            cursor = None
