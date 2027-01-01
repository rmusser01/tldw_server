"""
Kanban soft-delete purge scheduler.

Permanently removes soft-deleted Kanban items after a grace period.

Enable via env:
  - KANBAN_PURGE_ENABLED=true
  - KANBAN_PURGE_INTERVAL_SEC=86400 (default daily)
  - KANBAN_PURGE_GRACE_DAYS=30
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from functools import partial

from loguru import logger

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Kanban_DB import KanbanDB
from tldw_Server_API.app.core.testing import env_flag_enabled
from tldw_Server_API.app.services.kanban_retention import STORE_ERRORS, existing_kanban_owners, run_retention_pass


def _enumerate_user_ids() -> list[int]:
    """Get list of user IDs from user database directories."""
    try:
        return existing_kanban_owners(DatabasePaths.resolve_user_db_base_dir())
    except STORE_ERRORS as exc:
        logger.bind(error_type=type(exc).__name__).debug(
            "kanban_purge: failed to resolve user db base dir"
        )
        return []




def _purge_for_user(user_id: int, grace_days: int) -> dict:
    """Purge soft-deleted kanban items for a user and return counts."""
    db_path = DatabasePaths.resolve_kanban_db_path(user_id)
    db = KanbanDB(db_path=str(db_path), user_id=str(user_id), existing_only=True)
    try:
        return db.purge_deleted_items(days_old=grace_days)
    finally:
        with contextlib.suppress(STORE_ERRORS):
            db.close()


async def start_kanban_purge_scheduler() -> asyncio.Task | None:
    enabled = env_flag_enabled("KANBAN_PURGE_ENABLED")
    if not enabled:
        return None
    try:
        interval = int(os.getenv("KANBAN_PURGE_INTERVAL_SEC", "86400"))
    except (TypeError, ValueError):
        interval = 86400
    try:
        grace_days = int(os.getenv("KANBAN_PURGE_GRACE_DAYS", "30"))
    except (TypeError, ValueError):
        grace_days = 30

    async def _runner() -> None:
        await asyncio.sleep(min(interval, 60))
        while True:
            try:
                totals = await run_retention_pass(
                    _enumerate_user_ids, partial(_purge_for_user, grace_days=grace_days),
                    logger, "kanban_purge: purge run failed",
                )
                if any(totals.values()):
                    logger.info(
                        "Kanban purge removed boards={boards} lists={lists} cards={cards}",
                        **totals,
                    )
            except STORE_ERRORS as exc:
                logger.bind(error_type=type(exc).__name__).debug(
                    "kanban_purge: purge run failed"
                )
            await asyncio.sleep(interval)

    task = asyncio.create_task(_runner(), name="kanban_purge_scheduler")
    logger.info(f"Started Kanban purge scheduler: interval={interval}s grace_days={grace_days}")
    return task


__all__ = ["start_kanban_purge_scheduler"]
