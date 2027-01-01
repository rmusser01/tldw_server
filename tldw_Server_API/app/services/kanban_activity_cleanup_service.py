"""
Kanban activity cleanup scheduler.

Prunes old kanban_activities rows based on per-board retention settings.

Enable via env:
  - KANBAN_ACTIVITY_CLEANUP_ENABLED=true
  - KANBAN_ACTIVITY_CLEANUP_INTERVAL_SEC=86400 (default daily)
"""

from __future__ import annotations

import asyncio
import contextlib
import os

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
            "kanban_activity_cleanup: failed to resolve user db base dir"
        )
        return []




def _cleanup_for_user(user_id: int) -> dict[str, int]:
    """Run cleanup for a single user's kanban activities."""
    db_path = DatabasePaths.resolve_kanban_db_path(user_id)
    db = KanbanDB(db_path=str(db_path), user_id=str(user_id), existing_only=True)
    try:
        return {"activities": db.cleanup_old_activities()}
    finally:
        with contextlib.suppress(STORE_ERRORS):
            db.close()


async def start_kanban_activity_cleanup_scheduler() -> asyncio.Task | None:
    enabled = env_flag_enabled("KANBAN_ACTIVITY_CLEANUP_ENABLED")
    if not enabled:
        return None
    try:
        interval = int(os.getenv("KANBAN_ACTIVITY_CLEANUP_INTERVAL_SEC", "86400"))
    except (TypeError, ValueError):
        interval = 86400

    async def _runner():
        await asyncio.sleep(min(interval, 60))
        while True:
            try:
                totals = await run_retention_pass(
                    _enumerate_user_ids, _cleanup_for_user, logger, "kanban_activity_cleanup: cleanup run failed"
                )
                if totals["activities"]:
                    logger.info("Kanban activity cleanup removed {} old activities", totals["activities"])
            except STORE_ERRORS as exc:
                logger.bind(error_type=type(exc).__name__).debug(
                    "kanban_activity_cleanup: cleanup run failed"
                )
            await asyncio.sleep(interval)

    task = asyncio.create_task(_runner(), name="kanban_activity_cleanup_scheduler")
    logger.info(f"Started Kanban activity cleanup scheduler: interval={interval}s")
    return task
