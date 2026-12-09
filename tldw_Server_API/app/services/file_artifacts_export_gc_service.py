"""
Periodic cleanup for expired file artifact exports.

Env:
  FILES_EXPORT_GC_ENABLED=true|false
  FILES_EXPORT_GC_INTERVAL_SEC=3600
"""

from __future__ import annotations

import asyncio
import os
from datetime import datetime, timezone
from sqlite3 import Error as SQLiteError

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase, FileExportRef
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.exceptions import StoragePathValidationError
from tldw_Server_API.app.core.testing import env_flag_enabled

MIN_INTERVAL_SECONDS = 60
_FILES_EXPORT_GC_NONCRITICAL_EXCEPTIONS = (
    AttributeError,
    DatabaseError,
    LookupError,
    OSError,
    RuntimeError,
    SQLiteError,
    TimeoutError,
    TypeError,
    ValueError,
)


def _enumerate_user_ids() -> list[int]:
    """Return sorted user IDs discovered from user DB storage paths."""
    try:
        base = DatabasePaths.get_user_db_base_dir()
    except _FILES_EXPORT_GC_NONCRITICAL_EXCEPTIONS as exc:
        logger.bind(error_type=type(exc).__name__).debug(
            "files_export_gc: failed to resolve user db base dir"
        )
        return []
    uids: list[int] = []
    for p in base.iterdir():
        if p.is_dir():
            try:
                uids.append(int(p.name))
            except (TypeError, ValueError):
                continue
    if not uids:
        try:
            uids = [DatabasePaths.get_single_user_id()]
        except _FILES_EXPORT_GC_NONCRITICAL_EXCEPTIONS as exc:
            logger.bind(error_type=type(exc).__name__).debug(
                "files_export_gc: failed to derive single user id"
            )
            uids = []
    return sorted(set(uids))


async def _purge_expired_exports_for_user(user_id: int, now_iso: str) -> tuple[int, int]:
    """Return (cleared_exports, files_deleted)."""
    with scoped_context(user_id=int(user_id), is_admin=False), CollectionsDatabase.for_user(user_id=user_id) as cdb:
        cleared = files_deleted = 0
        pending = set(cdb.list_pending_export_cleanup(now_iso))
        for row in cdb.list_file_artifacts_expired_exports(now_iso=now_iso):
            ref = FileExportRef.from_record(row)
            if cdb.request_export_cleanup(ref, skip_tracked_consumed=True):
                pending.add(ref)
        for ref in pending:
            try:
                count, deleted = cdb.clean_export_file(ref)
            except StoragePathValidationError as exc:
                logger.bind(error_type=type(exc).__name__).warning(
                    f"files_export_gc: invalid export path for file {ref.file_id}"
                )
            except OSError as exc:
                logger.bind(error_type=type(exc).__name__).warning(
                    f"files_export_gc: failed to delete export file for {ref.file_id}"
                )
            except _FILES_EXPORT_GC_NONCRITICAL_EXCEPTIONS as exc:
                logger.bind(error_type=type(exc).__name__).warning(
                    f"files_export_gc: failed to clear export state for {ref.file_id}"
                )
            else:
                cleared += count
                files_deleted += deleted
        return cleared, files_deleted


async def start_file_artifacts_export_gc_scheduler() -> asyncio.Task | None:
    """Start the file export GC scheduler task or return None if disabled."""
    enabled = env_flag_enabled("FILES_EXPORT_GC_ENABLED")
    if not enabled:
        return None
    try:
        interval = int(os.getenv("FILES_EXPORT_GC_INTERVAL_SEC", "3600"))
        interval = max(interval, MIN_INTERVAL_SECONDS)
    except (TypeError, ValueError) as exc:
        logger.bind(error_type=type(exc).__name__).debug(
            "files_export_gc: invalid FILES_EXPORT_GC_INTERVAL_SEC; using default"
        )
        interval = max(3600, MIN_INTERVAL_SECONDS)

    async def _runner():
        await asyncio.sleep(min(interval, 60))
        while True:
            try:
                now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
                total_cleared = 0
                total_files = 0
                for uid in _enumerate_user_ids():
                    cleared, files_deleted = await _purge_expired_exports_for_user(uid, now_iso)
                    total_cleared += cleared
                    total_files += files_deleted
                if total_cleared or total_files:
                    logger.info(f"Files export GC: cleared={total_cleared} files_deleted={total_files}")
            except _FILES_EXPORT_GC_NONCRITICAL_EXCEPTIONS as exc:
                logger.bind(error_type=type(exc).__name__).debug("files_export_gc: run failed")
            await asyncio.sleep(interval)

    task = asyncio.create_task(_runner(), name="file_artifacts_export_gc")
    logger.info(f"Started file artifacts export GC scheduler: interval={interval}s")
    return task
