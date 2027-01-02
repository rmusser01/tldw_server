# media_files_cleanup_service.py
"""
Background service to clean up orphaned media files.

Runs periodically to find files on disk that have no corresponding database record,
and removes files that have been orphaned for longer than the grace period.

Enable via env:
  - MEDIA_FILES_CLEANUP_ENABLED=true (default: false)
  - MEDIA_FILES_CLEANUP_INTERVAL_SEC=86400 (default: daily)
  - MEDIA_FILES_CLEANUP_GRACE_DAYS=7 (default: 7 days)

This helps reclaim disk space from files that were:
  - Left behind after failed uploads
  - Orphaned by database corruption/restore
  - Created but never linked to a media record
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import stat
import time
import unicodedata
from collections.abc import Iterator
from pathlib import Path
from sqlite3 import Error as SQLiteError
from typing import TypedDict

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db import api as media_db
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_files_repository import MediaFilesRepository
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Metrics import get_metrics_registry
from tldw_Server_API.app.core.Storage import FileSystemStorage, get_storage_backend

_MEDIA_CLEANUP_NONCRITICAL_EXCEPTIONS = (
    AttributeError,
    BackendError,
    media_db.DatabaseError,
    ImportError,
    LookupError,
    OSError,
    RuntimeError,
    SQLiteError,
    TimeoutError,
    TypeError,
    ValueError,
)

# Configuration from environment
def _is_cleanup_enabled() -> bool:
    return os.environ.get("MEDIA_FILES_CLEANUP_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")


CLEANUP_ENABLED = _is_cleanup_enabled()
CLEANUP_INTERVAL_SEC = max(1, int(os.environ.get("MEDIA_FILES_CLEANUP_INTERVAL_SEC", "86400")))
GRACE_PERIOD_DAYS = max(0, int(os.environ.get("MEDIA_FILES_CLEANUP_GRACE_DAYS", "7")))

# Module-level task reference
_cleanup_task: asyncio.Task | None = None


def _get_storage_base_path() -> Path | None:
    """Resolve the current writer's canonical filesystem root."""
    backend = get_storage_backend()
    return backend.base_path if isinstance(backend, FileSystemStorage) else None


def _canonical_id(name: str) -> bool:
    return name.isascii() and name.isdecimal() and not name.startswith("0")


def _enumerate_user_ids(shared: bool) -> set[int]:
    """Complete discovery or raise. A blob directory alone cannot establish an owner."""
    if shared:
        with managed_media_database("cleanup_service", existing_only=True) as db:
            if db.backend_type != BackendType.POSTGRESQL:
                raise RuntimeError("Content backend changed during cleanup")
            with db.transaction(immediate=False) as conn:
                return MediaFilesRepository(db).shared_storage_owner_ids(conn)
    base = DatabasePaths.resolve_user_db_base_dir()
    return {
        int(entry.name) for entry in base.iterdir() if _canonical_id(entry.name) and stat.S_ISDIR(entry.lstat().st_mode)
    }


def _storage_key(path: str) -> str:
    """An equivalent spelling can name the same file on a case-insensitive volume."""
    return unicodedata.normalize("NFC", path).casefold()


@contextlib.contextmanager
def _owner_references(user_id: int, shared: bool, *, for_removal: bool = False) -> Iterator[set[str]]:
    """Keep the final inventory transaction open until the owner's removals finish."""
    db_path = None
    if not shared:
        owner = DatabasePaths.resolve_user_db_base_dir() / str(user_id)
        path = owner / DatabasePaths.MEDIA_DB_NAME
        if not stat.S_ISDIR(owner.lstat().st_mode) or not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError("Unverified media database")
        db_path = str(path)
    with managed_media_database("cleanup_service", db_path=db_path, existing_only=True) as db:
        if (db.backend_type == BackendType.POSTGRESQL) != shared:
            raise RuntimeError("Content backend changed during cleanup")
        with db.transaction(immediate=for_removal) as conn:
            paths = MediaFilesRepository(db).storage_references(
                conn, shared_owner=user_id if shared else None, for_removal=for_removal
            )
            yield {_storage_key(path) for path in paths}


@contextlib.contextmanager
def _directory(name: str | Path, *, parent: int | None = None) -> Iterator[int]:
    """Open one directory component without traversing an alias."""
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def _file_identity(info: os.stat_result) -> tuple[int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size)


def _find_orphaned_files(
    media: int, owner: int, known: set[str], cutoff: float
) -> dict[tuple[str, str], tuple[int, int, int, int]]:
    """Materialize candidates only after a complete scan of this owner's media."""
    candidates = {}
    for item in os.listdir(media):
        if not _canonical_id(item):
            continue
        if not stat.S_ISDIR(os.stat(item, dir_fd=media, follow_symlinks=False).st_mode):
            continue
        with _directory(item, parent=media) as directory:
            for name in os.listdir(directory):
                info = os.stat(name, dir_fd=directory, follow_symlinks=False)
                if (
                    stat.S_ISREG(info.st_mode)
                    and info.st_mtime <= cutoff
                    and _storage_key(f"{owner}/media/{item}/{name}") not in known
                ):
                    candidates[item, name] = _file_identity(info)
    return candidates


class _CleanupProgress(TypedDict, total=False):
    reason: str


class _CleanupStats(_CleanupProgress):
    status: str
    dry_run: bool
    files_selected: int
    files_removed: int
    bytes_freed: int
    owners_skipped: int
    errors: list[str]


def _cleanup_owner(root: int, owner: int, shared: bool, known: set[str], cutoff: float, stats: _CleanupStats) -> None:
    with _directory(str(owner), parent=root) as owner_dir:
        try:
            media_dir = os.stat("media", dir_fd=owner_dir, follow_symlinks=False)
        except FileNotFoundError:
            return
        if not stat.S_ISDIR(media_dir.st_mode):
            raise ValueError("Unverified media directory")
        with _directory("media", parent=owner_dir) as media:
            candidates = _find_orphaned_files(media, owner, known, cutoff)
            scanned = os.fstat(media)
    if not candidates:
        return
    # Resolve the owner again after selection. A directory may have moved to another owner.
    with _directory(str(owner), parent=root) as owner_dir, _directory("media", parent=owner_dir) as media:
        if not os.path.samestat(scanned, os.fstat(media)):
            raise ValueError("Media directory changed after selection")
        with _owner_references(owner, shared, for_removal=not stats["dry_run"]) as current:
            for (item, name), identity in candidates.items():
                key = f"{owner}/media/{item}/{name}"
                if _storage_key(key) in current:
                    continue
                try:
                    with _directory(item, parent=media) as directory:
                        info = os.stat(name, dir_fd=directory, follow_symlinks=False)
                        if not stat.S_ISREG(info.st_mode) or _file_identity(info) != identity:
                            continue
                        stats["files_selected"] += 1
                        if not stats["dry_run"]:
                            os.unlink(name, dir_fd=directory)
                            stats["files_removed"] += 1
                            stats["bytes_freed"] += info.st_size
                except FileNotFoundError:
                    continue
                except _MEDIA_CLEANUP_NONCRITICAL_EXCEPTIONS as exc:
                    logger.bind(error_type=type(exc).__name__).warning(
                        "media_files_cleanup: failed to remove orphaned media file"
                    )
                    stats["status"] = "degraded"
                    stats["errors"].append(key)


def _cleanup_files(dry_run: bool) -> dict:
    stats: _CleanupStats = {
        "status": "completed", "dry_run": dry_run, "files_selected": 0, "files_removed": 0,
        "bytes_freed": 0, "owners_skipped": 0, "errors": [],
    }
    base = None
    try:
        base = _get_storage_base_path()
        if base is None:
            raise ValueError("Filesystem storage unavailable")
        try:
            base.stat()
        except FileNotFoundError:
            return dict(stats, status="skipped", reason="storage_path_not_found")
        with _directory(base) as root, scoped_context(user_id=None, is_admin=True):
            # Finish both enumerations before any destruction; discard partial results.
            shared = media_db.build_media_runtime_config().postgres_content_mode
            owners = _enumerate_user_ids(shared)
            physical = set()
            for name in os.listdir(root):
                mode = os.stat(name, dir_fd=root, follow_symlinks=False).st_mode
                if stat.S_ISLNK(mode) and _canonical_id(name):
                    stats["owners_skipped"] += 1
                    continue
                if not stat.S_ISDIR(mode):
                    continue
                if not _canonical_id(name) or int(name) not in owners:
                    stats["owners_skipped"] += 1
                    continue
                physical.add(int(name))
            known: set[str] = set()
            complete: set[int] = set()
            for owner in sorted(owners):
                try:
                    with _owner_references(owner, shared) as refs:
                        known.update(refs)
                    complete.add(owner)
                except _MEDIA_CLEANUP_NONCRITICAL_EXCEPTIONS as exc:  # Any incomplete inventory withholds this owner.
                    logger.bind(error_type=type(exc).__name__).warning(
                        "media_files_cleanup: owner inventory unavailable for user {}", owner
                    )
                    stats["owners_skipped"] += 1
            cutoff = time.time() - GRACE_PERIOD_DAYS * 86400
            for owner in sorted(complete & physical):
                try:
                    _cleanup_owner(root, owner, shared, known, cutoff, stats)
                except _MEDIA_CLEANUP_NONCRITICAL_EXCEPTIONS as exc:
                    logger.bind(error_type=type(exc).__name__).warning(
                        "media_files_cleanup: owner cleanup unavailable for user {}", owner
                    )
                    stats["owners_skipped"] += 1
            if stats["owners_skipped"]:
                stats["status"] = "degraded"
    except _MEDIA_CLEANUP_NONCRITICAL_EXCEPTIONS as exc:  # A storage, platform or database discovery failure is never an empty inventory.
        logger.bind(error_type=type(exc).__name__).warning("media_files_cleanup: inventory unavailable")
        stats["status"] = "degraded"
        stats["reason"] = "inventory_unavailable"
    if base is not None and stats["errors"]:
        stats["errors"] = [str(base / key) for key in stats["errors"]]
    return dict(stats)


async def cleanup_orphaned_files(*, dry_run: bool = False) -> dict:
    """Select or remove confirmed old files and report any incomplete owner scopes."""
    stats = await asyncio.to_thread(_cleanup_files, dry_run)
    try:
        metrics = get_metrics_registry()
        metrics.increment(
            "media_files_cleanup_runs_total",
            labels={"status": "success" if stats["status"] == "completed" else stats["status"]},
        )
        metrics.observe("media_files_cleanup_files_removed", stats["files_removed"])
        metrics.observe("media_files_cleanup_bytes_freed", stats["bytes_freed"])
    except _MEDIA_CLEANUP_NONCRITICAL_EXCEPTIONS as exc:
        logger.bind(error_type=type(exc).__name__).debug("media_files_cleanup: metrics unavailable")
    stats["errors"] = stats["errors"] or None
    return stats


async def run_media_files_cleanup_loop(stop_event: asyncio.Event | None = None) -> None:
    """Run periodic orphan media file cleanup until stop_event is set or cancelled."""
    global _cleanup_task
    current = asyncio.current_task()
    if current is not None and (_cleanup_task is None or _cleanup_task.done()):
        _cleanup_task = current
    try:
        if stop_event is not None:
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=60)
                return
            except asyncio.TimeoutError:
                pass
        else:
            await asyncio.sleep(60)

        while True:
            if stop_event is not None and stop_event.is_set():
                logger.info("media_files_cleanup: stopping loop on shutdown signal")
                return
            try:
                result = await cleanup_orphaned_files()
                logger.debug(
                    "media_files_cleanup: cycle completed "
                    f"status={result.get('status')} "
                    f"files_removed={result.get('files_removed')} "
                    f"bytes_freed={result.get('bytes_freed')}"
                )
            except asyncio.CancelledError:
                logger.info("media_files_cleanup: task cancelled")
                break
            except _MEDIA_CLEANUP_NONCRITICAL_EXCEPTIONS as e:
                logger.bind(error_type=type(e).__name__).error(
                    "media_files_cleanup: error in cleanup cycle"
                )
                with contextlib.suppress(_MEDIA_CLEANUP_NONCRITICAL_EXCEPTIONS):
                    get_metrics_registry().increment(
                        "media_files_cleanup_runs_total",
                        labels={"status": "error"}
                    )

            interval_sec = max(1, int(CLEANUP_INTERVAL_SEC))
            if stop_event is not None:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=interval_sec)
                    return
                except asyncio.TimeoutError:
                    continue
            else:
                await asyncio.sleep(interval_sec)
    finally:
        if current is not None and _cleanup_task is current:
            _cleanup_task = None


async def _cleanup_loop():
    """Background loop that runs cleanup periodically."""
    await run_media_files_cleanup_loop(None)


def start_cleanup_scheduler() -> asyncio.Task | None:
    """
    Start the background cleanup scheduler.

    Returns:
        The asyncio Task if started, None if disabled
    """
    global _cleanup_task

    if not (CLEANUP_ENABLED or _is_cleanup_enabled()):
        logger.debug("media_files_cleanup: disabled via MEDIA_FILES_CLEANUP_ENABLED")
        return None

    if _cleanup_task and not _cleanup_task.done():
        logger.debug("media_files_cleanup: scheduler already running")
        return _cleanup_task

    logger.info(
        f"media_files_cleanup: starting scheduler "
        f"(interval={CLEANUP_INTERVAL_SEC}s, grace={GRACE_PERIOD_DAYS}d)"
    )
    _cleanup_task = asyncio.create_task(_cleanup_loop())
    return _cleanup_task


def stop_cleanup_scheduler():
    """Stop the background cleanup scheduler."""
    global _cleanup_task

    if _cleanup_task and not _cleanup_task.done():
        _cleanup_task.cancel()
        logger.info("media_files_cleanup: scheduler stopped")

    _cleanup_task = None


def is_cleanup_running() -> bool:
    """Check if the cleanup scheduler is running."""
    return _cleanup_task is not None and not _cleanup_task.done()


__all__ = [
    "cleanup_orphaned_files",
    "run_media_files_cleanup_loop",
    "start_cleanup_scheduler",
    "stop_cleanup_scheduler",
    "is_cleanup_running",
    "CLEANUP_ENABLED",
    "CLEANUP_INTERVAL_SEC",
    "GRACE_PERIOD_DAYS",
]
