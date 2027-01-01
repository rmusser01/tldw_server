"""Complete the file, history and row effects requested by legacy output retention."""

from __future__ import annotations

import heapq
import sqlite3
import stat
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from tldw_Server_API.app.core.DB_Management import output_purge as store
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError as MediaError
from tldw_Server_API.app.core.DB_Management.media_db.errors import MediaDatabaseFileNotFound
from tldw_Server_API.app.core.exceptions import StoragePathValidationError, StorageUnavailableError
from tldw_Server_API.app.core.Metrics import get_metrics_registry
from tldw_Server_API.app.services.outputs_service import normalize_output_storage_path

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase

_RETRYABLE = (DatabaseError, MediaError, sqlite3.Error, StoragePathValidationError, OSError, RuntimeError, ValueError)


def _file(user_id: int, stored: str) -> Path:
    name = normalize_output_storage_path(user_id, stored)
    return DatabasePaths.get_user_outputs_dir(user_id) / name


def _identity(file: Path) -> list[int] | None:
    try:
        info = file.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise StoragePathValidationError("output_is_not_regular")
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def _deferred(event: str, exc: Exception) -> None:
    """Report only the failed phase and exception class."""
    logger.bind(error_type=type(exc).__name__, event=event).warning("Output retention cleanup deferred")
    try:
        metric = "app_warning_events_total" if event == "file_delete_failed" else "app_exception_events_total"
        get_metrics_registry().increment(metric, labels={"component": "outputs_purge", "event": event})
    except (AttributeError, RuntimeError, TypeError, ValueError):
        logger.debug("Output retention failure metric unavailable")


@contextmanager
def _existing_media_history(
    user_id: int, media_context: Callable[..., AbstractContextManager[MediaDatabase]]
) -> Iterator[MediaDatabase | None]:
    """Open existing owner storage for delivery, yielding None for a confirmed absent SQLite file."""
    path = DatabasePaths.get_media_db_path(user_id)
    with ExitStack() as stack:
        try:
            media = stack.enter_context(media_context("outputs_purge", db_path=str(path), existing_only=True))
        except MediaDatabaseFileNotFound:
            media = None
        yield media


def purge_candidates(
    db: CollectionsDatabase,
    paths: Iterable[tuple[int, str]] | dict[int, str],
    *,
    now_iso: str,
    grace_days: int,
    include_retention: bool,
    delete_files: bool,
    media_context: Callable[..., AbstractContextManager[MediaDatabase]] = managed_media_database,
) -> tuple[int, int]:
    """Resume admitted work with its saved options and return actual row/file removals."""
    user_id = int(db.user_id)

    def describe(stored: str) -> list[int] | str | None:
        try:
            return _identity(_file(user_id, stored))
        except StorageUnavailableError:
            raise
        except StoragePathValidationError as exc:
            # Explicitly unsafe paths retain a locator. A transient OSError rolls back
            # admission, leaving the live row and any subsequent renewal intact.
            if isinstance(exc.__cause__, (OSError, StorageUnavailableError)):
                raise
            return "unverified"

    def unlink(stored: str, expected: list[int] | str) -> bool:
        file = _file(user_id, stored)
        actual = _identity(file)
        if actual is None:
            return False
        if expected == "unverified":
            raise StoragePathValidationError("output_identity_unverified")
        if actual != expected:
            return False
        try:
            file.unlink()
        except FileNotFoundError:
            return False
        return True

    def pending() -> Iterator[tuple[int, None]]:
        try:
            for output_id in store.pending(db):
                yield output_id, None
        except _RETRYABLE as exc:
            _deferred("select_pending_cleanup_failed", exc)

    removed = files_deleted = 0
    due = sorted(paths.items()) if isinstance(paths, dict) else paths
    previous = None
    # Each source advances by ID. A row meeting both deadlines gets one
    # attempt per sweep, even if a later effect fails and leaves it pending.
    for output_id, expected_path in heapq.merge(pending(), due, key=lambda pair: pair[0]):
        if output_id == previous:
            continue
        previous = output_id
        stage = "admit_output_failed"
        try:
            state = store.admit(
                db,
                output_id,
                expected_path=expected_path,
                now_iso=now_iso,
                grace_days=grace_days,
                include_retention=include_retention,
                delete_files=delete_files,
                describe_file=describe,
            )
            if state is None:
                continue
            if state.file is not None:
                stage = "file_delete_failed"
                files_deleted += int(store.finish_file(db, output_id, state, unlink, describe))
                if state.file is not None:
                    continue
            stage = "open_media_failed"
            with _existing_media_history(user_id, media_context) as media:
                stage = "history_update_failed"
                if media is not None and media.has_tts_history_table():
                    watermark = media.get_tts_history_output_watermark(user_id=db.user_id, output_id=output_id)
                    # SQLite can reuse the output ID after a competing worker finishes. A later
                    # history entry can never match an earlier, still-current output's watermark.
                    if not store.confirm_history_owner(db, output_id, state, watermark):
                        continue
                    media.mark_tts_history_artifacts_deleted_for_output(
                        user_id=db.user_id,
                        output_id=output_id,
                        max_history_id=watermark,
                    )
                    # A producer can commit another link while this bounded delivery is in
                    # progress. Keep the original output for the next sweep in that case.
                    if media.get_tts_history_output_watermark(user_id=db.user_id, output_id=output_id):
                        continue
                elif state.linked_history:
                    raise StorageUnavailableError("previously_linked_output_history_unavailable")
            stage = "db_delete_failed"
            removed += int(store.finish(db, output_id, state))
        except _RETRYABLE as exc:
            _deferred(stage, exc)
    return removed, files_deleted
