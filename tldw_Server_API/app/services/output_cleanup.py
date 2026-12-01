"""Complete the file, history and row effects requested by legacy output retention."""

from __future__ import annotations

import sqlite3
import stat
from pathlib import Path

from loguru import logger

from tldw_Server_API.app.core.DB_Management import output_purge as store
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError as MediaError
from tldw_Server_API.app.core.exceptions import StoragePathValidationError, StorageUnavailableError
from tldw_Server_API.app.core.Metrics import get_metrics_registry
from tldw_Server_API.app.services.outputs_service import normalize_output_storage_path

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


def purge_candidates(
    db: CollectionsDatabase,
    paths: dict[int, str],
    *,
    now_iso: str,
    grace_days: int,
    include_retention: bool,
    delete_files: bool,
    mark_history: bool,
    media_context=managed_media_database,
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

    removed = files_deleted = 0
    try:
        pending = store.pending(db)
    except _RETRYABLE as exc:
        _deferred("select_pending_cleanup_failed", exc)
        pending = []
    for output_id in dict.fromkeys((*pending, *paths)):
        stage = "admit_output_failed"
        try:
            state = store.admit(
                db,
                output_id,
                expected_path=paths.get(output_id),
                now_iso=now_iso,
                grace_days=grace_days,
                include_retention=include_retention,
                mark_history=mark_history,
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
            if state.history:
                stage = "open_media_failed"
                with media_context(
                    "outputs_purge",
                    db_path=str(DatabasePaths.get_media_db_path(user_id)),
                    initialize=False,
                ) as media:
                    stage = "history_update_failed"
                    watermark = media.get_tts_history_output_watermark(user_id=db.user_id, output_id=output_id)
                    # SQLite can reuse the output ID after a competing worker finishes. A later
                    # history entry can never match an earlier, still-current output's watermark.
                    if not store.current(db, output_id, state):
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
            stage = "db_delete_failed"
            removed += int(store.finish(db, output_id, state))
        except _RETRYABLE as exc:
            _deferred(stage, exc)
    return removed, files_deleted
