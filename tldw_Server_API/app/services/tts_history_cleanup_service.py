"""
TTS history retention cleanup service.

Runs periodic cleanup based on:
  - TTS_HISTORY_RETENTION_DAYS
  - TTS_HISTORY_MAX_ROWS_PER_USER
  - TTS_HISTORY_PURGE_INTERVAL_HOURS
"""
from __future__ import annotations

import asyncio
import contextlib
import os
import sqlite3
import threading
from collections.abc import Iterable
from itertools import takewhile
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.base import (
    DatabaseError as BackendDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import create_media_database
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError as MediaDatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.runtime.backend_resolution import configured_media_backend
from tldw_Server_API.app.core.DB_Management.media_db.runtime.defaults import build_media_runtime_config
from tldw_Server_API.app.core.exceptions import StoragePathValidationError
from tldw_Server_API.app.core.Metrics import get_metrics_registry

_SWEEP_LOCK = threading.Lock()

_TTS_HISTORY_CLEANUP_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    BackendDatabaseError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    MediaDatabaseError,
    OSError,
    PermissionError,
    RuntimeError,
    sqlite3.Error,
    StoragePathValidationError,
    TimeoutError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
)


def _normalize_value(val: str | int | None) -> str | None:
    if val is None:
        return None
    text = str(val).strip()
    if not text or text.lower() in {"none", "null", "nil"}:
        return None
    return text


def _raw_setting(env_name: str, settings_attr: str, default: str | None = None) -> str | None:
    env_val = _normalize_value(os.getenv(env_name))
    if env_val is not None:
        return env_val
    settings_val = _normalize_value(getattr(settings, settings_attr, None))
    if settings_val is not None:
        return settings_val
    return _normalize_value(default)


def _int_setting(env_name: str, settings_attr: str, default: int) -> int:
    raw = _raw_setting(env_name, settings_attr, str(default))
    if raw is None:
        return default
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        logger.bind(error_type=type(exc).__name__).debug(
            f"tts_history_cleanup: invalid {env_name} value"
        )
        return default


def _resolve_cleanup_settings() -> tuple[int, int, int]:
    interval_hours = _int_setting(
        "TTS_HISTORY_PURGE_INTERVAL_HOURS",
        "TTS_HISTORY_PURGE_INTERVAL_HOURS",
        24,
    )
    retention_days = _int_setting(
        "TTS_HISTORY_RETENTION_DAYS",
        "TTS_HISTORY_RETENTION_DAYS",
        90,
    )
    max_rows = _int_setting(
        "TTS_HISTORY_MAX_ROWS_PER_USER",
        "TTS_HISTORY_MAX_ROWS_PER_USER",
        10000,
    )
    return interval_hours, retention_days, max_rows


def _enumerate_user_ids_from_fs() -> list[str]:
    try:
        base = DatabasePaths.get_user_db_base_dir()
    except _TTS_HISTORY_CLEANUP_NONCRITICAL_EXCEPTIONS as exc:
        logger.bind(error_type=type(exc).__name__).debug(
            "tts_history_cleanup: failed to resolve user db base dir"
        )
        return []
    uids: list[str] = []
    try:
        for p in base.iterdir():
            if p.is_dir():
                try:
                    int(p.name)
                    uids.append(p.name)
                except (TypeError, ValueError):
                    logger.debug("tts_history_cleanup: skipping non-int user dir")
    except _TTS_HISTORY_CLEANUP_NONCRITICAL_EXCEPTIONS as exc:
        logger.bind(error_type=type(exc).__name__).debug(
            "tts_history_cleanup: failed to list user dirs"
        )
    if not uids:
        try:
            uids = [str(DatabasePaths.get_single_user_id())]
        except _TTS_HISTORY_CLEANUP_NONCRITICAL_EXCEPTIONS as exc:
            logger.bind(error_type=type(exc).__name__).debug(
                "tts_history_cleanup: single_user_id fallback failed"
            )
            uids = []
    return sorted(set(uids))


def _create_cleanup_db(db_path: str) -> Any:
    return create_media_database(
        client_id="tts_history_cleanup",
        db_path=db_path,
        existing_only=True,
    )


def _record_failure(event: str) -> None:
    """Report a sweep or per-user failure without including identifiers in metric labels."""
    try:
        get_metrics_registry().increment(
            "app_exception_events_total",
            labels={"component": "tts_history_cleanup", "event": event},
        )
    except _TTS_HISTORY_CLEANUP_NONCRITICAL_EXCEPTIONS:
        logger.debug("metrics increment failed for tts_history_cleanup")


def _purge_with_db(db: Any, user_ids: Iterable[str], retention_days: int, max_rows: int) -> int:
    removed_total = 0
    for uid in user_ids:
        try:
            removed = db.purge_tts_history_for_user(
                user_id=str(uid),
                retention_days=retention_days,
                max_rows=max_rows,
            )
            removed_total += removed
        except _TTS_HISTORY_CLEANUP_NONCRITICAL_EXCEPTIONS as exc:
            logger.bind(error_type=type(exc).__name__).debug(f"tts_history_cleanup: purge failed for user {uid}")
            _record_failure("user_cleanup_failed")
    return removed_total


def _sweep_history(retention_days: int, max_rows: int, stopping: threading.Event) -> int:
    """Own all synchronous discovery and database handles on one thread, one user at a time."""
    default_uid = DatabasePaths.get_single_user_id()
    default_path = str(DatabasePaths.get_media_db_path(default_uid))
    failed_uid = None
    probe = None
    try:
        probe = _create_cleanup_db(default_path)
        try:
            if stopping.is_set():
                return 0
            if probe.backend_type.name.lower() == "postgresql":
                users = takewhile(lambda _: not stopping.is_set(), probe.list_tts_history_user_ids())
                return _purge_with_db(probe, users, retention_days, max_rows)
        finally:
            probe.close_connection()
    except _TTS_HISTORY_CLEANUP_NONCRITICAL_EXCEPTIONS as exc:
        if probe is None:
            # The factory can require a shared backend even if live settings changed.
            runtime = build_media_runtime_config()
            if runtime.postgres_content_mode or configured_media_backend(runtime.default_config) != BackendType.SQLITE:
                raise
        elif probe.backend_type.name.lower() != "sqlite":
            raise
        failed_uid = str(default_uid)
        if not isinstance(exc, FileNotFoundError):
            logger.bind(error_type=type(exc).__name__).debug("tts_history_cleanup: default user database unavailable")
            _record_failure("user_cleanup_failed")

    if stopping.is_set():
        return 0
    removed = 0
    for uid in _enumerate_user_ids_from_fs():
        if stopping.is_set():
            break
        if uid == failed_uid:
            continue
        try:
            db = _create_cleanup_db(str(DatabasePaths.get_media_db_path(uid)))
            try:
                removed += _purge_with_db(db, [uid], retention_days, max_rows)
            finally:
                db.close_connection()
        except FileNotFoundError:
            continue
        except _TTS_HISTORY_CLEANUP_NONCRITICAL_EXCEPTIONS as exc:
            logger.bind(error_type=type(exc).__name__).debug("tts_history_cleanup: user database unavailable")
            _record_failure("user_cleanup_failed")
    return removed


async def _run_cleanup_pass(retention_days: int, max_rows: int, stop_event: asyncio.Event | None) -> int:
    """Signal the worker between users and await its active database operation on shutdown."""
    started = threading.Event()
    stopping = threading.Event()

    def sweep() -> int:
        started.set()
        if stopping.is_set() or not _SWEEP_LOCK.acquire(blocking=False):
            return 0
        try:
            return _sweep_history(retention_days, max_rows, stopping)
        finally:
            _SWEEP_LOCK.release()

    worker = asyncio.create_task(asyncio.to_thread(sweep))
    stop_waiter = asyncio.create_task(stop_event.wait()) if stop_event is not None else None
    cancelled = False
    try:
        # Cancelling a to_thread wrapper cannot stop a running purge. Even repeated
        # cancellation must leave the connection with its owner through close.
        while not worker.done():
            try:
                tasks = {worker, stop_waiter} if stop_waiter and not stop_waiter.done() else {worker}
                await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            except asyncio.CancelledError:
                cancelled = True
            if cancelled or (stop_waiter and stop_waiter.done()):
                stopping.set()
                if not started.is_set():
                    worker.cancel()
                    if cancelled:
                        raise asyncio.CancelledError
                    return 0
    finally:
        if stop_waiter is not None:
            stop_waiter.cancel()
            await asyncio.wait({stop_waiter})
    if cancelled:
        if not worker.cancelled():
            worker.exception()
        raise asyncio.CancelledError
    return worker.result()


async def run_tts_history_cleanup_loop(stop_event: asyncio.Event | None = None) -> None:
    interval_hours, retention_days, max_rows = _resolve_cleanup_settings()

    if interval_hours <= 0 or (retention_days <= 0 and max_rows <= 0):
        logger.info("TTS history cleanup disabled by settings")
        return

    interval_sec = max(60, interval_hours * 3600)
    initial_delay = min(interval_sec, 60)
    if stop_event is not None:
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(stop_event.wait(), timeout=initial_delay)
        if stop_event.is_set():
            return
    else:
        await asyncio.sleep(initial_delay)

    while True:
        if stop_event is not None and stop_event.is_set():
            break
        try:
            removed_total = await _run_cleanup_pass(retention_days, max_rows, stop_event)
            if removed_total:
                logger.info(f"TTS history cleanup removed={removed_total}")
        except _TTS_HISTORY_CLEANUP_NONCRITICAL_EXCEPTIONS as exc:
            logger.bind(error_type=type(exc).__name__).debug("TTS history cleanup loop failed")
            _record_failure("cleanup_failed")

        if stop_event is not None:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(stop_event.wait(), timeout=interval_sec)
        else:
            await asyncio.sleep(interval_sec)
