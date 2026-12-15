"""Shared helpers for periodic schedulers (TASK-13517, Batch 5 Stage 4).

Every scheduler (workflows, reminders, recurring questions, automation,
quality evals, claims alerts, reading digest, websub) independently
enumerated all user directories on every rescan. This module provides a
shared TTL cache for that directory enumeration.
"""

from __future__ import annotations

from contextvars import ContextVar
from pathlib import Path
from stat import S_ISDIR
import time

_ENUMERATE_TTL_SECONDS = 60.0
_enumeration_cache: dict[str, tuple[float, list[int]]] = {}
_status_sink: ContextVar[list[bool] | None] = ContextVar("_enumeration_status_sink", default=None)


def _scan_user_ids_with_status(
    base_dir: Path, *, ttl: float = _ENUMERATE_TTL_SECONDS
) -> tuple[list[int], bool]:
    """Enumerate user ids under the user-DB base dir, reporting completeness."""
    try:
        key = str(base_dir.resolve())
    except OSError:
        key = str(base_dir)
    now = time.monotonic()
    cached = _enumeration_cache.get(key)
    if cached and now - cached[0] < ttl:
        return list(cached[1]), True
    user_ids: set[int] = set()
    complete = True
    try:
        if not base_dir.exists():
            _enumeration_cache.pop(key, None)
            return [], False
        for entry in base_dir.iterdir():
            try:
                owner = int(entry.name)
            except ValueError:
                continue
            try:
                if S_ISDIR(entry.stat().st_mode):
                    user_ids.add(owner)
            except FileNotFoundError:
                continue
            except OSError:
                complete = False
    except OSError:
        complete = False
    result = sorted(user_ids)
    if complete:
        _enumeration_cache[key] = (now, result)
    else:
        _enumeration_cache.pop(key, None)
    return list(result), complete


def enumerate_user_ids_cached(base_dir: Path, *, ttl: float = _ENUMERATE_TTL_SECONDS) -> list[int]:
    """Enumerate user ids under the user-DB base dir with a TTL cache.

    Schedulers rescan every ~300s; directory listings rarely change, and with
    U users x N schedulers the repeated iterdir() churn is pure overhead.
    """
    user_ids, complete = _scan_user_ids_with_status(base_dir, ttl=ttl)
    sink = _status_sink.get()
    if sink is not None:
        sink.append(complete)
    return user_ids


def enumerate_user_ids_with_status_cached(
    base_dir: Path, *, ttl: float = _ENUMERATE_TTL_SECONDS
) -> tuple[list[int], bool]:
    """Return ``(user_ids, complete)`` via the shared cache, caching only complete scans."""
    sink: list[bool] = []
    token = _status_sink.set(sink)
    try:
        if ttl == _ENUMERATE_TTL_SECONDS:
            user_ids = enumerate_user_ids_cached(base_dir)
        else:
            user_ids = enumerate_user_ids_cached(base_dir, ttl=ttl)
    finally:
        _status_sink.reset(token)
    complete = sink[-1] if sink else True
    return user_ids, complete


def reset_enumeration_cache() -> None:
    """Test hook: clear the shared enumeration cache."""
    _enumeration_cache.clear()
