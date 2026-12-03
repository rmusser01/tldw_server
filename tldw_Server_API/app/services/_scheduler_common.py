"""Shared helpers for periodic schedulers (TASK-13517, Batch 5 Stage 4).

Every scheduler (workflows, reminders, recurring questions, automation,
quality evals, claims alerts, reading digest, websub) independently
enumerated all user directories on every rescan. This module provides a
shared TTL cache for that directory enumeration.
"""

from __future__ import annotations

import time
from pathlib import Path

_ENUMERATE_TTL_SECONDS = 60.0
_enumeration_cache: dict[str, tuple[float, list[int]]] = {}


def enumerate_user_ids_cached(base_dir: Path, *, ttl: float = _ENUMERATE_TTL_SECONDS) -> list[int]:
    """Enumerate user ids under the user-DB base dir with a TTL cache.

    Schedulers rescan every ~300s; directory listings rarely change, and with
    U users x N schedulers the repeated iterdir() churn is pure overhead.
    """
    try:
        key = str(base_dir.resolve())
    except OSError:
        key = str(base_dir)
    now = time.monotonic()
    cached = _enumeration_cache.get(key)
    if cached and now - cached[0] < ttl:
        return list(cached[1])
    user_ids: set[int] = set()
    try:
        if not base_dir.exists():
            return []
        for entry in base_dir.iterdir():
            if entry.is_dir():
                try:
                    user_ids.add(int(entry.name))
                except ValueError:
                    continue
    except OSError:
        return []
    result = sorted(user_ids)
    _enumeration_cache[key] = (now, result)
    return list(result)


def reset_enumeration_cache() -> None:
    """Test hook: clear the shared enumeration cache."""
    _enumeration_cache.clear()
