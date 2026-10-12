"""Shared helpers for periodic schedulers (TASK-13517, Batch 5 Stage 4).

Every scheduler (workflows, reminders, recurring questions, automation,
quality evals, claims alerts, reading digest, websub) independently
enumerated all user directories and re-registered unchanged APScheduler
jobs on every rescan. These helpers cache the enumeration and skip
re-registration when a job's arguments are unchanged.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

_ENUMERATE_TTL_SECONDS = 60.0
_enumeration_cache: dict[str, tuple[float, list[int]]] = {}


def enumerate_user_ids_cached(base_dir: Path, *, ttl: float = _ENUMERATE_TTL_SECONDS) -> list[int]:
    """Enumerate user ids under the user-DB base dir with a TTL cache.

    Schedulers rescan every ~300s; directory listings rarely change, and with
    U users x N schedulers the repeated iterdir() churn is pure overhead.
    """
    key = str(base_dir)
    now = time.monotonic()
    cached = _enumeration_cache.get(key)
    if cached and now - cached[0] < ttl:
        return cached[1]
    user_ids: set[int] = set()
    try:
        if base_dir.exists():
            for entry in base_dir.iterdir():
                if entry.is_dir():
                    try:
                        user_ids.add(int(entry.name))
                    except ValueError:
                        continue
    except OSError:
        pass
    result = sorted(user_ids)
    _enumeration_cache[key] = (now, result)
    return result


def job_signature(*args: Any, **kwargs: Any) -> str:
    """Stable hash of a scheduled job's arguments for unchanged-job detection."""
    try:
        payload = json.dumps({"args": args, "kwargs": kwargs}, sort_keys=True, default=str)
    except (TypeError, ValueError):
        payload = repr((args, kwargs))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def reset_enumeration_cache() -> None:
    """Test hook: clear the shared enumeration cache."""
    _enumeration_cache.clear()
