"""Shared bounded guest log transport for Lima and Firecracker."""

from __future__ import annotations

import os
import time

from loguru import logger

from ..streams import RunStreamHub

_DEFAULT_LIMIT = 10 * 1024 * 1024


def guest_log_limit() -> int:
    """Use the existing positive Lima limit for both Linux guest runners."""
    try:
        limit = int(os.getenv("SANDBOX_MAX_LOG_BYTES", str(_DEFAULT_LIMIT)))
    except ValueError:
        return _DEFAULT_LIMIT
    return limit if limit > 0 else _DEFAULT_LIMIT


def tail_guest_log(hub: RunStreamHub, run_id: str, log_path: str, stop_flag: dict[str, bool]) -> None:
    """Publish one bounded cursor through the last bytes written before stop."""
    limit = guest_log_limit()
    remaining = limit + 1
    try:
        while True:
            stopped = stop_flag.get("stop", False)
            try:
                handle = open(log_path, "rb")
                break
            except FileNotFoundError:
                if stopped:
                    return
                time.sleep(0.05)
        with handle:
            while remaining:
                stopped = stop_flag.get("stop", False)
                chunk = handle.read(min(64 * 1024, remaining))
                if chunk:
                    hub.publish_stdout(run_id, chunk, limit)
                    remaining -= len(chunk)
                elif stopped:
                    return
                else:
                    time.sleep(0.05)
    except (OSError, ValueError, RuntimeError) as exc:
        logger.warning("Guest log reader stopped for run {}: {}", run_id, exc)
