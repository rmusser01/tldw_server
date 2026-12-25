"""Admission and cancellation for local workflow speech models."""

from __future__ import annotations

import asyncio
import math
import sqlite3
from collections.abc import Callable
from threading import Event
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import (
    BoundedDaemonPool,
    DaemonCapacityError,
    await_bounded_daemon_with_timeout,
)

# Both adapters can load GPU models. A cancelled waiter must not admit a new
# model while native inference is still unwinding in the same process.
_MODEL_POOL = BoundedDaemonPool(1)
_POLL_SECONDS = 0.1
_CANCEL_POLL_SECONDS = 0.25
_CANCEL_CHECK_ERRORS = (OSError, RuntimeError, TimeoutError, LookupError, ValueError, TypeError, sqlite3.Error)


async def cancellation_requested(context: dict[str, Any]) -> bool:
    """The engine cancellation hook can perform a synchronous database read."""
    check = context.get("is_cancelled")
    if not callable(check):
        return False
    try:
        return bool(await asyncio.to_thread(check))
    except _CANCEL_CHECK_ERRORS as exc:
        logger.warning("Workflow speech cancellation check failed ({})", type(exc).__name__)
        return False


async def run_inference(
    config: dict[str, Any],
    context: dict[str, Any],
    infer: Callable[[Callable[[], bool]], dict[str, Any]],
) -> dict[str, Any]:
    """Include queueing in the step deadline and discard late native results."""
    setting = config.get("timeout_seconds")
    timeout = 300.0 if setting is None else float(setting)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Invalid workflow timeout")
    stop = Event()

    entered = Event()

    def invoke() -> dict[str, Any]:
        entered.set()
        return infer(stop.is_set)

    async def dispatch() -> dict[str, Any]:
        while True:
            try:
                result: dict[str, Any] = await await_bounded_daemon_with_timeout(
                    invoke,
                    pool=_MODEL_POOL,
                    name="workflow-speech",
                    timeout_seconds=timeout,
                    timeout_message="Workflow speech inference timed out",
                )
                return result
            except DaemonCapacityError:
                # Contention between workflow loops is safe to retry only
                # before admission. Never replay work inside a provider.
                if entered.is_set():
                    raise
                await asyncio.sleep(_POLL_SECONDS)

    async with asyncio.timeout(timeout):
        if await cancellation_requested(context):
            return {"__status__": "cancelled"}
        worker = asyncio.create_task(dispatch())
        try:
            if callable(context.get("is_cancelled")):
                while not worker.done():
                    await asyncio.wait({worker}, timeout=_CANCEL_POLL_SECONDS)
                    if not worker.done() and await cancellation_requested(context):
                        return {"__status__": "cancelled"}
            return await worker
        finally:
            stop.set()
            if not worker.done():
                worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
