"""Run LLM usage accounting on one event loop (LLM usage accounting spec §5).

The AuthNZ pool is bound to one loop, and on Postgres using it from another
loop recreates it. Accounting writes are therefore scheduled on the server's
loop from wherever the LLM call ran, and never through ``asyncio.run``.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable
from typing import Any

from loguru import logger

_accounting_loop: asyncio.AbstractEventLoop | None = None
# Each scheduled write and the loop it runs on.
_pending: dict[Any, asyncio.AbstractEventLoop] = {}
# Held from choosing the loop until the write is in ``_pending``, so a stop cannot miss a write in between.
_lock = threading.RLock()


def set_accounting_loop(loop: asyncio.AbstractEventLoop | None) -> None:
    """Record the loop accounting runs on (the server's loop, set at startup)."""
    global _accounting_loop
    with _lock:
        _accounting_loop = loop


def get_accounting_loop() -> asyncio.AbstractEventLoop | None:
    """The accounting loop, or None when none was set, it has closed, or it is not running."""
    loop = _accounting_loop
    # A stopped loop would accept a threadsafe hand-off and never run it.
    if loop is None or loop.is_closed() or not loop.is_running():
        return None
    return loop


def _on_done(future: Any) -> None:
    """Forget a finished write and log its failure."""
    _pending.pop(future, None)
    if future.cancelled():
        return
    error = future.exception()
    if error is not None:
        logger.bind(exception_type=type(error).__name__).warning("LLM usage accounting write failed")


def submit_accounting(make_coro: Callable[[], Awaitable[Any]]) -> bool:
    """Schedule ``make_coro()`` on the accounting loop from any thread; never raises.

    Fire-and-forget. Returns False when there is no loop to run it on.
    """
    coro: Any = None
    try:
        try:
            running: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        with _lock:
            target = get_accounting_loop() or running
            if target is None:
                return False
            coro = make_coro()
            future = target.create_task(coro) if running is target else asyncio.run_coroutine_threadsafe(coro, target)
            _pending[future] = target
        future.add_done_callback(_on_done)
        return True
    except Exception as error:  # noqa: BLE001 - accounting must never break an LLM call
        close = getattr(coro, "close", None)
        if callable(close):
            close()
        logger.bind(exception_type=type(error).__name__).warning("LLM usage accounting could not be scheduled")
        return False


async def drain_accounting(timeout: float = 5.0) -> None:
    """Wait until the writes scheduled on this loop have finished, at most ``timeout`` seconds."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop in list(_pending.values()) and loop.time() < deadline:
        await asyncio.sleep(0.01)


async def stop_accounting(previous_loop: asyncio.AbstractEventLoop | None = None) -> None:
    """Hand accounting back to ``previous_loop``, then finish the writes this loop already accepted.

    Call before this loop closes and before the AuthNZ pool does. A write cut off by the close loses
    its row, and on SQLite its open transaction keeps the database locked until the process ends.
    A loop that another app has set since stays.
    """
    with _lock:
        if _accounting_loop is asyncio.get_running_loop():
            set_accounting_loop(previous_loop)
    await drain_accounting()
