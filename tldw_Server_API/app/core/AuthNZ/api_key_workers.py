"""Bound API-key derivations before submitting them to the shared CPU thread pool."""

from __future__ import annotations

import asyncio
import threading
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future
from typing import ParamSpec, TypeVar

from tldw_Server_API.app.core.Utils.cpu_bound_handler import get_cpu_thread_pool

_P = ParamSpec("_P")
_T = TypeVar("_T")


class _DerivationSlots:
    """One FIFO across event loops, with no worker threads occupied by waiters."""

    def __init__(self, capacity: int) -> None:
        self._available = capacity
        self._lock = threading.Lock()
        self._waiting: OrderedDict[Future[None], None] = OrderedDict()

    async def acquire(self) -> None:
        """Wait asynchronously. Cancellation racing a handoff passes the slot on."""
        with self._lock:
            if self._available:
                self._available -= 1
                return
            ticket: Future[None] = Future()
            self._waiting[ticket] = None

        try:
            # Only release() completes tickets, even if an asyncio caller goes away.
            await asyncio.shield(asyncio.wrap_future(ticket))
        except asyncio.CancelledError:
            with self._lock:
                if ticket in self._waiting:
                    del self._waiting[ticket]
                    raise
            self.release()
            raise

    def release(self) -> None:
        """Transfer a slot from the worker thread to the oldest waiting caller."""
        with self._lock:
            if not self._waiting:
                self._available += 1
                return
            ticket, _ = self._waiting.popitem(last=False)
        ticket.set_result(None)


# Reserve at most half of the eight shared CPU threads for API-key work.
_slots = _DerivationSlots(capacity=4)


async def run_api_key_kdf(operation: Callable[_P, _T], *args: _P.args, **kwargs: _P.kwargs) -> _T:
    """Keep the slot until actual completion, including after request cancellation."""
    await _slots.acquire()
    try:
        job = get_cpu_thread_pool().submit(operation, *args, **kwargs)
    except BaseException:
        _slots.release()
        raise
    # The executor future, unlike its asyncio wrapper, stays live while running.
    job.add_done_callback(lambda _: _slots.release())
    return await asyncio.wrap_future(job)
