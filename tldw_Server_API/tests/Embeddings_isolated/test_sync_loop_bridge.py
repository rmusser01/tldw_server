"""TASK-13950.222 part 3a: synchronous code reaches the async embeddings runtime through one shared loop thread.

The runtime's connection pools are per event loop, exit cleanup closes only a live loop's clients, and the bridge
(``core/Embeddings/sync_loop_thread.py``) runs ``create_embeddings_batch_async`` for the blocking functions. Nothing
here reaches a provider: the runtime function, an adapter, the engine or ``http_client.fetch`` is stubbed.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import pytest

from tldw_Server_API.app.core.Embeddings import provider_runtime as rt

pytestmark = pytest.mark.unit


def _loop_thread() -> tuple[asyncio.AbstractEventLoop, threading.Thread]:
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, name="test-app-loop", daemon=True)
    thread.start()
    return loop, thread


def _stop_loop(loop: asyncio.AbstractEventLoop, thread: threading.Thread) -> None:
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)
    loop.close()


def _on(loop: asyncio.AbstractEventLoop, coro: Any) -> Any:
    return asyncio.run_coroutine_threadsafe(coro, loop).result(5)


class _Client:
    """A pooled client that records the loop it was made on and the loop that closed it."""

    def __init__(self, **_kwargs: Any) -> None:
        self.created_on = asyncio.get_running_loop()
        self.closed_on: asyncio.AbstractEventLoop | None = None
        self.is_closed = False

    async def aclose(self) -> None:
        self.closed_on = asyncio.get_running_loop()
        self.is_closed = True


# ---- per-loop pools and exit cleanup (design points 1 and 5) ------------------------------------


def test_pools_are_per_loop(monkeypatch):
    monkeypatch.setattr(rt, "_create_async_client", _Client)
    manager = rt.ConnectionPoolManager()
    loop_a, thread_a = _loop_thread()
    loop_b, thread_b = _loop_thread()
    try:
        client_a = _on(loop_a, manager.get_session("openai"))
        client_b = _on(loop_b, manager.get_session("openai"))
        assert client_a is not client_b
        assert (client_a.created_on, client_b.created_on) == (loop_a, loop_b)
        assert _on(loop_a, manager.get_session("openai")) is client_a

        _on(loop_b, manager.close_all())
        assert client_b.closed_on is loop_b
        assert client_a.closed_on is None
        assert _on(loop_a, manager.get_session("openai")) is client_a
    finally:
        _stop_loop(loop_a, thread_a)
        _stop_loop(loop_b, thread_b)


def test_cleanup_on_exit_never_closes_a_client_from_another_loop(monkeypatch):
    async def _no_cache_task() -> None:
        return None

    monkeypatch.setattr(rt, "_create_async_client", _Client)
    manager = rt.ConnectionPoolManager()
    monkeypatch.setattr(rt, "connection_manager", manager)
    monkeypatch.setattr(rt.embedding_cache, "stop_cleanup_task", _no_cache_task)
    loop, thread = _loop_thread()
    client = _on(loop, manager.get_session("openai"))
    _stop_loop(loop, thread)

    rt.cleanup_on_exit()

    assert client.closed_on is None
    assert loop not in getattr(manager, "_loops", {loop: "the single pool dict"})  # dropped, not kept for later
