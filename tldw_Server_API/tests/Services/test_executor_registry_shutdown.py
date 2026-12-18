from __future__ import annotations

import asyncio
from concurrent.futures import Executor

import pytest


pytestmark = pytest.mark.unit


class _RecordingExecutor(Executor):
    def __init__(self, name: str, shutdown_order: list[str]) -> None:
        self._name = name
        self._shutdown_order = shutdown_order

    def shutdown(self, wait: bool = True, cancel_futures: bool = True) -> None:
        del wait, cancel_futures
        self._shutdown_order.append(self._name)


def test_snapshot_registered_executors_exposes_registered_names() -> None:
    from tldw_Server_API.app.core.Utils.executor_registry import (
        register_executor,
        snapshot_registered_executors,
        unregister_executor,
    )

    shutdown_order: list[str] = []
    first = _RecordingExecutor("alpha", shutdown_order)
    second = _RecordingExecutor("beta", shutdown_order)
    register_executor("alpha", first)
    register_executor("beta", second)

    try:
        snapshot = dict(snapshot_registered_executors())

        assert snapshot["alpha"] is first
        assert snapshot["beta"] is second
    finally:
        unregister_executor("alpha")
        unregister_executor("beta")


@pytest.mark.asyncio
async def test_shutdown_all_registered_executors_shuts_db_pool_down_last() -> None:
    from tldw_Server_API.app.core.Utils.executor_registry import (
        register_executor,
        shutdown_all_registered_executors,
        unregister_executor,
    )

    shutdown_order: list[str] = []
    db_executor = _RecordingExecutor("db_thread_pool", shutdown_order)
    cpu_thread_executor = _RecordingExecutor("cpu_thread_pool", shutdown_order)
    cpu_process_executor = _RecordingExecutor("cpu_process_pool", shutdown_order)
    register_executor("db_thread_pool", db_executor)
    register_executor("cpu_thread_pool", cpu_thread_executor)
    register_executor("cpu_process_pool", cpu_process_executor)

    try:
        await shutdown_all_registered_executors()
        assert shutdown_order == ["cpu_thread_pool", "cpu_process_pool", "db_thread_pool"]
    finally:
        unregister_executor("db_thread_pool")
        unregister_executor("cpu_thread_pool")
        unregister_executor("cpu_process_pool")


class _RebuiltDuringShutdown(Executor):
    """An executor that work arriving mid-shutdown builds again, registering it under the same name."""

    def __init__(self, name: str, replacement: Executor | None = None) -> None:
        self._name = name
        self._replacement = replacement

    def shutdown(self, wait: bool = True, cancel_futures: bool = True) -> None:
        from tldw_Server_API.app.core.Utils.executor_registry import register_executor

        del wait, cancel_futures
        register_executor(self._name, self._replacement or self)


@pytest.mark.parametrize("rebuilt_as", ["the-same-object", "a-new-executor"])
def test_an_executor_registered_again_during_its_shutdown_stays_registered(
    monkeypatch: pytest.MonkeyPatch, rebuilt_as: str
) -> None:
    """A pool that a request rebuilds while the app shuts it down must be shut down by the next shutdown too.

    The registry used to unregister the name after the shutdown, dropping
    whatever had been registered under it meanwhile.
    """
    from tldw_Server_API.app.core.Utils import executor_registry

    monkeypatch.setattr(executor_registry, "_executors", {})
    replacement = _RecordingExecutor("rebuilt", []) if rebuilt_as == "a-new-executor" else None
    executor = _RebuiltDuringShutdown("drains", replacement)
    executor_registry.register_executor("drains", executor)

    executor_registry.shutdown_executor_sync("drains")

    assert dict(executor_registry.snapshot_registered_executors()) == {"drains": replacement or executor}


def test_an_executor_shut_down_without_a_rebuild_is_unregistered(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.Utils import executor_registry

    monkeypatch.setattr(executor_registry, "_executors", {})
    executor_registry.register_executor("alpha", _RecordingExecutor("alpha", []))

    executor_registry.shutdown_executor_sync("alpha")

    assert executor_registry.snapshot_registered_executors() == ()


def test_the_drain_pool_rebuilt_by_a_drain_during_its_shutdown_is_registered_for_the_next_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Sync.v2.outbox_drainer import REQUEST_DRAIN_POOL_NAME, _RequestDrainPool
    from tldw_Server_API.app.core.Utils import executor_registry

    monkeypatch.setattr(executor_registry, "_executors", {})
    pool = _RequestDrainPool()
    assert pool.submit(lambda: "before").result(timeout=5) == "before"
    shut_down = pool.shutdown

    def shutdown_then_a_drain_arrives(wait: bool = True, *, cancel_futures: bool = False) -> None:
        shut_down(wait, cancel_futures=cancel_futures)
        assert pool.submit(lambda: "during").result(timeout=5) == "during"

    pool.shutdown = shutdown_then_a_drain_arrives  # type: ignore[method-assign]
    try:
        executor_registry.shutdown_executor_sync(REQUEST_DRAIN_POOL_NAME)

        assert dict(executor_registry.snapshot_registered_executors()) == {REQUEST_DRAIN_POOL_NAME: pool}
    finally:
        shut_down()
