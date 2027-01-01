"""Process-wide TTS manager initialization, publication and shutdown contracts."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import pytest_asyncio

from tldw_Server_API.app.core.TTS import tts_config
from tldw_Server_API.app.core.TTS import tts_resource_manager as resources


@pytest_asyncio.fixture
async def isolated_manager(monkeypatch):
    monkeypatch.setattr(resources, "_resource_manager", None)
    monkeypatch.setattr(resources._manager_state, "shutdown", None)
    yield
    await resources.close_resource_manager()


@pytest.fixture
def detection(monkeypatch):
    for flag in ("MINIMAL_TEST_APP", "TLDW_TEST_MODE"):
        monkeypatch.delenv(flag, raising=False)
    performance = SimpleNamespace(
        memory_warning_threshold=80,
        memory_critical_threshold=90,
        max_connections_per_provider=10,
        connection_timeout=60,
        model_cache_max_entries=None,
    )
    read = Mock(return_value=SimpleNamespace(performance=performance))
    device = Mock(return_value=SimpleNamespace(total_memory=24 * 1024**3))
    cuda = SimpleNamespace(is_available=Mock(return_value=True), get_device_properties=device)
    mps = SimpleNamespace(is_available=Mock(return_value=False))
    monkeypatch.setattr(tts_config, "get_tts_config", read)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(backends=SimpleNamespace(mps=mps), cuda=cuda))
    return read, mps.is_available, cuda.is_available, device


@pytest.mark.asyncio
async def test_warm_calls_skip_all_config_and_hardware_detection(isolated_manager, detection):
    _, _, _, device = detection
    first = await resources.get_resource_manager()
    assert (first.config["model_cache_max_entries"], device.call_args.args) == (2, (0,))
    for _ in range(10):
        assert await resources.get_resource_manager() is first
    assert await resources.get_resource_manager({"model_cache_max_entries": 9}) is first
    assert [counter.call_count for counter in detection] == [1, 1, 1, 1]

    await resources.reset_resource_manager()
    explicit = await resources.get_resource_manager({"model_cache_max_entries": 3})
    assert explicit.config == {"model_cache_max_entries": 3}
    assert await resources.get_resource_manager() is explicit
    assert [counter.call_count for counter in detection] == [1, 1, 1, 1]

    await resources.reset_resource_manager()
    assert await resources.get_resource_manager() is not explicit
    assert [counter.call_count for counter in detection] == [2, 2, 2, 2]


@pytest.mark.asyncio
async def test_cold_callers_wait_for_one_fully_initialized_manager(isolated_manager, detection, monkeypatch):
    started, release = asyncio.Event(), asyncio.Event()
    initialize = resources.TTSResourceManager.initialize
    starts = []

    async def paused(manager):
        starts.append(manager)
        started.set()
        await release.wait()
        await initialize(manager)

    monkeypatch.setattr(resources.TTSResourceManager, "initialize", paused)
    owner = asyncio.create_task(resources.get_resource_manager())
    await started.wait()
    readers = [asyncio.create_task(resources.get_resource_manager()) for _ in range(8)]
    try:
        await asyncio.sleep(0)
        assert resources.get_existing_resource_manager() is None
        assert all(not reader.done() for reader in readers)
    finally:
        release.set()
        results = await asyncio.gather(owner, *readers)
    manager = results[0]
    assert starts == [manager]
    assert all(result is manager for result in results)
    assert [counter.call_count for counter in detection] == [1, 1, 1, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True], ids=["failure", "cancellation"])
async def test_partial_start_is_cleaned_and_retryable(isolated_manager, monkeypatch, cancel):
    init = resources.TTSResourceManager.initialize
    started = asyncio.Event()
    attempts = []

    async def partial_start(manager):
        attempts.append(manager)
        await init(manager)
        if len(attempts) == 1:
            started.set()
            if cancel:
                await asyncio.Event().wait()
            raise RuntimeError("startup failed")

    monkeypatch.setattr(resources.TTSResourceManager, "initialize", partial_start)
    owner = asyncio.create_task(resources.get_resource_manager({"model_cache_max_entries": 2}))
    await started.wait()
    if cancel:
        owner.cancel()
    with pytest.raises(asyncio.CancelledError if cancel else RuntimeError):
        await owner
    assert resources.get_existing_resource_manager() is None
    assert attempts[0].memory_monitor._monitor_task.done()
    assert attempts[0]._session_cleanup_task.done()

    ready = await resources.get_resource_manager({"model_cache_max_entries": 4})
    assert len(attempts) == 2 and attempts[1] is ready
    assert ready.config["model_cache_max_entries"] == 4


@pytest.mark.asyncio
async def test_reset_withdraws_the_manager_and_waits_for_shutdown_before_replacement(isolated_manager, monkeypatch):
    first = await resources.get_resource_manager({"model_cache_max_entries": 3})
    shutdown = resources.TTSResourceManager.shutdown
    started, release = asyncio.Event(), asyncio.Event()

    async def paused(manager):
        started.set()
        await release.wait()
        await shutdown(manager)

    monkeypatch.setattr(resources.TTSResourceManager, "shutdown", paused)
    closing = asyncio.create_task(resources.reset_resource_manager())
    await started.wait()
    replacement = asyncio.create_task(resources.get_resource_manager({"model_cache_max_entries": 4}))
    try:
        await asyncio.sleep(0)
        assert resources.get_existing_resource_manager() is None
        assert not replacement.done()
    finally:
        release.set()
        await closing
        second = await replacement
    assert second is not first
    assert second.config["model_cache_max_entries"] == 4
    assert first.memory_monitor._monitor_task.done()


def test_contended_start_and_reset_in_successive_event_loops(monkeypatch):
    monkeypatch.setattr(resources, "_resource_manager", None)
    monkeypatch.setattr(resources._manager_state, "shutdown", None)
    original = resources.TTSResourceManager.initialize

    async def yield_during_start(manager):
        await asyncio.sleep(0)
        await original(manager)

    monkeypatch.setattr(resources.TTSResourceManager, "initialize", yield_during_start)

    async def lifetime():
        try:
            first, second = await asyncio.gather(*(resources.get_resource_manager({}) for _ in range(2)))
            assert first is second
            return first
        finally:
            await resources.reset_resource_manager()

    assert asyncio.run(lifetime()) is not asyncio.run(lifetime())


@pytest.mark.asyncio
async def test_waiter_cancellation_leaves_owner_and_reset_intact(isolated_manager, monkeypatch):
    started, release = asyncio.Event(), asyncio.Event()
    original = resources.TTSResourceManager.initialize

    async def wait_until_released(manager):
        started.set()
        await release.wait()
        await original(manager)

    monkeypatch.setattr(resources.TTSResourceManager, "initialize", wait_until_released)
    first = asyncio.create_task(resources.get_resource_manager({"model_cache_max_entries": 5}))
    await started.wait()
    waiter = asyncio.create_task(resources.get_resource_manager())
    closing = asyncio.create_task(resources.close_resource_manager())
    try:
        await asyncio.sleep(0)
        assert not closing.done()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
    finally:
        release.set()
        manager = await first
        await closing
    assert manager.config["model_cache_max_entries"] == 5
    assert manager.memory_monitor._monitor_task.done()
    assert resources.get_existing_resource_manager() is None


@pytest.mark.asyncio
async def test_failed_shutdown_is_retried_before_replacement(isolated_manager, monkeypatch):
    first = await resources.get_resource_manager({"model_cache_max_entries": 3})
    original = resources.TTSResourceManager.shutdown
    attempts = []

    async def fail_once(manager):
        attempts.append(manager)
        if len(attempts) == 1:
            raise RuntimeError("shutdown failed")
        await original(manager)

    monkeypatch.setattr(resources.TTSResourceManager, "shutdown", fail_once)
    with pytest.raises(RuntimeError, match="shutdown failed"):
        await resources.reset_resource_manager()
    assert resources.get_existing_resource_manager() is None
    second = await resources.get_resource_manager({"model_cache_max_entries": 4})
    assert attempts == [first, first]
    assert first._session_cleanup_task.done()
    assert second is not first


@pytest.mark.asyncio
async def test_other_loop_can_wait_for_the_same_startup(isolated_manager, monkeypatch):
    owner_loop = asyncio.get_running_loop()
    started, release, waiting = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original = resources.TTSResourceManager.initialize

    async def paused(manager):
        started.set()
        await release.wait()
        await original(manager)

    async def foreign_get():
        owner_loop.call_soon_threadsafe(waiting.set)
        return await resources.get_resource_manager({"model_cache_max_entries": 8})

    monkeypatch.setattr(resources.TTSResourceManager, "initialize", paused)
    first = asyncio.create_task(resources.get_resource_manager({"model_cache_max_entries": 2}))
    await started.wait()
    second = asyncio.create_task(asyncio.to_thread(lambda: asyncio.run(foreign_get())))
    try:
        await asyncio.wait_for(waiting.wait(), timeout=5)
        assert not second.done()
    finally:
        release.set()
    manager, other = await asyncio.wait_for(asyncio.gather(first, second), timeout=5)
    assert manager is other
    assert manager.config["model_cache_max_entries"] == 2


@pytest.mark.asyncio
async def test_foreign_reset_finishes_shutdown_on_the_owning_loop(isolated_manager):
    manager = await resources.get_resource_manager({"model_cache_max_entries": 3})
    await asyncio.wait_for(asyncio.to_thread(lambda: asyncio.run(resources.reset_resource_manager())), timeout=5)
    assert resources.get_existing_resource_manager() is None
    assert manager.memory_monitor._monitor_task.done()
    assert manager._session_cleanup_task.done()


@pytest.mark.asyncio
async def test_foreign_reset_falls_back_when_owning_loop_closes_mid_shutdown(isolated_manager, monkeypatch):
    manager = await resources.get_resource_manager({"model_cache_max_entries": 3})
    running = True

    class _ClosingLoop:
        def is_running(self) -> bool:
            return running

    owner = _ClosingLoop()
    resources._manager_state.shutdown = (manager, owner)
    submitted = []

    def fail_closed(coro, loop):
        nonlocal running
        submitted.append((coro, loop))
        running = False
        raise RuntimeError("Event loop is closed")

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", fail_closed)
    await resources.reset_resource_manager()

    assert len(submitted) == 1
    assert submitted[0][1] is owner
    assert submitted[0][0].cr_frame is None
    assert resources.get_existing_resource_manager() is None
    assert resources._manager_state.shutdown is None
    assert manager.memory_monitor._monitor_task.done()
    assert manager._session_cleanup_task.done()


@pytest.mark.asyncio
async def test_foreign_reset_reraises_runtime_error_when_owning_loop_stays_running(isolated_manager, monkeypatch):
    manager = await resources.get_resource_manager({"model_cache_max_entries": 3})
    running = True

    class _RunningLoop:
        def is_running(self) -> bool:
            return running

    owner = _RunningLoop()
    resources._manager_state.shutdown = (manager, owner)
    submitted = []

    def fail_while_running(coro, loop):
        submitted.append((coro, loop))
        raise RuntimeError("unexpected cross-loop failure")

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", fail_while_running)
    try:
        with pytest.raises(RuntimeError, match="unexpected cross-loop failure"):
            await resources.reset_resource_manager()
        assert len(submitted) == 1
        assert submitted[0][1] is owner
        assert submitted[0][0].cr_frame is None
        assert resources._manager_state.shutdown == (manager, owner)
    finally:
        running = False
        await resources.close_resource_manager()
    assert resources._manager_state.shutdown is None
    assert manager.memory_monitor._monitor_task.done()
    assert manager._session_cleanup_task.done()
