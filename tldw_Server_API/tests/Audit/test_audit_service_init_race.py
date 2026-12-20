"""Exercise audit initialization deadlines and loop ownership under competing requests."""

import asyncio
import gc
import weakref
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.api.v1.API_Deps import Audit_DB_Deps as audit_deps
from tldw_Server_API.app.core.Audit import unified_audit_service as audit
from tldw_Server_API.app.core.Audit.unified_audit_service import UnifiedAuditService
from tldw_Server_API.app.core.exceptions import ServiceInitializationError, ServiceInitializationTimeoutError


@pytest.fixture(autouse=True)
def isolate_registry(monkeypatch, tmp_path):
    """Use an independent registry and DB path for each race."""
    monkeypatch.setattr(audit_deps, "_STATE_BY_LOOP", weakref.WeakKeyDictionary())
    monkeypatch.setattr(audit_deps, "settings", {"AUDIT_STORAGE_MODE": "per_user"})
    monkeypatch.setattr(audit_deps.DatabasePaths, "get_audit_db_path", lambda uid: tmp_path / f"audit_{uid}.db")


@pytest.mark.parametrize("shutdown", [None, "user", "all"])
def test_retired_loops_are_collectible(shutdown, monkeypatch):
    """An empty state must not pin its loop, and teardown retires even a still-live loop."""
    evictions = Mock()
    monkeypatch.setattr(audit_deps, "_handle_cache_eviction", evictions)

    async def retire():
        loop = asyncio.get_running_loop()
        state = audit_deps._state_for_loop()
        if shutdown:
            service = await audit_deps.get_or_create_audit_service_for_user_id(123)
            assert state.cache.get(123) is service
            if shutdown == "user":
                await audit_deps.shutdown_user_audit_service(123)
            else:
                await audit_deps.shutdown_all_audit_services()
            assert service.owner_loop is None
            assert loop not in audit_deps._STATE_BY_LOOP
        return weakref.ref(loop)

    loops = [asyncio.run(retire()) for _ in range(3)]
    gc.collect()
    assert all(ref() is None for ref in loops)
    assert not audit_deps._STATE_BY_LOOP
    evictions.assert_not_called()


@pytest.mark.asyncio
async def test_explicit_shutdown_does_not_also_schedule_eviction(monkeypatch):
    evictions = Mock()
    monkeypatch.setattr(audit_deps, "_handle_cache_eviction", evictions)
    await audit_deps.get_or_create_audit_service_for_user_id(123)
    summary = await audit_deps.shutdown_user_audit_service(123)
    assert summary.stopped == 1
    evictions.assert_not_called()


@pytest.mark.asyncio
async def test_init_timeout_does_not_duplicate_service(monkeypatch):
    """A queued request may exhaust its own budget without cancelling a longer winner."""
    started = asyncio.Event()
    release = asyncio.Event()
    service = UnifiedAuditService()
    calls = 0

    async def slow_create(user_id):
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return service

    monkeypatch.setattr(audit_deps, "_create_audit_service_for_user", slow_create)
    task = asyncio.create_task(audit_deps.get_or_create_audit_service_for_user_id(123))
    await asyncio.wait_for(started.wait(), timeout=1)
    monkeypatch.setitem(audit_deps.settings, "AUDIT_INIT_TIMEOUT_SECONDS", 0.1)
    try:
        with pytest.raises(ServiceInitializationTimeoutError):
            await audit_deps.get_or_create_audit_service_for_user_id(123)
        assert calls == 1
    finally:
        release.set()
    assert await task is await audit_deps.get_or_create_audit_service_for_user_id(123)
    await audit_deps.shutdown_all_audit_services()


@pytest.mark.asyncio
async def test_deadline_rejects_late_result_and_bounds_winner_and_waiter(monkeypatch):
    """Even a factory that suppresses cancellation must not publish or block its caller."""
    monkeypatch.setitem(audit_deps.settings, "AUDIT_INIT_TIMEOUT_SECONDS", 0.1)
    started = asyncio.Event()
    release = asyncio.Event()
    stopped = asyncio.Event()
    service = UnifiedAuditService()
    service.stop = AsyncMock(side_effect=stopped.set)

    async def slow_create(user_id):
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            await release.wait()
        return service

    factory = AsyncMock(side_effect=slow_create)
    monkeypatch.setattr(audit_deps, "_create_audit_service_for_user", factory)
    get = audit_deps.get_or_create_audit_service_for_user_id
    first = asyncio.create_task(get(123))
    await asyncio.wait_for(started.wait(), timeout=1)
    waiter = asyncio.create_task(get(123))
    try:
        done, pending = await asyncio.wait({first, waiter}, timeout=1)
        assert not pending
        for task in done:
            with pytest.raises(ServiceInitializationTimeoutError):
                task.result()
        factory.assert_awaited_once()
    finally:
        release.set()
        await asyncio.gather(first, waiter, return_exceptions=True)
    await asyncio.wait_for(stopped.wait(), timeout=1)
    service.stop.assert_awaited_once()
    assert audit_deps._state_for_loop().cache.get(123) is None
    retry = UnifiedAuditService()
    monkeypatch.setattr(audit_deps, "_create_audit_service_for_user", AsyncMock(return_value=retry))
    assert await get(123) is retry
    await audit_deps.shutdown_all_audit_services()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["cancel", "error", "user", "all", "cross_loop"])
async def test_partial_initialization_stops_on_owner_loop(action, tmp_path, monkeypatch):
    """Interrupt initialization after real SQLite pooling and workers have started."""
    started = asyncio.Event()
    release = asyncio.Event()
    owner = asyncio.get_running_loop()
    service = UnifiedAuditService(db_path=str(tmp_path / "pool.db"), inline_io=False)
    initialize = service.initialize
    stop = service.stop
    stops = []

    async def delayed_init():
        await initialize()
        started.set()
        if action == "error":
            raise RuntimeError("initialization failed")
        await release.wait()

    async def record_stop():
        stops.append(asyncio.get_running_loop())
        await stop()

    monkeypatch.setattr(service, "initialize", delayed_init)
    monkeypatch.setattr(service, "stop", record_stop)
    monkeypatch.setattr(audit_deps, "UnifiedAuditService", lambda **kw: service)
    get = audit_deps.get_or_create_audit_service_for_user_id
    key = None if action == "all" else 123
    first = asyncio.create_task(audit_deps._get_or_create_audit_service_for_key(key))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        if action == "cancel":
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        elif action == "error":
            with pytest.raises(RuntimeError, match="initialization failed"):
                await first
        else:
            waiter = asyncio.create_task(audit_deps._get_or_create_audit_service_for_key(key))
            await asyncio.sleep(0)
            if action == "user":
                await audit_deps.shutdown_user_audit_service(123)
            elif action == "cross_loop":
                await asyncio.to_thread(asyncio.run, audit_deps.shutdown_all_audit_services())
            else:
                await audit_deps.shutdown_all_audit_services()
            release.set()
            for task in (first, waiter):
                with pytest.raises(ServiceInitializationError, match="shutdown"):
                    await asyncio.wait_for(task, timeout=2)
        await audit_deps.shutdown_all_audit_services()
        assert stops == [owner]
        assert service.owner_loop is None
        assert service._db_pool is None
        assert service._flush_task is service._cleanup_task is service._replay_task is None
        assert not audit_deps._STATE_BY_LOOP
        retry = UnifiedAuditService()
        monkeypatch.setattr(audit_deps, "_create_audit_service_for_user", AsyncMock(return_value=retry))
        assert await get(123) is retry
    finally:
        release.set()
        if service.owner_loop:
            await stop()
        await audit_deps.shutdown_all_audit_services()


@pytest.mark.asyncio
async def test_cancel_during_pool_configuration_closes_unpublished_connection(monkeypatch):
    service = UnifiedAuditService(inline_io=False)
    connection = AsyncMock()
    monkeypatch.setattr(audit.aiosqlite, "connect", AsyncMock(return_value=connection))
    monkeypatch.setattr(audit, "configure_sqlite_connection_async", AsyncMock(side_effect=asyncio.CancelledError))
    with pytest.raises(asyncio.CancelledError):
        await service._ensure_db_pool()
    connection.close.assert_awaited_once()
    assert service._db_pool is None


@pytest.mark.asyncio
async def test_shutdown_does_not_cancel_cleanup_after_initialization_failure(monkeypatch):
    service = UnifiedAuditService()
    stopping = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()

    async def slow_stop():
        stopping.set()
        await release.wait()
        finished.set()

    monkeypatch.setattr(service, "initialize", AsyncMock(side_effect=RuntimeError("failed init")))
    monkeypatch.setattr(service, "stop", AsyncMock(side_effect=slow_stop))
    monkeypatch.setattr(audit_deps, "UnifiedAuditService", lambda **kw: service)
    first = asyncio.create_task(audit_deps.get_or_create_audit_service_for_user_id(123))
    await asyncio.wait_for(stopping.wait(), timeout=1)
    shutdown = asyncio.create_task(audit_deps.shutdown_all_audit_services())
    try:
        await asyncio.sleep(0)
        await asyncio.sleep(0)
    finally:
        release.set()
    await asyncio.wait_for(shutdown, timeout=1)
    with pytest.raises(ServiceInitializationError, match="shutdown"):
        await first
    assert finished.is_set()
    service.stop.assert_awaited_once()


@pytest.mark.asyncio
async def test_concurrent_shutdown_drains_unpublished_result_once(monkeypatch):
    """A factory returning during cancellation must yield its result to just one stopper."""
    started = asyncio.Event()
    service = UnifiedAuditService()
    service.stop = AsyncMock()

    async def create(user_id):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return service

    monkeypatch.setattr(audit_deps, "_create_audit_service_for_user", create)
    first = asyncio.create_task(audit_deps.get_or_create_audit_service_for_user_id(123))
    await asyncio.wait_for(started.wait(), timeout=1)
    await asyncio.wait_for(
        asyncio.gather(audit_deps.shutdown_all_audit_services(), audit_deps.shutdown_user_audit_service(123)),
        timeout=1,
    )
    with pytest.raises(ServiceInitializationError, match="shutdown"):
        await first
    service.stop.assert_awaited_once()
    assert not audit_deps._STATE_BY_LOOP


@pytest.mark.asyncio
async def test_waiter_observes_winner_timeout_without_starting_a_second_factory(monkeypatch):
    started = asyncio.Event()

    async def create(user_id):
        started.set()
        await asyncio.Event().wait()

    factory = AsyncMock(side_effect=create)
    monkeypatch.setattr(audit_deps, "_create_audit_service_for_user", factory)
    monkeypatch.setitem(audit_deps.settings, "AUDIT_INIT_TIMEOUT_SECONDS", 0.1)
    get = audit_deps.get_or_create_audit_service_for_user_id
    first = asyncio.create_task(get(123))
    await asyncio.wait_for(started.wait(), timeout=1)
    monkeypatch.setitem(audit_deps.settings, "AUDIT_INIT_TIMEOUT_SECONDS", 0.3)
    waiter = asyncio.create_task(get(123))
    for task in (first, waiter):
        with pytest.raises(ServiceInitializationTimeoutError):
            await asyncio.wait_for(task, timeout=1)
    await audit_deps.shutdown_all_audit_services()
    factory.assert_awaited_once()


@pytest.mark.asyncio
async def test_shutdown_handles_closed_owner_loop_and_recovers_completed_service():
    """Closed owner loops with stale pending initializations must not crash shutdown or leak services."""
    live_service = UnifiedAuditService()
    live_service.stop = AsyncMock()
    live_state = audit_deps._state_for_loop()
    live_state.cache[10] = live_service

    recovered_service = UnifiedAuditService()
    recovered_service.stop = AsyncMock()

    def _build_closed_loop_state():
        dead_loop = asyncio.new_event_loop()
        try:
            async def _complete_service():
                return recovered_service

            done_task = dead_loop.create_task(_complete_service())
            dead_loop.run_until_complete(done_task)

            async def _hang():
                await asyncio.Event().wait()

            pending_task = dead_loop.create_task(_hang())
            dead_state = audit_deps._LoopState(loop=dead_loop, cache=audit_deps._build_cache())
            done_pending = audit_deps._Initialization(done_task)
            stuck_pending = audit_deps._Initialization(pending_task)
            dead_state.initializing_users[20] = done_pending
            dead_state.initializing_users[21] = stuck_pending
            with audit_deps._STATE_LOCK:
                audit_deps._STATE_BY_LOOP[dead_loop] = dead_state
            pending_task.cancel()
            try:
                dead_loop.run_until_complete(pending_task)
            except asyncio.CancelledError:
                pass
            return dead_loop, done_pending, stuck_pending
        finally:
            dead_loop.close()

    dead_loop, done_pending, stuck_pending = await asyncio.to_thread(_build_closed_loop_state)

    summary = await audit_deps.shutdown_all_audit_services(raise_on_error=False)
    assert summary.error_count == 0
    assert summary.timeout_count == 0
    assert summary.stopped == 2
    live_service.stop.assert_awaited_once()
    recovered_service.stop.assert_awaited_once()
    assert done_pending.finished.done()
    assert stuck_pending.finished.done()
    assert dead_loop not in audit_deps._STATE_BY_LOOP

