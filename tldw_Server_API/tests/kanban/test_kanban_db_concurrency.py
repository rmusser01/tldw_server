"""Exercise Kanban dependency races with deterministic executor gates."""

import asyncio
import contextlib
import threading
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor

import pytest
from cachetools import LRUCache
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.API_Deps import kanban_deps as deps

pytestmark = pytest.mark.asyncio
get_db = deps._get_or_init_db_instance


class Database:
    """Expose disposal without opening files."""

    def __init__(self) -> None:
        self.closed = threading.Event()

    def close(self) -> None:
        self.closed.set()


@pytest.fixture(autouse=True)
def cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Isolate the dependency and allow two owners to progress in parallel."""
    monkeypatch.setattr(deps, "_kanban_db_instances", LRUCache(maxsize=2))
    monkeypatch.setattr(deps, "_kanban_db_health_checks", {})
    monkeypatch.setattr(deps, "_kanban_db_pending", {})
    monkeypatch.setattr(
        deps,
        "_KANBAN_HEALTH",
        {
            "init_attempts": 0,
            "init_failures": 0,
            "last_init_ms": None,
            "last_error": None,
            "last_success_ts": None,
            "last_failure_ts": None,
            "cached_instances": 0,
        },
    )
    monkeypatch.setattr(deps, "_KANBAN_RECENT_INIT_FAILURES", deque(maxlen=deps._KANBAN_HEALTH_MAX_RECENT_FAILURES))
    monkeypatch.setattr(deps, "_KANBAN_INIT_TIMEOUT_SECS", 5)
    monkeypatch.setattr(deps, "_KANBAN_INSTANCE_HEALTHCHECK_TTL_SECS", 60)
    with ThreadPoolExecutor(max_workers=4) as executor:
        monkeypatch.setattr(deps, "_get_kanban_executor", lambda: executor)
        yield
        deps.close_all_kanban_db_instances()


async def wait_for_gate(event: threading.Event) -> None:
    """Bound test failures without waiting on the event loop thread."""
    assert await asyncio.to_thread(event.wait, 3)


async def test_owner_burst_and_independent_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    started, release = threading.Event(), threading.Event()
    calls = []

    def create(owner: int) -> Database:
        calls.append(owner)
        if owner == 1:
            started.set()
            release.wait(5)
        return Database()

    monkeypatch.setattr(deps, "_create_kanban_db", create)
    tasks = [asyncio.create_task(get_db(1)) for _ in range(20)]
    other = asyncio.create_task(get_db(2))
    try:
        await wait_for_gate(started)
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[0]
        # No same-owner waiters should occupy the other executor slots.
        await asyncio.wait_for(other, timeout=3)
    finally:
        release.set()
    results = await asyncio.gather(*tasks[1:])
    assert (await other) not in results
    assert sorted(calls) == [1, 2]
    assert all(db is results[0] for db in results)
    assert await get_db(1) is results[0]


@pytest.mark.parametrize("healthy", [True, False])
async def test_expired_probe_and_rebuild_are_shared(monkeypatch: pytest.MonkeyPatch, healthy: bool) -> None:
    current = Database()
    deps._kanban_db_instances["kanban::1"] = current
    started, release = threading.Event(), threading.Event()
    probes = []

    def probe(db: Database) -> bool:
        probes.append(db)
        started.set()
        release.wait(5)
        return healthy

    monkeypatch.setattr(deps, "_health_check_instance", probe)
    monkeypatch.setattr(deps, "_create_kanban_db", lambda owner: Database())
    tasks = [asyncio.create_task(get_db(1)) for _ in range(20)]
    await wait_for_gate(started)
    release.set()
    results = await asyncio.gather(*tasks)
    assert probes == [current]
    assert (results[0] is current) == healthy
    assert all(db is results[0] for db in results)
    assert await get_db(1) is results[0]


async def test_shared_failure_allows_next_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = []

    def fail(owner: int) -> Database:
        attempts.append(owner)
        raise RuntimeError("unavailable")

    monkeypatch.setattr(deps, "_create_kanban_db", fail)
    errors = await asyncio.gather(*(get_db(1) for _ in range(20)), return_exceptions=True)
    assert all(isinstance(exc, HTTPException) and exc.status_code == 500 for exc in errors)
    assert attempts == [1]
    monkeypatch.setattr(deps, "_create_kanban_db", lambda owner: Database())
    assert isinstance(await get_db(1), Database)


async def test_late_constructor_is_closed_after_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    old, replacement = Database(), Database()
    release = threading.Event()

    def slow(owner: int) -> Database:
        release.wait(5)
        return old

    monkeypatch.setattr(deps, "_KANBAN_INIT_TIMEOUT_SECS", 0.1)
    monkeypatch.setattr(deps, "_create_kanban_db", slow)
    try:
        with pytest.raises(HTTPException) as error:
            await get_db(1)
        assert error.value.status_code == 503
        monkeypatch.setattr(deps, "_create_kanban_db", lambda owner: replacement)
        monkeypatch.setattr(deps, "_KANBAN_INIT_TIMEOUT_SECS", 5)
        assert await get_db(1) is replacement
    finally:
        release.set()
    await wait_for_gate(old.closed)
    assert await get_db(1) is replacement


async def test_late_probe_cannot_displace_newer_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    old, replacement = Database(), Database()
    deps._kanban_db_instances["kanban::1"] = old
    started, release = threading.Event(), threading.Event()

    def probe(db: Database) -> bool:
        started.set()
        release.wait(5)
        return False

    monkeypatch.setattr(deps, "_health_check_instance", probe)
    monkeypatch.setattr(deps, "_create_kanban_db", lambda owner: Database())
    task = asyncio.create_task(get_db(1))
    await wait_for_gate(started)
    deps._kanban_db_instances["kanban::1"] = replacement
    release.set()
    assert await task is replacement
    assert deps._kanban_db_instances["kanban::1"] is replacement


async def test_lru_does_not_retain_health_timestamps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(deps, "_create_kanban_db", lambda owner: Database())
    for owner in range(8):
        await get_db(owner)
    assert set(deps._kanban_db_health_checks) == set(deps._kanban_db_instances) == {"kanban::6", "kanban::7"}


async def test_shutdown_retires_an_in_progress_constructor(monkeypatch: pytest.MonkeyPatch) -> None:
    old = Database()
    started, release = threading.Event(), threading.Event()

    def create(owner: int) -> Database:
        started.set()
        release.wait(5)
        return old

    monkeypatch.setattr(deps, "_create_kanban_db", create)
    task = asyncio.create_task(get_db(1))
    await wait_for_gate(started)
    deps.close_all_kanban_db_instances()
    release.set()
    with pytest.raises(HTTPException) as error:
        await task
    assert error.value.status_code == 503
    assert old.closed.is_set()
    assert not deps._kanban_db_instances
    assert not deps._kanban_db_pending


async def test_other_loop_can_join_and_outlive_first_waiter(monkeypatch: pytest.MonkeyPatch) -> None:
    started, release, joined = threading.Event(), threading.Event(), threading.Event()
    calls = []

    def create(owner: int) -> Database:
        calls.append(owner)
        started.set()
        release.wait(5)
        return Database()

    async def join() -> Database:
        asyncio.get_running_loop().call_soon(joined.set)
        return await get_db(1)

    monkeypatch.setattr(deps, "_create_kanban_db", create)
    first = asyncio.create_task(get_db(1))
    await wait_for_gate(started)
    second = asyncio.create_task(asyncio.to_thread(asyncio.run, join()))
    try:
        await wait_for_gate(joined)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
    finally:
        release.set()
    assert await second is await get_db(1)
    assert calls == [1]


async def test_shutdown_before_scheduled_work_prevents_reopening(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def create(owner: int) -> Database:
        calls.append(owner)
        return Database()

    monkeypatch.setattr(deps, "_create_kanban_db", create)
    task = asyncio.create_task(get_db(1))
    asyncio.get_running_loop().call_soon(deps.close_all_kanban_db_instances)
    with pytest.raises(HTTPException) as error:
        await task
    assert error.value.status_code == 503
    assert calls == []


async def test_plain_dict_and_zero_maxsize_cache_do_not_crash_or_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    created = [Database(), Database()]
    monkeypatch.setattr(deps, "_create_kanban_db", lambda owner: created[owner - 1])

    monkeypatch.setattr(deps, "_kanban_db_instances", {})
    first = await get_db(1)
    assert first is created[0]
    assert deps._kanban_db_instances["kanban::1"] is first
    assert deps._KANBAN_HEALTH["cached_instances"] == 1

    monkeypatch.setattr(deps, "_kanban_db_instances", LRUCache(maxsize=0))
    monkeypatch.setattr(deps, "_kanban_db_health_checks", {})
    second = await get_db(2)
    assert second is created[1]
    assert not second.closed.is_set()
    assert len(deps._kanban_db_instances) == 0


async def test_stale_done_failed_future_is_not_reused(monkeypatch: pytest.MonkeyPatch) -> None:
    failed: Future[Database] = Future()
    failed.set_exception(HTTPException(status_code=500, detail="stale"))
    deps._kanban_db_pending["kanban::1"] = (failed, asyncio.get_running_loop())
    fresh = Database()
    monkeypatch.setattr(deps, "_create_kanban_db", lambda owner: fresh)

    assert await get_db(1) is fresh


async def test_already_completed_future_callback_does_not_deadlock(monkeypatch: pytest.MonkeyPatch) -> None:
    fresh = Database()

    def immediate_future(coro, loop):
        coro.close()
        done: Future[Database] = Future()
        done.set_result(fresh)
        return done

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", immediate_future)
    assert await asyncio.wait_for(get_db(1), timeout=2) is fresh
    assert "kanban::1" not in deps._kanban_db_pending


async def test_stale_generation_with_newer_cached_instance_raises_503(monkeypatch: pytest.MonkeyPatch) -> None:
    old, replacement = Database(), Database()
    started, release = threading.Event(), threading.Event()

    def create(owner: int) -> Database:
        started.set()
        release.wait(5)
        return old

    monkeypatch.setattr(deps, "_create_kanban_db", create)
    task = asyncio.create_task(get_db(1))
    await wait_for_gate(started)
    deps.close_all_kanban_db_instances()
    deps._kanban_db_instances["kanban::1"] = replacement
    release.set()
    with pytest.raises(HTTPException) as error:
        await task
    assert error.value.status_code == 503
    assert old.closed.is_set()
    assert deps._kanban_db_instances["kanban::1"] is replacement
    assert deps._KANBAN_HEALTH["init_attempts"] == 0


async def test_cancelled_initiating_loop_retries_on_surviving_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    started, release, joined = threading.Event(), threading.Event(), threading.Event()
    created: list[Database] = []

    def create(owner: int) -> Database:
        db = Database()
        created.append(db)
        if len(created) == 1:
            started.set()
            release.wait(5)
        return db

    async def initiator() -> None:
        task = asyncio.create_task(get_db(1))
        await wait_for_gate(started)
        await wait_for_gate(joined)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Exiting asyncio.run cancels the background _refresh_kanban_db task on this loop.

    monkeypatch.setattr(deps, "_create_kanban_db", create)
    other_loop = asyncio.create_task(asyncio.to_thread(asyncio.run, initiator()))
    try:
        await wait_for_gate(started)
        survivor = asyncio.create_task(get_db(1))
        await asyncio.sleep(0)
        joined.set()
        await other_loop
        result = await asyncio.wait_for(survivor, timeout=3)
    finally:
        release.set()
    assert len(created) == 2
    assert result is created[1]
    assert not result.closed.is_set()
    await wait_for_gate(created[0].closed)


async def test_closed_owner_loop_pending_future_is_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    stale: Future[Database] = Future()
    closed_loop = asyncio.new_event_loop()
    closed_loop.close()
    deps._kanban_db_pending["kanban::1"] = (stale, closed_loop)
    fresh = Database()
    monkeypatch.setattr(deps, "_create_kanban_db", lambda owner: fresh)

    assert await asyncio.wait_for(get_db(1), timeout=2) is fresh


async def test_executor_shutdown_cancelling_queued_work_returns_503_without_reopening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started, release, queued_submitted = threading.Event(), threading.Event(), threading.Event()
    calls: list[int] = []

    def create(owner: int) -> Database:
        calls.append(owner)
        if owner == 1:
            started.set()
            release.wait(5)
        return Database()

    monkeypatch.setattr(deps, "_create_kanban_db", create)
    single_worker = ThreadPoolExecutor(max_workers=1)
    real_submit = single_worker.submit

    def gated_submit(fn, *args, **kwargs):
        fut = real_submit(fn, *args, **kwargs)
        if args and args[0] == 2:
            queued_submitted.set()
        return fut

    monkeypatch.setattr(single_worker, "submit", gated_submit)
    monkeypatch.setattr(deps, "_get_kanban_executor", lambda: single_worker)
    try:
        blocker = asyncio.create_task(get_db(1))
        await wait_for_gate(started)
        queued = asyncio.create_task(get_db(2))
        await wait_for_gate(queued_submitted)
        single_worker.shutdown(wait=False, cancel_futures=True)
        with pytest.raises(HTTPException) as error:
            await asyncio.wait_for(queued, timeout=2)
        assert error.value.status_code == 503
        assert calls == [1]
    finally:
        release.set()
        with contextlib.suppress(HTTPException, asyncio.CancelledError):
            await blocker
        single_worker.shutdown(wait=True)


async def test_executor_shutdown_before_submit_returns_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed_executor = ThreadPoolExecutor(max_workers=1)
    closed_executor.shutdown(wait=True)
    monkeypatch.setattr(deps, "_get_kanban_executor", lambda: closed_executor)
    with pytest.raises(HTTPException) as error:
        await asyncio.wait_for(get_db(1), timeout=2)
    assert error.value.status_code == 503
    assert "kanban::1" not in deps._kanban_db_pending


def test_close_kanban_db_ignores_object_without_close() -> None:
    deps._close_kanban_db(object(), "kanban::99")  # type: ignore[arg-type]  # test non-closable stub
