"""Exercise Kanban dependency races with deterministic executor gates."""

import asyncio
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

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
