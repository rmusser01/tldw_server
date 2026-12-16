"""Registration-local worker refresh, independent of file parsing and storage."""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


@pytest.fixture
def worker():
    from tldw_Server_API.app.core.Moderation.worker_refresh import WorkerPolicy

    now = [0.0]
    loader = Mock()
    incidents = Mock()
    cache = WorkerPolicy(loader, clock=lambda: now[0], incidents=incidents)
    return cache, loader, incidents, now


def test_refresh_deadline_from_completion_and_recovery(worker):
    from tldw_Server_API.app.core.Moderation.worker_policy import ReloadFailure

    cache, loader, incidents, now = worker
    old = SimpleNamespace(rejects={"private": 1})
    new = SimpleNamespace(rejects={})

    def first(previous, *, force):
        now[0] = 3.0
        return old

    cache.prepare()
    loader.load.side_effect = first
    assert cache.current() is old
    now[0] = 7.99
    assert cache.current() is old
    loader.load.assert_called_once_with(None, force=False)
    loader.load.side_effect = [ReloadFailure("blocklist", "missing"), new, new]
    now[0] = 8.0
    assert cache.current() is old
    now[0] = 12.99
    assert cache.current() is old
    now[0] = 13.0
    assert cache.current() is new
    loader.load.assert_called_with(old, force=True)
    now[0] = 18.0
    assert cache.current() is new
    loader.load.assert_called_with(new, force=False)
    assert incidents.method_calls == [
        call.prepare(),
        call.report("blocklist", "legacy", "legacy"),
        call.report("blocklist", "missing", "retained"),
        call.recover(),
        call.recover(),
    ]


def test_cold_failure_throttled_and_sanitized(worker):
    from tldw_Server_API.app.core.Moderation.worker_policy import ReloadFailure

    cache, loader, incidents, now = worker
    good = SimpleNamespace(rejects={})
    loader.load.side_effect = [ValueError("private"), good]
    for instant in (0, 4.99):
        now[0] = instant
        with pytest.raises(ReloadFailure) as caught:
            cache.current()
        assert "private" not in str(caught.value)
        incidents.report.assert_called_once_with(caught.value.kind, caught.value.reason, "unavailable")
    loader.load.assert_called_once()
    now[0] = 5
    assert cache.current() is good
    loader.load.assert_called_with(None, force=True)
    incidents.recover.assert_called_once_with()


def test_notifications_in_publication_order_without_blocking_refresh(worker):
    cache, loader, incidents, now = worker
    started, release = Event(), Event()
    legacy = SimpleNamespace(rejects={"private": 1})
    healthy = SimpleNamespace(rejects={})
    loader.load.side_effect = [legacy, healthy]

    def blocked(*args):
        started.set()
        release.wait(10)
        raise RuntimeError("private")

    incidents.report.side_effect = blocked
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(cache.current)
        try:
            assert started.wait(3)
            now[0] = 5
            assert pool.submit(cache.current).result(3) is healthy
            incidents.recover.assert_not_called()
        finally:
            release.set()
        assert first.result(3) is legacy
    incidents.recover.assert_called_once_with()


@pytest.mark.asyncio
async def test_async_cold_refusal_survives_storage_outage(worker):
    from tldw_Server_API.app.core.Moderation.worker_policy import ReloadFailure

    cache, loader, incidents, now = worker
    incidents.prepare.side_effect = OSError("private")
    incidents.report.side_effect = OSError("private")
    cache.prepare()
    good = SimpleNamespace(rejects={})
    loader.load.side_effect = [ReloadFailure("user_overrides", "invalid"), good]
    for _ in range(2):
        with pytest.raises(ReloadFailure) as caught:
            await cache.async_current()
        assert (caught.value.kind, caught.value.reason) == ("user_overrides", "invalid")
    loader.load.assert_called_once()
    now[0] = 5
    assert await cache.async_current() is good
    loader.load.assert_called_with(None, force=True)


def test_atomic_replacement_and_restored_signature(make_service, tmp_path):
    from tldw_Server_API.app.core.Moderation.worker_refresh import WorkerPolicy

    make_service()
    path = tmp_path / "bl.txt"
    path.write_text("old -> block\n", encoding="utf-8")
    stamp = path.stat().st_mtime_ns
    now = [0.0]
    cache = WorkerPolicy(clock=lambda: now[0], incidents=Mock())
    old = cache.current()
    now[0] = 5
    assert cache.current() is old
    replacement = tmp_path / "next.txt"
    replacement.write_text("new -> block\n", encoding="utf-8")
    os.utime(replacement, ns=(stamp, stamp))
    replacement.replace(path)
    now[0] = 10
    new = cache.current()
    assert new is not old
    path.rename(replacement)
    now[0] = 15
    assert cache.current() is new
    replacement.rename(path)
    now[0] = 20
    restored = cache.current()
    assert restored is not new
    assert restored.signatures == new.signatures


@pytest.mark.asyncio
async def test_cancelled_owner_and_mixed_waiters_share_one_executor_slot(worker):
    cache, loader, _, _ = worker
    started, release, other_loop = Event(), Event(), Event()
    good = SimpleNamespace(rejects={})

    def blocked(previous, *, force):
        started.set()
        if not release.wait(10):
            raise TimeoutError
        return good

    async def join():
        other_loop.set()
        return await cache.async_current()

    loader.load.side_effect = blocked
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(2) as pool, ThreadPoolExecutor(2) as threads:
        loop.set_default_executor(pool)
        owner = asyncio.create_task(cache.async_current())
        try:
            assert await asyncio.to_thread(started.wait, 3)
            owner.cancel()
            with pytest.raises(asyncio.CancelledError):
                await owner
            sync = threads.submit(cache.current)
            remote = threads.submit(asyncio.run, join())
            assert await asyncio.to_thread(other_loop.wait, 3)
            waiters = [asyncio.create_task(cache.async_current()) for _ in range(20)]
            await asyncio.sleep(0)
            assert await asyncio.wait_for(asyncio.to_thread(lambda: True), 3)
            loader.load.assert_called_once()
        finally:
            release.set()
        assert all(item is good for item in await asyncio.gather(*waiters))
        assert sync.result(3) is remote.result(3) is good
    loader.load.assert_called_once()


@pytest.mark.asyncio
async def test_sync_caller_can_run_queued_owner_on_same_pool(worker):
    cache, loader, _, _ = worker
    loop = asyncio.get_running_loop()
    good = SimpleNamespace(rejects={})
    loader.load.return_value = good
    go = Event()

    def sync():
        go.wait(3)
        return cache.current()

    with ThreadPoolExecutor(1) as pool:
        loop.set_default_executor(pool)
        occupied = loop.run_in_executor(None, sync)
        queued = asyncio.create_task(cache.async_current())
        await asyncio.sleep(0)
        go.set()
        assert await asyncio.wait_for(occupied, 2) is good
        assert await queued is good
    loader.load.assert_called_once()


@pytest.mark.asyncio
async def test_cancelled_queued_job_releases_joiners(worker):
    from tldw_Server_API.app.core.Moderation.worker_policy import ReloadFailure

    cache, loader, _, now = worker
    loop = asyncio.get_running_loop()
    release = Event()
    with ThreadPoolExecutor(1) as pool:
        loop.set_default_executor(pool)
        pool.submit(release.wait, 5)
        queued = asyncio.create_task(cache.async_current())
        await asyncio.sleep(0)
        pool.shutdown(wait=False, cancel_futures=True)
        release.set()
        with pytest.raises(ReloadFailure):
            await asyncio.wait_for(queued, 2)
    with pytest.raises(ReloadFailure):
        cache.current()
    loader.load.assert_not_called()
    now[0] = 5
    good = SimpleNamespace(rejects={})
    loader.load.return_value = good
    assert cache.current() is good
    loader.load.assert_called_once_with(None, force=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_queued", [True, False], ids=["cancelled", "rejected"])
async def test_abandoned_refresh_retains_throttles_and_reports_off_loop(worker, cancel_queued):
    cache, loader, incidents, now = worker
    old, new = SimpleNamespace(rejects={}), SimpleNamespace(rejects={})
    loader.load.side_effect = [old, new]
    assert cache.current() is old
    now[0] = 5
    loop = asyncio.get_running_loop()
    reported = loop.create_future()

    def report(*args):
        loop.call_soon_threadsafe(reported.set_result, get_ident())

    incidents.report.side_effect = report
    release = Event()
    with ThreadPoolExecutor(1) as pool:
        loop.set_default_executor(pool)
        if cancel_queued:
            pool.submit(release.wait, 5)
        else:
            pool.shutdown()
        pending = asyncio.create_task(cache.async_current())
        await asyncio.sleep(0)
        pool.shutdown(wait=False, cancel_futures=True)
        release.set()
        assert await asyncio.wait_for(pending, 2) is old
        assert await asyncio.wait_for(reported, 2) != get_ident()
        now[0] = 9.99
        assert await cache.async_current() is old
        assert cache.current() is old
    incidents.report.assert_called_once_with("config", "internal", "retained")
    loader.load.assert_called_once()
    now[0] = 10
    assert cache.current() is new
    loader.load.assert_called_with(old, force=True)


def test_stalled_writer_coalesces_and_bounds_pending_transitions(worker):
    cache, loader, incidents, now = worker
    started, release = Event(), Event()
    legacy = SimpleNamespace(rejects={"bad": 1})
    healthy = SimpleNamespace(rejects={})

    def blocked():
        started.set()
        release.wait(5)

    incidents.recover.side_effect = blocked
    loader.load.return_value = healthy
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(cache.current)
        try:
            assert started.wait(3)
            for i in range(100):
                now[0] += 5
                loader.load.return_value = legacy if i % 2 else healthy
                cache.current()
            for _ in range(100):
                now[0] += 5
                cache.current()
        finally:
            release.set()
        first.result(3)
    assert 2 <= len(incidents.method_calls) <= 17
    assert incidents.method_calls[-2:] == [
        call.recover(),
        call.report("blocklist", "legacy", "legacy"),
    ]
