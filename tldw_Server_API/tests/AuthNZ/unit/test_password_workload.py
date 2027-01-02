"""Bound password work even when a request is cancelled during hashing."""

import asyncio
import threading

import pytest

from tldw_Server_API.app.core.AuthNZ import password_service


@pytest.mark.asyncio
async def test_cancelled_hash_cannot_free_a_busy_worker(monkeypatch):
    loop = asyncio.get_running_loop()
    release = threading.Event()
    saturated = asyncio.Event()
    extra = threading.Event()
    calls = []
    lock = threading.Lock()
    service = password_service.PasswordService()

    def slow_verify(candidate, old_hash):
        with lock:
            calls.append(candidate)
            if len(calls) == 2:
                loop.call_soon_threadsafe(saturated.set)
            if len(calls) > 2:
                extra.set()
        if not release.wait(timeout=5):
            raise TimeoutError("controlled verification was not released")
        return False, False

    class History:
        async def fetch(self, *_args):
            return [{"password_hash": "synthetic"}]  # nosec B105 - opaque fixture value for the test double

    async def check(name):
        return await service.check_password_history(1, name, History(), is_postgres=True)

    monkeypatch.setattr(service, "verify_password", slow_verify)
    first = asyncio.create_task(check("first"))
    second = asyncio.create_task(check("second"))
    try:
        await asyncio.wait_for(saturated.wait(), timeout=3)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        queued = asyncio.create_task(check("cancelled"))
        third = asyncio.create_task(check("third"))
        assert not await asyncio.to_thread(extra.wait, 0.2)
        queued.cancel()
        with pytest.raises(asyncio.CancelledError):
            await queued
    finally:
        release.set()
    assert await asyncio.wait_for(second, timeout=3)
    assert await asyncio.wait_for(third, timeout=3)
    assert sorted(calls) == ["first", "second", "third"]


@pytest.mark.asyncio
async def test_password_worker_pool_registers_and_rebuilds_after_shutdown():
    from tldw_Server_API.app.core.Utils.executor_registry import shutdown_executor

    first = await password_service.run_password_work(lambda value: f"ok:{value}", "one")
    assert first == "ok:one"
    assert password_service._password_workers._pool is not None

    await shutdown_executor(password_service._PASSWORD_POOL_NAME, wait=False)
    assert password_service._password_workers._pool is None

    second = await password_service.run_password_work(lambda value: f"ok:{value}", "two")
    assert second == "ok:two"
    assert password_service._password_workers._pool is not None
