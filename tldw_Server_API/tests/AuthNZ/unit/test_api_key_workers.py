"""The resolver and manager share backpressure even when callers disconnect."""

from __future__ import annotations

import asyncio
import hashlib
import threading

import pytest

from tldw_Server_API.app.core.AuthNZ import api_key_crypto, key_resolution
from tldw_Server_API.app.core.AuthNZ.api_key_manager import APIKeyManager, invalidate_api_key_verify_cache
from tldw_Server_API.app.core.AuthNZ.repos.api_keys_repo import AuthnzApiKeysRepo
from tldw_Server_API.app.core.Utils.cpu_bound_handler import get_cpu_thread_pool

pytestmark = [pytest.mark.unit, pytest.mark.asyncio, pytest.mark.concurrent]


class _KeyLookup:
    """An immediate key lookup keeps the order independent of database scheduling."""

    pool = object()

    def __init__(self, encoded: str) -> None:
        self.encoded = encoded

    async def fetchone(self, query: str, key_id: str, status: str) -> dict | None:
        if key_id == "deadbeefcafe" and status == "active":
            return {"id": 11, "user_id": 7, "key_hash": self.encoded}
        return None


class _Derivations:
    """Stop real derivations in flight, with a failsafe for loop-blocking regressions."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.loop = asyncio.get_running_loop()
        self.loop_thread = threading.get_ident()
        self.started = asyncio.Queue()
        self.release = threading.Event()
        self.lock = threading.Lock()
        self.running = self.peak = self.submitted = 0
        self.real = hashlib.pbkdf2_hmac
        self.submit = get_cpu_thread_pool().submit
        monkeypatch.setattr(hashlib, "pbkdf2_hmac", self.derive)
        monkeypatch.setattr(get_cpu_thread_pool(), "submit", self.count_submission)

    def count_submission(self, *args, **kwargs):
        self.submitted += 1
        return self.submit(*args, **kwargs)

    def derive(self, *args, **kwargs) -> bytes:
        thread = threading.get_ident()
        with self.lock:
            self.running += 1
            self.peak = max(self.peak, self.running)
        try:
            self.loop.call_soon_threadsafe(self.started.put_nowait, thread)
            if thread != self.loop_thread and not self.release.wait(timeout=10):
                raise TimeoutError("API-key worker did not receive the release signal")
            return self.real(*args, **kwargs)
        finally:
            with self.lock:
                self.running -= 1


async def test_both_verifiers_share_capacity_and_cancellation_keeps_running_slots(monkeypatch):
    key = api_key_crypto.format_api_key("deadbeefcafe", "synthetic")
    pool = _KeyLookup(api_key_crypto.kdf_hash_api_key(key, iterations=1_234))

    async def get_pool():
        return pool

    monkeypatch.setattr(key_resolution, "get_db_pool", get_pool)
    invalidate_api_key_verify_cache()
    manager = APIKeyManager()
    repo = AuthnzApiKeysRepo(pool)
    work = _Derivations(monkeypatch)
    resolve = key_resolution.resolve_api_key_by_hash
    active = [
        asyncio.create_task(manager._verify_new_format_key(key, "deadbeefcafe", repo)),
        *(asyncio.create_task(resolve(key)) for _ in range(3)),
    ]
    queued = []
    try:
        threads = [await asyncio.wait_for(work.started.get(), timeout=5) for _ in active]
        assert work.loop_thread not in threads
        assert work.running == 4
        queued = [asyncio.create_task(resolve(key)) for _ in range(3)]
        # A request that needs no KDF still completes while all workers are occupied.
        missing = api_key_crypto.format_api_key("aaaabbbbcccc", "absent")
        assert await asyncio.wait_for(resolve(missing), timeout=2) is None
        assert work.submitted == 4

        active[0].cancel()
        queued[0].cancel()
        for cancelled in (active[0], queued[0]):
            with pytest.raises(asyncio.CancelledError):
                await cancelled
        await asyncio.sleep(0)
        assert work.submitted == 4
        assert work.running == 4
    finally:
        work.release.set()
        results = await asyncio.gather(*active, *queued, return_exceptions=True)
        invalidate_api_key_verify_cache()

    assert work.peak == 4
    assert work.submitted == 6
    assert [results[i] for i in (1, 2, 3, 5, 6)] == [{"id": 11, "user_id": 7}] * 5
    assert await resolve(key + "-wrong") is None


async def test_cancelled_handoff_advances_next_waiter():
    from tldw_Server_API.app.core.AuthNZ.api_key_workers import _DerivationSlots

    slots = _DerivationSlots(capacity=1)
    await slots.acquire()
    first = asyncio.create_task(slots.acquire())
    second = asyncio.create_task(slots.acquire())
    await asyncio.sleep(0)
    assert not first.done() and not second.done()
    slots.release()
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    await asyncio.wait_for(second, timeout=2)
    slots.release()


async def test_submission_and_worker_failures_return_capacity(monkeypatch):
    from tldw_Server_API.app.core.AuthNZ import api_key_workers

    monkeypatch.setattr(api_key_workers, "_slots", api_key_workers._DerivationSlots(capacity=1))

    def fail(*args):
        raise RuntimeError("synthetic failure")

    with monkeypatch.context() as failing:
        failing.setattr(get_cpu_thread_pool(), "submit", fail)
        with pytest.raises(RuntimeError, match="synthetic failure"):
            await api_key_workers.run_api_key_kdf(str, 1)

    with pytest.raises(RuntimeError, match="synthetic failure"):
        await asyncio.wait_for(api_key_workers.run_api_key_kdf(fail), timeout=2)
    assert await asyncio.wait_for(api_key_workers.run_api_key_kdf(str, 1), timeout=2) == "1"
