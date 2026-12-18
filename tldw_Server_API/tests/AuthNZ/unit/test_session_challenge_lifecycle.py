"""SessionManager cold-start ownership and encrypted challenge-cache lifecycle."""

import asyncio
import base64
import os
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from cryptography.fernet import Fernet

from tldw_Server_API.app.core.AuthNZ import session_manager as sm
from tldw_Server_API.app.core.Utils.app_services import AppServices

pytestmark = pytest.mark.asyncio


@pytest.fixture
def services(monkeypatch):
    container = AppServices()
    monkeypatch.setattr(sm, "app_services", lambda: container)
    monkeypatch.setattr(sm.SessionManager, "_ensure_db_pool", AsyncMock(return_value=object()))
    settings = SimpleNamespace(
        SESSION_ENCRYPTION_KEY=Fernet.generate_key(),
        REDIS_URL=None,
        ACCESS_TOKEN_EXPIRE_MINUTES=30,
        REDIS_MAX_CONNECTIONS=2,
        SESSION_CLEANUP_INTERVAL_HOURS=1,
    )
    monkeypatch.setattr(sm, "get_settings", lambda: settings)
    monkeypatch.setattr(sm.SessionManager, "_derive_secret_key_candidates", lambda self: [])
    monkeypatch.setattr(sm, "is_test_mode", lambda: False)
    for name in ("AUTHNZ_SESSION_MANAGER_INLINE_SCHEDULER", "AUTHNZ_SCHEDULER_DISABLED"):
        monkeypatch.delenv(name, raising=False)
    return container


async def test_one_off_loop_preparation_and_ready_publication(services, monkeypatch):
    loop = asyncio.get_running_loop()
    main = threading.get_ident()
    started = asyncio.Event()
    release = threading.Event()
    workers = []
    original = sm.SessionManager._init_encryption

    def slow_prepare(manager):
        workers.append(threading.get_ident())
        loop.call_soon_threadsafe(started.set)
        if workers[-1] != main:
            assert release.wait(5)
        original(manager)

    monkeypatch.setattr(sm.SessionManager, "_init_encryption", slow_prepare)
    pending = [asyncio.create_task(sm.get_session_manager()) for _ in range(12)]
    try:
        await asyncio.wait_for(started.wait(), 5)
        assert services.session_manager is None
        assert len(workers) == 1 and main not in workers
    finally:
        release.set()
        managers = await asyncio.gather(*pending)
    assert all(m is services.session_manager and m._initialized for m in managers)
    assert len(workers) == 1


async def test_failed_db_start_retries_and_migrates_persisted_key(services, monkeypatch, tmp_path):
    key = Fernet.generate_key()
    ciphertext = base64.urlsafe_b64encode(Fernet(key).encrypt(b"legacy")).decode()
    source, dest = tmp_path / "old.key", tmp_path / "api" / "session.key"
    source.write_bytes(key)
    source.chmod(0o600)
    sm.get_settings().SESSION_ENCRYPTION_KEY = None
    monkeypatch.setenv("SESSION_KEY_STORAGE", "api")
    monkeypatch.setattr(sm.SessionManager, "_resolve_api_key_path", lambda self: dest)
    monkeypatch.setattr(sm.SessionManager, "_resolve_project_root_key_path", lambda self: source)
    monkeypatch.setattr(
        sm.SessionManager, "_ensure_db_pool", AsyncMock(side_effect=[RuntimeError("offline"), object()])
    )
    with pytest.raises(RuntimeError, match="offline"):
        await sm.get_session_manager()
    assert services.session_manager is None
    manager = await sm.get_session_manager()
    assert manager.decrypt_token(ciphertext) == "legacy"
    assert dest.exists()
    if os.name != "nt":
        assert dest.stat().st_mode & 0o077 == 0


async def test_failed_redis_client_is_closed_before_fallback(services, monkeypatch):
    sm.get_settings().REDIS_URL = "redis://unused"
    client = AsyncMock()
    client.ping.side_effect = sm.RedisConnectionError("offline")
    monkeypatch.setattr(sm.redis_async, "from_url", lambda *args, **kwargs: client)
    manager = await sm.get_session_manager()
    assert manager.redis_client is None and manager._initialized
    client.close.assert_awaited_once()
    await manager.store_ephemeral_value("mfa", "value", 5)
    assert await manager.consume_ephemeral_value("mfa") == "value"


async def test_live_challenges_do_not_trigger_full_scans(services, monkeypatch):
    # Compare deadlines with an instrumented monotonic reading. All cache
    # operations still use the real dictionaries, deadlines and encryption.
    comparisons = 0

    class Reading(float):
        def __ge__(self, expiry):
            nonlocal comparisons
            comparisons += 1
            return float(self) >= expiry

        def __lt__(self, expiry):
            nonlocal comparisons
            comparisons += 1
            return float(self) < expiry

    clock = SimpleNamespace(monotonic=lambda: Reading(100.0))
    monkeypatch.setattr(sm, "time", clock)
    manager = await sm.get_session_manager()
    cache = manager._ephemeral_cache
    for i in range(1000):
        await manager.store_ephemeral_value(str(i), "private", 1 + i % 5)
    assert len(cache) == 1000
    assert 0 < comparisons <= 2000
    assert cache["0"][0] != "private"
    clock.monotonic = lambda: 105.0
    await manager.store_ephemeral_value("new", "replacement", 10)
    assert 1 < len(cache) < 1001
    for _ in range(100):
        await manager.store_ephemeral_value("new", "replacement", 10)
    assert set(cache) == {"new"}
    await manager.shutdown()
    assert not cache


async def test_replacement_cutoff_and_one_time_consumption(services, monkeypatch):
    clock = SimpleNamespace(monotonic=lambda: 0.0)
    monkeypatch.setattr(sm, "time", clock)
    manager = await sm.get_session_manager()
    manager.redis_client = AsyncMock()
    manager.redis_client.setex.side_effect = sm.RedisError("offline")
    await manager.store_ephemeral_value("oidc", "old", 1)
    manager.redis_client = None
    await manager.store_ephemeral_value("oidc", "fresh", 3)
    await manager.store_ephemeral_value("login", "one-shot", 4)
    clock.monotonic = lambda: 1.0
    await manager.store_ephemeral_value("unused", "short", 1)
    assert await manager.get_ephemeral_value("oidc") == "fresh"
    clock.monotonic = lambda: 3.0
    assert await manager.get_ephemeral_value("oidc") is None
    assert await manager.consume_ephemeral_value("oidc") is None
    results = await asyncio.gather(*(manager.consume_ephemeral_value("login") for _ in range(16)))
    assert results.count("one-shot") == 1 and results.count(None) == 15


async def test_redis_replacement_removes_previous_local_alias(services):
    manager = await sm.get_session_manager()
    await manager.store_ephemeral_value("challenge", "old", 10)
    client = manager.redis_client = AsyncMock()
    await manager.store_ephemeral_value("challenge", "new", 30)
    redis_key, ttl, ciphertext = client.setex.await_args.args
    assert ttl == 30 and redis_key.endswith(":challenge")
    assert manager.decrypt_token(ciphertext) == "new"
    client.eval.return_value = ciphertext
    assert await manager.consume_ephemeral_value("challenge") == "new"
    manager.redis_client = None
    assert await manager.consume_ephemeral_value("challenge") is None


async def test_cancelled_preparation_retains_ownership_until_thread_returns(services, monkeypatch):
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    calls = []
    original = sm.SessionManager._init_encryption

    def prepare(manager):
        calls.append(manager)
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        original(manager)

    monkeypatch.setattr(sm.SessionManager, "_init_encryption", prepare)
    first = asyncio.create_task(sm.get_session_manager())
    await asyncio.wait_for(started.wait(), 5)
    try:
        first.cancel()
        retry = asyncio.create_task(sm.get_session_manager())
        await asyncio.sleep(0)
        first.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        assert services.session_manager_lock.locked()
        assert not first.done() and not retry.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    manager = await retry
    assert len(calls) == 2 and manager is calls[-1] and manager._initialized


async def test_future_deadlines_do_not_accumulate_after_overwrites(services):
    manager = await sm.get_session_manager()
    for ttl in range(1, 1001):
        await manager.store_ephemeral_value("login", str(ttl), ttl)
    assert len(manager._ephemeral_deadlines) < 150
    assert await manager.consume_ephemeral_value("login") == "1000"
    await manager.shutdown()
    assert not manager._ephemeral_deadlines


async def test_scheduled_sweep_drains_inactive_deadlines(services, monkeypatch):
    clock = SimpleNamespace(monotonic=lambda: 1.0)
    monkeypatch.setattr(sm, "time", clock)
    monkeypatch.setattr(sm.AuthnzSessionsRepo, "cleanup_expired_sessions", AsyncMock(return_value=2))
    manager = await sm.get_session_manager()
    for n in range(200):
        await manager.store_ephemeral_value(str(n), "value", 2)
    await manager.store_ephemeral_value("live", "still present", 10)
    clock.monotonic = lambda: 3.0
    assert await manager.cleanup_expired_sessions() == 2
    assert set(manager._ephemeral_cache) == {"live"}
    assert await manager.consume_ephemeral_value("live") == "still present"
