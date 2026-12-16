"""Exercise cache invalidation while the session database remains authoritative."""

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
from redis.exceptions import RedisError

from tldw_Server_API.app.core.AuthNZ import session_manager as sessions
from tldw_Server_API.tests.helpers.session_redis import FakeRedis

pytestmark = pytest.mark.asyncio


@pytest.fixture
def manager(monkeypatch):
    service = sessions.SessionManager()
    service._initialized = True
    service.redis_client = FakeRedis()
    monkeypatch.setattr(service, "_ensure_db_pool", AsyncMock(return_value=object()))
    return service


def future(minutes=60):
    return datetime.now(timezone.utc) + timedelta(minutes=minutes)


@pytest.mark.parametrize("by_owner", [True, False])
async def test_clear_only_target_aliases(manager, by_owner):
    cache = manager.redis_client
    expires = future()
    for i in range(1000, 2000):
        await manager._cache_session(str(i), i, i, expires)
    await manager._cache_session("first", 7, 1, expires)
    await manager._cache_session("alias", 7, 1, future(10))
    await manager._cache_session("second", 7, 2, future(5))
    cache.calls.clear()

    if by_owner:
        await manager._clear_user_sessions_cache(7)
    else:
        await manager._clear_session_cache(1)

    assert not any(op in {"scan", "get"} for op, _ in cache.calls)
    assert len(cache.calls) < 20
    assert "session:first" not in cache.kv
    assert "session:alias" not in cache.kv
    assert ("session:second" in cache.kv) is not by_owner
    assert all(f"session:{i}" in cache.kv for i in range(1000, 2000))


async def test_short_lived_entries_cannot_shorten_indexes(manager):
    cache = manager.redis_client
    await manager._cache_session("long", 7, 1, future())
    await manager._cache_session("short", 7, 1, future(2))
    await manager._cache_session("other", 7, 2, future(1))
    await manager._cache_session("expired", 7, 2, future(-1))
    assert "session:expired" not in cache.kv
    assert sum(ttl > 3500 for ttl in cache.ttls.values()) == 2
    assert sum(max(scores.values()) > future(55).timestamp() for scores in cache.scores.values()) == 2


@pytest.mark.parametrize("payload", ["{", "[]", "null", '{"session_id": "broken"}'])
async def test_bad_legacy_hint_is_a_miss(manager, payload):
    manager.redis_client.kv["session:old"] = payload
    assert await manager._get_cached_session("old") is None


async def test_late_legacy_writer_cannot_restore_a_rotated_token(manager, monkeypatch):
    cache = manager.redis_client
    repo = AsyncMock()
    monkeypatch.setattr(sessions, "AuthnzSessionsRepo", lambda _: repo)
    winner = manager.hash_token("new-access")
    old = manager.hash_token("presented")
    repo.fetch_session_for_validation_by_id.return_value = {
        "id": 1, "user_id": 7, "token_hash": winner, "user_active": True, "expires_at": future()
    }
    repo.fetch_session_for_validation_by_token_hash.return_value = None
    await manager._cache_session(old, 7, 1, future())
    stale = cache.kv[f"session:{old}"]
    await asyncio.gather(manager._clear_session_cache(1), manager._clear_user_sessions_cache(7))
    await manager._cache_session(winner, 7, 1, future())
    cache.kv[f"session:{old}"] = stale

    assert await manager.validate_session("presented") is None
    repo.normalize_session_token_hash.assert_not_awaited()
    repo.update_last_activity.assert_not_awaited()
    assert f"session:{winner}" in cache.kv
    assert f"session:{old}" not in cache.kv


async def test_cache_outage_falls_back_to_database(manager, monkeypatch):
    repo = AsyncMock()
    monkeypatch.setattr(sessions, "AuthnzSessionsRepo", lambda _: repo)
    current = manager.hash_token("current-access")
    monkeypatch.setattr(manager, "_token_hash_candidates", lambda _: [current])
    repo.fetch_session_for_validation_by_token_hash.return_value = {
        "id": 1, "user_id": 7, "token_hash": current, "user_active": True, "expires_at": future()
    }
    cache = manager.redis_client
    cache.get = AsyncMock(side_effect=RedisError())
    pipeline = cache.pipeline()
    pipeline.execute = AsyncMock(side_effect=RedisError())
    monkeypatch.setattr(cache, "pipeline", lambda **_: pipeline)

    await manager._clear_session_cache(1)
    await manager._clear_user_sessions_cache(7)
    assert (await manager.validate_session("presented"))["id"] == 1
    repo.fetch_session_for_validation_by_token_hash.assert_awaited_once_with(current)


async def test_cache_disconnect_during_hint_check_still_uses_database(manager, monkeypatch):
    """A stale cache entry must not suppress the authoritative token lookup."""
    repo = AsyncMock()
    monkeypatch.setattr(sessions, "AuthnzSessionsRepo", lambda _: repo)
    current = manager.hash_token("current-access")
    monkeypatch.setattr(manager, "_token_hash_candidates", lambda _: [current])
    await manager._cache_session(current, 7, 2, future())

    async def disconnect(_session_id):
        manager.redis_client = None
        return None

    repo.fetch_session_for_validation_by_id.side_effect = disconnect
    repo.fetch_session_for_validation_by_token_hash.return_value = {
        "id": 1, "user_id": 7, "token_hash": current, "user_active": True, "expires_at": future()
    }
    result = await manager.validate_session("presented")
    assert result is not None and result["id"] == 1
    repo.fetch_session_for_validation_by_token_hash.assert_awaited_once_with(current)


async def test_concurrent_legacy_token_validation_accepts_already_normalized_session(manager, monkeypatch):
    """A second concurrent validator losing the normalization CAS succeeds when the DB holds token_hash_primary."""
    repo = AsyncMock()
    monkeypatch.setattr(sessions, "AuthnzSessionsRepo", lambda _: repo)
    primary = manager.hash_token("valid-access")
    rotated = manager.hash_token("rotated-access")
    legacy = "legacy-hash-for-valid-access"
    monkeypatch.setattr(manager, "_token_hash_candidates", lambda _: [primary, legacy])
    expires = future()

    async def lookup_by_hash(token_hash):
        if token_hash == legacy:
            return {
                "id": 1,
                "user_id": 7,
                "token_hash": legacy,
                "user_active": True,
                "revoked_at": None,
                "expires_at": expires,
            }
        return None

    repo.fetch_session_for_validation_by_token_hash.side_effect = lookup_by_hash
    # First concurrent request won the CAS; second sees normalized=False.
    repo.normalize_session_token_hash.return_value = False
    repo.fetch_session_for_validation_by_id.return_value = {
        "id": 1,
        "user_id": 7,
        "token_hash": primary,
        "user_active": True,
        "revoked_at": None,
        "expires_at": expires,
    }

    result = await manager.validate_session("valid-access")
    assert result is not None and result["id"] == 1
    assert result["token_hash"] == primary
    assert f"session:{primary}" in manager.redis_client.kv

    # If instead the row was rotated to a different token, losing the CAS still rejects.
    repo.fetch_session_for_validation_by_id.return_value = {
        "id": 1,
        "user_id": 7,
        "token_hash": rotated,
        "user_active": True,
        "revoked_at": None,
        "expires_at": expires,
    }
    manager.redis_client.kv.clear()
    assert await manager.validate_session("valid-access") is None
