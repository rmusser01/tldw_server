"""Exercise synchronous Redis delays through both asynchronous privilege summaries."""

import asyncio
import threading

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemorySyncRedis
from tldw_Server_API.app.core.PrivilegeMaps.cache import DistributedPrivilegeCache, reset_privilege_cache
from tldw_Server_API.app.core.PrivilegeMaps.service import PrivilegeMapService


class _RedisProbe(InMemorySyncRedis):
    """Each command waits for a callback on the request loop, with a bounded timeout."""

    def __init__(self):
        super().__init__(decode_responses=True)
        self.loop = asyncio.get_running_loop()
        self.commands = []
        self.offline = False

    def _wait(self, name):
        tick = threading.Event()
        self.loop.call_soon_threadsafe(tick.set)
        self.commands.append((name, tick.wait(timeout=1)))
        if self.offline:
            raise RedisConnectionError("offline")

    def get(self, key):
        self._wait("generation" if key.endswith(":generation") else "get")
        return super().get(key)

    def setex(self, key, ttl, value):
        self._wait("setex")
        return super().setex(key, ttl, value)

    def expire(self, key, ttl):
        self._wait("expire")
        return super().expire(key, ttl)


class _Summary(PrivilegeMapService):
    """Isolate summary caching from membership storage and trend persistence."""

    async def _fetch_users(self):
        return []

    async def _fetch_team_memberships(self, **_kwargs):
        return []

    async def _record_trend_snapshot(self, **kwargs):
        pass


@pytest.fixture
async def summary(monkeypatch):
    monkeypatch.setenv("PRIVILEGE_CACHE_BACKEND", "memory")
    monkeypatch.setenv("PRIVILEGE_CACHE_SLIDING_TTL", "1")
    service = _Summary(route_registry={"test": []})
    service._summary_cache = DistributedPrivilegeCache()
    service._summary_cache._redis = _RedisProbe()
    try:
        yield service
    finally:
        service._summary_cache.close()
        reset_privilege_cache()


async def _load(service, scope):
    if scope == "org":
        return await service.get_org_summary(group_by="role", include_trends=False, since=None)
    return await service.get_team_summary(team_id="3", group_by="member", include_trends=False, since=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["org", "team"])
async def test_summaries_allow_loop_progress_on_poll_miss_write_and_sliding_hit(summary, scope):
    cache = summary._summary_cache
    redis = cache._redis
    first = await _load(summary, scope)
    cache._local.clear()
    second = await _load(summary, scope)
    assert first["generated_at"] == second["generated_at"]
    assert {name for name, _ in redis.commands} == {"generation", "get", "setex", "expire"}
    assert all(ticked for _, ticked in redis.commands)
    cache._last_generation_sync = 0
    redis.set(cache._generation_key(), "9")
    await _load(summary, scope)
    assert redis.commands[-3:] == [("generation", True), ("get", True), ("setex", True)]
    assert cache.generation == 9


@pytest.mark.asyncio
async def test_redis_outage_uses_local_cache_and_recovers_on_next_poll(summary):
    cache = summary._summary_cache
    redis = cache._redis
    events: list[tuple[str, str]] = []
    orig_hit = cache._record_hit
    orig_miss = cache._record_miss

    def track_hit(*, layer: str) -> None:
        events.append(("hit", layer))
        orig_hit(layer=layer)

    def track_miss(*, layer: str) -> None:
        events.append(("miss", layer))
        orig_miss(layer=layer)

    cache._record_hit = track_hit
    cache._record_miss = track_miss
    redis.offline = True
    first = await _load(summary, "org")
    assert await _load(summary, "org") == first
    assert [name for name, _ in redis.commands].count("setex") == 1
    assert ("miss", "local") in events
    assert ("miss", "backend") in events
    assert ("hit", "local") in events
    redis.offline = False
    redis.set(cache._generation_key(), "12")
    cache._last_generation_sync = 0
    await _load(summary, "org")
    assert redis.commands[-1] == ("setex", True)
    cache._local.clear()
    await _load(summary, "org")
    assert redis.commands[-1] == ("expire", True)
    assert ("hit", "backend") in events


@pytest.mark.asyncio
async def test_simultaneous_summary_reads_share_a_due_poll(summary):
    await asyncio.gather(*(_load(summary, "org") for _ in range(6)))
    commands = summary._summary_cache._redis.commands
    assert [name for name, _ in commands].count("generation") == 1
    assert all(ticked for _, ticked in commands)


@pytest.mark.asyncio
async def test_slow_generation_poll_coalesces_concurrent_reads(summary, monkeypatch):
    from tldw_Server_API.app.core.PrivilegeMaps import cache as cache_mod

    cache = summary._summary_cache
    redis = cache._redis
    clock = [100.0]
    monkeypatch.setattr(cache_mod.time, "time", lambda: clock[0])
    cache._last_generation_sync = 0.0
    orig_get = redis.get

    def slow_get(key):
        if key == cache._generation_key():
            clock[0] += cache._generation_poll_interval + 1.0
        return orig_get(key)

    monkeypatch.setattr(redis, "get", slow_get)
    await asyncio.gather(*(_load(summary, "org") for _ in range(4)))
    assert [name for name, _ in redis.commands].count("generation") == 1


@pytest.mark.asyncio
async def test_memory_only_summary_and_invalidation(monkeypatch):
    monkeypatch.setenv("PRIVILEGE_CACHE_BACKEND", "memory")
    service = _Summary(route_registry={"test": []})
    service._summary_cache = DistributedPrivilegeCache()
    try:
        assert service._summary_cache._redis is None
        first = await _load(service, "org")
        assert await _load(service, "org") == first
        service.invalidate_cache()
        assert service._summary_cache.generation == 1
        second = await _load(service, "org")
        assert second["generated_at"] >= first["generated_at"]
    finally:
        service._summary_cache.close()
        reset_privilege_cache()


@pytest.mark.asyncio
async def test_mid_poll_invalidation_stays_monotonic_and_syncs_once_per_read(summary, monkeypatch):
    cache = summary._summary_cache
    redis = cache._redis
    sync_calls = 0
    orig_sync = cache._sync_generation

    def count_sync(force: bool = False) -> None:
        nonlocal sync_calls
        sync_calls += 1
        orig_sync(force=force)

    monkeypatch.setattr(cache, "_sync_generation", count_sync)
    await _load(summary, "org")
    assert sync_calls == 1

    # Case 1: remote poll returns 7 while a peer pubsub/invalidate bumped local to 6 -> advance to 7.
    cache._generation = 5
    cache._last_generation_sync = 0.0
    redis.set(cache._generation_key(), "7")
    orig_get = redis.get

    def bump_to_6_mid_poll(key):
        if key == cache._generation_key():
            cache._generation = 6
        return orig_get(key)

    monkeypatch.setattr(redis, "get", bump_to_6_mid_poll)
    cache._poll_generation(force=True)
    assert cache._generation == 7

    # Case 2: remote poll returns 6 while a concurrent invalidation already reached 8 -> never roll back.
    cache._generation = 5
    cache._last_generation_sync = 0.0
    redis.set(cache._generation_key(), "6")

    def bump_to_8_mid_poll(key):
        if key == cache._generation_key():
            cache._generation = 8
        return orig_get(key)

    monkeypatch.setattr(redis, "get", bump_to_8_mid_poll)
    cache._poll_generation(force=True)
    assert cache._generation == 8
