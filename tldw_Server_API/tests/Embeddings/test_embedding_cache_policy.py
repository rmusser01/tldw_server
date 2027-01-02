"""Embedding cache policy, cross-tier expiry and size admission contracts."""

from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Embeddings import multi_tier_cache as caches
from tldw_Server_API.app.core.Embeddings.async_embeddings import AsyncEmbeddingService
from tldw_Server_API.app.core.Embeddings.health_checks import HealthChecker, HealthStatus
from tldw_Server_API.app.core.Embeddings.simplified_config import CacheConfig, EmbeddingsConfig
from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemorySyncRedis


class Provider:
    def __init__(self):
        self.requests = []

    async def create_embedding(self, text, **kwargs):
        self.requests.append(text)
        return [float(len(text))]

    async def create_embeddings_batch(self, texts, *args, **kwargs):
        self.requests.extend(texts)
        return [[float(len(text))] for text in texts]


@pytest.fixture
def storage(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=100.0)
    connections = []
    redis = InMemorySyncRedis(decode_responses=False)
    redis._tldw_is_stub = True

    def connect(**kwargs):
        connections.append(kwargs)
        return redis

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(caches, "create_sync_redis_client", connect)
    monkeypatch.setattr(caches, "time", SimpleNamespace(time=lambda: clock.now))
    monkeypatch.setattr(caches, "_multi_tier_cache", None)
    return SimpleNamespace(clock=clock, connections=connections, redis=redis, root=tmp_path)


def make_service(policy):
    config = EmbeddingsConfig(cache=policy, providers=[], default_provider="openai", default_model="sample")
    service = AsyncEmbeddingService(config)
    provider = Provider()
    service.providers = {"openai": provider}
    return service, provider


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", [CacheConfig(enabled=False), CacheConfig(ttl_seconds=0), CacheConfig(max_size=0)])
async def test_disabled_cache_never_constructs_tiers_or_reuses_results(storage, policy):
    service, provider = make_service(policy)
    for _ in range(2):
        assert await service.create_embedding("hello", use_batching=False) == [5.0]
        assert await service.create_embeddings_batch(["test"]) == [[4.0]]
    checker = HealthChecker(service.config)
    health = await checker._check_cache_health()
    assert health.status is HealthStatus.HEALTHY
    assert not storage.connections and not (storage.root / "cache").exists()
    assert provider.requests == ["hello", "test", "hello", "test"]


@pytest.mark.asyncio
async def test_service_applies_entry_limit_and_ttl_to_all_tiers(storage):
    service, provider = make_service(CacheConfig(ttl_seconds=3, max_size=1))
    assert await service.create_embedding("A", use_batching=False) == [1.0]
    assert await service.create_embeddings_batch(["A"]) == [[1.0]]
    assert await service.create_embeddings_batch(["BB"]) == [[2.0]]
    assert len(service.cache.l1.cache) == len(service.cache.l2.index) == 1
    assert await service.create_embedding("A", use_batching=False) == [1.0]
    storage.clock.now += 3
    assert await service.create_embeddings_batch(["A"]) == [[1.0]]
    assert provider.requests == ["A", "BB", "A", "A"]


@pytest.mark.asyncio
async def test_cache_bypass_and_policy_isolation(storage):
    first, a = make_service(CacheConfig(ttl_seconds=10, max_size=4))
    second, b = make_service(CacheConfig(ttl_seconds=1, max_size=4))
    await first.create_embedding("same", use_batching=False)
    await second.create_embedding("same", use_batching=False)
    await first.create_embedding("same", use_batching=False, use_cache=False)
    await first.create_embeddings_batch(["same", "other"], use_cache=False)
    await first.create_embeddings_batch(["other"])
    storage.clock.now += 2
    await first.create_embeddings_batch(["same"])
    await second.create_embeddings_batch(["same"])
    assert a.requests == ["same", "same", "same", "other", "other"]
    assert b.requests == ["same", "same"]


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["disk", "redis"])
async def test_promotion_keeps_original_expiry(storage, source):
    cache = caches.MultiTierCache({"l2_to_l1_threshold": 2})
    assert await cache.set_async("key", [0.42], ttl=5)
    cache.l1.clear()
    if source == "disk":
        assert await cache.get_async("key") == [0.42]
        assert cache.l1.get("key") is None
    else:
        cache.l2.clear()
    storage.clock.now += 4.75
    assert await cache.get_async("key") == [0.42]
    assert cache.l1.get("key") == cache.l2.get("key") == [0.42]
    storage.clock.now += 0.25
    assert await cache.get_async("key") is None
    assert cache.l1.get("key") is cache.l2.get("key") is cache.l3.get("key") is None


@pytest.mark.asyncio
async def test_independent_tier_defaults_and_promotion_ceiling(storage):
    cache = caches.MultiTierCache({"l1_ttl": 1, "l2_ttl": 3, "l3_ttl": 9, "l2_to_l1_threshold": 1})
    assert await cache.set_async("key", [0.5])
    storage.clock.now += 1.1
    assert cache.l1.get("key") is None
    assert await cache.get_async("key") == [0.5]
    assert cache.l1.get("key") == [0.5]
    storage.clock.now += 2
    assert cache.l1.get("key") is cache.l2.get("key") is None
    assert await cache.get_async("key") == [0.5]
    storage.clock.now += 1.1
    assert cache.l1.get("key") is None
    assert cache.l2.get("key") == [0.5]


@pytest.mark.parametrize("tier", ["l1", "l2"])
@pytest.mark.parametrize("key", ["one", "new"])
def test_oversized_rejection_has_no_side_effects(storage, tier, key):
    cache = getattr(caches.MultiTierCache(), tier)
    cache.max_size_bytes = 128
    assert cache.set("one", [1.0]) and cache.set("two", [2.0])
    assert not cache.set(key, [3.0] * 100)
    assert cache.get("one") == [1.0] and cache.get("two") == [2.0]
    assert cache.stats["evictions"] == 0
    assert not list(storage.root.rglob("*.tmp"))


@pytest.mark.asyncio
async def test_lower_tier_receives_values_that_do_not_fit_in_memory(storage):
    cache = caches.MultiTierCache({"l2_to_l1_threshold": 1})
    cache.l1.max_size_bytes = 128
    assert await cache.set_async("other", [1.0])
    value = [3.0] * 100
    assert await cache.set_async("large", value)
    assert cache.l1.get("large") is None
    assert await cache.get_async("large") == value
    assert cache.l1.get("other") == [1.0]
    assert cache.l1.stats["evictions"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("tiers", [1, 2])
async def test_accepted_replacement_not_shadowed_by_stale_upper_tier(storage, tiers):
    cache = caches.MultiTierCache()
    cache.l1.max_size_bytes = 128
    if tiers == 2:
        cache.l2.max_size_bytes = 128
    assert await cache.set_async("same", [1.0])
    value = [3.0] * 100
    assert await cache.set_async("same", value)
    assert await cache.get_async("same") == value


@pytest.mark.asyncio
async def test_rejected_on_all_tiers_keeps_same_key(storage):
    cache = caches.MultiTierCache()
    cache.l3.enabled = False
    cache.l1.max_size_bytes = cache.l2.max_size_bytes = 128
    assert await cache.set_async("same", [1.0])
    assert not await cache.set_async("same", [2.0] * 100)
    assert cache.l1.get("same") == cache.l2.get("same") == [1.0]


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [True, False])
async def test_service_per_text_batches_respect_bypass(storage, parallel):
    service, provider = make_service(CacheConfig())
    service.providers = {"local": provider}
    service.batcher = SimpleNamespace(enabled=False)
    for enabled in (False, True, True):
        actual = await service.create_embeddings_batch(
            ["a", "bc"], parallel=parallel, provider="local", use_cache=enabled
        )
        assert actual == [[1.0], [2.0]]
    assert sorted(provider.requests) == ["a", "a", "bc", "bc"]


def test_invalidation_removes_shared_disk_entry_on_reopen(storage) -> None:
    """Invalidation must reach the shared index and keep unrelated entries."""
    cache = caches.MultiTierCache()
    assert cache.set("drop", [1.0])
    assert cache.set("keep", [2.0])
    cache.invalidate("drop")
    reopened = caches.MultiTierCache()
    assert reopened.l2.get("drop") is None
    assert reopened.l2.get("keep") == [2.0]
    assert cache.get("drop") is None
