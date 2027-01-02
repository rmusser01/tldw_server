"""Regressions for the public batch embeddings cache and its TTL eviction."""

from __future__ import annotations

import asyncio
import threading
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Embeddings import provider_runtime as runtime
from tldw_Server_API.app.core.Embeddings import request_execution

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.mark.parametrize("owned_batch", [False, True])
async def test_runtime_reuses_keys_across_batch_boundaries(monkeypatch, owned_batch: bool) -> None:
    """Duplicate inputs in different provider batches share the same key and result."""
    cache = runtime.TTLCache()
    derive = Mock(wraps=runtime.get_cache_key)
    batches = []

    async def provider(texts, *args, **kwargs):
        batches.append(texts)
        return [[float(text)] for text in texts]

    monkeypatch.setattr(runtime, "get_cache_key", derive)
    monkeypatch.setattr(runtime, "embedding_cache", cache)
    monkeypatch.setattr(runtime, "create_embeddings_with_circuit_breaker", provider)
    monkeypatch.setattr(runtime, "MAX_BATCH_SIZE", 2)

    async def embed(texts):
        if owned_batch:
            return await request_execution._create_owned_provider_batches(
                texts,
                provider="local_api",
                model="test-model",
                dimensions=None,
                credentials=SimpleNamespace(api_key=None, source="server"),
                metadata=None,
            )
        return await runtime.create_embeddings_batch_async(texts, "local_api", "test-model")

    assert await embed(["1", "2", "1", "3", "2"]) == [[1.0], [2.0], [1.0], [3.0], [2.0]]
    assert [call.args[0] for call in derive.call_args_list] == ["1", "2", "3"]
    assert batches == [["1", "2"], ["3"]]
    derive.reset_mock()
    batches.clear()
    assert await embed(["2", "4", "2", "4"]) == [[2.0], [4.0], [2.0], [4.0]]
    assert [call.args[0] for call in derive.call_args_list] == ["2", "4"]
    assert batches == [["4"]]


async def test_full_cache_eviction_never_traverses_entries() -> None:
    """Reject capacity-wide scans and verify recency after a hit and an overwrite."""

    class NoScan(OrderedDict):
        def __iter__(self):
            pytest.fail("cache operation scanned entries")

        keys = items = values = __iter__

    cache = runtime.TTLCache(max_size=3)
    cache.cache = NoScan()
    for key in ("a", "b", "c"):
        await cache.set(key, key)
    assert await cache.get("a") == "a"
    await cache.set("b", "updated")
    for index in range(32):
        await cache.set(str(index), index)
        assert await cache.get("a") == "a"
        assert await cache.get("b") == "updated"
    assert await cache.get("c") is None
    assert cache.stats()["size"] == 3


async def test_concurrent_cache_metrics_expiration_cleanup_and_clear(monkeypatch) -> None:
    """Concurrent readers and writers retain counters, write TTL and size metrics."""
    size = Mock()
    now = 0
    monkeypatch.setattr(runtime, "embedding_cache_size", size)
    monkeypatch.setattr(runtime, "time", SimpleNamespace(time=lambda: now))
    cache = runtime.TTLCache(max_size=4, ttl_seconds=10)
    barrier = threading.Barrier(4, timeout=5)

    async def use_cache(key: str) -> None:
        await cache.set(key, key)
        barrier.wait()
        for _ in range(10):
            assert await cache.get(key) == key
            await cache.set(key, key)
            await cache.cleanup_expired()

    await asyncio.gather(*(asyncio.to_thread(asyncio.run, use_cache(key)) for key in "abcd"))
    size.set.assert_called_with(4)
    now = 9
    assert await cache.get("a") == "a"
    await cache.set("b", "new")
    now = 11
    assert await cache.get("a") is None
    size.set.assert_called_with(3)
    await cache.cleanup_expired()
    size.set.assert_called_with(1)
    assert await cache.get("b") == "new"
    assert cache.stats() == {"size": 1, "max_size": 4, "ttl_seconds": 10, "hits": 42, "misses": 1, "hit_rate": 42 / 43}
    await cache.clear()
    size.set.assert_called_with(0)
    assert cache.stats() == {"size": 0, "max_size": 4, "ttl_seconds": 10, "hits": 0, "misses": 0, "hit_rate": 0.0}
