"""Regression tests for bounded local embedding batches and positional integrity."""

from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Embeddings import provider_runtime as runtime

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
@pytest.mark.parametrize("remote", [False, True])
async def test_padding_batches_preserve_cache_keys_and_original_positions(monkeypatch, remote: bool) -> None:
    """Group only local misses while retaining duplicates and the intervening cached hit."""
    inputs = ["a", "very long text", "cached", "b", "another long text", "a"]
    cache = {"cached": [3.0, 1.0]}
    batches = []

    async def embed(texts, *args, **kwargs):
        batches.append(texts)
        return [[float(inputs.index(text) + 1), 1.0] for text in texts]

    monkeypatch.setattr(runtime, "MAX_BATCH_SIZE", 2)
    monkeypatch.setattr(runtime, "build_provider_config", lambda *args: {"api_url": "https://example.org" if remote else None})
    monkeypatch.setattr(runtime, "get_cache_key", lambda text, *args, **kwargs: text)
    monkeypatch.setattr(runtime.embedding_cache, "get", AsyncMock(side_effect=cache.get))
    monkeypatch.setattr(runtime.embedding_cache, "set", AsyncMock(side_effect=cache.__setitem__))
    monkeypatch.setattr(runtime, "create_embeddings_with_circuit_breaker", embed)
    progress = []
    result = await runtime.create_embeddings_batch_async(
        inputs, "huggingface", "model", on_batch=lambda done, total: progress.append((done, total))
    )
    assert progress == [(2, 5), (4, 5), (5, 5)]
    assert result == [[float(inputs.index(text) + 1), 1.0] for text in inputs]
    assert result == [cache[text] for text in inputs]
    assert [len(batch) for batch in batches] == [2, 2, 1]
    if remote:
        assert batches == [["a", "very long text"], ["b", "another long text"], ["a"]]
    else:
        assert sum(max(map(len, batch)) * len(batch) for batch in batches) < 45
