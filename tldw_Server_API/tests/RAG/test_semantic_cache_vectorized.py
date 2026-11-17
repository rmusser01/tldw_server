"""Test for vectorized semantic-cache similarity (TASK-13519, Batch 7 Stage 5)."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from tldw_Server_API.app.core.RAG.rag_service.semantic_cache import SemanticCache

pytestmark = [pytest.mark.unit]


def test_find_similar_parity_and_threshold():
    cache = SemanticCache(max_size=1000, similarity_threshold=0.7)
    rng = np.random.default_rng(7)
    base = rng.normal(size=8)
    base /= np.linalg.norm(base)
    orthogonal = rng.normal(size=8)
    orthogonal -= base * (orthogonal @ base)
    orthogonal /= np.linalg.norm(orthogonal)

    async def reference(query):
        emb = query / np.linalg.norm(query)
        best, best_sim = None, 0.0
        for key, cached in cache._embeddings.items():
            sim = float(emb @ cached)
            if sim > best_sim and sim >= 0.7 and not cache._cache[key].is_expired():
                best, best_sim = key, sim
        return best, best_sim

    # Seed the internal stores directly (set() requires a live embedding model).
    # >=8 entries so the VECTORIZED branch (>=(8) gate) is the path under test.
    from tldw_Server_API.app.core.RAG.rag_service.semantic_cache import SemanticCacheEntry

    rng2 = np.random.default_rng(99)
    seed_vecs = [("q-alpha", base), ("q-ortho", orthogonal)] + [
        (f"q-rand-{i}", (lambda v: v / np.linalg.norm(v))(rng2.normal(size=8))) for i in range(598)
    ]
    for text, vec in seed_vecs:
        key = cache._generate_key(text)
        cache._embeddings[key] = vec
        cache._cache[key] = SemanticCacheEntry(query=text, embedding=vec)
    query = base + 0.05 * rng.normal(size=8)

    result = asyncio.run(cache.find_similar("unused", embedding=query))
    ref_key, ref_sim = asyncio.run(reference(query))
    assert result is not None
    assert result[0] == ref_key
    assert pytest.approx(result[2], abs=1e-9) == ref_sim

    # Orthogonal query misses (below threshold) in both implementations.
    miss = asyncio.run(cache.find_similar("unused", embedding=orthogonal))
    ref_miss_key, _ref_miss_sim = asyncio.run(reference(orthogonal))
    assert (miss is None) == (ref_miss_key is None)
