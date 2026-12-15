"""Test for vectorized semantic-cache similarity (TASK-13519, Batch 7 Stage 5)."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from tldw_Server_API.app.core.RAG.rag_service.semantic_cache import SemanticCache

pytestmark = [pytest.mark.unit]


def test_find_similar_parity_and_threshold(monkeypatch: pytest.MonkeyPatch):
    cache = SemanticCache(max_size=1000, similarity_threshold=0.7)
    rng = np.random.default_rng(7)
    # Seed vectors strictly inside dims 0..6 so dim 7 is guaranteed orthogonal
    # to every single cached entry (true unseeded miss).
    base = np.zeros(8, dtype=float)
    base[:7] = rng.normal(size=7)
    base /= np.linalg.norm(base)

    unseeded_orthogonal = np.zeros(8, dtype=float)
    unseeded_orthogonal[7] = 1.0

    async def reference(query):
        qnorm = np.linalg.norm(query)
        if qnorm == 0:
            return None, 0.0
        emb = query / qnorm
        best, best_sim = None, 0.0
        for key, cached in cache._embeddings.items():
            cnorm = np.linalg.norm(cached)
            sim = float((emb @ cached) / cnorm) if cnorm > 0 else 0.0
            if sim > best_sim and sim >= 0.7 and not cache._cache[key].is_expired():
                best, best_sim = key, sim
        return best, best_sim

    # Seed the internal stores directly (set() requires a live embedding model).
    # >=8 entries so the VECTORIZED branch (>=8 gate) is the path under test.
    from tldw_Server_API.app.core.RAG.rag_service.semantic_cache import SemanticCacheEntry

    rng2 = np.random.default_rng(99)

    def _rand_subspace_unit():
        v = np.zeros(8, dtype=float)
        v[:7] = rng2.normal(size=7)
        return v / np.linalg.norm(v)

    seed_vecs = [("q-alpha", base)] + [
        (f"q-rand-{i}", _rand_subspace_unit()) for i in range(598)
    ]
    for text, vec in seed_vecs:
        key = cache._generate_key(text)
        cache._embeddings[key] = vec
        cache._cache[key] = SemanticCacheEntry(query=text, embedding=vec)

    fallback_calls = 0

    def _forbid_fallback(*args, **kwargs):
        nonlocal fallback_calls
        fallback_calls += 1
        raise AssertionError("_compute_similarity fallback must not run on vectorized path")

    monkeypatch.setattr(cache, "_compute_similarity", _forbid_fallback)

    query = base + 0.05 * np.concatenate([rng.normal(size=7), [0.0]])
    result = asyncio.run(cache.find_similar("unused", embedding=query))
    ref_key, ref_sim = asyncio.run(reference(query))
    assert result is not None
    assert result[0] == ref_key
    assert pytest.approx(result[2], abs=1e-9) == ref_sim
    assert fallback_calls == 0

    # Unseeded orthogonal query misses (sim == 0.0) WITHOUT triggering O(N) fallback.
    miss = asyncio.run(cache.find_similar("unused", embedding=unseeded_orthogonal))
    ref_miss_key, _ref_miss_sim = asyncio.run(reference(unseeded_orthogonal))
    assert miss is None
    assert ref_miss_key is None
    assert fallback_calls == 0


def test_find_similar_handles_zero_norm_cached_vector(monkeypatch: pytest.MonkeyPatch):
    """A zero-norm cached vector produces similarity 0.0 (never NaN) and does not break hits/misses."""
    import warnings

    from tldw_Server_API.app.core.RAG.rag_service.semantic_cache import SemanticCacheEntry

    cache = SemanticCache(max_size=64, similarity_threshold=0.7)
    rng = np.random.default_rng(123)
    target = np.zeros(8, dtype=float)
    target[0] = 1.0

    # Seed a zero-norm vector plus 10 non-zero vectors so len >= 8 triggers vectorized path.
    zero_vec = np.zeros(8, dtype=float)
    zero_key = cache._generate_key("q-zero")
    cache._embeddings[zero_key] = zero_vec
    cache._cache[zero_key] = SemanticCacheEntry(query="q-zero", embedding=zero_vec)

    for i in range(9):
        v = np.zeros(8, dtype=float)
        v[1:7] = rng.normal(size=6)
        v /= np.linalg.norm(v)
        k = cache._generate_key(f"q-other-{i}")
        cache._embeddings[k] = v
        cache._cache[k] = SemanticCacheEntry(query=f"q-other-{i}", embedding=v)

    t_key = cache._generate_key("q-target")
    cache._embeddings[t_key] = target
    cache._cache[t_key] = SemanticCacheEntry(query="q-target", embedding=target)

    monkeypatch.setattr(
        cache,
        "_compute_similarity",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("fallback must not run")),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        hit = asyncio.run(cache.find_similar("unused", embedding=target))
        assert hit is not None
        assert hit[0] == t_key
        assert pytest.approx(hit[2], abs=1e-9) == 1.0

        miss_vec = np.zeros(8, dtype=float)
        miss_vec[7] = 1.0
        miss = asyncio.run(cache.find_similar("unused", embedding=miss_vec))
        assert miss is None
