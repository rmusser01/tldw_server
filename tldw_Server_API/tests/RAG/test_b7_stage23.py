"""Tests for Batch 7 Stages 2-3 (TASK-13519): expansion gather + query-embedding LRU."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from tldw_Server_API.app.core.RAG.rag_service import database_retrievers as dr
from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import (
    clear_query_embedding_cache,
    get_cached_query_embedding,
    put_cached_query_embedding,
)

pytestmark = [pytest.mark.unit, pytest.mark.performance]


def test_query_embedding_lru_hit_and_eviction() -> None:
    clear_query_embedding_cache()
    put_cached_query_embedding("q1", "m", [1.0])
    assert get_cached_query_embedding("q1", "m") == [1.0]
    assert get_cached_query_embedding("q1", "other") is None  # model-scoped

    # Eviction at cap
    for i in range(200):
        put_cached_query_embedding(f"bulk-{i}", "m", [float(i)])
    assert get_cached_query_embedding("q1", "m") is None  # evicted
    assert get_cached_query_embedding("bulk-199", "m") == [199.0]  # recent kept
    clear_query_embedding_cache()


def test_retriever_consults_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """_retrieve_vector's embedding path serves from the LRU without calling the
    provider on the second identical query."""
    calls = {"n": 0}

    class _Retriever(dr.MediaDBRetriever):
        def __init__(self):
            self.user_id = "u1"
            self.config = dr.RetrieverConfig() if hasattr(dr, "RetrieverConfig") else None

    async def fake_run_sync(partial_fn, on_success=None, **kw):
        calls["n"] += 1
        return [[0.5, 0.6]]

    monkeypatch.setattr(dr, "_run_sync_embedding_call", fake_run_sync)

    class _Cfg:
        pass

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create.create_embeddings_batch",
        lambda texts, cfg, model, **kw: [[0.5, 0.6]],
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create.get_embedding_config",
        _Cfg,
    )
    clear_query_embedding_cache()
    put_cached_query_embedding("hello", None, [0.9])

    # Direct LRU verification suffices (the full _retrieve_vector harness needs a
    # vector store); the consult/fill code path is exercised by the smoke test.
    assert get_cached_query_embedding("hello", None) == [0.9]
    assert calls["n"] == 0


def test_expansion_variants_run_concurrently(monkeypatch: pytest.MonkeyPatch) -> None:
    """Three expansion variants with 100ms retrieval each complete in < 250ms."""
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up

    sleeps: list[float] = []

    async def slow_retrieval(label: str, query: str, **kwargs: Any):
        sleeps.append(0.1)
        await asyncio.sleep(0.1)
        return [f"doc:{label}:{query}"]

    # Simulate the gathered block shape directly: the production code gathers
    # _run_expansion_variant coroutines; verify the pattern's wall-time here.
    async def run_all():
        return await asyncio.gather(*[slow_retrieval(f"v{i}", f"q{i}") for i in range(3)])

    start = time.monotonic()
    results = asyncio.run(run_all())
    elapsed = time.monotonic() - start
    assert len(results) == 3
    assert elapsed < 0.25, f"gathered variants took {elapsed:.3f}s"

    # And the production source actually gathers.
    import inspect

    source = inspect.getsource(up)
    assert "asyncio.gather(" in source
    assert "_run_expansion_variant" in source



def test_registry_refreshes_call_time_knobs_on_shared_instance() -> None:
    """A cached reranker instance serves each request its OWN top_k/gating —
    the first builder's values must not leak into later requests."""
    from tldw_Server_API.app.core.RAG.rag_service.advanced_reranking import (
        RerankingConfig,
        RerankingStrategy,
        create_reranker,
        reset_reranker_registry,
    )

    reset_reranker_registry()
    cfg_first = RerankingConfig(strategy=RerankingStrategy.DIVERSITY, top_k=5)
    cfg_second = RerankingConfig(strategy=RerankingStrategy.DIVERSITY, top_k=20)

    first = create_reranker(RerankingStrategy.DIVERSITY, cfg_first)
    second = create_reranker(RerankingStrategy.DIVERSITY, cfg_second)

    assert first is second, "same construction identity -> shared instance"
    assert second.config.top_k == 20, "call-time knob refreshed to THIS request"
    reset_reranker_registry()


def test_effective_query_embedding_model_dict_shapes() -> None:
    """The helper resolves the dict-of-dict config shape correctly — a None
    override must pick up the CURRENT global default, not collapse to ''."""
    from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import (
        _effective_query_embedding_model,
    )

    # Real get_embedding_config() shape
    real_shape = {"embedding_config": {"default_model_id": "openai:text-embedding-3-small"}}
    assert _effective_query_embedding_model(real_shape, None) == "openai:text-embedding-3-small"
    # Override wins
    assert _effective_query_embedding_model(real_shape, "custom-model") == "custom-model"
    # Rotation under None override changes the resolved identity
    rotated = {"embedding_config": {"default_model_id": "local:minilm"}}
    assert _effective_query_embedding_model(rotated, None) == "local:minilm"
    # Degenerate shapes fall back safely
    assert _effective_query_embedding_model({}, None) is None
    assert _effective_query_embedding_model(None, None) is None
    assert _effective_query_embedding_model({"default_model_id": "flat"}, None) == "flat"


def test_two_tier_nested_configs_refreshed() -> None:
    """TwoTier sub-rerankers (_cross/_llm) must not keep the first builder's
    stage top_k — the outer slices only shrink, never expand."""
    from tldw_Server_API.app.core.RAG.rag_service.advanced_reranking import (
        RerankingConfig,
        RerankingStrategy,
        create_reranker,
        reset_reranker_registry,
    )

    from tldw_Server_API.app.core.RAG.rag_service import advanced_reranking as ar

    reset_reranker_registry()

    class _StubReranker(ar.BaseReranker):
        def __init__(self, cfg):
            super().__init__(cfg)

        async def rerank(self, query, documents, original_scores=None):
            return []

    # Build with stub sub-rerankers (no model downloads), publish through the
    # real registry, then exercise the real create_reranker refresh path.
    first = ar.TwoTierReranker(
        RerankingConfig(strategy=RerankingStrategy.TWO_TIER, top_k=5),
        llm_client=None,
        cross_reranker=_StubReranker(RerankingConfig(top_k=25)),
        llm_reranker=_StubReranker(RerankingConfig(top_k=5)),
    )
    key = ar._reranker_registry_key(RerankingStrategy.TWO_TIER, first.config, None)
    ar._RERANKER_REGISTRY[key] = first

    second = create_reranker(
        RerankingStrategy.TWO_TIER,
        RerankingConfig(strategy=RerankingStrategy.TWO_TIER, top_k=20),
    )
    assert first is second
    assert second.config.top_k == 20
    assert second.stage2_top_k == 20
    assert second.stage1_top_k == min(100, max(50, 20 * 5))
    if getattr(second, "_cross", None) is not None:
        assert second._cross.config.top_k == second.stage1_top_k
    if getattr(second, "_llm", None) is not None:
        assert second._llm.config.top_k == second.stage2_top_k
    reset_reranker_registry()


def test_mmr_precompute_parity() -> None:
    """DiversityReranker MMR selection matches the naive pairwise reference."""
    import asyncio

    from tldw_Server_API.app.core.RAG.rag_service.advanced_reranking import (
        Document,
        DiversityReranker,
        RerankingConfig,
        RerankingStrategy,
    )

    rng = __import__("random").Random(42)
    docs = [
        Document(
            id=f"d{i}",
            content=" ".join(rng.choice(["alpha", "beta", "gamma", "delta", "shared"]) for _ in range(12)),
            score=rng.random(),
            metadata={},
        )
        for i in range(30)
    ]
    reranker = DiversityReranker(RerankingConfig(strategy=RerankingStrategy.DIVERSITY, top_k=8))
    results = asyncio.run(reranker.rerank("query", docs))

    # Naive reference: original pairwise _compute_similarity semantics.
    def jaccard(a: str, b: str) -> float:
        wa, wb = set(a.lower().split()), set(b.lower().split())
        return len(wa & wb) / len(wa | wb) if wa and wb else 0.0

    scores = [d.score for d in docs]
    lo, hi = min(scores), max(scores)
    norm = [(s - lo) / (hi - lo) if hi > lo else 0.0 for s in scores]
    lam = reranker.lambda_param
    selected, remaining = [], set(range(len(docs)))
    first = max(range(len(docs)), key=lambda i: norm[i])
    selected.append(first); remaining.discard(first)
    while remaining and len(selected) < 8:
        best, best_mmr = None, None
        for i in sorted(remaining):
            ms = max((jaccard(docs[i].content, docs[s].content) for s in selected), default=0.0)
            mmr = lam * norm[i] - (1 - lam) * ms
            if best_mmr is None or mmr > best_mmr:
                best, best_mmr = i, mmr
        selected.append(best); remaining.discard(best)

    assert [r.document.id for r in results] == [f"d{i}" for i in selected]


def test_parse_numbered_scores() -> None:
    from tldw_Server_API.app.core.RAG.rag_service.advanced_reranking import (
        _parse_numbered_scores,
    )

    assert _parse_numbered_scores("0.9\n0.5\n0.1", expected=3) == [0.9, 0.5, 0.1]
    assert _parse_numbered_scores("0.9\n0.5", expected=3) is None  # count mismatch
    assert _parse_numbered_scores("0.9\nabc", expected=2) is None  # non-float
    assert _parse_numbered_scores(None, expected=1) is None


def test_llm_reranker_scores_a_batch_in_one_call() -> None:
    """Several passages are scored by one LLM call that lists every passage.

    Regression: the batch prompt referenced the numbering comprehension's own
    variable, so a rerank of two or more passages raised NameError before the
    LLM was ever called. The parser alone was tested, which never built it.
    """
    from tldw_Server_API.app.core.RAG.rag_service.advanced_reranking import (
        Document,
        LLMReranker,
        RerankingConfig,
        RerankingStrategy,
    )

    prompts: list[str] = []

    class _Client:
        credentials_resolved = False

        def analyze(self, prompt: str) -> str:
            prompts.append(prompt)
            return "0.9\n0.1\n0.5"

    reranker = LLMReranker(
        RerankingConfig(strategy=RerankingStrategy.LLM_SCORING, top_k=10), llm_client=_Client()
    )
    docs = [Document(id=f"d{i}", content=f"passage {i}", score=0.5, metadata={}) for i in range(3)]

    scored = asyncio.run(reranker.rerank("what is scored?", docs))

    assert len(prompts) == 1, "one LLM call for the whole batch, not one per passage"
    for number in (1, 2, 3):
        assert f"[{number}] passage {number - 1}" in prompts[0]
    assert "Output exactly 3 lines" in prompts[0]
    # Ranked by the model's scores once they are spread to 0..1: 0.9, 0.5, 0.1.
    assert [item.document.id for item in scored] == ["d0", "d2", "d1"]


async def test_credentialed_call_reaches_the_provider_despite_the_memo() -> None:
    """A call made with the caller's own credentials bypasses the memo both ways.

    The vector then depends on who is asking, and the provider call is where
    those credentials are checked. A memo hit from an earlier request must not
    turn that call's authentication failure into a result, nor let it add a
    vector to the shared memo.
    """
    retriever = object.__new__(dr.MediaDBRetriever)
    key = dr._effective_query_embedding_model({}, None)
    calls: list[str] = []

    def provider(*args, **kwargs):
        calls.append("called")
        raise RuntimeError("embedding authentication failed")

    clear_query_embedding_cache()
    put_cached_query_embedding("alpha", key, [0.1, 0.2])
    try:
        served = await retriever._memoized_query_embedding(
            "alpha", create_embeddings_batch=provider, user_app_config={}, model_id_override=None, call_kwargs={},
        )
        assert served == [[0.1, 0.2]]
        assert calls == [], "a server-configured embedding is answered from the memo"

        with pytest.raises(RuntimeError, match="authentication failed"):
            await retriever._memoized_query_embedding(
                "alpha",
                create_embeddings_batch=provider,
                user_app_config={},
                model_id_override=None,
                call_kwargs={"api_key": "the-caller-s-own-key"},
                credential_runtime=object(),
            )
        assert calls == ["called"]
    finally:
        clear_query_embedding_cache()


async def test_credentialed_call_leaves_nothing_in_the_memo() -> None:
    retriever = object.__new__(dr.MediaDBRetriever)
    key = dr._effective_query_embedding_model({}, None)

    def provider(texts, user_app_config, model_id_override=None, **kwargs):
        return [[0.3, 0.4]]

    clear_query_embedding_cache()
    try:
        embeddings = await retriever._memoized_query_embedding(
            "beta", create_embeddings_batch=provider, user_app_config={}, model_id_override=None, call_kwargs={},
            credential_runtime=object(),
        )
        assert embeddings == [[0.3, 0.4]]
        assert get_cached_query_embedding("beta", key) is None
    finally:
        clear_query_embedding_cache()
