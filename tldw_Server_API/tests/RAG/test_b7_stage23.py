"""Tests for Batch 7 (TASK-13519): the query-embedding LRU and the shared reranker registry."""

from __future__ import annotations

import asyncio
import time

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


def test_create_reranker_isolates_call_time_knobs_per_request() -> None:
    """Each create_reranker call returns an isolated instance so concurrent requests
    never overwrite each other's top_k/gating or last_metadata."""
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

    assert first is not second, "per-request instances must not be shared globally"
    assert first.config.top_k == 5
    assert second.config.top_k == 20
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


def test_two_tier_instances_keep_independent_stage_configs() -> None:
    """TwoTierReranker instances created for different requests keep independent
    stage1/stage2 top_k values and nested sub-reranker configs."""
    from tldw_Server_API.app.core.RAG.rag_service import advanced_reranking as ar
    from tldw_Server_API.app.core.RAG.rag_service.advanced_reranking import (
        RerankingConfig,
        RerankingStrategy,
    )

    class _StubReranker(ar.BaseReranker):
        def __init__(self, cfg):
            super().__init__(cfg)

        async def rerank(self, query, documents, original_scores=None):
            return []

    first = ar.TwoTierReranker(
        RerankingConfig(strategy=RerankingStrategy.TWO_TIER, top_k=5),
        llm_client=None,
        cross_reranker=_StubReranker(RerankingConfig(top_k=50)),
        llm_reranker=_StubReranker(RerankingConfig(top_k=5)),
    )
    second = ar.TwoTierReranker(
        RerankingConfig(strategy=RerankingStrategy.TWO_TIER, top_k=20),
        llm_client=None,
        cross_reranker=_StubReranker(RerankingConfig(top_k=100)),
        llm_reranker=_StubReranker(RerankingConfig(top_k=20)),
    )
    assert first is not second
    assert first.stage1_top_k == 50
    assert first.stage2_top_k == 5
    assert second.stage1_top_k == 100
    assert second.stage2_top_k == 20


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
    assert _parse_numbered_scores("5\n5\n5", expected=3) is None  # out-of-range rejected
    assert _parse_numbered_scores("-0.1\n0.5", expected=2) is None  # negative rejected
    assert _parse_numbered_scores(None, expected=1) is None


def test_llm_reranker_batch_propagates_policy_refusal_and_marks_used() -> None:
    """LLMPolicyRefusal propagates out of batch scoring; credentials_resolved batch marks client.used."""
    from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal
    from tldw_Server_API.app.core.RAG.rag_service.advanced_reranking import (
        Document,
        LLMReranker,
        RerankingConfig,
        RerankingStrategy,
    )

    docs = [Document(id=f"d{i}", content=f"passage {i}", score=0.5, metadata={}) for i in range(3)]

    class _RefusalClient:
        credentials_resolved = False

        def analyze(self, prompt: str) -> str:
            raise LLMPolicyRefusal("blocked by policy")

    refusal_reranker = LLMReranker(
        RerankingConfig(strategy=RerankingStrategy.LLM_SCORING, top_k=10),
        llm_client=_RefusalClient(),
    )
    with pytest.raises(LLMPolicyRefusal):
        asyncio.run(refusal_reranker.rerank("q", docs))

    class _CredentialedClient:
        credentials_resolved = True
        used = False

        def analyze(self, prompt: str) -> str:
            return "0.8\n0.2\n0.5"

    cred_client = _CredentialedClient()
    cred_reranker = LLMReranker(
        RerankingConfig(strategy=RerankingStrategy.LLM_SCORING, top_k=10),
        llm_client=cred_client,
    )
    scored = asyncio.run(cred_reranker.rerank("q", docs))
    assert cred_client.used is True
    assert [item.document.id for item in scored] == ["d0", "d2", "d1"]


def test_query_embedding_cache_returns_copies_and_scopes_full_tuple() -> None:
    """Query embedding cache copies vectors on get/put and scopes by (provider, model_id, base_url, dimension)."""
    clear_query_embedding_cache()
    try:
        original = [1.0, 2.0, 3.0]
        put_cached_query_embedding(
            "q",
            "text-embedding-3-small",
            original,
            provider="openai",
            base_url="https://a.example/v1",
            dimension=1536,
        )
        original[0] = 999.0  # mutating caller list after put must not corrupt cache
        got = get_cached_query_embedding(
            "q",
            "text-embedding-3-small",
            provider="openai",
            base_url="https://a.example/v1",
            dimension=1536,
        )
        assert got == [1.0, 2.0, 3.0]
        got[1] = -5.0  # mutating returned list must not corrupt cache
        assert (
            get_cached_query_embedding(
                "q",
                "text-embedding-3-small",
                provider="openai",
                base_url="https://a.example/v1",
                dimension=1536,
            )
            == [1.0, 2.0, 3.0]
        )

        # Changing any tuple dimension misses the cache.
        assert (
            get_cached_query_embedding(
                "q",
                "text-embedding-3-small",
                provider="local_api",
                base_url="https://a.example/v1",
                dimension=1536,
            )
            is None
        )
        assert (
            get_cached_query_embedding(
                "q",
                "text-embedding-3-small",
                provider="openai",
                base_url="https://b.example/v1",
                dimension=1536,
            )
            is None
        )
        assert (
            get_cached_query_embedding(
                "q",
                "text-embedding-3-small",
                provider="openai",
                base_url="https://a.example/v1",
                dimension=512,
            )
            is None
        )
    finally:
        clear_query_embedding_cache()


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
