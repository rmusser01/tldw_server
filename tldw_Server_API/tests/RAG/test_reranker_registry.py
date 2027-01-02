"""Tests for reranker model-weight reuse, per-request isolation, and pipeline input cap."""

from __future__ import annotations

import asyncio
import gc
import sys
import types
import weakref
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.RAG.rag_service import advanced_reranking as ar
from tldw_Server_API.app.core.RAG.rag_service.advanced_reranking import (
    Document,
    RerankingConfig,
    RerankingStrategy,
    clear_reranker_model_cache,
    clear_reranker_registry,
    create_reranker,
    reset_reranker_registry,
)

pytestmark = [pytest.mark.unit, pytest.mark.performance]


@pytest.fixture(autouse=True)
def _clean_model_cache():
    clear_reranker_model_cache()
    yield
    clear_reranker_model_cache()


def test_global_instance_registry_removed() -> None:
    """Process-global BaseReranker registry is removed; only bounded model-weight lru_cache remains."""
    assert not hasattr(ar, "_RERANKER_REGISTRY")
    assert not hasattr(ar, "_refresh_call_time_config")
    # Compatibility hooks remain callable without error.
    reset_reranker_registry()
    clear_reranker_registry()


def test_model_weights_reused_via_lru_cache_with_isolated_instances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Heavy model weights are loaded once via @lru_cache while BaseReranker instances stay isolated."""
    load_calls: list[tuple[str, str]] = []

    class _FakeRanker:
        def __init__(self, model_name: str, cache_dir: str) -> None:
            load_calls.append((model_name, cache_dir))
            self.model_name = model_name

    fake_flashrank = types.ModuleType("flashrank")
    fake_flashrank.Ranker = _FakeRanker
    monkeypatch.setitem(sys.modules, "flashrank", fake_flashrank)

    first = create_reranker(
        RerankingStrategy.FLASHRANK,
        RerankingConfig(strategy=RerankingStrategy.FLASHRANK, model_name="ms-marco-MiniLM-L-12-v2", top_k=5),
    )
    second = create_reranker(
        RerankingStrategy.FLASHRANK,
        RerankingConfig(strategy=RerankingStrategy.FLASHRANK, model_name="ms-marco-MiniLM-L-12-v2", top_k=20),
    )

    assert first is not second
    assert first._ranker is not None
    assert first._ranker is second._ranker
    assert len(load_calls) == 1
    assert first.config.top_k == 5
    assert second.config.top_k == 20

    # Mutating one instance's state does not bleed into another.
    first.last_metadata = {"degraded": True}
    assert getattr(second, "last_metadata", None) is None

    # Clearing model cache causes next construction to reload weights.
    clear_reranker_registry()
    third = create_reranker(
        RerankingStrategy.FLASHRANK,
        RerankingConfig(strategy=RerankingStrategy.FLASHRANK, model_name="ms-marco-MiniLM-L-12-v2", top_k=10),
    )
    assert third._ranker is not first._ranker
    assert len(load_calls) == 2


def test_per_request_llm_client_not_retained_globally() -> None:
    """BYOK llm_client passed to create_reranker is garbage-collected once the request drops its reranker."""

    class _RequestClient:
        def analyze(self, prompt: str) -> str:
            return "0.5"

    client = _RequestClient()
    ref = weakref.ref(client)
    reranker = create_reranker(
        RerankingStrategy.LLM_SCORING,
        RerankingConfig(strategy=RerankingStrategy.LLM_SCORING, top_k=5),
        llm_client=client,
    )
    assert reranker.llm_client is client

    del reranker
    del client
    gc.collect()
    assert ref() is None


def test_diversity_reranker_instances_are_isolated() -> None:
    a = create_reranker(
        RerankingStrategy.DIVERSITY,
        RerankingConfig(strategy=RerankingStrategy.DIVERSITY, top_k=5),
    )
    b = create_reranker(
        RerankingStrategy.DIVERSITY,
        RerankingConfig(strategy=RerankingStrategy.DIVERSITY, top_k=15),
    )
    assert a is not b
    assert a.config.top_k == 5
    assert b.config.top_k == 15


def test_rerank_input_cap_strategy_and_rank_promotion() -> None:
    """Single-stage rerankers allow rank promotion when rerank_top_k=None; TWO_TIER keeps stage-1 shortlist."""
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.rerank import _rerank_input_cap

    # Single-stage: rerank_top_k=None uses effective_k=top_k -> max(10*2, 10) == 20 (allows promotion).
    assert _rerank_input_cap(None, 10, 100) == 20
    assert _rerank_input_cap(10, 50, 100) == 50
    assert _rerank_input_cap(15, 10, 100) == 30
    assert _rerank_input_cap(None, None, 100) == 100

    # TWO_TIER: min(100, max(50, effective_k * 5)).
    assert _rerank_input_cap(None, 10, 100, strategy=RerankingStrategy.TWO_TIER) == 50
    assert _rerank_input_cap(15, 10, 100, strategy=RerankingStrategy.TWO_TIER) == 75
    assert _rerank_input_cap(30, 10, 200, strategy=RerankingStrategy.TWO_TIER) == 100


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("strategy", "rerank_top_k", "top_k", "expected_input_len"),
    [
        (RerankingStrategy.DIVERSITY, None, 10, 20),
        (RerankingStrategy.DIVERSITY, 15, 10, 30),
        (RerankingStrategy.TWO_TIER, None, 10, 50),
        (RerankingStrategy.TWO_TIER, 15, 10, 75),
    ],
)
async def test_apply_rerank_enforces_input_cap(
    monkeypatch: pytest.MonkeyPatch,
    strategy: RerankingStrategy,
    rerank_top_k: int | None,
    top_k: int,
    expected_input_len: int,
) -> None:
    """apply_rerank slices candidates via _rerank_input_cap before calling state.reranker.rerank."""
    from tldw_Server_API.app.core.RAG.rag_service.pipeline import rerank as pipeline_rerank

    seen_counts: list[int] = []

    class _SpyReranker:
        async def rerank(self, query, documents, original_scores=None):
            seen_counts.append(len(documents))
            return documents

    monkeypatch.setattr(pipeline_rerank.up, "create_reranker", lambda *a, **k: _SpyReranker())

    docs = [
        Document(id=f"d{i}", content=f"unique-{i} " + "x" * 20, score=0.5, metadata={})
        for i in range(100)
    ]

    async def _resilient_call(_stage, fn, *args, **kwargs):
        return await fn(*args, **kwargs)

    rcfg = SimpleNamespace(
        rerank=SimpleNamespace(
            rerank_top_k=rerank_top_k,
            rerank_keep_top=0,
            rerank_min_relevance_prob=None,
            rerank_sentinel_margin=None,
        ),
        runtime=SimpleNamespace(credential_runtime=None),
    )
    state = SimpleNamespace(
        result=SimpleNamespace(documents=docs, metadata={}, timings={}),
        top_k=top_k,
        selected_strategy=strategy,
        reranking_strategy=strategy.value,
        rerank_config=RerankingConfig(strategy=strategy, top_k=rerank_top_k or top_k),
        include_rerank_snapshots=False,
        rerank_debug_limit=top_k,
        llm_client=None,
        reranker_credential_handle=None,
        query="test query",
        resilient_call=_resilient_call,
        rerank_start=0.0,
        _otel_span_rk=None,
        metrics=None,
    )

    await pipeline_rerank.apply_rerank(rcfg, state)
    assert seen_counts == [expected_input_len]
    assert len(state.result.documents) == (rerank_top_k or top_k)
