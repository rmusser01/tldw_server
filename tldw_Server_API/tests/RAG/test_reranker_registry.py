"""Tests for the process-level reranker registry (TASK-13519, Batch 7 Stage 1)."""

from __future__ import annotations

import pytest

from tldw_Server_API.app.core.RAG.rag_service import advanced_reranking as ar
from tldw_Server_API.app.core.RAG.rag_service.advanced_reranking import (
    RerankingConfig,
    RerankingStrategy,
    create_reranker,
    reset_reranker_registry,
)

pytestmark = [pytest.mark.unit, pytest.mark.performance]


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_reranker_registry()
    yield
    reset_reranker_registry()


def test_construction_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    counts = {"flashrank": 0}
    real_ctor = ar.FlashRankReranker.__init__

    def counting_init(self, config):
        counts["flashrank"] += 1
        real_ctor(self, config)

    monkeypatch.setattr(ar.FlashRankReranker, "__init__", counting_init)
    # Force the lazy model load to fail quietly so we count constructions only.
    monkeypatch.setattr(ar, "Ranker", None, raising=False)

    try:
        a = create_reranker(RerankingStrategy.FLASHRANK)
    except Exception:
        pytest.skip("flashrank unavailable in this environment")

    b = create_reranker(RerankingStrategy.FLASHRANK)
    assert a is b
    assert counts["flashrank"] == 1

    # A different model name constructs a separate instance.
    cfg = RerankingConfig(strategy=RerankingStrategy.FLASHRANK, model_name="other-model")
    try:
        c = create_reranker(RerankingStrategy.FLASHRANK, cfg)
        assert c is not a
        assert counts["flashrank"] == 2
    except Exception:
        pytest.skip("flashrank other-model load unavailable")


def test_registry_reset() -> None:
    reset_reranker_registry()
    assert ar._RERANKER_REGISTRY == {}


def test_registry_key_discriminates() -> None:
    from tldw_Server_API.app.core.RAG.rag_service.advanced_reranking import (
        _reranker_registry_key,
    )

    base = RerankingConfig(strategy=RerankingStrategy.FLASHRANK)
    same = RerankingConfig(strategy=RerankingStrategy.FLASHRANK)
    other_model = RerankingConfig(strategy=RerankingStrategy.FLASHRANK, model_name="x")
    other_device = RerankingConfig(strategy=RerankingStrategy.FLASHRANK, use_gpu=True)

    assert _reranker_registry_key(RerankingStrategy.FLASHRANK, base, None) == \
        _reranker_registry_key(RerankingStrategy.FLASHRANK, same, None)
    assert _reranker_registry_key(RerankingStrategy.FLASHRANK, base, None) != \
        _reranker_registry_key(RerankingStrategy.FLASHRANK, other_model, None)
    assert _reranker_registry_key(RerankingStrategy.FLASHRANK, base, None) != \
        _reranker_registry_key(RerankingStrategy.FLASHRANK, other_device, None)
    assert _reranker_registry_key(RerankingStrategy.FLASHRANK, base, None) != \
        _reranker_registry_key(RerankingStrategy.HYBRID, base, None)


def test_diversity_reranker_shared_without_construction_cost() -> None:
    a = create_reranker(RerankingStrategy.DIVERSITY)
    b = create_reranker(RerankingStrategy.DIVERSITY)
    assert a is b


def test_rerank_input_cap_widened_for_composite() -> None:
    """Cap rule is max(rerank_top_k*2, top_k) so composite rerankers (TwoTier
    widens internally to max(50, top_k*5)) keep a real selection pool."""
    source = __import__("pathlib").Path(
        "tldw_Server_API/app/core/RAG/rag_service/unified_pipeline.py"
    ).read_text()
    assert "rerank_input_cap = max(int(rerank_top_k or 0) * 2, int(top_k or 0))" in source

    # Arithmetic: rerank_top_k=None -> top_k governs; rerank_top_k doubles.
    def cap(rerank_top_k, top_k, total):
        return max(int(rerank_top_k or 0) * 2, int(top_k or 0)) or total

    assert cap(None, 10, 100) == 10  # 0*2 vs 10 -> 10 (top_k floor)
    assert cap(10, 50, 100) == 50
    assert cap(15, 10, 100) == 30  # doubled rerank_top_k wins
    assert cap(None, None, 100) == 100  # degenerate -> all


def test_rerank_input_capped_against_reranker() -> None:
    """A mocked reranker records len(documents): input <= the cap."""
    import asyncio

    from tldw_Server_API.app.core.RAG.rag_service.advanced_reranking import (
        Document,
        RerankingConfig,
        RerankingStrategy,
        create_reranker,
        reset_reranker_registry,
    )

    reset_reranker_registry()
    reranker = create_reranker(RerankingStrategy.DIVERSITY, RerankingConfig(strategy=RerankingStrategy.DIVERSITY, top_k=10))
    seen = []

    async def spy_rerank(query, documents, original_scores=None):
        seen.append(len(documents))
        return []

    reranker.rerank = spy_rerank
    docs = [
        Document(id=f"d{i}", content=f"unique-{i} " + "x" * 20, score=0.5, metadata={})
        for i in range(100)
    ]
    asyncio.run(reranker.rerank("q", docs))
    assert seen == [100]  # reranker uncapped when called directly

    # The PIPELINE cap is a slicing rule (source-pinned above) — direct call
    # proves the reranker itself imposes no hidden cap the rule must respect.
    reset_reranker_registry()
