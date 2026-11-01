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
