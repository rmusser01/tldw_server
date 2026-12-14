"""Bounded RAG pipeline sweeps and document-level gain at the original ranks."""

import math
import random
from itertools import product
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.schemas.evaluation_schemas_unified import RAGPipelineEvalSpec
from tldw_Server_API.app.core.Evaluations import eval_runner
from tldw_Server_API.app.core.Evaluations.eval_runner import EvaluationRunner
from tldw_Server_API.app.core.Evaluations.pipeline_grid import PipelineGrid


@pytest.fixture
def runner(tmp_path: Path) -> EvaluationRunner:
    """Use an isolated store without external models."""
    return EvaluationRunner(db_path=str(tmp_path / "trials.db"))


@pytest.mark.parametrize("strategy", ["grid", "random"])
def test_large_sweep_builds_only_the_admitted_trial(strategy):
    grid = PipelineGrid(
        {
            "rag": dict.fromkeys(("model", "prompt_template", "temperature", "max_tokens"), list(range(20))),
            "max_trials": 1,
            "search_strategy": strategy,
        }
    )
    oracle = random.Random(42)  # nosec B311 - deterministic reference sample
    decode = Mock(wraps=grid._trial_at)
    grid._trial_at = decode
    trials = grid.trials()
    assert grid.size == 160_000
    assert len(trials) == 1
    decode.assert_called_once_with(0 if strategy == "grid" else oracle.sample(range(grid.size), 1)[0])


def test_random_indices_beyond_platform_range_are_reproducible():
    spec = {
        "chunking": {str(i): list(range(100)) for i in range(10)},
        "max_trials": 4,
        "search_strategy": "random",
    }
    first = PipelineGrid(spec).trials()
    assert first == PipelineGrid(spec).trials()
    assert len({tuple(row["chunking"].values()) for row in first}) == 4


def test_implicit_limit_counts_distinct_values_and_skips_empty_alternatives():
    spec = {"retrievers": [{"top_k": []}, {"top_k": list(range(1000)) + [1]}]}
    assert [t["retriever"]["top_k"] for t in PipelineGrid(spec).trials()] == list(range(1000))
    assert PipelineGrid({"rag": {"model": []}}).trials() == []


@pytest.mark.parametrize("limit", [0, -1, 1001, 1.5, True])
def test_unvalidated_runs_cannot_exceed_the_api_limit(limit):
    with pytest.raises(ValueError, match="max_trials"):
        PipelineGrid({"max_trials": limit})


@pytest.mark.parametrize("strategy,limit", [("grid", None), ("grid", 5), ("random", 4), ("random", 50)])
def test_ordered_alternatives_and_rng_state(runner, strategy, limit):
    retrievers = [{"top_k": [1, 1, 2]}, {"search_mode": "fts"}]
    rerankers = [{"strategy": "first"}, {"strategy": ["second", "third"]}]
    spec = {
        "rag_pipeline": {
            "chunking": {"overlap": [3, 5]},
            "retrievers": retrievers,
            "rerankers": rerankers,
            "rag": {"temperature": [0.2, 0.4]},
            "search_strategy": strategy,
            "max_trials": limit,
        }
    }
    expected = [
        {"chunking": {"overlap": ck}, "retriever": rt, "reranker": {"strategy": rr}, "rag": {"temperature": rg}}
        for ck, rt, rr, rg in product(
            [3, 5], [{"top_k": 1}, {"top_k": 2}, {"search_mode": "fts"}], ["first", "second", "third"], [0.2, 0.4]
        )
    ]
    oracle = random.Random(42)  # nosec B311 - deterministic reference sample
    if limit and limit < len(expected):
        expected = oracle.sample(expected, limit) if strategy == "random" else expected[:limit]
    before = random.getstate()
    assert runner._build_config_grid(spec) == expected
    assert random.getstate() == before


def test_oversized_implicit_sweep_requires_a_limit(runner):
    params = {"dataset_id": "ds_test", "retrievers": [{"top_k": list(range(1, 1002))}]}
    with pytest.raises(ValidationError, match="max_trials"):
        RAGPipelineEvalSpec(**params)
    with pytest.raises(ValueError, match="max_trials"):
        runner._build_config_grid({"rag_pipeline": params})
    bounded = RAGPipelineEvalSpec(**params, max_trials=1)
    assert len(runner._build_config_grid({"rag_pipeline": bounded.model_dump()})) == 1


@pytest.mark.asyncio
async def test_ranking_gain_keeps_original_positions_in_pipeline(runner, monkeypatch):
    async def retrieve(config):
        return {"documents": [{"id": i, "content": i} for i in ["x", "x", "a", "a", "b"]]}

    monkeypatch.setattr(eval_runner, "run_rag_pipeline", retrieve)
    runner.db = Mock()
    runner._rag_evaluator = Mock(evaluate=AsyncMock(return_value={"metrics": {}, "overall_score": 0.5}))
    samples = [
        {"input": {"question": "Q"}, "expected": {"relevant_ids": ids}}
        for ids in (["a", "a", "b"], ["x"], ["miss"], [])
    ]
    results, _ = await runner._execute_rag_pipeline_run(
        "run_test",
        samples,
        {"rag_pipeline": {"custom_metrics": False, "aggregation_weights": {"rag_overall": 0, "ndcg": 1}}},
        {},
        run_user_id="1",
    )
    multiple, one, miss, empty = [row["scores"] for row in results["by_config"][0]["per_sample"]]
    assert multiple["mrr"] == pytest.approx(1 / 3)
    assert multiple["ndcg"] == pytest.approx((1 / math.log2(4) + 1 / math.log2(6)) / (1 + 1 / math.log2(3)))
    assert one["mrr"] == one["ndcg"] == 1
    assert miss["mrr"] == miss["ndcg"] == 0
    assert "ndcg" not in empty and "mrr" not in empty


@given(st.lists(st.sampled_from("abcdef")), st.lists(st.sampled_from("abcdef")))
def test_binary_metrics_match_first_occurrence_oracle(ranked, relevant):
    hits = sorted(ranked.index(item) + 1 for item in set(relevant).intersection(ranked))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(set(relevant)), len(ranked))))
    gain = sum(1 / math.log2(rank + 1) for rank in hits)
    mrr, ndcg = EvaluationRunner._compute_mrr_ndcg(ranked, relevant)
    assert mrr == (1 / hits[0] if hits else 0)
    assert 0 <= ndcg <= 1
    assert ndcg == pytest.approx(gain / ideal if ideal else 0)
