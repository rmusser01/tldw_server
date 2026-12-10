"""Coverage and diversity used by RAG batch evaluations."""

import asyncio
import json
import os
import subprocess  # nosec B404 -- Hash randomization is selected at interpreter startup.
import sys
from contextvars import ContextVar
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi import HTTPException
from sklearn.metrics.pairwise import cosine_similarity

from tldw_Server_API.app.core.Evaluations import eval_runner
from tldw_Server_API.app.core.RAG import rag_custom_metrics as metrics

CONFIG = {"embedding_config": {"default_model_id": "local_api:test", "models": {}}}


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [0, 1, 10, 12])
async def test_first_ten_contexts_use_one_configured_batch(monkeypatch, count):
    contexts = [f"doc{i}" for i in range(count)]
    # Include zero and opposite vectors in the old pairwise cosine reference.
    vectors = [[0, 0], [1, 0], [-1, 0], [0, 1]] * 3
    evaluation_scope = ContextVar("evaluation_scope", default=None)
    evaluation_scope.set("example-run")
    calls = []
    matrices = []

    def cosine(batch):
        matrices.append(len(batch))
        return cosine_similarity(batch)

    monkeypatch.setattr(metrics, "cosine_similarity", cosine)

    async def embed(texts, provider, model_id=None, **kwargs):
        calls.append((texts, provider, model_id, evaluation_scope.get()))
        return [vectors[contexts.index(text)] for text in texts]

    monkeypatch.setattr(metrics, "create_embeddings_batch_async", embed)
    evaluator = metrics.RAGCustomMetrics(CONFIG)
    result = await evaluator.evaluate_retrieval_diversity(contexts, ["a", "a", "b"])
    assert calls == ([(contexts[:10], "local_api", "test", "example-run")] if count else [])
    assert matrices == ([min(10, count)] if count else [])
    if not count:
        assert result.score == 0
        return
    sims = [
        cosine_similarity([v], [u])[0, 0]
        for i, v in enumerate(vectors[: min(10, count)])
        for u in vectors[i + 1 : min(10, count)]
    ]
    average = float(np.mean(sims)) if sims else 0.0
    assert result.details["average_similarity"] == pytest.approx(average)
    assert result.score == pytest.approx(min(1.0, 1 - average + 2 / 3 * 0.2))
    assert result.details["total_contexts"] == count


@pytest.mark.asyncio
async def test_reference_coverage_uses_evidence_tokens_and_preserves_boundaries():
    evaluator = metrics.RAGCustomMetrics(CONFIG)
    result = await evaluator.evaluate_retrieval_coverage(
        "heat STEAM Heat", ["Theatre, steam.", "The river STRASSE."], "river Straße"
    )
    assert result.details["query_concepts"] == ["heat", "steam"]
    assert result.details["covered_concepts"] == ["steam"]
    assert result.score == pytest.approx(0.75)


@pytest.mark.asyncio
async def test_phrase_match_stays_inside_a_single_retrieved_document(monkeypatch):
    evaluator = metrics.RAGCustomMetrics(CONFIG)
    monkeypatch.setattr(evaluator, "_extract_concepts", AsyncMock(return_value=["new york", "full text"]))
    result = await evaluator.evaluate_retrieval_coverage("place", ["a new", "York has FULL-text archives"])
    assert result.details["covered_concepts"] == ["full text"]


def test_coverage_and_suggestions_are_stable_across_hash_seeds():
    probe = """import asyncio, json
from tldw_Server_API.app.core.RAG.rag_custom_metrics import RAGCustomMetrics
r=asyncio.run(RAGCustomMetrics({'embedding_config': {}}).evaluate_retrieval_coverage(
    'zero one1 two2 three four five six6 seven eight nine ten1 eleven twelve', ['eleven, three eight']))
print(json.dumps([r.details, r.score, r.suggestions]))
"""
    results = [
        json.loads(
            subprocess.check_output(  # nosec B603 -- A fixed interpreter runs the literal probe without a shell.
                [sys.executable, "-c", probe], text=True, env={**os.environ, "PYTHONHASHSEED": seed}
            )
        )
        for seed in ("1", "777")
    ]
    assert results[0] == results[1]
    details, score, suggestions = results[0]
    assert details["query_concepts"] == [
        "zero",
        "one1",
        "two2",
        "three",
        "four",
        "five",
        "six6",
        "seven",
        "eight",
        "nine",
    ]
    assert details["covered_concepts"] == ["three", "eight"]
    assert score == pytest.approx(0.2)
    assert suggestions[0] == "Missing coverage for: zero, one1, two2, four, five, six6, seven, nine"


@pytest.mark.asyncio
async def test_incomplete_batch_fails_and_lightweight_metric_stays_offline(monkeypatch):
    async def incomplete(texts, provider, model_id=None, **kwargs):
        return [[1, 1]]

    monkeypatch.setattr(metrics, "create_embeddings_batch_async", incomplete)
    evaluator = metrics.RAGCustomMetrics(CONFIG)
    with pytest.raises(ValueError):
        await evaluator.evaluate_retrieval_diversity(["one", "two"])
    result = await metrics._LightRAGCustomMetrics(CONFIG).evaluate_retrieval_diversity(["one", "two"])
    assert result.details["method"] == "lexical"
    assert result.score == 1


def _running_run(runner) -> str:
    """The row the runner's progress checkpoints update (a missing or retired run stops the worker)."""
    evaluation = runner.db.create_evaluation("grid", "rag_pipeline", {}, created_by="owner")
    run_id = runner.db.create_run(evaluation)
    assert runner.db.update_run_status(run_id, "running")
    return run_id


@pytest.mark.asyncio
async def test_evaluation_grid_scores_each_sample_with_one_embedding_batch(monkeypatch, tmp_path):
    runner = eval_runner.EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    runner._rag_evaluator = AsyncMock()
    runner._rag_evaluator.evaluate.return_value = {"metrics": {}, "overall_score": 0.5}
    evaluator = metrics.RAGCustomMetrics(CONFIG)
    monkeypatch.setattr(eval_runner, "get_custom_metrics", lambda: evaluator)
    contexts = ["Theatre, Steam"] + [f"text {i}" for i in range(9)]
    monkeypatch.setattr(
        eval_runner,
        "run_rag_pipeline",
        AsyncMock(
            return_value={
                "documents": [{"id": str(i), "content": text} for i, text in enumerate(contexts)],
                "generated_answer": "example",
                "timings": {},
            }
        ),
    )
    batches = []

    async def embed(texts, provider, model_id=None, **kwargs):
        batches.append(list(texts))
        return [[1, 0] for _ in texts]

    monkeypatch.setattr(metrics, "create_embeddings_batch_async", embed)
    samples = [{"input": {"question": "heat steam"}, "expected": {"answer": "example"}}] * 2
    spec = {"rag_pipeline": {"retrievers": [{"top_k": [10, 11, 12]}]}}
    result, _ = await runner._execute_rag_pipeline_run(_running_run(runner), samples, spec, {})
    assert batches == [contexts] * 6
    scores = [s["scores"] for cfg in result["by_config"] for s in cfg["per_sample"]]
    assert [s["retrieval_coverage"] for s in scores] == [0.5] * 6
    assert [s["retrieval_diversity"] for s in scores] == [0.0] * 6


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "unavailable", "denied"])
async def test_runner_keeps_coverage_when_embedding_batch_fails(monkeypatch, tmp_path, failure):
    runner = eval_runner.EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    runner._rag_evaluator = AsyncMock()
    runner._rag_evaluator.evaluate.return_value = {"metrics": {}, "overall_score": 0.5}
    monkeypatch.setattr(eval_runner, "get_custom_metrics", lambda: metrics.RAGCustomMetrics(CONFIG))
    monkeypatch.setattr(
        eval_runner,
        "run_rag_pipeline",
        AsyncMock(
            return_value={"documents": [{"id": "doc", "content": "steam"}], "generated_answer": "text", "timings": {}}
        ),
    )
    started = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()

    async def embed(texts, provider, model_id=None, **kwargs):
        started.set()
        try:
            if failure in ("unavailable", "denied"):
                # The batch function reports every provider failure and refusal as an HTTPException.
                raise HTTPException(
                    status_code=503 if failure == "unavailable" else 403,
                    detail={"error_code": "model_denied" if failure == "denied" else "embedding_unavailable"},
                )
            await release.wait()
            return [[1.0] for _ in texts]
        finally:
            finished.set()

    monkeypatch.setattr(metrics, "create_embeddings_batch_async", embed)
    task = asyncio.create_task(
        runner._execute_rag_pipeline_run(
            _running_run(runner), [{"input": {"question": "steam"}}], {"rag_pipeline": {"custom_metrics_timeout_seconds": 0.3}}, {}
        )
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=3)
        result, _ = await asyncio.wait_for(task, timeout=3)
        scores = result["by_config"][0]["per_sample"][0]["scores"]
        assert scores["retrieval_coverage"] == 1
        assert "retrieval_diversity" not in scores
        if failure == "timeout":
            assert finished.is_set()  # the timed-out call was cancelled, not left running
    finally:
        release.set()
        await asyncio.wait_for(finished.wait(), timeout=3)
