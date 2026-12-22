"""Nightly RAG metrics with real gauge registration and deterministic pipeline responses."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Metrics.metrics_manager import MetricsRegistry
from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as pipeline
from tldw_Server_API.app.services import quality_eval_scheduler as scheduler

pytestmark = pytest.mark.unit


@pytest.fixture
def evaluation(tmp_path, monkeypatch):
    registry = MetricsRegistry()
    monkeypatch.setattr(scheduler, "set_gauge", registry.set_gauge)
    run = AsyncMock()
    monkeypatch.setattr(pipeline, "run_rag_pipeline", run)
    dataset = tmp_path / "eval.jsonl"

    async def evaluate(*results):
        dataset.write_text("".join(json.dumps({"query": str(i)}) + "\n" for i in range(len(results))), encoding="utf-8")
        run.reset_mock()
        run.side_effect = results
        await scheduler._run_eval_once(dataset, "nightly")
        assert run.await_count == len(results)

    def samples(name):
        rows = registry.get_gauge_samples("rag_eval_" + name, 0, float("inf"), labels={"dataset": "nightly"})
        return [value for _, value in rows]

    return evaluate, samples


@pytest.mark.asyncio
async def test_measured_zero_counts_but_missing_verification_does_not(evaluation):
    evaluate, samples = evaluation
    await evaluate(
        pipeline.UnifiedSearchResult(
            documents=[], query="test", generated_answer="yes", metadata={"post_verification": {"unsupported_ratio": 0}}
        ),
        {"generated_answer": "yes", "metadata": {"post_verification": {"unsupported_ratio": 0.6}}},
        {"generated_answer": "yes", "metadata": {"hard_citations": {"coverage": 0}}},
        {"generated_answer": "yes", "metadata": {"post_verification": {}, "hard_citations": {"coverage": 0.8}}},
        {"generated_answer": "yes"},
        RuntimeError("provider unavailable"),
    )
    assert samples("faithfulness_score") == pytest.approx([0.7])
    assert samples("coverage_score") == pytest.approx([0.4])
    assert samples("attempted_queries") == [6]
    assert samples("failed_queries") == [1]
    assert samples("faithfulness_samples") == samples("coverage_samples") == [2]
    assert len(samples("last_run_timestamp")) == len(samples("last_attempt_timestamp")) == 1


@pytest.mark.asyncio
async def test_empty_unverified_and_failed_runs_preserve_the_last_success(evaluation):
    evaluate, samples = evaluation
    await evaluate({"generated_answer": "answer", "metadata": {"post_verification": {"unsupported_ratio": 0.5}}})
    previous = samples("last_run_timestamp")
    await evaluate(
        {},
        {"generated_answer": None, "metadata": {"post_verification": {"unsupported_ratio": 0}}},
        {
            "generated_answer": "text",
            "metadata": {"post_verification": {"verification_available": False, "unsupported_ratio": 0}},
        },
        {"generated_answer": "text", "metadata": {"hard_citations": {"coverage": 1}}},
    )
    await evaluate(RuntimeError("no service"))
    await evaluate()
    assert samples("faithfulness_score") == [0.5]
    assert samples("last_run_timestamp") == previous
    assert len(samples("last_attempt_timestamp")) == 4
    assert samples("attempted_queries") == [1, 4, 1, 0]
    assert samples("failed_queries") == [0, 0, 1, 0]
    assert samples("faithfulness_samples") == [1, 0, 0, 0]
    assert samples("coverage_samples") == [0, 1, 0, 0]
    assert samples("coverage_score") == [1]


@pytest.mark.asyncio
async def test_invalid_ratios_do_not_hide_valid_coverage(evaluation):
    evaluate, samples = evaluation
    await evaluate(
        *[
            {
                "generated_answer": "text",
                "metadata": {"post_verification": {"unsupported_ratio": value}, "hard_citations": {"coverage": 0.5}},
            }
            for value in [None, False, -1, 1.1, "invalid", "NaN", float("inf")]
        ]
    )
    assert samples("faithfulness_score") == samples("last_run_timestamp") == []
    assert samples("coverage_samples") == [7]
    assert samples("failed_queries") == [0]


def test_loader_stops_reading_after_fifty_valid_queries(monkeypatch, tmp_path):
    path = tmp_path / "data.jsonl"
    path.touch()
    consumed = []

    def lines():
        yield from ["", "invalid", "[]", "null", '{"query":null}', '{"query":"  "}']
        yield "[" * 5000 + "]" * 5000
        for index in range(55):
            consumed.append(index)
            yield json.dumps({"query": str(index)})

    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: nullcontext(lines()))
    assert [entry.query for entry in scheduler._load_eval_set(path)] == [str(i) for i in range(50)]
    assert consumed == list(range(50))
