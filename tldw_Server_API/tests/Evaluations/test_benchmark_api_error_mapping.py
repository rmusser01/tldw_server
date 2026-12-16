from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import benchmark_api as benchmark_module


class _LoggerStub:
    def __init__(self):
        self.errors = []

    def error(self, message, *args, **kwargs):
        self.errors.append(str(message))


def _assert_sanitized_error_log(logger_stub, expected_message):
    assert logger_stub.errors == [expected_message]
    assert "/private/" not in logger_stub.errors[0]
    assert "exploded" not in logger_stub.errors[0]


@pytest.mark.asyncio
async def test_list_benchmarks_sanitizes_generic_failure(monkeypatch):
    logger_stub = _LoggerStub()

    class _BrokenRegistry:
        def list_benchmarks(self):
            raise RuntimeError("benchmark registry exploded at /private/benchmarks.db")

    monkeypatch.setattr(benchmark_module, "logger", logger_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.benchmark_registry.get_registry", lambda: _BrokenRegistry())

    with pytest.raises(HTTPException) as exc_info:
        await benchmark_module.list_benchmarks()

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "Failed to list benchmarks"
    _assert_sanitized_error_log(logger_stub, "Failed to list benchmarks")


@pytest.mark.asyncio
async def test_get_benchmark_info_sanitizes_generic_failure(monkeypatch):
    logger_stub = _LoggerStub()

    class _BrokenRegistry:
        def get(self, name):
            return object()

        def get_benchmark_info(self, name):
            raise RuntimeError("benchmark registry exploded at /private/benchmarks.db")

    monkeypatch.setattr(benchmark_module, "logger", logger_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.benchmark_registry.get_registry", lambda: _BrokenRegistry())

    with pytest.raises(HTTPException) as exc_info:
        await benchmark_module.get_benchmark_info("demo-benchmark")

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "Failed to get benchmark info"
    _assert_sanitized_error_log(logger_stub, "Failed to get benchmark info")


@pytest.mark.asyncio
async def test_get_benchmark_samples_sanitizes_generic_failure(monkeypatch):
    logger_stub = _LoggerStub()

    class _Registry:
        def get(self, name):
            return object()

    def _raise_dataset_error(*args, **kwargs):
        raise RuntimeError("benchmark dataset exploded at /private/benchmarks.json")

    monkeypatch.setattr(benchmark_module, "logger", logger_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.benchmark_registry.get_registry", lambda: _Registry())
    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.benchmark_loaders.load_benchmark_dataset", _raise_dataset_error)

    with pytest.raises(HTTPException) as exc_info:
        await benchmark_module.get_benchmark_samples("demo-benchmark", limit=5)

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "Failed to get samples"
    _assert_sanitized_error_log(logger_stub, "Failed to get benchmark samples")


@pytest.mark.asyncio
async def test_run_benchmark_sanitizes_generic_failure(monkeypatch):
    logger_stub = _LoggerStub()

    class _Registry:
        def get(self, name):
            return SimpleNamespace(evaluation_type="demo-eval")

        def create_evaluator(self, name):
            class _Evaluator:
                def format_for_custom_metric(self, item):
                    return {
                        "name": "demo-metric",
                        "description": "demo",
                        "evaluation_prompt": "{question}",
                        "input_data": {"question": item["question"]},
                        "scoring_criteria": {"accuracy": "high"},
                    }

            return _Evaluator()

    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.benchmark_registry.get_registry", lambda: _Registry())
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.benchmark_loaders.load_benchmark_dataset",
        lambda *args, **kwargs: [{"question": "What is 2+2?", "category": "math"}],
    )
    manager = SimpleNamespace(
        evaluate_custom_metric=AsyncMock(return_value={"score": 1.0, "explanation": "ok"}),
        store_evaluation=AsyncMock(side_effect=RuntimeError("benchmark storage exploded at /private/evals.db")),
    )
    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.evaluation_manager.EvaluationManager", lambda **_kwargs: manager)
    monkeypatch.setattr(benchmark_module, "logger", logger_stub)

    request = benchmark_module.BenchmarkRunRequest(
        limit=1,
        api_name="openai",
        parallel=1,
        save_results=True,
    )

    with pytest.raises(HTTPException) as exc_info:
        await benchmark_module.run_benchmark(
            "demo-benchmark",
            request,
            current_user=SimpleNamespace(id=1),
        )

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "Failed to run benchmark"
    _assert_sanitized_error_log(logger_stub, "Failed to run benchmark")


@pytest.mark.asyncio
async def test_run_benchmark_sanitizes_item_evaluation_failure_log(monkeypatch):
    logger_stub = _LoggerStub()

    class _Registry:
        def get(self, name):
            return SimpleNamespace(evaluation_type="demo-eval")

        def create_evaluator(self, name):
            class _Evaluator:
                def format_for_custom_metric(self, item):
                    return {
                        "name": "demo-metric",
                        "description": "demo",
                        "evaluation_prompt": "{question}",
                        "input_data": {"question": item["question"]},
                        "scoring_criteria": {"accuracy": "high"},
                    }

            return _Evaluator()

    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.benchmark_registry.get_registry", lambda: _Registry())
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.benchmark_loaders.load_benchmark_dataset",
        lambda *args, **kwargs: [{"question": "What is 2+2?", "category": "math"}],
    )
    manager = SimpleNamespace(
        evaluate_custom_metric=AsyncMock(side_effect=RuntimeError("benchmark item exploded at /private/evals.db")),
    )
    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.evaluation_manager.EvaluationManager", lambda **_kwargs: manager)
    monkeypatch.setattr(benchmark_module, "logger", logger_stub)

    request = benchmark_module.BenchmarkRunRequest(
        limit=1,
        api_name="openai",
        parallel=1,
        save_results=False,
    )

    response = await benchmark_module.run_benchmark(
        "demo-benchmark",
        request,
        current_user=SimpleNamespace(id=1),
    )

    assert response.total_samples == 1
    assert response.results_summary["successful"] == 0
    assert response.results_summary["failed"] == 1
    _assert_sanitized_error_log(logger_stub, "Benchmark item evaluation failed")


@pytest.mark.asyncio
async def test_run_benchmark_counts_an_unscored_item_apart(monkeypatch):
    """A scored, an unscored (score None) and a raised item: only the scored one is a success, and only it
    reaches the averages, by_category and the stored scores (owner, 2026-11-10; TASK-15485)."""
    replies = {
        "scored": {"score": 0.8, "explanation": "ok"},
        "unscored": {"score": None, "explanation": "Error: 429 rate limited"},
        "raised": RuntimeError("benchmark item exploded"),
    }

    async def _evaluate(**kwargs):
        reply = replies[kwargs["input_data"]["question"]]
        if isinstance(reply, Exception):
            raise reply
        return reply

    class _Registry:
        def get(self, name):
            return SimpleNamespace(evaluation_type="demo-eval")

        def create_evaluator(self, name):
            return SimpleNamespace(
                format_for_custom_metric=lambda item: {
                    "name": "demo-metric",
                    "description": "demo",
                    "evaluation_prompt": "{question}",
                    "input_data": {"question": item["question"]},
                    "scoring_criteria": {"accuracy": "high"},
                }
            )

    store = AsyncMock(return_value="eval-1")
    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.benchmark_registry.get_registry", lambda: _Registry())
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.benchmark_loaders.load_benchmark_dataset",
        lambda *args, **kwargs: [{"question": question, "category": "math"} for question in replies],
    )
    manager = SimpleNamespace(evaluate_custom_metric=_evaluate, store_evaluation=store)
    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.evaluation_manager.EvaluationManager", lambda **_kwargs: manager)

    request = benchmark_module.BenchmarkRunRequest(limit=3, api_name="openai", parallel=3, save_results=True)
    response = await benchmark_module.run_benchmark(
        "demo-benchmark", request, current_user=SimpleNamespace(id=1)
    )

    summary = response.results_summary
    assert [summary[k] for k in ("total_evaluated", "successful", "failed", "unscored")] == [3, 1, 1, 1]
    assert [summary[k] for k in ("average_score", "min_score", "max_score")] == [0.8, 0.8, 0.8]
    assert summary["by_category"] == {"math": {"count": 1, "average": 0.8}}
    assert store.await_args.kwargs["results"]["scores"] == [0.8]


@pytest.mark.asyncio
async def test_evaluate_simpleqa_sanitizes_generic_failure(monkeypatch):
    from tldw_Server_API.app.core.Evaluations import simpleqa_eval

    logger_stub = _LoggerStub()

    def _raise_simpleqa_error(*args, **kwargs):
        raise RuntimeError("simpleqa backend exploded at /private/simpleqa")

    monkeypatch.setattr(benchmark_module, "logger", logger_stub)
    monkeypatch.setattr(simpleqa_eval, "SimpleQAEvaluation", _raise_simpleqa_error)

    with pytest.raises(HTTPException) as exc_info:
        await benchmark_module.evaluate_simpleqa(
            question="What is 2+2?",
            api_name="openai",
            strict_grading=True,
            answer=benchmark_module.SimpleQAAnswer(expected_answer="4", model_response="four"),
            current_user=SimpleNamespace(id=1),
        )

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "Evaluation failed"
    _assert_sanitized_error_log(logger_stub, "SimpleQA evaluation failed")


@pytest.mark.asyncio
async def test_evaluate_questions_records_policy_refusal_as_unscored(monkeypatch):
    from tldw_Server_API.app.core.Evaluations import qa_recipe_runner
    from tldw_Server_API.app.core.Evaluations.benchmark_recipes import QARecipe
    from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal

    async def _complete_refused(*args, **kwargs):
        raise LLMPolicyRefusal("content filtered by provider")

    monkeypatch.setattr(qa_recipe_runner, "_complete", _complete_refused)
    recipe = QARecipe()
    results = await qa_recipe_runner.evaluate_questions(
        "qa-refusal",
        [{"id": "1", "question": "Blocked prompt?", "answer": "expected"}],
        recipe,
        provider="openai",
        api_key="test-key",
        parallel=1,
    )
    assert len(results) == 1
    assert results[0]["score"] is None
    assert "content filtered" in results[0]["explanation"]
