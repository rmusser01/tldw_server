"""RAG score contracts from judge invocation through response serialization."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Evaluations import rag_evaluator as rag

pytestmark = pytest.mark.unit
CONTEXT_METRICS = ["context_relevance", "context_precision"]


@given(st.floats(min_value=1, max_value=5))
def test_valid_numeric_grades_preserve_fractional_values(grade):
    assert rag._parse_rag_grade(grade) == rag._parse_rag_grade(str(grade)) == grade


@pytest.fixture
def evaluator():
    return rag.RAGEvaluator(embedding_provider=None, embedding_model=None)


@pytest.mark.parametrize("metrics", [CONTEXT_METRICS, *([name] for name in CONTEXT_METRICS)])
async def test_context_judgments_are_request_scoped_and_ordered(evaluator, monkeypatch, metrics):
    contexts = [str(i) for i in range(20)]
    calls = []

    def judge(provider, context, *_args, model_override, **_kwargs):
        calls.append((provider, model_override, context))
        return str(1 + (int(context) + int(model_override)) % 5)

    monkeypatch.setattr(rag, "analyze", judge)
    for provider, model in [("openai", "0"), ("openai", "0"), ("anthropic", "1")]:
        calls.clear()
        result = await evaluator.evaluate(
            "query", contexts, "response", metrics=metrics, api_name=provider, model=model
        )
        assert calls == [(provider, model, context) for context in contexts]
        assert list(result["metrics"]) == metrics
        for name, metric in result["metrics"].items():
            assert metric["name"] == name
            assert metric["metadata"]["individual_scores"] == [(i + int(model)) % 5 / 4 for i in range(20)]
            assert metric["metadata"]["judged_count"] == 20
            assert metric["metadata"]["failed_count"] == 0
            assert metric["score"] == 0.5


@pytest.mark.parametrize("raw", ["NaN", "inf", "-inf", "-1", "5.1", "two", None, True])
async def test_unavailable_judgments_are_excluded_from_every_metric(evaluator, monkeypatch, raw):
    monkeypatch.setattr(rag, "analyze", lambda *_a, **_kw: raw)
    metrics = ["relevance", "faithfulness", "answer_similarity", *CONTEXT_METRICS, "context_recall"]
    result = await evaluator.evaluate("query", ["doc"], "response", "truth", metrics=metrics)
    assert result["metrics"] == {}
    assert set(result["failed_metrics"]) == set(metrics)
    assert "overall_score" not in result
    for name in CONTEXT_METRICS:
        assert result["failed_metric_details"][name] == {
            "individual_scores": [None],
            "judged_count": 0,
            "failed_count": 1,
        }
    assert result["partial_results"]


@pytest.mark.parametrize(
    "weights",
    [
        None,
        {"relevance": 3, "faithfulness": 1, "context_relevance": 1},
        {"answer_relevance": 3, "answer_faithfulness": 1, "context_relevance": 1},
    ],
)
async def test_implicit_and_explicit_metrics_share_weighting_and_advice(evaluator, monkeypatch, weights):
    def judge(_provider, text, *_a, **_kw):
        return {"query": "2", "response": "1", "doc": "5"}[text]

    monkeypatch.setattr(rag, "analyze", judge)
    defaults = await evaluator.evaluate("query", ["doc"], "response", metric_weights=weights)
    assert set(defaults["metrics"]) == {"answer_relevance", "answer_faithfulness", "context_relevance"}
    for names in [["relevance", "faithfulness"], ["answer_relevance", "answer_faithfulness"]]:
        explicit = await evaluator.evaluate(
            "query", ["doc"], "response", metrics=[*names, "context_relevance"], metric_weights=weights
        )
        assert set(explicit["metrics"]) == {
            "answer_relevance",
            "answer_faithfulness",
            "relevance",
            "faithfulness",
            "context_relevance",
        }
        assert (
            defaults["overall_score"]
            == explicit["overall_score"]
            == pytest.approx(1.25 / 3 if weights is None else 1.75 / 5)
        )
        assert defaults["suggestions"] == explicit["suggestions"]
        assert len(defaults["suggestions"]) == 2


async def test_negative_embedding_cosine_is_a_bounded_observation(monkeypatch):
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create as embeddings

    model = "offline-cosine"
    config = {"default_model_id": model, "models": {model: {"provider": "openai", "model_name_or_path": model}}}
    monkeypatch.setattr(rag, "get_embedding_config", lambda: {"embedding_config": config})
    seen = []

    def embed(texts, **kwargs):
        seen.extend(texts)
        return [{"left": [1, 0], "right": [-1, 0]}[text] for text in texts]

    monkeypatch.setattr(embeddings, "get_openai_embeddings_batch", embed)
    monkeypatch.setattr(rag, "analyze", lambda *args, **kwargs: pytest.fail("Unexpected judge fallback"))
    evaluator = rag.RAGEvaluator(embedding_provider="openai", embedding_model=model)
    evaluator.embedding_available = True
    result = await evaluator.evaluate("query", ["doc"], "left", "right", metrics=["answer_similarity"])
    assert seen == ["left", "right"]
    metric = result["metrics"]["answer_similarity"]
    assert (metric["method"], metric["score"], metric["raw_score"], result["overall_score"]) == ("embeddings", 0, 1, 0)


@pytest.mark.parametrize(("with_valid", "with_answer"), [(True, True), (False, True), (False, False)])
async def test_rag_endpoint_serializes_ordered_context_evidence(monkeypatch, tmp_path, with_valid, with_answer):
    from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_unified as api
    from tldw_Server_API.app.api.v1.API_Deps import usage_quota_deps
    from tldw_Server_API.app.core.Evaluations import unified_evaluation_service as services
    from tldw_Server_API.app.core.Evaluations import user_rate_limiter

    runtime = AsyncMock()
    handle = SimpleNamespace(api_key=None, app_config={}, provider="openai")
    monkeypatch.setattr(usage_quota_deps, "enforce_llm_quota", AsyncMock())
    monkeypatch.setattr(api, "_estimate_tokens_from_texts", Mock(return_value=1))
    monkeypatch.setattr(
        api, "_resolve_and_validate_eval_provider", AsyncMock(return_value=("openai", "judge", handle, runtime))
    )
    monkeypatch.setenv("EVALUATIONS_TEST_DB_PATH", str(tmp_path / "webhooks.db"))
    limiter = AsyncMock()
    limiter.check_rate_limit.return_value = True, {}
    monkeypatch.setattr(user_rate_limiter, "get_user_rate_limiter_for_user", lambda _: limiter)
    service = services.UnifiedEvaluationService(db_path=str(tmp_path / "evaluation.db"), enable_webhooks=False)
    monkeypatch.setattr(services, "get_unified_evaluation_service_for_user", lambda _: service)

    def judge(_provider, text, *_args, **_kwargs):
        if text == "query":
            return "3"
        if text == "outage":
            raise RuntimeError("provider unavailable")
        return {"good": "5", "poor": "1", "invalid": "NaN"}[text]

    monkeypatch.setattr(rag, "analyze", judge)
    contexts = ["poor", "invalid", "good", "outage"] if with_valid else ["invalid", "outage"]
    result = await api.evaluate_rag(
        api.RAGEvaluationRequest(
            query="query",
            retrieved_contexts=contexts,
            generated_response="response",
            metrics=["relevance", *CONTEXT_METRICS] if with_answer else CONTEXT_METRICS,
        ),
        http_request=SimpleNamespace(),
        response=None,
        user_id="user-1",
        current_user=SimpleNamespace(id=1, id_str="user-1"),
    )
    payload = json.loads(result.model_dump_json())
    assert payload["overall_score"] == (0.5 if with_answer else None)
    assert payload["metadata"]["partial_results"]
    for name in CONTEXT_METRICS:
        if with_valid:
            metric = payload["metrics"][name]
            assert metric["metadata"] == {"judged_count": 2, "failed_count": 2, "individual_scores": [0, None, 1, None]}
            assert metric["score"] == 0.5
        else:
            assert name not in payload["metrics"]
            assert name in payload["metadata"]["failed_metrics"]
            assert payload["metadata"]["failed_metric_details"][name] == {
                "judged_count": 0,
                "failed_count": 2,
                "individual_scores": [None, None],
            }


async def test_batch_sample_without_judgments_never_passes(evaluator, monkeypatch, tmp_path):
    from tldw_Server_API.app.core.Evaluations.eval_runner import EvaluationRunner

    monkeypatch.setattr(rag, "analyze", lambda *_a, **_kw: None)
    runner = EvaluationRunner(db_path=str(tmp_path / "eval.db"))
    runner._rag_evaluator = evaluator
    sample = {"input": {"query": "q", "contexts": ["doc"], "response": "r"}}
    result = await runner._eval_rag(sample, {"metrics": CONTEXT_METRICS, "threshold": 0}, {}, "sample")
    assert result["error"]
    assert "avg_score" not in result
    assert not result.get("passed")


@pytest.mark.parametrize("contexts", [["good", "missing"], ["poor", "missing"], ["missing"]])
async def test_pipeline_mean_uses_only_judged_samples(evaluator, monkeypatch, tmp_path, contexts):
    from tldw_Server_API.app.core.Evaluations import eval_runner

    async def retrieve(config):
        return {"documents": [{"content": config.request.query}], "generated_answer": "response"}

    monkeypatch.setattr(eval_runner, "run_rag_pipeline", retrieve)
    monkeypatch.setattr(rag, "analyze", lambda _provider, text, *_a, **_kw: {"good": "5", "poor": "1"}.get(text))
    runner = eval_runner.EvaluationRunner(db_path=str(tmp_path / "eval.db"))
    runner._rag_evaluator = evaluator
    eval_spec = {"metrics": ["context_precision"], "rag_pipeline": {"custom_metrics": False}}
    evaluation = runner.db.create_evaluation("rag judged samples", "rag_pipeline", eval_spec)
    run_id = runner.db.create_run(evaluation)
    runner.db.update_run_status(run_id, "running")
    results, _usage = await runner._execute_rag_pipeline_run(
        run_id=run_id,
        samples=[{"input": {"question": text}} for text in contexts],
        eval_spec=eval_spec,
        eval_config={},
    )
    config = results["by_config"][0]
    assert config["per_sample"][-1]["overall"] is None
    expected = {"good": 1.0, "poor": 0.0}.get(contexts[0])
    assert config["aggregate"]["overall"] == expected
    assert config["aggregate"]["config_score"] == expected
    assert bool(results["leaderboard"]) is (expected is not None)
    assert (results["best_config"] is None) is (expected is None)


async def test_unavailable_only_weighted_metric_has_no_overall(evaluator, monkeypatch):
    monkeypatch.setattr(rag, "analyze", lambda _p, text, *_a, **_kw: "3" if text == "query" else None)
    result = await evaluator.evaluate(
        "query",
        ["missing"],
        "response",
        metrics=["relevance", "context_precision"],
        metric_weights={"context_precision": 1},
    )
    assert result["metrics"]["relevance"]["score"] == 0.5
    assert "overall_score" not in result


@pytest.mark.parametrize("observed", [False, True])
async def test_workflow_threshold_zero_requires_an_observed_score(evaluator, monkeypatch, observed):
    from tldw_Server_API.app.api.v1.API_Deps import usage_quota_deps
    from tldw_Server_API.app.core.Evaluations import unified_evaluation_service as services
    from tldw_Server_API.app.core.Evaluations import user_rate_limiter
    from tldw_Server_API.app.core.Workflows.adapters.evaluation import eval as workflow

    monkeypatch.setattr(rag, "analyze", lambda *_a, **_kw: "1" if observed else None)
    outcome = await evaluator.evaluate("q", ["doc"], "r", metrics=["context_precision"])
    service = AsyncMock()
    service.evaluate_rag.return_value = {"results": outcome}
    monkeypatch.setattr(services, "UnifiedEvaluationService", lambda **_: service)
    monkeypatch.setattr(workflow, "is_test_mode", lambda: False)
    result = await workflow.run_evaluations_adapter(
        {"action": "rag", "question": "q", "response": "r", "contexts": ["doc"], "threshold": 0},
        {"user_id": "1"},
    )
    assert result["score"] == (0.0 if observed else None)
    assert result["passed"] is observed
    assert result["metrics"] == outcome["metrics"]
    assert result["details"] == outcome


@pytest.mark.parametrize("expected_ids", [["different"], []])
async def test_pipeline_retrieval_only_ranking_requires_evidence(evaluator, monkeypatch, tmp_path, expected_ids):
    from tldw_Server_API.app.core.Evaluations import eval_runner

    monkeypatch.setattr(
        eval_runner, "run_rag_pipeline", AsyncMock(return_value={"documents": [{"id": "doc", "content": "text"}]})
    )
    monkeypatch.setattr(rag, "analyze", lambda *_a, **_kw: None)
    runner = eval_runner.EvaluationRunner(db_path=str(tmp_path / "eval.db"))
    progress = Mock()
    monkeypatch.setattr(runner.db, "update_run_progress", progress)
    runner._rag_evaluator = evaluator
    results, _usage = await runner._execute_rag_pipeline_run(
        run_id="run",
        samples=[{"input": {"question": "query"}, "expected": {"relevant_ids": expected_ids}}],
        eval_spec={
            "metrics": ["context_precision"],
            "rag_pipeline": {
                "custom_metrics": False,
                "aggregation_weights": {"rag_overall": 0, "mrr": 1},
            },
        },
        eval_config={},
    )
    assert results["by_config"][0]["aggregate"]["config_score"] == (0.0 if expected_ids else None)
    assert bool(results["leaderboard"]) is bool(expected_ids)
    assert progress.call_args.args[1]["failed_samples"] == (0 if expected_ids else 1)
