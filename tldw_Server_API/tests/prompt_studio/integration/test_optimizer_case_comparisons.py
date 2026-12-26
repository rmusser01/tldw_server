"""Check optimizer selection and its public evidence on synthetic, local cases."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_optimization as routes
from tldw_Server_API.app.core.Prompt_Management.prompt_studio import HyperparameterOptimizer
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.comparison_scores import (
    CaseScores,
    collect_evaluation_failures,
)
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.mcts_optimizer import MCTSOptimizer
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.optimization_engine import (
    BootstrapOptimizer,
    MetricType,
    MIPROOptimizer,
    OptimizationEngine,
)
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.optimization_strategies import (
    IterativeRefinementOptimizer,
)
from tldw_Server_API.tests.prompt_studio.integration.test_mcts_integration import _seed_prompt_and_tests


@pytest.mark.asyncio
@pytest.mark.parametrize("scores", [[0.4], [0.1, 0.9, 0.2], [0.1, 0.9, 0.2, 0.4, 0.5, 0.6], [0.7, 0.7]])
async def test_exported_optimizer_returns_best_observation_in_order(monkeypatch, scores):
    opt = HyperparameterOptimizer(MagicMock(), AsyncMock())
    trials = iter(range(len(scores)))
    monkeypatch.setattr(opt, "_sample_random_params", lambda *_: {"trial": next(trials)})
    monkeypatch.setattr(opt, "_get_next_params", lambda *_: {"trial": next(trials)})

    async def evaluate(_prompt, _ids, _config, params):
        return scores[params["trial"]]

    monkeypatch.setattr(opt, "_evaluate_params", evaluate)
    result = await opt.optimize(1, [1], {}, max_iterations=len(scores))
    assert result["all_observations"] == [({"trial": i}, score) for i, score in enumerate(scores)]
    assert (result["best_params"], result["best_score"]) == ({"trial": scores.index(max(scores))}, max(scores))
    assert result["improvement"] == pytest.approx(max(scores) - scores[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [0, -1])
async def test_exported_optimizer_rejects_nonpositive_iterations(count):
    opt = HyperparameterOptimizer(MagicMock(), AsyncMock())
    with pytest.raises(ValueError, match="max_iterations"):
        await opt.optimize(1, [1], {}, max_iterations=count)


@pytest.mark.asyncio
async def test_mipro_common_cases_are_accounted_in_durable_api_result(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    baseline, case_ids = _seed_prompt_and_tests(db, n_tests=10)
    project_id = db.get_prompt(baseline)["project_id"]
    optimization = db.create_optimization(
        project_id=project_id,
        name="case comparison",
        initial_prompt_id=baseline,
        optimizer_type="mipro",
        optimization_config={
            "optimizer_type": "mipro",
            "model_config": {"provider": "openai", "model": "offline"},
            "target_metric": "accuracy",
        },
        max_iterations=1,
        status="pending",
    )
    opt_id = int(optimization["id"])
    db.update_optimization(opt_id, {"test_case_ids": case_ids})
    engine = OptimizationEngine(db)
    monkeypatch.setattr(engine.mipro, "_generate_instruction_candidates", AsyncMock(return_value=["candidate"]))

    async def evaluate(*, prompt_id, test_case_id, **kwargs):
        if prompt_id == baseline or test_case_id == case_ids[0]:
            return {"success": True, "scores": {"accuracy": 0.9 if prompt_id == baseline else 1.0}}
        return {"success": False, "actual": {"error": "private synthetic diagnostic"}}

    monkeypatch.setattr(engine.test_runner, "run_single_test", evaluate)
    result = await engine.optimize(opt_id, runtime_model_config={"provider": "openai", "model": "offline"})
    assert result["optimized_prompt_id"] == baseline
    assert result["initial_score"] == pytest.approx(0.9)
    assert result["final_score"] == pytest.approx(0.9)
    assert result["iteration_history"][0]["score"] == pytest.approx(0.1)
    assert result["improvement"] == pytest.approx(0.0)
    failures = result["final_metrics"]["evaluation_failures"]
    assert [row["test_case_id"] for row in failures] == case_ids[1:]
    assert all(row["prompt_id"] == result["iteration_history"][0]["prompt_id"] for row in failures)
    assert "private synthetic diagnostic" not in str(failures)
    assert db.get_optimization(opt_id)["final_metrics"]["evaluation_failures"] == failures
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.get_prompt_studio_db] = lambda: db
    app.dependency_overrides[routes.get_prompt_studio_user] = lambda: {"user_id": "unit"}
    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.prompt_studio_deps.require_project_access", AsyncMock())
    path = next(route.path for route in routes.router.routes if route.name == "get_optimization")
    with TestClient(app) as client:
        response = client.get(path.replace("{optimization_id}", str(opt_id)))
    assert response.status_code == 200, response.text
    assert response.json()["data"]["final_metrics"]["evaluation_failures"] == failures


@pytest.mark.asyncio
async def test_mcts_partial_rollout_is_not_cached_and_recovers(prompt_studio_dual_backend_db):
    backend, db = prompt_studio_dual_backend_db
    base, ids = _seed_prompt_and_tests(db, n_tests=10)
    runner = AsyncMock()
    fail = True

    async def evaluate(*, test_case_id, **kwargs):
        if fail and test_case_id != ids[0]:
            raise TimeoutError("private timeout fixture")
        return {"success": True, "scores": {"accuracy": 1.0}}

    runner.run_single_test.side_effect = evaluate
    optimizer = MCTSOptimizer(db, runner)
    options = {
        "base_prompt": db.get_prompt(base),
        "system_text": "same",
        "user_text": "same",
        "test_case_ids": ids,
        "model_config": {"model": "fixture", "credentials_resolved": True},
        "target_metric": MetricType.ACCURACY,
        "feedback_enabled": False,
        "feedback_threshold": 8,
        "feedback_max_retries": 0,
    }
    old_key = optimizer._make_eval_cache_key(
        "same",
        "same",
        options["model_config"],
        ids,
        MetricType.ACCURACY,
        test_case_fingerprint=optimizer._test_case_behavior_fingerprint(ids),
    )
    optimizer._db_cache_set("eval:fixed-cases-v1:" + old_key, 1.0)
    if backend == "sqlite":
        assert optimizer._db_cache_get("eval:fixed-cases-v1:" + old_key) == 1.0
    first, _ = await optimizer._evaluate_with_feedback(**options)
    assert first == pytest.approx(0.1)
    assert not optimizer._eval_cache
    fail = False
    second, _ = await optimizer._evaluate_with_feedback(**options)
    assert second == pytest.approx(1.0) and runner.run_single_test.await_count == 20
    third, _ = await optimizer._evaluate_with_feedback(**options)
    assert third == second and runner.run_single_test.await_count == 20


@pytest.mark.asyncio
async def test_hyperparameter_diagnostics_distinguish_trials_and_failure_sources(monkeypatch):
    runner = AsyncMock()
    optimizer = HyperparameterOptimizer(MagicMock(), runner)
    trials = iter([1, 2])
    monkeypatch.setattr(optimizer, "_sample_random_params", lambda _: {"trial": next(trials)})

    async def evaluate(*, test_case_id, model_config, **kwargs):
        if model_config["parameters"]["trial"] == 1:
            return {"success": True, "scores": {"aggregate_score": 0.9}}
        if test_case_id == 1:
            return {"success": True, "scores": {"aggregate_score": 1}}
        if test_case_id == 2:
            return {"success": False, "actual": {"error_code": "provider_unavailable"}}
        if test_case_id == 3:
            return {"success": True, "scores": {"aggregate_score": float("nan")}}
        return {"success": False, "actual": {"error_code": "missing_required_variable"}}

    runner.run_single_test.side_effect = evaluate
    result = await optimizer.optimize(17, list(range(1, 11)), {}, max_iterations=2)
    assert result["all_observations"] == [({"trial": 1}, 0.9), ({"trial": 2}, 0.2)]
    assert result["best_params"] == {"trial": 1}
    assert result["final_metrics"]["evaluation_failures"] == [
        {"trial": 2, "prompt_id": 17, "test_case_id": case, "reason": reason}
        for case, reason in [(2, "provider_unavailable"), (3, "invalid_score"), (4, "case_failed"), (5, "case_failed")]
    ]


@pytest.mark.parametrize("metric", ["accuracy", "aggregate_score"])
def test_reviewed_optimizer_scores_only_count_automatically_graded_cases(metric):
    scores = CaseScores(prompt_id=7)
    with collect_evaluation_failures() as failures:
        for case, mode, score in [(1, "exact_response", 1), (2, "human_review", None), (3, "exact_response", 0)]:
            result = {"success": True, "scores": {"grading_mode": mode, "aggregate_score": score}}
            scores.add(case, result, metric)
        scores.add(4, {"success": False, "scores": {"grading_mode": "exact_response"}}, metric)
    assert scores.attempted == 3
    assert scores.validated == 2
    assert scores.mean == pytest.approx(1 / 3)
    assert failures == [{"prompt_id": 7, "test_case_id": 4, "reason": "case_failed"}]


def test_manual_reviews_are_excluded_from_automatic_examples_and_refinement():
    manual = {"success": True, "scores": {"grading_mode": "human_review", "aggregate_score": None}}
    mismatch = {"success": True, "scores": {"grading_mode": "exact_response", "aggregate_score": 0}}
    runs = [manual, mismatch]
    bootstrap = BootstrapOptimizer(MagicMock(), AsyncMock())
    assert bootstrap._select_examples(runs, 2, "best") == [mismatch]
    assert bootstrap._select_examples([manual], 2, "best") == []
    refinement = IterativeRefinementOptimizer(MagicMock(), AsyncMock())
    assert [error["score"] for error in refinement._analyze_errors(runs)] == [0]


@pytest.mark.asyncio
async def test_mipro_uses_successful_aggregate_only_runner_for_accuracy():
    runner = AsyncMock()
    runner.run_single_test.return_value = {"success": True, "scores": {"aggregate_score": 0.9}}
    optimizer = MIPROOptimizer(MagicMock(), runner)
    assert await optimizer._evaluate_prompt(7, [1, 2], {}, MetricType.ACCURACY, on_provider_success=AsyncMock()) == 0.9


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["bootstrap", "iterative"])
async def test_partial_refinement_cannot_replace_stronger_baseline(strategy, monkeypatch):
    runner = AsyncMock()

    async def evaluate(*, prompt_id, test_case_id, **kwargs):
        if prompt_id == 1 or test_case_id == 1:
            return {"success": True, "scores": {"aggregate_score": 0.9 if prompt_id == 1 else 1.0}}
        return {"success": False}

    runner.run_single_test.side_effect = evaluate
    if strategy == "bootstrap":
        opt = BootstrapOptimizer(MagicMock(), runner)
        monkeypatch.setattr(opt, "_create_prompt_with_examples", AsyncMock(return_value=2))
        options = {}
    else:
        opt = IterativeRefinementOptimizer(MagicMock(), runner)
        monkeypatch.setattr(opt, "_analyze_errors", lambda _: ["refine"])
        monkeypatch.setattr(opt, "_generate_refinement", AsyncMock(return_value="refined"))
        monkeypatch.setattr(opt, "_create_refined_prompt", AsyncMock(return_value=2))
        options = {"max_iterations": 1}
    result = await opt.optimize(1, list(range(1, 11)), {}, **options)
    assert result["optimized_prompt_id"] == 1
    assert result["final_score"] == pytest.approx(0.9)
    assert result["improvement"] == pytest.approx(0)
    assert [item["test_case_id"] for item in result["final_metrics"]["evaluation_failures"]] == list(range(2, 11))


@pytest.mark.asyncio
@pytest.mark.parametrize("optimizer_type", [MIPROOptimizer, MCTSOptimizer])
async def test_optimizer_selects_requested_score_and_reports_missing_metric(optimizer_type):
    runner = AsyncMock()
    optimizer = optimizer_type(MagicMock(), runner)
    runner.run_single_test.return_value = {"success": True, "scores": {"aggregate_score": 0.75, "reward": 7.5}}
    assert await optimizer._evaluate_prompt(7, [1], {}, MetricType.ACCURACY) == 0.75
    assert await optimizer._evaluate_prompt(7, [1], {}, MetricType.REWARD) == 7.5
    assert await optimizer._evaluate_prompt(7, [1], {}, MetricType.AGGREGATE_SCORE) == 0.75
    runner.run_single_test.return_value["scores"]["accuracy"] = 0
    assert await optimizer._evaluate_prompt(7, [1], {}, MetricType.ACCURACY) == 0
    with collect_evaluation_failures() as failures:
        with pytest.raises(ValueError, match="unsupported_metric"):
            await optimizer._evaluate_prompt(7, [1], {}, MetricType.F1_SCORE)
    assert failures == [{"prompt_id": 7, "test_case_id": 1, "reason": "unsupported_metric"}]
