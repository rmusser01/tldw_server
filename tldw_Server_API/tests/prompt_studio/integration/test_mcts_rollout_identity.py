"""MCTS must keep selected versions, traces and case measurements together."""

import hashlib
from collections import Counter
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Prompt_Management.prompt_studio import ws_connections
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.event_broadcaster import EventBroadcaster
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.mcts_optimizer import MCTSOptimizer
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.optimization_budget import check_provider_budget
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.optimization_strategies import (
    IterativeRefinementOptimizer,
)
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.types_common import MetricType
from tldw_Server_API.tests.prompt_studio.integration.test_mcts_integration import (
    _create_mcts_optimization,
    _seed_prompt_and_tests,
)
from tldw_Server_API.tests.prompt_studio.integration.test_mcts_observability_and_persistence import _as_dict

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


class RecordingRunner:
    """Return distinct target and aggregate grades to detect scoring substitutions."""

    def __init__(self, db):
        self.db = db
        self.calls = []

    async def run_single_test(self, *, prompt_id, test_case_id, model_config, metrics=None):
        self.calls.append((prompt_id, test_case_id, model_config["model"], metrics))
        prompt = self.db.get_prompt(prompt_id)
        score = 0.95 if prompt["system_prompt"].endswith("improved") else 0.2
        return {"success": True, "scores": {"precision": score, "accuracy": score, "aggregate_score": 0.1}}


def _trace_for(db, prompt_id):
    """Derive the expected trace from the public prompt row."""
    text = db.get_prompt(prompt_id)["system_prompt"]
    return {
        "prompt_id": prompt_id,
        "system_hash": hashlib.sha256(text.encode()).hexdigest(),
        "system_preview": text[:160],
    }


@pytest.mark.parametrize(("stop", "expected_iterations"), [(1, [1]), (3, [1, 3])])
async def test_baseline_and_early_stop_use_exact_iterations(
    prompt_studio_dual_backend_db, monkeypatch, stop, expected_iterations
):
    _, db = prompt_studio_dual_backend_db
    base, cases = _seed_prompt_and_tests(db)
    oid = _create_mcts_optimization(db, prompt_id=base, test_case_ids=cases, n_sims=6)
    optimizer = MCTSOptimizer(db, RecordingRunner(db))
    progress = []

    async def record_progress(_self, *, iteration, extra_data, **_kwargs):
        progress.append((iteration, extra_data["trace_summary"]))

    monkeypatch.setattr(ws_connections, "current", lambda: object())
    monkeypatch.setattr(EventBroadcaster, "broadcast_optimization_iteration", record_progress)
    monkeypatch.setattr(optimizer, "_propose_candidates", lambda *_args, **_kwargs: ["candidate"])
    result = await optimizer.optimize(
        initial_prompt_id=base,
        optimization_id=oid,
        test_case_ids=cases,
        model_config={"model": "first"},
        target_metric=MetricType.PRECISION,
        strategy_params={
            "mcts_simulations": 6,
            "mcts_max_depth": 1,
            "ws_throttle_every": 5,
            "early_stop_no_improve": stop,
            "feedback_enabled": False,
        },
    )
    records = db.list_optimization_iterations(oid)["iterations"]
    trace = result["final_metrics"]["trace"]
    assert [entry["iteration_number"] for entry in records] == expected_iterations
    assert [iteration for iteration, _ in progress] == expected_iterations
    for iteration, summary in progress:
        prompt_id = result["iteration_history"][iteration - 1]["prompt_id"]
        assert summary == {"prompt_id": prompt_id, "system_hash": _trace_for(db, prompt_id)["system_hash"]}
    assert trace["sims_total"] == len(result["iteration_history"]) == stop
    assert trace["best_path"] == {**_trace_for(db, base), "depth": None}


@pytest.mark.parametrize("cache_allowed", [False, True])
async def test_variant_reuse_keeps_all_simulations_and_parent(
    prompt_studio_dual_backend_db, monkeypatch, cache_allowed
):
    _, db = prompt_studio_dual_backend_db
    base, cases = _seed_prompt_and_tests(db)
    project = db.get_prompt(base)["project_id"]
    oid = _create_mcts_optimization(db, prompt_id=base, test_case_ids=cases, n_sims=3)
    runner = RecordingRunner(db)
    optimizer = MCTSOptimizer(db, runner)
    monkeypatch.setattr(optimizer, "_propose_candidates", lambda *_args, **_kwargs: ["candidate"])
    options = {
        "initial_prompt_id": base,
        "optimization_id": oid,
        "test_case_ids": cases,
        "model_config": {"model": "first", "credentials_resolved": cache_allowed},
        "target_metric": MetricType.PRECISION,
        "strategy_params": {
            "mcts_simulations": 3,
            "mcts_max_depth": 1,
            "ws_throttle_every": 1,
            "feedback_enabled": False,
        },
    }
    result = await optimizer.optimize(**options)
    variant = result["iteration_history"][0]["prompt_id"]
    records = db.list_optimization_iterations(oid)["iterations"]
    assert [_as_dict(entry["prompt_variant"])["prompt_id"] for entry in records] == [variant] * 3
    assert db.list_prompts(project)["pagination"]["total"] == 2
    assert db.get_prompt(variant)["parent_version_id"] == base
    assert len(runner.calls) == len(cases) * (2 if cache_allowed else 4)

    other = db.create_project("Other lineage", "desc")
    parent = db.create_prompt(other["id"], "Parent", system_prompt="Base", user_prompt="Respond {q}")
    options.update(initial_prompt_id=parent["id"], optimization_id=None)
    other_result = await optimizer.optimize(**options)
    other_variant = db.get_prompt(other_result["iteration_history"][0]["prompt_id"])
    assert (other_variant["project_id"], other_variant["parent_version_id"]) == (other["id"], parent["id"])


@pytest.mark.parametrize("refinement", [None, "improved"])
async def test_feedback_consumes_each_measured_candidate_once(prompt_studio_dual_backend_db, monkeypatch, refinement):
    _, db = prompt_studio_dual_backend_db
    base, cases = _seed_prompt_and_tests(db)
    oid = _create_mcts_optimization(db, prompt_id=base, test_case_ids=cases, n_sims=1)
    runner = RecordingRunner(db)
    optimizer = MCTSOptimizer(db, runner)
    monkeypatch.setattr(optimizer, "_propose_candidates", lambda *_args, **_kwargs: ["candidate"])
    monkeypatch.setattr(IterativeRefinementOptimizer, "_generate_refinement", AsyncMock(return_value=refinement))
    result = await optimizer.optimize(
        initial_prompt_id=base,
        optimization_id=oid,
        test_case_ids=cases,
        model_config={"model": "first"},
        target_metric=MetricType.PRECISION,
        strategy_params={"mcts_simulations": 1, "mcts_max_depth": 1, "feedback_max_retries": 1},
    )
    entry = result["iteration_history"][0]
    trace = result["final_metrics"]["trace"]
    expected = _trace_for(db, entry["prompt_id"])
    assert _as_dict(db.list_optimization_iterations(oid)["iterations"][0]["prompt_variant"]) == expected
    assert all(entry[k] == v and trace["top_candidates"][0][k] == v for k, v in expected.items())
    if refinement:
        assert result["final_score"] == 0.95
        assert trace["best_path"] == {**expected, "depth": None}
    assert len(runner.calls) == len(cases) * (3 if refinement else 2)
    assert all(metrics == [MetricType.PRECISION] for _, _, _, metrics in runner.calls)
    assert set(Counter((pid, case) for pid, case, _, _ in runner.calls).values()) == {1}


async def test_iterative_baseline_uses_its_completed_cases(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    base, cases = _seed_prompt_and_tests(db)
    runner = RecordingRunner(db)
    optimizer = IterativeRefinementOptimizer(db, runner)
    monkeypatch.setattr(optimizer, "_generate_refinement", AsyncMock(return_value=None))
    result = await optimizer.optimize(base, cases, {"model": "first"}, max_iterations=1)
    assert result["initial_score"] == result["final_score"] == 0.1
    assert len(runner.calls) == len(cases)


async def test_feedback_does_not_rescore_identical_unsuccessful_suggestion(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    base, cases = _seed_prompt_and_tests(db)
    runner = RecordingRunner(db)
    optimizer = MCTSOptimizer(db, runner)
    monkeypatch.setattr(IterativeRefinementOptimizer, "_generate_refinement", AsyncMock(return_value="unchanged score"))
    score, variant = await optimizer._evaluate_with_feedback(
        base_prompt=db.get_prompt(base),
        system_text="candidate",
        user_text="Respond {q}",
        test_case_ids=cases,
        model_config={"model": "first"},
        target_metric=MetricType.PRECISION,
        feedback_enabled=True,
        feedback_threshold=8,
        feedback_max_retries=2,
    )
    assert score == 0.2
    assert db.get_prompt(variant)["system_prompt"] == "candidate"
    assert len(runner.calls) == 2 * len(cases)


async def test_distinct_evaluation_inputs_measure_independently(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    base, cases = _seed_prompt_and_tests(db)
    runner = RecordingRunner(db)
    optimizer = MCTSOptimizer(db, runner)
    monkeypatch.setattr(IterativeRefinementOptimizer, "_generate_refinement", AsyncMock(return_value=None))
    for model, metric, candidate in [
        ("first", MetricType.PRECISION, "candidate"),
        ("second", MetricType.PRECISION, "candidate"),
        ("second", MetricType.ACCURACY, "candidate"),
        ("second", MetricType.ACCURACY, "another"),
    ]:
        runner.calls.clear()
        options = {
            "base_prompt": db.get_prompt(base),
            "system_text": candidate,
            "user_text": "Respond {q}",
            "test_case_ids": cases,
            "model_config": {"model": model, "credentials_resolved": True},
            "target_metric": metric,
            "feedback_enabled": True,
            "feedback_threshold": 1,
            "feedback_max_retries": 1,
        }
        _, variant = await optimizer._evaluate_with_feedback(**options)
        assert runner.calls == [(variant, case, model, [metric]) for case in cases]
        assert db.get_prompt(variant)["system_prompt"] == candidate
        runner.calls.clear()
        cached, _ = await optimizer._evaluate_with_feedback(**options)
        assert cached == 0.2
        assert runner.calls == []


@pytest.mark.parametrize("throttle", [2, 5])
async def test_interrupted_simulation_flushes_last_complete_progress_once(
    prompt_studio_dual_backend_db, monkeypatch, throttle
):
    _, db = prompt_studio_dual_backend_db
    base, cases = _seed_prompt_and_tests(db)
    oid = _create_mcts_optimization(db, prompt_id=base, test_case_ids=cases, n_sims=5)
    progress = []

    class MeteredRunner(RecordingRunner):
        async def run_single_test(self, **kwargs):
            budget = check_provider_budget()
            budget.record_response("openai", {"usage": {"total_tokens": 1}})
            return await super().run_single_test(**kwargs)

    async def record_progress(_self, *, iteration, extra_data, **_kwargs):
        progress.append((iteration, extra_data["token_spend_so_far"]))

    optimizer = MCTSOptimizer(db, MeteredRunner(db))
    monkeypatch.setattr(ws_connections, "current", lambda: object())
    monkeypatch.setattr(EventBroadcaster, "broadcast_optimization_iteration", record_progress)
    monkeypatch.setattr(optimizer, "_propose_candidates", lambda *_args, **_kwargs: ["candidate"])
    result = await optimizer.optimize(
        initial_prompt_id=base,
        optimization_id=oid,
        test_case_ids=cases,
        model_config={"model": "first"},
        strategy_params={
            "mcts_simulations": 5,
            "mcts_max_depth": 1,
            "ws_throttle_every": throttle,
            "feedback_enabled": False,
            # Two baseline cases, two complete simulations and one case of the third.
            "token_budget": 3 * len(cases) + 1,
        },
    )
    assert result["total_tokens"] == 7
    assert result["final_metrics"]["trace"]["sims_total"] == 2
    records = db.list_optimization_iterations(oid)["iterations"]
    assert [(row["iteration_number"], row["tokens_used"]) for row in records] == progress == [(1, 4), (2, 6)]
    assert _as_dict(records[-1]["prompt_variant"]) == _trace_for(db, result["iteration_history"][-1]["prompt_id"])


@pytest.mark.parametrize(
    ("threshold", "weak", "strong", "expected"),
    [
        (6, {"precision": 0.2, "aggregate_score": 0.95}, {"precision": 0.95, "aggregate_score": 0.1}, 0.2),
        (9, {"aggregate_score": 0.85}, {"aggregate_score": 0.9}, 0.85),
        (6, {"precision": 0}, {"grading_mode": "human_review", "aggregate_score": None}, 0),
    ],
)
async def test_feedback_examples_follow_rollout_metric_and_threshold(
    prompt_studio_dual_backend_db, monkeypatch, threshold, weak, strong, expected
):
    """A low rollout should refine exactly the cases below its own quality threshold."""
    _, db = prompt_studio_dual_backend_db
    base, cases = _seed_prompt_and_tests(db)
    results = [
        {"success": True, "scores": weak, "test_case_name": "weak"},
        {"success": True, "scores": strong, "test_case_name": "strong"},
    ]
    runner = AsyncMock()
    runner.run_single_test.side_effect = results
    refine = AsyncMock(return_value=None)
    monkeypatch.setattr(IterativeRefinementOptimizer, "_generate_refinement", refine)
    await MCTSOptimizer(db, runner)._evaluate_with_feedback(
        base_prompt=db.get_prompt(base),
        system_text="candidate",
        user_text="Respond {q}",
        test_case_ids=cases,
        model_config={"model": "first"},
        target_metric=MetricType.PRECISION,
        feedback_enabled=True,
        feedback_threshold=threshold,
        feedback_max_retries=1,
    )
    refine.assert_awaited_once()
    errors = refine.await_args_list[0].args[1]
    examples = [(error["test_case"], error["score"]) for error in errors]
    assert examples == [("weak", expected)]  # nosec B101 - pytest regression check
    assert runner.run_single_test.await_count == len(cases)  # nosec B101 - pytest regression check
