"""Verify Bootstrap training data and controls through both Studio worker paths."""

import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.schemas.prompt_studio_optimization import BootstrapConfig, OptimizationConfig
from tldw_Server_API.app.api.v1.schemas.prompt_studio_optimization_requests import OptimizationSimpleCreateRequest
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.job_processor import JobProcessor
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.jobs_adapter import PromptStudioJobsAdapter
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.optimization_engine import BootstrapOptimizer
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.optimization_strategies import (
    IterativeRefinementOptimizer,
)
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_runner import TestRunner as StudioRunner
from tldw_Server_API.tests.prompt_studio.integration.test_bootstrap_holdout_admission import launch, preview, seed
from tldw_Server_API.tests.prompt_studio.integration.test_mcts_integration import _seed_prompt_and_tests


def _run(answer: str) -> dict[str, Any]:
    return {
        "success": True,
        "inputs": {"input": "same"},
        "actual": {"response": answer},
        "scores": {"aggregate_score": 0.75},
    }


@pytest.mark.unit
def test_diversity_counts_distinct_answers_and_empty_actual_beats_stale_output() -> None:
    first, second = _run("first"), _run("second")
    assert BootstrapOptimizer._calculate_diversity(first, [first]) == 0
    assert BootstrapOptimizer._calculate_diversity(second, [first]) > 0
    legacy = {**second, "actual_output": second["actual"]}
    del legacy["actual"]
    assert BootstrapOptimizer._calculate_diversity(legacy, [second]) == 0
    empty = {**legacy, "actual": {}}
    errors = IterativeRefinementOptimizer(SimpleNamespace(client_id="test"), object())._analyze_errors(
        [first, legacy, empty]
    )
    assert [error["actual"] for error in errors] == [{"response": "first"}, {"response": "second"}, {}]

    # Guard against scores=None and boolean aggregate_score values in _select_examples.
    selector = BootstrapOptimizer(SimpleNamespace(client_id="test"), object())
    runs = [
        {"success": True, "scores": None, "inputs": {}, "actual": {"response": "none"}},
        {"success": True, "scores": {"aggregate_score": True}, "inputs": {}, "actual": {"response": "bool"}},
        _run("valid"),
    ]
    assert selector._select_examples(runs, num_examples=5, strategy="best", quality_threshold=0.7) == [runs[2]]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_persisted_demos_keep_current_empty_and_legacy_answers(prompt_studio_dual_backend_db) -> None:
    _, db = prompt_studio_dual_backend_db
    baseline, _ = _seed_prompt_and_tests(db)
    optimizer = BootstrapOptimizer(db, StudioRunner(db))
    candidate = await optimizer._create_prompt_with_examples(
        baseline,
        [
            _run("first"),
            _run("second"),
            {"actual_output": {"response": "old"}},
            {"actual": {}, "actual_output": {"response": "stale"}},
        ],
    )
    parts = db.get_prompt(candidate)["user_prompt"].split("Output: ")[1:]
    outputs = [json.JSONDecoder().raw_decode(part)[0] for part in parts]
    assert outputs == [{"response": "first"}, {"response": "second"}, {"response": "old"}, {}]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("threshold", [0.7, 0.75, 0.9])
async def test_worker_limits_both_rounds_and_never_relaxes_explicit_threshold(
    prompt_studio_dual_backend_db, monkeypatch: pytest.MonkeyPatch, threshold: float
) -> None:
    _, db = prompt_studio_dual_backend_db
    baseline, cases = _seed_prompt_and_tests(db, n_tests=12)
    settings = {
        "num_samples": 10,
        "max_examples_per_prompt": 1,
        "selection_method": "best",
        "quality_threshold": threshold,
    }
    config = {
        "optimizer_type": "bootstrap",
        "model_config": {"provider": "ollama", "model": "test"},
        "bootstrap_config": settings,
        "num_examples": 3,
        "selection_strategy": "random",
    }
    run_id = db.create_optimization(
        project_id=db.get_prompt(baseline)["project_id"],
        name="Bounded bootstrap",
        initial_prompt_id=baseline,
        optimizer_type="bootstrap",
        optimization_config=config,
        bootstrap_samples=12,
    )["id"]
    db.update_optimization(run_id, {"test_case_ids": cases})
    calls = []

    async def evaluate(_self, *, prompt_id, test_case_id, **kwargs):
        calls.append((prompt_id, test_case_id))
        row = _run(f"generated {test_case_id}")
        if test_case_id != cases[3]:
            row["scores"]["aggregate_score"] = 0.7
        return row

    monkeypatch.setattr(StudioRunner, "run_single_test", evaluate)
    result = await JobProcessor(db).process_optimization_job({"optimization_config": config}, run_id)
    candidate = result["optimized_prompt_id"]
    expected = [(baseline, case_id) for case_id in cases[:10]]
    if threshold == 0.9:
        assert candidate == baseline
        assert result["iterations_completed"] == 0
    else:
        assert candidate != baseline
        text = db.get_prompt(candidate)["user_prompt"]
        assert text.count("Example ") == 1
        assert json.JSONDecoder().raw_decode(text.split("Output: ")[1])[0] == {"response": f"generated {cases[3]}"}
        expected.extend((candidate, case_id) for case_id in cases[:10])
    assert calls == expected


@pytest.mark.unit
def test_legacy_option_names_and_schema_defaults_are_deterministic() -> None:
    assert BootstrapConfig().model_dump() == {
        "num_samples": 50,
        "quality_threshold": 0.7,
        "selection_method": "diverse",
        "max_examples_per_prompt": 5,
    }
    request = OptimizationSimpleCreateRequest(
        initial_prompt_id=2, strategy="bootstrap", config={"num_examples": 2, "selection_strategy": "best"}
    )
    options = request.config["bootstrap_config"]
    assert options["max_examples_per_prompt"] == 2
    assert options["selection_method"] == "best"


@pytest.mark.unit
def test_full_config_keeps_legacy_strategy_parameters_for_admission() -> None:
    config = OptimizationConfig(
        optimizer_type="bootstrap",
        target_metric="accuracy",
        num_examples=2,
        strategy_params={"selection_strategy": "best"},
    ).model_dump(mode="json")
    assert config["bootstrap_config"]["max_examples_per_prompt"] == 2
    assert config["bootstrap_config"]["selection_method"] == "best"


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad", [{"selection_method": "unknown"}, {"num_samples": 9}, {"quality_threshold": 1.1}, {"num_examples": 21}]
)
def test_invalid_compat_options_rejected_before_queueing(bad: dict) -> None:
    with pytest.raises(ValidationError):
        OptimizationSimpleCreateRequest(initial_prompt_id=2, strategy="bootstrap", config=bad)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_frozen_training_honors_selection_without_touching_held_out_membership(
    prompt_studio_dual_backend_db, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, db = prompt_studio_dual_backend_db
    request = seed(db)
    request["bootstrap_config"] = {"num_samples": 10, "max_examples_per_prompt": 2, "selection_method": "diverse"}
    before = await preview(db, request)
    training = before["training_ids"]
    for i, case_id in enumerate(training):
        db.update_test_case(case_id, {"expected_outputs": {"response": "different" if i == 2 else "same"}})
    ready = await preview(db, request)
    request["preview_digest"] = ready["digest"]
    queued = []

    def enqueue(_self, **kwargs):
        queued.append(kwargs["payload"])
        return {"uuid": "captured"}

    monkeypatch.setattr(PromptStudioJobsAdapter, "create_job", enqueue)
    run_id = (await launch(db, request, "selection"))["optimization"]["id"]

    async def evaluate(_self, *, test_case_id, **kwargs):
        run = _run("different" if test_case_id == training[2] else "same")
        run["scores"]["aggregate_score"] = 1.0
        return run

    monkeypatch.setattr(StudioRunner, "run_single_test", evaluate)
    await JobProcessor(db).process_optimization_job(
        queued[0], run_id, holdout_attempt=(1, "lease"), validate_holdout_lease=lambda: True
    )
    state = db.get_bootstrap_state(run_id)
    assert {demo["outputs"]["response"] for demo in state["demonstrations"]} == {"same", "different"}
    assert {demo["source_case_id"] for demo in state["demonstrations"]} <= set(training)
    assert set(state["sides"]) == {str(i) for i in before["held_out_ids"]}


@pytest.mark.unit
def test_bootstrap_config_rejects_booleans_and_conflicting_aliases_and_merges_partial_override() -> None:
    from tldw_Server_API.app.api.v1.endpoints.prompt_studio.prompt_studio_optimization import _full_config
    from tldw_Server_API.app.api.v1.schemas.prompt_studio_optimization import OptimizationCreate
    from tldw_Server_API.app.core.Prompt_Management.optimization_model_config import bootstrap_options

    with pytest.raises(ValidationError):
        BootstrapConfig(max_examples_per_prompt=True)
    with pytest.raises(ValidationError):
        BootstrapConfig(quality_threshold=True)
    with pytest.raises(ValueError, match="conflict"):
        bootstrap_options({"num_samples": 20, "bootstrap_samples": 99})

    payload = OptimizationCreate(
        project_id=1,
        initial_prompt_id=2,
        name="Merge partial override",
        optimization_config=OptimizationConfig(
            optimizer_type="bootstrap",
            target_metric="accuracy",
            strategy_params={"selection_strategy": "best"},
        ),
        bootstrap_config=BootstrapConfig(num_samples=15),
    )
    merged = _full_config(payload)
    assert merged["bootstrap_config"]["selection_method"] == "best"
    assert merged["bootstrap_config"]["num_samples"] == 15


@pytest.mark.integration
@pytest.mark.asyncio
async def test_legacy_bootstrap_samples_fallback_and_holdout_random_replay(
    prompt_studio_dual_backend_db, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, db = prompt_studio_dual_backend_db
    baseline, cases = _seed_prompt_and_tests(db, n_tests=12)
    config = {"optimizer_type": "bootstrap", "model_config": {"provider": "ollama", "model": "test"}}
    run_id = db.create_optimization(
        project_id=db.get_prompt(baseline)["project_id"],
        name="Legacy samples fallback",
        initial_prompt_id=baseline,
        optimizer_type="bootstrap",
        optimization_config=config,
        bootstrap_samples=10,
    )["id"]
    db.update_optimization(run_id, {"test_case_ids": cases})
    seen_ids: list[int] = []

    async def evaluate(_self, *, test_case_id, **kwargs):
        seen_ids.append(test_case_id)
        return _run(f"ans-{test_case_id}")

    monkeypatch.setattr(StudioRunner, "run_single_test", evaluate)
    await JobProcessor(db).process_optimization_job({"optimization_config": config}, run_id)
    assert seen_ids[:10] == cases[:10]
    assert all(cid in cases[:10] for cid in seen_ids)
