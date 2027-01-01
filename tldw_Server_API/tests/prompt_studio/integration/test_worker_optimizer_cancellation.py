"""Cancellation must survive worker transitions and stop subsequent provider work."""

from typing import Any

import pytest

from tldw_Server_API.app.core.Prompt_Management.prompt_studio.job_processor import JobProcessor
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.prompt_executor import PromptExecutor
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_runner import TestRunner as StudioRunner
from tldw_Server_API.tests.prompt_studio.integration.test_mcts_integration import _seed_prompt_and_tests

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


def _seed_run(db: Any, strategy: str) -> tuple[int, int]:
    """Create a pending, unmeasured optimization with two cases."""
    prompt_id, cases = _seed_prompt_and_tests(db)
    row = db.create_optimization(
        project_id=db.get_prompt(prompt_id)["project_id"],
        name="Cancel pending work",
        initial_prompt_id=prompt_id,
        optimizer_type=strategy,
        optimization_config={
            "optimizer_type": strategy,
            "model_config": {"provider": "openai", "model": "offline"},
        },
        max_iterations=1,
    )
    db.update_optimization(row["id"], {"test_case_ids": cases})
    return row["id"], prompt_id


@pytest.mark.parametrize("transition", ["running", "failed"])
async def test_cancel_wins_just_before_worker_transition(
    prompt_studio_dual_backend_db, monkeypatch: pytest.MonkeyPatch, transition: str
) -> None:
    _, db = prompt_studio_dual_backend_db
    run_id, _ = _seed_run(db, "bootstrap")
    set_status = db.set_optimization_status
    calls = []

    def race(optimization_id, status, **kwargs):
        if status == transition:
            set_status(optimization_id, "cancelled", error_message="user stopped", mark_completed=True)
        return set_status(optimization_id, status, **kwargs)

    async def evaluate(_self, **kwargs):
        calls.append(kwargs["test_case_id"])
        if transition == "failed":
            raise RuntimeError("provider unavailable")
        return {"success": True, "scores": {"aggregate_score": 0.75}}

    monkeypatch.setattr(db, "set_optimization_status", race)
    monkeypatch.setattr(StudioRunner, "run_single_test", evaluate)
    result = await JobProcessor(db).process_optimization_job({}, run_id)
    row = db.get_optimization(run_id)
    assert row["status"] == result["status"] == "cancelled"
    assert row["error_message"] == "user stopped"
    if transition == "running":
        assert not calls
        assert row["started_at"] is None
    else:
        assert calls


@pytest.mark.parametrize("legacy", [False, True])
async def test_cancel_wins_after_evaluation_before_completion(
    prompt_studio_dual_backend_db, monkeypatch: pytest.MonkeyPatch, legacy: bool
) -> None:
    _, db = prompt_studio_dual_backend_db
    run_id, _ = _seed_run(db, "bootstrap")
    if legacy:
        # Some adapters return the transition tuple through the original entry point.
        monkeypatch.setattr(db, "complete_optimization", db.complete_optimization_with_transition)
        monkeypatch.setattr(db, "complete_optimization_with_transition", None)

    checkpoints = []

    async def before_completion(_result):
        checkpoints.append(db.get_optimization(run_id)["status"])
        db.set_optimization_status(run_id, "cancelled", error_message="user stopped", mark_completed=True)

    async def evaluate(_self, **kwargs):
        return {"success": True, "scores": {"aggregate_score": 0.75}}

    monkeypatch.setattr(StudioRunner, "run_single_test", evaluate)
    result = await JobProcessor(db).process_optimization_job({}, run_id, before_completion=before_completion)
    row = db.get_optimization(run_id)
    assert checkpoints == ["running"]
    assert row["status"] == result["status"] == "cancelled"
    assert row["error_message"] == "user stopped"
    assert row["final_metrics"]["score"] == 0.75


@pytest.mark.parametrize(
    "strategy, stop_at",
    [("mipro", 1), ("bootstrap", 1), ("mipro", 3), ("bootstrap", 3), ("mipro", 5)],
)
async def test_cancel_during_baseline_generation_or_candidate_stops_paid_work(
    prompt_studio_dual_backend_db, monkeypatch: pytest.MonkeyPatch, strategy: str, stop_at: int
) -> None:
    _, db = prompt_studio_dual_backend_db
    run_id, baseline_id = _seed_run(db, strategy)
    calls = []

    async def provider(_self, **kwargs):
        calls.append(kwargs.get("prompt_id"))
        if len(calls) == stop_at:
            db.set_optimization_status(run_id, "cancelled", mark_completed=True)
        if "prompt_id" not in kwargs:
            return {"content": "a new instruction"}
        score = 0.75 if kwargs["prompt_id"] == baseline_id else 1.0
        return {"success": True, "scores": {"accuracy": score, "aggregate_score": score}}

    monkeypatch.setattr(StudioRunner, "run_single_test", provider)
    monkeypatch.setattr(PromptExecutor, "_call_llm", provider)
    result = await JobProcessor(db).process_optimization_job({}, run_id)
    assert len(calls) == stop_at
    row = db.get_optimization(run_id)
    assert row["status"] == result["status"] == "cancelled"
    assert row["final_metrics"]["score"] == result["best_metric"] == 0.75
    assert row["optimized_prompt_id"] == baseline_id
    assert row["iterations_completed"] == 0


async def test_cancelled_replay_keeps_zero_score(prompt_studio_dual_backend_db) -> None:
    """A scored zero remains distinguishable from cancellation before the first dispatch."""
    _, db = prompt_studio_dual_backend_db
    run_id, _ = _seed_run(db, "mipro")
    db.update_optimization(run_id, {"status": "cancelled", "final_metrics": {"score": 0.0}})
    result = await JobProcessor(db).process_optimization_job({}, run_id)
    assert result["best_metric"] == 0.0
