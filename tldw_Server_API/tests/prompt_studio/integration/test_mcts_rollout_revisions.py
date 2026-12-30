"""Exercise rollout reuse through actual Prompt Studio cases and scoring."""

from typing import Any
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.mcts_optimizer import MCTSOptimizer
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.program_evaluator import EvalResult, ProgramEvaluator
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_runner import TestRunner as StudioRunner
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.types_common import MetricType
from tldw_Server_API.tests.prompt_studio.integration.test_mcts_integration import _seed_prompt_and_tests


def _rollout_options(db: PromptStudioDatabase) -> dict[str, Any]:
    """Use an authoritative runtime configuration so both cache layers are eligible."""
    base, ids = _seed_prompt_and_tests(db, n_tests=1)
    return {
        "base_prompt": db.get_prompt(base),
        "system_text": "System",
        "user_text": "Respond {q}",
        "test_case_ids": ids,
        "model_config": {"model": "offline", "credentials_resolved": True},
        "target_metric": MetricType.ACCURACY,
        "feedback_enabled": False,
        "feedback_threshold": 8,
        "feedback_max_retries": 0,
    }


@pytest.mark.asyncio
async def test_rollout_tracks_edits_and_metric_switches(
    prompt_studio_dual_backend_db: tuple[str, PromptStudioDatabase], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A case keeps its ID through input, target and evaluator changes."""
    backend, db = prompt_studio_dual_backend_db
    options = _rollout_options(db)
    [case_id] = options["test_case_ids"]
    runner = StudioRunner(db)
    provider = Mock(return_value="ok 0")
    def _fake_eval(*_args: Any, **_kwargs: Any) -> EvalResult:
        return EvalResult(success=True, reward=4.0, metrics={}, return_code=0)

    monkeypatch.setattr(runner, "_call_adapter", provider)
    monkeypatch.setattr(ProgramEvaluator, "evaluate", _fake_eval)
    optimizer = MCTSOptimizer(db, runner)

    async def check(expected: float, calls: int) -> None:
        for _attempt in range(2):
            score, _ = await optimizer._evaluate_with_feedback(**options)
            assert score == expected
            assert provider.call_count == calls
        if backend == "sqlite":
            # A fresh optimizer can only reuse a persisted result.
            score, _ = await MCTSOptimizer(db, runner)._evaluate_with_feedback(**options)
            assert score == expected
            assert provider.call_count == calls

    await check(1.0, 1)
    db.update_test_case(case_id, {"expected_outputs": {"response": "revised"}})
    await check(0.0, 2)
    db.update_test_case(case_id, {"inputs": {"q": "another question"}})
    provider.return_value = "revised"
    await check(1.0, 3)
    db.update_test_case(case_id, {"expected_outputs": {"runner": "python"}})
    await check(0.4, 4)
    options["target_metric"] = "reward"
    await check(4.0, 5)


@pytest.mark.asyncio
async def test_rollout_separates_prompt_fields(
    isolated_db: PromptStudioDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An embedded delimiter must stay in its own field in memory and on disk."""
    db = isolated_db
    options = _rollout_options(db)
    runner = StudioRunner(db)
    provider = Mock(side_effect=["ok 0", "different"])
    monkeypatch.setattr(runner, "_call_adapter", provider)
    optimizer = MCTSOptimizer(db, runner)
    options.update(system_text="a\0b", user_text="c")
    first, _ = await optimizer._evaluate_with_feedback(**options)
    assert first == 1.0
    options.update(system_text="a", user_text="b\0c")
    second, _ = await optimizer._evaluate_with_feedback(**options)
    assert second == 0.0
    assert provider.call_count == 2
    repeated, _ = await MCTSOptimizer(db, runner)._evaluate_with_feedback(**options)
    assert repeated == second
    assert provider.call_count == 2


@pytest.mark.asyncio
async def test_rollout_ignores_legacy_persisted_scores(
    isolated_db: PromptStudioDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A matching digest in the delimiter-based cache namespace is still stale."""
    options = _rollout_options(isolated_db)
    runner = StudioRunner(isolated_db)
    provider = Mock(return_value="ok 0")
    monkeypatch.setattr(runner, "_call_adapter", provider)
    optimizer = MCTSOptimizer(isolated_db, runner)
    ids = options["test_case_ids"]
    key = optimizer._make_eval_cache_key(
        options["system_text"],
        options["user_text"],
        options["model_config"],
        ids,
        options["target_metric"],
        test_case_fingerprint=optimizer._test_case_behavior_fingerprint(ids),
    )
    old_key = "eval:fixed-cases-v1:" + key
    optimizer._db_cache_set(old_key, 0.75)
    assert optimizer._db_cache_get(old_key) == 0.75
    fresh, _ = await optimizer._evaluate_with_feedback(**options)
    assert fresh == 1.0
    provider.assert_called_once()


@pytest.mark.asyncio
async def test_rollout_invalidates_when_linked_signature_changes(
    isolated_db: PromptStudioDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Editing a linked signature or evaluating without cases must never reuse stale scores."""
    db = isolated_db
    options = _rollout_options(db)
    project_id = options["base_prompt"]["project_id"]
    signature = db.create_signature(
        project_id,
        "sig-v1",
        input_schema=[{"name": "q", "type": "string"}],
        output_schema=[{"name": "response", "type": "string"}],
        constraints={"style": "concise"},
    )
    linked_prompt = db.create_prompt(
        project_id,
        "Signed prompt",
        signature_id=signature["id"],
        system_prompt="System",
        user_prompt="Respond {q}",
    )
    options["base_prompt"] = linked_prompt
    runner = StudioRunner(db)
    provider = Mock(side_effect=["ok 0", "different"])
    monkeypatch.setattr(runner, "_call_adapter", provider)
    optimizer = MCTSOptimizer(db, runner)

    first, _ = await optimizer._evaluate_with_feedback(**options)
    assert first == 1.0
    assert provider.call_count == 1
    # Same signature hits both in-memory and durable SQLite caches.
    cached, _ = await MCTSOptimizer(db, runner)._evaluate_with_feedback(**options)
    assert cached == 1.0
    assert provider.call_count == 1

    # Editing the signature must invalidate both in-memory and durable caches.
    db.update_signature(signature["id"], {"constraints": {"style": "detailed"}})
    second, _ = await optimizer._evaluate_with_feedback(**options)
    assert second == 0.0
    assert provider.call_count == 2
    reused_after_edit, _ = await MCTSOptimizer(db, runner)._evaluate_with_feedback(**options)
    assert reused_after_edit == 0.0
    assert provider.call_count == 2

    # Uncacheable empty test_case_ids must bypass cache key construction cleanly.
    uncacheable = dict(options, test_case_ids=[])
    score, _ = await optimizer._evaluate_with_feedback(**uncacheable)
    assert score == 0.0
