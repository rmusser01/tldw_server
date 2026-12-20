"""Queued Studio evaluations must reflect only the provider calls that ran."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Prompt_Management.prompt_studio import test_runner
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.job_processor import JobProcessor
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.services import jobs_worker
from tldw_Server_API.tests.helpers.gateway_routing import route_gateway_adapters

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
def queued_evaluation(prompt_studio_dual_backend_db, monkeypatch):
    """Seed two fixed cases and acquire an actual evaluation job."""
    _, db = prompt_studio_dual_backend_db
    project = db.create_project(name="Measurements", user_id="7")
    prompt = db.create_prompt(project["id"], "Echo", system_prompt="Echo", user_prompt="Say {word}")
    ids = [
        db.create_test_case(project["id"], word, inputs={"word": word}, expected_outputs={"response": word})["id"]
        for word in ("red", "green")
    ]
    config = {"api_name": "openrouter", "model_name": "studio-model", "temperature": 0, "max_tokens": 17}
    evaluation = db.create_evaluation(
        prompt_id=prompt["id"], project_id=project["id"], test_case_ids=ids, model_configs=[config], status="pending"
    )
    manager = jobs_worker._jobs_manager()
    manager.create_job(
        domain="prompt_studio", queue="default", job_type="evaluation", owner_user_id="7",
        payload={"evaluation_id": evaluation["id"], "test_case_ids": ids, "model_configs": [config]},
    )
    job = manager.acquire_next_job(domain="prompt_studio", queue="default", lease_seconds=60, worker_id="eval-test")
    monkeypatch.setattr(jobs_worker, "_get_processor", lambda owner: JobProcessor(db))
    handle = SimpleNamespace(provider="openrouter", api_key="fake", app_config={}, credentials_resolved=True)
    runtime = AsyncMock()
    runtime.resolve.return_value = handle
    runtime.mark_used.return_value = True
    monkeypatch.setattr(jobs_worker, "_owner_membership_scope", AsyncMock(return_value=([], [])))
    monkeypatch.setattr(jobs_worker, "ProviderCredentialRuntime", lambda **kwargs: runtime)
    monkeypatch.setattr(test_runner, "is_runtime_issued_provider_call_credentials", lambda value, **kw: value is handle)
    calls = []
    responses = [
        {"content": "red", "usage": {"total_tokens": 13, "cost": 0.125}},
        {"content": "blue", "usage": {"prompt_tokens": 2, "completion_tokens": 3, "cost": 0.25}},
    ]

    def chat(request, timeout=None):
        calls.append(request)
        return responses[len(calls) - 1]

    route_gateway_adapters(monkeypatch, lambda provider: SimpleNamespace(chat=chat))
    return SimpleNamespace(
        db=db, job=job, manager=manager, evaluation_id=evaluation["id"], case_ids=ids,
        calls=calls, responses=responses, runtime=runtime,
    )


async def test_worker_persists_measured_runs_and_settings(queued_evaluation):
    q = queued_evaluation
    result = await jobs_worker._handle_job(q.job, job_manager=q.manager)
    row = q.db.get_evaluation(q.evaluation_id)
    assert [req["messages"][-1]["content"] for req in q.calls] == ["Say red", "Say green"]
    assert all(req["model"] == "studio-model" and req["temperature"] == 0 and req["max_tokens"] == 17 for req in q.calls)
    q.runtime.resolve.assert_any_await("openrouter", model="studio-model")
    assert q.runtime.mark_used.await_count == 2
    q.runtime.close.assert_awaited_once()
    runs = [q.db.get_test_run(run_id) for run_id in row["test_run_ids"]]
    assert [run["test_case_id"] for run in runs] == q.case_ids
    assert [run["outputs"]["response"] for run in runs] == ["red", "blue"]
    assert [run["scores"]["aggregate_score"] for run in runs] == [1.0, 0.0]
    assert [run["tokens_used"] for run in runs] == [13, 5]
    assert [run["cost_estimate"] for run in runs] == [0.125, 0.25]
    for run in runs:
        assert run["model_name"] == "studio-model"
        assert run["model_params"] == {"provider": "openrouter", "temperature": 0, "max_tokens": 17}
    assert row["status"] == result["status"] == "completed"
    assert row["total_tokens"] == result["total_tokens"] == 18
    assert row["total_cost"] == result["total_cost"] == 0.375
    assert row["aggregate_metrics"] == result["aggregate_metrics"]
    assert row["aggregate_metrics"]["average_score"] == 0.5
    assert row["aggregate_metrics"]["avg_execution_time_ms"] == sum(run["execution_time_ms"] for run in runs) / 2


async def test_worker_does_not_publish_partial_usage_as_totals(queued_evaluation):
    q = queued_evaluation
    q.responses[1] = {"content": "green"}
    result = await jobs_worker._handle_job(q.job, job_manager=q.manager)
    row = q.db.get_evaluation(q.evaluation_id)
    run = q.db.get_test_run(row["test_run_ids"][1])
    assert run["tokens_used"] is run["cost_estimate"] is None
    assert row["total_tokens"] is result["total_tokens"] is None
    assert row["total_cost"] is result["total_cost"] is None


async def test_worker_fails_on_provider_error_and_preserves_prior_run(queued_evaluation):
    q = queued_evaluation
    q.responses[1] = {"error": {"message": "private provider detail"}}
    with pytest.raises(jobs_worker.PromptStudioJobError) as raised:
        await jobs_worker._handle_job(q.job, job_manager=q.manager)
    row = q.db.get_evaluation(q.evaluation_id)
    assert "private provider detail" not in str(raised.value)
    assert row["status"] == "failed"
    assert row["error_message"] == "Prompt Studio evaluation job failed"
    assert row["aggregate_metrics"] is None
    assert len(row["test_run_ids"]) == 1
    assert q.db.get_test_run(row["test_run_ids"][0])["outputs"] == {"response": "red"}
    q.runtime.close.assert_awaited_once()


@pytest.mark.parametrize("status", ["completed", "cancelled"])
async def test_worker_leaves_historical_evaluation_untouched(queued_evaluation, status):
    q = queued_evaluation
    q.db.update_evaluation(q.evaluation_id, {"status": status, "aggregate_metrics": {"old": 0.45}})
    before = q.db.get_evaluation(q.evaluation_id)
    result = await jobs_worker._handle_job(q.job, job_manager=q.manager)
    assert result["status"] == status
    assert not q.calls
    q.runtime.resolve.assert_not_awaited()
    assert q.db.get_evaluation(q.evaluation_id) == before


async def test_invalid_later_model_cannot_start_a_partial_evaluation(queued_evaluation):
    q = queued_evaluation
    configs = [*q.job["payload"]["model_configs"], {"provider": "openrouter", "model": "a", "model_name": "b"}]
    q.job["payload"]["model_configs"] = configs
    q.db.update_evaluation(q.evaluation_id, {"model_configs": configs})
    with pytest.raises(jobs_worker.PromptStudioJobError) as raised:
        await jobs_worker._handle_job(q.job, job_manager=q.manager)
    assert raised.value.failure_code == "provider_configuration_invalid"
    assert not q.calls
    q.runtime.resolve.assert_not_awaited()


async def test_case_model_matrix_uses_each_persisted_configuration(queued_evaluation):
    q = queued_evaluation
    second = {"provider": "openrouter", "model": "other-model", "parameters": {"temperature": 0.3, "max_tokens": 8}}
    configs = [*q.job["payload"]["model_configs"], second]
    q.job["payload"]["model_configs"] = configs
    q.db.update_evaluation(q.evaluation_id, {"model_configs": configs})
    q.responses.extend(q.responses)
    result = await jobs_worker._handle_job(q.job, job_manager=q.manager)
    assert result["test_runs"] == 4
    assert [(call["model"], call["temperature"], call["max_tokens"]) for call in q.calls] == [
        ("studio-model", 0, 17), ("other-model", 0.3, 8)
    ] * 2
    assert result["total_tokens"] == 36
    assert result["total_cost"] == 0.75


async def test_retry_does_not_rebill_completed_evaluation_cases(queued_evaluation):
    """Retry a transient failure resolving the second case after the first was saved."""
    q = queued_evaluation
    credential = q.runtime.resolve.return_value
    q.runtime.resolve.side_effect = [credential, TimeoutError(), credential, credential]
    q.responses.append(q.responses[1])
    with pytest.raises(jobs_worker.PromptStudioJobError) as raised:
        await jobs_worker._handle_job(q.job, job_manager=q.manager)
    assert raised.value.retryable
    original = q.db.get_evaluation(q.evaluation_id)["test_run_ids"]
    assert len(original) == 1
    await jobs_worker._handle_job(q.job, job_manager=q.manager)
    assert [req["messages"][-1]["content"] for req in q.calls] == ["Say red", "Say green"]
    final = q.db.get_evaluation(q.evaluation_id)
    assert final["test_run_ids"][0] == original[0]
    assert final["total_tokens"] == 18
    assert final["total_cost"] == 0.375


async def test_retry_rejects_mismatched_prior_runs_without_losing_receipts(queued_evaluation):
    """A stale or reordered run list cannot cause a new billable request."""
    q = queued_evaluation
    await jobs_worker._handle_job(q.job, job_manager=q.manager)
    ids = q.db.get_evaluation(q.evaluation_id)["test_run_ids"]
    q.db.update_evaluation(q.evaluation_id, {"status": "failed", "test_run_ids": [ids[1]]})
    with pytest.raises(jobs_worker.PromptStudioJobError) as raised:
        await jobs_worker._handle_job(q.job, job_manager=q.manager)
    assert not raised.value.retryable
    assert len(q.calls) == 2
    assert q.db.get_evaluation(q.evaluation_id)["test_run_ids"] == [ids[1]]


async def test_transient_membership_store_failure_is_retryable_for_queued_evaluation(
    queued_evaluation, monkeypatch
):
    """Transient AuthNZ membership lookup failures must retry rather than permanently fail."""
    q = queued_evaluation
    monkeypatch.setattr(jobs_worker, "_owner_membership_scope", AsyncMock(side_effect=RuntimeError("db blip")))
    with pytest.raises(jobs_worker.PromptStudioJobError) as raised:
        await jobs_worker._handle_job(q.job, job_manager=q.manager)
    assert raised.value.retryable
    assert not q.calls
