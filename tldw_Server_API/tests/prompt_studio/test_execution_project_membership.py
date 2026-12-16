"""Execution must validate the complete project selection before the first side effect."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import BackgroundTasks, HTTPException, Request

from tldw_Server_API.app.api.v1.API_Deps import prompt_studio_deps as deps
from tldw_Server_API.app.api.v1.endpoints.prompt_studio import (
    prompt_studio_evaluations as evaluations,
)
from tldw_Server_API.app.api.v1.endpoints.prompt_studio import (
    prompt_studio_optimization as optimizations,
)
from tldw_Server_API.app.api.v1.endpoints.prompt_studio import (
    prompt_studio_test_cases as cases,
)
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.evaluation_manager import EvaluationManager
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.job_processor import JobProcessor
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_runner import TestRunner as StudioRunner

pytestmark = pytest.mark.asyncio


@pytest.fixture
def studio(prompt_studio_dual_backend_db, monkeypatch):
    """Two projects in one owner database cannot share execution records."""
    _, db = prompt_studio_dual_backend_db
    first = db.create_project("First", user_id="7")["id"]
    second = db.create_project("Second", user_id="7")["id"]
    prompt = db.create_prompt(first, "Answer", user_prompt="Answer {{q}}")["id"]
    other = db.create_prompt(second, "Other answer", user_prompt="Answer {{q}}")["id"]

    def case(project_id, name):
        return db.create_test_case(project_id, name, inputs={"q": name}, expected_outputs={"response": "ok"})["id"]

    provider = Mock(return_value="ok")
    monkeypatch.setattr(StudioRunner, "_call_adapter", provider)
    monkeypatch.setattr(EvaluationManager, "_call_adapter_text", provider)
    return SimpleNamespace(
        db=db,
        project=first,
        other_project=second,
        prompt=prompt,
        other_prompt=other,
        valid=[case(first, "A"), case(first, "B")],
        foreign=case(second, "C"),
        provider=provider,
    )


@pytest.mark.parametrize("invalid", ["foreign", "missing", "deleted"])
async def test_batch_checks_every_case_before_any_execution(studio, invalid):
    db = studio.db
    runner = StudioRunner(db)
    bad = studio.foreign if invalid == "foreign" else 999999
    if invalid == "deleted":
        bad = studio.valid[1]
        db.delete_test_case(bad)
    ids = [studio.valid[0], bad]
    with pytest.raises(ValueError):
        await runner.run_test_case(studio.prompt, bad)
    for parallel in (True, False):
        with pytest.raises(ValueError):
            await runner.run_multiple_tests(studio.prompt, ids, parallel=parallel)
    before = db.list_evaluations(project_id=studio.project)
    with pytest.raises(ValueError):
        await EvaluationManager(db).run_evaluation_async(studio.prompt, ids)
    assert db.list_evaluations(project_id=studio.project) == before
    assert db.list_test_runs(studio.project)["test_runs"] == []
    studio.provider.assert_not_called()


async def test_existing_evaluation_cannot_switch_project_or_drop_cases(studio):
    db = studio.db
    manager = EvaluationManager(db)
    record = db.create_evaluation(project_id=studio.project, prompt_id=studio.prompt, test_case_ids=studio.valid)
    for prompt_id, ids in [
        (studio.other_prompt, [studio.foreign]),
        (studio.prompt, [studio.valid[0], studio.foreign]),
        (studio.prompt, [studio.valid[0], 999999]),
        (studio.prompt, []),
        (studio.prompt, studio.valid[:1]),
        (studio.prompt, studio.valid[::-1]),
    ]:
        with pytest.raises(ValueError):
            await manager.run_evaluation_with_existing_record(
                evaluation_id=record["id"],
                prompt_id=prompt_id,
                test_case_ids=ids,
            )
    db.delete_test_case(studio.valid[1])
    with pytest.raises(ValueError, match="test case"):
        await manager.run_evaluation_with_existing_record(
            evaluation_id=record["id"], prompt_id=studio.prompt, test_case_ids=studio.valid
        )
    assert db.get_evaluation(record["id"]) == record
    studio.provider.assert_not_called()


@pytest.mark.parametrize("stale", ["project", "prompt", "partial", "duplicate", "model"])
async def test_stale_queue_cannot_run_or_mark_another_evaluation_failed(studio, monkeypatch, stale):
    db = studio.db
    record = db.create_evaluation(
        project_id=studio.project,
        prompt_id=studio.prompt,
        test_case_ids=studio.valid,
        model_configs=[{"provider": "ollama", "model": "test"}],
    )
    processor = JobProcessor(db)
    runner = AsyncMock(side_effect=AssertionError("unexpected dispatch"))
    monkeypatch.setattr(processor, "_execute_test_case", runner)
    update = Mock(wraps=db.update_evaluation)
    monkeypatch.setattr(db, "update_evaluation", update)
    payload = {
        "project": {"project_id": studio.other_project},
        "prompt": {"prompt_id": studio.other_prompt},
        "partial": {"test_case_ids": studio.valid[:1]},
        "duplicate": {"test_case_ids": [studio.valid[0]] * 2},
        "model": {"model_configs": [{"provider": "ollama", "model": "other"}]},
    }[stale]
    with pytest.raises(ValueError, match="persisted evaluation|queued test case"):
        await processor.process_evaluation_job(payload, record["id"])
    runner.assert_not_called()
    update.assert_not_called()


@pytest.mark.parametrize("repeat", [False, True])
async def test_valid_selection_executes_and_persists_all_cases(studio, repeat):
    first, second = studio.valid
    requested = [second, first, second] if repeat else [second, first]
    result = await EvaluationManager(studio.db).run_evaluation_async(
        studio.prompt,
        requested,
        provider="ollama",
        model="test",
    )
    assert result["status"] == "completed"
    stored_ids = studio.db.get_evaluation(result["id"])["test_case_ids"]
    assert [item["test_case_id"] for item in result["results"]] == stored_ids == [second, first]
    assert studio.db.list_test_runs(studio.project)["pagination"]["total"] == 2
    assert studio.db.list_test_runs(studio.other_project)["test_runs"] == []
    assert studio.provider.call_count == 2


@pytest.mark.parametrize("invalid", ["project", "foreign", "missing"])
async def test_http_run_evaluate_and_optimize_reject_inconsistent_selections(studio, invalid, monkeypatch):
    db = studio.db
    project = studio.other_project if invalid == "project" else studio.project
    ids = [studio.valid[0], {"project": studio.valid[1], "foreign": studio.foreign, "missing": 999999}[invalid]]
    selection = {"project_id": project, "prompt_id": studio.prompt, "test_case_ids": ids}
    request = Request({"type": "http", "headers": [], "method": "POST", "path": "/"})
    common = {"db": db, "user_context": {"user_id": "7"}}
    monkeypatch.setattr(deps, "require_project_access", AsyncMock(return_value=True))
    monkeypatch.setattr(deps, "require_project_write_access", AsyncMock(return_value=True))
    monkeypatch.setattr(evaluations, "require_project_write_access", AsyncMock(return_value=True))
    writes = [Mock(side_effect=AssertionError("unexpected write")) for _ in range(3)]
    monkeypatch.setattr(db, "create_evaluation", writes[0])
    monkeypatch.setattr(db, "create_optimization", writes[1])
    monkeypatch.setattr(optimizations.PromptStudioJobsAdapter, "create_job", writes[2])

    with pytest.raises(HTTPException) as exc:
        await cases.run_test_cases_simple(cases.RunTestCasesSimpleRequest(**selection), request, **common)
    assert exc.value.status_code == 404
    with pytest.raises(HTTPException) as exc:
        await evaluations.create_evaluation(
            evaluations.EvaluationCreate(**selection), BackgroundTasks(), request, **common
        )
    assert exc.value.status_code == 404
    with pytest.raises(HTTPException) as exc:
        await optimizations.create_optimization(
            optimizations.OptimizationCreate(
                project_id=project,
                initial_prompt_id=studio.prompt,
                test_case_ids=ids,
                optimization_config={"optimizer_type": "mipro", "target_metric": "accuracy"},
            ),
            request,
            **common,
            idempotency_key=None,
        )
    assert exc.value.status_code == 404
    with pytest.raises(HTTPException) as exc:
        await optimizations.compare_strategies(
            optimizations.CompareStrategiesRequest(**selection, strategies=["mipro", "iterative"]),
            request,
            **common,
        )
    assert exc.value.status_code == 404
    studio.provider.assert_not_called()
    for write in writes:
        write.assert_not_called()


async def test_worker_rechecks_case_membership_before_dispatch(studio):
    db = studio.db
    job = db.create_optimization(
        project_id=studio.project,
        name="Retry",
        initial_prompt_id=studio.prompt,
        optimizer_type="mipro",
        optimization_config={},
        status="pending",
    )
    db.update_optimization(job["id"], {"test_case_ids": [studio.valid[0], studio.foreign]})
    with pytest.raises(ValueError, match="project"):
        await JobProcessor(db).process_optimization_job({}, job["id"])
    studio.provider.assert_not_called()
    assert db.list_test_runs(studio.project)["test_runs"] == []


async def test_worker_rejects_queued_project_before_dispatch(studio, monkeypatch):
    db = studio.db
    job = db.create_optimization(
        project_id=studio.project,
        name="Queue",
        initial_prompt_id=studio.prompt,
        optimizer_type="mipro",
        optimization_config={"optimizer_type": "mipro"},
        status="pending",
    )
    db.update_optimization(job["id"], {"test_case_ids": studio.valid})
    runner = AsyncMock(side_effect=AssertionError("unexpected dispatch"))
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Prompt_Management.prompt_studio.optimization_engine.OptimizationEngine.optimize",
        runner,
    )
    with pytest.raises(ValueError, match="project"):
        await JobProcessor(db).process_optimization_job({"project_id": studio.other_project}, job["id"])
    runner.assert_not_called()


@pytest.mark.parametrize("invalid", ["foreign", "duplicate", "fractional"])
async def test_engine_rejects_stale_case_set_before_running(studio, monkeypatch, invalid):
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.optimization_engine import OptimizationEngine

    db = studio.db
    job = db.create_optimization(
        project_id=studio.project,
        name="Direct",
        initial_prompt_id=studio.prompt,
        optimizer_type="mipro",
        optimization_config={"optimizer_type": "mipro"},
        status="pending",
    )
    first, second = studio.valid
    ids = {
        "foreign": [first, studio.foreign],
        "duplicate": [first, str(first)],
        "fractional": [first, second + 0.5],
    }[invalid]
    db.update_optimization(job["id"], {"test_case_ids": ids})
    engine = OptimizationEngine(db)
    runner = AsyncMock(side_effect=AssertionError("unexpected dispatch"))
    monkeypatch.setattr(engine.mipro, "optimize", runner)
    with pytest.raises(ValueError, match="project" if invalid == "foreign" else "test case"):
        await engine.optimize(job["id"])
    runner.assert_not_called()
    assert db.get_optimization(job["id"])["status"] == "pending"


async def test_case_removed_during_provider_work_never_persists_deferred_grading(studio):
    db = studio.db
    case = studio.valid[0]

    def delete_before_reply(**_kwargs):
        db.delete_test_case(case)
        return "ok"

    studio.provider.side_effect = delete_before_reply
    with pytest.raises(ValueError, match="project"):
        await StudioRunner(db).run_single_test(
            prompt_id=studio.prompt, test_case_id=case, model_config={"provider": "ollama", "model": "test"}
        )
    studio.provider.assert_called_once()
    assert db.list_test_runs(studio.project)["test_runs"] == []


async def test_resume_rejects_duplicate_saved_cases_without_shortening_results(studio):
    first, second = studio.valid
    ids = [second, first, second]
    record = studio.db.create_evaluation(project_id=studio.project, prompt_id=studio.prompt, test_case_ids=ids)
    with pytest.raises(ValueError, match="test case"):
        await EvaluationManager(studio.db).run_evaluation_with_existing_record(
            evaluation_id=record["id"], prompt_id=studio.prompt, test_case_ids=ids, provider="ollama", model="test"
        )
    studio.provider.assert_not_called()
    assert studio.db.get_evaluation(record["id"]) == record


@pytest.mark.parametrize("parallel", [False, True])
async def test_batch_keeps_validated_repetitions_when_caller_changes_ids(studio, monkeypatch, parallel):
    first, second = studio.valid
    ids = [first, second, first]
    runner = StudioRunner(studio.db)

    async def run_case(*, test_case_id, **kwargs):
        ids.clear()
        if test_case_id == second:
            raise ValueError("unavailable")
        return {"test_case_id": test_case_id}

    monkeypatch.setattr(runner, "run_test_case", run_case)
    results = await runner.run_multiple_tests(studio.prompt, ids, parallel=parallel)
    assert [result["test_case_id"] for result in results] == [first, second, first]
    assert results[1]["error"] == "unavailable"


async def test_fractional_case_id_cannot_select_a_different_case(studio):
    ids = [studio.valid[0], studio.valid[1] + 0.5]
    with pytest.raises(ValueError, match="test case"):
        await EvaluationManager(studio.db).run_evaluation_async(studio.prompt, ids, provider="ollama", model="test")
    with pytest.raises(ValueError, match="test case"):
        await StudioRunner(studio.db).run_multiple_tests(studio.prompt, ids, provider="ollama", model="test")
    studio.provider.assert_not_called()
    assert studio.db.list_evaluations(project_id=studio.project)["evaluations"] == []
