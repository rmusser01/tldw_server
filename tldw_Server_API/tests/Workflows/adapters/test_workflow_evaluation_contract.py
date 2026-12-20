"""Non-simulated workflow evaluation contracts and persistence isolation."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from tldw_Server_API.app.core.AuthNZ import settings
from tldw_Server_API.app.core.DB_Management import DB_Manager
from tldw_Server_API.app.core.Evaluations import unified_evaluation_service as unified
from tldw_Server_API.app.core.Workflows.adapters.evaluation import eval as adapter


@pytest.fixture(autouse=True)
def production_adapter(monkeypatch):
    monkeypatch.setattr(adapter, "is_test_mode", lambda: False)


@pytest.fixture
def owner_storage(monkeypatch, tmp_path):
    """Use the real per-user path resolver inside a temporary database root."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.delenv("EVALUATIONS_TEST_DB_PATH", raising=False)
    first = adapter.DatabasePaths.get_evaluations_db_path("1")
    # Isolate the service default which was captured when the module loaded.
    monkeypatch.setattr(unified.UnifiedEvaluationService.__init__, "__defaults__", (str(first),))
    return adapter.DatabasePaths.get_evaluations_db_path


@pytest.fixture
def service(monkeypatch, owner_storage):
    instance = AsyncMock(spec=unified.UnifiedEvaluationService)
    monkeypatch.setattr(unified, "UnifiedEvaluationService", MagicMock(return_value=instance))
    return instance


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("owner", [None, "  "])
async def test_multi_user_never_takes_owner_from_workflow_inputs(monkeypatch, service, owner):
    monkeypatch.setattr(settings, "is_single_user_mode", lambda: False)
    result = await adapter.run_evaluations_adapter(
        {"action": "get_run", "run_id": "private"},
        {"user_id": owner, "inputs": {"user_id": "1"}},
    )
    assert result == {"error": "missing_user_id"}
    service.initialize.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_single_user_fallback_is_the_configured_owner(monkeypatch, service):
    monkeypatch.setattr(settings, "is_single_user_mode", lambda: True)
    monkeypatch.setattr(adapter.DatabasePaths, "get_single_user_id", lambda: 42)
    await adapter.run_evaluations_adapter({"action": "get_run", "run_id": "r"}, {"inputs": {"user_id": "2"}})
    service.get_run.assert_awaited_once_with("r", created_by="42")


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
async def test_evaluation_uses_owner_storage_and_filters_run_reads(storage, request, monkeypatch, owner_storage):
    backend = request.getfixturevalue("pg_restricted_backend") if storage == "postgres" else None
    monkeypatch.setattr(DB_Manager, "get_content_backend_instance", lambda: backend)
    monkeypatch.setattr(
        unified.ResponseQualityEvaluator,
        "_judge",
        AsyncMock(side_effect=lambda check, *args, **kwargs: (check.key, {"score": 0.84})),
    )

    owner = {"user_id": "27", "inputs": {"user_id": "1"}}
    result = await adapter.run_evaluations_adapter(
        {"action": "response_quality", "prompt": "p", "response": "r", "threshold": 0.8}, owner
    )
    db = DB_Manager.create_evaluations_database(db_path=owner_storage("27"))
    runs = db.list_runs(created_by="27")
    assert [run["eval_id"] for run in runs] == [result["evaluation_id"]]
    if storage == "sqlite":
        assert not owner_storage("1").exists()
    else:
        assert db.backend is backend
    # Even an existing shared SQLite file can contain legacy rows from other users.
    other = db.create_evaluation(name="other", eval_type="geval", eval_spec={}, created_by="1")
    foreign_id = db.create_run(eval_id=other, target_model="other", config={})
    listing = await adapter.run_evaluations_adapter({"action": "list_runs", "limit": 1}, owner)
    assert [run["id"] for run in listing["runs"]] == [runs[0]["id"]]
    assert listing["has_more"] is False
    own = await adapter.run_evaluations_adapter({"action": "get_run", "run_id": runs[0]["id"]}, owner)
    assert own["run"]["id"] == runs[0]["id"]
    foreign = await adapter.run_evaluations_adapter({"action": "get_run", "run_id": foreign_id}, owner)
    assert foreign == {"error": "run_not_found", "run_id": foreign_id}
    assert result["score"] == pytest.approx(0.84)
    assert result["passed"] is True


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ({"overall_quality": 0.85, "overall_score": 0.1}, 0.85),
        ({"overall_quality": 0, "score": 1}, 0),
        ({"overall_score": 0.7}, 0.7),
        ({"score": 0.8}, 0.8),
    ],
)
async def test_quality_threshold_uses_actual_result_with_legacy_fallback(service, scores, expected):
    service.evaluate_response_quality.return_value = {"evaluation_id": "id", "results": scores}
    result = await adapter.run_evaluations_adapter(
        {"action": "response_quality", "response": "text", "threshold": 0.8}, {"user_id": 7}
    )
    assert result["score"] == expected
    assert result["passed"] == (expected >= 0.8)
    assert result["details"] == scores


@pytest.mark.unit
def test_catalog_exposes_supported_actions_only():
    model = adapter.registry.get_spec("evaluations").config_model
    fields = model.model_json_schema()["properties"]
    assert set(fields["action"]["enum"]) == {"geval", "rag", "response_quality", "get_run", "list_runs"}
    assert {"run_id", "eval_id", "status", "limit", "threshold", "retrieved_contexts"} <= fields.keys()
    for unsupported in ("llm_judge", "custom"):
        with pytest.raises(ValidationError):
            model.model_validate({"action": unsupported})


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config", "method", "expected"),
    [
        (
            {"eval_type": "geval", "input_text": "source", "criteria": ["a"]},
            "evaluate_geval",
            {"source_text": "source", "summary": "answer", "metrics": ["a"]},
        ),
        ({"input_text": "default"}, "evaluate_geval", {"source_text": "default", "summary": "answer", "metrics": None}),
        (
            {"eval_type": "rag", "input_text": "q", "reference_text": "truth", "context": "document"},
            "evaluate_rag",
            {"query": "q", "contexts": ["document"], "response": "answer", "ground_truth": "truth", "metrics": None},
        ),
        (
            {"action": "response_quality", "question": "q", "rubric": {"style": "clear"}},
            "evaluate_response_quality",
            {"prompt": "q", "response": "answer", "expected_format": None, "custom_criteria": {"style": "clear"}},
        ),
        (
            {"action": "rag", "query": "q", "ground_truth": "t", "contexts": ["{{inputs.context}}"], "metrics": "a, b"},
            "evaluate_rag",
            {"query": "q", "contexts": ["doc"], "response": "answer", "ground_truth": "t", "metrics": ["a", "b"]},
        ),
    ],
)
async def test_catalog_and_stored_step_options_reach_service(service, config, method, expected):
    step = {"output_text": "{{inputs.output}}", "provider": "example", "model": "{{inputs.model}}", **config}
    call = getattr(service, method)
    call.return_value = {"results": {}}
    context = {"user_id": "27", "inputs": {"output": "answer", "model": "m", "context": "doc"}}
    for options in (step, adapter.EvaluationsConfig.model_validate(step).model_dump()):
        result = await adapter.run_evaluations_adapter(options, context)
        assert "error" not in result
        call.assert_awaited_with(**expected, api_name="example", model="m", user_id="27")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_null_catalog_defaults_do_not_hide_stored_step_aliases(service):
    step = {
        "action": "geval",
        "eval_type": "rag",
        "context": None,
        "criteria": None,
        "source_text": "source",
        "summary": "answer",
        "metrics": "a,b",
        "api_provider": "local",
    }
    service.evaluate_geval.return_value = {"results": {}}
    for options in (step, adapter.EvaluationsConfig.model_validate(step).model_dump()):
        await adapter.run_evaluations_adapter(options, {"user_id": "7"})
        service.evaluate_geval.assert_awaited_with(
            source_text="source",
            summary="answer",
            metrics=["a", "b"],
            api_name="local",
            model=None,
            user_id="7",
        )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_blank_action_does_not_initiate_paid_evaluation(service):
    result = await adapter.run_evaluations_adapter({"action": "  ", "response": "text"}, {"user_id": "7"})
    assert result == {"error": "missing_action"}
    service.initialize.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_response_quality_unavailable_preserves_metadata_without_crashing(service):
    unavailable_details = {
        "status": "unavailable",
        "overall_quality": None,
        "metrics": {},
        "unavailable_metrics": ["relevance", "completeness", "clarity", "accuracy"],
    }
    service.evaluate_response_quality.return_value = {
        "evaluation_id": "eval-unavail-1",
        "evaluation_time": 0.12,
        "results": unavailable_details,
    }
    result = await adapter.run_evaluations_adapter(
        {"action": "response_quality", "response": "text", "threshold": 0.8},
        {"user_id": "7"},
    )
    assert "error" not in result
    assert result["evaluation_id"] == "eval-unavail-1"
    assert result["status"] == "unavailable"
    assert result["score"] is None
    assert result["passed"] is False
    assert result["unavailable_metrics"] == ["relevance", "completeness", "clarity", "accuracy"]
    assert result["details"] == unavailable_details

