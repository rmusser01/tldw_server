"""Real Studio runs preserve the grade and answer provenance only on verified detail."""

import json
from uuid import uuid4

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_test_cases as api
from tldw_Server_API.app.core.DB_Management.Prompts_DB import InputError
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.optimization_budget import OptimizationBudgetExhausted
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.program_evaluator import ProgramEvaluator
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.prompt_executor import PromptExecutor
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_runner import TestRunner as StudioRunner
from tldw_Server_API.app.core.Prompt_Management.structured_prompts import StructuredPromptAssemblyError
from tldw_Server_API.tests.prompt_studio.integration.test_ablation_admission import ACTOR, launch, preview, selection


def binding(data, case_id, *, owner=None, digest=None):
    """Identify one original control independently of provider-supplied metadata."""
    return {
        "optimization_uuid": str(owner or uuid4()),
        "protocol": "studio_ablation_v1",
        "variant": "original",
        "case_id": case_id,
        "prompt_id": data["initial_prompt_id"],
        "preview_digest": digest or "a" * 64,
    }


async def execute(db, identity, **kwargs):
    """Use the actual optimizer entrypoint, including the private worker binding."""
    return await StudioRunner(db).run_single_test(
        prompt_id=identity["prompt_id"],
        test_case_id=identity["case_id"],
        model_config={"provider": "ollama", "model": "fixture", "ablation": {"variant": "rewrite"}},
        ablation_binding=identity,
        strict_provider_errors=True,
        **kwargs,
    )


@pytest.mark.parametrize("reviewed", [True, False], ids=["exact", "generic"])
@pytest.mark.parametrize("length,expected", [(4000, "complete"), (4001, "truncated")])
@pytest.mark.asyncio
async def test_grade_full_answer_then_store_prefix(
    prompt_studio_dual_backend_db, monkeypatch, reviewed, length, expected
):
    """A literal truncation suffix and a cut response differ even if both displayed prefixes match."""
    _, db = prompt_studio_dual_backend_db
    data = selection(db)
    suffix = "...(truncated)"
    answer = "文" * (4000 - len(suffix)) + suffix + ("!" if length > 4000 else "")
    if reviewed:
        case_id = data["test_case_ids"][0]
        db.update_test_case(case_id, {"expected_outputs": {"response": answer}})
    else:
        case_id = db.create_test_case(
            data["project_id"], "Generic", inputs={"q": "hello"}, expected_outputs={"response": answer}
        )["id"]
    identity = binding(data, case_id)
    usage = {"prompt_tokens": 0, "total_tokens": 20, "cost": 0.0, "currency": "USD", "other": "private"}
    monkeypatch.setattr(StudioRunner, "_call_adapter", lambda *a, **k: {"content": answer, "usage": usage})
    result = await execute(db, identity)
    saved = db.get_test_run(result["id"])
    assert result["actual"]["response"] == answer
    assert saved["scores"]["aggregate_score"] == 1
    assert saved["outputs"] == {"response": answer[:4000]}
    assert saved["model_params"]["ablation"] == identity
    assert saved["model_params"]["output_state"] == expected
    assert saved["model_params"]["output_limit"] == 4000
    assert result["usage"].pop("latency_ms") >= 0
    assert result["usage"] == {"input_tokens": 0, "cost": 0.0, "currency": "USD"}


@pytest.mark.asyncio
async def test_unreported_input_tokens_and_grade_failure(isolated_db, monkeypatch):
    """A grading error leaves the successfully inferred answer inspectable without inventing a grade."""
    db = isolated_db
    data = selection(db)
    case_id = db.create_test_case(
        data["project_id"], "Program", inputs={"q": "evaluate"}, expected_outputs={"runner": "python"}
    )["id"]
    identity = binding(data, case_id)
    monkeypatch.setattr(
        StudioRunner,
        "_call_adapter",
        lambda *a, **k: {"content": "answer", "usage": {"total_tokens": 42, "cost_estimate": 1}},
    )
    order = []

    async def success():
        order.append("inference")

    def fail(*args, **kwargs):
        order.append("grader")
        raise ValueError("private grading diagnostic")

    monkeypatch.setattr(ProgramEvaluator, "evaluate", fail)
    result = await execute(db, identity, on_provider_success=success)
    assert order == ["inference", "grader"]
    assert result["success"] is False and result["grading_failed"] is True
    assert set(result["usage"]) == {"latency_ms"}
    saved = db.get_test_run(result["id"])
    assert saved["outputs"] == {"response": "answer"}
    assert saved["scores"]["aggregate_score"] is None
    assert "private grading diagnostic" not in str(saved)


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError, PermissionError, OptimizationBudgetExhausted])
async def test_success_callback_failures_propagate(isolated_db, monkeypatch, error):
    """Losing authority after inference must abort before persisting a grade."""
    data = selection(isolated_db)
    identity = binding(data, data["test_case_ids"][0])
    monkeypatch.setattr(StudioRunner, "_call_adapter", lambda *a, **k: "answer")

    async def revoked():
        raise error("stopped")

    with pytest.raises(error, match="stopped"):
        await execute(isolated_db, identity, on_provider_success=revoked)


@pytest.mark.asyncio
async def test_ablation_strict_renderer_and_reserved_metadata(isolated_db, monkeypatch):
    """An overlong variable cannot silently clip, and user config cannot forge a binding."""
    db = isolated_db
    data = selection(db)
    identity = binding(data, data["test_case_ids"][0])
    with pytest.raises(InputError):
        db.create_test_run(
            project_id=data["project_id"],
            prompt_id=identity["prompt_id"],
            test_case_id=identity["case_id"],
            model_name="test",
            inputs={},
            outputs={},
            model_params={"ablation": identity},
        )
    monkeypatch.setattr(PromptExecutor, "MAX_VARIABLE_VALUE_LENGTH", 1)
    db.update_test_case(identity["case_id"], {"inputs": {"q": "too long"}})
    monkeypatch.setattr(StudioRunner, "_call_adapter", lambda *a, **k: pytest.fail("Clipped request dispatched"))
    with pytest.raises(StructuredPromptAssemblyError):
        await execute(db, identity)


@pytest.mark.asyncio
async def test_history_separates_experiments_and_verifies_detail(prompt_studio_dual_backend_db, monkeypatch):
    """Filter before pagination, then bind authorized detail to the unique graded checkpoint."""
    _, db = prompt_studio_dual_backend_db
    data = selection(db)
    monkeypatch.setenv("TLDW_PS_ABLATION_ENABLED", "true")
    p = await preview(db, data)
    receipt = await launch(db, data, p)
    oid = receipt["optimization"]["id"]
    identity = binding(data, p["held_out_ids"][0], owner=db.get_optimization(oid)["uuid"], digest=p["digest"])
    ordinary = db.create_test_run(
        project_id=data["project_id"],
        prompt_id=identity["prompt_id"],
        test_case_id=identity["case_id"],
        model_name="normal",
        inputs={},
        outputs={"response": "ordinary"},
    )
    monkeypatch.setattr(StudioRunner, "_call_adapter", lambda *a, **k: "Secret answer")
    result = await execute(db, identity)
    run_id = result["id"]
    page = await api.list_test_runs(project_id=data["project_id"], page=1, per_page=1, db=db, user_context=ACTOR)
    assert page.metadata.total == 1
    assert [row.id for row in page.data] == [ordinary["id"]]
    assert "Secret answer" not in page.model_dump_json()

    async def detail():
        return (await api.get_test_run(run_id=run_id, db=db, user_context=ACTOR)).data

    with pytest.raises(HTTPException) as orphaned:
        await detail()
    assert orphaned.value.status_code == 404

    ownership = {"attempt": 1, "lease": "lease", "validate_lease": lambda: True}
    assert db.claim_bootstrap_attempt(oid, **ownership)
    db.bootstrap.provider_succeeded(oid, **ownership)
    assert db.checkpoint_bootstrap_side(
        oid,
        case_id=identity["case_id"],
        side="original",
        outcome={"run_id": run_id, "outcome": "graded", "reason": None, "score": 1.0},
        **ownership,
    )
    verified = await detail()
    assert verified.ablation == identity and verified.output_state == "complete" and verified.output_limit == 4000
    assert verified.outputs == {"response": "Secret answer"}
    with pytest.raises(HTTPException) as denied:
        await api.get_test_run(run_id=run_id, db=db, user_context={"user_id": "99", "is_admin": False})
    assert denied.value.status_code == 403

    def replace_grade(value):
        with db.transaction() as conn:
            conn.execute(
                "UPDATE prompt_studio_test_runs SET scores = ? WHERE id = ?",
                (json.dumps({"aggregate_score": value, "protocol": "studio_ablation_v1"}), run_id),
            )

    replace_grade(0.0)
    with pytest.raises(HTTPException) as mismatched:
        await detail()
    assert mismatched.value.status_code == 404
    replace_grade(1.0)
    with db.transaction() as conn:
        conn.execute("UPDATE prompt_studio_test_runs SET outputs = '{}' WHERE id = ?", (run_id,))
    unavailable = await detail()
    assert unavailable.output_state == "unavailable" and unavailable.outputs is None
    params = db.get_test_run(run_id)["model_params"]
    params["ablation"]["preview_digest"] = "f" * 64
    with db.transaction() as conn:
        conn.execute("UPDATE prompt_studio_test_runs SET model_params = ? WHERE id = ?", (json.dumps(params), run_id))
    with pytest.raises(HTTPException) as tampered:
        await detail()
    assert tampered.value.status_code == 404

    # Even a partially erased binding cannot turn the run into ordinary history.
    del params["ablation"]
    with db.transaction() as conn:
        conn.execute("UPDATE prompt_studio_test_runs SET model_params = ? WHERE id = ?", (json.dumps(params), run_id))
    with pytest.raises(HTTPException) as erased:
        await detail()
    assert erased.value.status_code == 404
    assert db.list_test_runs(data["project_id"])["pagination"]["total"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [{"extra": "private"}, {"case_id": True}, {"variant": "unknown"}, {"prompt_id": 9999}])
async def test_invalid_binding_refused_before_dispatch(isolated_db, monkeypatch, bad):
    """Reject unrecognized fields or a different resource before inference or persistent writes."""
    data = selection(isolated_db)
    identity = binding(data, data["test_case_ids"][0])
    monkeypatch.setattr(StudioRunner, "_call_adapter", lambda *a, **k: pytest.fail("Invalid binding dispatched"))
    with pytest.raises(ValueError, match="binding"):
        await StudioRunner(isolated_db).run_single_test(
            prompt_id=identity["prompt_id"],
            test_case_id=identity["case_id"],
            model_config=data["model_config"],
            ablation_binding={**identity, **bad},
        )


@pytest.mark.asyncio
async def test_usage_keeps_reported_openrouter_cost(isolated_db, monkeypatch):
    """Read the existing cost normalizer’s provider bill and preserve an explicit input count."""
    data = selection(isolated_db)
    identity = binding(data, data["test_case_ids"][0])
    monkeypatch.setattr(
        StudioRunner,
        "_call_adapter",
        lambda *a, **k: {"content": "answer", "usage": {"input_tokens": 17, "cost": 0.25}},
    )
    result = await StudioRunner(isolated_db).run_single_test(
        prompt_id=identity["prompt_id"],
        test_case_id=identity["case_id"],
        model_config={"provider": "openrouter", "model": "fixture"},
        ablation_binding=identity,
    )
    assert result["usage"].pop("latency_ms") >= 0
    assert result["usage"] == {"input_tokens": 17, "cost": 0.25, "currency": "USD"}


@pytest.mark.parametrize(
    "flag",
    [
        {"estimated": True},
        {"is_estimated": True},
        {"cost_estimated": True},
        {"cost_is_estimated": True},
        {"estimate_source": "response_estimate"},
        {"cost_source": "estimated"},
    ],
)
@pytest.mark.asyncio
async def test_no_estimates_or_queue_time_and_zero_temperature(isolated_db, monkeypatch, flag):
    """A one-second queue delay cannot inflate measured provider latency or introduce estimated cost."""
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Prompt_Management.prompt_studio import test_runner

    data = selection(isolated_db)
    identity = binding(data, data["test_case_ids"][0])
    clock = [0.0]

    async def queued(call, **kwargs):
        clock[0] += 1.0
        return call()

    def provider(self, **kwargs):
        assert kwargs["temperature"] == 0.0
        clock[0] += 0.125
        return {"content": "answer", "usage": {"cost": 0.25, "currency": "USD", **flag}}

    monkeypatch.setattr(test_runner, "time", SimpleNamespace(time=lambda: clock[0], perf_counter=lambda: clock[0]))
    monkeypatch.setattr(test_runner, "await_bounded_sync_call", queued)
    monkeypatch.setattr(StudioRunner, "_call_adapter", provider)
    result = await StudioRunner(isolated_db).run_single_test(
        prompt_id=identity["prompt_id"],
        test_case_id=identity["case_id"],
        model_config={**data["model_config"], "parameters": {"temperature": 0}},
        ablation_binding=identity,
        strict_provider_errors=True,
    )
    assert result["usage"] == {"latency_ms": 125.0}
    assert isolated_db.get_test_run(result["id"])["model_params"]["temperature"] == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["exact", "deferred", "grading_failure"])
async def test_ablation_stops_if_case_removed_after_inference(prompt_studio_dual_backend_db, monkeypatch, phase):
    """A successful model call cannot authorize grading or writing a removed case."""
    _, db = prompt_studio_dual_backend_db
    data = selection(db)
    case_id = data["test_case_ids"][0]
    if phase != "exact":
        case_id = db.create_test_case(
            data["project_id"], "Program", inputs={"q": "evaluate"}, expected_outputs={"runner": "python"}
        )["id"]

    async def after_inference():
        if phase != "grading_failure":
            db.delete_test_case(case_id)

    def grade(*args, **kwargs):
        if phase != "grading_failure":
            pytest.fail("Graded a removed case")
        db.delete_test_case(case_id)
        raise ValueError("Grading failed")

    monkeypatch.setattr(StudioRunner, "_call_adapter", lambda *a, **k: "answer")
    monkeypatch.setattr(ProgramEvaluator, "evaluate", grade)
    monkeypatch.setattr(db, "create_test_run", lambda **k: pytest.fail("Recorded a removed case"))
    with pytest.raises(ValueError, match="project"):
        await execute(db, binding(data, case_id), on_provider_success=after_inference)
