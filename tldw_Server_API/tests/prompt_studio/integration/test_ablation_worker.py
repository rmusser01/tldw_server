"""Four-way experiments execute each frozen request once per durable cell."""

import pytest

from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_optimization as api
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.job_processor import JobProcessor
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.jobs_adapter import PromptStudioJobsAdapter
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_runner import TestRunner as StudioRunner
from tldw_Server_API.tests.prompt_studio.integration.test_ablation_admission import ACTOR, launch, preview, selection


async def experiment(db, monkeypatch, data=None, key="experiment"):
    """Use real admission and processor, replacing only dispatch and inference."""
    monkeypatch.setenv("TLDW_PS_ABLATION_ENABLED", "true")
    data = data or selection(db)
    payload = {}
    calls = []

    def enqueue(self, **kwargs):
        payload.update(kwargs["payload"])
        return {"uuid": key}

    def provider(self, **kwargs):
        messages = kwargs["messages_payload"]
        calls.append(messages)
        enhanced = any(m["role"] == "assistant" for m in messages)
        return "Secret answer" if enhanced and "Who owns" in str(messages) else "Wrong"

    monkeypatch.setattr(PromptStudioJobsAdapter, "create_job", enqueue)
    monkeypatch.setattr(StudioRunner, "_call_adapter", provider)
    p = await preview(db, data)
    receipt = await launch(db, data, p, key)
    return payload, receipt["optimization"]["id"], calls, p


async def process(db, payload, oid, attempt=1, validate=lambda: True, **kwargs):
    return await JobProcessor(db).process_optimization_job(
        payload, oid, holdout_attempt=(attempt, f"lease-{attempt}"), validate_holdout_lease=validate, **kwargs
    )


@pytest.mark.asyncio
async def test_four_roles_and_saved_answers(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    payload, oid, calls, p = await experiment(db, monkeypatch)
    db.update_test_case(p["held_out_ids"][0], {"expected_outputs": {"response": "Wrong"}})
    await process(db, payload, oid)
    row = db.get_optimization(oid)
    state = db.get_bootstrap_state(oid)
    ids = state["variant_ids"]
    report = row["final_metrics"]["held_out"]
    assert len(calls) == 8
    assert report["complete_count"] == 2
    assert report["variants"]["original"]["mean"] == 0
    assert report["variants"]["rewrite_examples"]["mean"] == 1
    assert row["optimized_prompt_id"] == ids["rewrite_examples"] == report["recommended_prompt_id"]
    assert row["improvement_percentage"] is None
    assert state["provider_succeeded"] is True
    assert len({c["run_id"] for pair in state["sides"].values() for c in pair.values()}) == 8
    assert "Review" in str(calls[0]) and "Who owns" in str(calls[4])
    examples = []
    for role in ("original_examples", "rewrite_examples"):
        saved = db.get_prompt(ids[role])
        assert saved["name"] == f"Experiment {row['uuid']} {role}"
        assert saved["parent_version_id"] == ids[role.removesuffix("_examples")]
        examples.append([(d["inputs"], d["outputs"]) for d in saved["few_shot_examples"]])
    assert examples[0] == examples[1] and examples[0]
    again = await JobProcessor(db).process_optimization_job(payload, oid)
    assert again["optimized_prompt_id"] == ids["rewrite_examples"] and len(calls) == 8


@pytest.mark.asyncio
async def test_rollback_and_resume(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    payload, oid, calls, p = await experiment(db, monkeypatch)
    created = []
    created_uuids = []
    create = db.create_prompt_version

    def fail_second(*args, **kwargs):
        saved = create(*args, **kwargs)
        created.append(saved["id"])
        created_uuids.append(saved["uuid"])
        if len(created) == 2:
            raise RuntimeError("child failure")
        return db.get_prompt(created[-1])

    with monkeypatch.context() as m:
        m.setattr(db, "create_prompt_version", fail_second)
        with pytest.raises(RuntimeError, match="child failure"):
            await process(db, payload, oid, manage_failure_status=False)
    assert len(created) == 2 and not any(db.get_prompt(i) for i in created)
    if prompt_studio_dual_backend_db[0] == "sqlite":
        for child_uuid in created_uuids:
            assert db._execute("SELECT 1 FROM sync_log WHERE entity_uuid = ?", (child_uuid,)).fetchone() is None
    assert not calls and db.get_bootstrap_state(oid)["variant_ids"]["original_examples"] is None
    valid = [True]
    checkpoint = db.checkpoint_bootstrap_side

    def finish_one(*args, **kwargs):
        result = checkpoint(*args, **kwargs)
        valid[0] = False
        return result

    with monkeypatch.context() as m:
        m.setattr(db, "checkpoint_bootstrap_side", finish_one)
        with pytest.raises(RuntimeError, match="lease"):
            await process(db, payload, oid, 2, validate=lambda: valid[0], manage_failure_status=False)
    state = db.get_bootstrap_state(oid)
    assert len(calls) == 1 and state["provider_succeeded"]
    detail = (await api.get_optimization(optimization_id=oid, db=db, user_context=ACTOR)).data.final_metrics["held_out"]
    assert detail["decision_reason"] == "running" and detail["variants"]["original"]["graded"] == 1
    await process(db, payload, oid, 3)
    assert len(calls) == 8 and state["variant_ids"] == db.get_bootstrap_state(oid)["variant_ids"]
    assert not db.checkpoint_bootstrap_side(
        oid,
        attempt=2,
        lease="lease-2",
        case_id=p["held_out_ids"][0],
        side="original",
        outcome={"outcome": "failed", "reason": "timeout"},
        validate_lease=lambda: True,
    )
    assert db.get_optimization(oid)["status"] == "completed"


@pytest.mark.asyncio
async def test_list_privacy_and_selection(isolated_db, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_prompts as prompts
    from tldw_Server_API.tests.prompt_studio.integration.test_ablation_admission import selection

    db = isolated_db
    data = selection(db, structured=True)
    data["model_config"] = {
        "provider": "ollama",
        "model": "check",
        "parameters": {"temperature": 0, "max_tokens": 200, "timeout_seconds": 30},
    }
    payload, oid, _, p = await experiment(db, monkeypatch, data)
    settings = []

    def provider(self, **kwargs):
        settings.append(
            tuple(kwargs[key] for key in ("provider", "model", "temperature", "max_tokens", "timeout_seconds"))
        )
        return "Secret answer"

    monkeypatch.setattr(StudioRunner, "_call_adapter", provider)
    await process(db, payload, oid)
    assert settings == [("ollama", "check", 0, 200, 30)] * 8
    row = db.get_optimization(oid)
    state = db.get_bootstrap_state(oid)
    child = state["variant_ids"]["original_examples"]
    assert row["final_metrics"]["held_out"]["decision_reason"] == "tie"
    for handler in (prompts.list_prompts, prompts.list_prompts_simple):
        page = await handler(data["project_id"], 1, 20, False, True, db)
        assert "Secret answer" not in page.model_dump_json()
        info = next(item for item in page.data if item.id == child)
        assert info.experiment_variant == "original_examples" and str(info.experiment_uuid) == row["uuid"]
    lineage = await prompts.get_prompt_lineage(data["initial_prompt_id"], 1, 20, db, ACTOR)
    assert "Secret answer" not in lineage.model_dump_json()
    assert next(item for item in lineage.data if item.id == child).experiment_variant == "original_examples"
    saved = (await prompts.get_prompt(child, db, ACTOR)).data
    assert saved.few_shot_examples[0].outputs["response"] == "Secret answer"
    assert saved.experiment_variant == "original_examples"
    next_version = db.create_prompt_version(data["rewrite_prompt_id"], change_description="Normal edit")
    assert next_version["version_number"] == 3
    db.delete_prompt(child)
    detail = (await api.get_optimization(oid, db, ACTOR)).data.final_metrics["held_out"]
    assert not detail["variants"]["original_examples"]["available"] and detail["decision_reason"] == "tie"


@pytest.mark.asyncio
async def test_renderer_drift_marks_only_affected_cell(isolated_db, monkeypatch):
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio import ablation_worker

    db = isolated_db
    payload, oid, calls, p = await experiment(db, monkeypatch)
    original = ablation_worker.verify_request

    def drift(snapshot, case, role, *args):
        if case == p["held_out_ids"][0] and role == "original_examples":
            raise ValueError("request_changed")
        return original(snapshot, case, role, *args)

    monkeypatch.setattr(ablation_worker, "verify_request", drift)
    await process(db, payload, oid)
    report = db.get_optimization(oid)["final_metrics"]["held_out"]
    row = db.get_optimization(oid)
    assert row["initial_metrics"]["score"] is row["final_metrics"]["score"] is row["improvement_percentage"] is None
    assert len(calls) == 7 and report["decision_reason"] == "incomplete_evidence"
    assert report["rows"][0]["cells"]["original_examples"]["reason"] == "renderer_changed"


@pytest.mark.asyncio
@pytest.mark.parametrize("explanation", [None, "Reviewer note"])
async def test_editing_child_preserves_private_provenance(prompt_studio_dual_backend_db, monkeypatch, explanation):
    """An ordinary GET/edit round trip must not strip the server's evidence."""
    from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_prompts as prompts

    _, db = prompt_studio_dual_backend_db
    payload, oid, _, _ = await experiment(db, monkeypatch)
    await process(db, payload, oid)
    pid = db.get_bootstrap_state(oid)["variant_ids"]["original_examples"]
    saved = db.get_prompt(pid)
    examples = prompts.PromptResponse(**saved).model_dump()["few_shot_examples"]
    assert "variant" not in examples[0]
    examples[0]["optimization_uuid"] = "untrusted"
    examples[0]["explanation"] = explanation
    edited = await prompts.update_prompt(
        prompt_id=pid,
        updates=prompts.PromptUpdate(change_description="Edit", user_prompt="Edit {{q}}", few_shot_examples=examples),
        db=db,
        security_config=prompts.get_security_config(),
        user_context=ACTOR,
    )
    updated = db.get_prompt(edited.data.id)
    expected = saved["few_shot_examples"]
    if explanation:
        expected[0]["explanation"] = explanation
    assert updated["few_shot_examples"] == expected
    listing = db.list_prompts(saved["project_id"])["prompts"]
    entry = next(row for row in listing if row["id"] == edited.data.id)
    assert entry["few_shot_examples"] is None
    assert entry["experiment_uuid"] == saved["few_shot_examples"][0]["optimization_uuid"]
