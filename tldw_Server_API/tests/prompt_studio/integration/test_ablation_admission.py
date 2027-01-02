"""Ablation admits only the reviewed revisions and preserves the original receipt."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_optimization as api
from tldw_Server_API.app.api.v1.schemas.prompt_studio_optimization import AblationCreateRequest, AblationPreviewRequest
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.jobs_adapter import PromptStudioJobsAdapter

ACTOR = {"user_id": "7", "is_admin": True}
MODEL = {"provider": "ollama", "model": "test"}


def selection(db, *, structured=False, owner="7"):
    project = db.create_project(name="Experiment", user_id=owner)["id"]
    if structured:
        from tldw_Server_API.tests.prompt_studio.test_structured_prompt_versions import _make_prompt_definition_payload

        sig = db.create_signature(project, "Output", input_schema=[], output_schema=[{"name": "owner"}])

        def fields(task):
            return {
                "prompt_format": "structured",
                "prompt_schema_version": 1,
                "prompt_definition": _make_prompt_definition_payload(task),
            }

        original = db.create_prompt(project, "Owner", signature_id=sig["id"], **fields("Review {{input}}"))
        rewrite = db.create_prompt_version(
            original["id"], change_description="Clarify", frozen_signature=sig, **fields("Who owns {{input}}?")
        )
    else:
        original = db.create_prompt(project, "Owner", user_prompt="Review {{q}}")
        rewrite = db.create_prompt_version(original["id"], user_prompt="Who owns {{q}}?", change_description="Clarify")
    cases = []
    for i in range(6):
        inputs = {"input" if structured else "q": str(i)}
        row = db.create_reviewed_case(
            project,
            {"name": str(i), "inputs": inputs, "expected_outputs": {"response": "Secret answer"}},
            {
                "grading_mode": "exact_response",
                "source_prompt_id": original["id"],
                "capture_uuid": str(uuid4()),
                "observed_output": "Original output",
                "run_inputs": inputs,
                "provider": "local",
                "model": "test",
            },
            creator=owner,
            limit=10,
        )
        cases.append(row["id"])
    return {
        "project_id": project,
        "initial_prompt_id": original["id"],
        "rewrite_prompt_id": rewrite["id"],
        "test_case_ids": cases,
        "target_metric": "aggregate_score",
        "model_config": MODEL,
    }


async def preview(db, data):
    return (
        await api.preview_ablation(optimization_data=AblationPreviewRequest(**data), db=db, user_context=ACTOR, _=True)
    ).data


async def launch(db, data, p, key="attempt-1"):
    body = AblationCreateRequest(**data, preview_digest=p["digest"], approved_examples_digest=p["examples_digest"])
    return (
        await api.create_ablation(
            optimization_data=body,
            db=db,
            user_context=ACTOR,
            request=Request({"type": "http", "headers": []}),
            idempotency_key=key,
            _=True,
        )
    ).data


async def concurrent_launch(db, data, approved):
    def submit():
        try:
            return asyncio.run(launch(db, data, approved))
        finally:
            # Each worker owns its post-admission receipt reader. Release its
            # PostgreSQL read transaction before the fixture resets the tables.
            db.close_connection()

    with ThreadPoolExecutor(2) as pool:
        loop = asyncio.get_running_loop()
        return await asyncio.gather(*(loop.run_in_executor(pool, submit) for _ in range(2)))


@pytest.mark.asyncio
async def test_approved_revisions_and_scoped_replay(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    data = selection(db)
    queued = []

    def dispatch(self, **kwargs):
        queued.append(kwargs)
        return {"uuid": "one-job"}

    monkeypatch.setattr(PromptStudioJobsAdapter, "create_job", dispatch)
    monkeypatch.delenv("TLDW_PS_ABLATION_ENABLED", raising=False)
    with pytest.raises(HTTPException) as disabled:
        await preview(db, data)
    assert disabled.value.status_code == 503
    monkeypatch.setenv("TLDW_PS_ABLATION_ENABLED", "true")
    first = await preview(db, data)
    assert first["ready"] and first["evaluation_count"] == 8
    with pytest.raises(HTTPException) as wrong:
        await launch(db, data, {**first, "examples_digest": "a" * 64})
    assert wrong.value.status_code == 409
    example = first["example_ids"][0]
    db.update_test_case(example, {"expected_outputs": {"response": "New secret answer"}})
    with pytest.raises(HTTPException) as stale:
        await launch(db, data, first)
    assert stale.value.detail["code"] == "preview_changed"
    assert not queued and db.list_optimizations(project_id=data["project_id"])["pagination"]["total"] == 0
    fresh = await preview(db, data)
    assert fresh["examples_digest"] != first["examples_digest"]
    receipt = await launch(db, data, fresh)
    assert "secret answer" not in str(receipt).lower()
    oid = receipt["optimization"]["id"]
    assert receipt["job_id"] == "one-job"
    assert receipt["optimization"]["approval"] == {
        "rewrite_prompt_id": data["rewrite_prompt_id"],
        "preview_digest": fresh["digest"],
        "approved_examples_digest": fresh["examples_digest"],
    }
    db.update_test_case(example, {"inputs": {"q": "unreviewed edit"}})
    state = db.get_bootstrap_state(oid)
    assert state["snapshot"]["cases"][str(example)]["inputs"]["q"] != "unreviewed edit"
    assert set(state["sides"]) == set(map(str, first["held_out_ids"]))
    assert len(state["variant_ids"]) == 4
    assert "secret answer" not in str(queued).lower()
    assert "secret answer" not in str(db.list_optimizations(project_id=data["project_id"])).lower()
    monkeypatch.delenv("TLDW_PS_ABLATION_ENABLED")
    assert (await launch(db, data, fresh))["optimization"]["id"] == oid
    with pytest.raises(HTTPException) as conflict:
        await launch(db, {**data, "max_examples": 1}, fresh)
    assert conflict.value.detail["code"] == "idempotency_conflict"
    with pytest.raises(HTTPException) as fresh_disabled:
        await launch(db, data, fresh, key="new")
    assert fresh_disabled.value.status_code == 503
    assert len(queued) == 1


@pytest.mark.asyncio
async def test_lost_dispatch_concurrent_replay_and_access(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    monkeypatch.setenv("TLDW_PS_ABLATION_ENABLED", "true")
    data = selection(db)
    p = await preview(db, data)
    calls = []

    def dispatch(self, **kwargs):
        calls.append(kwargs["idempotency_key"])
        if len(calls) == 1:
            raise TimeoutError("lost receipt")
        return {"uuid": "recovered"}

    monkeypatch.setattr(PromptStudioJobsAdapter, "create_job", dispatch)
    with pytest.raises(HTTPException) as error:
        await launch(db, data, p)
    assert error.value.detail["code"] == "dispatch_pending"
    oid = error.value.detail["optimization_id"]
    monkeypatch.delenv("TLDW_PS_ABLATION_ENABLED")
    results = await concurrent_launch(db, data, p)
    assert {r["optimization"]["id"] for r in results} == {oid}
    assert len(set(calls)) == 1 and len(calls) >= 2
    assert db.list_optimizations(project_id=data["project_id"])["pagination"]["total"] == 1

    async def deny(*args, **kwargs):
        raise HTTPException(403, "denied")

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.prompt_studio_deps.require_project_write_access", deny)
    with pytest.raises(HTTPException) as denied:
        await launch(db, data, p)
    assert denied.value.status_code == 403


@pytest.mark.asyncio
async def test_foreign_project_family_and_source_change(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    monkeypatch.setenv("TLDW_PS_ABLATION_ENABLED", "true")
    data = selection(db)
    other = db.create_project(name="Another project", user_id="7")["id"]
    for project, status in [(other, 404), (data["project_id"], 422)]:
        foreign = db.create_prompt(project, "Unrelated", user_prompt="New {{q}}")
        with pytest.raises(HTTPException) as err:
            await preview(db, {**data, "rewrite_prompt_id": foreign["id"]})
        assert err.value.status_code == status
    sig = db.create_signature(data["project_id"], "Fields", input_schema=[], output_schema=[{"name": "owner"}])
    root = db.create_prompt(data["project_id"], "Signed", user_prompt="Review {{q}}", signature_id=sig["id"])
    rewrite = db.create_prompt_version(root["id"], user_prompt="Name {{q}}", change_description="clarify")
    data.update(initial_prompt_id=root["id"], rewrite_prompt_id=rewrite["id"])
    blocked = await preview(db, data)
    assert not blocked["ready"]
    with pytest.raises(HTTPException) as err:
        await launch(db, data, {**blocked, "examples_digest": "b" * 64})
    assert err.value.detail["code"] == "preview_not_ready"


@pytest.mark.asyncio
async def test_disabled_cancel_and_replay_without_dispatch(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    data = selection(db)
    monkeypatch.setenv("TLDW_PS_ABLATION_ENABLED", "1")
    p = await preview(db, data)

    def lost(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(PromptStudioJobsAdapter, "create_job", lost)
    with pytest.raises(HTTPException) as pending:
        await launch(db, data, p)
    oid = pending.value.detail["optimization_id"]
    monkeypatch.delenv("TLDW_PS_ABLATION_ENABLED")
    db.update_optimization(oid, {"status": "cancelled"})
    result = await launch(db, data, p)
    assert result["job_id"] is None
    assert result["optimization"]["status"] == "cancelled"
    detail = db.get_optimization(oid)["final_metrics"]["held_out"]
    assert detail["decision_reason"] == "cancelled" and detail["recommended_prompt_id"] == data["initial_prompt_id"]
    assert all(c["reason"] == "cancelled" for row in detail["rows"] for c in row["cells"].values())


@pytest.mark.asyncio
async def test_config_bound_and_missing_project(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    data = selection(db)
    monkeypatch.setenv("TLDW_PS_ABLATION_ENABLED", "1")
    with pytest.raises(HTTPException) as error:
        await preview(db, {**data, "model_config": {**MODEL, "model": "a" * 32600}})
    assert error.value.status_code == 413 and error.value.detail["hint"]
    with pytest.raises(HTTPException) as error:
        await preview(db, {**data, "project_id": 9999999})
    assert error.value.status_code == 404


@pytest.mark.asyncio
async def test_concurrent_first_submission_and_signature_drift(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    data = selection(db, structured=True)
    monkeypatch.setenv("TLDW_PS_ABLATION_ENABLED", "true")
    calls = []

    def dispatch(self, **kwargs):
        calls.append(kwargs["idempotency_key"])
        return {"uuid": "one-job"}

    monkeypatch.setattr(PromptStudioJobsAdapter, "create_job", dispatch)
    approved = await preview(db, data)
    sig = db.get_prompt(data["rewrite_prompt_id"])["signature_id"]
    db.update_signature(sig, {"output_schema": [{"name": "changed"}]})
    with pytest.raises(HTTPException) as stale:
        await launch(db, data, approved)
    assert stale.value.status_code == 409 and not calls
    db.update_signature(sig, {"output_schema": [{"name": "owner"}]})
    fresh = await preview(db, data)
    results = await concurrent_launch(db, data, fresh)
    assert len({r["optimization"]["id"] for r in results}) == len(set(calls)) == 1
    assert db.list_optimizations(project_id=data["project_id"])["pagination"]["total"] == 1
