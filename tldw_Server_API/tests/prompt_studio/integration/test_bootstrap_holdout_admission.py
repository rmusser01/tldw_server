"""Bootstrap admission uses one scoped receipt and one durable Jobs identity."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_optimization as api
from tldw_Server_API.app.api.v1.schemas.prompt_studio_optimization import OptimizationCreate
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.jobs_adapter import PromptStudioJobsAdapter


def seed(db):
    project = db.create_project(name="Holdout", user_id="7")
    prompt = db.create_prompt(project_id=project["id"], name="Review", user_prompt="Review {{q}}")
    ids = [
        db.create_test_case(
            project_id=project["id"], name=str(i), inputs={"q": str(i)}, expected_outputs={"response": "Unassigned"}
        )["id"]
        for i in range(6)
    ]
    return {
        "project_id": project["id"],
        "initial_prompt_id": prompt["id"],
        "test_case_ids": ids,
        "optimization_config": {
            "optimizer_type": "bootstrap",
            "target_metric": "aggregate_score",
            "model_config": {"provider": "openai", "model": "fake"},
        },
    }


async def preview(db, data, actor="7"):
    return (
        await api.preview_bootstrap(
            optimization_data=OptimizationCreate(**data),
            db=db,
            user_context={"user_id": actor, "is_admin": True},
            _=True,
        )
    ).data


async def launch(db, data, key, actor="7"):
    return (
        await api.create_optimization(
            optimization_data=OptimizationCreate(**data),
            db=db,
            _=True,
            security_config={},
            request=Request({"type": "http", "headers": []}),
            user_context={"user_id": actor, "is_admin": True},
            idempotency_key=key,
        )
    ).data


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["before_enqueue", "after_enqueue", "after_job_id"])
async def test_recover_dispatch_and_reject_stale_preview(prompt_studio_dual_backend_db, monkeypatch, failure):
    _, db = prompt_studio_dual_backend_db
    data = seed(db)
    first = await preview(db, data)
    data["preview_digest"] = first["digest"]
    original = PromptStudioJobsAdapter.create_job
    enqueued = []

    def inject(adapter, **kwargs):
        if failure == "before_enqueue":
            raise ConnectionError("outage")
        job = original(adapter, **kwargs)
        enqueued.append(job["uuid"])
        if failure == "after_enqueue":
            raise ConnectionError("response lost")
        return job

    monkeypatch.setattr(PromptStudioJobsAdapter, "create_job", inject)
    if failure == "after_job_id":
        lost_response = await launch(db, data, "one")
        accepted_id = lost_response["optimization"]["id"]
    else:
        with pytest.raises(HTTPException) as error:
            await launch(db, data, "one")
        assert error.value.status_code == 503
        accepted_id = error.value.detail["optimization_id"]
    monkeypatch.setattr(PromptStudioJobsAdapter, "create_job", original)
    db.update_test_case(data["test_case_ids"][0], {"expected_outputs": {"response": "changed"}})
    with pytest.raises(HTTPException) as stale:
        await launch(db, data, "new")
    assert stale.value.detail["code"] == "preview_changed"
    with pytest.raises(HTTPException) as conflict:
        await launch(db, {**data, "name": "different"}, "one")
    assert conflict.value.detail["code"] == "idempotency_conflict"

    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(2) as pool:
        results = await asyncio.gather(
            *(loop.run_in_executor(pool, lambda: asyncio.run(launch(db, data, "one"))) for _ in range(2))
        )
    assert {r["optimization"]["id"] for r in results} == {accepted_id}
    assert len({r["job_id"] for r in results} | set(enqueued)) == 1
    assert results[0]["job_id"]
    jobs = PromptStudioJobsAdapter().list_jobs_for_entity(
        db=db, user_id="7", job_type="optimization", entity_id=accepted_id
    )
    assert [job["uuid"] for job in jobs] == [results[0]["job_id"]]
    assert db.list_optimizations(project_id=data["project_id"])["pagination"]["total"] == 1
    assert "holdout_snapshot" not in results[0]["optimization"]


@pytest.mark.asyncio
async def test_preview_signature_and_scoped_replay(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    data = seed(db)
    project_id = data["project_id"]
    signature = db.create_signature(project_id, "Fields", input_schema=[], output_schema=[{"name": "owner"}])
    data["initial_prompt_id"] = db.create_prompt(
        project_id, "With signature", user_prompt="Review {{q}}", signature_id=signature["id"]
    )["id"]
    first = await preview(db, data, actor="review-admin")
    data["preview_digest"] = first["digest"]
    db.update_signature(signature["id"], {"output_schema": [{"name": "assignee"}]})
    calls = []

    def queue(adapter, **kwargs):
        calls.append(kwargs)
        return {"id": "job-one"}

    monkeypatch.setattr(PromptStudioJobsAdapter, "create_job", queue)
    with pytest.raises(HTTPException) as stale:
        await launch(db, data, "signature-edit", actor="review-admin")
    assert (stale.value.status_code, stale.value.detail["code"], calls) == (409, "preview_changed", [])
    data["preview_digest"] = (await preview(db, data, actor="review-admin"))["digest"]
    result = await launch(db, data, "signature-edit", actor="review-admin")
    saved = db.get_bootstrap_state(result["optimization"]["id"])
    assert saved["snapshot"]["signature"]["output_schema"] == [{"name": "assignee"}]
    # Revocation must deny both manifest membership and a previously accepted receipt.
    for fn in (api.preview_bootstrap, api.create_optimization):
        common = {
            "optimization_data": OptimizationCreate(**data),
            "db": db,
            "_": True,
            "user_context": {"user_id": "review-admin", "is_admin": False},
        }
        if fn is api.create_optimization:
            common.update(
                request=Request({"type": "http", "headers": []}), security_config={}, idempotency_key="signature-edit"
            )
        with pytest.raises(HTTPException) as denied:
            await fn(**common)
        assert denied.value.status_code == 403
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_lease_fences_candidates_and_partial_counts_survive_cancellation(prompt_studio_dual_backend_db):
    _, db = prompt_studio_dual_backend_db
    data = seed(db)
    accepted = await launch(db, data, "lease-test")
    opt_id = accepted["optimization"]["id"]
    assert db.claim_bootstrap_attempt(opt_id, attempt=1, lease="old", validate_lease=lambda: True)
    assert db.claim_bootstrap_attempt(opt_id, attempt=1, lease="new", validate_lease=lambda: True)
    assert not db.claim_bootstrap_attempt(opt_id, attempt=1, lease="old", validate_lease=lambda: False)
    calls = []

    def create():
        calls.append(1)
        return db.create_prompt_version(
            data["initial_prompt_id"], name="Measured candidate", change_description="Compare"
        )

    candidate = db.ensure_bootstrap_candidate(
        opt_id, attempt=1, lease="new", demonstrations=[{"source_case_id": 1}], create=create
    )
    assert db.ensure_bootstrap_candidate(opt_id, attempt=1, lease="new", demonstrations=[], create=create) == candidate
    assert calls == [1]
    held_out = db.get_bootstrap_state(opt_id)["snapshot"]["preview"]["held_out_ids"]
    kwargs = {
        "attempt": 1,
        "case_id": held_out[0],
        "side": "baseline",
        "outcome": {"outcome": "failed", "reason": "timeout", "run_id": None, "score": None},
    }
    assert not db.checkpoint_bootstrap_side(opt_id, **kwargs, lease="old")
    assert not db.checkpoint_bootstrap_side(opt_id, **kwargs, lease="new", validate_lease=lambda: False)
    assert db.checkpoint_bootstrap_side(opt_id, **kwargs, lease="new")
    db.set_optimization_status(opt_id, "cancelled", mark_completed=True)
    row = db.get_optimization(opt_id)
    report = row["final_metrics"]["held_out"]
    assert (report["incomplete"], report["failed_side_count"], report["not_run_side_count"]) == (2, 1, 3)
    assert report["baseline_mean"] is None and report["candidate_mean"] is None
    assert report["decision_reason"] == "cancelled"
    listing = db.list_optimizations(project_id=data["project_id"])["optimizations"][0]
    assert "pairs" not in listing["final_metrics"]["held_out"]
    assert "holdout_snapshot" not in listing and "holdout_checkpoint" not in row


@pytest.mark.asyncio
async def test_insufficient_groups_finishes_without_job_through_each_entry(prompt_studio_dual_backend_db, monkeypatch):
    from tldw_Server_API.app.api.v1.schemas.prompt_studio_optimization_requests import (
        CompareStrategiesRequest,
        OptimizationSimpleCreateRequest,
    )

    _, db = prompt_studio_dual_backend_db
    data = seed(db)
    data["test_case_ids"] = data["test_case_ids"][:1]
    request = Request({"type": "http", "headers": []})
    user = {"user_id": "7", "is_admin": True}
    queued = []

    def queue(adapter, **kwargs):
        queued.append(kwargs["payload"]["optimizer_type"])
        return {"id": "iterative-job"}

    monkeypatch.setattr(PromptStudioJobsAdapter, "create_job", queue)
    assert not (await preview(db, data))["ready"]
    result = await launch(db, data, "not-ready")
    assert result["job_id"] is None and result["optimization"]["status"] == "completed"
    simple = await api.create_optimization_simple(
        payload=OptimizationSimpleCreateRequest(
            prompt_id=data["initial_prompt_id"],
            test_case_ids=data["test_case_ids"],
            strategy="bootstrap",
        ),
        request=request,
        db=db,
        user_context=user,
        _=True,
    )
    assert simple["held_out"]["decision_reason"] == "insufficient_groups"
    compare = await api.compare_strategies(
        request=CompareStrategiesRequest(
            prompt_id=data["initial_prompt_id"],
            test_case_ids=data["test_case_ids"],
            strategies=["bootstrap", "iterative"],
        ),
        http_request=request,
        db=db,
        user_context=user,
        _=True,
    )
    assert compare.data["job_ids"] == [None, "iterative-job"]
    assert queued == ["iterative"]
    for opt in (result["optimization"]["id"], simple["optimization_id"], compare.data["optimization_ids"][0]):
        report = db.get_optimization(opt)["final_metrics"]["held_out"]
        assert report["decision_reason"] == "insufficient_groups"
        assert report["recommended_prompt_id"] == data["initial_prompt_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,reason",
    [
        ("LLM quota exceeded", "quota_exhausted"),
        ("Prompt Studio job owner is unavailable", "access_revoked"),
        ("Private error payload", "execution_stopped"),
    ],
)
async def test_terminal_failure_retains_safe_reason_for_unattempted_sides(isolated_db, error, reason):
    data = seed(isolated_db)
    launch_result = await launch(isolated_db, data, "terminal")
    opt_id = launch_result["optimization"]["id"]
    row = isolated_db.set_optimization_status(opt_id, "failed", error_message=error, mark_completed=True)
    report = row["final_metrics"]["held_out"]
    assert report["decision_reason"] == reason
    assert {pair[side]["reason"] for pair in report["pairs"] for side in ("baseline", "candidate")} == {reason}
    assert report["recommended_prompt_id"] == data["initial_prompt_id"]


@pytest.mark.asyncio
async def test_paired_preview_rejects_incomplete_provenance_without_dispatch(prompt_studio_dual_backend_db):
    """A capture with no recorded task identity cannot safely participate in a new split."""
    _, db = prompt_studio_dual_backend_db
    data = seed(db)
    source = db.create_prompt_version(
        data["initial_prompt_id"],
        change_description="Import an older example",
        few_shot_examples=[{"source_case_id": data["test_case_ids"][0], "inputs": {"q": "0"}}],
    )
    data["initial_prompt_id"] = source["id"]
    with pytest.raises(HTTPException) as rejected:
        await preview(db, data)
    assert rejected.value.status_code == 422
    assert rejected.value.detail["code"] == "incomplete_training_provenance"
    assert db.list_optimizations(project_id=data["project_id"])["pagination"]["total"] == 0
