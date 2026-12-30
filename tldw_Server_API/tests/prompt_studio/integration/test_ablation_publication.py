"""No unverified, stopped or stale experiment can publish a replacement."""

from copy import deepcopy

import pytest

from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_optimization as api
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.comparison_scores import matches_checkpointed_report
from tldw_Server_API.tests.prompt_studio.integration.test_ablation_admission import ACTOR, selection
from tldw_Server_API.tests.prompt_studio.integration.test_ablation_worker import StudioRunner, experiment, process


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["cancelled", "cancel_at_commit", "access_revoked", "lease", "forged_result"])
async def test_last_grade_fence(prompt_studio_dual_backend_db, monkeypatch, stop):
    _, db = prompt_studio_dual_backend_db
    payload, oid, calls, p = await experiment(db, monkeypatch)
    valid = [True]
    finished = []

    async def finalize():
        finished.append(True)
        return stop == "cancelled"

    async def access(actor):
        if finished and stop == "access_revoked":
            raise ValueError("Prompt Studio project access is unavailable")

    async def before(result):
        if stop == "cancel_at_commit":
            db.set_optimization_status(oid, "cancelled", mark_completed=True)
        if stop == "lease":
            valid[0] = False
        if stop == "forged_result":
            result.update(optimized_prompt_id=p["rewrite_prompt_id"], final_score=0.25)

    run = process(
        db,
        payload,
        oid,
        validate=lambda: valid[0],
        before_finalize=finalize,
        before_completion=before,
        validate_holdout_access=access,
        manage_failure_status=stop != "lease",
    )
    if stop in ("access_revoked", "lease"):
        with pytest.raises(Exception, match="access|lease"):
            await run
    else:
        await run
    row = db.get_optimization(oid)
    held = row["final_metrics"]["held_out"]
    assert len(calls) == 8
    if stop == "forged_result":
        assert row["optimized_prompt_id"] == held["variants"]["rewrite_examples"]["prompt_id"]
        assert row["final_metrics"]["score"] == 1
    elif stop == "lease":
        assert row["status"] == "running" and row["optimized_prompt_id"] is None
        await process(db, payload, oid, 2)
        assert db.get_optimization(oid)["status"] == "completed" and len(calls) == 8
    else:
        assert held["recommended_prompt_id"] == p["initial_prompt_id"]
        assert held["decision_reason"] == ("access_revoked" if stop == "access_revoked" else "cancelled")
        assert held["complete_count"] == held["held_out_count"] == 2
        assert row["optimized_prompt_id"] in (None, p["initial_prompt_id"])


@pytest.mark.asyncio
async def test_recovery_requires_own_evidence(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    data = selection(db)
    payload, oid, _, p = await experiment(db, monkeypatch, data)
    await process(db, payload, oid)
    other, oid2, _, _ = await experiment(db, monkeypatch, data, "other")
    await process(db, other, oid2)
    state = db.get_bootstrap_state(oid)
    report = db.get_optimization(oid)["final_metrics"]["held_out"]

    def no_full_runs(*args, **kwargs):
        pytest.fail("Evidence checks must not load prompts and answer bodies")

    monkeypatch.setattr(db, "get_test_run", no_full_runs)
    assert matches_checkpointed_report(state, report, db=db)
    key = str(p["held_out_ids"][0])
    foreign = db.get_bootstrap_state(oid2)["sides"][key]["original"]["run_id"]
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.ablation_scores import ablation_report

    for invalid in ("provider", "missing", "foreign", "score", "role", "wrong_digest", "duplicate"):
        bad = deepcopy(state)
        cells = bad["sides"][key]
        expected = report
        if invalid == "provider":
            bad["provider_succeeded"] = False
        elif invalid == "missing":
            del cells["original"]
        elif invalid == "role":
            cells["unexpected"] = cells["original"]
        elif invalid == "duplicate":
            cells["original"]["run_id"] = cells["rewrite"]["run_id"]
        elif invalid == "wrong_digest":
            bad["preview_digest"] = "a" * 64
        else:
            if invalid == "foreign":
                cells["original"]["run_id"] = foreign
            else:
                cells["original"]["score"] = 0.7
            expected = ablation_report(bad["snapshot"], bad["sides"], bad["variant_ids"], reason=None)
        assert not matches_checkpointed_report(bad, expected, db=db), invalid


@pytest.mark.asyncio
async def test_late_cancelled_delivery_and_payload_drift(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    payload, oid, calls, p = await experiment(db, monkeypatch)
    changed = deepcopy(payload)
    changed["optimization_config"]["model_config"]["model"] = "new"
    with pytest.raises(ValueError, match="configuration"):
        await process(db, changed, oid, manage_failure_status=False)
    assert db.get_optimization(oid)["optimization_config"] == payload["optimization_config"]
    db.set_optimization_status(oid, "cancelled", mark_completed=True)
    await process(db, payload, oid, 2)
    assert not calls


@pytest.mark.asyncio
async def test_all_inference_failed(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    payload, oid, _, p = await experiment(db, monkeypatch)

    def offline(self, **kwargs):
        raise TimeoutError("secret")

    monkeypatch.setattr(StudioRunner, "_call_adapter", offline)
    with pytest.raises(ValueError, match="No successful inference"):
        await process(db, payload, oid)
    row = db.get_optimization(oid)
    held = row["final_metrics"]["held_out"]
    assert row["status"] == "failed" and held["recommended_prompt_id"] == p["initial_prompt_id"]
    assert all(v["failed"] == 2 for v in held["variants"].values())
    assert db.get_bootstrap_state(oid)["provider_succeeded"] is False


@pytest.mark.asyncio
async def test_stale_signature_and_history(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    data = selection(db, structured=True)
    sig = db.get_signature(db.get_prompt(data["initial_prompt_id"])["signature_id"])
    payload, oid, calls, p = await experiment(db, monkeypatch, data)

    async def change_signature(result):
        db.update_signature(sig["id"], {"output_schema": [{"name": "edited"}]})

    await process(db, payload, oid, before_completion=change_signature)
    held = db.get_optimization(oid)["final_metrics"]["held_out"]
    assert held["decision_reason"] == "source_changed" and held["recommended_prompt_id"] == data["initial_prompt_id"]
    detail = (await api.get_optimization(optimization_id=oid, db=db, user_context=ACTOR)).data.final_metrics["held_out"]
    assert not detail["variants"]["original"]["available"]
    assert detail["variants"]["original_examples"]["available"]
    assert "available" not in held["variants"]["original"]


@pytest.mark.asyncio
async def test_deleted_example_blocks_work(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    payload, oid, calls, p = await experiment(db, monkeypatch)
    db.delete_test_case(p["example_ids"][0])
    with pytest.raises(ValueError, match="not found|unavailable"):
        await process(db, payload, oid)
    assert not calls
    assert db.get_bootstrap_state(oid)["variant_ids"]["original_examples"] is None


@pytest.mark.asyncio
async def test_all_grades_failed_and_redelivered(isolated_db, monkeypatch):
    db = isolated_db
    payload, oid, calls, p = await experiment(db, monkeypatch)

    async def ungraded(self, **kwargs):
        await kwargs["on_provider_success"]()
        calls.append(kwargs["prompt_id"])
        return {"success": False, "grading_failed": True}

    monkeypatch.setattr(StudioRunner, "run_single_test", ungraded)

    async def interrupt(result):
        raise RuntimeError("precommit interruption")

    with pytest.raises(RuntimeError, match="interruption"):
        await process(db, payload, oid, before_completion=interrupt, manage_failure_status=False)
    await process(db, payload, oid, 2)
    row = db.get_optimization(oid)
    held = row["final_metrics"]["held_out"]
    assert len(calls) == 8 and row["status"] == "completed"
    assert held["complete_count"] == 0 and held["decision_reason"] == "incomplete_evidence"
    assert held["recommended_prompt_id"] == p["initial_prompt_id"]
    assert all(cell["reason"] == "grading_failed" for row in held["rows"] for cell in row["cells"].values())
    assert matches_checkpointed_report(db.get_bootstrap_state(oid), held, db=db)


@pytest.mark.asyncio
async def test_cancel_after_studio_completion(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    payload, oid, calls, p = await experiment(db, monkeypatch)
    await process(db, payload, oid)
    assert db.get_optimization(oid)["optimized_prompt_id"] != p["initial_prompt_id"]
    third = db.create_prompt_version(p["rewrite_prompt_id"], change_description="Continue editing")
    assert third["version_number"] == 3
    db.update_optimization(oid, {"status": "cancelled"}, expected_statuses=("completed",))
    row = db.get_optimization(oid)
    assert (
        row["optimized_prompt_id"]
        == row["final_metrics"]["held_out"]["recommended_prompt_id"]
        == p["initial_prompt_id"]
    )
    assert row["final_metrics"].get("score") is None
    assert row["improvement_percentage"] is None and not row["initial_metrics"]
    fourth = db.create_prompt_version(third["id"], change_description="Edit after cancellation")
    assert fourth["version_number"] == 4
    ids = db.get_bootstrap_state(oid)["variant_ids"]
    assert all(db.get_prompt(pid) for pid in ids.values())


@pytest.mark.asyncio
async def test_corrupt_checkpoint_rejects_ordinary_bootstrap(isolated_db, monkeypatch):
    db = isolated_db
    payload, oid, calls, p = await experiment(db, monkeypatch)
    with db.transaction() as conn:
        conn.execute("UPDATE prompt_studio_optimizations SET holdout_checkpoint = NULL WHERE id=?", (oid,))
    with pytest.raises(ValueError, match="checkpoint"):
        await process(db, payload, oid, manage_failure_status=False)
    assert not calls


@pytest.mark.asyncio
async def test_missing_checkpoint_at_publication(isolated_db, monkeypatch):
    """The checkpoint may disappear between the last grade and publication."""
    db = isolated_db
    payload, oid, _, _ = await experiment(db, monkeypatch)

    async def lose_checkpoint(result):
        monkeypatch.setattr(db, "get_bootstrap_state", lambda _: None)

    with pytest.raises(ValueError, match="checkpoint"):
        await process(db, payload, oid, before_completion=lose_checkpoint, manage_failure_status=False)
    assert db.get_optimization(oid)["status"] != "completed"


@pytest.mark.asyncio
async def test_missing_checkpoint_on_detail(isolated_db, monkeypatch):
    """Do not serve a historical recommendation without its evidence."""
    db = isolated_db
    payload, oid, _, _ = await experiment(db, monkeypatch)
    await process(db, payload, oid)
    monkeypatch.setattr(db, "get_bootstrap_state", lambda _: None)
    with pytest.raises(api.HTTPException) as error:
        await api.get_optimization(optimization_id=oid, db=db, user_context=ACTOR)
    assert error.value.status_code == 409
    assert error.value.detail == "Experiment evidence is unavailable"
