import asyncio

import pytest

from tldw_Server_API.app.api.v1.endpoints import workflows as workflows_ep
from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.Workflows import engine as engine_mod
from tldw_Server_API.app.core.Workflows.engine import RunMode, WorkflowEngine


pytestmark = pytest.mark.unit


def _create_run(db: WorkflowsDatabase, run_id: str) -> None:
    db.create_run(
        run_id=run_id,
        tenant_id="default",
        user_id="user",
        inputs={},
        workflow_id=None,
        definition_version=1,
        definition_snapshot={"name": "cancel-idempotent", "version": 1, "steps": []},
    )


def test_duplicate_cancel_request_is_already_applied(tmp_path):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-idem-cancel"
    _create_run(db, run_id)

    engine = WorkflowEngine(db)
    first = engine.cancel(run_id)
    second = engine.cancel(run_id)

    assert first == "applied"
    assert second == "already_applied"


def test_cancel_records_acknowledged_event_once(tmp_path):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-cancel-ack"
    _create_run(db, run_id)

    engine = WorkflowEngine(db)
    first = engine.cancel(run_id)
    second = engine.cancel(run_id)

    assert first == "applied"
    assert second == "already_applied"
    ack_events = db.get_events(run_id, types=["cancel_acknowledged"])
    assert len(ack_events) == 1
    payload = ack_events[0].get("payload_json") or ack_events[0].get("payload") or {}
    assert payload.get("reason") == "cancelled_by_user"


def test_duplicate_pause_resume_requests_are_already_applied(tmp_path):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-idem-pause-resume"
    _create_run(db, run_id)
    engine = WorkflowEngine(db)

    first_pause = engine.pause(run_id)
    second_pause = engine.pause(run_id)
    first_resume = engine.resume(run_id)
    second_resume = engine.resume(run_id)

    assert first_pause == "applied"
    assert second_pause == "already_applied"
    assert first_resume == "applied"
    assert second_resume == "already_applied"


def test_pause_rejects_terminal_run_without_mutating_status(tmp_path):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-pause-terminal"
    _create_run(db, run_id)
    db.update_run_status(run_id, status="succeeded")

    engine = WorkflowEngine(db)
    result = engine.pause(run_id)

    run = db.get_run(run_id)
    assert result == "invalid_state"
    assert run is not None
    assert run.status == "succeeded"
    assert db.get_events(run_id, types=["run_paused"]) == []


def test_resume_requires_paused_status_without_mutating_run(tmp_path):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-resume-invalid"
    _create_run(db, run_id)
    db.update_run_status(run_id, status="waiting_human", status_reason="awaiting_review")

    engine = WorkflowEngine(db)
    result = engine.resume(run_id)

    run = db.get_run(run_id)
    assert result == "invalid_state"
    assert run is not None
    assert run.status == "waiting_human"
    assert db.get_events(run_id, types=["run_resumed"]) == []


def test_cancel_rejects_terminal_run_without_mutating_status(tmp_path):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-cancel-terminal"
    _create_run(db, run_id)
    db.update_run_status(run_id, status="succeeded")

    engine = WorkflowEngine(db)
    result = engine.cancel(run_id)

    run = db.get_run(run_id)
    assert result == "invalid_state"
    assert run is not None
    assert run.status == "succeeded"
    assert db.get_events(run_id, types=["run_cancelled"]) == []


@pytest.mark.asyncio
async def test_control_run_cancel_duplicate_returns_already_applied(tmp_path):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-idem-control-cancel"
    _create_run(db, run_id)
    # Route checks owner-or-admin and tenant.
    db._conn.execute("UPDATE workflow_runs SET user_id = ? WHERE run_id = ?", ("42", run_id))
    db._conn.commit()

    request = type("Req", (), {"headers": {}})()
    user = User(id=42, username="tester", email="t@e.com", is_active=True, is_admin=True, tenant_id="default")

    first = await workflows_ep.control_run(run_id=run_id, action="cancel", request=request, current_user=user, db=db)
    second = await workflows_ep.control_run(run_id=run_id, action="cancel", request=request, current_user=user, db=db)

    assert first.get("ok") is True
    assert second.get("ok") is True
    assert first.get("result") == "applied"
    assert second.get("result") == "already_applied"


# A run of a locked or deactivated owner is cancelled at its next step boundary (TASK-15701).

_REAL_GET_ADAPTER = engine_mod.get_adapter


def _create_owned_run(db, run_id, steps, user_id="7"):
    db.create_run(run_id=run_id, tenant_id="default", user_id=user_id, inputs={}, workflow_id=None,
                  definition_version=1, definition_snapshot={"name": run_id, "version": 1, "steps": steps})


def _log(step_id):
    return {"id": step_id, "type": "log", "config": {"message": step_id}}


def _block_from_step(db, run_id, n):
    """Blocked once the run has n step runs, i.e. at the attempt of step n."""
    return lambda: frozenset({7}) if len(db.list_step_runs(run_id=run_id)) >= n else frozenset()


async def _must_not_run(_config, _context):
    raise AssertionError("a step of a cancelled run ran")


async def test_queued_run_of_a_blocked_owner_never_starts_a_step(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-blocked-queued"
    _create_owned_run(db, run_id, [_log("a")])
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({7}))

    await WorkflowEngine(db).start_run(run_id, RunMode.SYNC)

    run = db.get_run(run_id)
    assert (run.status, run.status_reason) == ("cancelled", "owner_blocked") and db.list_step_runs(run_id=run_id) == []


async def test_run_blocked_at_its_last_step_ends_cancelled_owner_blocked(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-blocked-last-step"
    _create_owned_run(db, run_id, [_log("a"), _log("b")])
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", _block_from_step(db, run_id, 2))

    await WorkflowEngine(db).start_run(run_id, RunMode.SYNC)

    run = db.get_run(run_id)
    assert (run.status, run.status_reason) == ("cancelled", "owner_blocked")  # not failed/invariant_violation
    rows = db.list_step_runs(run_id=run_id)
    assert len(rows) == 2 and "running" not in [r["status"] for r in rows]  # step 2's adapter ran once
    acks = db.get_events(run_id, types=["cancel_acknowledged"])
    assert acks[0]["payload_json"]["reason"] == "owner_blocked"  # a later ack may carry the default reason (Known limits)


async def test_run_blocked_at_a_middle_step_never_starts_the_next(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-blocked-middle-step"
    _create_owned_run(db, run_id, [_log("a"), _log("b"), {"id": "c", "type": "summarize", "config": {}}])
    monkeypatch.setattr(
        engine_mod, "get_adapter", lambda step_type: _must_not_run if step_type == "summarize" else _REAL_GET_ADAPTER(step_type)
    )
    # Blocked from step 2: step 2's adapter runs once, and step 3's row is created running before the top-of-step
    # check stops the run.
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", _block_from_step(db, run_id, 2))

    await WorkflowEngine(db).start_run(run_id, RunMode.SYNC)

    rows = db.list_step_runs(run_id=run_id)
    assert len(rows) == 3 and "running" not in [r["status"] for r in rows]
    # step 3's adapter never ran: an adapter call would have failed its row (the engine swallows the AssertionError)
    assert [r["status"] for r in rows if r["step_id"] == "c"] == ["cancelled"]
    run = db.get_run(run_id)
    assert (run.status, run.status_reason) == ("cancelled", "owner_blocked")


async def test_resumed_run_of_a_blocked_owner_never_starts_a_step(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-blocked-resumed"
    _create_owned_run(db, run_id, [_log("a")])
    db.update_run_status(run_id, status="waiting_human")  # as the approve route leaves it
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({7}))

    await WorkflowEngine(db).continue_run(run_id, after_step_id="", next_step_id="a")

    run = db.get_run(run_id)  # continue_run exits on a cancelled run before its first step
    assert (run.status, run.status_reason) == ("cancelled", "owner_blocked") and db.list_step_runs(run_id=run_id) == []


async def test_human_timeout_of_a_cancelled_run_appends_no_run_failed(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-human-timeout-cancelled"
    _create_owned_run(db, run_id, [{"id": "h", "type": "wait_for_human", "config": {}}])
    db.update_run_status(run_id, status="waiting_human")
    db.create_step_run(step_run_id=f"{run_id}:h", tenant_id="default", run_id=run_id, step_id="h", name="h",
                       step_type="wait_for_human", status="waiting_human")
    engine = WorkflowEngine(db)
    real = db.get_latest_step_run

    def _cancel_then_read(**kwargs):
        engine.cancel(run_id)  # lands after the timeout task's cancel check, before its status update
        return real(**kwargs)

    monkeypatch.setattr(db, "get_latest_step_run", _cancel_then_read)
    before = asyncio.all_tasks()
    engine._schedule_human_timeout(run_id, "h", 0.01, None)
    [timeout_task] = [t for t in asyncio.all_tasks() - before if t.get_coro().__name__ == "_timeout_task"]
    await timeout_task

    run = db.get_run(run_id)
    assert (run.status, run.status_reason) == ("cancelled", "cancelled_by_user")  # was failed/invariant_violation
    assert db.get_events(run_id, types=["run_failed"]) == []  # were two run_failed events


async def test_user_cancel_during_the_last_step_ends_cancelled(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-user-cancel-last-step"
    _create_owned_run(db, run_id, [{"id": "s", "type": "summarize", "config": {}}])
    engine = WorkflowEngine(db)

    async def _cancels_then_returns(_config, _context):
        engine.cancel(run_id)
        return {"ok": True}

    monkeypatch.setattr(engine_mod, "get_adapter", lambda _step_type: _cancels_then_returns)

    await engine.start_run(run_id, RunMode.SYNC)

    run = db.get_run(run_id)
    assert (run.status, run.status_reason) == ("cancelled", "cancelled_by_user")  # was failed/invariant_violation
