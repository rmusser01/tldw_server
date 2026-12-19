import asyncio
import json
import sqlite3

import httpx
import pytest

from tldw_Server_API.app.api.v1.endpoints import workflows as workflows_ep
from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.Security import egress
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


async def test_control_run_cancel_terminates_the_subprocess_off_the_event_loop(tmp_path, monkeypatch):
    """terminate_process sleeps a 5 s grace; on dev the cancel route ran it on the event loop (TASK-13920)."""
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-cancel-off-loop"
    _create_owned_run(db, run_id, [_log("a")], user_id="42")
    db.update_run_status(run_id, status="running")
    step_run_id = f"{run_id}:a"
    db.create_step_run(step_run_id=step_run_id, tenant_id="default", run_id=run_id, step_id="a", name="a",
                       step_type="process")
    db.update_step_subprocess(step_run_id=step_run_id, pid=4242, workdir=str(tmp_path))
    on_loop = []

    def _terminate(task, grace_ms=5000):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_loop.append(False)  # a worker thread: its grace's sleep does not stall the event loop
        else:
            on_loop.append(True)
        return True, True

    monkeypatch.setattr("tldw_Server_API.app.core.Workflows.subprocess_utils.terminate_process", _terminate)
    request = type("Req", (), {"headers": {}})()
    user = User(id=42, username="tester", email="t@e.com", is_active=True, is_admin=True, tenant_id="default")

    result = await workflows_ep.control_run(run_id=run_id, action="cancel", request=request, current_user=user, db=db)

    assert (result["result"], on_loop) == ("applied", [False])
    kills = [e["payload_json"] for e in db.get_events(run_id, types=["step_cancelled"])]
    assert kills == [{"step_run_id": step_run_id, "forced_kill": True}]


# A run of a locked or deactivated owner is cancelled at its next step boundary (TASK-15851).

_REAL_GET_ADAPTER = engine_mod.get_adapter


def _create_owned_run(db, run_id, steps, user_id="7", **definition):
    db.create_run(run_id=run_id, tenant_id="default", user_id=user_id, inputs={}, workflow_id=None, definition_version=1,
                  definition_snapshot={"name": run_id, "version": 1, "steps": steps, **definition})


def _log(step_id):
    return {"id": step_id, "type": "log", "config": {"message": step_id}}


def _block_from_step(db, run_id, n):
    """Blocked once the run has n step runs, i.e. at the attempt of step n."""
    return lambda: frozenset({7}) if len(db.list_step_runs(run_id=run_id)) >= n else frozenset()


def _traced_step(step_id):
    return {"id": step_id, "type": "traced", "config": {}}


async def _traced(_config, context):
    """Leaves an ``adapter_ran`` event in the store whenever it runs."""
    context["append_event"]("adapter_ran", {})
    return {"ran": True}


def _traced_adapters(step_type):
    return _traced if step_type == "traced" else _REAL_GET_ADAPTER(step_type)


def _ran(db, run_id):
    """How many times a traced adapter ran in the run."""
    return len(db.get_events(run_id, types=["adapter_ran"]))


def _outputs(row):
    return json.loads(row["outputs_json"] or "{}")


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
    _create_owned_run(db, run_id, [_log("a"), _traced_step("b")])
    monkeypatch.setattr(engine_mod, "get_adapter", _traced_adapters)
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", _block_from_step(db, run_id, 2))

    await WorkflowEngine(db).start_run(run_id, RunMode.SYNC)

    run = db.get_run(run_id)
    assert (run.status, run.status_reason) == ("cancelled", "owner_blocked")  # not failed/invariant_violation
    rows = db.list_step_runs(run_id=run_id)
    assert [(r["step_id"], r["status"]) for r in rows] == [("a", "succeeded"), ("b", "cancelled")]
    # the attempt that detects the block does not call step 2's adapter: no trace, no adapter outputs on its row
    assert (_ran(db, run_id), _outputs(rows[1])) == (0, {"__status__": "cancelled"})
    acks = db.get_events(run_id, types=["cancel_acknowledged"])
    assert acks[0]["payload_json"]["reason"] == "owner_blocked"  # a later ack may carry the default reason (Known limits)


async def test_run_blocked_at_a_middle_step_never_starts_the_next(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-blocked-middle-step"
    _create_owned_run(db, run_id, [_log("a"), _traced_step("b"), _traced_step("c")])
    monkeypatch.setattr(engine_mod, "get_adapter", _traced_adapters)
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", _block_from_step(db, run_id, 2))

    await WorkflowEngine(db).start_run(run_id, RunMode.SYNC)

    rows = db.list_step_runs(run_id=run_id)
    assert [(r["step_id"], r["status"]) for r in rows] == [("a", "succeeded"), ("b", "cancelled")]  # no row for c
    assert (_ran(db, run_id), _outputs(rows[1])) == (0, {"__status__": "cancelled"})
    run = db.get_run(run_id)
    assert (run.status, run.status_reason) == ("cancelled", "owner_blocked")


async def test_a_retrying_step_of_a_blocked_owner_is_not_called_again(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-blocked-retrying-step"
    _create_owned_run(db, run_id, [{"id": "s", "type": "flaky", "retry": 2, "config": {}}])

    async def _fails_retriably(_config, context):
        context["append_event"]("adapter_ran", {})
        raise RuntimeError("provider_unavailable")

    monkeypatch.setattr(engine_mod, "get_adapter", lambda _step_type: _fails_retriably)
    # Blocked once the adapter has run once: the second attempt detects it.
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({7}) if _ran(db, run_id) else frozenset())

    await WorkflowEngine(db).start_run(run_id, RunMode.SYNC)

    assert _ran(db, run_id) == 1  # no call after the cancel
    assert [r["status"] for r in db.list_step_runs(run_id=run_id)] == ["cancelled"]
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
    assert "running" not in [r["status"] for r in db.list_step_runs(run_id=run_id)]


async def test_user_cancel_during_a_middle_step_leaves_no_step_row_running(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-user-cancel-middle-step"
    _create_owned_run(db, run_id, [{"id": "a", "type": "cancels", "config": {}}, _traced_step("b")])
    engine = WorkflowEngine(db)

    async def _cancels_then_returns(_config, _context):
        engine.cancel(run_id)
        return {"ok": True}

    monkeypatch.setattr(
        engine_mod, "get_adapter", lambda step_type: _cancels_then_returns if step_type == "cancels" else _traced_adapters(step_type)
    )

    await engine.start_run(run_id, RunMode.SYNC)

    # b's row is created running and the top-of-step check stops the run: the guard's sweep completes it
    rows = db.list_step_runs(run_id=run_id)
    assert [(r["step_id"], r["status"]) for r in rows] == [("a", "succeeded"), ("b", "cancelled")] and _ran(db, run_id) == 0
    run = db.get_run(run_id)
    assert (run.status, run.status_reason) == ("cancelled", "cancelled_by_user")


@pytest.mark.parametrize("retry", [0, 2])
@pytest.mark.parametrize("resumed", [False, True])
async def test_user_cancel_then_a_raising_step_ends_cancelled(tmp_path, monkeypatch, resumed, retry):
    """The step in flight raises after an API cancel, e.g. its killed subprocess (TASK-13922)."""
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = f"run-user-cancel-raising-{resumed}-{retry}"
    _create_owned_run(db, run_id, [{"id": "s", "type": "cancels", "retry": retry, "config": {}}])
    engine = WorkflowEngine(db)

    async def _cancels_then_raises(_config, _context):
        engine.cancel(run_id)
        raise RuntimeError("download_failed: exit -15")

    monkeypatch.setattr(engine_mod, "get_adapter", lambda _step_type: _cancels_then_raises)
    if resumed:
        db.update_run_status(run_id, status="waiting_human")  # as the approve route leaves it
        await engine.continue_run(run_id, after_step_id="", next_step_id="s")
    else:
        await engine.start_run(run_id, RunMode.SYNC)

    run = db.get_run(run_id)
    assert (run.status, run.status_reason) == ("cancelled", "cancelled_by_user")  # was failed/invariant_violation
    assert db.get_events(run_id, types=["run_failed", "transition_rejected"]) == []


_PAUSES_THEN_TRACED = [{"id": "a", "type": "pauses", "config": {}}, _traced_step("b")]


def _pausing_adapters(engine, run_id):
    """Step type ``pauses`` pauses the run; ``traced`` and the real types as ``_traced_adapters``."""
    async def _pauses(_config, _context):
        engine.pause(run_id)
        return {}

    return lambda step_type: _pauses if step_type == "pauses" else _traced_adapters(step_type)


async def _cancel_once_b_waits(engine, db, run_id, running):
    """Run the coroutine ``running`` until step b waits paused, cancel as the user, await the end; the cancel's result."""
    task = asyncio.create_task(running)

    async def _until_step_b_waits():
        # Nothing between b's row and its attempt's _wait_if_paused awaits: once the row exists the run waits there.
        while len(db.list_step_runs(run_id=run_id)) < 2:
            await asyncio.sleep(0.01)

    await asyncio.wait_for(_until_step_b_waits(), timeout=10)
    cancelled = engine.cancel(run_id)
    await asyncio.wait_for(task, timeout=10)
    return cancelled


async def test_user_cancel_while_paused_starts_no_further_step(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-user-cancel-while-paused"
    _create_owned_run(db, run_id, _PAUSES_THEN_TRACED)
    engine = WorkflowEngine(db)
    monkeypatch.setattr(engine_mod, "get_adapter", _pausing_adapters(engine, run_id))

    cancelled = await _cancel_once_b_waits(engine, db, run_id, engine.start_run(run_id, RunMode.SYNC))

    rows = db.list_step_runs(run_id=run_id)
    assert [(r["step_id"], r["status"]) for r in rows] == [("a", "succeeded"), ("b", "cancelled")] and _ran(db, run_id) == 0
    run = db.get_run(run_id)
    assert (cancelled, run.status, run.status_reason) == ("applied", "cancelled", "cancelled_by_user")


# A cancelled run's completion webhook: the same from both entry points, and none for an owner_blocked cancel.

_HOOK = {"on_completion_webhook": {"url": "https://example.test/hook", "include_outputs": False}}


def _completion_webhooks(monkeypatch):
    """The ``run.status`` of every completion webhook posted; the egress policy lets the test host through."""
    sent = []

    def _receive(request):
        sent.append(json.loads(request.content)["run"]["status"])
        return httpx.Response(200)

    monkeypatch.setattr(
        http_client, "create_client", lambda **kwargs: httpx.Client(transport=httpx.MockTransport(_receive), **kwargs)
    )
    monkeypatch.setattr(egress, "is_url_allowed", lambda _url: True)
    return sent


async def test_user_cancel_of_a_paused_run_from_start_run_sends_one_cancelled_webhook(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-user-cancel-webhook-start"
    _create_owned_run(db, run_id, _PAUSES_THEN_TRACED, **_HOOK)
    engine = WorkflowEngine(db)
    monkeypatch.setattr(engine_mod, "get_adapter", _pausing_adapters(engine, run_id))
    sent = _completion_webhooks(monkeypatch)

    assert await _cancel_once_b_waits(engine, db, run_id, engine.start_run(run_id, RunMode.SYNC)) == "applied"

    run = db.get_run(run_id)
    assert (run.status, run.status_reason, sent) == ("cancelled", "cancelled_by_user", ["cancelled"])  # was none


async def test_user_cancel_of_a_paused_run_from_continue_run_sends_one_cancelled_webhook(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-user-cancel-webhook-continue"
    _create_owned_run(db, run_id, _PAUSES_THEN_TRACED, **_HOOK)
    db.update_run_status(run_id, status="waiting_human")
    engine = WorkflowEngine(db)
    monkeypatch.setattr(engine_mod, "get_adapter", _pausing_adapters(engine, run_id))
    sent = _completion_webhooks(monkeypatch)

    resumed = engine.continue_run(run_id, after_step_id="", next_step_id="a")
    assert await _cancel_once_b_waits(engine, db, run_id, resumed) == "applied"

    run = db.get_run(run_id)
    assert (run.status, run.status_reason, sent) == ("cancelled", "cancelled_by_user", ["cancelled"])


async def test_an_owner_blocked_cancel_at_the_top_of_a_step_sends_no_webhook(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-blocked-webhook-top-of-step"
    _create_owned_run(db, run_id, [{"id": "a", "type": "blocks", "config": {}}, _traced_step("b")], **_HOOK)
    engine = WorkflowEngine(db)

    async def _owner_blocked_meanwhile(_config, _context):
        engine.cancel(run_id, reason=blocked_owners.OWNER_BLOCKED_REASON)  # b's top-of-step check stops the run
        return {"ok": True}

    monkeypatch.setattr(
        engine_mod, "get_adapter", lambda t: _owner_blocked_meanwhile if t == "blocks" else _traced_adapters(t)
    )
    sent = _completion_webhooks(monkeypatch)

    await engine.start_run(run_id, RunMode.SYNC)

    run = db.get_run(run_id)
    assert (run.status, run.status_reason, sent, _ran(db, run_id)) == ("cancelled", "owner_blocked", [], 0)  # was sent


async def test_an_owner_blocked_cancel_during_a_step_from_start_run_sends_no_webhook(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-blocked-webhook-start"
    _create_owned_run(db, run_id, [_log("a"), _traced_step("b")], **_HOOK)
    monkeypatch.setattr(engine_mod, "get_adapter", _traced_adapters)
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", _block_from_step(db, run_id, 2))
    sent = _completion_webhooks(monkeypatch)

    await WorkflowEngine(db).start_run(run_id, RunMode.SYNC)

    run = db.get_run(run_id)
    assert (run.status, run.status_reason, sent, _ran(db, run_id)) == ("cancelled", "owner_blocked", [], 0)


async def test_an_owner_blocked_cancel_during_a_step_from_continue_run_sends_no_webhook(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-blocked-webhook-continue"
    _create_owned_run(db, run_id, [_log("a"), _traced_step("b")], **_HOOK)
    db.update_run_status(run_id, status="waiting_human")
    monkeypatch.setattr(engine_mod, "get_adapter", _traced_adapters)
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", _block_from_step(db, run_id, 2))
    sent = _completion_webhooks(monkeypatch)

    await WorkflowEngine(db).continue_run(run_id, after_step_id="", next_step_id="a")

    run = db.get_run(run_id)
    assert (run.status, run.status_reason, sent, _ran(db, run_id)) == ("cancelled", "owner_blocked", [], 0)  # was sent


def _blocked_once_the_adapter_ran(db, run_id):
    """Blocked from the moment a traced adapter has run: no step boundary follows the run's only step."""
    return lambda: frozenset({7}) if _ran(db, run_id) else frozenset()


async def test_a_run_that_succeeds_while_its_owner_is_blocked_sends_no_webhook(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-succeeds-while-blocked"
    _create_owned_run(db, run_id, [_traced_step("only")], **_HOOK)
    monkeypatch.setattr(engine_mod, "get_adapter", _traced_adapters)
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", _blocked_once_the_adapter_ran(db, run_id))
    sent = _completion_webhooks(monkeypatch)

    await WorkflowEngine(db).start_run(run_id, RunMode.SYNC)

    assert (db.get_run(run_id).status, sent, _ran(db, run_id)) == ("succeeded", [], 1)  # was ["succeeded"]


async def test_a_run_whose_step_fails_while_its_owner_is_blocked_sends_no_webhook(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-fails-while-blocked"
    _create_owned_run(db, run_id, [{"id": "only", "type": "breaks", "retry": 0, "config": {}}], **_HOOK)

    async def _fails(_config, context):
        context["append_event"]("adapter_ran", {})
        raise RuntimeError("boom")

    monkeypatch.setattr(engine_mod, "get_adapter", lambda _step_type: _fails)
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", _blocked_once_the_adapter_ran(db, run_id))
    sent = _completion_webhooks(monkeypatch)

    await WorkflowEngine(db).start_run(run_id, RunMode.SYNC)

    assert (db.get_run(run_id).status, sent, _ran(db, run_id)) == ("failed", [], 1)  # was ["failed"]


async def test_a_run_of_an_unblocked_owner_still_sends_its_succeeded_webhook(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-succeeds-unblocked"
    _create_owned_run(db, run_id, [_traced_step("only")], **_HOOK)
    monkeypatch.setattr(engine_mod, "get_adapter", _traced_adapters)
    monkeypatch.setattr(blocked_owners, "blocked_owner_ids", lambda: frozenset({8}))  # another user is blocked
    sent = _completion_webhooks(monkeypatch)

    await WorkflowEngine(db).start_run(run_id, RunMode.SYNC)

    assert (db.get_run(run_id).status, sent) == ("succeeded", ["succeeded"])


async def test_a_cancelled_run_whose_cancel_flag_is_unset_starts_no_further_step(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-cancelled-flag-unset"
    _create_owned_run(db, run_id, [{"id": "a", "type": "unflagged", "config": {}}, _traced_step("b")])

    async def _cancelled_without_its_flag(_config, _context):
        # what cancel() leaves when its status write succeeds and its set_cancel_requested fails
        db.update_run_status(run_id, status="cancelled", status_reason="cancelled_by_user")
        return {"ok": True}

    monkeypatch.setattr(
        engine_mod, "get_adapter", lambda t: _cancelled_without_its_flag if t == "unflagged" else _traced_adapters(t)
    )

    await WorkflowEngine(db).start_run(run_id, RunMode.SYNC)

    assert (_ran(db, run_id), db.is_cancel_requested(run_id), db.get_run(run_id).status) == (0, True, "cancelled")


def test_a_failed_sweep_does_not_undo_a_cancel(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-sweep-fails"
    _create_owned_run(db, run_id, [_log("a")])

    def _locked(**_kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(db, "cancel_running_step_runs", _locked)
    messages = []
    sink_id = engine_mod.logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        result = WorkflowEngine(db).cancel(run_id)
    finally:
        engine_mod.logger.remove(sink_id)

    run = db.get_run(run_id)
    assert (result, run.status, db.is_cancel_requested(run_id)) == ("applied", "cancelled", True)
    acks = db.get_events(run_id, types=["cancel_acknowledged"])
    assert [a["payload_json"]["reason"] for a in acks] == ["cancelled_by_user"]
    assert any(run_id in m and "OperationalError" in m for m in messages)


def test_cancel_terminates_the_subprocess_of_a_running_step(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-cancel-subprocess"
    _create_owned_run(db, run_id, [_log("a")])
    db.update_run_status(run_id, status="running")
    step_run_id = f"{run_id}:a"
    db.create_step_run(step_run_id=step_run_id, tenant_id="default", run_id=run_id, step_id="a", name="a",
                       step_type="process")
    db.update_step_subprocess(step_run_id=step_run_id, pid=4242, workdir=str(tmp_path))
    terminated = []

    def _terminate(task, grace_ms=5000):
        terminated.append(task.pid)
        return True, True

    monkeypatch.setattr("tldw_Server_API.app.core.Workflows.subprocess_utils.terminate_process", _terminate)

    assert WorkflowEngine(db).cancel(run_id) == "applied"

    assert terminated == [4242]  # found although the cancel's sweep has completed the step row
    kills = [e["payload_json"] for e in db.get_events(run_id, types=["step_cancelled"])]
    assert kills == [{"step_run_id": step_run_id, "forced_kill": True}]
    assert [r["status"] for r in db.list_step_runs(run_id=run_id)] == ["cancelled"]


def test_a_failed_subprocess_lookup_does_not_stop_a_cancel(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    run_id = "run-cancel-lookup-fails"
    _create_owned_run(db, run_id, [_log("a")])
    db.update_run_status(run_id, status="running")

    def _locked(_run_id):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(db, "find_running_subprocesses_for_run", _locked)

    result = WorkflowEngine(db).cancel(run_id)

    run = db.get_run(run_id)
    assert (result, run.status, db.is_cancel_requested(run_id)) == ("applied", "cancelled", True)
