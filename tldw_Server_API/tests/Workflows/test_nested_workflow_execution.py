"""Nested workflow contracts through the installed engine and a real workflow database."""

import asyncio
import json
from threading import Event
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.Workflows.adapters.control.orchestration import run_workflow_call_adapter
from tldw_Server_API.app.core.Workflows.engine import RunMode, WorkflowEngine

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture
def db(workflows_dual_backend_db):
    _, store = workflows_dual_backend_db
    try:
        yield store
    finally:
        store.close()


def _child(db, *, owner="42", tenant="org", active=True, step=None):
    definition = {
        "name": "Child",
        "version": 7,
        "steps": [step or {"id": "render", "type": "prompt", "config": {"template": "{{ inputs.msg }}"}}],
    }
    child_id = db.create_definition(tenant, "Child", 7, owner, "private", None, [], definition, is_active=active)
    return child_id, definition


def _parent(db, child_id, *, wait=True, retry=0):
    run_id = str(uuid4())
    db.create_run(
        run_id=run_id,
        tenant_id="org",
        user_id="42",
        inputs={"message": "welcome"},
        definition_snapshot={
            "steps": [
                {
                    "id": "invoke",
                    "type": "workflow_call",
                    "retry": retry,
                    "config": {
                        "workflow_id": str(child_id),
                        "inputs": {"msg": "{{ inputs.message }}"},
                        "wait": wait,
                    },
                }
            ]
        },
    )
    return run_id


def _context(db, run_id):
    return {
        "run_id": run_id,
        "step_run_id": f"{run_id}:invoke:1",
        "workflow_db": db,
        "user_id": "ignored",
        "tenant_id": "ignored",
        "is_cancelled": lambda: db.is_cancel_requested(run_id),
    }


@pytest.mark.parametrize("wait", [True, False])
async def test_child_uses_saved_version_and_persisted_parent_owner(db, wait, monkeypatch):
    child_id, definition = _child(db)
    parent_id = _parent(db, child_id, wait=wait)
    # Wait for the actual scheduler thread to finish before closing its database.
    finished = Event()
    start = WorkflowEngine.start_run

    async def observe_start(self, run_id, *args, **kwargs):
        try:
            await start(self, run_id, *args, **kwargs)
        finally:
            if run_id != parent_id:
                finished.set()

    monkeypatch.setattr(WorkflowEngine, "start_run", observe_start)
    await WorkflowEngine(db).start_run(parent_id, RunMode.SYNC)
    parent = db.get_run(parent_id)
    assert parent.status == "succeeded"
    result = json.loads(parent.outputs_json)
    assert result.get("status") == ("succeeded" if wait else "submitted")
    assert await asyncio.to_thread(finished.wait, 5)
    child = db.get_run(result["run_id"])
    assert child.status == "succeeded"
    assert (child.user_id, child.tenant_id) == ("42", "org")
    assert (child.workflow_id, child.definition_version) == (child_id, 7)
    assert json.loads(child.definition_snapshot_json) == definition
    assert json.loads(child.inputs_json) == {"msg": "welcome"}
    assert json.loads(child.outputs_json) == {"text": "welcome"}
    if wait:
        assert result["outputs"] == result["result"] == {"text": "welcome"}
    else:
        assert result["async"] is True


@pytest.mark.parametrize("kwargs", [{"owner": "7"}, {"tenant": "other"}, {"active": False}, None])
async def test_inaccessible_definition_is_indistinguishable_from_missing(db, kwargs):
    child_id = _child(db, **kwargs)[0] if kwargs else 98765
    parent_id = _parent(db, child_id)
    await WorkflowEngine(db).start_run(parent_id)
    parent = db.get_run(parent_id)
    assert (parent.status, parent.error) == ("failed", f"workflow_not_found: {child_id}")
    assert not db.list_runs(tenant_id="org", workflow_id=child_id)


async def test_child_failure_fails_parent_without_duplicate_on_retry(db):
    child_id, _ = _child(db, step={"type": "missing_adapter", "id": "invalid"})
    parent_id = _parent(db, child_id, retry=1)
    await WorkflowEngine(db).start_run(parent_id)
    parent = db.get_run(parent_id)
    assert (parent.status, parent.error) == ("failed", "workflow_failed")
    (child,) = db.list_runs(tenant_id="org", workflow_id=child_id)
    assert child.status == "failed"


@pytest.mark.parametrize("stop", ["task", "parent", "timeout"])
async def test_interrupted_call_cancels_child_and_reconciles_steps(db, stop):
    child_id, _ = _child(db, step={"id": "long", "type": "delay", "config": {"milliseconds": 60000}})
    parent_id = _parent(db, child_id)
    context = _context(db, parent_id)
    config = {"workflow_id": str(child_id), "timeout_seconds": 1 if stop == "timeout" else 10}
    task = asyncio.create_task(run_workflow_call_adapter(config, context))
    async with asyncio.timeout(3):
        while not task.done():
            children = db.list_runs(tenant_id="org", workflow_id=child_id)
            if children and db.list_step_runs(run_id=children[0].run_id):
                break
            await asyncio.sleep(0.01)
    if stop == "task":
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    elif stop == "parent":
        WorkflowEngine(db).cancel(parent_id)
        async with asyncio.timeout(2):
            assert (await task)["__status__"] == "cancelled"
    else:
        result = await task
        assert result["error"] == "workflow_timeout"
        assert await run_workflow_call_adapter(config, context) == result
    (child,) = db.list_runs(tenant_id="org", workflow_id=child_id)
    assert child.status == "cancelled" and child.ended_at
    (step,) = db.list_step_runs(run_id=child.run_id)
    assert step["status"] == "cancelled"


async def test_rejected_submission_is_cancelled_and_never_replayed(db, monkeypatch):
    child_id, _ = _child(db)
    parent_id = _parent(db, child_id)
    submissions = []

    def reject(self, run_id, mode):
        submissions.append(run_id)
        raise RuntimeError("backend details")

    monkeypatch.setattr(WorkflowEngine, "submit", reject)
    config = {"workflow_id": str(child_id), "wait": False}
    for _ in range(2):
        result = await run_workflow_call_adapter(config, _context(db, parent_id))
        assert result["error"] == "workflow_call_error"
    (child,) = db.list_runs(tenant_id="org", workflow_id=child_id)
    assert submissions == [child.run_id]
    assert child.status == "cancelled"


async def test_nested_call_rejects_indirect_recursion(db):
    child_id, _ = _child(db)
    parent_id = str(uuid4())
    db.create_run(
        parent_id,
        "org",
        "42",
        {},
        metadata={"workflow_ancestors": [child_id]},
    )
    result = await run_workflow_call_adapter({"workflow_id": str(child_id)}, _context(db, parent_id))
    assert result["error"] == "workflow_call_cycle"
    assert not db.list_runs(tenant_id="org", workflow_id=child_id)


async def test_child_observes_persisted_cancellation_before_task_teardown(db, monkeypatch):
    child_id, _ = _child(db)
    parent_id = _parent(db, child_id)
    started = asyncio.Event()
    observed = []

    async def slow_start(self, run_id, mode):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            observed.append(self.db.is_cancel_requested(run_id))

    monkeypatch.setattr(WorkflowEngine, "start_run", slow_start)
    call = asyncio.create_task(run_workflow_call_adapter({"workflow_id": str(child_id)}, _context(db, parent_id)))
    async with asyncio.timeout(2):
        await started.wait()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert observed == [True]


async def test_resumed_call_retains_parent_owner_and_mapped_inputs(db):
    child_id, _ = _child(db)
    parent_id = _parent(db, child_id)
    db.update_run_status(parent_id, status="waiting_human")
    await WorkflowEngine(db).continue_run(parent_id, after_step_id="", next_step_id="invoke")
    parent = db.get_run(parent_id)
    assert parent.status == "succeeded"
    result = json.loads(parent.outputs_json)
    child = db.get_run(result["run_id"])
    assert (child.user_id, child.tenant_id) == ("42", "org")
    assert result["outputs"] == {"text": "welcome"}


async def test_child_first_use_keeps_in_memory_workflow_store():
    from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase

    store = WorkflowsDatabase(":memory:")
    try:
        child_id, _ = _child(store)
        parent_id = _parent(store, child_id)
        await WorkflowEngine(store).start_run(parent_id)
        parent = store.get_run(parent_id)
        assert parent.status == "succeeded"
        assert json.loads(parent.outputs_json)["outputs"] == {"text": "welcome"}
    finally:
        store.close()
