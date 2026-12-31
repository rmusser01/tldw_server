"""A step that repeats within one clock tick keeps one row per execution (TASK-18551).

Windows' clock advances about every 15.6 ms, so a loop of quick steps reads the same time more than
once. The step run ID is a primary key and the insert's error is swallowed, so a repeated ID silently
folded the later execution into the earlier row. Both step loops create IDs, so both are covered.
"""

import json
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management import Workflows_DB as workflows_db_module
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.Workflows import engine as engine_module
from tldw_Server_API.app.core.Workflows.adapters._common import resolve_artifacts_dir
from tldw_Server_API.app.core.Workflows.engine import RunMode, WorkflowEngine

pytestmark = pytest.mark.unit

_FROZEN_SECONDS = 1_800_000_000


def _freeze_clock(monkeypatch):
    """Give IDs and row timestamps one instant, so only the ID can order the rows."""
    monkeypatch.setattr(
        engine_module,
        "time",
        SimpleNamespace(
            time=lambda: float(_FROZEN_SECONDS),
            time_ns=lambda: _FROZEN_SECONDS * 10**9,
            monotonic=engine_module.time.monotonic,
            perf_counter=engine_module.time.perf_counter,
            sleep=engine_module.time.sleep,
        ),
    )
    monkeypatch.setattr(workflows_db_module, "_utcnow_iso", lambda: "2027-01-15T08:00:00+00:00")


def _create_run(db, step_ids):
    db.create_run(
        run_id="run",
        tenant_id="default",
        user_id="user",
        inputs={},
        workflow_id=None,
        definition_version=1,
        definition_snapshot={
            "name": "loop",
            "version": 1,
            "steps": [{"id": step_id, "type": "log", "config": {}} for step_id in step_ids],
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["start_run", "continue_run"])
async def test_repeated_steps_keep_a_row_per_execution_in_order(tmp_path, monkeypatch, entry):
    """Two steps loop twice. Their names sort against execution order, so the names cannot supply it."""
    executions = []

    async def loop_twice(config, context):
        executions.append(len(executions))
        last = executions[-1]
        return {"n": last, "__next__": "work" if last == 1 else "check" if last in (0, 2) else "_end"}

    monkeypatch.setattr(engine_module, "get_adapter", lambda _step_type: loop_twice)
    _freeze_clock(monkeypatch)
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    try:
        if entry == "start_run":
            _create_run(db, ["work", "check"])
            await WorkflowEngine(db).start_run("run", RunMode.SYNC)
        else:
            _create_run(db, ["approve", "work", "check"])
            db.update_run_status("run", status="waiting_human")
            await WorkflowEngine(db).continue_run("run", after_step_id="approve")

        rows = db.list_step_runs(run_id="run")
        assert executions == [0, 1, 2, 3]
        assert [row["step_id"] for row in rows] == ["work", "check", "work", "check"]
        assert [json.loads(row["outputs_json"])["n"] for row in rows] == executions
        latest = db.get_latest_step_run(run_id="run", step_id="work")
        assert latest["step_run_id"] == rows[2]["step_run_id"]
        assert db.get_last_completed_step_run(run_id="run")["step_run_id"] == rows[3]["step_run_id"]
    finally:
        db.close()


def test_last_failed_step_is_the_latest_execution(tmp_path, monkeypatch):
    _freeze_clock(monkeypatch)
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    try:
        _create_run(db, ["work", "check"])
        for step_id in ("work", "check"):
            step_run_id = engine_module._new_step_run_id("run", step_id)
            db.create_step_run(
                step_run_id=step_run_id, tenant_id="default", run_id="run", step_id=step_id, name=step_id, step_type="log"
            )
            db.complete_step_run(step_run_id=step_run_id, status="failed", error="refused")
        assert db.get_last_failed_step_id("run") == "check"
    finally:
        db.close()


def test_step_that_ended_as_the_next_began_is_its_predecessor(tmp_path, monkeypatch):
    """The orphan reaper resumes after this row, so missing it would repeat a finished step."""
    _freeze_clock(monkeypatch)
    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    try:
        _create_run(db, ["first", "second", "interrupted"])
        ids = {}
        for step_id in ("first", "second", "interrupted"):
            ids[step_id] = engine_module._new_step_run_id("run", step_id)
            db.create_step_run(
                step_run_id=ids[step_id], tenant_id="default", run_id="run", step_id=step_id, name=step_id, step_type="log"
            )
            if step_id != "interrupted":
                db.complete_step_run(step_run_id=ids[step_id], status="succeeded", outputs={})
        interrupted = db.get_latest_step_run(run_id="run", step_id="interrupted")
        last = db.get_last_completed_step_run(run_id="run", before_ts=interrupted["started_at"])
        assert last is not None
        assert last["step_run_id"] == ids["second"]
    finally:
        db.close()


def test_long_step_ids_get_an_artifact_folder_per_execution():
    """Folder names cut the ID at 80 characters, so the part that varies must come before the step's name."""
    run_id, step_id = "0" * 36, "s" * 60
    folders = {resolve_artifacts_dir(engine_module._new_step_run_id(run_id, step_id)) for _ in range(2)}
    assert len(folders) == 2
