"""A step that repeats within one clock tick keeps one row per execution (TASK-18551).

Windows' clock advances about every 15.6 ms, so a loop of quick steps reads the same time more than
once. The step run ID is a primary key and the insert's error is swallowed, so a repeated ID silently
folded the later execution into the earlier row. Both step loops create IDs, so both are covered.
"""

from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management import Workflows_DB as workflows_db_module
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.Workflows import engine as engine_module
from tldw_Server_API.app.core.Workflows.engine import RunMode, WorkflowEngine

pytestmark = pytest.mark.unit

_FROZEN_SECONDS = 1_800_000_000


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["start_run", "continue_run"])
async def test_repeated_step_keeps_a_row_per_execution_in_order(tmp_path, monkeypatch, entry):
    executions = []

    async def loop_twice(config, context):
        executions.append(len(executions))
        return {"n": executions[-1], "__next__": "loop" if len(executions) < 3 else "_end"}

    monkeypatch.setattr(engine_module, "get_adapter", lambda _step_type: loop_twice)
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
    # The row's own start time comes from the same coarse clock, so only the ID can break the tie.
    monkeypatch.setattr(workflows_db_module, "_utcnow_iso", lambda: "2027-01-15T08:00:00+00:00")

    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    try:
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
                "steps": [{"id": "first", "type": "log", "config": {}}, {"id": "loop", "type": "log", "config": {}}],
            },
        )
        engine = WorkflowEngine(db)
        if entry == "start_run":
            await engine.start_run("run", RunMode.SYNC)
        else:
            db.update_run_status("run", status="waiting_human")
            await engine.continue_run("run", after_step_id="first")

        rows = db.list_step_runs(run_id="run")
        assert len(executions) == 3
        assert [workflows_db_module.json.loads(row["outputs_json"])["n"] for row in rows] == executions
        assert db.get_latest_step_run(run_id="run", step_id="loop")["step_run_id"] == rows[-1]["step_run_id"]
    finally:
        db.close()
