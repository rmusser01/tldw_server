"""Guard shared schedule changes against stale account and tenant lookups."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import acp_schedules
from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB


@pytest.fixture
def schedules(tmp_path, monkeypatch):
    """Use an explicitly shared SQLite scheduler file."""
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", str(tmp_path / "schedules.db"))
    db = WorkflowsSchedulerDB()
    db.create_schedule(
        id="a",
        user_id="2",
        tenant_id="blue",
        name="a",
        workflow_id=None,
        cron="0 * * * *",
        timezone="UTC",
        inputs={},
        acp_config_json="{}",
    )
    return db


@pytest.mark.parametrize("change", [{"user_id": "3"}, {"tenant_id": "green"}])
def test_stale_write(schedules, change):
    """Check the original scope again in the mutation."""
    row = schedules.get_schedule("a")
    stale = replace(row, **change)
    assert not schedules.update_schedule("a", {"name": "wrong"}, expected=stale)
    assert not schedules.delete_schedule("a", expected=stale)
    assert not schedules.replace_skip_claim("a", None, '{"task_id":"wrong"}', expected_schedule=stale)
    assert schedules.replace_skip_claim("a", None, '{"task_id":"right"}', expected_schedule=row)
    assert schedules.get_skip_claim("a", expected_schedule=stale) is None
    assert schedules.get_skip_claim("a", expected_schedule=row) == '{"task_id":"right"}'
    schedules.set_history("a", expected=stale, last_status="queued")
    assert schedules.get_schedule("a").last_status == row.last_status
    assert schedules.get_schedule("a").name == "a"
    assert schedules.update_schedule("a", {"name": "correct"}, expected=row)
    assert schedules.delete_schedule("a", expected=row)


@pytest.mark.asyncio
async def test_acp_tenant_boundary(schedules, monkeypatch):
    """The same numeric user in another tenant cannot remove an ACP schedule."""
    fake = SimpleNamespace(
        get=lambda sid, user_id=None: schedules.get_schedule(sid),
        delete_existing=lambda row: schedules.delete_schedule(row.id, expected=row),
    )
    monkeypatch.setattr(acp_schedules, "_get_scheduler", lambda: fake)
    with pytest.raises(HTTPException) as result:
        await acp_schedules.delete_acp_schedule("a", SimpleNamespace(id=2, tenant_id="green"))
    assert result.value.status_code == 404
    assert schedules.get_schedule("a")
