"""Bound HTTP schedule lookups independently of the number of local users."""

import threading
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import acp_schedules, scheduler_workflows
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB
from tldw_Server_API.app.services import workflows_scheduler

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
WORKFLOW = "/api/v1/scheduler/workflows"
ACP = "/api/v1/acp/schedules"


@pytest.fixture
async def owners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> AsyncIterator[SimpleNamespace]:
    """Keep the default store separate from the actor, except for shared SQLite."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.delenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", raising=False)
    monkeypatch.delenv("WORKFLOWS_SCHEDULER_DATABASE_URL", raising=False)
    if getattr(request, "param", "private") == "shared":
        monkeypatch.setenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", str(tmp_path / "shared.db"))
    for owner in range(101, 133):
        (tmp_path / str(owner)).mkdir()
    svc = workflows_scheduler._WFRecurringScheduler()
    db = svc._get_db(33)
    monkeypatch.setattr(workflows_scheduler, "get_workflows_scheduler", lambda: svc)
    actor = User(id=33, username="owner", is_active=True)
    app = FastAPI()
    app.include_router(scheduler_workflows.router)
    app.include_router(acp_schedules.router, prefix="/api/v1")
    app.dependency_overrides[acp_schedules.get_request_user] = lambda: actor
    app.dependency_overrides[scheduler_workflows.get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=actor.id
    )

    reads: list[tuple[WorkflowsSchedulerDB, int]] = []
    original = WorkflowsSchedulerDB.get_schedule

    def measured(store: WorkflowsSchedulerDB, schedule_id: str):
        reads.append((store, threading.get_ident()))
        return original(store, schedule_id)

    monkeypatch.setattr(WorkflowsSchedulerDB, "get_schedule", measured)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield SimpleNamespace(client=client, db=db, actor=actor, reads=reads, svc=svc)
    for store in {svc._db, *svc._db_cache.values()}:
        store.backend.get_pool().close_all()


@pytest.mark.parametrize("owners", ["private", "shared"], indirect=True)
@pytest.mark.parametrize(
    ("method", "url", "status"),
    [
        ("GET", f"{WORKFLOW}/absent", 404),
        ("PATCH", f"{WORKFLOW}/absent", 404),
        ("DELETE", f"{WORKFLOW}/absent", 200),
        ("POST", f"{WORKFLOW}/absent/run-now", 404),
        ("PUT", f"{ACP}/absent", 404),
        ("DELETE", f"{ACP}/absent", 404),
    ],
)
async def test_miss_reads_only_the_callers_store_off_loop(owners, method: str, url: str, status: int) -> None:
    response = await owners.client.request(method, url, json={})
    assert response.status_code == status, response.text
    if status == 200:
        assert response.json() == {"ok": False}
    assert [db for db, _ in owners.reads] == [owners.db]
    assert owners.reads[0][1] != threading.get_ident()
    assert not set(range(101, 133)).intersection(owners.svc._db_cache)


@pytest.mark.parametrize("url", [WORKFLOW, ACP])
async def test_owned_edit_and_delete_reuse_the_authorized_row(owners, url: str) -> None:
    payload = {"name": "Morning", "cron": "0 9 * * *", "enabled": False}
    if url == ACP:
        payload["prompt"] = "Summarize"
    else:
        payload["inputs"] = {"watchlist_job_id": 1}
    created = await owners.client.post(url, json=payload)
    assert created.is_success, created.text
    assert all(store is owners.db for store, _ in owners.reads)
    path = f"{url}/{created.json()['id']}"
    for name in ("Noon", "Evening"):
        owners.reads.clear()
        result = await owners.client.request("PUT" if url == ACP else "PATCH", path, json={"name": name})
        assert result.status_code == 200, result.text
        if url == ACP:
            assert result.json()["name"] == name
        # One owner read to authorize, one to register the updated timer.
        assert [store for store, _ in owners.reads] == [owners.db, owners.db]
    owners.reads.clear()
    removed = await owners.client.delete(path)
    assert removed.status_code == 200, removed.text
    assert [store for store, _ in owners.reads] == [owners.db]


@pytest.mark.parametrize("owners", ["private", "shared"], indirect=True)
async def test_admin_can_mutate_another_store_but_acp_remains_owner_only(owners) -> None:
    response = await owners.client.post(ACP, json={"name": "Test", "cron": "0 9 * * *", "prompt": "hi"})
    sid = response.json()["id"]
    owners.actor.id = 44
    shared = owners.db is owners.svc._db
    for method, url in (("GET", WORKFLOW), ("PATCH", WORKFLOW), ("DELETE", WORKFLOW), ("PUT", ACP), ("DELETE", ACP)):
        denied = await owners.client.request(method, f"{url}/{sid}", json={"name": "Foreign"})
        if not shared and method == "DELETE" and url == WORKFLOW:
            assert denied.json() == {"ok": False}
        else:
            assert denied.status_code == (403 if shared else 404), denied.text
    owners.actor.roles = ["admin"]
    assert (await owners.client.delete(f"{ACP}/{sid}")).status_code == (403 if shared else 404)
    assert owners.db.get_schedule(sid).name == "Test"
    path = f"{WORKFLOW}/{sid}"
    assert (await owners.client.get(path)).json()["user_id"] == "33"
    assert (await owners.client.patch(path, json={"name": "Admin"})).json() == {"ok": True}
    assert owners.db.get_schedule(sid).name == "Admin"
    assert (await owners.client.delete(path)).json() == {"ok": True}
    assert owners.db.get_schedule(sid) is None
    owners.reads.clear()
    assert (await owners.client.get(path)).status_code == 404
    assert len(owners.reads) == (1 if shared else 3)
    if not shared:
        assert not set(range(101, 133)).intersection(owners.svc._db_cache)


async def test_acp_timer_edits_return_persisted_time_and_empty_update_does_not_reinstall(owners) -> None:
    """A saved ACP edit carries the next fire and a no-op returns the authorized row."""
    timer = AsyncIOScheduler(timezone="UTC")
    owners.svc._aps = timer
    timer.start(paused=True)
    try:
        created = await owners.client.post(ACP, json={"name": "Test", "cron": "0 9 * * *", "prompt": "hi"})
        sid = created.json()["id"]
        path = f"{ACP}/{sid}"
        previous = timer.get_job(sid)
        owners.reads.clear()
        noop = await owners.client.put(path, json={})
        assert noop.json() == created.json()
        assert len(owners.reads) == 1
        assert timer.get_job(sid) is previous
        changed = await owners.client.put(path, json={"cron": "30 17 * * *"})
        new_time = timer.get_job(sid).next_run_time.isoformat()
        assert changed.json()["next_run_at"] == new_time == owners.db.get_schedule(sid).next_run_at
        assert (await owners.client.delete(path)).status_code == 200
        assert timer.get_job(sid) is None
    finally:
        timer.shutdown(wait=False)


async def test_acp_disappearing_after_update_never_registers_a_stale_timer(owners, monkeypatch) -> None:
    """When a competing delete wins, the update reports the lost record."""
    created = await owners.client.post(ACP, json={"name": "Test", "cron": "0 9 * * *", "prompt": "hi"})
    sid = created.json()["id"]
    update = owners.db.update_schedule

    def update_then_remove(schedule_id, patch, *, expected=None):
        ok = update(schedule_id, patch, expected=expected)
        owners.db.delete_schedule(schedule_id)
        return ok

    monkeypatch.setattr(owners.db, "update_schedule", update_then_remove)
    monkeypatch.setattr(owners.svc, "_add_acp_job", lambda *_: pytest.fail("registered a deleted schedule"))
    response = await owners.client.put(f"{ACP}/{sid}", json={"name": "Changed"})
    assert response.status_code == 500
    assert response.json()["detail"] == "Schedule disappeared after update"


@pytest.mark.parametrize("owners", ["private", "shared"], indirect=True)
async def test_managed_schedule_edits_use_owner_store_and_preserve_watchlist_controls(owners) -> None:
    """Renames reuse the authorized row, while Watchlists retains control of timing."""
    sid = owners.svc.create(
        tenant_id="default",
        user_id="33",
        workflow_id=None,
        managed_watchlist_job_id=9,
        name="Morning",
        cron="0 9 * * *",
        timezone="UTC",
        inputs={"watchlist_job_id": 9},
        run_mode="async",
        validation_mode="block",
        enabled=False,
    )
    path = f"{WORKFLOW}/{sid}"
    owners.reads.clear()
    denied = await owners.client.patch(path, json={"cron": "0 10 * * *"})
    assert denied.status_code == 409
    assert [store for store, _ in owners.reads] == [owners.db]
    owners.reads.clear()
    renamed = await owners.client.patch(path, json={"name": "Breakfast"})
    assert renamed.json() == {"ok": True}
    assert [store for store, _ in owners.reads] == [owners.db, owners.db]
    assert not owners.svc.delete(sid, user_id=33, managed_watchlist_job_id=10)
    saved = owners.db.get_schedule(sid)
    assert (saved.name, saved.cron, saved.managed_watchlist_job_id) == ("Breakfast", "0 9 * * *", 9)
    assert owners.svc.delete(sid, user_id=33, managed_watchlist_job_id=9)


async def test_acp_deleted_before_update_returns_404(owners, monkeypatch) -> None:
    """When a competing delete wins before the write, PUT returns 404 instead of 500."""
    created = await owners.client.post(ACP, json={"name": "Test", "cron": "0 9 * * *", "prompt": "hi"})
    sid = created.json()["id"]
    update = owners.db.update_schedule

    def remove_then_update(schedule_id, patch, *, expected=None):
        owners.db.delete_schedule(schedule_id)
        return update(schedule_id, patch, expected=expected)

    monkeypatch.setattr(owners.db, "update_schedule", remove_then_update)
    response = await owners.client.put(f"{ACP}/{sid}", json={"name": "Changed"})
    assert response.status_code == 404
    assert response.json()["detail"] == "Schedule not found"
