"""Regression tests for ACP session admission across creators sharing one database."""

import asyncio
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from multiprocessing import get_context
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

# Bind the route before dispatch tests temporarily replace the runner and store factories.
from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as acp
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.core.DB_Management.Orchestration_DB import OrchestrationDB
from tldw_Server_API.app.services import admin_acp_sessions_service as sessions

pytestmark = pytest.mark.unit
USER = SimpleNamespace(id=13, id_int=13)


def _reserve(path, token):
    """Compete for one remaining slot in a fresh worker process."""
    from tldw_Server_API.app.api.v1.API_Deps.acp_admission import admit_acp_sessions

    async def create(store):
        try:
            async with admit_acp_sessions(AsyncMock(return_value=store), 13) as (_, reservation):
                provider = AsyncMock(return_value=token)
                session_id = await provider()
                await store.register_session(session_id, 13, reservation_id=reservation)
                return 200, session_id
        except HTTPException as exc:
            return exc.status_code, exc.detail["current"]

    with closing(ACPSessionsDB(path)) as db:
        store = sessions.ACPSessionStore(db)
        store.configure_quotas(max_concurrent_per_user=2)
        return asyncio.run(create(store))


@pytest.mark.parametrize("source_version", [18, 19, 20])
def test_one_slot_survives_process_contention_and_upgrade(tmp_path, source_version):
    path = str(tmp_path / "acp.db")
    with closing(ACPSessionsDB(path)) as db:
        db.register_session("existing", 13)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("DROP TABLE IF EXISTS session_reservations")
        conn.execute(f"PRAGMA user_version={source_version}")
        conn.commit()
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(_reserve, [path] * 6, map(str, range(6))))
    assert results.count((429, 2)) == 5
    assert sum(status == 200 for status, _ in results) == 1
    with closing(ACPSessionsDB(path)) as db:
        assert db.list_sessions(user_id=13)[1] == 2
        assert db.get_session("existing")["status"] == "active"


def test_owner_fencing_rollback_and_expired_lease(tmp_path):
    with closing(ACPSessionsDB(str(tmp_path / "acp.db"))) as db:
        db.configure_quotas(max_concurrent_per_user=1)
        db.register_session("duplicate", 22)
        assert db.reserve_session_slots(13, "first", 1) is None
        with pytest.raises(RuntimeError):
            db.register_session("wrong-owner", 22, reservation_id="first")
        with pytest.raises(sqlite3.IntegrityError):
            db.register_session("duplicate", 13, reservation_id="first")
        assert db.check_session_quota(13)["current"] == 1
        assert db.renew_session_slots(13, "first")
        conn = db._get_conn()
        conn.execute("UPDATE session_reservations SET expires_at = 0")
        conn.commit()
        assert not db.renew_session_slots(13, "first")
        assert db.reserve_session_slots(13, "second", 1) is None
        with pytest.raises(RuntimeError):
            db.register_session("stale", 13, reservation_id="first")
        db.register_session("accepted", 13, reservation_id="second")
        assert db.check_session_quota(13)["current"] == 1
        assert db.check_session_quota(14) is None


@pytest.fixture
def system(tmp_path, monkeypatch):
    """Real owner and session stores with a controllable external provider."""
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch
    from tldw_Server_API.app.core.Agent_Client_Protocol import runner_client
    from tldw_Server_API.app.core.Agent_Orchestration import db_factory

    monkeypatch.setenv("ACP_SESSIONS_DB_PATH", str(tmp_path / "acp.db"))
    monkeypatch.setenv("ACP_MAX_CONCURRENT_SESSIONS_PER_USER", "1")
    with closing(ACPSessionsDB(str(tmp_path / "acp.db"))) as db, closing(
        OrchestrationDB(user_id=USER.id, db_dir=tmp_path)
    ) as tasks:
        store = sessions.ACPSessionStore(db)
        store.configure_quotas(max_concurrent_per_user=1)
        runner = SimpleNamespace(
            is_running=True,
            create_session=AsyncMock(return_value="remote"),
            close_session=AsyncMock(),
            prompt=AsyncMock(return_value={
                "content": '<acp-task-completion>{"status":"completed","summary":"ok"}</acp-task-completion>',
                "usage": {},
            }),
            verify_session_access=AsyncMock(return_value=True),
            agent_capabilities={},
        )
        monkeypatch.setattr(db_factory, "get_orchestration_db", lambda _: tasks)
        monkeypatch.setattr(runner_client, "_runner_client", runner)
        monkeypatch.setattr(runner_client, "_sandbox_client", runner)
        monkeypatch.setattr(sessions, "_store", store)
        project = tasks.create_project(name="test")

        def task(reviewer=None):
            return tasks.create_task(project.id, title="test", agent_type="test", reviewer_agent_type=reviewer)

        async def create():
            return await acp.acp_session_new(acp.ACPSessionNewRequest(cwd=str(tmp_path), agent_type="test"), USER)

        async def dispatch(item):
            return await orch.dispatch_run(item.id, orch.RunDispatchRequest(), USER)

        yield SimpleNamespace(
            db=db, tasks=tasks, acp=acp, runner=runner, store=store, create=create, dispatch=dispatch, task=task,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["dispatch", "new"])
async def test_last_slot_blocks_competing_creators_and_releases_on_cancel(system, first):
    started = asyncio.Event()

    async def allocate(*args, **kwargs):
        if not started.is_set():
            started.set()
            await asyncio.Event().wait()
        return "extra"

    system.runner.create_session.side_effect = allocate
    operation = system.dispatch(system.task()) if first == "dispatch" else system.create()
    creating = asyncio.create_task(operation)
    try:
        await asyncio.wait_for(started.wait(), 5)
        for contender in [system.create, lambda: system.dispatch(system.task())]:
            with pytest.raises(HTTPException) as rejected:
                await contender()
            assert rejected.value.status_code == 429
            assert rejected.value.detail == {
                "code": "quota_exceeded", "message": "Max concurrent sessions (1) exceeded",
                "current": 1, "limit": 1,
            }
        assert system.runner.create_session.await_count == 1
    finally:
        creating.cancel()
        with pytest.raises(asyncio.CancelledError):
            await creating
    assert await system.store.check_session_quota(USER.id) is None


@pytest.mark.asyncio
async def test_reviewer_requires_two_slots_before_mutation(system):
    item = system.task("reviewer")
    with pytest.raises(HTTPException) as rejected:
        await system.dispatch(item)
    assert rejected.value.status_code == 429
    assert system.tasks.get_task(item.id).status == item.status
    system.runner.create_session.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["new", "dispatch"])
async def test_registration_error_closes_remote_without_prompt(system, monkeypatch, route):
    monkeypatch.setattr(system.store, "register_session", AsyncMock(side_effect=RuntimeError("private")))
    with pytest.raises(HTTPException) as rejected:
        if route == "new":
            await system.create()
        else:
            await system.dispatch(system.task())
    assert rejected.value.status_code >= 500
    assert "private" not in str(rejected.value.detail)
    system.runner.close_session.assert_awaited_once_with("remote")
    system.runner.prompt.assert_not_awaited()
    assert await system.store.check_session_quota(USER.id) is None


@pytest.mark.asyncio
async def test_fork_must_admit_before_remote_allocation(system):
    system.db.register_session("source", USER.id, cwd="/workspace")
    system.db.record_prompt("source", [], {"content": "answer"})
    with pytest.raises(HTTPException) as rejected:
        await system.acp.acp_session_fork("source", system.acp.ACPSessionForkRequest(message_index=0), USER)
    assert rejected.value.status_code == 429
    system.runner.create_session.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("caller", ["workflow", "scheduler"])
async def test_background_creator_competes_for_same_owner_slot(system, monkeypatch, caller):
    from tldw_Server_API.app.core.AuthNZ import blocked_owners
    from tldw_Server_API.app.core.Scheduler.handlers.acp import acp_run
    from tldw_Server_API.app.core.Workflows.adapters.integration import acp as stage

    monkeypatch.setattr(stage, "get_runner_client", AsyncMock(return_value=system.runner))
    monkeypatch.setattr(stage, "get_acp_session_store", sessions.get_acp_session_store)
    monkeypatch.setattr(blocked_owners, "owner_blocked_async", AsyncMock(return_value=False))
    system.db.register_session("existing", USER.id)
    if caller == "scheduler":
        result = await acp_run({"user_id": USER.id, "prompt": "test"})
        assert result["error"] == "Max concurrent sessions (1) exceeded"
    else:
        result = await stage.run_acp_stage_adapter(
            {"stage": "impl", "prompt_template": "test"}, {"user_id": str(USER.id), "inputs": {}}
        )
        assert result["status"] == "error"
    system.runner.create_session.assert_not_awaited()


@pytest.mark.asyncio
async def test_storage_failure_rejects_before_runtime(system, monkeypatch):
    def broken_store(*args):
        raise sqlite3.OperationalError("private")

    monkeypatch.setattr(system.db, "reserve_session_slots", broken_store)
    with pytest.raises(HTTPException) as unavailable:
        await system.create()
    assert unavailable.value.status_code == 503
    assert "private" not in str(unavailable.value.detail)
    system.runner.create_session.assert_not_awaited()


@pytest.mark.asyncio
async def test_reviewer_registration_failure_closes_only_reviewer(system, monkeypatch):
    system.store.configure_quotas(max_concurrent_per_user=2)
    system.runner.create_session.side_effect = ["primary", "reviewer"]
    register = system.store.register_session

    async def fail_review(**kwargs):
        if kwargs["session_id"] == "reviewer":
            raise RuntimeError("private")
        return await register(**kwargs)

    monkeypatch.setattr(system.store, "register_session", fail_review)
    item = system.task("reviewer")
    result = await system.dispatch(item)
    assert result["status"] != "complete"
    system.runner.close_session.assert_awaited_once_with("reviewer")
    assert system.runner.prompt.await_count == 1
    assert system.db.get_quota_status(USER.id)["concurrent_sessions"]["current"] == 1


@pytest.mark.asyncio
async def test_cancelled_during_policy_initialization_retires_created_session(system, monkeypatch):
    started = asyncio.Event()

    async def wait_for_policy(self, **kwargs):
        started.set()
        await asyncio.Event().wait()

    from tldw_Server_API.app.services.acp_runtime_policy_service import ACPRuntimePolicyService

    monkeypatch.setattr(ACPRuntimePolicyService, "build_snapshot", wait_for_policy)
    request = asyncio.create_task(system.create())
    await asyncio.wait_for(started.wait(), 5)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    system.runner.close_session.assert_awaited_once_with("remote")
    assert system.db.get_session("remote")["status"] == "closed"
    assert await system.store.check_session_quota(USER.id) is None


@pytest.mark.asyncio
async def test_cancelled_waiting_for_writer_releases_late_commit(system, monkeypatch):
    from threading import Event

    entered, ready = Event(), Event()
    reserve = system.db.reserve_session_slots

    def blocked(*args):
        entered.set()
        if not ready.wait(timeout=5):
            raise TimeoutError("test worker was not released")
        return reserve(*args)

    monkeypatch.setattr(system.db, "reserve_session_slots", blocked)
    request = asyncio.create_task(system.create())
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        request.cancel()
    finally:
        ready.set()
    with pytest.raises(asyncio.CancelledError):
        await request
    system.runner.create_session.assert_not_awaited()
    assert await system.store.check_session_quota(USER.id) is None


@pytest.mark.asyncio
async def test_scheduler_lost_lease_stops_running_prompt(system, monkeypatch):
    from tldw_Server_API.app.core.Agent_Client_Protocol import session_capacity
    from tldw_Server_API.app.core.AuthNZ import blocked_owners
    from tldw_Server_API.app.core.Scheduler.handlers.acp import acp_run

    started = asyncio.Event()

    async def prompt(*args):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(blocked_owners, "owner_blocked_async", AsyncMock(return_value=False))
    monkeypatch.setattr(session_capacity, "SESSION_LEASE_SECONDS", 0.15)
    system.runner.prompt.side_effect = prompt
    request = asyncio.create_task(acp_run({"user_id": USER.id, "prompt": "test"}))
    await asyncio.wait_for(started.wait(), 5)
    conn = system.db._get_conn()
    conn.execute("DELETE FROM session_reservations")
    conn.commit()
    result = await asyncio.wait_for(request, 5)
    assert result["error"] == "ACP session reservation expired"
    system.runner.close_session.assert_awaited_once_with("remote")


@pytest.mark.asyncio
async def test_expired_reviewer_reservation_cannot_allocate(system):
    system.store.configure_quotas(max_concurrent_per_user=2)

    async def lose_reservation(*args, **kwargs):
        conn = system.db._get_conn()
        conn.execute("UPDATE session_reservations SET expires_at = 0")
        conn.commit()
        return {"content": '<acp-task-completion>{"status":"completed","summary":"ok"}</acp-task-completion>'}

    system.runner.prompt.side_effect = lose_reservation
    result = await system.dispatch(system.task("review"))
    assert result["status"] != "complete"
    assert system.runner.create_session.await_count == 1
    assert system.db.get_quota_status(USER.id)["concurrent_sessions"]["current"] == 1


@pytest.mark.asyncio
async def test_scheduler_warns_without_leaking_close_error(system, monkeypatch):
    from unittest.mock import Mock

    from tldw_Server_API.app.core.AuthNZ import blocked_owners
    from tldw_Server_API.app.core.Scheduler.handlers import acp as scheduler

    monkeypatch.setattr(blocked_owners, "owner_blocked_async", AsyncMock(return_value=False))
    warning = Mock()
    monkeypatch.setattr(scheduler, "logger", SimpleNamespace(warning=warning))
    system.runner.close_session.side_effect = RuntimeError("private")
    result = await scheduler.acp_run({"user_id": USER.id, "prompt": "run"})
    assert result["error"] is None
    warning.assert_called_once_with("Failed to close temporary ACP runner session")
    assert await system.store.check_session_quota(USER.id) is None


@pytest.mark.asyncio
async def test_lost_lease_uncancels_owner_and_preserves_external_cancellation(system, monkeypatch):
    from tldw_Server_API.app.core.Agent_Client_Protocol import session_capacity

    monkeypatch.setattr(session_capacity, "SESSION_LEASE_SECONDS", 0.09)

    async def lose_lease_cleanly() -> int:
        with pytest.raises(session_capacity.SessionAdmissionUnavailable):
            async with session_capacity.reserve_session_slots(system.db, USER.id, ephemeral=True):
                conn = system.db._get_conn()
                conn.execute("DELETE FROM session_reservations")
                conn.commit()
                await asyncio.Event().wait()
        task = asyncio.current_task()
        assert task is not None
        return task.cancelling()

    assert await asyncio.wait_for(lose_lease_cleanly(), 5) == 0

    entered = asyncio.Event()
    renew_called = asyncio.Event()
    real_renew = system.db.renew_session_slots

    def fail_renew(user_id: int, token: str) -> bool:
        renew_called.set()
        return False

    monkeypatch.setattr(system.db, "renew_session_slots", fail_renew)

    async def wait_under_reservation() -> None:
        async with session_capacity.reserve_session_slots(system.db, USER.id, ephemeral=True):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                # Yield once while already cancelled so an external cancel stacks if pending.
                pass

    owner_task = asyncio.create_task(wait_under_reservation())
    await asyncio.wait_for(entered.wait(), 5)
    # Wait until renew fails and cancels owner_task, then immediately stack an external cancel
    # before owner_task resumes on the next event-loop turn.
    await asyncio.wait_for(renew_called.wait(), 5)
    # Give the thread callback one tick so renew() calls owner.cancel(), then stack an external cancel.
    while owner_task.cancelling() == 0 and not owner_task.done():
        await asyncio.sleep(0)
    owner_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(owner_task, 5)
    monkeypatch.setattr(system.db, "renew_session_slots", real_renew)


@pytest.mark.asyncio
async def test_late_register_quota_rejection_releases_unbound_dispatch_claim(system, monkeypatch):
    from tldw_Server_API.app.core.Agent_Client_Protocol.session_capacity import SessionQuotaExceeded
    from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import SessionQuotaExceeded as DbQuotaExceeded

    assert SessionQuotaExceeded is DbQuotaExceeded

    t = system.task()
    original_status = t.status

    async def reject_register(*_args, **_kwargs):
        raise DbQuotaExceeded({"message": "quota exceeded", "current": 1, "limit": 1})

    monkeypatch.setattr(system.store, "register_session", reject_register)
    with pytest.raises(HTTPException) as exc_info:
        await system.dispatch(t)
    assert exc_info.value.status_code == 429
    refreshed = system.tasks.get_task(t.id)
    assert refreshed is not None
    assert refreshed.status == original_status
    assert system.tasks.list_runs(t.id) == []
    system.runner.close_session.assert_awaited_once_with("remote")
