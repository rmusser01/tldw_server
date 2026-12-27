"""Presence-gated recurring dispatch through the real session manager."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet

from tldw_Server_API.app.core.AuthNZ import jwt_service, session_manager
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError
from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg
from tldw_Server_API.app.core.AuthNZ.repos.sessions_repo import AuthnzSessionsRepo
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB
from tldw_Server_API.app.services import workflows_scheduler as scheduler
from tldw_Server_API.tests.Workflows.test_workflows_scheduler import _CoreSchedulerStub


@pytest.fixture
def recurring_workflow(monkeypatch, tmp_path, fresh_services):
    """Create a persisted schedule and observe its submission and mint boundaries."""
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", str(tmp_path / "scheduler.db"))
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'sessions.db'}")
    monkeypatch.setenv("SESSION_ENCRYPTION_KEY", Fernet.generate_key().decode())
    monkeypatch.setenv("REDIS_URL", "")
    monkeypatch.setenv("WORKFLOWS_MINT_VIRTUAL_KEYS", "1")
    reset_settings()

    mint = Mock(create_virtual_access_token=Mock(return_value=str(uuid4())))
    monkeypatch.setattr(jwt_service, "JWTService", Mock(return_value=mint))
    owner_blocked = AsyncMock(return_value=False)
    monkeypatch.setattr(scheduler.blocked_owners, "owner_blocked_async", owner_blocked)
    service = scheduler._WFRecurringScheduler()
    core = _CoreSchedulerStub()
    monkeypatch.setattr(service, "_core_scheduler", core)
    return service, core, mint.create_virtual_access_token


def _schedule_workflow(service: scheduler._WFRecurringScheduler, user_id: int, workflow_id: int, *, require_online: bool = True) -> str:
    return service.create(
        tenant_id="default",
        user_id=str(user_id),
        workflow_id=workflow_id,
        name="Presence test",
        cron="*/5 * * * *",
        timezone="UTC",
        inputs={},
        run_mode="async",
        validation_mode="block",
        enabled=True,
        require_online=require_online,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("initialization_error", [RuntimeError, DatabaseError])
async def test_presence_initialization_failure_skips_dispatch(monkeypatch, recurring_workflow, saved_schedule_target, initialization_error):
    service, core, mint = recurring_workflow
    schedule_id = _schedule_workflow(service, 7, saved_schedule_target("7"))
    initialize_pool = AsyncMock(side_effect=initialization_error("session database unavailable"))
    monkeypatch.setattr(session_manager, "get_db_pool", initialize_pool)

    await service._run_schedule(schedule_id, user_id=7)

    initialize_pool.assert_awaited_once()
    mint.assert_not_called()
    assert not core.submissions
    row = service.get(schedule_id)
    assert row is not None
    assert row.last_status == "skipped_presence_unavailable"
    assert row.next_run_at is not None


@pytest.mark.asyncio
async def test_presence_lookup_timeout_records_unavailable(monkeypatch, recurring_workflow, saved_schedule_target):
    service, core, mint = recurring_workflow
    schedule_id = _schedule_workflow(service, 7, saved_schedule_target("7"))
    manager = await session_manager.get_session_manager()

    def unavailable_connection():
        raise TimeoutError("session read timed out")

    monkeypatch.setattr(manager.db_pool, "acquire", unavailable_connection)

    await service._run_schedule(schedule_id, user_id=7)

    mint.assert_not_called()
    assert not core.submissions
    row = service.get(schedule_id)
    assert row is not None
    assert row.last_status == "skipped_presence_unavailable"
    assert row.next_run_at is not None


@pytest.mark.asyncio
async def test_cancellation_during_session_lookup_propagates(monkeypatch, recurring_workflow, saved_schedule_target):
    service, core, mint = recurring_workflow
    schedule_id = _schedule_workflow(service, 7, saved_schedule_target("7"))
    await session_manager.get_session_manager()
    read_started = asyncio.Event()

    async def waiting_read(self, user_id):
        read_started.set()
        await asyncio.Future()

    monkeypatch.setattr(AuthnzSessionsRepo, "get_active_sessions_for_user", waiting_read)
    async with asyncio.TaskGroup() as pending:
        fire = pending.create_task(service._run_schedule(schedule_id, user_id=7))
        await asyncio.wait_for(read_started.wait(), timeout=5)
        fire.cancel()
        with pytest.raises(asyncio.CancelledError):
            await fire

    mint.assert_not_called()
    assert not core.submissions


@pytest.mark.asyncio
@pytest.mark.parametrize("online", [False, True], ids=["offline", "online"])
@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
async def test_known_presence_controls_submission(request, monkeypatch, recurring_workflow, saved_schedule_target, backend, online):
    service, core, mint = recurring_workflow
    if backend == "postgres":
        pg_db = request.getfixturevalue("pg_temp_db")
        monkeypatch.setenv("DATABASE_URL", str(pg_db["dsn"]))
        reset_settings()

    pool = await session_manager.get_db_pool()
    if backend == "postgres":
        assert await ensure_authnz_core_tables_pg(pool)
    users = UsersDB(pool)
    await users.initialize()
    user = await users.create_user(
        username="scheduled_user",
        email="scheduled_user@example.test",
        password_hash=uuid4().hex,
        role="user",
        is_active=True,
        is_superuser=False,
        storage_quota_mb=5120,
    )
    user_id = int(user["id"])
    schedule_id = _schedule_workflow(service, user_id, saved_schedule_target(str(user_id)))
    now = datetime.now(timezone.utc)
    access_expires_at = now - timedelta(days=2)
    refresh_expires_at = now + timedelta(hours=1) if online else access_expires_at
    fixture_digest = uuid4().hex
    await AuthnzSessionsRepo(pool).create_session_record(
        user_id=user_id,
        token_hash=fixture_digest,
        refresh_token_hash=fixture_digest,
        encrypted_token=fixture_digest,
        encrypted_refresh=fixture_digest,
        expires_at=access_expires_at,
        refresh_expires_at=refresh_expires_at,
        ip_address="127.0.0.1",
        user_agent="pytest",
        device_id="workflow-test",
        access_jti=str(uuid4()),
        refresh_jti=str(uuid4()),
    )

    await service._run_schedule(schedule_id, user_id=user_id)

    row = service.get(schedule_id)
    assert row is not None
    if online:
        mint.assert_not_called()
        [(_, submission)] = core.submissions
        assert submission["payload"]["user_id"] == str(user_id)
        assert submission["payload"]["virtual_key_schedule_id"] == schedule_id
        assert "secrets" not in submission["payload"]
        assert submission["handler"] == "workflow_run"
        assert row.last_status == "queued"
    else:
        mint.assert_not_called()
        assert not core.submissions
        assert row.last_status == "skipped_offline"
        assert row.next_run_at is not None


@pytest.mark.asyncio
async def test_ungated_schedule_skips_presence_initialization(monkeypatch, recurring_workflow, saved_schedule_target):
    service, core, mint = recurring_workflow
    schedule_id = _schedule_workflow(service, 7, saved_schedule_target("7"), require_online=False)
    read_presence = AsyncMock()
    monkeypatch.setattr(scheduler, "get_session_manager", read_presence)

    await service._run_schedule(schedule_id, user_id=7)

    read_presence.assert_not_awaited()
    mint.assert_not_called()
    [(_, submission)] = core.submissions
    assert submission["payload"]["virtual_key_schedule_id"] == schedule_id
    assert "secrets" not in submission["payload"]


@pytest.mark.asyncio
async def test_offline_schedule_does_not_dispatch_when_history_write_fails(monkeypatch, recurring_workflow, saved_schedule_target):
    service, core, mint = recurring_workflow
    schedule_id = _schedule_workflow(service, 7, saved_schedule_target("7"))
    db = service._get_db(7)
    write_history = db.set_history

    def reject_offline_history(item_id, **history):
        if history.get("last_status") == "skipped_offline":
            raise OSError("history store temporarily unavailable")
        write_history(item_id, **history)

    monkeypatch.setattr(db, "set_history", reject_offline_history)

    await service._run_schedule(schedule_id, user_id=7)

    mint.assert_not_called()
    assert not core.submissions
