"""The four ACP closure routes share durable runner acknowledgement and owner checks."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as api
from tldw_Server_API.app.api.v1.endpoints.admin import admin_acp_agents as admin
from tldw_Server_API.app.api.v1.endpoints.admin import admin_events_stream
from tldw_Server_API.app.core.Agent_Client_Protocol import runner_client
from tldw_Server_API.app.core.Agent_Client_Protocol.rpc_client import ACPResponseError, ACPTransportError
from tldw_Server_API.app.core.DB_Management import ACP_Audit_DB
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.services import admin_acp_sessions_service as sessions

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
ACTIONS = ("close", "admin_close", "teardown", "reconcile")
SID = "acp-close-1602"
OWNER = 17
ADMIN = 93


@pytest.fixture
async def harness(monkeypatch, tmp_path):
    path = str(tmp_path / "sessions.db")
    store = sessions.ACPSessionStore(ACPSessionsDB(path))
    await store.register_session(SID, user_id=OWNER)
    runner = SimpleNamespace(
        is_running=True, verify_session_access=AsyncMock(return_value=True), close_session=AsyncMock()
    )
    audit = ACP_Audit_DB.ACPAuditDB(db_path=str(tmp_path / "audit.db"))
    bus = await admin_events_stream.get_admin_event_bus()
    state = SimpleNamespace(
        path=path, store=store, runner=runner, audit=audit, events=await bus.subscribe(), patch=monkeypatch
    )
    monkeypatch.setattr(sessions, "_store", store)
    monkeypatch.setattr(runner_client, "_runner_client", runner)
    monkeypatch.setattr(runner_client, "_sandbox_client", runner)
    monkeypatch.setattr(ACP_Audit_DB, "_audit_db", audit)
    api._ACP_RECONCILIATION.pop(SID, None)
    try:
        yield state
    finally:
        api._ACP_RECONCILIATION.pop(SID, None)
        api._ACP_RECONCILIATION.pop("another-session", None)
        await bus.unsubscribe(state.events)
        state.store.get_db().close()
        audit.close()


async def _invoke(action, owner=OWNER):
    user = SimpleNamespace(id=owner)
    if action == "admin_close":
        return await admin.admin_close_acp_session(SID, principal=SimpleNamespace(user_id=ADMIN))
    if action == "close":
        return await api.acp_session_close(api.ACPSessionCloseRequest(session_id=SID), user=user)
    if action == "teardown":
        return await api.acp_session_teardown(SID, user=user)
    return await api.acp_session_reconcile(SID, user=user)


def _restart(harness):
    harness.store.get_db().close()
    harness.store = sessions.ACPSessionStore(ACPSessionsDB(harness.path))
    harness.patch.setattr(sessions, "_store", harness.store)
    harness.runner.verify_session_access.return_value = False
    api._ACP_RECONCILIATION.pop(SID, None)


@pytest.mark.parametrize("action", ACTIONS)
@pytest.mark.parametrize("fault,code", [(ACPResponseError, 502), (ConnectionError, 502), (TimeoutError, 504)])
async def test_runtime_failure_keeps_session_open_and_can_retry(harness, action, fault, code):
    harness.runner.close_session.side_effect = fault("private runtime detail")
    with pytest.raises(HTTPException) as failed:
        await _invoke(action)
    assert failed.value.status_code == code
    assert (await harness.store.get_session(SID)).status == "active"
    assert api._acp_get_reconciliation(SID)["status"] == (
        "reconcile_failed" if action == "reconcile" else "teardown_failed"
    )
    assert harness.audit.get_hot_cache()[-1]["action"] == f"{action}_failed"
    assert harness.audit.get_hot_cache()[-1]["user_id"] == (ADMIN if action == "admin_close" else OWNER)
    assert "private runtime detail" not in repr(
        [failed.value.detail, harness.audit.get_hot_cache(), api._acp_get_reconciliation(SID)]
    )
    assert harness.events.empty()
    harness.runner.close_session.side_effect = None
    assert (await _invoke(action))["status"] == "ok"
    assert harness.runner.close_session.await_count == 2
    assert (await harness.store.get_session(SID)).status == "closed"
    assert harness.events.qsize() == 1


@pytest.mark.parametrize("action", ACTIONS)
async def test_success_is_idempotent_after_restart(harness, action):
    first = await _invoke(action)
    assert first["status"] == "ok"
    assert (await harness.store.get_session(SID)).status == "closed"
    assert harness.audit.get_hot_cache()[-1]["action"] == action
    assert harness.audit.get_hot_cache()[-1]["metadata"]["owner_user_id"] == OWNER
    assert harness.audit.get_hot_cache()[-1]["user_id"] == (ADMIN if action == "admin_close" else OWNER)
    _restart(harness)
    repeated = await _invoke(action)
    assert repeated["status"] == "ok"
    if action == "reconcile":
        assert repeated["reconciliation"]["status"] == "reconciled"
    harness.runner.close_session.assert_awaited_once_with(SID)
    assert harness.events.qsize() == 1
    event = harness.events.get_nowait()
    assert event["event"] == "acp_session_closed"
    assert event["data"] == {"session_id": SID, "user_id": OWNER}
    assert harness.audit.get_hot_cache()[-1]["action"] == f"{action}_noop"
    if action == "reconcile":
        _restart(harness)
        recon_view = await api.acp_session_reconciliation(SID, user=SimpleNamespace(id=OWNER))
        assert recon_view["reconciliation"]["status"] == "reconciled"


@pytest.mark.parametrize("action", ACTIONS)
async def test_acknowledged_close_can_be_reconciled_after_restart(harness, action, monkeypatch):
    monkeypatch.setattr(
        harness.store, "finish_acknowledged_close", AsyncMock(side_effect=RuntimeError("store unavailable"))
    )
    with pytest.raises(HTTPException) as failed:
        await _invoke(action)
    assert failed.value.status_code == 503
    assert (await harness.store.get_session(SID)).status == "active"
    assert harness.audit.get_hot_cache()[-1]["metadata"]["reason_code"] == "failed_persistence"
    assert harness.events.empty()
    _restart(harness)
    with pytest.raises(HTTPException) as hidden:
        await _invoke("reconcile", owner=OWNER + 1)
    assert hidden.value.status_code == 404
    assert (await harness.store.get_session(SID)).status == "active"
    pending = await api.acp_session_reconciliation(SID, user=SimpleNamespace(id=OWNER))
    assert pending["reconciliation"]["reason_code"] == "failed_persistence"
    result = await _invoke("reconcile")
    assert result["reconciliation"]["status"] == "reconciled"
    assert harness.audit.get_hot_cache()[-1]["metadata"]["acknowledged_action"] == action
    assert harness.audit.get_hot_cache()[-1]["metadata"]["acknowledged_by"] == (
        ADMIN if action == "admin_close" else OWNER
    )
    assert (await harness.store.get_session(SID)).status == "closed"
    harness.runner.close_session.assert_awaited_once_with(SID)
    assert harness.events.qsize() == 1


async def test_foreign_owner_cannot_start_or_mark_teardown(harness):
    with pytest.raises(HTTPException) as hidden:
        await _invoke("close", owner=OWNER + 1)
    assert hidden.value.status_code == 404
    harness.runner.close_session.assert_not_awaited()
    assert api._acp_get_reconciliation(SID)["status"] == "not_recorded"
    assert not harness.audit.get_hot_cache()


async def test_neither_reused_id_nor_new_owner_inherits_acknowledgement(harness, monkeypatch):
    monkeypatch.setattr(
        harness.store, "finish_acknowledged_close", AsyncMock(side_effect=RuntimeError("store unavailable"))
    )
    with pytest.raises(HTTPException):
        await _invoke("admin_close")
    db = harness.store.get_db()
    receipt = db.get_close_receipt(SID)
    assert receipt and receipt["owner_user_id"] == OWNER
    assert db.delete_session(SID)
    await harness.store.register_session(SID, user_id=OWNER + 1)
    assert db.get_close_receipt(SID) is None
    with pytest.raises(RuntimeError):
        db.finish_acknowledged_close(SID, receipt)
    assert (await harness.store.get_session(SID)).status == "active"


async def test_overlapping_closes_acknowledge_and_publish_once(harness):
    entered = asyncio.Event()
    release = asyncio.Event()

    async def closing(sid):
        entered.set()
        await release.wait()

    harness.runner.close_session.side_effect = closing
    first = asyncio.create_task(_invoke("close"))
    async with asyncio.timeout(2):
        await entered.wait()
    second = asyncio.create_task(_invoke("admin_close"))
    await asyncio.sleep(0)
    release.set()
    replies = await asyncio.gather(first, second)
    assert [reply["status"] for reply in replies] == ["ok", "ok"]
    harness.runner.close_session.assert_awaited_once_with(SID)
    assert harness.events.qsize() == 1


@pytest.mark.parametrize("phase", ["acknowledge_close", "finish_acknowledged_close"])
async def test_cancel_after_runner_reply_preserves_close_and_event(harness, monkeypatch, phase):
    """Retry after a disconnect must not repeat the RPC or lose the close event."""
    entered = asyncio.Event()
    release = asyncio.Event()
    original = getattr(harness.store, phase)

    async def pause(*args):
        if phase == "finish_acknowledged_close":
            result = await original(*args)
        entered.set()
        await release.wait()
        if phase == "acknowledge_close":
            return await original(*args)
        return result

    monkeypatch.setattr(harness.store, phase, pause)
    first = asyncio.create_task(_invoke("close"))
    try:
        async with asyncio.timeout(5):
            await entered.wait()
        first.cancel()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert (await _invoke("admin_close"))["status"] == "ok"
    harness.runner.close_session.assert_awaited_once_with(SID)
    assert harness.events.qsize() == 1


async def test_reopen_pre_receipt_store_creates_receipt_without_changing_schema_version(harness):
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(harness.path)) as connection:
        before = connection.execute("PRAGMA user_version").fetchone()[0]
        assert not connection.execute("SELECT 1 FROM sqlite_schema WHERE name = 'session_close_receipts'").fetchone()
    _restart(harness)
    harness.runner.verify_session_access.return_value = True
    await _invoke("close")
    _restart(harness)
    receipt = harness.store.get_db().get_close_receipt(SID)
    assert (receipt["owner_user_id"], receipt["action"]) == (OWNER, "close")
    with closing(sqlite3.connect(harness.path)) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == before


async def test_unrelated_sessions_close_independently(harness):
    await harness.store.register_session("another-session", user_id=OWNER)
    both_closing = asyncio.Barrier(2)

    async def closing(_sid):
        await both_closing.wait()

    harness.runner.close_session.side_effect = closing
    async with asyncio.timeout(2):
        results = await asyncio.gather(
            _invoke("close"),
            admin.admin_close_acp_session("another-session", principal=SimpleNamespace(user_id=ADMIN)),
        )
    assert all(result["status"] == "ok" for result in results)
    assert harness.events.qsize() == 2


@pytest.mark.parametrize("action", ACTIONS)
async def test_rpc_timeout_preserves_transport_cause(harness, action):
    async def rpc_timeout(_sid):
        raise ACPTransportError("call timed out", code=-32000) from TimeoutError()

    harness.runner.close_session.side_effect = rpc_timeout
    with pytest.raises(HTTPException) as failure:
        await _invoke(action)
    assert failure.value.status_code == 504
    assert harness.audit.get_hot_cache()[-1]["metadata"]["reason_code"] == "timed_out"
    assert (await harness.store.get_session(SID)).status == "active"
    assert harness.events.empty()


async def test_unapplied_status_write_cannot_report_a_closed_session(harness):
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(harness.path)) as conn:
        conn.execute("""
            CREATE TRIGGER skip_update BEFORE UPDATE OF status ON sessions
            WHEN NEW.status='closed' BEGIN SELECT RAISE(IGNORE); END;
        """)
        with pytest.raises(HTTPException) as failed:
            await _invoke("admin_close")
        assert failed.value.status_code == 503
        assert (await harness.store.get_session(SID)).status == "active"
        assert harness.events.empty()
        conn.execute("DROP TRIGGER skip_update")
    _restart(harness)
    assert (await _invoke("close"))["status"] == "ok"
    harness.runner.close_session.assert_awaited_once_with(SID)
    assert harness.events.qsize() == 1


async def test_admin_close_http_route_maps_errors_and_service_principal(harness, monkeypatch):
    import httpx
    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(admin.router, prefix="/api/v1/admin")
    app.dependency_overrides[admin.get_auth_principal] = lambda: SimpleNamespace(user_id=None)

    harness.runner.close_session.side_effect = ACPResponseError("private runner detail")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        failed = await client.post(f"/api/v1/admin/acp/sessions/{SID}/close")
        assert failed.status_code == 502
        assert "private runner detail" not in failed.text

        harness.runner.close_session.side_effect = None
        with monkeypatch.context() as mp:
            mp.setattr(
                harness.store, "finish_acknowledged_close", AsyncMock(side_effect=RuntimeError("db down"))
            )
            storage_err = await client.post(f"/api/v1/admin/acp/sessions/{SID}/close")
        assert storage_err.status_code == 503
        assert "db down" not in storage_err.text

        ok = await client.post(f"/api/v1/admin/acp/sessions/{SID}/close")
        assert ok.status_code == 200
        assert ok.json() == {"status": "ok", "session_id": SID}
    assert harness.audit.get_hot_cache()[-1]["user_id"] == 0
