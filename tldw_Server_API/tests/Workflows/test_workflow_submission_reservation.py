"""Workflow submission races at the daily-ledger boundary, across real content stores."""

import asyncio
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import workflows as routes
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import ResourceDailyLedger
from tldw_Server_API.app.core.Workflows import daily_ledger

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

DEFINITION = {"name": "idem", "version": 1, "steps": [{"id": "s1", "type": "log", "config": {"message": "ok"}}]}


@pytest.fixture
def submissions(workflows_dual_backend_db, monkeypatch):
    _, db = workflows_dual_backend_db
    scheduled = []

    def dispatch(engine, run_id, mode):
        scheduled.append(run_id)
        db.update_run_status(run_id, status="succeeded")

    monkeypatch.setattr(routes._Workflows.WorkflowEngine, "submit", dispatch)
    saved = db.create_definition("default", "idem", 1, "1", "private", None, [], DEFINITION)

    async def submit(kind="adhoc", key="same", *, tenant="default", user_id=1, value=1):
        args = {
            "mode": "async",
            "request": None,
            "current_user": SimpleNamespace(id=user_id, tenant_id=tenant),
            "audit_service": None,
            "db": db,
        }
        data = {"inputs": {"value": value}, "idempotency_key": key}
        if kind == "saved":
            return await routes.run_saved(saved, body=routes.RunRequest(**data), **args)
        return await routes.run_adhoc(body=routes.AdhocRunRequest(definition=DEFINITION, **data), **args)

    return db, submit, scheduled


@pytest.mark.parametrize("first,second", [("saved", "saved"), ("adhoc", "adhoc"), ("saved", "adhoc")])
async def test_simultaneous_keyed_submissions_share_run_charge_and_dispatch(
    submissions, monkeypatch, tmp_path, first, second
):
    db, submit, scheduled = submissions
    settings = get_settings().model_copy(update={"DATABASE_URL": f"sqlite:///{tmp_path / 'ledger.db'}"})
    pool = DatabasePool(settings)
    ledger = ResourceDailyLedger(pool)
    await ledger.initialize()
    started = asyncio.Event()
    release = asyncio.Event()

    async def isolated_ledger():
        started.set()
        await release.wait()
        return ledger

    monkeypatch.setattr(daily_ledger, "get_workflows_daily_ledger", isolated_ledger)
    try:
        one = asyncio.create_task(submit(first))
        await asyncio.wait_for(started.wait(), timeout=5)
        two = asyncio.create_task(submit(second, value=2))
        await asyncio.sleep(0)
        release.set()
        a, b = await asyncio.gather(one, two)
        assert a.run_id == b.run_id
        assert a.inputs == b.inputs
        assert a.workflow_id == b.workflow_id
        assert scheduled == [a.run_id]
        assert [r.run_id for r in db.list_runs(tenant_id="default")] == [a.run_id]
        assert (
            await pool.fetchval(
                "SELECT COUNT(*) FROM resource_daily_ledger WHERE category = $1",
                daily_ledger.workflows_ledger_category(),
            )
            == 1
        )
    finally:
        await pool.close()


async def test_denial_does_not_publish_and_retry_is_admitted(submissions, monkeypatch):
    db, submit, scheduled = submissions
    original = routes.workflows_runs_consume

    async def deny(*args, **kwargs):
        return SimpleNamespace(allowed=False, limit=1, used=1)

    monkeypatch.setattr(routes, "workflows_runs_consume", deny)
    with pytest.raises(HTTPException) as denied:
        await submit()
    assert denied.value.status_code == 429
    assert scheduled == []
    assert db.list_runs(tenant_id="default") == []
    monkeypatch.setattr(routes, "workflows_runs_consume", original)
    retry = await submit()
    assert scheduled == [retry.run_id]


async def test_expired_and_independent_submissions_are_new(submissions, monkeypatch):
    db, submit, scheduled = submissions
    first = await submit()
    assert (await submit()).run_id == first.run_id
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat()
    monkeypatch.setenv("WORKFLOWS_IDEMPOTENCY_TTL_HOURS", "24")
    sql = "UPDATE workflow_runs SET created_at = ? WHERE run_id = ?"
    if db.backend:
        with db.backend.transaction() as conn:
            db._execute_backend(sql, (cutoff, first.run_id), connection=conn)
    else:
        with db._conn:
            db._conn.execute(sql, (cutoff, first.run_id))
    distinct = [
        first,
        await submit(),
        await submit(tenant="other"),
        await submit(user_id=2),
        await submit(key=None),
        await submit(key=None),
    ]
    assert len({r.run_id for r in distinct}) == len(scheduled) == len(distinct)


@pytest.mark.parametrize("kind", ["saved", "adhoc"])
async def test_retry_dispatches_a_published_run_after_failed_handoff(submissions, monkeypatch, kind):
    db, submit, scheduled = submissions
    original_dispatch = routes._Workflows.WorkflowEngine.submit
    charges = []

    async def charge(user_id, run_id, **kwargs):
        charges.append(run_id)
        return SimpleNamespace(allowed=True)

    def unavailable(engine, run_id, mode):
        raise OSError("scheduler unavailable")

    monkeypatch.setattr(routes, "workflows_runs_consume", charge)
    monkeypatch.setattr(routes._Workflows.WorkflowEngine, "submit", unavailable)
    with pytest.raises(OSError, match="scheduler unavailable"):
        await submit(kind)
    [pending] = db.list_runs(tenant_id="default")
    assert pending.status == "queued"
    monkeypatch.setattr(routes._Workflows.WorkflowEngine, "submit", original_dispatch)
    replay = await submit(kind, value=2)
    assert replay.run_id == pending.run_id
    assert replay.inputs == {"value": 1}
    assert scheduled == charges == [pending.run_id]


async def test_late_admission_cannot_publish_over_its_replacement(submissions, monkeypatch):
    db, submit, scheduled = submissions
    suspended = asyncio.Event()
    finish = asyncio.Event()
    charged = []

    async def admission(user_id, run_id, *, occurred_at):
        charged.append((run_id, occurred_at))
        if len(charged) == 1:
            suspended.set()
            await finish.wait()
        return SimpleNamespace(allowed=True)

    monkeypatch.setattr(routes, "workflows_runs_consume", admission)
    slow = asyncio.create_task(submit(value=1))
    await asyncio.wait_for(suspended.wait(), timeout=5)
    sql = "UPDATE workflow_submission_reservations SET lease_until = '' WHERE run_id = ?"
    if db.backend:
        with db.backend.transaction() as conn:
            db._execute_backend(sql, (charged[0][0],), connection=conn)
    else:
        with db._conn:
            db._conn.execute(sql, (charged[0][0],))
    winner = await asyncio.wait_for(submit(value=2), timeout=5)
    finish.set()
    late = await asyncio.wait_for(slow, timeout=5)
    assert late.run_id == winner.run_id
    assert late.inputs == winner.inputs == {"value": 2}
    assert charged[0] == charged[1]
    assert scheduled == [winner.run_id]


async def test_cancelled_admission_retries_with_same_quota_receipt(submissions, monkeypatch):
    db, submit, scheduled = submissions
    entered = asyncio.Event()
    receipts = []

    async def admission(user_id, run_id, *, occurred_at):
        receipts.append((run_id, occurred_at))
        if len(receipts) == 1:
            entered.set()
            await asyncio.Future()
        return SimpleNamespace(allowed=True)

    monkeypatch.setattr(routes, "workflows_runs_consume", admission)
    cancelled = asyncio.create_task(submit())
    await asyncio.wait_for(entered.wait(), timeout=5)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    assert not db.list_runs(tenant_id="default")
    completed = await asyncio.wait_for(submit(), timeout=5)
    assert receipts[0] == receipts[1]
    assert scheduled == [completed.run_id]


async def test_healthy_slow_quota_keeps_its_submission_lease(submissions, monkeypatch):
    db, submit, scheduled = submissions
    monkeypatch.setattr(db, "SUBMISSION_LEASE_SECONDS", 0.3, raising=False)
    entered = asyncio.Event()
    finish = asyncio.Event()
    charges = []

    async def slow(user_id, run_id, **kwargs):
        charges.append(run_id)
        entered.set()
        await finish.wait()
        return SimpleNamespace(allowed=True)

    monkeypatch.setattr(routes, "workflows_runs_consume", slow)
    first = asyncio.create_task(submit(value=1))
    await asyncio.wait_for(entered.wait(), timeout=5)
    await asyncio.sleep(0.55)
    second = asyncio.create_task(submit(value=2))
    await asyncio.sleep(0.15)
    finish.set()
    a, b = await asyncio.gather(first, second)
    assert a.inputs == b.inputs == {"value": 1}
    assert scheduled == charges == [a.run_id]


async def test_cancelling_handoff_waits_for_scheduler_result(submissions, monkeypatch):
    db, submit, scheduled = submissions
    entered = threading.Event()
    finish = threading.Event()
    original = routes._Workflows.WorkflowEngine.submit

    def blocking(engine, run_id, mode):
        entered.set()
        if not finish.wait(timeout=5):
            raise RuntimeError("handoff timed out")
        original(engine, run_id, mode)

    monkeypatch.setattr(routes._Workflows.WorkflowEngine, "submit", blocking)
    first = asyncio.create_task(submit())
    assert await asyncio.to_thread(entered.wait, 5)
    first.cancel()
    second = asyncio.create_task(submit())
    await asyncio.sleep(0.05)
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    replay = await asyncio.wait_for(second, timeout=5)
    assert scheduled == [replay.run_id]
    assert db.get_run(replay.run_id).status == "succeeded"


async def test_legacy_live_run_replays_without_admission(submissions, monkeypatch):
    db, submit, scheduled = submissions
    db.create_run("legacy-run", "default", "1", {"legacy": True}, idempotency_key="same")

    async def unexpected_charge(*args, **kwargs):
        pytest.fail("live historical run reached quota")

    monkeypatch.setattr(routes, "workflows_runs_consume", unexpected_charge)
    replay = await submit()
    assert replay.run_id == "legacy-run"
    assert replay.inputs == {"legacy": True}
    assert scheduled == []


async def test_receipt_cannot_publish_for_another_scope(submissions):
    db, _, _ = submissions
    receipt = db.reserve_submission("tenant", "one", "key")
    for tenant, user, key in (("other", "one", "key"), ("tenant", "two", "key"), ("tenant", "one", "another")):
        assert db.create_run(receipt.run_id, tenant, user, {}, idempotency_key=key, reservation=receipt) is False
    assert db.get_run(receipt.run_id) is None
    assert db.create_run(receipt.run_id, "tenant", "one", {}, idempotency_key="key", reservation=receipt)
