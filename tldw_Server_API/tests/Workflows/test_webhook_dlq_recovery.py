"""Workflow webhook retry, contention and recovery through the store, worker and admin API."""

import asyncio
import dataclasses
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import psycopg_pool
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import workflows
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management import Workflows_DB
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.DB_Manager import create_workflows_database
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.services import workflows_webhook_dlq_service as worker


def seed(db, run_id):
    db.enqueue_webhook_dlq(
        tenant_id="tenant-" + run_id,
        run_id=run_id,
        url="https://post.test/" + run_id,
        body={"name": run_id},
    )


def admin(db):
    app = FastAPI()
    app.include_router(workflows.router)
    app.dependency_overrides[workflows._get_db] = lambda: db
    app.dependency_overrides[get_request_user] = lambda: User(
        id=1,
        username="tester",
        is_active=True,
        is_admin=True,
    )
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(
        kind="user",
        user_id=1,
        subject="tester",
        roles=["admin"],
        permissions=["workflows.runs.control"],
        is_admin=True,
    )
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://workflow.test")


@pytest.fixture
def worker_stores(workflows_dual_backend_db, request):
    """Give independent workers separate SQLite connections or PostgreSQL pools."""
    kind, db = workflows_dual_backend_db
    backend = None
    if kind == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    peer = WorkflowsDatabase(db.db_path, backend=backend)
    try:
        yield db, peer
    finally:
        peer.close()


def configure(monkeypatch, *stores):
    instances = iter(stores)
    monkeypatch.setattr(worker, "get_content_backend_instance", lambda: None)
    monkeypatch.setattr(worker, "create_workflows_database", lambda backend=None: next(instances))
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_ALLOWLIST", "post.test")
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_DLQ_INTERVAL_SEC", "1")
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_DLQ_TIMEOUT_SEC", "3")


async def closed():
    pass


def response(code):
    return SimpleNamespace(status_code=code, text="local receiver", aclose=closed)


def expire(db, dlq_id):
    """Advance the persisted lease deadline, as if the process stayed down through expiry."""
    sql = "UPDATE workflow_webhook_dlq SET next_attempt_at = ? WHERE id = ?"
    params = ("2000-01-01T00:00:00+00:00", dlq_id)
    if db.backend:
        with db.backend.transaction() as conn:
            db._execute_backend(sql, params, connection=conn)
    else:
        with db._conn:
            db._conn.execute(sql, params)


@pytest.mark.asyncio
async def test_due_worker_and_paginated_admin_rows(workflows_dual_backend_db, monkeypatch):
    _, db = workflows_dual_backend_db
    seed(db, "ready")
    seed(db, "later")
    async with admin(db) as client:
        first = await client.get("/api/v1/workflows/webhooks/dlq?limit=1")
        second = await client.get("/api/v1/workflows/webhooks/dlq?limit=1&offset=1")
        assert first.status_code == second.status_code == 200  # nosec B101 -- regression assertion
        assert first.json()["pagination"]["has_more"]  # nosec B101 -- regression assertion
        later = second.json()["items"][0]
        assert (later["tenant_id"], later["body"]) == ("tenant-later", {"name": "later"})  # nosec B101 -- regression assertion
        db.update_webhook_dlq_failure(
            dlq_id=later["id"],
            last_error="scheduled",
            attempts=1,
            next_attempt_at_iso=(datetime.now(timezone.utc) + timedelta(hours=2)).isoformat(),
        )
        assert [r["run_id"] for r in db.list_webhook_dlq_due()] == ["ready"]  # nosec B101 -- regression assertion
        configure(monkeypatch, db)
        calls = []
        stop = asyncio.Event()

        async def receive(**kwargs):
            calls.append(kwargs["json"])
            stop.set()
            return response(204)

        monkeypatch.setattr(worker, "afetch", receive)
        await asyncio.wait_for(worker.run_workflows_webhook_dlq_worker(stop), 3)
        assert calls == [{"name": "ready"}]  # nosec B101 -- regression assertion
        assert db.list_webhook_dlq_due() == []  # nosec B101 -- regression assertion
        remaining = (await client.get("/api/v1/workflows/webhooks/dlq")).json()["items"]
        assert [row["run_id"] for row in remaining] == ["later"]  # nosec B101 -- regression assertion


def test_due_selection_by_instant_around_midnight_and_with_offsets(workflows_dual_backend_db):
    _, db = workflows_dual_backend_db
    times = [
        ("last", "2025-01-01 23:59:59.999998"),
        ("first", "2025-01-02T01:59:59.999997+02:00"),
        ("tied", "2025-01-01T18:59:59.999997-05:00"),
        ("midnight", "2025-01-02T00:00:00Z"),
        ("null", None),
        ("future", "2099-01-01 00:00:00"),
    ]
    for name, when in times:
        seed(db, name)
        row = db.list_webhook_dlq_all()[-1]
        if when is not None:
            db.update_webhook_dlq_failure(dlq_id=row["id"], last_error="prior", next_attempt_at_iso=when)
    assert [row["run_id"] for row in db.list_webhook_dlq_due()] == ["first", "tied", "last", "midnight", "null"]  # nosec B101 -- regression assertion


def test_sqlite_respects_full_fraction_at_due_boundary(monkeypatch, tmp_path):
    db = WorkflowsDatabase(str(tmp_path / "fraction.db"))
    monkeypatch.setattr(Workflows_DB, "_utcnow_iso", lambda: "2026-05-02T00:00:00.123456+00:00")
    for microsecond in (123455, 123456, 123457):
        seed(db, str(microsecond))
        row = db.list_webhook_dlq_all()[-1]
        db.update_webhook_dlq_failure(
            dlq_id=row["id"],
            last_error="retry",
            next_attempt_at_iso=f"2026-05-01 20:00:00.{microsecond}-04:00",
        )
    assert [row["run_id"] for row in db.list_webhook_dlq_due()] == ["123455", "123456"]  # nosec B101 -- regression assertion


@pytest.mark.asyncio
async def test_two_workers_and_admin_share_one_live_delivery(worker_stores, monkeypatch):
    db, peer = worker_stores
    seed(db, "paused")
    [row] = db.list_webhook_dlq_all()
    configure(monkeypatch, db, peer)
    first_started, release, first_stop, second_stop = (asyncio.Event() for _ in range(4))
    calls = []

    async def receive(**kwargs):
        calls.append(kwargs["url"])
        if len(calls) == 1:
            first_started.set()
            await release.wait()
        else:
            second_stop.set()
        return response(204)

    original_list = peer.list_webhook_dlq_due

    def peer_list(**kwargs):
        rows = original_list(**kwargs)
        if not rows:
            second_stop.set()
        return rows

    monkeypatch.setattr(peer, "list_webhook_dlq_due", peer_list)
    monkeypatch.setattr(worker, "afetch", receive)
    monkeypatch.setenv("WORKFLOWS_TEST_REPLAY_SUCCESS", "true")
    monkeypatch.setenv("TEST_MODE", "true")
    task = asyncio.create_task(worker.run_workflows_webhook_dlq_worker(first_stop))
    try:
        await asyncio.wait_for(first_started.wait(), 3)
        await asyncio.wait_for(worker.run_workflows_webhook_dlq_worker(second_stop), 3)
        assert len(calls) == 1  # nosec B101 -- regression assertion
        async with admin(peer) as client:
            replay = await client.post(f"/api/v1/workflows/webhooks/dlq/{row['id']}/replay")
        assert replay.status_code == 409  # nosec B101 -- regression assertion
        [leased] = peer.list_webhook_dlq_all()
        assert leased["attempts"] == 1  # nosec B101 -- regression assertion
    finally:
        first_stop.set()
        release.set()
        await asyncio.wait_for(task, 3)
    assert peer.list_webhook_dlq_all() == []  # nosec B101 -- regression assertion


@pytest.mark.asyncio
@pytest.mark.parametrize("stale_code", [200, 503])
async def test_reclaimed_delivery_ignores_late_outcome(worker_stores, monkeypatch, stale_code):
    db, peer = worker_stores
    db.create_run(run_id="late", tenant_id="tenant-late", user_id="7", inputs={})
    seed(db, "late")
    [row] = db.list_webhook_dlq_all()
    configure(monkeypatch, db, peer)
    stops = [asyncio.Event(), asyncio.Event()]
    entered = [asyncio.Event(), asyncio.Event()]
    release = [asyncio.Event(), asyncio.Event()]
    calls = []

    async def receive(**kwargs):
        index = len(calls)
        calls.append(kwargs["json"])
        entered[index].set()
        await release[index].wait()
        return response([stale_code, 204][index])

    monkeypatch.setattr(worker, "afetch", receive)
    tasks = [asyncio.create_task(worker.run_workflows_webhook_dlq_worker(stops[0]))]
    try:
        await asyncio.wait_for(entered[0].wait(), 3)
        expire(peer, row["id"])
        tasks.append(asyncio.create_task(worker.run_workflows_webhook_dlq_worker(stops[1])))
        await asyncio.wait_for(entered[1].wait(), 3)
        [replacement] = peer.list_webhook_dlq_all()
        stops[0].set()
        release[0].set()
        await asyncio.wait_for(tasks[0], 3)
        assert peer.list_webhook_dlq_all() == [replacement]  # nosec B101 -- regression assertion
        assert db.get_events("late", types=["webhook_delivery"]) == []  # nosec B101 -- regression assertion
        assert replacement["attempts"] == 2  # nosec B101 -- regression assertion
        assert peer.list_webhook_dlq_due() == []  # nosec B101 -- regression assertion
    finally:
        for stopped in stops + release:
            stopped.set()
        await asyncio.gather(*tasks)
    [delivery] = db.get_events("late", types=["webhook_delivery"])
    assert delivery["payload_json"]["status"] == "delivered"  # nosec B101 -- regression assertion
    assert calls == [{"name": "late"}, {"name": "late"}]  # nosec B101 -- regression assertion
    assert peer.list_webhook_dlq_all() == []  # nosec B101 -- regression assertion


@pytest.mark.asyncio
@pytest.mark.parametrize("max_attempts", [1, 2])
async def test_cancelled_worker_recovers_within_attempt_budget(worker_stores, monkeypatch, max_attempts):
    db, peer = worker_stores
    seed(db, "cancelled")
    [row] = db.list_webhook_dlq_all()
    configure(monkeypatch, db, peer)
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_DLQ_MAX_ATTEMPTS", str(max_attempts))
    entered, stop = asyncio.Event(), asyncio.Event()
    calls = []

    async def receive(**kwargs):
        calls.append(kwargs["json"])
        if len(calls) == 1:
            entered.set()
            await asyncio.Event().wait()
        stop.set()
        return response(204)

    monkeypatch.setattr(worker, "afetch", receive)
    pending = asyncio.create_task(worker.run_workflows_webhook_dlq_worker(asyncio.Event()))
    try:
        await asyncio.wait_for(entered.wait(), 3)
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
    assert not peer.list_webhook_dlq_due()  # nosec B101 -- regression assertion
    expire(peer, row["id"])
    original_list = peer.list_webhook_dlq_due

    def until_parked(**kwargs):
        rows = original_list(**kwargs)
        if not rows:
            stop.set()
        return rows

    monkeypatch.setattr(peer, "list_webhook_dlq_due", until_parked)
    await asyncio.wait_for(worker.run_workflows_webhook_dlq_worker(stop), 3)
    assert len(calls) == max_attempts  # nosec B101 -- regression assertion
    if max_attempts == 1:
        [parked] = peer.list_webhook_dlq_all()
        assert parked["attempts"] == 1 and "max_attempts" in parked["last_error"]  # nosec B101 -- regression assertion
    else:
        assert peer.list_webhook_dlq_all() == []  # nosec B101 -- regression assertion


def test_version_nine_preserves_existing_retry_and_installs_lease(workflows_dual_backend_db):
    _, db = workflows_dual_backend_db
    seed(db, "legacy")
    drop = "ALTER TABLE workflow_webhook_dlq DROP COLUMN lease_token"
    downgrade = "UPDATE workflow_schema_version SET version = 9"
    if db.backend:
        with db.backend.transaction() as conn:
            db._execute_backend(drop, connection=conn)
            db._execute_backend(downgrade, connection=conn)
    else:
        with db._conn:
            db._conn.execute(drop)
            db._conn.execute(downgrade)
    reopened = WorkflowsDatabase(db.db_path, backend=db.backend)
    [legacy] = reopened.list_webhook_dlq_due()
    token = reopened.claim_webhook_dlq(dlq_id=legacy["id"], attempts=0, timeout=3)
    assert token and reopened.list_webhook_dlq_due() == []  # nosec B101 -- regression assertion
    assert reopened.delete_webhook_dlq(dlq_id=legacy["id"], lease_token=token)  # nosec B101 -- regression assertion


def test_simultaneous_sqlite_legacy_startup_preserves_waiting_retry(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    path = str(tmp_path / "legacy-startup.sqlite")
    db = WorkflowsDatabase(path)
    seed(db, "waiting")
    with db._conn:
        db._conn.execute("ALTER TABLE workflow_webhook_dlq DROP COLUMN lease_token")
        db._conn.execute("UPDATE workflow_schema_version SET version = 9")
    db.close()

    observed = Barrier(2, timeout=5)
    original = WorkflowsDatabase._get_sqlite_schema_version

    def observe_same_revision(self):
        version = original(self)
        observed.wait()
        return version

    monkeypatch.setattr(WorkflowsDatabase, "_get_sqlite_schema_version", observe_same_revision)

    def start(_):
        with_db = WorkflowsDatabase(path)
        try:
            return [row["run_id"] for row in with_db.list_webhook_dlq_due()]
        finally:
            with_db.close()

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(start, range(2))) == [["waiting"], ["waiting"]]  # nosec B101 -- regression assertion


@pytest.mark.asyncio
async def test_workers_compete_after_both_read_the_same_due_snapshot(worker_stores, monkeypatch):
    db, peer = worker_stores
    db.create_run(run_id="race", tenant_id="tenant-race", user_id="17", inputs={})
    seed(db, "race")
    configure(monkeypatch, db, peer)
    both_read, missed, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    observed, sent = [], []
    stops = [asyncio.Event(), asyncio.Event()]

    async def owner_check(user_id):
        observed.append(user_id)
        if len(observed) == 2:
            both_read.set()
        await both_read.wait()
        return False

    async def receive(**kwargs):
        sent.append(kwargs["json"])
        await release.wait()
        return response(204)

    def monitor(store, stop):
        original = store.list_webhook_dlq_due

        def poll(**kwargs):
            rows = original(**kwargs)
            if not rows:
                stop.set()
                missed.set()
            return rows

        monkeypatch.setattr(store, "list_webhook_dlq_due", poll)

    monkeypatch.setattr(worker.blocked_owners, "owner_blocked_async", owner_check)
    monkeypatch.setattr(worker, "afetch", receive)
    monitor(db, stops[0])
    monitor(peer, stops[1])
    tasks = [asyncio.create_task(worker.run_workflows_webhook_dlq_worker(stop)) for stop in stops]
    try:
        await asyncio.wait_for(missed.wait(), 3)
        assert len(observed) == 2 and sent == [{"name": "race"}]  # nosec B101 -- regression assertion
    finally:
        for stop in stops:
            stop.set()
        release.set()
        await asyncio.gather(*tasks)
    assert db.list_webhook_dlq_all() == []  # nosec B101 -- regression assertion


@pytest.mark.asyncio
async def test_manual_replay_bypasses_backoff_for_an_unclaimed_row(workflows_dual_backend_db, monkeypatch):
    _, db = workflows_dual_backend_db
    seed(db, "operator")
    [row] = db.list_webhook_dlq_all()
    db.update_webhook_dlq_failure(
        dlq_id=row["id"], last_error="previous", attempts=8, next_attempt_at_iso=worker._EXHAUSTED_AT
    )
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("WORKFLOWS_TEST_REPLAY_SUCCESS", "true")
    async with admin(db) as client:
        reply = await client.post(f"/api/v1/workflows/webhooks/dlq/{row['id']}/replay")
    assert reply.status_code == 200 and reply.json() == {"ok": True, "simulated": True}  # nosec B101 -- regression assertion
    assert db.list_webhook_dlq_all() == []  # nosec B101 -- regression assertion


@pytest.mark.asyncio
async def test_unsaved_attempt_cannot_send_and_remains_retryable(workflows_dual_backend_db, monkeypatch):
    backend, db = workflows_dual_backend_db
    seed(db, "write-failure")
    if backend == "postgres":
        prevent = "ALTER TABLE workflow_webhook_dlq ADD CONSTRAINT reject_attempt CHECK (attempts = 0)"
        allow = "ALTER TABLE workflow_webhook_dlq DROP CONSTRAINT reject_attempt"
    else:
        prevent = (
            "CREATE TRIGGER reject_attempt BEFORE UPDATE ON workflow_webhook_dlq WHEN NEW.attempts > 0 "
            "BEGIN SELECT RAISE(ABORT, 'failed attempt write'); END"
        )
        allow = "DROP TRIGGER reject_attempt"

    def apply(sql):
        if db.backend:
            with db.backend.transaction() as conn:
                db._execute_backend(sql, connection=conn)
        else:
            with db._conn:
                db._conn.execute(sql)

    apply(prevent)
    configure(monkeypatch, db, db)
    stop = asyncio.Event()
    sends = []

    async def receive(**kwargs):
        sends.append(kwargs["json"])
        stop.set()
        return response(204)

    real_claim = db.claim_webhook_dlq

    def observe_claim(**kwargs):
        try:
            return real_claim(**kwargs)
        finally:
            stop.set()

    monkeypatch.setattr(worker, "afetch", receive)
    with monkeypatch.context() as attempt:
        attempt.setattr(db, "claim_webhook_dlq", observe_claim)
        await asyncio.wait_for(worker.run_workflows_webhook_dlq_worker(stop), 3)
    [unclaimed] = db.list_webhook_dlq_due()
    assert not sends and unclaimed["attempts"] == 0  # nosec B101 -- rejected transaction has no side effect.
    apply(allow)
    stop.clear()
    await asyncio.wait_for(worker.run_workflows_webhook_dlq_worker(stop), 3)
    assert sends == [{"name": "write-failure"}]  # nosec B101 -- a healthy restart sends exactly once.
    assert db.list_webhook_dlq_all() == []  # nosec B101 -- committed success retired the delivery.


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [0, -1])
async def test_empty_batch_cannot_select_or_send_the_entire_queue(workflows_dual_backend_db, monkeypatch, batch):
    _, db = workflows_dual_backend_db
    seed(db, "disabled")
    configure(monkeypatch, db)
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_DLQ_BATCH", str(batch))
    stop, sends = asyncio.Event(), []
    real_poll = db.list_webhook_dlq_due

    def poll(**kwargs):
        rows = real_poll(**kwargs)
        if not rows:
            stop.set()
        return rows

    async def receive(**kwargs):
        sends.append(kwargs["json"])
        stop.set()
        return response(204)

    monkeypatch.setattr(db, "list_webhook_dlq_due", poll)
    monkeypatch.setattr(worker, "afetch", receive)
    await asyncio.wait_for(worker.run_workflows_webhook_dlq_worker(stop), 3)
    assert not sends  # nosec B101 -- an empty batch must leave the queue alone.
    assert [row["attempts"] for row in db.list_webhook_dlq_all()] == [0]  # nosec B101 -- no attempt was charged.


@pytest.mark.asyncio
async def test_a_failed_run_lookup_holds_the_retry_and_the_worker_goes_on(workflows_dual_backend_db, monkeypatch):
    """A lookup error delivers nothing and spends no attempt; the loop waits one interval (TASK-15894)."""
    kind, db = workflows_dual_backend_db
    seed(db, "unread")
    seed(db, "read")  # no run row: a lookup that finds no run still delivers
    configure(monkeypatch, db)
    failure = (
        psycopg_pool.PoolTimeout("couldn't get a connection")
        if kind == "postgres"
        else sqlite3.OperationalError("database is locked")
    )
    real_get_run, real_due = db.get_run, db.list_webhook_dlq_due
    calls, passes, stop = [], [], asyncio.Event()

    def lookup(run_id):
        if run_id == "unread":
            raise failure
        return real_get_run(run_id)

    def two_passes(**kwargs):
        passes.append(time.monotonic())
        if len(passes) == 2:
            stop.set()
        return real_due(**kwargs)

    async def receive(**kwargs):
        calls.append(kwargs["json"])
        return response(204)

    monkeypatch.setattr(db, "get_run", lookup)
    monkeypatch.setattr(db, "list_webhook_dlq_due", two_passes)
    monkeypatch.setattr(worker, "afetch", receive)
    await asyncio.wait_for(worker.run_workflows_webhook_dlq_worker(stop), 5)
    assert calls == [{"name": "read"}]  # nosec B101 -- regression assertion
    [row] = db.list_webhook_dlq_all()
    assert (row["run_id"], row["attempts"]) == ("unread", 0)  # nosec B101 -- regression assertion
    assert [r["id"] for r in real_due()] == [row["id"]]  # nosec B101 -- not claimed: a claim leases it
    assert passes[1] - passes[0] >= 0.9  # nosec B101 -- the loop waited its 1 s interval


@pytest.mark.asyncio
@pytest.mark.parametrize("max_attempts", [8, 1], ids=["backoff", "exhausted"])
async def test_retry_is_not_due_early_in_a_session_east_of_utc(pg_database_config, tmp_path, monkeypatch, max_attempts):
    # A startup option: check-in runs RESET ALL, which would undo a SET.
    config = dataclasses.replace(
        pg_database_config,
        connection_string=pg_database_config.postgres_connection_string() + " options='-c TimeZone=Asia/Tokyo'",
    )
    backend = DatabaseBackendFactory.create_backend(config)
    db = create_workflows_database(db_path=tmp_path / "east.db", backend=backend)
    try:
        assert db.backend.execute("SELECT current_setting('TimeZone') AS tz").rows[0]["tz"] == "Asia/Tokyo"  # nosec B101 -- positive control
        seed(db, "east")
        configure(monkeypatch, db)
        monkeypatch.setenv("WORKFLOWS_WEBHOOK_DLQ_MAX_ATTEMPTS", str(max_attempts))
        monkeypatch.setenv("WORKFLOWS_WEBHOOK_DLQ_BASE_SEC", "600")
        stop = asyncio.Event()

        async def refuse(**kwargs):
            stop.set()
            return response(503)

        monkeypatch.setattr(worker, "afetch", refuse)
        await asyncio.wait_for(worker.run_workflows_webhook_dlq_worker(stop), 5)
        assert db.list_webhook_dlq_due() == []  # nosec B101 -- regression assertion
        [row] = db.list_webhook_dlq_all()
        assert row["attempts"] == 1  # nosec B101 -- regression assertion
        assert row["next_attempt_at"] > datetime.now(timezone.utc) + timedelta(seconds=590)  # nosec B101 -- regression assertion
    finally:
        db.close()
        backend.get_pool().close_all()


@pytest.mark.asyncio
async def test_a_pool_checkout_timeout_does_not_end_the_worker(pg_database_config, tmp_path, monkeypatch):
    config = dataclasses.replace(pg_database_config, pool_size=1, pool_timeout=0.3)
    backend = DatabaseBackendFactory.create_backend(config)
    db = create_workflows_database(db_path=tmp_path / "held.db", backend=backend)
    try:
        seed(db, "held")
        configure(monkeypatch, db)
        pool = backend.get_pool()
        held = pool.get_connection()
        with pytest.raises(psycopg_pool.PoolTimeout):  # positive control: the pool is exhausted
            pool.get_connection()
        asyncio.get_running_loop().call_later(1.0, pool.return_connection, held)
        calls, stop = [], asyncio.Event()

        async def receive(**kwargs):
            calls.append(kwargs["json"])
            stop.set()
            return response(204)

        monkeypatch.setattr(worker, "afetch", receive)
        await asyncio.wait_for(worker.run_workflows_webhook_dlq_worker(stop), 5)
        assert calls == [{"name": "held"}]  # nosec B101 -- regression assertion
        assert db.list_webhook_dlq_all() == []  # nosec B101 -- regression assertion
    finally:
        db.close()
        backend.get_pool().close_all()
