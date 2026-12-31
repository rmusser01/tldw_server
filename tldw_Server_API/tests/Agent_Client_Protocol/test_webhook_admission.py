"""Mounted ACP delivery admission across independent SQLite handles and Scheduler backends."""

from __future__ import annotations

import asyncio
import hmac
import multiprocessing
import secrets
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing

import httpx
import pytest

from tldw_Server_API.app.api.v1.endpoints import acp_triggers
from tldw_Server_API.app.core.Agent_Client_Protocol.triggers import TriggerSecretManager
from tldw_Server_API.app.core.AuthNZ import account_lock
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.core.Scheduler import Scheduler, SchedulerConfig
from tldw_Server_API.app.services import admin_acp_sessions_service

pytestmark = pytest.mark.integration


@pytest.fixture
def trigger_store(tmp_path, monkeypatch):
    """Force the mounted dependency to open a separate ACP handle on each request."""
    path = tmp_path / "acp.db"
    monkeypatch.setenv("ACP_SESSIONS_DB_PATH", str(path))
    monkeypatch.setenv("ACP_TRIGGER_ENCRYPTION_KEY", TriggerSecretManager.generate_key())
    monkeypatch.setenv("ACP_WEBHOOK_MAX_PER_MINUTE", "1")
    monkeypatch.setattr(admin_acp_sessions_service, "_store", None)

    async def unlocked(owner):
        return False

    monkeypatch.setattr(account_lock, "is_user_security_locked", unlocked)
    return path


@pytest.fixture
async def scheduler(tmp_path, monkeypatch, request):
    """Leave SQLite writes buffered by default to exercise the handoff boundary."""
    from tldw_Server_API.app.core.Scheduler import scheduler as module

    url = f"sqlite:///{tmp_path}/tasks.db"
    if getattr(request, "param", "sqlite") == "postgres":
        url = request.getfixturevalue("pg_temp_db")["dsn"]
    instance = Scheduler(SchedulerConfig(database_url=url, base_path=tmp_path, write_buffer_size=10))
    await instance.start(start_workers=False)
    monkeypatch.setattr(module, "_GLOBAL_SCHEDULER", instance)
    try:
        yield instance
    finally:
        await instance.stop()


@pytest.fixture
async def delivery(trigger_store):
    """Sign real provider messages. The two triggers intentionally share their signing key."""
    from tldw_Server_API.app.main import app

    key = secrets.token_hex()
    ts = str(int(time.time()))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:

        def create(provider="github"):
            return acp_triggers._get_trigger_manager().create_trigger(
                name="Fixture",
                source_type=provider,
                owner_user_id=42,
                secret=key,
            )

        async def send(trigger, provider="github", body=b'{"kind":"issue"}', *, valid=True):
            signing = key.encode() if valid else b"wrong"
            if provider == "github":
                headers = {
                    "X-GitHub-Delivery": "delivery-1",
                    "X-Hub-Signature-256": "sha256=" + hmac.digest(signing, body, "sha256").hex(),
                }
            elif provider == "slack":
                signature = hmac.digest(signing, f"v0:{ts}:".encode() + body, "sha256")
                headers = {"X-Slack-Signature": "v0=" + signature.hex(), "X-Slack-Request-Timestamp": ts}
            else:
                signature = hmac.digest(signing, ts.encode() + b"." + body, "sha256")
                headers = {"X-Webhook-Signature": signature.hex(), "X-Webhook-Timestamp": ts}
            return await client.post(f"/api/v1/acp/triggers/webhook/{trigger}", content=body, headers=headers)

        yield create, send


@pytest.mark.parametrize("scheduler", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("provider", ["github", "slack", "generic"])
async def test_retry_across_fresh_handles_preserves_authenticated_receipt(scheduler, delivery, provider):
    create, send = delivery
    trigger = create(provider)
    assert (await send(trigger, provider, valid=False)).status_code == 403
    first = await send(trigger, provider)
    assert first.status_code == 200
    duplicate = await send(trigger, provider)
    assert duplicate.json() == first.json()
    assert (await send(trigger, provider, valid=False)).status_code == 403
    assert await scheduler.backend.get_queue_size("acp") == 1
    second = await send(create(provider), provider)
    assert second.status_code == 200
    assert first.json()["task_id"] != second.json()["task_id"]
    assert await scheduler.backend.get_queue_size("acp") == 2


async def test_concurrent_unique_events_share_one_rate_slot(scheduler, delivery):
    create, send = delivery
    trigger = create("generic")
    results = await asyncio.gather(*(send(trigger, "generic", str(i).encode()) for i in range(5)))
    assert sorted(response.status_code for response in results) == [200, 429, 429, 429, 429]
    assert (await send(create("generic"), "generic")).status_code == 200
    assert await scheduler.backend.get_queue_size("acp") == 2


async def test_concurrent_retry_cannot_claim_a_pending_submission(scheduler, delivery, monkeypatch):
    create, send = delivery
    trigger = create()
    submitting, resume = asyncio.Event(), asyncio.Event()
    submit = scheduler.submit

    async def blocked(**kwargs):
        submitting.set()
        await resume.wait()
        return await submit(**kwargs)

    monkeypatch.setattr(scheduler, "submit", blocked)
    pending = asyncio.create_task(send(trigger))
    try:
        await asyncio.wait_for(submitting.wait(), 5)
        duplicate = await asyncio.wait_for(send(trigger), 5)
    finally:
        resume.set()
        first = await pending
    assert duplicate.status_code == 503
    assert first.status_code == 200
    assert (await send(trigger)).json() == first.json()
    assert await scheduler.backend.get_queue_size("acp") == 1


@pytest.mark.parametrize("scheduler", ["sqlite", "postgres"], indirect=True)
@pytest.mark.parametrize("after_commit", [False, True])
async def test_failed_enqueue_is_retryable_with_one_scheduler_key(scheduler, delivery, after_commit, monkeypatch):
    create, send = delivery
    trigger = create()
    submit = scheduler.submit
    keys = []

    async def intermittent(**kwargs):
        keys.append(kwargs.get("idempotency_key"))
        if len(keys) == 1:
            if after_commit:
                await submit(**kwargs)
                await scheduler.write_buffer.flush()
            raise RuntimeError("lost handoff acknowledgement")
        return await submit(**kwargs)

    monkeypatch.setattr(scheduler, "submit", intermittent)
    assert (await send(trigger)).status_code == 503
    retry = await send(trigger)
    assert retry.status_code == 200
    assert (await send(trigger)).json() == retry.json()
    assert len(keys) == 2 and keys[0] and keys[0] == keys[1]
    assert await scheduler.backend.get_task_by_idempotency_key(keys[0]) == retry.json()["task_id"]
    assert await scheduler.backend.get_queue_size("acp") == 1


@pytest.mark.parametrize("source_version", [18, 19])
def test_webhook_admission_migrates_expires_and_fences_stale_claims(trigger_store, source_version):
    trigger = acp_triggers._get_trigger_manager().create_trigger(
        name="upgrade",
        source_type="generic",
        owner_user_id=42,
        secret=secrets.token_hex(),
    )
    with closing(sqlite3.connect(trigger_store)) as conn:
        conn.execute("DROP TABLE IF EXISTS webhook_deliveries")
        conn.execute(f"PRAGMA user_version = {source_version}")

    with closing(ACPSessionsDB(str(trigger_store))) as db:
        assert db.get_webhook_trigger(trigger)["name"] == "upgrade"

        def claim(event, now):
            return db.claim_webhook_delivery(trigger, event, max_per_minute=1, now=now)

        first = claim("a", 0)
        assert first.status == "claimed"
        assert claim("a", 59).status == "pending"
        assert claim("b", 59).status == "limited"
        recovered = claim("a", 60)
        assert recovered.handoff_key == first.handoff_key
        assert not db.finish_webhook_delivery(first, task_id="old", now=61)
        assert db.finish_webhook_delivery(recovered, task_id="ok", now=61)
        assert claim("a", 62).task_id == "ok"
        assert claim("b", 121).status == "claimed"
        assert claim("a", 360).task_id == "ok"
        assert claim("a", 361).handoff_key != first.handoff_key
        assert claim("c", 700).status == "claimed"
        with closing(sqlite3.connect(trigger_store)) as conn:
            assert conn.execute("SELECT count(*) FROM webhook_deliveries").fetchone()[0] == 1
            db.delete_webhook_trigger(trigger)
            assert conn.execute("SELECT count(*) FROM webhook_deliveries").fetchone()[0] == 0


def _replica_decisions(path, trigger_id):
    """Read a completed handoff and attempt a new admission in a fresh interpreter."""
    with closing(ACPSessionsDB(str(path))) as db:
        replay = db.claim_webhook_delivery(trigger_id, "first", max_per_minute=1, now=20)
        other = db.claim_webhook_delivery(trigger_id, "second", max_per_minute=1, now=20)
        return replay.task_id, other.status


def test_receipts_and_rate_slots_cross_process_boundaries(trigger_store):
    trigger_id = acp_triggers._get_trigger_manager().create_trigger(
        name="replica",
        source_type="github",
        owner_user_id=42,
        secret=secrets.token_hex(),
    )
    with closing(ACPSessionsDB(str(trigger_store))) as db:
        claimed = db.claim_webhook_delivery(trigger_id, "first", max_per_minute=1, now=10)
        assert db.finish_webhook_delivery(claimed, task_id="accepted", now=11)
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
            replica = pool.submit(_replica_decisions, trigger_store, trigger_id)
            assert replica.result(timeout=60) == ("accepted", "limited")


@pytest.mark.parametrize("value", ["", "-1", "0", "bad"])
def test_invalid_webhook_limits_retain_the_default(monkeypatch, value):
    from tldw_Server_API.app.core.config_sections.acp_webhooks import webhook_max_per_minute

    monkeypatch.setenv("ACP_WEBHOOK_MAX_PER_MINUTE", value)
    assert webhook_max_per_minute() == 60


def _create_ephemeral_github_trigger(mgr):
    import hashlib
    import hmac

    secret = secrets.token_hex()
    trigger_id = mgr.create_trigger(
        name="ephemeral",
        source_type="github",
        owner_user_id=42,
        secret=secret,
    )
    body = b'{"action":"opened"}'
    sig = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return trigger_id, body, sig


@pytest.mark.asyncio
async def test_webhook_blank_delivery_header_and_concurrent_trigger_delete(trigger_store, monkeypatch):
    mgr = acp_triggers._get_trigger_manager()
    trigger_id, body, sig = _create_ephemeral_github_trigger(mgr)

    # Whitespace-only X-GitHub-Delivery falls back to signature hash instead of collapsing blank IDs
    h_blank = mgr._delivery_hash("github", {"x-github-delivery": "   ", "x-hub-signature-256": sig})
    h_missing = mgr._delivery_hash("github", {"x-hub-signature-256": sig})
    assert h_blank == h_missing

    # Concurrent trigger delete before claim_webhook_delivery yields trigger_not_found (no IntegrityError 500)
    with closing(ACPSessionsDB(str(trigger_store))) as db:
        assert db.claim_webhook_delivery("deleted-trigger", h_missing, max_per_minute=5).status == "missing"

    monkeypatch.setenv("ACP_WEBHOOK_MAX_PER_MINUTE", "10")
    real_claim = mgr._db.claim_webhook_delivery
    monkeypatch.setattr(
        mgr._db,
        "claim_webhook_delivery",
        lambda tid, dhash, **kw: real_claim("deleted-trigger", dhash, **kw),
    )
    res_missing = await mgr.handle_webhook(
        trigger_id,
        body,
        {"X-Hub-Signature-256": sig, "X-GitHub-Delivery": "deliv-missing"},
    )
    assert res_missing == {"error": "trigger_not_found", "status": "rejected"}


@pytest.mark.asyncio
async def test_webhook_locked_claim_returns_submission_pending(trigger_store, monkeypatch):
    mgr = acp_triggers._get_trigger_manager()
    trigger_id, body, sig = _create_ephemeral_github_trigger(mgr)
    monkeypatch.setenv("ACP_WEBHOOK_MAX_PER_MINUTE", "10")

    def locked_claim(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(mgr._db, "claim_webhook_delivery", locked_claim)
    res_claim_locked = await mgr.handle_webhook(
        trigger_id,
        body,
        {"X-Hub-Signature-256": sig, "X-GitHub-Delivery": "deliv-claim-locked"},
    )
    assert res_claim_locked == {"error": "submission_pending", "status": "error"}


@pytest.mark.asyncio
async def test_webhook_locked_finish_preserves_failed_and_pending_outcomes(trigger_store, monkeypatch):
    mgr = acp_triggers._get_trigger_manager()
    trigger_id, body, sig = _create_ephemeral_github_trigger(mgr)
    monkeypatch.setenv("ACP_WEBHOOK_MAX_PER_MINUTE", "10")

    submit_outcome: list[str] = ["fail"]

    async def scripted_submit(*args, **kwargs):
        if submit_outcome[0] == "fail":
            raise RuntimeError("scheduler down")
        return "task-ok"

    def locked_finish(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(mgr, "_submit_acp_run", scripted_submit)
    monkeypatch.setattr(mgr._db, "finish_webhook_delivery", locked_finish)

    # finish_webhook_delivery sqlite3.OperationalError in finally must not mask submission_failed
    res_fail = await mgr.handle_webhook(
        trigger_id,
        body,
        {"X-Hub-Signature-256": sig, "X-GitHub-Delivery": "deliv-1"},
    )
    assert res_fail == {"error": "submission_failed", "status": "error"}

    # On successful submission, locked finish returns submission_pending (HTTP 503) rather than 500
    submit_outcome[0] = "ok"
    res_pending = await mgr.handle_webhook(
        trigger_id,
        body,
        {"X-Hub-Signature-256": sig, "X-GitHub-Delivery": "deliv-2"},
    )
    assert res_pending == {"error": "submission_pending", "status": "error"}
