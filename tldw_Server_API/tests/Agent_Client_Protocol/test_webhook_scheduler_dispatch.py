"""Exercise the mounted ACP webhook through trigger lookup and Scheduler submission."""
from __future__ import annotations

import gc
import hmac
import secrets
import time
from contextlib import closing
from unittest.mock import AsyncMock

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
def signed_delivery(tmp_path, monkeypatch, request):
    """Prepare an ordinary delivery for a trigger owned by an unlocked user."""
    from tldw_Server_API.app.main import app

    monkeypatch.setenv("ACP_TRIGGER_ENCRYPTION_KEY", TriggerSecretManager.generate_key())
    monkeypatch.setattr(account_lock, "is_user_security_locked", AsyncMock(return_value=False))
    with closing(ACPSessionsDB(db_path=str(tmp_path / "triggers.db"))) as db:
        store = admin_acp_sessions_service.ACPSessionStore(db=db)
        monkeypatch.setattr(admin_acp_sessions_service, "_store", store)
        provider = getattr(request, "param", "generic")
        signing_key = secrets.token_hex()
        trigger_id = acp_triggers._get_trigger_manager().create_trigger(
            name="Dispatch test",
            source_type=provider,
            owner_user_id=42,
            secret=signing_key,
            prompt_template="{event_type}: {payload}",
            agent_config={"model": "local-fixture", "workspace_id": "release-notes"},
        )

        async def deliver(body: bytes = b'{"topic":"release"}', *, split: int | None = None):
            timestamp = str(int(time.time()))
            headers = {"X-Event-Type": "release-note"}
            key = signing_key.encode()
            if provider == "github":
                headers["X-GitHub-Delivery"] = secrets.token_hex()
                headers["X-Hub-Signature-256"] = "sha256=" + hmac.digest(key, body, "sha256").hex()
            elif provider == "slack":
                headers["X-Slack-Request-Timestamp"] = timestamp
                signed = f"v0:{timestamp}:".encode() + body
                headers["X-Slack-Signature"] = "v0=" + hmac.digest(key, signed, "sha256").hex()
            else:
                headers["X-Webhook-Timestamp"] = timestamp
                signed = timestamp.encode() + b"." + body
                headers["X-Webhook-Signature"] = hmac.digest(key, signed, "sha256").hex()

            async def stream():
                yield body[:split]
                yield body[split:]

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post(
                    f"/api/v1/acp/triggers/webhook/{trigger_id}",
                    content=body if split is None else stream(),
                    headers=headers,
                )

        yield deliver


@pytest.fixture
async def scheduler(tmp_path, monkeypatch):
    """Provide the production factory an isolated queue without running a worker."""
    from tldw_Server_API.app.core.Scheduler import scheduler as scheduler_module

    config = SchedulerConfig(database_url="memory://", base_path=tmp_path, write_buffer_size=1)
    instance = Scheduler(config)
    await instance.start(start_workers=False)
    monkeypatch.setattr(scheduler_module, "_GLOBAL_SCHEDULER", instance)
    try:
        yield instance
    finally:
        await instance.stop()


async def test_signed_webhook_enqueues_one_acp_task(signed_delivery, scheduler):
    response = await signed_delivery()

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] == "accepted"
    assert (await scheduler.get_queue_status("acp"))["size"] == 1
    task = await scheduler.get_task(result["task_id"])
    assert task is not None
    assert task.handler == "acp_run"
    assert task.queue_name == "acp"
    assert task.payload == {
        "user_id": 42,
        "prompt": 'release-note: {"topic":"release"}',
        "model": "local-fixture",
        "workspace_id": "release-notes",
    }
    assert task.metadata["user_id"] == "42"


@pytest.mark.parametrize("failure", ["factory", "submit"])
async def test_signed_webhook_redacts_scheduler_failure(
    failure, signed_delivery, scheduler, monkeypatch, recwarn
):
    failed_call = AsyncMock(side_effect=RuntimeError("fixture scheduler diagnostic"))
    if failure == "factory":
        monkeypatch.setattr("tldw_Server_API.app.core.Scheduler.get_global_scheduler", failed_call)
    else:
        monkeypatch.setattr(scheduler, "submit", failed_call)

    response = await signed_delivery()

    failed_call.assert_awaited_once()
    assert response.status_code == 503, response.text
    assert response.json()["detail"] == {"status": "error", "error": "internal_error"}
    assert "fixture scheduler diagnostic" not in response.text
    assert (await scheduler.get_queue_status("acp"))["size"] == 0
    gc.collect()
    assert not any(issubclass(w.category, RuntimeWarning) and "was never awaited" in str(w.message) for w in recwarn)


@pytest.mark.parametrize("signed_delivery", ["github", "slack", "generic"], indirect=True)
@pytest.mark.parametrize("chunked", [False, True])
async def test_signed_webhook_at_byte_limit(signed_delivery, scheduler, monkeypatch, chunked):
    """A split UTF-8 sequence, CRLF and padding must survive signing and dispatch."""
    monkeypatch.setenv("ACP_WEBHOOK_MAX_BODY_BYTES", "1024")
    body = '{"topic": "café"}\r\n'.encode().ljust(1024)
    split = body.index("é".encode()) + 1 if chunked else None
    response = await signed_delivery(body, split=split)

    assert response.status_code == 200, response.text
    task = await scheduler.get_task(response.json()["task_id"])
    assert task.handler == "acp_run"
    assert task.payload["user_id"] == 42
    assert task.payload["prompt"].encode() == b"release-note: " + body
    assert (await scheduler.get_queue_status("acp"))["size"] == 1


async def test_signed_oversized_webhook_skips_dispatch(signed_delivery, scheduler, monkeypatch):
    """Even a correctly signed delivery for an existing trigger must respect the byte limit."""
    monkeypatch.setenv("ACP_WEBHOOK_MAX_BODY_BYTES", "1024")
    response = await signed_delivery(b"x" * 1025, split=1024)
    assert response.status_code == 413
    assert (await scheduler.get_queue_status("acp"))["size"] == 0


@pytest.mark.usefixtures("signed_delivery")
@pytest.mark.parametrize(
    ("declared", "sizes", "reads"),
    [
        ("1025", [1025], 0),
        ("0001025", [512, 513], 0),
        pytest.param("9" * 5000, [512, 513], 0, id="long-declaration"),
        (None, [1025], 1),
        (None, [1025, 10], 1),
        (None, [512, 512, 1, 10], 3),
        ("1024", [1025], 1),
        ("1024", [512, 513, 10], 2),
    ],
)
async def test_oversized_webhook_stops_before_trigger_lookup(
    declared,
    sizes,
    reads,
    scheduler,
    monkeypatch,
):
    from tldw_Server_API.app.main import app

    monkeypatch.setenv("ACP_WEBHOOK_MAX_BODY_BYTES", "1024")
    db = admin_acp_sessions_service._store.get_db()
    lookup = db.get_webhook_trigger
    lookups = []

    def observe_lookup(trigger_id):
        lookups.append(trigger_id)
        return lookup(trigger_id)

    monkeypatch.setattr(db, "get_webhook_trigger", observe_lookup)
    consumed = []

    async def stream():
        for size in sizes:
            consumed.append(size)
            yield b"x" * size

    headers = {"Content-Length": declared} if declared else {}
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/acp/triggers/webhook/missing",
            content=stream(),
            headers=headers,
        )

    assert response.status_code == 413
    assert response.json()["detail"] == {"status": "rejected", "error": "payload_too_large"}
    assert consumed == sizes[:reads]
    assert lookups == []
    assert (await scheduler.get_queue_status("acp"))["size"] == 0


@pytest.mark.parametrize("signed_delivery", ["github", "slack", "generic"], indirect=True)
async def test_signed_webhook_verifies_bytes_before_rendering_text(signed_delivery, scheduler, monkeypatch):
    """Only prompt rendering may replace undecodable bytes."""
    monkeypatch.setenv("ACP_WEBHOOK_MAX_BODY_BYTES", "8")
    response = await signed_delivery(b"event: \xff", split=7)
    assert response.status_code == 200, response.text
    task = await scheduler.get_task(response.json()["task_id"])
    assert task.payload["prompt"] == "release-note: event: \ufffd"
