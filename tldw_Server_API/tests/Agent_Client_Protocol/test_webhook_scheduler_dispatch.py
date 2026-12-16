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
def signed_delivery(tmp_path, monkeypatch):
    """Prepare an ordinary delivery for a trigger owned by an unlocked user."""
    from tldw_Server_API.app.main import app

    monkeypatch.setenv("ACP_SANDBOX_ENABLED", "true")
    monkeypatch.setenv("ACP_TRIGGER_ENCRYPTION_KEY", TriggerSecretManager.generate_key())
    monkeypatch.setattr(account_lock, "is_user_security_locked", AsyncMock(return_value=False))
    with closing(ACPSessionsDB(db_path=str(tmp_path / "triggers.db"))) as db:
        store = admin_acp_sessions_service.ACPSessionStore(db=db)
        monkeypatch.setattr(admin_acp_sessions_service, "_store", store)
        signing_key = secrets.token_hex()
        trigger_id = acp_triggers._get_trigger_manager().create_trigger(
            name="Dispatch test",
            source_type="generic",
            owner_user_id=42,
            secret=signing_key,
            prompt_template="{event_type}: {payload}",
            agent_config={"sandbox_enabled": True, "workspace_id": "release-notes"},
        )

        async def deliver(legacy_config=None):
            if legacy_config is not None:
                db.update_webhook_trigger(trigger_id, {"agent_config_json": legacy_config})
            body = b'{"topic":"release"}'
            timestamp = str(int(time.time()))
            signature = hmac.digest(signing_key.encode(), timestamp.encode() + b"." + body, "sha256")
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post(
                    f"/api/v1/acp/triggers/webhook/{trigger_id}",
                    content=body,
                    headers={
                        "X-Event-Type": "release-note",
                        "X-Webhook-Timestamp": timestamp,
                        "X-Webhook-Signature": signature.hex(),
                    },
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
        "sandbox_enabled": True,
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
    assert not any(
        issubclass(w.category, RuntimeWarning) and "was never awaited" in str(w.message)
        for w in recwarn
    )


@pytest.mark.parametrize(
    ("config", "error"),
    [
        ('{"model":"local-fixture"}', "unsupported_model"),
        ('{"token_budget":100}', "unsupported_token_budget"),
        ('{"sandbox_enabled":true}', "sandbox_unavailable"),
        ("{", "invalid_acp_config"),
    ],
)
async def test_signed_webhook_rejects_unsupported_stored_controls(signed_delivery, scheduler, monkeypatch, config, error):
    monkeypatch.setenv("ACP_SANDBOX_ENABLED", "false")
    response = await signed_delivery(config)
    assert response.status_code == 422, response.text
    assert response.json()["detail"] == {"status": "rejected", "error": error}
    assert (await scheduler.get_queue_status("acp"))["size"] == 0
