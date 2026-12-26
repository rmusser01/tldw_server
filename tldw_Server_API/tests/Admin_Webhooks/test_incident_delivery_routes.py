"""Exercise the deployed admin registry, incident routes and durable delivery worker together."""

from __future__ import annotations

import asyncio
import base64
import html
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import admin
from tldw_Server_API.app.api.v1.endpoints.admin import admin_webhooks
from tldw_Server_API.app.core.Admin_Webhooks import audit, control_plane
from tldw_Server_API.app.core.Admin_Webhooks.executor import DeliveryAttemptExecutor
from tldw_Server_API.app.core.Admin_Webhooks.reconciler import JobsDeliveryQueue
from tldw_Server_API.app.core.AuthNZ import database, email_service
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management.admin_webhooks_repository import AdminWebhookRepository
from tldw_Server_API.app.core.Security.egress import URLPolicyResult
from tldw_Server_API.app.services import admin_system_ops_service
from tldw_Server_API.tests.Admin_Webhooks.test_control_plane import (
    ReadyDeliveryCapability,
    _available_keys,
    allow_test_webhook_targets,  # noqa: F401 - fixture for the controlled target
)
from tldw_Server_API.tests.Admin_Webhooks.test_controlled_receiver_e2e import (
    TARGET_URL,
    ControlledHTTPSReceiver,
    ReceiverClock,
    _process_worker_attempt,
    _settings,
)
from tldw_Server_API.tests.Admin_Webhooks.test_event_expansion import KEY_ID, key_ring, mark_migration_ready
from tldw_Server_API.tests.Admin_Webhooks.test_recovery_backend_matrix import (
    MutableClock,
    TokenSource,
    _auth_repository,
    _jobs_manager,
    _reconciler,
    _worker_handler,
)

pytest_plugins = ("tldw_Server_API.tests._plugins.authnz_full_fixtures",)


@pytest.fixture
def mounted_admin(tmp_path, monkeypatch):
    """Mount the aggregate router with an authenticated platform administrator."""
    monkeypatch.setattr(admin_system_ops_service, "_STORE_PATH", tmp_path / "ops.json")
    monkeypatch.setattr(admin, "_emit_admin_audit_event", AsyncMock())
    monkeypatch.setattr(audit, "emit_mandatory_webhook_audit", AsyncMock())
    principal = AuthPrincipal(kind="user", user_id=7, subject="user:7", roles=["admin"], is_admin=True)
    app = FastAPI()
    app.include_router(admin.router, prefix="/api/v1")
    app.dependency_overrides[admin.router.dependencies[0].dependency] = lambda: principal
    app.dependency_overrides[admin_webhooks.get_auth_principal] = lambda: principal
    app.dependency_overrides[admin_webhooks._enforce_admin_webhook_rate_limit] = lambda: None
    return app


async def create_incident(client):
    response = await client.post(
        "/incidents", json={"title": "Queue <delayed>", "status": "open", "severity": "high", "summary": "a & b"}
    )
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.integration
async def test_email_outcomes_remain_responsive_and_replay_once(mounted_admin, monkeypatch):
    monkeypatch.setenv("TLDW_ADMIN_WEBHOOKS_MODE", "off")
    entered = asyncio.Event()
    resume = asyncio.Event()
    sent = []

    async def send(**payload):
        sent.append(payload)
        if len(sent) == 1:
            entered.set()
            await asyncio.wait_for(resume.wait(), timeout=5)
            return True
        if len(sent) == 2:
            return False
        raise RuntimeError("private transport failure")

    monkeypatch.setattr(email_service, "get_email_service", lambda: SimpleNamespace(send_email=send))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mounted_admin), base_url="http://test/api/v1/admin/"
    ) as client:
        incident = await create_incident(client)
        path = f"/incidents/{incident['id']}"
        recipients = ["first@example.com", "second@example.com", "third@example.com"]
        request = {
            "headers": {"Idempotency-Key": str(uuid4())},
            "json": {"message": "one < two & three", "recipients": recipients},
        }
        pending = asyncio.create_task(client.post(path + "/notify", **request))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            assert (await client.get("/incidents")).status_code == 200
            assert not pending.done()
        finally:
            resume.set()
            response = await pending
        assert response.status_code == 200, response.text
        assert "private transport failure" not in response.text
        outcomes = response.json()["notifications"]
        assert [item["email"] for item in outcomes] == recipients
        assert [item["status"] for item in outcomes] == ["sent", "failed", "failed"]
        replay = await client.post(path + "/notify", **request)
        assert replay.json()["replayed"] is True
        assert replay.json()["notifications"] == outcomes
        assert len(sent) == 3
        audits = [
            call.kwargs
            for call in admin._emit_admin_audit_event.await_args_list
            if call.kwargs["action"] == "incident.notify"
        ]
        assert [a["metadata"]["replayed"] for a in audits] == [False, True]
        assert all(a["metadata"]["recipient_count"] == 3 for a in audits)
        for payload in sent:
            assert "one < two & three" in payload["text_body"]
            assert payload["html_body"] == f"<pre>{html.escape(payload['text_body'])}</pre>"
        timeline = (await client.get("/incidents")).json()["items"][0]["timeline"]
        assert [e["message"] for e in timeline if e["message"].startswith("Stakeholder delivery")] == [
            "Stakeholder delivery: 1 sent, 2 failed"
        ]


async def _assert_registered_incident_reaches_signed_receiver_and_public_history(
    backend, tmp_path, test_db_pool, mounted_admin, monkeypatch
):
    ring = key_ring()
    keys = _available_keys(ring)
    monkeypatch.setenv("TLDW_ADMIN_WEBHOOKS_MODE", "on")
    monkeypatch.setenv("TLDW_ADMIN_WEBHOOK_KEYS_JSON", json.dumps({KEY_ID: base64.b64encode(b"k" * 32).decode()}))
    monkeypatch.setenv("TLDW_ADMIN_WEBHOOK_PRIMARY_KEY_ID", KEY_ID)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Admin_Webhooks.domain.evaluate_platform_webhook_url_policy",
        lambda _url: URLPolicyResult(True, resolved_ips=("93.184.216.34",)),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Admin_Webhooks.executor.evaluate_platform_webhook_url_policy",
        lambda _url: URLPolicyResult(True, resolved_ips=("93.184.216.34",)),
    )
    async with _auth_repository(backend, tmp_path=tmp_path, test_db_pool=test_db_pool) as repository:
        await mark_migration_ready(repository)
        monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=repository._pool))
        plane = control_plane.AdminWebhookControlPlane(
            repository=repository,
            settings=_settings(),
            key_ring_result=keys,
            delivery_capability=ReadyDeliveryCapability(),
        )
        monkeypatch.setattr(control_plane, "get_admin_webhook_control_plane", AsyncMock(return_value=plane))
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mounted_admin), base_url="http://test/api/v1/admin/"
        ) as client:
            registered = await client.post(
                "/webhooks",
                headers={"Idempotency-Key": str(uuid4())},
                json={"url": TARGET_URL, "event_types": ["incident.notify"]},
            )
            assert registered.status_code == 201, registered.text
            secret = registered.json()["signing_secret"]
            registration = registered.json()["registration"]
            assert registration["active"] is False
            path = f"/webhooks/{registration['id']}"
            enabled = await client.patch(
                path,
                headers={"Idempotency-Key": str(uuid4()), "If-Match": registered.headers["etag"]},
                json={"active": True},
            )
            assert enabled.status_code == 200, enabled.text
            incident = await create_incident(client)
            assert (await client.get(path + "/deliveries")).json()["total"] == 0
            notify = f"/incidents/{incident['id']}/notify-webhooks"
            request = {
                "headers": {"Idempotency-Key": str(uuid4())},
                "json": {"narrative": "Queue recovering", "expected_resource_version": incident["version"]},
            }
            accepted = await client.post(notify, **request)
            assert accepted.status_code == 202, accepted.text
            replay = await client.post(notify, **request)
            assert replay.json()["replayed"] is True
            event_id = accepted.json()["event_id"]
            assert replay.json()["event_id"] == event_id
            clock = MutableClock(datetime.now(timezone.utc))
            manager = _jobs_manager("sqlite", tmp_path=tmp_path, jobs_pg_dsn="")
            queue = JobsDeliveryQueue(manager)
            reconciler = _reconciler(repository, queue, clock, TokenSource("incident-route"))
            assert await reconciler.reconcile_enqueue_once() == 1
            job = await asyncio.to_thread(
                manager.acquire_next_job,
                domain="admin_webhooks",
                queue="delivery",
                job_type="admin_webhook_delivery",
                lease_seconds=120,
                worker_id="incident-route",
            )
            assert job is not None
            receiver = ControlledHTTPSReceiver(secret, 204)
            executor = DeliveryAttemptExecutor(egress=receiver, clock=ReceiverClock(clock))
            handler = _worker_handler(repository, ring, clock, executor, "incident-route")
            await _process_worker_attempt(manager=manager, handler=handler, acquired=job)
            assert await reconciler.reconcile_enqueue_once() == 0
            (capture,) = receiver.captures
            assert capture.signature_valid
            assert capture.headers["x-tldw-webhook-event-id"] == event_id
            assert json.loads(capture.body)["type"] == "incident.notify"
            log = await client.get(path + "/deliveries")
            assert log.status_code == 200
            assert secret not in log.text and TARGET_URL not in log.text
            assert log.json()["total"] == 1
            (item,) = log.json()["items"]
            assert item["delivery"]["event_id"] == event_id
            assert item["delivery"]["state"] == "succeeded"
            assert [attempt["state"] for attempt in item["attempts"]] == ["succeeded"]

        # Reopen an independent pool, so a RETURNING result on an uncommitted
        # connection cannot satisfy the registration or receipt assertions.
        reopened = database.DatabasePool(repository._pool.settings)
        await reopened.initialize()
        try:
            persisted = AdminWebhookRepository(reopened)
            saved = await persisted.get_registration(registration["id"])
            assert saved is not None and saved.active
            evidence = await persisted.list_delivery_history(registration["id"], limit=1)
            assert evidence.total == 1
            assert evidence.items[0].delivery.event_id == event_id
            assert evidence.items[0].attempts[0].status_code == 204
        finally:
            await reopened.close()


@pytest.mark.integration
async def test_registered_incident_reaches_signed_receiver_and_public_history_sqlite(
    tmp_path, mounted_admin, monkeypatch
):
    await _assert_registered_incident_reaches_signed_receiver_and_public_history(
        "sqlite", tmp_path, None, mounted_admin, monkeypatch
    )


@pytest.mark.integration
@pytest.mark.postgres
async def test_registered_incident_reaches_signed_receiver_and_public_history_postgres(
    tmp_path, test_db_pool, mounted_admin, monkeypatch
):
    await _assert_registered_incident_reaches_signed_receiver_and_public_history(
        "postgres", tmp_path, test_db_pool, mounted_admin, monkeypatch
    )
