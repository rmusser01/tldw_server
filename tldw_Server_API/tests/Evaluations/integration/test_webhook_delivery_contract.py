"""Mounted evaluation webhook outcomes and registered delivery through inert transport."""

import asyncio
import secrets
from contextlib import asynccontextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.api.v1.schemas.evaluation_schemas_unified import WebhookTestResponse
from tldw_Server_API.app.core.Evaluations import webhook_manager, webhook_transport
from tldw_Server_API.app.core.Evaluations.webhook_manager import WebhookEvent
from tldw_Server_API.app.core.Evaluations.webhook_transport import WebhookTarget
from tldw_Server_API.app.core.exceptions import EgressPolicyError, NetworkError
from tldw_Server_API.app.core.Utils import egress
from tldw_Server_API.tests.Evaluations.integration.test_webhook_multi_user_api import (
    multi_user_webhook_client as multi_user_webhook_client,
)
from tldw_Server_API.tests.Evaluations.integration.test_webhook_registration_quota import managers as managers

pytestmark = pytest.mark.integration
PATH = "/api/v1/evaluations/webhooks"
URL = "https://delivery.invalid/events"
TARGET = WebhookTarget(URL, ("93.184.216.34",))
EVENT = WebhookEvent.EVALUATION_COMPLETED
REGISTRATION = {"url": URL, "events": [EVENT.value]}


@pytest.fixture
def delivery_dns(monkeypatch):
    """Supply only DNS answers. The configured egress policy and validator still run."""
    monkeypatch.setenv("WORKFLOWS_WEBHOOK_ALLOWLIST", "delivery.invalid")
    lookups = []

    def resolve(host, **kwargs):
        assert host == "delivery.invalid"
        lookups.append(host)
        return TARGET.addresses

    monkeypatch.setattr(egress, "resolve_host_ips", resolve)
    return lookups


def bind_stream(monkeypatch, fetch):
    """Use the real bounded transport with an inert stream and observable cleanup."""
    client = webhook_transport.http_client
    monkeypatch.setattr(client, "create_async_client", lambda **kwargs: nullcontext(None))
    monkeypatch.setattr(client, "_get_client_cert_pins", lambda _client: {})

    @asynccontextmanager
    async def stream(**kwargs):
        response = await fetch(**kwargs)
        try:
            yield response, None
        finally:
            await response.aclose()

    monkeypatch.setattr(client, "_httpx_stream_io", stream)


def streamed_reply(status, text):
    """Provide a single uncompressed response chunk."""
    async def chunks():
        yield text.encode()

    return SimpleNamespace(status_code=status, headers={}, aiter_raw=chunks, aclose=AsyncMock())


def bind_manager(monkeypatch, manager):
    service = SimpleNamespace(webhook_manager=manager)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.unified_evaluation_service.get_unified_evaluation_service_for_user",
        lambda _: service,
    )


def test_registered_delivery_settings_and_persisted_outcomes(
    managers, multi_user_webhook_client, monkeypatch, delivery_dns
):
    manager, _ = managers
    client = multi_user_webhook_client
    bind_manager(monkeypatch, manager)
    fetch = AsyncMock()
    bind_stream(monkeypatch, fetch)
    sleep = AsyncMock()
    monkeypatch.setattr(webhook_manager.asyncio, "sleep", sleep)
    total = failed = 0
    for settings, outcomes, final_success in [
        ({"retry_count": 0, "timeout_seconds": 1}, [503], False),
        ({"retry_count": 1, "timeout_seconds": 300}, [503, 201], True),
        ({"retry_count": 1, "timeout_seconds": 30}, [NetworkError("temporarily unavailable"), 502], False),
        ({"retry_count": 10, "timeout_seconds": 300}, [204], True),
        ({}, [502, 502, 502, 502], False),
    ]:
        probe = streamed_reply(204, "")
        fetch.reset_mock()
        fetch.side_effect = [probe]
        delivery_dns.clear()
        response = client.post(PATH, json={**REGISTRATION, **settings})
        assert delivery_dns == ["delivery.invalid"], response.text
        fetch.assert_awaited_once()
        assert fetch.await_args.kwargs["method"] == "HEAD"
        assert fetch.await_args.kwargs["accepted_resolved_ips"] == TARGET.addresses
        probe.aclose.assert_awaited_once()
        assert response.status_code == 200, response.text
        registered = response.json()
        retries = settings.get("retry_count", 3)
        timeout = settings.get("timeout_seconds", 30)
        assert (registered["retry_count"], registered["timeout_seconds"]) == (retries, timeout)
        responses = [
            streamed_reply(code, f"reply {code}")
            if isinstance(code, int)
            else code
            for code in outcomes
        ]
        fetch.reset_mock()
        fetch.side_effect = responses
        delivery_dns.clear()
        sleep.reset_mock()
        asyncio.run(manager.send_webhook("user_1", EVENT, "example", {}))
        assert delivery_dns == ["delivery.invalid"]
        assert fetch.await_count == len(outcomes)
        assert sleep.await_count == len(outcomes) - 1
        for call in fetch.await_args_list:
            assert call.kwargs["timeout"] == timeout
            assert call.kwargs["url"] == URL
            assert call.kwargs["accepted_resolved_ips"] == TARGET.addresses
            assert call.kwargs["method"] == "POST"
        for response in responses:
            if not isinstance(response, Exception):
                response.aclose.assert_awaited_once()
        row = manager.db_adapter.fetch_one("SELECT * FROM webhook_deliveries ORDER BY id DESC LIMIT 1")
        assert (bool(row["delivered"]), row["retry_count"], row["status_code"]) == (
            final_success,
            len(outcomes) - 1,
            outcomes[-1],
        )
        assert row["response_body"] == f"reply {outcomes[-1]}"
        assert bool(row["error_message"]) is (not final_success)
        total += 1
        failed += int(not final_success)
        (record,) = asyncio.run(manager.get_webhook_status("user_1"))
        assert record["statistics"] == {
            "total_deliveries": total,
            "successful_deliveries": total - failed,
            "failed_deliveries": failed,
            "success_rate": (total - failed) / total,
        }
        (listed,) = client.get(PATH).json()
        assert (listed["failure_count"], listed["retry_count"], listed["timeout_seconds"]) == (failed, retries, timeout)
        assert listed["last_triggered"] is not None
    assert client.delete(PATH, params={"url": URL}).json() == {"status": "unregistered", "url": URL}
    assert client.delete(PATH, params={"url": URL}).json() == {"status": "unregistered", "url": URL}


@pytest.mark.parametrize(
    ("verb", "suffix", "method", "kwargs", "prefix"),
    [
        ("POST", "", "register_webhook", {"json": REGISTRATION}, "register"),
        ("GET", "", "get_webhook_status", {}, "list"),
        ("DELETE", "", "unregister_webhook", {"params": {"url": URL}}, "unregister"),
        ("POST", "/test", "test_webhook", {"json": {"url": URL}}, "test"),
    ],
)
def test_delayed_failures_keep_operation_error(
    multi_user_webhook_client, monkeypatch, verb, suffix, method, kwargs, prefix
):
    async def fail(*_args, **_kwargs):
        await asyncio.sleep(0)
        raise ValueError("private backend detail")

    bind_manager(monkeypatch, SimpleNamespace(**{method: fail}))
    response = multi_user_webhook_client.request(verb, PATH + suffix, **kwargs)
    assert response.status_code == 500
    noun = "webhooks" if verb == "GET" else "webhook"
    assert response.json() == {"detail": f"Failed to {prefix} {noun}: Invalid input provided"}


@pytest.mark.parametrize("awaitable", [False, True])
@pytest.mark.parametrize(
    ("value", "success", "code"),
    [
        (False, False, None),
        (True, True, None),
        ({"success": False, "status_code": 429}, False, 429),
        (WebhookTestResponse(success=True, status_code=204), True, 204),
    ],
)
def test_ping_preserves_manager_outcome(multi_user_webhook_client, monkeypatch, awaitable, value, success, code):
    async def resolved():
        await asyncio.sleep(0)
        return value

    manager = SimpleNamespace(test_webhook=lambda **_: resolved() if awaitable else value)
    bind_manager(monkeypatch, manager)
    response = multi_user_webhook_client.post(PATH + "/test", json={"url": URL})
    assert response.status_code == 200
    assert response.json() == {"success": success, "status_code": code, "response_time_ms": None, "error": None}


def test_failed_removal_store_is_not_reported_as_absence(managers, multi_user_webhook_client, monkeypatch):
    manager, _ = managers
    bind_manager(monkeypatch, manager)

    def unavailable(*_args):
        raise ConnectionError("private database detail")

    monkeypatch.setattr(manager.db_adapter, "fetch_one", unavailable)
    response = multi_user_webhook_client.delete(PATH, params={"url": URL})
    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to unregister webhook: Connection failed. Please try again later"}


@pytest.mark.parametrize(
    "bad", [{"retry_count": -1}, {"retry_count": 11}, {"timeout_seconds": 0}, {"timeout_seconds": 301}]
)
def test_registration_rejects_out_of_range_settings(multi_user_webhook_client, bad):
    assert multi_user_webhook_client.post(PATH, json={**REGISTRATION, **bad}).status_code == 422


def test_native_ping_sanitizes_unexpected_transport_errors(
    managers, multi_user_webhook_client, monkeypatch, delivery_dns
):
    manager, _ = managers
    asyncio.run(manager.register_webhook(user_id="user_1", url=URL, events=[EVENT], skip_validation=True))
    bind_manager(monkeypatch, manager)
    fetch = AsyncMock(side_effect=NetworkError("private endpoint detail"))
    monkeypatch.setattr(webhook_manager, "send_webhook_request", fetch)
    response = multi_user_webhook_client.post(PATH + "/test", json={"url": URL})
    assert delivery_dns == ["delivery.invalid"]
    fetch.assert_awaited_once()
    assert fetch.await_args.args[0] == TARGET
    assert response.status_code == 200
    assert response.json() == {
        "success": False,
        "status_code": None,
        "response_time_ms": None,
        "error": "Webhook test delivery failed",
    }


def test_permission_store_errors_keep_the_registration_diagnostic(managers, multi_user_webhook_client, monkeypatch):
    manager, _ = managers
    bind_manager(monkeypatch, manager)

    def unavailable(*_args):
        raise ConnectionError("private database detail")

    monkeypatch.setattr(manager.db_adapter, "fetch_one", unavailable)
    response = multi_user_webhook_client.post(PATH, json=REGISTRATION)
    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to register webhook: Connection failed. Please try again later"}


def test_stored_budget_is_bounded_and_final_transport_failure_is_counted(managers, monkeypatch, delivery_dns):
    manager, _ = managers
    registered = asyncio.run(
        manager.register_webhook(
            user_id="owner",
            url=URL,
            events=[EVENT],
            retry_count=0,
            timeout_seconds=1,
            skip_validation=True,
        )
    )
    assert registered["retry_count"] == 0
    manager.db_adapter.update(
        "UPDATE webhook_registrations SET retry_count=20, timeout_seconds=900 WHERE id=?",
        (registered["webhook_id"],),
    )
    manager.retry_delays = [0]
    fetch = AsyncMock(side_effect=NetworkError("temporary failure"))
    monkeypatch.setattr(webhook_manager, "send_webhook_request", fetch)
    asyncio.run(manager.send_webhook("owner", EVENT, "example", {}))
    row = manager.db_adapter.fetch_one(
        "SELECT * FROM webhook_deliveries WHERE webhook_id=?", (registered["webhook_id"],)
    )
    assert delivery_dns == ["delivery.invalid"]
    assert fetch.await_count == 11
    assert all(call.args[0] == TARGET for call in fetch.await_args_list)
    assert all(call.kwargs["timeout"] == 300 for call in fetch.await_args_list)
    assert (bool(row["delivered"]), row["retry_count"], row["status_code"], row["error_message"]) == (
        False,
        10,
        None,
        "temporary failure",
    )
    (status,) = asyncio.run(manager.get_webhook_status("owner"))
    assert status["statistics"]["total_deliveries"] == status["statistics"]["failed_deliveries"] == 1


@pytest.mark.parametrize("awaitable", [False, True])
def test_all_routes_call_each_manager_operation_once(multi_user_webhook_client, monkeypatch, awaitable):
    calls = []
    created = "2026-01-01T00:00:00Z"

    def bind(name, value):
        async def resolve():
            await asyncio.sleep(0)
            return value

        def run(*_args, **_kwargs):
            calls.append(name)
            return resolve() if awaitable else value

        return run

    registered = {
        "webhook_id": 1,
        "url": URL,
        "events": [EVENT.value],
        "secret": secrets.token_hex(16),
        "created_at": created,
        "status": "active",
    }
    listed = {
        "webhook_id": 1,
        "url": URL,
        "events": [EVENT.value],
        "created_at": created,
        "status": "active",
        "failure_count": 2,
    }
    manager = SimpleNamespace(
        register_webhook=bind("register", registered),
        get_webhook_status=bind("list", [listed]),
        unregister_webhook=bind("remove", False),
        test_webhook=bind("test", True),
    )
    bind_manager(monkeypatch, manager)
    client = multi_user_webhook_client
    assert client.post(PATH, json=REGISTRATION).json() == {**registered, "retry_count": 3, "timeout_seconds": 30}
    assert client.get(PATH).json() == [{**listed, "retry_count": None, "timeout_seconds": None, "last_triggered": None}]
    assert client.delete(PATH, params={"url": URL}).json() == {"status": "unregistered", "url": URL}
    assert client.post(PATH + "/test", json={"url": URL}).json()["success"] is True
    assert calls == ["register", "list", "remove", "test"]


def test_acknowledged_post_is_counted_when_response_cleanup_fails(managers, monkeypatch):
    manager, _ = managers
    job = asyncio.run(
        manager.register_webhook(
            user_id="owner",
            url=URL,
            events=[EVENT],
            retry_count=2,
            skip_validation=True,
        )
    )
    monkeypatch.setattr(
        webhook_manager.webhook_validator, "resolve_safe_delivery_target_async", AsyncMock(return_value=TARGET)
    )
    response = streamed_reply(204, "")
    response.aclose.side_effect = OSError("cleanup")
    fetch = AsyncMock(return_value=response)
    manager.retry_delays = []
    bind_stream(monkeypatch, fetch)
    asyncio.run(manager.send_webhook("owner", EVENT, "example", {}))
    fetch.assert_awaited_once()
    row = manager.db_adapter.fetch_one("SELECT * FROM webhook_deliveries WHERE webhook_id=?", (job["webhook_id"],))
    assert row["delivered"] and row["status_code"] == 204 and row["retry_count"] == 0
    (status,) = asyncio.run(manager.get_webhook_status("owner"))
    assert status["statistics"]["successful_deliveries"] == 1


def test_legacy_sqlite_timeout_uses_the_configured_default(tmp_path, monkeypatch, delivery_dns):
    manager = webhook_manager.WebhookManager(db_path=str(tmp_path / "legacy.sqlite"))
    try:
        manager.timeout = 45
        asyncio.run(
            manager.register_webhook(
                user_id="owner",
                url=URL,
                events=[EVENT],
                retry_count=0,
                skip_validation=True,
            )
        )
        manager.db_adapter.update("UPDATE webhook_registrations SET timeout_seconds=?", ("invalid",))
        reply = streamed_reply(200, "ok")
        fetch = AsyncMock(return_value=reply)
        bind_stream(monkeypatch, fetch)
        asyncio.run(manager.send_webhook("owner", EVENT, "legacy-evaluation", {}))
        fetch.assert_awaited_once()
        assert delivery_dns == ["delivery.invalid"]
        assert fetch.await_args.kwargs["accepted_resolved_ips"] == TARGET.addresses
        assert fetch.await_args.kwargs["timeout"] == 45
        reply.aclose.assert_awaited_once()
        (status,) = asyncio.run(manager.get_webhook_status("owner"))
        assert (status["retry_count"], status["timeout_seconds"]) == (0, 45)
    finally:
        manager.db_adapter.close()


def test_policy_refusal_is_terminal_even_with_retries(managers, monkeypatch):
    """Refused requests must keep the existing no-retry contract."""
    manager, _ = managers
    manager.retry_delays = []
    asyncio.run(manager.register_webhook("owner", URL, [EVENT], retry_count=2, skip_validation=True))
    monkeypatch.setattr(webhook_manager.webhook_validator, "resolve_safe_delivery_target_async", AsyncMock(return_value=TARGET))
    fetch = AsyncMock(side_effect=EgressPolicyError("blocked"))
    bind_stream(monkeypatch, fetch)
    asyncio.run(manager.send_webhook("owner", EVENT, "example", {}))
    fetch.assert_awaited_once()
    row = manager.db_adapter.fetch_one("SELECT * FROM webhook_deliveries")
    assert not row["delivered"] and row["retry_count"] == 0
    assert row["error_message"] == "Webhook destination rejected"
