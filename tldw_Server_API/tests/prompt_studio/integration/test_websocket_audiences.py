"""Prompt Studio subscription and delivery contracts with isolated local databases."""

import json
from contextlib import nullcontext

import pytest
from fastapi import FastAPI, WebSocketDisconnect
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import prompt_studio_deps
from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_websocket as ws
from tldw_Server_API.app.core.AuthNZ import websocket_principal
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.event_broadcaster import (
    EventBroadcaster,
    EventType,
)

pytestmark = pytest.mark.integration
WS_PATH = "/api/v1/prompt-studio/ws"


@pytest.fixture
def studio(monkeypatch, tmp_path):
    databases = {}
    for owner in ("11", "22"):
        db = PromptStudioDatabase(tmp_path / f"{owner}.db", client_id="worker", tenant_user_id=owner)
        databases[owner] = db
        assert db.create_project("First", user_id=owner)["id"] == 1

    async def verify(request):
        owner = int(request.headers["x-api-key"])
        request.state._api_key_scope = "read"
        return AuthPrincipal(kind="api_key", user_id=owner, api_key_id=owner)

    monkeypatch.setattr(websocket_principal, "get_auth_principal", verify)
    monkeypatch.setattr(
        prompt_studio_deps, "managed_prompt_studio_db", lambda ctx: nullcontext(databases[ctx["user_id"]])
    )
    monkeypatch.setattr(ws, "connection_manager", ws.ConnectionManager())
    app = FastAPI()
    app.include_router(ws.router)
    try:
        with TestClient(app) as client:
            yield client, databases["11"]
    finally:
        for db in databases.values():
            db.close_connection()


def test_optimization_audience_and_public_notice(studio):
    client, db = studio
    other = db.create_project("Second", user_id="11")
    unowned = db.create_project("Unowned", user_id="22")
    optimization = db.create_optimization(
        project_id=1, name="Local", initial_prompt_id=None, optimizer_type="mcts"
    )
    events = EventBroadcaster(ws.connection_manager, db)
    headers = {"X-API-KEY": "11"}
    with (
        client.websocket_connect(WS_PATH, headers=headers) as owner,
        client.websocket_connect(WS_PATH + "/1", headers={"X-API-KEY": "22"}) as tenant,
        client.websocket_connect(f"{WS_PATH}?project_id={other['id']}", headers=headers) as unrelated,
        client.websocket_connect(WS_PATH, headers=headers) as general,
    ):
        owner.send_json({"type": "subscribe", "project_id": 1})
        assert owner.receive_json() == {"type": "subscribed", "project_id": 1}
        client.portal.call(events.broadcast_optimization_iteration, optimization["id"], 1, 2, 0.4, 0.5)
        client.portal.call(events.broadcast_optimization_iteration, 999, 2, 2, 0.6, 0.7)
        client.portal.call(events.broadcast_event, EventType.PROJECT_UPDATED, {}, [], 1)
        client.portal.call(events.broadcast_event, EventType.PROJECT_UPDATED, {}, None, unowned["id"])
        client.portal.call(events.broadcast_event, EventType.PROJECT_UPDATED, {}, None, 999)

        # A public notice marks the end of delivery without relying on receive timeouts.
        notice = {"type": "system_message", "data": {"message": "maintenance"}}
        client.portal.call(ws.connection_manager.broadcast_to_all, json.dumps(notice))
        for subscriber in (owner, general):
            event = subscriber.receive_json()
            assert event["type"] == "optimization_iteration"
            assert event["project_id"] == 1
            assert event["data"]["optimization_id"] == optimization["id"]
        for subscriber in (owner, general, tenant, unrelated):
            assert subscriber.receive_json() == notice
    assert ws.connection_manager.get_connection_count() == 0


@pytest.mark.parametrize("suffix", ["", "/1", "?project_id=1"])
def test_handshake_requires_identity(studio, suffix):
    client, _ = studio
    with pytest.raises(WebSocketDisconnect) as refused, client.websocket_connect(WS_PATH + suffix):
        pytest.fail("accepted without an identity")
    assert refused.value.code == 4401
    assert ws.connection_manager.get_connection_count() == 0


@pytest.mark.parametrize("suffix", ["/2", "?project_id=2", ""])
def test_project_access_required_before_registration_or_rebind(studio, suffix):
    client, db = studio
    assert db.create_project("Unowned", user_id="22")["id"] == 2
    with (
        pytest.raises(WebSocketDisconnect) as refused,
        client.websocket_connect(WS_PATH + suffix, headers={"X-API-KEY": "11"}) as subscriber,
    ):
        if suffix:
            pytest.fail("accepted without project access")
        subscriber.send_json({"type": "subscribe", "project_id": 2})
        subscriber.receive_json()
    assert refused.value.code == 4403
    assert ws.connection_manager.get_connection_count() == 0
