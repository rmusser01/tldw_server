"""Transport admission contracts for standalone and integrated MCP JSON-RPC batches."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mcp_unified.gateway import create_gateway_app
from mcp_unified.gateway.stdio import handle_stdio_line
from mcp_unified.jsonrpc_limits import jsonrpc_batch_limit_error

from tldw_Server_API.app.api.v1.endpoints import mcp_unified_endpoint as endpoint
from tldw_Server_API.app.core.MCP_unified import get_mcp_server, jsonrpc_transport
from tldw_Server_API.app.core.MCP_unified.auth.jwt_manager import TokenData
from tldw_Server_API.app.core.MCP_unified.protocol import MCPProtocol, MCPRequest, MCPResponse
from tldw_Server_API.app.core.MCP_unified.server import MCPServer

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def batch_limit(monkeypatch):
    monkeypatch.setenv("MCP_MAX_BATCH_ITEMS", "4")


def _mixed(method):
    base = {"jsonrpc": "2.0", "method": method, "params": {}}
    return [{**base, "id": 7}, base, {**base, "id": None}, {**base, "id": "7"}]


def _assert_error(payload):
    assert payload["jsonrpc"] == "2.0"
    assert payload["id"] is None
    assert payload["error"]["code"] == -32600
    assert "result" not in payload


def _assert_order(payload):
    assert [item["id"] for item in payload] == [7, None, "7"]
    assert all("result" in item for item in payload)


def _gateway_request(runtime, transport, payload):
    if transport == "stdio":
        line = asyncio.run(handle_stdio_line(runtime, json.dumps(payload)))
        return json.loads(line) if line else None
    with TestClient(create_gateway_app(runtime, prefix="/mcp")) as client:
        if transport == "http":
            response = client.post("/mcp/request", json=payload)
            assert response.status_code in (200, 204)
            return response.json() if response.content else None
        with client.websocket_connect("/mcp/ws") as ws:
            ws.send_json(payload)
            # A second, unrelated call provides a sentinel when the first frame was silent.
            ws.send_json({"jsonrpc": "2.0", "method": "ping", "id": "next"})
            body = ws.receive_json()
            return None if isinstance(body, dict) and body.get("id") == "next" else body


@pytest.mark.parametrize("transport", ["http", "ws", "stdio"])
def test_standalone_admits_whole_batch_or_none(transport):
    runtime = SimpleNamespace(list_resources=AsyncMock(return_value=[]))
    mixed = _mixed("resources/list")
    for payload in (mixed + [mixed[1]], [mixed[1]] * 5):
        _assert_error(_gateway_request(runtime, transport, payload))
        runtime.list_resources.assert_not_awaited()

    _assert_order(_gateway_request(runtime, transport, mixed))
    assert runtime.list_resources.await_count == 4
    assert _gateway_request(runtime, transport, [mixed[1]] * 4) is None
    assert runtime.list_resources.await_count == 8
    assert _gateway_request(runtime, transport, mixed[0])["id"] == 7
    assert runtime.list_resources.await_count == 9


def test_mounted_http_checks_size_before_preparation_and_initialization(monkeypatch):
    async def handle(requests, **kwargs):
        return [MCPResponse(result={"pong": True}, id=req.id) for req in requests]

    backend = SimpleNamespace(
        initialized=False, initialize=AsyncMock(), handle_http_batch=AsyncMock(side_effect=handle)
    )
    app = FastAPI()
    app.include_router(endpoint.router, prefix="/api/v1")
    app.dependency_overrides[endpoint.get_mcp_server_dep] = lambda: backend
    app.dependency_overrides[endpoint.get_mcp_auth_context] = lambda: endpoint.McpAuthContext(
        user=TokenData(sub="1", roles=["admin"], permissions=["*"]),
        principal=None,
        api_key_info=None,
        raw_api_key=None,
    )
    parse = Mock(wraps=jsonrpc_transport.mcp_request_from_jsonrpc_payload)
    monkeypatch.setattr(jsonrpc_transport, "mcp_request_from_jsonrpc_payload", parse)
    mixed = _mixed("ping")
    path = "/api/v1/mcp/request/batch"
    with TestClient(app) as client:
        for payload in (mixed + [mixed[1]], [mixed[1]] * 5):
            response = client.post(path, json=payload)
            assert response.status_code == 200
            _assert_error(response.json())
            parse.assert_not_called()
            backend.initialize.assert_not_awaited()
            backend.handle_http_batch.assert_not_awaited()
        _assert_order(client.post(path, json=mixed).json())
        assert len(backend.handle_http_batch.await_args.args[0]) == 4
        response = client.post(path, json=[mixed[1]] * 4)
        assert response.status_code == 204
        assert response.content == b""
        assert backend.handle_http_batch.await_count == 2


def test_mounted_websocket_checks_before_dispatch_and_stays_usable(mcp_ws_client, monkeypatch):
    server = get_mcp_server()
    handler = AsyncMock(return_value={"pong": True})
    monkeypatch.setitem(server.protocol.handlers, "ping", handler)
    mixed = _mixed("ping")
    with mcp_ws_client.websocket_connect("/api/v1/mcp/ws?client_id=batch-limit") as ws:
        ws.send_json(mixed + [mixed[1]])
        _assert_error(ws.receive_json())
        handler.assert_not_awaited()
        ws.send_json([mixed[1]] * 5)
        ws.send_json(mixed)
        _assert_error(ws.receive_json())
        _assert_order(ws.receive_json())
        assert handler.await_count == 4
        ws.send_json([mixed[1]] * 4)
        ws.send_json(mixed[0])
        assert ws.receive_json()["id"] == 7
        assert handler.await_count == 9
        ws.send_json([[mixed[2]] * 4, mixed[0]])
        error, reply = ws.receive_json()
        _assert_error(error)
        assert reply["id"] == 7
        assert handler.await_count == 10


@pytest.mark.asyncio
async def test_protocol_checks_cardinality_and_does_not_dispatch_nested_arrays(monkeypatch):
    protocol = MCPProtocol()
    ping = AsyncMock(return_value={"pong": True})
    monkeypatch.setitem(protocol.handlers, "ping", ping)
    request = _mixed("ping")[0]
    response = await protocol.process_request([request] * 5)
    assert response.error.code == -32600
    ping.assert_not_awaited()
    nested = await protocol.process_request([[request] * 4])
    assert nested[0].error.code == -32600
    ping.assert_not_awaited()


@pytest.mark.asyncio
async def test_direct_http_batch_rejects_before_session_side_effects(monkeypatch):
    server = MCPServer()
    session = AsyncMock()
    monkeypatch.setattr(server, "_get_or_create_session", session)
    response = await server.handle_http_batch(
        [MCPRequest(method="ping", id=i) for i in range(5)], metadata={"session_id": "batch"}
    )
    assert response[0].error.code == -32600
    session.assert_not_awaited()


@pytest.mark.parametrize(
    "configured,limit", [(None, 100), ("", 100), ("bad", 100), ("0", 100), ("1001", 100), ("1", 1), ("1000", 1000)]
)
def test_missing_and_malformed_settings_still_enforce_bounded_limits(monkeypatch, configured, limit):
    if configured is None:
        monkeypatch.delenv("MCP_MAX_BATCH_ITEMS")
    else:
        monkeypatch.setenv("MCP_MAX_BATCH_ITEMS", configured)
    assert jsonrpc_batch_limit_error(limit) is None
    assert jsonrpc_batch_limit_error(limit + 1)
