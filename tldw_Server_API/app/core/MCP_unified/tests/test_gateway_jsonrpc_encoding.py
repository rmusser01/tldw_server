"""Check the compatibility gateway's JSON-RPC response wire contract."""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import Mock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from mcp_unified.gateway import create_gateway_app
from mcp_unified.gateway.jsonrpc import jsonrpc_error, response_to_json
from mcp_unified.gateway.runtime import GatewayPolicyDenied, GatewayRuntime
from mcp_unified.gateway.stdio import handle_stdio_line
from pydantic import BaseModel


class _Record(BaseModel):
    """Custom values nested inside an application result."""

    amount: Decimal
    key: UUID


def _exchange(runtime: GatewayRuntime, transport: str, payload: Any) -> str | None:
    """Send a request without asking the client library to decode a response."""

    text = json.dumps(payload)
    if transport == "stdio":
        line = asyncio.run(handle_stdio_line(runtime, text + "\n"))
        if line is not None:
            assert line.endswith("\n") and line.count("\n") == 1
        return line
    with TestClient(create_gateway_app(runtime)) as client:
        if transport == "http":
            response = client.post("/mcp/request", content=text, headers={"content-type": "application/json"})
            if response.status_code == 204:
                assert not response.content
                return None
            assert response.status_code == 200
            assert response.headers["content-type"] == "application/json"
            body: str = response.text
            return body
        with client.websocket_connect("/mcp/ws") as socket:
            socket.send_text(text)
            # A probe allows checking silence without waiting for a timeout.
            socket.send_text('{"jsonrpc":"2.0","method":"ping","id":"probe"}')
            first: str = socket.receive_text()
            return None if '"id":"probe"' in first else first


@pytest.mark.parametrize("transport", ["http", "websocket", "stdio"])
@pytest.mark.parametrize("batch", [False, True])
def test_gateway_encodes_one_response_without_decoding_the_output(
    transport: str, batch: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Count complete response passes only, excluding requests and transport probes."""

    runtime = Mock(spec=GatewayRuntime)
    large_text = "é" * 65536
    result: dict[str, Any] = {"items": [large_text]}
    expected: dict[str, Any] = {"items": [large_text]}
    request = {"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "report"}, "id": None}
    success = {"jsonrpc": "2.0", "result": expected, "id": None}
    if batch:
        result["custom"] = (
            _Record(amount=Decimal("3.50"), key=UUID(int=7)),
            date(2026, 1, 2),
            datetime(2026, 1, 2, tzinfo=timezone.utc),
            Path("report"),
            Decimal("100"),
        )
        expected["custom"] = [
            {"amount": 3.5, "key": "00000000-0000-0000-0000-000000000007"},
            "2026-01-02",
            "2026-01-02T00:00:00+00:00",
            "report",
            100,
        ]
    runtime.call_tool.side_effect = [
        result,
        GatewayPolicyDenied("Denied", reason_code="blocked", provenance={"amount": Decimal("1.25")}),
    ]
    requests = [
        request,
        {"jsonrpc": "2.0", "method": "ping"},
        {"jsonrpc": "2.0", "method": "unknown", "id": 4},
        {**request, "id": "4"},
    ]
    responses = [
        success,
        {"jsonrpc": "2.0", "error": {"code": -32601, "message": "Method not found: unknown"}, "id": 4},
        {
            "jsonrpc": "2.0",
            "error": {
                "code": -32001,
                "message": "Denied",
                "data": {
                    "reason_code": "blocked",
                    "status": "denied",
                    "provenance": {"amount": 1.25},
                    "warnings": [],
                },
            },
            "id": "4",
        },
    ]
    passes: list[str] = []
    dumps, loads = json.dumps, json.loads

    def record(direction: str, value: Any) -> None:
        first = value[0] if isinstance(value, list) and value else value
        if isinstance(first, dict) and "jsonrpc" in first and "method" not in first and first.get("id") != "probe":
            passes.append(direction)

    def counted_dumps(value: Any, *args: Any, **kwargs: Any) -> str:
        text = dumps(value, *args, **kwargs)
        record("encode", value)
        return text

    def counted_loads(value: Any, *args: Any, **kwargs: Any) -> Any:
        decoded = loads(value, *args, **kwargs)
        record("decode", decoded)
        return decoded

    with monkeypatch.context() as patch:
        patch.setattr(json, "dumps", counted_dumps)
        patch.setattr(json, "loads", counted_loads)
        wire = _exchange(runtime, transport, requests if batch else request)

    assert wire is not None
    assert json.loads(wire) == (responses if batch else success)
    assert ("é" in wire) == (transport != "stdio")
    assert passes == ["encode"]


@pytest.mark.parametrize("transport", ["http", "websocket", "stdio"])
def test_gateway_notification_only_batch_is_silent(transport: str) -> None:
    """Notifications in a batch do not emit an empty array."""

    requests = [{"jsonrpc": "2.0", "method": method} for method in ("ping", "unknown")]
    assert _exchange(Mock(spec=GatewayRuntime), transport, requests) is None


def test_gateway_error_mapping_retains_nested_null_and_absent_data() -> None:
    """The mapping API distinguishes missing error data from explicit nested nulls."""

    error = jsonrpc_error(-32000, "Failure", None, data={"value": [Decimal("1.50"), None]})
    assert response_to_json(error)["error"]["data"] == {"value": [1.5, None]}
    assert "data" not in response_to_json(jsonrpc_error(-32000, "Failure", None))["error"]


def test_gateway_http_rejects_nonfinite_results() -> None:
    """The HTTP response keeps the JSONResponse restriction on nonfinite floats."""

    runtime = Mock(spec=GatewayRuntime)
    runtime.call_tool.return_value = {"measurement": float("nan")}
    with pytest.raises(ValueError, match="Out of range float values"):
        _exchange(runtime, "http", {"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "sample"}, "id": 1})
