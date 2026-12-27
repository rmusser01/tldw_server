"""Offline smoke contracts for bounded JSON-RPC reads and provider results."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI
from mcp_unified.smoke import (
    InProcessFastApiTransport,
    InProcessGatewayTransport,
    LiveHttpTransport,
    McpSmokeTransportError,
    SmokeFixtureGatewayRuntime,
    report_to_json,
    run_real_world_scenario,
    transports,
)
from starlette.responses import Response

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

_PING: dict[str, object] = {"jsonrpc": "2.0", "method": "ping", "id": 1}


class _Chunks(httpx.AsyncByteStream):
    """Record which chunks the application consumed and when it released the stream."""

    def __init__(self, *chunks: bytes | httpx.ReadError) -> None:
        self.chunks = chunks
        self.reads = 0
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            self.reads += 1
            if isinstance(chunk, httpx.ReadError):
                raise chunk
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


async def test_limit_stops_on_first_crossing_before_json_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    body = _Chunks(b'{"x":', b"123}", b"never read")
    response = httpx.Response(200, stream=body)
    parser = Mock(wraps=json)
    monkeypatch.setattr(transports, "json", parser)

    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: response)) as client:
        transport = LiveHttpTransport("https://mcp.test/request", http_client=client, response_max_bytes=8)
        with pytest.raises(McpSmokeTransportError, match="response_too_large") as failure:
            await transport.request(_PING)
        assert failure.value.method == "ping"  # nosec B101
        assert body.reads == 2  # nosec B101
        assert body.closed  # nosec B101
        parser.loads.assert_not_called()


@pytest.mark.parametrize(
    "status,reason", [(400, "transport_http_status"), (503, "transport_retry_skipped_non_idempotent")]
)
async def test_http_errors_discard_body_without_retrying_tool_calls(status: int, reason: str) -> None:
    body = _Chunks(b"x" * 32, b"more")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(status, stream=body))
    ) as client:
        transport = LiveHttpTransport(
            "https://mcp.test/request", http_client=client, response_max_bytes=8, max_retries=1, retry_methods={"ping"}
        )
        with pytest.raises(McpSmokeTransportError, match=reason) as failure:
            await transport.request(dict(_PING, method="tools/call"))
        assert failure.value.status_code == status  # nosec B101
        assert body.closed and body.reads == 0  # nosec B101


@pytest.mark.parametrize("status", [503, 200])
async def test_safe_retry_closes_first_response_before_exact_limit_success(status: int) -> None:
    first = _Chunks(b"x" * 32, b"more") if status == 503 else _Chunks(b"{", httpx.ReadError("interrupted"))
    second = _Chunks(b'{"x":', b"12}")
    calls = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(status, stream=first)
        assert first.closed  # nosec B101
        return httpx.Response(200, stream=second)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        transport = LiveHttpTransport(
            "https://mcp.test/request", http_client=client, response_max_bytes=8, max_retries=1, retry_methods={"ping"}
        )
        assert await transport.request(_PING) == {"x": 12}  # nosec B101
        assert first.reads == (0 if status == 503 else 2)  # nosec B101
        assert second.closed and calls == 2  # nosec B101


async def test_notification_204_closes_without_reading_body() -> None:
    body = _Chunks(b"ignored")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(204, stream=body))
    ) as client:
        transport = LiveHttpTransport("https://mcp.test/request", http_client=client)
        assert await transport.notify({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None  # nosec B101
        assert body.closed and body.reads == 0  # nosec B101


async def test_inprocess_adapter_enforces_decoded_bytes_at_json_boundary() -> None:
    app = FastAPI()

    @app.post("/rpc")
    async def rpc() -> Response:
        return Response('{"x":"é"}', media_type="application/json")

    transport = InProcessFastApiTransport(app, request_path="/rpc", response_max_bytes=9)
    try:
        with pytest.raises(McpSmokeTransportError, match="response_too_large"):
            await transport.request(_PING)
        transport.response_max_bytes = 10
        assert await transport.request(_PING) == {"x": "é"}  # nosec B101
    finally:
        await transport.close()


@pytest.fixture
def provider_key_env(monkeypatch: pytest.MonkeyPatch) -> str:
    """Set the provider key only for scenarios requesting a configured provider."""
    name = "TLDW_MCP_TEST_PROVIDER"
    monkeypatch.setenv(name, "fixture-key")
    return name


async def _provider_report(
    tmp_path: Path, provider_key_env: str, response: httpx.Response
) -> tuple[bool, dict[str, Any]]:
    """Run the complete strict artifact scenario using only local fixtures."""
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: response)) as client:
        report = await run_real_world_scenario(
            InProcessGatewayTransport(SmokeFixtureGatewayRuntime(artifact_root=tmp_path)),
            mode="strict",
            artifact_dir=tmp_path,
            real_llm_provider="openai-compatible",
            real_llm_api_key_env=provider_key_env,
            real_llm_base_url="https://provider.test/v1",
            real_llm_model="test-model",
            real_llm_http_client=client,
        )
    result: dict[str, Any] = report_to_json(report)
    rendered = json.dumps(result)
    assert "fixture-key" not in rendered  # nosec B101
    assert "private-response" not in rendered  # nosec B101
    return result["ok"], next(item for item in result["steps"] if item["name"] == "real LLM")


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"unrelated": "private-response"},
        {"choices": "private-response"},
        {"choices": []},
        {"choices": [None, {"message": {"content": "later"}}]},
        {"choices": [{"message": "private-response"}]},
        {"choices": [{"message": {"content": ["private-response"]}}]},
        {"choices": [{"message": {"content": None}}]},
        {"choices": [{"message": {"content": ""}}]},
        {"choices": [{"message": {"content": "  \t\n"}}]},
    ],
)
async def test_strict_scenario_fails_unusable_first_choice(
    tmp_path: Path, provider_key_env: str, payload: object
) -> None:
    passed, step = await _provider_report(tmp_path, provider_key_env, httpx.Response(200, json=payload))
    assert passed is False  # nosec B101
    assert step["status"] == "failed"  # nosec B101
    assert step["reason_code"] == "real_llm_invalid_response"  # nosec B101
    assert step["result_summary"] is None  # nosec B101


@pytest.mark.parametrize("reason", ["stop", None, "private-response", {"provider": "private-response"}])
async def test_valid_text_reports_metadata_only(tmp_path: Path, provider_key_env: str, reason: object) -> None:
    choice = {"message": {"content": "private-response"}, "finish_reason": reason}
    passed, step = await _provider_report(tmp_path, provider_key_env, httpx.Response(200, json={"choices": [choice]}))
    assert passed is True  # nosec B101
    assert step["result_summary"] == {  # nosec B101
        "kind": "dict",
        "provider": "openai-compatible",
        "model": "test-model",
        "choice_count": 1,
        "response_chars": len("private-response"),
        "finish_reason": "stop" if reason == "stop" else None,
    }


async def test_provider_http_error_retains_call_failure(tmp_path: Path, provider_key_env: str) -> None:
    passed, step = await _provider_report(tmp_path, provider_key_env, httpx.Response(503, text="private-response"))
    assert passed is False  # nosec B101
    assert step["reason_code"] == "real_llm_call_failed"  # nosec B101


async def test_provider_invalid_json_is_a_contract_failure(tmp_path: Path, provider_key_env: str) -> None:
    passed, step = await _provider_report(tmp_path, provider_key_env, httpx.Response(200, text="private-response"))
    assert passed is False  # nosec B101
    assert step["reason_code"] == "real_llm_invalid_response"  # nosec B101


async def test_unconfigured_provider_still_skips_in_strict_mode(tmp_path: Path) -> None:
    report = await run_real_world_scenario(
        InProcessGatewayTransport(SmokeFixtureGatewayRuntime(artifact_root=tmp_path)),
        mode="strict",
        artifact_dir=tmp_path,
    )
    step = next(item for item in report.steps if item.name == "real LLM")
    assert report.ok and step.ok  # nosec B101
    assert step.reason_code == "not_configured"  # nosec B101
