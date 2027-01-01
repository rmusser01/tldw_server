"""
Integration tests for /api/v1/chat/completions using Anthropic adapter native HTTP.

Behavior:
- If ANTHROPIC_API_KEY is set, make a real API call via the adapter.
- Otherwise, replace the adapter HTTP client to avoid network and keep deterministic behavior.
"""

from __future__ import annotations

import os
from typing import Any

import pytest

NETWORK_TESTS_ENABLED = os.getenv("ENABLE_NETWORK_TESTS", "").lower() in {"1", "true", "yes", "y", "on"}

_AUTH_HEADERS = {"Authorization": f"Bearer {os.environ.get('SINGLE_USER_API_KEY', 'test-api-key-12345')}"}

class _FakeResponse:
    def __init__(self, status_code: int = 200, json_obj: dict[str, Any] | None = None, lines: list[str] | None = None):
        self.status_code = status_code
        self._json = json_obj or {"type": "message", "content": [{"type": "text", "text": "ok"}], "usage": {"input_tokens": 1, "output_tokens": 1}}
        self._lines = lines or [
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"a\"}}",
            "data: [DONE]",
        ]

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx
            req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
            resp = httpx.Response(self.status_code, request=req)
            raise httpx.HTTPStatusError("err", request=req, response=resp)

    def json(self):
        return self._json

    def iter_lines(self):
        yield from self._lines


class _FakeStreamCtx:
    def __init__(self, r: _FakeResponse):
        self._r = r

    def __enter__(self):
        return self._r

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeClient:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def post(self, url: str, json: dict[str, Any], headers: dict[str, str]):
        return _FakeResponse(200)

    def stream(self, method: str, url: str, json: dict[str, Any], headers: dict[str, str]):
        return _FakeStreamCtx(_FakeResponse(200))


@pytest.fixture(autouse=True)
def _enable_native(monkeypatch):
    monkeypatch.setenv("LLM_ADAPTERS_NATIVE_HTTP_ANTHROPIC", "1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1")
    # Avoid TEST_MODE mock path so endpoint calls provider
    monkeypatch.delenv("TEST_MODE", raising=False)
    monkeypatch.setenv("LOGURU_LEVEL", "ERROR")
    yield


def _payload(stream: bool = False):
    return {
        "api_provider": "anthropic",
        "model": "claude-sonnet",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": stream,
    }


def test_chat_completions_anthropic_native_non_streaming(monkeypatch, client_user_only):
    real = os.getenv("ANTHROPIC_API_KEY") if NETWORK_TESTS_ENABLED else None
    if real:
        client = client_user_only
        r = client.post("/api/v1/chat/completions", json=_payload(stream=False), headers=_AUTH_HEADERS)
        assert r.status_code == 200
        data = r.json()
        assert data.get("object") == "chat.completion"
        assert isinstance(data.get("choices"), list)
    else:
        # Mock httpx client to avoid network when no key
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        import tldw_Server_API.app.core.LLM_Calls.providers.anthropic_adapter as anthropic_mod
        monkeypatch.setattr(anthropic_mod, "http_client_factory", lambda *a, **k: _FakeClient())

        client = client_user_only
        r = client.post("/api/v1/chat/completions", json=_payload(stream=False), headers=_AUTH_HEADERS)
        assert r.status_code == 200
        data = r.json()
        assert data["object"] == "chat.completion"


def test_chat_completions_anthropic_native_streaming(monkeypatch, client_user_only):
    real = os.getenv("ANTHROPIC_API_KEY") if NETWORK_TESTS_ENABLED else None
    if real:
        client = client_user_only
        with client.stream("POST", "/api/v1/chat/completions", json=_payload(stream=True), headers=_AUTH_HEADERS) as resp:
            assert resp.status_code == 200
            ct = resp.headers.get("content-type", "").lower()
            assert ct.startswith("text/event-stream")
            lines = list(resp.iter_lines())
            assert any(l.startswith("data: ") and "[DONE]" not in l for l in lines)
            assert sum(1 for l in lines if l.strip().lower() == "data: [done]") == 1
    else:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        import tldw_Server_API.app.core.LLM_Calls.providers.anthropic_adapter as anthropic_mod
        monkeypatch.setattr(anthropic_mod, "http_client_factory", lambda *a, **k: _FakeClient())

        client = client_user_only
        with client.stream("POST", "/api/v1/chat/completions", json=_payload(stream=True), headers=_AUTH_HEADERS) as resp:
            assert resp.status_code == 200
            ct = resp.headers.get("content-type", "").lower()
            assert ct.startswith("text/event-stream")
            lines = list(resp.iter_lines())
            assert any(l.startswith("data: ") and "[DONE]" not in l for l in lines)
            assert sum(1 for l in lines if l.strip().lower() == "data: [done]") == 1


def test_chat_completions_streams_required_anthropic_tool(monkeypatch, client_user_only):
    import json

    from tldw_Server_API.app.core.LLM_Calls.providers import anthropic_adapter
    from tldw_Server_API.app.core.LLM_Calls.sse import sse_data

    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture")
    sent = []
    events = [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "name": "lookup", "id": "tool_1", "input": {}},
        },
        {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"q":'}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '"a"}'}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
        {"type": "message_stop"},
    ]

    class ToolClient(_FakeClient):
        def stream(self, method, url, json, headers):
            sent.append(json)
            return _FakeStreamCtx(_FakeResponse(lines=[sse_data(event) for event in events]))

    monkeypatch.setattr(anthropic_adapter, "http_client_factory", lambda **kwargs: ToolClient())
    payload = {
        **_payload(stream=True),
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        "tool_choice": "required",
    }
    response = client_user_only.post("/api/v1/chat/completions", json=payload, headers=_AUTH_HEADERS)
    assert response.status_code == 200
    [body] = sent
    assert body["tool_choice"] == {"type": "any"}
    lines = [line[6:] for line in response.iter_lines() if line.startswith("data: ")]
    assert lines.count("[DONE]") == 1
    choices = [choice for line in lines if line != "[DONE]" for choice in json.loads(line).get("choices", [])]
    calls = [call for choice in choices for call in choice["delta"].get("tool_calls", [])]
    assert [c["id"] for c in calls if c.get("id")] == ["tool_1"]
    assert json.loads("".join(c["function"]["arguments"] for c in calls)) == {"q": "a"}
    assert [c["finish_reason"] for c in choices if c.get("finish_reason")] == ["tool_calls"]


@pytest.mark.parametrize("after_text", [False, True])
def test_chat_completions_reports_anthropic_stream_error(monkeypatch, client_user_only, after_text):
    import json

    from tldw_Server_API.app.core.LLM_Calls.providers import anthropic_adapter
    from tldw_Server_API.app.core.LLM_Calls.sse import sse_data

    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture")
    events = []
    if after_text:
        events.append({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "partial"}})
    events.append({"type": "error", "error": {"type": "overloaded_error", "message": "private detail"}})

    class ErrorClient(_FakeClient):
        def stream(self, method, url, json, headers):
            return _FakeStreamCtx(_FakeResponse(lines=[sse_data(event) for event in events]))

    monkeypatch.setattr(anthropic_adapter, "http_client_factory", lambda **kwargs: ErrorClient())
    response = client_user_only.post("/api/v1/chat/completions", json=_payload(stream=True), headers=_AUTH_HEADERS)
    assert "private detail" not in response.text
    if not after_text:
        # Chat preflights the first semantic output before sending SSE headers.
        assert response.status_code == 502
        assert response.json()["detail"]["error_code"] == "provider_unavailable"
        return
    assert response.status_code == 200
    lines = [line[6:] for line in response.iter_lines() if line.startswith("data: ")]
    frames = [json.loads(line) for line in lines if line != "[DONE]"]
    assert [f["error"]["type"] for f in frames if "error" in f] == ["provider_unavailable"]
    assert not any(choice.get("finish_reason") for f in frames for choice in f.get("choices", []))
    assert lines.count("[DONE]") == 1
    assert "partial" in response.text
