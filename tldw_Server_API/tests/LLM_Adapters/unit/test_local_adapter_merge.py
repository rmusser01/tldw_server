from __future__ import annotations

from typing import Any


class _FakeResponse:
    def __init__(self, status_code: int = 200, json_obj: dict[str, Any] | None = None):
        self.status_code = status_code
        self._json = json_obj or {"object": "chat.completion"}

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx
            request = httpx.Request("POST", "http://example/v1/chat/completions")
            response = httpx.Response(self.status_code, request=request)
            raise httpx.HTTPStatusError("error", request=request, response=response)

    def json(self):
        return self._json

    def close(self):
        return None


class _FakeClient:
    def __init__(self, *args, **kwargs):
        self.last_post = None

    def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int):
        self.last_post = {"url": url, "headers": headers, "json": json, "timeout": timeout}
        return _FakeResponse(200)

    def close(self):
        return None


def test_local_adapter_merges_extra_body_and_headers(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls.providers.local_adapters import LocalLLMAdapter

    captured: dict[str, Any] = {}

    def _fetch(**kwargs: Any):
        captured["request"] = kwargs
        return _FakeResponse(200)

    adapter = LocalLLMAdapter()
    adapter.http_fetcher = _fetch
    monkeypatch.setenv("LOCAL_LLM_API_URL", "http://example")
    request = {
        "messages": [{"role": "user", "content": "hi"}],
        "model": "dummy",
        "temperature": 0.1,
        "extra_body": {"temperature": 0.9, "x_extra": "y"},
        "extra_headers": {
            "Authorization": "Bearer override",
            "content-type": "text/plain",
            "X-Test": "1",
        },
        "app_config": {
            "local_llm": {
                "api_ip": "http://example",
                "api_key": "k",
                "model": "dummy",
            }
        },
    }
    _ = adapter.chat(request)
    payload = captured["request"]["json"]
    headers = captured["request"]["headers"]
    assert payload.get("temperature") == 0.1
    assert payload.get("x_extra") == "y"
    assert headers.get("Authorization") == "Bearer k"
    assert headers.get("Content-Type") == "application/json"
    assert headers.get("X-Test") == "1"
    assert "content-type" not in headers
    assert captured["request"]["configured_endpoint"].matches("http://example/v1/chat/completions")


def test_chat_registry_local_authorization_uses_selected_key(monkeypatch, caplog):
    from loguru import logger

    from tldw_Server_API.app.core import config_llm_providers
    from tldw_Server_API.app.core.Chat import chat_service
    from tldw_Server_API.app.core.LLM_Calls.adapter_registry import get_registry

    monkeypatch.setenv("LOCAL_LLM_API_URL", "http://example")
    monkeypatch.delenv("LOCAL_LLM_API_KEY", raising=False)
    monkeypatch.setattr(config_llm_providers, "load_and_log_configs", lambda: {})
    adapter = get_registry().get_adapter("local-llm")
    cases = (
        ("request-fixture", "config-fixture", "Bearer request-fixture"),
        (None, "config-fixture", "Bearer config-fixture"),
        (None, None, None),
    )
    matched = []

    def fetch(**kwargs):
        values = [value for header, value in kwargs["headers"].items() if header.lower() == "authorization"]
        expected = cases[len(matched)][2]
        matched.append(values == ([expected] if expected else []))
        return _FakeResponse(200)

    monkeypatch.setattr(adapter, "http_fetcher", fetch)
    markers = ("request-fixture", "config-fixture", "header-fixture")
    leaked = []
    sink = logger.add(lambda message: leaked.append(any(marker in message for marker in markers)))
    try:
        for selected, configured, _ in cases:
            chat_service.perform_chat_api_call(
                api_endpoint="local-llm",
                messages_payload=[{"role": "user", "content": "hi"}],
                model="dummy",
                api_key=selected,
                app_config={"local_llm": {"api_key": configured}},
                extra_headers={"aUtHoRiZaTiOn": "Bearer header-fixture"},
            )
    finally:
        logger.remove(sink)

    assert matched == [True, True, True]
    assert not any(leaked)
    assert not any(marker in caplog.text for marker in markers)
