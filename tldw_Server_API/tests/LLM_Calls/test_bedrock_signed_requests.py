"""Offline tests for the bytes transmitted by Bedrock chat and token counting."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import httpx
import pytest

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.exceptions import ChatConfigurationError, TokenizerUnavailable
from tldw_Server_API.app.core.LLM_Calls.providers import bedrock_adapter
from tldw_Server_API.app.core.LLM_Calls.tokenizer_resolver import (
    BedrockCountOnlyHTTPAdapter,
    BedrockSigV4Credentials,
)

pytestmark = pytest.mark.unit


class _AlternateJSONClient(httpx.Client):
    """Exercise a valid JSON encoder with different whitespace and escaping."""

    def build_request(self, method: str, url: str | httpx.URL, **kwargs: Any) -> httpx.Request:
        if kwargs.get("json") is not None:
            kwargs["content"] = json.dumps(kwargs.pop("json")).encode("utf-8")
        return super().build_request(method, url, **kwargs)


@pytest.mark.parametrize("operation", ["chat", "stream", "count"])
@pytest.mark.parametrize("text", ["hello", "café 東京 🌍"])
@pytest.mark.parametrize("proxy", [False, True], ids=["signed", "proxy"])
def test_bedrock_transmitted_body(monkeypatch: pytest.MonkeyPatch, operation: str, text: str, proxy: bool) -> None:
    """Changing a client's default JSON encoding must never invalidate a signature."""
    credentials = BedrockSigV4Credentials("example-id", "example-secret", "example-session")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", credentials.access_key_id)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", credentials.secret_access_key)
    monkeypatch.setenv("AWS_SESSION_TOKEN", "example-session")
    url = "http://127.0.0.1:9000" if proxy else "https://bedrock-runtime.us-east-2.amazonaws.com"
    model = "meta.llama3-8b-instruct"
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if operation == "count":
            if len(requests) == 1:
                return httpx.Response(404)
            return httpx.Response(200, json={"inputTokens": 3})
        if operation == "stream":
            return httpx.Response(200, text="data: [DONE]\n\n")
        return httpx.Response(200, json={"choices": []})

    client = _AlternateJSONClient(transport=httpx.MockTransport(respond))
    if operation == "count":
        monkeypatch.setattr(http_client, "_get_httpx_client", lambda **kwargs: client)
        monkeypatch.setattr(http_client, "_validate_egress_or_raise", lambda *args, **kwargs: None)
        counter = BedrockCountOnlyHTTPAdapter(
            base_url=url,
            model=model,
            api_key="proxy-key",
            region=None,
            aws_credentials=credentials,
        )
        with client:
            assert counter.count_tokens(text) == 3
        assert len(requests) == 2
        assert requests[0].content == requests[1].content
        if not proxy:
            assert requests[0].headers["Authorization"] != requests[1].headers["Authorization"]
    else:
        monkeypatch.setattr(bedrock_adapter, "http_client_factory", lambda **kwargs: client)
        adapter = bedrock_adapter.BedrockAdapter()
        params = {
            "base_url": url,
            "api_key": "proxy-key",
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "extra_body": {"performanceConfig": {"latency": "optimized"}},
        }
        if operation == "stream":
            list(adapter.stream(params))
        else:
            adapter.chat(params)
        assert len(requests) == 1

    for request in requests:
        headers = request.headers
        assert headers["Content-Type"] == "application/json"
        body = json.loads(request.content)
        if operation == "count":
            assert body["input"]["converse"]["messages"][0]["content"] == [{"text": text}]
        else:
            assert body["messages"][0]["content"] == text
            assert body["stream"] is (operation == "stream")
            assert body["performanceConfig"] == {"latency": "optimized"}
        if proxy:
            assert headers["Authorization"] == "Bearer proxy-key"
            assert not any(key.startswith("x-amz-") for key in headers)
        else:
            assert headers["X-Amz-Content-Sha256"] == hashlib.sha256(request.content).hexdigest()
            assert headers["X-Amz-Security-Token"] == "example-session"
            assert "/us-east-2/bedrock/aws4_request" in headers["Authorization"]
            assert "x-amz-security-token" in headers["Authorization"]


def test_bedrock_header_error_remains_distinct_from_signing_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The chat signing boundary must preserve extension validation failures."""
    monkeypatch.setattr(bedrock_adapter, "http_client_factory", lambda **kwargs: pytest.fail("unexpected request"))
    adapter = bedrock_adapter.BedrockAdapter()
    with pytest.raises(ValueError, match="extension header"):
        adapter.chat(
            {
                "model": "meta.llama3-8b-instruct",
                "base_url": "http://127.0.0.1:9000",
                "messages": [{"role": "user", "content": "hello"}],
                "extra_headers": {"X-Invalid": "invalid\nvalue"},
            }
        )


def test_bedrock_signing_errors_keep_caller_specific_types() -> None:
    """A missing signing host must surface as the appropriate provider error."""
    credentials = BedrockSigV4Credentials("example-id", "example-secret")
    with pytest.raises(ChatConfigurationError):
        bedrock_adapter._build_sigv4_headers(
            url="/relative", payload=b"{}", region="us-east-2", credentials=credentials
        )

    counter = BedrockCountOnlyHTTPAdapter(
        base_url="/relative",
        model="meta.llama3-8b-instruct",
        api_key=None,
        region="us-east-2",
        aws_credentials=credentials,
    )
    with pytest.raises(TokenizerUnavailable):
        counter.count_tokens("hello")
