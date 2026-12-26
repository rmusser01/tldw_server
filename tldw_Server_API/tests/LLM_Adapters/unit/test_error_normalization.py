from unittest.mock import Mock

import httpx
import pytest

from tldw_Server_API.app.core import exceptions
from tldw_Server_API.app.core.LLM_Calls import error_utils
from tldw_Server_API.app.core.LLM_Calls.providers.base import ChatProvider
from tldw_Server_API.app.core.LLM_Calls.providers.bedrock_adapter import BedrockAdapter
from tldw_Server_API.app.core.LLM_Calls.providers.groq_adapter import GroqAdapter
from tldw_Server_API.app.core.LLM_Calls.providers.mistral_adapter import MistralAdapter
from tldw_Server_API.app.core.LLM_Calls.providers.qwen_adapter import QwenAdapter


class _DummyProvider:
    # Reuse ChatProvider.normalize_error via composition to avoid abstract base
    from tldw_Server_API.app.core.LLM_Calls.providers.base import ChatProvider as _Base

    def __init__(self) -> None:
        class _Impl(self._Base):  # type: ignore
            name = "dummy"

            def capabilities(self):
                return {}

            def chat(self, request, *, timeout=None):  # pragma: no cover - not used
                return {}

            def stream(self, request, *, timeout=None):  # pragma: no cover - not used
                return []

        self._impl = _Impl()

    def norm(self, exc: Exception):
        return self._impl.normalize_error(exc)


def _requests_http_error(status_code: int) -> Exception:
    import requests

    resp = requests.models.Response()
    resp.status_code = status_code
    resp._content = b'{"error":{"message":"x"}}'
    return requests.exceptions.HTTPError(response=resp)


def test_normalize_requests_http_errors():
    p = _DummyProvider()
    assert p.norm(_requests_http_error(400)).__class__.__name__ == "ChatBadRequestError"
    assert p.norm(_requests_http_error(401)).__class__.__name__ == "ChatAuthenticationError"
    assert p.norm(_requests_http_error(403)).__class__.__name__ == "ChatAuthenticationError"
    assert p.norm(_requests_http_error(429)).__class__.__name__ == "ChatRateLimitError"
    assert p.norm(_requests_http_error(500)).__class__.__name__ == "ChatProviderError"


def _httpx_status_error(status_code: int) -> Exception:
    import httpx

    # Build a minimal response and associated HTTPStatusError
    request = httpx.Request("POST", "https://example.com/chat/completions")
    response = httpx.Response(status_code, request=request, content=b'{"error":{"message":"x"}}')
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as e:
        return e
    raise AssertionError("Expected HTTPStatusError was not raised")


def test_normalize_httpx_http_errors():
    p = _DummyProvider()
    assert p.norm(_httpx_status_error(400)).__class__.__name__ == "ChatBadRequestError"
    assert p.norm(_httpx_status_error(401)).__class__.__name__ == "ChatAuthenticationError"
    assert p.norm(_httpx_status_error(403)).__class__.__name__ == "ChatAuthenticationError"
    assert p.norm(_httpx_status_error(429)).__class__.__name__ == "ChatRateLimitError"
    # 5xx
    err = p.norm(_httpx_status_error(503))
    assert err.__class__.__name__ == "ChatProviderError"
    assert getattr(err, "status_code", None) in (503, None)


@pytest.fixture(params=[BedrockAdapter, GroqAdapter, MistralAdapter, QwenAdapter])
def adapter(request: pytest.FixtureRequest) -> ChatProvider:
    return request.param()


def test_adapters_inherit_shared_normalizer(adapter: ChatProvider) -> None:
    assert type(adapter).normalize_error is ChatProvider.normalize_error


@pytest.mark.parametrize(
    ("status", "error_type", "public_status", "message"),
    [
        (400, exceptions.ChatBadRequestError, 400, "Invalid request sent to the chat provider."),
        (404, exceptions.ChatBadRequestError, 400, "Invalid request sent to the chat provider."),
        (422, exceptions.ChatBadRequestError, 400, "Invalid request sent to the chat provider."),
        (401, exceptions.ChatAuthenticationError, 401, "Authentication failed with the chat provider."),
        (403, exceptions.ChatAuthenticationError, 403, "Authentication failed with the chat provider."),
        (429, exceptions.ChatRateLimitError, 429, "Rate limit exceeded with the chat provider."),
        (503, exceptions.ChatProviderError, 503, "Error received from the chat provider API."),
        (418, exceptions.ChatBadRequestError, 400, "Invalid request sent to the chat provider."),
        (302, exceptions.ChatAPIError, 302, "An error occurred during the chat API call."),
    ],
)
@pytest.mark.parametrize("body", [b'{"error":{"message":"private text"}}', b'{"error":{}}', b"{", b"fallback text"])
def test_shared_adapter_http_error(
    adapter: ChatProvider,
    status: int,
    error_type: type[exceptions.ChatAPIError],
    public_status: int,
    message: str,
    body: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diagnostic = Mock()
    monkeypatch.setattr(error_utils.logger, "error", diagnostic)
    request = httpx.Request("POST", "https://example.com/chat")
    response = httpx.Response(status, request=request, content=body)
    with pytest.raises(httpx.HTTPStatusError) as failure:
        response.raise_for_status()

    error = adapter.normalize_error(failure.value)

    assert type(error) is error_type
    assert (error.provider, error.status_code, error.message) == (adapter.name, public_status, message)
    if status == 400:
        diagnostic.assert_called_once()
        assert diagnostic.call_args.args[1:] == (adapter.name, "normalize_http_error", "httpstatuserror", 400)


def test_shared_adapter_non_http_error(adapter: ChatProvider) -> None:
    error = adapter.normalize_error(RuntimeError("private text"))
    assert type(error) is exceptions.ChatProviderError
    assert (error.provider, error.status_code, error.message) == (
        adapter.name,
        502,
        "Error received from the chat provider API.",
    )
