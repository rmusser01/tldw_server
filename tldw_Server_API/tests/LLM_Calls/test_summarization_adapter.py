import asyncio
import inspect
from contextlib import contextmanager
from typing import Any

import httpx
import pytest

import tldw_Server_API.app.core.LLM_Calls.providers.custom_openai_adapter as custom_openai_mod
import tldw_Server_API.app.core.LLM_Calls.providers.local_adapters as local_mod
import tldw_Server_API.app.core.LLM_Calls.providers.moonshot_adapter as moonshot_mod
import tldw_Server_API.app.core.LLM_Calls.providers.openai_adapter as openai_mod
from tldw_Server_API.app.core.AuthNZ.byok_runtime import (
    ByokResolutionStatus,
    ResolvedByokCredentials,
)
from tldw_Server_API.app.core.AuthNZ.provider_credential_runtime import (
    ProviderCredentialRuntime,
)
from tldw_Server_API.app.core.Chat.Chat_Deps import (
    ChatAuthenticationError,
    ChatBadRequestError,
    ChatConfigurationError,
    ChatProviderError,
    ChatRateLimitError,
)
from tldw_Server_API.app.core.exceptions import EgressPolicyError, NetworkError
from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as sgl
from tldw_Server_API.app.core.LLM_Calls import chat_calls
from tldw_Server_API.app.core.LLM_Calls.provider_config_resolution import TrustedProviderEndpoint
from tldw_Server_API.app.core.Security.egress import ConfiguredEndpointScope


@pytest.mark.unit
@pytest.mark.parametrize("api_name", [None, "", "   ", "none", "None"])
def test_analyze_returns_clear_error_when_api_name_missing(api_name: str | None) -> None:
    """Missing analysis providers return a clear error instead of leaking dispatch internals."""
    result = sgl.analyze(
        api_name=api_name,
        input_data="hello",
        custom_prompt_arg="summarize",
    )

    assert result == "Error: Analysis API provider is required."
    assert "NoneType" not in result
    assert "Error calling API" not in result


SECRET = "upstream-secret-body"


class _Adapter:
    def __init__(self, *, response=None, lines=None, error=None):
        self.response = response
        self.lines = lines
        self.error = error
        self.requests = []

    def _use_native_http(self) -> bool:
        # The kill-switch is on, so a RuntimeError from this adapter is not a configuration error.
        return True

    def chat(self, request, timeout=None):
        self.requests.append((request, timeout))
        if self.error:
            raise self.error
        return self.response

    def stream(self, request, timeout=None):
        self.requests.append((request, timeout))
        for line in self.lines or []:
            if isinstance(line, BaseException):
                raise line
            yield line


class _Registry:
    def __init__(self, adapter):
        self.adapter = adapter

    def get_adapter(self, _provider):
        return self.adapter


@pytest.mark.unit
def test_analysis_uses_current_provider_model_after_setup_changes(monkeypatch):
    adapter = _Adapter(response={"choices": [{"message": {"content": "Cedar summary"}}]})
    monkeypatch.setattr(sgl, "get_registry", lambda: _Registry(adapter))
    monkeypatch.setattr(sgl, "loaded_config_data", {"llama_api": {"model": "old-model"}})
    monkeypatch.setattr(sgl, "load_and_log_configs", lambda: {"llama_api": {"model": "configured-model"}})
    result = sgl.analyze(api_name="llama", input_data="Cedar source", custom_prompt_arg="Summarize", api_key="test-key")
    assert result == "Cedar summary"
    assert adapter.requests[0][0]["model"] == "configured-model"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("model_override", "default", "expected"),
    [
        ("reader-model", "server-model", "reader-model"),
        ("reader-model", None, "reader-model"),
        (None, "server-model", "server-model"),
    ],
)
def test_recursive_steps_use_the_readers_model(monkeypatch, model_override, default, expected):
    adapter = _Adapter(response={"choices": [{"message": {"content": "Earlier summary"}}]})
    monkeypatch.setattr(sgl, "get_registry", lambda: _Registry(adapter))
    monkeypatch.delenv("DEFAULT_MODEL_OPENAI", raising=False)
    monkeypatch.setattr(sgl, "improved_chunking_process", lambda *_: [{"text": "First."}, {"text": "Second."}])

    summary = sgl.analyze(
        "openai",
        "First. Second.",
        None,
        model_override=model_override,
        recursive_summarization=True,
        app_config={"openai_api": {"model": default}},
        raise_on_error=True,
    )

    assert summary == "Earlier summary"
    assert [(r["model"], r["messages"][0]["content"]) for r, _ in adapter.requests] == [
        (expected, "First."),
        (expected, "Earlier summary\n\n---\n\nSecond."),
    ]


def _disable_server_resolution(monkeypatch):
    monkeypatch.setattr(
        sgl,
        "ensure_app_config",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must not load config")),
    )
    monkeypatch.setattr(
        sgl,
        "resolve_provider_api_key_from_config",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must not load key")),
    )


def _provider_credentials(
    provider: str,
    *,
    api_key: str | None,
    app_config: dict[str, Any] | None,
):
    """Issue an authentic capability for explicit summarization tests."""

    async def issue():
        async def resolver(
            normalized_provider: str,
            **_kwargs: Any,
        ) -> ResolvedByokCredentials:
            return ResolvedByokCredentials(
                provider=normalized_provider,
                api_key=api_key,
                app_config=app_config,
                credential_fields={},
                source="user",
                allowlisted=True,
                status=ByokResolutionStatus.RESOLVED,
                auth_source="api_key",
            )

        runtime = ProviderCredentialRuntime(
            user_id=29,
            team_ids=(),
            org_ids=(),
            trusted_base_url_override=True,
            server_config_snapshot={},
            resolver=resolver,
        )
        try:
            return await runtime.resolve(provider)
        finally:
            await runtime.close()

    return asyncio.run(issue())


class _FakeResp:
    def __init__(self, *, json_data=None, lines=None):
        self._json = json_data or {}
        self._lines = list(lines or [])
        self.status_code = 200

    def raise_for_status(self):
        return None

    def json(self):
        return self._json

    def iter_lines(self):
        for line in self._lines:
            yield line

    def close(self):
        return None


class _FakeStreamCtx:
    def __init__(self, resp):
        self._resp = resp

    def __enter__(self):
        return self._resp

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeClient:
    def __init__(self, *, json_data=None, lines=None):
        self._json_data = json_data or {}
        self._lines = list(lines or [])

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def close(self):
        return None

    def post(self, *args, **kwargs):
        return _FakeResp(json_data=self._json_data)

    def stream(self, *args, **kwargs):
        return _FakeStreamCtx(_FakeResp(lines=self._lines))


@pytest.mark.unit
def test_analyze_uses_adapter_non_stream(monkeypatch):
    fake_json = {"choices": [{"message": {"content": "summary"}}]}
    monkeypatch.setattr(openai_mod, "http_client_factory", lambda *a, **k: _FakeClient(json_data=fake_json))

    result = sgl.analyze(
        api_name="openai",
        input_data="hello",
        custom_prompt_arg="summarize",
        api_key="x",
        system_message="system",
        temp=0.1,
        streaming=False,
        model_override="gpt-4o-mini",
    )

    assert result == "summary"


@pytest.mark.unit
def test_analyze_uses_adapter_stream(monkeypatch):
    lines = [
        'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":" world"}}]}\n\n',
        "data: [DONE]\n\n",
    ]
    monkeypatch.setattr(openai_mod, "http_client_factory", lambda *a, **k: _FakeClient(lines=lines))

    result = sgl.analyze(
        api_name="openai",
        input_data="hello",
        custom_prompt_arg="summarize",
        api_key="x",
        system_message="system",
        temp=0.1,
        streaming=True,
        model_override="gpt-4o-mini",
    )

    assert inspect.isgenerator(result)
    assert "".join(list(result)) == "hello world"


@pytest.mark.unit
def test_explicit_nonstream_uses_exact_credentials(monkeypatch):
    adapter = _Adapter(response={"choices": [{"message": {"content": "summary"}}]})
    monkeypatch.setattr(sgl, "get_registry", lambda: _Registry(adapter))
    _disable_server_resolution(monkeypatch)
    config = {"openai_api": {"model": "explicit-model", "api_timeout": 12}}

    result = sgl.analyze(
        "openai",
        "hello",
        "summarize",
        api_key="explicit-key",
        app_config=config,
        credentials_resolved=True,
        provider_credentials=_provider_credentials(
            "openai",
            api_key="explicit-key",
            app_config=config,
        ),
        raise_on_error=True,
    )

    assert result == "summary"
    request, timeout = adapter.requests[0]
    assert request["api_key"] == "explicit-key"
    assert request["app_config"] == config
    assert request["app_config"] is not config
    assert timeout == 12


@pytest.mark.unit
def test_explicit_stream_uses_exact_credentials(monkeypatch):
    adapter = _Adapter(
        lines=[
            'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n',
            "data: [DONE]\n\n",
        ]
    )
    monkeypatch.setattr(sgl, "get_registry", lambda: _Registry(adapter))
    _disable_server_resolution(monkeypatch)

    result = sgl.analyze(
        "openai",
        "hello",
        None,
        api_key="stream-key",
        model_override="gpt-test",
        streaming=True,
        app_config={},
        credentials_resolved=True,
        provider_credentials=_provider_credentials(
            "openai",
            api_key="stream-key",
            app_config={},
        ),
        raise_on_error=True,
    )

    assert list(result) == ["hello"]
    assert adapter.requests[0][0]["api_key"] == "stream-key"


@pytest.mark.unit
def test_explicit_missing_key_raises_typed_sanitized_error(monkeypatch):
    monkeypatch.setattr(sgl, "get_registry", lambda: _Registry(_Adapter()))
    _disable_server_resolution(monkeypatch)

    with pytest.raises(sgl.SummaryProviderError) as exc_info:
        sgl.analyze(
            "openai",
            "hello",
            None,
            api_key=" ",
            model_override="gpt-test",
            app_config={"openai_api": {"api_key": SECRET}},
            credentials_resolved=True,
            provider_credentials=_provider_credentials(
                "openai",
                api_key=" ",
                app_config={"openai_api": {"api_key": SECRET}},
            ),
            raise_on_error=True,
        )

    assert exc_info.value.code == "missing_credentials"
    assert exc_info.value.provider == "openai"
    assert SECRET not in str(exc_info.value)
    assert SECRET not in repr(exc_info.value)


@pytest.mark.unit
def test_adapter_error_raises_typed_error_without_upstream_body(monkeypatch):
    adapter = _Adapter(error=RuntimeError(SECRET))
    monkeypatch.setattr(sgl, "get_registry", lambda: _Registry(adapter))

    with pytest.raises(sgl.SummaryProviderError) as exc_info:
        sgl.analyze(
            "openai",
            "hello",
            None,
            api_key="key",
            model_override="gpt-test",
            app_config={},
            credentials_resolved=True,
            provider_credentials=_provider_credentials(
                "openai",
                api_key="key",
                app_config={},
            ),
            raise_on_error=True,
        )

    assert exc_info.value.code == "provider_failure"
    assert SECRET not in str(exc_info.value)
    assert SECRET not in repr(exc_info.value)


@pytest.mark.unit
def test_typed_chat_provider_error_is_sanitized(monkeypatch):
    adapter = _Adapter(error=ChatProviderError(message=SECRET, provider="openai"))
    monkeypatch.setattr(sgl, "get_registry", lambda: _Registry(adapter))

    with pytest.raises(sgl.SummaryProviderError) as exc_info:
        sgl.analyze(
            "openai",
            "hello",
            None,
            api_key="key",
            model_override="gpt-test",
            app_config={},
            credentials_resolved=True,
            provider_credentials=_provider_credentials(
                "openai",
                api_key="key",
                app_config={},
            ),
            raise_on_error=True,
        )

    assert SECRET not in str(exc_info.value)
    assert SECRET not in repr(exc_info.value)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("adapter_error", "expected_code"),
    [
        (ChatAuthenticationError(message=SECRET, provider="openai"), "authentication"),
        (ChatConfigurationError(message=SECRET, provider="openai"), "configuration"),
        (ChatRateLimitError(message=SECRET, provider="openai"), "rate_limit"),
        (ChatProviderError(message=SECRET, status_code=403, provider="openai"), "authentication"),
        (ChatProviderError(message=SECRET, status_code=429, provider="openai"), "rate_limit"),
        (ChatBadRequestError(message=SECRET, provider="openai"), "request_rejected"),
    ],
)
def test_chat_error_taxonomy_is_preserved_without_upstream_details(
    monkeypatch,
    adapter_error,
    expected_code,
):
    monkeypatch.setattr(sgl, "get_registry", lambda: _Registry(_Adapter(error=adapter_error)))

    with pytest.raises(sgl.SummaryProviderError) as exc_info:
        sgl.analyze(
            "openai",
            "hello",
            None,
            api_key="key",
            model_override="gpt-test",
            app_config={},
            credentials_resolved=True,
            provider_credentials=_provider_credentials(
                "openai",
                api_key="key",
                app_config={},
            ),
            raise_on_error=True,
        )

    assert exc_info.value.code == expected_code
    assert exc_info.value.__cause__ is None
    assert SECRET not in str(exc_info.value)
    assert SECRET not in repr(exc_info.value)


def _openai_upstream_replies(status: int, body: dict[str, Any]):
    """An OpenAI adapter HTTP client factory whose every request gets ``status`` and JSON ``body``."""
    transport = httpx.MockTransport(lambda _request: httpx.Response(status, json=body))
    return lambda *_args, **_kwargs: httpx.Client(transport=transport)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "error", "expected_code"),
    [
        (404, {"type": "invalid_request_error", "code": "model_not_found"}, "request_rejected"),
        (400, {"type": "invalid_request_error", "code": "context_length_exceeded"}, "request_rejected"),
        (413, {"type": "invalid_request_error"}, "request_rejected"),
        (408, {"type": "timeout"}, "provider_failure"),
        (498, {"type": "capacity_exceeded"}, "provider_failure"),
        (429, {"type": "requests", "code": "rate_limit_exceeded"}, "rate_limit"),
        (429, {"type": "insufficient_quota", "code": "insufficient_quota"}, "provider_quota_exhausted"),
        (429, {"type": "insufficient_quota"}, "provider_quota_exhausted"),
        (429, {"code": "insufficient_quota"}, "provider_quota_exhausted"),
        (500, {"type": "server_error"}, "provider_failure"),
    ],
    ids=[
        "unknown-model",
        "context-overflow",
        "too-large",
        "timed-out",
        "flex-capacity",
        "rate-limit",
        "spent-quota",
        "spent-quota-type-only",
        "spent-quota-code-only",
        "server-error",
    ],
)
def test_upstream_reply_reaches_the_summary_code_through_the_openai_adapter(
    monkeypatch, status, error, expected_code
):
    monkeypatch.setattr(
        openai_mod, "http_client_factory", _openai_upstream_replies(status, {"error": {"message": SECRET, **error}})
    )

    with pytest.raises(sgl.SummaryProviderError) as exc_info:
        sgl.analyze("openai", "hello", None, api_key="key", model_override="gpt-test", raise_on_error=True)

    assert exc_info.value.code == expected_code
    assert SECRET not in str(exc_info.value)
    assert SECRET not in repr(exc_info.value)


@pytest.mark.unit
@pytest.mark.parametrize("streaming", [False, True], ids=["chat", "stream"])
def test_a_disabled_native_http_adapter_is_a_configuration_error(monkeypatch, streaming):
    monkeypatch.setenv("LLM_ADAPTERS_NATIVE_HTTP_OPENAI", "0")

    with pytest.raises(sgl.SummaryProviderError) as exc_info:
        result = sgl.analyze(
            "openai", "hello", None, api_key="key", model_override="gpt-test", streaming=streaming, raise_on_error=True
        )
        if streaming:
            list(result)

    assert exc_info.value.code == "configuration"


def _custom_openai_egress_blocked(monkeypatch, reason_code: str) -> None:
    """Give custom-openai-api a configured endpoint whose every request the outbound policy refuses."""
    monkeypatch.setenv("CUSTOM_OPENAI_API_IP", "http://configured-custom:18091/v1")

    def _refuse(**_kwargs):
        raise EgressPolicyError(SECRET, reason_code=reason_code)

    @contextmanager
    def _refuse_stream(**_kwargs):
        raise EgressPolicyError(SECRET, reason_code=reason_code)
        yield  # pragma: no cover

    monkeypatch.setattr(custom_openai_mod.CustomOpenAIAdapter, "http_fetcher", staticmethod(_refuse))
    monkeypatch.setattr(custom_openai_mod.CustomOpenAIAdapter, "http_streamer", staticmethod(_refuse_stream))


@pytest.mark.unit
@pytest.mark.parametrize("streaming", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize(
    ("reason_code", "expected_code"),
    [
        ("host_denied", "configuration"),
        ("origin_mismatch", "configuration"),
        ("dns_unresolved", "provider_failure"),
        ("dns_changed", "provider_failure"),
        ("tls_pin_error", "provider_failure"),
    ],
    ids=["host-denied", "origin-mismatch", "dns-unresolved", "dns-changed", "tls-pin-error"],
)
def test_an_egress_blocked_endpoint_gets_a_summary_code(monkeypatch, reason_code, expected_code, streaming):
    _custom_openai_egress_blocked(monkeypatch, reason_code)

    with pytest.raises(sgl.SummaryProviderError) as exc_info:
        result = sgl.analyze(
            "custom-openai-api", "hello", None, api_key="key", model_override="m", streaming=streaming, raise_on_error=True
        )
        if streaming:
            list(result)

    assert exc_info.value.code == expected_code
    assert exc_info.value.__cause__ is None
    assert SECRET not in repr(exc_info.value)


@pytest.mark.unit
@pytest.mark.parametrize("streaming", [False, True], ids=["chat", "stream"])
def test_untyped_callers_still_get_the_egress_policy_error(monkeypatch, streaming):
    _custom_openai_egress_blocked(monkeypatch, "host_denied")

    with pytest.raises(EgressPolicyError) as exc_info:
        result = sgl.analyze("custom-openai-api", "hello", None, api_key="key", model_override="m", streaming=streaming)
        if streaming:
            list(result)

    assert exc_info.value.reason_code == "host_denied"


def _configured_local_endpoint(monkeypatch) -> None:
    """Give every local adapter the configured endpoint http://127.0.0.1:8080."""
    endpoint = TrustedProviderEndpoint(
        base_url="http://127.0.0.1:8080", scope=ConfiguredEndpointScope.from_url("http://127.0.0.1:8080")
    )
    monkeypatch.setattr(local_mod, "resolve_trusted_provider_endpoint", lambda _name: endpoint)


def _local_server_down(monkeypatch) -> None:
    """A configured local endpoint whose server refuses every connection; no socket is opened."""
    _configured_local_endpoint(monkeypatch)

    def _refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    refusing_client = httpx.Client(transport=httpx.MockTransport(_refuse))
    monkeypatch.setattr("tldw_Server_API.app.core.http_client._get_httpx_client", lambda **_kwargs: refusing_client)


@pytest.mark.unit
def test_a_local_server_that_is_down_is_a_provider_failure(monkeypatch):
    _local_server_down(monkeypatch)

    with pytest.raises(sgl.SummaryProviderError) as exc_info:
        sgl.analyze("kobold", "hello", None, api_key="key", model_override="m", raise_on_error=True)

    assert exc_info.value.code == "provider_failure"
    assert exc_info.value.__cause__ is None


@pytest.mark.unit
def test_untyped_callers_still_get_the_network_error(monkeypatch):
    _local_server_down(monkeypatch)

    with pytest.raises(NetworkError):
        sgl.analyze("kobold", "hello", None, api_key="key", model_override="m")


@pytest.mark.unit
@pytest.mark.parametrize("streaming", [False, True], ids=["chat", "stream"])
@pytest.mark.parametrize("provider", ["custom-openai-api", "custom-openai-api-2"])
def test_a_custom_provider_without_a_base_url_is_a_configuration_error(monkeypatch, provider, streaming):
    monkeypatch.setattr(custom_openai_mod, "resolve_trusted_provider_endpoint", lambda _name: None)

    with pytest.raises(sgl.SummaryProviderError) as exc_info:
        result = sgl.analyze(
            provider, "hello", None, api_key="key", model_override="m", streaming=streaming, raise_on_error=True
        )
        if streaming:
            list(result)

    assert exc_info.value.code == "configuration"


def _local_upstream_replies(monkeypatch, status: int) -> None:
    """Give every local adapter a configured endpoint whose every request gets ``status``."""
    _configured_local_endpoint(monkeypatch)

    def _reply(**kwargs):
        return httpx.Response(status, request=httpx.Request("POST", kwargs["url"]), json={"error": {"message": SECRET}})

    monkeypatch.setattr(local_mod._LocalAdapterBase, "http_fetcher", staticmethod(_reply))


@pytest.mark.unit
@pytest.mark.parametrize("provider", ["ollama", "kobold"])
@pytest.mark.parametrize(
    ("status", "expected_code"),
    [
        (401, "authentication"),
        (403, "authentication"),
        (429, "rate_limit"),
        (408, "provider_failure"),
        (404, "request_rejected"),
        (400, "request_rejected"),
        (500, "provider_failure"),
    ],
    ids=["unauthorized", "forbidden", "rate-limit", "timed-out", "unpulled-model", "bad-request", "server-error"],
)
def test_a_local_provider_reply_reaches_the_summary_code(monkeypatch, provider, status, expected_code):
    _local_upstream_replies(monkeypatch, status)

    with pytest.raises(sgl.SummaryProviderError) as exc_info:
        sgl.analyze(provider, "hello", None, api_key="key", model_override="m", raise_on_error=True)

    assert exc_info.value.code == expected_code
    assert SECRET not in repr(exc_info.value)


@pytest.mark.unit
def test_dispatch_failure_is_typed_for_runtime_callers(monkeypatch):
    class BrokenRegistry:
        def get_adapter(self, _provider):
            raise ValueError(SECRET)

    monkeypatch.setattr(sgl, "get_registry", BrokenRegistry)

    with pytest.raises(sgl.SummaryProviderError) as exc_info:
        sgl.analyze(
            "openai",
            "hello",
            None,
            api_key="key",
            model_override="gpt-test",
            app_config={},
            credentials_resolved=True,
            provider_credentials=_provider_credentials(
                "openai",
                api_key="key",
                app_config={},
            ),
            raise_on_error=True,
        )

    assert SECRET not in str(exc_info.value)
    assert SECRET not in repr(exc_info.value)


@pytest.mark.unit
def test_partial_stream_then_failure_raises_typed_error(monkeypatch):
    adapter = _Adapter(
        lines=[
            'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n',
            RuntimeError(SECRET),
        ]
    )
    monkeypatch.setattr(sgl, "get_registry", lambda: _Registry(adapter))
    result = sgl.analyze(
        "openai",
        "hello",
        None,
        api_key="key",
        model_override="gpt-test",
        streaming=True,
        app_config={},
        credentials_resolved=True,
        provider_credentials=_provider_credentials(
            "openai",
            api_key="key",
            app_config={},
        ),
        raise_on_error=True,
    )

    assert next(result) == "partial"
    with pytest.raises(sgl.SummaryProviderError) as exc_info:
        next(result)
    assert exc_info.value.code == "provider_failure"
    assert SECRET not in repr(exc_info.value)


@pytest.mark.unit
def test_partial_stream_authentication_failure_preserves_safe_taxonomy(monkeypatch):
    adapter = _Adapter(
        lines=[
            'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n',
            ChatAuthenticationError(message=SECRET, provider="openai"),
        ]
    )
    monkeypatch.setattr(sgl, "get_registry", lambda: _Registry(adapter))
    result = sgl.analyze(
        "openai",
        "hello",
        None,
        api_key="key",
        model_override="gpt-test",
        streaming=True,
        app_config={},
        credentials_resolved=True,
        provider_credentials=_provider_credentials(
            "openai",
            api_key="key",
            app_config={},
        ),
        raise_on_error=True,
    )

    assert next(result) == "partial"
    with pytest.raises(sgl.SummaryProviderError) as exc_info:
        next(result)
    assert exc_info.value.code == "authentication"
    assert exc_info.value.__cause__ is None
    assert SECRET not in str(exc_info.value)
    assert SECRET not in repr(exc_info.value)


@pytest.mark.unit
def test_legacy_errors_remain_error_strings_and_chunks(monkeypatch):
    adapter = _Adapter(error=RuntimeError(SECRET), lines=[RuntimeError(SECRET)])
    monkeypatch.setattr(sgl, "get_registry", lambda: _Registry(adapter))

    nonstream = sgl.analyze("openai", "hello", None, api_key="key", model_override="gpt-test")
    stream = sgl.analyze(
        "openai",
        "hello",
        None,
        api_key="key",
        model_override="gpt-test",
        streaming=True,
    )

    stream_error = list(stream)[0]
    assert nonstream.startswith("Error")
    assert stream_error.startswith("Error")
    assert SECRET not in nonstream
    assert SECRET not in stream_error


@pytest.mark.unit
def test_explicit_absent_config_cannot_trigger_summary_adapter_reload(monkeypatch):
    client = _FakeClient(json_data={"choices": [{"message": {"content": "summary"}}]})
    monkeypatch.setattr(chat_calls, "create_session_with_retries", lambda **_kwargs: client)
    monkeypatch.setattr(
        moonshot_mod,
        "load_and_log_configs",
        lambda: (_ for _ in ()).throw(AssertionError("adapter must not reload server config")),
    )

    class CopyingMoonshotAdapter(moonshot_mod.MoonshotAdapter):
        def chat(self, request, *, timeout=None):
            copied_request = {**request, "app_config": dict(request["app_config"])}
            return super().chat(copied_request, timeout=timeout)

    monkeypatch.setattr(sgl, "get_registry", lambda: _Registry(CopyingMoonshotAdapter()))

    result = sgl.analyze(
        "moonshot",
        "hello",
        None,
        api_key="explicit-key",
        model_override="moonshot-test",
        app_config=None,
        credentials_resolved=True,
        provider_credentials=_provider_credentials(
            "moonshot",
            api_key="explicit-key",
            app_config=None,
        ),
        raise_on_error=True,
    )

    assert result == "summary"


@pytest.mark.unit
def test_legacy_empty_config_still_allows_summary_adapter_reload(monkeypatch):
    client = _FakeClient(json_data={"choices": [{"message": {"content": "legacy"}}]})
    monkeypatch.setattr(chat_calls, "create_session_with_retries", lambda **_kwargs: client)
    monkeypatch.setattr(sgl, "loaded_config_data", {})
    monkeypatch.setattr(
        moonshot_mod,
        "load_and_log_configs",
        lambda: {"moonshot_api": {"model": "legacy-model"}},
    )

    result = sgl.analyze(
        "moonshot",
        "hello",
        None,
        api_key="legacy-key",
        model_override="legacy-model",
    )

    assert result == "legacy"


def _analyze_with_empty_moonshot_handle():
    return sgl.analyze(
        "moonshot",
        "hello",
        None,
        api_key="explicit-key",
        app_config=None,
        credentials_resolved=True,
        provider_credentials=_provider_credentials(
            "moonshot",
            api_key="explicit-key",
            app_config=None,
        ),
        raise_on_error=True,
    )


@pytest.mark.unit
def test_explicit_missing_summary_model_uses_default_model_environment_and_a_denied_one_is_refused(monkeypatch):
    # TASK-15496 gave a handle call the DEFAULT_MODEL_<PROVIDER> fallback. A fallback model the provider override
    # denies is refused with 'configuration' (TASK-15581 restores TASK-15496's refusal).
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
        LLMProviderOverride,
        set_llm_provider_overrides_cache_for_tests,
    )

    adapter = _Adapter(response={"choices": [{"message": {"content": "Cedar summary"}}]})
    monkeypatch.setenv("DEFAULT_MODEL_MOONSHOT", "server-env-model")
    monkeypatch.setattr(sgl, "get_registry", lambda: _Registry(adapter))
    set_llm_provider_overrides_cache_for_tests(
        {"moonshot": LLMProviderOverride(provider="moonshot", denied_models=["blocked-model"])}
    )

    assert _analyze_with_empty_moonshot_handle() == "Cedar summary"
    monkeypatch.setenv("DEFAULT_MODEL_MOONSHOT", "blocked-model")
    with pytest.raises(sgl.SummaryProviderError) as exc_info:
        _analyze_with_empty_moonshot_handle()

    assert exc_info.value.code == "configuration"
    assert [request["model"] for request, _timeout in adapter.requests] == ["server-env-model"]


@pytest.mark.unit
def test_explicit_missing_summary_model_without_default_model_environment_is_missing_model(monkeypatch):
    monkeypatch.delenv("DEFAULT_MODEL_MOONSHOT", raising=False)
    monkeypatch.setattr(sgl, "get_registry", lambda: _Registry(_Adapter()))

    with pytest.raises(sgl.SummaryProviderError) as exc_info:
        _analyze_with_empty_moonshot_handle()

    assert exc_info.value.code == "missing_model"


@pytest.mark.unit
@pytest.mark.parametrize("typed", [False, True], ids=["legacy", "typed"])
@pytest.mark.parametrize(
    "response",
    [
        None,
        "",
        "   ",
        {"metadata": SECRET},
        {"choices": []},
        {"choices": [{"message": {"content": None, "reasoning_content": SECRET}}]},
        {"choices": [{"message": {"content": "", "reasoning_content": SECRET}}]},
        {"choices": [{"message": {"content": " \n "}}]},
        {"choices": [{"message": {"content": [{"text": SECRET}]}}]},
        {"choices": [{"message": {"content": {"unexpected": SECRET}}}]},
        {"choices": [{"message": None}]},
        {"choices": [None]},
        f"<think>{SECRET}</think>",
        f"<think>{SECRET}",
        {"choices": [{"message": {"content": f"<think>{SECRET}</think>"}}]},
        {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]},
        {"choices": [{"message": {"content": "Partial answer"}, "finish_reason": "length"}]},
        f"<think>outer<think>inner</think>{SECRET}</think>",
        f"<think>outer<think>inner</think>{SECRET}",
        f"Cedar opens in January.<think>{SECRET}",
        f"Cedar opens in January.<think>{SECRET}</reason>",
        f"{SECRET}</think>Cedar opens in January.",
        f"<think detail='private'>{SECRET}</think>",
        f"<think {SECRET}",
        f"<think>{SECRET}</ think>",
        f"<think><reason>{SECRET}</think></reason>",
    ],
    ids=[
        "null",
        "empty",
        "blank",
        "malformed",
        "no-choices",
        "null-content",
        "reasoning-field",
        "blank-content",
        "blocks",
        "object-content",
        "null-message",
        "null-choice",
        "think-only",
        "unclosed-think",
        "wrapped-think",
        "empty-length",
        "partial-length",
        "nested-think",
        "unclosed-outer-think",
        "answer-before-unclosed-think",
        "mismatched-close",
        "stray-close",
        "malformed-open-attributes",
        "incomplete-open",
        "malformed-close-whitespace",
        "crossed-tags",
    ],
)
def test_analysis_rejects_unusable_provider_output_without_leaking_envelope(monkeypatch, typed, response):
    adapter = _Adapter(response=response)
    monkeypatch.setattr(sgl, "get_registry", lambda: _Registry(adapter))
    logs = []
    sink = sgl.logging.add(lambda message: logs.append(str(message)))
    try:
        kwargs = {
            "api_name": "openai",
            "input_data": "Public Cedar source",
            "custom_prompt_arg": "Summarize",
            "api_key": "test-key",
            "model_override": "test-model",
            "raise_on_error": typed,
        }
        if typed:
            with pytest.raises(sgl.SummaryProviderError) as error:
                sgl.analyze(**kwargs)
            output = str(error.value)
            assert error.value.code == "provider_failure"
        else:
            output = sgl.analyze(**kwargs)
            assert output.startswith("Error:")
        assert SECRET not in output
        assert "choices" not in output
        assert SECRET not in "".join(logs)
    finally:
        sgl.logging.remove(sink)


@pytest.mark.unit
@pytest.mark.parametrize(
    "response",
    [
        "Cedar opens in January.",
        {
            "choices": [
                {
                    "message": {"content": "Cedar opens in January.", "reasoning_content": SECRET},
                    "finish_reason": "stop",
                }
            ],
            "metadata": SECRET,
        },
        f"<think>{SECRET}</think>Cedar opens in January.",
        f"<THINK>{SECRET}</THINK>Cedar opens in January.",
        f"<reason>{SECRET}</reason>Cedar opens in January.<thought>{SECRET}</thought>",
    ],
)
def test_analysis_retains_only_supported_final_answer(monkeypatch, response):
    monkeypatch.setattr(sgl, "get_registry", lambda: _Registry(_Adapter(response=response)))
    result = sgl.analyze(
        api_name="openai",
        input_data="Public Cedar source",
        custom_prompt_arg="Summarize",
        api_key="test-key",
        model_override="test-model",
    )
    assert result == "Cedar opens in January."


@pytest.mark.unit
@pytest.mark.parametrize(
    "error",
    [
        ChatConfigurationError(provider="zai", message="Z.AI API Key is required but not found."),
        ChatConfigurationError(provider="openai", message="refused", error_code="missing_provider_credentials"),
    ],
    ids=["provider-without-a-model-listing", "error-code"],
)
def test_a_missing_server_key_is_missing_credentials(error) -> None:
    """TASK-16535.30: a missing key gets the credential code, not the generic configuration one."""
    assert sgl._summary_error_code(error) == "missing_credentials"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("error", "code"),
    [
        (ChatConfigurationError(provider="openai", message="Model is required."), "configuration"),
        (
            ChatConfigurationError(
                provider="openai", message="API key store unreachable", error_code="credential_store_unavailable"
            ),
            "provider_failure",
        ),
        (
            ChatAuthenticationError(
                provider="openai", message="The provider rejected the credential while listing its models."
            ),
            "authentication",
        ),
    ],
    ids=["other-configuration", "unreadable-key-store", "missing-key-with-a-model-listing"],
)
def test_other_provider_errors_keep_their_summary_code(error, code) -> None:
    assert sgl._summary_error_code(error) == code
