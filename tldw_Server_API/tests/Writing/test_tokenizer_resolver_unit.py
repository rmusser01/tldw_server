import configparser
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


class _FakeTokenizer:
    def __init__(self, name: str = "o200k_base") -> None:
        self.name = name

    def encode(self, text: str, disallowed_special=()):  # noqa: ARG002 - compat signature
        return [ord(ch) for ch in text]

    def decode(self, token_ids):
        return "".join(chr(int(token_id)) for token_id in token_ids)


def test_resolve_tokenizer_openrouter_openai_canonical_exact(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    monkeypatch.setattr(resolver, "resolve_tiktoken_encoding", lambda model: _FakeTokenizer("o200k_base"))

    resolution = resolver.resolve_tokenizer(
        "openrouter",
        "openai/gpt-4o-mini",
        strict_mode_effective=True,
    )

    assert resolution.available is True
    assert resolution.count_accuracy == "exact"
    assert resolution.tokenizer == "tiktoken:o200k_base"
    assert resolution.kind == "tiktoken"
    assert resolution.strict_mode_effective is True


def test_resolve_tokenizer_groq_openai_canonical_exact(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    monkeypatch.setattr(resolver, "resolve_tiktoken_encoding", lambda model: _FakeTokenizer("o200k_base"))

    resolution = resolver.resolve_tokenizer(
        "groq",
        "openai/gpt-4o-mini",
        strict_mode_effective=True,
    )

    assert resolution.available is True
    assert resolution.count_accuracy == "exact"
    assert resolution.tokenizer == "tiktoken:o200k_base"
    assert resolution.kind == "tiktoken"
    assert resolution.strict_mode_effective is True


def test_resolve_tokenizer_non_exact_best_effort_classified_unavailable(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    monkeypatch.setattr(resolver, "resolve_tiktoken_encoding", lambda model: _FakeTokenizer("cl100k_base"))

    resolution = resolver.resolve_tokenizer(
        "deepseek",
        "gpt-3.5-turbo",
        strict_mode_effective=True,
    )

    assert resolution.available is True
    assert resolution.count_accuracy == "unavailable"
    assert resolution.tokenizer == "tiktoken:cl100k_base"
    assert resolution.kind == "tiktoken"


def test_resolve_tokenizer_mistral_best_effort_classified_unavailable(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    monkeypatch.setattr(resolver, "resolve_tiktoken_encoding", lambda model: _FakeTokenizer("cl100k_base"))

    resolution = resolver.resolve_tokenizer(
        "mistral",
        "mistral-large-latest",
        strict_mode_effective=True,
    )

    assert resolution.available is True
    assert resolution.count_accuracy == "unavailable"
    assert resolution.tokenizer == "tiktoken:cl100k_base"
    assert resolution.kind == "tiktoken"


def test_resolve_tokenizer_runtime_probe_downgrades_failed_provider_native(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    monkeypatch.setattr(resolver, "resolve_tiktoken_encoding", lambda _model: _FakeTokenizer("cl100k_base"))

    config = configparser.ConfigParser()
    config.add_section("Local-API")
    config.set("Local-API", "ollama_api_IP", "http://127.0.0.1:11434/v1")

    def _raise_unavailable(*, url: str, payload, headers, timeout):  # noqa: ANN001, ARG001
        raise RuntimeError("connection refused")

    monkeypatch.setattr(resolver, "_http_post", _raise_unavailable)

    resolution = resolver.resolve_tokenizer(
        "ollama",
        "llama3.2",
        strict_mode_effective=True,
        config_parser=config,
        runtime_probe_exact=True,
    )

    assert resolution.available is True
    assert resolution.count_accuracy == "unavailable"
    assert resolution.kind == "tiktoken"
    assert resolution.tokenizer == "tiktoken:cl100k_base"


def test_tokenizer_http_post_uses_central_http_client(monkeypatch):
    from tldw_Server_API.app.core import http_client
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    calls: list[dict[str, object]] = []

    class _FakeResponse:
        status_code = 200

        def json(self) -> dict[str, object]:
            return {"tokens": [1, 2, 3]}

    def _fake_fetch(**kwargs):
        calls.append(dict(kwargs))
        return _FakeResponse()

    monkeypatch.setattr(http_client, "fetch", _fake_fetch)

    response = resolver._http_post(
        url="http://127.0.0.1:65535/tokenize",
        payload={"content": "hello"},
        headers={"X-Test": "1"},
        timeout=7.0,
    )

    assert response.status_code == 200
    assert response.json() == {"tokens": [1, 2, 3]}
    assert calls == [
        {
            "method": "POST",
            "url": "http://127.0.0.1:65535/tokenize",
            "json": {"content": "hello"},
            "headers": {"X-Test": "1"},
            "timeout": 7.0,
            # redirects disabled: these POSTs carry provider credentials and
            # must not follow cross-origin redirects (PR #2604 review)
            "allow_redirects": False,
        }
    ]


def test_tokenizer_http_post_private_url_denied_by_central_policy(monkeypatch):
    from tldw_Server_API.app.core import http_client
    from tldw_Server_API.app.core.exceptions import EgressPolicyError
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    def _fake_fetch(**kwargs):  # noqa: ANN003, ARG001
        raise EgressPolicyError("private_network")

    monkeypatch.setattr(http_client, "fetch", _fake_fetch)

    with pytest.raises(EgressPolicyError, match="private_network"):
        resolver._http_post(
            url="http://127.0.0.1:11434/api/tokenize",
            payload={"content": "hello"},
            headers={},
            timeout=5.0,
        )


def test_resolve_tokenizer_openai_unavailable_error_not_masked_by_native_config(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    def _raise_unavailable(_model: str):
        raise resolver.TokenizerUnavailable("Tokenizer not available for provider/model")

    monkeypatch.setattr(resolver, "resolve_tiktoken_encoding", _raise_unavailable)

    resolution = resolver.resolve_tokenizer(
        "openai",
        "definitely-not-a-real-model",
        strict_mode_effective=False,
    )

    assert resolution.available is False
    assert "not available" in str(resolution.error or "").lower()
    assert "provider-native tokenizer is not configured for provider" not in str(resolution.error or "").lower()


def test_resolve_tokenizer_custom_openai_api_openai_host_guard(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    monkeypatch.setattr(resolver, "resolve_tiktoken_encoding", lambda _model: _FakeTokenizer("cl100k_base"))

    config = configparser.ConfigParser()
    config.add_section("API")
    config.set("API", "custom_openai_api_ip", "https://api.openai.com/v1")
    config.set("API", "custom_openai_api_model", "gpt-4.1-2025-04-14")

    resolution = resolver.resolve_tokenizer(
        "custom_openai_api",
        "gpt-4.1-2025-04-14",
        strict_mode_effective=True,
        config_parser=config,
    )

    assert resolution.available is True
    assert resolution.count_accuracy == "unavailable"
    assert resolution.kind == "tiktoken"
    assert resolution.tokenizer == "tiktoken:cl100k_base"


def test_resolve_tokenizer_numbered_custom_openai_openai_host_guard(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    monkeypatch.setattr(resolver, "resolve_tiktoken_encoding", lambda _model: _FakeTokenizer("cl100k_base"))

    config = configparser.ConfigParser()
    config.add_section("API")
    config.set("API", "custom_openai37_api_ip", "https://api.openai.com/v1")
    config.set("API", "custom_openai37_api_model", "gpt-4.1-2025-04-14")

    resolution = resolver.resolve_tokenizer(
        "custom-openai-api-37",
        "gpt-4.1-2025-04-14",
        strict_mode_effective=True,
        config_parser=config,
    )

    assert resolution.available is True
    assert resolution.count_accuracy == "unavailable"
    assert resolution.kind == "tiktoken"
    assert resolution.tokenizer == "tiktoken:cl100k_base"


def test_resolve_tokenizer_anthropic_count_only_exact_from_config():
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    config = configparser.ConfigParser()
    config.add_section("API")
    config.set("API", "anthropic_api_key", "anthropic-test-key")

    resolution = resolver.resolve_tokenizer(
        "anthropic",
        "claude-opus-4-20250514",
        strict_mode_effective=True,
        config_parser=config,
    )

    assert resolution.available is True
    assert resolution.count_accuracy == "exact"
    assert resolution.kind == "provider-native-count"
    assert resolution.source == "anthropic.http.count_tokens"
    assert resolution.tokenizer == "anthropic:remote-count"
    assert resolution.detokenize_available is False
    assert callable(getattr(resolution.encoding, "count_tokens", None))


def test_resolve_tokenizer_bedrock_openai_host_runtime_guard(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    monkeypatch.setattr(resolver, "resolve_tiktoken_encoding", lambda _model: _FakeTokenizer("cl100k_base"))

    config = configparser.ConfigParser()
    config.add_section("API")
    config.set("API", "bedrock_api_key", "bedrock-test-key")
    config.set("API", "bedrock_api_base_url", "https://api.openai.com/v1")

    resolution = resolver.resolve_tokenizer(
        "bedrock",
        "anthropic.claude-3-5-sonnet-20240620-v1:0",
        strict_mode_effective=True,
        config_parser=config,
    )

    assert resolution.available is True
    assert resolution.count_accuracy == "unavailable"
    assert resolution.kind == "tiktoken"
    assert resolution.tokenizer == "tiktoken:cl100k_base"


def test_resolve_tokenizer_google_count_only_exact_from_config():
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    config = configparser.ConfigParser()
    config.add_section("API")
    config.set("API", "google_api_key", "google-test-key")

    resolution = resolver.resolve_tokenizer(
        "google",
        "gemini-2.5-flash",
        strict_mode_effective=True,
        config_parser=config,
    )

    assert resolution.available is True
    assert resolution.count_accuracy == "exact"
    assert resolution.kind == "provider-native-count"
    assert resolution.source == "google.http.count_tokens"
    assert resolution.tokenizer == "google:remote-count"
    assert resolution.detokenize_available is False
    assert callable(getattr(resolution.encoding, "count_tokens", None))


def test_resolve_tokenizer_cohere_tokenizer_exact_from_config():
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    config = configparser.ConfigParser()
    config.add_section("API")
    config.set("API", "cohere_api_key", "cohere-test-key")

    resolution = resolver.resolve_tokenizer(
        "cohere",
        "command-a-03-2025",
        strict_mode_effective=True,
        config_parser=config,
    )

    assert resolution.available is True
    assert resolution.count_accuracy == "exact"
    assert resolution.kind == "provider-native"
    assert resolution.source == "cohere.http.tokenize"
    assert resolution.tokenizer == "cohere:remote"
    assert resolution.detokenize_available is True
    assert callable(getattr(resolution.encoding, "encode", None))
    assert callable(getattr(resolution.encoding, "decode", None))


def test_resolve_tokenizer_bedrock_anthropic_count_only_exact_from_config(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    monkeypatch.delenv("BEDROCK_RUNTIME_ENDPOINT", raising=False)
    monkeypatch.delenv("BEDROCK_API_BASE_URL", raising=False)
    monkeypatch.delenv("BEDROCK_OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("BEDROCK_REGION", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE123")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret-example-key")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)

    config = configparser.ConfigParser()
    config.add_section("API")
    config.set("API", "bedrock_api_key", "bedrock-test-key")
    config.set("API", "bedrock_region", "us-west-2")
    config.set("API", "bedrock_model", "anthropic.claude-3-5-sonnet-20240620-v1:0")

    resolution = resolver.resolve_tokenizer(
        "bedrock",
        "anthropic.claude-3-5-sonnet-20240620-v1:0",
        strict_mode_effective=True,
        config_parser=config,
    )

    assert resolution.available is True
    assert resolution.count_accuracy == "exact"
    assert resolution.kind == "provider-native-count"
    assert resolution.source == "bedrock.http.count_tokens"
    assert resolution.tokenizer == "bedrock:remote-count"
    assert resolution.detokenize_available is False
    assert callable(getattr(resolution.encoding, "count_tokens", None))


def test_resolve_tokenizer_bedrock_non_anthropic_not_exact(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    monkeypatch.setattr(resolver, "resolve_tiktoken_encoding", lambda _model: _FakeTokenizer("cl100k_base"))

    config = configparser.ConfigParser()
    config.add_section("API")
    config.set("API", "bedrock_api_key", "bedrock-test-key")

    resolution = resolver.resolve_tokenizer(
        "bedrock",
        "openai.gpt-oss-20b-1:0",
        strict_mode_effective=True,
        config_parser=config,
    )

    assert resolution.available is True
    assert resolution.count_accuracy == "unavailable"
    assert resolution.kind == "tiktoken"
    assert resolution.tokenizer == "tiktoken:cl100k_base"


def test_bedrock_count_only_adapter_calls_runtime_count_tokens(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    calls: list[tuple[str, dict[str, str], dict[str, object]]] = []

    class _FakeResponse:
        def __init__(self, status_code: int, payload: dict[str, object]) -> None:
            self.status_code = status_code
            self._payload = payload

        def json(self) -> dict[str, object]:
            return self._payload

    def _fake_post(*, url: str, payload, headers, timeout):  # noqa: ANN001, ARG001
        calls.append((url, dict(headers), json.loads(payload)))
        return _FakeResponse(200, {"inputTokens": 9})

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE123")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret-example-key")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    monkeypatch.setattr(resolver, "_http_post", _fake_post)

    adapter = resolver.BedrockCountOnlyHTTPAdapter(
        base_url="https://bedrock-runtime.us-west-2.amazonaws.com",
        model="anthropic.claude-3-5-sonnet-20240620-v1:0",
        api_key=None,
        region="us-west-2",
        aws_credentials=None,
    )

    count = adapter.count_tokens("hello")
    assert count == 9
    assert calls
    assert "/model/anthropic.claude-3-5-sonnet-20240620-v1%3A0/count-tokens" in calls[0][0]
    assert str(calls[0][1].get("Authorization", "")).startswith("AWS4-HMAC-SHA256 ")
    assert calls[0][1].get("X-Amz-Date")
    assert calls[0][1].get("X-Amz-Content-Sha256")


def test_bedrock_commercial_exact_requires_sigv4_for_aws_host(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    monkeypatch.delenv("BEDROCK_RUNTIME_ENDPOINT", raising=False)
    monkeypatch.delenv("BEDROCK_API_BASE_URL", raising=False)
    monkeypatch.delenv("BEDROCK_OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("BEDROCK_REGION", raising=False)
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    monkeypatch.setattr(resolver, "_resolve_bedrock_sigv4_credentials", lambda parser: None)

    config = configparser.ConfigParser()
    config.add_section("API")
    config.set("API", "bedrock_region", "us-west-2")
    config.set("API", "bedrock_api_key", "legacy-bearer-key")

    resolution = resolver.resolve_commercial_exact_tokenizer(
        "bedrock",
        "anthropic.claude-3-5-sonnet-20240620-v1:0",
        strict_mode_effective=True,
        config_parser=config,
    )

    assert resolution.available is False
    assert "sigv4" in str(resolution.error or "").lower()


def test_bedrock_count_only_adapter_local_proxy_uses_bearer_without_sigv4(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    calls: list[tuple[str, dict[str, str], dict[str, object]]] = []

    class _FakeResponse:
        def __init__(self, status_code: int, payload: dict[str, object]) -> None:
            self.status_code = status_code
            self._payload = payload

        def json(self) -> dict[str, object]:
            return self._payload

    def _fake_post(*, url: str, payload, headers, timeout):  # noqa: ANN001, ARG001
        calls.append((url, dict(headers), json.loads(payload)))
        return _FakeResponse(200, {"inputTokens": 4})

    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    monkeypatch.setattr(resolver, "_http_post", _fake_post)

    adapter = resolver.BedrockCountOnlyHTTPAdapter(
        base_url="http://127.0.0.1:9000",
        model="anthropic.claude-3-5-sonnet-20240620-v1:0",
        api_key="proxy-key",
        region="us-west-2",
        aws_credentials=None,
    )

    count = adapter.count_tokens("hello")
    assert count == 4
    assert calls
    assert calls[0][1].get("Authorization") == "Bearer proxy-key"
    assert "X-Amz-Date" not in calls[0][1]


def test_resolve_tokenizer_ollama_native_exact_from_config():
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    config = configparser.ConfigParser()
    config.add_section("Local-API")
    config.set("Local-API", "ollama_api_IP", "http://127.0.0.1:11434/api/chat")

    resolution = resolver.resolve_tokenizer(
        "ollama",
        "llama3.2",
        strict_mode_effective=True,
        config_parser=config,
    )

    assert resolution.available is True
    assert resolution.count_accuracy == "exact"
    assert resolution.kind == "provider-native"
    assert resolution.source == "ollama.http.tokenize"
    assert resolution.tokenizer == "ollama:remote"


def test_resolve_tokenizer_mlx_prefers_active_registry(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    active = _FakeTokenizer("mlx-active")

    monkeypatch.setattr(resolver, "_get_active_mlx_tokenizer", lambda _model: (active, "active-model"))
    monkeypatch.setattr(
        resolver,
        "_load_mlx_artifact_tokenizer",
        lambda _model: pytest.fail("artifact fallback should not run when registry tokenizer is active"),
    )

    resolution = resolver.resolve_tokenizer("mlx", "active-model", strict_mode_effective=True)

    assert resolution.available is True
    assert resolution.count_accuracy == "exact"
    assert resolution.kind == "provider-native"
    assert resolution.source == "mlx.registry.active"
    assert resolution.tokenizer == "mlx:active:active-model"


def test_resolve_tokenizer_mlx_uses_artifact_fallback(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    monkeypatch.setattr(resolver, "_get_active_mlx_tokenizer", lambda _model: None)
    monkeypatch.setattr(resolver, "_load_mlx_artifact_tokenizer", lambda _model: _FakeTokenizer("mlx-artifact"))

    resolution = resolver.resolve_tokenizer("mlx", "/tmp/fake-mlx-model", strict_mode_effective=True)

    assert resolution.available is True
    assert resolution.count_accuracy == "exact"
    assert resolution.kind == "provider-native"
    assert resolution.source == "mlx.artifact.tokenizer"
    assert resolution.tokenizer == "mlx:artifact"


def test_resolve_tokenizer_metadata_contains_strict_fields(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    monkeypatch.setattr(resolver, "resolve_tiktoken_encoding", lambda model: _FakeTokenizer("cl100k_base"))

    metadata = resolver.resolve_tokenizer_metadata(
        "openai",
        "gpt-4o-mini",
        strict_mode_effective=False,
    )

    assert metadata["available"] is True
    assert metadata["count_accuracy"] == "exact"
    assert metadata["strict_mode_effective"] is False
    assert metadata["tokenizer"] == "tiktoken:cl100k_base"


def test_google_count_only_adapter_uses_query_key_fallback_only_for_custom_endpoint(
    monkeypatch,
):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    calls: list[tuple[str, dict[str, str]]] = []

    class _FakeResponse:
        def __init__(self, status_code: int, payload: dict[str, object]) -> None:
            self.status_code = status_code
            self._payload = payload

        def json(self) -> dict[str, object]:
            return self._payload

    def _fake_post(*, url: str, payload, headers, timeout):  # noqa: ANN001, ARG001
        calls.append((url, dict(headers)))
        if "?key=test-google-key" in url:
            return _FakeResponse(200, {"totalTokens": 7})
        return _FakeResponse(401, {"error": {"message": "invalid key transport"}})

    monkeypatch.setattr(resolver, "_http_post", _fake_post)
    monkeypatch.setenv("GOOGLE_COUNTTOKENS_ALLOW_QUERY_KEY_FALLBACK", "true")

    adapter = resolver.GoogleCountOnlyHTTPAdapter(
        base_url="https://google-compatible.example/v1beta",
        model="models/gemini-2.5-flash",
        api_key="test-google-key",
    )

    count = adapter.count_tokens("hello world")
    assert count == 7
    assert calls == [
        (
            "https://google-compatible.example/v1beta/models/gemini-2.5-flash:countTokens",
            {"Content-Type": "application/json", "x-goog-api-key": "test-google-key"},
        ),
        (
            "https://google-compatible.example/v1beta/models/gemini-2.5-flash:countTokens?key=test-google-key",
            {"Content-Type": "application/json"},
        ),
    ]


def test_google_count_only_adapter_never_puts_key_in_official_google_url(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    calls: list[str] = []

    class _FakeResponse:
        status_code = 401

    def _fake_post(*, url: str, payload, headers, timeout):  # noqa: ANN001, ARG001
        calls.append(url)
        return _FakeResponse()

    monkeypatch.setattr(resolver, "_http_post", _fake_post)
    monkeypatch.setenv("GOOGLE_COUNTTOKENS_ALLOW_QUERY_KEY_FALLBACK", "true")
    adapter = resolver.GoogleCountOnlyHTTPAdapter(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-2.5-flash",
        api_key="official-google-secret",
    )

    with pytest.raises(resolver.TokenizerUnavailable, match="401"):
        adapter.count_tokens("hello")

    assert calls == [
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:countTokens"
    ]
    assert all("?key=" not in url for url in calls)
    assert all("official-google-secret" not in url for url in calls)


@pytest.mark.parametrize(
    ("model", "expected_model_path"),
    [
        ("gemini-2.5-flash", "models/gemini-2.5-flash"),
        ("models/gemini-2.5-flash", "models/gemini-2.5-flash"),
        ("models/org/mødel", "models/org/m%C3%B8del"),
    ],
)
def test_google_count_only_adapter_encodes_model_and_uses_header_auth(
    monkeypatch,
    model,
    expected_model_path,
):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    calls = []

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"totalTokens": 7}

    def fake_post(*, url, payload, headers, timeout):
        calls.append((url, dict(headers), payload, timeout))
        return FakeResponse()

    monkeypatch.setattr(resolver, "_http_post", fake_post)
    adapter = resolver.GoogleCountOnlyHTTPAdapter(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model=model,
        api_key="google-boundary-key",
        timeout_seconds=7,
    )

    assert adapter.count_tokens("hello") == 7
    assert calls == [
        (
            f"https://generativelanguage.googleapis.com/v1beta/{expected_model_path}:countTokens",
            {"Content-Type": "application/json", "x-goog-api-key": "google-boundary-key"},
            {"contents": [{"role": "user", "parts": [{"text": "hello"}]}]},
            7.0,
        )
    ]


def test_google_count_only_adapter_does_not_use_query_key_fallback_by_default(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    calls: list[str] = []

    class _FakeResponse:
        def __init__(self, status_code: int, payload: dict[str, object]) -> None:
            self.status_code = status_code
            self._payload = payload

        def json(self) -> dict[str, object]:
            return self._payload

    def _fake_post(*, url: str, payload, headers, timeout):  # noqa: ANN001, ARG001
        calls.append(url)
        return _FakeResponse(401, {"error": {"message": "invalid key transport"}})

    monkeypatch.setattr(resolver, "_http_post", _fake_post)
    monkeypatch.delenv("GOOGLE_COUNTTOKENS_ALLOW_QUERY_KEY_FALLBACK", raising=False)

    adapter = resolver.GoogleCountOnlyHTTPAdapter(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model="gemini-2.5-flash",
        api_key="test-google-key",
    )

    with pytest.raises(resolver.TokenizerUnavailable, match="401"):
        adapter.count_tokens("hello world")

    assert all("?key=" not in url for url in calls)


@pytest.mark.parametrize(
    "model",
    ["../files", "models/../../files#", "models/org\\model", "models/%2e%2e/files"],
)
def test_google_count_only_adapter_rejects_unsafe_model_before_transport(
    monkeypatch,
    model,
):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    def fail_post(**_kwargs):
        pytest.fail("unsafe Google tokenizer model must fail before HTTP dispatch")

    monkeypatch.setattr(resolver, "_http_post", fail_post)
    adapter = resolver.GoogleCountOnlyHTTPAdapter(
        base_url="https://generativelanguage.googleapis.com/v1beta",
        model=model,
        api_key="google-secret-key",
    )

    with pytest.raises(resolver.TokenizerUnavailable, match="model identifier") as exc_info:
        adapter.count_tokens("hello")

    assert model not in str(exc_info.value)
    assert "google-secret-key" not in str(exc_info.value)


@pytest.mark.concurrent
def test_concurrent_google_count_only_calls_keep_model_key_and_payload_request_local(
    monkeypatch,
):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    calls = []
    calls_lock = threading.Lock()
    both_valid_arrived = threading.Event()
    release = threading.Event()

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"totalTokens": 7}

    def gated_post(*, url, payload, headers, timeout):
        del timeout
        text = payload["contents"][0]["parts"][0]["text"]
        call = (url, headers.get("x-goog-api-key"), text)
        with calls_lock:
            calls.append(call)
            valid_texts = {item[2] for item in calls if item[2] in {"alpha", "beta"}}
            if valid_texts == {"alpha", "beta"}:
                both_valid_arrived.set()
        if not release.wait(10):
            raise TimeoutError("concurrent Google tokenizer calls were not released")
        return FakeResponse()

    monkeypatch.setattr(resolver, "_http_post", gated_post)

    def invoke(model, key, text):
        return resolver.GoogleCountOnlyHTTPAdapter(
            base_url="https://generativelanguage.googleapis.com/v1beta",
            model=model,
            api_key=key,
        ).count_tokens(text)

    with ThreadPoolExecutor(max_workers=3) as executor:
        alpha = executor.submit(invoke, "models/gemini-alpha", "key-alpha", "alpha")
        beta = executor.submit(invoke, "gemini-beta", "key-beta", "beta")
        unsafe = executor.submit(invoke, "models/../../files#", "key-unsafe", "unsafe")
        try:
            assert both_valid_arrived.wait(10)
        finally:
            release.set()
        assert alpha.result(timeout=10) == 7
        assert beta.result(timeout=10) == 7
        with pytest.raises(resolver.TokenizerUnavailable, match="model identifier"):
            unsafe.result(timeout=10)

    assert len(calls) == 2
    assert set(calls) == {
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-alpha:countTokens",
            "key-alpha",
            "alpha",
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-beta:countTokens",
            "key-beta",
            "beta",
        ),
    }


def test_coerce_int_rejects_non_integral_float():
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    assert resolver._coerce_int(12.5) is None
    assert resolver._coerce_int(12.0) == 12


@pytest.mark.parametrize("is_file", [False, True], ids=["missing", "file"])
def test_mlx_artifact_tokenizer_checks_the_directory_before_importing(monkeypatch, tmp_path, is_file):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    monkeypatch.setenv("MLX_MODEL_DIR", str(tmp_path))
    model = "missing-mlx-artifact"
    if is_file:
        (tmp_path / model).touch()

    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(resolver.TokenizerUnavailable, match="MLX model artifact path not found"):
        resolver._load_mlx_artifact_tokenizer(model)


def test_mlx_artifact_tokenizer_reports_unreadable_directory(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    model = "unreadable-mlx-artifact"
    monkeypatch.setenv("MLX_MODEL_DIR", str(tmp_path))
    original_is_dir = Path.is_dir

    def check_directory(path: Path) -> bool:
        if path == tmp_path / model:
            raise PermissionError("Cannot inspect MLX artifact")
        return original_is_dir(path)

    with monkeypatch.context() as context:
        context.setattr(Path, "is_dir", check_directory)
        with pytest.raises(resolver.TokenizerUnavailable, match="MLX tokenizer unavailable for model artifact"):
            resolver._load_mlx_artifact_tokenizer(model)


def test_mlx_candidate_paths_blocks_parent_traversal(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    monkeypatch.setenv("MLX_MODEL_DIR", "/tmp/mlx-models")

    assert resolver._mlx_candidate_paths("../outside") == []


def test_mlx_candidate_paths_resolves_relative_model_within_root(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    model_root = Path("/tmp/mlx-models")
    monkeypatch.setenv("MLX_MODEL_DIR", str(model_root))

    candidates = resolver._mlx_candidate_paths("family/model")

    expected = [(model_root.resolve(strict=False) / "family/model").resolve(strict=False)]
    assert candidates == expected


def test_mlx_candidate_paths_rejects_absolute_path_outside_root(monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

    monkeypatch.setenv("MLX_MODEL_DIR", "/tmp/mlx-models")

    assert resolver._mlx_candidate_paths("/etc/passwd") == []
