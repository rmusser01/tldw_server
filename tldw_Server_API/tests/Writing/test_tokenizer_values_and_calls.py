"""Token value and transport contracts for writing operations and metadata."""

import configparser
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import writing
from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.exceptions import TokenizerUnavailable
from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver

INVALID = [True, False, -1, "-1", 2.9, float("nan"), float("inf"), float("-inf")]


@pytest.mark.parametrize("value", INVALID)
def test_local_tokens_require_nonnegative_integers(value):
    encoding = SimpleNamespace(encode=lambda text: [value], count_tokens=lambda text: value)
    with pytest.raises(TokenizerUnavailable):
        writing._tokenizer_encode(encoding, "example")
    with pytest.raises(TokenizerUnavailable):
        writing._tokenizer_count(encoding, "example")


@pytest.mark.parametrize("value", INVALID)
@pytest.mark.parametrize("adapter", [resolver.ProviderNativeTokenizerHTTPAdapter, resolver.CohereTokenizerHTTPAdapter])
def test_remote_tokenizers_reject_malformed_ids(monkeypatch, adapter, value):
    instance = adapter(base_url="http://localhost", model="local", api_key="")
    monkeypatch.setattr(instance, "_request_json", lambda paths, payload: {"tokens": [0, value]})
    with pytest.raises(TokenizerUnavailable):
        instance.encode("example")


@pytest.mark.parametrize("value,expected", [(0, 0), (8.0, 8), (" 12 ", 12), ("+5", 5)])
def test_integral_values_are_preserved(value, expected):
    encoding = SimpleNamespace(encode=lambda text: [value], count_tokens=lambda text: value)
    assert writing._tokenizer_encode(encoding, "example") == [expected]
    assert writing._tokenizer_count(encoding, "example") == expected


def test_metadata_validates_every_id():
    encoding = SimpleNamespace(encode=lambda text: [1] * 16 + [-1])
    resolution = resolver.TokenizerResolution(True, "local", "provider-native", "test", True, "exact", True, encoding)
    assert not resolver._runtime_probe_exact_resolution(resolution, timeout_seconds=2.0, probe_text="").available


@pytest.fixture
def native_calls(monkeypatch):
    parser = configparser.ConfigParser()
    parser["Local-API"] = {"ollama_api_IP": "http://127.0.0.1:11434/v1", "ollama_model": "local"}
    monkeypatch.setattr(config, "load_comprehensive_config", lambda: parser)
    calls = []

    def post(*, url, payload, headers, timeout):
        calls.append((url, payload["prompt"], timeout))
        return SimpleNamespace(status_code=200, json=lambda: {"tokens": ["1", 2.0]})

    monkeypatch.setattr(resolver, "_http_post", post)
    return calls


async def count_text(provider="ollama", model="local"):
    return await writing.count_writing_tokens(
        writing.WritingTokenCountRequest(provider=provider, model=model, text="real text"),
        rate_limiter=SimpleNamespace(check_user_rate_limit=AsyncMock(return_value=(True, {}))),
        current_user=SimpleNamespace(id=1),
    )


async def test_count_submits_only_the_actual_request(native_calls):
    response = await count_text()
    assert response.count == 2
    assert response.meta.count_accuracy == "exact"
    assert [text for _, text, _ in native_calls] == ["real text"]


def test_metadata_probes_once_with_short_timeout(native_calls):
    assert writing._tokenizer_support("ollama", "local").available
    assert [(text, timeout) for _, text, timeout in native_calls] == [("", 2.0)]


async def test_unavailable_native_endpoints_tried_only_once(monkeypatch, native_calls):
    def missing(*, url, payload, headers, timeout):
        native_calls.append((url, payload["prompt"], timeout))
        return SimpleNamespace(status_code=404)

    monkeypatch.setattr(resolver, "_http_post", missing)
    with pytest.raises(HTTPException) as error:
        await count_text()
    assert error.value.status_code == 422
    assert len(native_calls) == len({url for url, _, _ in native_calls}) == 3
    assert {text for _, text, _ in native_calls} == {"real text"}


@pytest.mark.parametrize("value", INVALID)
def test_commercial_count_rejects_malformed_values(monkeypatch, value):
    adapter = resolver.AnthropicCountOnlyHTTPAdapter(base_url="http://localhost", model="local", api_key="")
    monkeypatch.setattr(adapter, "_request_json", lambda paths, payload: {"input_tokens": value})
    with pytest.raises(TokenizerUnavailable):
        adapter.count_tokens("example")


@pytest.mark.parametrize("value", INVALID)
async def test_malformed_native_ids_return_422(monkeypatch, native_calls, value):
    def invalid(**kwargs):
        return SimpleNamespace(status_code=200, json=lambda: {"tokens": [value]})

    monkeypatch.setattr(resolver, "_http_post", invalid)
    with pytest.raises(HTTPException) as error:
        await count_text()
    assert error.value.status_code == 422


async def test_metadata_reuses_probe_across_provider_spellings(native_calls):
    response = await writing.get_writing_capabilities(
        provider="Ollama",
        model="local",
        include_providers=True,
        include_deprecated=False,
        rate_limiter=SimpleNamespace(check_user_rate_limit=AsyncMock(return_value=(True, {}))),
        current_user=SimpleNamespace(id=1),
    )
    assert response.requested is not None and response.requested.provider == "Ollama"
    assert response.requested.tokenizer_available
    assert any(p.name == "ollama" and "local" in p.models for p in (response.providers or []))
    assert [(text, timeout) for _, text, timeout in native_calls] == [("", 2.0)]


@pytest.mark.parametrize(
    "payload",
    [
        {"input_tokens": False, "total_tokens": 5},
        {"input_tokens": 1.5, "usage": {"count": 5}},
        {"items": [{"input_tokens": -1}, {"input_tokens": 5}]},
    ],
)
async def test_invalid_count_cannot_be_masked_by_another_field(monkeypatch, payload):
    parser = configparser.ConfigParser()
    parser["API"] = {"anthropic_api_key": "test"}
    monkeypatch.setattr(config, "load_comprehensive_config", lambda: parser)
    monkeypatch.setattr(resolver, "_http_post", lambda **kwargs: SimpleNamespace(status_code=200, json=lambda: payload))
    model = "claude-opus-4-20250514"
    with pytest.raises(HTTPException) as error:
        await count_text("anthropic", model)
    assert error.value.status_code == 422
    assert not writing._tokenizer_support("anthropic", model).available


def test_commercial_count_still_accepts_a_nested_integer(monkeypatch):
    adapter = resolver.AnthropicCountOnlyHTTPAdapter(base_url="http://localhost", model="local", api_key="")
    monkeypatch.setattr(adapter, "_request_json", lambda paths, body: {"usage": {"input_tokens": "0"}})
    assert adapter.count_tokens("example") == 0


def test_extract_int_value_recurses_on_matching_dict_and_rejects_bytearray():
    assert resolver._extract_int_value({"count": {"count": 7}}, ("count",)) == 7
    assert resolver._extract_int_value({"input_tokens": None, "total_tokens": 3}, ("input_tokens", "total_tokens")) == 3
    with pytest.raises(TokenizerUnavailable):
        resolver.validate_token_ids(bytearray(b"\x01\x02"))
    assert resolver.parse_token_value("\u0661") is None


async def test_non_strict_count_falls_back_to_tiktoken_when_native_fails(monkeypatch, native_calls):
    monkeypatch.setattr(resolver, "_http_post", lambda **kwargs: SimpleNamespace(status_code=404))
    fake_enc = SimpleNamespace(name="fake_fallback", encode=lambda text, **_kw: [1, 2, 3], decode=lambda ids: "x")
    monkeypatch.setitem(sys.modules, "tiktoken", SimpleNamespace(encoding_for_model=lambda _model: fake_enc))
    response = await count_text("ollama", "gpt-3.5-turbo")
    assert response.count == 3
    assert response.meta.tokenizer_kind == "tiktoken"
    assert response.meta.count_accuracy == "unavailable"
