"""Public tool disabling and strict OpenAI filtering on local chat adapters."""

from configparser import ConfigParser
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.llm_providers import _build_runtime_context
from tldw_Server_API.app.api.v1.endpoints.writing import _runtime_context as _writing_runtime_context
from tldw_Server_API.app.core.exceptions import ChatBadRequestError
from tldw_Server_API.app.core.LLM_Calls import provider_config_resolution
from tldw_Server_API.app.core.LLM_Calls.extra_body_compat_catalog import get_provider_extra_body_compat
from tldw_Server_API.app.core.LLM_Calls.llamacpp_request_extensions import resolve_llamacpp_runtime_caps
from tldw_Server_API.app.core.LLM_Calls.providers import local_adapters as local
from tldw_Server_API.app.core.Provider_Credentials.byok_config import normalize_runtime_environment_config_value

_MESSAGES = [{"role": "user", "content": "hello"}]
_MODEL = "test-model"
_ENDPOINT = "http://127.0.0.1:8080/v1"
_FLAGS = [
    *[(value, False) for value in (None, False, 0, "false", "0", "no", "n", " OFF ", "disabled", "", "unknown")],
    *[(value, True) for value in (True, 1, "true", "1", "yes", "y", " ON ", "enabled")],
]


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Capture the actual outbound body without contacting a model server."""
    payloads = []

    def fetch(**kwargs: Any) -> httpx.Response:
        payloads.append(kwargs["json"])
        return httpx.Response(
            200,
            request=httpx.Request("POST", kwargs["url"]),
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "model": _MODEL,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            },
        )

    monkeypatch.setenv("LOCAL_LLM_API_URL", _ENDPOINT)
    monkeypatch.delenv("LOCAL_LLM_STRICT_OPENAI_COMPAT", raising=False)
    monkeypatch.setattr(local._LocalAdapterBase, "http_fetcher", staticmethod(fetch))
    return payloads


@pytest.mark.unit
@pytest.mark.parametrize("value, strict", _FLAGS)
@pytest.mark.parametrize(
    "adapter_type, section",
    [
        (local.LocalLLMAdapter, "local_llm"),
        (local.LlamaCppAdapter, "llama_api"),
        (local.OobaAdapter, "ooba_api"),
        (local.TabbyAPIAdapter, "tabby_api"),
        (local.VLLMAdapter, "vllm_api"),
        (local.OllamaAdapter, "ollama_api"),
        (local.AphroditeAdapter, "aphrodite_api"),
    ],
)
def test_strict_mode_matches_advertised_extensions(
    adapter_type: type, section: str, value: Any, strict: bool, monkeypatch: pytest.MonkeyPatch, sent: list
) -> None:
    """The strict allowlist and provider capability report must agree for each setting."""
    settings = {"api_ip": _ENDPOINT, "api_url": _ENDPOINT}
    if value is not None:
        settings["strict_openai_compat"] = value
    config = {section: settings}
    monkeypatch.setattr(provider_config_resolution, "load_settings", lambda: config)
    adapter = adapter_type()
    sampling = {"top_k": 7}
    if adapter.name != "ollama":
        sampling["min_p"] = 0.03
    extensions = {**sampling, "vendor_option": "custom"}
    adapter.chat(
        {
            "app_config": config,
            "model": _MODEL,
            "messages": _MESSAGES,
            **sampling,
            "extra_body": {"vendor_option": "custom"},
        }
    )
    [body] = sent
    assert body["messages"] == _MESSAGES
    assert {key: body[key] for key in extensions if key in body} == ({} if strict else extensions)
    report = get_provider_extra_body_compat(adapter.name, runtime_context=settings)
    assert report["supported"] is (not strict)


@pytest.mark.unit
@pytest.mark.parametrize("value, strict", _FLAGS)
def test_strict_mode_matches_llama_options_and_catalog(
    value: Any, strict: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Config, catalog and llama.cpp extension checks share flag spelling rules."""
    monkeypatch.delenv("LOCAL_LLM_STRICT_OPENAI_COMPAT", raising=False)
    config = ConfigParser()
    config["Local-API"] = {"strict_openai_compat": str(value)}
    assert _build_runtime_context(config)["strict_openai_compat"] is strict
    caps = resolve_llamacpp_runtime_caps(app_config={"llama_api": {"strict_openai_compat": value}})
    assert caps["strict_openai_compat"] is strict
    assert normalize_runtime_environment_config_value("local-llm", "strict_openai_compat", str(value)) is strict
    monkeypatch.setenv("LOCAL_LLM_STRICT_OPENAI_COMPAT", str(value))
    assert _writing_runtime_context()["strict_openai_compat"] is strict


@pytest.mark.integration
@pytest.mark.parametrize("options", [{"tools": [], "tool_choice": "auto"}, {"tool_choice": "none"}])
def test_chat_can_disable_tools_without_definitions(
    authenticated_client: TestClient, sent: list, options: dict
) -> None:
    """Both public request forms disable tools on the wire."""
    response = authenticated_client.post(
        "/api/v1/chat/completions",
        json={"api_provider": "local-llm", "model": _MODEL, "messages": _MESSAGES, "save_to_db": False, **options},
    )
    assert response.status_code == 200, response.text
    [body] = sent
    assert body["tool_choice"] == "none" and "tools" not in body


@pytest.mark.unit
@pytest.mark.parametrize("choice", ["required", {"type": "function", "function": {"name": "lookup"}}])
def test_tool_selection_still_requires_definitions(sent: list, choice: Any) -> None:
    """A named or required call cannot run without tools."""
    with pytest.raises(ChatBadRequestError, match="tool_choice requires tools"):
        local.LocalLLMAdapter().chat({"model": _MODEL, "messages": _MESSAGES, "tool_choice": choice})
    assert not sent


@pytest.mark.unit
def test_configured_tool_choice_still_requires_definitions(sent: list) -> None:
    """Defaults applied after registry validation must still require tools."""
    with pytest.raises(ChatBadRequestError, match="tool_choice requires tools"):
        local.LocalLLMAdapter().chat(
            {"model": _MODEL, "messages": _MESSAGES, "app_config": {"local_llm": {"tool_choice": "required"}}}
        )
    assert not sent


@pytest.mark.unit
def test_blocked_provider_still_rejects_tool_choice(sent: list, monkeypatch: pytest.MonkeyPatch) -> None:
    """llama.cpp rejects the parameter even when the value is none."""
    monkeypatch.setattr(provider_config_resolution, "load_settings", lambda: {"llama_api": {"api_ip": _ENDPOINT}})
    with pytest.raises(ChatBadRequestError, match="Blocked fields.*tool_choice"):
        local.LlamaCppAdapter().chat({"model": _MODEL, "messages": _MESSAGES, "tool_choice": "none"})
    assert not sent
