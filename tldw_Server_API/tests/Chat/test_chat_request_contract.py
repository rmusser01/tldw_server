"""Regression tests for the public chat request and its FastAPI validation path."""

import sys
from configparser import ConfigParser
from copy import deepcopy
from importlib.machinery import ModuleSpec
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.schemas.chat_request_schemas import (
    ChatCompletionRequest,
    ChatCompletionUserMessageParam,
)

_MESSAGES = [{"role": "user", "content": "hello"}]
_IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}}
_INVALID = [
    pytest.param([], (), id="request"),
    pytest.param({"messages": [42]}, ("messages", 0), id="message"),
    pytest.param(
        {
            "messages": _MESSAGES,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {"properties": {"key": {"type": ["string", {}]}}},
                    },
                }
            ],
        },
        ("tools", 0, "ToolDefinition", "function", "parameters"),
        id="tool-type",
    ),
]


@pytest.mark.unit
@pytest.mark.parametrize("payload, location", _INVALID)
def test_invalid_chat_request_reports_validation_error(payload: Any, location: tuple) -> None:
    """Keep errors on the malformed field, including the message or tool index."""
    with pytest.raises(ValidationError) as exc:
        ChatCompletionRequest.model_validate(payload)
    errors = exc.value.errors()
    if location:
        assert any(error["loc"][: len(location)] == location for error in errors)
    else:
        assert errors[0]["loc"] == ()


@pytest.mark.integration
@pytest.mark.parametrize("payload, location", _INVALID)
def test_invalid_chat_request_returns_422(authenticated_client: TestClient, payload: Any, location: tuple) -> None:
    """The public route returns FastAPI validation details for each invalid shape."""
    response = authenticated_client.post("/api/v1/chat/completions", json=payload)
    assert response.status_code == 422, response.text
    errors = response.json()["detail"]
    assert any(error["loc"][: len(location) + 1] == ["body", *location] for error in errors)


@pytest.mark.unit
def test_normalization_preserves_caller_input_and_legacy_function_call() -> None:
    """Normalizing empty tool lists should leave the caller's request reusable."""
    call = {"name": "lookup", "arguments": "{}"}
    payload = {
        "messages": [{"role": "assistant", "function_call": call}],
        "tools": [],
        "tool_choice": "auto",
        "logprobs": True,
        "top_logprobs": 3,
    }
    original = deepcopy(payload)
    for _ in range(2):
        request = ChatCompletionRequest.model_validate(payload)
        assert payload == original
        assert request.tools is None and request.tool_choice == "none"
        assert request.logprobs is True and request.top_logprobs == 3
        assert request.messages[0].model_dump()["function_call"] == call


@pytest.mark.unit
@pytest.mark.parametrize("length", [100_000, 100_001])
def test_user_message_budget_counts_unicode_across_text_parts_only(length: int) -> None:
    """Splitting a message around an image cannot change its text budget."""
    text = "🌏" * length
    parts = [
        {"type": "text", "text": text[:60_000]},
        _IMAGE,
        {"type": "text", "text": text[60_000:]},
    ]
    for content in (text, parts):
        if length == 100_000:
            ChatCompletionUserMessageParam(role="user", content=content)
        else:
            with pytest.raises(ValidationError, match="maximum length"):
                ChatCompletionUserMessageParam(role="user", content=content)


@pytest.mark.unit
def test_image_only_and_small_mixed_messages_remain_valid() -> None:
    """Each message preserves its own image and text parts."""
    text = {"type": "text", "text": "hello"}
    request = ChatCompletionRequest(
        messages=[
            {"role": "user", "content": [_IMAGE]},
            {"role": "user", "content": [text, _IMAGE, text]},
        ]
    )
    assert [len(message.content) for message in request.messages] == [1, 3]


@pytest.mark.unit
def test_registered_providers_validate_without_mlx_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Schema validation accepts the registry names without resolving optional adapters."""
    from tldw_Server_API.app.core.LLM_Calls.adapter_registry import ChatProviderRegistry

    monkeypatch.setitem(sys.modules, "mlx_lm", None)
    for provider in ChatProviderRegistry.DEFAULT_ADAPTERS:
        request = ChatCompletionRequest(api_provider=provider, messages=_MESSAGES)
        assert request.api_provider == provider
    with pytest.raises(ValidationError, match="Unsupported api_provider"):
        ChatCompletionRequest(api_provider="unknown-provider", messages=_MESSAGES)


@pytest.mark.integration
@pytest.mark.parametrize("source", ["env", "section"])
def test_mlx_catalog_model_can_complete_chat(
    authenticated_client: TestClient, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """Select the advertised MLX model and dispatch through the real chat adapter."""
    from tldw_Server_API.app.core import config
    from tldw_Server_API.app.core.LLM_Calls.providers import mlx_provider

    model = "example/local-model"
    runtime = SimpleNamespace(
        __spec__=ModuleSpec("mlx_lm", loader=None),
        load=lambda path, **kwargs: (path, object()),
        generate=lambda model, tokenizer, prompt, **kwargs: f"{model} replied",
    )
    monkeypatch.setitem(sys.modules, "mlx_lm", runtime)
    registry = mlx_provider.MLXSessionRegistry()
    monkeypatch.setattr(mlx_provider, "_registry", registry)
    registry.load(model_path=model, overrides={"compile": False, "warmup": False})
    settings = ConfigParser()
    if source == "env":
        monkeypatch.setenv("MLX_MODEL_PATH", model)
    else:
        monkeypatch.delenv("MLX_MODEL_PATH", raising=False)
        settings["MLX"] = {"mlx_model_path": model}
    with monkeypatch.context() as catalog:
        catalog.setattr(config, "load_comprehensive_config", lambda: settings)
        response = authenticated_client.get("/api/v1/llm/models/metadata")
    assert response.status_code == 200, response.text
    models = [item for item in response.json()["models"] if item["provider"] == "mlx" and item["provider_enabled"]]
    assert [item["name"] for item in models] == [model]
    entry = models[0]
    completion = authenticated_client.post(
        "/api/v1/chat/completions",
        json={"api_provider": entry["provider"], "model": entry["name"], "messages": _MESSAGES, "save_to_db": False},
    )
    assert completion.status_code == 200, completion.text
    assert completion.json()["choices"][0]["message"]["content"] == f"{model} replied"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_configured_per_message_limit_also_counts_combined_text() -> None:
    """A tighter server limit must apply to each complete message individually."""
    from tldw_Server_API.app.core.Chat.chat_helpers import validate_request_payload

    part = {"type": "text", "text": "🌏"}
    request = ChatCompletionRequest(
        messages=[
            {"role": "user", "content": [part, _IMAGE, part]},
            {"role": "user", "content": [part, part]},
        ]
    )
    assert await validate_request_payload(request, max_text_length=2) == (True, None)
    valid, error = await validate_request_payload(request, max_text_length=1)
    assert not valid and "too long" in error
