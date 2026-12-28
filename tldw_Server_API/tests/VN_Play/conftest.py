"""Offline provider transport for VN integration tests."""

import json
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest

from tldw_Server_API.app.core import config_llm_providers
from tldw_Server_API.app.core.LLM_Calls import adapter_utils, gateway
from tldw_Server_API.app.core.LLM_Calls.providers import openai_adapter
from tldw_Server_API.app.core.Usage.llm_call_context import current_llm_user_id


@dataclass
class VNTransport:
    """Capture the serialized provider requests and serve queued JSON answers."""

    replies: list[dict[str, Any] | int] = field(default_factory=list)
    payloads: list[dict[str, Any]] = field(default_factory=list)
    owners: list[int | None] = field(default_factory=list)

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.payloads.append(json.loads(request.content))
        self.owners.append(current_llm_user_id())
        reply = self.replies.pop(0)
        if isinstance(reply, int):
            return httpx.Response(reply, json={"error": {"message": "Provider unavailable"}})
        return httpx.Response(
            200,
            json={
                "id": "vn-completion",
                "model": self.payloads[-1]["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(reply)},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
            },
        )


@pytest.fixture
def vn_transport(monkeypatch: pytest.MonkeyPatch) -> VNTransport:
    """Run the gateway and OpenAI adapter offline, including payload serialization."""
    transport = VNTransport()
    config = {
        "llm_api_settings": {"default_api": "openai"},
        "openai_api": {"model": "gpt-4o-mini"},
    }
    monkeypatch.setattr(config_llm_providers, "load_and_log_configs", lambda: config)
    monkeypatch.setattr(adapter_utils, "ensure_app_config", lambda _: config)
    monkeypatch.setattr(adapter_utils, "resolve_provider_api_key_from_config", lambda *_: "offline")
    monkeypatch.setattr(gateway, "has_model_listing", lambda _: False)
    monkeypatch.setattr(
        openai_adapter,
        "http_client_factory",
        lambda **kwargs: httpx.Client(transport=httpx.MockTransport(transport.respond), **kwargs),
    )
    return transport
