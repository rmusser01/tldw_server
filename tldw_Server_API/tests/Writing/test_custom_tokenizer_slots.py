"""Writing tokenizer routing for numbered custom providers."""

import configparser
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.custom_openai_providers import (
    custom_openai_aliases,
    custom_openai_config_option_names,
    custom_openai_provider_name,
)
from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver as resolver


@pytest.mark.parametrize(
    "slot,provider,index",
    [
        (slot, provider, index)
        for slot in (1, 2, 37, 99)
        for provider in (custom_openai_provider_name(slot), *custom_openai_aliases(slot))
        for index in range(len(custom_openai_config_option_names(slot, "ip")))
    ],
)
def test_custom_tokenizer_uses_only_selected_slot(monkeypatch, slot, provider, index):
    config = configparser.ConfigParser()
    config["API"] = {"custom_openai_api_ip": "http://localhost:9000"}
    base = f"http://localhost:{9100 + slot}"
    config["API"][custom_openai_config_option_names(slot, "ip")[index]] = base
    config["API"][custom_openai_config_option_names(slot, "key")[index]] = f"test-{slot}"
    calls = []

    def post(*, url, headers, payload, timeout):
        calls.append((url, headers.get("Authorization"), payload["model"]))
        return SimpleNamespace(status_code=200, json=lambda: {"tokens": [4, 8]})

    monkeypatch.setattr(resolver, "_http_post", post)
    result = resolver.resolve_tokenizer(provider, "local", config_parser=config, strict_mode_effective=True)
    assert result.count_accuracy == "exact"
    assert result.encoding.encode("hello") == [4, 8]
    assert calls == [(f"{base}/api/tokenize", f"Bearer test-{slot}", "local")]


def test_custom_slot_two_skips_placeholders_and_keeps_host_guard():
    config = configparser.ConfigParser()
    config["API"] = {
        "custom_openai2_api_ip": "<unset>",
        "custom_openai_api_2_ip": "https://api.openai.com/v1",
    }
    result = resolver.resolve_provider_native_tokenizer("custom-openai-api-2", "local", config_parser=config)
    assert not result.available
    assert "OpenAI-hosted" in result.error
