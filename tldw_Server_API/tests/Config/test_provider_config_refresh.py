"""File-owned environment defaults and bounded provider configuration lookups."""

from __future__ import annotations

import copy
import os
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.api.v1.endpoints import chat, config_info
from tldw_Server_API.app.core import config, config_llm_providers
from tldw_Server_API.app.core.Chat.chat_request_schemas import ChatCompletionRequest

pytestmark = pytest.mark.unit


@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    # Do not import real dotenv values or change the test runner's process defaults.
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(config, "_FILE_ENV_DEFAULTS", {}, raising=False)
    monkeypatch.setattr(config, "_COMPREHENSIVE_ENV_LOADED", False, raising=False)
    for name in (
        *config_info._PROVIDER_ENV_KEY_MAP.values(),
        "HTTP_MAX_CONNECTIONS",
        "HTTP_MAX_REDIRECTS",
        "RAG_STRICT_EXTRACTIVE",
        "IMPLICIT_FEEDBACK_ENABLED",
        "EGRESS_ALLOWLIST",
        "EGRESS_DENYLIST",
        "WORKFLOWS_EGRESS_PROFILE",
        "SEARCH_DEFAULT_MODE",
    ):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "config.txt"
    monkeypatch.setattr(config, "resolve_config_file", lambda: path)
    monkeypatch.setattr(config, "_candidate_env_paths", lambda *_: [])
    config.refresh_config_cache()
    try:
        yield path
    finally:
        config.refresh_config_cache()


@pytest.mark.parametrize("invalidate", [config.refresh_config_cache, config.clear_config_cache])
def test_reload_reconciles_owned_defaults_and_removals(settings_file, invalidate):
    def apply_edit(text):
        settings_file.write_text(text)
        invalidate()

    settings_file.write_text("[API]\n")
    invalidate()
    config.load_comprehensive_config()
    assert "HTTP_MAX_CONNECTIONS" not in os.environ
    original = (
        "[HTTP]\nmax_connections=17\nmax_redirects=4\n"
        "[RAG]\nstrict_extractive=true\nimplicit_feedback_enabled=false\n"
        "[Egress]\negress_allowlist=one.example\negress_denylist=blocked.example\n"
    )
    apply_edit(original)
    # File-owned defaults must update immediately on invalidation, before load_comprehensive_config().
    assert os.getenv("HTTP_MAX_CONNECTIONS") == "17"
    assert os.getenv("EGRESS_ALLOWLIST") == "one.example"
    assert os.getenv("EGRESS_DENYLIST") == "blocked.example"
    assert config.rag_strict_extractive()
    assert not config.implicit_feedback_enabled()
    changed = (
        "[HTTP]\nmax_connections=23\n"
        "[RAG]\nstrict_extractive=false\nimplicit_feedback_enabled=true\n"
        "[Egress]\negress_allowlist=two.example\n"
    )
    for _ in range(2):
        apply_edit(changed)
        assert os.getenv("HTTP_MAX_CONNECTIONS") == "23"
        assert "HTTP_MAX_REDIRECTS" not in os.environ
        assert "EGRESS_DENYLIST" not in os.environ
        assert os.getenv("EGRESS_ALLOWLIST") == "two.example"
        assert not config.rag_strict_extractive()
        assert config.implicit_feedback_enabled()
    # A malformed INI edit must retain the last known-good file defaults rather than failing open.
    apply_edit("[BrokenSection\nnot valid ini")
    assert os.getenv("HTTP_MAX_CONNECTIONS") == "23"
    assert os.getenv("EGRESS_ALLOWLIST") == "two.example"
    apply_edit("[API]\n")
    assert {
        "HTTP_MAX_CONNECTIONS",
        "RAG_STRICT_EXTRACTIVE",
        "IMPLICIT_FEEDBACK_ENABLED",
        "EGRESS_ALLOWLIST",
        "EGRESS_DENYLIST",
    }.isdisjoint(os.environ)


def test_external_replacements_and_preexisting_values_win(settings_file, monkeypatch):
    monkeypatch.setenv("HTTP_MAX_CONNECTIONS", "17")
    monkeypatch.setenv("RAG_STRICT_EXTRACTIVE", "")
    settings_file.write_text(
        "[HTTP]\nmax_connections=17\n[RAG]\nstrict_extractive=true\n[Egress]\negress_allowlist=one.example"
    )
    config.load_comprehensive_config()
    monkeypatch.setenv("EGRESS_ALLOWLIST", "manual.example")
    for contents in ("[HTTP]\nmax_connections=23\n[Egress]\negress_allowlist=two.example", "[API]\n"):
        settings_file.write_text(contents)
        config.refresh_config_cache()
        config.load_comprehensive_config()
        assert os.getenv("HTTP_MAX_CONNECTIONS") == "17"
        assert os.getenv("RAG_STRICT_EXTRACTIVE") == ""
        assert os.getenv("EGRESS_ALLOWLIST") == "manual.example"


def test_warm_chat_requests_and_key_rotation(settings_file, monkeypatch):
    settings_file.write_text("[API]\ndefault_api=anthropic\nopenai_api_key=file-one\n")
    assert chat._get_default_provider() == "anthropic"
    caller_keys = config_llm_providers.get_api_keys()
    assert caller_keys["openai"] == "file-one"
    caller_keys["openai"] = "caller-only"
    reads = Mock(wraps=config.load_comprehensive_config().get)
    monkeypatch.setattr(config.load_comprehensive_config(), "get", reads)
    for provider in ("openai", None):
        message = ChatCompletionRequest.model_validate(
            {
                "api_provider": provider,
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello"}],
            }
        )
        default = chat._get_default_provider()
        result = chat.resolve_provider_and_model(
            request_data=message,
            metrics_default_provider=default,
            normalize_default_provider=default,
            routing_decision=None,
        )
        assert result[2] == (provider or "anthropic")
        assert config_llm_providers.get_api_keys()["openai"] == "file-one"
    assert reads.call_count == 0
    monkeypatch.setenv("OPENAI_API_KEY", "environment")
    assert config_llm_providers.get_api_keys()["openai"] == "environment"
    settings_file.write_text("[API]\ndefault_api=groq\nopenai_api_key=file-two\n")
    config.refresh_config_cache()
    assert chat._get_default_provider() == "groq"
    assert config_llm_providers.get_api_keys()["openai"] == "environment"
    monkeypatch.delenv("OPENAI_API_KEY")
    assert config_llm_providers.get_api_keys()["openai"] == "file-two"


def test_shared_snapshot_is_read_only_but_caller_copies_are_mutable(settings_file, monkeypatch):
    monkeypatch.setattr(config, "_build_and_log_configs", lambda: {"section": {"items": ["first"]}})
    shared = config.load_and_log_configs()
    assert shared is not None
    with pytest.raises(TypeError):
        shared["extra"] = 2
    with pytest.raises(TypeError):
        shared["section"].update(items=[])
    with pytest.raises(TypeError):
        shared["section"]["items"].append("extra")
    shallow_dict = copy.copy(shared)
    shallow_dict["extra"] = 1
    shallow_list = copy.copy(shared["section"]["items"])
    shallow_list.append("local")
    caller = copy.deepcopy(shared)
    caller["section"]["items"].append("extra")
    caller["section"]["new"] = 3
    assert config.load_and_log_configs() == {"section": {"items": ["first"]}}


@pytest.mark.asyncio
async def test_provider_status_resolves_one_map_per_response(settings_file, monkeypatch):
    projection = Mock(return_value={})
    monkeypatch.setattr(config_llm_providers, "get_api_keys", projection)
    result = await config_info.list_configured_providers({})
    assert not result.any_configured
    assert projection.call_count == 1
    monkeypatch.setenv("OPENAI_API_KEY", "env-example-one1")
    projection.return_value = {"openai": "cfg-example-two2", "anthropic": "cfg-example-end3"}
    result = await config_info.list_configured_providers({})
    by_name = {entry.name: entry for entry in result.providers}
    assert (by_name["openai"].key_source, by_name["openai"].key_hint) == ("env", "env...one1")
    assert (by_name["anthropic"].key_source, by_name["anthropic"].key_hint) == ("config", "cfg...end3")
    assert projection.call_count == 2


@pytest.mark.asyncio
async def test_failed_map_load_retries_on_next_request_only(settings_file, monkeypatch):
    projection = Mock(side_effect=[RuntimeError("config read failed"), {"anthropic": "cfg-example-end3"}])
    monkeypatch.setattr(config_llm_providers, "get_api_keys", projection)
    monkeypatch.setenv("OPENAI_API_KEY", "env-example-one1")
    first = await config_info.list_configured_providers({})
    assert [p.name for p in first.providers if p.key_hint] == ["openai"]
    second = await config_info.list_configured_providers({})
    assert [p.name for p in second.providers if p.key_hint] == ["openai", "anthropic"]
    assert projection.call_count == 2
