import pytest

from tldw_Server_API.app.core import config_llm_providers
from tldw_Server_API.app.core.AuthNZ.llm_provider_overrides import (
    LLMProviderOverride,
    set_llm_provider_overrides_cache_for_tests,
)
from tldw_Server_API.app.core.Chat import chat_request_schemas, chat_service
from tldw_Server_API.app.core.LLM_Calls import gateway
from tldw_Server_API.tests.helpers.provider_keys import api_keys_source


@pytest.mark.parametrize("prefer_module_keys_in_tests", [True, False])
def test_resolver_reads_what_production_reads_under_pytest_and_test_mode(monkeypatch, prefer_module_keys_in_tests):
    """TASK-13950.13: the resolver reads config_llm_providers.get_api_keys, whatever the test flags."""
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "chat/test")
    monkeypatch.setenv("TEST_MODE", "1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(config_llm_providers, "get_api_keys", lambda **_: {"openai": "env-key"})

    key, debug = gateway.resolve_provider_api_key("openai", prefer_module_keys_in_tests=prefer_module_keys_in_tests)

    assert (key, debug["selected_source"]) == ("env-key", "config")
    assert "module_sources" not in debug and "test_flags" not in debug


def test_the_old_paths_are_the_moved_objects():
    assert chat_service.resolve_provider_api_key is gateway.resolve_provider_api_key
    assert chat_request_schemas.ALL_SUPPORTED_PROVIDER_NAMES_LIST is config_llm_providers.ALL_SUPPORTED_PROVIDER_NAMES_LIST
    assert not hasattr(chat_service, "resolve_static_provider_fallback")


def test_api_keys_source_layers_test_keys_over_the_real_source(monkeypatch):
    monkeypatch.setattr(config_llm_providers, "get_api_keys", lambda **_: {"openai": "env-key", "groq": "groq-key"})
    monkeypatch.setattr(config_llm_providers, "get_api_keys", api_keys_source({"openai": "test-key", "anthropic": None}))

    assert gateway.resolve_provider_api_key("openai")[0] == "test-key"
    assert gateway.resolve_provider_api_key("groq")[0] == "groq-key"
    assert gateway.resolve_provider_api_key("anthropic")[0] is None


def test_get_api_keys_supports_hyphenated_provider_env_vars(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_API_KEY", "local-key")
    monkeypatch.setenv("CUSTOM_OPENAI_API_KEY", "custom-key")
    monkeypatch.setattr(config_llm_providers, "load_and_log_configs", lambda: {})

    keys = config_llm_providers.get_api_keys()

    assert keys.get("local-llm") == "local-key"
    assert keys.get("custom-openai-api") == "custom-key"


def test_get_api_keys_supports_numbered_custom_openai_env_vars(monkeypatch):
    monkeypatch.setenv("CUSTOM_OPENAI_API_KEY_99", "custom-key-99")
    monkeypatch.setattr(config_llm_providers, "load_and_log_configs", lambda: {})

    keys = config_llm_providers.get_api_keys()

    assert keys.get("custom-openai-api-99") == "custom-key-99"


def test_resolver_prefers_provider_override(monkeypatch):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("TEST_MODE", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(config_llm_providers, "get_api_keys", lambda **_: {"openai": "env-key"})

    set_llm_provider_overrides_cache_for_tests(
        {
            "openai": LLMProviderOverride(
                provider="openai",
                api_key="override-key",
            )
        }
    )

    try:
        resolved_key, debug_info = gateway.resolve_provider_api_key("openai")
        assert resolved_key == "override-key"
        assert debug_info["selected_source"] == "override"
    finally:
        set_llm_provider_overrides_cache_for_tests({})


@pytest.mark.parametrize("extra_providers", [0, 500])
def test_chat_key_reads_only_requested_provider(monkeypatch, extra_providers):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides

    reads = []

    class TrackedConfig(dict):
        def get(self, name, default=None):
            reads.append(name)
            return super().get(name, default)

    def getenv(name):
        reads.append(name)
        return None

    class UnrelatedOverride(LLMProviderOverride):
        def __deepcopy__(self, memo):
            reads.append("unrelated override")
            return self

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    names = ["openai", *(f"other-{index}" for index in range(extra_providers))]
    env_names = {name: (f"{name.upper()}_API_KEY",) for name in names}
    monkeypatch.setattr(config_llm_providers, "PROVIDER_KEY_ENV_NAMES", env_names)
    config = TrackedConfig(api_keys={"openai": "fixture"})
    monkeypatch.setattr(config_llm_providers, "ALL_SUPPORTED_PROVIDER_NAMES_LIST", names)
    monkeypatch.setattr(config_llm_providers, "load_and_log_configs", lambda: config)
    monkeypatch.setattr(config_llm_providers, "os", SimpleNamespace(getenv=getenv))
    monkeypatch.setattr(llm_provider_overrides, "_OVERRIDE_CACHE", {"groq": UnrelatedOverride("groq")})
    monkeypatch.setattr(llm_provider_overrides, "_OVERRIDE_CACHE_HEALTHY", True)
    monkeypatch.setattr(llm_provider_overrides, "_OVERRIDE_CACHE_TTL_DISABLED_FOR_TESTS", True)

    key, debug = chat_service.resolve_provider_api_key("openai")

    assert bool(key)
    assert debug["selected_source"] == "config"
    assert reads == ["OPENAI_API_KEY", "openai_api", "api_keys"]


def test_resolver_reads_rotating_numbered_alias_and_empty_env_before_config(monkeypatch):
    canonical = "custom-openai-api-99"
    config = {
        "custom_openai_api_99": {"api_key": "section-fixture"},
        "api_keys": {canonical: "legacy-fixture"},
    }
    monkeypatch.setattr(config_llm_providers, "load_and_log_configs", lambda: config)
    for name in ("CUSTOM_OPENAI_API_KEY_99", "CUSTOM_OPENAI99_API_KEY", "CUSTOM_OPENAI_API_99_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def check(expected, source):
        key, debug = gateway.resolve_provider_api_key("openai-compatible-99", include_override=False)
        matches = key == expected and config_llm_providers.get_api_keys()[canonical] == (expected or "")
        assert matches
        assert debug["selected_source"] == source
        assert debug["raw_value_was_empty"] == (expected is None)
        assert "fixture" not in repr(debug)

    check("section-fixture", "config")
    config.pop("custom_openai_api_99")
    check("legacy-fixture", "config")
    monkeypatch.setenv("CUSTOM_OPENAI99_API_KEY", "first-fixture")
    check("first-fixture", "env")
    monkeypatch.setenv("CUSTOM_OPENAI99_API_KEY", "second-fixture")
    check("second-fixture", "env")
    monkeypatch.setenv("CUSTOM_OPENAI_API_KEY_99", "")
    check(None, "env")


def test_numbered_env_hit_skips_loading_config(monkeypatch):
    monkeypatch.setenv("CUSTOM_OPENAI2_API_KEY", "selected-fixture")
    monkeypatch.setenv("CUSTOM_OPENAI_API_KEY_2", "fallback-fixture")
    monkeypatch.setattr(config_llm_providers, "load_and_log_configs", lambda: pytest.fail("unexpected config load"))
    key, debug = gateway.resolve_provider_api_key("custom_openai_api_2", include_override=False)
    selected = key == "selected-fixture"
    assert selected
    assert debug["selected_source"] == "env"


def test_unknown_provider_cannot_select_unregistered_env_key(monkeypatch):
    monkeypatch.setenv("UNREGISTERED_API_KEY", "unregistered-fixture")
    monkeypatch.setattr(config_llm_providers, "load_and_log_configs", lambda: {})
    key, debug = gateway.resolve_provider_api_key("unregistered", include_override=False)
    assert not key and debug["selected_source"] == "missing"
