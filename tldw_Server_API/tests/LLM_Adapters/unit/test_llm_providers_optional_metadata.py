"""Keep optional catalog defaults distinct from invalid provider configuration."""

import configparser

import pytest

from tldw_Server_API.app.api.v1.endpoints import llm_providers
from tldw_Server_API.app.core.LLM_Calls.provider_readiness import ModelDiscoveryResult

pytestmark = pytest.mark.unit


def _catalog_config(max_tokens: str) -> configparser.ConfigParser:
    """Build the minimal configured OpenAI catalog input.

    Args:
        max_tokens: Raw optional token limit, including blank or invalid values.

    Returns:
        An isolated parser with one OpenAI model and an empty local section.
    """
    config = configparser.ConfigParser()
    config.add_section("API")
    config.set("API", "openai_api_key", "sk-test")
    config.set("API", "openai_model", "gpt-4o-mini")
    config.set("API", "openai_max_tokens", max_tokens)
    config.add_section("Local-API")
    return config


def _patch_catalog_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    config: configparser.ConfigParser,
) -> None:
    """Isolate catalog assembly from providers, inventory and tokenizer probes.

    Args:
        monkeypatch: Scoped replacements for catalog dependencies.
        config: In-memory provider settings returned by the configuration loader.
    """
    monkeypatch.setattr("tldw_Server_API.app.core.config.load_comprehensive_config", lambda: config)
    monkeypatch.setattr("tldw_Server_API.app.core.config_llm_providers.get_api_keys", lambda: {})
    monkeypatch.setattr(llm_providers, "get_provider_manager", lambda: None)
    monkeypatch.setattr("tldw_Server_API.app.core.LLM_Calls.provider_model_inventory.discover_provider_models", lambda *_args, **_kwargs: ModelDiscoveryResult("ready", ("gpt-4o-mini",)))
    monkeypatch.setattr(llm_providers, "_llm_registry_capability_envelopes", lambda: {})
    monkeypatch.setattr("tldw_Server_API.app.core.LLM_Calls.provider_readiness.configured_endpoint_probe_enabled", lambda: False)
    monkeypatch.setattr(
        llm_providers,
        "_resolve_model_tokenizer_support",
        lambda *_args, **_kwargs: {
            "available": False,
            "tokenizer": None,
            "kind": None,
            "source": None,
            "detokenize": False,
            "count_accuracy": "unavailable",
            "strict_mode_effective": False,
        },
    )


def test_blank_optional_max_tokens_keeps_provider_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep a configured provider visible when its optional token limit is blank.

    Args:
        monkeypatch: Scoped catalog dependency replacements.
    """
    _patch_catalog_dependencies(monkeypatch, _catalog_config(""))

    result = llm_providers.get_configured_providers()

    openai = next(provider for provider in result["providers"] if provider["name"] == "openai")
    assert "max_tokens" not in openai


def test_valid_optional_max_tokens_is_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retain valid token, temperature and streaming metadata through the route.

    Args:
        monkeypatch: Scoped catalog dependency replacements.
    """
    config = _catalog_config("8192")
    config.set("API", "openai_temperature", "0.35")
    config.set("API", "openai_streaming", "True")
    _patch_catalog_dependencies(monkeypatch, config)

    result = llm_providers.get_configured_providers()

    openai = next(provider for provider in result["providers"] if provider["name"] == "openai")
    assert openai["max_tokens"] == 8192
    assert openai["default_temperature"] == 0.35
    assert openai["supports_streaming"] is True


def test_invalid_nonblank_max_tokens_keeps_config_error_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve the existing sanitized catalog error for a malformed token limit.

    Args:
        monkeypatch: Scoped catalog dependency replacements.
    """
    _patch_catalog_dependencies(monkeypatch, _catalog_config("not-an-integer"))

    result = llm_providers.get_configured_providers()

    assert result["providers"] == []
    assert result["error"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("openai_max_tokens", "private-invalid-marker"),
        ("openai_temperature", "private-invalid-marker"),
        ("openai_temperature", "nan"),
        ("openai_temperature", "inf"),
    ],
)
def test_bad_provider_default_keeps_other_configured_models(monkeypatch: pytest.MonkeyPatch, field: str, value: str) -> None:
    config = _catalog_config("1000")
    config.set("API", field, value)
    config.set("API", "anthropic_api_key", "test-anthropic")
    config.set("API", "anthropic_model", "model-ok")
    _patch_catalog_dependencies(monkeypatch, config)
    result = llm_providers.get_configured_providers()

    assert any(p["name"] == "anthropic" and p["is_configured"] and p["models"] for p in result["providers"])
    assert result["total_configured"] == 1
    assert "openai" in str(result["warnings"]).lower()
    assert "private-invalid-marker" not in str(result["warnings"])
    assert "error" not in result


@pytest.mark.parametrize("configured", [(), ("openai",), ("openai", "anthropic")])
def test_total_configured_excludes_catalog_only_entries(
    monkeypatch: pytest.MonkeyPatch, configured: tuple[str, ...]
) -> None:
    config = _catalog_config("2000")
    config.remove_option("API", "openai_api_key")
    for provider in configured:
        config.set("API", f"{provider}_api_key", f"test-{provider}")
    _patch_catalog_dependencies(monkeypatch, config)
    result = llm_providers.get_configured_providers()

    assert {p["name"] for p in result["providers"] if p["is_configured"]} == set(configured)
    assert len(result["providers"]) > len(configured)
    assert result["total_configured"] == len(configured)


def test_administratively_disabled_provider_remains_distinct_from_missing_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides as overrides

    _patch_catalog_dependencies(monkeypatch, _catalog_config("2000"))
    monkeypatch.setattr(
        overrides,
        "get_llm_provider_overrides_snapshot",
        lambda: {"openai": overrides.LLMProviderOverride("openai", is_enabled=False)},
    )
    result = llm_providers.get_configured_providers()
    disabled = next(p for p in result["providers"] if p["name"] == "openai")
    assert disabled["readiness_reason_code"] == "provider_disabled"
    assert result["total_configured"] == 0


@pytest.mark.asyncio
async def test_empty_listing_preserves_unavailable_source_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def cannot_read():
        raise ValueError("private-invalid-marker")

    monkeypatch.setattr("tldw_Server_API.app.core.config.load_comprehensive_config", cannot_read)
    result = await llm_providers.get_llm_providers(include_deprecated=False, user_id=None)
    assert result["total_configured"] == 0
    assert result["error"]
    assert "private-invalid-marker" not in str(result)
