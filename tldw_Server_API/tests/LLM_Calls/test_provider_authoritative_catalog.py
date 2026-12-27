"""Current cloud IDs cannot be resurrected by historical/configured inventories."""

from configparser import ConfigParser
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import llm_providers as catalog
from tldw_Server_API.app.core.AuthNZ import llm_provider_overrides as overrides
from tldw_Server_API.app.core.AuthNZ.byok_runtime import ByokResolutionError
from tldw_Server_API.app.core.LLM_Calls.provider_readiness import ModelDiscoveryResult
from tldw_Server_API.app.core.Provider_Credentials import own_key as own_key_module


@pytest.fixture
def inventory(monkeypatch, healthy_no_override_tts_credential_snapshot):
    parser = ConfigParser()
    parser.read_dict({"API": {
        "anthropic_api_key": "synthetic-key",
        "anthropic_model": "claude-3-retired",
    }})
    monkeypatch.setattr("tldw_Server_API.app.core.config.load_comprehensive_config", lambda: parser)
    monkeypatch.setattr("tldw_Server_API.app.core.config_llm_providers.get_api_keys", lambda: {})
    monkeypatch.setattr(catalog, "get_provider_manager", lambda: None)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.pricing_catalog.list_provider_models", lambda _: ["claude-3-retired"], raising=False)
    monkeypatch.setattr(catalog, "_llm_registry_capability_envelopes", lambda: {})
    monkeypatch.setattr(catalog, "_resolve_model_tokenizer_support", lambda *args: {})
    monkeypatch.setattr("tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides.get_llm_provider_overrides_snapshot", lambda: {}, raising=False)
    monkeypatch.setattr("tldw_Server_API.app.core.Provider_Credentials.byok_runtime.resolve_static_server_fallback", lambda _: SimpleNamespace(app_config={}), raising=False)
    probe = Mock(return_value=ModelDiscoveryResult("ready", ("claude-current",)))
    monkeypatch.setattr("tldw_Server_API.app.core.LLM_Calls.provider_model_inventory.discover_provider_models", probe, raising=False)
    return probe


def _anthropic():
    return next(p for p in catalog.get_configured_providers()["providers"]
                if p["name"] == "anthropic")


@pytest.mark.unit
def test_catalog_uses_live_ids_not_prices_or_defaults(inventory):
    provider = _anthropic()
    assert provider["models"] == ["claude-current"]
    assert provider["default_model"] == "claude-current"
    assert provider["model_inventory_source"] == "provider"
    assert [m["name"] for m in provider["models_info"]] == ["claude-current"]
    inventory.assert_called_once()


@pytest.mark.unit
@pytest.mark.parametrize("status", ["unreachable", "auth_failed", "unsupported", "server_error"])
def test_failed_inventory_never_falls_back(inventory, status):
    inventory.return_value = ModelDiscoveryResult(status)
    provider = _anthropic()
    assert provider["models"] == []
    assert provider["default_model"] is None
    assert provider["provider_enabled"] is False
    assert provider["availability"] == "unavailable"
    assert provider["readiness_reason_code"]


@pytest.mark.unit
@pytest.mark.parametrize("live", [[], ["claude-current"]])
def test_override_lists_cannot_resurrect_retired_ids(live):
    override = overrides.LLMProviderOverride(
        provider="anthropic", config={
            "models": ["claude-3-retired", "claude-current"],
            "default_model": "claude-3-retired",
        }, allowed_models=["claude-3-retired", "claude-current"],
    )
    payload = {"providers": [{
        "name": "anthropic", "type": "commercial",
        "model_inventory_source": "provider", "models": live,
        "default_model": live[0] if live else None,
        "models_info": [{"name": model} for model in live],
    }]}
    provider = overrides.apply_llm_provider_overrides_to_listing(
        payload, overrides={"anthropic": override},
    )["providers"][0]
    assert provider["models"] == live
    assert provider["default_model"] == (live[0] if live else None)


@pytest.mark.unit
def test_catalog_uses_encrypted_override_key(inventory, monkeypatch):
    override = overrides.LLMProviderOverride(provider="anthropic", api_key="override-key")
    monkeypatch.setattr("tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides.get_llm_provider_overrides_snapshot",
                        lambda: {"anthropic": override}, raising=False)
    assert _anthropic()["models"] == ["claude-current"]
    assert inventory.call_args.args[1] == "override-key"


@pytest.mark.unit
def test_inventory_honors_runtime_key_precedence(inventory, monkeypatch):
    monkeypatch.setattr("tldw_Server_API.app.core.config_llm_providers.get_api_keys", lambda: {"anthropic": "runtime-key"})
    _anthropic()
    assert inventory.call_args.args[1] == "runtime-key"


@pytest.mark.unit
@pytest.mark.parametrize("disabled,invalid", [(True, False), (False, True)])
def test_disabled_or_invalid_override_never_discovers(inventory, monkeypatch, disabled, invalid):
    override = overrides.LLMProviderOverride(provider="anthropic", api_key="override-key",
                                             is_enabled=not disabled, credentials_invalid=invalid)
    monkeypatch.setattr("tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides.get_llm_provider_overrides_snapshot",
                        lambda: {"anthropic": override}, raising=False)
    provider = _anthropic()
    assert provider["models"] == []
    assert provider["provider_enabled"] is False
    if invalid:
        assert provider["is_configured"] is False
    if disabled:
        assert provider["availability"] == "disabled"
    inventory.assert_not_called()


@pytest.mark.unit
def test_invalid_resolved_endpoint_never_reverts_to_global_default(inventory, monkeypatch):
    monkeypatch.setattr("tldw_Server_API.app.core.LLM_Calls.provider_model_inventory.resolve_provider_models_base_url", lambda *_args, **_kwargs: None)
    assert _anthropic()["models"] == []
    inventory.assert_not_called()


@pytest.mark.unit
def test_empty_authoritative_inventory_is_unavailable(inventory):
    inventory.return_value = ModelDiscoveryResult("ready")
    provider = _anthropic()
    assert provider["models"] == []
    assert provider["provider_enabled"] is False
    assert provider["readiness_reason_code"] == "no_models_reported"


@pytest.mark.unit
def test_unhealthy_credential_store_never_reverts_to_plaintext(inventory, monkeypatch):
    def unavailable():
        raise ByokResolutionError("credential_store_unavailable", "provider-overrides")

    monkeypatch.setattr("tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides.get_llm_provider_overrides_snapshot", unavailable)
    result = catalog.get_configured_providers()
    assert [p for p in result["providers"] if p["type"] == "commercial"] == []
    assert result["error"] == "Provider credential store is unavailable."
    inventory.assert_not_called()


@pytest.mark.unit
def test_credential_store_health_loss_during_resolution_drops_every_commercial_entry(inventory, monkeypatch):
    def unavailable(*_args, **_kwargs):
        raise ByokResolutionError("credential_store_unavailable", "provider-overrides")

    monkeypatch.setattr(overrides.ProviderOverrideCallSnapshot, "server_fallback", unavailable)
    result = catalog.get_configured_providers()
    assert [p for p in result["providers"] if p["type"] == "commercial"] == []
    assert result["error"] == "Provider credential store is unavailable."
    inventory.assert_not_called()


def _with_local_provider(monkeypatch):
    parser = ConfigParser()
    parser.read_dict({
        "API": {"anthropic_api_key": "synthetic-key"},
        "Local-API": {"ollama_api_IP": "http://127.0.0.1:11434/v1/chat/completions", "ollama_model": "llama3"},
    })
    monkeypatch.setattr("tldw_Server_API.app.core.config.load_comprehensive_config", lambda: parser)


@pytest.mark.unit
@pytest.mark.parametrize("where", ["snapshot", "resolution"])
def test_credential_store_failure_drops_only_commercial_entries(inventory, monkeypatch, where):
    """Local providers do not depend on the credential store, so they stay listed (review M6)."""
    def unavailable(*_args, **_kwargs):
        raise ByokResolutionError("credential_store_unavailable", "provider-overrides")

    _with_local_provider(monkeypatch)
    if where == "snapshot":
        monkeypatch.setattr("tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides.get_llm_provider_overrides_snapshot", unavailable)
    else:
        monkeypatch.setattr(overrides.ProviderOverrideCallSnapshot, "server_fallback", unavailable)
    result = catalog.get_configured_providers()
    names = {provider["name"] for provider in result["providers"]}
    assert "ollama" in names
    assert "anthropic" not in names
    assert result["default_provider"] is None
    assert result["total_configured"] == sum(
        1 for entry in result["providers"]
        if entry["is_configured"] and entry["readiness_reason_code"] != "provider_disabled"
    )
    assert result["error"] == "Provider credential store is unavailable."
    inventory.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_store_outage_during_own_key_lookup_keeps_only_local_models(inventory, monkeypatch):
    """A failed own-key read must not hide the local catalog or fall back to cloud discovery."""
    _with_local_provider(monkeypatch)

    async def unavailable(*_args, **_kwargs):
        raise ByokResolutionError("credential_store_unavailable", "stored-key")

    monkeypatch.setattr(own_key_module, "users_own_key_credentials", unavailable)
    result = await catalog._users_listing(42)
    assert result["error_code"] == "credential_store_unavailable"
    assert result["total_configured"] == 1
    assert all(provider["type"] == "local" for provider in result["providers"])
    assert any(provider["name"] == "ollama" for provider in result["providers"])
    inventory.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize("user_id", [None, 42], ids=["anonymous", "signed-in"])
@pytest.mark.parametrize("failure_at", ["snapshot", "discovery", "publication"])
def test_model_metadata_keeps_local_catalog_when_credentials_are_unavailable(
    inventory, monkeypatch, failure_at, user_id,
):
    _with_local_provider(monkeypatch)

    def unavailable(*_args, **_kwargs):
        raise ByokResolutionError("credential_store_unavailable", "provider-overrides")

    if failure_at == "snapshot":
        monkeypatch.setattr(overrides, "_get_healthy_override_snapshot", unavailable)
        monkeypatch.setattr(overrides, "get_llm_provider_overrides_snapshot", unavailable)
    elif failure_at == "discovery":
        monkeypatch.setattr(overrides.ProviderOverrideCallSnapshot, "server_fallback", unavailable)
    else:
        monkeypatch.setattr(overrides, "apply_llm_provider_overrides_to_listing", unavailable)
    monkeypatch.setattr("tldw_Server_API.app.core.Image_Generation.listing.list_image_models_for_catalog", lambda: [])

    app = FastAPI()
    app.include_router(catalog.router, prefix="/api/v1")
    app.dependency_overrides[catalog.listing_user_id] = lambda: user_id
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/api/v1/llm/models/metadata")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["error_code"] == "credential_store_unavailable"
    providers = {entry["provider"] for entry in body["models"]}
    assert "ollama" in providers
    assert "anthropic" not in providers
    assert body["total"] == len(body["models"])
    if failure_at != "publication":
        inventory.assert_not_called()


@pytest.mark.unit
def test_listing_discovers_slow_failing_providers_concurrently_and_briefly_caches_failures(
    monkeypatch, healthy_no_override_tts_credential_snapshot,
):
    """N slow failing /models cost about one discovery budget, and a repeat within ~20 s fetches nothing (review I5)."""
    import time as _time

    from tldw_Server_API.app.core.LLM_Calls import provider_model_inventory as inventory_module

    providers = ("openai", "anthropic", "groq", "mistral")
    parser = ConfigParser()
    parser.read_dict({"API": {f"{name}_api_key": "synthetic-key" for name in providers}})
    monkeypatch.setattr("tldw_Server_API.app.core.config.load_comprehensive_config", lambda: parser)
    monkeypatch.setattr("tldw_Server_API.app.core.config_llm_providers.get_api_keys", lambda: {})
    monkeypatch.setattr(catalog, "get_provider_manager", lambda: None)
    monkeypatch.setattr(catalog, "_llm_registry_capability_envelopes", lambda: {})
    monkeypatch.setattr(catalog, "_resolve_model_tokenizer_support", lambda *args: {})
    monkeypatch.setattr("tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides.get_llm_provider_overrides_snapshot", lambda: {}, raising=False)
    monkeypatch.setattr("tldw_Server_API.app.core.Provider_Credentials.byok_runtime.resolve_static_server_fallback", lambda _: SimpleNamespace(app_config={}))
    monkeypatch.setattr(
        "tldw_Server_API.app.core.LLM_Calls.provider_model_inventory.resolve_provider_models_base_url", lambda provider, *_a, **_k: f"https://{provider}.example.invalid/v1",
    )
    monkeypatch.setattr("tldw_Server_API.app.core.LLM_Calls.provider_model_inventory.discover_provider_models", inventory_module.discover_provider_models)
    monkeypatch.setattr(inventory_module, "_CACHE", type(inventory_module._CACHE)())
    monkeypatch.setattr(inventory_module, "_FAILED", type(inventory_module._FAILED)())
    fetches: list[str] = []

    def slow_failure(**kwargs):
        fetches.append(kwargs["url"])
        _time.sleep(0.4)
        return SimpleNamespace(status_code=503, json=lambda: {}, close=lambda: None)

    monkeypatch.setattr(inventory_module, "_http_fetch", slow_failure)
    started = _time.monotonic()
    first = catalog.get_configured_providers()
    elapsed = _time.monotonic() - started
    assert len(fetches) == len(providers)
    assert elapsed < 1.2, f"discovery ran one provider at a time ({elapsed:.2f}s)"
    assert all(p["models"] == [] for p in first["providers"] if p["name"] in providers)

    catalog.get_configured_providers()
    assert len(fetches) == len(providers)


@pytest.mark.unit
def test_providers_without_a_model_list_show_their_configured_models(inventory, monkeypatch):
    """Bedrock, Z.AI and MiniMax list config models plus pricing extras, as dev does, without discovery (I1)."""
    parser = ConfigParser()
    parser.read_dict({"API": {
        "anthropic_api_key": "synthetic-key",
        "bedrock_api_key": "synthetic-key", "bedrock_model": "anthropic.claude-configured",
        "zai_api_key": "synthetic-key", "zai_model": "glm-configured",
        "minimax_api_key": "synthetic-key", "minimax_model": "minimax-configured",
    }})
    monkeypatch.setattr("tldw_Server_API.app.core.config.load_comprehensive_config", lambda: parser)
    pricing = {
        "bedrock": ["anthropic.claude-configured", "anthropic.claude-pricing", "amazon.titan-embed-text"],
        "zai": ["glm-pricing"],
        "minimax": [],
    }
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.pricing_catalog.list_provider_models", lambda provider: pricing.get(provider, []), raising=False)
    providers = {p["name"]: p for p in catalog.get_configured_providers()["providers"]}

    assert providers["bedrock"]["models"] == ["anthropic.claude-configured", "anthropic.claude-pricing"]
    assert providers["zai"]["models"] == ["glm-configured", "glm-pricing"]
    assert providers["minimax"]["models"] == ["minimax-configured"]
    for name in ("bedrock", "zai", "minimax"):
        assert providers[name]["model_inventory_source"] == "configured"
        assert providers[name]["is_configured"] is True
    for name in ("bedrock", "zai"):  # readiness no longer waits on a listing they do not have
        assert providers[name]["provider_enabled"] is not False, providers[name]["readiness_reason_code"]
    # MiniMax has no chat adapter (on dev either), so it is listed but not chat-enabled.
    assert providers["minimax"]["readiness_reason_code"] == "unsupported_chat_provider"
    assert providers["anthropic"]["model_inventory_source"] == "provider"
    assert [call.args[0] for call in inventory.call_args_list] == ["anthropic"]
