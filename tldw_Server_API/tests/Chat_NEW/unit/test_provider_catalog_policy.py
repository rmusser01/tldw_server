"""Catalog policy across public listings, admin readback and chat routing."""

from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.api.v1.endpoints.admin import admin_llm_providers as admin
from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides as policy
from tldw_Server_API.tests.Chat_NEW.unit.test_llm_providers_own_key import (
    _ROUTES,
    _listing_app,
    _openai_in,
    _openai_models,
    _vendor,
)

pytestmark = pytest.mark.unit


@pytest.fixture(params=["single_user", "multi_user"])
def catalog(monkeypatch, request):
    """Exercise serialization after identity resolution in each deployment mode."""
    monkeypatch.setenv("AUTH_MODE", request.param)
    user_id = 1 if request.param == "single_user" else 71
    client, requester = _listing_app(monkeypatch, stored={(user_id, "groq"): "personal-groq"})
    requester.user = user_id
    _vendor(monkeypatch, {"private-api-value": ["configured"], "personal-groq": ["personal"]})
    override = policy.LLMProviderOverride(
        "openai",
        is_enabled=True,
        allowed_models=["permitted"],
        api_key="private-api-value",
        api_key_hint="private-hint",
        credential_fields={"org_id": "private-account"},
        config={"default_model": "configured", "endpoint": "https://private-routing.invalid"},
    )
    policy.set_llm_provider_overrides_cache_for_tests({"openai": override})
    with client:
        yield client, override
    policy.set_llm_provider_overrides_cache_for_tests({})


@pytest.mark.parametrize("route", _ROUTES)
def test_public_catalog_uses_one_projection_for_personal_and_server_keys(catalog, monkeypatch, route):
    """An empty intersection stays empty while a different provider runs on a personal key."""
    client, _ = catalog
    apply = Mock(wraps=policy.apply_llm_provider_overrides_to_listing)
    read = Mock(wraps=policy._copy_override_map)
    monkeypatch.setattr(policy, "apply_llm_provider_overrides_to_listing", apply)
    monkeypatch.setattr(policy, "_copy_override_map", read)
    response = client.get(route)
    assert response.status_code == 200
    assert "private-" not in response.text
    body = response.json()
    assert _openai_models(route, body) == []
    if route.endswith(("providers", "openai")):
        provider = body if route.endswith("openai") else _openai_in(body)
        assert provider["enabled"] is True
        assert provider["default_model"] is None
        assert provider["models_info"] == []
    if route.endswith("/models"):
        assert "groq/personal" in body
    apply.assert_called_once()
    read.assert_called_once()


def test_admin_readback_and_routing_keep_private_fields(catalog, monkeypatch):
    """The admin view keeps the hint and routing metadata. Only chat receives the actual key."""
    client, override = catalog
    monkeypatch.setattr(admin, "_get_ensure_sqlite_authnz_ready_if_test_mode", lambda: AsyncMock())
    monkeypatch.setattr(admin.admin_llm_providers_service, "_refresh_overrides_or_503", AsyncMock())
    client.app.include_router(admin.router, prefix="/admin")
    client.app.dependency_overrides[admin.get_auth_principal] = lambda: object()
    client.app.dependency_overrides[admin.check_rate_limit] = lambda: None
    response = client.get("/admin/llm/providers/overrides/openai")
    assert response.status_code == 200
    assert override.api_key not in response.text
    data = response.json()
    assert data["credential_fields"] == override.credential_fields
    assert data["config"] == override.config
    assert data["api_key_hint"] == override.api_key_hint
    snapshot = policy.capture_provider_override_call_snapshot("openai")
    assert snapshot.policy_error("configured")["error_code"] == "model_not_allowed"
    fallback = snapshot.server_fallback()
    assert fallback.api_key == override.api_key
    assert fallback.credential_fields == override.credential_fields


@pytest.mark.parametrize("source, expected", [("config", ["a", "b"]), ("provider", [])])
def test_empty_inventory_and_filtered_inventory_are_distinct(source, expected):
    """Only an initially empty configuration may infer an offer from the allowlist."""
    raw = {"name": "openai", "model_inventory_source": source, "models": [], "default_model": "stale"}
    override = policy.LLMProviderOverride("openai", allowed_models=["a", "b"])
    result = policy.apply_llm_provider_overrides_to_listing({"providers": [raw]}, overrides={"openai": override})
    entry = result["providers"][0]
    assert entry["models"] == expected
    assert entry["default_model"] == ("a" if expected else None)
    assert raw["models"] == [] and raw["default_model"] == "stale"


def test_catalog_preserves_independent_model_and_metadata_order():
    """Membership checks scale with inventory size and leave both orders intact."""
    models = [f"model-{i}" for i in range(2000)]
    raw = {
        "name": "openai",
        "models": models,
        "models_info": [{"name": m} for m in reversed(models)],
        "tokenizers": {m: {"kind": "local"} for m in models},
    }
    override = policy.LLMProviderOverride("openai", allowed_models=models[::2], denied_models=["MODEL-0"])
    result = policy.apply_llm_provider_overrides_to_listing({"providers": [raw]}, overrides={"openai": override})
    entry = result["providers"][0]
    assert entry["models"] == models[2::2]
    assert list(entry["tokenizers"]) == models[2::2]
    assert list(raw["tokenizers"]) == models
    assert [m["name"] for m in entry["models_info"]] == list(reversed(models[2::2]))


def test_configured_intersection_does_not_keep_the_hidden_default():
    """A nonempty configured offer filtered down to zero must not turn into the allowlist."""
    override = policy.LLMProviderOverride(
        "ollama",
        config={"models": ["hidden"], "default_model": "hidden"},
        allowed_models=["other"],
    )
    raw = {"name": "ollama", "models": [], "models_info": [{"name": "hidden"}]}
    result = policy.apply_llm_provider_overrides_to_listing({"providers": [raw]}, overrides={"ollama": override})
    assert result["providers"] == [{**raw, "enabled": True, "default_model": None, "models_info": []}]


def test_expiry_during_discovery_drops_commercial_results(catalog, monkeypatch):
    """An expired policy must still stop publication even with a single captured snapshot."""
    client, _ = catalog
    from tldw_Server_API.app.api.v1.endpoints import llm_providers

    discover = llm_providers.get_configured_providers_async

    async def expire_after_discovery(**options):
        result = await discover(**options)
        monkeypatch.setattr(policy, "_OVERRIDE_CACHE_TTL_DISABLED_FOR_TESTS", False)
        monkeypatch.setattr(policy, "_OVERRIDE_CACHE_REFRESHED_AT", 0.0)
        return result

    monkeypatch.setattr(policy, "_schedule_override_recovery", Mock())
    monkeypatch.setattr(llm_providers, "get_configured_providers_async", expire_after_discovery)
    body = client.get(_ROUTES[0]).json()
    assert body["error_code"] == "credential_store_unavailable"
    assert not {"groq", "openai"}.intersection(p["name"] for p in body["providers"])


@pytest.mark.parametrize("route", [_ROUTES[0], _ROUTES[2]])
def test_catalog_keeps_tokenizers_only_for_visible_models(catalog, route):
    """An empty model intersection must also clear the per-model tokenizer index."""
    client, _ = catalog
    response = client.get(route)
    assert response.status_code == 200
    body = response.json()
    entry = body if route.endswith("openai") else _openai_in(body)
    assert entry["models"] == []
    assert entry["tokenizers"] is None
    if route.endswith("providers"):
        groq = next(provider for provider in body["providers"] if provider["name"] == "groq")
        assert list(groq["tokenizers"]) == ["personal"]


@pytest.mark.parametrize("elapsed", [0.5, 1.0])
def test_refresh_cannot_extend_a_catalog_already_in_discovery(catalog, monkeypatch, elapsed):
    """A newer worker snapshot cannot renew the old policy pinned by a slow request."""
    from tldw_Server_API.app.api.v1.endpoints import llm_providers

    client, override = catalog
    clock = Mock()
    clock.monotonic.return_value = 100.0
    monkeypatch.setattr(policy, "time", clock)
    monkeypatch.setattr(policy, "_schedule_override_recovery", Mock())
    policy.set_llm_provider_overrides_cache_for_tests({"openai": override}, ttl_enabled=True)
    clock.monotonic.return_value += policy._OVERRIDE_MAX_STALE_SECONDS - 1.0
    discover = llm_providers.get_configured_providers_async

    async def refresh_after_discovery(**options):
        result = await discover(**options)
        clock.monotonic.return_value += elapsed
        policy.set_llm_provider_overrides_cache_for_tests({}, ttl_enabled=True)
        return result

    monkeypatch.setattr(llm_providers, "get_configured_providers_async", refresh_after_discovery)
    response = client.get(_ROUTES[0])
    assert response.status_code == 200
    body = response.json()
    if elapsed < 1.0:
        assert "error" not in body
        assert _openai_in(body)["models"] == []
    else:
        assert body.get("error_code") == "credential_store_unavailable"
        assert not {"groq", "openai"}.intersection(p["name"] for p in body["providers"])

    monkeypatch.setattr(llm_providers, "get_configured_providers_async", discover)
    next_response = client.get(_ROUTES[0])
    assert next_response.status_code == 200
    assert "error" not in next_response.json()
    assert "groq" in [p["name"] for p in next_response.json()["providers"]]


@pytest.mark.parametrize("via_config", [False, True], ids=["empty-inventory", "config-replacement"])
def test_override_models_have_metadata_across_routes(catalog, monkeypatch, via_config):
    """A model first introduced by policy must also be visible to metadata consumers."""
    from tldw_Server_API.app.api.v1.endpoints import llm_providers

    client, _ = catalog
    original = ["removed"] if via_config else []
    raw = {
        "name": "openai",
        "model_inventory_source": "configured",
        "models": original,
        "models_info": [{"name": model} for model in original],
        "is_configured": True,
    }
    listing = {"providers": [raw], "total_configured": 1}
    monkeypatch.setattr(llm_providers, "get_configured_providers_async", AsyncMock(return_value=listing))
    offer = ["gpt-4o-mini", "excluded"]
    override = policy.LLMProviderOverride(
        "openai",
        config={"models": offer} if via_config else {},
        allowed_models=None if via_config else offer,
        denied_models=["excluded"],
    )
    policy.set_llm_provider_overrides_cache_for_tests({"openai": override})

    for route in _ROUTES:
        response = client.get(route)
        assert response.status_code == 200, response.text
        body = response.json()
        assert _openai_models(route, body) == ["gpt-4o-mini"]
        if route.endswith(("providers", "openai")):
            provider = body if route.endswith("openai") else _openai_in(body)
            assert [row["name"] for row in provider["models_info"]] == ["gpt-4o-mini"]
            assert provider["models_info"][0]["capabilities"]["vision"] is True
    assert raw["models_info"] == [{"name": model} for model in original]


def test_configured_anthropic_alias_matches_live_id():
    """A dotted configuration selects the vendor's dashed ID without adding absent models."""
    model = "claude-sonnet-4-5"
    raw = {
        "name": "anthropic",
        "model_inventory_source": "provider",
        "models": [model, "other"],
        "models_info": [{"name": model, "notes": "live"}, {"name": "other"}],
    }
    override = policy.LLMProviderOverride("anthropic", config={"models": ["claude-sonnet-4.5", "absent"]})
    listing = policy.apply_llm_provider_overrides_to_listing({"providers": [raw]}, overrides={"anthropic": override})
    provider = listing["providers"][0]
    assert provider["models"] == [model]
    assert provider["models_info"] == [{"name": model, "notes": "live"}]
    assert provider["default_model"] == model


def test_anthropic_priority_and_default_use_inventory_spelling():
    """Rank by configured aliases but return a default present in the live inventory."""
    inventory = ["claude-opus-4-1", "claude-sonnet-4-5"]
    raw = {
        "name": "anthropic",
        "model_inventory_source": "provider",
        "models": inventory,
        "models_info": [{"name": name} for name in inventory],
    }
    config = {
        "default_model": "claude-opus-4.1",
        "routing": {"model_rankings": {"highest_quality": ["claude-sonnet-4.5"]}},
    }
    override = policy.LLMProviderOverride("anthropic", config=config)
    listing = policy.apply_llm_provider_overrides_to_listing({"providers": [raw]}, overrides={"anthropic": override})
    provider = listing["providers"][0]
    assert provider["default_model"] == "claude-opus-4-1"
    assert provider["models"] == inventory[::-1]
    assert [row["name"] for row in provider["models_info"]] == inventory[::-1]
