"""Public catalogue results for empty, partially invalid and unavailable configuration."""

from configparser import ConfigParser
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import llm_providers
from tldw_Server_API.app.core.Image_Generation import listing
from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides as overrides
from tldw_Server_API.app.core.Provider_Credentials import own_key as own_key_module
from tldw_Server_API.tests.LLM_Adapters.unit.test_llm_providers_optional_metadata import (
    _catalog_config,
    _patch_catalog_dependencies,
)

pytestmark = pytest.mark.unit

_PROVIDERS = "/api/v1/llm/providers"
_METADATA = "/api/v1/llm/models/metadata"
_LOCAL_MODEL = "offline-catalog-model"


@pytest.fixture
def catalog(monkeypatch: pytest.MonkeyPatch):
    """Mount the production listing routes with a synthetic config and offline discovery."""
    config = _catalog_config("")
    config.remove_option("API", "openai_api_key")
    config.set("Local-API", "ollama_model", _LOCAL_MODEL)
    _patch_catalog_dependencies(monkeypatch, config)
    registry = SimpleNamespace(list_backend_names=lambda **kwargs: [])
    monkeypatch.setattr(listing, "get_registry", lambda: registry)
    app = FastAPI()
    app.include_router(llm_providers.router, prefix="/api/v1")
    app.dependency_overrides[llm_providers.listing_user_id] = lambda: None
    app.state.llm_manager = SimpleNamespace(llamacpp_supervisor=None)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, config


def test_empty_sections_and_catalog_only_models(catalog):
    """A listed local model with no endpoint is discoverable and adds zero active providers."""
    client, config = catalog
    listing = client.get(_PROVIDERS).json()
    assert listing["total_configured"] == 0
    assert listing["default_provider"] is None
    assert "error" not in listing
    assert any(p["name"] == "ollama" and not p["is_configured"] for p in listing["providers"])
    models = client.get(_METADATA).json()["models"]
    assert any(m["name"] == _LOCAL_MODEL and m["catalog_only"] for m in models)

    config.clear()
    empty = client.get(_PROVIDERS).json()
    assert empty["providers"] == [] and empty["total_configured"] == 0
    assert empty["message"] != listing["message"]
    empty_metadata = client.get(_METADATA).json()
    assert empty_metadata["models"] == [] and empty_metadata["total"] == 0
    assert "error" not in empty_metadata


def test_malformed_unconfigured_entry_preserves_disabled_and_catalog_only_rows(catalog):
    """Private generation settings on a keyless provider cannot hide unrelated catalogue data."""
    client, config = catalog
    config.set("API", "openai_temperature", "private-malformed-value")
    config.set("API", "anthropic_api_key", "test-anthropic")
    overrides.set_llm_provider_overrides_cache_for_tests(
        {"anthropic": overrides.LLMProviderOverride("anthropic", is_enabled=False)}
    )

    listing = client.get(_PROVIDERS).json()
    assert listing["total_configured"] == 0
    assert "error" not in listing
    disabled = next(p for p in listing["providers"] if p["name"] == "anthropic")
    assert disabled["readiness_reason_code"] == "provider_disabled"
    assert disabled["provider_enabled"] is False
    assert "openai" in str(listing["warnings"])
    assert "private-malformed-value" not in str(listing)
    metadata = client.get(_METADATA).json()
    assert any(m["name"] == _LOCAL_MODEL and m["catalog_only"] for m in metadata["models"])
    assert metadata["warnings"] == listing["warnings"]


def test_mixed_catalog_omits_invalid_default_and_reports_partial_metadata(catalog):
    """Both routes retain the usable provider and identify the omitted provider safely."""
    client, config = catalog
    config.set("API", "openai_api_key", "test-openai")
    config.set("API", "default_api", "openai")
    config.set("API", "openai_max_tokens", "private-invalid-token-limit")
    config.set("API", "anthropic_api_key", "test-anthropic")

    listing = client.get(_PROVIDERS).json()
    assert listing["total_configured"] == 1
    assert {p["name"] for p in listing["providers"] if p["is_configured"]} == {"anthropic"}
    assert listing["default_provider"] in (None, "anthropic")
    metadata = client.get(_METADATA).json()
    assert any(m["provider"] == "anthropic" and m["is_configured"] for m in metadata["models"])
    assert metadata["warnings"] == listing["warnings"]
    assert "openai" in str(metadata["warnings"])
    assert "private-invalid-token-limit" not in str(metadata)


def test_config_source_error_is_distinguishable_from_empty_metadata(catalog, monkeypatch: pytest.MonkeyPatch):
    """A failed configuration read exposes a sanitized diagnostic on both public routes."""
    client, _ = catalog

    def unavailable() -> ConfigParser:
        raise ValueError("private-config-failure")

    monkeypatch.setattr("tldw_Server_API.app.core.config.load_comprehensive_config", unavailable)
    listing = client.get(_PROVIDERS).json()
    metadata = client.get(_METADATA).json()
    assert listing["error"] and metadata["error"] == listing["error"]
    assert "private-config-failure" not in str(metadata)
    assert metadata["models"] == []


@pytest.mark.parametrize("user_id", [None, 7], ids=["anonymous", "own-key-user"])
@pytest.mark.parametrize("route", [_PROVIDERS, _METADATA], ids=["providers", "metadata"])
def test_unavailable_policy_snapshot_fails_closed(catalog, monkeypatch: pytest.MonkeyPatch, user_id, route):
    """A policy outage exposes neither a server's commercial inventory nor a user's stored key."""
    client, config = catalog
    client.app.dependency_overrides[llm_providers.listing_user_id] = lambda: user_id
    config.set("API", "openai_api_key", "test-openai")
    overrides.set_llm_provider_overrides_cache_for_tests({}, healthy=False)
    monkeypatch.setattr(overrides, "_schedule_override_recovery", lambda: None)
    lookup = AsyncMock()
    monkeypatch.setattr(own_key_module, "users_own_key_credentials", lookup)

    response = client.get(route)
    assert response.status_code == 200
    result = response.json()
    assert "unavailable" in result["error"].lower()
    assert "test-openai" not in str(result)
    if route == _PROVIDERS:
        assert all(p["name"] != "openai" for p in result["providers"])
    else:
        assert all(m["provider"] != "openai" for m in result["models"])
    lookup.assert_not_awaited()


@pytest.mark.parametrize(
    ("enabled", "families", "supports_images"),
    [
        (True, None, True),
        (True, ["qwen-image-edit-2511"], True),
        (True, ["unrelated-model"], False),
        (True, [], False),
        (False, ["qwen-image-edit"], False),
    ],
)
def test_reference_image_inputs_match_both_model_catalog_filters(
    catalog, monkeypatch, enabled, families, supports_images
):
    """Both routes use the enabled backend's configured reference-image families."""
    client, _ = catalog
    config = SimpleNamespace(
        enabled_backends=["modelstudio"] if enabled else [],
        reference_image_supported_models={"modelstudio": families} if families is not None else None,
    )
    registry = SimpleNamespace(
        list_backend_names=lambda **kwargs: ["modelstudio"],
        get_adapter_class=lambda name: None,
    )
    monkeypatch.setattr(listing, "get_image_generation_config", lambda: config)
    monkeypatch.setattr(listing, "get_registry", lambda: registry)
    model_id = "image/modelstudio"
    rows = client.get(_METADATA).json()["models"]
    entry = next(row for row in rows if row.get("id") == model_id)
    assert entry["capabilities"]["image_reference_input"] is supports_images  # nosec B101
    expected_inputs = ["text", "image"] if supports_images else ["text"]
    assert entry["modalities"] == {"input": expected_inputs, "output": ["image"]}  # nosec B101

    params = {"input_modality": "image"}
    metadata = client.get(_METADATA, params=params).json()["models"]
    flat = client.get("/api/v1/llm/models", params=params).json()
    assert (model_id in [row.get("id") for row in metadata]) is supports_images  # nosec B101
    assert (model_id in flat) is supports_images  # nosec B101
