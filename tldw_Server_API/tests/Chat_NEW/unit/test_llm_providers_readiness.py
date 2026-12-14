"""Tests for LLM provider readiness metadata surfaced to clients."""

from __future__ import annotations

from configparser import ConfigParser
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import llm_providers
from tldw_Server_API.app.core.LLM_Calls import tokenizer_resolver
from tldw_Server_API.app.core.LLM_Calls.provider_readiness import (
    ModelDiscoveryResult,
    provider_readiness,
)
from tldw_Server_API.app.core.Security.egress import URLPolicyResult
from tldw_Server_API.tests.helpers.offline_network import stub_host_resolution

pytestmark = pytest.mark.usefixtures("healthy_no_override_tts_credential_snapshot")


class _EmptyProviderManager:
    """Provider manager stub that reports no provider health state."""

    def get_health_report(self) -> dict[str, object]:
        """Return an empty health report for readiness tests."""
        return {}


def _config(sections: dict[str, dict[str, str]]) -> ConfigParser:
    """Build a minimal ConfigParser from section dictionaries."""
    parser = ConfigParser()
    for section, values in sections.items():
        parser.add_section(section)
        for key, value in values.items():
            parser.set(section, key, value)
    return parser


def _api_openai_com_admitted_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """The endpoint policy would resolve api.openai.com; the suite runs offline, so it resolves without a lookup."""
    stub_host_resolution(monkeypatch)


def _client_for_config(monkeypatch: pytest.MonkeyPatch, parser: ConfigParser) -> TestClient:
    """Create a FastAPI test client with provider dependencies patched."""
    async def _configured_providers(*args, **kwargs):
        return await llm_providers.get_configured_providers_async(*args, **kwargs)

    monkeypatch.setattr("tldw_Server_API.app.core.config.load_comprehensive_config", lambda: parser)
    monkeypatch.setattr("tldw_Server_API.app.core.config_llm_providers.get_api_keys", lambda: {})
    monkeypatch.setattr(llm_providers, "get_provider_manager", lambda: _EmptyProviderManager())
    monkeypatch.setattr("tldw_Server_API.app.core.Image_Generation.listing.list_image_models_for_catalog", lambda: [])
    monkeypatch.setattr(llm_providers, "discover_models_from_endpoint", lambda *_args, **_kwargs: [])
    monkeypatch.setattr("tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides.apply_llm_provider_overrides_to_listing", lambda result, **_kwargs: result)
    monkeypatch.setattr(llm_providers, "_LLAMACPP_VISION_CACHE", {}, raising=False)
    unavailable_props = Mock(return_value=httpx.Response(404))
    monkeypatch.setattr(llm_providers, "_http_fetch", unavailable_props)

    app = FastAPI()
    app.include_router(llm_providers.router, prefix="/api/v1")
    app.state.llm_manager = SimpleNamespace(llamacpp_supervisor=None)
    return TestClient(app)


@pytest.mark.unit
@pytest.mark.parametrize("identity_field", ["model_alias", "model_path"])
@pytest.mark.parametrize("route", ["providers", "models/metadata"])
def test_external_llamacpp_vision_reaches_only_its_reported_model(
    monkeypatch, identity_field, route,
):
    """A real /props identity confirms image support, without enabling other models."""
    parser = _config({"Local-API": {
        "llama_api_IP": "http://127.0.0.1:9099/prefix/v1/chat/completions",
        "llama_model": "vision.gguf, unrelated.gguf",
        "llama_api_key": "test-secret",
    }})
    response = httpx.Response(200, json={
        identity_field: "vision.gguf", "modalities": {"vision": True},
    })
    response.close = Mock(wraps=response.close)
    probe = Mock(return_value=response)
    with _client_for_config(monkeypatch, parser) as client:
        monkeypatch.setattr(llm_providers, "_http_fetch", probe)
        monkeypatch.setattr("tldw_Server_API.app.core.config_llm_providers.get_api_keys", lambda: {"llama.cpp": "test-secret"})
        result = client.get(f"/api/v1/llm/{route}")
    assert result.status_code == 200
    models = (result.json()["models"] if route == "models/metadata"
              else _provider(result.json(), "llama")["models_info"])
    vision, unrelated = [next(m for m in models if m["name"] == name)
                         for name in ("vision.gguf", "unrelated.gguf")]
    assert vision["capabilities"]["vision"] is True
    assert vision["vision_support"] is True
    assert "image" in vision["modalities"]["input"]
    assert unrelated["capabilities"]["vision"] is False
    request = probe.call_args.kwargs
    assert request["url"] == "http://127.0.0.1:9099/prefix/props"
    assert request["headers"]["Authorization"] == "Bearer test-secret"
    assert request["allow_redirects"] is False
    assert request["timeout"] <= 1.5
    assert request["retry"].attempts == 1
    assert request["configured_endpoint"].matches(request["url"])
    response.close.assert_called_once()


@pytest.mark.unit
@pytest.mark.parametrize("route", ["providers", "models/metadata"])
def test_external_llamacpp_models_vision_when_native_props_is_unsupported(monkeypatch, route):
    """Compatible servers may declare exact-model vision in their standard model list."""
    parser = _config(
        {
            "Local-API": {
                "llama_api_IP": "http://127.0.0.1:9099/prefix/v1/chat/completions",
                "llama_model": "vision.gguf, unrelated.gguf",
                "llama_api_key": "test-secret",
            }
        }
    )
    props = httpx.Response(404)
    models = httpx.Response(200, json={"data": [{"id": "vision.gguf", "vision": True}]})
    props.close = Mock(wraps=props.close)
    models.close = Mock(wraps=models.close)
    probe = Mock(side_effect=[props, models])
    with _client_for_config(monkeypatch, parser) as client:
        monkeypatch.setattr(llm_providers, "_http_fetch", probe)
        monkeypatch.setattr("tldw_Server_API.app.core.config_llm_providers.get_api_keys", lambda: {"llama.cpp": "test-secret"})
        result = client.get(f"/api/v1/llm/{route}")
    entries = (
        result.json()["models"] if route == "models/metadata" else _provider(result.json(), "llama")["models_info"]
    )
    vision = next(m for m in entries if m["name"] == "vision.gguf")
    unrelated = next(m for m in entries if m["name"] == "unrelated.gguf")
    assert vision["capabilities"]["vision"] is True  # nosec B101 - pytest capability-boundary expectation.
    assert vision["vision_support"] is True  # nosec B101 - pytest capability-boundary expectation.
    assert vision["modalities"]["input"] == ["text", "image"]  # nosec B101 - pytest capability-boundary expectation.
    assert unrelated["capabilities"]["vision"] is False  # nosec B101 - pytest capability-boundary expectation.
    assert probe.call_count == 2  # nosec B101 - pytest capability-boundary expectation.
    assert probe.call_args.kwargs["url"] == "http://127.0.0.1:9099/prefix/v1/models"  # nosec B101 - pytest capability-boundary expectation.
    for call in probe.call_args_list:
        request = call.kwargs
        assert request["headers"]["Authorization"] == "Bearer test-secret"  # nosec B101 - pytest capability-boundary expectation.
        assert request["configured_endpoint"].matches(request["url"])  # nosec B101 - pytest capability-boundary expectation.
        assert request["allow_redirects"] is False  # nosec B101 - pytest capability-boundary expectation.
        assert request["timeout"] <= 1.5  # nosec B101 - pytest capability-boundary expectation.
        assert request["retry"].attempts == 1  # nosec B101 - pytest capability-boundary expectation.
    props.close.assert_called_once()
    models.close.assert_called_once()


@pytest.mark.unit
@pytest.mark.parametrize(
    "status,payload",
    [
        (401, {"data": [{"id": "vision.gguf", "vision": True}]}),
        (302, {"data": [{"id": "vision.gguf", "vision": True}]}),
        (500, {}),
        (200, []),
        (200, {"data": "invalid"}),
        (200, {"data": [{"id": "other.gguf", "vision": True}]}),
        (200, {"data": [{"id": "vision.gguf", "vision": False}]}),
        (200, {"data": [{"id": "vision.gguf", "vision": "true"}]}),
        (200, {"data": [{"id": "vision.gguf", "vision": 1}]}),
        (200, {"data": [{"vision": True}]}),
        (200, {"data": [{"id": "vision.gguf", "input_modalities": ["image"]}]}),
        (200, {"data": [{"id": "vision.gguf", "vision": True}, {"id": "vision.gguf", "vision": False}]}),
    ],
)
def test_external_llamacpp_models_fallback_does_not_infer_vision(monkeypatch, status, payload):
    """Only an explicit successful boolean claim for this identity can enable images."""
    parser = _config(
        {
            "Local-API": {
                "llama_api_IP": "http://127.0.0.1:9099/v1",
                "llama_model": "vision.gguf",
            }
        }
    )
    fallback = httpx.Response(status, json=payload)
    fallback.close = Mock(wraps=fallback.close)
    probe = Mock(side_effect=[httpx.Response(404), fallback])
    with _client_for_config(monkeypatch, parser) as client:
        monkeypatch.setattr(llm_providers, "_http_fetch", probe)
        result = client.get("/api/v1/llm/models/metadata")
    model = _model(result.json(), "llama", "vision.gguf")
    assert model["capabilities"]["vision"] is False  # nosec B101 - pytest capability-boundary expectation.
    assert model["modalities"]["input"] == ["text"]  # nosec B101 - pytest capability-boundary expectation.
    assert probe.call_count == 2  # nosec B101 - pytest capability-boundary expectation.
    fallback.close.assert_called_once()


@pytest.mark.unit
@pytest.mark.parametrize("status,payload", [
    (401, {"model_alias": "vision.gguf", "modalities": {"vision": True}}),
    (403, {}), (500, {}), (302, {}), (200, []),
    (200, {"model_alias": "vision.gguf", "modalities": {"vision": False}}),
    (200, {"model_alias": "vision.gguf", "modalities": {"vision": "true"}}),
    (200, {"model_alias": "vision.gguf", "modalities": {"vision": 1}}),
    (200, {"model_alias": "vision.gguf", "modalities": []}),
    (200, {"model_alias": "VISION.gguf", "modalities": {"vision": True}}),
    (200, {"modalities": {"vision": True}}),
])
def test_unconfirmed_external_llamacpp_remains_text_only(monkeypatch, status, payload):
    """Auth failures, redirects and malformed or unrelated claims cannot enable images."""
    parser = _config({"Local-API": {
        "llama_api_IP": "http://127.0.0.1:9099/v1", "llama_model": "vision.gguf",
    }})
    with _client_for_config(monkeypatch, parser) as client:
        probe = Mock(return_value=httpx.Response(status, json=payload))
        monkeypatch.setattr(llm_providers, "_http_fetch", probe)
        result = client.get("/api/v1/llm/models/metadata")
    model = _model(result.json(), "llama", "vision.gguf")
    assert model["capabilities"]["vision"] is False
    assert model["vision_support"] is False
    assert model["modalities"]["input"] == ["text"]


@pytest.mark.unit
def test_external_llamacpp_probe_failure_does_not_break_catalog(monkeypatch):
    """An unavailable optional properties endpoint leaves normal text Chat available."""
    parser = _config({"Local-API": {
        "llama_api_IP": "http://127.0.0.1:9099/v1", "llama_model": "vision.gguf",
    }})
    with _client_for_config(monkeypatch, parser) as client:
        monkeypatch.setattr(llm_providers, "_http_fetch", Mock(side_effect=TimeoutError))
        result = client.get("/api/v1/llm/models/metadata")
    assert result.status_code == 200
    model = _model(result.json(), "llama", "vision.gguf")
    assert model["capabilities"]["vision"] is False
    assert model["provider_enabled"] is True


@pytest.mark.unit
@pytest.mark.parametrize("path", ["", "/", "/v1/", "/completion", "/v1/chat/completions"])
def test_external_llamacpp_props_uses_configured_origin(monkeypatch, path):
    """Supported completion/base endpoints all resolve to the same native properties URL."""
    parser = _config({"Local-API": {
        "llama_api_IP": f"http://127.0.0.1:9099{path}", "llama_model": "vision.gguf",
    }})
    with _client_for_config(monkeypatch, parser) as client:
        probe = Mock(return_value=httpx.Response(200, content=b"not JSON"))
        monkeypatch.setattr(llm_providers, "_http_fetch", probe)
        result = client.get("/api/v1/llm/models/metadata")
    assert result.status_code == 200
    assert probe.call_args.kwargs["url"] == "http://127.0.0.1:9099/props"
    assert _model(result.json(), "llama", "vision.gguf")["vision_support"] is False


@pytest.mark.unit
def test_external_llamacpp_expired_vision_is_replaced_by_text_only_server(monkeypatch):
    """A server restarted without a projector must not retain positive vision metadata."""
    parser = _config({"Local-API": {
        "llama_api_IP": "http://127.0.0.1:9099", "llama_model": "vision.gguf",
    }})
    clock = [0.0]
    probe = Mock(side_effect=[httpx.Response(200, json={
        "model_alias": "vision.gguf", "modalities": {"vision": vision},
    }) for vision in (True, False)])
    with _client_for_config(monkeypatch, parser) as client:
        monkeypatch.setattr(llm_providers, "_http_fetch", probe)
        monkeypatch.setattr(llm_providers, "_vision_cache_time", lambda: clock[0], raising=False)
        assert _model(client.get("/api/v1/llm/models/metadata").json(), "llama", "vision.gguf")["vision_support"] is True
        clock[0] += 31
        model = _model(client.get("/api/v1/llm/models/metadata").json(), "llama", "vision.gguf")
    assert model["vision_support"] is False
    assert model["capabilities"]["vision"] is False
    assert model["modalities"]["input"] == ["text"]


@pytest.mark.unit
def test_external_llamacpp_cache_rechecks_credentials_endpoint_and_expiry(monkeypatch):
    """A capability snapshot must not survive a changed server or credential."""
    parser = _config({"Local-API": {
        "llama_api_IP": "http://127.0.0.1:9099/v1", "llama_model": "vision.gguf",
        "llama_api_key": "first-key",
    }})
    clock = [0.0]
    probe = Mock(side_effect=[
        httpx.Response(200, json={"model_path": "vision.gguf", "modalities": {"vision": True}}),
        httpx.Response(401), httpx.Response(404), httpx.Response(404), httpx.Response(404), httpx.Response(404),
    ])
    with _client_for_config(monkeypatch, parser) as client:
        monkeypatch.setattr(llm_providers, "_http_fetch", probe)
        monkeypatch.setattr("tldw_Server_API.app.core.config_llm_providers.get_api_keys", lambda: {
            "llama.cpp": parser.get("Local-API", "llama_api_key"),
        })
        monkeypatch.setattr(llm_providers, "_vision_cache_time", lambda: clock[0], raising=False)
        assert _model(client.get("/api/v1/llm/models/metadata").json(), "llama", "vision.gguf")["vision_support"] is True
        client.get("/api/v1/llm/providers")
        assert probe.call_count == 1
        parser.set("Local-API", "llama_api_key", "changed-key")
        assert _model(client.get("/api/v1/llm/models/metadata").json(), "llama", "vision.gguf")["vision_support"] is False
        assert probe.call_count == 2
        parser.set("Local-API", "llama_api_IP", "http://127.0.0.1:19099/v1")
        client.get("/api/v1/llm/providers")
        assert probe.call_count == 4
        clock[0] += 31
        client.get("/api/v1/llm/providers")
        assert probe.call_count == 6  # nosec B101 - Pytest provider-readiness regression assertion.


def _provider(data: dict[str, object], name: str) -> dict[str, object]:
    """Return one provider entry from a providers response payload."""
    providers = data.get("providers")
    assert isinstance(providers, list)
    found = next((item for item in providers if item.get("name") == name), None)
    assert found is not None
    return found


def _model(data: dict[str, object], provider: str, name: str) -> dict[str, object]:
    """Return one model entry from a model metadata response payload."""
    models = data.get("models")
    assert isinstance(models, list)
    found = next(
        (
            item
            for item in models
            if item.get("provider") == provider
            and (item.get("name") == name or item.get("id") == name)
        ),
        None,
    )
    assert found is not None
    return found


@pytest.mark.unit
@pytest.mark.parametrize(
    ("result", "has_explicit_models", "probe", "enabled", "reason"),
    [
        (ModelDiscoveryResult("ready", ("discovered",)), False, False, True, None),
        (ModelDiscoveryResult("ready", ()), False, False, True, "no_models_reported"),
        (ModelDiscoveryResult("auth_failed", ()), False, False, False, "auth_failed"),
        (ModelDiscoveryResult("server_error", ()), False, False, False, "endpoint_error"),
        (ModelDiscoveryResult("unsupported", ()), False, False, True, "model_discovery_unavailable"),
        (ModelDiscoveryResult("unreachable", ()), False, False, False, "endpoint_unreachable"),
        (None, True, False, True, None),
        (ModelDiscoveryResult("ready", ()), True, True, True, None),
        (ModelDiscoveryResult("auth_failed", ()), True, True, False, "auth_failed"),
        (ModelDiscoveryResult("server_error", ()), True, True, False, "endpoint_error"),
        (ModelDiscoveryResult("unsupported", ()), True, True, True, "model_discovery_unavailable"),
        (ModelDiscoveryResult("unreachable", ()), True, True, False, "endpoint_unreachable"),
    ],
)
def test_provider_readiness_reduces_precomputed_discovery_without_io(
    result,
    has_explicit_models,
    probe,
    enabled,
    reason,
):
    readiness = provider_readiness(
        provider_name="llama",
        provider_info={"display_name": "Llama.cpp", "type": "local"},
        is_configured=True,
        endpoint_url="http://10.0.0.5:18080/v1",
        api_key_value=None,
        current_availability=None,
        health_entry=None,
        supported_chat_providers={"llama.cpp"},
        endpoint_policy=URLPolicyResult(True),
        discovery_result=result,
        has_explicit_models=has_explicit_models,
        endpoint_probe_enabled=probe,
    )

    assert readiness["provider_enabled"] is enabled
    assert readiness["readiness_reason_code"] == reason


@pytest.mark.unit
def test_provider_readiness_policy_and_health_failures_override_models():
    common = {
        "provider_name": "llama",
        "provider_info": {"display_name": "Llama.cpp", "type": "local"},
        "is_configured": True,
        "endpoint_url": "http://10.0.0.5:18080/v1",
        "api_key_value": None,
        "current_availability": None,
        "supported_chat_providers": {"llama.cpp"},
        "discovery_result": ModelDiscoveryResult("ready", ("manual",)),
        "has_explicit_models": True,
        "endpoint_probe_enabled": False,
    }

    policy_blocked = provider_readiness(
        **common,
        endpoint_policy=URLPolicyResult(False, "blocked", reason_code="address_forbidden"),
        health_entry=None,
    )
    unhealthy = provider_readiness(
        **common,
        endpoint_policy=URLPolicyResult(True),
        health_entry={"status": "unhealthy"},
    )

    assert policy_blocked["readiness_reason_code"] == "egress_blocked"
    assert policy_blocked["provider_enabled"] is False
    assert unhealthy["readiness_reason_code"] == "provider_health_unavailable"
    assert unhealthy["provider_enabled"] is False


@pytest.mark.unit
def test_llama_manual_model_on_scoped_lan_nonstandard_port_is_selectable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Trusted LAN endpoints bypass global private/port defaults only for their exact origin."""
    monkeypatch.setenv("WORKFLOWS_EGRESS_ALLOWED_PORTS", "80,443")
    monkeypatch.setenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE", "true")
    parser = _config(
        {
            "Local-API": {
                "llama_api_IP": "http://192.168.2.216:18080/v1",
                "llama_model": "manual-llama.gguf",
            }
        }
    )

    with _client_for_config(monkeypatch, parser) as client:
        providers_response = client.get("/api/v1/llm/providers")
        models_response = client.get("/api/v1/llm/models/metadata")

    assert providers_response.status_code == 200, providers_response.text
    llama = _provider(providers_response.json(), "llama")
    assert llama["availability"] == "enabled"
    assert llama["provider_enabled"] is True
    assert llama["readiness_reason_code"] is None
    assert llama["chat_provider"] == "llama.cpp"

    assert models_response.status_code == 200, models_response.text
    model = _model(models_response.json(), "llama", "manual-llama.gguf")
    assert model["availability"] == "enabled"
    assert model["provider_enabled"] is True
    assert model.get("readiness_reason_code") is None
    assert model["catalog_only"] is False


@pytest.mark.unit
def test_llama_manual_model_on_metadata_target_is_egress_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = _config(
        {
            "Local-API": {
                "llama_api_IP": "http://169.254.169.254:18080/v1",
                "llama_model": "manual-llama.gguf",
            }
        }
    )

    with _client_for_config(monkeypatch, parser) as client:
        probe = Mock(side_effect=AssertionError("Forbidden endpoint must not receive a probe"))
        monkeypatch.setattr(llm_providers, "_http_fetch", probe)
        models_response = client.get("/api/v1/llm/models/metadata")

    probe.assert_not_called()
    assert models_response.status_code == 200, models_response.text
    model = _model(models_response.json(), "llama", "manual-llama.gguf")
    assert model["availability"] == "unavailable"
    assert model["provider_enabled"] is False
    assert model["readiness_reason_code"] == "egress_blocked"


@pytest.mark.unit
def test_catalog_computes_discovery_once_and_passes_same_result_to_readiness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = _config(
        {"Local-API": {"llama_api_IP": "http://10.0.0.5:18080/v1"}}
    )
    result = ModelDiscoveryResult("ready", ("discovered-llama",))
    discovery_calls = []
    readiness_results = []
    original_readiness = provider_readiness

    def discover(*args, **kwargs):
        discovery_calls.append((args, kwargs))
        return result

    def reduce_readiness(**kwargs):
        if kwargs["provider_name"] == "llama":
            readiness_results.append(kwargs["discovery_result"])
        return original_readiness(**kwargs)

    client = _client_for_config(monkeypatch, parser)
    monkeypatch.setattr(llm_providers, "discover_models_from_endpoint", discover)
    monkeypatch.setattr("tldw_Server_API.app.core.LLM_Calls.provider_readiness.provider_readiness", reduce_readiness)
    # The tokenizer runtime probe would POST to the configured endpoint; the suite runs offline.
    def unreachable_probe(**_kwargs):
        raise tokenizer_resolver.TokenizerUnavailable("offline test: no tokenizer endpoint")

    monkeypatch.setattr(tokenizer_resolver, "_http_post", unreachable_probe)
    with client:
        response = client.get("/api/v1/llm/providers")

    assert response.status_code == 200, response.text
    assert len(discovery_calls) == 1
    assert readiness_results == [result]
    assert readiness_results[0] is result
    assert _provider(response.json(), "llama")["models"] == ["discovered-llama"]


@pytest.mark.unit
def test_catalog_maps_dns_unresolved_to_endpoint_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = _config(
        {
            "Local-API": {
                "llama_api_IP": "http://llama.internal:18080/v1",
                "llama_model": "manual-llama.gguf",
            }
        }
    )
    client = _client_for_config(monkeypatch, parser)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Utils.egress.evaluate_url_policy",
        lambda *_args, **_kwargs: URLPolicyResult(
            False,
            "Host could not be resolved",
            reason_code="dns_unresolved",
        ),
    )

    with client:
        response = client.get("/api/v1/llm/providers")

    assert response.status_code == 200, response.text
    llama = _provider(response.json(), "llama")
    assert llama["provider_enabled"] is False
    assert llama["availability"] == "unavailable"
    assert llama["readiness_reason_code"] == "endpoint_unreachable"
    assert "llama.internal" not in llama["readiness_message"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("result", "reason_code"),
    [
        (ModelDiscoveryResult("ready", ()), "no_models_reported"),
        (ModelDiscoveryResult("unsupported", ()), "model_discovery_unavailable"),
    ],
)
def test_catalog_keeps_empty_discovery_diagnostics_enabled(
    monkeypatch: pytest.MonkeyPatch,
    result: ModelDiscoveryResult,
    reason_code: str,
) -> None:
    parser = _config(
        {"Local-API": {"llama_api_IP": "http://10.0.0.5:18080/v1"}}
    )
    client = _client_for_config(monkeypatch, parser)
    monkeypatch.setattr(
        llm_providers,
        "discover_models_from_endpoint",
        lambda *_args, **_kwargs: result,
    )

    with client:
        response = client.get("/api/v1/llm/providers")

    assert response.status_code == 200, response.text
    llama = _provider(response.json(), "llama")
    assert llama["provider_enabled"] is True
    assert llama["availability"] == "enabled"
    assert llama["models"] == []
    assert llama["endpoint_only"] is True
    assert llama["readiness_reason_code"] == reason_code


@pytest.mark.unit
def test_catalog_requested_discovery_merges_after_explicit_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER_READINESS_PROBE_ENDPOINTS", "1")
    parser = _config(
        {
            "Local-API": {
                "llama_api_IP": "http://10.0.0.5:18080/v1",
                "llama_model": "manual-llama,shared-model",
            }
        }
    )
    discovery_calls = []
    client = _client_for_config(monkeypatch, parser)
    monkeypatch.setattr(
        llm_providers,
        "_resolve_model_tokenizer_support",
        lambda *_args, **_kwargs: {
            "available": False,
            "strict_mode_effective": False,
        },
    )

    def discover(*args, **kwargs):
        discovery_calls.append((args, kwargs))
        return ModelDiscoveryResult(
            "ready",
            ("shared-model", "discovered-model", "manual-llama"),
        )

    monkeypatch.setattr(llm_providers, "discover_models_from_endpoint", discover)

    with client:
        response = client.get("/api/v1/llm/providers")

    assert response.status_code == 200, response.text
    llama = _provider(response.json(), "llama")
    assert len(discovery_calls) == 1
    assert llama["models"] == ["manual-llama", "shared-model", "discovered-model"]
    assert llama["provider_enabled"] is True


@pytest.mark.unit
def test_llm_provider_readiness_marks_unreachable_local_endpoint_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opt-in endpoint probes mark unreachable local endpoints unavailable."""
    monkeypatch.setenv("LLM_PROVIDER_READINESS_PROBE_ENDPOINTS", "1")
    monkeypatch.setenv("WORKFLOWS_EGRESS_ALLOWED_PORTS", "*")
    monkeypatch.setenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE", "false")
    monkeypatch.setenv("WORKFLOWS_EGRESS_ALLOWLIST", "127.0.0.1,localhost")
    parser = _config(
        {
            "Local-API": {
                "vllm_api_IP": "http://127.0.0.1:18080/v1",
                "vllm_model": "local-model",
            }
        }
    )
    monkeypatch.setattr(
        llm_providers,
        "discover_models_from_endpoint",
        lambda *_args, **_kwargs: [],
    )

    with _client_for_config(monkeypatch, parser) as client:
        response = client.get("/api/v1/llm/providers")

    assert response.status_code == 200, response.text
    vllm = _provider(response.json(), "vllm")
    assert vllm["availability"] == "unavailable"
    assert vllm["provider_enabled"] is False
    assert vllm["readiness_reason_code"] == "endpoint_unreachable"
    assert "could not be reached" in vllm["readiness_message"]


@pytest.mark.unit
def test_llm_provider_readiness_marks_external_custom_openai_without_key_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """External custom OpenAI-compatible endpoints require credentials."""
    parser = _config(
        {
            "API": {
                "custom_openai_api_ip": "https://api.openai.com/v1",
                "custom_openai_api_model": "gpt-4.1-2025-04-14",
            }
        }
    )
    resolver = Mock(return_value=("93.184.216.34",))
    monkeypatch.setattr("tldw_Server_API.app.core.Utils.egress.resolve_host_ips", resolver)

    with _client_for_config(monkeypatch, parser) as client:
        response = client.get("/api/v1/llm/providers")

    assert response.status_code == 200, response.text
    provider = _provider(response.json(), "custom_openai_api")
    assert provider["availability"] == "not-configured"
    assert provider["provider_enabled"] is False
    assert provider["readiness_reason_code"] == "missing_credentials"
    assert "requires credentials" in provider["readiness_message"]
    assert provider["chat_provider"] == "custom-openai-api"
    resolver.assert_not_called()


@pytest.mark.unit
def test_custom_openai_catalog_uses_env_endpoint_and_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Env-configured local custom OpenAI endpoints are selectable in model metadata."""
    monkeypatch.setenv("CUSTOM_OPENAI_API_URL", "http://127.0.0.1:9099/v1")
    monkeypatch.setenv("CUSTOM_OPENAI_API_MODEL", "local-gemma.gguf")
    monkeypatch.setenv("WORKFLOWS_EGRESS_ALLOWED_PORTS", "*")
    monkeypatch.setenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE", "false")
    monkeypatch.setenv("WORKFLOWS_EGRESS_ALLOWLIST", "127.0.0.1,localhost")
    parser = _config(
        {
            "API": {
                "custom_openai_api_ip": "https://api.openai.com/v1",
                "custom_openai_api_model": "gpt-4.1-2025-04-14",
            }
        }
    )

    with _client_for_config(monkeypatch, parser) as client:
        providers_response = client.get("/api/v1/llm/providers")
        models_response = client.get("/api/v1/llm/models/metadata")

    assert providers_response.status_code == 200, providers_response.text
    provider = _provider(providers_response.json(), "custom_openai_api")
    assert provider["endpoint"] == "http://127.0.0.1:9099/v1"
    assert provider["models"] == ["local-gemma.gguf"]
    assert provider["is_configured"] is True
    assert provider["provider_enabled"] is True
    assert provider["availability"] == "enabled"
    assert provider["readiness_reason_code"] is None
    assert provider["chat_provider"] == "custom-openai-api"
    assert provider["requires_api_key"] is False

    assert models_response.status_code == 200, models_response.text
    model = _model(models_response.json(), "custom_openai_api", "local-gemma.gguf")
    assert model["is_configured"] is True
    assert model["provider_is_configured"] is True
    assert model["provider_enabled"] is True
    assert model["catalog_only"] is False
    assert model["availability"] == "enabled"


@pytest.mark.unit
def test_custom_openai_catalog_uses_env_endpoint_and_model_without_api_section(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Env-only custom OpenAI catalog config is usable without an [API] section."""
    monkeypatch.setenv("CUSTOM_OPENAI_API_URL", "http://127.0.0.1:9099/v1")
    monkeypatch.setenv("CUSTOM_OPENAI_API_MODEL", "local-gemma.gguf")
    monkeypatch.setenv("WORKFLOWS_EGRESS_ALLOWED_PORTS", "*")
    monkeypatch.setenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE", "false")
    monkeypatch.setenv("WORKFLOWS_EGRESS_ALLOWLIST", "127.0.0.1,localhost")
    parser = _config({})

    with _client_for_config(monkeypatch, parser) as client:
        providers_response = client.get("/api/v1/llm/providers")
        models_response = client.get("/api/v1/llm/models/metadata")

    assert providers_response.status_code == 200, providers_response.text
    provider = _provider(providers_response.json(), "custom_openai_api")
    assert provider["endpoint"] == "http://127.0.0.1:9099/v1"
    assert provider["models"] == ["local-gemma.gguf"]
    assert provider["is_configured"] is True
    assert provider["provider_enabled"] is True
    assert provider["availability"] == "enabled"
    assert provider["requires_api_key"] is False

    assert models_response.status_code == 200, models_response.text
    model = _model(models_response.json(), "custom_openai_api", "local-gemma.gguf")
    assert model["is_configured"] is True
    assert model["provider_enabled"] is True
    assert model["availability"] == "enabled"


@pytest.mark.unit
def test_external_custom_openai_env_placeholder_key_is_missing_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Known placeholder API keys do not satisfy external custom OpenAI readiness."""
    monkeypatch.setenv("CUSTOM_OPENAI_API_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("CUSTOM_OPENAI_API_MODEL", "gpt-4.1-2025-04-14")
    monkeypatch.setenv("CUSTOM_OPENAI_API_KEY", "CHANGE_ME_TO_SECURE_API_KEY")
    parser = _config({})
    _api_openai_com_admitted_offline(monkeypatch)

    with _client_for_config(monkeypatch, parser) as client:
        providers_response = client.get("/api/v1/llm/providers")
        models_response = client.get("/api/v1/llm/models/metadata")

    assert providers_response.status_code == 200, providers_response.text
    provider = _provider(providers_response.json(), "custom_openai_api")
    assert provider["is_configured"] is False
    assert provider["provider_enabled"] is False
    assert provider["availability"] == "not-configured"
    assert provider["readiness_reason_code"] == "missing_credentials"
    assert "requires credentials" in provider["readiness_message"]

    assert models_response.status_code == 200, models_response.text
    model = _model(models_response.json(), "custom_openai_api", "gpt-4.1-2025-04-14")
    assert model["is_configured"] is False
    assert model["provider_enabled"] is False
    assert model["availability"] == "not-configured"


@pytest.mark.unit
def test_llm_provider_readiness_marks_mlx_chat_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """mlx is a supported chat completions provider (TASK-13950.1)."""
    from importlib import util
    find_spec = util.find_spec
    monkeypatch.setattr(util, "find_spec",
                        lambda name, *a, **kw: object() if name == "mlx_lm" else find_spec(name, *a, **kw))
    parser = _config(
        {
            "API": {},
            "Local-API": {},
            "MLX": {
                "mlx_model_path": "Qwen/Qwen3-0.6B-MLX-4bit",
            }
        }
    )

    with _client_for_config(monkeypatch, parser) as client:
        response = client.get("/api/v1/llm/providers")

    assert response.status_code == 200, response.text
    mlx = _provider(response.json(), "mlx")
    assert mlx["readiness_reason_code"] != "unsupported_chat_provider"
    assert mlx["availability"] == "enabled"


@pytest.mark.unit
@pytest.mark.parametrize("status, reported, expected", [
    ("unreachable", (), set()),
    ("unsupported", (), set()),
    ("ready", (), set()),
    ("ready", ("installed:latest",), {"installed:latest"}),
])
def test_ollama_picker_uses_installed_models_without_opt_in(monkeypatch, status, reported, expected):
    monkeypatch.delenv("LLM_PROVIDER_READINESS_PROBE_ENDPOINTS", raising=False)
    parser = _config({"Local-API": {
        "ollama_api_IP": "http://127.0.0.1:11434/v1",
        "ollama_model": "gemma3:1b",
    }})
    with _client_for_config(monkeypatch, parser) as client:
        monkeypatch.setattr(llm_providers, "discover_models_from_endpoint",
                            lambda *_args, **_kwargs: ModelDiscoveryResult(status, reported))
        result = client.get("/api/v1/llm/models/metadata")

    assert result.status_code == 200
    assert {m["name"] for m in result.json()["models"]
            if m["provider"] == "ollama" and m["provider_enabled"]} == expected


@pytest.mark.unit
def test_mlx_picker_excludes_model_if_runtime_missing(monkeypatch):
    from importlib import util
    find_spec = util.find_spec
    monkeypatch.setattr(util, "find_spec",
                        lambda name, *a, **kw: None if name == "mlx_lm" else find_spec(name, *a, **kw))
    parser = _config({"API": {}, "Local-API": {}, "MLX": {"mlx_model_path": "example/model"}})
    with _client_for_config(monkeypatch, parser) as client:
        result = client.get("/api/v1/llm/models/metadata")

    model = _model(result.json(), "mlx", "example/model")
    assert model["provider_enabled"] is False
    assert model["readiness_reason_code"] == "runtime_unavailable"
