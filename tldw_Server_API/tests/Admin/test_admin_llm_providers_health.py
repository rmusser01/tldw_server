import asyncio
import contextlib
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.admin import admin_llm_providers
from tldw_Server_API.app.api.v1.schemas.admin_schemas import (
    LLMProviderOverrideListResponse,
    LLMProviderOverrideResponse,
    LLMProviderTestResponse,
)


async def _ready() -> None:
    return None


async def _no_configured_providers() -> tuple[list[str], str]:
    return [], "complete"


def _patch_authnz_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        admin_llm_providers,
        "_get_ensure_sqlite_authnz_ready_if_test_mode",
        lambda: _ready,
    )


def _patch_configured_inventory(
    monkeypatch: pytest.MonkeyPatch,
    inventory: Any = _no_configured_providers,
) -> None:
    monkeypatch.setattr(
        admin_llm_providers,
        "_configured_provider_inventory",
        inventory,
    )


def _patch_configured_providers_async(
    monkeypatch: pytest.MonkeyPatch,
    inventory: Any,
) -> None:
    monkeypatch.setattr(
        "tldw_Server_API.app.api.v1.endpoints.llm_providers.get_configured_providers_async",
        inventory,
    )


class _ExplodingProviderHealthService:
    def __init__(self) -> None:
        self.refresh_flags: list[bool] = []

    async def list_overrides(self, provider):
        assert provider is None
        return LLMProviderOverrideListResponse(
            items=[LLMProviderOverrideResponse(provider="openai")]
        )

    async def test_provider(
        self,
        payload,
        *,
        refresh_overrides: bool = True,
        timeout_seconds: float | None = None,
    ):
        assert payload.provider == "openai"
        assert timeout_seconds is None or timeout_seconds > 0
        self.refresh_flags.append(refresh_overrides)
        raise RuntimeError("provider backend exploded at /private/provider.key")


class _HealthyProviderHealthService:
    def __init__(self, override_names: tuple[str, ...] = ("openai",)) -> None:
        self.refresh_flags: list[bool] = []
        self.override_names = override_names

    async def list_overrides(self, provider):
        assert provider is None
        return LLMProviderOverrideListResponse(
            items=[
                LLMProviderOverrideResponse(provider=name, has_api_key=True)
                for name in self.override_names
            ]
        )

    async def test_provider(
        self,
        payload,
        *,
        refresh_overrides: bool = True,
        timeout_seconds: float | None = None,
    ):
        assert payload.provider == "openai"
        assert timeout_seconds is None or timeout_seconds > 0
        self.refresh_flags.append(refresh_overrides)
        return LLMProviderTestResponse(
            provider="openai",
            status="valid",
            model="gpt-4o-mini",
        )


class _RecordingProviderHealthService:
    def __init__(self, override_names: tuple[str, ...]) -> None:
        self.override_names = override_names
        self.checked: list[str] = []

    async def list_overrides(self, provider):
        assert provider is None
        return LLMProviderOverrideListResponse(
            items=[
                LLMProviderOverrideResponse(provider=name, has_api_key=True)
                for name in self.override_names
            ]
        )

    async def test_provider(
        self,
        payload,
        *,
        refresh_overrides: bool = True,
        timeout_seconds: float | None = None,
    ):
        assert refresh_overrides is False
        assert timeout_seconds is None or timeout_seconds > 0
        self.checked.append(payload.provider)
        return LLMProviderTestResponse(
            provider=payload.provider,
            status="valid",
            model=f"{payload.provider}-model",
        )


class _BoundedProviderHealthService(_RecordingProviderHealthService):
    def __init__(self, override_names: tuple[str, ...]) -> None:
        super().__init__(override_names)
        self.active = 0
        self.max_active = 0
        self.first_wave_entered = asyncio.Event()
        self.release = asyncio.Event()
        self.timeouts: list[float | None] = []

    async def test_provider(
        self,
        payload,
        *,
        refresh_overrides: bool = True,
        timeout_seconds: float | None = None,
    ):
        assert refresh_overrides is False
        self.checked.append(payload.provider)
        self.timeouts.append(timeout_seconds)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        if self.active == 2:
            self.first_wave_entered.set()
        try:
            await self.release.wait()
        finally:
            self.active -= 1
        return LLMProviderTestResponse(
            provider=payload.provider,
            status="valid",
            model=f"{payload.provider}-model",
        )


class _LoggerStub:
    def __init__(self) -> None:
        self.warning_records: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def warning(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.warning_records.append((message, args, kwargs))


@pytest.mark.asyncio
async def test_admin_llm_provider_health_sanitizes_provider_failure(monkeypatch):
    logger_stub = _LoggerStub()
    service = _ExplodingProviderHealthService()
    _patch_authnz_ready(monkeypatch)
    monkeypatch.setattr(admin_llm_providers, "logger", logger_stub)
    _patch_configured_inventory(monkeypatch)
    result = await admin_llm_providers.admin_llm_providers_health(
        admin_llm_providers_service=service,
    )

    assert result["total"] == 1
    assert result["healthy"] == 0
    assert result["unhealthy"] == 1
    assert result["providers"][0]["provider"] == "openai"
    assert result["providers"][0]["status"] == "error"
    assert result["providers"][0]["error"] == "Provider health check failed"
    assert logger_stub.warning_records == [("LLM provider health check failed", (), {})]
    assert service.refresh_flags == [False]


@pytest.mark.asyncio
async def test_admin_llm_provider_health_uses_response_schemas(monkeypatch):
    service = _HealthyProviderHealthService()
    _patch_authnz_ready(monkeypatch)
    _patch_configured_inventory(monkeypatch)
    result = await admin_llm_providers.admin_llm_providers_health(
        admin_llm_providers_service=service,
    )

    assert result["total"] == 1
    assert result["healthy"] == 1
    assert result["unhealthy"] == 0
    assert result["providers"] == [
        {
            "provider": "openai",
            "status": "healthy",
            "latency_ms": result["providers"][0]["latency_ms"],
            "model": "gpt-4o-mini",
        }
    ]
    assert service.refresh_flags == [False]


@pytest.mark.asyncio
async def test_admin_llm_provider_health_includes_configured_provider_without_override(
    monkeypatch,
):
    service = _HealthyProviderHealthService(override_names=())

    async def configured_providers() -> tuple[list[str], str]:
        return [" OpenAI ", "openai"], "complete"

    _patch_authnz_ready(monkeypatch)
    _patch_configured_inventory(monkeypatch, configured_providers)

    result = await admin_llm_providers.admin_llm_providers_health(
        admin_llm_providers_service=service,
    )

    assert result["total"] == 1
    assert result["providers"][0]["provider"] == "openai"
    assert service.refresh_flags == [False]


@pytest.mark.asyncio
async def test_admin_llm_provider_health_never_dispatches_disabled_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _RecordingProviderHealthService(())

    async def list_overrides(_provider):
        return LLMProviderOverrideListResponse(
            items=[
                LLMProviderOverrideResponse(
                    provider="openai",
                    is_enabled=False,
                    has_api_key=True,
                ),
                LLMProviderOverrideResponse(
                    provider="anthropic",
                    is_enabled=True,
                    has_api_key=True,
                ),
            ]
        )

    async def configured_providers() -> tuple[list[str], str]:
        # A disabled override remains authoritative over an otherwise configured slot.
        return ["openai", "vllm"], "complete"

    service.list_overrides = list_overrides  # type: ignore[method-assign]
    _patch_authnz_ready(monkeypatch)
    _patch_configured_inventory(monkeypatch, configured_providers)

    result = await admin_llm_providers.admin_llm_providers_health(
        admin_llm_providers_service=service,
    )

    assert result["total"] == 2
    assert service.checked == ["anthropic", "vllm"]
    assert {item["provider"] for item in result["providers"]} == {
        "anthropic",
        "vllm",
    }


@pytest.mark.asyncio
async def test_configured_provider_discovery_includes_only_genuine_runtime_config(monkeypatch):
    async def configured_status(*, include_deprecated: bool = False) -> dict[str, Any]:
        assert include_deprecated is False
        return {
            "providers": [
                {"name": "openai", "is_configured": True},
                {"name": "ollama", "is_configured": False},
                {"name": "custom-openai-api-23", "is_configured": False},
                {"name": "vllm", "is_configured": True},
            ]
        }

    _patch_configured_providers_async(monkeypatch, configured_status)

    assert await admin_llm_providers._configured_provider_inventory() == (["openai", "vllm"], "complete")


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ("0.05", 0.05),
        ("2.5", 2.5),
        ("30", 30.0),
        ("", 5.0),
        ("nan", 5.0),
        ("inf", 5.0),
        ("0", 5.0),
        ("30.01", 5.0),
        ("not-a-timeout", 5.0),
    ],
)
def test_provider_health_timeout_configuration_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    configured: str,
    expected: float,
) -> None:
    monkeypatch.setenv("ADMIN_LLM_PROVIDER_HEALTH_TIMEOUT_SECONDS", configured)

    assert admin_llm_providers._provider_health_timeout_seconds() == expected


@pytest.mark.asyncio
async def test_admin_health_checks_real_override_despite_more_than_twenty_discovered_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _RecordingProviderHealthService(("openai",))

    async def configured_providers() -> tuple[list[str], str]:
        return [f"custom-openai-api-{number}" for number in range(3, 28)], "complete"

    _patch_authnz_ready(monkeypatch)
    _patch_configured_inventory(monkeypatch, configured_providers)

    result = await admin_llm_providers.admin_llm_providers_health(
        admin_llm_providers_service=service,
    )

    assert result["total"] == 26
    assert result["providers"][0]["provider"] == "openai"
    assert "openai" in service.checked
    assert len(service.checked) == 26


@pytest.mark.asyncio
async def test_admin_health_ignores_retired_worker_knob_and_preserves_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    providers = ("openai", "anthropic")
    service = _BoundedProviderHealthService(providers)
    _patch_authnz_ready(monkeypatch)
    _patch_configured_inventory(monkeypatch)
    monkeypatch.setenv("ADMIN_LLM_PROVIDER_HEALTH_MAX_WORKERS", "1")
    monkeypatch.setattr(
        admin_llm_providers,
        "_provider_health_timeout_seconds",
        lambda: 1.0,
        raising=False,
    )

    task = asyncio.create_task(
        admin_llm_providers.admin_llm_providers_health(
            admin_llm_providers_service=service,
        )
    )
    try:
        await asyncio.wait_for(service.first_wave_entered.wait(), timeout=0.2)
        await asyncio.sleep(0)
        assert len(service.checked) == 2
        assert service.max_active == 2
        service.release.set()
        result = await asyncio.wait_for(task, timeout=1.0)
    finally:
        service.release.set()
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    assert result["total"] == len(providers)
    assert result["healthy"] == len(providers)
    assert result["unhealthy"] == 0
    assert set(service.checked) == set(providers)
    assert service.max_active == 2
    assert service.timeouts == [1.0] * len(providers)
    assert {
        (item["provider"], item["status"], item["model"])
        for item in result["providers"]
    } == {
        ("openai", "healthy", "openai-model"),
        ("anthropic", "healthy", "anthropic-model"),
    }


_VALID_ROW = {"name": "vllm", "is_configured": True}
_DISABLED_ROW = {"name": "cohere", "is_configured": True, "provider_enabled": False}
_PRIVATE_DETAIL = "fixture-private-inventory-detail"


def _admin_health_client(monkeypatch, service):
    _patch_authnz_ready(monkeypatch)
    app = FastAPI()
    app.include_router(admin_llm_providers.router, prefix="/api/v1/admin")
    app.dependency_overrides[admin_llm_providers.get_auth_principal] = _ready
    app.dependency_overrides[admin_llm_providers.check_rate_limit] = _ready
    app.dependency_overrides[admin_llm_providers.get_admin_llm_providers_service] = lambda: service
    return TestClient(app)


@pytest.mark.parametrize(
    ("listing", "overrides", "http_status", "complete", "checked"),
    [
        ({"providers": []}, (), 200, True, []),
        ({"providers": [], "warnings": []}, ("anthropic",), 200, True, ["anthropic"]),
        (RuntimeError(_PRIVATE_DETAIL), (), 503, False, []),
        ({"providers": [], "error": _PRIVATE_DETAIL}, (), 503, False, []),
        ({"providers": None}, (), 503, False, []),
        ({"providers": [None]}, (), 503, False, []),
        ({"providers": [_VALID_ROW, {"name": "", "is_configured": True}]}, (), 200, False, ["vllm"]),
        (RuntimeError(_PRIVATE_DETAIL), ("anthropic",), 200, False, ["anthropic"]),
        ({"providers": [_VALID_ROW, _DISABLED_ROW], "error": _PRIVATE_DETAIL},
         ("anthropic",), 200, False, ["anthropic", "vllm"]),
        ({"providers": [_VALID_ROW], "warnings": [_PRIVATE_DETAIL]}, (), 200, False, ["vllm"]),
        ({"providers": [], "warnings": [_PRIVATE_DETAIL]}, (), 200, False, []),
    ],
)
def test_provider_health_reports_inventory_completeness_at_admin_route(
    monkeypatch, listing, overrides, http_status, complete, checked,
):
    async def inventory(*, include_deprecated):
        assert include_deprecated is False
        if isinstance(listing, Exception):
            raise listing
        return listing

    _patch_configured_providers_async(monkeypatch, inventory)
    service = _RecordingProviderHealthService(overrides)
    with _admin_health_client(monkeypatch, service) as client:
        response = client.get("/api/v1/admin/llm/providers/health")
    assert response.status_code == http_status, response.text
    assert _PRIVATE_DETAIL not in response.text
    assert service.checked == checked
    body = response.json()
    if http_status == 503:
        assert body["detail"] == "Provider inventory is unavailable."
    else:
        assert body["inventory_complete"] is complete
        assert body["total"] == body["healthy"] == len(checked)
        assert body["unhealthy"] == 0


def test_admin_health_separates_known_probe_failures_from_discovery(monkeypatch):
    async def inventory(**kwargs):
        return {"providers": [_VALID_ROW, _DISABLED_ROW], "warnings": [_PRIVATE_DETAIL]}

    class HealthService(_RecordingProviderHealthService):
        async def test_provider(self, payload, **kwargs):
            assert payload.use_override and payload.api_key is None
            result = await super().test_provider(payload, **kwargs)
            if payload.provider == "openai":
                raise RuntimeError(_PRIVATE_DETAIL)
            return result

    _patch_configured_providers_async(monkeypatch, inventory)
    service = HealthService(("openai",))
    with _admin_health_client(monkeypatch, service) as client:
        response = client.get("/api/v1/admin/llm/providers/health")
    assert response.status_code == 200 and _PRIVATE_DETAIL not in response.text
    body = response.json()
    assert body["inventory_complete"] is False
    assert (body["total"], body["healthy"], body["unhealthy"]) == (2, 1, 1)
    assert [(row["provider"], row["status"]) for row in body["providers"]] == [
        ("openai", "error"), ("vllm", "healthy")
    ]
    assert body["providers"][0]["error"] == "Provider health check failed"


@pytest.mark.parametrize("failure_stage", ["refresh", "snapshot"])
def test_admin_health_stops_before_probing_when_disable_policy_is_unavailable(monkeypatch, failure_stage):
    from tldw_Server_API.app.services import admin_llm_providers_service as service

    async def refresh(**kwargs):
        if failure_stage == "refresh":
            raise RuntimeError(_PRIVATE_DETAIL)

    def snapshot():
        # The cache can become unavailable between a completed refresh and this read.
        raise service.ByokResolutionError("credential_store_unavailable", "provider-overrides")

    inventory = AsyncMock(return_value={"providers": [_VALID_ROW]})
    probe = AsyncMock()
    _patch_configured_providers_async(monkeypatch, inventory)
    monkeypatch.setattr(service, "refresh_llm_provider_overrides", refresh)
    monkeypatch.setattr(service, "get_llm_provider_overrides_snapshot", snapshot)
    monkeypatch.setattr(service, "test_provider", probe)
    with _admin_health_client(monkeypatch, service) as client:
        response = client.get("/api/v1/admin/llm/providers/health")
    assert response.status_code == 503
    assert response.json() == {"detail": "Provider credential storage is temporarily unavailable"}
    inventory.assert_not_awaited()
    probe.assert_not_awaited()


def test_admin_health_refreshes_cold_override_cache_before_catalog_discovery(monkeypatch):
    from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides
    from tldw_Server_API.app.services import admin_llm_providers_service as service

    events: list[str] = []

    async def refresh(**kwargs):
        events.append("refresh")
        llm_provider_overrides.set_llm_provider_overrides_cache_for_tests({}, healthy=True)

    async def inventory(*, include_deprecated):
        assert include_deprecated is False
        events.append("inventory")
        try:
            llm_provider_overrides.get_llm_provider_overrides_snapshot()
        except service.ByokResolutionError:
            return {"providers": [], "error": "Provider credential store is unavailable."}
        return {"providers": [{"name": "openai", "is_configured": True}]}

    async def probe(payload, **kwargs):
        events.append("probe")
        return LLMProviderTestResponse(
            provider=payload.provider,
            status="valid",
            model="gpt-4o-mini",
        )

    llm_provider_overrides.set_llm_provider_overrides_cache_for_tests(None, healthy=False)
    try:
        _patch_configured_providers_async(monkeypatch, inventory)
        monkeypatch.setattr(service, "refresh_llm_provider_overrides", refresh)
        monkeypatch.setattr(service, "test_provider", probe)
        with _admin_health_client(monkeypatch, service) as client:
            response = client.get("/api/v1/admin/llm/providers/health")
    finally:
        llm_provider_overrides.set_llm_provider_overrides_cache_for_tests({})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["inventory_complete"] is True
    assert (body["total"], body["healthy"], body["unhealthy"]) == (1, 1, 0)
    assert [row["provider"] for row in body["providers"]] == ["openai"]
    assert events == ["refresh", "inventory", "probe"]
