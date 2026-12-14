"""Regression contracts for the current async embeddings dispatch and lazy registry."""

import asyncio
import threading
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.Embeddings import provider_runtime, request_execution, request_policy
from tldw_Server_API.app.core.LLM_Calls import embeddings_adapter_registry as registry
from tldw_Server_API.app.core.LLM_Calls.providers.base import EmbeddingsProvider
from tldw_Server_API.tests.Embeddings.test_embeddings_orchestrator_endpoint_parity import FakeCredentials
from tldw_Server_API.tests.Embeddings.test_embeddings_orchestrator_endpoint_parity import client as client


class _Provider(EmbeddingsProvider):
    """A synchronous provider inheriting the normal executor-backed aembed."""

    def capabilities(self) -> dict[str, Any]:
        return {"implementation": type(self).__name__}

    def embed(self, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        return {"data": [{"index": 0, "embedding": [3.0, 4.0]}]}


@pytest.mark.unit
@pytest.mark.parametrize("initial", [_Provider, object], ids=["warm", "failed"])
def test_replacement_refreshes_capabilities_and_clears_cached_failure(
    monkeypatch: pytest.MonkeyPatch,
    initial: type,
) -> None:
    created = []

    class Replacement(_Provider):
        def __init__(self) -> None:
            created.append(self)

    monkeypatch.setattr(registry.EmbeddingsProviderRegistry, "DEFAULT_ADAPTERS", {})
    providers = registry.EmbeddingsProviderRegistry()
    providers.register_adapter("Provider", initial)
    previous = providers.get_adapter("provider")
    assert (previous is None) == (initial is object)  # nosec B101
    providers.register_adapter(" PROVIDER ", Replacement)
    assert not created  # nosec B101
    assert providers.get_all_capabilities()["provider"] == {"implementation": "Replacement"}  # nosec B101
    assert created == [providers.get_adapter("provider")]  # nosec B101
    providers.register_adapter("provider", f"{__name__}._Provider")
    assert type(providers.get_adapter("provider")) is _Provider  # nosec B101
    assert providers.get_all_capabilities()["provider"] == {"implementation": "_Provider"}  # nosec B101
    assert providers.get_adapter("unknown") is None  # nosec B101


@pytest.mark.unit
@pytest.mark.asyncio
async def test_sync_adapter_waits_for_unrelated_coroutine_without_stalling_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()

    class Delayed(_Provider):
        def embed(self, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
            if threading.get_ident() == loop_thread:
                raise AssertionError("sync provider blocked the request loop")
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(5):
                raise TimeoutError("loop failed to release the provider")
            return super().embed(request)

    providers = registry.EmbeddingsProviderRegistry()
    providers.register_adapter("google", Delayed)
    monkeypatch.setattr(registry, "get_embeddings_registry", lambda: providers)
    task = asyncio.create_task(
        provider_runtime.create_embeddings_with_circuit_breaker(
            ["hello"], "google", "text-embedding-004", {"_runtime_credentials_private": True}
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        assert not task.done()  # nosec B101
    finally:
        release.set()
    assert await task == [[3.0, 4.0]]  # nosec B101


@pytest.mark.integration
@pytest.mark.parametrize(
    "provider,model", [("google", "text-embedding-004"), ("huggingface", "sentence-transformers/all-MiniLM-L6-v2")]
)
@pytest.mark.parametrize("texts", ["one", ["one", "two"]])
def test_disabled_sync_flags_do_not_route_or_double_charge_async_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
    provider: str,
    model: str,
    texts: str | list[str],
) -> None:
    credentials = FakeCredentials(api_key="fixture", source="user")
    monkeypatch.setattr(request_execution, "_resolve_embeddings_byok", AsyncMock(return_value=credentials))
    monkeypatch.setattr(request_policy, "count_tokens", lambda text, model: 1)
    monkeypatch.setattr(provider_runtime.embedding_cache, "get", AsyncMock(return_value=None))
    monkeypatch.setattr(provider_runtime.connection_manager, "get_session", AsyncMock(return_value=None))
    monkeypatch.setenv("LLM_EMBEDDINGS_ADAPTERS_ENABLED", "1")
    monkeypatch.setenv("LLM_EMBEDDINGS_NATIVE_HTTP_GOOGLE", "0")
    monkeypatch.setenv("LLM_EMBEDDINGS_NATIVE_HTTP_HUGGINGFACE", "0")
    monkeypatch.setattr(http_client, "fetch", lambda **kwargs: pytest.fail("unexpected synchronous provider call"))
    expected = texts if isinstance(texts, list) else [texts]
    calls = []

    async def send(**kwargs: Any) -> httpx.Response:
        calls.append(kwargs["json"])
        rows = [[3.0, 4.0] for _ in expected]
        payload = {"embeddings": [{"values": row} for row in rows]} if provider == "google" else rows
        return httpx.Response(200, json=payload)

    monkeypatch.setattr(http_client, "afetch", send)
    response = client.post(
        "/api/v1/embeddings", headers={"x-provider": provider}, json={"input": texts, "model": model}
    )
    assert response.status_code == 200, response.text  # nosec B101
    assert len(calls) == 1  # nosec B101
    sent = (
        [row["content"]["parts"][0]["text"] for row in calls[0]["requests"]]
        if provider == "google"
        else calls[0]["inputs"]
    )
    assert sent == expected  # nosec B101
    body = response.json()
    assert body["usage"] == {"prompt_tokens": len(expected), "total_tokens": len(expected)}  # nosec B101
    assert [row["index"] for row in body["data"]] == list(range(len(expected)))  # nosec B101
    for row in body["data"]:
        assert row["embedding"] == pytest.approx([0.6, 0.8])  # nosec B101
    credentials.touch_last_used.assert_awaited_once()


@pytest.mark.integration
@pytest.mark.parametrize("has_key", [False, True], ids=["credentials-missing", "fallback-enabled"])
def test_google_credential_failure_is_terminal_and_unavailability_uses_configured_provider(
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
    has_key: bool,
) -> None:
    primary = FakeCredentials(api_key="fixture" if has_key else None, source="user")
    alternate = FakeCredentials(api_key="fixture", source="user")
    model = "text-embedding-004"
    fallback = "sentence-transformers/all-MiniLM-L6-v2"
    settings = {
        "EMBEDDINGS_FALLBACK_CHAIN": {"google": ["google", "huggingface"]},
        "EMBEDDINGS_FALLBACK_MODEL_MAP": {f"google:{model}": {"huggingface": fallback}},
    }

    async def resolve(provider: str, *_: Any, **kwargs: Any) -> FakeCredentials:
        return primary if provider == "google" else alternate

    monkeypatch.setattr(request_policy, "_embedding_policy_setting", settings.get)
    monkeypatch.setattr(request_execution, "_resolve_embeddings_byok", resolve)
    monkeypatch.setattr(request_policy, "count_tokens", lambda text, model: 1)
    monkeypatch.setattr(provider_runtime.embedding_cache, "get", AsyncMock(return_value=None))
    monkeypatch.setattr(provider_runtime.connection_manager, "get_session", AsyncMock(return_value=None))
    monkeypatch.setenv("EMBEDDINGS_ALLOW_FALLBACK_WITH_HEADER", "true")
    transport = AsyncMock(side_effect=[httpx.Response(503, json={}), httpx.Response(200, json=[[3.0, 4.0]])])
    monkeypatch.setattr(http_client, "afetch", transport)
    response = client.post(
        "/api/v1/embeddings", headers={"x-provider": "google"}, json={"model": model, "input": "request"}
    )
    if not has_key:
        assert response.status_code == 503, response.text  # nosec B101
        assert response.json()["detail"]["error_code"] == "missing_provider_credentials"  # nosec B101
        transport.assert_not_awaited()
        alternate.touch_last_used.assert_not_awaited()
    else:
        assert response.status_code == 200, response.text  # nosec B101
        assert response.headers["X-Embeddings-Fallback-From"] == "google"  # nosec B101
        assert response.headers["X-Embeddings-Provider"] == "huggingface"  # nosec B101
        assert response.json()["usage"] == {"prompt_tokens": 1, "total_tokens": 1}  # nosec B101
        assert transport.await_count == 2  # nosec B101
        alternate.touch_last_used.assert_awaited_once()
    primary.touch_last_used.assert_not_awaited()
