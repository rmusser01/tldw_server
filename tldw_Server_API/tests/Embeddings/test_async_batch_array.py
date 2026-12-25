"""Tests for array-input embedding batching (TASK-13518, Batch 6 Stage 6)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.core.Embeddings.async_embeddings import (
    AsyncEmbeddingService,
    AsyncOpenAIProvider,
    EmbeddingCredentialError,
    EmbeddingProviderError,
)
from tldw_Server_API.app.core.exceptions import NetworkError

pytestmark = [pytest.mark.unit, pytest.mark.performance]


class _RecordingPool:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    async def request(
        self,
        method: str,
        url: str,
        headers: dict[str, Any],
        json_data: dict[str, Any] | None = None,
        **kw: Any,
    ) -> dict[str, Any]:
        payload = json_data if json_data is not None else kw.get("json", {})
        self.requests.append(
            {"method": method, "url": url, "headers": dict(headers), "json": payload, "kw": dict(kw)}
        )
        inputs = payload["input"]
        if isinstance(inputs, list):
            return {
                "data": [
                    {"index": i, "embedding": [float(i), 1.0, 2.0]}
                    for i in range(len(inputs))
                ]
            }
        return {"data": [{"index": 0, "embedding": [9.0, 1.0, 2.0]}]}


class _AllowRateLimiter:
    def __init__(self, *, allowed: bool = True, retry_after: int | None = None) -> None:
        self.allowed = allowed
        self.retry_after = retry_after
        self.calls: list[dict[str, Any]] = []

    async def check_rate_limit_async(
        self,
        user_id: str,
        cost: int = 1,
        ip_address: str | None = None,
        tokens_units: int = 0,
    ) -> tuple[bool, int | None]:
        self.calls.append({"user_id": user_id, "cost": cost, "tokens_units": tokens_units})
        return self.allowed, self.retry_after


class _Provider(AsyncOpenAIProvider):
    provider_name = "openai"

    def __init__(self, pool: Any | None = None, rate_limiter: Any | None = None) -> None:
        self.api_key = "test-key"
        self.default_base_url = "https://api.openai.com/v1/embeddings"
        self.base_url = "https://api.test/v1"
        self._pool = pool if pool is not None else _RecordingPool()
        self.pool_manager = SimpleNamespace(get_pool=lambda name: self._pool)
        self.metrics = SimpleNamespace(
            log_request=lambda *a, **k: None,
            log_error=lambda *a, **k: None,
            log_request_latency=lambda *a, **k: None,
        )
        self.rate_limiter = rate_limiter if rate_limiter is not None else _AllowRateLimiter()


@pytest.mark.asyncio
async def test_250_texts_three_array_requests_in_order():
    provider = _Provider()
    texts = [f"text-{i}" for i in range(250)]
    result = await provider.create_embeddings_batch(texts, "text-embed-test")
    assert len(result) == 250
    pool = provider._pool
    assert len(pool.requests) == 3
    sizes = [len(r["json"]["input"]) for r in pool.requests]
    assert sizes == [100, 100, 50]
    assert all(isinstance(r["json"]["input"], list) for r in pool.requests)
    assert result[0] == [0.0, 1.0, 2.0]
    assert result[249] == [49.0, 1.0, 2.0]


@pytest.mark.asyncio
async def test_array_request_enforces_rate_limit_and_explicit_credentials():
    limiter = _AllowRateLimiter(allowed=True)
    provider = _Provider(rate_limiter=limiter)
    vectors = await provider.create_embeddings_batch(
        ["hello world", "second text"],
        "text-embedding-3-small",
        user_id="user-42",
        api_key_override="byok-secret",
        base_url_override="https://byok.example/v1",
        credentials_resolved=True,
    )
    assert len(vectors) == 2
    assert len(limiter.calls) == 1
    assert limiter.calls[0]["user_id"] == "user-42"
    assert limiter.calls[0]["cost"] == 1
    req = provider._pool.requests[0]
    assert req["headers"]["Authorization"] == "Bearer byok-secret"
    assert req["kw"]["sensitive_observability"] is True
    assert req["kw"]["bypass_circuit_breaker"] is True

    # Empty API key with explicit_credentials raises EmbeddingCredentialError.
    with pytest.raises(EmbeddingCredentialError):
        await provider.create_embeddings_batch(
            ["a", "b"],
            "text-embedding-3-small",
            api_key_override="   ",
            credentials_resolved=True,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 422])
async def test_array_unsupported_status_falls_back_to_per_text(status_code: int):
    class _FailingArrayPool:
        def __init__(self) -> None:
            self.calls = 0

        async def request(self, method: str, url: str, headers: dict, json_data: dict = None, **kw):
            payload = json_data if json_data is not None else kw.get("json", {})
            self.calls += 1
            if isinstance(payload.get("input"), list):
                raise NetworkError(f"HTTP {status_code}")
            return {"data": [{"index": 0, "embedding": [9.0]}]}

    pool = _FailingArrayPool()
    provider = _Provider(pool=pool)
    single_calls = 0

    async def fake_single(text, model, user_id, **kwargs):
        nonlocal single_calls
        single_calls += 1
        return [9.0]

    provider.create_embedding = fake_single
    result = await provider.create_embeddings_batch(["a", "b"], "m")
    assert result == [[9.0], [9.0]]
    assert pool.calls == 1
    assert single_calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [401, 403, 429, 500, 503])
async def test_array_non_fallback_on_auth_ratelimit_or_server_error(status_code: int):
    """401/403/429/5xx must NOT trigger a 100x per-text retry storm."""
    class _ErrorPool:
        def __init__(self) -> None:
            self.calls = 0

        async def request(self, method: str, url: str, headers: dict, json_data: dict = None, **kw):
            self.calls += 1
            raise NetworkError(f"HTTP {status_code}")

    pool = _ErrorPool()
    provider = _Provider(pool=pool)
    single_calls = 0

    async def forbid_single(*args, **kwargs):
        nonlocal single_calls
        single_calls += 1
        raise AssertionError("create_embedding fallback must not be called")

    provider.create_embedding = forbid_single

    with pytest.raises(NetworkError):
        await provider.create_embeddings_batch(["a", "b", "c"], "m")
    assert pool.calls == 1
    assert single_calls == 0

    # With explicit_credentials=True, 401/403 raises sanitized EmbeddingProviderError(authentication),
    # 429/5xx raises EmbeddingProviderError(provider_failure), still with zero fallback.
    pool.calls = 0
    with pytest.raises(EmbeddingProviderError) as exc_info:
        await provider.create_embeddings_batch(
            ["a", "b", "c"],
            "m",
            api_key_override="sk-byok",
            credentials_resolved=True,
        )
    assert exc_info.value.status_code == status_code
    expected_code = "authentication" if status_code in {401, 403} else "provider_failure"
    assert exc_info.value.code == expected_code
    assert pool.calls == 1
    assert single_calls == 0


class _DictCache:
    def __init__(self) -> None:
        self.store: dict[str, Any] = {}
        self.gets: list[str] = []
        self.sets: list[str] = []

    async def get_async(self, key: str) -> Any:
        self.gets.append(key)
        return self.store.get(key)

    async def set_async(self, key: str, value: Any) -> None:
        self.sets.append(key)
        self.store[key] = value


def _make_service(provider: AsyncOpenAIProvider, *, api_url: str | None = None) -> AsyncEmbeddingService:
    svc = object.__new__(AsyncEmbeddingService)
    svc.providers = {"openai": provider}
    svc.cache = _DictCache()
    provider_cfg = SimpleNamespace(name="openai", api_url=api_url)
    svc.config = SimpleNamespace(
        default_provider="openai",
        default_model="text-embedding-3-small",
        get_provider=lambda name: provider_cfg if name == "openai" else None,
    )
    return svc


@pytest.mark.asyncio
async def test_service_batch_byok_bypasses_shared_cache():
    provider = _Provider()
    svc = _make_service(provider)

    # Seed shared cache via server-configured batch.
    first = await svc.create_embeddings_batch(["alpha", "beta"], provider="openai")
    assert len(first) == 2
    assert len(svc.cache.sets) == 2
    assert len(provider._pool.requests) == 1

    # BYOK / explicit_credentials call must bypass shared cache both ways (no read, no write).
    gets_before = len(svc.cache.gets)
    sets_before = len(svc.cache.sets)
    byok = await svc.create_embeddings_batch(
        ["alpha", "beta"],
        provider="openai",
        api_key_override="sk-user-key",
        credentials_resolved=True,
    )
    assert len(byok) == 2
    assert len(provider._pool.requests) == 2
    assert len(svc.cache.gets) == gets_before
    assert len(svc.cache.sets) == sets_before


@pytest.mark.asyncio
async def test_service_batch_scopes_cache_by_base_url():
    provider_a = _Provider()
    svc = _make_service(provider_a, api_url="https://endpoint-a.example/v1")

    await svc.create_embeddings_batch(["shared-text"], provider="openai")
    assert len(provider_a._pool.requests) == 1
    assert len(svc.cache.sets) == 1

    # Changing configured api_url must NOT hit the entry cached for endpoint-a.
    svc.config = SimpleNamespace(
        default_provider="openai",
        default_model="text-embedding-3-small",
        get_provider=lambda name: SimpleNamespace(name="openai", api_url="https://endpoint-b.example/v1"),
    )
    await svc.create_embeddings_batch(["shared-text"], provider="openai")
    assert len(provider_a._pool.requests) == 2
    assert len(svc.cache.sets) == 2
    assert svc.cache.sets[0] != svc.cache.sets[1]


@pytest.mark.asyncio
async def test_service_batch_validates_runtime_vectors():
    class _NaNProvider(_Provider):
        async def create_embeddings_batch(self, texts, model, user_id=None, **kwargs):
            return [[float("nan"), 1.0] for _ in texts]

    svc = _make_service(_NaNProvider())
    with pytest.raises(EmbeddingProviderError) as exc_info:
        await svc.create_embeddings_batch(["alpha"], provider="openai")
    assert exc_info.value.code == "malformed_response"
    assert svc.cache.sets == []
