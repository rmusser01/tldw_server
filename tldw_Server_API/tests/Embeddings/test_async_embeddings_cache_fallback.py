import asyncio
import hashlib

import pytest

from tldw_Server_API.app.core.Embeddings import connection_pool
from tldw_Server_API.app.core.Embeddings.async_embeddings import AsyncEmbeddingService
from tldw_Server_API.app.core.Embeddings.simplified_config import (
    BatchingConfig,
    EmbeddingsConfig,
    ProviderConfig,
    SecurityConfig,
)
from tldw_Server_API.app.core.exceptions import EgressPolicyError, NetworkError, RetryExhaustedError


class DummyCache:
    def __init__(self) -> None:
        self.set_calls = []
        self.get_calls = []

    async def get_async(self, key: str):
        self.get_calls.append(key)
        return None

    async def set_async(self, key: str, value, ttl=None):
        self.set_calls.append((key, value, ttl))
        return True


class FailingProvider:
    async def create_embedding(self, text, model=None, user_id=None):
        raise RuntimeError("primary provider failure")


class SuccessProvider:
    async def create_embedding(self, text, model=None, user_id=None):
        return [0.1, 0.2]


@pytest.mark.asyncio
async def test_cache_key_uses_fallback_provider_model():
    config = EmbeddingsConfig(
        providers=[
            ProviderConfig(
                name="openai",
                api_key="sk-test",
                models=["openai-model"],
                fallback_provider="huggingface",
            ),
            ProviderConfig(
                name="huggingface",
                models=["hf-model"],
                fallback_model="hf-model",
            ),
        ],
        batching=BatchingConfig(enabled=False),
        security=SecurityConfig(enable_rate_limiting=False),
        default_provider="openai",
        default_model="openai-model",
    )

    service = AsyncEmbeddingService(config=config)
    service.providers = {
        "openai": FailingProvider(),
        "huggingface": SuccessProvider(),
    }
    service.cache = DummyCache()
    service.batcher.enabled = False

    text = "hello cache"
    result = await service.create_embedding(
        text=text,
        model="openai-model",
        provider="openai",
        use_batching=False,
    )

    assert result == [0.1, 0.2]

    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    expected_key = f"huggingface:hf-model:{text_hash}"
    assert service.cache.set_calls == [(expected_key, [0.1, 0.2], None)]


@pytest.fixture
def direct_service(monkeypatch):
    service = AsyncEmbeddingService(
        config=EmbeddingsConfig(
            providers=[
                ProviderConfig(
                    name="openai",
                    api_key="unit",
                    models=["source"],
                    fallback_provider="huggingface",
                    fallback_model="chosen",
                ),
                ProviderConfig(name="huggingface", models=["other", "chosen"]),
            ],
            default_provider="openai",
            default_model="source",
            batching=BatchingConfig(enabled=False),
        )
    )
    cache = DummyCache()
    service.cache = cache
    pools = {name: connection_pool.ConnectionPool(name) for name in service.providers}
    monkeypatch.setattr(service.pool_manager, "get_pool", pools.__getitem__)
    return service


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [NetworkError, RetryExhaustedError])
@pytest.mark.parametrize("use_batching", [False, True])
async def test_real_transport_uses_configured_fallback_once(direct_service, monkeypatch, error_type, use_batching):
    calls = []

    async def fetch(**kwargs):
        calls.append(kwargs["url"])
        if len(calls) == 1:
            raise error_type("primary transport failure")
        import httpx

        return httpx.Response(200, json=[[0.5, 0.25]])

    async def unexpected_batch(**kwargs):
        pytest.fail("service batching explicitly disabled")

    monkeypatch.setattr(connection_pool, "afetch", fetch)
    monkeypatch.setattr(direct_service.batcher, "enabled", True)
    monkeypatch.setattr(direct_service.batcher, "submit_request", unexpected_batch)
    vector = await direct_service.create_embedding("sample", use_batching=use_batching)
    assert len(calls) == 2 and calls[1].endswith("/chosen")
    assert vector == [0.5, 0.25]
    key = "huggingface:chosen:" + hashlib.sha256(b"sample").hexdigest()
    assert direct_service.cache.set_calls == [(key, vector, None)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        NetworkError("HTTP 401"),
        NetworkError("HTTP 403"),
        NetworkError("HTTP 429"),
        EgressPolicyError("refused"),
        asyncio.CancelledError(),
    ],
)
async def test_policy_rate_or_cancellation_never_changes_provider(direct_service, monkeypatch, failure):
    calls = []

    async def fetch(**kwargs):
        calls.append(kwargs["url"])
        raise failure

    monkeypatch.setattr(connection_pool, "afetch", fetch)
    with pytest.raises(type(failure)):
        await direct_service.create_embedding("sample", use_batching=False)
    assert len(calls) == 1
    assert not direct_service.cache.set_calls


@pytest.mark.asyncio
async def test_both_transports_fail_without_overwriting_primary_error(direct_service, monkeypatch):
    calls = []
    original = NetworkError("primary unavailable")

    async def fetch(**kwargs):
        calls.append(kwargs["url"])
        if len(calls) == 1:
            raise original
        raise RetryExhaustedError("fallback unavailable")

    monkeypatch.setattr(connection_pool, "afetch", fetch)
    with pytest.raises(NetworkError) as raised:
        await direct_service.create_embedding("sample", use_batching=False)
    assert raised.value is original
    assert len(calls) == 2
    assert not direct_service.cache.set_calls
