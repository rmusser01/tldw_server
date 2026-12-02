import pytest


class RecordingCache:
    def __init__(self) -> None:
        self.data: dict[str, object] = {}
        self.get_keys: list[str] = []
        self.set_keys: list[str] = []

    async def get(self, key: str) -> object | None:
        self.get_keys.append(key)
        return self.data.get(key)

    async def set(self, key: str, value: object) -> None:
        self.set_keys.append(key)
        self.data[key] = value


def test_local_api_backend_identity_strips_credentials_and_sensitive_params():
    import tldw_Server_API.app.core.Embeddings.provider_runtime as emb_runtime

    clean_url = "http://backend-one.example:8080/v1"
    credentialed_url = "http://alice:s3cret@backend-one.example:8080/v1?token=abc#fragment"

    clean_identity = emb_runtime._normalize_cache_backend_identity({"api_url": clean_url}, "local_api")
    credentialed_identity = emb_runtime._normalize_cache_backend_identity({"api_url": credentialed_url}, "local_api")

    assert clean_identity == "http://backend-one.example:8080/v1"
    assert credentialed_identity == clean_identity
    assert "alice" not in credentialed_identity
    assert "s3cret" not in credentialed_identity
    assert "token" not in credentialed_identity

    clean_cache_key = emb_runtime.get_cache_key("cache me", "local_api", "test-model", backend_identity=clean_identity)
    credentialed_cache_key = emb_runtime.get_cache_key("cache me", "local_api", "test-model", backend_identity=credentialed_identity)

    assert credentialed_cache_key == clean_cache_key


def test_local_api_backend_identity_preserves_nonsensitive_query_params():
    import tldw_Server_API.app.core.Embeddings.provider_runtime as emb_runtime

    url_tenant_a = "http://backend-one.example:8080/v1?tenant=a"
    url_tenant_b = "http://backend-one.example:8080/v1?tenant=b"
    url_no_query = "http://backend-one.example:8080/v1"

    identity_a = emb_runtime._normalize_cache_backend_identity({"api_url": url_tenant_a}, "local_api")
    identity_b = emb_runtime._normalize_cache_backend_identity({"api_url": url_tenant_b}, "local_api")
    identity_none = emb_runtime._normalize_cache_backend_identity({"api_url": url_no_query}, "local_api")

    # Non-sensitive query params produce distinct identities
    assert identity_a != identity_b
    assert identity_a != identity_none
    assert "tenant=a" in identity_a
    assert "tenant=b" in identity_b

    # Cache keys are therefore distinct
    key_a = emb_runtime.get_cache_key("cache me", "local_api", "test-model", backend_identity=identity_a)
    key_b = emb_runtime.get_cache_key("cache me", "local_api", "test-model", backend_identity=identity_b)
    assert key_a != key_b


def test_local_api_backend_identity_strips_sensitive_but_keeps_nonsensitive():
    import tldw_Server_API.app.core.Embeddings.provider_runtime as emb_runtime

    url_mixed = "http://backend.example:8080/v1?tenant=prod&token=secret123&region=us-east"

    identity = emb_runtime._normalize_cache_backend_identity({"api_url": url_mixed}, "local_api")

    assert "tenant=prod" in identity
    assert "region=us-east" in identity
    assert "token" not in identity
    assert "secret123" not in identity


def test_embedding_cache_key_secret_uses_test_fallback_when_hmac_key_missing(monkeypatch):
    import tldw_Server_API.app.core.Embeddings.provider_runtime as emb_runtime

    emb_runtime._embedding_cache_key_secret.cache_clear()

    def _raise_value_error() -> bytes:
        raise ValueError("missing hmac secret")

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.crypto_utils.derive_hmac_key", _raise_value_error)

    assert emb_runtime._embedding_cache_key_secret() == b"tldw_embeddings_cache_hmac_fallback"

    emb_runtime._embedding_cache_key_secret.cache_clear()


def test_embedding_cache_key_secret_raises_outside_tests(monkeypatch):
    import tldw_Server_API.app.core.Embeddings.provider_runtime as emb_runtime

    emb_runtime._embedding_cache_key_secret.cache_clear()

    def _raise_value_error() -> bytes:
        raise ValueError("missing hmac secret")

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.crypto_utils.derive_hmac_key", _raise_value_error)
    monkeypatch.setattr("tldw_Server_API.app.core.testing.is_test_context", lambda: False)

    with pytest.raises(ValueError, match="missing hmac secret"):
        emb_runtime._embedding_cache_key_secret()

    emb_runtime._embedding_cache_key_secret.cache_clear()


def test_embedding_cache_key_changes_when_secret_changes(monkeypatch):
    import tldw_Server_API.app.core.Embeddings.provider_runtime as emb_runtime

    emb_runtime._embedding_cache_key_secret.cache_clear()
    monkeypatch.setattr("tldw_Server_API.app.core.testing.is_test_context", lambda: False)

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.crypto_utils.derive_hmac_key", lambda: b"cache-secret-one")
    first = emb_runtime.get_cache_key("cache me", "local_api", "test-model", backend_identity="http://backend/v1")

    emb_runtime._embedding_cache_key_secret.cache_clear()
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.crypto_utils.derive_hmac_key", lambda: b"cache-secret-two")
    second = emb_runtime.get_cache_key("cache me", "local_api", "test-model", backend_identity="http://backend/v1")

    assert first != second
    assert len(first) == 64
    assert len(second) == 64

    emb_runtime._embedding_cache_key_secret.cache_clear()


@pytest.mark.asyncio
async def test_local_api_url_participates_in_cache_identity(monkeypatch):
    import tldw_Server_API.app.core.Embeddings.provider_runtime as emb_runtime

    cache = RecordingCache()
    api_urls: list[str | None] = []

    async def fake_create_embeddings_with_circuit_breaker(
        texts,
        provider,
        model_id,
        config,
        metadata=None,
        dimensions=None,
    ):
        _ = (texts, provider, model_id, metadata, dimensions)
        api_url = config["api_url"]
        api_urls.append(api_url)
        marker = 1.0 if api_url == "http://backend-one/v1" else 2.0
        return [[marker, marker]]

    monkeypatch.setattr(emb_runtime, "embedding_cache", cache)
    monkeypatch.setattr(emb_runtime, "create_embeddings_with_circuit_breaker", fake_create_embeddings_with_circuit_breaker)

    first = await emb_runtime.create_embeddings_batch_async(
        texts=["cache me"],
        provider="local_api",
        model_id="test-model",
        api_url="http://backend-one/v1",
    )
    second = await emb_runtime.create_embeddings_batch_async(
        texts=["cache me"],
        provider="local_api",
        model_id="test-model",
        api_url="http://backend-two/v1",
    )

    assert first == [[1.0, 1.0]]
    assert second == [[2.0, 2.0]]
    assert api_urls == ["http://backend-one/v1", "http://backend-two/v1"]
    assert len(cache.get_keys) == 2
    assert len(cache.set_keys) == 2
    assert cache.get_keys[0] != cache.get_keys[1]
    assert cache.set_keys[0] != cache.set_keys[1]
    assert cache.get_keys == cache.set_keys
