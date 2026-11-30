import os
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.main import app
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user


@pytest.fixture(autouse=True)
def _testing_env():
    previous_testing = os.environ.get("TESTING")
    os.environ["TESTING"] = "true"
    try:
        yield
    finally:
        if previous_testing is None:
            os.environ.pop("TESTING", None)
        else:
            os.environ["TESTING"] = previous_testing
        app.dependency_overrides.pop(get_request_user, None)


@pytest.fixture(autouse=True)
def _offline_tokenizer(monkeypatch):
    """/embeddings counts tokens before policy; a cold tiktoken cache would download."""

    class _Enc:
        def encode(self, text, *args, **kwargs):
            return list(range(len(str(text).split()) or 1))

    from tldw_Server_API.app.api.v1.endpoints.embeddings_v5_production_enhanced import get_tokenizer

    get_tokenizer.cache_clear()
    monkeypatch.setattr("tiktoken.encoding_for_model", lambda *a, **k: _Enc())
    yield
    get_tokenizer.cache_clear()


@pytest.fixture
def client():
    with TestClient(app) as c:
        c.cookies.set("csrf_token", "csrf")
        c.headers["X-CSRF-Token"] = "csrf"
        c.headers["Authorization"] = "Bearer test-api-key"
        yield c


def _override_user(admin=False):


    async def _f():
        from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
        return User(id=1, username="u", email="u@x", is_active=True, is_admin=admin)
    return _f


@pytest.mark.unit
@pytest.mark.parametrize("provider", ["mistral", "voyage", "mlx"])
def test_unsupported_provider_returns_400(client, provider):
    # Ensure admin bypass does not affect behavior (use non-admin)
    app.dependency_overrides[get_request_user] = _override_user(admin=False)
    r = client.post(
        "/api/v1/embeddings",
        headers={"x-provider": provider},
        json={"input": "hello", "model": f"{provider}-unsupported-embed"},
    )
    assert r.status_code == 400
    assert "not implemented" in r.json().get("detail", "").lower()


@pytest.mark.unit
def test_orchestrator_unsupported_provider_returns_400(client, monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_ORCHESTRATOR_ENABLED", "1")
    app.dependency_overrides[get_request_user] = _override_user(admin=False)
    r = client.post(
        "/api/v1/embeddings",
        headers={"x-provider": "voyage"},
        json={"input": "hello", "model": "voyage-orchestrator-embed"},
    )
    assert r.status_code == 400
    assert "not implemented" in r.json().get("detail", "").lower()


@pytest.mark.unit
def test_model_info_for_an_unimplemented_provider_is_a_400(client):
    app.dependency_overrides[get_request_user] = _override_user(admin=False)
    r = client.get("/api/v1/embeddings/models/voyage-3?provider=voyage")
    assert r.status_code == 400
    assert r.json()["detail"] == "Provider 'voyage' not implemented"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["mistral", "voyage"])
async def test_batch_function_refuses_an_unimplemented_provider(provider):
    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.endpoints.embeddings_v5_production_enhanced import (
        create_embeddings_batch_async,
    )

    with pytest.raises(HTTPException) as exc:
        await create_embeddings_batch_async(texts=["x"], provider=provider, model_id="m")
    assert exc.value.status_code == 400
    assert exc.value.detail == f"Provider '{provider}' not implemented"


@pytest.mark.unit
def test_create_collection_refuses_an_unimplemented_provider(client, monkeypatch):
    manager = MagicMock()
    manager.client.get_collection.side_effect = ValueError("missing")
    manager.client.create_collection.side_effect = AssertionError("collection must not be created")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Embeddings.ChromaDB_Library.ChromaDBManager", lambda *a, **k: manager
    )
    app.dependency_overrides[get_request_user] = _override_user(admin=False)
    r = client.post(
        "/api/v1/embeddings/collections",
        json={"name": "c", "embedding_model": "voyage-3", "provider": "voyage"},
    )
    assert r.status_code == 400
    assert r.json()["detail"] == "Provider 'voyage' not implemented"


@pytest.mark.unit
def test_unsupported_provider_is_classified_before_invalid_dimensions(client):
    app.dependency_overrides[get_request_user] = _override_user(admin=False)

    r = client.post(
        "/api/v1/embeddings",
        headers={"x-provider": "mistral"},
        json={"input": "hello", "model": "mistral-embed", "dimensions": 5000},
    )

    assert r.status_code == 400
    assert "not implemented" in r.json().get("detail", "").lower()


@pytest.mark.unit
def test_unknown_provider_is_classified_before_invalid_dimensions(client):
    app.dependency_overrides[get_request_user] = _override_user(admin=False)

    r = client.post(
        "/api/v1/embeddings",
        headers={"x-provider": "unknown-provider"},
        json={"input": "hello", "model": "some-embed", "dimensions": 5000},
    )

    assert r.status_code == 400
    assert "unknown provider" in r.json().get("detail", "").lower()


@pytest.mark.unit
def test_batch_unsupported_provider_is_classified_before_invalid_dimensions(client):
    app.dependency_overrides[get_request_user] = _override_user(admin=False)

    r = client.post(
        "/api/v1/embeddings/batch",
        json={
            "texts": ["hello"],
            "provider": "mistral",
            "model": "mistral-embed",
            "dimensions": 5000,
        },
    )

    assert r.status_code == 400
    assert "not implemented" in r.json().get("detail", "").lower()


@pytest.mark.unit
def test_batch_unknown_provider_is_classified_before_invalid_dimensions(client):
    app.dependency_overrides[get_request_user] = _override_user(admin=False)

    r = client.post(
        "/api/v1/embeddings/batch",
        json={
            "texts": ["hello"],
            "provider": "unknown-provider",
            "model": "some-embed",
            "dimensions": 5000,
        },
    )

    assert r.status_code == 400
    assert "unknown provider" in r.json().get("detail", "").lower()
