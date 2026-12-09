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

    from tldw_Server_API.app.core.Embeddings.request_policy import get_tokenizer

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
@pytest.mark.parametrize("provider", ["mistral", "voyage"])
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

    from tldw_Server_API.app.core.Embeddings.provider_runtime import create_embeddings_batch_async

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


# ---- admin denials (TASK-13950.221) --------------------------------------------------------------

DENIED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DENIED = {"error_code": "model_denied", "message": "The selected model is disabled by administrator policy."}
POLICY_CASES = {
    "model_denied": ({"denied_models": [DENIED_MODEL]}, DENIED),
    "provider_disabled": (
        {"is_enabled": False},
        {"error_code": "provider_disabled", "message": "The selected provider is disabled by administrator policy."},
    ),
    "model_not_allowed": (
        {"allowed_models": ["org/other-model"]},
        {"error_code": "model_not_allowed", "message": "The selected model is not allowed for this provider."},
    ),
}


def _set_huggingface_override(*, healthy: bool = True, **fields) -> None:
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
        LLMProviderOverride,
        set_llm_provider_overrides_cache_for_tests,
    )

    overrides = {"huggingface": LLMProviderOverride(provider="huggingface", **fields)} if fields else {}
    set_llm_provider_overrides_cache_for_tests(overrides, healthy=healthy)


@pytest.fixture
def engine_must_not_run(monkeypatch):
    import tldw_Server_API.app.core.Embeddings.engine_execution as engine_execution

    async def _engine(*_args, **_kwargs):
        raise AssertionError("denied model ran")

    monkeypatch.setattr(engine_execution, "run_engine_embeddings", _engine)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(POLICY_CASES))
async def test_batch_function_refuses_an_admin_denied_model(engine_must_not_run, case):
    from fastapi import HTTPException

    from tldw_Server_API.app.core.Embeddings import request_execution
    from tldw_Server_API.app.core.Embeddings.provider_runtime import create_embeddings_batch_async

    fields, expected = POLICY_CASES[case]
    _set_huggingface_override(**fields)

    with pytest.raises(HTTPException) as exc:
        await create_embeddings_batch_async(texts=["x"], provider="huggingface", model_id=DENIED_MODEL)
    assert (exc.value.status_code, exc.value.detail) == (403, expected)

    # POST /embeddings' resolver answers the same denial with the same status and detail.
    with pytest.raises(HTTPException) as resolver_exc:
        await request_execution._resolve_embeddings_byok("huggingface", None, None, model=DENIED_MODEL)
    assert (resolver_exc.value.status_code, resolver_exc.value.detail) == (403, expected)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_batch_function_fails_closed_when_the_override_store_is_unreadable(engine_must_not_run):
    from fastapi import HTTPException

    from tldw_Server_API.app.core.Embeddings.provider_runtime import create_embeddings_batch_async

    _set_huggingface_override(healthy=False)

    with pytest.raises(HTTPException) as exc:
        await create_embeddings_batch_async(texts=["x"], provider="huggingface", model_id=DENIED_MODEL)
    assert exc.value.status_code == 503
    assert exc.value.detail == {
        "error_code": "credential_store_unavailable",
        "message": "Provider credential storage is temporarily unavailable.",
    }


@pytest.mark.unit
def test_create_collection_refuses_an_admin_denied_model(client, monkeypatch, engine_must_not_run):
    manager = MagicMock()
    manager.client.get_collection.side_effect = ValueError("missing")
    manager.client.create_collection.side_effect = AssertionError("collection must not be created")
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Embeddings.ChromaDB_Library.ChromaDBManager", lambda *a, **k: manager
    )
    _set_huggingface_override(denied_models=[DENIED_MODEL])
    app.dependency_overrides[get_request_user] = _override_user(admin=False)
    r = client.post(
        "/api/v1/embeddings/collections",
        json={"name": "c", "embedding_model": DENIED_MODEL, "provider": "huggingface"},
    )
    assert r.status_code == 403
    assert r.json()["detail"] == DENIED
    manager.client.create_collection.assert_not_called()


def _fake_mlx_registry(calls):
    from tldw_Server_API.app.core.LLM_Calls.providers.mlx_provider import MLXEmbeddingsAdapter

    class FakeMLX(MLXEmbeddingsAdapter):
        def __init__(self):
            pass

        async def aembed(self, request):
            calls.append(request)
            texts = request["input"]
            return {"data": [{"index": i, "embedding": [0.5, 0.25, 0.125]} for i, _ in enumerate(texts)]}

    class FakeRegistry:
        def get_adapter(self, name):
            assert name == "mlx"
            return FakeMLX()

    return FakeRegistry()


@pytest.mark.unit
def test_mlx_is_served_on_post_embeddings(client, monkeypatch):
    calls = []
    monkeypatch.setattr(
        "tldw_Server_API.app.core.LLM_Calls.embeddings_adapter_registry.get_embeddings_registry",
        lambda: _fake_mlx_registry(calls),
    )
    app.dependency_overrides[get_request_user] = _override_user(admin=False)
    r = client.post(
        "/api/v1/embeddings",
        headers={"x-provider": "mlx"},
        json={"input": ["hello", "world"], "model": "mlx-community/test-embed"},
    )
    assert r.status_code == 200, r.text
    assert len(r.json()["data"]) == 2
    assert len(calls) == 1


@pytest.mark.unit
def test_mlx_is_served_on_the_batch_route(client, monkeypatch):
    calls = []
    monkeypatch.setattr(
        "tldw_Server_API.app.core.LLM_Calls.embeddings_adapter_registry.get_embeddings_registry",
        lambda: _fake_mlx_registry(calls),
    )
    app.dependency_overrides[get_request_user] = _override_user(admin=False)
    r = client.post(
        "/api/v1/embeddings/batch",
        json={"texts": ["batch one", "batch two"], "provider": "mlx", "model": "mlx-community/test-embed"},
    )
    assert r.status_code == 200, r.text
    assert len(r.json()["embeddings"]) == 2
    assert len(calls) == 1


@pytest.mark.unit
def test_mlx_unloaded_model_returns_400_on_embeddings_and_batch_routes(client, monkeypatch):
    """Unloaded real MLXSessionRegistry raises ChatBadRequestError; routes must map it cleanly (never 500)."""
    from tldw_Server_API.app.core.LLM_Calls.providers import mlx_provider as mp

    unloaded_registry = mp.MLXSessionRegistry()
    monkeypatch.setattr(mp, "get_mlx_registry", lambda: unloaded_registry)
    adapter = mp.MLXEmbeddingsAdapter()

    class _Registry:
        def get_adapter(self, name):
            assert name == "mlx"
            return adapter

    monkeypatch.setattr(
        "tldw_Server_API.app.core.LLM_Calls.embeddings_adapter_registry.get_embeddings_registry",
        lambda: _Registry(),
    )
    app.dependency_overrides[get_request_user] = _override_user(admin=False)

    single = client.post(
        "/api/v1/embeddings",
        headers={"x-provider": "mlx"},
        json={"input": ["unloaded mlx single"], "model": "mlx-community/unloaded-embed"},
    )
    assert single.status_code == 400, single.text
    assert single.json()["detail"] == "MLX embeddings request rejected"

    batch = client.post(
        "/api/v1/embeddings/batch",
        json={
            "texts": ["unloaded mlx batch"],
            "provider": "mlx",
            "model": "mlx-community/unloaded-embed",
        },
    )
    assert batch.status_code == 400, batch.text
    assert batch.json()["detail"] == "MLX embeddings request rejected"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("case", "error_factory", "expected_status"),
    [
        ("bad_request", lambda secret: ("ChatBadRequestError", {"provider": "mlx", "message": secret}), 400),
        ("rate_limit", lambda secret: ("ChatRateLimitError", {"provider": "mlx", "message": secret}), 429),
        ("provider_502", lambda secret: ("ChatProviderError", {"provider": "mlx", "message": secret}), 502),
        (
            "provider_503",
            lambda secret: ("ChatProviderError", {"provider": "mlx", "message": secret, "status_code": 503}),
            503,
        ),
        ("config_503", lambda secret: ("ChatConfigurationError", {"provider": "mlx", "message": secret}), 503),
    ],
)
def test_mlx_adapter_chat_api_errors_map_to_clean_http_status(
    client,
    monkeypatch,
    case,
    error_factory,
    expected_status,
):
    from tldw_Server_API.app.core import exceptions as core_exceptions
    from tldw_Server_API.app.core.LLM_Calls.providers.mlx_provider import MLXEmbeddingsAdapter

    secret = f"private-mlx-detail-{case}"
    exc_name, exc_kwargs = error_factory(secret)
    exc_cls = getattr(core_exceptions, exc_name)

    class FailingMLX(MLXEmbeddingsAdapter):
        def __init__(self):
            pass

        async def aembed(self, request):
            raise exc_cls(**exc_kwargs)

    class _Registry:
        def get_adapter(self, name):
            assert name == "mlx"
            return FailingMLX()

    monkeypatch.setattr(
        "tldw_Server_API.app.core.LLM_Calls.embeddings_adapter_registry.get_embeddings_registry",
        lambda: _Registry(),
    )
    app.dependency_overrides[get_request_user] = _override_user(admin=False)

    single = client.post(
        "/api/v1/embeddings",
        headers={"x-provider": "mlx"},
        json={"input": [f"mlx failure single {case}"], "model": f"mlx-community/fail-{case}"},
    )
    assert single.status_code == expected_status, single.text
    assert secret not in single.text

    batch = client.post(
        "/api/v1/embeddings/batch",
        json={
            "texts": [f"mlx failure batch {case}"],
            "provider": "mlx",
            "model": f"mlx-community/fail-{case}",
        },
    )
    assert batch.status_code == expected_status, batch.text
    assert secret not in batch.text
