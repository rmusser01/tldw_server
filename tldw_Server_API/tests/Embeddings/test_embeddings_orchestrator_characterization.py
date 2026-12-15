import base64
import os
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.main import app


@pytest.fixture
def client():
    original_testing = os.environ.get("TESTING")
    original_overrides = dict(app.dependency_overrides)

    try:
        os.environ["TESTING"] = "true"

        async def override_user():
            return User(
                id=1,
                username="embedding-user",
                email="embedding-user@example.com",
                is_active=True,
                is_admin=False,
            )

        app.dependency_overrides[get_request_user] = override_user

        with TestClient(app) as test_client:
            csrf_token = f"test-csrf-{uuid.uuid4().hex}"
            test_client.cookies.set("csrf_token", csrf_token)
            test_client.headers["X-CSRF-Token"] = csrf_token
            test_client.headers["Authorization"] = "Bearer test-api-key"
            yield test_client
    finally:
        if original_testing is None:
            os.environ.pop("TESTING", None)
        else:
            os.environ["TESTING"] = original_testing

        app.dependency_overrides.clear()
        app.dependency_overrides.update(original_overrides)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_batch_full_cache_hit_skips_provider_and_preserves_order(monkeypatch):
    import tldw_Server_API.app.core.Embeddings.provider_runtime as emb_runtime

    async def provider_should_not_be_called(*args, **kwargs):
        raise AssertionError("provider should not be called on a full cache hit")

    cache_set = AsyncMock()
    monkeypatch.setattr(
        emb_runtime.embedding_cache,
        "get",
        AsyncMock(side_effect=[[1.0, 0.0], [0.0, 1.0]]),
    )
    monkeypatch.setattr(emb_runtime.embedding_cache, "set", cache_set)
    monkeypatch.setattr(
        emb_runtime,
        "create_embeddings_with_circuit_breaker",
        provider_should_not_be_called,
        raising=True,
    )

    result = await emb_runtime.create_embeddings_batch_async(
        ["a", "b"],
        provider="huggingface",
        model_id="sentence-transformers/all-MiniLM-L6-v2",
    )

    assert result == [[1.0, 0.0], [0.0, 1.0]]  # nosec B101
    assert cache_set.await_count == 0  # nosec B101


@pytest.mark.unit
@pytest.mark.asyncio
async def test_batch_partial_cache_hit_executes_only_misses_and_writes_float_vectors(monkeypatch):
    import tldw_Server_API.app.core.Embeddings.provider_runtime as emb_runtime

    async def fake_provider(texts, provider, model_id, config, metadata=None, dimensions=None):
        _ = (provider, model_id, config, metadata, dimensions)
        assert texts == ["miss"]  # nosec B101
        return [[0.25, 0.75]]

    cache_set = AsyncMock()
    monkeypatch.setattr(
        emb_runtime.embedding_cache,
        "get",
        AsyncMock(side_effect=[[1.0, 0.0], None]),
    )
    monkeypatch.setattr(emb_runtime.embedding_cache, "set", cache_set)
    monkeypatch.setattr(
        emb_runtime,
        "create_embeddings_with_circuit_breaker",
        fake_provider,
        raising=True,
    )

    result = await emb_runtime.create_embeddings_batch_async(
        ["hit", "miss"],
        provider="huggingface",
        model_id="sentence-transformers/all-MiniLM-L6-v2",
    )

    assert result == [[1.0, 0.0], [0.25, 0.75]]  # nosec B101
    cached_value = cache_set.await_args.args[1]
    assert cached_value == [0.25, 0.75]  # nosec B101
    assert all(isinstance(item, float) for item in cached_value)  # nosec B101


@pytest.mark.unit
def test_endpoint_base64_response_does_not_write_base64_to_cache(client, monkeypatch):
    import tldw_Server_API.app.core.Embeddings.provider_runtime as emb_runtime

    async def fake_provider(texts, provider, model_id, config, metadata=None, dimensions=None):
        _ = (provider, model_id, config, metadata, dimensions)
        assert texts == ["cache me"]  # nosec B101
        return [[0.25, 0.75]]

    cache_set = AsyncMock()
    monkeypatch.setattr(emb_runtime.embedding_cache, "get", AsyncMock(return_value=None))
    monkeypatch.setattr(emb_runtime.embedding_cache, "set", cache_set)
    monkeypatch.setattr(
        emb_runtime,
        "create_embeddings_with_circuit_breaker",
        fake_provider,
        raising=True,
    )

    response = client.post(
        "/api/v1/embeddings",
        headers={"x-provider": "huggingface"},
        json={
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "input": "cache me",
            "encoding_format": "base64",
            "dimensions": 2,
        },
    )

    assert response.status_code == 200  # nosec B101
    encoded = response.json()["data"][0]["embedding"]
    decoded = np.frombuffer(base64.b64decode(encoded), dtype=np.float32)
    assert decoded.tolist() == pytest.approx([0.25, 0.75])  # nosec B101
    cached_value = cache_set.await_args.args[1]
    assert cached_value == [0.25, 0.75]  # nosec B101
    assert all(isinstance(item, float) for item in cached_value)  # nosec B101


@pytest.mark.unit
def test_endpoint_dimension_adjustment_cache_write_order_is_characterized(client, monkeypatch):
    import tldw_Server_API.app.core.Embeddings.provider_runtime as emb_runtime

    async def fake_provider(texts, provider, model_id, config, metadata=None, dimensions=None):
        _ = (provider, model_id, config, metadata, dimensions)
        assert texts == ["cache me"]  # nosec B101
        return [[0.1, 0.2, 0.3, 0.4]]

    cache_set = AsyncMock()
    monkeypatch.setattr(emb_runtime.embedding_cache, "get", AsyncMock(return_value=None))
    monkeypatch.setattr(emb_runtime.embedding_cache, "set", cache_set)
    monkeypatch.setattr(
        emb_runtime,
        "create_embeddings_with_circuit_breaker",
        fake_provider,
        raising=True,
    )

    response = client.post(
        "/api/v1/embeddings",
        headers={"x-provider": "huggingface"},
        json={
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "input": "cache me",
            "dimensions": 2,
        },
    )

    assert response.status_code == 200  # nosec B101
    assert len(response.json()["data"][0]["embedding"]) == 2  # nosec B101
    cached_value = cache_set.await_args.args[1]
    # Compatibility behavior: the legacy path writes the pre-adjustment provider
    # vector before endpoint-level dimension postprocessing.
    assert len(cached_value) == 4  # nosec B101


@pytest.mark.unit
def test_endpoint_full_cache_hit_still_reserves_and_commits_rg_tokens(client, monkeypatch):
    import tldw_Server_API.app.core.Embeddings.provider_runtime as emb_runtime

    async def provider_should_not_be_called(*args, **kwargs):
        raise AssertionError("provider should not be called on a full cache hit")

    class FakePolicyLoader:
        def get_policy(self, policy_id):
            _ = policy_id
            return {"tokens": {"daily_cap": 1000, "per_min": 100}}

    class FakeGovernor:
        def __init__(self):
            self.reserve = AsyncMock(
                return_value=(SimpleNamespace(allowed=True, retry_after=None), "handle-1")
            )
            self.commit = AsyncMock()

    missing = object()
    governor = FakeGovernor()
    old_governor = app.state.rg_governor if hasattr(app.state, "rg_governor") else missing
    old_loader = app.state.rg_policy_loader if hasattr(app.state, "rg_policy_loader") else missing
    app.state.rg_governor = governor
    app.state.rg_policy_loader = FakePolicyLoader()

    try:
        monkeypatch.setattr(emb_runtime.embedding_cache, "get", AsyncMock(return_value=[0.25, 0.75]))
        monkeypatch.setattr(emb_runtime.embedding_cache, "set", AsyncMock())
        monkeypatch.setattr(
            emb_runtime,
            "create_embeddings_with_circuit_breaker",
            provider_should_not_be_called,
            raising=True,
        )

        response = client.post(
            "/api/v1/embeddings",
            headers={"x-provider": "huggingface"},
            json={
                "model": "sentence-transformers/all-MiniLM-L6-v2",
                "input": "cache me",
            },
        )
    finally:
        if old_governor is missing:
            delattr(app.state, "rg_governor")
        else:
            app.state.rg_governor = old_governor
        if old_loader is missing:
            delattr(app.state, "rg_policy_loader")
        else:
            app.state.rg_policy_loader = old_loader

    assert response.status_code == 200  # nosec B101
    governor.reserve.assert_awaited_once()
    governor.commit.assert_awaited_once()
    reserved_units = governor.reserve.await_args.args[0].categories["tokens"]["units"]
    assert governor.commit.await_args.args[0] == "handle-1"  # nosec B101
    committed_units = governor.commit.await_args.kwargs["actuals"]["tokens"]
    assert reserved_units > 0  # nosec B101
    assert committed_units > 0  # nosec B101


@pytest.mark.unit
def test_endpoint_vector_count_mismatch_maps_to_502(client, monkeypatch):
    import tldw_Server_API.app.core.Embeddings.provider_runtime as emb_runtime

    async def fake_provider(texts, provider, model_id, config, metadata=None, dimensions=None):
        _ = (texts, provider, model_id, config, metadata, dimensions)
        return [[0.25, 0.75]]

    cache_set = AsyncMock()
    monkeypatch.setattr(emb_runtime.embedding_cache, "get", AsyncMock(return_value=None))
    monkeypatch.setattr(emb_runtime.embedding_cache, "set", cache_set)
    monkeypatch.setattr(
        emb_runtime,
        "create_embeddings_with_circuit_breaker",
        fake_provider,
        raising=True,
    )

    response = client.post(
        "/api/v1/embeddings",
        headers={"x-provider": "huggingface"},
        json={
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "input": ["one", "two"],
        },
    )

    assert response.status_code == 502  # nosec B101
    cache_set.assert_not_awaited()
    assert "returned 1 embeddings" in response.json()["detail"]  # nosec B101
    assert "expected 2" in response.json()["detail"]  # nosec B101


# --- legacy-only counters on the orchestrator path (TASK-13950.223) ---------------------------------


@pytest.fixture
def admin_client(monkeypatch, admin_user):
    """An admin client, so one test can read /embeddings/metrics around its own POST."""
    monkeypatch.setenv("TESTING", "true")
    with TestClient(app) as test_client:
        csrf_token = f"test-csrf-{uuid.uuid4().hex}"
        test_client.cookies.set("csrf_token", csrf_token)
        test_client.headers["X-CSRF-Token"] = csrf_token
        test_client.headers["Authorization"] = "Bearer test-api-key"
        yield test_client


def _counter_value(client, detail: str, **labels: str) -> float:
    """Sum one /embeddings/metrics detail's samples that carry every given label."""
    response = client.get("/api/v1/embeddings/metrics")
    assert response.status_code == 200  # nosec B101
    return sum(
        sample["value"]
        for sample in response.json()["details"][detail]
        if sample["name"].endswith("_total") and all(sample.get(k) == v for k, v in labels.items())
    )


def _stub_tokenizer(monkeypatch):
    import tldw_Server_API.app.core.Embeddings.request_policy as emb_policy

    def tokens_to_texts(tokens, _model):
        rows = [tokens] if tokens and isinstance(tokens[0], int) else tokens
        return [" ".join(map(str, row)) for row in rows], sum(map(len, rows)), [len(row) for row in rows]

    monkeypatch.setattr(emb_policy, "tokens_to_texts", tokens_to_texts)
    monkeypatch.setattr(emb_policy, "count_tokens", lambda text, _model: len(str(text).split()))


def _openai_then_huggingface(monkeypatch, primary_error, fallback_error=None):
    """Primary openai raises ``primary_error``; the huggingface fallback raises ``fallback_error`` or answers.

    Returns the providers called.
    """
    import tldw_Server_API.app.core.Embeddings.provider_runtime as emb_runtime
    import tldw_Server_API.app.core.Embeddings.request_policy as emb_policy

    calls: list[str] = []

    async def provider(texts, provider, model_id, config, metadata=None, dimensions=None):
        _ = (model_id, config, metadata, dimensions)
        calls.append(provider)
        if provider == "openai":
            raise primary_error
        if fallback_error is not None:
            raise fallback_error
        return [[0.25, 0.75] for _ in texts]

    def policy_setting(name, default):
        return {"openai": ["openai", "huggingface"]} if name == "EMBEDDINGS_FALLBACK_CHAIN" else default

    _stub_tokenizer(monkeypatch)
    monkeypatch.setenv("USE_REAL_OPENAI_IN_TESTS", "1")
    monkeypatch.setattr(emb_policy, "_embedding_policy_setting", policy_setting)
    monkeypatch.setattr(emb_runtime.embedding_cache, "get", AsyncMock(return_value=None))
    monkeypatch.setattr(emb_runtime.embedding_cache, "set", AsyncMock())
    monkeypatch.setattr(emb_runtime, "create_embeddings_with_circuit_breaker", provider, raising=True)
    return calls


@pytest.mark.unit
@pytest.mark.parametrize(
    ("token_input", "mode"),
    [([101, 102, 103], "single"), ([[101, 102], [103]], "batch")],
    ids=("single", "batch"),
)
def test_orchestrator_counts_token_array_inputs(admin_client, monkeypatch, token_input, mode):
    _stub_tokenizer(monkeypatch)
    before = _counter_value(admin_client, "token_inputs", mode=mode)

    response = admin_client.post(
        "/api/v1/embeddings",
        json={"model": "text-embedding-3-small", "input": token_input},
    )

    assert response.status_code == 200  # nosec B101
    assert _counter_value(admin_client, "token_inputs", mode=mode) == before + 1  # nosec B101


@pytest.mark.unit
def test_orchestrator_counts_a_token_array_input_the_token_cap_refuses(admin_client, monkeypatch):
    """The input is counted before the RG token reservation, so a 429 still counts it."""
    from fastapi import HTTPException

    import tldw_Server_API.app.api.v1.utils.embeddings_requests as emb_requests

    async def refuse_tokens(**_kwargs):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

    _stub_tokenizer(monkeypatch)
    monkeypatch.setattr(emb_requests, "_reserve_embedding_rg_tokens", refuse_tokens, raising=True)
    before = _counter_value(admin_client, "token_inputs", mode="single")

    response = admin_client.post(
        "/api/v1/embeddings",
        json={"model": "text-embedding-3-small", "input": [101, 102]},
    )

    assert response.status_code == 429  # nosec B101
    assert _counter_value(admin_client, "token_inputs", mode="single") == before + 1  # nosec B101


@pytest.mark.unit
def test_orchestrator_counts_a_fallback_and_its_primary_failure(admin_client, monkeypatch):
    from fastapi import HTTPException

    calls = _openai_then_huggingface(monkeypatch, HTTPException(status_code=503, detail="openai down"))
    failure = {"provider": "openai", "model": "text-embedding-3-small", "reason": "http_503"}
    fallback = {"from_provider": "openai", "to_provider": "huggingface"}
    failures_before = _counter_value(admin_client, "provider_failures", **failure)
    fallbacks_before = _counter_value(admin_client, "fallbacks", **fallback)

    response = admin_client.post(
        "/api/v1/embeddings",
        json={"model": "text-embedding-3-small", "input": "fall back"},
    )

    assert response.status_code == 200  # nosec B101
    assert response.headers["X-Embeddings-Fallback-From"] == "openai"  # nosec B101
    assert calls == ["openai", "huggingface"]  # nosec B101
    assert _counter_value(admin_client, "provider_failures", **failure) == failures_before + 1  # nosec B101
    assert _counter_value(admin_client, "fallbacks", **fallback) == fallbacks_before + 1  # nosec B101


@pytest.mark.unit
def test_orchestrator_counts_a_failed_fallback(admin_client, monkeypatch):
    from fastapi import HTTPException

    calls = _openai_then_huggingface(
        monkeypatch,
        HTTPException(status_code=503, detail="openai down"),
        HTTPException(status_code=503, detail="huggingface down"),
    )
    failure = {"provider": "huggingface", "model": "sentence-transformers/all-MiniLM-L6-v2", "reason": "http_503"}
    failures_before = _counter_value(admin_client, "provider_failures", **failure)

    response = admin_client.post(
        "/api/v1/embeddings",
        json={"model": "text-embedding-3-small", "input": "both down"},
    )

    assert response.status_code == 503  # nosec B101
    assert calls == ["openai", "huggingface"]  # nosec B101
    assert _counter_value(admin_client, "provider_failures", **failure) == failures_before + 1  # nosec B101


@pytest.mark.unit
def test_orchestrator_counts_a_primary_failure_that_is_not_fallback_eligible(admin_client, monkeypatch):
    from tldw_Server_API.app.core.Embeddings.request_types import EmbeddingInputError

    calls = _openai_then_huggingface(
        monkeypatch,
        EmbeddingInputError("invalid_input_type", "Embedding provider rejected the input", provider="openai"),
    )
    failure = {"provider": "openai", "model": "text-embedding-3-small", "reason": "http_400"}
    failures_before = _counter_value(admin_client, "provider_failures", **failure)
    fallbacks_before = _counter_value(admin_client, "fallbacks")

    response = admin_client.post(
        "/api/v1/embeddings",
        json={"model": "text-embedding-3-small", "input": "no fall back"},
    )

    assert response.status_code == 400  # nosec B101
    assert calls == ["openai"]  # nosec B101
    assert _counter_value(admin_client, "provider_failures", **failure) == failures_before + 1  # nosec B101
    assert _counter_value(admin_client, "fallbacks") == fallbacks_before  # nosec B101


def _missing_credentials_error():
    from fastapi import HTTPException

    return HTTPException(
        status_code=503,
        detail={"error_code": "missing_provider_credentials", "message": "Embeddings provider requires an API key."},
    )


@pytest.mark.unit
def test_orchestrator_does_not_count_a_primary_credential_refusal(admin_client, monkeypatch):
    calls = _openai_then_huggingface(monkeypatch, _missing_credentials_error())
    before = _counter_value(admin_client, "provider_failures", provider="openai")

    response = admin_client.post(
        "/api/v1/embeddings",
        json={"model": "text-embedding-3-small", "input": "no key"},
    )

    assert response.status_code == 503  # nosec B101
    assert calls == ["openai"]  # nosec B101
    assert _counter_value(admin_client, "provider_failures", provider="openai") == before  # nosec B101


@pytest.mark.unit
def test_orchestrator_counts_a_fallback_skipped_for_credentials_but_not_its_failure(admin_client, monkeypatch):
    from fastapi import HTTPException

    calls = _openai_then_huggingface(
        monkeypatch,
        HTTPException(status_code=503, detail="openai down"),
        _missing_credentials_error(),
    )
    fallback = {"from_provider": "openai", "to_provider": "huggingface"}
    fallbacks_before = _counter_value(admin_client, "fallbacks", **fallback)
    failures_before = _counter_value(admin_client, "provider_failures", provider="huggingface")

    response = admin_client.post(
        "/api/v1/embeddings",
        json={"model": "text-embedding-3-small", "input": "fallback has no key"},
    )

    assert response.status_code == 503  # nosec B101
    assert calls == ["openai", "huggingface"]  # nosec B101
    assert _counter_value(admin_client, "fallbacks", **fallback) == fallbacks_before + 1  # nosec B101
    assert _counter_value(admin_client, "provider_failures", provider="huggingface") == failures_before  # nosec B101


@pytest.mark.unit
def test_orchestrator_logs_one_embeddings_usage_row(admin_client, monkeypatch):
    import tldw_Server_API.app.api.v1.utils.embeddings_requests as emb_requests

    usage_calls: list[dict] = []

    async def log_usage(**kwargs):
        usage_calls.append(kwargs)

    _openai_then_huggingface(monkeypatch, RuntimeError("unused"))
    monkeypatch.setattr(emb_requests, "log_llm_usage", log_usage)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Embeddings.provider_runtime.create_embeddings_with_circuit_breaker",
        _answer_with_vectors,
        raising=True,
    )

    response = admin_client.post(
        "/api/v1/embeddings",
        json={"model": "text-embedding-3-small", "input": "count me"},
    )

    assert response.status_code == 200  # nosec B101
    assert len(usage_calls) == 1  # nosec B101
    usage = response.json()["usage"]
    assert {k: usage_calls[0][k] for k in ("operation", "provider", "model", "status")} == {  # nosec B101
        "operation": "embeddings",
        "provider": "openai",
        "model": "text-embedding-3-small",
        "status": 200,
    }
    assert usage_calls[0]["prompt_tokens"] == usage["prompt_tokens"]  # nosec B101
    assert usage_calls[0]["total_tokens"] == usage["total_tokens"]  # nosec B101


async def _answer_with_vectors(texts, provider, model_id, config, metadata=None, dimensions=None):
    _ = (provider, model_id, config, metadata, dimensions)
    return [[0.25, 0.75] for _ in texts]


@pytest.mark.unit
def test_post_embeddings_fails_closed_when_the_override_store_is_unhealthy(admin_client, monkeypatch):
    """A store outage answers 503 credential_store_unavailable and no provider is called."""
    from tldw_Server_API.app.core.AuthNZ import llm_provider_overrides as overrides_module
    from tldw_Server_API.app.core.AuthNZ.llm_provider_overrides import LLMProviderOverride

    calls: list[str] = []

    async def provider(texts, provider, model_id, config, metadata=None, dimensions=None):
        calls.append(provider)
        return [[0.25, 0.75] for _ in texts]

    import tldw_Server_API.app.core.Embeddings.provider_runtime as emb_runtime

    original = overrides_module.get_llm_provider_overrides_snapshot()
    monkeypatch.setenv("USE_REAL_OPENAI_IN_TESTS", "1")
    monkeypatch.setattr(emb_runtime, "create_embeddings_with_circuit_breaker", provider, raising=True)
    overrides_module.set_llm_provider_overrides_cache_for_tests(
        {"openai": LLMProviderOverride(provider="openai", api_key="last-good-key")},
        healthy=False,
    )
    try:
        response = admin_client.post(
            "/api/v1/embeddings",
            headers={"x-provider": "openai"},
            json={"model": "text-embedding-3-small", "input": "store down"},
        )
    finally:
        overrides_module.set_llm_provider_overrides_cache_for_tests(original)

    assert response.status_code == 503  # nosec B101
    assert response.json()["detail"] == {  # nosec B101
        "error_code": "credential_store_unavailable",
        "message": "Provider credential storage is temporarily unavailable.",
    }
    assert calls == []  # nosec B101


@pytest.mark.unit
def test_orchestrator_metric_errors_do_not_abort_fallback_or_token_inputs(admin_client, monkeypatch):
    from fastapi import HTTPException

    import tldw_Server_API.app.api.v1.utils.embeddings_requests as emb_requests

    class BrokenCounter:
        def labels(self, **_kwargs):
            raise RuntimeError("prometheus registry unavailable")

    calls = _openai_then_huggingface(monkeypatch, HTTPException(status_code=503, detail="openai down"))
    monkeypatch.setattr(emb_requests, "embedding_fallbacks_total", BrokenCounter())
    monkeypatch.setattr(emb_requests, "embedding_provider_failures", BrokenCounter())
    monkeypatch.setattr(emb_requests, "embedding_token_inputs_total", BrokenCounter())

    response = admin_client.post(
        "/api/v1/embeddings",
        json={"model": "text-embedding-3-small", "input": [101, 102, 103]},
    )

    assert response.status_code == 200  # nosec B101
    assert response.headers["X-Embeddings-Fallback-From"] == "openai"  # nosec B101
    assert calls == ["openai", "huggingface"]  # nosec B101
