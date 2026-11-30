"""Embeddings adapters: registry on ProviderRegistryBase, async ``aembed``, HTTP providers (TASK-13950.28 PR B).

No test makes a provider call: ``core.http_client.afetch`` is stubbed by string target, and the
endpoint module is only read, never patched.
"""

from __future__ import annotations

import asyncio
import threading
import types
import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.exceptions import ChatBadRequestError, EgressPolicyError, NetworkError
from tldw_Server_API.app.core.Infrastructure import provider_registry
from tldw_Server_API.app.core.Infrastructure.circuit_breaker import registry as breaker_registry
from tldw_Server_API.app.core.Infrastructure.provider_registry import ProviderRegistryBase
from tldw_Server_API.app.core.LLM_Calls.embeddings_adapter_registry import (
    EmbeddingsProviderRegistry,
)
from tldw_Server_API.app.core.LLM_Calls.providers.base import (
    EmbeddingsAdapterUnavailableError,
    EmbeddingsProvider,
    EmbeddingsUpstreamError,
)
from tldw_Server_API.app.core.LLM_Calls.providers.cohere_embeddings_adapter import (
    CohereEmbeddingsAdapter,
)
from tldw_Server_API.app.core.LLM_Calls.providers.google_embeddings_adapter import (
    GoogleEmbeddingsAdapter,
)
from tldw_Server_API.app.core.LLM_Calls.providers.huggingface_embeddings_adapter import (
    HuggingFaceEmbeddingsAdapter,
)
from tldw_Server_API.app.core.LLM_Calls.providers.mlx_provider import MLXEmbeddingsAdapter

pytestmark = pytest.mark.unit

AFETCH = "tldw_Server_API.app.core.http_client.afetch"
REGISTRY_GETTER = "tldw_Server_API.app.core.LLM_Calls.embeddings_adapter_registry.get_embeddings_registry"
SECRET_BODY = "upstream-secret-body /private/path"


class _Response:
    def __init__(self, payload: Any = None, status_code: int = 200) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = SECRET_BODY
        self.closed = False

    def json(self) -> Any:
        return self._payload

    async def aclose(self) -> None:
        self.closed = True


def _stub_afetch(monkeypatch, response: Any = None, *, error: BaseException | None = None) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    async def fake(**kwargs: Any) -> Any:
        calls.append(kwargs)
        if error is not None:
            raise error
        return response

    monkeypatch.setattr(AFETCH, fake)
    return calls


def _request(**over: Any) -> dict[str, Any]:
    session = object()

    async def factory() -> object:
        return session

    request = {
        "input": ["alpha", "beta"],
        "model": "text-embedding-004",
        "api_key": "test-key",
        "base_url": None,
        "timeout": 30,
        "http_client": factory,
        "session": session,
    }
    request.update(over)
    return request


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


# --- registry -------------------------------------------------------------------------------------


class _Fake(EmbeddingsProvider):
    def capabilities(self) -> dict[str, Any]:
        return {"fake": True}

    def embed(self, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        return {"data": []}


def test_registry_is_backed_by_provider_registry_base():
    reg = EmbeddingsProviderRegistry()
    assert isinstance(reg._base, ProviderRegistryBase)
    assert {"openai", "huggingface", "google", "mlx", "cohere"} <= set(reg._base.list_providers())


def test_registry_rejects_a_non_embeddings_class():
    class NotAnAdapter:
        pass

    reg = EmbeddingsProviderRegistry()
    reg.register_adapter("odd", NotAnAdapter)
    assert reg.has_adapter("odd")
    assert reg.get_adapter("odd") is None


def test_registry_names_are_case_insensitive_and_keep_underscores():
    reg = EmbeddingsProviderRegistry()
    reg.register_adapter("Local_API", _Fake)
    adapter = reg.get_adapter("local_api")
    assert isinstance(adapter, _Fake)
    assert reg.get_adapter("LOCAL_API") is adapter
    assert reg.has_adapter("Local_Api")
    assert not reg.has_adapter("local-api")
    assert reg.get_adapter("GOOGLE") is reg.get_adapter("google")


def test_registry_retries_a_failed_init_after_the_window(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(provider_registry, "time", types.SimpleNamespace(time=lambda: clock[0]))
    attempts: list[int] = []

    class Flaky(_Fake):
        def __init__(self) -> None:
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("first init fails")

    reg = EmbeddingsProviderRegistry()
    reg.register_adapter("flaky", Flaky)
    assert reg.get_adapter("flaky") is None
    clock[0] += 0.5
    assert reg.get_adapter("flaky") is None
    assert len(attempts) == 1
    clock[0] += 1.0
    assert isinstance(reg.get_adapter("flaky"), Flaky)
    assert len(attempts) == 2


def test_registry_lists_cohere_capabilities():
    caps = EmbeddingsProviderRegistry().get_all_capabilities()
    assert "cohere" in caps and "google" in caps


# --- aembed over afetch ---------------------------------------------------------------------------

_GOOGLE_OK = {"embeddings": [{"values": [0.1, 0.2]}, {"values": [0.3, 0.4]}]}
_HF_OK = [[0.1, 0.2], [0.3, 0.4]]
_COHERE_OK = {"embeddings": [[0.1, 0.2], [0.3, 0.4]]}

_CASES = {
    "google": (
        GoogleEmbeddingsAdapter,
        _GOOGLE_OK,
        {"base_url": None},
        "https://generativelanguage.googleapis.com/v1beta/models/text-embedding-004:batchEmbedContents",
        {"Content-Type": "application/json", "x-goog-api-key": "test-key"},
        {
            "requests": [
                {"model": "models/text-embedding-004", "content": {"parts": [{"text": "alpha"}]}},
                {"model": "models/text-embedding-004", "content": {"parts": [{"text": "beta"}]}},
            ]
        },
    ),
    "huggingface": (
        HuggingFaceEmbeddingsAdapter,
        _HF_OK,
        {"base_url": "https://hf.example/models/", "model": "org/model"},
        "https://hf.example/models/org/model",
        {"Authorization": "Bearer test-key", "Content-Type": "application/json"},
        {"inputs": ["alpha", "beta"], "options": {"wait_for_model": True}},
    ),
    "cohere": (
        CohereEmbeddingsAdapter,
        _COHERE_OK,
        {"base_url": "https://ignored.example", "model": "embed-english-v3.0"},
        "https://api.cohere.com/v1/embed",
        {"Authorization": "Bearer test-key", "Content-Type": "application/json"},
        {"model": "embed-english-v3.0", "texts": ["alpha", "beta"], "input_type": "search_document"},
    ),
}


@pytest.mark.parametrize("provider", sorted(_CASES))
def test_aembed_goes_through_afetch(monkeypatch, provider):
    cls, reply, over, url, headers, payload = _CASES[provider]
    response = _Response(reply)
    calls = _stub_afetch(monkeypatch, response)
    create_client = MagicMock(side_effect=AssertionError("create_client must not be used"))
    for target in (
        "tldw_Server_API.app.core.http_client.create_client",
        "tldw_Server_API.app.core.LLM_Calls.providers.google_embeddings_adapter.create_client",
        "tldw_Server_API.app.core.LLM_Calls.providers.huggingface_embeddings_adapter.create_client",
    ):
        monkeypatch.setattr(target, create_client)
    request = _request(**over)

    result = _run(cls().aembed(request))

    assert len(calls) == 1
    call = calls[0]
    assert call["method"] == "POST"
    assert call["url"] == url
    assert call["headers"] == headers
    assert call["json"] == payload
    assert call["timeout"] == 30
    assert call["retry"].attempts == 1
    assert call["client"] is request["session"]
    assert [row["index"] for row in result["data"]] == [0, 1]
    assert [row["embedding"] for row in result["data"]] == [[0.1, 0.2], [0.3, 0.4]]
    assert response.closed
    create_client.assert_not_called()


@pytest.mark.parametrize("provider", sorted(_CASES))
@pytest.mark.parametrize("error", [EgressPolicyError("blocked"), NetworkError("down")], ids=["EgressPolicyError", "NetworkError"])
def test_aembed_lets_transport_errors_through(monkeypatch, provider, error):
    cls, _reply, over, *_ = _CASES[provider]
    _stub_afetch(monkeypatch, error=error)
    with pytest.raises(type(error)) as caught:
        _run(cls().aembed(_request(**over)))
    assert caught.value is error


# --- Google ---------------------------------------------------------------------------------------


def test_google_sync_and_async_send_the_same_batch_body(monkeypatch):
    sent: list[dict[str, Any]] = []

    class _Client:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, headers=None, json=None, **_kw):
            sent.append(json)
            return types.SimpleNamespace(
                status_code=200,
                raise_for_status=lambda: None,
                json=lambda: _GOOGLE_OK,
            )

    monkeypatch.setattr(
        "tldw_Server_API.app.core.LLM_Calls.providers.google_embeddings_adapter.create_client",
        lambda **_kw: _Client(),
    )
    from tldw_Server_API.app.core.AuthNZ.byok_config import runtime_base_url_override_provenance

    adapter = GoogleEmbeddingsAdapter()
    adapter.embed(
        {
            "base_url": "https://google.example/v1beta",
            "_runtime_base_url_override": runtime_base_url_override_provenance(),
            "input": ["alpha", "beta"],
            "model": "text-embedding-004",
            "api_key": "test-key",
            "credentials_resolved": True,
            "_require_native_http": True,
        }
    )
    calls = _stub_afetch(monkeypatch, _Response(_GOOGLE_OK))
    _run(adapter.aembed(_request()))

    assert len(sent) == 1 and len(calls) == 1
    assert sent[0] == calls[0]["json"]


@pytest.mark.parametrize("status_code", [400, 401, 429, 503])
def test_google_aembed_maps_status_without_upstream_text(monkeypatch, status_code):
    _stub_afetch(monkeypatch, _Response({}, status_code))
    with pytest.raises(EmbeddingsUpstreamError) as caught:
        _run(GoogleEmbeddingsAdapter().aembed(_request()))
    exc = caught.value
    assert exc.status_code == status_code
    assert exc.message == "Google embeddings error"
    assert SECRET_BODY not in str(exc)


@pytest.mark.parametrize(
    ("case", "reply", "ok"),
    [
        ("count", {"embeddings": [{"values": [0.1]}]}, False),
        ("non_list", {"embeddings": [{"values": "abc"}, {"values": [0.2]}]}, False),
        ("not_a_dict", [1, 2], False),
        ("dict_values_ok", {"embeddings": [{"embedding": {"values": [0.1]}}, {"values": [0.2]}]}, True),
    ],
)
def test_google_aembed_rejects_bad_vectors(monkeypatch, case, reply, ok):
    _stub_afetch(monkeypatch, _Response(reply))
    if ok:
        result = _run(GoogleEmbeddingsAdapter().aembed(_request()))
        assert [r["embedding"] for r in result["data"]] == [[0.1], [0.2]]
        return
    with pytest.raises(EmbeddingsUpstreamError) as caught:
        _run(GoogleEmbeddingsAdapter().aembed(_request()))
    assert (caught.value.status_code, caught.value.message) == (502, "Invalid Google embeddings response format")


def test_google_aembed_key_and_model_errors(monkeypatch):
    calls = _stub_afetch(monkeypatch, _Response(_GOOGLE_OK))
    monkeypatch.setattr("tldw_Server_API.app.core.config.settings", {})
    with pytest.raises(EmbeddingsUpstreamError) as no_key:
        _run(GoogleEmbeddingsAdapter().aembed(_request(api_key=None)))
    assert (no_key.value.status_code, no_key.value.message) == (503, "Google API key not configured")
    with pytest.raises(EmbeddingsUpstreamError) as bad_model:
        _run(GoogleEmbeddingsAdapter().aembed(_request(model="../etc/passwd")))
    assert (bad_model.value.status_code, bad_model.value.message) == (400, "Invalid Google embedding model identifier")
    assert not calls


# --- Hugging Face and Cohere ----------------------------------------------------------------------

_HF_REQ = {"base_url": "https://hf.example/models", "model": "org/model"}


@pytest.mark.parametrize(
    ("case", "reply", "inputs", "expected"),
    [
        ("list_of_lists", [[1.0], [2.0]], ["a", "b"], [[1.0], [2.0]]),
        ("flat_single", [1.0, 2.0], ["a"], [[1.0, 2.0]]),
        ("data_rows", {"data": [{"embedding": [1.0]}, {"embedding": [2.0]}]}, ["a", "b"], [[1.0], [2.0]]),
        ("embeddings_key", {"embeddings": [[1.0], [2.0]]}, ["a", "b"], [[1.0], [2.0]]),
        ("count_mismatch", [[1.0]], ["a", "b"], None),
        ("empty_vector", [[1.0], []], ["a", "b"], None),
        ("not_a_list", "oops", ["a"], None),
        ("data_row_not_dict", {"data": [3, 4]}, ["a", "b"], None),
    ],
)
def test_huggingface_aembed_shapes(monkeypatch, case, reply, inputs, expected):
    _stub_afetch(monkeypatch, _Response(reply))
    coro = HuggingFaceEmbeddingsAdapter().aembed(_request(input=inputs, **_HF_REQ))
    if expected is None:
        with pytest.raises(EmbeddingsUpstreamError) as caught:
            _run(coro)
        assert (caught.value.status_code, caught.value.message) == (
            502,
            "Invalid Hugging Face embeddings response format",
        )
        return
    assert [r["embedding"] for r in _run(coro)["data"]] == expected


def test_huggingface_aembed_errors(monkeypatch):
    calls = _stub_afetch(monkeypatch, _Response(_HF_OK, 500))
    adapter = HuggingFaceEmbeddingsAdapter()
    with pytest.raises(EmbeddingsUpstreamError) as no_key:
        _run(adapter.aembed(_request(api_key=" ", **_HF_REQ)))
    assert (no_key.value.status_code, no_key.value.message) == (503, "Hugging Face API key not configured")
    with pytest.raises(EmbeddingsUpstreamError) as bad_model:
        _run(adapter.aembed(_request(**{**_HF_REQ, "model": "a//b"})))
    assert (bad_model.value.status_code, bad_model.value.message) == (
        400,
        "Invalid Hugging Face embedding model identifier",
    )
    assert not calls
    with pytest.raises(EmbeddingsUpstreamError) as upstream:
        _run(adapter.aembed(_request(**_HF_REQ)))
    assert (upstream.value.status_code, upstream.value.message) == (500, "Hugging Face embeddings error")
    with pytest.raises(EmbeddingsAdapterUnavailableError):
        _run(adapter.aembed(_request(base_url=None)))


@pytest.mark.parametrize(
    ("case", "reply", "expected"),
    [
        ("list", {"embeddings": [[1.0], [2.0]]}, [[1.0], [2.0]]),
        ("float_dict", {"embeddings": {"float": [[1.0], [2.0]]}}, [[1.0], [2.0]]),
        ("missing", {"other": 1}, None),
        ("empty", {"embeddings": []}, None),
        ("not_a_dict", [[1.0]], None),
    ],
)
def test_cohere_aembed_shapes(monkeypatch, case, reply, expected):
    _stub_afetch(monkeypatch, _Response(reply))
    coro = CohereEmbeddingsAdapter().aembed(_request(model="embed-english-v3.0"))
    if expected is None:
        with pytest.raises(EmbeddingsUpstreamError) as caught:
            _run(coro)
        assert (caught.value.status_code, caught.value.message) == (502, "Invalid Cohere response format")
        return
    assert [r["embedding"] for r in _run(coro)["data"]] == expected


def test_cohere_has_no_sync_path_and_a_missing_key_is_a_503(monkeypatch):
    adapter = CohereEmbeddingsAdapter()
    assert adapter.supports_sync_embed is False
    with pytest.raises(EmbeddingsAdapterUnavailableError):
        adapter.embed({"input": ["a"], "model": "m"})
    _stub_afetch(monkeypatch, _Response(_COHERE_OK))
    monkeypatch.setattr("tldw_Server_API.app.core.config.settings", {})
    with pytest.raises(EmbeddingsUpstreamError) as caught:
        _run(adapter.aembed(_request(api_key=None)))
    assert (caught.value.status_code, caught.value.message) == (503, "Cohere API key not configured")


# --- MLX ------------------------------------------------------------------------------------------


def _mlx(embed):
    class _Adapter(MLXEmbeddingsAdapter):
        def __init__(self) -> None:
            pass

    _Adapter.embed = lambda self, request, *, timeout=None: embed(request)
    return _Adapter()


def _raise(exc: BaseException):
    def inner(_request):
        raise exc

    return inner


@pytest.mark.parametrize(
    ("case", "embed", "message"),
    [
        ("runtime", _raise(RuntimeError(f"mlx exploded {SECRET_BODY}")), "MLX embeddings error"),
        ("empty", lambda _r: {"data": []}, "MLX embeddings returned empty data"),
        ("non_dict", lambda _r: [1, 2], "MLX embeddings returned empty data"),
        ("non_dict_row", lambda _r: {"data": [7]}, "MLX embeddings error"),
    ],
)
def test_mlx_aembed_is_sanitized(case, embed, message):
    with pytest.raises(EmbeddingsUpstreamError) as caught:
        _run(_mlx(embed).aembed({"input": ["a"]}))
    exc = caught.value
    assert (exc.status_code, exc.message) == (502, message)
    assert SECRET_BODY not in str(exc)
    assert exc.__context__ is None and exc.__cause__ is None


def test_mlx_aembed_bad_request_propagates_and_rows_keep_every_text():
    bad = ChatBadRequestError(provider="mlx", message="no embeddings")
    with pytest.raises(ChatBadRequestError):
        _run(_mlx(_raise(bad)).aembed({"input": ["a"]}))
    rows = _run(
        _mlx(lambda _r: {"data": [{"embedding": [1.0]}, {"index": 9}], "model": "m"}).aembed({"input": ["a", "b"]})
    )["data"]
    assert rows == [{"index": 0, "embedding": [1.0]}, {"index": 1, "embedding": []}]


def test_default_aembed_runs_embed_off_the_loop():
    seen: list[Any] = []
    threads: list[Any] = []

    class _Sync(_Fake):
        def embed(self, request, *, timeout=None):
            seen.append(request)
            threads.append(threading.current_thread())
            return {"data": [{"index": 0, "embedding": [1.0]}]}

    request = {"input": ["a"]}
    assert _run(_Sync().aembed(request))["data"][0]["embedding"] == [1.0]
    assert seen == [request]
    assert threads[0] is not threading.current_thread()


# --- endpoint: breaker accounting, missing adapter, flag ------------------------------------------


@pytest.fixture
def endpoint(monkeypatch):
    import tldw_Server_API.app.api.v1.endpoints.embeddings_v5_production_enhanced as mod

    pool = mod.connection_manager
    monkeypatch.setattr(pool, "get_session", AsyncMock(return_value=object()))
    breaker_registry.reset("embeddings_google")
    try:
        yield mod
    finally:
        breaker_registry.reset("embeddings_google")


def _google(mod, texts=("a",)):
    return mod.create_embeddings_with_circuit_breaker(
        list(texts),
        provider="google",
        model_id="text-embedding-004",
        config={"api_key": "test-key", "model_name_or_path": "text-embedding-004"},
    )


def test_a_missing_adapter_is_a_503(monkeypatch, endpoint):
    monkeypatch.setattr(REGISTRY_GETTER, lambda: types.SimpleNamespace(get_adapter=lambda _name: None))
    with pytest.raises(HTTPException) as caught:
        _run(_google(endpoint))
    assert caught.value.status_code == 503
    assert caught.value.detail == "GOOGLE embeddings adapter unavailable"


def test_network_errors_still_open_the_google_breaker(monkeypatch, endpoint):
    calls = _stub_afetch(monkeypatch, error=NetworkError("down"))
    for _ in range(5):
        with pytest.raises(NetworkError):
            _run(_google(endpoint))
    assert len(calls) == 5
    with pytest.raises(HTTPException) as caught:
        _run(_google(endpoint))
    assert caught.value.status_code == 503
    assert caught.value.detail.startswith("Service temporarily unavailable")
    assert len(calls) == 5


def test_malformed_vectors_still_count_as_a_breaker_success(monkeypatch, endpoint):
    breaker = endpoint.get_or_create_circuit_breaker("google")
    _stub_afetch(monkeypatch, error=NetworkError("down"))
    with pytest.raises(NetworkError):
        _run(_google(endpoint))
    assert breaker.get_status()["failure_count"] == 1
    _stub_afetch(monkeypatch, _Response({"embeddings": [{"values": ["x", "y"]}]}))
    with pytest.raises(HTTPException) as caught:
        _run(_google(endpoint))
    assert caught.value.status_code == 502
    assert caught.value.detail == "Embedding provider returned invalid embedding vectors"
    assert breaker.get_status()["failure_count"] == 0


def test_upstream_error_becomes_an_http_exception_without_a_private_context(monkeypatch, endpoint):
    _stub_afetch(monkeypatch, _Response({}, 429))
    with pytest.raises(HTTPException) as caught:
        _run(_google(endpoint))
    assert (caught.value.status_code, caught.value.detail) == (429, "Google embeddings error")
    assert caught.value.__context__ is None


@pytest.fixture
def _token_counter(monkeypatch):
    class _Enc:
        def encode(self, text, *args, **kwargs):
            return list(range(len(str(text).split()) or 1))

    from tldw_Server_API.app.api.v1.endpoints.embeddings_v5_production_enhanced import get_tokenizer

    get_tokenizer.cache_clear()
    monkeypatch.setattr("tiktoken.encoding_for_model", lambda *a, **k: _Enc())
    yield
    get_tokenizer.cache_clear()


def _cohere_credentials(mod):
    return mod.ResolvedByokCredentials(
        provider="cohere",
        api_key="cohere-key",
        app_config=None,
        credential_fields={},
        source="server_default",
        allowlisted=True,
    )


@pytest.mark.parametrize("path", ["executor", "legacy"])
def test_adapters_flag_declines_cohere_without_credentials_or_a_slot(monkeypatch, _token_counter, path):
    from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import BoundedDaemonPool

    monkeypatch.setenv("LLM_EMBEDDINGS_ADAPTERS_ENABLED", "1")
    monkeypatch.delenv("EMBEDDINGS_ORCHESTRATOR_ENABLED", raising=False)
    pool = BoundedDaemonPool(1)
    monkeypatch.setattr("tldw_Server_API.app.core.LLM_Calls.bounded_daemon.SYNC_ADAPTER_CALL_POOL", pool)
    resolutions: list[str] = []

    import tldw_Server_API.app.api.v1.endpoints.embeddings_v5_production_enhanced as mod

    credentials = _cohere_credentials(mod)

    async def counted(provider, **_kwargs):
        resolutions.append(provider)
        return credentials

    monkeypatch.setattr("tldw_Server_API.app.core.Provider_Credentials.byok_runtime.resolve_byok_credentials", counted)

    if path == "executor":
        executor = mod._EndpointEmbeddingExecutor(request=MagicMock(), current_user=MagicMock(), user_metadata=None)
        with pool.lease(exhaustion_message="held by the test"):
            result = _run(
                executor._try_adapter_execution(
                    ["hello"],
                    provider="cohere",
                    model="embed-english-v3.0",
                    dimensions=None,
                    credentials=credentials,
                )
            )
        assert result is None
        assert resolutions == []
        return

    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
    from tldw_Server_API.app.main import app

    calls = _stub_afetch(monkeypatch, _Response({"embeddings": [[0.6, 0.8]]}))
    sessions = mod.connection_manager
    monkeypatch.setattr(sessions, "get_session", AsyncMock(return_value=object()))
    monkeypatch.setenv("TESTING", "true")
    original = dict(app.dependency_overrides)

    async def user():
        return User(id=1, username="u", email="u@example.test", is_active=True, is_admin=False)

    app.dependency_overrides[get_request_user] = user
    try:
        with TestClient(app) as client, pool.lease(exhaustion_message="held by the test"):
            token = f"csrf-{uuid.uuid4().hex}"
            client.cookies.set("csrf_token", token)
            client.headers["X-CSRF-Token"] = token
            client.headers["Authorization"] = f"Bearer {get_settings().SINGLE_USER_API_KEY}"
            response = client.post(
                "/api/v1/embeddings",
                headers={"x-provider": "cohere"},
                json={"model": "embed-english-v3.0", "input": f"cohere text {uuid.uuid4().hex}"},
            )
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(original)

    assert response.status_code == 200, response.text
    assert len(calls) == 1 and calls[0]["url"] == "https://api.cohere.com/v1/embed"
    assert resolutions == ["cohere"]


@pytest.mark.parametrize("value", [5, True, None])
def test_a_non_list_cohere_reply_is_a_502_through_the_endpoint(monkeypatch, endpoint, value):
    """The adapter passes a non-list through; the endpoint's validation answers 502 (not a raw TypeError)."""
    _stub_afetch(monkeypatch, _Response({"embeddings": {"float": value}}))
    with pytest.raises(HTTPException) as caught:
        _run(
            endpoint.create_embeddings_with_circuit_breaker(
                ["a"],
                provider="cohere",
                model_id="embed-english-v3.0",
                config={"api_key": "test-key", "model_name_or_path": "embed-english-v3.0"},
            )
        )
    assert caught.value.status_code == 502
