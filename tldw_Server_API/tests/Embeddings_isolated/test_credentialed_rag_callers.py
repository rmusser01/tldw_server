"""TASK-13950.222 part 2 / .221: the runtime batch function takes runtime-issued provider credentials.

``provider_runtime.create_embeddings_batch_async(..., credentials=<handle>)`` sends the handle's key to the
handle's endpoint, keeps the call out of the shared cache and breaker, and enforces admin policy with the rule
the handle was resolved under. Nothing here reaches a provider: the engine, ``http_client.fetch``/``afetch``
or the adapter registry is stubbed in every test.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

import tldw_Server_API.app.core.Embeddings.engine_execution as engine_execution
from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.Embeddings import provider_runtime
from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create as ec
from tldw_Server_API.app.core.exceptions import ChatBadRequestError
from tldw_Server_API.app.core.Provider_Credentials.byok_config import build_app_config_overrides
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import (
    ByokResolutionStatus,
    ResolvedByokCredentials,
)
from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
    LLMProviderOverride,
    set_llm_provider_overrides_cache_for_tests,
)
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import ProviderCredentialRuntime

pytestmark = pytest.mark.unit

MODEL = "text-embedding-3-small"
USER_URL = "https://user.embedding.example/v1"
VENDOR_URL = "https://api.openai.com/v1"
SERVER_EMBEDDING_KEY = "server-embedding-key-must-not-leave"
INVALID = {"error_code": "invalid_provider_credentials", "message": "The selected provider credentials are invalid."}


def credential_runtime(source: str = "user", base_url: str | None = USER_URL, key: str = "key-user") -> ProviderCredentialRuntime:
    """A real runtime whose stub resolver answers one credential, so its handles are runtime-issued."""
    fields = {"base_url": base_url} if base_url else {}

    async def resolver(provider: str, **_kwargs: Any) -> ResolvedByokCredentials:
        return ResolvedByokCredentials(
            provider=provider,
            api_key=key,
            app_config=build_app_config_overrides(provider, fields),
            credential_fields=dict(fields),
            source=source,
            allowlisted=True,
            status=ByokResolutionStatus.RESOLVED,
            auth_source="api_key",
        )

    return ProviderCredentialRuntime(
        user_id=7,
        team_ids=(),
        org_ids=(),
        trusted_base_url_override=True,
        server_config_snapshot={},
        resolver=resolver,
    )


async def issue(provider: str = "openai", **kwargs: Any):
    runtime = credential_runtime(**kwargs)
    return await runtime.resolve(provider, model=MODEL)


@pytest.fixture(autouse=True)
def _server_openai_default(monkeypatch, tmp_path):
    # The server's own key for the configured provider: a credentialed call must never send it.
    monkeypatch.setitem(
        settings,
        "EMBEDDING_CONFIG",
        {"embedding_provider": "openai", "embedding_model": MODEL, "embedding_api_key": SERVER_EMBEDDING_KEY},
    )
    monkeypatch.setenv("USE_REAL_OPENAI_IN_TESTS", "1")
    monkeypatch.setattr(ec, "_EMBEDDINGS_STORAGE_ALLOWLIST_ROOT", tmp_path.resolve())
    monkeypatch.setitem(settings, "EMBEDDINGS_MODEL_STORAGE_DIR", str(tmp_path))


@pytest.fixture
def engine(monkeypatch):
    """Replace the in-process engine; ``calls`` lists each request it got."""
    calls: list[dict[str, Any]] = []

    async def run(provider, request):
        calls.append({"provider": provider, **request})
        return [[1.0, 0.0] for _ in request["input"]]

    monkeypatch.setattr(engine_execution, "run_engine_embeddings", run)
    return calls


@pytest.fixture
def no_transport(monkeypatch):
    def refuse(**_kwargs):
        raise AssertionError("a refused credential reached the transport")

    async def refuse_async(**_kwargs):
        raise AssertionError("a refused credential reached the transport")

    monkeypatch.setattr(http_client, "fetch", refuse)
    monkeypatch.setattr(http_client, "afetch", refuse_async)


class _Response:
    status_code = 200

    def __init__(self, count: int) -> None:
        self.count = count

    def json(self) -> dict[str, Any]:
        return {"data": [{"index": i, "embedding": [0.1, 0.2]} for i in range(self.count)]}

    def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_batch_async_binds_runtime_issued_openai_credentials(monkeypatch):
    seen: list[tuple[str, str]] = []

    def fetch(**kwargs):
        seen.append((kwargs["url"], kwargs["headers"].get("Authorization", "")))
        return _Response(len(kwargs["json"]["input"]))

    monkeypatch.setattr(http_client, "fetch", fetch)
    handle = await issue()

    vectors = await provider_runtime.create_embeddings_batch_async(["alpha"], "openai", MODEL, credentials=handle)

    assert vectors == [[0.1, 0.2]]
    assert seen == [(f"{USER_URL}/embeddings", "Bearer key-user")]
    assert SERVER_EMBEDDING_KEY not in repr(seen)


@pytest.mark.asyncio
async def test_batch_async_refuses_a_credential_that_is_not_runtime_issued(engine, no_transport):
    forged = SimpleNamespace(provider="openai", api_key="key-forged", app_config={}, credential_source="user")
    with pytest.raises(HTTPException) as exc:
        await provider_runtime.create_embeddings_batch_async(["a"], "openai", MODEL, credentials=forged)
    assert (exc.value.status_code, exc.value.detail) == (503, INVALID)
    assert engine == []


@pytest.mark.asyncio
async def test_batch_async_refuses_a_credential_with_a_blank_key(engine, no_transport):
    handle = await issue(key="")
    with pytest.raises(HTTPException) as exc:
        await provider_runtime.create_embeddings_batch_async(["a"], "openai", MODEL, credentials=handle)
    assert (exc.value.status_code, exc.value.detail) == (503, INVALID)
    assert engine == []


@pytest.mark.asyncio
async def test_batch_async_refuses_credentials_for_another_provider(engine, no_transport):
    handle = await issue("huggingface")
    with pytest.raises(HTTPException) as exc:
        await provider_runtime.create_embeddings_batch_async(["a"], "openai", MODEL, credentials=handle)
    assert (exc.value.status_code, exc.value.detail) == (503, INVALID)
    assert engine == []


@pytest.mark.asyncio
@pytest.mark.parametrize("loose", [{"api_url": "https://attacker.example/v1"}, {"api_key": "attacker-key"}])
async def test_batch_async_refuses_a_caller_url_beside_credentials(engine, no_transport, loose):
    handle = await issue()
    with pytest.raises(HTTPException) as exc:
        await provider_runtime.create_embeddings_batch_async(["a"], "openai", MODEL, credentials=handle, **loose)
    assert (exc.value.status_code, exc.value.detail) == (400, "Invalid embedding provider configuration")
    assert provider_runtime.is_embeddings_refusal(exc.value)
    assert engine == []


@pytest.mark.asyncio
async def test_credentialed_calls_skip_the_shared_cache_and_breaker(engine, monkeypatch):
    def no_breaker(_provider):
        raise AssertionError("a credentialed call used the shared circuit breaker")

    monkeypatch.setattr(provider_runtime, "get_or_create_circuit_breaker", no_breaker)
    handle = await issue()

    for _ in range(2):
        assert await provider_runtime.create_embeddings_batch_async(
            ["same text"], "openai", MODEL, credentials=handle
        ) == [[1.0, 0.0]]

    assert [call["input"] for call in engine] == [["same text"], ["same text"]]


@pytest.mark.asyncio
async def test_huggingface_credentials_send_the_handles_key_to_the_handles_url(monkeypatch):
    seen: list[tuple[str, str]] = []
    hf_url = "https://hf.user.example/models"

    class _HFResponse:
        status_code = 200

        def json(self):
            return [[0.3, 0.4]]

        async def aclose(self):
            return None

    async def afetch(**kwargs):
        seen.append((kwargs["url"], kwargs["headers"].get("Authorization", "")))
        return _HFResponse()

    monkeypatch.setattr(http_client, "afetch", afetch)
    handle = await issue("huggingface", base_url=hf_url, key="key-hf-user")

    vectors = await provider_runtime.create_embeddings_batch_async(
        ["alpha"], "huggingface", "sentence-transformers/all-MiniLM-L6-v2", credentials=handle
    )

    assert vectors == [[0.3, 0.4]]
    assert seen == [(f"{hf_url}/sentence-transformers/all-MiniLM-L6-v2", "Bearer key-hf-user")]


def _store(**override: Any) -> None:
    set_llm_provider_overrides_cache_for_tests(
        {"openai": LLMProviderOverride(provider="openai", **override)}, healthy=True
    )


@pytest.mark.asyncio
async def test_users_own_key_runs_a_model_off_allowed_models(engine):
    handle = await issue(base_url=VENDOR_URL)  # a user key at its vendor: the user's own spend
    assert handle.credential_source == "user"
    _store(allowed_models=["text-embedding-3-large"])

    assert await provider_runtime.create_embeddings_batch_async(["a"], "openai", MODEL, credentials=handle) == [[1.0, 0.0]]
    assert len(engine) == 1


@pytest.mark.asyncio
async def test_server_credential_off_allowed_models_is_a_403(engine):
    handle = await issue(source="server_default", base_url=VENDOR_URL)
    _store(allowed_models=["text-embedding-3-large"])

    with pytest.raises(HTTPException) as exc:
        await provider_runtime.create_embeddings_batch_async(["a"], "openai", MODEL, credentials=handle)

    assert (exc.value.status_code, exc.value.detail["error_code"]) == (403, "model_not_allowed")
    assert engine == []


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["user", "server_default"])
async def test_denied_model_is_a_403_on_a_users_own_key(engine, source):
    handle = await issue(source=source, base_url=VENDOR_URL)
    _store(denied_models=[MODEL])

    with pytest.raises(HTTPException) as exc:
        await provider_runtime.create_embeddings_batch_async(["a"], "openai", MODEL, credentials=handle)

    assert (exc.value.status_code, exc.value.detail["error_code"]) == (403, "model_denied")
    assert engine == []



TAGGED = "nomic-embed-text:latest"  # an Ollama-style local_api model id: the tag follows a colon
LOCAL_URL = "http://127.0.0.1:9/v1/embeddings"  # never reached: the engine runs local_api and it is stubbed


def _local_store(**override: Any) -> None:
    set_llm_provider_overrides_cache_for_tests(
        {"local_api": LLMProviderOverride(provider="local_api", **override)}, healthy=True
    )


async def _embed_tagged(text: str) -> list[list[float]]:
    # A text of its own per test: the runtime's shared cache keys on it, and a hit would skip the engine.
    return await provider_runtime.create_embeddings_batch_async(
        [text], "local_api", f"local_api:{TAGGED}", api_url=LOCAL_URL
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("override", "code"),
    [({"is_enabled": False}, "provider_disabled"), ({"denied_models": [TAGGED]}, "model_denied")],
    ids=["provider_disabled", "denied_models"],
)
async def test_a_tagged_model_is_checked_against_its_own_provider(engine, override, code):
    """The tag is part of the model id: the policy never moves to a provider named by the model."""
    _local_store(**override)

    with pytest.raises(HTTPException) as exc:
        await _embed_tagged(f"tagged {code}")

    assert (exc.value.status_code, exc.value.detail["error_code"]) == (403, code)
    assert engine == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("allowed", "runs"), [([TAGGED], True), (["other-embed:latest"], False)], ids=["on", "off"])
async def test_a_tagged_model_follows_allowed_models_on_the_server_key(engine, allowed, runs):
    _local_store(allowed_models=allowed)

    if runs:
        assert await _embed_tagged("tagged on allowed_models") == [[1.0, 0.0]]
        assert [call["provider"] for call in engine] == ["local_api"]
    else:
        with pytest.raises(HTTPException) as exc:
            await _embed_tagged("tagged off allowed_models")
        assert (exc.value.status_code, exc.value.detail["error_code"]) == (403, "model_not_allowed")
        assert engine == []


@pytest.mark.parametrize(
    "model",
    [TAGGED, f"local_api:{TAGGED}", f"LOCAL_API:{TAGGED}", f"local:{TAGGED}"],
    ids=["bare", "qualified", "upper_case", "local_alias"],
)
def test_the_policy_drops_only_the_providers_own_prefix(model):
    """Endpoint callers pass a bare or qualified id; either way the policy is local_api's, on the tagged model."""
    _local_store(denied_models=[TAGGED])

    with pytest.raises(HTTPException) as exc:
        provider_runtime._refuse_admin_denied_provider("local_api", model)

    assert (exc.value.status_code, exc.value.detail["error_code"]) == (403, "model_denied")


@pytest.mark.asyncio
async def test_a_model_named_after_its_provider_keeps_its_name(engine):
    """The runtime strips one provider prefix; the policy must not strip a second one that is part of the name."""
    _local_store(denied_models=["local:foo"])

    with pytest.raises(HTTPException) as exc:
        await provider_runtime.create_embeddings_batch_async(
            ["named after its provider"], "local_api", "local_api:local:foo", api_url=LOCAL_URL
        )

    assert (exc.value.status_code, exc.value.detail["error_code"]) == (403, "model_denied")
    assert engine == []


@pytest.mark.asyncio
async def test_an_upstream_400_is_not_a_refusal(monkeypatch):
    class _Rejecting:
        async def aembed(self, _request):
            raise ChatBadRequestError(provider="openai", message="upstream rejected the input")

    registry = SimpleNamespace(get_adapter=lambda _provider: _Rejecting())
    monkeypatch.setattr(provider_runtime._embeddings_adapter_registry, "get_embeddings_registry", lambda: registry)

    with pytest.raises(HTTPException) as upstream:
        await provider_runtime.create_embeddings_batch_async(["a"], "openai", MODEL)
    with pytest.raises(HTTPException) as refused:
        await provider_runtime.create_embeddings_batch_async(["a"], "not-a-provider", MODEL)

    assert upstream.value.status_code == refused.value.status_code == 400
    assert provider_runtime.is_embeddings_refusal(upstream.value) is False
    assert provider_runtime.is_embeddings_refusal(refused.value) is True


@pytest.mark.asyncio
async def test_resilient_retrieval_does_not_retry_a_refusal(monkeypatch):
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.run_state import PipelineState
    from tldw_Server_API.app.core.RAG.rag_service.resilience import ErrorRecoveryCoordinator

    # A fresh coordinator: an earlier test may have left the process-wide retrieval breaker open.
    coordinator = ErrorRecoveryCoordinator()
    monkeypatch.setattr(up, "get_coordinator", lambda: coordinator)

    rcfg = up.RagRunConfig.from_kwargs(
        query="q", enable_resilience=True, retry_attempts=3, circuit_breaker=True
    )
    state = PipelineState(rcfg)
    attempts: list[int] = []

    async def denied_retrieval():
        attempts.append(1)
        raise HTTPException(
            status_code=403,
            detail={"error_code": "model_denied", "message": "The selected model is disabled by administrator policy."},
        )

    with pytest.raises(HTTPException) as exc:
        await state.resilient_call("retrieval", denied_retrieval)

    assert exc.value.status_code == 403
    assert attempts == [1]
    assert coordinator.circuit_breakers["retrieval"].failure_count == 0
