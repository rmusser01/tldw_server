"""Sanitizer coverage for advanced retrieval fallback logs."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.core.RAG.rag_service import advanced_retrieval as ar
from tldw_Server_API.app.core.RAG.rag_service import database_retrievers as dr
from tldw_Server_API.app.core.RAG.rag_service.types import Document
from tldw_Server_API.tests.provider_credential_test_helpers import issue_provider_call_credentials

pytestmark = pytest.mark.unit


class _LoggerStub:
    def __init__(self):
        self.warnings: list[str] = []

    def warning(self, message):
        self.warnings.append(str(message))


def _issued_handle(provider: str) -> Any:
    """A runtime-issued handle (the embeddings runtime refuses any other), issued off the running event loop."""
    section = "openai_api" if provider == "openai" else "huggingface_api"
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(
            issue_provider_call_credentials,
            provider,
            api_key="runtime-embedding-key",
            app_config={section: {"api_url": "https://user-embeddings.example/v1"}},
        ).result()


class _CredentialRuntime:
    def __init__(self, provider: str):
        self.handle = _issued_handle(provider)
        self.resolved: list[str] = []
        self.resolved_models: list[str | None] = []
        self.marked: list[Any] = []

    async def resolve(self, provider: str, *, model: str | None = None):
        self.resolved.append(provider)
        self.resolved_models.append(model)
        return self.handle

    async def mark_used(self, handle: Any) -> None:
        if handle not in self.marked:
            self.marked.append(handle)


def _config(model_id: str, **spec: Any) -> dict[str, Any]:
    provider = model_id.split(":", 1)[0]
    return {"embedding_config": {"default_model_id": model_id, "models": {model_id: SimpleNamespace(provider=provider, **spec)}}}


def _embedding_config(monkeypatch, model_id: str, **spec: Any) -> None:
    """Pin ``get_embedding_config()`` to one model, the source every RAG embedding stage reads."""
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create

    config = _config(model_id, **spec)
    monkeypatch.setattr(Embeddings_Create, "get_embedding_config", lambda: config)


def _record_runtime_embeddings(monkeypatch, *replies: Any) -> list[dict[str, Any]]:
    """Replace the embeddings runtime's batch function and record each call.

    Call ``i`` raises ``replies[i]`` when it is an exception, else returns it as every text's vector; calls past the
    replies return ``[1.0, 0.0]`` per text.
    """
    from tldw_Server_API.app.core.Embeddings import provider_runtime

    calls: list[dict[str, Any]] = []

    async def fake(texts, provider, model_id=None, dimensions=None, api_key=None, api_url=None, metadata=None,
                   cache_scope_sensitive=False, *, credentials=None):
        calls.append({
            "texts": list(texts), "provider": provider, "model_id": model_id, "api_key": api_key,
            "api_url": api_url, "cache_scope_sensitive": cache_scope_sensitive, "credentials": credentials,
        })
        reply = replies[len(calls) - 1] if len(calls) <= len(replies) else [1.0, 0.0]
        if isinstance(reply, BaseException):
            raise reply
        return [list(reply) for _ in texts]

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", fake)
    return calls


def _docs() -> list[Document]:
    return [
        Document(id="doc-1", content="alpha beta gamma", metadata={}, score=0.5),
        Document(id="doc-2", content="delta epsilon zeta", metadata={}, score=0.4),
    ]


def _assert_log_is_sanitized(logger_stub: _LoggerStub, expected_message: str) -> None:
    assert logger_stub.warnings == [expected_message]
    joined = "\n".join(logger_stub.warnings)
    assert "/private/" not in joined
    assert "secret" not in joined
    assert "rag-query.db" not in joined
    assert "rag-span.db" not in joined


@pytest.mark.asyncio
async def test_query_embedding_fallback_warning_omits_backend_exception(monkeypatch):
    logger_stub = _LoggerStub()
    documents = _docs()

    monkeypatch.setattr(ar, "logger", logger_stub)
    _record_runtime_embeddings(
        monkeypatch, RuntimeError("query embedding failed for /private/rag-query.db?token=secret")
    )

    result = await ar.apply_multi_vector_passages("private query", documents)

    assert result is documents
    _assert_log_is_sanitized(
        logger_stub,
        "Query embedding failed; skipping multi-vector passages",
    )


@pytest.mark.asyncio
async def test_optional_embedding_auth_failure_reports_bounded_credential_code(monkeypatch):
    from tldw_Server_API.app.core.Embeddings.async_embeddings import EmbeddingProviderError

    metadata: dict[str, Any] = {}
    _record_runtime_embeddings(monkeypatch, EmbeddingProviderError("openai", code="authentication", status_code=401))

    documents = _docs()
    result = await ar.apply_multi_vector_passages(
        "private query",
        documents,
        stage_metadata=metadata,
    )

    assert result is documents
    assert metadata == {
        "embedding_coverage": "degraded",
        "failure_code": "invalid_provider_credentials",
    }


@pytest.mark.asyncio
async def test_span_embedding_fallback_warning_omits_backend_exception(monkeypatch):
    logger_stub = _LoggerStub()
    documents = _docs()

    monkeypatch.setattr(ar, "logger", logger_stub)
    _record_runtime_embeddings(
        monkeypatch, [1.0, 0.0], RuntimeError("span embedding failed for /private/rag-span.db?token=secret")
    )

    result = await ar.apply_multi_vector_passages("alpha", documents)

    assert result is documents
    _assert_log_is_sanitized(
        logger_stub,
        "Span embeddings failed; skipping multi-vector passages",
    )


@pytest.mark.asyncio
async def test_multi_vector_uses_runtime_credentials_for_hosted_huggingface(monkeypatch):
    runtime = _CredentialRuntime("huggingface")
    _embedding_config(monkeypatch, "huggingface:sentence-transformers/runtime-model", api_url="https://hf.example/models")
    calls = _record_runtime_embeddings(monkeypatch, [1.0, 0.0], [1.0, 0.0])

    result = await ar.apply_multi_vector_passages(
        "alpha",
        _docs(),
        credential_runtime=runtime,
    )

    assert result
    # One resolution per runtime call (query, then the span batch); the runtime caches the handle.
    assert set(runtime.resolved) == {"huggingface"}
    assert set(runtime.resolved_models) == {"sentence-transformers/runtime-model"}
    assert runtime.marked == [runtime.handle]
    assert calls[0]["texts"] == ["alpha"]
    assert len(calls) == 2
    for call in calls:
        assert (call["provider"], call["model_id"], call["api_key"], call["api_url"], call["credentials"]) == (
            "huggingface", "huggingface:sentence-transformers/runtime-model", None, None, runtime.handle
        )


@pytest.mark.asyncio
@pytest.mark.concurrent
async def test_concurrent_multi_vector_resolves_each_effective_hosted_model(monkeypatch):
    """Overlapping hosted stages must not authorize a sibling stage's model."""
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create

    both_resolved = asyncio.Event()
    release = asyncio.Event()
    resolve_count = 0

    class _BlockingRuntime(_CredentialRuntime):
        async def resolve(self, provider: str, *, model: str | None = None):
            nonlocal resolve_count
            handle = await super().resolve(provider, model=model)
            resolve_count += 1
            if resolve_count == 2:
                both_resolved.set()
            await asyncio.wait_for(release.wait(), timeout=5)
            return handle

    configs = iter([
        _config("openai:text-embedding-alpha"),
        _config("huggingface:org/embedding-beta", api_url="https://hf.example/models"),
    ])
    monkeypatch.setattr(Embeddings_Create, "get_embedding_config", lambda: next(configs))
    _record_runtime_embeddings(monkeypatch)
    alpha_runtime = _BlockingRuntime("openai")
    beta_runtime = _BlockingRuntime("huggingface")

    alpha = asyncio.create_task(
        ar.apply_multi_vector_passages(
            "alpha",
            _docs(),
            credential_runtime=alpha_runtime,
        )
    )
    beta = asyncio.create_task(
        ar.apply_multi_vector_passages(
            "beta",
            _docs(),
            credential_runtime=beta_runtime,
        )
    )
    try:
        await asyncio.wait_for(both_resolved.wait(), timeout=5)
    finally:
        release.set()

    assert await alpha
    assert await beta
    assert set(alpha_runtime.resolved_models) == {"text-embedding-alpha"}
    assert set(beta_runtime.resolved_models) == {"org/embedding-beta"}


@pytest.mark.asyncio
async def test_multi_vector_does_not_resolve_local_embedding_provider(monkeypatch):
    runtime = _CredentialRuntime("openai")
    _embedding_config(monkeypatch, "local:local-model")
    calls = _record_runtime_embeddings(monkeypatch)

    await ar.apply_multi_vector_passages("alpha", _docs(), credential_runtime=runtime)

    assert runtime.resolved == []
    assert runtime.marked == []
    assert len(calls) == 2
    for call in calls:
        # The explicit (credentials-resolved) path, with no key of the runtime's.
        assert (call["provider"], call["api_key"], call["credentials"], call["cache_scope_sensitive"]) == (
            "local_api", None, None, True
        )


@pytest.mark.asyncio
@pytest.mark.concurrent
async def test_concurrent_multi_vector_remote_local_aliases_keep_deployments_isolated(
    monkeypatch,
):
    from tldw_Server_API.app.core.Embeddings import provider_runtime
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create

    release = asyncio.Event()
    query_started = {"alpha": asyncio.Event(), "beta": asyncio.Event()}
    calls: list[dict[str, Any]] = []

    def endpoint(label: str) -> str:
        return f"https://{label}.advanced-local.example/embeddings"

    configs = iter([
        _config("local:alpha-model", api_url=endpoint("alpha"), api_key="alpha-advanced-local-key"),
        _config("local:beta-model", api_url=endpoint("beta"), api_key="beta-advanced-local-key"),
    ])
    monkeypatch.setattr(Embeddings_Create, "get_embedding_config", lambda: next(configs))

    async def fake(texts, provider, model_id=None, dimensions=None, api_key=None, api_url=None, metadata=None,
                   cache_scope_sensitive=False, *, credentials=None):
        calls.append({"api_key": api_key, "api_url": api_url, "cache_scope_sensitive": cache_scope_sensitive})
        if texts[0] in query_started:
            query_started[texts[0]].set()
            await asyncio.wait_for(release.wait(), timeout=5)
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", fake)

    first_runtime = _CredentialRuntime("openai")
    second_runtime = _CredentialRuntime("openai")
    first_task = asyncio.create_task(
        ar.apply_multi_vector_passages(
            "alpha",
            _docs(),
            credential_runtime=first_runtime,
        )
    )
    await asyncio.wait_for(query_started["alpha"].wait(), timeout=1)
    second_task = asyncio.create_task(
        ar.apply_multi_vector_passages(
            "beta",
            _docs(),
            credential_runtime=second_runtime,
        )
    )
    await asyncio.wait_for(query_started["beta"].wait(), timeout=1)
    release.set()

    first_result, second_result = await asyncio.gather(first_task, second_task)

    assert first_result
    assert second_result
    assert first_runtime.resolved == []
    assert second_runtime.resolved == []
    for label in ("alpha", "beta"):
        deployment = [call for call in calls if call["api_url"] == endpoint(label)]
        assert len(deployment) == 2
        for call in deployment:
            assert call["cache_scope_sensitive"] is True
            assert call["api_key"] == f"{label}-advanced-local-key"
    assert len(calls) == 4


@pytest.mark.asyncio
async def test_multi_vector_missing_hosted_key_degrades_with_bounded_metadata(monkeypatch):
    class _MissingKeyRuntime:
        async def resolve(self, provider: str, *, model: str | None = None):
            return SimpleNamespace(provider=provider, api_key=None, app_config={})

    metadata: dict[str, Any] = {}
    documents = _docs()
    _embedding_config(monkeypatch, "openai:embed-model")
    calls = _record_runtime_embeddings(monkeypatch)

    result = await ar.apply_multi_vector_passages(
        "alpha",
        documents,
        credential_runtime=_MissingKeyRuntime(),
        stage_metadata=metadata,
    )

    assert result is documents
    assert calls == []
    assert metadata == {
        "embedding_coverage": "degraded",
        "failure_code": "missing_provider_credentials",
    }


@pytest.mark.asyncio
async def test_multi_vector_runtime_failure_sets_bounded_coverage_metadata(monkeypatch):
    from tldw_Server_API.app.core.AuthNZ.byok_runtime import ByokResolutionError

    class _FailingRuntime:
        async def resolve(self, provider: str, *, model: str | None = None):
            raise ByokResolutionError("invalid_provider_credentials", provider)

    metadata: dict[str, Any] = {}
    documents = _docs()
    _embedding_config(monkeypatch, "openai:embed-model")
    calls = _record_runtime_embeddings(monkeypatch)

    result = await ar.apply_multi_vector_passages(
        "alpha",
        documents,
        credential_runtime=_FailingRuntime(),
        stage_metadata=metadata,
    )

    assert result is documents
    assert calls == []
    assert metadata == {
        "embedding_coverage": "degraded",
        "failure_code": "invalid_provider_credentials",
    }


@pytest.mark.asyncio
async def test_multi_vector_marks_successful_query_use_before_span_degradation(monkeypatch):
    runtime = _CredentialRuntime("openai")
    _embedding_config(monkeypatch, "openai:embed-model")
    _record_runtime_embeddings(
        monkeypatch, [1.0, 0.0], RuntimeError("span provider failed with secret=runtime-embedding-key")
    )

    metadata: dict[str, Any] = {}
    documents = _docs()

    result = await ar.apply_multi_vector_passages(
        "alpha",
        documents,
        credential_runtime=runtime,
        stage_metadata=metadata,
    )

    assert result is documents
    assert runtime.marked == [runtime.handle]
    assert metadata == {
        "embedding_coverage": "degraded",
        "failure_code": "provider_unavailable",
    }


@pytest.mark.asyncio
async def test_multi_vector_unusable_reply_does_not_mark_runtime_used(monkeypatch):
    runtime = _CredentialRuntime("openai")
    _embedding_config(monkeypatch, "openai:embed-model")
    _record_runtime_embeddings(monkeypatch, ["not-a-number"])
    metadata: dict[str, Any] = {}
    documents = _docs()

    result = await ar.apply_multi_vector_passages(
        "alpha",
        documents,
        credential_runtime=runtime,
        stage_metadata=metadata,
    )

    assert result is documents
    assert runtime.marked == []
    assert metadata == {"embedding_coverage": "degraded", "failure_code": "provider_unavailable"}


@pytest.mark.asyncio
async def test_multi_vector_query_and_span_dispatches_each_mark_runtime_used(monkeypatch):
    runtime = _CredentialRuntime("openai")
    _embedding_config(monkeypatch, "openai:embed-model")
    calls = _record_runtime_embeddings(monkeypatch)
    marks: list[Any] = []
    real_mark = runtime.mark_used

    async def counting_mark(handle: Any) -> None:
        marks.append(handle)
        await real_mark(handle)

    runtime.mark_used = counting_mark

    result = await ar.apply_multi_vector_passages(
        "alpha",
        _docs(),
        credential_runtime=runtime,
    )

    assert result
    assert len(calls) == 2
    assert marks == [runtime.handle, runtime.handle]


@pytest.mark.asyncio
async def test_multi_vector_credential_resolution_cancellation_propagates(monkeypatch):
    class _CancelledRuntime:
        async def resolve(self, provider: str, *, model: str | None = None):
            raise asyncio.CancelledError

    _embedding_config(monkeypatch, "openai:embed-model")
    calls = _record_runtime_embeddings(monkeypatch)

    with pytest.raises(asyncio.CancelledError):
        await ar.apply_multi_vector_passages(
            "alpha",
            _docs(),
            credential_runtime=_CancelledRuntime(),
        )
    assert calls == []


@pytest.mark.asyncio
async def test_media_retriever_hosted_query_embedding_uses_runtime_credentials(monkeypatch):
    runtime = _CredentialRuntime("openai")
    _embedding_config(monkeypatch, "openai:text-embedding-3-small")
    calls = _record_runtime_embeddings(monkeypatch)

    class _VectorStore:
        _initialized = True

        async def search(self, **kwargs):
            return [SimpleNamespace(id="doc", content="alpha", metadata={}, score=0.9)]

    retriever = object.__new__(dr.MediaDBRetriever)
    retriever.vector_store = _VectorStore()
    retriever.user_id = "42"
    retriever.config = dr.RetrievalConfig(max_results=3, use_vector=True, use_fts=False)
    retriever.credential_runtime = runtime

    documents = await retriever._retrieve_vector("alpha", index_namespace="runtime-index")

    assert [document.id for document in documents] == ["doc"]
    assert runtime.resolved == ["openai"]
    assert runtime.resolved_models == ["text-embedding-3-small"]
    assert runtime.marked == [runtime.handle]
    assert [(c["texts"], c["model_id"], c["api_key"], c["api_url"], c["credentials"]) for c in calls] == [
        (["alpha"], "openai:text-embedding-3-small", None, None, runtime.handle)
    ]


@pytest.mark.asyncio
@pytest.mark.concurrent
async def test_concurrent_media_retrievers_resolve_each_selected_embedding_model(
    monkeypatch,
):
    """Concurrent vector queries preserve each selected config generation."""
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create

    both_resolved = asyncio.Event()
    release = asyncio.Event()
    resolve_count = 0

    class _BlockingRuntime(_CredentialRuntime):
        async def resolve(self, provider: str, *, model: str | None = None):
            nonlocal resolve_count
            handle = await super().resolve(provider, model=model)
            resolve_count += 1
            if resolve_count == 2:
                both_resolved.set()
            await asyncio.wait_for(release.wait(), timeout=5)
            return handle

    class _VectorStore:
        _initialized = True

        async def search(self, **_kwargs):
            return []

    configs = iter([_config("openai:text-embedding-alpha"), _config("openai:text-embedding-beta")])
    monkeypatch.setattr(Embeddings_Create, "get_embedding_config", lambda: next(configs))
    _record_runtime_embeddings(monkeypatch)

    def build_retriever(runtime):
        retriever = object.__new__(dr.MediaDBRetriever)
        retriever.vector_store = _VectorStore()
        retriever.user_id = "42"
        retriever.config = dr.RetrievalConfig(max_results=3, use_vector=True, use_fts=False)
        retriever.credential_runtime = runtime
        return retriever

    alpha_runtime = _BlockingRuntime("openai")
    beta_runtime = _BlockingRuntime("openai")
    alpha = asyncio.create_task(
        build_retriever(alpha_runtime)._retrieve_vector(
            "alpha",
            index_namespace="alpha-index",
        )
    )
    beta = asyncio.create_task(
        build_retriever(beta_runtime)._retrieve_vector(
            "beta",
            index_namespace="beta-index",
        )
    )
    try:
        await asyncio.wait_for(both_resolved.wait(), timeout=5)
    finally:
        release.set()

    await alpha
    await beta
    assert alpha_runtime.resolved_models == ["text-embedding-alpha"]
    assert beta_runtime.resolved_models == ["text-embedding-beta"]


@pytest.mark.asyncio
async def test_media_retriever_precomputed_query_vector_skips_runtime_resolution():
    runtime = _CredentialRuntime("openai")

    class _VectorStore:
        _initialized = True

        async def search(self, **kwargs):
            assert kwargs["query_vector"] == [0.5, 0.5]
            return []

    retriever = object.__new__(dr.MediaDBRetriever)
    retriever.vector_store = _VectorStore()
    retriever.user_id = "42"
    retriever.config = dr.RetrievalConfig(max_results=3, use_vector=True, use_fts=False)
    retriever.credential_runtime = runtime

    await retriever._retrieve_vector(
        "alpha",
        index_namespace="runtime-index",
        query_vector=[0.5, 0.5],
    )

    assert runtime.resolved == []
    assert runtime.marked == []


@pytest.mark.asyncio
async def test_required_media_embedding_auth_failure_raises_bounded_chat_error(monkeypatch):
    from tldw_Server_API.app.core.Chat.Chat_Deps import ChatAuthenticationError
    from tldw_Server_API.app.core.Embeddings import engine_execution
    from tldw_Server_API.app.core.Embeddings.async_embeddings import EmbeddingProviderError

    runtime = _CredentialRuntime("openai")
    _embedding_config(monkeypatch, "openai:text-embedding-3-small")
    monkeypatch.setenv("USE_REAL_OPENAI_IN_TESTS", "1")  # else the runtime synthesizes openai vectors in tests

    class _VectorStore:
        _initialized = True

    async def fail_embedding(*args, **kwargs):
        # The engine under the real runtime: the credentialed openai call's authentication failure.
        raise EmbeddingProviderError("openai", code="authentication", status_code=401)

    retriever = object.__new__(dr.MediaDBRetriever)
    retriever.vector_store = _VectorStore()
    retriever.user_id = "42"
    retriever.config = dr.RetrievalConfig(max_results=3, use_vector=True, use_fts=False)
    retriever.credential_runtime = runtime
    monkeypatch.setattr(engine_execution, "run_embeddings_batch", fail_embedding)

    with pytest.raises(ChatAuthenticationError) as exc_info:
        await retriever._retrieve_vector("alpha", index_namespace="runtime-index")

    assert exc_info.value.provider == "openai"
    assert "runtime-embedding-key" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_required_media_missing_hosted_key_raises_bounded_configuration_error(monkeypatch):
    from tldw_Server_API.app.core.Chat.Chat_Deps import ChatConfigurationError
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create

    class _MissingKeyRuntime:
        async def resolve(self, provider: str, *, model: str | None = None):
            return SimpleNamespace(
                provider=provider,
                api_key=None,
                app_config={"openai_api": {"api_key": "server-secret-must-not-leak"}},
            )

    config = {
        "embedding_config": {
            "default_model_id": "openai:text-embedding-3-small",
            "models": {
                "openai:text-embedding-3-small": SimpleNamespace(provider="openai"),
            },
        }
    }

    retriever = object.__new__(dr.MediaDBRetriever)
    retriever.vector_store = SimpleNamespace(_initialized=True)
    retriever.user_id = "42"
    retriever.config = dr.RetrievalConfig(max_results=3, use_vector=True, use_fts=False)
    retriever.credential_runtime = _MissingKeyRuntime()
    monkeypatch.setattr(Embeddings_Create, "get_embedding_config", lambda: config)

    with pytest.raises(ChatConfigurationError) as exc_info:
        await retriever._retrieve_vector("alpha", index_namespace="runtime-index")

    assert exc_info.value.error_code == "missing_provider_credentials"
    assert "server-secret-must-not-leak" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_required_media_missing_local_api_endpoint_fails_closed(monkeypatch):
    from tldw_Server_API.app.core.Chat.Chat_Deps import ChatConfigurationError
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create

    config = {
        "embedding_config": {
            "default_model_id": "local_api:missing-endpoint",
            "models": {
                "local_api:missing-endpoint": SimpleNamespace(
                    provider="local_api",
                    api_key="configured-key-must-not-be-used",
                ),
            },
        }
    }

    retriever = object.__new__(dr.MediaDBRetriever)
    retriever.vector_store = SimpleNamespace(_initialized=True)
    retriever.user_id = "42"
    retriever.config = dr.RetrievalConfig(max_results=3, use_vector=True, use_fts=False)
    retriever.credential_runtime = object()
    monkeypatch.setattr(Embeddings_Create, "get_embedding_config", lambda: config)

    with pytest.raises(ChatConfigurationError) as exc_info:
        await retriever._retrieve_vector("alpha", index_namespace="runtime-index")

    assert exc_info.value.error_code == "provider_configuration_invalid"
    assert "configured-key-must-not-be-used" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_multi_database_retriever_propagates_required_media_auth_failure():
    from tldw_Server_API.app.core.Chat.Chat_Deps import ChatAuthenticationError
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource

    class _FailingMediaRetriever(dr.MediaDBRetriever):
        def __init__(self):
            self.config = dr.RetrievalConfig()

        async def _retrieve_vector(self, *args, **kwargs):
            raise ChatAuthenticationError(
                "Embedding provider authentication failed.",
                provider="openai",
            )

    class _SuccessfulRetriever:
        async def retrieve(self, query):
            return [Document(id="note-1", content="partial", metadata={}, score=0.9)]

    retriever = object.__new__(dr.MultiDatabaseRetriever)
    retriever.retrievers = {
        DataSource.MEDIA_DB: _FailingMediaRetriever(),
        DataSource.NOTES: _SuccessfulRetriever(),
    }
    retriever.credential_runtime = object()
    config = dr.RetrievalConfig(max_results=5, use_vector=True, use_fts=False)

    with pytest.raises(ChatAuthenticationError) as exc_info:
        await retriever.retrieve("alpha", config=config)

    assert exc_info.value.provider == "openai"
    assert str(exc_info.value) == "Embedding provider authentication failed."


@pytest.mark.asyncio
async def test_multi_database_retriever_keeps_legacy_partial_success_for_typed_failure():
    from tldw_Server_API.app.core.Chat.Chat_Deps import ChatAuthenticationError
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource

    class _FailingMediaRetriever(dr.MediaDBRetriever):
        def __init__(self):
            self.config = dr.RetrievalConfig()

        async def _retrieve_vector(self, *args, **kwargs):
            raise ChatAuthenticationError("legacy provider failure", provider="openai")

    class _SuccessfulRetriever:
        async def retrieve(self, query):
            return [Document(id="note-1", content="partial", metadata={}, score=0.9)]

    retriever = object.__new__(dr.MultiDatabaseRetriever)
    retriever.retrievers = {
        DataSource.MEDIA_DB: _FailingMediaRetriever(),
        DataSource.NOTES: _SuccessfulRetriever(),
    }
    retriever.credential_runtime = None

    documents = await retriever.retrieve(
        "alpha",
        config=dr.RetrievalConfig(max_results=5, use_vector=True, use_fts=False),
    )

    assert [document.id for document in documents] == ["note-1"]


@pytest.mark.asyncio
async def test_multi_database_retriever_keeps_ordinary_partial_source_success():
    from loguru import logger

    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource

    class _FailingRetriever:
        async def retrieve(self, query):
            raise RuntimeError("private-database-path query-secret")

    class _SuccessfulRetriever:
        async def retrieve(self, query):
            return [Document(id="note-1", content="partial", metadata={}, score=0.9)]

    retriever = object.__new__(dr.MultiDatabaseRetriever)
    retriever.retrievers = {
        DataSource.PROMPTS: _FailingRetriever(),
        DataSource.NOTES: _SuccessfulRetriever(),
    }

    records = []
    sink = logger.add(lambda message: records.append(message.record))
    try:
        documents = await retriever.retrieve("private-query")
    finally:
        logger.remove(sink)

    assert [document.id for document in documents] == ["note-1"]
    failures = [record for record in records if record["level"].name == "ERROR"]
    assert len(failures) == 1
    assert failures[0]["extra"]["source"] == DataSource.PROMPTS.value
    assert failures[0]["extra"]["operation"] == "multi_database_retrieval"
    assert failures[0]["extra"]["exception_type"] == "RuntimeError"
    assert DataSource.PROMPTS.value in failures[0]["message"]
    assert "RuntimeError" in failures[0]["message"]
    assert failures[0]["exception"] is None
    assert "private-database-path" not in str(failures)
    assert "query-secret" not in str(failures)
    assert "private-query" not in str(failures)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_empty_source", [False, True])
async def test_multi_database_failure_cannot_masquerade_as_empty_search(with_empty_source):
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource

    class FailingRetriever:
        async def retrieve(self, query):
            raise dr.MediaDatabaseError("private-database-path query-secret")

    class EmptyRetriever:
        async def retrieve(self, query):
            return []

    retriever = dr.MultiDatabaseRetriever({})
    retriever.retrievers = {DataSource.MEDIA_DB: FailingRetriever()}
    if with_empty_source:
        retriever.retrievers[DataSource.NOTES] = EmptyRetriever()
    with pytest.raises(dr.RAGDatabaseError) as failure:
        await retriever.retrieve("Rowan")
    assert "private-database-path" not in str(failure.value)
    assert "query-secret" not in str(failure.value)


@pytest.mark.asyncio
async def test_media_backend_error_is_not_an_empty_search(monkeypatch):
    retriever = object.__new__(dr.MediaDBRetriever)
    retriever.media_db = SimpleNamespace(backend_type=dr.BackendType.POSTGRESQL)
    retriever.config = dr.RetrievalConfig(use_fts=True, use_vector=False)

    def unavailable(*args, **kwargs):
        raise ConnectionError("private-database-path query-secret")

    monkeypatch.setattr(dr, "search_media", unavailable)
    with pytest.raises(dr.RAGDatabaseError) as failure:
        await retriever.retrieve("Rowan", allowed_media_ids=[3])
    assert "private-database-path" not in str(failure.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("successful_component", ["fts", "vector", "empty", "neither"])
async def test_media_hybrid_preserves_documents_when_database_component_fails(
    monkeypatch, successful_component
):
    retriever = object.__new__(dr.MediaDBRetriever)
    retriever.media_db = SimpleNamespace(backend_type=dr.BackendType.POSTGRESQL)
    retriever.config = dr.RetrievalConfig(max_results=3)

    def unavailable(*args, **kwargs):
        raise ConnectionError("private-database-path query-secret")

    async def success(*args, **kwargs):
        return _docs()

    async def vector(*args, **kwargs):
        if successful_component == "vector":
            return _docs()
        if successful_component == "empty":
            return []
        raise dr.RAGDatabaseError("Vector search failed.")

    monkeypatch.setattr(dr, "search_media", unavailable)
    monkeypatch.setattr(retriever, "_retrieve_vector", vector)
    if successful_component == "fts":
        monkeypatch.setattr(retriever, "_retrieve_fts", success)

    if successful_component in {"empty", "neither"}:
        with pytest.raises(dr.RAGDatabaseError) as failure:
            await retriever.retrieve_hybrid("Rowan", allowed_media_ids=[3])
        assert "private-database-path" not in str(failure.value)
    else:
        documents = await retriever.retrieve_hybrid("Rowan", allowed_media_ids=[3])
        assert [document.id for document in documents] == ["doc-1", "doc-2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["credentials", "provider", "cancelled"])
async def test_media_hybrid_propagates_security_provider_and_cancellation_errors(
    monkeypatch, failure_kind
):
    from tldw_Server_API.app.core.AuthNZ.byok_runtime import ByokResolutionError

    failures = {
        "credentials": ByokResolutionError("invalid_provider_credentials", "openai"),
        "provider": dr.ChatAPIError("Provider unavailable"),
        "cancelled": asyncio.CancelledError(),
    }
    failure = failures[failure_kind]
    retriever = object.__new__(dr.MediaDBRetriever)
    retriever.config = dr.RetrievalConfig(max_results=3)
    retriever.credential_runtime = _CredentialRuntime("openai")

    async def success(*args, **kwargs):
        return _docs()

    async def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(retriever, "_retrieve_fts", success)
    monkeypatch.setattr(retriever, "_retrieve_vector", fail)
    with pytest.raises(type(failure)):
        await retriever.retrieve_hybrid("Rowan")


@pytest.mark.asyncio
async def test_media_scoped_model_override_resolves_its_actual_hosted_provider(monkeypatch):
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create

    runtime = _CredentialRuntime("openai")
    config = {
        "embedding_config": {
            "default_model_id": "huggingface:local-model",
            "models": {
                "huggingface:local-model": SimpleNamespace(provider="huggingface"),
                "openai:text-embedding-3-small": SimpleNamespace(provider="openai"),
            },
        }
    }

    class _VectorStore:
        _initialized = True

        async def search(self, **kwargs):
            return []

    retriever = object.__new__(dr.MediaDBRetriever)
    retriever.vector_store = _VectorStore()
    retriever.user_id = "42"
    retriever.config = dr.RetrievalConfig(max_results=3, use_vector=True, use_fts=False)
    retriever.credential_runtime = runtime
    monkeypatch.setattr(
        retriever,
        "_resolve_scoped_query_embedding_override",
        lambda **kwargs: "openai:text-embedding-3-small",
    )
    monkeypatch.setattr(Embeddings_Create, "get_embedding_config", lambda: config)
    calls = _record_runtime_embeddings(monkeypatch)

    await retriever._retrieve_vector(
        "alpha",
        index_namespace="runtime-index",
        allowed_media_ids=[7],
    )

    assert runtime.resolved == ["openai"]
    assert runtime.resolved_models == ["text-embedding-3-small"]
    assert [(c["provider"], c["model_id"], c["api_key"], c["api_url"], c["credentials"]) for c in calls] == [
        ("openai", "openai:text-embedding-3-small", None, None, runtime.handle)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_name", ["local_api", "local"])
async def test_media_scoped_remote_local_uses_exact_selected_deployment(
    monkeypatch,
    provider_name,
):
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create

    runtime = _CredentialRuntime("openai")
    config = {
        "embedding_config": {
            "default_model_id": f"{provider_name}:default-model",
            "models": {
                f"{provider_name}:default-model": SimpleNamespace(
                    provider=provider_name,
                    api_url="https://default-local.example/embeddings",
                    api_key="default-key-must-not-be-used",
                ),
                f"{provider_name}:scoped-model": SimpleNamespace(
                    provider=provider_name,
                    api_url="https://scoped-local.example/embeddings",
                    api_key="scoped-runtime-key",
                ),
            },
        }
    }

    class _VectorStore:
        _initialized = True

        async def search(self, **kwargs):
            return []

    retriever = object.__new__(dr.MediaDBRetriever)
    retriever.vector_store = _VectorStore()
    retriever.user_id = "42"
    retriever.config = dr.RetrievalConfig(max_results=3, use_vector=True, use_fts=False)
    retriever.credential_runtime = runtime
    monkeypatch.setattr(
        retriever,
        "_resolve_scoped_query_embedding_override",
        lambda **kwargs: f"{provider_name}:scoped-model",
    )
    monkeypatch.setattr(Embeddings_Create, "get_embedding_config", lambda: config)
    calls = _record_runtime_embeddings(monkeypatch)

    await retriever._retrieve_vector(
        "alpha",
        index_namespace="runtime-index",
        allowed_media_ids=[7],
    )

    assert runtime.resolved == []
    assert runtime.marked == []
    assert [
        (c["provider"], c["model_id"], c["api_key"], c["api_url"], c["cache_scope_sensitive"], c["credentials"])
        for c in calls
    ] == [
        (
            "local_api", "local_api:scoped-model", "scoped-runtime-key", "https://scoped-local.example/embeddings",
            True, None,
        )
    ]


@pytest.mark.asyncio
async def test_direct_media_retriever_keeps_legacy_embedding_provider_failure(monkeypatch):
    from tldw_Server_API.app.core.Embeddings import provider_runtime

    _embedding_config(monkeypatch, "openai:text-embedding-3-small")
    # The runtime's bounded authentication failure on the server path.
    _record_runtime_embeddings(monkeypatch, provider_runtime._EmbeddingProviderAuthenticationHTTPException(401))

    retriever = object.__new__(dr.MediaDBRetriever)
    retriever.vector_store = SimpleNamespace(_initialized=True)
    retriever.user_id = "42"
    retriever.config = dr.RetrievalConfig(max_results=3, use_vector=True, use_fts=False)
    retriever.credential_runtime = None
    retriever.vector_warnings = set()

    assert await retriever._retrieve_vector("alpha", index_namespace="legacy-index") == []
    assert retriever.vector_warnings == {"unavailable"}
