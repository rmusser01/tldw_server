"""TASK-13950.222 part 2 / .221: HyDE, Media DB vector search, batch clustering, multi-vector passages and eval
indexes embed through ``provider_runtime.create_embeddings_batch_async``.

Call-shape tests patch the batch function. Denial tests prime the override store, pin ``[Embeddings]`` to an openai
default with no key, and replace the engine and ``Embeddings_Create.create_embeddings_batch`` with recorders that are
asserted empty afterwards (a raising stub would be swallowed by the optional stages). No test reaches a provider.
"""

from __future__ import annotations

import asyncio
import contextlib
from threading import get_ident
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

import tldw_Server_API.app.core.Embeddings.engine_execution as engine_execution
from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.Embeddings import provider_runtime
from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create
from tldw_Server_API.app.core.Evaluations import eval_runner
from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
    LLMProviderOverride,
    set_llm_provider_overrides_cache_for_tests,
)
from tldw_Server_API.app.core.RAG.rag_service import advanced_retrieval as ar
from tldw_Server_API.app.core.RAG.rag_service import database_retrievers as dr
from tldw_Server_API.app.core.RAG.rag_service import hyde
from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document
from tldw_Server_API.tests.provider_credential_test_helpers import issue_provider_call_credentials_async

pytestmark = pytest.mark.unit

MODEL = "text-embedding-3-small"
QUALIFIED = f"openai:{MODEL}"
DENIED = {"error_code": "model_denied", "message": "The selected model is disabled by administrator policy."}
UNAVAILABLE = HTTPException(status_code=503, detail="Embedding service error")


@pytest.fixture(autouse=True)
def _openai_default(monkeypatch):
    # The configured server default every caller reads; no key, so nothing could reach a provider.
    monkeypatch.setitem(settings, "EMBEDDING_CONFIG", {"embedding_provider": "openai", "embedding_model": MODEL})


class Runtime:
    """A credential runtime whose handles are runtime-issued; records resolutions and marks."""

    def __init__(self, base_url: str = "https://user-embeddings.example/v1") -> None:
        self.base_url = base_url
        self.handle = None
        self.resolved: list[tuple[str, str | None]] = []
        self.marked: list[Any] = []

    async def resolve(self, provider: str, *, model: str | None = None):
        self.resolved.append((provider, model))
        if self.handle is None:
            section = "openai_api" if provider == "openai" else f"{provider}_api"
            self.handle = await issue_provider_call_credentials_async(
                provider, api_key="runtime-embedding-key", app_config={section: {"api_base_url": self.base_url}}, model=model
            )
        return self.handle

    async def mark_used(self, handle: Any) -> None:
        self.marked.append(handle)


@pytest.fixture
def rt_calls(monkeypatch):
    """Replace the runtime batch function; each call's arguments are recorded."""
    calls: list[dict[str, Any]] = []

    async def fake(texts, provider, model_id=None, dimensions=None, api_key=None, api_url=None, metadata=None,
                   cache_scope_sensitive=False, *, credentials=None):
        calls.append({
            "texts": list(texts), "provider": provider, "model_id": model_id, "api_key": api_key, "api_url": api_url,
            "cache_scope_sensitive": cache_scope_sensitive, "credentials": credentials,
        })
        return [_vector(i) for i in range(len(texts))]

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", fake)
    return calls


def _vector(index: int) -> list[float]:
    """Orthogonal vectors, so batch clustering keeps distinct queries apart."""
    return [1.0, 0.0] if index % 2 == 0 else [0.0, 1.0]


@pytest.fixture
def recorders(monkeypatch):
    """The engine and the sync engine entry; a call means the model ran."""
    calls: list[tuple[str, list[str]]] = []

    async def engine(_provider, request):
        calls.append(("engine", list(request["input"])))
        return [[1.0, 0.0] for _ in request["input"]]

    def batch(texts, *_args, **_kwargs):
        calls.append(("create_embeddings_batch", list(texts)))
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(engine_execution, "run_engine_embeddings", engine)
    monkeypatch.setattr(Embeddings_Create, "create_embeddings_batch", batch)
    return calls


def _store(**override: Any) -> None:
    set_llm_provider_overrides_cache_for_tests({"openai": LLMProviderOverride(provider="openai", **override)}, healthy=True)


@pytest.fixture
def denied(recorders):
    _store(denied_models=[MODEL])
    return recorders


class _VectorStore:
    _initialized = True

    def __init__(self) -> None:
        self.searches: list[dict[str, Any]] = []

    async def search(self, **kwargs):
        self.searches.append(kwargs)
        return [SimpleNamespace(id="media-1", content="alpha media", metadata={}, score=0.9)]


def _media(vector_store=None, runtime=None) -> dr.MediaDBRetriever:
    retriever = object.__new__(dr.MediaDBRetriever)
    retriever.vector_store = vector_store or _VectorStore()
    retriever.user_id = "42"
    retriever.config = dr.RetrievalConfig(max_results=3, use_vector=True, use_fts=False)
    retriever.credential_runtime = runtime
    retriever.vector_warnings = set()
    return retriever


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", ["every search", "the first search"])
async def test_a_failed_vector_search_is_reported(recorders, failing):
    store = _VectorStore()
    found = store.search

    async def search(**kwargs):
        if failing == "every search" or not store.searches:
            store.searches.append(kwargs)
            raise RuntimeError("vector_busy")
        return await found(**kwargs)

    store.search = search
    media = _media(store)
    documents = await media._retrieve_vector("alpha", index_namespace="legacy-index")
    # The second search has no kind filter, so it makes up for the first.
    assert (len(documents), media.vector_warnings) == ((0, {"unavailable"}) if failing == "every search" else (1, set()))


@pytest.mark.asyncio
async def test_the_embedding_model_of_selected_sources_is_looked_up_off_the_event_loop(recorders, monkeypatch):
    threads = []
    media = _media()
    monkeypatch.setattr(media, "_resolve_scoped_query_embedding_override", lambda **_: threads.append(get_ident()))
    await media._retrieve_vector("alpha", index_namespace="legacy-index", allowed_media_ids=[1])
    assert threads and get_ident() not in threads


class _Notes:
    async def retrieve(self, query, **_kwargs):
        return [Document(id="note-1", content="healthy notes", metadata={}, score=0.8)]


def _multi(media: dr.MediaDBRetriever, runtime=None) -> dr.MultiDatabaseRetriever:
    retriever = object.__new__(dr.MultiDatabaseRetriever)
    retriever.retrievers = {DataSource.MEDIA_DB: media, DataSource.NOTES: _Notes()}
    retriever.credential_runtime = runtime
    return retriever


VECTOR_CONFIG = dr.RetrievalConfig(max_results=5, use_vector=True, use_fts=False)


def _docs() -> list[Document]:
    return [
        Document(id="doc-1", content="alpha beta gamma", metadata={}, score=0.5),
        Document(id="doc-2", content="delta epsilon zeta", metadata={}, score=0.4),
    ]


async def _fake_pipeline(**kwargs):
    return up.UnifiedSearchResult(documents=[], query=kwargs["query"])


@pytest.fixture
def clustering(monkeypatch):
    """Batch clustering on (test mode turns it off); the per-query pipeline is recorded."""
    queries: list[str] = []

    async def pipeline(**kwargs):
        queries.append(kwargs["query"])
        return await _fake_pipeline(**kwargs)

    monkeypatch.setattr(up, "_shared_is_test_mode", lambda: False)
    monkeypatch.delenv("RAG_BATCH_DISABLE_CLUSTERING", raising=False)
    monkeypatch.setattr(up, "unified_rag_pipeline", pipeline)
    return queries


# --------------------------------------------------------------------------- call shapes


@pytest.mark.asyncio
async def test_hyde_embed_text_runs_through_the_runtime_with_the_handle(rt_calls):
    runtime = Runtime()
    assert await hyde.embed_text("hosted", credential_runtime=runtime) == [1.0, 0.0]
    assert runtime.resolved == [("openai", MODEL)]
    assert rt_calls == [{
        "texts": ["hosted"], "provider": "openai", "model_id": QUALIFIED, "api_key": None, "api_url": None,
        "cache_scope_sensitive": True, "credentials": runtime.handle,
    }]
    assert runtime.marked == [runtime.handle]


def _local_config(provider_name: str) -> dict[str, Any]:
    return {
        "embedding_config": {
            "default_model_id": f"{provider_name}:runtime-model",
            "models": {
                f"{provider_name}:runtime-model": SimpleNamespace(
                    provider=provider_name, api_url="https://runtime-local.example/embeddings", api_key="local-key"
                ),
            },
        }
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("with_runtime", [True, False])
async def test_hyde_local_alias_runs_as_local_api(rt_calls, monkeypatch, with_runtime):
    monkeypatch.setattr(Embeddings_Create, "get_embedding_config", lambda: _local_config("local"))
    runtime = Runtime() if with_runtime else None
    assert await hyde.embed_text("local", credential_runtime=runtime) == [1.0, 0.0]
    assert rt_calls == [{
        "texts": ["local"], "provider": "local_api", "model_id": "local_api:runtime-model", "api_key": "local-key",
        "api_url": "https://runtime-local.example/embeddings", "cache_scope_sensitive": with_runtime,
        "credentials": None,
    }]
    assert runtime is None or (runtime.resolved, runtime.marked) == ([], [])


@pytest.mark.asyncio
async def test_hyde_marks_the_handle_after_a_cancelled_call_finishes(monkeypatch):
    started, release = asyncio.Event(), asyncio.Event()

    async def slow(texts, provider, model_id=None, *args, **kwargs):
        started.set()
        await release.wait()
        return [[0.5, 0.5]]

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", slow)
    runtime = Runtime()
    task = asyncio.create_task(hyde.embed_text("cancelled", credential_runtime=runtime))
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    await asyncio.sleep(0)
    assert runtime.marked == []
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    assert runtime.marked == [runtime.handle]


@pytest.mark.asyncio
async def test_media_vector_search_runs_through_the_runtime(rt_calls):
    runtime = Runtime()
    store = _VectorStore()
    documents = await _media(store, runtime)._retrieve_vector("alpha", index_namespace="runtime-index")
    assert [document.id for document in documents] == ["media-1"]
    assert store.searches[0]["query_vector"] == [1.0, 0.0]
    assert [(c["texts"], c["provider"], c["model_id"], c["credentials"]) for c in rt_calls] == [
        (["alpha"], "openai", QUALIFIED, runtime.handle)
    ]
    assert runtime.marked == [runtime.handle]


class _ScopedStore(_VectorStore):
    """A collection whose chunk metadata names the model they were embedded with; users can write that metadata."""

    def __init__(self, provider: str, model: str) -> None:
        super().__init__()
        metadatas = [{"media_id": "5", "embedding_provider": provider, "embedding_model": model}]
        collection = SimpleNamespace(get=lambda **_kwargs: {"metadatas": metadatas})
        self.manager = SimpleNamespace(get_collection=lambda _name: collection)

    async def search(self, **kwargs):
        self.searches.append(kwargs)
        return [SimpleNamespace(id="media_5_chunk_0", content="scoped media", metadata={"media_id": "5"}, score=0.9)]


@pytest.mark.asyncio
async def test_media_vector_search_never_embeds_with_an_unconfigured_scoped_model(rt_calls):
    store = _ScopedStore("huggingface", "evil/stella-x")
    documents = await _media(store)._retrieve_vector("unconfigured scoped model", index_namespace="store", allowed_media_ids=[5])
    assert documents == []
    assert rt_calls == []
    assert store.searches == []


@pytest.mark.asyncio
async def test_media_vector_search_embeds_with_a_configured_scoped_model(rt_calls):
    store = _ScopedStore("huggingface", "sentence-transformers/all-MiniLM-L6-v2")
    documents = await _media(store)._retrieve_vector("configured scoped model", index_namespace="store", allowed_media_ids=[5])
    assert [document.id for document in documents] == ["media_5_chunk_0"]
    assert [(c["provider"], c["model_id"]) for c in rt_calls] == [
        ("huggingface", "huggingface:sentence-transformers/all-MiniLM-L6-v2")
    ]


@pytest.mark.asyncio
async def test_batch_clustering_runs_through_the_runtime(rt_calls, clustering):
    runtime = Runtime()
    results = await up.unified_batch_pipeline(["first question", "second question"], credential_runtime=runtime)
    assert [result.query for result in results] == ["first question", "second question"]
    assert [(c["texts"], c["provider"], c["model_id"], c["credentials"]) for c in rt_calls] == [
        (["first question", "second question"], "openai", QUALIFIED, runtime.handle)
    ]
    assert runtime.marked == [runtime.handle]


@pytest.mark.asyncio
async def test_multi_vector_uses_the_embeddings_default_model(rt_calls):
    runtime = Runtime()
    result = await ar.apply_multi_vector_passages("alpha", _docs(), credential_runtime=runtime)
    assert result
    assert set(runtime.resolved) == {("openai", MODEL)}
    assert {(c["provider"], c["model_id"]) for c in rt_calls} == {("openai", QUALIFIED)}
    assert rt_calls[0]["texts"] == ["alpha"]
    assert all(c["credentials"] is runtime.handle for c in rt_calls)


@pytest.mark.asyncio
async def test_multi_vector_in_process_hf_resolves_no_credential(rt_calls, monkeypatch):
    hf_model = "sentence-transformers/all-MiniLM-L6-v2"
    monkeypatch.setitem(settings, "EMBEDDING_CONFIG", {"embedding_provider": "huggingface", "embedding_model": hf_model})
    runtime = Runtime()
    assert await ar.apply_multi_vector_passages("alpha", _docs(), credential_runtime=runtime)
    assert runtime.resolved == []
    assert {(c["provider"], c["model_id"], c["api_key"], c["api_url"], c["credentials"]) for c in rt_calls} == {
        ("huggingface", f"huggingface:{hf_model}", None, None, None)
    }


class _EvalVectors:
    def __init__(self) -> None:
        self.collections: dict[str, list[Any]] = {}

    async def initialize(self):
        return None

    async def create_collection(self, name, **_kwargs):
        self.collections.setdefault(name, [])

    async def upsert_vectors(self, name, ids, vectors, documents, metadatas):
        self.collections[name].extend(vectors)

    async def delete_collection(self, name):
        self.collections.pop(name, None)

    async def close(self):
        return None


CORPUS_SAMPLE = {"input": {"question": "alpha?", "corpus": ["Alpha is the first letter. It starts the alphabet."]}}


@pytest.fixture
def eval_harness(tmp_path, monkeypatch):
    runner = eval_runner.EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    runner._rag_evaluator = AsyncMock()
    runner._rag_evaluator.evaluate.return_value = {"metrics": {}, "overall_score": 0.5}
    vectors = _EvalVectors()
    pipeline = AsyncMock(return_value={"documents": [], "generated_answer": "answer", "timings": {}})
    monkeypatch.setattr(eval_runner, "create_from_settings_for_user", lambda *_args, **_kwargs: vectors)
    monkeypatch.setattr(eval_runner, "run_rag_pipeline", pipeline)

    async def run(rag_pipeline: dict[str, Any], samples: list[dict[str, Any]]):
        spec = {"sub_type": "rag_pipeline", "rag_pipeline": {"custom_metrics": False, **rag_pipeline}}
        eval_id = runner.db.create_evaluation("k", "model_graded", spec, created_by="7")
        run_id = runner.db.create_run(eval_id)
        with contextlib.suppress(Exception):
            await runner._execute_evaluation(run_id, eval_id, {"dataset_override": {"samples": samples}})
        return runner.db.get_run(run_id)

    return SimpleNamespace(runner=runner, vectors=vectors, pipeline=pipeline, run=run)


@pytest.mark.asyncio
async def test_ephemeral_index_runs_through_the_runtime(rt_calls, eval_harness):
    stats = await eval_harness.runner._build_ephemeral_index(
        collection_name="k-index", samples=[CORPUS_SAMPLE], chunking_cfg={}, user_id="7"
    )
    assert stats["total_chunks"] >= 1
    assert [(c["provider"], c["model_id"], c["credentials"]) for c in rt_calls] == [("openai", QUALIFIED, None)]
    assert eval_harness.vectors.collections["k-index"] == [_vector(i) for i in range(len(rt_calls[0]["texts"]))]


# --------------------------------------------------------------------------- P1: no key or URL on the server path


def _p1_config() -> dict[str, Any]:
    # An openai spec that carries a URL: the server path must still pass neither key nor URL.
    return {
        "embedding_config": {
            "default_model_id": QUALIFIED,
            "models": {QUALIFIED: SimpleNamespace(provider="openai", api_url="https://configured.example/v1", api_key="k")},
        }
    }


def _p1_hf_config() -> dict[str, Any]:
    return {
        "embedding_config": {
            "default_model_id": "huggingface:org/model",
            "models": {"huggingface:org/model": SimpleNamespace(provider="huggingface")},
        }
    }


async def _call_hyde(_harness):
    await hyde.embed_text("p1")


async def _call_media(_harness):
    await _media()._retrieve_vector("p1", index_namespace="p1-index")


async def _call_clustering(_harness):
    await up.unified_batch_pipeline(["p1 first", "p1 second"])


async def _call_multi_vector(_harness):
    await ar.apply_multi_vector_passages("p1", _docs())


async def _call_eval_index(harness):
    await harness.runner._build_ephemeral_index(collection_name="p1", samples=[CORPUS_SAMPLE], chunking_cfg={}, user_id="7")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call", [_call_hyde, _call_media, _call_clustering, _call_multi_vector, _call_eval_index],
    ids=["hyde", "media", "clustering", "multi_vector", "eval_index"],
)
async def test_server_path_callers_pass_no_key_or_url(rt_calls, clustering, eval_harness, monkeypatch, call):
    for config in (_p1_config(), _p1_hf_config()):
        monkeypatch.setattr(Embeddings_Create, "get_embedding_config", lambda config=config: config)
        rt_calls.clear()
        await call(eval_harness)
        assert rt_calls
        assert {(c["api_key"], c["api_url"], c["credentials"]) for c in rt_calls} == {(None, None, None)}


# --------------------------------------------------------------------------- kept behaviour (I3, R-I1)


@pytest.mark.asyncio
async def test_server_path_failure_keeps_partial_success(monkeypatch):
    async def unavailable(*_args, **_kwargs):
        raise UNAVAILABLE

    def engine_failure(*_args, **_kwargs):
        raise RuntimeError("in-process model failed")

    monkeypatch.setitem(settings, "EMBEDDING_CONFIG", {"embedding_provider": "huggingface", "embedding_model": "org/model"})
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", unavailable)
    monkeypatch.setattr(Embeddings_Create, "create_embeddings_batch", engine_failure)
    runtime = Runtime()

    documents = await _multi(_media(runtime=runtime), runtime).retrieve("alpha", config=VECTOR_CONFIG)

    assert [document.id for document in documents] == ["note-1"]
    assert runtime.resolved == []


@pytest.mark.asyncio
async def test_local_api_runtime_auth_failure_stays_typed(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.Chat.Chat_Deps import ChatAuthenticationError
    from tldw_Server_API.app.core.RAG.rag_service.streaming_executor import classify_rag_provider_error

    seen: list[str] = []

    class _Unauthorized:
        status_code = 401

        def json(self):
            return {}

        def raise_for_status(self):
            raise http_client.NetworkError("401 Unauthorized")

        def close(self):
            return None

    def fetch(**kwargs):
        seen.append(kwargs["url"])
        return _Unauthorized()

    monkeypatch.setattr(Embeddings_Create, "_EMBEDDINGS_STORAGE_ALLOWLIST_ROOT", tmp_path.resolve())
    monkeypatch.setitem(settings, "EMBEDDINGS_MODEL_STORAGE_DIR", str(tmp_path))
    monkeypatch.setattr(http_client, "fetch", fetch)
    monkeypatch.setattr(Embeddings_Create, "get_embedding_config", lambda: _local_config("local_api"))

    with pytest.raises(ChatAuthenticationError) as exc:
        await _media(runtime=Runtime())._retrieve_vector("alpha", index_namespace="runtime-index")

    assert seen == ["https://runtime-local.example/embeddings"]
    assert classify_rag_provider_error(exc.value)[:2] == ("provider_authentication_failed", 502)


# --------------------------------------------------------------------------- admin denials (.221)


@pytest.mark.asyncio
async def test_hyde_degrades_on_an_admin_denied_model(denied):
    stage_metadata: dict[str, Any] = {}
    assert await hyde.embed_text("denied hyde", stage_metadata=stage_metadata) is None
    assert stage_metadata == {"embedding_coverage": "degraded", "failure_code": "model_denied"}
    assert denied == []


@pytest.mark.asyncio
async def test_media_vector_search_refuses_an_admin_denied_model(denied):
    with pytest.raises(HTTPException) as exc:
        await _multi(_media()).retrieve("denied media", config=VECTOR_CONFIG)
    assert (exc.value.status_code, exc.value.detail) == (403, DENIED)
    assert denied == []


@pytest.fixture
def rt_spy(monkeypatch):
    """The real runtime batch function, counting the calls that reach it."""
    calls: list[str | None] = []
    real = provider_runtime.create_embeddings_batch_async

    async def spy(texts, provider, model_id=None, *args, **kwargs):
        calls.append(model_id)
        return await real(texts, provider, model_id, *args, **kwargs)

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", spy)
    return calls


@pytest.mark.asyncio
async def test_a_memo_hit_does_not_skip_an_admin_denial(recorders, rt_spy):
    media = _media()
    first = await media._retrieve_vector("memo query for the denial test", index_namespace="memo-index")
    assert [document.id for document in first] == ["media-1"]
    _store(denied_models=[MODEL])
    with pytest.raises(HTTPException) as exc:
        await media._retrieve_vector("memo query for the denial test", index_namespace="memo-index")
    assert (exc.value.status_code, exc.value.detail) == (403, DENIED)
    assert rt_spy == [QUALIFIED]  # the second call was a memo hit: only the first reached the runtime


TAGGED = "nomic-embed-text:latest"  # an Ollama-style local_api model id: the tag follows a colon


@pytest.mark.asyncio
@pytest.mark.parametrize("warm", [False, True], ids=["miss", "memo_hit"])
async def test_a_tagged_model_is_refused_on_the_memo_and_the_miss_path(recorders, rt_spy, monkeypatch, warm):
    """The memo check and the runtime apply the policy to the same provider and model id (local_api, the tag kept)."""
    monkeypatch.setitem(
        settings,
        "EMBEDDING_CONFIG",
        {"embedding_provider": "local_api", "embedding_model": TAGGED, "embedding_api_url": "http://127.0.0.1:9/v1"},
    )
    query = f"tagged model query, {'memo hit' if warm else 'miss'}"
    media = _media()
    if warm:
        await media._retrieve_vector(query, index_namespace="tagged-index")
    runtime_calls, model_runs = len(rt_spy), len(recorders)
    set_llm_provider_overrides_cache_for_tests(
        {"local_api": LLMProviderOverride(provider="local_api", denied_models=[TAGGED])}, healthy=True
    )

    with pytest.raises(HTTPException) as exc:
        await media._retrieve_vector(query, index_namespace="tagged-index")

    assert (exc.value.status_code, exc.value.detail) == (403, DENIED)
    assert len(recorders) == model_runs  # the denied model did not run
    # A memo hit is refused before the runtime; a miss reaches the runtime, which refuses it.
    assert rt_spy[runtime_calls:] == ([] if warm else [f"local_api:{TAGGED}"])


@pytest.mark.asyncio
async def test_batch_clustering_degrades_on_an_admin_denied_model(denied, clustering):
    queries = ["first question", "second question", "third question"]
    results = await up.unified_batch_pipeline(queries)
    # Singleton clusters: merging near-duplicates needed the denied model, so every query runs.
    assert sorted(clustering) == sorted(queries)
    assert [result.query for result in results] == queries
    assert denied == []


@pytest.mark.asyncio
async def test_multi_vector_degrades_on_an_admin_denied_model(denied):
    stage_metadata: dict[str, Any] = {}
    documents = _docs()
    result = await ar.apply_multi_vector_passages("alpha", documents, stage_metadata=stage_metadata)
    assert [document.id for document in result] == ["doc-1", "doc-2"]
    assert stage_metadata == {"embedding_coverage": "degraded", "failure_code": "model_denied"}
    assert denied == []


DENIED_RUN = "model_denied: The selected model is disabled by administrator policy."


@pytest.mark.asyncio
async def test_ephemeral_index_denial_fails_the_run_with_the_code(denied, eval_harness):
    run = await eval_harness.run({"index_namespace": "denied-index"}, [CORPUS_SAMPLE])
    assert (run["status"], run["error_message"]) == ("failed", DENIED_RUN)
    eval_harness.pipeline.assert_not_called()
    assert denied == []


@pytest.mark.asyncio
async def test_eval_sample_denial_fails_the_run_with_the_code(denied, eval_harness, monkeypatch):
    async def pipeline_over_media(rcfg):
        # The eval pipeline's Media DB vector retrieval (no credential runtime in evaluations).
        documents = await _multi(_media()).retrieve(rcfg.request.query, config=VECTOR_CONFIG)
        return {"documents": documents, "generated_answer": "answer", "timings": {}}

    monkeypatch.setattr(eval_runner, "run_rag_pipeline", pipeline_over_media)
    run = await eval_harness.run({}, [{"input": {"question": "denied sample"}}])
    assert (run["status"], run["error_message"]) == ("failed", DENIED_RUN)
    eval_harness.runner._rag_evaluator.evaluate.assert_not_called()
    assert denied == []



@pytest.mark.asyncio
async def test_eval_config_400_records_the_reason(eval_harness, monkeypatch):
    """The runtime's own 400 (a bad embedding configuration) keeps its bounded reason, as the stream shows it."""
    async def misconfigured_pipeline(_rcfg):
        raise provider_runtime._EmbeddingsRequestRefused("Unknown provider: voyage-x")

    monkeypatch.setattr(eval_runner, "run_rag_pipeline", misconfigured_pipeline)
    run = await eval_harness.run({}, [{"input": {"question": "misconfigured sample"}}])
    assert (run["status"], run["error_message"]) == ("failed", "provider_request_invalid: Unknown provider: voyage-x")


@pytest.mark.asyncio
async def test_eval_service_sends_the_failure_webhook_on_a_refusal(tmp_path, monkeypatch):
    """A refused run ends the service's background task cleanly and sends the managed EVALUATION_FAILED webhook."""
    from tldw_Server_API.app.core.Evaluations.unified_evaluation_service import UnifiedEvaluationService
    from tldw_Server_API.app.core.Evaluations.webhook_manager import WebhookEvent

    monkeypatch.delenv("EVALUATIONS_TEST_DB_PATH", raising=False)
    service = UnifiedEvaluationService(str(tmp_path / "service.db"), enable_webhooks=True)
    service.runner._rag_evaluator = AsyncMock()
    events: list[tuple[Any, dict[str, Any]]] = []
    direct: list[tuple[Any, ...]] = []

    async def record_managed(**kwargs):
        events.append((kwargs["event"], kwargs["data"]))

    async def record_direct(*args, **_kwargs):
        direct.append(args)

    async def denied_pipeline(_rcfg):
        raise HTTPException(status_code=403, detail=DENIED)

    service.webhook_manager = SimpleNamespace(send_webhook=record_managed)
    monkeypatch.setattr(service.runner, "_send_webhook", record_direct)
    monkeypatch.setattr(eval_runner, "run_rag_pipeline", denied_pipeline)
    spec = {"sub_type": "rag_pipeline", "rag_pipeline": {"custom_metrics": False}}
    eval_id = service.db.create_evaluation("k", "model_graded", spec, created_by="7")
    run_id = service.db.create_run(eval_id)
    eval_config = {"webhook_url": "https://hooks.example/k", "dataset_override": {"samples": [{"input": {"question": "q"}}]}}

    task = asyncio.create_task(service._run_evaluation_async(run_id, eval_id, eval_config, "7"))
    await asyncio.wait({task})

    assert task.exception() is None  # nothing escapes the background task
    assert events == [(WebhookEvent.EVALUATION_FAILED, {"error": DENIED_RUN})]
    run = service.db.get_run(run_id)
    assert (run["status"], run["error_message"]) == ("failed", DENIED_RUN)

@pytest.mark.asyncio
async def test_ephemeral_index_503_fails_the_run_unscored(recorders, eval_harness, monkeypatch):
    async def unavailable(*_args, **_kwargs):
        raise UNAVAILABLE

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", unavailable)
    run = await eval_harness.run({"index_namespace": "unavailable-index"}, [CORPUS_SAMPLE])
    assert (run["status"], run["error_message"]) == (
        "failed", "embedding_index_failed: The evaluation index could not be built."
    )
    eval_harness.pipeline.assert_not_called()
    assert eval_harness.vectors.collections == {}  # the failed build's collection is deleted


@pytest.mark.asyncio
async def test_sample_denial_still_deletes_the_built_index(rt_calls, eval_harness, monkeypatch):
    async def denied_pipeline(_rcfg):
        raise HTTPException(status_code=403, detail=DENIED)

    monkeypatch.setattr(eval_runner, "run_rag_pipeline", denied_pipeline)
    run = await eval_harness.run({"index_namespace": "built-index", "cleanup_collections": True}, [CORPUS_SAMPLE])
    assert (run["status"], run["error_message"]) == ("failed", DENIED_RUN)
    assert len(rt_calls) == 1  # the index was built before the sample was refused
    assert eval_harness.vectors.collections == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_collections", [True, False], ids=["cleanup_collections=True", "cleanup_collections=False"])
async def test_failed_index_build_cleans_up_its_collection(denied, eval_harness, cleanup_collections):
    run = await eval_harness.run(
        {"index_namespace": "cleanup-index", "cleanup_collections": cleanup_collections}, [CORPUS_SAMPLE]
    )
    assert run["status"] == "failed"
    assert eval_harness.vectors.collections == {}


@pytest.mark.asyncio
async def test_index_namespace_without_corpus_still_runs(recorders, eval_harness):
    run = await eval_harness.run({"index_namespace": "no-corpus"}, [{"input": {"question": "no corpus"}}])
    assert run["status"] == "completed"
    assert eval_harness.pipeline.await_count == 1
    eval_harness.runner._rag_evaluator.evaluate.assert_awaited_once()
    assert recorders == []


# --------------------------------------------------------------------------- endpoints


@pytest.mark.asyncio
async def test_rag_search_answers_403_for_a_denied_embedding_model(denied, monkeypatch, tmp_path):
    store = _VectorStore()
    monkeypatch.setattr(dr, "create_from_settings_for_user", lambda *_args, **_kwargs: store)
    with pytest.raises(HTTPException) as exc:
        await up.unified_rag_pipeline(
            query="denied pipeline query",
            sources=["media_db"],
            search_mode="vector",
            media_db_path=str(tmp_path / "media.db"),
            user_id="42",
            enable_cache=False,
            enable_reranking=False,
            enable_generation=False,
        )
    assert (exc.value.status_code, exc.value.detail) == (403, DENIED)
    assert store.searches == []
    assert denied == []


@pytest.mark.asyncio
async def test_rag_stream_ends_with_the_refusal_code():
    from tldw_Server_API.app.core.RAG.rag_service.request_resolution import ResolvedRAGRequest
    from tldw_Server_API.app.core.RAG.rag_service.retrieval_plan import RetrievalPlan
    from tldw_Server_API.app.core.RAG.rag_service.streaming_executor import stream_rag_events

    request = ResolvedRAGRequest(
        query="stream query", strategy="standard",
        payload={"query": "stream query", "strategy": "standard", "sources": ["media_db"], "search_mode": "vector",
                 "top_k": 3, "min_score": 0.0, "enable_generation": False},
        index_namespace=None, rag_profile=None, user_id="1", feedback_user_id="1",
    )
    plan = RetrievalPlan(
        query="stream query", sources=("media_db",), search_mode="vector", top_k=3, min_score=0.0,
        index_namespace=None, collection_names={"media_db": "user_1_media_embeddings"},
    )

    async def refused(**_kwargs):
        raise HTTPException(status_code=403, detail=DENIED)

    events = [event async for event in stream_rag_events(
        resolved_request=request, retrieval_plan=plan, standard_pipeline=refused
    )]
    terminal = events[-1]
    assert (terminal["type"], terminal["code"], terminal["message"], terminal["status_code"]) == (
        "error", "model_denied", DENIED["message"], 403
    )



def test_stream_classifies_a_refusal_whose_detail_has_no_message():
    from tldw_Server_API.app.core.RAG.rag_service.streaming_executor import classify_rag_provider_error

    refusal = HTTPException(status_code=503, detail={"error_code": "missing_provider_credentials"})
    assert provider_runtime.is_embeddings_refusal(refusal)
    code, status_code, message = classify_rag_provider_error(refusal)
    assert (code, status_code) == ("missing_provider_credentials", 503)
    assert message  # a bounded fallback text, not a KeyError

@pytest.mark.asyncio
async def test_rag_batch_refusal_fails_the_batch(denied, monkeypatch):
    monkeypatch.setattr(up, "_shared_is_test_mode", lambda: False)

    async def refused(**_kwargs):
        raise HTTPException(status_code=403, detail=DENIED)

    monkeypatch.setattr(up, "unified_rag_pipeline", refused)
    with pytest.raises(HTTPException) as exc:
        await up.unified_batch_pipeline(["first batch query", "second batch query"])
    assert (exc.value.status_code, exc.value.detail) == (403, DENIED)
