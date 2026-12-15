"""TASK-13950.222 / .221: the async direct callers embed through ``create_embeddings_batch_async``.

Each caller gets one test that it calls the shared batch function with the resolved provider and model, and one that an
admin-denied model is refused (403) before any engine call.
"""

import threading

import pytest
from fastapi import HTTPException

import tldw_Server_API.app.core.Embeddings.engine_execution as engine_execution
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.Embeddings import provider_runtime
from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
    LLMProviderOverride,
    set_llm_provider_overrides_cache_for_tests,
)
from tldw_Server_API.tests.helpers.embedding_policy import provider_503, record_runtime_calls

pytestmark = pytest.mark.unit

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DENIED = {"error_code": "model_denied", "message": "The selected model is disabled by administrator policy."}


@pytest.fixture(autouse=True)
def _server_default(monkeypatch):
    monkeypatch.setitem(
        settings, "EMBEDDING_CONFIG", {"embedding_provider": "huggingface", "embedding_model": MODEL}
    )


@pytest.fixture
def calls(monkeypatch):
    seen: list[dict] = []

    async def fake(texts, provider, model_id=None, dimensions=None, **kwargs):
        seen.append({"texts": list(texts), "provider": provider, "model_id": model_id, **kwargs})
        return [[1.0, 0.0] for _ in texts]

    # The callers bind the name at import, so patch each module's own attribute (raising=True: a rename fails loudly).
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Transcript_TreeSegmentation
    from tldw_Server_API.app.core.RAG import rag_custom_metrics

    for module in (provider_runtime, rag_custom_metrics, Transcript_TreeSegmentation):
        monkeypatch.setattr(module, "create_embeddings_batch_async", fake)
    return seen


@pytest.fixture
def denied_model(monkeypatch):
    async def _engine(*_args, **_kwargs):
        raise AssertionError("denied model ran")

    monkeypatch.setattr(engine_execution, "run_engine_embeddings", _engine)
    set_llm_provider_overrides_cache_for_tests(
        {"huggingface": LLMProviderOverride(provider="huggingface", denied_models=[MODEL])}, healthy=True
    )


class _Chroma:
    def __init__(self, **_kwargs):
        pass

    def store_in_chroma(self, **_kwargs):
        pass


@pytest.fixture
def workflow_embed(monkeypatch):
    import tldw_Server_API.app.core.Embeddings.ChromaDB_Library as chroma_module

    monkeypatch.setattr(chroma_module, "ChromaDBManager", _Chroma)
    from tldw_Server_API.app.core.Workflows.adapters.utility.misc import run_embed_adapter

    return run_embed_adapter


@pytest.mark.asyncio
async def test_workflow_embed_adapter_uses_the_batch_function(calls, workflow_embed):
    result = await workflow_embed({"texts": ["a", "b"]}, {"user_id": "7"})
    assert result["upserted"] == 2
    assert [(c["texts"], c["provider"], c["model_id"], c["metadata"]) for c in calls] == [
        (["a", "b"], "huggingface", MODEL, {"user_id": "7"})
    ]


@pytest.mark.asyncio
async def test_workflow_embed_adapter_refuses_an_admin_denied_model(denied_model, workflow_embed):
    with pytest.raises(HTTPException) as exc:
        await workflow_embed({"texts": ["a"]}, {"user_id": "7"})
    assert (exc.value.status_code, exc.value.detail) == (403, DENIED)


CONFIG = {"embedding_config": {"default_model_id": f"huggingface:{MODEL}", "models": {}}}


@pytest.mark.asyncio
async def test_rag_diversity_metric_uses_the_batch_function(calls):
    from tldw_Server_API.app.core.RAG.rag_custom_metrics import RAGCustomMetrics

    await RAGCustomMetrics(CONFIG).evaluate_retrieval_diversity(["a", "b"])
    assert [(c["texts"], c["provider"], c["model_id"]) for c in calls] == [(["a", "b"], "huggingface", MODEL)]


@pytest.mark.asyncio
async def test_rag_diversity_metric_refuses_an_admin_denied_model(denied_model):
    from tldw_Server_API.app.core.RAG.rag_custom_metrics import RAGCustomMetrics

    with pytest.raises(HTTPException) as exc:
        await RAGCustomMetrics(CONFIG).evaluate_retrieval_diversity(["a", "b"])
    assert (exc.value.status_code, exc.value.detail) == (403, DENIED)


def _segmenter(**configs):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Transcript_TreeSegmentation import TreeSegmenter

    return TreeSegmenter(configs=configs, entries=[{"composite": "x", "speaker": "A"}], auto_embed=False)


@pytest.mark.asyncio
async def test_tree_segmenter_default_embedder_uses_the_batch_function(calls):
    vectors = await _segmenter(EMBEDDINGS_PROVIDER="huggingface", EMBEDDINGS_MODEL=MODEL)._default_embedder(["a", "b"])
    assert vectors == [[1.0, 0.0], [1.0, 0.0]]
    assert [(c["texts"], c["provider"], c["model_id"]) for c in calls] == [(["a", "b"], "huggingface", MODEL)]


@pytest.mark.asyncio
async def test_tree_segmenter_default_embedder_resolves_the_server_default(calls):
    await _segmenter()._default_embedder(["a"])
    assert [(c["provider"], c["model_id"]) for c in calls] == [("huggingface", MODEL)]


@pytest.mark.asyncio
async def test_tree_segmenter_default_embedder_refuses_an_admin_denied_model(denied_model):
    with pytest.raises(HTTPException) as exc:
        await _segmenter()._default_embedder(["a"])
    assert (exc.value.status_code, exc.value.detail) == (403, DENIED)


@pytest.fixture
def configured_local_api(monkeypatch):
    monkeypatch.setitem(
        settings, "EMBEDDING_CONFIG", {"embedding_provider": "local_api", "embedding_model": "nomic-embed-text"}
    )


@pytest.mark.asyncio
async def test_workflow_embed_adapter_defaults_to_the_configured_provider(calls, workflow_embed, configured_local_api):
    await workflow_embed({"texts": ["a"]}, {"user_id": "7"})
    assert [(c["provider"], c["model_id"]) for c in calls] == [("local_api", "nomic-embed-text")]


@pytest.mark.asyncio
async def test_tree_segmenter_defaults_to_the_configured_provider(calls, configured_local_api):
    await _segmenter()._default_embedder(["a"])
    assert [(c["provider"], c["model_id"]) for c in calls] == [("local_api", "nomic-embed-text")]


# ---- TASK-13950.222 (R6, M13): the synchronous constructor embeds on the shared loop thread ----------------------


def test_sync_tree_segmenter_embeds_on_the_shared_loop_thread(monkeypatch):
    import asyncio

    from tldw_Server_API.app.core.Embeddings import sync_loop_thread
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Transcript_TreeSegmentation import TreeSegmenter

    runtime_calls = record_runtime_calls(monkeypatch)
    sync_loop_thread.get_bridge()  # started first: the bridge builds its own loop on the caller's thread
    created: list[str] = []
    new_event_loop = asyncio.new_event_loop

    def recording_new_event_loop():
        created.append(threading.current_thread().name)
        return new_event_loop()

    monkeypatch.setattr(asyncio, "new_event_loop", recording_new_event_loop)

    segmenter = TreeSegmenter(configs={}, entries=[{"composite": "x", "speaker": "A"}, {"composite": "y", "speaker": "B"}])

    assert [block["embedding"] for block in segmenter.blocks] == [[1.0, 0.0], [1.0, 0.0]]
    assert [(c["provider"], c["model_id"], c["thread"]) for c in runtime_calls] == [
        ("huggingface", MODEL, "embeddings-sync-loop")
    ]
    assert created == []  # no throwaway loop in the caller


def test_tree_segmenter_degrades_on_a_provider_503_as_before(monkeypatch):
    from tldw_Server_API.app.core.Embeddings.sync_loop_thread import EmbeddingsBridgeError

    attempts = provider_503(monkeypatch)

    with pytest.raises(EmbeddingsBridgeError) as failed:
        _segmenter_embedding()

    assert (failed.value.code, failed.value.status_code) == ("upstream", 503)
    assert attempts == ["huggingface", "huggingface"]  # the existing two attempts


def test_sync_tree_segmenter_refuses_an_admin_denied_model(denied_model):
    with pytest.raises(HTTPException) as exc:
        _segmenter_embedding()
    assert (exc.value.status_code, exc.value.detail) == (403, DENIED)


def _segmenter_embedding():
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Transcript_TreeSegmentation import TreeSegmenter

    return TreeSegmenter(configs={}, entries=[{"composite": "x", "speaker": "A"}])
