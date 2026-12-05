"""Mounted agentic routes must apply the same bounded evidence to answers and stream context."""

import json
import threading

import pytest

from tldw_Server_API.tests.RAG_NEW.integration.test_rag_agentic_api import (
    client_with_agentic_overrides as client_with_agentic_overrides,
)


@pytest.fixture
def mounted_agentic(client_with_agentic_overrides, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import rag_unified
    from tldw_Server_API.app.core.RAG.rag_service import agentic_chunker
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

    source_text = "a source statement. " * 1000

    class Retriever:
        def __init__(self, *args, **kwargs):
            self.retrievers = {}

        async def retrieve(self, *args, **kwargs):
            return [
                Document(
                    id="limited", content=source_text, metadata={"title": "Source"}, source=DataSource.MEDIA_DB, score=1
                )
            ]

    generation = []

    async def stream(context, **kwargs):
        generation.extend(d.content for d in context.documents)

        async def tokens():
            yield "answer"

        context.stream_generator = tokens()
        context.metadata = {}
        return context

    agentic_chunker.clear_agentic_caches()
    monkeypatch.setattr(agentic_chunker, "MultiDatabaseRetriever", Retriever)
    monkeypatch.setattr(rag_unified, "MultiDatabaseRetriever", Retriever)
    monkeypatch.setattr(rag_unified, "generate_streaming_response", stream)
    return client_with_agentic_overrides, generation, source_text


def test_agentic_evidence_budget_survives_warm_cache_on_both_routes(mounted_agentic):
    client, generation, source_text = mounted_agentic
    payload = {
        "query": "source budget",
        "strategy": "agentic",
        "search_mode": "fts",
        "enable_generation": False,
        "agentic_enable_tools": True,
        "agentic_max_tokens_read": 1000,
    }

    def send():
        result = client.post("/api/v1/rag/search", json=payload)
        assert result.status_code == 200, result.text
        return result.json()["documents"][0]

    warm = send()
    assert 2000 < len(warm["content"]) <= 4000
    payload["agentic_max_tokens_read"] = 500
    limited = send()
    assert 0 < len(limited["content"]) <= 2000
    assert limited["content"] == source_text[: limited["metadata"]["provenance"][0]["end"]]
    payload["enable_generation"] = True
    with client.stream("POST", "/api/v1/rag/search/stream", json=payload) as response:
        assert response.status_code == 200
        events = [json.loads(line) for line in response.iter_lines() if line]
    spans = next(e for e in events if e["type"] == "spans")
    assert spans["provenance"] == limited["metadata"]["provenance"]
    assert generation == [limited["content"]]
    assert any(e["type"] == "delta" for e in events)


@pytest.mark.parametrize("streaming", [False, True])
def test_timed_routes_finish_before_provider_releases(mounted_agentic, monkeypatch, streaming):
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create

    client, generation, source_text = mounted_agentic
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    def slow(texts, config, override=None, **kwargs):
        entered.set()
        release.wait(2)
        finished.set()
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(
        Embeddings_Create,
        "get_embedding_config",
        lambda: {
            "embedding_config": {
                "default_model_id": "huggingface:fixture",
                "models": {"huggingface:fixture": {"provider": "huggingface", "model_name_or_path": "fixture"}},
            }
        },
    )
    monkeypatch.setattr(Embeddings_Create, "create_embeddings_batch", slow)
    payload = {
        "strategy": "agentic",
        "query": "slow lookup",
        "search_mode": "fts",
        "enable_generation": streaming,
        "agentic_enable_tools": True,
        "agentic_max_tokens_read": 500,
        "agentic_time_budget_sec": 0.1,
        "agentic_use_provider_embeddings_within": True,
    }
    try:
        if streaming:
            with client.stream("POST", "/api/v1/rag/search/stream", json=payload) as response:
                assert response.status_code == 200
                events = [json.loads(line) for line in response.iter_lines() if line]
            spans = next(e for e in events if e["type"] == "spans")["provenance"]
            (content,) = generation
        else:
            response = client.post("/api/v1/rag/search", json=payload)
            assert response.status_code == 200
            result = response.json()
            assert result["metadata"]["agentic_tool_status"] == "time_budget_exhausted"
            content = result["documents"][0]["content"]
            spans = result["metadata"]["provenance"]
        assert entered.is_set() and not finished.is_set()
        assert content == source_text[spans[0]["start"] : spans[0]["end"]]
        assert 0 < len(content) <= 2000
    finally:
        release.set()
