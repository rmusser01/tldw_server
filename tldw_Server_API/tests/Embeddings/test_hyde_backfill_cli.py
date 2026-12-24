import argparse
import asyncio
from types import SimpleNamespace

import pytest

from Helper_Scripts import hyde_backfill
from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as summarization
from tldw_Server_API.app.core.Metrics import get_metrics_registry


class _DummySettings(dict):
    def get(self, key, default=None):
        return super().get(key, default)


class _FakeAdapter:
    def __init__(self):
        self.config = SimpleNamespace(embedding_dim=3, store_type="chromadb")
        self.upserts = []
        self._pages_returned = 0

    async def initialize(self):
        return None

    async def list_vectors_paginated(self, collection_name, limit, offset, filter):
        if self._pages_returned:
            return {"items": []}
        self._pages_returned += 1
        return {
            "items": [
                {
                    "id": "chunk-1",
                    "content": "Chunk content for embedding.",
                    "metadata": {
                        "chunk_id": "chunk-1",
                        "embedder_name": "huggingface",
                        "embedder_version": "test-model",
                        "language": "english",
                    },
                }
            ]
        }

    async def upsert_vectors(self, collection_name, ids, vectors, documents, metadatas):
        self.upserts.append((collection_name, list(ids), list(vectors), list(documents), list(metadatas)))
        return None


@pytest.mark.unit
@pytest.mark.parametrize("case", ["valid", "oversized", "format", "error", "truncated", "legacy_error"])
def test_hyde_backfill_embeds_real_vectors(monkeypatch, case):
    adapter = _FakeAdapter()
    registry = get_metrics_registry()
    registry.values.pop("hyde_questions_generated_total", None)
    registry.values.pop("hyde_generation_failures_total", None)
    registry.values.pop("hyde_vectors_written_total", None)

    # Patch settings to a lightweight dict
    dummy_settings = _DummySettings(
        {
            "SINGLE_USER_FIXED_ID": "1",
            "HYDE_QUESTIONS_PER_CHUNK": 2,
            "HYDE_PROVIDER": "ollama",
            "HYDE_MODEL": "gpt-hyde",
            "HYDE_TEMPERATURE": 0.0,
            "HYDE_MAX_TOKENS": 32,
            "HYDE_LANGUAGE": "auto",
            "HYDE_PROMPT_VERSION": 1,
            "EMBEDDINGS_MODEL_STORAGE_DIR": "./models/embedding_models_data/",
            "EMBEDDINGS_DEFAULT_PROVIDER": "huggingface",
            "EMBEDDINGS_DEFAULT_MODEL_ID": "test-model",
        }
    )
    monkeypatch.setattr("tldw_Server_API.app.core.config.settings", dummy_settings, raising=False)

    # Patch vector store factory to return fake adapter
    monkeypatch.setattr(
        "tldw_Server_API.app.core.RAG.rag_service.vector_stores.factory.VectorStoreFactory.create_from_settings",
        lambda _settings, user_id=None: adapter,
    )

    questions = ["Which sources explain the observed pattern?", "How does the pattern change over time?"]
    calls = []
    embedded = []

    def chat(request, timeout=None):
        calls.append(request)
        if case == "error":
            return {"error": {"message": "Can you retry the request later?"}}
        content = {
            "valid": "1. " + questions[0] + "\n2. " + questions[0] + "\n3. " + questions[1],
            "format": "This is a sentence without a question mark.\nWhy?",
            "oversized": "Why " + "x" * 180 + " now?\n" + "a " * 25 + "word?",
            "legacy_error": "Error: Could you try that request again?",
            "truncated": questions[0],
        }[case]
        reason = "length" if case == "truncated" else "stop"
        return {"choices": [{"message": {"content": content}, "finish_reason": reason}]}

    def get_adapter(name):
        return SimpleNamespace(chat=chat) if name == "ollama" else None

    monkeypatch.setattr(summarization, "get_registry", lambda: SimpleNamespace(get_adapter=get_adapter))

    def _fake_create(texts, app_config, model_id_override):
        embedded.extend(texts)
        return [[float(idx + 1), 0.1 * (idx + 1), 0.01 * (idx + 1)] for idx, _ in enumerate(texts)]

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create.create_embeddings_batch",
        _fake_create,
    )

    args = argparse.Namespace(user_id="1", collection="demo", page_size=10, dry_run=False)
    rc = asyncio.run(hyde_backfill._run(args))

    assert rc == 0
    assert len(calls) == 1
    if case != "valid":
        assert not embedded
        assert not adapter.upserts
        return
    request = calls[0]
    assert request["max_tokens"] == 32
    assert request["model"] == "gpt-hyde"
    assert request["temperature"] == 0.0
    assert "in english" in request["messages"][0]["content"]
    assert embedded == questions
    assert adapter.upserts, "Expected HYDE vectors to be written"
    _, ids, vectors, documents, metadatas = adapter.upserts[0]
    assert documents == questions
    assert all(vec[0] != 0.0 for vec in vectors), "Vectors should not be zero placeholders"
    assert all(":q:" in vid for vid in ids)
    assert len(documents) == len(vectors) == len(metadatas)
    for meta in metadatas:
        assert meta["language"] == "english"
        assert meta["hyde_generator"] == "ollama:gpt-hyde"
        assert meta.get("kind") == "hyde_q"
        assert meta.get("question_hash"), "question_hash should be recorded"
    stats = registry.get_metric_stats(
        "hyde_questions_generated_total",
        labels={"provider": "ollama", "model": "gpt-hyde", "source": "backfill"},
    )
    assert stats and stats.get("sum") == 2
    vector_stats = registry.get_metric_stats("hyde_vectors_written_total", labels={"store": "chromadb"})
    assert vector_stats and vector_stats.get("sum") == 2
    assert not registry.get_metric_stats("hyde_generation_failures_total")
