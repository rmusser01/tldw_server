"""TASK-13950.222: the Workflows semantic cache awaits the embeddings runtime's batch function (async entry)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tldw_Server_API.app.core.Workflows.adapters.rag import query as query_adapter
from tldw_Server_API.tests.helpers.embedding_policy import (
    DENIED_MODEL,
    provider_503,
    record_runtime_calls,
)

MODEL_ID = f"huggingface:{DENIED_MODEL}"
CONFIG = {
    "embedding_config": {
        "default_model_id": MODEL_ID,
        "models": {MODEL_ID: {"provider": "huggingface", "model_name_or_path": DENIED_MODEL}},
    }
}


@pytest.fixture
def cache_store(monkeypatch) -> MagicMock:
    """An empty cache collection behind a manager configured with one Hugging Face model."""
    collection = MagicMock()
    collection.query.return_value = {"distances": [[]], "metadatas": [[]], "documents": [[]]}
    manager = SimpleNamespace(default_embedding_model_id=MODEL_ID, user_embedding_config=CONFIG)
    monkeypatch.setattr(query_adapter, "_get_semantic_cache_collection", lambda _name, _user_id: (manager, collection))
    return collection


async def _check():
    return await query_adapter.run_semantic_cache_check_adapter({"query": "calm"}, {"user_id": "7"})


@pytest.mark.asyncio
async def test_cache_check_awaits_the_batch_function(cache_store, monkeypatch):
    runtime_calls = record_runtime_calls(monkeypatch)
    assert await _check() == {"cache_hit": False, "query": "calm"}

    (call,) = runtime_calls
    assert call["thread"] != "embeddings-sync-loop"  # awaited on the adapter's loop: no bridge
    assert (call["texts"], call["provider"], call["model_id"], call["api_key"], call["api_url"]) == (
        ["calm"],
        "huggingface",
        MODEL_ID,
        None,
        None,
    )
    assert cache_store.query.call_args.kwargs["query_embeddings"] == [[1.0, 0.0]]


@pytest.mark.asyncio
async def test_workflows_degrades_on_a_provider_503_as_before(cache_store, monkeypatch):
    provider_503(monkeypatch)

    assert await _check() == {"cache_hit": False, "query": "calm", "error": "semantic_cache_error"}
