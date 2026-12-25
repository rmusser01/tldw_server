"""TASK-13950.222/.221: ChromaDB's embedding seams run through the runtime, and an admin denial reaches the caller.

``vector_search`` and ``process_and_store_content`` embed through ``create_embedding`` / ``create_embeddings_batch``,
which ``ChromaDB_Library`` binds by import alias to the runtime's blocking config functions. Kanban search, persona's
vector index and claim vectors all reach the runtime through these seams. No test reaches a provider.
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
from tldw_Server_API.app.core.Embeddings.sync_loop_thread import EmbeddingsBridgeError
from tldw_Server_API.tests.helpers.embedding_policy import (
    DENIAL_CASES,
    DENIED_MODEL,
    deny,
    engine_must_not_run,  # noqa: F401 - a pytest fixture, used by name
    provider_503,
    record_runtime_calls,
)

pytestmark = pytest.mark.unit

MODEL_ID = f"huggingface:{DENIED_MODEL}"


@pytest.fixture
def manager(tmp_path):
    config = {
        "USER_DB_BASE_DIR": str(tmp_path),
        "embedding_config": {
            "default_model_id": MODEL_ID,
            "models": {MODEL_ID: {"provider": "huggingface", "model_name_or_path": DENIED_MODEL}},
        },
        "chroma_client_settings": {"backend": "stub"},
    }
    chroma = ChromaDBManager("7", config)
    yield chroma
    chroma.close()


def _store(chroma: ChromaDBManager) -> None:
    chroma.process_and_store_content(
        content="Stay calm and answer directly.", media_id=1, file_name="notes.txt", collection_name="denial"
    )


# ---- the seams reach the batch function --------------------------------------------------


def test_vector_search_reaches_the_batch_function(manager, monkeypatch):
    runtime_calls = record_runtime_calls(monkeypatch)
    manager.vector_search("calm", collection_name="reach", k=1)

    assert [(c["texts"], c["provider"], c["model_id"], c["thread"]) for c in runtime_calls] == [
        (["calm"], "huggingface", MODEL_ID, "embeddings-sync-loop")
    ]


# ---- a denial reaches the caller (class P) -----------------------------------------------


@pytest.mark.parametrize("case", DENIAL_CASES)
@pytest.mark.usefixtures("engine_must_not_run")
def test_vector_search_and_store_refuse_a_denied_model(case, manager):
    status, detail = deny(case)

    with pytest.raises(HTTPException) as searched:
        manager.vector_search("calm", collection_name="denial", k=1)
    with pytest.raises(HTTPException) as stored:
        _store(manager)

    for refused in (searched.value, stored.value):
        assert (refused.status_code, refused.detail) == (status, detail)


# ---- a provider outage degrades as before ------------------------------------------------


def test_chroma_degrades_on_a_provider_503_as_before(manager, monkeypatch):
    provider_503(monkeypatch)

    with pytest.raises(RuntimeError) as failed:
        manager.vector_search("calm", collection_name="outage", k=1)

    # The runtime's 503 reaches vector_search as a bridge error (a RuntimeError), which it wraps as before.
    assert not isinstance(failed.value, HTTPException)
    cause = failed.value.__cause__
    assert isinstance(cause, EmbeddingsBridgeError)
    assert (cause.code, cause.status_code) == ("upstream", 503)
