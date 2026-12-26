from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from tldw_Server_API.app.core.Ingestion_Media_Processing.MediaWiki import Media_Wiki as mediawiki


def test_process_single_item_stores_vectors(monkeypatch):
    class DummyDB:
        def add_media_with_keywords(self, **_kwargs: Any):
            return 123, "ok"

    class FakeManager:
        last_call: dict[str, Any] | None = None

        def __init__(self, user_id: str, user_embedding_config: dict[str, Any]):
            self.user_id = user_id
            self.user_embedding_config = user_embedding_config

        def store_in_chroma(
            self,
            collection_name: str,
            texts: list[str],
            embeddings: list[list[float]],
            ids: list[str],
            metadatas: list[dict[str, Any]],
            embedding_model_id_for_dim_check: str | None = None,
        ) -> None:
            FakeManager.last_call = {
                "collection_name": collection_name,
                "texts": texts,
                "embeddings": embeddings,
                "ids": ids,
                "metadatas": metadatas,
                "model_id": embedding_model_id_for_dim_check,
            }

    monkeypatch.setattr(mediawiki, "ChromaDBManager", FakeManager)

    def fake_create_embeddings_batch_blocking(
        texts: list[str],
        provider: str,
        model_id: str | None = None,
        **_kwargs: Any,
    ) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]

    monkeypatch.setattr(mediawiki, "create_embeddings_batch_blocking", fake_create_embeddings_batch_blocking)

    item = {
        "timestamp": datetime.now(timezone.utc),
        "page_id": 42,
        "revision_id": 7,
        "namespace": 0,
    }

    result = mediawiki.process_single_item(
        content="Intro\n== Section ==\nMore text",
        title="Test Page",
        wiki_name="enwiki",
        chunk_options={"max_size": 50},
        item=item,
        store_to_db=True,
        store_to_vector_db=True,
        api_name_vector_db="openai:text-embedding-3-small",
        api_key_vector_db="test-key",
        media_writer=DummyDB(),
    )

    assert result["media_id"] == 123
    assert FakeManager.last_call is not None
    assert FakeManager.last_call["collection_name"].startswith("mediawiki_")
    assert FakeManager.last_call["metadatas"][0]["media_id"] == str(result["media_id"])


def test_process_single_item_uses_request_user_for_vectors(monkeypatch):
    class DummyDB:
        def add_media_with_keywords(self, **_kwargs: Any):
            return 124, "ok"

    class FakeManager:
        user_ids: list[str] = []

        def __init__(self, user_id: str, user_embedding_config: dict[str, Any]):
            self.user_embedding_config = user_embedding_config
            FakeManager.user_ids.append(user_id)

        def store_in_chroma(
            self,
            collection_name: str,
            texts: list[str],
            embeddings: list[list[float]],
            ids: list[str],
            metadatas: list[dict[str, Any]],
            embedding_model_id_for_dim_check: str | None = None,
        ) -> None:
            return None

    monkeypatch.setattr(mediawiki, "ChromaDBManager", FakeManager)
    monkeypatch.setattr(
        mediawiki,
        "create_embeddings_batch_blocking",
        lambda texts, *_args, **_kwargs: [[0.1, 0.2] for _ in texts],
    )

    result = mediawiki.process_single_item(
        content="Scoped vector body",
        title="Scoped Page",
        wiki_name="enwiki",
        chunk_options={"max_size": 50},
        item={
            "timestamp": datetime.now(timezone.utc),
            "page_id": 43,
            "revision_id": 8,
            "namespace": 0,
        },
        store_to_db=True,
        store_to_vector_db=True,
        api_name_vector_db="openai:text-embedding-3-small",
        api_key_vector_db="test-key",
        media_writer=DummyDB(),
        vector_user_id="request-user-42",
    )

    assert result["status"] == "Success"
    assert FakeManager.user_ids == ["request-user-42"]


def test_chunks_too_long_for_a_local_model_are_split_before_embedding(monkeypatch):
    """The local model refuses long text. One long chunk must not stop the import or lose its page's vectors."""
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create
    from tldw_Server_API.app.core.Embeddings.input_limits import split_chunks_to_token_budget, validate_token_budget

    class Words:
        model_max_length = 8

        def encode(self, text, **_kwargs):
            return text.split()

    def embed(texts, *_args, **_kwargs):
        validate_token_budget(texts, Words(), 8)
        return [[0.1, 0.2] for _ in texts]

    stored: dict[str, Any] = {}

    class Manager:
        def store_in_chroma(self, **kwargs):
            stored.update(kwargs)

    monkeypatch.setattr(mediawiki, "create_embeddings_batch_blocking", embed)
    monkeypatch.setattr(Embeddings_Create, "refine_hf_embedding_chunks",
                        lambda chunks, *_args: split_chunks_to_token_budget(chunks, Words(), 8))
    texts = ["short text", "one two three four five six seven eight nine ten eleven twelve"]

    ok, message = mediawiki._store_mediawiki_chunks_in_vector_db(
        chunks=[{"text": text, "metadata": {"section": "Law"}} for text in texts], media_id=1, title="Page",
        wiki_name="wiki", page_id=1, revision_id=1, api_name_vector_db="huggingface:org/local-model",
        api_key_vector_db=None, chroma_manager=Manager(),
    )

    assert ok, message
    assert "".join(stored["texts"]) == "".join(texts) and len(stored["texts"]) > 2
    assert len(set(stored["ids"])) == len(stored["texts"]) == len(stored["embeddings"])
    assert {row["section"] for row in stored["metadatas"]} == {"Law"}
