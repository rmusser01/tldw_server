"""Character offsets in live Chroma writes and legacy collection maintenance."""

from types import SimpleNamespace

import pytest
from Helper_Scripts.backfill_chunk_metadata import backfill_collection

from tldw_Server_API.app.core.Embeddings import ChromaDB_Library

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("supports_update", [True, False], ids=["update", "upsert"])
def test_backfill_existing_collection_is_idempotent(chroma_client, supports_update):
    collection = chroma_client.create_collection("legacy_offsets", embedding_function=None)
    collection.add(
        ids=["old", "current"],
        embeddings=[[1.0, 2.0], [3.0, 4.0]],
        documents=["header", "paragraph"],
        metadatas=[
            {"start_index": 0, "start_offset": 5, "end_offset": 6, "paragraph_kind": "header"},
            {"start_char": 0, "end_char": 9, "chunk_type": "text"},
        ],
    )
    collection.add(ids=["zero-only"], embeddings=[[5.0, 6.0]], metadatas=[{"start_index": 0}])
    target = collection if supports_update else SimpleNamespace(get=collection.get, upsert=collection.upsert)
    options = {"collection": target, "page_size": 1, "limit": None, "fill_offsets": True, "default_chunk_type": None}
    assert backfill_collection(**options, dry_run=True) == (3, 2)
    assert "start_char" not in collection.get(ids=["old"])["metadatas"][0]
    assert collection.get(ids=["zero-only"])["metadatas"] == [{"start_index": 0}]
    assert backfill_collection(**options, dry_run=False) == (3, 2)
    saved = collection.get(ids=["old"], include=["metadatas", "documents", "embeddings"])
    assert saved["metadatas"][0] == {
        "start_index": 0,
        "start_offset": 5,
        "start_char": 0,
        "end_offset": 6,
        "end_char": 6,
        "paragraph_kind": "header",
        "chunk_type": "heading",
    }
    assert saved["documents"] == ["header"]
    assert list(saved["embeddings"][0]) == [1.0, 2.0]
    assert collection.get(ids=["zero-only"])["metadatas"] == [{"start_index": 0, "start_char": 0}]
    assert backfill_collection(**options, dry_run=False) == (3, 0)


def test_live_writer_persists_first_valid_supported_coordinates(real_chromadb_manager, monkeypatch):
    chunks = [
        {"text": "ordinary", "metadata": {"start_index": 0, "end_index": 8}},
        {"text": "first", "metadata": {"start_char": 0, "start_index": 8, "end_index": 0, "end_offset": 9}},
        {"text": "second", "metadata": {"start_index": 0, "start_offset": 9, "end_char": "12", "end_index": 15}},
        {"text": "third", "metadata": {"start_index": "bad", "start_offset": "0", "end": 3}},
        {"text": "fourth", "metadata": {"start": 2, "end_index": True, "end_offset": 8}},
    ]
    monkeypatch.setattr(ChromaDB_Library, "chunk_for_embedding", lambda *args, **kwargs: chunks)
    monkeypatch.setattr(ChromaDB_Library, "create_embeddings_batch", lambda **kwargs: [[0.5, 0.5]] * len(chunks))
    real_chromadb_manager.process_and_store_content(
        content="ordinary first second third fourth",
        media_id=17,
        file_name="source.txt",
        collection_name="live_offsets",
        create_contextualized=False,
        embedding_model_id_override="test-model",
    )
    collection = real_chromadb_manager.get_or_create_collection("live_offsets")
    rows = collection.get(include=["metadatas"])
    saved = dict(zip(rows["ids"], rows["metadatas"], strict=True))
    assert [
        (saved[f"17_chunk_{i}"].get("start_char"), saved[f"17_chunk_{i}"].get("end_char")) for i in range(len(chunks))
    ] == [(0, 8), (0, 0), (0, 12), (0, None), (None, 8)]
