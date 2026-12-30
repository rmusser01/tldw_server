"""Bounded MCP location and window reads against both real media backends."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.media_db import api
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations import media_module as media

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def store(request, tmp_path, monkeypatch):
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        db = MediaDatabase(":memory:", client_id="42", backend=backend)
    else:
        db = MediaDatabase(str(tmp_path / "chunks.db"), client_id="42")
    module = media.MediaModule(ModuleConfig(name="media"))
    monkeypatch.setattr(module, "_open_media_db", lambda context: db)
    try:
        with scoped_context(user_id=42, is_admin=True):
            yield db, module
    finally:
        db.close_connection()
        db.backend.get_pool().close_all()


def add_item(db, number):
    return db.add_media_with_keywords(
        title=f"Item {number}",
        content=f"Find text {number}",
        media_type="document",
        url=f"https://example.test/item/{number}",
        keywords=[],
        owner_user_id=42,
    )[0]


def test_one_anchor_query_for_mixed_hundred_hit_page(store, monkeypatch):
    db, module = store
    hits = []
    expected = []
    for number in range(100):
        media_id = add_item(db, number)
        offset = number % 8
        hits.append({"id": media_id, "content": "x" * offset + "FiND"})
        if number % 2 == 0:
            db.process_unvectorized_chunks(
                media_id, [{"chunk_index": index, "text": "match", "start_char": 0, "end_char": 5} for index in (7, 2)]
            )
        expected.append({"chunk_index": 2} if number % 2 == 0 and offset < 5 else {"approx_offset": offset})

    monkeypatch.setattr(media, "search_media", lambda *a, **kw: (hits, 100))
    reads = Mock(wraps=db.execute_query)
    monkeypatch.setattr(db, "execute_query", reads)
    result = module._media_search_normalized_sync("find", limit=100)
    assert [hit["loc"] for hit in result["results"]] == expected  # nosec B101
    assert reads.call_count == 1  # nosec B101

    reads.side_effect = RuntimeError("unavailable")
    fallback = module._media_search_normalized_sync("find", limit=100)
    offsets = [{"approx_offset": number % 8} for number in range(100)]
    assert [hit["loc"] for hit in fallback["results"]] == offsets  # nosec B101
    assert reads.call_count == 2  # nosec B101


def test_batch_distinguishes_offsets_and_skips_retired_or_operation_owned_chunks(store):
    db, _ = store
    first, hidden = add_item(db, 1), add_item(db, 2)
    for mid in (first, hidden):
        db.process_unvectorized_chunks(
            mid,
            [
                {"chunk_index": index, "text": "text", "start_char": index * 4, "end_char": index * 4 + 4}
                for index in range(3)
            ],
        )
    db.execute_query(
        "UPDATE UnvectorizedMediaChunks SET deleted = TRUE, version = version + 1 WHERE media_id = ? AND chunk_index = 1",
        (first,),
    )
    db.execute_query(
        "UPDATE Media SET version = version + 1, system_operation_id = ?, system_operation_kind = ?, "
        "system_source_identity = ?, system_content_hash = ? WHERE id = ?",
        ("test-op", "shared_workspace_clone", "test-source", "0" * 64, hidden),
    )
    pairs = [(first, 0), (first, 4), (first, 8), (hidden, 0), (first, 0)]
    anchors = api.get_unvectorized_anchor_indices_for_offsets(db, pairs)
    assert anchors == {(first, 0): 0, (first, 8): 2}  # nosec B101


def test_fifty_siblings_each_side_are_one_range_read(store, monkeypatch):
    db, module = store
    mid = add_item(db, 1)
    chunks = [{"chunk_index": i, "text": f"chunk {i}"} for i in range(103)]
    db.process_unvectorized_chunks(mid, chunks)
    read = Mock(wraps=media.get_unvectorized_chunks_in_range)
    monkeypatch.setattr(media, "get_unvectorized_chunks_in_range", read)
    result = module._media_get_normalized_sync(
        mid,
        {"mode": "chunk_with_siblings", "sibling_window": 50, "loc": {"chunk_index": 51}},
        SimpleNamespace(user_id=42, metadata={}),
    )
    assert result["content"] == "\n\n".join(row["text"] for row in chunks[1:102])  # nosec B101
    assert result["meta"]["loc"]["chunk_index"] == 51  # nosec B101
    assert result["meta"]["loc"]["chunk_uuid"]  # nosec B101
    read.assert_called_once_with(db, mid, 1, 101)
