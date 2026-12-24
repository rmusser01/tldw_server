"""Native conversation metadata round-trips, failure handling and concurrent writers."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest

from tldw_Server_API.app.core.Chatbooks.openwebui_hydration import (
    OpenWebUIHydrationScope,
    extract_openwebui_hydration_references,
)
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError


@pytest.fixture(params=["sqlite", "postgres"])
def conversation(request, tmp_path):
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(db_path=str(tmp_path / "chat.sqlite"), client_id="alice", backend=backend)
    try:
        cid = db.add_conversation({"character_id": 1, "title": "Metadata"})
        mid = db.add_message({"conversation_id": cid, "sender": "assistant", "content": "A reply"})
        yield db, cid, mid
    finally:
        db.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


def test_single_and_batch_metadata_survive_hydration_and_settings(conversation):
    db, cid, mid = conversation
    tools = [{"id": "tool-a", "type": "function"}]
    extra = {"openwebui_import": {"source_message_id": "original", "attachment_refs": [{"id": "file-a"}]}}
    assert db.add_message_metadata(mid, tools, extra)
    settings = {"openwebui_import": {"metadata": {"row_id": "chat-source"}}, "sampling": {"temperature": 0.5}}
    assert db.upsert_conversation_settings(cid, settings)
    assert db.set_message_metadata_extra(mid, {"tool_results": {"tool-a": {"answer": 1}}})
    assert db.set_message_rag_context(mid, {"citations": [{"source": "paper"}]})
    single = db.get_message_metadata(mid)
    assert single["tool_calls"] == tools
    assert single["extra"] == {
        **extra,
        "tool_results": {"tool-a": {"answer": 1}},
        "rag_context": {"citations": [{"source": "paper"}]},
    }
    assert db.get_message_metadata_map([mid, mid, "missing"]) == {mid: single}
    assert db.get_message_metadata("missing") is None
    assert db.get_message_metadata_map(["missing"]) == {}
    assert db.get_conversation_settings(cid)["settings"] == settings
    with closing(sqlite3.connect(":memory:")) as src:
        src.row_factory = sqlite3.Row
        src.execute(
            "CREATE TABLE chat_file (id TEXT, chat_id TEXT, file_id TEXT, message_id TEXT, user_id TEXT, created_at INTEGER, updated_at INTEGER)"
        )
        src.execute(
            "INSERT INTO chat_file VALUES ('link', 'chat-source', 'file-from-settings', 'original', 'importer', 1, 2)"
        )
        preview = extract_openwebui_hydration_references(
            db,
            OpenWebUIHydrationScope(conversation_ids=(cid,), openwebui_user_id="importer"),
            openwebui_conn=src,
        )
    assert {(ref.message_id, ref.file_id, ref.source_message_id) for ref in preview.references} == {
        (mid, "file-a", "original"),
        (mid, "file-from-settings", "original"),
    }


@pytest.mark.parametrize("existing", [False, True])
def test_successful_writers_merge_distinct_tool_results_and_rag(conversation, existing):
    db, _, mid = conversation
    tools = [{"id": "prior"}] if existing else None
    if existing:
        assert db.add_message_metadata(mid, tools, {"prior": "keep"})
    ready = Barrier(3)

    def edit(key):
        try:
            with chacha_operation():
                before = db.get_message_metadata(mid)
                assert bool(before) == existing
                ready.wait(timeout=10)
                if key == "rag":
                    return db.set_message_rag_context(mid, {"source": "paper"})
                return db.set_message_metadata_extra(mid, {"tool_results": {key: key}})
        finally:
            db.close_connection()

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(edit, ["one", "two", "rag"]))
    assert all(results)
    row = db.get_message_metadata(mid)
    assert row["tool_calls"] == tools
    assert row["extra"] == {
        **({"prior": "keep"} if existing else {}),
        "tool_results": {"one": "one", "two": "two"},
        "rag_context": {"source": "paper"},
    }
    assert db.set_message_metadata_extra(mid, {"tool_results": {"one": "updated"}})
    assert db.get_message_metadata(mid)["extra"]["tool_results"] == {"one": "updated", "two": "two"}
    assert db.set_message_rag_context(mid, {"only": True}, merge=False)
    assert db.get_message_metadata(mid)["extra"] == {"rag_context": {"only": True}}
    assert db.get_message_metadata(mid)["tool_calls"] == tools


def test_metadata_corruption_is_distinct_from_a_missing_row(conversation):
    db, _, mid = conversation
    assert db.add_message_metadata(mid, [], {})
    with db.transaction() as conn:
        conn.execute("UPDATE message_metadata SET extra_json = ? WHERE message_id = ?", ("{broken", mid))
    with pytest.raises(CharactersRAGDBError):
        db.get_message_metadata_map([mid])
    with pytest.raises(CharactersRAGDBError):
        db.get_message_metadata(mid)
    assert db.get_message_metadata(mid, strict=False) is None
    with pytest.raises(CharactersRAGDBError):
        db.get_message_metadata_map([mid], required_ids={mid})
    optional = db.get_message_metadata_map([mid], required_ids=set())[mid]
    assert optional["tool_calls"] == [] and optional["extra"] is None


def test_batch_read_works_with_a_small_sqlite_parameter_limit(tmp_path):
    db = CharactersRAGDB(db_path=str(tmp_path / "chat.sqlite"), client_id="alice")
    try:
        cid = db.add_conversation({"character_id": 1, "title": "Limited SQLite"})
        mid = db.add_message({"conversation_id": cid, "sender": "user", "content": "Read me"})
        assert db.add_message_metadata(mid, [], {"present": True})
        db.get_connection().setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 8)
        ids = [f"absent-{n}" for n in range(20)] + [mid]
        assert db.get_message_metadata_map(ids) == {mid: db.get_message_metadata(mid)}
    finally:
        db.close_connection()


def test_settings_and_metadata_reads_join_the_callers_transaction(conversation):
    db, cid, mid = conversation
    assert db.upsert_conversation_settings(cid, {"display": "committed"})
    assert db.add_message_metadata(mid, None, {"stage": "committed"})
    with pytest.raises(RuntimeError, match="discard transaction"):
        with db.transaction() as conn:
            assert db.upsert_conversation_settings(cid, {"display": "pending"}, conn=conn)
            assert db.set_message_metadata_extra(mid, {"stage": "pending"}, conn=conn)
            assert db.get_conversation_settings(cid)["settings"] == {"display": "pending"}
            assert db.get_message_metadata_map([mid])[mid]["extra"] == {"stage": "pending"}
            raise RuntimeError("discard transaction")
    assert db.get_conversation_settings(cid)["settings"] == {"display": "committed"}
    assert db.get_message_metadata(mid)["extra"] == {"stage": "committed"}


def test_message_page_read_counts_and_order(conversation, monkeypatch):
    """Empty, text-only and mixed pages retain their shape on both backends."""
    db, cid, root = conversation
    statements = []
    execute = db.execute_query

    def trace(query, *args, **kwargs):
        statements.append(" ".join(query.lower().split()))
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(db, "execute_query", trace)

    def read(limit, offset, rag, expected):
        statements.clear()
        rows = db.get_messages_with_rag_context(cid, limit, offset, include_rag_context=rag)
        assert [row["id"] for row in rows] == expected
        assert sum(" from message_images " in sql for sql in statements) == int(bool(expected))
        assert sum(" from message_metadata " in sql for sql in statements) == int(bool(expected) and rag)
        return rows

    read(2, 1, True, [])
    assert read(1, 0, True, [root])[0]["images"] == []
    primary = db.add_message(
        {
            "conversation_id": cid,
            "sender": "user",
            "image_data": b"primary",
            "image_mime_type": "image/png",
            "parent_message_id": root,
        }
    )
    mixed = db.add_message(
        {
            "conversation_id": cid,
            "sender": "assistant",
            "parent_message_id": primary,
            "images": [(b"first", "image/png"), (b"next", "image/jpeg")],
        }
    )
    db.add_message({"conversation_id": cid, "sender": "user", "content": "another branch", "parent_message_id": root})
    db.set_message_rag_context(mixed, {"search_query": "sample"})
    page = read(2, 1, True, [primary, mixed])
    assert page[0]["images"] == [] and "rag_context" not in page[0]
    assert page[0]["image_data"] == b"primary" and isinstance(page[0]["image_data"], bytes)
    assert [(image["position"], image["image_data"]) for image in page[1]["images"]] == [(0, b"first"), (1, b"next")]
    assert all(isinstance(image["image_data"], bytes) for image in page[1]["images"])
    assert page[1].pop("rag_context") == {"search_query": "sample"}
    assert read(2, 1, False, [primary, mixed]) == page
    statements.clear()
    ancestors = db.message_store.get_message_ancestry(cid, mixed, 2)
    assert ancestors == list(reversed(page))
    assert sum(" from message_images " in sql for sql in statements) == 1

    # Cross the 500-ID attachment boundary and repeat the same ID in both chunks.
    ids = [mixed, *(f"missing-{idx}" for idx in range(500)), mixed]
    statements.clear()
    assert db.message_store.get_message_images_map(ids)[mixed] == page[1]["images"]
    assert set(db.get_message_metadata_map(ids)) == {mixed}
    assert sum(" from message_images " in sql for sql in statements) == 2
    assert sum(" from message_metadata " in sql for sql in statements) == 1


def test_ancestry_stops_at_deleted_parents_and_rejects_invalid_chains(conversation):
    """Never include a foreign parent or return a repeated message from a cycle."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError

    db, cid, root = conversation
    tip = db.add_message({"conversation_id": cid, "sender": "user", "content": "reply", "parent_message_id": root})
    other = db.add_conversation({"character_id": 1, "title": "Other"})
    foreign = db.add_message({"conversation_id": other, "sender": "user", "content": "outside"})
    read = db.message_store.get_message_ancestry
    assert read(cid, foreign, 20) == []
    with db.transaction() as conn:
        conn.execute("UPDATE messages SET parent_message_id = ? WHERE id = ?", (tip, root))
    assert [row["id"] for row in read(cid, tip, 2)] == [tip, root]
    with pytest.raises(ConflictError, match="cycle"):
        read(cid, tip, 20)
    with db.transaction() as conn:
        conn.execute("UPDATE messages SET parent_message_id = ? WHERE id = ?", (foreign, root))
    with pytest.raises(ConflictError, match="boundary"):
        read(cid, tip, 20)
    with db.transaction() as conn:
        conn.execute("UPDATE messages SET deleted = TRUE WHERE id = ?", (root,))
    assert [row["id"] for row in read(cid, tip, 20)] == [tip]
