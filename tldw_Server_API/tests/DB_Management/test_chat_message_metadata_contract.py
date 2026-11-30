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
