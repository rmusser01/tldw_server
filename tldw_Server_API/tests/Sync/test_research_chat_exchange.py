"""Native workspace Chat ownership, optimistic history writes, and message witnesses."""

from contextlib import contextmanager
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest

from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import (
    BookmarkConflict,
    BookmarkEpochError,
    BookmarkSelectionError,
)
from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as parents
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    KeywordPublicationCommittedCleanupError,
)
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import migrated_runtime  # noqa: F401 -- Register the imported fixture for pytest discovery.

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]

DEVICE = ("home", "phone")
TIME = "2026-12-11T01:02:03.123456+00:00"


def _uid(cid):
    return str(uuid5(NAMESPACE_URL, "tldw:research-chat:v1:" + cid))


def _record(workspace):
    question = {
        "id": str(uuid4()),
        "parent_message_id": None,
        "sender": "user",
        "content": "Question",
        "timestamp": TIME,
        "deleted": False,
    }
    reply = {
        **question,
        "id": str(uuid4()),
        "parent_message_id": question["id"],
        "sender": "assistant",
        "content": "Reply",
        "timestamp": "2026-12-11T01:02:04.123456+00:00",
    }
    return {
        "v": 1,
        "id": str(uuid4()),
        "workspace_id": workspace,
        "title": "Discussion",
        "state": "in-progress",
        "created_at": TIME,
        "deleted": False,
        "messages": [question, reply],
    }


@pytest.fixture(params=["sqlite", "postgres"])
def library(request, tmp_path):
    # migrated_runtime holds its own scope until after this fixture's teardown; enter ours after it.
    backend = request.getfixturevalue("migrated_runtime").backend if request.param == "postgres" else None
    with scoped_context(user_id=101, org_ids=[], team_ids=[], is_admin=False):
        db = CharactersRAGDB(tmp_path / "chats.db", "101", backend=backend)
        try:
            db.workspace_store.upsert_workspace("real", "Research")
            epoch = parents.selection(db, *DEVICE)["owner_epoch"]
            parents.selection(db, *DEVICE, enable_epoch=epoch)
            (parent,) = parents.scan(db, *DEVICE, epoch, None, 10)["items"]
            yield db, epoch, parent["id"]
        finally:
            db.close_all_connections()


def test_native_chat_schema_and_parent_enrollment(library):
    db, epoch, _ = library
    with db.transaction() as conn:
        assert conn.execute("SELECT COUNT(*) AS total FROM research_chat_devices").fetchone()["total"] == 0
    from tldw_Server_API.app.core.DB_Management import research_chat_exchange as chat

    with pytest.raises(BookmarkSelectionError):
        chat.selection(db, "home", "other", enable_epoch=epoch)
    assert not chat.selection(db, *DEVICE)["selected"]
    with pytest.raises(BookmarkSelectionError):
        chat.scan(db, *DEVICE, epoch, None, 10)
    with pytest.raises(BookmarkEpochError):
        chat.selection(db, *DEVICE, enable_epoch=str(uuid4()))
    assert chat.selection(db, *DEVICE, enable_epoch=epoch)["selected"]
    assert chat.scan(db, *DEVICE, epoch, None, 10)["items"] == []


def test_put_returns_committed_response_on_cleanup_failure(library, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import research_chat_exchange as chat

    db, epoch, workspace = library
    chat.selection(db, *DEVICE, enable_epoch=epoch)
    record = _record(workspace)
    args = (db, *DEVICE, epoch, _uid(record["id"]), str(uuid4()), None, record)
    transaction = parents._transaction

    @contextmanager
    def fail_after_commit(db, *, publication):
        with transaction(db, publication=publication) as conn:
            yield conn
        raise KeywordPublicationCommittedCleanupError("discarded checkout")

    with monkeypatch.context() as patch:
        patch.setattr(parents, "_transaction", fail_after_commit)
        result = chat.put(*args)
        assert chat.put(*args) == result
    assert result["record"] == record
    assert chat.put(*args) == result


def test_put_preserves_native_ids_edits_tombstones_and_witnesses(library):
    from tldw_Server_API.app.core.DB_Management import research_chat_exchange as chat

    db, epoch, workspace = library
    chat.selection(db, *DEVICE, enable_epoch=epoch)
    record = _record(workspace)
    question, reply = record["messages"]
    uid, nonce = _uid(record["id"]), str(uuid4())
    put = (db, *DEVICE, epoch, uid)
    result = chat.put(*put, nonce, None, record)
    native = db.get_conversation_by_id(record["id"])
    assert (native["scope_type"], native["workspace_id"], native["client_id"]) == ("workspace", "real", "101")
    assert db.get_message_by_id(reply["id"])["parent_message_id"] == question["id"]
    with db.transaction() as conn:
        chat.require_message(db, conn, *DEVICE, "real", reply["id"])
    with pytest.raises(BookmarkConflict), db.transaction() as conn:
        chat.require_message(db, conn, *DEVICE, "other", reply["id"])
    parents.selection(db, "home", "other", enable_epoch=epoch)
    chat.selection(db, "home", "other", enable_epoch=epoch)
    with pytest.raises(BookmarkConflict), db.transaction() as conn:
        chat.require_message(db, conn, "home", "other", "real", reply["id"])
    db.update_message(reply["id"], {"content": "Server edit"}, 1)
    with pytest.raises(BookmarkConflict), db.transaction() as conn:
        chat.require_message(db, conn, *DEVICE, "real", reply["id"])
    assert chat.put(*put, nonce, None, record) == result
    with pytest.raises(BookmarkConflict):
        chat.put(*put, str(uuid4()), result["head"], record)
    (item,) = chat.scan(db, *DEVICE, epoch, None, 10)["items"]
    assert item["record"] == {**record, "messages": [question, {**reply, "content": "Server edit"}]}
    assert chat.ancestry(*put, item["head"], result["head"])["descends"]
    with db.transaction() as conn:
        chat.require_message(db, conn, *DEVICE, "real", reply["id"])
    for invalid in (
        [question],
        [{**question, "sender": "assistant"}, reply],
        [question, {**reply, "parent_message_id": None}],
    ):
        with pytest.raises(BookmarkConflict):
            chat.put(*put, str(uuid4()), item["head"], {**record, "messages": invalid})
    edit = {
        **record,
        "title": "Revised",
        "messages": [{**question, "content": "Device edit"}, {**reply, "deleted": True, "content": ""}],
    }
    result = chat.put(*put, str(uuid4()), item["head"], edit)
    assert db.get_message_by_id(question["id"])["content"] == "Device edit"
    assert db.get_message_by_id(reply["id"]) is None
    assert db.get_conversation_by_id(record["id"])["title"] == "Revised"
    with pytest.raises(BookmarkConflict), db.transaction() as conn:
        chat.require_message(db, conn, *DEVICE, "real", reply["id"])
    deleted = {**record, "title": None, "state": None, "deleted": True, "messages": []}
    chat.put(*put, str(uuid4()), result["head"], deleted)
    assert db.get_conversation_by_id(record["id"]) is None
    assert chat.scan(db, *DEVICE, epoch, None, 10)["items"][0]["record"] == deleted


def test_first_link_excludes_global_and_holds_unsafe_histories(library):
    from tldw_Server_API.app.core.DB_Management import research_chat_exchange as chat

    db, epoch, workspace = library
    chat.selection(db, *DEVICE, enable_epoch=epoch)
    native = {"scope_type": "workspace", "workspace_id": "real", "title": "Native"}
    other = db.add_conversation({"title": "Global"})
    unsafe = db.add_conversation(native)
    db.add_message(
        {
            "conversation_id": unsafe,
            "sender": "user",
            "content": "Never sent",
            "image_data": b"bytes",
            "image_mime_type": "image/png",
        }
    )
    live = db.add_conversation(native)
    mid = db.add_message({"conversation_id": live, "sender": "assistant", "content": "Server text"})
    record = _record(workspace)
    for cid in (other, live):
        with pytest.raises(BookmarkConflict):
            chat.put(db, *DEVICE, epoch, _uid(cid), str(uuid4()), None, {**record, "id": cid})
    with pytest.raises(BookmarkConflict):
        chat.put(
            db,
            *DEVICE,
            epoch,
            _uid(record["id"]),
            str(uuid4()),
            None,
            {**record, "messages": [{**record["messages"][0], "id": mid}]},
        )
    assert db.get_conversation_by_id(record["id"]) is None
    first = chat.scan(db, *DEVICE, epoch, None, 1)
    assert first["next"]
    second = chat.scan(db, *DEVICE, epoch, first["next"], 1)
    assert second["next"] is None and first["held"] + second["held"] == 1
    (item,) = first["items"] + second["items"]
    assert item["id"] == _uid(live)
    assert item["record"]["messages"][0]["id"] == mid
    with db.transaction() as conn:
        conn.execute("UPDATE messages SET history_admission_json=? WHERE id=?", ('{"version":1,"settled":false}', mid))
    assert chat.scan(db, *DEVICE, epoch, None, 10)["held"] == 2


def test_failed_receipt_rolls_back_history_then_retries_after_reopen(tmp_path):
    import sqlite3

    from tldw_Server_API.app.core.DB_Management import research_chat_exchange as chat

    path = tmp_path / "retry.db"
    db = CharactersRAGDB(path, "101")
    try:
        db.workspace_store.upsert_workspace("real", "Research")
        epoch = parents.selection(db, *DEVICE)["owner_epoch"]
        parents.selection(db, *DEVICE, enable_epoch=epoch)
        (parent,) = parents.scan(db, *DEVICE, epoch, None, 10)["items"]
        chat.selection(db, *DEVICE, enable_epoch=epoch)
        record = _record(parent["id"])
        deleted, child = record["messages"]
        deleted.update(id="z", content="", deleted=True)
        child.update(id="a", timestamp=TIME, parent_message_id="z")
        record["messages"] = [child, deleted]
        args = (*DEVICE, epoch, _uid(record["id"]), str(uuid4()), None, record)
        with db.transaction() as conn:
            conn.execute("""CREATE TRIGGER fail_receipt BEFORE INSERT ON research_chat_receipts
                            BEGIN SELECT RAISE(ABORT,'receipt failed'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="receipt failed"):
            chat.put(db, *args)
        assert db.get_conversation_by_id(record["id"]) is None
        assert db.get_message_by_id("a") is None
        with db.transaction() as conn:
            conn.execute("DROP TRIGGER fail_receipt")
        receipt = chat.put(db, *args)
        assert db.get_message_by_id("a")["parent_message_id"] == "z"
    finally:
        db.close_all_connections()
    reopened = CharactersRAGDB(path, "101")
    try:
        assert chat.put(reopened, *args) == receipt
        with pytest.raises(BookmarkConflict):
            chat.put(reopened, *args[:-1], {**record, "title": "changed retry"})
        (item,) = chat.scan(reopened, *DEVICE, epoch, None, 10)["items"]
        assert item["record"] == record
    finally:
        reopened.close_all_connections()


def test_oversize_or_invalid_native_data_cannot_poison_other_threads(tmp_path):
    from tldw_Server_API.app.core.DB_Management import research_chat_exchange as chat

    db = CharactersRAGDB(tmp_path / "invalid.db", "101")
    try:
        db.workspace_store.upsert_workspace("real", "Research")
        epoch = parents.selection(db, *DEVICE)["owner_epoch"]
        parents.selection(db, *DEVICE, enable_epoch=epoch)
        parents.scan(db, *DEVICE, epoch, None, 10)
        chat.selection(db, *DEVICE, enable_epoch=epoch)
        native = {"scope_type": "workspace", "workspace_id": "real", "title": "Server"}
        cid = db.add_conversation(native)
        mid = db.add_message({"conversation_id": cid, "sender": "user", "content": "Private"})
        healthy = db.add_conversation(native)
        db.add_conversation({**native, "title": "x" * 4194305})
        db.add_conversation({**native, "client_id": "202"})
        with db.transaction() as conn:
            conn.execute("UPDATE messages SET sender=? WHERE id=?", (b"bad", mid))
        page = chat.scan(db, *DEVICE, epoch, None, 10)
        (item,) = page["items"]
        assert page["held"] == 2 and item["id"] == _uid(healthy)
    finally:
        db.close_all_connections()
