"""The inline tool-call maintenance entry points fence the original owned store."""

import sqlite3
import sys

import pytest
from Helper_Scripts import backfill_chacha_tool_calls

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError

pytestmark = pytest.mark.unit

INLINE = 'Answer [tool_calls]: [{"id":"call-1","type":"function"}]'
CALLS = [{"id": "call-1", "type": "function"}]


@pytest.fixture
def store(tmp_path, monkeypatch):
    base = tmp_path / "users"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base))
    path = base / "1" / "ChaChaNotes.db"
    db = CharactersRAGDB(path, "1")
    try:
        yield db
    finally:
        db.close_all_connections()


def assistant_message(db, owner="1"):
    conversation = db.add_conversation({"title": "Maintenance", "client_id": owner})
    return db.add_message(
        {"conversation_id": conversation, "sender": "assistant", "content": INLINE, "client_id": owner},
    )


def fresh_backfill(store):
    return store.backfill_tool_calls_from_inline(
        strip_inline=True, admission=store.capture_chat_write_admission(),
    )


def test_backfill_refuses_stale_original_admission(store):
    message = assistant_message(store)
    original = store.capture_chat_write_admission()
    with store.transaction() as conn:
        closed = store.native_owners.close_admission("1", expected_epoch=original.epoch, conn=conn)
    with store.transaction() as conn:
        store.native_owners.reopen_admission("1", closed_epoch=closed, conn=conn)

    with pytest.raises(ConflictError, match="native_owner_epoch_stale"):
        store.backfill_tool_calls_from_inline(strip_inline=True, admission=original)

    assert store.get_message_by_id(message)["content"] == INLINE
    assert store.get_message_metadata(message) is None


def test_backfill_scans_only_owned_live_history(store):
    own = assistant_message(store)
    foreign = assistant_message(store, owner="2")
    deleted_chat = store.add_conversation({"title": "Deleted"})
    deleted = store.add_message({"conversation_id": deleted_chat, "sender": "assistant", "content": INLINE})
    assert store.soft_delete_conversation(deleted_chat, expected_version=1)

    assert fresh_backfill(store) == {"scanned": 1, "matched": 1, "backfilled": 1, "stripped": 1}

    assert store.get_message_by_id(own)["content"] == "Answer"
    for message in (foreign, deleted):
        assert store.get_message_by_id(message, include_deleted=True)["content"] == INLINE
        assert store.get_message_metadata(message) is None


def test_backfill_preserves_existing_metadata_extra(store):
    message = assistant_message(store)
    extra = {"tool_results": {"call-1": "result"}, "other": True}
    assert store.add_message_metadata(message, extra=extra)

    fresh_backfill(store)

    metadata = store.get_message_metadata(message)
    assert metadata["extra"] == extra
    assert metadata["tool_calls"] == CALLS


def test_backfill_leaves_inline_when_metadata_write_fails(store):
    message = assistant_message(store)
    with store.transaction() as conn:
        conn.execute(
            "CREATE TRIGGER reject_tool_call_metadata BEFORE INSERT ON message_metadata "
            "BEGIN SELECT RAISE(ABORT, 'fixture metadata write rejected'); END"
        )

    with pytest.raises(sqlite3.IntegrityError, match="fixture metadata write rejected"):
        fresh_backfill(store)

    assert store.get_message_by_id(message)["content"] == INLINE
    assert store.get_message_metadata(message) is None


def test_cli_rejects_write_without_drained_acknowledgement(store, monkeypatch):
    message = assistant_message(store)
    monkeypatch.setattr(sys, "argv", ["backfill", "--db", str(store.db_path), "--strip-inline"])

    with pytest.raises(SystemExit) as refused:
        backfill_chacha_tool_calls.main()

    assert refused.value.code != 0
    assert store.get_message_by_id(message)["content"] == INLINE
    assert store.get_message_metadata(message) is None


def test_cli_uses_existing_owned_sqlite_with_postgres_configured(store, monkeypatch):
    message = assistant_message(store)
    store.capture_chat_write_admission()
    store.close_connection()
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    monkeypatch.setattr(
        sys, "argv", ["backfill", "--confirm-drained", "--db", str(store.db_path), "--strip-inline"],
    )

    backfill_chacha_tool_calls.main()

    assert store.get_message_by_id(message)["content"] == "Answer"
    assert store.get_message_metadata(message)["tool_calls"] == CALLS


def test_cli_refuses_noncanonical_sqlite_target(store, tmp_path, monkeypatch, capsys):
    other = tmp_path / "other.sqlite"
    other.write_bytes(b"unchanged")
    monkeypatch.setattr(sys, "argv", ["backfill", "--confirm-drained", "--db", str(other)])

    with pytest.raises(SystemExit) as refused:
        backfill_chacha_tool_calls.main()

    assert refused.value.code != 0
    assert other.read_bytes() == b"unchanged"

    assert "must be an existing configured owner's ChaChaNotes.db" in capsys.readouterr().err


def test_cli_does_not_provision_authority_for_unenrolled_store(store, monkeypatch, capsys):
    message = assistant_message(store)
    monkeypatch.setattr(sys, "argv", ["backfill", "--confirm-drained", "--db", str(store.db_path)])

    with pytest.raises(SystemExit) as refused:
        backfill_chacha_tool_calls.main()

    assert refused.value.code != 0
    assert "native_owner_namespace_missing" in capsys.readouterr().err
    assert store.get_message_by_id(message)["content"] == INLINE
    assert store.get_message_metadata(message) is None
