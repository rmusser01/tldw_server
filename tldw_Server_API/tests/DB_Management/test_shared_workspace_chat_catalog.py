"""Shared-chat initialization must preserve an existing receipt catalog."""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    ("damage", "version"),
    [
        ("DROP TABLE shared_workspace_chat_requests", None),
        ("DROP INDEX idx_shared_workspace_chat_requests_status_lease", None),
        ("ALTER TABLE shared_workspace_chat_requests ADD COLUMN unexpected TEXT", None),
        ("DROP INDEX idx_shared_workspace_chat_requests_status_lease", 60),
    ],
    ids=["missing-receipt-table", "missing-lease-index", "changed-receipt-shape", "reverted-marker"],
)
def test_sqlite_reopen_refuses_damaged_shared_chat_catalog(tmp_path, damage, version):
    path = tmp_path / "recipient-chat.db"
    db = CharactersRAGDB(path, client_id="3")
    conversation_id = db.add_conversation({"title": "Keep this chat", "assistant_kind": "persona", "assistant_id": "fixture"})
    db.close_all_connections()

    def snapshot(conn):
        catalog = conn.execute("SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY name").fetchall()
        conversation = conn.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        return catalog, conversation

    with closing(sqlite3.connect(path)) as conn, conn:
        if version is not None:
            conn.execute("UPDATE db_schema_version SET version = ? WHERE schema_name = 'rag_char_chat_schema'", (version,))
        conn.execute(damage)
        before = snapshot(conn)
    assert before[1] is not None

    with pytest.raises(CharactersRAGDBError, match="shared_workspace_chat_catalog_invalid"):
        reopened = CharactersRAGDB(path, client_id="3")
        reopened.close_all_connections()

    with closing(sqlite3.connect(path)) as conn:
        assert snapshot(conn) == before


def test_sqlite_reopen_preserves_intact_shared_receipt(tmp_path):
    path = tmp_path / "recipient-chat.db"
    db = CharactersRAGDB(path, client_id="3")
    try:
        store = db.shared_workspace_chat_store
        thread = store.get_or_create_thread(
            share_id=1, owner_user_id="2", workspace_id="shared", workspace_name="Workspace"
        )
        request_id = uuid4()
        store.claim_request(
            share_id=1,
            request_id=request_id,
            request_fingerprint="original",
            conversation_id=thread.conversation_id,
            lease_seconds=600,
            now=datetime(2026, 8, 21, tzinfo=timezone.utc),
        )
    finally:
        db.close_all_connections()

    reopened = CharactersRAGDB(path, client_id="3")
    try:
        assert reopened.shared_workspace_chat_store.get_thread(share_id=1) == thread
        with reopened.transaction() as conn:
            assert conn.execute(
                "SELECT request_fingerprint FROM shared_workspace_chat_requests WHERE request_id = ?",
                (str(request_id),),
            ).fetchone()["request_fingerprint"] == "original"
    finally:
        reopened.close_all_connections()
