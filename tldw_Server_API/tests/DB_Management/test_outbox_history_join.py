"""Exercise populated catalogs where dev and product sync used the same version."""

import sqlite3
from contextlib import closing

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.tests.helpers.chacha_sync_history import historical_sqlite_file, load_postgres_history

STAMP = "SELECT version FROM db_schema_version WHERE schema_name='rag_char_chat_schema'"
INSERT = """INSERT INTO sync_outbox(owner_id, object_domain, object_id, kind, created_at)
            VALUES ('300001', 'chat.conversation', 'old-chat', 'create', '2026-12-10')"""
# Snapshots of the released outbox DDL, independent of the candidate's installer.
SQLITE_OUTBOX = (
    """CREATE TABLE sync_outbox (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            owner_id TEXT NOT NULL CHECK (length(owner_id) > 0),
            object_domain TEXT NOT NULL
                CHECK (object_domain IN ('chat.conversation', 'chat.message', 'notes.note')),
            object_id TEXT NOT NULL CHECK (length(object_id) > 0),
            conversation_id TEXT,
            kind TEXT NOT NULL CHECK (kind IN ('create', 'tombstone')),
            tombstone_payload_json TEXT,
            state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'failed')),
            attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
            last_attempt_at TEXT,
            last_error_code TEXT,
            error_since TEXT,
            created_at TEXT NOT NULL,
            UNIQUE (owner_id, object_domain, object_id),
            CHECK ((kind = 'tombstone') = (tombstone_payload_json IS NOT NULL))
        )""",
    """CREATE INDEX idx_sync_outbox_owner_state_seq ON sync_outbox (owner_id, state, seq)""",
)
POSTGRES_OUTBOX = (
    """CREATE TABLE sync_outbox (
            seq BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            owner_id TEXT NOT NULL CHECK (length(owner_id) > 0),
            object_domain TEXT NOT NULL
                CHECK (object_domain IN ('chat.conversation', 'chat.message', 'notes.note')),
            object_id TEXT NOT NULL CHECK (length(object_id) > 0),
            conversation_id TEXT,
            kind TEXT NOT NULL CHECK (kind IN ('create', 'tombstone')),
            tombstone_payload_json TEXT,
            state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'failed')),
            attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
            last_attempt_at TEXT,
            last_error_code TEXT,
            error_since TEXT,
            created_at TEXT NOT NULL,
            UNIQUE (owner_id, object_domain, object_id),
            CHECK ((kind = 'tombstone') = (tombstone_payload_json IS NOT NULL))
        )""",
    """CREATE INDEX idx_sync_outbox_owner_state_seq ON sync_outbox (owner_id, state, seq)""",
    """ALTER TABLE sync_outbox ENABLE ROW LEVEL SECURITY""",
    """ALTER TABLE sync_outbox FORCE ROW LEVEL SECURITY""",
    """CREATE POLICY sync_outbox_owner ON sync_outbox
           USING (owner_id = current_setting('app.current_user_id', true))
           WITH CHECK (owner_id = current_setting('app.current_user_id', true))""",
)


def check_reopen(db, history):
    """Preserve both the content and the unacknowledged publication."""
    try:
        assert db.get_note_by_id("old-note")["content"] == "Iridium bookmark"
        pending = db.sync_outbox.list_pending("300001", 10)
        assert [(row["object_id"], row["seq"]) for row in pending] == [("old-chat", 1)]
        with db.transaction() as conn:
            assert conn.execute("SELECT count(*) AS n FROM conversations WHERE id='old-chat'").fetchone()["n"] == 1
            pinned = conn.execute("SELECT pinned_at FROM notes WHERE id='old-note'").fetchone()["pinned_at"]
            if history == "joined":
                assert pinned is None
                receipt = conn.execute("SELECT receipt FROM notes_sync_first_create_receipts WHERE note_id='old-note'")
                assert receipt.fetchone()["receipt"] == "old-receipt"
            else:
                assert (pinned if isinstance(pinned, str) else pinned.isoformat()) == "2026-12-11T08:00:00+00:00"
    finally:
        db.close_connection()


@pytest.mark.parametrize("history", ["dev", "joined"])
@pytest.mark.parametrize("damaged", [False, True])
def test_installed_sqlite_outbox(tmp_path, history, damaged):
    """Reject missing outbox indexes before changing either historical database."""
    path = historical_sqlite_file(tmp_path, history, 92)
    with closing(sqlite3.connect(path)) as conn:
        for statement in SQLITE_OUTBOX:
            conn.execute(statement)
        conn.execute(INSERT)
        conn.execute("UPDATE db_schema_version SET version=93 WHERE schema_name='rag_char_chat_schema'")
        if damaged:
            conn.execute("DROP INDEX idx_sync_outbox_owner_state_seq")
        conn.commit()
    if damaged:
        original = path.read_bytes()
        with pytest.raises(CharactersRAGDBError):
            CharactersRAGDB(path, "300001")
        assert path.read_bytes() == original
        return
    for _ in range(2):
        check_reopen(CharactersRAGDB(path, "300001"), history)


@pytest.mark.integration
@pytest.mark.postgres
@pytest.mark.parametrize("history", ["dev", "joined"])
@pytest.mark.parametrize("damaged", [False, True])
def test_installed_postgres_outbox(pg_restricted_backend, history, damaged):
    """Reject damaged owner policies before publishing a new schema version."""
    backend = pg_restricted_backend
    load_postgres_history(backend, history, 98)
    with backend.transaction() as conn:
        for statement in POSTGRES_OUTBOX:
            conn.execute(statement)
        conn.execute("SELECT set_config('app.current_user_id','300001',true)")
        conn.execute(INSERT)
        conn.execute("UPDATE db_schema_version SET version=99 WHERE schema_name='rag_char_chat_schema'")
        if damaged:
            conn.execute("DROP POLICY sync_outbox_owner ON sync_outbox")
    if damaged:
        with pytest.raises(CharactersRAGDBError):
            CharactersRAGDB(":memory:", "300001", backend=backend)
        assert backend.execute(STAMP).scalar == 99
        assert not backend.table_exists("owned_workspace_stores")
        return
    for _ in range(2):
        check_reopen(CharactersRAGDB(":memory:", "300001", backend=backend), history)
