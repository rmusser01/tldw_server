"""Open files from both historical constructors, including parent/child data and FTS."""

import sqlite3
from contextlib import closing

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.tests.helpers.chacha_sync_history import historical_sqlite_file


@pytest.mark.parametrize(
    "history,version",
    [("checkpoint", v) for v in range(87, 90)] + [("dev", v) for v in range(87, 92)],
)
def test_both_installed_histories_preserve_data_on_upgrade_and_reopen(tmp_path, history, version):
    path = historical_sqlite_file(tmp_path, history, version)
    existing_revision = None
    if version == 91:
        with closing(sqlite3.connect(path)) as c:
            existing_revision = c.execute("SELECT tool_policy_binding_revision FROM workspaces WHERE id='binding-ws'").fetchone()[0]
    if history == "dev":
        with closing(sqlite3.connect(path)) as c:
            c.execute("INSERT INTO workspaces(id,name,client_id) VALUES('study-ws','Historical study','300001')")
            c.execute(
                "INSERT INTO research_study_outputs VALUES('300001','study-ws','old-study',?,'quiz',1,'{}','2026-12-01')",
                ("f" * 64,),
            )
            c.commit()
    for _ in range(2):
        db = CharactersRAGDB(path, "300001")
        try:
            c = db.get_connection()
            assert db._get_db_version(c) == 92
            assert c.execute("SELECT content FROM notes WHERE id='old-note'").fetchone()[0] == "Iridium bookmark"
            assert c.execute("SELECT COUNT(*) FROM notes_fts WHERE notes_fts MATCH 'Iridium'").fetchone()[0] == 1
            assert (
                c.execute("SELECT COUNT(*) FROM persona_visual_pack_reviews WHERE id='old-review'").fetchone()[0] == 1
            )
            assert (
                c.execute("SELECT media_uuid FROM document_chat_links WHERE conversation_id='old-chat'").fetchone()[0]
                == "media-id"
            )
            assert c.execute("PRAGMA foreign_key_check").fetchall() == []
            assert c.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            assert (
                "video_clips"
                in c.execute("SELECT sql FROM sqlite_schema WHERE name='persona_visual_packs'").fetchone()[0]
            )
            epoch = c.execute("SELECT scope_epoch FROM conversations WHERE id='old-chat'").fetchone()[0]
            assert epoch == (2 if version >= 90 else 0)
            if version >= 90:
                revision = db.workspace_store.get_tool_binding_revision("binding-ws", owner_id="300001")
                assert revision and (existing_revision is None or revision.revision == existing_revision)
                existing_revision = revision.revision
            study = c.execute(
                "SELECT operation_id FROM research_study_outputs WHERE workspace_id='study-ws'"
            ).fetchall()
            assert [row[0] for row in study] == (["old-study"] if history == "dev" else [])
            receipt = c.execute(
                "SELECT receipt FROM notes_sync_first_create_receipts WHERE note_id='old-note'"
            ).fetchone()
            assert (receipt[0] if receipt else None) == ("old-receipt" if history == "checkpoint" else None)
            purged = c.execute("SELECT COUNT(*) FROM notes_purged_identities WHERE note_id='retired-note'").fetchone()[
                0
            ]
            assert purged == int(history == "checkpoint" and version >= 88)
            files = c.execute("SELECT file_data FROM message_files WHERE message_id='old-message'").fetchall()
            assert [row[0] for row in files] == ([b"abc"] if history == "checkpoint" and version == 89 else [])
            sources = c.execute(
                "SELECT result_json FROM persona_visual_conversion_publications WHERE source_id='old-source'"
            ).fetchall()
            assert [row[0] for row in sources] == (["{}"] if history == "dev" and version >= 89 else [])
        finally:
            db.close_connection()


@pytest.mark.parametrize(
    "history,damage",
    [
        ("checkpoint", "INSERT INTO db_schema_version(schema_name,version) VALUES('chat_document_generator',1)"),
        ("dev", "CREATE TABLE notes_purged_identities (not_the_receipt TEXT)"),
        ("checkpoint", "CREATE TABLE conversation_feedback (id TEXT, issues TEXT)"),
        ("checkpoint", "DROP TRIGGER notes_purged_update"),
        ("dev", "DROP INDEX research_study_output_page"),
        ("checkpoint", "ALTER TABLE message_files ADD COLUMN extra TEXT"),
        ("dev", "UPDATE db_schema_version SET version=90 WHERE schema_name='rag_char_chat_schema'"),
        ("checkpoint", "UPDATE db_schema_version SET version=91 WHERE schema_name='rag_char_chat_schema'"),
        ("checkpoint", "UPDATE db_schema_version SET version=86 WHERE schema_name='rag_char_chat_schema'"),
    ],
)
def test_mixed_damaged_or_future_file_fails_before_any_schema_or_user_writes(tmp_path, history, damage):
    path = historical_sqlite_file(tmp_path, history, 89)
    with closing(sqlite3.connect(path)) as c:
        c.execute(damage)
        c.commit()
        before = list(c.iterdump())
    with pytest.raises(CharactersRAGDBError):
        CharactersRAGDB(path, "300001")
    with closing(sqlite3.connect(path)) as c:
        assert list(c.iterdump()) == before


@pytest.mark.parametrize("history", ["checkpoint", "dev"])
def test_failed_upgrade_rolls_back_all_fork_steps_and_retries(tmp_path, history):
    path = historical_sqlite_file(tmp_path, history, 87)
    with closing(sqlite3.connect(path)) as c:
        # A failure publishing the final marker exercises rollback after the tables and their data were copied.
        c.execute("""CREATE TRIGGER fail_publish BEFORE UPDATE OF version ON db_schema_version
                     WHEN NEW.version=92 BEGIN SELECT RAISE(ABORT,'simulated interruption'); END""")
        c.commit()
        before = list(c.iterdump())
    with pytest.raises(CharactersRAGDBError, match="simulated interruption"):
        CharactersRAGDB(path, "300001")
    with closing(sqlite3.connect(path)) as c:
        assert list(c.iterdump()) == before
        c.execute("DROP TRIGGER fail_publish")
        c.commit()
    db = CharactersRAGDB(path, "300001")
    try:
        assert db._get_db_version(db.get_connection()) == 92
    finally:
        db.close_connection()


def test_readonly_preflight_preserves_rejected_file_and_journal_mode(tmp_path):
    path = historical_sqlite_file(tmp_path, "dev", 89)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("DROP TABLE research_study_outputs")
        conn.commit()
    before = path.read_bytes()
    with pytest.raises(CharactersRAGDBError):
        CharactersRAGDB(path, "300001")
    assert path.read_bytes() == before
    assert not path.with_name(path.name + "-wal").exists()


def test_rebuild_never_discards_an_unrecognized_persona_trigger(tmp_path):
    path = historical_sqlite_file(tmp_path, "checkpoint", 88)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TRIGGER custom_review AFTER UPDATE ON persona_visual_packs BEGIN SELECT 1; END")
        conn.commit()
    with pytest.raises(CharactersRAGDBError):
        CharactersRAGDB(path, "300001")
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT count(*) FROM sqlite_schema WHERE name='custom_review'").fetchone()[0] == 1


def test_malformed_predecessor_document_table_is_rejected_before_repair(tmp_path):
    path = historical_sqlite_file(tmp_path, "dev", 87)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("DROP TABLE research_study_outputs")
        conn.execute("ALTER TABLE document_chat_links ADD COLUMN unrecognized TEXT")
        conn.execute("UPDATE db_schema_version SET version=86 WHERE schema_name='rag_char_chat_schema'")
        conn.commit()
        before = list(conn.iterdump())
    with pytest.raises(CharactersRAGDBError):
        CharactersRAGDB(path, "300001")
    with closing(sqlite3.connect(path)) as conn:
        assert list(conn.iterdump()) == before
