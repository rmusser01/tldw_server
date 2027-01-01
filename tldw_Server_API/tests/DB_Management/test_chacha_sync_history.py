"""Open files from both historical constructors, including parent/child data and FTS."""

import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import PureWindowsPath

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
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
            existing_revision = c.execute(
                "SELECT tool_policy_binding_revision FROM workspaces WHERE id='binding-ws'"
            ).fetchone()[0]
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
            assert db._get_db_version(c) == db._CURRENT_SCHEMA_VERSION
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


@pytest.mark.parametrize("history", ["dev", "joined"])
def test_conflicting_released_v92_databases_preserve_pins_and_receipts(tmp_path, history):
    path = historical_sqlite_file(tmp_path, history, 92)
    for _ in range(2):
        db = CharactersRAGDB(path, "300001")
        try:
            with db.transaction() as conn:
                assert db._get_db_version(conn) == db._CURRENT_SCHEMA_VERSION
                for query in ("SELECT pinned_at FROM notes WHERE id='old-note'",
                              "SELECT pinned_at FROM conversations WHERE id='old-chat'"):
                    assert conn.execute(query).fetchone()[0] == ("2026-12-11T08:00:00+00:00" if history == "dev" else None)
                receipt = conn.execute("SELECT receipt FROM notes_sync_first_create_receipts WHERE note_id='old-note'").fetchone()
                assert (receipt[0] if receipt else None) == ("old-receipt" if history == "joined" else None)
                assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        finally:
            db.close_all_connections()


@pytest.mark.parametrize("damage", [
    "ALTER TABLE notes DROP COLUMN pinned_at",
    "ALTER TABLE conversations RENAME COLUMN pinned_at TO old_pin",
])
def test_incomplete_released_pin_pair_fails_before_writing(tmp_path, damage):
    path = historical_sqlite_file(tmp_path, "dev", 92)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(damage)
        conn.commit()
    before = path.read_bytes()
    with pytest.raises(CharactersRAGDBError, match="pin columns"):
        CharactersRAGDB(path, "300001")
    assert path.read_bytes() == before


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
                     WHEN NEW.version=93 BEGIN SELECT RAISE(ABORT,'simulated interruption'); END""")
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
        assert db._get_db_version(db.get_connection()) == db._CURRENT_SCHEMA_VERSION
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


@pytest.mark.parametrize(
    "version,damage",
    [
        (90, "DROP TRIGGER conversation_scope_epoch_advance"),
        (91, "DROP TRIGGER workspaces_tool_binding_revision_advance"),
        (
            91,
            "DROP TRIGGER workspaces_tool_binding_revision_insert; CREATE TRIGGER workspaces_tool_binding_revision_insert AFTER INSERT ON workspaces BEGIN SELECT 1; END",
        ),
        (90, "ALTER TABLE workspaces ADD COLUMN tool_policy_binding_revision TEXT"),
        (91, "UPDATE db_schema_version SET version=93 WHERE schema_name='rag_char_chat_schema'"),
    ],
)
def test_rejects_changed_dev_revision_catalog_without_writing_any_bytes(tmp_path, version, damage):
    path = historical_sqlite_file(tmp_path, "dev", version)
    with closing(sqlite3.connect(path)) as c:
        c.execute("PRAGMA journal_mode=DELETE")
        c.executescript(damage)
        c.commit()
    original = path.read_bytes()
    with pytest.raises(CharactersRAGDBError):
        CharactersRAGDB(path, "300001")
    assert path.read_bytes() == original
    assert not path.with_name(path.name + "-wal").exists()


@pytest.mark.parametrize("active", [False, True], ids=["closed-wal", "live-wal"])
def test_wal_rejection_preserves_database_and_wal_files(tmp_path, active):
    path = historical_sqlite_file(tmp_path, "dev", 91)
    writer = sqlite3.connect(path)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        writer.execute("DROP TRIGGER workspaces_tool_binding_revision_advance")
        writer.commit()
        if not active:
            writer.close()
        durable = {f.name: f.read_bytes() for f in tmp_path.iterdir() if not f.name.endswith("-shm")}
        names = {f.name for f in tmp_path.iterdir()}
        with pytest.raises(CharactersRAGDBError):
            CharactersRAGDB(path, "300001")
        assert {f.name for f in tmp_path.iterdir()} == names
        assert {f.name: f.read_bytes() for f in tmp_path.iterdir() if not f.name.endswith("-shm")} == durable
    finally:
        writer.close()


@pytest.mark.parametrize("damaged", [False, True], ids=["committed-row", "committed-schema-damage"])
def test_uncheckpointed_wal_without_shared_memory_is_read_before_open(tmp_path, damaged):
    original = tmp_path / "active"
    original.mkdir()
    path = historical_sqlite_file(original, "dev", 91)
    # A backup or interrupted process can leave the durable WAL without transient shared memory.
    recovered = tmp_path / "recovered"
    recovered.mkdir()
    target = recovered / "chacha.sqlite"
    with closing(sqlite3.connect(path)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        writer.execute("UPDATE notes SET content='committed to WAL' WHERE id='old-note'")
        if damaged:
            writer.execute("DROP TRIGGER conversation_scope_epoch_advance")
        writer.commit()
        shutil.copyfile(path, target)
        shutil.copyfile(path.with_name("chacha.sqlite-wal"), target.with_name("chacha.sqlite-wal"))
    if damaged:
        before = {f.name: f.read_bytes() for f in recovered.iterdir()}
        with pytest.raises(CharactersRAGDBError):
            CharactersRAGDB(target, "300001")
        assert {f.name: f.read_bytes() for f in recovered.iterdir()} == before
    else:
        db = CharactersRAGDB(target, "300001")
        try:
            assert db.get_note_by_id("old-note")["content"] == "committed to WAL"
        finally:
            db.close_connection()


def test_open_live_wal_preserves_committed_pages_and_scope_epoch(tmp_path):
    path = historical_sqlite_file(tmp_path, "dev", 91)
    with closing(sqlite3.connect(path)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        writer.execute("UPDATE notes SET content='live WAL edit' WHERE id='old-note'")
        writer.execute("UPDATE conversations SET deleted=TRUE WHERE id='old-chat'")
        writer.commit()
        # Immutable mode deliberately ignores WAL, proving the main file alone is stale.
        with closing(sqlite3.connect(path.as_uri() + "?immutable=1", uri=True)) as main:
            assert main.execute("SELECT content FROM notes WHERE id='old-note'").fetchone()[0] == "Iridium bookmark"
        db = CharactersRAGDB(path, "300001")
        try:
            assert db.get_note_by_id("old-note")["content"] == "live WAL edit"
            assert (
                db.get_connection().execute("SELECT scope_epoch FROM conversations WHERE id='old-chat'").fetchone()[0]
                == 3
            )
        finally:
            db.close_connection()


@pytest.mark.parametrize("damaged", [False, True], ids=["supported", "rejected"])
def test_hot_rollback_journal_recovers_only_after_catalog_recognition(tmp_path, damaged):
    path = historical_sqlite_file(tmp_path, "dev", 91)
    with closing(sqlite3.connect(path)) as setup:
        setup.execute("PRAGMA journal_mode=DELETE")
        if damaged:
            setup.execute("DROP TRIGGER conversation_scope_epoch_advance")
        setup.execute("CREATE TABLE rollback_pages(contents BLOB)")
        setup.executemany("INSERT INTO rollback_pages VALUES(zeroblob(4096))", [()] * 40)
        setup.commit()
    # Crash a real writer after dirty pages spill to disk. The original
    # revision and Note must be recovered from SQLite's hot undo journal.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """import os, sqlite3, sys
c = sqlite3.connect(sys.argv[1])
c.execute("PRAGMA cache_size=4")
c.execute("BEGIN IMMEDIATE")
c.execute("UPDATE notes SET content='interrupted edit' WHERE id='old-note'")
c.execute("UPDATE rollback_pages SET contents=randomblob(4096)")
os._exit(0)
""",
            str(path),
        ],
        check=True,
    )
    journal = path.with_name(path.name + "-journal")
    assert journal.read_bytes()[:8] == bytes.fromhex("d9d505f920a163d7")
    if damaged:
        original = {f.name: f.read_bytes() for f in tmp_path.iterdir()}
        with pytest.raises(CharactersRAGDBError):
            CharactersRAGDB(path, "300001")
        assert {f.name: f.read_bytes() for f in tmp_path.iterdir()} == original
    else:
        db = CharactersRAGDB(path, "300001")
        try:
            assert db.get_note_by_id("old-note")["content"] == "Iridium bookmark"
        finally:
            db.close_connection()

def test_existing_sqlite_uri_preserves_drive_for_windows_preflight(monkeypatch):
    """Parse a Windows file URI without consulting the machine running the tests."""
    from tldw_Server_API.app.core.DB_Management.backends import sqlite_backend

    class WindowsPathProbe(PureWindowsPath):
        @classmethod
        def cwd(cls):
            return cls("C:/unrelated")

        def resolve(self):
            return self

        def expanduser(self):
            return self

    monkeypatch.setattr(sqlite_backend, "Path", WindowsPathProbe)
    config = DatabaseConfig(
        backend_type=BackendType.SQLITE,
        sqlite_path="file:///D:/User%20Data/Notes%23%2520.db?mode=rw",
    )
    path = SQLiteBackend(config).database_file_path
    assert path == PureWindowsPath("D:/User Data/Notes#%20.db")
    assert path.is_absolute()


@pytest.mark.parametrize("uri", [False, True], ids=["external-file", "external-uri"])
def test_injected_backend_checks_its_actual_file_before_wal_configuration(tmp_path, uri):
    path = historical_sqlite_file(tmp_path, "dev", 91)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("DROP TRIGGER workspaces_tool_binding_revision_advance")
        conn.commit()
    original = {f.name: f.read_bytes() for f in tmp_path.iterdir()}
    target = path.as_uri() + "?mode=rw" if uri else str(path)
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=target, sqlite_wal_mode=True))
    try:
        assert backend.database_file_path == path.resolve()
        with pytest.raises(CharactersRAGDBError):
            CharactersRAGDB(":memory:" if uri else tmp_path / "another.sqlite", "300001", backend=backend)
        assert {f.name: f.read_bytes() for f in tmp_path.iterdir()} == original
    finally:
        if backend.initialized_pool:
            backend.initialized_pool.close_all()
