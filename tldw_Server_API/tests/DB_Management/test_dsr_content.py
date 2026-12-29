"""Owner-scoped erasure using production content schemas and disposable stores."""

import io
import os
import sqlite3
from contextlib import closing, nullcontext
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.DB_Management import content_backend
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.services import admin_data_subject_requests_service as service

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture(params=["sqlite", "postgresql"])
def store(request, tmp_path, monkeypatch):
    """Only the test backend owns records. PostgreSQL has no local mirror."""
    pg = request.param == "postgresql"
    backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config")) if pg else None
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", request.param)
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(content_backend, "get_content_backend", lambda config: backend)
    monkeypatch.setattr(service.DatabasePaths, "get_media_db_path", lambda uid: tmp_path / f"media-{uid}.db")
    monkeypatch.setattr(service.DatabasePaths, "get_chacha_db_path", lambda uid: tmp_path / f"chat-{uid}.db")
    try:
        yield backend
    finally:
        if backend is not None:
            backend.get_pool().close_all()


def _seed(db, owner):
    media_id, _, _ = db.add_media_with_keywords(
        title=f"Sample {owner}",
        content=f"literature{owner}",
        media_type="document",
        owner_user_id=owner,
    )
    with db.transaction() as conn:
        for entity, query in {
            "MediaChunks": "INSERT INTO MediaChunks(media_id,chunk_text,uuid,client_id,last_modified) "
            "VALUES (?, 'passage', ?, ?, CURRENT_TIMESTAMP)",
            "Transcripts": "INSERT INTO Transcripts(media_id,transcription,uuid,client_id,last_modified) "
            "VALUES (?, 'transcript', ?, ?, CURRENT_TIMESTAMP)",
            "DocumentVersions": "INSERT INTO DocumentVersions(media_id,version_number,content,uuid,client_id,last_modified) "
            "VALUES (?, 99, 'draft', ?, ?, CURRENT_TIMESTAMP)",
            "UnvectorizedMediaChunks": "INSERT INTO UnvectorizedMediaChunks(media_id,chunk_index,chunk_text,uuid,client_id,last_modified) "
            "VALUES (?, 99, 'excerpt', ?, ?, CURRENT_TIMESTAMP)",
        }.items():
            key = str(uuid4())
            db.execute_query(query, (media_id, key, str(owner)), connection=conn)
            db._log_sync_event(conn, entity, key, "create", 1, {"body": f"literature{owner}"})
        event = next(e for e in db.get_sync_log_entries() if e["entity"] == "Media" and e["client_id"] == str(owner))
        db._log_sync_event(conn, "Other", event["entity_uuid"], "create", 1, {"marker": "control"})
        db._log_sync_event(conn, "Media", event["entity_uuid"], "delete", 2, {"deleted": True})
    return media_id


def _snapshots(db, owner):
    events = [e for e in db.get_sync_log_entries() if e["client_id"] == str(owner)]
    assert [e["entity"] for e in events if e["entity"] == "Other" or e["operation"] == "delete"] == ["Other", "Media"]
    return [e for e in events if f"literature{owner}" in str(e["payload"])]


def _assert_rows(db, media_id, present):
    for query in (
        "SELECT id FROM Media WHERE id = ?",
        "SELECT id FROM MediaChunks WHERE media_id = ?",
        "SELECT id FROM UnvectorizedMediaChunks WHERE media_id = ?",
        "SELECT id FROM Transcripts WHERE media_id = ?",
        "SELECT id FROM DocumentVersions WHERE media_id = ?",
    ):
        assert bool(db.execute_query(query, (media_id,)).fetchall()) is present, query


async def test_media_removes_derivatives_and_fts_only_for_subject(store):
    data = {}
    try:
        for owner in (7, 8):
            with scoped_context(user_id=owner):
                db = MediaDatabase(
                    str(service.DatabasePaths.get_media_db_path(owner)), client_id=str(owner), backend=store
                )
                media_id = _seed(db, owner)
                data[owner] = db, media_id
                _assert_rows(db, media_id, True)
                assert _snapshots(db, owner)
                if store is None:
                    db.ensure_chunk_fts()
                    db.execute_query(
                        "INSERT INTO unvectorized_chunks_fts(unvectorized_chunks_fts) VALUES('rebuild')", commit=True
                    )
                    assert db.execute_query(
                        "SELECT rowid FROM media_fts WHERE media_fts MATCH ?", (f"literature{owner}",)
                    ).fetchone()
        with scoped_context(user_id=8, is_admin=True):
            assert await service._count_media_records(7) == 1
            assert await service._erase_media_records(7) == 1
            assert await service._erase_media_records(7) == 0
            assert await service._count_media_records(7) == 0
        for owner, (db, mid) in data.items():
            with scoped_context(user_id=owner):
                _assert_rows(db, mid, owner == 8)
                assert bool(_snapshots(db, owner)) == (owner == 8)
                if store is None:
                    assert bool(
                        db.execute_query(
                            "SELECT rowid FROM media_fts WHERE media_fts MATCH ?", (f"literature{owner}",)
                        ).fetchone()
                    ) == (owner == 8)
                    assert bool(
                        db.execute_query(
                            "SELECT rowid FROM unvectorized_chunks_fts WHERE unvectorized_chunks_fts MATCH 'excerpt'"
                        ).fetchone()
                    ) == (owner == 8)
    finally:
        for db, _ in data.values():
            db.close_connection()


async def test_incomplete_media_delete_rolls_back(tmp_path, monkeypatch):
    path = tmp_path / "media.db"
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.setattr(service.DatabasePaths, "get_media_db_path", lambda _: path)
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript("""
            CREATE TABLE Media(id INTEGER PRIMARY KEY);
            INSERT INTO Media VALUES (1);
            CREATE TABLE Transcripts(media_id INTEGER);
            INSERT INTO Transcripts VALUES (1);
            CREATE TRIGGER skip_delete BEFORE DELETE ON Transcripts BEGIN SELECT RAISE(IGNORE); END;
        """)
    with pytest.raises(RuntimeError):
        await service._erase_media_records(7)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT id FROM Media").fetchall() == [(1,)]


async def test_postgres_chat_and_notes_have_no_local_mirror(monkeypatch, tmp_path, pg_database_config):
    from tldw_Server_API.app.core.config import load_comprehensive_config
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("TLDW_CONTENT_PG_DSN", pg_database_config.postgres_connection_string())
    monkeypatch.setattr(service.DatabasePaths, "get_chacha_db_path", lambda uid: tmp_path / f"chat-{uid}.db")
    backend = content_backend.get_content_backend(load_comprehensive_config())
    try:
        for owner in (7, 8):
            with scoped_context(user_id=owner), chacha_operation(independent=True):
                db = CharactersRAGDB(tmp_path / f"chat-{owner}.db", client_id=str(owner), backend=backend)
                try:
                    db.add_note(title="Sample", content=f"Note {owner}")
                    cid = db.add_conversation({"title": f"Conversation {owner}"})
                    db.add_message({"conversation_id": cid, "sender": "user", "content": "Test"})
                    with db.transaction() as conn:
                        conn.execute(
                            "INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload) "
                            "SELECT 'notes',id,'create',CURRENT_TIMESTAMP,client_id,1,'{}' FROM notes WHERE client_id=?",
                            (str(owner),),
                        )
                        conn.execute(
                            "INSERT INTO sync_log(entity,entity_id,operation,timestamp,client_id,version,payload) "
                            "SELECT 'messages',id,'create',CURRENT_TIMESTAMP,client_id,1,'{}' FROM messages WHERE conversation_id=?",
                            (cid,),
                        )
                    if owner == 7:
                        with db.transaction() as conn:
                            conn.execute(
                                "INSERT INTO workspace_chat_startup_receipts"
                                "(owner_user_id,key_digest,request_fingerprint,binding_digest,workspace_id,conversation_id) "
                                "VALUES (?,?,?,?,?,?)",
                                ("7", "a" * 64, "b" * 64, "c" * 64, "ws", cid),
                            )
                            conn.execute("UPDATE conversations SET client_id='8' WHERE id=?", (cid,))
                finally:
                    db.close_connection()
        with scoped_context(user_id=8, is_admin=True):
            assert await service._count_chat_messages(8) == 1
            assert await service._count_chat_messages(7) == 1
            assert await service._count_notes(7) == 1
            assert await service._erase_chat_messages(7) == 2
            assert await service._count_chat_messages(7) == 0
            assert (
                backend.execute(
                    "SELECT conversation_id FROM workspace_chat_startup_receipts WHERE owner_user_id='7'"
                ).one["conversation_id"]
                is None
            )
            assert await service._count_notes(7) == 1
            assert await service._erase_notes(7) == 1
            assert await service._count_notes(7) == 0
            assert await service._count_chat_messages(8) == 1
            assert await service._count_notes(8) == 1
            events = backend.execute("SELECT entity,client_id FROM sync_log WHERE entity IN ('messages','notes')").rows
            assert {(e["entity"], e["client_id"]) for e in events} == {("messages", "8"), ("notes", "8")}
    finally:
        content_backend.clear_cached_backend()


@pytest.mark.parametrize("broken", [False, True])
async def test_media_store_must_exist_and_be_readable(tmp_path, monkeypatch, broken):
    path = tmp_path / "media.db"
    if broken:
        path.write_bytes(b"unreadable")
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.setattr(service.DatabasePaths, "get_media_db_path", lambda _: path)
    with pytest.raises(service.DataSubjectRequestCoverageUnavailableError):
        await service._count_media_records(7)
    with pytest.raises(sqlite3.Error):
        await service._erase_media_records(7)
    assert path.exists() == broken


async def test_unavailable_postgres_cannot_fall_back_to_sqlite(tmp_path, monkeypatch):
    path = tmp_path / "media.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript("CREATE TABLE Media(id INTEGER PRIMARY KEY); INSERT INTO Media VALUES (1);")
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    monkeypatch.setattr(content_backend, "get_content_backend", lambda config: None)
    monkeypatch.setattr(service.DatabasePaths, "get_media_db_path", lambda _: path)
    with pytest.raises(RuntimeError):
        await service._erase_media_records(7)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT id FROM Media").fetchall() == [(1,)]


@pytest.mark.parametrize("receipts", [False, True])
async def test_silent_chat_delete_failure_rolls_back(tmp_path, monkeypatch, receipts):
    path = tmp_path / "chats.db"
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.setattr(service.DatabasePaths, "get_chacha_db_path", lambda _: path)
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript("""
            CREATE TABLE conversations(id TEXT PRIMARY KEY, client_id TEXT);
            CREATE TABLE messages(id TEXT PRIMARY KEY, conversation_id TEXT);
            INSERT INTO conversations VALUES ('c', '7');
            INSERT INTO messages VALUES ('m', 'c');
            CREATE TRIGGER ignored BEFORE DELETE ON conversations BEGIN SELECT RAISE(IGNORE); END;
        """)
        if receipts:
            conn.execute("CREATE TABLE workspace_chat_startup_receipts(conversation_id TEXT,owner_user_id TEXT)")
    with pytest.raises(RuntimeError):
        await service._erase_chat_messages(7)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT id FROM messages").fetchall() == [("m",)]


@pytest.mark.parametrize("category", ["chat_messages", "notes"])
async def test_recorded_category_cannot_succeed_when_store_disappears(tmp_path, monkeypatch, category):
    path = tmp_path / "missing.db"
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.setattr(service.DatabasePaths, "get_chacha_db_path", lambda _: path)
    with pytest.raises(RuntimeError):
        await service._ERASURE_HANDLERS[category](7)
    assert not path.exists()


async def test_sqlite_chat_receipt_precedes_another_owners_writer_label(tmp_path, monkeypatch):
    path = tmp_path / "chats.db"
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.setattr(service.DatabasePaths, "get_chacha_db_path", lambda _: path)
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript("""
            CREATE TABLE conversations(id TEXT PRIMARY KEY, client_id TEXT, deleted INTEGER DEFAULT 0);
            CREATE TABLE messages(id TEXT PRIMARY KEY, conversation_id TEXT, deleted INTEGER DEFAULT 0);
            CREATE TABLE workspace_chat_startup_receipts(
                conversation_id TEXT REFERENCES conversations(id) ON DELETE SET NULL, owner_user_id TEXT
            );
            INSERT INTO conversations(id,client_id) VALUES ('c', '8');
            INSERT INTO messages(id,conversation_id) VALUES ('m', 'c');
            INSERT INTO workspace_chat_startup_receipts VALUES ('c', '7');
            CREATE TABLE sync_log(entity TEXT, entity_id TEXT, client_id TEXT, operation TEXT);
            INSERT INTO sync_log VALUES ('conversations','c','7','create'), ('messages','m','7','update'),
                ('notes','m','7','create'), ('messages','m','7','delete');
        """)
    assert await service._count_chat_messages(8) == 0
    assert await service._erase_chat_messages(8) == 0
    assert await service._count_chat_messages(7) == 1
    assert await service._erase_chat_messages(7) == 2
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT entity, operation FROM sync_log ORDER BY entity").fetchall() == [
            ("messages", "delete"),
            ("notes", "create"),
        ]


async def test_postgres_conflicting_snapshot_owner_rolls_back(pg_database_config, tmp_path, monkeypatch):
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
    monkeypatch.setattr(content_backend, "get_content_backend", lambda config: backend)
    with scoped_context(user_id=7):
        db = MediaDatabase(str(tmp_path / "sample.db"), client_id="7", backend=backend)
        try:
            media_id = _seed(db, 7)
            db.execute_query(
                "INSERT INTO sync_log(entity,entity_uuid,operation,timestamp,client_id,version,payload) "
                "SELECT 'Media',uuid,'create',CURRENT_TIMESTAMP,'8',1,'{}' FROM Media WHERE id=?",
                (media_id,),
                commit=True,
            )
            with pytest.raises(RuntimeError, match="Unresolved sync snapshots"):
                await service._erase_media_records(7)
            _assert_rows(db, media_id, True)
            assert _snapshots(db, 7)
            assert any(e["client_id"] == "8" for e in db.get_sync_log_entries())
        finally:
            db.close_connection()
            backend.get_pool().close_all()


@pytest.mark.parametrize("preview", [True, False], ids=["preview", "erase"])
async def test_conflicting_chat_receipts_block_the_entire_category(store, tmp_path, preview):
    """An owner cannot receive a successful partial result for a disputed conversation."""
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    with scoped_context(user_id=7, is_admin=True), chacha_operation(independent=True):
        db = CharactersRAGDB(tmp_path / "chat-7.db", client_id="7", backend=store)
        try:
            disputed = db.add_conversation({"title": "Disputed"})
            owned = db.add_conversation({"title": "Owned"})
            for cid in (disputed, owned):
                db.add_message({"conversation_id": cid, "sender": "user", "content": "Keep"})
            with db.transaction() as conn:
                for owner in ("7", "8"):
                    conn.execute(
                        "INSERT INTO workspace_chat_startup_receipts "
                        "(owner_user_id,key_digest,request_fingerprint,binding_digest,workspace_id,conversation_id) "
                        "VALUES (?,?,?,?,?,?)",
                        (owner, "a" * 64, "b" * 64, "c" * 64, "ws", disputed),
                    )
            if preview:
                with pytest.raises(service.DataSubjectRequestCoverageUnavailableError):
                    await service._count_chat_messages(7)
            else:
                with pytest.raises(RuntimeError, match="ownership"):
                    await service._erase_chat_messages(7, require_existing=True)
            with db.transaction() as conn:
                for cid in (disputed, owned):
                    assert conn.execute("SELECT 1 FROM messages WHERE conversation_id=?", (cid,)).fetchone()
        finally:
            db.close_connection()


@pytest.fixture(params=["sqlite", "postgresql"])
async def older_note_files(request, tmp_path, monkeypatch):
    """Give each owner two older uploads and a file of a purged note, and yield their attachment folders."""
    from fastapi import UploadFile

    from tldw_Server_API.app.api.v1.endpoints import notes as notes_api
    from tldw_Server_API.app.core.config import load_comprehensive_config
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", request.param)
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    backend = None
    if request.param == "postgresql":
        config = request.getfixturevalue("pg_database_config")
        monkeypatch.setenv("TLDW_CONTENT_PG_DSN", config.postgres_connection_string())
        backend = content_backend.get_content_backend(load_comprehensive_config())
    folders = {}
    try:
        for owner in (7, 8):
            with scoped_context(user_id=owner), chacha_operation(independent=True):
                path = service.DatabasePaths.get_chacha_db_path(owner)
                db = CharactersRAGDB(path, client_id=str(owner), backend=backend)
                try:
                    note_id = db.add_note(title="Sample", content=f"Note {owner}")
                finally:
                    db.close_connection()
            note_dir = notes_api._get_note_attachments_dir(owner, note_id, create=True)
            for name in ("first.txt", "second.txt"):
                upload = UploadFile(io.BytesIO(f"private {owner}".encode()), filename=name)
                await notes_api._store_legacy_attachment(upload, note_dir, name, name, 1024, None)
            # Files of a note purged earlier, whose own cleanup failed, are the subject's too.
            (note_dir.parent / "purged-note").mkdir()
            (note_dir.parent / "purged-note" / "old.txt").write_text(f"private {owner}")
            folders[owner] = note_dir.parent
        yield folders
    finally:
        content_backend.clear_cached_backend()


def _files(folder):
    return {str(path.relative_to(folder)): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


async def test_notes_erasure_removes_older_attachment_files_only_for_subject(older_note_files):
    other_before = _files(older_note_files[8])
    assert len(_files(older_note_files[7])) == len(other_before) == 5

    assert await service._erase_notes(7) == 1

    assert not older_note_files[7].exists()
    assert _files(older_note_files[8]) == other_before
    assert await service._erase_notes(7) == 0


def _in_attachment_folder(path, options):
    """Whether rmtree is removing this file: by open folder on POSIX, by full path on Windows."""
    return options.get("dir_fd") is not None or "notes_attachments" in str(path)


async def test_interrupted_attachment_erasure_is_finished_by_the_next_attempt(older_note_files, monkeypatch):
    repo = MagicMock()
    repo.erasure_guard.return_value = nullcontext()
    repo.update_request_status = AsyncMock(side_effect=lambda *_args, **_kwargs: {})

    async def execute():
        return await service.execute_dsr_erasure(
            request_id=1, user_id=7, selected_categories=["notes"], dsr_repo=repo
        )

    unlink = os.unlink
    removed = []

    def fail_after_one_file(path, **options):
        if _in_attachment_folder(path, options):
            if removed:
                raise PermissionError("private file name")
            removed.append(path)
        unlink(path, **options)

    with monkeypatch.context() as patch:
        patch.setattr(os, "unlink", fail_after_one_file)
        assert (await execute())["status"] == "failed"
    assert len(_files(older_note_files[7])) == 4
    assert await service._count_notes(7) == 0

    assert (await execute())["status"] == "completed"
    assert not older_note_files[7].exists()
    assert _files(older_note_files[8])


async def test_attachment_erasure_continues_when_note_folders_vanish(older_note_files, monkeypatch):
    unlink = os.unlink
    vanished = []

    def another_cleanup_was_faster(path, **options):
        if _in_attachment_folder(path, options) and not vanished:
            for note_dir in list(older_note_files[7].iterdir()):
                vanished.append(note_dir)
                for file in list(note_dir.iterdir()):
                    unlink(file)
                note_dir.rmdir()
        unlink(path, **options)

    monkeypatch.setattr(os, "unlink", another_cleanup_was_faster)
    assert await service._erase_notes(7) == 1

    assert len(vanished) == 2
    assert not older_note_files[7].exists()
    assert len(_files(older_note_files[8])) == 5


async def test_attachment_erasure_fails_when_the_folder_is_a_broken_link(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    (tmp_path / "7").mkdir()
    link = tmp_path / "7" / "notes_attachments"
    try:
        link.symlink_to(tmp_path / "unmounted", target_is_directory=True)
    except OSError:
        pytest.skip("this system does not allow symbolic links")

    with pytest.raises(OSError):
        service._erase_older_note_files(7)
    assert link.is_symlink()
