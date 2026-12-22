"""Owner-local Studio saved versions, independently of enrollment and native audit data."""

import json
import sqlite3
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import BookmarkConflict, BookmarkSelectionError
from tldw_Server_API.app.core.DB_Management import research_studio_exchange as studio
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError, InputError
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import migrated_runtime  # noqa: F401 -- Register the imported fixture for pytest discovery.
from tldw_Server_API.tests.Sync.test_research_chat_exchange import library as library
from tldw_Server_API.tests.Sync.test_research_studio_exchange import _native, _record
from tldw_Server_API.tests.Sync.test_research_studio_file_exchange import _descriptor, _wav
from tldw_Server_API.tests.Sync.test_research_studio_native_files import WAV
from tldw_Server_API.tests.Sync.test_research_studio_native_files import audio as audio
from tldw_Server_API.tests.Sync.test_research_studio_native_files import private_store as private_store
from tldw_Server_API.tests.Sync.test_research_studio_project import DECK, FILE

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]


def test_sqlite_history_starts_at_upgrade_and_detects_missing_table(tmp_path, monkeypatch):
    path = tmp_path / "prior.db"
    with monkeypatch.context() as patch:
        patch.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 100)
        old = CharactersRAGDB(path, "101")
        try:
            store = old.workspace_store
            store.upsert_workspace("real", "Research")
            store.add_workspace_artifact("real", _native(content="Private audit text"))
            store.update_workspace_artifact("real", "native", {"content": "Starting point"}, expected_version=1)
        finally:
            old.close_all_connections()
    db = CharactersRAGDB(path, "101")
    try:
        assert (
            db.get_connection().execute("SELECT 1 FROM sqlite_schema WHERE name='research_studio_history'").fetchone()
        )
        from tldw_Server_API.app.core.DB_Management import research_studio_history as history

        db.workspace_store.update_workspace_artifact("real", "native", {"content": "Now"}, expected_version=2)
        assert [v["content"] for v in history.versions(db, "real", "native", 3)] == ["Starting point", "Now"]
        with db.transaction() as conn:
            conn.execute("DROP TABLE research_studio_history")
    finally:
        db.close_all_connections()
    with pytest.raises(CharactersRAGDBError):
        CharactersRAGDB(path, "101")


def test_multiple_native_edits_and_restore_retain_distinct_passive_snapshots(library):
    from tldw_Server_API.app.core.DB_Management import research_studio_history as history

    db, _, workspace = library
    store = db.workspace_store
    store.add_workspace_artifact(
        "real", _native(producer_metadata={"model": "private"}, version_metadata={"annotation": "private"})
    )
    args = ("real", "native")
    store.update_workspace_artifact(*args, {"total_tokens": 55}, expected_version=1)
    store.update_workspace_artifact(*args, {"content": "Second", "preview_text": "New"}, expected_version=2)
    store.update_workspace_artifact(*args, {"title": "Third", "summary": "Final"}, expected_version=3)
    first = _record(workspace)["artifact"]
    second = {**first, "content": "Second", "preview_text": "New"}
    third = {**second, "title": "Third", "summary": "Final"}
    assert history.versions(db, *args, 4) == [first, second, third]
    with pytest.raises(BookmarkConflict):
        history.restore_version(db, *args, 3, 1)
    for number in [0, 4, True]:
        with pytest.raises(BookmarkSelectionError):
            history.restore_version(db, *args, 4, number)
    restored = history.restore_version(db, *args, 4, 1)
    assert restored["version"] == 5 and restored["id"] == "native" and restored["total_tokens"] == 55
    assert restored["producer_metadata"] == {"model": "private"}
    assert history.versions(db, *args, 5) == [first, second, third, first]
    with db.transaction() as conn:
        assert history.capture_history(db, conn, workspace, restored) == [first, second, third]
    store.delete_workspace_artifact(*args)
    store.add_workspace_artifact("real", _native(content="New instance"))
    assert [r["content"] for r in history.versions(db, *args, 1)] == ["New instance"]


def test_offline_native_quiz_keeps_local_sources_and_checks_reuse(tmp_path):
    from tldw_Server_API.app.core.DB_Management import research_studio_history as history

    db = CharactersRAGDB(tmp_path / "offline.db", "101")
    try:
        store = db.workspace_store
        store.upsert_workspace("real", "Research")
        store.add_workspace_source("real", {"id": "local", "media_id": 23})
        question = {"question": "Where?", "answer": "Here", "sourceMediaId": 23}
        source = {"sourceId": "local", "mediaId": 23, "title": "Paper"}
        coverage = {
            "selectedSourceIds": ["local"],
            "usableSources": [source],
            "truncatedSources": [],
            "skippedSources": [],
            "minimumUsableSourcesMet": True,
        }
        client = {"schemaVersion": 1, "sourceCoverage": coverage, "data": {"questions": [question], "quizId": 17}}
        store.add_workspace_artifact(
            "real",
            _native(
                artifact_type="quiz",
                version_metadata={"workspaceClient": client},
                source_lineage={"sources": [source]},
            ),
        )
        args = ("real", "native")
        edit = {"schemaVersion": 1, "data": {"questions": [{"question": "Why?", "answer": "So"}], "quizId": 18}}
        store.update_workspace_artifact(
            *args, {"version_metadata": {"workspaceClient": edit}, "source_lineage": {}}, expected_version=1
        )
        first, latest = history.versions(db, *args, 2)
        assert first["source_ids"] == ["local"] and first["data"] == {"questions": [question]}
        assert latest["source_ids"] == []
        restored = history.restore_version(db, *args, 2, 1)
        assert restored["source_lineage"] == {"sources": [source]}
        restored_client = restored["version_metadata"]["workspaceClient"]
        assert restored_client["sourceCoverage"] == coverage
        assert restored_client["data"] == {"questions": [question], "quizId": 18}
        history.restore_version(db, *args, 3, 2)
        store.delete_workspace_source("real", "local")
        store.add_workspace_source("real", {"id": "local", "media_id": 24})
        with pytest.raises(BookmarkConflict):
            history.restore_version(db, *args, 4, 1)
        assert store.get_workspace_artifact(*args)["version"] == 4
    finally:
        db.close_all_connections()


def test_pins_unenrolled_native_original_before_replacement(private_store, audio, tmp_path):
    from tldw_Server_API.app.core.DB_Management import research_studio_history as history

    db = CharactersRAGDB(tmp_path / "native.db", "101")
    try:
        row, storage = audio
        args = (row["workspace_id"], row["id"])
        db.workspace_store.upsert_workspace(args[0], "Teaching")
        db.workspace_store.add_workspace_artifact(args[0], row)
        studio.save_native_file(db, *args, 1, "Talk.wav", _wav())
        storage["is_deleted"] = True
        studio.save_native_file(db, *args, 2, "Talk.wav", _wav(20))
        first, middle, last = history.versions(db, *args, 3)
        assert first["data"] == {} and "private" not in json.dumps(first)
        assert middle["file"] == _descriptor(_wav()) and last["file"] == _descriptor(_wav(20))
        history.restore_version(db, *args, 3, 1)
        assert studio.read_native_file(db, *args, 4) == (first["file"], WAV)
        assert history.versions(db, *args, 4) == [first, middle, last, first]
        with db.transaction() as conn:
            conn.execute("UPDATE research_studio_files SET data=? WHERE sha256=?", (b"bad", middle["file"]["sha256"]))
        with pytest.raises(BookmarkConflict):
            history.restore_version(db, *args, 4, 2)
        assert db.workspace_store.get_workspace_artifact(*args)["version"] == 4
    finally:
        db.close_all_connections()


def test_unrelated_or_private_updates_stay_outside_history(library):
    from tldw_Server_API.app.core.DB_Management import research_studio_history as history

    db, _, _ = library
    store = db.workspace_store
    for n, attrs in enumerate(
        [
            {"owner_id": "202"},
            {"review_state": "accepted"},
            {"status": "generating"},
            {"artifact_type": "unrelated"},
            {"redaction": {"redacted": True}},
            {"version_metadata": {"workspaceClient": {"schemaVersion": 1, "removedFromStudio": True}}},
        ]
    ):
        key = str(n)
        store.add_workspace_artifact("real", _native(key, **attrs))
        store.update_workspace_artifact("real", key, {"content": "Revised"}, expected_version=1)
        with pytest.raises((BookmarkSelectionError, BookmarkConflict)):
            history.restore_version(db, "real", key, 2, 1)
    key = str(uuid4())
    studio.save_native_file(db, "real", key, 0, FILE, json.dumps(DECK).encode())
    studio.save_native_file(db, "real", key, 1, FILE, json.dumps({**DECK, "title": "Edited"}).encode())
    with pytest.raises(BookmarkSelectionError):
        history.versions(db, "real", key, 2)
    with db.transaction() as conn:
        assert not conn.execute("SELECT 1 FROM research_studio_history").fetchall()


def test_history_overflow_rolls_back_card_and_audit(library):
    db, _, _ = library
    store = db.workspace_store
    store.add_workspace_artifact("real", _native(content="a" * 2_100_000))
    with pytest.raises(InputError):
        store.update_workspace_artifact("real", "native", {"content": "b" * 2_100_000}, expected_version=1)
    assert store.get_workspace_artifact("real", "native")["version"] == 1
    assert len(store.list_workspace_artifact_versions("real", "native")) == 1


def test_postgres_history_is_private_to_the_native_owner(request):
    backend = request.getfixturevalue("migrated_runtime").backend
    with scoped_context(user_id=101, org_ids=[], team_ids=[], is_admin=False):
        db = CharactersRAGDB(":memory:", "101", backend=backend)
        try:
            store = db.workspace_store
            store.upsert_workspace("real", "Research")
            store.add_workspace_artifact("real", _native())
            store.update_workspace_artifact("real", "native", {"content": "New"}, expected_version=1)
            with db.transaction() as conn:
                assert conn.execute("SELECT 1 FROM research_studio_history").fetchone()
        finally:
            db.close_connection()
    with scoped_context(user_id=202, org_ids=[], team_ids=[], is_admin=False):
        db = CharactersRAGDB(":memory:", "202", backend=backend)
        try:
            with db.transaction() as conn:
                assert not conn.execute("SELECT 1 FROM research_studio_history").fetchone()
        finally:
            db.close_all_connections()


def test_save_refuses_to_replace_a_corrupt_attached_original(library):
    db, _, _ = library
    args = ("real", "native")
    db.workspace_store.add_workspace_artifact("real", _native(artifact_type="audio_overview"))
    first = studio.save_native_file(db, *args, 1, "Talk.wav", _wav())
    with db.transaction() as conn:
        conn.execute("UPDATE research_studio_files SET data=?", (bytes(len(_wav())),))
    with pytest.raises(InputError):
        studio.save_native_file(db, *args, 2, "Talk.wav", _wav(54))
    assert db.workspace_store.get_workspace_artifact(*args) == first
    with db.transaction() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM research_studio_files").fetchone()["n"] == 1


def test_replay_replaces_the_selected_timeline_without_implicit_local_edits(library):
    from tldw_Server_API.app.core.DB_Management import research_studio_history as history

    db, _, workspace = library
    store = db.workspace_store
    args = ("real", "native")
    store.add_workspace_artifact("real", _native())
    store.update_workspace_artifact(*args, {"content": "Discarded edit"}, expected_version=1)
    first = _record(workspace, "Chosen branch")["artifact"]
    with db.transaction() as conn:
        current = store.update_workspace_artifact(
            *args, {"content": "Chosen latest"}, expected_version=2, record_studio_history=False
        )
        history.install_history(db, conn, workspace, current, [first])
        assert history.capture_history(db, conn, workspace, current) == [first]
    assert history.versions(db, *args, 3) == [first, _record(workspace, "Chosen latest")["artifact"]]
    with db.transaction() as conn:
        history.install_history(db, conn, workspace, current, [])
    assert history.versions(db, *args, 3) == [_record(workspace, "Chosen latest")["artifact"]]


def test_sqlite_error_saving_history_rolls_back_the_entire_edit(tmp_path):
    db = CharactersRAGDB(tmp_path / "rollback.db", "101")
    try:
        store = db.workspace_store
        store.upsert_workspace("real", "Research")
        original = store.add_workspace_artifact("real", _native())
        with db.transaction() as conn:
            conn.execute("""CREATE TRIGGER prevent_versions BEFORE INSERT ON research_studio_history
                            BEGIN SELECT RAISE(ABORT,'failed history'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="failed history"):
            store.update_workspace_artifact("real", "native", {"content": "Edit"}, expected_version=1)
        assert store.get_workspace_artifact("real", "native") == original
        assert len(store.list_workspace_artifact_versions("real", "native")) == 1
    finally:
        db.close_all_connections()


def test_single_oversized_save_cannot_drop_the_prior_output(library):
    db, _, _ = library
    store = db.workspace_store
    original = store.add_workspace_artifact("real", _native())
    with pytest.raises(InputError):
        store.update_workspace_artifact("real", "native", {"content": "a" * 4_194_305}, expected_version=1)
    assert store.get_workspace_artifact("real", "native") == original


def test_oversized_structured_edit_preserves_the_original_flashcards(tmp_path):
    db = CharactersRAGDB(tmp_path / "cards.db", "101")
    try:
        store = db.workspace_store
        store.upsert_workspace("real", "Research")
        client = {"schemaVersion": 1, "data": {"flashcards": [{"front": "A", "back": "B"}]}}
        original = store.add_workspace_artifact(
            "real", _native(artifact_type="flashcards", version_metadata={"workspaceClient": client})
        )
        client["data"]["flashcards"][0]["back"] = "x" * 4_194_305
        with pytest.raises(InputError):
            store.update_workspace_artifact(
                "real", "native", {"version_metadata": {"workspaceClient": client}}, expected_version=1
            )
        assert store.get_workspace_artifact("real", "native") == original
    finally:
        db.close_all_connections()


def test_synced_quiz_history_resolves_only_acknowledged_source_pairs(tmp_path, monkeypatch):
    import hashlib

    from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as parents
    from tldw_Server_API.app.core.DB_Management import research_source_exchange as sources
    from tldw_Server_API.app.core.DB_Management import research_studio_history as history
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
    from tldw_Server_API.app.core.Sync.v2 import media_originals

    monkeypatch.setenv("FILE_STORAGE_PATH", str(tmp_path / "storage"))
    db = CharactersRAGDB(tmp_path / "workspace.db", "101")
    media = MediaDatabase(str(tmp_path / "media.db"), client_id="101")
    try:
        store = db.workspace_store
        store.upsert_workspace("real", "Research")
        device = ("home", "phone")
        epoch = parents.selection(db, *device)["owner_epoch"]
        parents.selection(db, *device, enable_epoch=epoch)
        (workspace,) = parents.scan(db, *device, epoch, None, 10)["items"]
        sources.selection(db, *device, enable_epoch=epoch)
        media_originals.enable_owner(media, "101", *device)
        key, portable, _ = media.add_media_with_keywords(
            url="https://example.test/atlas",
            title="Atlas",
            media_type="document",
            content="Basalt",
            visibility="personal",
            owner_user_id=101,
        )
        location = f"101/media/{key}/atlas.txt"
        path = tmp_path / "storage" / location
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"Basalt")
        media.insert_media_file(
            key,
            "original",
            location,
            original_filename="atlas.txt",
            mime_type="text/plain",
            file_size=6,
            checksum=hashlib.sha256(b"Basalt").hexdigest(),
        )
        store.add_workspace_source("real", {"id": "local-source", "media_id": key})
        (ack,) = sources.scan(db, media, *device, epoch, None, 10)["items"]
        (relation,) = ack["record"]["sources"]
        assert relation["media_id"] == portable
        studio.selection(db, *device, enable_epoch=epoch)
        record = _record(workspace["id"])
        record["artifact"]["artifact_type"] = "quiz"
        question = {"question": "Rock?", "answer": "Basalt", "sourceMediaId": portable}
        record["history"] = [dict(record["artifact"], source_ids=[relation], data={"questions": [question]})]
        studio.put(db, *device, epoch, str(uuid4()), str(uuid4()), None, record)
        (row,) = store.list_workspace_artifacts("real")
        restored = history.restore_version(db, "real", row["id"], 1, 1)
        assert restored["source_lineage"]["sources"] == [{"sourceId": "local-source", "mediaId": key}]
        assert restored["version_metadata"]["workspaceClient"]["data"]["questions"][0]["sourceMediaId"] == key
        history.restore_version(db, "real", row["id"], 2, 2)
        (synced,) = studio.scan(db, *device, epoch, None, 10)["items"]
        assert synced["record"]["history"] == [record["history"][0], record["artifact"], record["history"][0]]
        store.update_workspace_source_selection("real", selected_ids=[])
        assert studio.scan(db, *device, epoch, None, 10)["held"] == 1
    finally:
        db.close_all_connections()
        media.close_connection()
