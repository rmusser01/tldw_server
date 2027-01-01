"""Research association exchange exercised through the native Research and Media owners."""

import hashlib
import sqlite3
from contextlib import closing
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import BookmarkConflict, BookmarkSelectionError
from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as parents
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Sync.v2 import media_originals
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import migrated_runtime  # noqa: F401 -- Register the imported fixture for pytest discovery.


@pytest.fixture(params=["sqlite", "postgres"])
def backend(request):
    # The runtime owns a scope until pytest teardown. Enter ours last so it exits first.
    runtime_backend = request.getfixturevalue("migrated_runtime").backend if request.param == "postgres" else None
    with scoped_context(user_id=101, org_ids=[], team_ids=[], is_admin=False):
        yield runtime_backend


def test_first_attach_missing_target_retry_and_native_order_selection(tmp_path, monkeypatch, backend):
    from tldw_Server_API.app.core.DB_Management import research_source_exchange as sources

    monkeypatch.setenv("FILE_STORAGE_PATH", str(tmp_path / "storage"))
    ws_path = tmp_path / "chats.db"
    db = CharactersRAGDB(ws_path, "101", backend=backend)
    media = MediaDatabase(str(tmp_path / "media.db"), client_id="101", backend=backend)
    device = ("home", "phone")
    try:
        store = db.workspace_store
        store.upsert_workspace("real", "Owner's shared workspace")
        epoch = parents.selection(db, *device)["owner_epoch"]
        with pytest.raises(BookmarkSelectionError):
            sources.selection(db, *device, enable_epoch=epoch)
        parents.selection(db, *device, enable_epoch=epoch)
        (parent,) = parents.scan(db, *device, epoch, None, 10)["items"]
        uid = parent["id"]
        assert not sources.selection(db, *device)["selected"]
        sources.selection(db, *device, enable_epoch=epoch)
        with pytest.raises(BookmarkSelectionError):
            sources.scan(db, media, *device, epoch, None, 10)
        with pytest.raises(BookmarkSelectionError):
            sources.put(db, media, *device, epoch, uid, str(uuid4()), None, {"v": 1, "sources": [], "selection": []})
        targets = []
        for number in range(2):
            key, portable, _ = media.add_media_with_keywords(
                url=f"https://example.test/{number}",
                title=f"Native {number}",
                media_type="audio",
                content=f"Native content {number}",
                visibility="personal",
                owner_user_id=101,
            )
            location = f"101/media/{key}/original.wav"
            path = tmp_path / "storage" / location
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"sound")
            media.insert_media_file(
                key,
                "original",
                location,
                original_filename="song.wav",
                mime_type="audio/wav",
                file_size=5,
                checksum=hashlib.sha256(b"sound").hexdigest(),
            )
            targets.append((key, {"id": str(uuid4()), "media_id": portable}))
        record = {"v": 1, "sources": [s for _, s in targets], "selection": None}
        mutation = str(uuid4())
        with pytest.raises(BookmarkSelectionError):
            sources.put(db, media, *device, epoch, uid, mutation, None, record)
        assert not store.list_workspace_sources("real")
        media_originals.enable_owner(media, "101", *device)
        receipt = sources.put(db, media, *device, epoch, uid, mutation, None, record)
        native = store.list_workspace_sources("real")
        assert [s["media_id"] for s in native] == [key for key, _ in targets]
        assert all(s["selected"] and s["id"] != p["id"] for s, (_, p) in zip(native, targets))
        assert native[0]["title"] == "Native 0"
        store.reorder_workspace_sources("real", [native[1]["id"], native[0]["id"]])
        store.update_workspace_source_selection("real", selected_ids=[native[0]["id"]])
        (subset,) = sources.scan(db, media, *device, epoch, None, 10)["items"]
        assert subset["record"] == {**record, "sources": record["sources"][::-1], "selection": [targets[0][1]["id"]]}
        assert sources.ancestry(db, media, *device, epoch, uid, subset["head"], receipt["head"])["descends"]
        assert sources.put(db, media, *device, epoch, uid, mutation, None, record) == receipt
        with pytest.raises(BookmarkConflict):
            sources.put(db, media, *device, epoch, uid, str(uuid4()), receipt["head"], record)
        rogue = {**record, "sources": [{**record["sources"][0], "media_id": str(uuid4())}]}
        with pytest.raises(BookmarkConflict):
            sources.put(db, media, *device, epoch, uid, str(uuid4()), subset["head"], rogue)
        assert sources.scan(db, media, *device, epoch, None, 10)["items"] == [subset]
        store.update_workspace_source_selection("real", selected_ids=[])
        store.delete_workspace_source("real", native[0]["id"])
        db.close_connection()
        db = CharactersRAGDB(ws_path, "101", backend=backend)
        (remaining,) = sources.scan(db, media, *device, epoch, None, 10)["items"]
        assert remaining["record"] == {"v": 1, "sources": [targets[1][1]], "selection": []}
        empty = {"v": 1, "sources": [], "selection": None}
        sources.put(db, media, *device, epoch, uid, str(uuid4()), remaining["head"], empty)
        assert not db.workspace_store.list_workspace_sources("real")
        assert all(media.get_media_by_id(key) for key, _ in targets)
        native_item = db.workspace_store.add_workspace_source(
            "real",
            {
                "id": "native-attached",
                "media_id": targets[0][0],
                "title": "Owner title",
                "source_type": "audio",
            },
        )
        if backend is None:
            # The copy includes the native attachment but precedes its portable association assignment.
            with closing(sqlite3.connect(tmp_path / "restored.db")) as backup:
                db.get_connection().backup(backup)
        (native_export,) = sources.scan(db, media, *device, epoch, None, 10)["items"]
        if backend is None:
            restored = CharactersRAGDB(tmp_path / "restored.db", "101")
            try:
                (branch,) = sources.scan(restored, media, *device, epoch, None, 10)["items"]
                assert branch["record"] != native_export["record"] and branch["head"] != native_export["head"]
            finally:
                restored.close_all_connections()
        (added,) = native_export["record"]["sources"]
        assert (
            added["id"] not in {native_item["id"], targets[0][1]["id"]}
            and added["media_id"] == targets[0][1]["media_id"]
        )
        assert media.mark_as_trash(targets[0][0])
        assert sources.scan(db, media, *device, epoch, None, 10)["held_ids"] == [uid]
        with pytest.raises(BookmarkConflict):
            sources.put(db, media, *device, epoch, uid, str(uuid4()), native_export["head"], empty)
        assert media.restore_from_trash(targets[0][0])
        assert sources.scan(db, media, *device, epoch, None, 10)["items"] == [native_export]
        db.workspace_store.add_workspace_source(
            "real", {"id": "unresolved", "media_id": 2147483646, "title": "Private", "source_type": "audio"}
        )
        held = sources.scan(db, media, *device, epoch, None, 10)
        assert held["held_ids"] == [uid] and not held["items"]
        with pytest.raises(BookmarkConflict):
            sources.put(db, media, *device, epoch, uid, str(uuid4()), native_export["head"], empty)
        assert len(db.workspace_store.list_workspace_sources("real")) == 2
        db.workspace_store.delete_workspace_source("real", "unresolved")
        (again,) = sources.scan(db, media, *device, epoch, None, 10)["items"]
        assert again["head"] != native_export["head"] and again["record"] == native_export["record"]
        sources.put(db, media, *device, epoch, uid, str(uuid4()), again["head"], empty)
        assert not db.workspace_store.get_workspace("real")["source_selection_explicit"]
        assert sources.scan(db, media, *device, epoch, None, 10)["items"][0]["record"] == empty
    finally:
        db.close_connection()
        media.close_connection()


def test_research_record_requires_unique_ordered_portable_relations():
    from tldw_Server_API.app.core.Sync_Contracts.research_sources import validate_record

    rows = [{"id": str(uuid4()), "media_id": str(uuid4())} for _ in range(2)]
    ids = [row["id"] for row in rows]
    record = {"v": 1, "sources": rows, "selection": ids}
    assert validate_record(record) == record
    for changes in (
        {"sources": [rows[0], rows[0]]},
        {"sources": [rows[0], {**rows[1], "media_id": rows[0]["media_id"]}]},
        {"selection": ids[::-1]},
        {"selection": [ids[0], ids[0]]},
        {"selection": [str(uuid4())]},
        {"sources": [{**rows[0], "id": rows[0]["id"].upper()}]},
        {"v": True},
        {"sources": rows * 4097},
    ):
        with pytest.raises(ValueError):
            validate_record({**record, **changes})


async def test_native_rest_add_inherits_workspace_selection_after_restart(tmp_path):
    from types import SimpleNamespace

    from tldw_Server_API.app.api.v1.endpoints.workspaces import add_source, update_source_selection
    from tldw_Server_API.app.api.v1.schemas.workspace_schemas import (
        WorkspaceSourceCreateRequest,
        WorkspaceSourceSelectionRequest,
    )

    path = tmp_path / "workspaces.db"
    db = CharactersRAGDB(path, "101")
    user = SimpleNamespace(id=101)

    async def attach(source, **fields):
        body = WorkspaceSourceCreateRequest(id=source, media_id=1, title=source, source_type="audio", **fields)
        return await add_source("native", body, db=db, jm=None, current_user=user)

    try:
        db.workspace_store.upsert_workspace("native", "Existing workspace")
        assert (await attach("initial")).selected
        await update_source_selection(
            "native", WorkspaceSourceSelectionRequest(selected_ids=[]), db=db, current_user=user
        )
        db.close_all_connections()
        db = CharactersRAGDB(path, "101")
        assert not (await attach("omitted")).selected
        assert not (await attach("null", selected=None)).selected
        assert (await attach("opted-in", selected=True)).selected
        assert not (await attach("also-omitted")).selected
        await update_source_selection(
            "native", WorkspaceSourceSelectionRequest(selected_ids=None), db=db, current_user=user
        )
        assert all(src["selected"] for src in db.workspace_store.list_workspace_sources("native"))
        assert (await attach("implicit")).selected
        assert (await attach("implicit-null", selected=None)).selected
    finally:
        db.close_all_connections()


def test_postgres_legacy_source_selection_backfills_other_owners(pg_restricted_backend, monkeypatch):
    with scoped_context(user_id=202, org_ids=[], team_ids=[], is_admin=False), monkeypatch.context() as old:
        old.setattr(CharactersRAGDB, "_POSTGRES_SCHEMA_VERSION", 100)
        owner = CharactersRAGDB(":memory:", "202", backend=pg_restricted_backend)
        owner.workspace_store.upsert_workspace("legacy", "Other owner")
        with owner.transaction() as conn:
            conn.execute("""INSERT INTO workspace_sources(id,workspace_id,media_id,title,source_type,selected)
                            VALUES('old','legacy',1,'title','document',FALSE)""")
        owner.close_connection()
    with scoped_context(user_id=101, org_ids=[], team_ids=[], is_admin=False):
        upgrade = CharactersRAGDB(":memory:", "101", backend=pg_restricted_backend)
        assert upgrade.workspace_store.get_workspace("legacy") is None
        upgrade.close_connection()
    with scoped_context(user_id=202, org_ids=[], team_ids=[], is_admin=False):
        owner = CharactersRAGDB(":memory:", "202", backend=pg_restricted_backend)
        try:
            ws = owner.workspace_store.get_workspace("legacy")
            assert ws["source_selection_explicit"] and ws["source_revision"]
        finally:
            owner.close_connection()


def test_receipt_failure_rolls_back_native_explicit_empty(tmp_path):
    from tldw_Server_API.app.core.DB_Management import research_source_exchange as sources

    db = CharactersRAGDB(tmp_path / "native.db", "101")
    media = MediaDatabase(str(tmp_path / "media.db"), client_id="101")
    dev = ("ds", "dev")
    try:
        db.workspace_store.upsert_workspace("original", "Owner workspace")
        epoch = parents.selection(db, *dev)["owner_epoch"]
        parents.selection(db, *dev, enable_epoch=epoch)
        (ws,) = parents.scan(db, *dev, epoch, None, 5)["items"]
        sources.selection(db, *dev, enable_epoch=epoch)
        media_originals.enable_owner(media, "101", *dev)
        db.workspace_store.upsert_workspace("unused", "Never exchanged sources")
        parents.scan(db, *dev, epoch, None, 5)
        db.workspace_store.delete_workspace("unused", 1)
        assert sources.scan(db, media, *dev, epoch, None, 5)["held"] == 0
        change = (epoch, ws["id"], str(uuid4()), None, {"v": 1, "sources": [], "selection": []})
        with db.transaction() as conn:
            conn.execute("""CREATE TRIGGER fail_source_receipt BEFORE INSERT ON research_source_receipts
                            BEGIN SELECT RAISE(ABORT,'simulated receipt failure'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="simulated receipt failure"):
            sources.put(db, media, *dev, *change)
        assert not db.workspace_store.get_workspace("original")["source_selection_explicit"]
        assert sources.scan(db, media, *dev, epoch, None, 5)["items"] == []
        with db.transaction() as conn:
            conn.execute("DROP TRIGGER fail_source_receipt")
        ack = sources.put(db, media, *dev, *change)
        assert ack["record"] == change[-1] and db.workspace_store.get_workspace("original")["source_selection_explicit"]
        db.workspace_store.delete_workspace("original", 1)
        assert sources.scan(db, media, *dev, epoch, None, 5)["held_ids"] == [ws["id"]]
    finally:
        db.close_all_connections()
        media.close_connection()
