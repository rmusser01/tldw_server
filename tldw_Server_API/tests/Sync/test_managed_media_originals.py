"""Native Library owner changes and file custody for the Media originals protocol."""

import hashlib
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.DB_Management.media_db.api import create_media_database
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import migrated_runtime as migrated_runtime


def test_native_registration_rename_and_removal_capture_one_independent_owner(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Sync.v2.media_originals import enable_owner, inventory

    monkeypatch.setenv("FILE_STORAGE_PATH", str(tmp_path / "storage"))
    db = create_media_database(client_id="1", db_path=str(tmp_path / "media.db"))
    for n in (1, 2):
        media_id, media_uuid, _ = db.add_media_with_keywords(
            url=f"https://example.test/{n}",
            title=f"item {n}",
            media_type="audio",
            content=f"transcript {n}",
        )
        location = tmp_path / "storage" / "1" / "media" / str(media_id) / "original.wav"
        location.parent.mkdir(parents=True)
        location.write_bytes(b"sound")
        db.insert_media_file(
            media_id,
            "original",
            f"1/media/{media_id}/original.wav",
            original_filename="song.wav",
            mime_type="audio/wav",
            file_size=5,
            checksum=hashlib.sha256(b"sound").hexdigest(),
        )
    enable_owner(db, "1", "ds", "dev")
    first = inventory(db, "1", "ds", "dev", after=0, limit=20)
    assert [entry["record"]["title"] for entry in first["items"]] == ["item 1", "item 2"]
    assert (
        first["items"][0]["record"]["original"]["attachment_id"]
        != first["items"][1]["record"]["original"]["attachment_id"]
    )
    with db.transaction() as conn:
        conn.execute("UPDATE Media SET title='renamed',version=version+1 WHERE id=?", (media_id,))
    changed = inventory(db, "1", "ds", "dev", after=first["next_cursor"], limit=20)
    assert [entry["record"]["title"] for entry in changed["items"]] == ["renamed"]
    assert changed["items"][0]["head"] != first["items"][1]["head"]
    with db.transaction() as conn:
        conn.execute("DELETE FROM Media WHERE id=?", (media_id,))
    removed = inventory(db, "1", "ds", "dev", after=changed["next_cursor"], limit=20)
    assert removed["items"][0]["record"] == {"media_uuid": media_uuid, "state": "purged"}


def test_media_original_rejects_paths_and_cross_owner_storage(tmp_path):
    from tldw_Server_API.app.core.Sync.v2.media_originals import storage_for, validate_record

    identity = str(uuid4())
    with pytest.raises(ValueError):
        storage_for("1", 4, identity, "2/media/4/original.pdf")
    with pytest.raises(ValueError):
        validate_record({"media_uuid": identity, "state": "active", "url": str(tmp_path)})


@pytest.mark.postgres
@pytest.mark.parametrize("migrated_runtime", [False], indirect=True)
def test_postgres_originals_are_owner_scoped_and_roundtrip(migrated_runtime, tmp_path, monkeypatch):
    import asyncio
    import io

    from fastapi import HTTPException

    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
    from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
    from tldw_Server_API.app.core.Storage import get_storage_backend
    from tldw_Server_API.app.core.Sync.v2 import media_originals as owner
    from tldw_Server_API.app.core.Sync.v2.adapters import StaticSyncAdapter, SyncAdapterRegistry
    from tldw_Server_API.app.core.Sync.v2.blob_store import LocalSyncBlobStore
    from tldw_Server_API.app.core.Sync.v2.product_blobs import publish_product_blob
    from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service, SyncV2Settings
    from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store
    from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import _ready_encryption

    monkeypatch.setenv("FILE_STORAGE_PATH", str(tmp_path / "library"))
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "0")
    user, other = "101", "202"
    journal = SyncDatabase(sqlite_path=tmp_path / "sync.db")
    svc = SyncV2Service(
        store=SyncV2Store(journal),
        adapters=SyncAdapterRegistry([StaticSyncAdapter(domain=owner.DOMAIN, supported_adapter_versions={1})]),
        blob_store=LocalSyncBlobStore(tmp_path / "blobs"),
        settings=SyncV2Settings(
            supported_domains=[owner.DOMAIN], supports_attachments=True, server_trusted_encryption=_ready_encryption()
        ),
    )
    home = svc.bootstrap_profile(
        user_id=user,
        mode="server_frontend",
        device_id="device",
        device_name="Chatbook",
        requested_domains=["media.item"],
    )
    ds = home.active_dataset_id
    db = MediaDatabase(":memory:", client_id=user, backend=migrated_runtime.backend)
    raw = b"%PDF-1.7\x00\xffPG original"
    try:
        with scoped_context(user_id=int(user), org_ids=[], team_ids=[], is_admin=False):
            assert owner.database_ready(db)
            owner.enable_owner(db, user, ds, "device")
            mid, uid, _ = db.add_media_with_keywords(
                title="personal PDF",
                media_type="document",
                content="words",
                visibility="personal",
                owner_user_id=int(user),
            )
            storage = get_storage_backend()
            key = asyncio.run(storage.store(user, mid, "a.pdf", io.BytesIO(raw), "application/pdf"))
            db.insert_media_file(mid, "original", key, original_filename="a.pdf", mime_type="application/pdf")
            asyncio.run(owner.repair_registered_descriptors(db, user, ds, "device", 0, 100))
            page = owner.inventory(db, user, ds, "device", after=0, limit=100)
            old = next(item for item in page["items"] if item["record"]["media_uuid"] == uid)
            assert old["record"]["original"]["payload_hash"] == "sha256:" + hashlib.sha256(raw).hexdigest()
        with scoped_context(user_id=int(other), org_ids=[], team_ids=[], is_admin=False):
            owner.enable_owner(db, other, "other dataset", "device")
            assert not owner.inventory(db, other, "other dataset", "device", after=0, limit=100)["items"]
            with pytest.raises(HTTPException):
                owner.inventory(db, user, ds, "device", after=0, limit=100)
            with db.transaction() as conn:
                assert not conn.execute("SELECT * FROM media_original_events WHERE media_uuid=%s", (uid,)).fetchone()
                assert not conn.execute("SELECT * FROM media_original_log WHERE owner_id=%s", (user,)).fetchone()
        with scoped_context(user_id=int(user), org_ids=[], team_ids=[], is_admin=False):
            owner.enable_domain(svc, user, ds, "device")
            result = asyncio.run(owner.capture(svc, db, user, ds, "device", uid, old["head"]))
            orig = result["record"]["original"]
            assert svc.read_blob_bytes(user_id=user, dataset_id=ds, attachment_id=orig["attachment_id"]) == raw
            remote_uid = str(uuid4())
            desc = {
                **orig,
                "attachment_id": owner.attachment_identity(remote_uid, orig["payload_hash"], orig["content_type"]),
            }
            fields = {k: desc[k] for k in ("attachment_id", "size_bytes", "payload_hash", "content_type")}
            publish_product_blob(
                svc, io.BytesIO(raw), user_id=user, dataset_id=ds, domain=owner.DOMAIN, entity_id=remote_uid, **fields
            )
            remote = {**old["record"], "media_uuid": remote_uid, "title": "peer PDF", "original": desc}
            from unittest.mock import AsyncMock, patch

            with (
                patch("tldw_Server_API.app.core.config.usage_quotas_enabled", return_value=True),
                patch(
                    "tldw_Server_API.app.services.storage_quota_service.StorageQuotaService.check_quota",
                    AsyncMock(return_value=(False, {})),
                ),
            ):
                with pytest.raises(HTTPException, match="storage quota"):
                    asyncio.run(owner.apply_write(svc, db, user, ds, "device", str(uuid4()), remote, None, None))
            assert not any(
                e["record"]["media_uuid"] == remote_uid
                for e in owner.inventory(db, user, ds, "device", after=0, limit=100)["items"]
            )
            added = asyncio.run(owner.apply_write(svc, db, user, ds, "device", str(uuid4()), remote, None, None))
            assert added["record"] == remote
            with db.transaction() as conn:
                item = conn.execute("SELECT id FROM media WHERE uuid=%s", (remote_uid,)).fetchone()
            from types import SimpleNamespace

            from fastapi import FastAPI
            from fastapi.testclient import TestClient

            from tldw_Server_API.app.api.v1.endpoints.media import file as download

            app = FastAPI()
            app.include_router(download.router, prefix="/api/v1/media")
            app.dependency_overrides[download.get_media_db_for_user] = lambda: db
            app.dependency_overrides[download.get_request_user] = lambda: SimpleNamespace(id=int(user))
            with TestClient(app) as client:
                response = client.get(f"/api/v1/media/{item['id']}/file")
                assert response.status_code == 200 and response.content == raw
            trashed = {**remote, "state": "trash"}
            trash = asyncio.run(
                owner.apply_write(svc, db, user, ds, "device", str(uuid4()), trashed, added["head"], None)
            )
            tombstone = {"state": "purged", "media_uuid": remote_uid}
            removed = asyncio.run(
                owner.apply_write(svc, db, user, ds, "device", str(uuid4()), tombstone, trash["head"], None)
            )
            assert removed["record"] == tombstone
            with pytest.raises(HTTPException, match="permanently deleted"):
                asyncio.run(owner.apply_write(svc, db, user, ds, "device", str(uuid4()), remote, removed["head"], None))
            assert db.get_media_file(mid, "original")["storage_path"] == key
            from tldw_Server_API.app.core.DB_Management.media_db.runtime import defaults

            monkeypatch.setattr(defaults, "postgres_content_mode", True)
            monkeypatch.setattr(defaults, "ensure_content_backend_loaded", lambda: migrated_runtime.backend)
            assert owner.available(svc)
            with migrated_runtime.admin.transaction() as conn:
                conn.execute("ALTER TABLE media DISABLE TRIGGER media_original_catalog_v1")
            assert not owner.database_ready(db)
            assert not owner.available(svc)
            assert db.get_media_by_id(mid)["title"] == "personal PDF"
    finally:
        db.close_connection()


def test_registered_file_does_not_follow_a_replaced_path_into_another_owner(tmp_path, monkeypatch):
    import asyncio

    from tldw_Server_API.app.core.Sync.v2.media_originals import _registered_chunks, storage_for

    monkeypatch.setenv("FILE_STORAGE_PATH", str(tmp_path))
    alias = tmp_path / "1" / "media" / "1" / "image.jpg"
    alias.parent.mkdir(parents=True)
    private = tmp_path / "2" / "media" / "2" / "private.jpg"
    private.parent.mkdir(parents=True)
    private.write_bytes(b"other owner")
    key = str(alias.relative_to(tmp_path))
    storage = storage_for("1", 1, str(uuid4()), key)
    alias.symlink_to(private)
    with pytest.raises(ValueError):
        storage_for("1", 1, str(uuid4()), key)

    async def read():
        return b"".join([chunk async for chunk in _registered_chunks(storage, key)])

    with pytest.raises((FileNotFoundError, ValueError)):
        asyncio.run(read())


@pytest.mark.asyncio
async def test_peer_replacement_cannot_retire_a_foreign_storage_key(tmp_path, monkeypatch):
    import io

    from tldw_Server_API.app.core.Ingestion_Media_Processing.persistence import cleanup_superseded_original_files
    from tldw_Server_API.app.core.Storage import get_storage_backend

    monkeypatch.setenv("FILE_STORAGE_PATH", str(tmp_path / "storage"))
    db = create_media_database(client_id="1", db_path=str(tmp_path / "media.db"))
    mid, uid, _ = db.add_media_with_keywords(title="Current original", media_type="image", content="image")
    storage = get_storage_backend()
    foreign = await storage.store("2", mid, "foreign.png", io.BytesIO(b"foreign"), "image/png")
    own = await storage.store("1", mid, "original.png", io.BytesIO(b"mine"), "image/png")
    db.insert_media_file(mid, "original", foreign)
    db.insert_media_file(mid, "original", own)
    assert await cleanup_superseded_original_files(db, storage, mid, user_id="1", owner_uuid=uid)
    assert (await storage.retrieve(foreign)).read() == b"foreign"
    assert (await storage.retrieve(own)).read() == b"mine"


@pytest.mark.asyncio
async def test_incoming_rename_preserves_original_and_updates_search(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Sync.v2 import media_originals as owner
    from tldw_Server_API.app.core.Sync.v2 import product_blobs

    monkeypatch.setenv("FILE_STORAGE_PATH", str(tmp_path / "storage"))
    db = create_media_database(client_id="1", db_path=str(tmp_path / "media.db"))
    mid, uid, _ = db.add_media_with_keywords(
        url="https://example.test/rename", title="Oldword", media_type="audio", content="transcript"
    )
    location = tmp_path / "storage" / "1" / "media" / str(mid) / "original.wav"
    location.parent.mkdir(parents=True)
    location.write_bytes(b"sound")
    db.insert_media_file(
        mid,
        "original",
        f"1/media/{mid}/original.wav",
        original_filename="song.wav",
        mime_type="audio/wav",
        file_size=5,
        checksum=hashlib.sha256(b"sound").hexdigest(),
    )
    owner.enable_owner(db, "1", "ds", "dev")
    [first] = owner.inventory(db, "1", "ds", "dev", after=0, limit=20)["items"]
    monkeypatch.setattr(owner, "check_binding", lambda *args: None)
    monkeypatch.setattr(product_blobs, "require_product_blob", lambda *args, **kwargs: None)
    renamed = {**first["record"], "title": "Newword"}
    saved = await owner.apply_write(None, db, "1", "ds", "dev", str(uuid4()), renamed, first["head"], "verified")
    assert saved["record"] == renamed
    with db.transaction() as conn:
        assert conn.execute("SELECT title FROM Media WHERE id=? AND uuid=?", (mid, uid)).fetchone()[0] == "Newword"
        lookup = "SELECT rowid FROM media_fts WHERE media_fts MATCH ?"
        assert conn.execute(lookup, ("Oldword",)).fetchone() is None
        assert conn.execute(lookup, ("Newword AND transcript",)).fetchone()[0] == mid
    assert location.read_bytes() == b"sound"
