"""Media ownership evidence from the accepted archive import path."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4
from zipfile import ZipFile

import httpx
import pytest

from tldw_Server_API.app.core.Character_Chat.world_book_manager import WorldBookService
from tldw_Server_API.app.core.Chatbooks import chatbook_service as service_module
from tldw_Server_API.app.core.Chatbooks.chatbook_models import ConflictResolution
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.Chatbooks.import_media_inventory import ImportMediaInventory, chroma_storage_identity
from tldw_Server_API.app.core.DB_Management.chacha.native_import_residuals import (
    redact_import_chat_payloads,
    verify_import_chat_payloads_erased,
)
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import create_media_database, get_document_version
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
from tldw_Server_API.tests.Chatbooks.test_import_original_admission import (
    _app,
    _close_admission,
    _run_delivery,
)
from tldw_Server_API.tests.Chatbooks.test_import_original_admission import (
    jobs_manager as jobs_manager,
)
from tldw_Server_API.tests.Chatbooks.test_import_original_admission import (
    owner_runtime as owner_runtime,
)
from tldw_Server_API.tests.Chatbooks.test_import_original_admission import (
    postgres_import_setup as postgres_import_setup,
)
from tldw_Server_API.tests.Chatbooks.test_import_original_admission import (
    sqlite_receipt_setup as sqlite_receipt_setup,
)
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import persisted_receipt

pytestmark = pytest.mark.integration

_INVENTORY_KEY = "chatbook_archive_media_inventory_v1"
_TITLE = "Archived library item"
_URL = "https://example.test/archive-library"
_SOURCE_MEDIA_UUID = "42ad33ff-080f-442c-a5e9-258c957c222e"
_ARTIFACTS = {"original": b"original archive bytes", "thumbnail": b"thumbnail archive bytes"}
_WORLD_BOOK = "Archived world book"
_COLLECTION = "restored-collection"
_NEW_CHUNK = "archived-chunk-one"
_EXISTING_CHUNK = "existing-library-chunk"


def _archive_bytes(
    *, embedding: str | None = None, world_book: bool = False, overlap: bool = False,
) -> bytes:
    item = {"id": "media-one", "type": "media", "title": _TITLE, "file_path": "content/media/item.json"}
    manifest = {
        "version": "1.0.0",
        "name": "Archive media inventory",
        "description": "Restorable media with bundled originals",
        "created_at": "2026-12-11T12:00:00",
        "updated_at": "2026-12-11T12:00:00",
        "content_items": [item],
        "configuration": {},
        "statistics": {},
        "metadata": {},
    }
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        artifacts = []
        for kind, contents in _ARTIFACTS.items():
            path = f"media/{kind}.bin"
            archive.writestr(path, contents)
            artifacts.append({
                "file_type": kind, "archive_path": path, "bundled": True, "original_filename": f"{kind}.bin",
            })
        archive.writestr(item["file_path"], json.dumps({
            "title": _TITLE, "url": _URL, "content": "Archive document", "type": "pdf", "uuid": _SOURCE_MEDIA_UUID,
            "stored_artifacts": artifacts,
        }))
        if embedding:
            item = {
                "id": "media:media-one" if embedding == "media" else "collection",
                "type": "embedding", "title": "Archive embeddings",
                "file_path": "content/embeddings/collection.json",
            }
            manifest["content_items"].append(item)
            payload = {
                "embedding_set_id": _COLLECTION,
                "chunks": [{
                    "id": _NEW_CHUNK, "document": "Archive vector", "embedding": [1.0, 0.0],
                    "metadata": {"category": "archive"},
                }],
            }
            if overlap:
                payload["chunks"].append({
                    "id": _EXISTING_CHUNK, "document": "Restored library vector", "embedding": [0.5, 0.5],
                    "metadata": {"category": "archive"},
                })
            if embedding == "media":
                payload = {"source": {"media_id": "media-one"}, "encoding": "base64", "vector": "dGVzdC12ZWN0b3I="}
            archive.writestr(item["file_path"], json.dumps(payload))
        if world_book:
            item = {
                "id": "book-one", "type": "world_book", "title": _WORLD_BOOK,
                "file_path": "content/world_books/book.json",
            }
            manifest["content_items"].append(item)
            archive.writestr(item["file_path"], json.dumps({"world_book": {"name": _WORLD_BOOK}, "entries": []}))
        archive.writestr("manifest.json", json.dumps(manifest))
    return buffer.getvalue()


@pytest.fixture
def persistent_chroma(monkeypatch):
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    with ExitStack() as stack:
        def create(owner):
            manager = stack.enter_context(ChromaDBManager(
                str(owner),
                {
                    "USER_DB_BASE_DIR": str(DatabasePaths.get_user_db_base_dir()),
                    "chroma_client_settings": {"backend": "persistent", "anonymized_telemetry": False},
                },
            ))
            assert manager.is_persistent
            return manager

        yield create


async def _exercise_archive_inventory(
    setup, receipt_setup, manager, scenario, consumer, monkeypatch, persistent_chroma,
):
    db, owner = setup["db"], setup["user_id"]
    service = ChatbookService(db.client_id, db, user_id_int=owner)
    service._core_jobs = manager
    if db.backend_type.value == "postgresql":
        backend = db.backend

        def configured_media_database(client_id, *, db_path):
            return create_media_database(client_id, db_path=db_path, backend=backend)

        monkeypatch.setattr(service_module, "create_media_database", configured_media_database)
    media_db = service._get_media_db()
    assert media_db.backend_type == db.backend_type
    existing = None
    if scenario in {"skip", "deduplicate", "media_vector"}:
        existing, _, _ = media_db.add_media_with_keywords(
            url=_URL, title="Separately kept media" if scenario == "deduplicate" else _TITLE,
            content="Existing library document", media_type="pdf", owner_user_id=owner,
            safe_metadata=json.dumps({"chatbook_import": {"source_uuid": _SOURCE_MEDIA_UUID}}),
        )
    if scenario == "unconfirmed":
        insert = type(media_db).insert_media_file

        def return_uncommitted_thumbnail(instance, **kwargs):
            if kwargs["file_type"] == "thumbnail":
                return str(uuid4())
            return insert(instance, **kwargs)

        monkeypatch.setattr(type(media_db), "insert_media_file", return_uncommitted_thumbnail)

    if scenario == "unconfirmed_media_vector":
        def return_uncommitted_vector(instance, media_id, vector, *, restored_from_archive=False):
            current = instance.get_media_by_id(media_id)
            return {"media_id": media_id, "media_uuid": current["uuid"], "version": current["version"] + 1}

        monkeypatch.setattr(type(media_db), "set_media_vector_embedding", return_uncommitted_vector)

    write_embeddings = scenario in {"embeddings", "legacy_embeddings"}
    chroma = Mock()
    chroma.get_collection.side_effect = KeyError
    if write_embeddings:
        monkeypatch.setattr(ChatbookService, "_get_chroma_manager", lambda _service: chroma)
    has_persistent_embeddings = scenario in {
        "chroma_fresh", "chroma_skip", "chroma_rename", "chroma_all_skipped", "chroma_catalog_changed",
        "chroma_remote_profile",
    }
    if has_persistent_embeddings:
        chroma = persistent_chroma(owner)
        if scenario != "chroma_fresh":
            seeds = [_EXISTING_CHUNK, _NEW_CHUNK] if scenario == "chroma_all_skipped" else [_EXISTING_CHUNK]
            chroma.store_in_chroma(
                _COLLECTION, ["Existing library vector"] * len(seeds), [[0.0, 1.0]] * len(seeds), seeds,
                [{"category": "library"}] * len(seeds),
            )
        monkeypatch.setattr(ChatbookService, "_get_chroma_manager", lambda _service: chroma)
    if scenario == "chroma_remote_profile":
        monkeypatch.setattr(chroma.client, "get_settings", lambda: SimpleNamespace(
            chroma_api_impl="chromadb.api.fastapi.FastAPI",
            is_persistent=True,
            persist_directory=str(chroma.user_chroma_path),
        ))
    if scenario == "chroma_catalog_changed":
        changed = False
        filter_ids = ChatbookService._filter_chroma_ids_for_conflict_resolution

        def change_after_skip(instance, **kwargs):
            nonlocal changed
            keep = filter_ids(instance, **kwargs)
            changed = True
            return keep

        def catalog_identity(path):
            identity = chroma_storage_identity(path)
            return (*identity[:-1], identity[-1] + 1) if changed and identity is not None else identity

        monkeypatch.setattr(ChatbookService, "_filter_chroma_ids_for_conflict_resolution", change_after_skip)
        monkeypatch.setattr(service_module, "chroma_storage_identity", catalog_identity)

    options = {"async_mode": "true", "source_format": "chatbook"}
    if write_embeddings or has_persistent_embeddings:
        options["import_media"] = "false"
    if scenario == "chroma_rename":
        options["conflict_resolution"] = "rename"
    if scenario == "mixed_rename":
        options["conflict_resolution"] = "rename"
        with chacha_operation(independent=True):
            WorldBookService(db).create_world_book(_WORLD_BOOK)
            original = db.capture_chat_write_admission()
        pool = db.backend.get_pool()
        acquire, release = pool.get_connection, pool.return_connection
        loans = set()

        def acquire_checkout(*args, **kwargs):
            connection = acquire(*args, **kwargs)
            loans.add(id(connection))
            return connection

        def release_checkout(connection):
            try:
                release(connection)
            finally:
                loans.discard(id(connection))

        monkeypatch.setattr(pool, "get_connection", acquire_checkout)
        monkeypatch.setattr(pool, "return_connection", release_checkout)
        get_media_db = ChatbookService._get_media_db

        def verify_owner_lock_available(instance):
            assert not loans, "An archive stage retained a checkout from the shared content pool."
            with chacha_operation(independent=True), db.transaction() as conn:
                conn.execute("SET LOCAL lock_timeout = '1s'")
                db.require_chat_write_admission(original, conn=conn)
            return get_media_db(instance)

        monkeypatch.setattr(ChatbookService, "_get_media_db", verify_owner_lock_available)
    media_embeddings = scenario in {"media_vector", "fresh_media_vector", "unconfirmed_media_vector"}
    embedding = "collection" if write_embeddings or has_persistent_embeddings else "media" if media_embeddings else None
    app = _app(service, owner, manager)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chatbooks/import", data=options,
            files={
                "file": (
                    "archive.chatbook",
                    _archive_bytes(
                        embedding=embedding, world_book=scenario == "mixed_rename",
                        overlap=has_persistent_embeddings and scenario != "chroma_fresh",
                    ),
                    "application/zip",
                ),
            },
        )
        assert response.status_code == 200 and response.json()["success"], response.text
        job_id = response.json()["job_id"]
        (delivery,) = manager.list_jobs(domain="chatbooks", job_type="import")
        await _run_delivery(manager, consumer, monkeypatch)
        public = await client.get(f"/api/v1/chatbooks/import/jobs/{job_id}")
        assert public.status_code == 200, public.text
        assert _INVENTORY_KEY not in public.json()["metadata"]

    terminal = manager.get_job(delivery["id"])
    assert terminal["status"] == "completed", terminal
    assert _INVENTORY_KEY not in terminal["result"]
    accepted = service._get_import_job(job_id)
    inventory = accepted.metadata[_INVENTORY_KEY]
    assert inventory["job_id"] == job_id
    assert inventory["claim_lease_id"] == accepted.metadata["claim_lease_id"]
    assert inventory["admission"] == accepted.metadata["chat_write_admission"]
    assert inventory["unqualified"] is (
        scenario in {
            "deduplicate", "unconfirmed", "media_vector", "unconfirmed_media_vector", "chroma_rename",
            "chroma_catalog_changed", "chroma_remote_profile",
        }
        or write_embeddings
    )

    if scenario in {"fresh", "unconfirmed", "mixed_rename", "fresh_media_vector", "unconfirmed_media_vector"}:
        row = media_db.get_media_by_title(_TITLE)
        media_id = row["id"]
        files = media_db.get_media_files(row["id"])
        version = get_document_version(media_db, row["id"], version_number=1, include_content=False)
        [creation] = inventory["created"]
        assert (creation["media_uuid"], creation["initial_version_uuid"]) == (row["uuid"], version["uuid"])
        assert set(creation["artifact_file_uuids"]) == {row["uuid"] for row in files}
        expected_types = {"original"} if scenario == "unconfirmed" else set(_ARTIFACTS)
        assert {row["file_type"] for row in files} == expected_types
        root = DatabasePaths.resolve_user_base_directory(owner)
        for row in files:
            assert (root / row["storage_path"]).read_bytes() == _ARTIFACTS[row["file_type"]]
            assert row["storage_path"] not in json.dumps(inventory)
        if scenario == "unconfirmed":
            archive_files = (root / files[0]["storage_path"]).parent.iterdir()
            assert _ARTIFACTS["thumbnail"] in {path.read_bytes() for path in archive_files}
        if scenario == "fresh_media_vector":
            current = media_db.get_media_by_id(media_id)
            assert current["vector_embedding"] == b"test-vector"
            assert creation["media_vector_version"] == current["version"]
            sync = media_db.get_sync_log_entries()[-1]["payload"]
            assert sync["vector_embedding_restored"] is True
            assert {"content", "vector_embedding"}.isdisjoint(sync)
        else:
            assert "media_vector_version" not in creation
            if scenario == "unconfirmed_media_vector":
                assert media_db.get_media_by_id(media_id)["vector_embedding"] is None
    else:
        assert inventory["created"] == []
    if write_embeddings:
        chroma.store_in_chroma.assert_called_once()
    if has_persistent_embeddings:
        collection = chroma.get_collection(_COLLECTION)
        contents = collection.get(ids=[_EXISTING_CHUNK, _NEW_CHUNK], include=["documents"])
        documents = dict(zip(contents["ids"], contents["documents"], strict=True))
        if scenario != "chroma_fresh":
            assert documents[_EXISTING_CHUNK] == (
                "Restored library vector" if scenario == "chroma_rename" else "Existing library vector"
            )
        if scenario == "chroma_all_skipped":
            assert documents[_NEW_CHUNK] == "Existing library vector" and "chroma_embeddings" not in inventory
        elif scenario in {"chroma_catalog_changed", "chroma_remote_profile"}:
            assert documents[_NEW_CHUNK] == "Archive vector" and "chroma_embeddings" not in inventory
        else:
            assert documents[_NEW_CHUNK] == "Archive vector"
            root = chroma.user_chroma_path.stat()
            catalog = (chroma.user_chroma_path / "chroma.sqlite3").stat()
            assert inventory["chroma_embeddings"] == [{
                "collection_id": str(collection.id),
                "storage_identity": [root.st_dev, root.st_ino, catalog.st_dev, catalog.st_ino],
                "record_id_hashes": [hashlib.sha256(_NEW_CHUNK.encode()).hexdigest()],
            }]
        assert _NEW_CHUNK not in json.dumps(inventory)
    if scenario == "media_vector":
        assert terminal["result"]["imported_items"] == {"embedding": 1}
    if scenario == "mixed_rename":
        assert WorldBookService(db).get_world_book(name=f"{_WORLD_BOOK} (1)") is not None
    if scenario == "legacy_embeddings":
        del accepted.metadata[_INVENTORY_KEY]
        with db.transaction() as conn:
            conn.execute(
                "UPDATE import_jobs SET metadata=? WHERE job_id=? AND user_id=?",
                (json.dumps(accepted.metadata), job_id, db.client_id),
            )

    receipt = await persisted_receipt({**receipt_setup, "user_id": owner}, db, f"archive-inventory-{scenario}")
    closed = _close_admission(db)
    with db.transaction() as conn:
        if scenario in {"skip", "chroma_all_skipped"}:
            assert redact_import_chat_payloads(db, receipt.subject, closed_epoch=closed, limit=4, conn=conn) == 1
            verify_import_chat_payloads_erased(db, receipt.subject, conn=conn)
        else:
            with pytest.raises(ValueError, match="native_erasure_import_external_copy_unqualified"):
                redact_import_chat_payloads(db, receipt.subject, closed_epoch=closed, limit=4, conn=conn)
    if existing is not None:
        assert media_db.get_media_by_id(existing)["content"] == "Existing library document"
        if scenario == "skip":
            assert media_db.get_media_files(existing) == []
        elif scenario == "media_vector":
            assert media_db.get_media_by_id(existing)["vector_embedding"] == b"test-vector"


@pytest.mark.parametrize(("scenario", "consumer"), [
    ("fresh", "core"), ("skip", "sdk"), ("deduplicate", "sdk"), ("unconfirmed", "core"),
    ("embeddings", "sdk"), ("legacy_embeddings", "sdk"), ("media_vector", "sdk"),
    ("fresh_media_vector", "core"), ("unconfirmed_media_vector", "sdk"),
    ("chroma_fresh", "core"), ("chroma_skip", "sdk"), ("chroma_rename", "core"), ("chroma_all_skipped", "sdk"),
    ("chroma_catalog_changed", "sdk"), ("chroma_remote_profile", "sdk"),
])
async def test_archive_media_inventory(
    sqlite_receipt_setup, jobs_manager, scenario, consumer, monkeypatch, persistent_chroma,
):
    await _exercise_archive_inventory(
        sqlite_receipt_setup, sqlite_receipt_setup, jobs_manager, scenario, consumer, monkeypatch, persistent_chroma,
    )


@pytest.mark.parametrize("scenario", ["fresh", "skip", "mixed_rename", "fresh_media_vector"])
async def test_postgres_archive_media_inventory(
    postgres_import_setup, sqlite_receipt_setup, jobs_manager, scenario, monkeypatch, persistent_chroma,
):
    await _exercise_archive_inventory(
        postgres_import_setup, sqlite_receipt_setup, jobs_manager, scenario, "sdk", monkeypatch, persistent_chroma,
    )


def test_archive_media_inventory_refuses_a_closed_original_epoch(sqlite_receipt_setup):
    db, owner = sqlite_receipt_setup["db"], sqlite_receipt_setup["user_id"]
    service = ChatbookService(db.client_id, db, user_id_int=owner)
    archive = Path(service.import_dir) / "archive.chatbook"
    archive.write_bytes(_archive_bytes())
    original = db.capture_chat_write_admission()
    _close_admission(db)

    with pytest.raises(ConflictError, match="native_owner_epoch_stale"):
        service._import_chatbook_sync(
            str(archive), None, ConflictResolution.SKIP, False, True, True,
            admission=original, media_inventory=ImportMediaInventory(),
        )
    assert service._get_media_db().get_media_by_title(_TITLE) is None


def test_archive_embedding_catalog_identity_changes_when_catalog_is_replaced(tmp_path):
    catalog = tmp_path / "chroma.sqlite3"
    catalog.touch()
    before = chroma_storage_identity(tmp_path)
    catalog.rename(tmp_path / "old-catalog.sqlite3")
    catalog.touch()
    after = chroma_storage_identity(tmp_path)

    assert before is not None and after is not None
    assert before[:2] == after[:2] and before != after


@pytest.mark.parametrize("symbolic", [True, False])
def test_archive_embedding_catalog_identity_refuses_aliases(tmp_path, symbolic):
    target = tmp_path / "separate-catalog.sqlite3"
    target.touch()
    catalog = tmp_path / "chroma.sqlite3"
    if symbolic:
        catalog.symlink_to(target)
    else:
        os.link(target, catalog)

    assert chroma_storage_identity(tmp_path) is None
