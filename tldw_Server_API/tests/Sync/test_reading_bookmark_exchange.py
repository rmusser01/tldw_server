"""Two-way selected bookmark exchange through the ordinary Reading and Sync endpoints."""

from concurrent.futures import ThreadPoolExecutor
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.endpoints import reading, sync
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Sync_Contracts.reading_bookmarks import validate_record
from tldw_Server_API.tests.Collections.test_collections_postgres_bootstrap import (
    collections_backend as collections_backend,
)
from tldw_Server_API.tests.Collections.test_collections_postgres_bootstrap import (
    migrated_collections_serving as migrated_collections_serving,
)
from tldw_Server_API.tests.Sync.test_sync_v2_endpoints import _build_service, _client_for_factory_service

ROOT = "/api/v1/sync/reading"
PRODUCT = "/api/v1/reading"
RECORD = {
    "url": "https://example.test/device",
    "canonical_url": "https://example.test/device",
    "title": "Device bookmark",
    "summary": "",
    "note": None,
    "status": "reading",
    "favorite": True,
    "tags": ["Research"],
    "created_at": "2026-10-12",
    "published_at": None,
    "read_at": None,
}


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def native_home(request, monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "native"))
    if request.param == "postgres":
        _, backend, _ = request.getfixturevalue("migrated_collections_serving")
    else:
        backend = DatabaseBackendFactory.create_backend(
            DatabaseConfig(
                backend_type=BackendType.SQLITE,
                sqlite_path=str(tmp_path / "collections.db"),
            )
        )
    with scoped_context(user_id=1):
        db = CollectionsDatabase.from_backend("1", backend)
    monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(lambda cls, user_id: db))
    service = _build_service(tmp_path)
    app = FastAPI()
    app.include_router(sync.router, prefix="/api/v1/sync")
    app.include_router(reading.router, prefix="/api/v1")
    app.dependency_overrides[get_request_user] = lambda: User(id=1, username="one")
    app.dependency_overrides[sync.get_sync_v2_service] = lambda: service
    with scoped_context(user_id=1), TestClient(app) as client:
        response = client.post(
            "/api/v1/sync/profile/bootstrap",
            json={
                "mode": "offline_sync",
                "device_id": "reader",
                "requested_domains": ["notes.note"],
            },
        )
        assert response.status_code == 200, response.text
        yield client, db, {"dataset_id": response.json()["active_dataset_id"], "device_id": "reader"}


def _save(client, name):
    data = {
        "url": f"https://example.test/{name}",
        "title": name,
        "content": f"private offline bytes {name}",
        "summary": "Native abstract",
        "notes": "Comment",
        "tags": ["Home"],
        "status": "saved",
    }
    res = client.post(f"{PRODUCT}/save", json=data)
    assert res.status_code == 200, res.text
    return res.json()


def _enable(client, binding):
    epoch = client.get(f"{ROOT}/readiness", params=binding).json()["owner_epoch"]
    res = client.post(f"{ROOT}/enable", json={**binding, "owner_epoch": epoch})
    assert res.is_success, res.text
    return res.json()


def test_native_and_device_bookmarks_roundtrip_without_exporting_children_or_archive(native_home):
    client, db, binding = native_home
    native = _save(client, "native")
    db.create_highlight(
        item_id=native["id"], quote="private", start_offset=None, end_offset=None, color=None, note="Rich"
    )
    db.link_note_to_content_item(item_id=native["id"], note_id="local-note")
    db.create_saved_search(name="Inbox", query_json='{"status":["saved"]}', sort=None)
    db.update_content_item(native["id"], metadata={"server_secret": "private metadata"})
    caps = client.get("/api/v1/sync/capabilities", params={"dataset_id": binding["dataset_id"]}).json()
    assert caps["compatibility_flags"]["reading_bookmarks_v1"] is True
    ready = client.get(f"{ROOT}/readiness", params=binding).json()
    assert ready["selected"] is False and str(UUID(ready["owner_epoch"])) == ready["owner_epoch"]
    assert client.post(f"{ROOT}/scan", json=binding).status_code == 403
    assert client.post(f"{ROOT}/enable", json={**binding, "owner_epoch": str(uuid4())}).status_code == 412
    assert client.get(f"{ROOT}/readiness", params=binding).json() == ready
    selection = _enable(client, binding)
    assert selection == {**ready, "selected": True}
    assert _enable(client, binding) == selection

    initial = client.post(f"{ROOT}/scan", json=binding).json()
    assert initial["held"] == 3 and initial["next"] is None
    [first] = initial["items"]
    assert first["record"]["title"] == "native" and first["record"]["note"] == "Comment"
    assert "private" not in str(initial) and "local-note" not in str(initial)
    changed = {**first["record"], "title": "From device", "note": "", "status": "read", "favorite": True}
    body = {
        **binding,
        "owner_epoch": ready["owner_epoch"],
        "mutation_id": str(uuid4()),
        "expected_head": first["head"],
        "record": changed,
    }
    endpoint = f"{ROOT}/items/{first['id']}"
    ack = client.put(endpoint, json=body)
    assert ack.status_code == 200, ack.text
    assert ack.json()["record"] == changed and ack.json()["head"] != first["head"]
    assert client.put(endpoint, json=body).json() == ack.json()
    assert client.put(endpoint, json={**body, "record": first["record"]}).status_code == 409
    assert client.put(endpoint, json={**body, "mutation_id": str(uuid4())}).status_code == 409
    product = client.get(f"{PRODUCT}/items/{native['id']}").json()
    assert product["title"] == "From device" and product["notes"] == "" and product["status"] == "read"
    assert "private offline bytes" in product["text"] and product["metadata"]["server_secret"] == "private metadata"
    patched = client.patch(f"{PRODUCT}/items/{native['id']}", json={"title": "Native again", "tags": ["Before"]})
    assert patched.status_code == 200, patched.text
    assert client.post(f"{ROOT}/scan", json=binding).json()["items"][0]["record"]["tags"] == ["Before"]

    new_id = str(uuid4())
    new = {**body, "mutation_id": str(uuid4()), "record": RECORD, "expected_head": None}
    assert client.put(f"{ROOT}/items/{new_id}", json=new).status_code == 200
    assert client.put(f"{ROOT}/items/{uuid4()}", json={**new, "mutation_id": str(uuid4())}).status_code == 409
    assert {row["title"] for row in client.get(f"{PRODUCT}/items").json()["items"]} == {
        "Native again",
        "Device bookmark",
    }
    assert client.get(f"{PRODUCT}/items", params={"q": "Device"}).json()["items"][0]["title"] == "Device bookmark"
    page = client.post(f"{ROOT}/scan", json={**binding, "limit": 1}).json()
    second = client.post(f"{ROOT}/scan", json={**binding, "after": page["next"], "limit": 1}).json()
    assert [page["items"][0]["id"], second["items"][0]["id"]] == [first["id"], new_id]
    assert (page["held"], second["held"], second["next"]) == (3, 0, None)

    removed = client.delete(f"{PRODUCT}/items/{native['id']}", params={"hard": True})
    assert removed.status_code == 200, removed.text
    _save(client, "replacement")
    items = {entry["id"]: entry for entry in client.post(f"{ROOT}/scan", json=binding).json()["items"]}
    assert items[first["id"]]["record"] is None and len(items) == 3
    assert (
        client.put(
            endpoint, json={**body, "expected_head": items[first["id"]]["head"], "mutation_id": str(uuid4())}
        ).status_code
        == 409
    )
    # Historical acknowledgement is idempotent and cannot resurrect the retired row.
    assert client.put(endpoint, json=body).json() == ack.json()
    assert client.get(f"{PRODUCT}/items").json()["total"] == 2


def test_conflicts_owner_device_epoch_and_atomic_failures(native_home):
    client, db, binding = native_home
    selected = _enable(client, binding)
    uid = str(uuid4())
    endpoint = f"{ROOT}/items/{uid}"
    write = {
        **binding,
        "owner_epoch": selected["owner_epoch"],
        "mutation_id": str(uuid4()),
        "expected_head": None,
        "record": RECORD,
    }
    assert client.put(endpoint, json={**write, "owner_epoch": str(uuid4())}).status_code == 412
    assert client.put(endpoint, json={**write, "device_id": "absent"}).status_code == 403
    assert client.put(endpoint, json={**write, "dataset_id": "absent"}).status_code == 403
    assert client.put(endpoint, json={**write, "record": {**RECORD, "metadata": {"secret": "h"}}}).status_code == 422
    db.upsert_content_item(
        origin="feed",
        url="https://z.test/",
        canonical_url="https://z.test/",
        domain="z.test",
        title="Private feed",
        summary=None,
        content_hash=None,
        word_count=None,
        published_at=None,
    )
    assert client.put(endpoint, json={**write, "record": {**RECORD, "url": "https://z.test/"}}).status_code == 409
    assert client.post(f"{ROOT}/scan", json=binding).json()["items"] == []

    original = client.put(endpoint, json=write).json()

    def edit(label):
        with scoped_context(user_id=1):
            return client.put(
                endpoint,
                json={
                    **write,
                    "record": {**RECORD, "title": label},
                    "expected_head": original["head"],
                    "mutation_id": str(uuid4()),
                },
            ).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(edit, ["one", "two"])) == [200, 409]
    [current] = client.post(f"{ROOT}/scan", json=binding).json()["items"]
    casing = {**RECORD, "title": "Never committed", "tags": ["research"]}
    assert (
        client.put(
            endpoint, json={**write, "record": casing, "expected_head": current["head"], "mutation_id": str(uuid4())}
        ).status_code
        == 409
    )
    assert client.post(f"{ROOT}/scan", json=binding).json()["items"] == [current]
    assert client.get(f"{PRODUCT}/items").json()["items"][0]["title"] == current["record"]["title"]
    if db.backend_type == BackendType.POSTGRESQL:
        for table in ("reading_bookmark_devices", "reading_bookmark_items", "reading_bookmark_receipts"):
            with scoped_context(user_id=2):
                assert not db.backend.execute(f"SELECT * FROM {table}").rows
        with scoped_context(user_id=2):
            assert client.post(f"{ROOT}/scan", json=binding).status_code == 403


@pytest.mark.parametrize(
    "patch",
    [
        {"url": "https://alice@example.test/"},
        {"canonical_url": "file:///private/a"},
        {"url": "https://host\\a"},
        {"note": "n\x00n"},
        {"tags": ["ß", "SS"]},
        {"tags": ["a", "B", "A"]},
        {"tags": [" space"]},
        {"favorite": 1},
        {"published_at": "later"},
        {"created_at": None},
        {"title": "a" * 4097},
    ],
)
def test_rejects_nonportable_record_fields(patch):
    with pytest.raises(ValueError):
        validate_record({**RECORD, **patch})


def test_recycled_native_ids_and_unrepresentable_rows_never_replace_a_link(native_home):
    client, db, binding = native_home
    old = _save(client, "retired")
    selected = _enable(client, binding)
    [old_entry] = client.post(f"{ROOT}/scan", json=binding).json()["items"]
    assert client.delete(f"{PRODUCT}/items/{old['id']}", params={"hard": True}).is_success
    fresh = _save(client, "fresh")
    if db.backend_type == BackendType.SQLITE:
        assert fresh["id"] == old["id"]
    db.upsert_content_item(
        origin="reading",
        url="file:///device/capture",
        canonical_url=None,
        domain=None,
        title="Local only",
        summary=None,
        content_hash=None,
        word_count=None,
        published_at=None,
    )
    page = client.post(f"{ROOT}/scan", json=binding).json()
    assert page["held"] == 1 and "/device/" not in str(page)
    deleted, current = page["items"]
    assert deleted["id"] == old_entry["id"] and deleted["record"] is None
    assert current["id"] != old_entry["id"] and current["record"]["title"] == "fresh"
    assert (
        client.put(
            f"{ROOT}/items/{deleted['id']}",
            json={
                **binding,
                "mutation_id": str(uuid4()),
                "owner_epoch": selected["owner_epoch"],
                "expected_head": old_entry["head"],
                "record": old_entry["record"],
            },
        ).status_code
        == 409
    )


@pytest.mark.parametrize("pause_unrelated", [False, True])
def test_default_home_capture_requires_a_matching_device_product_selection(tmp_path, monkeypatch, pause_unrelated):
    from tldw_Server_API.app.core.Sync.v2 import factory, server_origin

    service = _build_service(tmp_path)
    owner = "101"
    monkeypatch.setattr(factory, "sync_v2_service_for_user", lambda _: service)
    monkeypatch.setattr(factory, "sync_v2_storage_exists_for_user", lambda _: True)
    notes_capture = server_origin.get_active_server_origin_sync_service_for_user
    chat_capture = server_origin.get_active_chat_server_origin_sync_service_for_user
    path = "/api/v1/sync/profile/bootstrap"
    with _client_for_factory_service(service) as client:
        def register(device, domains):
            result = client.post("/api/v1/sync/devices/register", json={
                "device_id": device, "display_name": device, "supported_domains": domains,
            })
            assert result.is_success, result.text

        def bootstrap(device, domains, **features):
            result = client.post(path, json={
                "device_id": device, "mode": "offline_sync", "requested_domains": domains, "client_instance": features,
            })
            assert result.is_success, result.text
            return result.json()["active_dataset_id"]

        chat = ["chat.conversation", "chat.message"]
        register("unrelated", ["notes.note", *chat])
        service.enroll_dataset(user_id=owner, dataset_id="secondary", domains=["notes.note", *chat])
        if pause_unrelated:
            service.pause_device(user_id=owner, device_id="unrelated")
        register("chat-only", [])
        register("notes-only", [])
        canonical = bootstrap("chat-only", [], manual_profile_reservation_v1=True)
        assert bootstrap("chat-only", chat) == canonical
        assert chat_capture(owner) is service
        assert notes_capture(owner) is None

        from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError

        before = service.store.get_dataset(canonical)
        with pytest.raises(SyncStoreError, match="sync_reserved_dataset_enrollment"):
            service.enroll_dataset(user_id=owner, dataset_id=canonical, domains=["notes.note"])
        assert service.store.get_dataset(canonical) == before
        if not pause_unrelated:
            with pytest.raises(SyncStoreError, match="sync_device_domain_not_supported"):
                service.pull(user_id=owner, dataset_id=canonical, device_id="unrelated", domains=chat)

        assert bootstrap("notes-only", ["notes.note"]) == canonical
        assert notes_capture(owner) is service
        service.pause_device(user_id=owner, device_id="chat-only")
        assert chat_capture(owner) is service
        service.revoke_device(user_id=owner, device_id="chat-only")
        assert chat_capture(owner) is None
        assert notes_capture(owner) is service


def test_manual_reservation_and_reading_share_a_home_without_enabling_chat_or_notes(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Sync.v2 import factory, server_origin

    service = _build_service(tmp_path)
    owner, device = "101", "manual-reader"
    monkeypatch.setattr(factory, "sync_v2_service_for_user", lambda _: service)
    monkeypatch.setattr(factory, "sync_v2_storage_exists_for_user", lambda _: True)
    service.register_device(user_id=owner, device_id=device, display_name="Manual", client_type="chatbook",
                            capabilities={"requested_domains": [], "supported_adapter_versions": {}})
    path = "/api/v1/sync/profile/bootstrap"
    with _client_for_factory_service(service) as client:
        for feature in ("manual_profile_reservation_v1", "reading_bookmarks_v1"):
            settled = client.post(path, json={
                "device_id": device, "mode": "offline_sync", "requested_domains": [], "client_instance": {feature: True},
            })
            assert settled.is_success, settled.text
            assert settled.json()["dataset"]["domains"] == []
            assert server_origin.get_active_server_origin_sync_service_for_user(owner) is None
            assert server_origin.get_active_chat_server_origin_sync_service_for_user(owner) is None
        identity = settled.json()["active_dataset_id"]
        assert not client.post(path, json={"device_id": device, "mode": "offline_sync", "requested_domains": []}).is_success
        assert server_origin.get_active_server_origin_sync_service_for_user(owner) is None
        assert server_origin.get_active_chat_server_origin_sync_service_for_user(owner) is None
        chat = client.post(path, json={"device_id": device, "mode": "offline_sync", "requested_domains": ["chat.conversation", "chat.message"]})
        assert chat.is_success and chat.json()["active_dataset_id"] == identity
        assert server_origin.get_active_chat_server_origin_sync_service_for_user(owner) is service
        assert server_origin.get_active_server_origin_sync_service_for_user(owner) is None
        notes = client.post(path, json={"device_id": device, "mode": "offline_sync", "requested_domains": ["notes.note"]})
        assert notes.is_success and notes.json()["active_dataset_id"] == identity
        assert server_origin.get_active_server_origin_sync_service_for_user(owner) is service
        assert server_origin.get_active_chat_server_origin_sync_service_for_user(owner) is service



def test_chat_file_version_for_another_dataset_does_not_select_files_on_the_reserved_home(tmp_path):
    from dataclasses import replace

    service = _build_service(tmp_path)
    service.settings = replace(service.settings, pull_token_signing_secret="isolated-test-secret")
    service.adapters.get("chat.message").supported_adapter_versions.add(2)
    chat = ["chat.conversation", "chat.message"]
    user, device = "101", "existing-device"
    with _client_for_factory_service(service) as client:
        response = client.post("/api/v1/sync/devices/register", json={
            "device_id": device, "display_name": "Device", "supported_domains": chat,
            "supported_adapter_versions": {"chat.message": [1, 2]},
        })
        assert response.is_success, response.text
        path = "/api/v1/sync/profile/bootstrap"
        base = {"device_id": device, "mode": "offline_sync"}
        reserved = client.post(path, json={**base, "requested_domains": [],
                                           "client_instance": {"manual_profile_reservation_v1": True}})
        assert reserved.is_success, reserved.text
        identity = reserved.json()["active_dataset_id"]
        text = client.post(path, json={**base, "requested_domains": chat})
        assert text.is_success, text.text
        scope = {"user_id": user, "device_id": device, "dataset_id": identity, "domains": chat}
        assert service.pull(**scope).next_cursor == "0"
        assert service.store.get_device(user, device).capabilities["supported_adapter_versions"]["chat.message"] == [1, 2]
        requested = {**base, "requested_domains": chat, "supported_adapter_versions": {"chat.message": [1, 2]}}
        changed_home = client.post(path, json={**requested, "client_instance": {"manual_product_dataset_id": "secondary"}})
        assert not changed_home.is_success
        assert service.pull(**scope).next_cursor == "0"
        files = client.post(path, json={**requested, "client_instance": {"manual_product_dataset_id": identity}})
        assert files.is_success, files.text
        assert files.json()["active_dataset_id"] == identity
        assert "." in service.pull(**scope).next_cursor


@pytest.mark.parametrize("same_device", [False, True])
def test_concurrent_canonical_product_approvals_keep_each_selection(tmp_path, same_device):
    from threading import Barrier

    from tldw_Server_API.app.core.Sync_Contracts.manual_products import selected_for_device

    service = _build_service(tmp_path)
    chat = ["chat.conversation", "chat.message"]
    notes = ["notes.note"]
    chat_device, notes_device = "chatbook-a", "chatbook-a" if same_device else "chatbook-b"
    for device in {chat_device, notes_device}:
        service.register_device(user_id="101", display_name=device, device_id=device, client_type="chatbook",
                                capabilities={"requested_domains": [], "supported_adapter_versions": {}})
    home = service.bootstrap_profile(user_id="101", device_id=chat_device, mode="offline_sync",
                                     requested_domains=[], client_instance={"manual_profile_reservation_v1": True})
    barrier = Barrier(2)

    def select(device, domains):
        barrier.wait(10)
        return service.bootstrap_profile(user_id="101", mode="offline_sync", device_id=device, requested_domains=domains)

    with ThreadPoolExecutor(2) as pool:
        chat_selection, notes_selection = pool.map(select, [chat_device, notes_device], [chat, notes])
    assert home.active_dataset_id == chat_selection.active_dataset_id == notes_selection.active_dataset_id
    metadata = service.store.get_dataset(home.active_dataset_id).metadata
    assert selected_for_device(metadata, chat_device, chat)
    assert selected_for_device(metadata, notes_device, notes)
    assert selected_for_device(metadata, chat_device, notes) == same_device
    assert selected_for_device(metadata, notes_device, chat) == same_device

def test_bookmark_only_bootstrap_preserves_an_existing_device_notes_and_attachment(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.Notes.legacy_attachment_source import legacy_attachment_note_directory
    from tldw_Server_API.app.core.Sync.v2 import factory, server_origin
    from tldw_Server_API.app.core.Sync.v2.notes_attachment_bootstrap import NotesAttachmentBootstrapper
    from tldw_Server_API.app.core.Sync_Contracts.models import M1_SYNC_DOMAINS

    service = _build_service(tmp_path)
    user = "101"
    db = CharactersRAGDB(tmp_path / "notes.db", client_id=user)
    note_id = db.note_store.add_note("Before Reading", "Retained text")
    legacy_dir = legacy_attachment_note_directory(user, note_id, user_root=tmp_path / "legacy")
    legacy_dir.mkdir(parents=True)
    attachment = legacy_dir / "retained.txt"
    attachment.write_bytes(b"retained attachment")
    service.notes_attachment_bootstrapper = NotesAttachmentBootstrapper(db)
    monkeypatch.setattr(factory, "sync_v2_service_for_user", lambda _: service)
    monkeypatch.setattr(factory, "sync_v2_storage_exists_for_user", lambda _: True)
    service.register_device(
        user_id=user,
        display_name="Registered",
        client_type="chatbook",
        device_id="reader",
        capabilities={"client_profile_id": "retained", "custom": "preserve"},
    )
    registered = service.store.get_device(user, "reader")
    special = {
        "device_id": "reader",
        "mode": "offline_sync",
        "requested_domains": [],
        "client_instance": {"reading_bookmarks_v1": True},
    }
    with _client_for_factory_service(service) as client:

        def no_product_calls(*args, **kwargs):
            pytest.fail("Reading-only bootstrap reached a Notes product mutation")

        with monkeypatch.context() as guard:
            guard.setattr(service, "prepare_notes_suggestion_authority", no_product_calls)
            guard.setattr(service.notes_attachment_bootstrapper, "bootstrap", no_product_calls)
            first = client.post("/api/v1/sync/profile/bootstrap", json=special)
            assert first.is_success, first.text
            assert first.json()["dataset"]["domains"] == [] and first.json()["created"]
            assert not client.post("/api/v1/sync/profile/bootstrap", json=special).json()["created"]
            assert service.store.get_device(user, "reader") == registered
            assert server_origin.get_active_server_origin_sync_service_for_user(user) is None
            assert db.get_note_by_id(note_id)["content"] == "Retained text"
            assert attachment.read_bytes() == b"retained attachment"
            assert not service.store.db.execute("SELECT * FROM sync_envelopes").rows
            assert not client.post(
                "/api/v1/sync/profile/bootstrap", json={**special, "device_id": "unknown"}
            ).is_success
        ordinary = client.post(
            "/api/v1/sync/profile/bootstrap",
            json={
                "mode": "offline_sync",
                "device_id": "reader",
                "requested_domains": ["notes.note"],
            },
        )
        assert ordinary.is_success, ordinary.text
        assert ordinary.json()["dataset"]["domains"] == M1_SYNC_DOMAINS
        assert ordinary.json()["active_dataset_id"] == first.json()["active_dataset_id"]
        assert server_origin.get_active_server_origin_sync_service_for_user(user) is service
        previous = service.store.get_device(user, "reader")
        dataset = service.store.get_dataset(ordinary.json()["active_dataset_id"])
        assert client.post("/api/v1/sync/profile/bootstrap", json=special).is_success
        assert service.store.get_device(user, "reader") == previous
        assert service.store.get_dataset(dataset.dataset_id) == dataset
    db.close_all_connections()


@pytest.mark.parametrize("dialect", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def test_concurrent_metadata_only_and_regular_bootstrap_keep_regular_domains(tmp_path, request, dialect):
    from threading import Barrier

    from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
    from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store
    from tldw_Server_API.app.core.Sync_Contracts.models import M1_SYNC_DOMAINS

    service = _build_service(tmp_path)
    if dialect == "postgres":
        service.store = SyncV2Store(SyncDatabase(backend=request.getfixturevalue("pg_restricted_backend")))
    for device in ("bookmarks", "ordinary"):
        service.register_device(user_id="101", device_id=device, display_name=device, client_type="chatbook")
    barrier = Barrier(2)

    def run(reading_only):
        barrier.wait(10)
        return service.bootstrap_profile(
            user_id="101",
            mode="offline_sync",
            device_id="bookmarks" if reading_only else "ordinary",
            requested_domains=[] if reading_only else ["notes.note"],
            client_instance={"reading_bookmarks_v1": True} if reading_only else {},
        )

    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(run, [True, False])
    assert a.active_dataset_id == b.active_dataset_id
    assert service.store.get_dataset(a.active_dataset_id).domains == M1_SYNC_DOMAINS
