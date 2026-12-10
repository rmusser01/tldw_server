"""Selected Reading List content through native SQLite and restricted PostgreSQL owners."""

from uuid import uuid4

import pytest

from tldw_Server_API.tests.Sync.test_reading_bookmark_exchange import (
    PRODUCT,
    ROOT,
    _enable,
    _save,
)
from tldw_Server_API.tests.Sync.test_reading_bookmark_exchange import (
    collections_backend as collections_backend,
)
from tldw_Server_API.tests.Sync.test_reading_bookmark_exchange import (
    migrated_collections_serving as migrated_collections_serving,
)
from tldw_Server_API.tests.Sync.test_reading_bookmark_exchange import (
    native_home as native_home,
)

CONTENT = ROOT + "/content"
CREATED = "2026-12-10T09:00:00Z"


def select_content(client, binding):
    selected = _enable(client, binding)
    response = client.post(f"{CONTENT}/enable", json={**binding, "owner_epoch": selected["owner_epoch"]})
    assert response.is_success, response.text
    return {**binding, "owner_epoch": selected["owner_epoch"]}


def write(client, scope, uid, record, expected=None, mutation=None):
    return client.put(
        f"{CONTENT}/items/{uid}",
        json={
            **scope,
            "expected_head": expected,
            "mutation_id": mutation or str(uuid4()),
            "record": record,
        },
    )


def scan(client, binding, **params):
    epoch = client.get(f"{ROOT}/readiness", params=binding).json()["owner_epoch"]
    response = client.post(f"{CONTENT}/scan", json={**binding, "owner_epoch": epoch, **params})
    assert response.is_success, response.text
    return response.json()


def test_content_enrollment_requires_the_bookmark_selection(native_home):
    client, _, binding = native_home
    epoch = client.get(f"{ROOT}/readiness", params=binding).json()["owner_epoch"]
    assert client.get(f"{CONTENT}/readiness", params=binding).json() == {
        **binding,
        "owner_epoch": epoch,
        "selected": False,
    }
    assert client.post(f"{CONTENT}/enable", json={**binding, "owner_epoch": epoch}).status_code == 403
    _enable(client, binding)
    assert client.post(f"{CONTENT}/scan", json={**binding, "owner_epoch": epoch}).status_code == 403
    assert client.post(f"{CONTENT}/enable", json={**binding, "owner_epoch": str(uuid4())}).status_code == 412
    assert client.get("/api/v1/sync/capabilities", params={"dataset_id": binding["dataset_id"]}).json()[
        "compatibility_flags"
    ]["reading_content_v1"]
    select_content(client, binding)
    assert client.post(f"{CONTENT}/scan", json={**binding, "owner_epoch": str(uuid4())}).status_code == 412
    assert scan(client, binding)["items"] == []


def test_native_highlights_replay_conflicts_and_retirement(native_home):
    client, db, binding = native_home
    native = _save(client, "coast")
    high = db.create_highlight(native["id"], "private", 0, 7, "yellow", None, "exact_offset")
    scope = select_content(client, binding)
    parent = client.post(f"{ROOT}/scan", json=binding).json()["items"][0]["id"]
    [initial] = scan(client, binding)["items"]
    record = initial["record"]
    assert (record["bookmark"], record["quote"], record["anchor"]["strategy"]) == (parent, "private", "exact_offset")
    change = {**record, "note": "  edited\n", "color": None}
    mutation = str(uuid4())
    ack = write(client, scope, initial["id"], change, initial["head"], mutation)
    assert ack.is_success, ack.text
    assert ack.json()["record"] == change
    actual = db.get_highlight(high.id)
    assert (actual.note, actual.color) == ("  edited\n", None)
    db.update_highlight(high.id, {"note": "edited on the home"})
    assert write(client, scope, initial["id"], change, initial["head"], mutation).json() == ack.json()
    assert write(client, scope, initial["id"], change, ack.json()["head"]).status_code == 409
    [edited] = scan(client, binding)["items"]
    assert edited["record"]["note"] == "edited on the home"
    db.delete_highlight(high.id)
    db.create_highlight(native["id"], "replacement", None, None, None, None)
    entries = {row["id"]: row for row in scan(client, binding)["items"]}
    assert entries[initial["id"]]["record"] is None and len(entries) == 2


def test_searches_and_unresolved_references_have_distinct_native_outcomes(native_home):
    client, db, binding = native_home
    native = _save(client, "coast")
    scope = select_content(client, binding)
    parent = client.post(f"{ROOT}/scan", json=binding).json()["items"][0]["id"]
    record = {
        "v": 1,
        "kind": "saved_search",
        "name": "Maps",
        "query": {"v": 1, "text": "map", "tags": ["Maps"], "sort": "created_desc"},
        "created_at": CREATED,
    }
    search_id = str(uuid4())
    result = write(client, scope, search_id, record)
    assert result.is_success, result.text
    assert result.json()["record"] == record
    assert client.get(f"{PRODUCT}/saved-searches").json()["items"][0]["query"] == {"q": "map", "tags": ["Maps"]}
    assert write(client, scope, str(uuid4()), record).status_code == 409
    unknown = {**record, "name": "Future", "query": {"v": 2, "ranking": {"mode": ["future"]}}}
    unresolved = {
        "v": 1,
        "kind": "note_link",
        "bookmark": parent,
        "created_at": CREATED,
        "target": {"domain": "notes.note", "object": str(uuid4())},
    }
    for child in (unknown, unresolved):
        assert write(client, scope, str(uuid4()), child).is_success
    assert len(db.list_saved_searches()[0]) == 1
    assert db.list_note_links_for_content_item(native["id"]) == []
    page = scan(client, binding)
    assert page["held"] == 2 and len(page["items"]) == 3
    assert unknown in [e["record"] for e in page["items"]]
    assert unresolved in [e["record"] for e in page["items"]]


def test_missing_note_materializes_only_for_its_dataset(native_home, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import sync
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.Sync.v2.materializers.notes import NotesMaterializer
    from tldw_Server_API.app.core.Sync.v2.models import SyncObjectState

    client, db, binding = native_home
    service = client.app.dependency_overrides[sync.get_sync_v2_service]()
    native = _save(client, "chart")
    scope = select_content(client, binding)
    parent = client.post(f"{ROOT}/scan", json=binding).json()["items"][0]["id"]
    uid = str(uuid4())
    note_db = CharactersRAGDB(tmp_path / "notes.db", client_id="1")
    try:
        service.materializers["notes.note"] = NotesMaterializer(note_db)
        note_db.add_note("Chart", "Original note text", note_id=uid)
        service.enroll_dataset(user_id="1", dataset_id="other", domains=["notes.note"])

        def map_note(dataset):
            service.store.upsert_object_state(SyncObjectState(dataset, "notes.note", uid, 1, "test-note-hash", 1))

        map_note("other")
        desired = {
            "v": 1,
            "kind": "note_link",
            "bookmark": parent,
            "target": {"domain": "notes.note", "object": uid},
            "created_at": CREATED,
        }
        child_id = str(uuid4())
        assert write(client, scope, child_id, desired).is_success
        assert scan(client, binding)["held"] == 1 and db.list_note_links_for_content_item(native["id"]) == []
        map_note(binding["dataset_id"])
        resolved = scan(client, binding)
        assert resolved["held"] == 0 and resolved["items"][0]["record"] == desired
        [link] = db.list_note_links_for_content_item(native["id"])
        assert (link.note_id, link.created_at) == (uid, CREATED)
        assert note_db.get_note_by_id(uid)["content"] == "Original note text"
    finally:
        note_db.close_all_connections()


def test_detached_and_opaque_anchors_preserve_native_text(native_home):
    client, db, binding = native_home
    item = _save(client, "new-edition")
    scope = select_content(client, binding)
    parent = client.post(f"{ROOT}/scan", json=binding).json()["items"][0]["id"]
    record = {
        "v": 1,
        "kind": "highlight",
        "bookmark": parent,
        "quote": "old",
        "note": "",
        "state": "active",
        "color": None,
        "created_at": CREATED,
        "anchor": {"strategy": "exact_offset", "start": 0, "end": 3, "context_after": " edition"},
    }
    assert write(client, scope, str(uuid4()), record).is_success
    assert write(
        client, scope, str(uuid4()), {**record, "anchor": {"strategy": "future", "offsets": [4, 7]}}
    ).is_success
    [highlight] = db.list_highlights_by_item(item["id"])
    assert (highlight.state, highlight.start_offset, highlight.end_offset, highlight.context_after) == (
        "stale",
        0,
        3,
        " edition",
    )
    assert scan(client, binding)["held"] == 1


@pytest.mark.parametrize("backend_name", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def test_media_source_requires_a_live_personal_media_mapping(backend_name, request, tmp_path):
    import json

    from tldw_Server_API.app.core.Collections import reading_bookmark_exchange as bookmarks
    from tldw_Server_API.app.core.Collections import reading_content_exchange as content
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
    from tldw_Server_API.app.core.Sync.v2.models import SyncDatasetCreate, SyncObjectState
    from tldw_Server_API.tests.Sync.test_sync_v2_endpoints import _build_service

    path = str(tmp_path / "media.db")
    config = (
        request.getfixturevalue("pg_database_config")
        if backend_name == "postgres"
        else DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=path)
    )
    backend = DatabaseBackendFactory.create_backend(config)
    with scoped_context(user_id=1):
        media = MediaDatabase(db_path=path, client_id="1", backend=backend)
        try:
            db = CollectionsDatabase.from_backend("1", backend)
            product = db.upsert_content_item(
                origin="reading",
                title="Source",
                status="saved",
                url="https://example.test/source",
                canonical_url="https://example.test/source",
                domain="example.test",
                summary=None,
                content_hash=None,
                word_count=None,
                published_at=None,
                metadata={"custom": "preserve"},
            )
            native_id, uid, _ = media.add_media_with_keywords(
                url="https://example.test/video", title="Video", media_type="video", content="description", keywords=[]
            )
            assert native_id and uid
            service = _build_service(tmp_path)
            for name in ("selected", "elsewhere"):
                service.store.enroll_dataset(SyncDatasetCreate(name, "1", domains=["media.item"]))
            epoch = bookmarks.selection(db, "selected", "reader")["owner_epoch"]
            bookmarks.selection(db, "selected", "reader", enable_epoch=epoch)
            content.selection(db, "selected", "reader", enable_epoch=epoch)
            parent = bookmarks.scan(db, "selected", "reader", None, 1)["items"][0]["id"]
            record = {
                "v": 1,
                "kind": "media_source",
                "bookmark": parent,
                "target": {"domain": "media.item", "object": uid},
                "created_at": CREATED,
            }
            service.store.upsert_object_state(SyncObjectState("elsewhere", "media.item", uid, 1, "fixture", 1))
            child_id = str(uuid4())
            ack = content.put(db, "selected", "reader", epoch, child_id, str(uuid4()), None, record, service=service)
            assert ack["record"] == record and db.get_content_item(product.id).media_id is None
            assert content.scan(db, "selected", "reader", epoch, None, 10, service=service)["held"] == 1
            service.store.upsert_object_state(SyncObjectState("selected", "media.item", uid, 1, "fixture", 1))
            resolved = content.scan(db, "selected", "reader", epoch, None, 10, service=service)
            assert resolved["held"] == 0 and resolved["items"][0]["record"] == record
            item = db.get_content_item(product.id)
            assert item.media_id == native_id and json.loads(item.metadata_json) == {
                "custom": "preserve",
                "media_uuid": uid,
            }
        finally:
            media.close_connection()


def test_concurrent_edits_accept_one_expected_head(native_home):
    from concurrent.futures import ThreadPoolExecutor

    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    client, db, binding = native_home
    scope = select_content(client, binding)
    uid = str(uuid4())
    record = {"v": 1, "kind": "saved_search", "name": "Initial", "query": {"v": 1}, "created_at": CREATED}
    head = write(client, scope, uid, record).json()["head"]

    def rename(name):
        with scoped_context(user_id=1):
            return write(client, scope, uid, {**record, "name": name}, head).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(rename, ["Left", "Right"])) == [200, 409]
    assert db.list_saved_searches()[0][0].name in {"Left", "Right"}


def test_operator_can_disable_content_including_an_already_selected_copy(native_home, monkeypatch):
    client, _db, binding = native_home
    _save(client, "kept")
    scope = select_content(client, binding)
    parent = client.post(f"{ROOT}/scan", json=binding).json()["items"][0]["id"]
    uid = str(uuid4())
    record = {
        "v": 1,
        "kind": "kept_copy",
        "bookmark": parent,
        "size": 0,
        "media_type": "text/plain",
        "digest": "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    }
    ack = write(client, scope, uid, record).json()
    byte_scope = {**scope, "head": ack["head"]}
    for flag in (
        "COLLECTIONS_READING_SAVED_SEARCHES_ENABLED",
        "COLLECTIONS_READING_NOTE_LINKS_ENABLED",
        "COLLECTIONS_READING_ARCHIVE_CONTROLS_ENABLED",
    ):
        with monkeypatch.context() as patch:
            patch.setenv(flag, "0")
            caps = client.get("/api/v1/sync/capabilities", params={"dataset_id": binding["dataset_id"]}).json()
            assert caps["compatibility_flags"]["reading_content_v1"] is False
            assert caps["compatibility_flags"]["reading_bookmarks_v1"] is True
            assert client.get(f"{CONTENT}/readiness", params=binding).status_code == 403
            assert client.post(f"{CONTENT}/enable", json=scope).status_code == 403
            assert client.post(f"{CONTENT}/scan", json=scope).status_code == 403
            assert write(client, scope, uid, record, ack["head"]).status_code == 403
            assert client.get(f"{CONTENT}/items/{uid}/bytes", params=byte_scope).status_code == 403
            assert client.put(f"{CONTENT}/items/{uid}/bytes", params=byte_scope, content=b"").status_code == 403
    assert scan(client, binding)["items"][0]["id"] == uid


def test_mid_apply_hold_rolls_back_native_writes_on_put_and_retry(native_home, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import reading_content_native as native

    client, db, binding = native_home
    scope = select_content(client, binding)
    uid = str(uuid4())
    record = {"v": 1, "kind": "saved_search", "name": "Pending", "query": {"v": 1}, "created_at": CREATED}

    def lose_dependency(*args, **kwargs):
        raise native.PendingRepresentation

    with monkeypatch.context() as failure:
        failure.setattr(native, "read", lose_dependency)
        ack = write(client, scope, uid, record)
        assert ack.is_success, ack.text
        assert db.list_saved_searches()[0] == []
        assert scan(client, binding)["held"] == 1
        assert db.list_saved_searches()[0] == []
    assert scan(client, binding)["held"] == 0
    assert db.list_saved_searches()[0][0].name == "Pending"


def test_late_parent_with_an_independent_kept_archive_keeps_both_descriptors(native_home):
    from tldw_Server_API.tests.Sync.test_reading_bookmark_exchange import RECORD

    client, db, binding = native_home
    scope = select_content(client, binding)
    parent, copy = str(uuid4()), str(uuid4())
    desired = {
        "v": 1,
        "kind": "kept_copy",
        "bookmark": parent,
        "size": 3,
        "media_type": "text/plain",
        "digest": "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    }
    assert write(client, scope, copy, desired).is_success
    added = client.put(
        f"{ROOT}/items/{parent}", json={**scope, "expected_head": None, "mutation_id": str(uuid4()), "record": RECORD}
    )
    assert added.is_success, added.text
    item = db.get_content_item_by_url(RECORD["url"])
    db.update_content_item(item.id, metadata={"text": "Custom local article"})
    archive = client.post(f"{PRODUCT}/items/{item.id}/archive", json={"format": "md"})
    assert archive.is_success, archive.text
    page = scan(client, binding)
    assert page["held"] == 1
    assert {entry["record"]["media_type"] for entry in page["items"]} == {"text/markdown", "text/plain"}
    home = client.get(f"{PRODUCT}/items/{item.id}").json()
    assert home["metadata"]["archive_output_id"] == archive.json()["output_id"]


def test_an_older_copy_head_cannot_replace_a_reselected_native_archive(native_home):
    client, db, binding = native_home
    item = _save(client, "archive-edits")
    scope = select_content(client, binding)

    def archive(fmt):
        result = client.post(f"{PRODUCT}/items/{item['id']}/archive", json={"format": fmt})
        assert result.is_success, result.text
        return result.json()["output_id"]

    first = archive("md")
    [old] = scan(client, binding)["items"]
    second = archive("html")
    assert second != first
    db.update_content_item(item["id"], metadata={"archive_output_id": first, "kept_archive_output_id": first})
    [current] = scan(client, binding)["items"]
    assert current["id"] == old["id"] and current["record"] == old["record"]
    assert write(client, scope, old["id"], old["record"], old["head"]).status_code == 409
