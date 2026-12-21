"""Native Research Studio enrollment, version history, removal and cross-owner isolation."""

import sqlite3
from uuid import UUID, uuid4

import pytest

from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import BookmarkConflict, BookmarkSelectionError
from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as parents
from tldw_Server_API.app.core.DB_Management import research_studio_exchange as studio
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import migrated_runtime  # noqa: F401 -- Register the imported fixture for pytest discovery.
from tldw_Server_API.tests.Sync.test_research_chat_exchange import DEVICE
from tldw_Server_API.tests.Sync.test_research_chat_exchange import library as library

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]


def _record(workspace, content="Text"):
    return {
        "v": 1,
        "workspace_id": workspace,
        "deleted": False,
        "artifact": {
            "artifact_type": "summary",
            "title": "Field notes",
            "content": content,
            "content_type": "text/markdown",
            "preview_text": None,
            "summary": None,
            "data": {},
            "metadata": {},
            "source_ids": [],
        },
    }


def _native(key="native", **kwargs):
    return {
        "id": key,
        "artifact_type": "summary",
        "title": "Field notes",
        "content": "Text",
        "status": "completed",
        **kwargs,
    }


def test_studio_requires_separate_device_consent_and_observation(library):
    db, epoch, workspace = library
    with db.transaction() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM research_studio_devices").fetchone()["n"] == 0
    with pytest.raises(BookmarkSelectionError):
        studio.selection(db, "home", "other", enable_epoch=epoch)
    assert not studio.selection(db, *DEVICE)["selected"]
    with pytest.raises(BookmarkSelectionError):
        studio.scan(db, *DEVICE, epoch, None, 10)
    studio.selection(db, *DEVICE, enable_epoch=epoch)
    uid = str(uuid4())
    item = studio.put(db, *DEVICE, epoch, uid, str(uuid4()), None, _record(workspace))
    parents.selection(db, "home", "other", enable_epoch=epoch)
    studio.selection(db, "home", "other", enable_epoch=epoch)
    with pytest.raises(BookmarkConflict):
        studio.put(db, "home", "other", epoch, uid, str(uuid4()), item["head"], _record(workspace, "unseen"))
    db.workspace_store.upsert_workspace("second", "Other workspace")
    spaces = parents.scan(db, *DEVICE, epoch, None, 10)["items"]
    other = next(space["id"] for space in spaces if space["id"] != workspace)
    with pytest.raises(BookmarkConflict):
        studio.put(db, *DEVICE, epoch, uid, str(uuid4()), item["head"], _record(other))
    assert not db.workspace_store.list_workspace_artifacts("second")


def test_routes_reserve_personal_home_without_enrolling_other_content(tmp_path):
    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
    from tldw_Server_API.tests.Sync.test_sync_v2_endpoints import _build_service, _client_for_factory_service

    root = "/api/v1/sync"
    route = root + "/research-workspace-studio"
    parent = root + "/owned-workspaces"
    feature = "research_workspace_studio_v1"
    service = _build_service(tmp_path)
    service.register_device(
        user_id="101",
        display_name="phone",
        device_id="phone",
        client_type="chatbook",
        capabilities={"requested_domains": [], "supported_adapter_versions": {}},
    )
    db = CharactersRAGDB(tmp_path / "native.db", "101")
    try:
        db.workspace_store.upsert_workspace("real", "Research")
        with _client_for_factory_service(service) as client:
            client.app.dependency_overrides[get_chacha_db_for_user] = lambda: db
            assert client.get(root + "/capabilities").json()["compatibility_flags"][feature]
            response = client.post(
                root + "/profile/bootstrap",
                json={
                    "mode": "offline_sync",
                    "device_id": "phone",
                    "requested_domains": [],
                    "client_instance": {feature: True},
                },
            )
            assert response.is_success, response.text
            binding = {"dataset_id": response.json()["active_dataset_id"], "device_id": "phone"}
            epoch = client.get(parent + "/readiness", params=binding).json()["owner_epoch"]
            selection = {**binding, "owner_epoch": epoch}
            assert client.post(route + "/enable", json=selection).status_code == 403
            assert client.post(parent + "/enable", json=selection).is_success
            (ws,) = client.post(parent + "/scan", json=selection).json()["items"]
            assert not client.get(route + "/readiness", params=binding).json()["selected"]
            assert client.post(route + "/scan", json=selection).status_code == 403
            assert client.post(route + "/enable", json=selection).is_success
            assert client.post(route + "/scan", json={**selection, "device_id": "other"}).status_code == 403
            assert client.post(route + "/scan", json={**selection, "owner_epoch": str(uuid4())}).status_code == 412
            path = route + "/items/" + str(uuid4())
            body = {**selection, "record": _record(ws["id"]), "mutation_id": str(uuid4()), "expected_head": None}
            saved = client.put(path, json=body)
            assert saved.is_success, saved.text
            assert client.put(path, json={**body, "mutation_id": str(uuid4())}).status_code == 409
            (item,) = client.post(route + "/scan", json=selection).json()["items"]
            assert item["record"] == body["record"]
            query = {**selection, "id": item["id"], "head": item["head"], "ancestor": saved.json()["head"]}
            assert client.post(route + "/ancestry", json=query).json()["descends"]
            assert not set(service.store.get_dataset(binding["dataset_id"]).domains) & {"chat.message", "notes.note"}
    finally:
        db.close_all_connections()


def test_conditional_edits_and_soft_removal_append_native_versions(library):
    db, epoch, workspace = library
    store = db.workspace_store
    studio.selection(db, *DEVICE, enable_epoch=epoch)
    args = (db, *DEVICE, epoch, str(uuid4()))
    nonce = str(uuid4())
    first = studio.put(*args, nonce, None, _record(workspace))
    (native,) = store.list_workspace_artifacts("real")
    key = native["id"]
    assert key != first["id"] and native["owner_id"] == "101"
    store.update_workspace_artifact("real", key, {"content": "Server edit", "total_tokens": 27}, expected_version=1)
    assert studio.put(*args, nonce, None, _record(workspace)) == first
    with pytest.raises(BookmarkConflict):
        studio.put(*args, str(uuid4()), first["head"], _record(workspace, "Stale"))
    (server,) = studio.scan(db, *DEVICE, epoch, None, 10)["items"]
    assert server["record"] == dict(_record(workspace, "Server edit"), history=[first["record"]["artifact"]])
    assert studio.ancestry(*args, server["head"], first["head"])["descends"]
    assert not studio.ancestry(*args, server["head"], "unknown")["descends"]
    next_record = dict(
        _record(workspace, "Device edit"), history=[first["record"]["artifact"], server["record"]["artifact"]]
    )
    edit = studio.put(*args, str(uuid4()), server["head"], next_record)
    assert edit["record"] == next_record
    gone = {"v": 1, "workspace_id": workspace, "deleted": True, "artifact": None}
    deleted = studio.put(*args, str(uuid4()), edit["head"], gone)
    assert studio.scan(db, *DEVICE, epoch, None, 10)["items"][0]["record"] == gone
    with pytest.raises(BookmarkConflict):
        studio.put(*args, str(uuid4()), deleted["head"], _record(workspace, "Restore"))
    last = store.get_workspace_artifact("real", key)
    assert last["review_state"] == "archived" and last["total_tokens"] == 27
    assert last["version_metadata"]["workspaceClient"]["removedFromStudio"] is True
    versions = store.list_workspace_artifact_versions("real", key)
    assert [v["content"] for v in versions] == ["Text", "Server edit", "Device edit", "Device edit"]
    assert versions[3]["previous_version_id"] == versions[2]["artifact_version_id"]


def test_deleted_native_id_can_never_retarget_a_device_write(library):
    db, epoch, workspace = library
    store = db.workspace_store
    store.add_workspace_artifact("real", _native())
    studio.selection(db, *DEVICE, enable_epoch=epoch)
    args = (db, *DEVICE, epoch)
    (first,) = studio.scan(*args, None, 10)["items"]
    assert str(UUID(first["id"])) == first["id"] and first["record"] == _record(workspace)
    store.delete_workspace_artifact("real", "native")
    store.add_workspace_artifact("real", _native())
    with pytest.raises(BookmarkConflict):
        studio.put(*args, first["id"], str(uuid4()), first["head"], _record(workspace, "Old device edit"))
    page = studio.scan(*args, None, 10)
    old, new = page["items"]
    assert old["id"] == first["id"] and old["record"] == {**first["record"], "deleted": True, "artifact": None}
    assert new["id"] != old["id"] and new["record"] == first["record"]
    assert store.get_workspace_artifact("real", "native")["version"] == 1


def test_incomplete_and_unsafe_rows_hold_individually_with_stable_paging(library):
    db, epoch, workspace = library
    store = db.workspace_store
    store.add_workspace_artifact("real", _native("a"))
    store.add_workspace_artifact("real", _native("b", status="generating"))
    store.add_workspace_artifact("real", _native("c", content="x" * 4194305))
    store.add_workspace_artifact("real", _native("d"))
    store.add_workspace_artifact("real", _native("foreign", owner_id="202", content="not ours"))
    with db.transaction() as conn:
        conn.execute("UPDATE workspace_artifacts SET version_metadata_json='{' WHERE id='d'")
    studio.selection(db, *DEVICE, enable_epoch=epoch)
    args = (db, *DEVICE, epoch)
    page = studio.scan(*args, None, 1)
    assert page["next"]
    with pytest.raises(ValueError):
        studio.scan(*args, "invalid." + page["next"].split(".", 1)[1], 1)
    store.add_workspace_artifact("real", _native("e", content="During scan"))
    rest = studio.scan(*args, page["next"], 10)
    (item,) = page["items"] + rest["items"]
    assert item["record"] == _record(workspace)
    assert page["held"] + rest["held"] == 3 and rest["next"] is None
    assert len(studio.scan(*args, None, 10)["items"]) == 2


def test_failed_receipt_rolls_back_native_write_and_successful_retry_survives_restart(tmp_path):
    path = tmp_path / "retry.db"
    db = CharactersRAGDB(path, "101")
    try:
        db.workspace_store.upsert_workspace("real", "Research")
        epoch = parents.selection(db, *DEVICE)["owner_epoch"]
        parents.selection(db, *DEVICE, enable_epoch=epoch)
        (ws,) = parents.scan(db, *DEVICE, epoch, None, 10)["items"]
        studio.selection(db, *DEVICE, enable_epoch=epoch)
        args = (*DEVICE, epoch, str(uuid4()), str(uuid4()), None, _record(ws["id"]))
        with db.transaction() as conn:
            conn.execute("""CREATE TRIGGER fail_studio BEFORE INSERT ON research_studio_receipts
                            BEGIN SELECT RAISE(ABORT,'failed receipt'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="failed receipt"):
            studio.put(db, *args)
        assert not db.workspace_store.list_workspace_artifacts("real")
        with db.transaction() as conn:
            assert not conn.execute("SELECT 1 FROM workspace_artifact_versions").fetchone()
            conn.execute("DROP TRIGGER fail_studio")
        receipt = studio.put(db, *args)
    finally:
        db.close_all_connections()
    reopened = CharactersRAGDB(path, "101")
    try:
        assert studio.put(reopened, *args) == receipt
        with pytest.raises(BookmarkConflict):
            studio.put(reopened, *args[:-1], _record(ws["id"], "Changed intent"))
        assert len(reopened.workspace_store.list_workspace_artifacts("real")) == 1
    finally:
        reopened.close_all_connections()


def test_postgres_runtime_cannot_read_another_owners_studio_records(request):
    backend = request.getfixturevalue("migrated_runtime").backend
    with scoped_context(user_id=101, org_ids=[], team_ids=[], is_admin=False):
        db = CharactersRAGDB(":memory:", "101", backend=backend)
        try:
            db.workspace_store.upsert_workspace("real", "Research")
            epoch = parents.selection(db, *DEVICE)["owner_epoch"]
            parents.selection(db, *DEVICE, enable_epoch=epoch)
            (ws,) = parents.scan(db, *DEVICE, epoch, None, 10)["items"]
            studio.selection(db, *DEVICE, enable_epoch=epoch)
            studio.put(db, *DEVICE, epoch, str(uuid4()), str(uuid4()), None, _record(ws["id"]))
        finally:
            db.close_connection()
    with scoped_context(user_id=202, org_ids=[], team_ids=[], is_admin=False):
        other = CharactersRAGDB(":memory:", "202", backend=backend)
        try:
            with other.transaction() as conn:
                assert not conn.execute("SELECT 1 FROM research_studio_devices").fetchone()
                assert not conn.execute("SELECT 1 FROM research_studio_items").fetchone()
                assert not conn.execute("SELECT 1 FROM research_studio_heads").fetchone()
                assert not conn.execute("SELECT 1 FROM research_studio_receipts").fetchone()
                assert not conn.execute("SELECT 1 FROM workspace_artifacts").fetchone()
        finally:
            other.close_all_connections()


def test_native_review_blocks_edits_until_reopened_and_reobserved(library):
    db, epoch, workspace = library
    store = db.workspace_store
    store.add_workspace_artifact("real", _native(review_state="accepted"))
    studio.selection(db, *DEVICE, enable_epoch=epoch)
    args = (db, *DEVICE, epoch)
    (reviewed,) = studio.scan(*args, None, 10)["items"]
    uid, prior = reviewed["id"], reviewed["head"]
    edited = _record(workspace, "Different answer")
    with pytest.raises(BookmarkConflict):
        studio.put(*args, uid, str(uuid4()), prior, edited)
    assert store.get_workspace_artifact("real", "native")["version"] == 1
    store.update_workspace_artifact("real", "native", {"review_state": "draft"}, expected_version=1)
    with pytest.raises(BookmarkConflict):
        studio.put(*args, uid, str(uuid4()), prior, edited)
    (draft,) = studio.scan(*args, None, 10)["items"]
    assert draft["record"] == reviewed["record"] and draft["head"] != prior
    assert studio.ancestry(*args, uid, draft["head"], prior)["descends"]
    studio.put(*args, uid, str(uuid4()), draft["head"], edited)
    assert store.get_workspace_artifact("real", "native")["content"] == "Different answer"


def test_sqlite_upgrade_preserves_studio_history_and_detects_ledger_drift(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError

    path = tmp_path / "upgraded.db"
    with monkeypatch.context() as patch:
        patch.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 98)
        old = CharactersRAGDB(path, "101")
        try:
            old.workspace_store.upsert_workspace("real", "Research")
            epoch = parents.selection(old, *DEVICE)["owner_epoch"]
            parents.selection(old, *DEVICE, enable_epoch=epoch)
            (ws,) = parents.scan(old, *DEVICE, epoch, None, 10)["items"]
            old.workspace_store.add_workspace_artifact("real", _native())
            old.workspace_store.update_workspace_artifact("real", "native", {"content": "Second"}, expected_version=1)
        finally:
            old.close_all_connections()
    db = CharactersRAGDB(path, "101")
    try:
        studio.selection(db, *DEVICE, enable_epoch=epoch)
        (item,) = studio.scan(db, *DEVICE, epoch, None, 10)["items"]
        assert item["record"] == _record(ws["id"], "Second")
        snapshots = db.workspace_store.list_workspace_artifact_versions("real", "native")
        assert [row["content"] for row in snapshots] == ["Text", "Second"]
        with db.transaction() as conn:
            assert not conn.execute("PRAGMA foreign_key_check").fetchall()
            conn.execute("DROP INDEX research_studio_page")
    finally:
        db.close_all_connections()
    with pytest.raises(CharactersRAGDBError):
        CharactersRAGDB(path, "101")


def test_unicode_study_data_uses_wire_limit_even_when_native_json_is_escaped(library):
    db, epoch, workspace = library
    studio.selection(db, *DEVICE, enable_epoch=epoch)
    record = _record(workspace)
    # The native JSON encoder stores each emoji as a 12-byte surrogate pair.
    cards = [{"front": "Rock type?", "back": "🪨" * 360_000}]
    record["artifact"].update(artifact_type="flashcards", data={"flashcards": cards})
    studio.put(db, *DEVICE, epoch, str(uuid4()), str(uuid4()), None, record)
    (item,) = studio.scan(db, *DEVICE, epoch, None, 10)["items"]
    assert item["record"] == record


def test_restored_branches_with_equal_content_and_versions_keep_distinct_heads(tmp_path):
    from contextlib import closing

    path, restored = tmp_path / "original.db", tmp_path / "restored.db"
    db = CharactersRAGDB(path, "101")
    try:
        db.workspace_store.upsert_workspace("real", "Research")
        epoch = parents.selection(db, *DEVICE)["owner_epoch"]
        parents.selection(db, *DEVICE, enable_epoch=epoch)
        parents.scan(db, *DEVICE, epoch, None, 10)
        db.workspace_store.add_workspace_artifact("real", _native())
        studio.selection(db, *DEVICE, enable_epoch=epoch)
        (first,) = studio.scan(db, *DEVICE, epoch, None, 10)["items"]
        with closing(sqlite3.connect(restored)) as backup:
            db.get_connection().backup(backup)
    finally:
        db.close_all_connections()
    heads = []
    for branch in (path, restored):
        db = CharactersRAGDB(branch, "101")
        try:
            assert studio.scan(db, *DEVICE, epoch, None, 10)["items"] == [first]
            db.workspace_store.update_workspace_artifact("real", "native", {"content": "Same"}, expected_version=1)
            (item,) = studio.scan(db, *DEVICE, epoch, None, 10)["items"]
            args = (db, *DEVICE, epoch, first["id"], item["head"])
            assert studio.ancestry(*args, first["head"])["descends"]
            if heads:
                assert not studio.ancestry(*args, heads[0])["descends"]
            heads.append(item["head"])
        finally:
            db.close_all_connections()
    assert heads[0] != heads[1]
