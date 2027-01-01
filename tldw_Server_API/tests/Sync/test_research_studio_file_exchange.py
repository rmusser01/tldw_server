"""Studio files must be authorized, verified and published with the native revision."""

import base64
import hashlib
import io
import wave
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import BookmarkConflict, BookmarkSelectionError
from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as parents
from tldw_Server_API.app.core.DB_Management import research_studio_exchange as studio
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import migrated_runtime  # noqa: F401 -- Register the imported fixture for pytest discovery.
from tldw_Server_API.tests.Sync.test_research_chat_exchange import DEVICE
from tldw_Server_API.tests.Sync.test_research_chat_exchange import library as library
from tldw_Server_API.tests.Sync.test_research_studio_exchange import _native, _record

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]

ROOT = "/api/v1/sync"
BASE = ROOT + "/research-workspace-studio"
FILES = BASE + "-files"
NATIVE = "/api/v1/workspaces/real/artifacts"
CHUNK = 524288


def _wav(size=12):
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(size))
    return output.getvalue()


def _descriptor(data):
    return {
        "display_name": "Talk.wav",
        "mime_type": "audio/wav",
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
    }


def _audio(workspace, data):
    record = _record(workspace)
    record["v"] = 2
    record["artifact"].update(artifact_type="audio_overview", file=_descriptor(data))
    return record


def _part(scope, uid, mutation, workspace, data, index=0, head=None):
    return dict(
        **scope,
        id=uid,
        workspace_id=workspace,
        mutation_id=mutation,
        expected_head=head,
        descriptor=_descriptor(data),
        index=index,
        data_base64=base64.b64encode(data[index * CHUNK : (index + 1) * CHUNK]).decode(),
    )


@pytest.fixture
def http(tmp_path):
    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
    from tldw_Server_API.app.api.v1.endpoints import workspaces
    from tldw_Server_API.tests.Sync.test_sync_v2_endpoints import _build_service, _client_for_factory_service

    service = _build_service(tmp_path)
    service.register_device(
        user_id="101",
        display_name="phone",
        device_id="phone",
        client_type="chatbook",
        capabilities={"requested_domains": [], "supported_adapter_versions": {}},
    )
    db = CharactersRAGDB(tmp_path / "http.db", "101")
    try:
        db.workspace_store.upsert_workspace("real", "Research")
        with _client_for_factory_service(service) as client:
            client.app.include_router(workspaces.router, prefix="/api/v1/workspaces")
            client.app.dependency_overrides[get_chacha_db_for_user] = lambda: db
            client.app.dependency_overrides[workspaces.WORKSPACES_WRITE_RATE_LIMIT] = lambda: None
            client.app.dependency_overrides[workspaces.WORKSPACES_READ_RATE_LIMIT] = lambda: None
            yield client
    finally:
        db.close_all_connections()


def test_studio_file_routes_require_matching_consent_and_publish_a_verified_native_file(http):
    feature = "research_workspace_studio_files_v2"
    assert http.get(ROOT + "/capabilities").json()["compatibility_flags"].get(feature)
    result = http.post(
        ROOT + "/profile/bootstrap",
        json={
            "mode": "offline_sync",
            "device_id": "phone",
            "requested_domains": [],
            "client_instance": {feature: True},
        },
    )
    assert result.is_success, result.text
    binding = {"dataset_id": result.json()["active_dataset_id"], "device_id": "phone"}
    parent = ROOT + "/owned-workspaces"
    epoch = http.get(parent + "/readiness", params=binding).json()["owner_epoch"]
    scope = dict(binding, owner_epoch=epoch)
    assert http.post(parent + "/enable", json=scope).is_success
    (ws,) = http.post(parent + "/scan", json=scope).json()["items"]
    assert http.post(FILES + "/enable", json=scope).status_code == 403
    assert http.post(BASE + "/enable", json=scope).is_success
    assert not http.get(FILES + "/readiness", params=binding).json()["selected"]
    uid, nonce, data = str(uuid4()), str(uuid4()), _wav()
    part = _part(scope, uid, nonce, ws["id"], data)
    assert http.post(FILES + "/upload", json=part).status_code == 403
    assert http.post(FILES + "/enable", json=scope).is_success
    assert http.post(FILES + "/upload", json=dict(part, owner_epoch=str(uuid4()))).status_code == 412
    assert http.post(FILES + "/upload", json=dict(part, device_id="other")).status_code == 403
    assert http.post(FILES + "/upload", json=part).json() == {"ok": True}
    body = dict(scope, mutation_id=nonce, expected_head=None, record=_audio(ws["id"], data))
    response = http.put(FILES + "/items/" + uid, json=body)
    assert response.is_success, response.text
    query = dict(scope, id=uid, workspace_id=ws["id"], head=response.json()["head"], index=0)
    assert http.post(FILES + "/download", json=query).json() == {"data_base64": part["data_base64"]}
    assert http.post(FILES + "/download", json=dict(query, head="unobserved")).status_code == 409
    (saved,) = http.get(NATIVE).json()
    assert saved["version_metadata"]["studioFile"] == _descriptor(data)
    assert http.get(f"{NATIVE}/{saved['id']}/file?version=1").content == data


def test_native_file_updates_preserve_metadata_reject_wrong_owners_and_pin_versions(http):
    audio = _native(
        artifact_type="audio_overview", version_metadata={"annotation": "mine"}, source_lineage={"sources": []}
    )
    assert http.post(NATIVE, json=audio).is_success
    path = NATIVE + "/native/file"
    url = path + "?version=1&filename=Talk.wav"
    assert http.put(url, content=b"garbage").status_code == 422
    saved = http.put(url, content=_wav())
    assert saved.is_success, saved.text
    assert saved.json()["version"] == 2 and saved.json()["source_lineage"] == audio["source_lineage"]
    assert saved.json()["version_metadata"]["studioFile"] == _descriptor(_wav())
    assert saved.json()["version_metadata"]["annotation"] == "mine"
    assert http.put(url, content=_wav(30)).status_code == 409
    assert http.get(path + "?version=1").status_code == 409
    response = http.get(path + "?version=2")
    assert response.content == _wav() and response.headers["content-type"] == "audio/wav"
    assert "attachment" in response.headers["content-disposition"]
    assert response.headers["x-content-type-options"] == "nosniff"
    assert http.post(NATIVE, json=dict(audio, id="foreign", owner_id="202")).is_success
    assert http.put(NATIVE + "/foreign/file?version=1&filename=Talk.wav", content=_wav()).status_code == 404


def test_staging_is_bound_to_device_mutation_and_descriptor_before_any_publication(library):
    db, epoch, ws = library
    scope = {"dataset_id": "home", "device_id": "phone", "owner_epoch": epoch}
    uid, nonce, data = str(uuid4()), str(uuid4()), _wav(CHUNK)
    part = _part(scope, uid, nonce, ws, data)
    studio.selection(db, *DEVICE, enable_epoch=epoch)
    with pytest.raises(BookmarkSelectionError):
        studio.upload(db, **part)
    studio.selection(db, *DEVICE, enable_epoch=epoch, files=True)
    with pytest.raises(BookmarkConflict):
        studio.upload(db, **part, quota=CHUNK - 1)
    studio.upload(db, **part)
    studio.upload(db, **part)
    with pytest.raises(BookmarkConflict):
        studio.upload(db, **dict(part, data_base64=base64.b64encode(bytes(CHUNK)).decode()))
    args = (db, *DEVICE, epoch, uid, nonce, None)
    with pytest.raises(BookmarkConflict):
        studio.put(*args, _audio(ws, data), files=True)
    assert not db.workspace_store.list_workspace_artifacts("real")
    studio.upload(db, **_part(scope, uid, nonce, ws, data, index=1))
    with pytest.raises(BookmarkConflict):
        studio.put(*args, _audio(ws, _wav(CHUNK + 2)), files=True)
    parents.selection(db, "home", "other", enable_epoch=epoch)
    studio.selection(db, "home", "other", enable_epoch=epoch)
    studio.selection(db, "home", "other", enable_epoch=epoch, files=True)
    with pytest.raises(BookmarkConflict):
        studio.put(db, "home", "other", epoch, uid, nonce, None, _audio(ws, data), files=True)
    item = studio.put(*args, _audio(ws, data), files=True)
    studio.upload(db, **part)
    assert studio.put(*args, _audio(ws, data), files=True) == item
    params = dict(scope, workspace_id=ws, id=uid, head=item["head"], index=1)
    assert studio.download(db, **params) == data[CHUNK:]
    with pytest.raises(BookmarkConflict):
        studio.download(db, **dict(params, device_id="other"))
    with pytest.raises(BookmarkConflict):
        studio.download(db, **dict(params, workspace_id=str(uuid4())))
    assert len(db.workspace_store.list_workspace_artifacts("real")) == 1


def test_text_selection_cannot_see_or_remove_file_artifacts_even_after_hard_delete(library):
    db, epoch, ws = library
    args = (db, *DEVICE, epoch)
    store = db.workspace_store
    store.add_workspace_artifact("real", _native("text"))
    store.add_workspace_artifact("real", _native(artifact_type="audio_overview"))
    studio.selection(db, *DEVICE, enable_epoch=epoch)
    page = studio.scan(*args, None, 10)
    assert page["held"] == 0 and [item["record"] for item in page["items"]] == [_record(ws)]
    studio.selection(db, *DEVICE, enable_epoch=epoch, files=True)
    assert studio.scan(*args, None, 10, files=True)["held"] == 1
    studio.save_native_file(db, "real", "native", 1, "Talk.wav", _wav())
    items = studio.scan(*args, None, 10, files=True)["items"]
    (item,) = [item for item in items if item["record"]["v"] == 2]
    gone = {"v": 1, "workspace_id": ws, "deleted": True, "artifact": None}
    with pytest.raises(BookmarkConflict):
        studio.put(*args, item["id"], str(uuid4()), item["head"], gone)
    with pytest.raises(BookmarkConflict):
        studio.ancestry(*args, item["id"], item["head"], item["head"])
    deleted = studio.put(*args, item["id"], str(uuid4()), item["head"], dict(gone, v=2), files=True)
    assert deleted["record"] == dict(gone, v=2)
    assert studio.scan(*args, None, 10) == page
    store.delete_workspace_artifact("real", "native")
    assert studio.scan(*args, None, 10) == page
    assert dict(gone, v=2) in [i["record"] for i in studio.scan(*args, None, 10, files=True)["items"]]


def test_generated_original_is_pinned_for_chunks_only_while_the_native_revision_is_current(library, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import research_studio_projection as projection

    db, epoch, workspace = library
    db.workspace_store.add_workspace_artifact("real", _native(artifact_type="audio_overview"))
    studio.selection(db, *DEVICE, enable_epoch=epoch)
    studio.selection(db, *DEVICE, enable_epoch=epoch, files=True)
    original = _wav(CHUNK)
    monkeypatch.setattr(projection, "native_file", lambda *_: (_descriptor(original), original))
    (saved,) = studio.scan(db, *DEVICE, epoch, None, 10, files=True)["items"]
    monkeypatch.setattr(projection, "native_file", lambda *_: None)
    query = {
        "dataset_id": "home",
        "device_id": "phone",
        "owner_epoch": epoch,
        "workspace_id": workspace,
        "id": saved["id"],
        "head": saved["head"],
    }
    assert studio.download(db, **query, index=1) == original[CHUNK:]
    assert studio.download(db, **query, index=0) == original[:CHUNK]
    db.workspace_store.update_workspace_artifact("real", "native", {"title": "Edit"}, expected_version=1)
    with pytest.raises(BookmarkConflict):
        studio.download(db, **query, index=0)


def test_wrong_digest_expiry_and_stale_downloads_never_replace_a_saved_file(library):
    db, epoch, ws = library
    studio.selection(db, *DEVICE, enable_epoch=epoch)
    studio.selection(db, *DEVICE, enable_epoch=epoch, files=True)
    db.workspace_store.add_workspace_artifact("real", _native(artifact_type="audio_overview"))
    studio.save_native_file(db, "real", "native", 1, "Talk.wav", _wav())
    (item,) = studio.scan(db, *DEVICE, epoch, None, 10, files=True)["items"]
    scope = {"dataset_id": "home", "device_id": "phone", "owner_epoch": epoch}
    uid, nonce, data = item["id"], str(uuid4()), _wav(84)
    upload = _part(scope, uid, nonce, ws, data, head=item["head"])
    query = dict(scope, id=uid, workspace_id=ws, head=item["head"], index=0)
    write = (db, *DEVICE, epoch, uid, nonce, item["head"], _audio(ws, data))
    with pytest.raises(BookmarkConflict):
        studio.upload(db, **dict(upload, expected_head=None))
    corrupted = dict(upload, data_base64=base64.b64encode(data[:-1] + b"X").decode())
    studio.upload(db, **corrupted)
    with pytest.raises(BookmarkConflict):
        studio.put(*write, files=True)
    assert studio.download(db, **query) == _wav()
    with db.transaction() as conn:
        conn.execute("UPDATE research_studio_chunks SET expires_at=0 WHERE mutation_id=?", (nonce,))
    with pytest.raises(BookmarkConflict):
        studio.put(*write, files=True)
    studio.upload(db, **upload)
    saved = studio.put(*write, files=True)
    with pytest.raises(BookmarkConflict):
        studio.download(db, **query)
    assert studio.download(db, **dict(query, head=saved["head"])) == data
    assert studio.read_native_file(db, "real", "native", 3)[1] == data
    with pytest.raises(BookmarkConflict):
        studio.upload(db, **corrupted)
    with db.transaction() as conn:
        conn.execute(
            "UPDATE research_studio_files SET data=? WHERE sha256=?", (bytes(len(data)), upload["descriptor"]["sha256"])
        )
    with pytest.raises(BookmarkConflict):
        studio.download(db, **dict(query, head=saved["head"]))
    assert studio.scan(db, *DEVICE, epoch, None, 10, files=True)["held"] == 1


def test_v99_upgrade_and_file_receipt_rollback_survive_restart_and_detect_drift(tmp_path, monkeypatch):
    import sqlite3

    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError

    path = tmp_path / "upgrade.db"
    with monkeypatch.context() as patch:
        patch.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 99)
        old = CharactersRAGDB(path, "101")
        try:
            old.workspace_store.upsert_workspace("real", "Research")
            epoch = parents.selection(old, *DEVICE)["owner_epoch"]
            parents.selection(old, *DEVICE, enable_epoch=epoch)
            (workspace,) = parents.scan(old, *DEVICE, epoch, None, 10)["items"]
            studio.selection(old, *DEVICE, enable_epoch=epoch)
            # A text-only v99 scan reserved unsupported rows before holding
            # them. Hard deletion clears the native ID and leaves no kind.
            old.workspace_store.add_workspace_artifact("real", _native(artifact_type="audio_overview"))
            with old.transaction() as conn:
                conn.execute(
                    """INSERT INTO research_studio_items(owner_id,portable_id,portable_workspace,native_workspace,native_id)
                       VALUES(?,?,?,?,?)""",
                    ("101", str(uuid4()), workspace["id"], "real", "native"),
                )
            old.workspace_store.delete_workspace_artifact("real", "native")
        finally:
            old.close_all_connections()
    db = CharactersRAGDB(path, "101")
    try:
        assert not studio.scan(db, *DEVICE, epoch, None, 10)["items"]
        assert not studio.selection(db, *DEVICE, files=True)["selected"]
        studio.selection(db, *DEVICE, enable_epoch=epoch, files=True)
        scope = {"dataset_id": "home", "device_id": "phone", "owner_epoch": epoch}
        uid, nonce, ws = str(uuid4()), str(uuid4()), workspace["id"]
        part = _part(scope, uid, nonce, ws, _wav())
        studio.upload(db, **part)
        args = (*DEVICE, epoch, uid, nonce, None, _audio(ws, _wav()))
        with db.transaction() as conn:
            conn.execute("""CREATE TRIGGER fail_transfer BEFORE INSERT ON research_studio_transfers
                            BEGIN SELECT RAISE(ABORT,'failed transfer'); END""")
        with pytest.raises(sqlite3.IntegrityError, match="failed transfer"):
            studio.put(db, *args, files=True)
        with db.transaction() as conn:
            assert not conn.execute("SELECT 1 FROM research_studio_files").fetchone()
            assert not conn.execute("SELECT 1 FROM research_studio_receipts").fetchone()
            conn.execute("DROP TRIGGER fail_transfer")
        assert not db.workspace_store.list_workspace_artifacts("real")
    finally:
        db.close_all_connections()
    reopened = CharactersRAGDB(path, "101")
    try:
        receipt = studio.put(reopened, *args, files=True)
        studio.upload(reopened, **part)
        assert studio.put(reopened, *args, files=True) == receipt
        (saved,) = reopened.workspace_store.list_workspace_artifacts("real")
        assert studio.read_native_file(reopened, "real", saved["id"], 1)[1] == _wav()
        with reopened.transaction() as conn:
            assert not conn.execute("PRAGMA foreign_key_check").fetchall()
            assert not conn.execute("SELECT 1 FROM research_studio_chunks").fetchone()
            conn.execute("DROP TABLE research_studio_chunks")
    finally:
        reopened.close_all_connections()
    with pytest.raises(CharactersRAGDBError):
        CharactersRAGDB(path, "101")


def test_postgres_runtime_cannot_read_other_owners_files_or_staging(request):
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    backend = request.getfixturevalue("migrated_runtime").backend
    with scoped_context(user_id=101, org_ids=[], team_ids=[], is_admin=False):
        db = CharactersRAGDB(":memory:", "101", backend=backend)
        try:
            db.workspace_store.upsert_workspace("real", "Research")
            epoch = parents.selection(db, *DEVICE)["owner_epoch"]
            parents.selection(db, *DEVICE, enable_epoch=epoch)
            (workspace,) = parents.scan(db, *DEVICE, epoch, None, 10)["items"]
            studio.selection(db, *DEVICE, enable_epoch=epoch)
            studio.selection(db, *DEVICE, enable_epoch=epoch, files=True)
            uid, nonce, ws = str(uuid4()), str(uuid4()), workspace["id"]
            scope = {"dataset_id": "home", "device_id": "phone", "owner_epoch": epoch}
            studio.upload(db, **_part(scope, uid, nonce, ws, _wav()))
            studio.put(db, *DEVICE, epoch, uid, nonce, None, _audio(ws, _wav()), files=True)
            studio.upload(db, **_part(scope, str(uuid4()), str(uuid4()), ws, _wav()))
            (saved,) = db.workspace_store.list_workspace_artifacts("real")
        finally:
            db.close_connection()
    with scoped_context(user_id=202, org_ids=[], team_ids=[], is_admin=False):
        other = CharactersRAGDB(":memory:", "202", backend=backend)
        try:
            with other.transaction() as conn:
                assert not conn.execute("SELECT 1 FROM research_studio_files").fetchone()
                assert not conn.execute("SELECT 1 FROM research_studio_chunks").fetchone()
                assert not conn.execute("SELECT 1 FROM research_studio_file_items").fetchone()
                assert not conn.execute("SELECT 1 FROM research_studio_file_devices").fetchone()
                assert not conn.execute("SELECT 1 FROM research_studio_transfers").fetchone()
            with pytest.raises(BookmarkSelectionError):
                studio.read_native_file(other, "real", saved["id"], 1)
        finally:
            other.close_all_connections()


def test_generic_metadata_edits_keep_the_verified_original_and_cannot_retarget_a_descriptor(http):
    audio = _native(artifact_type="audio_overview")
    assert http.post(NATIVE, json=audio).is_success
    path = NATIVE + "/native"
    assert http.put(path + "/file?version=1&filename=Talk.wav", content=_wav()).is_success
    edit = {"version": 2, "version_metadata": {"label": "review"}}
    updated = http.put(path, json=edit)
    assert updated.is_success, updated.text
    assert http.get(path + "/file?version=3").content == _wav()
    assert updated.json()["version_metadata"]["label"] == "review"
    retarget = {"version": 3, "version_metadata": {"studioFile": _descriptor(_wav(36))}}
    assert http.put(path, json=retarget).status_code == 422
    assert http.get(path + "/file?version=3").content == _wav()
    forged = dict(audio, id="copy", version_metadata={"studioFile": _descriptor(_wav())})
    assert http.post(NATIVE, json=forged).status_code == 422


def test_reused_artifact_id_during_scan_never_exposes_replacement_as_the_old_item(library, monkeypatch):
    db, epoch, _ = library
    store = db.workspace_store
    store.add_workspace_artifact("real", _native(artifact_type="audio_overview"))
    studio.save_native_file(db, "real", "native", 1, "Talk.wav", _wav())
    studio.selection(db, *DEVICE, enable_epoch=epoch)
    studio.selection(db, *DEVICE, enable_epoch=epoch, files=True)
    (first,) = studio.scan(db, *DEVICE, epoch, None, 10, files=True)["items"]

    # Recreate the artifact after the page's mappings are loaded and before
    # the exchange locks its native row. These are independent native edits.
    original = parents._workspace

    def replace_before_lock(*args):
        store.delete_workspace_artifact("real", "native")
        store.add_workspace_artifact("real", _native(artifact_type="audio_overview", title="Replacement"))
        studio.save_native_file(db, "real", "native", 1, "Talk.wav", _wav(100))
        return original(*args)

    with monkeypatch.context() as patch:
        patch.setattr(parents, "_workspace", replace_before_lock)
        page = studio.scan(db, *DEVICE, epoch, None, 10, files=True)
    assert page["held"] == 1 and not page["items"]
    old, replacement = studio.scan(db, *DEVICE, epoch, None, 10, files=True)["items"]
    assert old["id"] == first["id"] and old["record"]["deleted"]
    assert replacement["id"] != old["id"] and replacement["record"]["artifact"]["title"] == "Replacement"
