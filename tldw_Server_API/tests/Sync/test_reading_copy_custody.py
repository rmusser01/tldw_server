"""Explicit archive ownership and custody through the ordinary Reading List."""

import hashlib
import json
from dataclasses import replace
from uuid import uuid4

import pytest

from tldw_Server_API.tests.Sync.test_reading_bookmark_exchange import (
    PRODUCT,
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
from tldw_Server_API.tests.Sync.test_reading_content_exchange import CONTENT, ROOT, scan, select_content, write


def test_manual_archive_is_the_kept_copy_and_default_archives_stay_private(native_home, monkeypatch):
    client, db, _ = native_home
    monkeypatch.setenv("READING_ARCHIVE_ON_SAVE_DEFAULT", "1")
    item = _save(client, "keep")
    default = client.get(f"{PRODUCT}/items/{item['id']}").json()
    assert default["has_archive_copy"]
    archive = client.post(f"{PRODUCT}/items/{item['id']}/archive", json={"format": "md"})
    assert archive.status_code == 200, archive.text
    saved = client.get(f"{PRODUCT}/items/{item['id']}").json()
    assert saved["metadata"]["archive_output_id"] == archive.json()["output_id"]

    from tldw_Server_API.app.core.Collections import reading_copy_custody as custody

    other = _save(client, "default-only")
    with db.transaction() as conn:
        assert custody.native_copy(db, conn, other["id"]) is None
        assert list(custody.native_copies(db, conn)) == [
            (str(item["id"]), item["id"], custody.native_copy(db, conn, item["id"]))
        ]
        archived = custody.native_copy(db, conn, item["id"])
        with custody.open_copy(db, conn, item["id"], archived) as stream:
            body = stream.read()
        assert archived == {
            "size": len(body),
            "digest": "sha256:" + hashlib.sha256(body).hexdigest(),
            "media_type": "text/markdown",
        }
        assert b"private offline bytes keep" in body
        incoming = {
            "media_type": "application/octet-stream",
            "size": 3,
            "digest": "sha256:" + hashlib.sha256(b"new").hexdigest(),
        }
        custody.expect_copy(db, conn, item["id"], incoming)
        assert custody.native_copy(db, conn, item["id"]) == incoming
    assert json.loads(db.get_content_item(item["id"]).metadata_json)["archive_output_id"] == archive.json()["output_id"]

    # The expected new digest cannot authorize a read of the previous native archive.
    with db.transaction() as conn, pytest.raises(custody.CopyUnavailable):
        with custody.open_copy(db, conn, item["id"], incoming):
            pytest.fail("Unverified bytes were returned")

    # A fresh local archive wins over a pending transfer, including ones with the same file size.
    latest = client.post(f"{PRODUCT}/items/{item['id']}/archive", json={"format": "html"})
    assert latest.status_code == 200, latest.text
    with db.transaction() as conn:
        assert custody.native_copy(db, conn, item["id"])["media_type"] == "text/html"


def test_scoped_archive_transfer_rejects_bad_bytes_and_replays_through_native_reader(native_home, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import sync
    from tldw_Server_API.app.core.Collections import reading_service
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    client, db, binding = native_home
    item = _save(client, "binary-copy")
    scope = select_content(client, binding)
    [parent] = client.post(f"{ROOT}/scan", json=binding).json()["items"]
    uid = str(uuid4())
    payload = b"\x00new\xff\r\n"
    record = {
        "v": 1,
        "kind": "kept_copy",
        "bookmark": parent["id"],
        "media_type": "application/octet-stream",
        "size": len(payload),
        "digest": "sha256:" + hashlib.sha256(payload).hexdigest(),
    }
    ack = write(client, scope, uid, record)
    assert ack.status_code == 200, ack.text
    params = {**scope, "head": ack.json()["head"]}
    route = f"{CONTENT}/items/{uid}/bytes"
    assert client.get(route, params=params).status_code == 409
    assert client.put(route, params={**params, "device_id": "unenrolled"}, content=payload).status_code == 403
    assert client.put(route, params={**params, "owner_epoch": str(uuid4())}, content=payload).status_code == 412
    assert client.put(route, params=params, content=b"x" * len(payload)).status_code == 422
    assert client.put(route, params=params, content=payload[:-1]).status_code == 422
    monkeypatch.setattr(reading_service, "READING_ARCHIVE_MAX_BYTES", len(payload) - 1)
    assert client.put(route, params=params, content=payload).status_code == 413
    assert db.list_output_artifacts(type_="reading_archive")[1] == 0
    monkeypatch.setattr(reading_service, "READING_ARCHIVE_MAX_BYTES", len(payload))
    service = client.app.dependency_overrides[sync.get_sync_v2_service]()
    with monkeypatch.context() as limit:
        limit.setattr(service, "settings", replace(service.settings, user_blob_quota_bytes=len(payload) - 1))
        assert client.put(route, params=params, content=payload).status_code == 413
    for _ in range(2):
        transferred = client.put(route, params=params, content=payload)
        assert transferred.status_code == 200, transferred.text
        assert client.get(route, params=params).content == payload
    assert db.list_output_artifacts(type_="reading_archive")[1] == 1
    metadata = client.get(f"{PRODUCT}/items/{item['id']}").json()["metadata"]
    output = db.get_output_artifact(metadata["archive_output_id"])
    path = DatabasePaths.get_user_outputs_dir(int(db.user_id)) / output.storage_path
    assert path.read_bytes() == payload

    # A conditional replacement retains the native file throughout refusal and retry.
    empty = {**record, "size": 0, "digest": "sha256:" + hashlib.sha256(b"").hexdigest()}
    ack = write(client, scope, uid, empty, expected=params["head"])
    assert ack.status_code == 200, ack.text
    newer = {**scope, "head": ack.json()["head"]}
    assert client.put(route, params=params, content=payload).status_code == 409
    assert client.put(route, params=newer, content=b"x").status_code == 422
    assert path.read_bytes() == payload
    assert client.put(route, params=newer, content=b"").status_code == 200
    assert client.get(route, params=newer).content == b""
    assert [entry["record"] for entry in scan(client, binding)["items"]] == [empty]

    repaired_metadata = client.get(f"{PRODUCT}/items/{item['id']}").json()["metadata"]
    missing = db.get_output_artifact(repaired_metadata["archive_output_id"])
    (path.parent / missing.storage_path).unlink()
    assert client.get(route, params=newer).status_code == 409
    assert client.put(route, params=newer, content=b"").status_code == 200
    assert client.get(route, params=newer).status_code == 200


def test_legacy_explicit_copy_is_hashed_once_and_malformed_native_metadata_stays_private(native_home):
    from tldw_Server_API.app.core.Collections import reading_copy_custody as custody

    client, db, _ = native_home
    item = _save(client, "legacy-explicit")
    archive = client.post(f"{PRODUCT}/items/{item['id']}/archive", json={"format": "md"}).json()
    output = db.get_output_artifact(archive["output_id"])
    legacy = json.loads(output.metadata_json)
    legacy.pop("archive_identity", None)
    db.update_output_artifact_metadata(output.id, metadata_json=json.dumps(legacy))
    other = _save(client, "malformed-metadata")
    db.update_content_item(other["id"], metadata={"pending_kept_archive": {}})
    with db.transaction() as conn:
        [(_key, native, fields)] = custody.native_copies(db, conn)
        assert native == item["id"]
    assert json.loads(db.get_output_artifact(output.id).metadata_json)["archive_identity"] == fields


def test_an_archive_worker_cannot_select_an_output_for_a_reused_native_item(native_home):
    client, db, _ = native_home
    first = db.get_content_item(_save(client, "first-incarnation")["id"])
    db.delete_content_item(first.id)
    replacement = _save(client, "replacement-incarnation")["id"]
    with pytest.raises(KeyError):
        db.update_content_item(replacement, metadata={"archive_output_id": 123}, expected_item=first)
    assert "archive_output_id" not in json.loads(db.get_content_item(replacement).metadata_json)


def test_owner_selects_exact_prior_archive_without_creating_or_extending_an_output(native_home, monkeypatch):
    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
    from tldw_Server_API.app.api.v1.endpoints import outputs
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    client, db, binding = native_home
    client.app.include_router(outputs.router, prefix="/api/v1")
    item = _save(client, "populated")
    original = b"# first edition\r\n\r\nA prior review: e\xcc\x81.\r\n"
    root = DatabasePaths.get_user_outputs_dir(int(db.user_id))
    original_name = f"reading_archive_{item['id']}_first_20260510.md"
    (root / original_name).write_bytes(original)
    original_inode = (root / original_name).stat().st_ino
    legacy_metadata = {
        "item_id": item["id"],
        "url": item["url"],
        "canonical_url": item["canonical_url"],
        "source": "text",
        "format": "md",
        "title": "First edition",
    }
    output = db.create_output_artifact(
        type_="reading_archive",
        title="First edition",
        format_="md",
        storage_path=original_name,
        metadata_json=json.dumps(legacy_metadata),
        retention_until="2099-05-03",
    )
    independent_name = f"reading_archive_{item['id']}_second_20260511.md"
    (root / independent_name).write_bytes(b"independent second edition")
    other = db.create_output_artifact(
        type_="reading_archive",
        title="Second edition",
        format_="md",
        storage_path=independent_name,
        metadata_json=json.dumps({**legacy_metadata, "url": "https://example.test/unrelated"}),
    )
    scope = select_content(client, binding)
    assert scan(client, binding)["items"] == []
    action = f"{PRODUCT}/items/{item['id']}/archive/select"
    body = {"output_id": output.id, "expected_item_created_at": item["created_at"]}
    with monkeypatch.context() as auth:
        auth.setitem(client.app.dependency_overrides, get_request_user, lambda: User(id=2, username="other"))
        assert client.post(action, json=body).status_code == 403
    assert client.post(action, json={**body, "expected_item_created_at": "2000-01-01"}).status_code == 409
    assert client.post(action, json={**body, "output_id": other.id}).status_code == 409
    assert scan(client, binding)["items"] == []
    response = client.post(action, json=body)
    assert response.status_code == 200, response.text
    assert response.json() == {
        "output_id": output.id,
        "download_url": f"/api/v1/outputs/{output.id}/download",
        "media_type": "text/markdown",
        "size": len(original),
        "digest": "sha256:" + hashlib.sha256(original).hexdigest(),
    }
    assert client.get(response.json()["download_url"]).content == original
    assert (root / original_name).stat().st_ino == original_inode
    assert client.get(f"/api/v1/outputs/{other.id}/download").content == b"independent second edition"
    [selected] = scan(client, binding)["items"]
    assert (
        client.get(f"{CONTENT}/items/{selected['id']}/bytes", params={**scope, "head": selected["head"]}).content
        == original
    )
    assert db.list_output_artifacts(type_="reading_archive")[1] == 2
    invalid = {key: response.json()[key] for key in ("size", "digest", "media_type")}
    db.update_output_artifact_metadata(
        other.id, metadata_json=json.dumps({**legacy_metadata, "archive_identity": invalid})
    )
    assert client.post(action, json={**body, "output_id": other.id}).status_code == 409
    assert client.get(f"{PRODUCT}/items/{item['id']}").json()["metadata"]["archive_output_id"] == output.id
    with db.transaction() as conn:
        assert db.backend.execute(
            "SELECT retention_until FROM outputs WHERE user_id=? AND id=?", (db.user_id, output.id), connection=conn
        ).scalar.startswith("2099-05-03")
        db.backend.execute(
            "UPDATE outputs SET created_at=? WHERE user_id=? AND id=?",
            ("1900-01-01", db.user_id, output.id),
            connection=conn,
        )
    assert client.post(action, json=body).status_code == 409
