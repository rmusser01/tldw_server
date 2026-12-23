"""Workspace-only device consent, original custody and conditional history commits."""

import base64
import io
from uuid import uuid4

import pytest
from PIL import Image

from tldw_Server_API.app.core.Collections.reading_bookmark_exchange import BookmarkConflict, BookmarkSelectionError
from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as parents
from tldw_Server_API.app.core.DB_Management import research_chat_exchange as chat
from tldw_Server_API.app.core.DB_Management.chacha.chat_files import read_files
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Sync_Contracts.chat_files import descriptors
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import migrated_runtime  # noqa: F401 -- Register the imported fixture for pytest discovery.
from tldw_Server_API.tests.Sync.test_research_chat_exchange import DEVICE, _record, _uid
from tldw_Server_API.tests.Sync.test_research_chat_exchange import library as library

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]


def _files():
    png = io.BytesIO()
    Image.new("RGB", (3, 2), "navy").save(png, "PNG")
    return [
        {"mime_type": "application/octet-stream", "display_name": "first.bin", "data": b"x" * 262144 + b"tail"},
        {"mime_type": "image/png", "display_name": "map.png", "data": png.getvalue()},
        {"mime_type": "text/plain", "display_name": "blank.txt", "data": b""},
    ]


def _transfer(workspace, epoch, files):
    from tldw_Server_API.app.core.Sync_Contracts.research_chat import attachment_scope

    record = _record(workspace)
    record["v"] = 2
    message = record["messages"][0]
    message["content"] = ""
    message["attachments"] = descriptors(attachment_scope(workspace, record["id"]), message["id"], files)
    mutation = str(uuid4())
    scope = {
        "dataset_id": DEVICE[0],
        "device_id": DEVICE[1],
        "owner_epoch": epoch,
        "workspace_id": workspace,
        "conversation_id": record["id"],
        "message_id": message["id"],
    }
    chunks = []
    for pos, (source, descriptor) in enumerate(zip(files, message["attachments"], strict=True)):
        data = source["data"]
        for index, offset in enumerate(range(0, max(1, len(data)), 262144)):
            chunks.append(
                dict(
                    **scope,
                    descriptor=descriptor,
                    mutation_id=mutation,
                    expected_head=None,
                    position=pos,
                    index=index,
                    data_base64=base64.b64encode(data[offset : offset + 262144]).decode(),
                )
            )
    return (*DEVICE, epoch, _uid(record["id"]), mutation, None, record), scope, chunks


def test_separate_consent_and_originals_transaction(library):
    db, epoch, workspace = library
    with pytest.raises(BookmarkSelectionError):
        chat.selection(db, *DEVICE, enable_epoch=epoch, details=True)
    chat.selection(db, *DEVICE, enable_epoch=epoch)
    assert not chat.selection(db, *DEVICE, details=True)["selected"]
    files = _files()
    args, scope, chunks = _transfer(workspace, epoch, files)
    with pytest.raises(BookmarkSelectionError):
        chat.upload(db, **chunks[0])
    chat.selection(db, *DEVICE, enable_epoch=epoch, details=True)
    with pytest.raises(ValueError):
        chat.put(db, *args)
    for chunk in chunks[:-1]:
        chat.upload(db, **chunk)
        chat.upload(db, **chunk)
    with pytest.raises(BookmarkConflict):
        chat.put(db, *args, details=True)
    assert db.get_conversation_by_id(scope["conversation_id"]) is None
    chat.upload(db, **chunks[-1])
    result = chat.put(db, *args, details=True)
    assert chat.scan(db, *DEVICE, epoch, None, 10)["held"] == 1
    assert chat.scan(db, *DEVICE, epoch, None, 10, details=True)["items"][0]["record"] == args[-1]
    with db.transaction() as conn:
        assert read_files(conn, scope["message_id"]) == files
        assert conn.execute("SELECT count(*) AS n FROM research_chat_chunks").fetchone()["n"] == 0
        chat.require_message(db, conn, *DEVICE, "real", scope["message_id"])
    assert db.get_message_by_id(scope["message_id"])["image_data"] == files[1]["data"]
    down = dict(**scope, head=result["head"], position=0, index=1)
    assert chat.download(db, **down) == b"tail"
    with pytest.raises(BookmarkConflict):
        chat.download(db, **{**down, "workspace_id": str(uuid4())})
    parents.selection(db, "home", "other", enable_epoch=epoch)
    chat.selection(db, "home", "other", enable_epoch=epoch)
    with pytest.raises(BookmarkSelectionError):
        chat.download(db, **{**down, "device_id": "other"})
    with pytest.raises(BookmarkConflict), db.transaction() as conn:
        chat.require_message(db, conn, "home", "other", "real", scope["message_id"])
    chat.selection(db, "home", "other", enable_epoch=epoch, details=True)
    with pytest.raises(BookmarkConflict):
        chat.download(db, **{**down, "device_id": "other"})
    db.update_message(scope["message_id"], {"content": "newer"}, 1)
    with pytest.raises(BookmarkConflict):
        chat.download(db, **down)
    for chunk in chunks:
        chat.upload(db, **chunk)
    with pytest.raises(ValueError):
        chat.upload(db, **{**chunks[0], "position": 1})
    with pytest.raises(BookmarkConflict):
        wrong_args, _, wrong_chunks = _transfer(workspace, epoch, files)
        assert wrong_args[-1]["id"] != scope["conversation_id"]
        chat.upload(db, **{**wrong_chunks[0], "mutation_id": chunks[0]["mutation_id"]})
    assert chat.put(db, *args, details=True) == result
    with db.transaction() as conn:
        assert conn.execute("SELECT count(*) AS n FROM research_chat_chunks").fetchone()["n"] == 0
    assert db.get_message_by_id(scope["message_id"])["content"] == "newer"


def test_corruption_and_parent_mismatch_never_commit(library):
    db, epoch, workspace = library
    chat.selection(db, *DEVICE, enable_epoch=epoch)
    chat.selection(db, *DEVICE, enable_epoch=epoch, details=True)
    args, scope, chunks = _transfer(workspace, epoch, _files())
    for change in ({"index": 2}, {"position": 1}, {"message_id": str(uuid4())}, {"data_base64": "!!!"}):
        with pytest.raises(ValueError):
            chat.upload(db, **{**chunks[0], **change})
    for chunk in chunks:
        chat.upload(db, **chunk)
    with db.transaction() as conn:
        conn.execute("UPDATE research_chat_chunks SET data=? WHERE chunk_index=1", (b"oops",))
    with pytest.raises(BookmarkConflict):
        chat.put(db, *args, details=True)
    assert db.get_conversation_by_id(scope["conversation_id"]) is None


def test_native_binary_and_interrupted_staging_survive_restart(tmp_path):
    path = tmp_path / "restart.db"
    db = CharactersRAGDB(path, "101")
    try:
        db.workspace_store.upsert_workspace("real", "Research")
        epoch = parents.selection(db, *DEVICE)["owner_epoch"]
        parents.selection(db, *DEVICE, enable_epoch=epoch)
        (parent,) = parents.scan(db, *DEVICE, epoch, None, 10)["items"]
        chat.selection(db, *DEVICE, enable_epoch=epoch)
        chat.selection(db, *DEVICE, enable_epoch=epoch, details=True)
        files = _files()
        args, scope, chunks = _transfer(parent["id"], epoch, files)
        chat.upload(db, **chunks[0])
        cid = db.add_conversation({"scope_type": "workspace", "workspace_id": "real", "title": "Native"})
        mid = db.add_message({"conversation_id": cid, "sender": "user", "content": "", "original_files": files})
    finally:
        db.close_all_connections()
    db = CharactersRAGDB(path, "101")
    try:
        (item,) = chat.scan(db, *DEVICE, epoch, None, 10, details=True)["items"]
        assert item["record"]["v"] == 2
        assert (
            chat.download(
                db, **{**scope, "conversation_id": cid, "message_id": mid}, position=1, head=item["head"], index=0
            )
            == files[1]["data"]
        )
        for chunk in chunks[1:]:
            chat.upload(db, **chunk)
        chat.put(db, *args, details=True)
        db.soft_delete_message(mid, 1)
        items = chat.scan(db, *DEVICE, epoch, None, 10, details=True)["items"]
        (gone,) = [i["record"] for i in items if i["record"]["id"] == cid]
        assert gone["v"] == 1
        assert "attachments" not in gone["messages"][0]
    finally:
        db.close_all_connections()


def test_recorded_calls_round_trip_and_hold_unknown_authority(library):
    db, epoch, workspace = library
    chat.selection(db, *DEVICE, enable_epoch=epoch)
    chat.selection(db, *DEVICE, enable_epoch=epoch, details=True)
    cid = db.add_conversation({"scope_type": "workspace", "workspace_id": "real", "title": "Native"})
    mid = db.add_message({"conversation_id": cid, "sender": "assistant", "content": "Four."})
    calls = [{"id": "a", "type": "function", "function": {"name": "add", "arguments": '{"x":2,"y":2}'}}]
    results = {"a": {"answer": 4}}
    local = {"sender_role": "assistant", "generation_status": "complete", "provider": "local"}
    assert db.add_message_metadata(mid, calls, {**local, "tool_results": results})
    assert chat.scan(db, *DEVICE, epoch, None, 10)["held"] == 1
    (item,) = chat.scan(db, *DEVICE, epoch, None, 10, details=True)["items"]
    (message,) = item["record"]["messages"]
    assert message["tools"] == {"calls": calls, "results": results}
    assert not message.keys() & local.keys()
    changed = {"a": {"answer": "four"}}
    message["tools"]["results"] = changed
    chat.put(db, *DEVICE, epoch, item["id"], str(uuid4()), item["head"], item["record"], details=True)
    assert db.get_message_metadata(mid)["extra"] == {**local, "tool_results": changed}
    assert db.add_message_metadata(mid, calls, {"tool_results": results, "private_continuation": "do not send"})
    assert chat.scan(db, *DEVICE, epoch, None, 10, details=True)["held"] == 1
    incoming = _record(workspace)
    incoming.update(v=2)
    reply = incoming["messages"][1]
    reply["tools"] = {"calls": calls, "results": results}
    chat.put(db, *DEVICE, epoch, _uid(incoming["id"]), str(uuid4()), None, incoming, details=True)
    native = db.get_message_metadata(reply["id"])
    assert native["tool_calls"] == calls and native["extra"] == {"tool_results": results}


def test_scoped_routes_need_no_global_chat_or_blob_enrollment(tmp_path):
    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
    from tldw_Server_API.tests.Sync.test_sync_v2_endpoints import _build_service, _client_for_factory_service

    root = "/api/v1/sync"
    route = root + "/research-workspace-chat-details"
    service = _build_service(tmp_path)
    service.register_device(
        user_id="101",
        display_name="phone",
        device_id="phone",
        client_type="chatbook",
        capabilities={"requested_domains": [], "supported_adapter_versions": {}},
    )
    db = CharactersRAGDB(tmp_path / "owner.db", "101")
    try:
        db.workspace_store.upsert_workspace("real", "Research")
        with _client_for_factory_service(service) as client:
            client.app.dependency_overrides[get_chacha_db_for_user] = lambda: db
            feature = "research_workspace_chat_details_v2"
            caps = client.get(root + "/capabilities").json()
            assert caps["compatibility_flags"][feature] and not caps["blob_transfer"]["supported"]
            response = client.post(
                root + "/profile/bootstrap",
                json={
                    "mode": "offline_sync",
                    "device_id": "phone",
                    "requested_domains": [],
                    "client_instance": {feature: True},
                },
            )
            assert response.status_code == 200, response.text
            dataset = response.json()["active_dataset_id"]
            binding = {"dataset_id": dataset, "device_id": "phone"}
            parent = root + "/owned-workspaces"
            epoch = client.get(parent + "/readiness", params=binding).json()["owner_epoch"]
            selection = {**binding, "owner_epoch": epoch}
            assert client.post(parent + "/enable", json=selection).is_success
            uid = client.post(parent + "/scan", json=selection).json()["items"][0]["id"]
            assert client.post(route + "/enable", json=selection).status_code == 403
            assert client.post(root + "/research-workspace-chat/enable", json=selection).is_success
            args, scope, chunks = _transfer(uid, epoch, [_files()[1]])
            upload = {**chunks[0], **binding}
            assert client.post(route + "/upload", json=upload).status_code == 403
            assert client.post(route + "/enable", json=selection).is_success
            assert client.post(route + "/upload", json={**upload, "device_id": "other"}).status_code == 403
            assert client.post(route + "/upload", json=upload).json() == {"ok": True}
            put = {**selection, "mutation_id": args[-3], "expected_head": None, "record": args[-1]}
            response = client.put(route + "/items/" + args[-4], json=put)
            assert response.status_code == 200, response.text
            download = {**scope, **binding, "head": response.json()["head"], "position": 0, "index": 0}
            assert client.post(route + "/download", json=download).json() == {"data_base64": upload["data_base64"]}
            assert client.post(route + "/download", json={**download, "owner_epoch": str(uuid4())}).status_code == 412
            assert not set(service.store.get_dataset(dataset).domains) & {"chat.message", "chat.conversation"}
    finally:
        db.close_all_connections()


def test_replacement_requires_current_parent_and_an_unexpired_complete_upload(library):
    from tldw_Server_API.app.core.Sync_Contracts.research_chat import attachment_scope

    db, epoch, workspace = library
    chat.selection(db, *DEVICE, enable_epoch=epoch)
    chat.selection(db, *DEVICE, enable_epoch=epoch, details=True)
    args, scope, chunks = _transfer(workspace, epoch, [_files()[1]])
    chat.upload(db, **chunks[0])
    first = chat.put(db, *args, details=True)
    changed = [{"data": b"abc", "display_name": "copy.bin", "mime_type": "application/octet-stream"}]
    cid, mid = scope["conversation_id"], scope["message_id"]
    replacement = descriptors(attachment_scope(workspace, cid), mid, changed)
    mutation = str(uuid4())
    upload = {
        **scope,
        "descriptor": replacement[0],
        "position": 0,
        "index": 0,
        "mutation_id": mutation,
        "expected_head": first["head"],
        "data_base64": "YWJj",
    }
    with pytest.raises(BookmarkConflict):
        chat.upload(db, **{**upload, "expected_head": None})
    with pytest.raises(BookmarkConflict):
        chat.upload(db, **upload, quota=2)
    chat.upload(db, **upload)
    with pytest.raises(BookmarkConflict):
        chat.upload(db, **{**upload, "data_base64": "ZGVm"})
    with db.transaction() as conn:
        conn.execute("UPDATE research_chat_chunks SET expires_at=0 WHERE mutation_id=?", (mutation,))
    record = args[-1]
    record["messages"][0]["attachments"] = replacement
    write = (db, *DEVICE, epoch, _uid(cid), mutation, first["head"], record)
    with pytest.raises(BookmarkConflict):
        chat.put(*write, details=True)
    assert chat.download(db, **scope, head=first["head"], position=0, index=0) == _files()[1]["data"]
    chat.upload(db, **upload)
    saved = chat.put(*write, details=True)
    with pytest.raises(BookmarkConflict):
        chat.download(db, **scope, head=first["head"], position=0, index=0)
    assert chat.download(db, **scope, head=saved["head"], position=0, index=0) == b"abc"
    assert not db.get_message_images(mid)
    assert db.get_message_by_id(mid)["image_data"] is None
    record["messages"][0].pop("attachments")
    record["messages"][0]["content"] = "Plain again"
    record["v"] = 1
    chat.put(db, *DEVICE, epoch, _uid(cid), str(uuid4()), saved["head"], record, details=True)
    assert chat.scan(db, *DEVICE, epoch, None, 10)["items"][0]["record"] == record
    with db.transaction() as conn:
        assert read_files(conn, mid) == []


def test_legacy_image_only_nullable_body_preserves_original(library):
    db, epoch, _ = library
    chat.selection(db, *DEVICE, enable_epoch=epoch)
    chat.selection(db, *DEVICE, enable_epoch=epoch, details=True)
    cid = db.add_conversation({"scope_type": "workspace", "workspace_id": "real", "title": "Photo"})
    image = _files()[1]["data"]
    mid = db.add_message(
        {"conversation_id": cid, "sender": "user", "content": None, "image_data": image, "image_mime_type": "image/png"}
    )
    (item,) = chat.scan(db, *DEVICE, epoch, None, 10, details=True)["items"]
    (message,) = item["record"]["messages"]
    assert message["content"] == "" and message["id"] == mid
    assert message["attachments"][0]["size_bytes"] == len(image)
