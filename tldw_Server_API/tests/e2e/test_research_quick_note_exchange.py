"""The actual owner exchanges workspace membership while Notes owns the authored bytes."""

from uuid import uuid4

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.core.DB_Management import owned_workspace_exchange as parents
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.tests.e2e import test_notes_purge_authority as purge

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]
harness = purge.harness
journal = purge.journal
home = purge.home
PATH = "/api/v1/sync/research-workspace-quick-notes"


def test_conditional_membership_and_native_first_link(home):
    server, authority, _, verified, *_ = home
    db, client = server.chacha_db, server.client
    client.app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    dataset, device = authority["dataset_id"], "device-a"
    scope = {"dataset_id": dataset, "device_id": device}
    db.workspace_store.upsert_workspace("desk", "Native")
    old = db.workspace_store.add_workspace_note(
        "desk", {"title": "Native note", "content": "Private bytes", "keywords": ["Tag"]}
    )
    epoch = parents.selection(db, dataset, device)["owner_epoch"]
    parents.selection(db, dataset, device, enable_epoch=epoch)
    (parent,) = parents.scan(db, dataset, device, epoch, None, 10)["items"]
    uid = parent["id"]
    args = {**scope, "owner_epoch": epoch}
    denied = client.post(PATH + "/scan", json=args)
    assert denied.status_code == 403
    assert "Private bytes" not in denied.text
    ready = client.get(PATH + "/readiness", params=scope)
    assert ready.json()["selected"] is False
    assert client.post(PATH + "/enable", json=args).json()["selected"]
    scanned = client.post(PATH + "/scan", json=args)
    assert scanned.is_success, scanned.text
    (first,) = scanned.json()["items"]
    (link,) = first["record"]["notes"]
    assert link == {"note_id": link["note_id"], "tags": ["Tag"], "sources": [], "messages": []}
    assert db.get_note_by_id(link["note_id"])["content"] == "Private bytes"
    captured = server.service.store.get_current_head(dataset, "notes.note", link["note_id"])
    assert captured.apply_status == "applied"
    server.service.store.mark_envelope_apply_status(captured.server_cursor, apply_status="pending")
    recovered = client.post(PATH + "/scan", json=args)
    assert recovered.is_success and recovered.json()["items"] == [first]
    assert server.service.store.get_current_head(dataset, "notes.note", link["note_id"]).apply_status == "applied"
    assert "Private bytes" not in scanned.text and "Native note" not in scanned.text
    target = {"note_id": verified["note_id"], "tags": ["Other"], "sources": [], "messages": []}
    body = {**args, "expected_head": first["head"], "mutation_id": str(uuid4()), "record": {"v": 1, "notes": [target]}}
    response = client.put(PATH + "/items/" + uid, json=body)
    assert response.is_success, response.text
    assert response.json() == client.put(PATH + "/items/" + uid, json=body).json()
    assert db.get_note_by_id(link["note_id"])["content"] == "Private bytes"
    rows = db.workspace_store.list_workspace_notes("desk")
    assert len(rows) == 1 and rows[0]["id"] != old["id"] and rows[0]["title"] == "Private title"
    bad = {**body, "mutation_id": str(uuid4())}
    assert client.put(PATH + "/items/" + uid, json=bad).status_code == 409
    db.workspace_store.delete_workspace_note("desk", rows[0]["id"])
    assert db.get_note_by_id(verified["note_id"])["title"] == "Private title"
    assert client.post(PATH + "/scan", json=args).json()["items"][0]["record"]["notes"] == []


def test_confirmed_purge_retires_restored_pre_promotion_native_bytes(home, tmp_path):
    import sqlite3
    from contextlib import closing

    from tldw_Server_API.app.core.DB_Management.notes_deletion_home import require_owner_notes_reads

    server, authority, _, item, *_ = home
    db, client = server.chacha_db, server.client
    client.app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    dataset, device = authority["dataset_id"], "device-a"
    db.workspace_store.upsert_workspace("original", "Research")
    old = db.workspace_store.add_workspace_note("original", {"title": "Paper", "content": "Private restored bytes"})
    other = db.workspace_store.add_workspace_note(
        "original", {"title": "Independent", "content": "Private restored bytes"}
    )
    backup = tmp_path / "before-link.sqlite"
    with closing(sqlite3.connect(backup)) as out:
        db.get_connection().backup(out)
    epoch = parents.selection(db, dataset, device)["owner_epoch"]
    parents.selection(db, dataset, device, enable_epoch=epoch)
    parents.scan(db, dataset, device, epoch, None, 10)
    args = {"dataset_id": dataset, "device_id": device, "owner_epoch": epoch}
    assert client.post(PATH + "/enable", json=args).is_success
    scan = client.post(PATH + "/scan", json=args)
    assert scan.is_success, scan.text
    note = db.workspace_store.get_workspace_note("original", old["id"])["canonical_note_id"]
    head = server.service.store.get_current_head(dataset, "notes.note", note)
    item = {
        **item,
        "note_id": note,
        "incarnation_id": head.client_envelope_id,
        "expected_head": {
            "server_cursor": head.server_cursor,
            "object_revision": head.object_revision,
            "object_hash": head.payload_hash,
        },
    }
    plan = purge.preview(home, items=[item])
    assert plan.is_success, plan.text
    db.workspace_store.upsert_workspace("additional", "Other")
    db.workspace_store.link_canonical_quick_note("additional", note, owner_id=db.owner_user_id)
    stale = purge.submit(home, plan.json())
    assert stale.status_code == 409
    assert db.workspace_store.get_workspace_note("original", old["id"])["content"] == "Private restored bytes"
    plan = purge.preview(home, items=[item])
    assert plan.json()["dependent_counts"]["workspace_placements"] == 2
    commit = purge.submit(home, plan.json())
    assert commit.is_success, commit.text
    assert db.workspace_store.get_workspace_note("original", old["id"]) is None
    with closing(sqlite3.connect(backup)) as earlier:
        earlier.backup(db.get_connection())
    assert require_owner_notes_reads(db.owner_user_id)
    assert db.workspace_store.get_workspace_note("original", old["id"]) is None
    assert db.workspace_store.get_workspace_note("original", other["id"])["title"] == "Independent"
    raw = db.get_connection().execute("SELECT title,content FROM workspace_notes WHERE id=?", (old["id"],)).fetchone()
    assert (raw["title"], raw["content"]) == ("", "")


def test_two_placements_share_ordinary_tags_and_reject_stale_sibling(home):
    server, authority, _, verified, *_ = home
    db, client = server.chacha_db, server.client
    client.app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    dataset, device = authority["dataset_id"], "device-a"
    for key in ("A", "B"):
        db.workspace_store.upsert_workspace(key, key)
    epoch = parents.selection(db, dataset, device)["owner_epoch"]
    parents.selection(db, dataset, device, enable_epoch=epoch)
    spaces = parents.scan(db, dataset, device, epoch, None, 10)["items"]
    args = {"dataset_id": dataset, "device_id": device, "owner_epoch": epoch}
    assert client.post(PATH + "/enable", json=args).is_success
    before = {"note_id": verified["note_id"], "tags": ["Research"], "sources": [], "messages": []}
    heads = []
    for space in spaces:
        body = {**args, "expected_head": None, "mutation_id": str(uuid4()), "record": {"v": 1, "notes": [before]}}
        saved = client.put(PATH + "/items/" + space["id"], json=body)
        assert saved.is_success, saved.text
        heads.append(saved.json()["head"])
    after = {**before, "tags": ["Edited"]}
    target = {"v": 1, "notes": [after]}

    def change(index):
        return client.put(
            PATH + "/items/" + spaces[index]["id"],
            json={**args, "expected_head": heads[index], "mutation_id": str(uuid4()), "record": target},
        )

    assert change(0).is_success
    assert change(1).status_code == 409
    assert [r["record"] for r in client.post(PATH + "/scan", json=args).json()["items"]] == [target, target]


def test_unresolved_membership_preserves_prior_rows_and_never_exports_held_content(home):
    server, authority, _, verified, *_ = home
    db, client = server.chacha_db, server.client
    client.app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    dataset, device = authority["dataset_id"], "device-a"
    db.workspace_store.upsert_workspace("review", "Draft")
    native = db.workspace_store.add_workspace_note("review", {"title": "", "content": "draft only"})
    epoch = parents.selection(db, dataset, device)["owner_epoch"]
    parents.selection(db, dataset, device, enable_epoch=epoch)
    (workspace,) = parents.scan(db, dataset, device, epoch, None, 10)["items"]
    args = {"dataset_id": dataset, "device_id": device, "owner_epoch": epoch}
    assert client.post(PATH + "/enable", json=args).is_success
    held = client.post(PATH + "/scan", json=args)
    assert held.is_success, held.text
    assert held.json()["held_ids"] == [workspace["id"]] and not held.json()["items"]
    assert "draft only" not in held.text
    link = {"note_id": verified["note_id"], "tags": [], "sources": [], "messages": []}

    def write(row):
        return client.put(
            PATH + "/items/" + workspace["id"],
            json={**args, "expected_head": None, "mutation_id": str(uuid4()), "record": {"v": 1, "notes": [row]}},
        )

    assert write(link).status_code == 409
    assert db.workspace_store.get_workspace_note("review", native["id"])["content"] == "draft only"
    db.workspace_store.delete_workspace_note("review", native["id"])
    for unsupported in (
        {**link, "note_id": "unpublished"},
        {**link, "sources": [str(uuid4())]},
        {**link, "messages": ["private-native-id"]},
    ):
        assert write(unsupported).status_code == 409
    assert not db.workspace_store.list_workspace_notes("review")


def test_unresolved_existing_target_does_not_adopt_neighboring_native_draft(home):
    server, authority, _, verified, *_ = home
    db, client = server.chacha_db, server.client
    client.app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    dataset, device = authority["dataset_id"], "device-a"
    db.workspace_store.upsert_workspace("held", "Research")
    db.workspace_store.link_canonical_quick_note("held", verified["note_id"], owner_id=db.owner_user_id)
    db.soft_delete_note(verified["note_id"], expected_version=1)
    unpublished = db.add_note("Unacknowledged canonical", "Private authored bytes")
    db.workspace_store.link_canonical_quick_note("held", unpublished, owner_id=db.owner_user_id)
    other = db.workspace_store.add_workspace_note("held", {"title": "Unpublished", "content": "Retained"})
    epoch = parents.selection(db, dataset, device)["owner_epoch"]
    parents.selection(db, dataset, device, enable_epoch=epoch)
    (parent,) = parents.scan(db, dataset, device, epoch, None, 10)["items"]
    args = {"dataset_id": dataset, "device_id": device, "owner_epoch": epoch}
    assert client.post(PATH + "/enable", json=args).is_success
    result = client.post(PATH + "/scan", json=args)
    assert result.json()["held_ids"] == [parent["id"]]
    native = db.workspace_store.get_workspace_note("held", other["id"])
    assert "canonical_note_id" not in native and native["version"] == 1
    assert server.service.store.get_current_head(dataset, "notes.note", unpublished) is None


def test_native_workspace_note_routes_reject_changed_authenticated_account(tmp_path, monkeypatch):
    import secrets

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.endpoints import workspaces
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    monkeypatch.setenv("AUTH_MODE", "single_user")
    key = secrets.token_urlsafe(32)
    monkeypatch.setenv("SINGLE_USER_TEST_API_KEY", key)
    monkeypatch.setenv("SINGLE_USER_API_KEY", key)
    settings = get_settings()
    auth_headers = {"X-API-KEY": settings.SINGLE_USER_API_KEY}
    owner = str(settings.SINGLE_USER_FIXED_ID)
    db = CharactersRAGDB(str(tmp_path / "account.db"), client_id=owner)
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(workspaces.router, prefix="/api/v1/workspaces")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    for limit in (
        workspaces.WORKSPACES_READ_RATE_LIMIT,
        workspaces.WORKSPACES_WRITE_RATE_LIMIT,
        workspaces.WORKSPACES_DELETE_RATE_LIMIT,
    ):
        app.dependency_overrides[limit] = lambda: None
    try:
        db.workspace_store.upsert_workspace("desk", "Private workspace")
        note_id = db.add_note("Private note", "Preserved body")
        note = db.workspace_store.link_canonical_quick_note("desk", note_id, owner_id=owner)
        root = "/api/v1/workspaces/desk/notes"
        resource = f"{root}/{note['id']}"
        conditional_unlink = f"{resource}/versions/{note['version']}"
        expected = {**auth_headers, "X-TLDW-Expected-User-ID": owner}
        stale = {**auth_headers, "X-TLDW-Expected-User-ID": "another-account"}
        with TestClient(app) as client:
            assert client.get(root, headers=expected).json()[0]["content"] == "Preserved body"
            for method, path, body in (
                ("DELETE", conditional_unlink, None),
                ("GET", root, None),
                ("POST", root, {"title": "Unexpected"}),
                ("PUT", resource, {"title": "Unexpected", "version": note["version"]}),
                ("DELETE", resource, None),
            ):
                response = client.request(method, path, headers=stale, json=body)
                assert response.status_code == 412, response.text
                assert response.json()["detail"]["code"] == "request_config_scope_changed"
                assert "Preserved body" not in response.text
            (preserved,) = client.get(root, headers=expected).json()
            assert (preserved["canonical_note_id"], preserved["version"]) == (note_id, note["version"])
            assert client.delete(conditional_unlink, headers=expected).status_code == 204
            assert client.get(root, headers=expected).json() == []
            assert db.get_note_by_id(note_id)["content"] == "Preserved body"
    finally:
        db.close_all_connections()


def test_native_message_references_require_acknowledged_workspace_chat(home):
    import base64
    import json

    from tldw_Server_API.app.core.DB_Management import research_chat_exchange as chat

    server, authority, *_ = home
    db, client = server.chacha_db, server.client
    client.app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    dataset, device = authority["dataset_id"], "device-a"
    db.workspace_store.upsert_workspace("study", "Study")
    epoch = parents.selection(db, dataset, device)["owner_epoch"]
    parents.selection(db, dataset, device, enable_epoch=epoch)
    (parent,) = parents.scan(db, dataset, device, epoch, None, 10)["items"]
    args = {"dataset_id": dataset, "device_id": device, "owner_epoch": epoch}
    assert client.post(PATH + "/enable", json=args).is_success
    thread = db.add_conversation({"scope_type": "workspace", "workspace_id": "study", "title": "Discussion"})
    message = db.add_message({"conversation_id": thread, "sender": "assistant", "content": "Response"})
    encoded = base64.urlsafe_b64encode(message.encode()).decode().rstrip("=")
    keywords = ["Field", "research-message-id:" + encoded]
    native = db.workspace_store.add_workspace_note("study", {"title": "Log", "content": "Detail", "keywords": keywords})
    assert client.post(PATH + "/scan", json=args).json()["held_ids"] == [parent["id"]]
    assert db.workspace_store.get_workspace_note("study", native["id"]) == native

    chat.selection(db, dataset, device, enable_epoch=epoch)
    assert client.post(PATH + "/scan", json=args).json()["held_ids"] == [parent["id"]]
    assert chat.scan(db, dataset, device, epoch, None, 10)["items"]
    scan = client.post(PATH + "/scan", json=args)
    assert scan.is_success, scan.text
    (item,) = scan.json()["items"]
    (link,) = item["record"]["notes"]
    assert link["messages"] == [message] and link["tags"] == ["Field"]
    saved = db.workspace_store.get_workspace_note("study", native["id"])
    assert saved["canonical_note_id"] == link["note_id"]
    assert json.loads(saved["keywords_json"]) == keywords
    db.soft_delete_message(message, expected_version=1)
    lost = client.post(PATH + "/scan", json=args).json()
    assert lost["held_ids"] == [parent["id"]] and lost["items"] == []
    assert db.get_note_by_id(link["note_id"])["content"] == "Detail"
