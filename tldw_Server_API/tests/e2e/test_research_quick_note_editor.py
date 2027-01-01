"""Research Studio and the integer workspace API share an authored, sync-backed Note."""

from uuid import uuid4

import pytest

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import workspaces
from tldw_Server_API.tests.e2e import test_notes_purge_authority as purge

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]

harness = purge.harness
journal = purge.journal
home = purge.home


def workspace_client(home, monkeypatch):
    server, *_ = home
    db = server.chacha_db
    client = purge.transport._sync_and_notes_client(server.service, db, purge.transport._test_user(), monkeypatch)
    client.app.include_router(workspaces.router, prefix="/api/v1/workspaces")
    for gate in (
        workspaces.WORKSPACES_READ_RATE_LIMIT,
        workspaces.WORKSPACES_DELETE_RATE_LIMIT,
        workspaces.WORKSPACES_WRITE_RATE_LIMIT,
    ):
        client.app.dependency_overrides[gate] = lambda: None
    client.app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    db.workspace_store.upsert_workspace("desk", "Original workspace")
    return client, db


def test_direct_edit_rolls_back_body_tags_and_receipt_on_finalizer_conflict(home, monkeypatch, tmp_path):
    from tldw_Server_API.app.core.DB_Management.chacha import research_quick_note_tags
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError
    from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError

    server, authority, *_ = home
    client, db = workspace_client(home, monkeypatch)
    saved = client.post(
        "/api/v1/notes/",
        json={"title": "Initial", "content": "Original", "research_workspace_id": "desk"},
        headers={"Idempotency-Key": str(uuid4())},
    ).raise_for_status().json()
    (row,) = db.workspace_store.list_workspace_notes("desk")
    current = db.get_note_by_id(saved["id"])
    owner = authority["owner_id"]
    other = CharactersRAGDB(tmp_path / "other.db", "202")
    try:
        with pytest.raises(SyncStoreError, match="notes_first_link_owner_mismatch"):
            server.service.prepare_note_edit(owner, other, current)
    finally:
        other.close_all_connections()

    observed = []

    def reject(conn, user_id, note_id, **kwargs):
        observed.append((user_id, note_id, conn.execute("SELECT content FROM notes WHERE id=?", (note_id,)).fetchone()["content"]))
        raise ConflictError("Competing sibling tag edit")

    monkeypatch.setattr(research_quick_note_tags, "propagate", reject)
    with pytest.raises(ConflictError):
        db.workspace_store.update_workspace_note(
            "desk", row["id"], {"content": "Uncommitted", "keywords_json": '["new"]'}, expected_version=row["version"],
        )
    assert observed == [(owner, saved["id"], "Uncommitted")]
    assert db.get_note_by_id(saved["id"]) == current
    assert db.workspace_store.list_workspace_notes("desk") == [row]
    assert not db.execute_query(
        "SELECT 1 FROM research_quick_note_browser_receipts WHERE owner_id=? AND note_id=? AND operation_id LIKE 'native:%'",
        (owner, saved["id"]),
    ).fetchone()


def test_web_save_scope_and_versioned_unlink_while_core_notes_sync_is_active(home, monkeypatch):
    server, authority, *_ = home
    client, db = workspace_client(home, monkeypatch)
    workspace = "/api/v1/workspaces/desk"
    search = "/api/v1/notes/research-workspace/desk"
    note_id, key = str(uuid4()), str(uuid4())
    payload = {
        "id": note_id,
        "title": "Basalt",
        "content": "Mineral evidence",
        "research_workspace_id": "desk",
        "research_workspace_tags": ["mineral"],
    }
    headers = {"Idempotency-Key": key}
    first = client.post("/api/v1/notes/", json=payload, headers=headers)
    assert first.is_success, first.text
    assert first.json()["research_workspace_link"]["tags"] == ["mineral"]
    (row,) = client.get(search, params={"tag": "workspace:renamed"}).raise_for_status().json()
    native = client.get(workspace + "/notes").raise_for_status().json()[0]
    assert row["id"] == note_id and native["canonical_note_id"] == note_id
    assert native["id"] == row["workspace_note_id"] and native["version"] == row["membership_version"]
    edit = client.put(
        workspace + f"/notes/{native['id']}", json={"version": native["version"], "content": "Edited rock"}
    )
    assert edit.is_success, edit.text
    assert client.get("/api/v1/notes/" + note_id).json()["content"] == "Edited rock"
    head = server.service.store.get_current_head(authority["dataset_id"], "notes.note", note_id)
    assert head.payload["content"] == "Edited rock" and head.apply_status == "applied"
    stale = client.delete(workspace + f"/notes/{native['id']}/versions/{native['version']}")
    assert stale.status_code == 409, stale.text
    removed = client.delete(workspace + f"/notes/{native['id']}/versions/{edit.json()['version']}")
    assert removed.status_code == 204, removed.text
    assert not client.get(search).raise_for_status().json()
    assert client.get("/api/v1/notes/" + note_id).json()["title"] == "Basalt"


@pytest.mark.parametrize("enrolled", [False, True])
@pytest.mark.parametrize("interleaving", ["unlink_before_product_write", "tags_conflict_in_finalizer"])
def test_workspace_conflict_cannot_commit_canonical_browser_edit(home, monkeypatch, enrolled, interleaving):
    from tldw_Server_API.app.api.v1.endpoints import notes
    from tldw_Server_API.app.core.DB_Management.chacha import research_quick_notes as placement
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError

    client, db = workspace_client(home, monkeypatch)
    if not enrolled:
        monkeypatch.setattr(notes, "_active_notes_sync_service", lambda user: None)
    payload = {
        "title": "Initial",
        "content": "Keep these bytes",
        "research_workspace_id": "desk",
        "research_workspace_tags": ["original"],
    }
    first = client.post("/api/v1/notes/", json=payload, headers={"Idempotency-Key": str(uuid4())})
    assert first.is_success, first.text
    note = first.json()
    (row,) = db.workspace_store.list_workspace_notes("desk")
    if interleaving == "unlink_before_product_write":
        attach = placement.browser_attachment

        def interleave(*args, **kwargs):
            result = attach(*args, **kwargs)
            if kwargs.get("validate_only") and kwargs.get("conn") is None:
                db.workspace_store.delete_workspace_note("desk", row["id"], expected_version=row["version"])
            return result

        monkeypatch.setattr(placement, "browser_attachment", interleave)
    else:

        def reject(*args, **kwargs):
            raise ConflictError("Competing sibling tag edit")

        monkeypatch.setattr(placement.tags_store, "propagate", reject)
    server, authority, *_ = home
    if enrolled:
        from tldw_Server_API.app.core.Sync.v2.store import SyncStoreError

        append = server.service.store.insert_envelopes_atomic
        held = []

        def observe_pending(envelopes, **kwargs):
            accepted = append(envelopes, **kwargs)
            if accepted[0].payload.get("content") == "Rejected body":
                with pytest.raises(SyncStoreError, match="research_note_placement_pending"):
                    server.service.pull(
                        user_id=authority["owner_id"],
                        dataset_id=authority["dataset_id"],
                        device_id="device-b",
                        domains=["notes.note"],
                    )
                held.append(True)
            return accepted

        monkeypatch.setattr(server.service.store, "insert_envelopes_atomic", observe_pending)
    response = client.put(
        "/api/v1/notes/" + note["id"],
        headers={"expected-version": str(note["version"]), "Idempotency-Key": str(uuid4())},
        json={
            "content": "Rejected body",
            "research_workspace_id": "desk",
            "research_workspace_tags": ["changed"],
            "expected_workspace_link_version": 1,
        },
    )
    assert response.status_code == 409, response.text
    current = db.get_note_by_id(note["id"])
    assert current["version"] == note["version"] and current["content"] == "Keep these bytes"
    rows = db.workspace_store.list_workspace_notes("desk")
    if interleaving == "unlink_before_product_write":
        assert not rows
    else:
        assert rows[0]["keywords_json"] == '["original"]'
    if enrolled:
        assert held == [True]
        head = server.service.store.get_current_head(authority["dataset_id"], "notes.note", note["id"])
        assert head.payload["content"] == "Keep these bytes" and head.apply_status == "applied"
        # A rejected placement leaves Library editing and replication available.
        other = client.put(
            "/api/v1/notes/" + note["id"],
            headers={"expected-version": str(note["version"])},
            json={"content": "Later library save"},
        )
        assert other.is_success, other.text
        pull = server.service.pull(
            user_id=authority["owner_id"],
            dataset_id=authority["dataset_id"],
            device_id="device-b",
            domains=["notes.note"],
        )
        assert "Rejected body" not in [e.payload.get("content") for e in pull.envelopes]
        assert "Later library save" in [e.payload.get("content") for e in pull.envelopes]


def test_lost_product_checkpoint_replay_respects_subsequent_workspace_removal(home, monkeypatch):
    from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store

    server, authority, *_ = home
    client, db = workspace_client(home, monkeypatch)
    note_id = str(uuid4())
    payload = {
        "id": note_id,
        "title": "Saved",
        "content": "Canonical body",
        "research_workspace_id": "desk",
        "research_workspace_tags": ["original"],
    }
    headers = {"Idempotency-Key": str(uuid4())}
    original = SyncV2Store.upsert_object_state
    failures = []

    def lose_ack(store, state):
        if state.domain == "notes.note" and state.object_id == note_id and not failures:
            failures.append(True)
            raise RuntimeError("Interrupted before Sync checkpoint")
        return original(store, state)

    monkeypatch.setattr(SyncV2Store, "upsert_object_state", lose_ack)
    interrupted = client.post("/api/v1/notes/", json=payload, headers=headers)
    assert interrupted.status_code == 503 and failures == [True], interrupted.text
    (row,) = db.workspace_store.list_workspace_notes("desk")
    db.workspace_store.delete_workspace_note("desk", row["id"], expected_version=row["version"])
    replayed = client.post("/api/v1/notes/", json=payload, headers=headers)
    assert replayed.is_success, replayed.text
    assert replayed.json().get("research_workspace_link") is None
    assert not db.workspace_store.list_workspace_notes("desk")
    assert db.get_note_by_id(note_id)["version"] == 1
    head = server.service.store.get_current_head(authority["dataset_id"], "notes.note", note_id)
    assert head.apply_status == "applied" and head.payload["content"] == "Canonical body"


@pytest.mark.parametrize("removed", [False, True])
def test_native_edit_retries_its_checkpoint_without_rewriting_or_reattaching(home, monkeypatch, removed):
    from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store

    server, authority, *_ = home
    client, db = workspace_client(home, monkeypatch)
    saved = (
        client.post(
            "/api/v1/notes/",
            json={"title": "Start", "content": "One", "research_workspace_id": "desk"},
            headers={"Idempotency-Key": str(uuid4())},
        )
        .raise_for_status()
        .json()
    )
    (row,) = db.workspace_store.list_workspace_notes("desk")
    route = f"/api/v1/workspaces/desk/notes/{row['id']}"
    body = {"content": "Two", "keywords": ["rock"], "version": row["version"]}
    original = SyncV2Store.upsert_object_state
    failures = []

    def lose_ack(store, state):
        if (
            state.domain == "notes.note"
            and state.object_id == saved["id"]
            and state.object_revision == 2
            and not failures
        ):
            failures.append(True)
            raise RuntimeError("Interrupted native checkpoint")
        return original(store, state)

    monkeypatch.setattr(SyncV2Store, "upsert_object_state", lose_ack)
    interrupted = client.put(route, json=body)
    assert interrupted.status_code == 503 and failures == [True], interrupted.text
    committed = db.get_note_by_id(saved["id"])
    assert committed["version"] == 2 and committed["content"] == "Two"
    if removed:
        (row,) = db.workspace_store.list_workspace_notes("desk")
        client.delete(route + "/versions/" + str(row["version"])).raise_for_status()
    retried = client.put(route, json=body)
    assert retried.status_code == (409 if removed else 200), retried.text
    assert db.get_note_by_id(saved["id"]) == committed
    assert bool(db.workspace_store.list_workspace_notes("desk")) is not removed
    head = server.service.store.get_current_head(authority["dataset_id"], "notes.note", saved["id"])
    assert head.apply_status == "applied" and head.object_revision == 2
    clean = client.put("/api/v1/notes/" + saved["id"], headers={"expected-version": "2"}, json={"content": "Later"})
    assert clean.is_success, clean.text


def test_browser_message_references_append_only_within_workspace_and_survive_replay(home, monkeypatch):
    client, db = workspace_client(home, monkeypatch)
    thread = db.add_conversation({"scope_type": "workspace", "workspace_id": "desk", "title": "Thread"})
    question, reply = [
        db.add_message({"conversation_id": thread, "sender": sender, "content": "Evidence"})
        for sender in ("user", "assistant")
    ]
    fields = {"research_workspace_id": "desk", "research_workspace_tags": ["reference"]}
    payload = {"title": "Log", "content": "First", **fields, "research_workspace_message_ids": [question]}
    url = "/api/v1/notes/"
    headers = {"Idempotency-Key": str(uuid4())}
    created = client.post(url, headers=headers, json=payload)
    assert created.is_success, created.text
    first = created.json()
    assert first["research_workspace_link"]["message_ids"] == [question]
    assert client.post(url, headers=headers, json=payload).is_success
    changed = client.post(url, headers=headers, json={**payload, "research_workspace_message_ids": [reply]})
    assert changed.status_code == 409
    url += first["id"]
    changes = {
        **fields,
        "content": "Second",
        "expected_workspace_link_version": 1,
        "research_workspace_message_ids": [question, reply],
    }
    headers = {"expected-version": str(first["version"]), "Idempotency-Key": str(uuid4())}
    edited = client.put(url, headers=headers, json=changes)
    assert edited.is_success, edited.text
    second = edited.json()
    assert second["research_workspace_link"]["version"] == 2
    assert second["research_workspace_link"]["message_ids"] == sorted([question, reply])
    assert client.put(url, headers=headers, json=changes).is_success
    (row,) = client.get("/api/v1/notes/research-workspace/desk").raise_for_status().json()
    assert row["workspace_message_ids"] == sorted([question, reply])
    assert row["workspace_tags"] == ["reference"]
    assert not row["message_id"]

    db.workspace_store.upsert_workspace("other", "Other")
    other = db.add_conversation({"scope_type": "workspace", "workspace_id": "other", "title": "Other"})
    foreign = db.add_message({"conversation_id": other, "sender": "user", "content": "Separate"})
    db.soft_delete_message(reply, expected_version=1)
    for bad in (foreign, reply, "missing"):
        invalid = {**changes, "expected_workspace_link_version": 2, "research_workspace_message_ids": [bad]}
        headers = {"expected-version": str(second["version"]), "Idempotency-Key": str(uuid4())}
        denied = client.put(url, headers=headers, json={**invalid, "content": "Rejected"})
        assert denied.status_code == 409, denied.text
        assert db.get_note_by_id(first["id"])["content"] == "Second"
