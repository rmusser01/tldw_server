"""Tests for Sync v2 H4 Chat Continuity (F04, F06, F07 / ADR-138)."""

from __future__ import annotations

import base64
import hashlib

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import (
    get_chacha_db_for_user,
)
from tldw_Server_API.app.api.v1.endpoints.sync_chat_h4 import router as sync_h4_router
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.unit


def _make_client(tmp_path, monkeypatch=None):
    if monkeypatch is not None:
        monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_dbs"))
    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="owner-1")
    user = User(id=1, username="tester", email="t@example.com", is_active=True, roles=["user"])
    app = FastAPI()
    app.include_router(sync_h4_router, prefix="/api/v1")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[get_request_user] = lambda: user
    return TestClient(app), db


def test_consent_revision_detach_fence_blocks_stale_push_and_pull(tmp_path, monkeypatch) -> None:
    client, _ = _make_client(tmp_path, monkeypatch)
    assert client.post("/api/v1/sync/v2/chat/devices/register", json={"device_id": "dev-a"}).status_code == 200
    c1 = client.get("/api/v1/sync/v2/chat/consent").json()
    assert c1["consent_revision"] == 1
    assert c1["sync_enabled"] is True

    # Unregistered and reserved devices are rejected (403)
    unreg = client.post(
        "/api/v1/sync/v2/chat/push",
        json={"dataset_id": "ds-1", "device_id": "unknown-dev", "expected_consent_revision": 1, "envelopes": []},
    )
    assert unreg.status_code == 403
    assert unreg.json()["detail"]["code"] == "device_not_registered"

    reserved = client.post(
        "/api/v1/sync/v2/chat/push",
        json={"dataset_id": "ds-1", "device_id": "server-origin", "expected_consent_revision": 1, "envelopes": []},
    )
    assert reserved.status_code == 403
    assert reserved.json()["detail"]["code"] == "reserved_device_id"

    # Disable sync -> bumps revision to 2
    c2 = client.post("/api/v1/sync/v2/chat/consent", json={"sync_enabled": False}).json()
    assert c2["consent_revision"] == 2
    assert c2["sync_enabled"] is False

    # Stale in-flight push from revision 1 is rejected (409)
    stale_push = client.post(
        "/api/v1/sync/v2/chat/push",
        json={
            "dataset_id": "ds-1",
            "device_id": "dev-a",
            "expected_consent_revision": 1,
            "envelopes": [],
        },
    )
    assert stale_push.status_code == 409
    assert stale_push.json()["detail"]["code"] == "sync_disabled_by_consent_fence"

    # Re-enable while detaching ds-1 -> bumps revision to 3, records detach epoch 3
    c3 = client.post(
        "/api/v1/sync/v2/chat/consent",
        json={"sync_enabled": True, "detach_dataset_id": "ds-1"},
    ).json()
    assert c3["consent_revision"] == 3
    assert c3["detached_epochs"]["ds-1"] == 3

    # Stale pull from revision 1 rejected as stale
    stale_pull = client.get(
        "/api/v1/sync/v2/chat/pull",
        params={"dataset_id": "ds-1", "expected_consent_revision": 1},
    )
    assert stale_pull.status_code == 409
    assert stale_pull.json()["detail"]["code"] == "sync_consent_revision_stale"

    # Detached dataset push even at revision 3 rejected
    detached_push = client.post(
        "/api/v1/sync/v2/chat/push",
        json={
            "dataset_id": "ds-1",
            "device_id": "dev-a",
            "expected_consent_revision": 3,
            "envelopes": [],
        },
    )
    assert detached_push.status_code == 409
    assert detached_push.json()["detail"]["code"] == "sync_dataset_detached"

    # Detaching ds-2 (bumping revision to 4) MUST NOT silently re-attach ds-1!
    c4 = client.post(
        "/api/v1/sync/v2/chat/consent",
        json={"sync_enabled": True, "detach_dataset_id": "ds-2"},
    ).json()
    assert c4["consent_revision"] == 4
    still_detached = client.post(
        "/api/v1/sync/v2/chat/push",
        json={
            "dataset_id": "ds-1",
            "device_id": "dev-a",
            "expected_consent_revision": 4,
            "envelopes": [],
        },
    )
    assert still_detached.status_code == 409
    assert still_detached.json()["detail"]["code"] == "sync_dataset_detached"

    # Revoking dev-a blocks subsequent pushes even on non-detached datasets
    assert client.post("/api/v1/sync/v2/chat/devices/dev-a/revoke").status_code == 200
    revoked_push = client.post(
        "/api/v1/sync/v2/chat/push",
        json={
            "dataset_id": "ds-active",
            "device_id": "dev-a",
            "expected_consent_revision": 4,
            "envelopes": [],
        },
    )
    assert revoked_push.status_code == 403
    assert revoked_push.json()["detail"]["code"] == "device_revoked"


def test_cas_message_edits_conflicts_restore_idempotent_replay_and_manifest_gate(tmp_path, monkeypatch) -> None:
    client, db = _make_client(tmp_path, monkeypatch)
    assert client.post("/api/v1/sync/v2/chat/devices/register", json={"device_id": "dev-a"}).status_code == 200
    assert client.post("/api/v1/sync/v2/chat/devices/register", json={"device_id": "dev-b"}).status_code == 200
    rev = client.get("/api/v1/sync/v2/chat/consent").json()["consent_revision"]

    # Create conversation + message via push (also verify provider_continuation_v1 stripped)
    push1 = client.post(
        "/api/v1/sync/v2/chat/push",
        json={
            "dataset_id": "ds-main",
            "device_id": "dev-a",
            "expected_consent_revision": rev,
            "envelopes": [
                {
                    "client_envelope_id": "env-conv-1",
                    "domain": "chat.conversation",
                    "object_id": "conv-sync-1",
                    "operation": "upsert",
                    "payload": {"title": "Synced Thread", "settings": {"provider": "openai"}},
                },
                {
                    "client_envelope_id": "env-msg-1",
                    "domain": "chat.message",
                    "object_id": "msg-sync-1",
                    "operation": "append",
                    "payload": {
                        "conversation_id": "conv-sync-1",
                        "sender": "assistant",
                        "content": "Initial draft",
                        "extra_metadata": {
                            "provider_continuation_v1": {
                                "provider": "openai",
                                "response_id": "resp_strip",
                                "run_scoped": True,
                            }
                        },
                    },
                },
            ],
        },
    )
    assert push1.status_code == 200, push1.text
    assert len(push1.json()["accepted"]) == 2
    meta = db.get_message_metadata("msg-sync-1")
    assert not meta or "provider_continuation_v1" not in (meta.get("extra") or {})

    # Idempotent replay on identical client_envelope_id
    replay = client.post(
        "/api/v1/sync/v2/chat/push",
        json={
            "dataset_id": "ds-main",
            "device_id": "dev-a",
            "expected_consent_revision": rev,
            "envelopes": [
                {
                    "client_envelope_id": "env-msg-1",
                    "domain": "chat.message",
                    "object_id": "msg-sync-1",
                    "operation": "append",
                    "payload": {"conversation_id": "conv-sync-1", "sender": "assistant", "content": "Initial draft"},
                }
            ],
        },
    )
    assert replay.status_code == 200
    assert replay.json()["accepted"][0]["idempotent_replay"] is True

    # Valid CAS edit (base_revision=1 -> revision=2)
    edit_ok = client.post(
        "/api/v1/sync/v2/chat/push",
        json={
            "dataset_id": "ds-main",
            "device_id": "dev-a",
            "expected_consent_revision": rev,
            "envelopes": [
                {
                    "client_envelope_id": "env-edit-ok",
                    "domain": "chat.message",
                    "object_id": "msg-sync-1",
                    "operation": "edit",
                    "base_revision": 1,
                    "payload": {"conversation_id": "conv-sync-1", "sender": "assistant", "content": "Device A edit"},
                }
            ],
        },
    )
    assert edit_ok.status_code == 200
    assert edit_ok.json()["accepted"][0]["object_revision"] == 2
    assert db.get_message_by_id("msg-sync-1")["content"] == "Device A edit"

    # Concurrent edit from Device B with stale base_revision=1 -> surfaces structured conflict (NO silent overwrite!)
    edit_conflict = client.post(
        "/api/v1/sync/v2/chat/push",
        json={
            "dataset_id": "ds-main",
            "device_id": "dev-b",
            "expected_consent_revision": rev,
            "envelopes": [
                {
                    "client_envelope_id": "env-edit-b",
                    "domain": "chat.message",
                    "object_id": "msg-sync-1",
                    "operation": "edit",
                    "base_revision": 1,
                    "payload": {"conversation_id": "conv-sync-1", "sender": "assistant", "content": "Device B edit"},
                }
            ],
        },
    )
    assert edit_conflict.status_code == 200
    conflicts = edit_conflict.json()["conflicts"]
    assert len(conflicts) == 1
    assert db.get_message_by_id("msg-sync-1")["content"] == "Device A edit"

    # Resolve conflict via duplicate_rename -> preserves BOTH Device A and Device B copies!
    resolved = client.post(
        f"/api/v1/sync/v2/chat/conflicts/{conflicts[0]['conflict_id']}/resolve",
        json={
            "dataset_id": "ds-main",
            "expected_consent_revision": rev,
            "action": "duplicate_rename",
        },
    )
    assert resolved.status_code == 200
    dup_id = resolved.json()["created_duplicate_id"]
    assert dup_id and db.get_message_by_id(dup_id)["content"] == "Device B edit"
    assert db.get_message_by_id("msg-sync-1")["content"] == "Device A edit"

    # Re-resolving with identical action is idempotent; conflicting action returns 409 (never 500)
    re_resolve_same = client.post(
        f"/api/v1/sync/v2/chat/conflicts/{conflicts[0]['conflict_id']}/resolve",
        json={
            "dataset_id": "ds-main",
            "expected_consent_revision": rev,
            "action": "duplicate_rename",
        },
    )
    assert re_resolve_same.status_code == 200
    assert re_resolve_same.json()["created_duplicate_id"] == dup_id
    re_resolve_diff = client.post(
        f"/api/v1/sync/v2/chat/conflicts/{conflicts[0]['conflict_id']}/resolve",
        json={
            "dataset_id": "ds-main",
            "expected_consent_revision": rev,
            "action": "overwrite",
        },
    )
    assert re_resolve_diff.status_code == 409
    assert re_resolve_diff.json()["detail"]["code"] == "conflict_already_resolved"

    # Tombstone + restore conversation (bumps ChaCha version cleanly!)
    v_before = db.get_conversation_by_id("conv-sync-1")["version"]
    tomb = client.post(
        "/api/v1/sync/v2/chat/push",
        json={
            "dataset_id": "ds-main",
            "device_id": "dev-a",
            "expected_consent_revision": rev,
            "envelopes": [
                {
                    "client_envelope_id": "env-del-1",
                    "domain": "chat.conversation",
                    "object_id": "conv-sync-1",
                    "operation": "tombstone",
                    "base_revision": 1,
                    "payload": {},
                },
                {
                    "client_envelope_id": "env-res-1",
                    "domain": "chat.conversation",
                    "object_id": "conv-sync-1",
                    "operation": "restore",
                    "base_revision": 2,
                    "payload": {"title": "Synced Thread"},
                },
            ],
        },
    )
    assert tomb.status_code == 200
    assert len(tomb.json()["accepted"]) == 2
    restored_conv = db.get_conversation_by_id("conv-sync-1")
    assert restored_conv["deleted"] in (0, False)
    assert restored_conv["version"] >= v_before + 2

    # F07 Atomic manifest receiver readiness gate: envelope withheld until verified bytes are staged!
    blob_bytes = b"\x89PNG\r\n\x1a\nsync-verified-image-bytes"
    blob_hash = "sha256:" + hashlib.sha256(blob_bytes).hexdigest()
    manifest_resp = client.post(
        "/api/v1/sync/v2/chat/manifests",
        json={
            "dataset_id": "ds-main",
            "expected_consent_revision": rev,
            "manifest_id": "man-fork-1",
            "conversation_id": "conv-fork-2",
            "fork_lineage": {"parent_conversation_id": "conv-sync-1", "root_id": "conv-sync-1"},
            "required_blobs": [
                {"blob_hash": blob_hash, "size_bytes": len(blob_bytes), "mime_type": "image/png", "role": "message_image"}
            ],
        },
    )
    assert manifest_resp.status_code == 200
    assert manifest_resp.json()["state"] == "staging"

    fork_push = client.post(
        "/api/v1/sync/v2/chat/push",
        json={
            "dataset_id": "ds-main",
            "device_id": "dev-a",
            "expected_consent_revision": rev,
            "envelopes": [
                {
                    "client_envelope_id": "env-fork-conv",
                    "domain": "chat.conversation",
                    "object_id": "conv-fork-2",
                    "operation": "upsert",
                    "manifest_id": "man-fork-1",
                    "payload": {"title": "Forked With Asset"},
                },
                {
                    "client_envelope_id": "env-after-held",
                    "domain": "chat.conversation",
                    "object_id": "conv-after-held",
                    "operation": "upsert",
                    "payload": {"title": "Later Unblocked Conv"},
                },
            ],
        },
    )
    assert fork_push.status_code == 200

    # Pre-readiness manifest ChaCha isolation: conv-fork-2 MUST NOT be materialized before required blob is staged!
    assert db.get_conversation_by_id("conv-fork-2") is None

    # Pull before blob staged -> conv-fork-2 is withheld AND cursor does NOT skip past it!
    pull_before = client.get(
        "/api/v1/sync/v2/chat/pull",
        params={"dataset_id": "ds-main", "expected_consent_revision": rev, "after_cursor": 0},
    ).json()
    assert "man-fork-1" in pull_before["held_manifest_ids"]
    assert all(e["object_id"] != "conv-fork-2" for e in pull_before["envelopes"])
    assert all(e["object_id"] != "conv-after-held" for e in pull_before["envelopes"])
    held_cursor = pull_before["next_cursor"]

    # Staging hash without bytes or with mismatched bytes is rejected (422)
    fake_stage = client.post(
        "/api/v1/sync/v2/chat/manifests/man-fork-1/stage-blob",
        json={
            "dataset_id": "ds-main",
            "expected_consent_revision": rev,
            "blob_hash": blob_hash,
        },
    )
    assert fake_stage.status_code == 422
    wrong_stage = client.post(
        "/api/v1/sync/v2/chat/manifests/man-fork-1/stage-blob",
        json={
            "dataset_id": "ds-main",
            "expected_consent_revision": rev,
            "blob_hash": blob_hash,
            "content_base64": base64.b64encode(b"tampered").decode("ascii"),
        },
    )
    assert wrong_stage.status_code == 422

    # Stage verified bytes -> manifest flips atomically to ready; pulling from held_cursor now delivers BOTH!
    stage_resp = client.post(
        "/api/v1/sync/v2/chat/manifests/man-fork-1/stage-blob",
        json={
            "dataset_id": "ds-main",
            "expected_consent_revision": rev,
            "blob_hash": blob_hash,
            "content_base64": base64.b64encode(blob_bytes).decode("ascii"),
        },
    )
    assert stage_resp.status_code == 200
    assert stage_resp.json()["state"] == "ready"

    # Once manifest transitions to ready, conv-fork-2 is materialized into ChaChaNotes_DB!
    assert db.get_conversation_by_id("conv-fork-2") is not None

    pull_after = client.get(
        "/api/v1/sync/v2/chat/pull",
        params={"dataset_id": "ds-main", "expected_consent_revision": rev, "after_cursor": held_cursor},
    ).json()
    assert pull_after["held_manifest_ids"] == []
    delivered_ids = [e["object_id"] for e in pull_after["envelopes"]]
    assert "conv-fork-2" in delivered_ids
    assert "conv-after-held" in delivered_ids


def test_revoked_device_blocked_on_all_five_endpoints_and_conflict_edge_cases(tmp_path, monkeypatch) -> None:
    """Critical #4 & Important #1: revoked devices blocked everywhere; duplicate_rename inherits conversation_id; overwrite clears tombstone; native/workspace guarded."""
    client, db = _make_client(tmp_path, monkeypatch)
    assert client.post("/api/v1/sync/v2/chat/devices/register", json={"device_id": "dev-ok"}).status_code == 200
    assert client.post("/api/v1/sync/v2/chat/devices/register", json={"device_id": "dev-revoked"}).status_code == 200
    rev = client.get("/api/v1/sync/v2/chat/consent").json()["consent_revision"]

    # Seed conversation + message + trigger an edit conflict whose payload OMITS conversation_id
    assert client.post(
        "/api/v1/sync/v2/chat/push",
        json={
            "dataset_id": "ds-sec",
            "device_id": "dev-ok",
            "expected_consent_revision": rev,
            "envelopes": [
                {
                    "client_envelope_id": "e1",
                    "domain": "chat.conversation",
                    "object_id": "conv-sec-1",
                    "operation": "upsert",
                    "payload": {"title": "Sec Thread"},
                },
                {
                    "client_envelope_id": "e2",
                    "domain": "chat.message",
                    "object_id": "msg-sec-1",
                    "operation": "append",
                    "payload": {"conversation_id": "conv-sec-1", "sender": "assistant", "content": "v1"},
                },
                {
                    "client_envelope_id": "e3",
                    "domain": "chat.message",
                    "object_id": "msg-sec-1",
                    "operation": "edit",
                    "base_revision": 1,
                    "payload": {"content": "v2"},
                },
            ],
        },
    ).status_code == 200

    # Stale edit OMITTING conversation_id triggers a conflict
    conf_resp = client.post(
        "/api/v1/sync/v2/chat/push",
        json={
            "dataset_id": "ds-sec",
            "device_id": "dev-ok",
            "expected_consent_revision": rev,
            "envelopes": [
                {
                    "client_envelope_id": "e-stale-no-conv",
                    "domain": "chat.message",
                    "object_id": "msg-sec-1",
                    "operation": "edit",
                    "base_revision": 1,
                    "payload": {"content": "offline edit without conv_id"},
                }
            ],
        },
    )
    assert conf_resp.status_code == 200
    conflict_id = conf_resp.json()["conflicts"][0]["conflict_id"]

    # Register a manifest so we can test revoked device against stage-blob too
    blob = b"abc"
    bhash = "sha256:" + hashlib.sha256(blob).hexdigest()
    assert client.post(
        "/api/v1/sync/v2/chat/manifests",
        json={
            "dataset_id": "ds-sec",
            "expected_consent_revision": rev,
            "manifest_id": "man-sec-1",
            "conversation_id": "conv-sec-1",
            "required_blobs": [{"blob_hash": bhash, "size_bytes": len(blob)}],
            "device_id": "dev-ok",
        },
    ).status_code == 200

    # Revoke dev-revoked -> ALL 5 endpoints MUST reject dev-revoked with 403 device_revoked!
    assert client.post("/api/v1/sync/v2/chat/devices/dev-revoked/revoke").status_code == 200

    r_push = client.post(
        "/api/v1/sync/v2/chat/push",
        json={"dataset_id": "ds-sec", "device_id": "dev-revoked", "expected_consent_revision": rev, "envelopes": []},
    )
    assert r_push.status_code == 403 and r_push.json()["detail"]["code"] == "device_revoked"

    r_pull = client.get(
        "/api/v1/sync/v2/chat/pull",
        params={"dataset_id": "ds-sec", "expected_consent_revision": rev, "device_id": "dev-revoked"},
    )
    assert r_pull.status_code == 403 and r_pull.json()["detail"]["code"] == "device_revoked"

    r_pull_hdr = client.get(
        "/api/v1/sync/v2/chat/pull",
        params={"dataset_id": "ds-sec", "expected_consent_revision": rev},
        headers={"X-Device-Id": "dev-revoked"},
    )
    assert r_pull_hdr.status_code == 403 and r_pull_hdr.json()["detail"]["code"] == "device_revoked"

    r_man = client.post(
        "/api/v1/sync/v2/chat/manifests",
        json={
            "dataset_id": "ds-sec",
            "expected_consent_revision": rev,
            "manifest_id": "man-sec-2",
            "conversation_id": "conv-sec-1",
            "required_blobs": [],
            "device_id": "dev-revoked",
        },
    )
    assert r_man.status_code == 403 and r_man.json()["detail"]["code"] == "device_revoked"

    r_stage = client.post(
        "/api/v1/sync/v2/chat/manifests/man-sec-1/stage-blob",
        json={
            "dataset_id": "ds-sec",
            "expected_consent_revision": rev,
            "blob_hash": bhash,
            "content_base64": base64.b64encode(blob).decode("ascii"),
            "device_id": "dev-revoked",
        },
    )
    assert r_stage.status_code == 403 and r_stage.json()["detail"]["code"] == "device_revoked"

    r_res = client.post(
        f"/api/v1/sync/v2/chat/conflicts/{conflict_id}/resolve",
        json={
            "dataset_id": "ds-sec",
            "expected_consent_revision": rev,
            "action": "duplicate_rename",
            "device_id": "dev-revoked",
        },
    )
    assert r_res.status_code == 403 and r_res.json()["detail"]["code"] == "device_revoked"

    # Active device resolves the edit conflict (missing conversation_id) via duplicate_rename -> succeeds (200)!
    ok_res = client.post(
        f"/api/v1/sync/v2/chat/conflicts/{conflict_id}/resolve",
        json={
            "dataset_id": "ds-sec",
            "expected_consent_revision": rev,
            "action": "duplicate_rename",
            "device_id": "dev-ok",
        },
    )
    assert ok_res.status_code == 200, ok_res.text
    dup_id = ok_res.json()["created_duplicate_id"]
    dup_msg = db.get_message_by_id(dup_id)
    assert dup_msg is not None
    assert dup_msg["conversation_id"] == "conv-sec-1"
    assert dup_msg["content"] == "offline edit without conv_id"

    # Native-fork conversations cannot be mutated by Sync v2 (_sync_cannot_carry_conversation guardrail -> 409)
    native_conv_id = db.add_conversation({"title": "Native Protected", "character_id": None})
    with db.transaction() as conn:
        conn.execute(
            "UPDATE conversations SET required_projection_version = 'native-fork-v1' WHERE id = ?",
            (native_conv_id,),
        )
    blocked_native = client.post(
        "/api/v1/sync/v2/chat/push",
        json={
            "dataset_id": "ds-sec",
            "device_id": "dev-ok",
            "expected_consent_revision": rev,
            "envelopes": [
                {
                    "client_envelope_id": "e-native-hijack",
                    "domain": "chat.conversation",
                    "object_id": native_conv_id,
                    "operation": "upsert",
                    "payload": {"title": "Hijacked"},
                }
            ],
        },
    )
    assert blocked_native.status_code == 409
    assert blocked_native.json()["detail"]["code"] == "sync_cannot_carry_conversation"
