"""Tests for ADR-050 H2 public native fork endpoints, rich assets, frozen snapshots, and recovery (B01-B03)."""

from __future__ import annotations

import base64
import json
import uuid
from datetime import datetime, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import (
    get_chacha_db_for_user,
)
from tldw_Server_API.app.api.v1.endpoints.native_forks import router as native_forks_router
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.Chat.frozen_history_behavior import (
    resolve_frozen_child_behavior,
)
from tldw_Server_API.app.core.Chat.native_fork_projection import (
    native_fork_request_digest,
)
from tldw_Server_API.app.core.Chat.native_fork_schemas import NativeForkRequestV1
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.unit

TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def _make_client(tmp_path):
    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="owner-1")
    user = User(id=1, username="tester", email="t@example.com", is_active=True, roles=["user"])
    app = FastAPI()
    app.include_router(native_forks_router, prefix="/api/v1")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[get_request_user] = lambda: user
    return TestClient(app), db


def _seed_settled_conversation(db: CharactersRAGDB, *, with_image: bool = False) -> tuple[str, list[str]]:
    conv_id = db.add_conversation(
        {"title": "Origin Thread", "character_id": None, "client_id": "owner-1"}
    )
    assert conv_id is not None
    m1_payload = {
        "conversation_id": conv_id,
        "sender": "user",
        "content": "Inspect this diagram",
        "client_id": "owner-1",
    }
    if with_image:
        m1_payload["images"] = [
            {"data": base64.b64decode(TINY_PNG_B64), "mime": "image/png"}
        ]
    m1 = db.add_message(m1_payload)
    m2 = db.add_message(
        {
            "conversation_id": conv_id,
            "sender": "assistant",
            "content": "Here is the analysis.",
            "parent_message_id": m1,
            "client_id": "owner-1",
        }
    )
    assert m1 and m2
    with db.transaction() as conn:
        for mid in (m1, m2):
            conn.execute(
                "UPDATE messages SET history_admission_json = ? WHERE id = ?",
                (json.dumps({"version": 1, "interpretation": {"kind": "parent_graph_v1"}, "settled": True}), mid),
            )
    return conv_id, [m1, m2]


def test_capabilities_capture_commit_idempotent_resolve_and_burned_receipt(tmp_path) -> None:
    client, db = _make_client(tmp_path)
    conv_id, msg_ids = _seed_settled_conversation(db, with_image=True)

    caps = client.get("/api/v1/chat/native-forks/capabilities")
    assert caps.status_code == 200
    caps_body = caps.json()
    assert caps_body["protocol"] == "native_atomic_v1"
    assert caps_body["rich_assets"] is True
    assert caps_body["fork_of_fork"] is True
    owner_key = caps_body["owner_key"]

    capture_resp = client.post(
        "/api/v1/chat/native-forks/capture",
        json={
            "view": {
                "view_session_id": "sess-1",
                "owner_key": owner_key,
                "conversation_id": conv_id,
                "interpretation": {"kind": "parent_graph_v1"},
                "cursor": {"kind": "after_message", "message_id": msg_ids[-1]},
                "selection_revision": 1,
            },
            "fidelity": "strict",
        },
    )
    assert capture_resp.status_code == 200, capture_resp.text
    captured = capture_resp.json()
    assert len(captured["asset_manifest"]) == 1
    assert captured["asset_manifest"][0]["representation"] == "embedded_image_v1"

    op_id = str(uuid.uuid4())
    req_data = {
        "protocol": captured["protocol"],
        "projection_version": captured["projection_version"],
        "owner_key": captured["owner_key"],
        "scope": captured["scope"],
        "source_conversation_id": captured["source_conversation_id"],
        "input": captured["input"],
        "retained_context_digest": captured["retained_context_digest"],
        "asset_manifest": captured["asset_manifest"],
        "fidelity": captured["fidelity"],
        "operation_id": op_id,
        "child_title": "Forked Diagram Branch",
        "request_digest": "0" * 64,
    }
    temp_model = NativeForkRequestV1.model_validate(req_data)
    req_data["request_digest"] = native_fork_request_digest(temp_model)

    exec_resp = client.post(
        "/api/v1/chat/native-forks",
        json={"request": req_data, "temporary": True},
    )
    assert exec_resp.status_code == 200, exec_resp.text
    exec_body = exec_resp.json()
    assert exec_body["state"] == "committed"
    child_id = exec_body["child_conversation_id"]
    assert child_id and child_id != conv_id

    # Verify embedded image persisted on child message
    child_m1 = exec_body["receipt"]["message_map"][msg_ids[0]]
    images = db.get_message_images(child_m1)
    assert len(images) == 1
    assert images[0]["image_mime_type"] == "image/png"

    # Idempotent replay returns same committed child without duplicating
    replay_resp = client.post(
        "/api/v1/chat/native-forks",
        json={"request": req_data, "temporary": True},
    )
    assert replay_resp.status_code == 200
    assert replay_resp.json()["child_conversation_id"] == child_id

    # Resolve returns committed receipt
    resolve_resp = client.post(
        f"/api/v1/chat/native-forks/{op_id}/resolve",
        json={
            "protocol": "native_atomic_v1",
            "projection_version": "native-fork-v1",
            "owner_key": owner_key,
            "scope": captured["scope"],
            "request_digest": req_data["request_digest"],
        },
    )
    assert resolve_resp.status_code == 200
    assert resolve_resp.json()["state"] == "committed"
    assert resolve_resp.json()["child_conversation_id"] == child_id

    # Toggle retained asset context flag on child
    ref_id = captured["asset_manifest"][0]["reference_id"]
    patch_resp = client.patch(
        f"/api/v1/chat/native-forks/{child_id}/assets/{ref_id}",
        json={"context_enabled": False, "scope_type": "global"},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["context_enabled"] is False

    # Promote temporary fork into explicit independent root
    promote_resp = client.post(
        f"/api/v1/chat/native-forks/{child_id}/promote-root",
        json={"title": "Independent Saved Root", "scope_type": "global"},
    )
    assert promote_resp.status_code == 200
    assert promote_resp.json()["root_id"] == child_id
    assert promote_resp.json()["temporary"] is False

    # Re-promoting an already durable fork or an ordinary root conversation is rejected (409)
    promote_again = client.post(
        f"/api/v1/chat/native-forks/{child_id}/promote-root",
        json={"title": "Should Fail", "scope_type": "global"},
    )
    assert promote_again.status_code == 409
    promote_ordinary = client.post(
        f"/api/v1/chat/native-forks/{conv_id}/promote-root",
        json={"title": "Should Also Fail", "scope_type": "global"},
    )
    assert promote_ordinary.status_code == 409

    # Fork-of-a-fork succeeds against the child conversation
    grand_capture = client.post(
        "/api/v1/chat/native-forks/capture",
        json={
            "view": {
                "view_session_id": "sess-2",
                "owner_key": owner_key,
                "conversation_id": child_id,
                "interpretation": {"kind": "parent_graph_v1"},
                "cursor": {"kind": "after_message", "message_id": exec_body["receipt"]["message_map"][msg_ids[-1]]},
                "selection_revision": 1,
            },
            "fidelity": "strict",
        },
    )
    assert grand_capture.status_code == 200, grand_capture.text
    gc = grand_capture.json()
    op2 = str(uuid.uuid4())
    req2 = {
        "protocol": gc["protocol"],
        "projection_version": gc["projection_version"],
        "owner_key": gc["owner_key"],
        "scope": gc["scope"],
        "source_conversation_id": gc["source_conversation_id"],
        "input": gc["input"],
        "retained_context_digest": gc["retained_context_digest"],
        "asset_manifest": gc["asset_manifest"],
        "fidelity": gc["fidelity"],
        "operation_id": op2,
        "child_title": "Grandchild Branch",
        "request_digest": "0" * 64,
    }
    req2["request_digest"] = native_fork_request_digest(NativeForkRequestV1.model_validate(req2))
    grand_exec = client.post("/api/v1/chat/native-forks", json={"request": req2})
    assert grand_exec.status_code == 200, grand_exec.text
    assert grand_exec.json()["state"] == "committed"

    # Burn child receipt via soft delete and verify 410 Gone (never recreates child)
    with db.transaction() as conn:
        db.native_forks.mark_child_gone("owner-1", child_id, conn=conn)
    gone_resp = client.post("/api/v1/chat/native-forks", json={"request": req_data})
    assert gone_resp.status_code == 410
    assert gone_resp.json()["detail"]["state"] == "gone"


def test_resolve_frozen_child_behavior_extracts_immutable_snapshot() -> None:
    bundle = {
        "version": 1,
        "state": "ready",
        "lineage": {"root_id": "root-1", "parent_conversation_id": "parent-1", "forked_from_message_id": "m2"},
        "assistant_binding": {
            "mode": "snapshot_v1",
            "child_id": "child-1",
            "assistant_id": "snapshot:child-1",
            "primary_participant_id": "p1",
            "display_name": "Frozen Ada",
            "snapshot_schema": "1",
            "snapshot_digest": "sha256:" + "a" * 64,
        },
        "behavior_snapshot": {
            "participants": [
                {
                    "participant_id": "p1",
                    "name": "Frozen Ada",
                    "system_prompt": "Stay mathematically rigorous.",
                    "world_books": [{"id": 7, "entries": [{"content": "Canon lore"}]}],
                }
            ]
        },
    }
    resolved = resolve_frozen_child_behavior(json.dumps(bundle))
    assert resolved is not None
    assert resolved["assistant_id"] == "snapshot:child-1"
    assert resolved["name"] == "Frozen Ada"
    assert resolved["system_prompt"] == "Stay mathematically rigorous."
    assert len(resolved["world_books"]) == 1
