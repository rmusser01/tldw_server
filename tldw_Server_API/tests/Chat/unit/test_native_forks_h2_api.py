"""Tests for ADR-050 H2 public native fork endpoints, rich assets, frozen snapshots, and recovery (B01-B03)."""

from __future__ import annotations

import base64
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import Response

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


def _capture_strict(client: TestClient, source_id: str, cursor_msg_id: str) -> Response:
    """Capture the selected ancestry without creating a child."""
    owner_key = client.get("/api/v1/chat/native-forks/capabilities").json()["owner_key"]
    return client.post(
        "/api/v1/chat/native-forks/capture",
        json={
            "view": {
                "view_session_id": f"sess-{uuid.uuid4().hex[:6]}",
                "owner_key": owner_key,
                "conversation_id": source_id,
                "interpretation": {"kind": "parent_graph_v1"},
                "cursor": {"kind": "after_message", "message_id": cursor_msg_id},
                "selection_revision": 1,
            },
            "fidelity": "strict",
        },
    )


def _capture_and_fork(client: TestClient, source_id: str, cursor_msg_id: str, title: str) -> tuple[str, dict]:
    cap_resp = _capture_strict(client, source_id, cursor_msg_id)
    assert cap_resp.status_code == 200, cap_resp.text
    cap = cap_resp.json()
    op_id = str(uuid.uuid4())
    req_data = {
        "protocol": cap["protocol"],
        "projection_version": cap["projection_version"],
        "owner_key": cap["owner_key"],
        "scope": cap["scope"],
        "source_conversation_id": cap["source_conversation_id"],
        "input": cap["input"],
        "retained_context_digest": cap["retained_context_digest"],
        "asset_manifest": cap["asset_manifest"],
        "fidelity": cap["fidelity"],
        "operation_id": op_id,
        "child_title": title,
        "request_digest": "0" * 64,
    }
    req_data["request_digest"] = native_fork_request_digest(NativeForkRequestV1.model_validate(req_data))
    exec_resp = client.post("/api/v1/chat/native-forks", json={"request": req_data})
    assert exec_resp.status_code == 200, exec_resp.text
    body = exec_resp.json()
    return body["child_conversation_id"], body["receipt"]["message_map"]


@pytest.mark.parametrize("prefix", [[], [{"state": "happy", "at_char": 0}, {"state": "joy", "at_char": 2}]])
def test_strict_fork_after_shortening_assistant_reply(tmp_path, prefix) -> None:
    """An edit invalidating the last cue must not poison capture or a subsequent fork."""
    client, db = _make_client(tmp_path)
    cid, (_, mid) = _seed_settled_conversation(db)
    other = {"sender_role": "assistant", "sender_name": "Ada"} if prefix else {}
    assert db.add_message_metadata(
        mid,
        extra={
            **other,
            "mood_label": "calm",
            "emote_events": [*prefix, {"state": "calm", "at_char": 6}],
        },
    )
    assert db.update_message(mid, {"content": "OK"}, expected_version=1)
    preserved = {**other, "emote_events": prefix, "mood_label": "joy"} if prefix else {}
    assert db.get_message_metadata(mid)["extra"] == preserved
    child, mapping = _capture_and_fork(client, cid, mid, "Short answer")
    copied = mapping[mid]
    assert db.get_message_by_id(copied)["content"] == "OK"
    assert (db.get_message_metadata(copied) or {}).get("extra", {}) == preserved
    _, next_mapping = _capture_and_fork(client, child, copied, "Another copy")
    assert (db.get_message_metadata(next_mapping[copied]) or {}).get("extra", {}) == preserved


def test_legacy_emote_offset_requires_exclusion_or_explicit_owner_edits(tmp_path: Path) -> None:
    """Strict capture leaves stale cues intact until the owner restores and shortens the reply."""
    client, db = _make_client(tmp_path)
    cid, (user_id, mid) = _seed_settled_conversation(db)
    original = db.get_message_by_id(mid)["content"]
    boundary = {"state": "joy", "at_char": 2}
    sender = {"sender_role": "assistant", "sender_name": "Ada"}
    stale = {
        **sender,
        "mood_label": "calm",
        "emote_events": [boundary, {"state": "calm", "at_char": 6}],
    }
    # Reconstruct an older server's text-only edit without bypassing today's edit checks.
    assert db.update_message(mid, {"content": "😀"}, expected_version=1)
    assert db.add_message_metadata(mid, extra=stale)

    rejected = _capture_strict(client, cid, mid)
    assert rejected.status_code == 409
    assert rejected.json()["detail"]["code"] == "unsupported_native_fork_metadata"
    _, earlier = _capture_and_fork(client, cid, user_id, "Before the reply")
    assert set(earlier) == {user_id}
    assert db.get_message_by_id(mid)["content"] == "😀"
    assert db.get_message_metadata(mid)["extra"] == stale

    assert db.update_message(mid, {"content": original}, expected_version=2)
    assert db.get_message_metadata(mid)["extra"] == stale
    assert db.update_message(mid, {"content": "😀"}, expected_version=3)
    expected = {**sender, "mood_label": "joy", "emote_events": [boundary]}
    assert db.get_message_metadata(mid)["extra"] == expected
    _, recovered = _capture_and_fork(client, cid, mid, "Recovered reply")
    assert db.get_message_by_id(recovered[mid])["content"] == "😀"
    assert db.get_message_metadata(recovered[mid])["extra"] == expected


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


def test_native_fork_propagates_asset_claims_and_references_surviving_parent_deletion(tmp_path) -> None:
    """Critical #2: child native_chat_asset_claims/references survive parent deletion and pass read_native_asset_context."""
    import hashlib

    from tldw_Server_API.app.core.Chat.native_fork_projection import AuthorizedNativeOwner
    from tldw_Server_API.app.core.Chat.native_fork_schemas import NativeScopeV1
    from tldw_Server_API.app.core.Sync_Contracts.blob_keys import namespace_storage_key

    client, db = _make_client(tmp_path)
    parent_id, msg_ids = _seed_settled_conversation(db, with_image=False)
    owner_key = client.get("/api/v1/chat/native-forks/capabilities").json()["owner_key"]
    owner = AuthorizedNativeOwner(client_id="owner-1", owner_key=owner_key, scope=NativeScopeV1(kind="global"))

    # Seed real native_chat_operations + candidate + confirmed quota + live claim + role-bearing reference on parent
    parent_op_id = str(uuid.uuid4())
    parent_cand_id = str(uuid.uuid4())
    parent_claim_id = str(uuid.uuid4())
    parent_asset_id = str(uuid.uuid4())
    parent_ref_id = str(uuid.uuid4())
    content_hash = hashlib.sha256(b"retained-pdf-bytes").hexdigest()
    ns_id = uuid.uuid4().hex
    upload_id = f"up-{uuid.uuid4().hex[:8]}"
    storage_key = namespace_storage_key(ns_id, "sha256:" + content_hash)
    ts = datetime.now(timezone.utc).isoformat()

    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO native_chat_operations "
            "(client_id, operation_kind, operation_id, owner_key, scope_type, workspace_id, "
            "request_digest, canonical_request_json, projection_version, state, attempt_generation, "
            "source_conversation_id, child_conversation_id, created_at, updated_at) "
            "VALUES ('owner-1', 'native_fork_v1', ?, ?, 'global', NULL, ?, '{}', 'native-fork-v1', "
            "'committed', 1, ?, ?, ?, ?)",
            (parent_op_id, owner_key, "a" * 64, parent_id, parent_id, ts, ts),
        )
        conn.execute(
            "INSERT INTO native_chat_asset_candidates "
            "(client_id, candidate_id, operation_kind, operation_id, owner_key, attempt_generation, "
            "storage_namespace_id, upload_id, expected_hash, expected_size_bytes, mime_type, "
            "representation, storage_key, state, created_at, updated_at) "
            "VALUES ('owner-1', ?, 'native_fork_v1', ?, ?, 1, ?, ?, ?, 18, 'application/pdf', "
            "'document_original_v1', ?, 'adopted', ?, ?)",
            (parent_cand_id, parent_op_id, owner_key, ns_id, upload_id, content_hash, storage_key, ts, ts),
        )
        conn.execute(
            "INSERT INTO native_chat_quota_intents "
            "(client_id, candidate_id, intent_kind, owner_key, size_bytes, state, created_at, updated_at) "
            "VALUES ('owner-1', ?, 'reserve', ?, 18, 'confirmed', ?, ?)",
            (parent_cand_id, owner_key, ts, ts),
        )
        conn.execute(
            "INSERT INTO native_chat_asset_claims "
            "(client_id, claim_id, owner_key, conversation_id, candidate_id, asset_id, asset_revision, "
            "content_hash, size_bytes, mime_type, representation, state, created_at, updated_at) "
            "VALUES ('owner-1', ?, ?, ?, ?, ?, 1, ?, 18, 'application/pdf', 'document_original_v1', 'live', ?, ?)",
            (parent_claim_id, owner_key, parent_id, parent_cand_id, parent_asset_id, content_hash, ts, ts),
        )
        conn.execute(
            "INSERT INTO native_chat_asset_references "
            "(client_id, reference_id, owner_key, conversation_id, claim_id, position, revision, "
            "context_enabled, role, created_at, updated_at) "
            "VALUES ('owner-1', ?, ?, ?, ?, 0, 1, 1, 'document_context', ?, ?)",
            (parent_ref_id, owner_key, parent_id, parent_claim_id, ts, ts),
        )

    # Fork parent -> child
    cap = client.post(
        "/api/v1/chat/native-forks/capture",
        json={
            "view": {
                "view_session_id": "sess-asset-1",
                "owner_key": owner_key,
                "conversation_id": parent_id,
                "interpretation": {"kind": "parent_graph_v1"},
                "cursor": {"kind": "after_message", "message_id": msg_ids[-1]},
                "selection_revision": 1,
            },
            "fidelity": "strict",
        },
    ).json()
    op_id = str(uuid.uuid4())
    req_data = {
        "protocol": cap["protocol"],
        "projection_version": cap["projection_version"],
        "owner_key": cap["owner_key"],
        "scope": cap["scope"],
        "source_conversation_id": cap["source_conversation_id"],
        "input": cap["input"],
        "retained_context_digest": cap["retained_context_digest"],
        "asset_manifest": cap["asset_manifest"],
        "fidelity": cap["fidelity"],
        "operation_id": op_id,
        "child_title": "Fork With Independent Asset Claims",
        "request_digest": "0" * 64,
    }
    req_data["request_digest"] = native_fork_request_digest(NativeForkRequestV1.model_validate(req_data))
    exec_resp = client.post("/api/v1/chat/native-forks", json={"request": req_data})
    assert exec_resp.status_code == 200, exec_resp.text
    child_id = exec_resp.json()["child_conversation_id"]

    # 1. read_native_asset_context succeeds on child BEFORE deleting parent
    with db.transaction() as conn:
        ctx_before = db.native_assets.read_native_asset_context(owner, child_id, conn=conn)
    assert len(ctx_before.asset_manifest) == 1
    entry_before = ctx_before.asset_manifest[0]
    assert entry_before.asset_id == parent_asset_id
    assert entry_before.role == "document_context"
    assert entry_before.context_enabled is True
    assert entry_before.reference_id != parent_ref_id

    # 2. Delete parent conversation and release parent's claim/references
    with db.transaction() as conn:
        conn.execute(
            "DELETE FROM native_chat_asset_references WHERE client_id = 'owner-1' AND conversation_id = ?",
            (parent_id,),
        )
        conn.execute(
            "UPDATE native_chat_asset_claims SET state = 'released' WHERE client_id = 'owner-1' AND conversation_id = ?",
            (parent_id,),
        )
        conn.execute("UPDATE conversations SET deleted = 1 WHERE id = ? AND client_id = 'owner-1'", (parent_id,))

    # 3. read_native_asset_context STILL succeeds on child AFTER parent deletion!
    with db.transaction() as conn:
        ctx_after = db.native_assets.read_native_asset_context(owner, child_id, conn=conn)
    assert len(ctx_after.asset_manifest) == 1
    assert ctx_after.asset_manifest[0].asset_id == parent_asset_id
    assert ctx_after.asset_manifest[0].role == "document_context"
    assert ctx_after.asset_manifest[0].reference_id == entry_before.reference_id


@pytest.mark.parametrize(("player", "pinned"), [(None, False), ("Kit", False), ("Kit", True)])
def test_character_fork_projects_history_context_and_supports_second_fork(tmp_path, player, pinned) -> None:
    """Critical #3: character fork persists valid snapshot_v1 binding, projects history context, and forks a second time."""
    from tldw_Server_API.app.core.Character_Chat.character_behavior_snapshot import build_behavior_snapshot
    from tldw_Server_API.app.core.Character_Chat.character_conversation_factory import (
        build_materialized_behavior_controls,
    )
    from tldw_Server_API.app.core.Chat.history_context import project_history_context
    from tldw_Server_API.app.core.DB_Management.chacha.conversation_resume_store import (
        build_materialized_behavior_settings,
    )
    from tldw_Server_API.tests.DB_Management.test_character_behavior_snapshot_migration import _snapshot

    client, db = _make_client(tmp_path)
    char_id = db.add_character_card(
        {
            "name": "Frozen Ada",
            "description": "Mathematician",
            "personality": "Rigorous",
            "scenario": "Analytical engine",
            "system_prompt": "Stay mathematically rigorous.",
            "first_message": "Hello!",
        }
    )
    assert char_id is not None

    payload = _snapshot().payload
    payload["participants"][0]["source"]["id"] = str(char_id)
    payload["participants"][0]["identity"]["name"] = "Frozen Ada"
    payload["participants"][0]["prompt"]["system_prompt"] = "Explain this to {{user}}."
    payload["participants"][0]["prompt"]["personality"] = "Rigorous"
    payload["participants"][0]["prompt"]["scenario"] = "Analytical engine"
    payload["participants"][0]["world_books"] = []
    payload["participants"][0]["default_memory"] = None
    snapshot = build_behavior_snapshot(payload)

    settings = {"model": "accepted-model", "provider": "openai"}
    if player:
        settings["roleplayPlayerName"] = player
    if pinned:
        settings["roleplayPlayerId"] = str(uuid.uuid4())
        settings["roleplayPlayerDescription"] = "Follows {{user}}."
    effective = {
        "provider": "openai",
        "model": "accepted-model",
        "sampling": {"temperature": 0.2, "top_p": 1.0, "repetition_penalty": 1.0, "stop": []},
    }
    envelope = build_materialized_behavior_settings(
        {
            "base_snapshot": {"schema_version": 1, "digest": snapshot.digest},
            "behavior_controls": build_materialized_behavior_controls(settings),
            "effective_completion": effective,
        }
    )
    settings["roleplayBehaviorV1"] = envelope
    settings["roleplayResumeV1"] = {
        "resumeEligible": True,
        "resumeIneligibleReason": None,
        "effectiveCompletion": effective,
    }

    conv_id = db.add_conversation(
        {"title": "Character Thread", "character_id": char_id, "client_id": "owner-1"}
    )
    assert conv_id
    with db.transaction() as conn:
        db.conversation_resume_store.put_behavior_snapshot(conv_id, snapshot, conn=conn)
        db.upsert_conversation_settings(conv_id, settings, conn=conn, expected_settings_version=0)
    m1 = db.add_message({"conversation_id": conv_id, "sender": "user", "content": "Prove it", "client_id": "owner-1"})
    m2 = db.add_message(
        {
            "conversation_id": conv_id,
            "sender": "Frozen Ada",
            "content": "Q.E.D.",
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

    emotes = {"mood_label": "calm", "emote_events": [{"state": "calm", "at_char": 0}]}
    db.add_message_metadata(m2, extra=emotes)

    # 1. Fork character conversation -> child
    child_id, child_map = _capture_and_fork(client, conv_id, m2, "Character Fork 1")
    copied = db.get_message_metadata(child_map[m2])["extra"]
    assert copied["mood_label"] == emotes["mood_label"]
    assert copied["emote_events"] == emotes["emote_events"]
    child_row = db.get_conversation_by_id(child_id)
    assert child_row is not None
    assert child_row["assistant_kind"] == "character"
    assert child_row["assistant_id"] == f"snapshot:{child_id}"
    assert child_row["character_id"] is None

    # Verify resolve_frozen_child_behavior reads the REAL native_fork_projection schema
    resolved_frozen = resolve_frozen_child_behavior(child_row["native_bundle_json"])
    assert resolved_frozen is not None
    assert resolved_frozen["name"] == "Frozen Ada"
    assert resolved_frozen["system_prompt"] == "Explain this to {{user}}."
    assert resolved_frozen["personality"] == "Rigorous"
    assert resolved_frozen["scenario"] == "Analytical engine"

    # Mutate/delete original character card to prove child fork is completely detached
    with db.transaction() as conn:
        conn.execute("UPDATE character_cards SET name = 'Mutated Name', deleted = 1 WHERE id = ?", (char_id,))

    # 2. project_history_context succeeds on the character fork without unsupported_history_context_* errors!
    with db.transaction() as conn:
        child_state = db.conversation_resume_store.get_roleplay_resume_state(
            child_id, conn=conn, owner_client_id="owner-1"
        )
    assert child_state["conversation"]["assistant_binding_mode"] == "snapshot_v1"
    card, char_db_id, ctx = project_history_context(child_state)
    assert card is not None and card["name"] == "Frozen Ada"
    assert char_db_id is None
    assert ctx["assistant_binding_mode"] == "snapshot_v1"
    assert ctx["assistant_id"] == f"snapshot:{child_id}"

    # 3. Forking the character fork a SECOND time succeeds and grandchild ALSO projects history context!
    grandchild_id, _ = _capture_and_fork(client, child_id, child_map[m2], "Character Fork 2")
    with db.transaction() as conn:
        grand_state = db.conversation_resume_store.get_roleplay_resume_state(
            grandchild_id, conn=conn, owner_client_id="owner-1"
        )
    assert grand_state["conversation"]["assistant_binding_mode"] == "snapshot_v1"
    g_card, g_char_id, g_ctx = project_history_context(grand_state)
    assert g_card is not None and g_card["name"] == "Frozen Ada"
    assert f"Explain this to {player or 'User'}." in g_card["system_prompt"]
    if pinned:
        assert settings["roleplayPlayerDescription"] in g_card["system_prompt"]
        assert grand_state["settings"]["roleplayPlayerId"] == settings["roleplayPlayerId"]
    if player:
        assert db.get_message_metadata(child_map[m1])["extra"]["roleplayPlayerName"] == player

        # Switching the child uses its frozen binding after the original card was deleted.
        from types import SimpleNamespace

        from tldw_Server_API.app.api.v1.endpoints.character_chat_sessions import _update_chat_settings_sync
        from tldw_Server_API.app.api.v1.schemas.chat_session_schemas import ChatSettingsUpdate

        patch = {"roleplayPlayerName": "Jo", "roleplayPlayerId": str(uuid.uuid4()), "roleplayPlayerDescription": ""}
        _update_chat_settings_sync(
            ChatSettingsUpdate(settings=patch), child_id, None, None, db, SimpleNamespace(id="owner-1"),
        )
        updated = db.conversation_resume_store.get_roleplay_resume_state(child_id, owner_client_id="owner-1")
        updated_card, _, _ = project_history_context(updated)
        assert "Explain this to Jo." in updated_card["system_prompt"]
        assert db.get_message_metadata(child_map[m1])["extra"]["roleplayPlayerName"] == player
    assert g_char_id is None
    assert g_ctx["assistant_binding_mode"] == "snapshot_v1"
