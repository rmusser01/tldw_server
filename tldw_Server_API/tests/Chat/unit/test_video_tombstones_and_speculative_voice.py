"""Unit tests for M04-M05 Video Generation/Live Controls/Tombstones and M10 Speculative Voice (ADR-138)."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.chat_videos import router as chat_videos_router
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.Chat.native_fork_projection import (
    project_native_fork_context,
    project_native_fork_messages,
)
from tldw_Server_API.app.core.Chat.video_tombstone import (
    VIDEO_TOMBSTONE_KEY,
    build_video_tombstone,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.speculative_voice import (
    SpeculativeVoiceTurnCoordinator,
)

pytestmark = pytest.mark.unit


def _make_client():
    user = User(id=1, username="tester", email="t@example.com", is_active=True, roles=["user"])
    app = FastAPI()
    app.include_router(chat_videos_router, prefix="/api/v1")
    app.dependency_overrides[get_request_user] = lambda: user
    return TestClient(app)


def test_video_generation_explicit_save_copy_live_ephemeral_controls_and_fork_tombstone() -> None:
    client = _make_client()

    # 1. Video generation starts ephemeral with source-defined tombstone
    import base64
    from tldw_Server_API.app.api.v1.endpoints.chat_videos import _EPHEMERAL_GENERATIONS

    sample_mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
    gen = client.post(
        "/api/v1/videos/generations",
        json={
            "prompt": "Ocean waves at dusk",
            "duration_seconds": 5,
            "aspect_ratio": "16:9",
            "media_base64": base64.b64encode(sample_mp4).decode("ascii"),
        },
    )
    assert gen.status_code == 200, gen.text
    gen_body = gen.json()
    assert gen_body["persistence_mode"] == "ephemeral"
    assert gen_body["saved_copy_id"] is None
    assert gen_body["status"] == "ready"
    assert gen_body["playback_url"] == f"/api/v1/videos/generations/{gen_body['generation_id']}/media"
    assert gen_body[VIDEO_TOMBSTONE_KEY]["reason"] == "ephemeral_not_saved"

    # 2. Explicit save-copy promotes to durable copy that survives process restart!
    saved = client.post(
        f"/api/v1/videos/generations/{gen_body['generation_id']}/save-copy",
        json={"title": "Dusk Waves"},
    )
    assert saved.status_code == 200
    assert saved.json()["persistence_mode"] == "durable_copy"
    assert saved.json()["saved_copy_id"] is not None

    # Simulate worker restart clearing process-local memory -> durable copy & media still resolve!
    _EPHEMERAL_GENERATIONS.clear()
    fetched = client.get(f"/api/v1/videos/generations/{gen_body['generation_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["persistence_mode"] == "durable_copy"
    media_resp = client.get(f"/api/v1/videos/generations/{gen_body['generation_id']}/media")
    assert media_resp.status_code == 200
    assert media_resp.content == sample_mp4

    # 3. Live video session enforces zero byte persistence & clean pause/mute/stop
    live = client.post("/api/v1/videos/live/sessions", json={"source": "camera"})
    assert live.status_code == 200
    sid = live.json()["session_id"]
    assert live.json()["bytes_persisted"] == 0
    assert live.json()["ephemeral_only"] is True

    frame_ok = client.post(
        f"/api/v1/videos/live/sessions/{sid}/frame",
        json={"width": 640, "height": 360, "frame_seq": 1},
    ).json()
    assert frame_ok["accepted"] is True
    assert frame_ok["bytes_persisted"] == 0

    paused = client.post(
        f"/api/v1/videos/live/sessions/{sid}/control",
        json={"action": "pause"},
    ).json()
    assert paused["state"] == "paused"
    frame_paused = client.post(
        f"/api/v1/videos/live/sessions/{sid}/frame",
        json={"width": 640, "height": 360, "frame_seq": 2},
    ).json()
    assert frame_paused["accepted"] is False
    assert frame_paused["bytes_persisted"] == 0

    client.post(f"/api/v1/videos/live/sessions/{sid}/control", json={"action": "stop"})
    after_stop = client.post(
        f"/api/v1/videos/live/sessions/{sid}/frame",
        json={"width": 640, "height": 360, "frame_seq": 3},
    )
    assert after_stop.status_code == 410

    # 4. Source-defined video_tombstone_v1 survives native fork projection cleanly
    tombstone = build_video_tombstone(
        asset_id=gen_body["generation_id"],
        reason="transfer_unsupported",
        prompt_summary="Ocean waves at dusk",
        duration_seconds=5.0,
    )
    state = {
        "conversation": {"scope_type": "global", "workspace_id": None},
        "settings": None,
        "settings_present": False,
        "behavior_snapshot": {"status": "missing"},
    }
    rows = [
        {
            "id": "m1",
            "revision": "r1",
            "settled": True,
            "role": "assistant",
            "message": "Generated video preview.",
            "images": [],
            "tool_calls": [],
            "extra_metadata": {"sender_role": "assistant", VIDEO_TOMBSTONE_KEY: tombstone},
        }
    ]
    ctx = project_native_fork_context(state, rows, ())
    projected = project_native_fork_messages(rows, context=ctx)
    assert projected[0]["extra_metadata"][VIDEO_TOMBSTONE_KEY]["reason"] == "transfer_unsupported"


def test_speculative_voice_rollout_gating_authority_exclusion_and_single_winner_promotion(monkeypatch) -> None:
    # Default capability endpoint advertises 0% / disabled
    monkeypatch.delenv("TLDW_VOICE_SPECULATIVE_TURN_ENABLED", raising=False)
    monkeypatch.delenv("TLDW_VOICE_SPECULATIVE_ROLLOUT_PERCENT", raising=False)
    client = _make_client()
    caps = client.get("/api/v1/audio/voice/speculative-capabilities").json()
    assert caps["flag_key"] == "voice_speculative_turn_v1"
    assert caps["server_enabled"] is False
    assert caps["rollout_percentage"] == 0
    assert caps["cohort_eligible"] is False

    # Disabled coordinator rejects speculation
    off_coord = SpeculativeVoiceTurnCoordinator(server_enabled=False, rollout_percentage=0)
    a_off, reason_off = off_coord.start_attempt(turn_id="t0", hypothesis_text="hello", subject_id="u1")
    assert a_off is None
    assert reason_off == "rollout_disabled"

    # Enabled coordinator strictly blocks RAG, citations, and live executable tools (allows inert schemas only)
    coord = SpeculativeVoiceTurnCoordinator(server_enabled=True, rollout_percentage=100)
    assert coord.start_attempt(turn_id="t1", hypothesis_text="hi", subject_id="u1", rag_enabled=True)[1] == "retrieval_or_citation_authority_active"
    assert coord.start_attempt(turn_id="t1", hypothesis_text="hi", subject_id="u1", citation_grounding_required=True)[1] == "retrieval_or_citation_authority_active"
    assert coord.start_attempt(turn_id="t1", hypothesis_text="hi", subject_id="u1", executable_tools_enabled=True)[1] == "executable_tool_authority_active"

    # Inert tool schemas do NOT block speculation
    a1, err1 = coord.start_attempt(
        turn_id="t2",
        hypothesis_text="what time is it",
        subject_id="u1",
        executable_tools_enabled=True,
        inert_tool_schemas_only=True,
    )
    a2, err2 = coord.start_attempt(
        turn_id="t2",
        hypothesis_text="what time is it in tokyo",
        subject_id="u1",
    )
    assert a1 and a2 and err1 is None and err2 is None
    coord.append_output("t2", a1.attempt_id, text_delta="Superseded answer", audio_chunk=b"old-audio")
    coord.append_output("t2", a2.attempt_id, text_delta="It is afternoon in Tokyo.", audio_chunk=b"win-audio")

    # Commit promotes ONLY matching winning attempt (a2) and retracts a1 completely
    promoted = coord.commit_transcript("t2", "What time is it in Tokyo")
    assert promoted.promoted_attempt_id == a2.attempt_id
    assert promoted.canonical_text == "It is afternoon in Tokyo."
    assert promoted.canonical_audio_chunks == (b"win-audio",)
    assert a1.attempt_id in promoted.retracted_attempt_ids
    assert a1.buffered_text == []
    assert a1.buffered_audio_chunks == []

    # Mismatched commit retracts ALL attempts cleanly with zero leaked canonical output
    a3, _ = coord.start_attempt(turn_id="t3", hypothesis_text="draft hypothesis", subject_id="u1")
    assert a3
    coord.append_output("t3", a3.attempt_id, text_delta="Do not leak", audio_chunk=b"leak-audio")
    missed = coord.commit_transcript("t3", "completely different final utterance")
    assert missed.promoted_attempt_id is None
    assert missed.canonical_text is None
    assert missed.canonical_audio_chunks == ()
    assert a3.attempt_id in missed.retracted_attempt_ids

    # Enabled via config_sections env returns cohort_eligible=True at 100%
    monkeypatch.setenv("TLDW_VOICE_SPECULATIVE_TURN_ENABLED", "1")
    monkeypatch.setenv("TLDW_VOICE_SPECULATIVE_ROLLOUT_PERCENT", "100")
    caps_on = client.get("/api/v1/audio/voice/speculative-capabilities").json()
    assert caps_on["server_enabled"] is True
    assert caps_on["rollout_percentage"] == 100
    assert caps_on["cohort_eligible"] is True

    # Bounded session eviction prevents unbounded turn accumulation
    bounded = SpeculativeVoiceTurnCoordinator(
        server_enabled=True, rollout_percentage=100, max_tracked_turns=2
    )
    for idx in range(5):
        att, err = bounded.start_attempt(
            turn_id=f"turn-{idx}", hypothesis_text=f"h-{idx}", subject_id="u1"
        )
        assert att is not None and err is None
    assert len(bounded._attempts_by_turn) == 2


def test_video_generation_url_scheme_validation_and_size_bounds(monkeypatch) -> None:
    import base64
    from tldw_Server_API.app.api.v1.endpoints import chat_videos as chat_videos_ep

    client = _make_client()

    # Dangerous schemes are rejected with 422
    for bad_url in (
        "javascript:alert(1)",
        "data:video/mp4;base64,AAAA",
        "file:///etc/passwd",
        "//evil.example.com/payload.mp4",
    ):
        resp = client.post(
            "/api/v1/videos/generations",
            json={"prompt": "Sunset", "media_url": bad_url},
        )
        assert resp.status_code == 422, f"Expected 422 for {bad_url!r}, got {resp.status_code}"

    # Valid http(s) and server-relative /api/v1/ URLs are accepted
    ok_https = client.post(
        "/api/v1/videos/generations",
        json={"prompt": "Sunset", "media_url": "https://cdn.example.com/clip.mp4"},
    )
    assert ok_https.status_code == 200
    assert ok_https.json()["playback_url"] == "https://cdn.example.com/clip.mp4"

    ok_rel = client.post(
        "/api/v1/videos/generations",
        json={"prompt": "Sunset", "media_url": "/api/v1/videos/generations/vid-1/media"},
    )
    assert ok_rel.status_code == 200

    # Decoded payload size cap is enforced cleanly (422)
    monkeypatch.setattr(chat_videos_ep, "MAX_VIDEO_MEDIA_BYTES", 16)
    oversized = client.post(
        "/api/v1/videos/generations",
        json={
            "prompt": "Oversized",
            "media_base64": base64.b64encode(b"x" * 32).decode("ascii"),
        },
    )
    assert oversized.status_code == 422
    assert oversized.json()["detail"]["code"] == "video_media_too_large"
