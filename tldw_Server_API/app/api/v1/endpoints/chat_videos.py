"""Chat Video Generation/Playback, Live Video Controls, Tombstones (M04-M05),
and Speculative Voice Rollout Capability endpoint (M10 / ADR-138).
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.Chat.video_tombstone import (
    VIDEO_TOMBSTONE_KEY,
    build_video_tombstone,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.speculative_voice import (
    DEFAULT_SPECULATIVE_VOICE_ROLLOUT_PERCENT,
    SPECULATIVE_VOICE_FLAG_KEY,
    is_speculative_voice_rollout_enabled,
)

router = APIRouter(tags=["chat-videos-and-speculative-voice"])

# Owner-scoped in-memory ephemeral video generation & live video session registries.
# Live frame bytes are NEVER persisted to disk or database.
_EPHEMERAL_GENERATIONS: dict[str, dict[str, Any]] = {}
_LIVE_VIDEO_SESSIONS: dict[str, dict[str, Any]] = {}


class VideoGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=2000)
    duration_seconds: float = Field(default=4.0, ge=1.0, le=60.0)
    aspect_ratio: str = Field(default="16:9", pattern=r"^(16:9|9:16|1:1|4:3)$")
    provider: str | None = Field(default=None, max_length=64)
    conversation_id: str | None = Field(default=None, max_length=256)


class VideoSaveCopyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, min_length=1, max_length=200)
    conversation_id: str | None = Field(default=None, max_length=256)


class LiveVideoSessionCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_id: str | None = Field(default=None, max_length=256)
    source: Literal["camera", "screen"] = "camera"


class LiveVideoControlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["pause", "resume", "mute_video", "unmute_video", "stop"]


class LiveVideoFrameAckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    width: int = Field(ge=1, le=7680)
    height: int = Field(ge=1, le=4320)
    frame_seq: int = Field(ge=0)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@router.post("/videos/generations")
async def create_chat_video_generation(
    body: VideoGenerationRequest,
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Create an ephemeral chat video generation preview with source-defined tombstone metadata."""
    gen_id = f"vid-{uuid.uuid4().hex[:16]}"
    tombstone = build_video_tombstone(
        asset_id=gen_id,
        reason="ephemeral_not_saved",
        prompt_summary=body.prompt,
        duration_seconds=body.duration_seconds,
        mime_type="video/mp4",
        source_origin=body.provider or "chat_video_generation",
    )
    record: dict[str, Any] = {
        "generation_id": gen_id,
        "owner_user_id": str(current_user.id),
        "conversation_id": body.conversation_id,
        "prompt": body.prompt,
        "duration_seconds": body.duration_seconds,
        "aspect_ratio": body.aspect_ratio,
        "provider": body.provider or "local_preview",
        "mime_type": "video/mp4",
        "persistence_mode": "ephemeral",
        "saved_copy_id": None,
        "status": "ready",
        "created_at": _utc_now(),
        VIDEO_TOMBSTONE_KEY: tombstone,
    }
    _EPHEMERAL_GENERATIONS[gen_id] = record
    return {k: v for k, v in record.items() if k != "owner_user_id"}


@router.post("/videos/generations/{generation_id}/save-copy")
async def save_chat_video_copy(
    generation_id: str,
    body: VideoSaveCopyRequest,
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Explicitly promote an ephemeral generated video into a durable user-owned copy."""
    record = _EPHEMERAL_GENERATIONS.get(generation_id)
    if record is None or record["owner_user_id"] != str(current_user.id):
        raise HTTPException(status_code=404, detail={"code": "video_generation_not_found"})
    if not record["saved_copy_id"]:
        record["saved_copy_id"] = f"vidcopy-{uuid.uuid4().hex[:16]}"
    record["persistence_mode"] = "durable_copy"
    record["title"] = body.title or record["prompt"][:120]
    record["saved_at"] = _utc_now()
    # Durable copy still includes a transfer_unsupported tombstone template for non-video export targets.
    record[VIDEO_TOMBSTONE_KEY] = build_video_tombstone(
        asset_id=record["saved_copy_id"],
        reason="transfer_unsupported",
        prompt_summary=record["prompt"],
        duration_seconds=record["duration_seconds"],
        mime_type=record["mime_type"],
        source_origin=record["provider"],
    )
    return {k: v for k, v in record.items() if k != "owner_user_id"}


@router.post("/videos/live/sessions")
async def start_live_video_session(
    body: LiveVideoSessionCreateRequest,
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Start an ephemeral live video session whose frame bytes are never persisted."""
    session_id = f"livevid-{uuid.uuid4().hex[:16]}"
    session = {
        "session_id": session_id,
        "owner_user_id": str(current_user.id),
        "conversation_id": body.conversation_id,
        "source": body.source,
        "state": "active",
        "video_muted": False,
        "ephemeral_only": True,
        "bytes_persisted": 0,
        "frames_processed": 0,
        "created_at": _utc_now(),
    }
    _LIVE_VIDEO_SESSIONS[session_id] = session
    return {k: v for k, v in session.items() if k != "owner_user_id"}


@router.post("/videos/live/sessions/{session_id}/control")
async def control_live_video_session(
    session_id: str,
    body: LiveVideoControlRequest,
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Apply pause/resume/mute_video/unmute_video/stop controls to an owned live video session."""
    session = _LIVE_VIDEO_SESSIONS.get(session_id)
    if session is None or session["owner_user_id"] != str(current_user.id):
        raise HTTPException(status_code=404, detail={"code": "live_video_session_not_found"})
    if session["state"] == "stopped" and body.action != "stop":
        raise HTTPException(status_code=410, detail={"code": "live_video_session_stopped"})

    if body.action == "pause":
        session["state"] = "paused"
    elif body.action == "resume":
        session["state"] = "active"
    elif body.action == "mute_video":
        session["video_muted"] = True
    elif body.action == "unmute_video":
        session["video_muted"] = False
    elif body.action == "stop":
        session["state"] = "stopped"
    session["updated_at"] = _utc_now()
    return {k: v for k, v in session.items() if k != "owner_user_id"}


@router.post("/videos/live/sessions/{session_id}/frame")
async def ingest_live_video_frame_ephemeral(
    session_id: str,
    body: LiveVideoFrameAckRequest,
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Acknowledge one live video frame metadata tick with guaranteed zero byte persistence."""
    session = _LIVE_VIDEO_SESSIONS.get(session_id)
    if session is None or session["owner_user_id"] != str(current_user.id):
        raise HTTPException(status_code=404, detail={"code": "live_video_session_not_found"})
    if session["state"] == "stopped":
        raise HTTPException(status_code=410, detail={"code": "live_video_session_stopped"})
    if session["state"] == "paused" or session["video_muted"]:
        return {
            "session_id": session_id,
            "accepted": False,
            "reason": "session_paused_or_muted",
            "bytes_persisted": 0,
            "ephemeral_only": True,
        }
    session["frames_processed"] += 1
    return {
        "session_id": session_id,
        "accepted": True,
        "frame_seq": body.frame_seq,
        "bytes_persisted": 0,
        "ephemeral_only": True,
    }


@router.get("/audio/voice/speculative-capabilities")
async def get_speculative_voice_capabilities(
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Expose explicit M10 rollout gating state for speculative voice turns (default 0% / off)."""
    server_enabled = os.getenv("TLDW_VOICE_SPECULATIVE_TURN_ENABLED", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    try:
        rollout_pct = int(
            os.getenv(
                "TLDW_VOICE_SPECULATIVE_ROLLOUT_PERCENT",
                str(DEFAULT_SPECULATIVE_VOICE_ROLLOUT_PERCENT),
            )
        )
    except ValueError:
        rollout_pct = DEFAULT_SPECULATIVE_VOICE_ROLLOUT_PERCENT
    rollout_pct = max(0, min(100, rollout_pct))
    eligible = is_speculative_voice_rollout_enabled(
        subject_id=str(current_user.id),
        rollout_percentage=rollout_pct,
        server_enabled=server_enabled,
    )
    return {
        "flag_key": SPECULATIVE_VOICE_FLAG_KEY,
        "server_enabled": server_enabled,
        "rollout_percentage": rollout_pct,
        "cohort_eligible": eligible,
        "blocked_on_rag": True,
        "blocked_on_citations": True,
        "blocked_on_executable_tools": True,
    }
