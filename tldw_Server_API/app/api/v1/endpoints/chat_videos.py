"""Chat Video Generation/Playback, Live Video Controls, Tombstones (M04-M05),
and Speculative Voice Rollout Capability endpoint (M10 / ADR-138).

Durable ``save-copy`` videos are persisted via
``tldw_Server_API.app.core.Chat.video_generation_store`` in a dedicated
per-user SQLite operational store (zero ``ChaChaNotes_DB`` DDL changes). Live
video sessions remain strictly ephemeral with zero byte persistence.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import uuid
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.core.Chat import video_generation_store
from tldw_Server_API.app.core.Chat.video_generation_store import (
    _EPHEMERAL_GENERATIONS,
    _LIVE_VIDEO_SESSIONS,
    MAX_VIDEO_MEDIA_BASE64_CHARS,
    get_ephemeral_generation,
    is_regular_media_file,
    load_durable_video,
    persist_durable_video,
    public_live_session,
    public_video_record,
    store_ephemeral_generation,
    store_live_video_session,
    update_live_video_session,
    utc_now,
    validate_video_media_url,
)
from tldw_Server_API.app.core.Chat.video_tombstone import (
    VIDEO_TOMBSTONE_KEY,
    build_video_tombstone,
)
from tldw_Server_API.app.core.config_sections.audio import speculative_voice_turn_config
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.speculative_voice import (
    DEFAULT_SPECULATIVE_VOICE_ROLLOUT_PERCENT,
    SPECULATIVE_VOICE_FLAG_KEY,
    is_speculative_voice_rollout_enabled,
)

router = APIRouter(tags=["chat-videos-and-speculative-voice"])


class VideoGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=2000)
    duration_seconds: float = Field(default=4.0, ge=1.0, le=60.0)
    aspect_ratio: str = Field(default="16:9", pattern=r"^(16:9|9:16|1:1|4:3)$")
    provider: str | None = Field(default=None, max_length=64)
    conversation_id: str | None = Field(default=None, max_length=256)
    media_base64: str | None = Field(default=None, max_length=MAX_VIDEO_MEDIA_BASE64_CHARS)
    media_url: str | None = Field(default=None, max_length=2048)

    @field_validator("media_url")
    @classmethod
    def _validate_media_url(cls, value: str | None) -> str | None:
        return validate_video_media_url(value)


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


@router.post("/videos/generations")
async def create_chat_video_generation(
    body: VideoGenerationRequest,
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Create an ephemeral chat video generation preview with source-defined tombstone metadata."""
    gen_id = f"vid-{uuid.uuid4().hex[:16]}"
    ephemeral_bytes: bytes | None = None
    if body.media_base64:
        try:
            ephemeral_bytes = base64.b64decode(body.media_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(
                status_code=422,
                detail={"code": "invalid_video_media", "message": "Invalid base64 video payload."},
            ) from exc
        if len(ephemeral_bytes) > video_generation_store.MAX_VIDEO_MEDIA_BYTES:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "video_media_too_large",
                    "message": f"Decoded video payload exceeds maximum size of {video_generation_store.MAX_VIDEO_MEDIA_BYTES} bytes.",
                },
            )

    has_media = ephemeral_bytes is not None or bool(body.media_url)
    playback_url = (
        f"/api/v1/videos/generations/{gen_id}/media"
        if ephemeral_bytes is not None
        else (body.media_url if body.media_url else None)
    )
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
        "status": "ready" if has_media else "pending_media",
        "playback_url": playback_url,
        "_ephemeral_media_bytes": ephemeral_bytes,
        "created_at": utc_now(),
        VIDEO_TOMBSTONE_KEY: tombstone,
    }
    store_ephemeral_generation(gen_id, record)
    return public_video_record(record)


@router.get("/videos/generations/{generation_id}")
async def get_chat_video_generation(
    generation_id: str,
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Fetch an owned ephemeral or durably saved chat video generation record."""
    uid = str(current_user.id)
    record = get_ephemeral_generation(generation_id, uid)
    if record is not None:
        return public_video_record(record)
    durable = await asyncio.to_thread(load_durable_video, uid, generation_id)
    if durable is None:
        raise HTTPException(status_code=404, detail={"code": "video_generation_not_found"})
    return public_video_record(durable)


@router.get("/videos/generations/{generation_id}/media")
async def get_chat_video_media(
    generation_id: str,
    current_user: User = Depends(get_request_user),
):
    """Serve verified stored video bytes for an owned chat video generation."""
    uid = str(current_user.id)
    record = get_ephemeral_generation(generation_id, uid)
    if record is not None:
        ephemeral_bytes = record.get("_ephemeral_media_bytes")
        if isinstance(ephemeral_bytes, (bytes, bytearray)) and len(ephemeral_bytes) > 0:
            return Response(content=bytes(ephemeral_bytes), media_type=record["mime_type"])
        media_path = record.get("_media_path")
        if media_path and await asyncio.to_thread(is_regular_media_file, media_path):
            return FileResponse(media_path, media_type=record["mime_type"])
    durable = await asyncio.to_thread(load_durable_video, uid, generation_id)
    if durable is not None:
        media_path = durable.get("_media_path")
        if media_path and await asyncio.to_thread(is_regular_media_file, media_path):
            return FileResponse(media_path, media_type=durable["mime_type"])
    raise HTTPException(status_code=404, detail={"code": "video_media_not_available"})


@router.post("/videos/generations/{generation_id}/save-copy")
async def save_chat_video_copy(
    generation_id: str,
    body: VideoSaveCopyRequest,
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Explicitly promote an ephemeral generated video into a durable user-owned copy."""
    uid = str(current_user.id)
    record = get_ephemeral_generation(generation_id, uid)
    if record is None:
        durable = await asyncio.to_thread(load_durable_video, uid, generation_id)
        if durable is None:
            raise HTTPException(status_code=404, detail={"code": "video_generation_not_found"})
        record = durable
    if not record.get("saved_copy_id"):
        record["saved_copy_id"] = f"vidcopy-{uuid.uuid4().hex[:16]}"
    record["persistence_mode"] = "durable_copy"
    record["title"] = body.title or record["prompt"][:120]
    if body.conversation_id is not None:
        record["conversation_id"] = body.conversation_id
    record["saved_at"] = utc_now()
    # Durable copy still includes a transfer_unsupported tombstone template for non-video export targets.
    record[VIDEO_TOMBSTONE_KEY] = build_video_tombstone(
        asset_id=record["saved_copy_id"],
        reason="transfer_unsupported",
        prompt_summary=record["prompt"],
        duration_seconds=record["duration_seconds"],
        mime_type=record["mime_type"],
        source_origin=record["provider"],
    )
    media_bytes = record.get("_ephemeral_media_bytes")
    persisted = await asyncio.to_thread(
        persist_durable_video,
        uid,
        dict(record),
        bytes(media_bytes) if isinstance(media_bytes, (bytes, bytearray)) else None,
    )
    store_ephemeral_generation(generation_id, persisted)
    return public_video_record(persisted)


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
        "created_at": utc_now(),
    }
    store_live_video_session(session_id, session)
    return public_live_session(session)


@router.post("/videos/live/sessions/{session_id}/control")
async def control_live_video_session(
    session_id: str,
    body: LiveVideoControlRequest,
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Apply pause/resume/mute_video/unmute_video/stop controls to an owned live video session."""
    outcome, session = update_live_video_session(
        session_id,
        str(current_user.id),
        action=body.action,
    )
    if outcome == "stopped":
        raise HTTPException(status_code=410, detail={"code": "live_video_session_stopped"})
    if outcome == "not_found" or session is None:
        raise HTTPException(status_code=404, detail={"code": "live_video_session_not_found"})
    return public_live_session(session)


@router.post("/videos/live/sessions/{session_id}/frame")
async def ingest_live_video_frame_ephemeral(
    session_id: str,
    body: LiveVideoFrameAckRequest,
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Acknowledge one live video frame metadata tick with guaranteed zero byte persistence."""
    outcome, session = update_live_video_session(
        session_id,
        str(current_user.id),
        frame_tick=True,
    )
    if outcome == "stopped":
        raise HTTPException(status_code=410, detail={"code": "live_video_session_stopped"})
    if outcome == "not_found" or session is None:
        raise HTTPException(status_code=404, detail={"code": "live_video_session_not_found"})
    if outcome == "paused_or_muted":
        return {
            "session_id": session_id,
            "accepted": False,
            "reason": "session_paused_or_muted",
            "bytes_persisted": 0,
            "ephemeral_only": True,
        }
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
    server_enabled, rollout_pct = speculative_voice_turn_config(
        default_rollout_percent=DEFAULT_SPECULATIVE_VOICE_ROLLOUT_PERCENT,
    )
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


__all__ = [
    "_EPHEMERAL_GENERATIONS",
    "_LIVE_VIDEO_SESSIONS",
    "router",
]
