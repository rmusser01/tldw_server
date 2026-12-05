"""Chat Video Generation/Playback, Live Video Controls, Tombstones (M04-M05),
and Speculative Voice Rollout Capability endpoint (M10 / ADR-138).

Durable ``save-copy`` videos are persisted in a dedicated per-user SQLite
operational store (``chat_videos_durable.db``, zero ``ChaChaNotes_DB`` DDL
changes) with verified media asset storage on disk so saved copies survive
server restarts. Live video sessions remain strictly ephemeral with zero byte
persistence.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.Chat.video_tombstone import (
    VIDEO_TOMBSTONE_KEY,
    build_video_tombstone,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import (
    DatabasePaths,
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
_STORE_LOCK = threading.RLock()


class VideoGenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=2000)
    duration_seconds: float = Field(default=4.0, ge=1.0, le=60.0)
    aspect_ratio: str = Field(default="16:9", pattern=r"^(16:9|9:16|1:1|4:3)$")
    provider: str | None = Field(default=None, max_length=64)
    conversation_id: str | None = Field(default=None, max_length=256)
    media_base64: str | None = None
    media_url: str | None = Field(default=None, max_length=2048)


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
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _user_video_store_dir(user_id: str) -> Path:
    """Resolve the per-user operational directory for durable saved chat videos."""
    safe_uid = "".join(ch for ch in str(user_id) if ch.isalnum() or ch in ("-", "_")) or "default"
    base_dir = Path(DatabasePaths.resolve_user_db_base_dir()) / safe_uid / "chat_videos"
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir


def _connect_durable_db(user_id: str) -> sqlite3.Connection:
    db_path = _user_video_store_dir(user_id) / "chat_videos_durable.db"
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS durable_chat_videos (
            generation_id TEXT PRIMARY KEY,
            owner_user_id TEXT NOT NULL,
            saved_copy_id TEXT NOT NULL,
            conversation_id TEXT,
            title TEXT,
            prompt TEXT NOT NULL,
            duration_seconds REAL NOT NULL,
            aspect_ratio TEXT NOT NULL,
            provider TEXT NOT NULL,
            mime_type TEXT NOT NULL,
            status TEXT NOT NULL,
            media_path TEXT,
            playback_url TEXT,
            tombstone_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            saved_at TEXT NOT NULL
        )
        """
    )
    return conn


def _persist_durable_video(user_id: str, record: dict[str, Any], media_bytes: bytes | None) -> dict[str, Any]:
    """Durably persist a user-promoted chat video copy & optional media bytes to disk/SQLite."""
    store_dir = _user_video_store_dir(user_id)
    media_path: str | None = record.get("_media_path")
    if media_bytes is not None:
        blobs_dir = store_dir / "blobs"
        blobs_dir.mkdir(parents=True, exist_ok=True)
        asset_file = blobs_dir / f"{record['saved_copy_id']}.mp4"
        asset_file.write_bytes(media_bytes)
        media_path = str(asset_file)
    playback_url = record.get("playback_url")
    if media_path and Path(media_path).is_file():
        playback_url = f"/api/v1/videos/generations/{record['generation_id']}/media"
        record["status"] = "ready"
    record["playback_url"] = playback_url
    record["_media_path"] = media_path
    with _STORE_LOCK:
        with _connect_durable_db(user_id) as conn:
            conn.execute(
                """
                INSERT INTO durable_chat_videos (
                    generation_id, owner_user_id, saved_copy_id, conversation_id, title,
                    prompt, duration_seconds, aspect_ratio, provider, mime_type, status,
                    media_path, playback_url, tombstone_json, created_at, saved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(generation_id) DO UPDATE SET
                    title = excluded.title,
                    conversation_id = excluded.conversation_id,
                    status = excluded.status,
                    media_path = excluded.media_path,
                    playback_url = excluded.playback_url,
                    tombstone_json = excluded.tombstone_json,
                    saved_at = excluded.saved_at
                """,
                (
                    record["generation_id"],
                    str(user_id),
                    record["saved_copy_id"],
                    record.get("conversation_id"),
                    record.get("title"),
                    record["prompt"],
                    float(record["duration_seconds"]),
                    record["aspect_ratio"],
                    record["provider"],
                    record["mime_type"],
                    record["status"],
                    media_path,
                    playback_url,
                    json.dumps(record[VIDEO_TOMBSTONE_KEY], sort_keys=True),
                    record["created_at"],
                    record["saved_at"],
                ),
            )
    return record


def _load_durable_video(user_id: str, generation_id: str) -> dict[str, Any] | None:
    """Load a durably saved chat video copy from SQLite after process restart."""
    with _STORE_LOCK:
        with _connect_durable_db(user_id) as conn:
            row = conn.execute(
                "SELECT * FROM durable_chat_videos WHERE generation_id = ? AND owner_user_id = ?",
                (generation_id, str(user_id)),
            ).fetchone()
    if row is None:
        return None
    return {
        "generation_id": row["generation_id"],
        "owner_user_id": row["owner_user_id"],
        "conversation_id": row["conversation_id"],
        "title": row["title"],
        "prompt": row["prompt"],
        "duration_seconds": float(row["duration_seconds"]),
        "aspect_ratio": row["aspect_ratio"],
        "provider": row["provider"],
        "mime_type": row["mime_type"],
        "persistence_mode": "durable_copy",
        "saved_copy_id": row["saved_copy_id"],
        "status": row["status"],
        "playback_url": row["playback_url"],
        "_media_path": row["media_path"],
        "created_at": row["created_at"],
        "saved_at": row["saved_at"],
        VIDEO_TOMBSTONE_KEY: json.loads(row["tombstone_json"]),
    }


def _public_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in record.items()
        if k not in {"owner_user_id", "_media_path", "_ephemeral_media_bytes"}
    }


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
        "created_at": _utc_now(),
        VIDEO_TOMBSTONE_KEY: tombstone,
    }
    _EPHEMERAL_GENERATIONS[gen_id] = record
    return _public_record(record)


@router.get("/videos/generations/{generation_id}")
async def get_chat_video_generation(
    generation_id: str,
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Fetch an owned ephemeral or durably saved chat video generation record."""
    uid = str(current_user.id)
    record = _EPHEMERAL_GENERATIONS.get(generation_id)
    if record is not None and record["owner_user_id"] == uid:
        return _public_record(record)
    durable = await asyncio.to_thread(_load_durable_video, uid, generation_id)
    if durable is None:
        raise HTTPException(status_code=404, detail={"code": "video_generation_not_found"})
    return _public_record(durable)


@router.get("/videos/generations/{generation_id}/media")
async def get_chat_video_media(
    generation_id: str,
    current_user: User = Depends(get_request_user),
):
    """Serve verified stored video bytes for an owned chat video generation."""
    from fastapi.responses import Response

    uid = str(current_user.id)
    record = _EPHEMERAL_GENERATIONS.get(generation_id)
    if record is not None and record["owner_user_id"] == uid:
        ephemeral_bytes = record.get("_ephemeral_media_bytes")
        if isinstance(ephemeral_bytes, (bytes, bytearray)) and len(ephemeral_bytes) > 0:
            return Response(content=bytes(ephemeral_bytes), media_type=record["mime_type"])
        media_path = record.get("_media_path")
        if media_path and Path(media_path).is_file():
            return FileResponse(media_path, media_type=record["mime_type"])
    durable = await asyncio.to_thread(_load_durable_video, uid, generation_id)
    if durable is not None:
        media_path = durable.get("_media_path")
        if media_path and Path(media_path).is_file():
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
    record = _EPHEMERAL_GENERATIONS.get(generation_id)
    if record is None or record["owner_user_id"] != uid:
        durable = await asyncio.to_thread(_load_durable_video, uid, generation_id)
        if durable is None:
            raise HTTPException(status_code=404, detail={"code": "video_generation_not_found"})
        record = durable
    if not record.get("saved_copy_id"):
        record["saved_copy_id"] = f"vidcopy-{uuid.uuid4().hex[:16]}"
    record["persistence_mode"] = "durable_copy"
    record["title"] = body.title or record["prompt"][:120]
    if body.conversation_id is not None:
        record["conversation_id"] = body.conversation_id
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
    media_bytes = record.get("_ephemeral_media_bytes")
    persisted = await asyncio.to_thread(
        _persist_durable_video,
        uid,
        record,
        bytes(media_bytes) if isinstance(media_bytes, (bytes, bytearray)) else None,
    )
    return _public_record(persisted)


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
