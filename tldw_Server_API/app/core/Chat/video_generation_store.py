"""Core operational store for Chat Video Generation, Live Video Controls, and Tombstones (M04-M05 / ADR-138).

Durable ``save-copy`` videos are persisted in a dedicated per-user SQLite
operational store (``chat_videos_durable.db``, zero ``ChaChaNotes_DB`` DDL
changes) with verified media asset storage on disk so saved copies survive
server restarts. Ephemeral previews and live video sessions are strictly
bounded in memory with lock-protected LRU/TTL eviction and zero live-frame
byte persistence.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from tldw_Server_API.app.core.Chat.video_tombstone import VIDEO_TOMBSTONE_KEY
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

MAX_VIDEO_MEDIA_BYTES = 25 * 1024 * 1024  # 25 MiB decoded cap
# Base64 expands 3 bytes to 4 chars (+ padding/whitespace margin).
MAX_VIDEO_MEDIA_BASE64_CHARS = ((MAX_VIDEO_MEDIA_BYTES + 2) // 3) * 4 + 1024
MAX_EPHEMERAL_GENERATIONS = 256
MAX_LIVE_VIDEO_SESSIONS = 256
EPHEMERAL_ENTRY_TTL_SECONDS = 3600.0

# Owner-scoped bounded in-memory ephemeral video generation & live video session registries.
# Live frame bytes are NEVER persisted to disk or database.
_EPHEMERAL_GENERATIONS: OrderedDict[str, dict[str, Any]] = OrderedDict()
_LIVE_VIDEO_SESSIONS: OrderedDict[str, dict[str, Any]] = OrderedDict()
_STORE_LOCK = threading.RLock()


def utc_now() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def validate_video_media_url(url: str | None) -> str | None:
    """Validate optional external/relative video media URLs (http/https or /api/v1/ only)."""
    if url is None:
        return None
    cleaned = url.strip()
    if not cleaned:
        return None
    if cleaned.startswith("/api/v1/"):
        if cleaned.startswith("//") or "\\" in cleaned or any(ord(ch) < 32 for ch in cleaned):
            raise ValueError("media_url must be a valid http(s) URL or server-relative /api/v1/ path.")
        return cleaned
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc):
        return cleaned
    raise ValueError("media_url must use http://, https://, or a server-relative /api/v1/ path.")


def _prune_bounded_registry(
    registry: OrderedDict[str, dict[str, Any]],
    *,
    max_entries: int,
    ttl_seconds: float,
    now_mono: float | None = None,
) -> None:
    """Evict expired entries first, then oldest entries beyond ``max_entries`` (caller holds lock)."""
    now = time.monotonic() if now_mono is None else now_mono
    expired_keys = [
        key
        for key, entry in registry.items()
        if (now - float(entry.get("_touched_mono", now))) > ttl_seconds
    ]
    for key in expired_keys:
        registry.pop(key, None)
    while len(registry) > max_entries:
        registry.popitem(last=False)


def store_ephemeral_generation(gen_id: str, record: dict[str, Any]) -> None:
    """Insert/refresh an ephemeral video generation record in the bounded registry."""
    now = time.monotonic()
    entry = dict(record)
    entry["_touched_mono"] = now
    with _STORE_LOCK:
        _EPHEMERAL_GENERATIONS[gen_id] = entry
        _EPHEMERAL_GENERATIONS.move_to_end(gen_id)
        _prune_bounded_registry(
            _EPHEMERAL_GENERATIONS,
            max_entries=MAX_EPHEMERAL_GENERATIONS,
            ttl_seconds=EPHEMERAL_ENTRY_TTL_SECONDS,
            now_mono=now,
        )


def get_ephemeral_generation(gen_id: str, owner_user_id: str) -> dict[str, Any] | None:
    """Fetch a shallow copy of an owned ephemeral generation record if present and unexpired."""
    now = time.monotonic()
    with _STORE_LOCK:
        _prune_bounded_registry(
            _EPHEMERAL_GENERATIONS,
            max_entries=MAX_EPHEMERAL_GENERATIONS,
            ttl_seconds=EPHEMERAL_ENTRY_TTL_SECONDS,
            now_mono=now,
        )
        record = _EPHEMERAL_GENERATIONS.get(gen_id)
        if record is None or record.get("owner_user_id") != owner_user_id:
            return None
        record["_touched_mono"] = now
        _EPHEMERAL_GENERATIONS.move_to_end(gen_id)
        return dict(record)


def store_live_video_session(session_id: str, session: dict[str, Any]) -> None:
    """Insert/refresh a live video session in the bounded registry."""
    now = time.monotonic()
    entry = dict(session)
    entry["_touched_mono"] = now
    with _STORE_LOCK:
        _LIVE_VIDEO_SESSIONS[session_id] = entry
        _LIVE_VIDEO_SESSIONS.move_to_end(session_id)
        _prune_bounded_registry(
            _LIVE_VIDEO_SESSIONS,
            max_entries=MAX_LIVE_VIDEO_SESSIONS,
            ttl_seconds=EPHEMERAL_ENTRY_TTL_SECONDS,
            now_mono=now,
        )


def update_live_video_session(
    session_id: str,
    owner_user_id: str,
    *,
    action: str | None = None,
    frame_tick: bool = False,
) -> tuple[str, dict[str, Any] | None]:
    """Atomically apply a control action or frame tick to an owned live video session."""
    now = time.monotonic()
    with _STORE_LOCK:
        _prune_bounded_registry(
            _LIVE_VIDEO_SESSIONS,
            max_entries=MAX_LIVE_VIDEO_SESSIONS,
            ttl_seconds=EPHEMERAL_ENTRY_TTL_SECONDS,
            now_mono=now,
        )
        session = _LIVE_VIDEO_SESSIONS.get(session_id)
        if session is None or session.get("owner_user_id") != owner_user_id:
            return "not_found", None
        session["_touched_mono"] = now
        _LIVE_VIDEO_SESSIONS.move_to_end(session_id)
        if action is not None:
            if session["state"] == "stopped" and action != "stop":
                return "stopped", None
            if action == "pause":
                session["state"] = "paused"
            elif action == "resume":
                session["state"] = "active"
            elif action == "mute_video":
                session["video_muted"] = True
            elif action == "unmute_video":
                session["video_muted"] = False
            elif action == "stop":
                session["state"] = "stopped"
            session["updated_at"] = utc_now()
            return "ok", dict(session)
        if frame_tick:
            if session["state"] == "stopped":
                return "stopped", None
            if session["state"] == "paused" or session["video_muted"]:
                return "paused_or_muted", dict(session)
            session["frames_processed"] += 1
            return "accepted", dict(session)
        return "ok", dict(session)


def public_video_record(record: dict[str, Any]) -> dict[str, Any]:
    """Strip internal/private keys before serializing a video generation record."""
    return {
        k: v
        for k, v in record.items()
        if k not in {"owner_user_id", "_media_path", "_ephemeral_media_bytes", "_touched_mono"}
    }


def public_live_session(session: dict[str, Any]) -> dict[str, Any]:
    """Strip internal/private keys before serializing a live video session."""
    return {
        k: v
        for k, v in session.items()
        if k not in {"owner_user_id", "_touched_mono"}
    }


def is_regular_media_file(media_path: str | None) -> bool:
    """Return True iff ``media_path`` points to an existing regular file on disk."""
    return media_path is not None and bool(media_path) and Path(media_path).is_file()


def _user_video_store_dir(user_id: str | int) -> Path:
    """Resolve the per-user operational directory for durable saved chat videos."""
    user_base = DatabasePaths.get_user_base_directory(user_id)
    base_dir = user_base / "chat_videos"
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir


def _connect_durable_db(user_id: str | int) -> sqlite3.Connection:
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


def persist_durable_video(
    user_id: str | int,
    record: dict[str, Any],
    media_bytes: bytes | None,
) -> dict[str, Any]:
    """Durably persist a user-promoted chat video copy & optional media bytes to disk/SQLite."""
    # Work on a shallow copy so calling across worker threads never races with request dicts.
    working = dict(record)
    store_dir = _user_video_store_dir(user_id)
    media_path: str | None = working.get("_media_path")
    if media_bytes is not None:
        blobs_dir = store_dir / "blobs"
        blobs_dir.mkdir(parents=True, exist_ok=True)
        asset_file = blobs_dir / f"{working['saved_copy_id']}.mp4"
        asset_file.write_bytes(media_bytes)
        media_path = str(asset_file)
    playback_url = working.get("playback_url")
    if media_path and Path(media_path).is_file():
        playback_url = f"/api/v1/videos/generations/{working['generation_id']}/media"
        working["status"] = "ready"
    working["playback_url"] = playback_url
    working["_media_path"] = media_path
    with _STORE_LOCK:
        with contextlib.closing(_connect_durable_db(user_id)) as conn:
            with conn:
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
                        working["generation_id"],
                        str(user_id),
                        working["saved_copy_id"],
                        working.get("conversation_id"),
                        working.get("title"),
                        working["prompt"],
                        float(working["duration_seconds"]),
                        working["aspect_ratio"],
                        working["provider"],
                        working["mime_type"],
                        working["status"],
                        media_path,
                        playback_url,
                        json.dumps(working[VIDEO_TOMBSTONE_KEY], sort_keys=True),
                        working["created_at"],
                        working["saved_at"],
                    ),
                )
    return working


def load_durable_video(user_id: str | int, generation_id: str) -> dict[str, Any] | None:
    """Load a durably saved chat video copy from SQLite after process restart."""
    with _STORE_LOCK:
        with contextlib.closing(_connect_durable_db(user_id)) as conn:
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


__all__ = [
    "EPHEMERAL_ENTRY_TTL_SECONDS",
    "MAX_EPHEMERAL_GENERATIONS",
    "MAX_LIVE_VIDEO_SESSIONS",
    "MAX_VIDEO_MEDIA_BASE64_CHARS",
    "MAX_VIDEO_MEDIA_BYTES",
    "_EPHEMERAL_GENERATIONS",
    "_LIVE_VIDEO_SESSIONS",
    "_STORE_LOCK",
    "get_ephemeral_generation",
    "is_regular_media_file",
    "load_durable_video",
    "persist_durable_video",
    "public_live_session",
    "public_video_record",
    "store_ephemeral_generation",
    "store_live_video_session",
    "update_live_video_session",
    "utc_now",
    "validate_video_media_url",
]
