"""Source-defined video tombstone schema and validation (M04-M05 / ADR-138).

Whenever an ephemeral chat video was not explicitly saved via ``save_copy``, or
video media cannot be transferred across fork, backup, or Sync v2 boundaries,
messages retain a canonical ``video_tombstone_v1`` object inside
``message_metadata.extra_json`` so clients render an honest tombstone card rather
than a broken player or silent omission.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

VIDEO_TOMBSTONE_KEY = "video_tombstone_v1"

VideoTombstoneReason = Literal[
    "ephemeral_not_saved",
    "transfer_unsupported",
    "expired",
    "provider_unavailable",
]

_ALLOWED_REASONS = frozenset(
    {
        "ephemeral_not_saved",
        "transfer_unsupported",
        "expired",
        "provider_unavailable",
    }
)
_ALLOWED_FIELDS = frozenset(
    {
        "version",
        "asset_id",
        "reason",
        "prompt_summary",
        "duration_seconds",
        "mime_type",
        "source_origin",
        "recoverable",
    }
)


class VideoTombstoneError(ValueError):
    """Raised when a video_tombstone_v1 metadata payload is malformed."""


def build_video_tombstone(
    *,
    asset_id: str,
    reason: VideoTombstoneReason,
    prompt_summary: str | None = None,
    duration_seconds: float | None = None,
    mime_type: str = "video/mp4",
    source_origin: str = "chat_video_generation",
) -> dict[str, Any]:
    """Build a canonical source-defined ``video_tombstone_v1`` payload."""
    if not isinstance(asset_id, str) or not asset_id.strip():
        raise VideoTombstoneError("asset_id must be a non-empty string")
    if reason not in _ALLOWED_REASONS:
        raise VideoTombstoneError(f"Unsupported video tombstone reason: {reason!r}")
    payload: dict[str, Any] = {
        "version": 1,
        "asset_id": asset_id.strip()[:256],
        "reason": reason,
        "mime_type": (mime_type or "video/mp4").strip()[:128],
        "source_origin": (source_origin or "chat_video_generation").strip()[:128],
        "recoverable": False,
    }
    if isinstance(prompt_summary, str) and prompt_summary.strip():
        payload["prompt_summary"] = prompt_summary.strip()[:512]
    if isinstance(duration_seconds, (int, float)) and not isinstance(duration_seconds, bool) and duration_seconds >= 0:
        payload["duration_seconds"] = round(float(duration_seconds), 3)
    return payload


def validate_video_tombstone(value: Any) -> dict[str, Any]:
    """Validate and normalize a ``video_tombstone_v1`` metadata dict."""
    if not isinstance(value, Mapping):
        raise VideoTombstoneError("video_tombstone_v1 must be an object")
    unknown = set(value) - _ALLOWED_FIELDS
    if unknown:
        raise VideoTombstoneError(f"Unsupported video_tombstone_v1 keys: {', '.join(sorted(map(str, unknown)))}")
    if value.get("version") != 1:
        raise VideoTombstoneError("video_tombstone_v1.version must be 1")
    return build_video_tombstone(
        asset_id=value.get("asset_id"),  # type: ignore[arg-type]  # The builder validates untrusted IDs before use.
        reason=value.get("reason"),  # type: ignore[arg-type]  # The builder checks the literal allowlist.
        prompt_summary=value.get("prompt_summary"),
        duration_seconds=value.get("duration_seconds"),
        mime_type=str(value.get("mime_type") or "video/mp4"),
        source_origin=str(value.get("source_origin") or "chat_video_generation"),
    )


__all__ = [
    "VIDEO_TOMBSTONE_KEY",
    "VideoTombstoneError",
    "VideoTombstoneReason",
    "build_video_tombstone",
    "validate_video_tombstone",
]
