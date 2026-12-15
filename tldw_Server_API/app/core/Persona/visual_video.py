"""Strict renderer-specific metadata for silent Persona video clips."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

VISUAL_VIDEO_MIME = "video/webm"
MAX_VISUAL_VIDEO_BYTES = 64 * 1024 * 1024
MAX_VISUAL_VIDEO_DIMENSION = 1024
MAX_VISUAL_VIDEO_DURATION_MS = 10_000
MAX_VISUAL_VIDEO_FRAMES = 300
MAX_VISUAL_VIDEO_PACK_CLIPS = 128
MAX_VISUAL_VIDEO_PACK_BYTES = 100 * 1024 * 1024

_Identifier = Annotated[str, StringConstraints(min_length=1, max_length=128, pattern=r"^\S(?:.*\S)?$")]


class VideoState(BaseModel):
    """Resolve a Persona visual state to a local animation."""

    model_config = ConfigDict(extra="forbid", strict=True)
    animation_id: _Identifier


class VideoAlignment(BaseModel):
    """Place a clip's baseline relative to the Buddy's fixed frame."""

    model_config = ConfigDict(extra="forbid", strict=True)
    baseline: float = Field(ge=0, le=1, allow_inf_nan=False)


class VideoAnimation(BaseModel):
    """Describe a validated clip and optional raster preview."""

    model_config = ConfigDict(extra="forbid", strict=True)
    asset_id: _Identifier
    loop: bool
    mirror_safe: bool = False
    alignment: VideoAlignment
    preview_asset_id: _Identifier | None = None
    poster_asset_id: _Identifier | None = None


class VideoClipManifest(BaseModel):
    """The native video renderer contract with an embedded sprite v1 fallback."""

    model_config = ConfigDict(extra="forbid", strict=True)
    renderer_type: Literal["video_clips"]
    manifest_version: Literal[1]
    states: dict[_Identifier, VideoState] = Field(max_length=256)
    animations: dict[_Identifier, VideoAnimation] = Field(max_length=256)
    fallback_manifest: dict[str, Any]
