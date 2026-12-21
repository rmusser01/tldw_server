"""Pydantic config models for video adapters."""

from __future__ import annotations

from typing import Any, Literal
from urllib.parse import unquote

from pydantic import Field

from tldw_Server_API.app.core.Workflows.adapters._base import BaseAdapterConfig
from tldw_Server_API.app.core.Workflows.adapters._common import workflow_file_uri_path

VideoFormat = Literal["mp4", "webm", "mkv", "avi", "mov"]
VIDEO_FORMATS = {"mp4", "webm", "mkv", "avi", "mov"}
IMAGE_TYPES = {"jpg": "image/jpeg", "png": "image/png", "webp": "image/webp"}


def video_input_path(value: str) -> str:
    """Convert a catalog file URI to a path for the owner-scoped resolver."""
    return workflow_file_uri_path(unquote(value)) if value.startswith("file://") else value


def ffmpeg_time(config: dict[str, Any], key: str, default: str | None = None) -> str | None:
    """Render integer catalog milliseconds exactly, preserving legacy FFmpeg time strings."""
    ms = config.get(f"{key}_ms")
    if ms is None:
        return config.get(key, default)
    if isinstance(ms, bool):
        raise ValueError(f"{key}_ms must be an integer")
    ms_int = int(ms)
    if ms_int < 0:
        raise ValueError(f"{key}_ms must be non-negative")
    seconds, remainder = divmod(ms_int, 1000)
    return f"{seconds}.{remainder:03d}".rstrip("0").rstrip(".")


class VideoTrimConfig(BaseAdapterConfig):
    """Config for video trimming adapter."""

    file_uri: str = Field(..., description="file:// path to input video (required)")
    start_ms: int = Field(0, ge=0, description="Start position in milliseconds")
    end_ms: int | None = Field(None, ge=0, description="End position in milliseconds")
    duration_ms: int | None = Field(None, ge=0, description="Duration to keep in milliseconds")
    output_format: VideoFormat = Field("mp4", description="Output video format")


class VideoConcatConfig(BaseAdapterConfig):
    """Config for video concatenation adapter."""

    files: list[str] = Field(..., description="List of file:// URIs to concatenate")
    output_format: VideoFormat = Field("mp4", description="Output video format")
    transition: None = Field(None, description="Stream-copy concatenation supports cuts only")
    transition_duration_ms: Literal[0] = Field(0, description="Cuts have zero transition duration")


class VideoConvertConfig(BaseAdapterConfig):
    """Config for video format conversion adapter."""

    file_uri: str = Field(..., description="file:// path to input video (required)")
    output_format: VideoFormat = Field(
        "mp4", description="Target video format"
    )
    video_codec: str | None = Field(None, description="Video codec (e.g., h264, vp9)")
    audio_codec: str | None = Field(None, description="Audio codec (e.g., aac, opus)")
    resolution: str | None = Field(None, description="Target resolution (e.g., '1920x1080')")
    bitrate: str | None = Field(None, description="Target video bitrate (e.g., '5M')")
    fps: int | None = Field(None, ge=1, le=120, description="Target frame rate")


class VideoThumbnailConfig(BaseAdapterConfig):
    """Config for video thumbnail generation adapter."""

    file_uri: str = Field(..., description="file:// path to input video (required)")
    timestamp_ms: int | None = Field(None, ge=0, description="Timestamp to capture in milliseconds")
    timestamp_percent: float | None = Field(
        None, ge=0, le=100, description="Timestamp as percentage of video duration"
    )
    width: int | None = Field(None, ge=1, description="Output width in pixels")
    height: int | None = Field(None, ge=1, description="Output height in pixels")
    format: Literal["jpg", "png", "webp"] = Field("jpg", description="Output image format")


class VideoExtractFramesConfig(BaseAdapterConfig):
    """Config for extracting frames from video adapter."""

    file_uri: str = Field(..., description="file:// path to input video (required)")
    fps: float | None = Field(None, ge=0.01, description="Frames per second to extract")
    count: int | None = Field(None, ge=1, description="Total number of frames to extract")
    start_ms: int | None = Field(None, ge=0, description="Start position in milliseconds")
    end_ms: int | None = Field(None, ge=0, description="End position in milliseconds")
    format: Literal["jpg", "png", "webp"] = Field("jpg", description="Output image format")


class SubtitleGenerateConfig(BaseAdapterConfig):
    """Config for subtitle generation adapter."""

    file_uri: str = Field(..., description="file:// path to audio/video file (required)")
    model: str = Field("large-v3", description="Whisper model for transcription")
    language: str | None = Field(None, description="Source language code")
    format: Literal["srt", "vtt"] = Field("srt", description="Subtitle output format")
    word_timestamps: bool = Field(False, description="Include word-level timestamps")
    max_line_length: int | None = Field(None, ge=20, description="Maximum characters per line")


class SubtitleTranslateConfig(BaseAdapterConfig):
    """Config for subtitle translation adapter."""

    file_uri: str = Field(..., description="file:// path to subtitle file (required)")
    target_language: str = Field(..., description="Target language code (required)")
    source_language: str | None = Field(None, description="Source language code (auto-detect if not specified)")
    provider: str | None = Field(None, description="Translation provider (openai, anthropic, etc.)")
    model: str | None = Field(None, description="Model to use for translation")
    preserve_timing: bool = Field(True, description="Preserve original timing information")


class SubtitleBurnConfig(BaseAdapterConfig):
    """Config for burning subtitles into video adapter."""

    video_uri: str = Field(..., description="file:// path to input video (required)")
    subtitle_uri: str = Field(..., description="file:// path to subtitle file (required)")
    output_format: VideoFormat = Field("mp4", description="Output video format")
    font_size: int | None = Field(None, ge=8, le=72, description="Font size for subtitles")
    font_name: str | None = Field(None, pattern=r"^[\w .-]+$", description="Font name for subtitles")
    position: Literal["bottom", "top", "center"] = Field("bottom", description="Subtitle position")
    margin_v: int | None = Field(None, ge=0, description="Vertical margin in pixels")
