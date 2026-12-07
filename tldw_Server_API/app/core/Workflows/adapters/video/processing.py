"""Video processing adapters.

This module includes adapters for video processing operations:
- video_trim: Trim video files
- video_concat: Concatenate video files
- video_convert: Convert video format
- video_thumbnail: Generate video thumbnail
- video_extract_frames: Extract frames from video
"""

from __future__ import annotations

import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.exceptions import AdapterError
from tldw_Server_API.app.core.Utils.template_render import apply_template_to_string as _tmpl
from tldw_Server_API.app.core.Workflows.adapters._common import (
    resolve_artifacts_dir,
    resolve_workflow_file_path,
)
from tldw_Server_API.app.core.Workflows.adapters._registry import registry
from tldw_Server_API.app.core.Workflows.adapters.video._config import (
    IMAGE_TYPES,
    VIDEO_FORMATS,
    VideoConcatConfig,
    VideoConvertConfig,
    VideoExtractFramesConfig,
    VideoThumbnailConfig,
    VideoTrimConfig,
    ffmpeg_time,
    video_input_path,
)
from tldw_Server_API.app.core.Workflows.subprocess_utils import run_checked_async


@registry.register(
    "video_trim",
    category="video",
    description="Trim video files",
    parallelizable=True,
    config_model=VideoTrimConfig,
    tags=["video"],
)
async def run_video_trim_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Trim a video file to a specific time range.

    Config:
      - input_path: str (templated) - Input video file path
      - start: str - Start time (default: "0")
      - end: str - End time (optional)
      - duration: str - Duration (optional)
    Output:
      - {"output_path": str, "trimmed": bool}
    """
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    input_path = config.get("file_uri") or config.get("input_path") or ""
    if isinstance(input_path, str):
        input_path = _tmpl(input_path, context) or input_path

    if not input_path:
        return {"error": "missing_input_path", "trimmed": False}

    try:
        resolved_input = resolve_workflow_file_path(video_input_path(input_path), context, config)
    except (AdapterError, OSError, RuntimeError, TypeError, ValueError):
        return {"error": "input_path_error", "trimmed": False}

    step_run_id = str(context.get("step_run_id") or f"video_trim_{int(time.time() * 1000)}")
    art_dir = resolve_artifacts_dir(step_run_id)
    art_dir.mkdir(parents=True, exist_ok=True)
    fmt = config.get("output_format") or ("mp4" if config.get("file_uri") else None)
    if fmt is not None and fmt not in VIDEO_FORMATS:
        return {"error": "unsupported_video_format", "trimmed": False}
    name = resolved_input.with_suffix(f".{fmt}").name if fmt else resolved_input.name
    output_path = str(art_dir / f"trimmed_{name}")

    try:
        start = ffmpeg_time(config, "start", "0")
        end = ffmpeg_time(config, "end")
        duration = ffmpeg_time(config, "duration")
        cmd = ["ffmpeg", "-y", "-i", str(resolved_input), "-ss", str(start)]
        if end:
            cmd.extend(["-to", str(end)])
        elif duration:
            cmd.extend(["-t", str(duration)])
        # Stream copy would discard frames before the next keyframe after the cut.
        cmd.append(output_path)

        await run_checked_async(cmd, timeout=600)

        return {"output_path": output_path, "trimmed": True}

    except (OSError, RuntimeError, TypeError, ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        logger.exception("Video trim error")
        return {"error": "video_trim_error", "trimmed": False}


@registry.register(
    "video_concat",
    category="video",
    description="Concatenate video files",
    parallelizable=False,
    config_model=VideoConcatConfig,
    tags=["video"],
)
async def run_video_concat_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Concatenate multiple video files into one.

    Config:
      - input_paths: list[str] (templated) - List of input video file paths
    Output:
      - {"output_path": str, "concatenated": bool, "file_count": int}
    """
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    if config.get("transition") is not None or config.get("transition_duration_ms", 0) != 0:
        return {"error": "unsupported_transition", "concatenated": False}
    input_paths = config.get("files", config.get("input_paths")) or []
    if len(input_paths) < 2:
        return {"error": "need_at_least_2_files", "concatenated": False}

    resolved_inputs = []
    for p in input_paths:
        if isinstance(p, str):
            p = _tmpl(p, context) or p
        try:
            resolved_inputs.append(str(resolve_workflow_file_path(video_input_path(p), context, config)))
        except (AdapterError, OSError, RuntimeError, TypeError, ValueError):
            return {"error": "insufficient_valid_paths", "concatenated": False}

    step_run_id = str(context.get("step_run_id") or f"video_concat_{int(time.time() * 1000)}")
    art_dir = resolve_artifacts_dir(step_run_id)
    art_dir.mkdir(parents=True, exist_ok=True)
    fmt = config.get("output_format") or "mp4"
    if fmt not in VIDEO_FORMATS:
        return {"error": "unsupported_video_format", "concatenated": False}
    output_path = str(art_dir / f"concatenated.{fmt}")

    try:
        with tempfile.TemporaryDirectory(dir=art_dir) as work:
            manifest = Path(work) / "inputs.txt"
            with manifest.open("w", encoding="utf-8") as file:
                for path in resolved_inputs:
                    if "\n" in path or "\r" in path:
                        return {"error": "input_path_error", "concatenated": False}
                    quoted = path.replace("'", "'\\''")
                    file.write(f"file '{quoted}'\n")
            cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(manifest),
                   "-c", "copy", output_path]
            await run_checked_async(cmd, timeout=1200)

        return {"output_path": output_path, "concatenated": True, "file_count": len(resolved_inputs)}

    except (OSError, RuntimeError, TypeError, ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        logger.exception("Video concat error")
        return {"error": "video_concat_error", "concatenated": False}


@registry.register(
    "video_convert",
    category="video",
    description="Convert video format",
    parallelizable=False,
    config_model=VideoConvertConfig,
    tags=["video"],
)
async def run_video_convert_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Convert video file to a different format.

    Config:
      - input_path: str (templated) - Input video file path
      - format: str - Output format (mp4, webm, avi, mkv) (default: "mp4")
      - codec: str - Video codec (h264, h265, vp9) (default: "h264")
      - resolution: str - Target resolution (e.g., "1280x720") (optional)
    Output:
      - {"output_path": str, "converted": bool, "format": str}
    """
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    input_path = config.get("file_uri") or config.get("input_path") or ""
    if isinstance(input_path, str):
        input_path = _tmpl(input_path, context) or input_path

    if not input_path:
        return {"error": "missing_input_path", "converted": False}

    try:
        resolved_input = resolve_workflow_file_path(video_input_path(input_path), context, config)
    except (AdapterError, OSError, RuntimeError, TypeError, ValueError):
        return {"error": "input_path_error", "converted": False}

    output_format = config.get("output_format", config.get("format", "mp4"))
    if output_format not in VIDEO_FORMATS:
        return {"error": "unsupported_video_format", "converted": False}
    codec = config.get("video_codec") or config.get("codec") or ("vp9" if output_format == "webm" else "h264")
    resolution = config.get("resolution")

    codec_map = {"h264": "libx264", "h265": "libx265", "vp9": "libvpx-vp9"}

    step_run_id = str(context.get("step_run_id") or f"video_convert_{int(time.time() * 1000)}")
    art_dir = resolve_artifacts_dir(step_run_id)
    art_dir.mkdir(parents=True, exist_ok=True)
    output_path = str(art_dir / f"{resolved_input.stem}.{output_format}")

    try:
        cmd = ["ffmpeg", "-y", "-i", str(resolved_input)]
        cmd.extend(["-c:v", codec_map.get(codec, codec)])
        for key, option in (("audio_codec", "-c:a"), ("bitrate", "-b:v"), ("fps", "-r")):
            if config.get(key) is not None:
                cmd.extend([option, str(config[key])])
        if resolution:
            cmd.extend(["-vf", f"scale={resolution.replace('x', ':')}"])
        cmd.append(str(output_path))

        await run_checked_async(cmd, timeout=1800)

        return {"output_path": output_path, "converted": True, "format": output_format}

    except (OSError, RuntimeError, TypeError, ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        logger.exception("Video convert error")
        return {"error": "video_convert_error", "converted": False}


@registry.register(
    "video_thumbnail",
    category="video",
    description="Generate video thumbnail",
    parallelizable=True,
    config_model=VideoThumbnailConfig,
    tags=["video"],
)
async def run_video_thumbnail_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Generate a thumbnail image from a video.

    Config:
      - input_path: str (templated) - Input video file path
      - timestamp: str - Time to capture (default: "00:00:05")
      - width: int - Thumbnail width (default: 320)
      - height: int - Thumbnail height (default: -1 for auto)
    Output:
      - {"output_path": str, "generated": bool, "timestamp": str}
    """
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    input_path = config.get("file_uri") or config.get("input_path") or ""
    if isinstance(input_path, str):
        input_path = _tmpl(input_path, context) or input_path

    if not input_path:
        prev = context.get("prev") or context.get("last") or {}
        if isinstance(prev, dict):
            input_path = prev.get("video_path") or prev.get("output_path") or ""

    if not input_path:
        return {"error": "missing_input_path", "generated": False}

    try:
        resolved_input = resolve_workflow_file_path(video_input_path(input_path), context, config)
    except (AdapterError, OSError, RuntimeError, TypeError, ValueError):
        return {"error": "input_path_error", "generated": False}

    width = int(config.get("width") or 320)
    height = int(config.get("height") or -1)

    step_run_id = str(context.get("step_run_id") or f"thumbnail_{int(time.time() * 1000)}")
    art_dir = resolve_artifacts_dir(step_run_id)
    art_dir.mkdir(parents=True, exist_ok=True)
    fmt = config.get("format") or "jpg"
    if fmt not in IMAGE_TYPES:
        return {"error": "unsupported_image_format", "generated": False}
    output_path = str(art_dir / f"thumbnail_{resolved_input.stem}.{fmt}")

    try:
        timestamp = ffmpeg_time(config, "timestamp", "00:00:05")
        if config.get("timestamp_percent") is not None and config.get("timestamp_ms") is None:
            probe = await run_checked_async(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(resolved_input)], timeout=60,
            )
            duration = float(probe.stdout)
            if not math.isfinite(duration) or duration <= 0:
                return {"error": "invalid_video_duration", "generated": False}
            timestamp = str(duration * config["timestamp_percent"] / 100)
        cmd = [
            "ffmpeg", "-y", "-ss", str(timestamp), "-i", str(resolved_input),
            "-vframes", "1", "-vf", f"scale={width}:{height}",
            str(output_path)
        ]
        await run_checked_async(cmd, timeout=60)

        if callable(context.get("add_artifact")):
            context["add_artifact"](
                type="thumbnail",
                uri=f"file://{output_path}",
                mime_type=IMAGE_TYPES[fmt],
            )

        return {"output_path": output_path, "generated": True, "timestamp": timestamp}

    except (OSError, RuntimeError, TypeError, ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        logger.exception("Video thumbnail error")
        return {"error": "video_thumbnail_error", "generated": False}


@registry.register(
    "video_extract_frames",
    category="video",
    description="Extract frames from video",
    parallelizable=True,
    config_model=VideoExtractFramesConfig,
    tags=["video"],
)
async def run_video_extract_frames_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Extract frames from a video at specified intervals.

    Config:
      - input_path: str (templated) - Input video file path
      - fps: float - Frames per second to extract (default: 1)
      - format: str - Image format (jpg, png) (default: "jpg")
      - max_frames: int - Maximum frames to extract (default: 100)
    Output:
      - {"frame_paths": list[str], "frame_count": int, "output_dir": str}
    """
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    input_path = config.get("file_uri") or config.get("input_path") or ""
    if isinstance(input_path, str):
        input_path = _tmpl(input_path, context) or input_path

    if not input_path:
        return {"error": "missing_input_path", "frame_paths": [], "frame_count": 0}

    try:
        resolved_input = resolve_workflow_file_path(video_input_path(input_path), context, config)
    except (AdapterError, OSError, RuntimeError, TypeError, ValueError):
        return {"error": "input_path_error", "frame_paths": [], "frame_count": 0}

    fps = float(config.get("fps") or 1)
    img_format = config.get("format", "jpg")
    if img_format not in IMAGE_TYPES:
        return {"error": "unsupported_image_format", "frame_paths": [], "frame_count": 0}
    max_frames = int(config.get("count") or config.get("max_frames", 100))

    step_run_id = str(context.get("step_run_id") or f"frames_{int(time.time() * 1000)}")
    art_dir = resolve_artifacts_dir(step_run_id)
    art_dir.mkdir(parents=True, exist_ok=True)
    output_pattern = str(art_dir / f"frame_%04d.{img_format}")

    try:
        cmd = ["ffmpeg", "-y", "-i", str(resolved_input)]
        for key, option in (("start", "-ss"), ("end", "-to")):
            value = ffmpeg_time(config, key)
            if value is not None:
                cmd.extend([option, str(value)])
        cmd.extend([
            "-vf", f"fps={fps}",
            "-frames:v", str(max_frames),
            str(output_pattern)
        ])
        await run_checked_async(cmd, timeout=600)

        frame_paths = sorted([str(p) for p in art_dir.glob(f"frame_*.{img_format}")])

        return {"frame_paths": frame_paths, "frame_count": len(frame_paths), "output_dir": str(art_dir)}

    except (OSError, RuntimeError, TypeError, ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        logger.exception("Video extract frames error")
        return {"error": "video_extract_frames_error", "frame_paths": [], "frame_count": 0}
