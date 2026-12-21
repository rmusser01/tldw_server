"""Local inspection, deterministic keying and true-alpha validation for Persona video."""

import io
import json
import math
import struct
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tldw_Server_API.app.core.Persona.visual_subprocess import (
    VisualMediaError,
    find_visual_tool,
    run_bounded_visual_process,
)
from tldw_Server_API.app.core.Persona.visual_video import (
    MAX_VISUAL_VIDEO_BYTES,
    MAX_VISUAL_VIDEO_DIMENSION,
    MAX_VISUAL_VIDEO_DURATION_MS,
    MAX_VISUAL_VIDEO_FRAMES,
)

_SOURCE_MAX_PIXELS = 1920 * 1080
_SOURCE_MAX_FRAMES = 600
_FFMPEG_GLOBAL = ["-nostdin", "-v", "error", "-max_alloc", "67108864", "-filter_threads", "1"]
CONVERTER_VERSION = "persona-vp9-alpha-v1"
_EBML_SIGNATURE = b"\x1a\x45\xdf\xa3"


def _never_cancelled() -> bool:
    return False


class VisualConversionControls(BaseModel):
    """Only validated numeric parameters can enter the fixed FFmpeg filters."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    key_color: str | None = Field(default="#00ff00", pattern=r"^#[0-9a-fA-F]{6}$")
    tolerance: float = Field(default=0.2, ge=0, le=1, allow_inf_nan=False)
    spill_suppression: float = Field(default=0.15, ge=0, le=1, allow_inf_nan=False)
    crop_x: float = Field(default=0, ge=0, lt=1, allow_inf_nan=False)
    crop_y: float = Field(default=0, ge=0, lt=1, allow_inf_nan=False)
    crop_width: float = Field(default=1, gt=0, le=1, allow_inf_nan=False)
    crop_height: float = Field(default=1, gt=0, le=1, allow_inf_nan=False)
    scale: float = Field(default=1, ge=0.1, le=4, allow_inf_nan=False)
    baseline: float = Field(default=0.92, ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_crop(self) -> "VisualConversionControls":
        """Reject a crop that extends beyond the source canvas."""
        if self.crop_x + self.crop_width > 1 or self.crop_y + self.crop_height > 1:
            raise ValueError("crop exceeds the source canvas")
        return self


@dataclass(frozen=True)
class VisualMediaInfo:
    """Validated, sanitized probe data safe to expose to an owner."""

    width: int
    height: int
    duration_ms: int
    fps: float
    frame_count: int
    codec: str
    alpha: bool
    audio: bool
    demuxer: str


def visual_conversion_blockers() -> list[str]:
    """Report tools and usable alpha encode/decode support."""
    if not find_visual_tool("ffmpeg") or not find_visual_tool("ffprobe"):
        return ["local_ffmpeg_and_ffprobe_required"]
    try:
        encoder = run_bounded_visual_process(
            "ffmpeg", ["-hide_banner", "-h", "encoder=libvpx-vp9"], max_file_bytes=256 * 1024, timeout=5
        )
        decoder = run_bounded_visual_process(
            "ffmpeg", ["-hide_banner", "-h", "decoder=libvpx-vp9"], max_file_bytes=256 * 1024, timeout=5
        )
    except VisualMediaError:
        return ["local_media_tool_unavailable"]
    if b"yuva420p" not in encoder or b"Decoder libvpx-vp9" not in decoder:
        return ["libvpx_vp9_alpha_support_required"]
    return []


def _source_demuxer(path: Path) -> str:
    size = path.stat().st_size
    if not 0 < size <= MAX_VISUAL_VIDEO_BYTES:
        raise VisualMediaError("video_file_size_out_of_bounds")
    with path.open("rb") as source:
        signature = source.read(16)
    if signature.startswith(_EBML_SIGNATURE):
        return "matroska"
    if signature[4:8] == b"ftyp":
        return "mov"
    raise VisualMediaError("unsupported_local_video_container")


def _ebml_integer(data: bytes, offset: int, *, element_id: bool = False) -> tuple[int, int]:
    first = data[offset] if offset < len(data) else 0
    if not first:
        raise VisualMediaError("invalid_webm_header")
    length = 9 - first.bit_length()
    end = offset + length
    if end > len(data) or (element_id and length > 4):
        raise VisualMediaError("invalid_webm_header")
    value = int.from_bytes(data[offset:end], "big")
    return (value if element_id else value ^ (1 << (7 * length))), end


def _require_webm_doctype(path: Path) -> None:
    with path.open("rb") as source:
        header = source.read(4096)
    if not header.startswith(_EBML_SIGNATURE):
        raise VisualMediaError("invalid_webm_header")
    size, start = _ebml_integer(header, len(_EBML_SIGNATURE))
    if start + size > len(header):
        raise VisualMediaError("invalid_webm_header")
    contents = header[start : start + size]
    offset = 0
    doc_type = None
    while offset < len(contents):
        tag, offset = _ebml_integer(contents, offset, element_id=True)
        field_size, offset = _ebml_integer(contents, offset)
        field_end = offset + field_size
        if field_end > len(contents):
            raise VisualMediaError("invalid_webm_header")
        if tag == 0x4282:
            if doc_type is not None:
                raise VisualMediaError("invalid_webm_header")
            doc_type = contents[offset:field_end]
        offset = field_end
    if doc_type != b"webm":
        raise VisualMediaError("native_clip_requires_webm")


def _input_options(path: Path, demuxer: str, *, alpha: bool = False) -> list[str]:
    options = ["-protocol_whitelist", "file", "-f", demuxer]
    if demuxer == "mov":
        options += ["-enable_drefs", "0", "-use_absolute_path", "0"]
    if alpha:
        options += ["-c:v", "libvpx-vp9"]
    return [*options, "-i", str(path.resolve())]


def inspect_video(
    path: Path,
    *,
    cancelled: Callable[[], bool] = _never_cancelled,
) -> VisualMediaInfo:
    """Inspect only allowed local containers and bound the decoded workload."""
    demuxer = _source_demuxer(path)
    data = run_bounded_visual_process(
        "ffprobe",
        [
            "-v",
            "error",
            "-max_alloc",
            "67108864",
            *_input_options(path, demuxer),
            "-count_packets",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height,avg_frame_rate,nb_read_packets:stream_tags=alpha_mode",
            "-of",
            "json",
        ],
        max_file_bytes=256 * 1024,
        cancelled=cancelled,
    )
    try:
        parsed = json.loads(data)
        streams = parsed["streams"]
        (video,) = (stream for stream in streams if stream["codec_type"] == "video")
        width, height = int(video["width"]), int(video["height"])
        seconds = float(parsed["format"]["duration"])
        fps = float(Fraction(video["avg_frame_rate"]))
        frames = int(video["nb_read_packets"])
        codec = video["codec_name"]
    except (KeyError, ValueError, TypeError, ArithmeticError) as exc:
        raise VisualMediaError("invalid_video_stream_metadata") from exc
    if (
        codec not in {"vp8", "vp9", "h264", "hevc", "av1"}
        or not (2 <= width <= 1920 and 2 <= height <= 1920 and width * height <= _SOURCE_MAX_PIXELS)
        or not 0 < seconds <= MAX_VISUAL_VIDEO_DURATION_MS / 1000
        or not 0 < fps <= 60
        or not 1 <= frames <= _SOURCE_MAX_FRAMES
        or any(stream["codec_type"] not in {"audio", "video"} for stream in streams)
    ):
        raise VisualMediaError("video_stream_limits_exceeded")
    alpha = str(video.get("tags", {}).get("alpha_mode", "")) == "1"
    return VisualMediaInfo(
        width,
        height,
        round(seconds * 1000),
        fps,
        frames,
        codec,
        alpha,
        any(stream["codec_type"] == "audio" for stream in streams),
        demuxer,
    )


def _sample_image(
    path: Path,
    info: VisualMediaInfo,
    timestamp_ms: int,
    *,
    cancelled: Callable[[], bool],
) -> Image.Image:
    alpha_decoder = info.alpha and info.codec == "vp9"
    data = run_bounded_visual_process(
        "ffmpeg",
        [
            *_FFMPEG_GLOBAL,
            "-threads",
            "1",
            "-ss",
            f"{timestamp_ms / 1000:.3f}",
            *_input_options(path, info.demuxer, alpha=alpha_decoder),
            "-map",
            "0:v:0",
            "-an",
            "-frames:v",
            "1",
            "-vcodec",
            "png",
            "-pix_fmt",
            "rgba",
            "-f",
            "image2pipe",
            "pipe:1",
        ],
        max_file_bytes=10 * 1024 * 1024,
        max_stdout_bytes=10 * 1024 * 1024,
        cancelled=cancelled,
    )
    try:
        with Image.open(io.BytesIO(data)) as frame:
            return frame.convert("RGBA")
    except OSError as exc:
        raise VisualMediaError("video_frame_decode_failed") from exc


def _timestamps(info: VisualMediaInfo, count: int) -> list[int]:
    last = max(0, info.duration_ms - math.ceil(1000 / info.fps) - 1)
    return sorted({round(index * last / (count - 1)) for index in range(count)})


def _propose_framing(
    samples: Sequence[Image.Image],
    controls: VisualConversionControls,
) -> dict[str, float]:
    """Frame the union of sampled subjects with a safety margin for motion."""
    dimensions = samples[0].size
    scale = min(1.0, MAX_VISUAL_VIDEO_DIMENSION / max(dimensions))
    key = bytes.fromhex(controls.key_color[1:]) if controls.key_color else None
    threshold = 3 * (255 * controls.tolerance) ** 2
    bounds = []
    for sample in samples:
        thumb = sample.convert("RGBA")
        thumb.thumbnail((96, 96), Image.Resampling.BOX)
        size = thumb.size
        mask = Image.new("L", size)
        mask.putdata(
            [
                (
                    255
                    if rgba[3] >= 16
                    and (
                        key is None
                        or sum((channel - background) ** 2 for channel, background in zip(rgba[:3], key)) > threshold
                    )
                    else 0
                )
                for rgba in struct.iter_unpack("4B", thumb.tobytes())
            ]
        )
        if detected := mask.getbbox():
            bounds.append(tuple(coordinate / size[index % 2] for index, coordinate in enumerate(detected)))
    if not bounds:
        return {"scale": scale}
    left, top = (max(0.0, min(box[index] for box in bounds) - 0.1) for index in (0, 1))
    right, bottom = (min(1.0, max(box[index] for box in bounds) + 0.1) for index in (2, 3))
    width, height = right - left, bottom - top
    crop_size = max(width * dimensions[0], height * dimensions[1])
    return {
        "crop_x": left,
        "crop_y": top,
        "crop_width": width,
        "crop_height": height,
        "scale": min(1.0, MAX_VISUAL_VIDEO_DIMENSION / crop_size),
        "baseline": (max(box[3] for box in bounds) - top) / height,
    }


def propose_visual_controls(samples: Sequence[Image.Image]) -> dict[str, Any]:
    """Estimate key color and confidence from the dominant HSV border cluster."""
    buckets: Counter[tuple[int, int, int]] = Counter()
    rgb_totals: dict[tuple[int, int, int], list[int]] = {}
    total = transparent = 0
    for sample in samples:
        rgba = sample.convert("RGBA").resize((24, 24), Image.Resampling.BOX)
        hsv = rgba.convert("HSV")
        for y in range(24):
            for x in range(24):
                if 0 < x < 23 and 0 < y < 23:
                    continue
                pixel = rgba.getpixel((x, y))
                if not isinstance(pixel, tuple):
                    raise VisualMediaError("invalid_rgba_pixel")
                red, green, blue, alpha = pixel
                total += 1
                if alpha < 16:
                    transparent += 1
                    continue
                hsv_pixel = hsv.getpixel((x, y))
                if not isinstance(hsv_pixel, tuple):
                    raise VisualMediaError("invalid_hsv_pixel")
                hue, saturation, value = hsv_pixel
                key = (hue // 16, saturation // 64, value // 64)
                buckets[key] += 1
                summed = rgb_totals.setdefault(key, [0, 0, 0])
                summed[0] += red
                summed[1] += green
                summed[2] += blue
    confidence = 0.0
    controls = VisualConversionControls()
    if total and transparent / total >= 0.7:
        confidence = transparent / total
        controls = VisualConversionControls(key_color=None, spill_suppression=0)
    elif buckets:
        key, members = buckets.most_common(1)[0]
        confidence = members / total
        color = "#" + "".join(f"{round(channel / members):02x}" for channel in rgb_totals[key])
        controls = VisualConversionControls(key_color=color)
    requires_manual = confidence < 0.7
    if samples:
        if requires_manual:
            framing = {"scale": min(1.0, MAX_VISUAL_VIDEO_DIMENSION / max(samples[0].size))}
        else:
            framing = _propose_framing(samples, controls)
            requires_manual = "baseline" not in framing
        controls = VisualConversionControls(**{**controls.model_dump(), **framing})
    return {
        "controls": controls,
        "confidence": round(confidence, 3),
        "requires_manual_confirmation": requires_manual,
    }


def inspect_visual_source(
    path: Path,
    *,
    cancelled: Callable[[], bool] = _never_cancelled,
) -> dict[str, Any]:
    """Sample across the source for the guided local proposal."""
    info = inspect_video(path, cancelled=cancelled)
    timestamps = _timestamps(info, 5)
    samples = [_sample_image(path, info, time, cancelled=cancelled) for time in timestamps]
    return {**propose_visual_controls(samples), "sample_timestamps_ms": timestamps, "info": info}


def write_visual_source_preview(
    source: Path,
    png: Path,
    *,
    cancelled: Callable[[], bool] = _never_cancelled,
) -> None:
    """Save one bounded, decoded before-preview frame."""
    info = inspect_video(source, cancelled=cancelled)
    _sample_image(source, info, 0, cancelled=cancelled).save(png, "PNG")


def validate_persona_video_output(
    path: Path,
    *,
    cancelled: Callable[[], bool] = _never_cancelled,
) -> VisualMediaInfo:
    """Decode representative samples to prove silent VP9 alpha and visible content."""
    _require_webm_doctype(path)
    info = inspect_video(path, cancelled=cancelled)
    if (
        info.codec != "vp9"
        or not info.alpha
        or info.demuxer != "matroska"
        or info.audio
        or info.width > MAX_VISUAL_VIDEO_DIMENSION
        or info.height > MAX_VISUAL_VIDEO_DIMENSION
        or info.frame_count > MAX_VISUAL_VIDEO_FRAMES
        or info.fps > 30
    ):
        raise VisualMediaError("invalid_silent_vp9_alpha_clip")
    sampled = (
        _sample_image(path, info, time, cancelled=cancelled).getchannel("A").getextrema()
        for time in _timestamps(info, 3)
    )
    extrema: list[tuple[int, int]] = []
    for low, high in sampled:
        if not isinstance(low, int) or not isinstance(high, int):
            raise VisualMediaError("invalid_decoded_video_alpha")
        extrema.append((low, high))
    if not any(low < 16 and high >= 32 for low, high in extrema) or any(low == 255 for low, _ in extrema):
        raise VisualMediaError("invalid_decoded_video_alpha")
    return info


def convert_visual_source(
    source: Path,
    video: Path,
    still: Path,
    controls: VisualConversionControls,
    *,
    cancelled: Callable[[], bool] = _never_cancelled,
) -> VisualMediaInfo:
    """Encode, verify, and extract one true PNG still from a private local source."""
    info = inspect_video(source, cancelled=cancelled)
    crop = (
        int(controls.crop_width * info.width),
        int(controls.crop_height * info.height),
        int(controls.crop_x * info.width),
        int(controls.crop_y * info.height),
    )
    width, height = (int(side * controls.scale) // 2 * 2 for side in crop[:2])
    if not all(2 <= side <= MAX_VISUAL_VIDEO_DIMENSION for side in (width, height)):
        raise VisualMediaError("converted_canvas_out_of_bounds")
    filters = ["format=rgba"]
    if controls.key_color is not None:
        rgb = bytes.fromhex(controls.key_color[1:])
        if controls.spill_suppression:
            spill_type = "blue" if rgb[2] > rgb[1] else "green"
        else:
            spill_type = None
        filters.append(f"colorkey=0x{rgb.hex()}:{max(0.01, controls.tolerance):.6f}:0.02")
        if spill_type is not None:
            filters.append(f"despill=type={spill_type}:mix={controls.spill_suppression:.6f}:alpha=0")
    elif not (info.codec == "vp9" and info.alpha):
        raise VisualMediaError("source_does_not_declare_vp9_alpha")
    filters.extend(
        [
            "crop={}:{}:{}:{}:exact=1".format(*crop),
            f"scale={width}:{height}:flags=lanczos",
            f"fps={min(30, info.fps):.6f}",
            "format=yuva420p",
        ]
    )
    run_bounded_visual_process(
        "ffmpeg",
        [
            *_FFMPEG_GLOBAL,
            "-threads",
            "1",
            *_input_options(source, info.demuxer, alpha=info.codec == "vp9" and info.alpha),
            "-map",
            "0:v:0",
            "-vf",
            ",".join(filters),
            "-an",
            "-sn",
            "-dn",
            "-map_metadata",
            "-1",
            "-c:v",
            "libvpx-vp9",
            "-pix_fmt",
            "yuva420p",
            "-auto-alt-ref",
            "0",
            "-threads",
            "2",
            "-deadline",
            "good",
            "-cpu-used",
            "3",
            "-crf",
            "28",
            "-b:v",
            "0",
            "-t",
            "10",
            "-frames:v",
            str(MAX_VISUAL_VIDEO_FRAMES),
            "-y",
            "-f",
            "webm",
            str(video.resolve()),
        ],
        max_file_bytes=MAX_VISUAL_VIDEO_BYTES,
        cancelled=cancelled,
    )
    validated = validate_persona_video_output(video, cancelled=cancelled)
    for time in _timestamps(validated, 3):
        frame = _sample_image(video, validated, time, cancelled=cancelled)
        if frame.getchannel("A").getbbox() is not None:
            frame.save(still, "PNG")
            return validated
    raise VisualMediaError("video_lacks_visible_fallback")
