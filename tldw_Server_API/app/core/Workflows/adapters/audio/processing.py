"""FFmpeg audio transforms for catalog and legacy workflow definitions."""

from __future__ import annotations

import asyncio
import mimetypes
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import unquote
from uuid import uuid4

from loguru import logger

from tldw_Server_API.app.core.exceptions import AdapterError
from tldw_Server_API.app.core.Utils.template_render import apply_template_to_string
from tldw_Server_API.app.core.Workflows.adapters._common import (
    resolve_artifacts_dir,
    resolve_workflow_file_path,
    resolve_workflow_file_uri,
)
from tldw_Server_API.app.core.Workflows.adapters._registry import registry
from tldw_Server_API.app.core.Workflows.adapters.audio._config import (
    AudioConcatConfig,
    AudioConvertConfig,
    AudioExtractConfig,
    AudioMixConfig,
    AudioNormalizeConfig,
    AudioTrimConfig,
)
from tldw_Server_API.app.core.Workflows.subprocess_utils import run_checked_async

# Both .opus and .ogg use Ogg Opus, including on FFmpeg builds without libvorbis.
_CODECS = {
    "mp3": "libmp3lame",
    "wav": "pcm_s16le",
    "opus": "libopus",
    "ogg": "libopus",
    "flac": "flac",
    "aac": "aac",
    "m4a": "aac",
}
_PATH_ERRORS = (AdapterError, AttributeError, OSError, RuntimeError, TypeError, ValueError)


def _inputs(step: str, config: dict[str, Any], context: dict[str, Any]) -> list[Path]:
    """Resolve every selected input, preserving its position relative to mix gains."""
    previous = context.get("prev") or context.get("last")
    if not isinstance(previous, dict):
        previous = {}
    multi = step in {"concat", "mix"}
    canonical = "files" if multi else "file_uri"
    if multi:
        raw = config.get("files") or config.get("input_paths") or previous.get("audio_paths") or previous.get("paths")
        if not isinstance(raw, (list, tuple)) or len(raw) < 2:
            return []
    else:
        primary = "video_path" if step == "extract" else "audio_path"
        value = (
            config.get("file_uri")
            or config.get("input_path")
            or previous.get(primary)
            or previous.get("output_path")
            or previous.get("path")
        )
        if not value:
            return []
        raw = [value]

    result = []
    for value in raw:
        if not isinstance(value, (str, Path)) or not value:
            raise ValueError("Invalid input")
        rendered = apply_template_to_string(str(value), context) or str(value)
        if config.get(canonical) or rendered.startswith("file://"):
            result.append(resolve_workflow_file_uri(unquote(rendered), context, config))
        else:
            result.append(resolve_workflow_file_path(rendered, context, config))
    return result


def _destination(step: str, source: Path, config: dict[str, Any], context: dict[str, Any]) -> Path:
    """Keep legacy filenames and defaults, using the catalog extension for URI steps."""
    explicit = config.get("output_path") if step in {"normalize", "concat"} else None
    fmt = config.get("output_format") or config.get("format")
    if explicit:
        rendered = apply_template_to_string(str(explicit), context) or str(explicit)
        output = resolve_workflow_file_path(rendered, context, config)
        if fmt and output.suffix.lower() != f".{fmt}":
            raise ValueError("Output extension conflicts with format")
        return output

    if not fmt and not config.get("file_uri") and step in {"normalize", "trim"}:
        fmt = source.suffix.lstrip(".").lower()
    fmt = fmt or "mp3"
    if fmt not in _CODECS:
        raise ValueError("Unsupported output format")
    stem = {
        "normalize": f"normalized_{source.stem}",
        "trim": f"trimmed_{source.stem}",
        "concat": "concatenated",
        "mix": "mixed",
    }.get(step, source.stem)
    step_id = str(context.get("step_run_id") or f"audio_{step}_{uuid4().hex}")
    return resolve_artifacts_dir(step_id) / f"{stem}.{fmt}"


def _time(config: dict[str, Any], key: str, default: str | None = None) -> str | None:
    """Convert validated catalog milliseconds exactly, retaining legacy FFmpeg timestamps."""
    ms = config.get(f"{key}_ms")
    if ms is None:
        return config.get(key, default)
    seconds, remainder = divmod(ms, 1000)
    return f"{seconds}.{remainder:03d}".rstrip("0").rstrip(".")


def _track_filter(step: str, count: int, config: dict[str, Any]) -> str:
    """Use ordered audio streams instead of an unescaped temporary concat playlist."""
    streams = [f"[{i}:a:0]" for i in range(count)]
    if step == "mix":
        gains = config.get("volumes")
        if gains is None:
            return "".join(streams) + f"amix=inputs={count}:duration=longest"
        if len(gains) != count:
            raise ValueError("Expected one volume per track")
        labels = [f"[v{i}]" for i in range(count)]
        stages = [f"{streams[i]}volume={gains[i]}{labels[i]}" for i in range(count)]
        stages.append("".join(labels) + f"amix=inputs={count}:duration=longest")
        return ";".join(stages)

    if not config.get("crossfade_ms"):
        return "".join(streams) + f"concat=n={count}:v=0:a=1"
    fade = _time(config, "crossfade")
    graph = f"{streams[0]}{streams[1]}acrossfade=d={fade}"
    for i in range(2, count):
        graph += f"[out{i}];[out{i}]{streams[i]}acrossfade=d={fade}"
    return graph


def _command_options(
    step: str, inputs: list[Path], output: Path, config: dict[str, Any]
) -> tuple[list[str], dict[str, Any]]:
    """Validate the worker's raw dictionary before interpolating numeric filter arguments."""
    fmt = output.suffix[1:].lower()
    spec = registry.get_spec(f"audio_{step}")
    if spec is None or spec.config_model is None:
        raise ValueError("Audio configuration model is unavailable")
    raw = dict(config, output_format=fmt)
    if len(inputs) > 1:
        raw["files"] = [str(p) for p in inputs]
    else:
        raw["file_uri"] = str(inputs[0])
    if step == "normalize" and "target_lufs" not in config:
        raw["target_lufs"] = config.get("target_loudness", -16 if config.get("file_uri") else -23)
    # Exclude unset defaults so a legacy start value wins over the catalog's default start_ms.
    options = spec.config_model.model_validate(raw).model_dump(exclude_unset=True)
    flags = ["-vn"]
    result: dict[str, Any] = {}
    if step in {"mix", "concat"}:
        graph = _track_filter(step, len(inputs), options)
        flags.extend(["-filter_complex", graph + "[audio]", "-map", "[audio]"])
        result["track_count" if step == "mix" else "file_count"] = len(inputs)
    else:
        flags.extend(["-map", "0:a:0"])

    if step == "normalize":
        target = options["target_lufs"]
        peak = options.get("true_peak_dbfs", -1.5)
        lra = options.get("lra", 11)
        loudnorm = f"loudnorm=I={target}:TP={peak}:LRA={lra}"
        if fmt == "mp3":
            # Short silent clips can produce non-finite floats that abort libmp3lame.
            loudnorm += ",aresample=48000,aformat=sample_fmts=s16"
        flags.extend(["-af", loudnorm, "-ar", "48000"])
        result["target_loudness"] = target
    if step in {"trim", "extract"}:
        start = _time(options, "start", "0")
        end = _time(options, "end")
        duration = _time(options, "duration") if step == "trim" else None
        flags.extend(["-ss", str(start)])
        if end is not None:
            flags.extend(["-to", str(end)])
        elif duration is not None:
            flags.extend(["-t", str(duration)])
        if step == "trim":
            result.update(start=start, end=end or duration)
    if step == "convert":
        for field, flag in (("bitrate", "-b:a"), ("sample_rate", "-ar"), ("channels", "-ac")):
            if options.get(field) is not None:
                flags.extend([flag, str(options[field])])
    if step in {"convert", "extract"}:
        result["format"] = fmt
    flags.extend(["-acodec", _CODECS[fmt]])
    return flags, result


async def _encode(cmd: list[str], timeout: int, cancelled: Callable[[], bool] | None) -> bool:
    """Join the encoder before discarding a cancelled run's staging directory."""
    command = run_checked_async(cmd, timeout=timeout, discard_output=True)
    if cancelled is None:
        await command
        return True

    encoding = asyncio.create_task(command)
    try:
        while not encoding.done():
            await asyncio.wait({encoding}, timeout=0.25)
            # The engine checks cancellation in the workflow database.
            if await asyncio.to_thread(cancelled):
                return False
        await encoding
        return True
    finally:
        if not encoding.done():
            encoding.cancel()
        await asyncio.gather(encoding, return_exceptions=True)


async def _process(step: str, success_key: str, config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Own the command and its partial output until it completes or is reaped."""
    check = context.get("is_cancelled")
    cancelled = check if callable(check) else None
    if cancelled is not None and await asyncio.to_thread(cancelled):
        return {"__status__": "cancelled"}

    multi = step in {"mix", "concat"}
    try:
        inputs = _inputs(step, config, context)
    except _PATH_ERRORS:
        return {"error": "insufficient_valid_paths" if multi else "input_path_error", success_key: False}
    if not inputs:
        return {"error": "need_at_least_2_files" if multi else "missing_input_path", success_key: False}

    error = f"audio_{step}_error"
    try:
        output = _destination(step, inputs[0], config, context)
        flags, details = _command_options(step, inputs, output, config)
        timeout = 600 if multi else 300
        requested_timeout = int(config.get("timeout_seconds") or 0)
        if requested_timeout > 0:
            timeout = min(timeout, requested_timeout)
        cmd = ["ffmpeg", "-nostdin", "-y"]
        for path in inputs:
            cmd.extend(["-i", str(path)])
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".encoding-") as staging:
            partial = Path(staging) / output.name
            if not await _encode([*cmd, *flags, str(partial)], timeout, cancelled):
                return {"__status__": "cancelled"}
            partial.replace(output)

        if callable(context.get("add_artifact")) and (step in {"normalize", "concat"} or config.get("save_artifact")):
            context["add_artifact"](
                type="audio",
                uri=output.absolute().as_uri(),
                size_bytes=output.stat().st_size,
                mime_type=mimetypes.guess_type(output.name)[0],
            )
        return {"output_path": str(output), success_key: True, **details}
    except subprocess.TimeoutExpired as exc:
        logger.warning(
            "Workflow audio {} ffmpeg timed out after {}s",
            step,
            exc.timeout,
        )
        if step == "normalize":
            error = "ffmpeg_timeout"
    except subprocess.CalledProcessError as exc:
        stderr_tail = ""
        if exc.stderr:
            decoded = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, (bytes, bytearray))
                else str(exc.stderr)
            )
            stderr_tail = decoded.strip()[-500:]
        if stderr_tail:
            logger.warning(
                "Workflow audio {} ffmpeg failed (returncode={}): {}",
                step,
                exc.returncode,
                stderr_tail,
            )
        else:
            logger.warning(
                "Workflow audio {} ffmpeg failed (returncode={})",
                step,
                exc.returncode,
            )
        if step == "normalize":
            error = "ffmpeg_error"
    except (AdapterError, OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
        logger.warning("Workflow audio {} failed ({})", step, type(exc).__name__)
    return {"error": error, success_key: False}


@registry.register(
    "audio_normalize",
    category="audio",
    description="Normalize audio levels",
    parallelizable=True,
    config_model=AudioNormalizeConfig,
    tags=["audio"],
)
async def run_audio_normalize_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Normalize audio volume levels using ffmpeg."""
    return await _process("normalize", "normalized", config, context)


@registry.register(
    "audio_concat",
    category="audio",
    description="Concatenate audio files",
    parallelizable=True,
    config_model=AudioConcatConfig,
    tags=["audio"],
)
async def run_audio_concat_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Concatenate multiple audio files into one."""
    return await _process("concat", "concatenated", config, context)


@registry.register(
    "audio_trim",
    category="audio",
    description="Trim audio files",
    parallelizable=True,
    config_model=AudioTrimConfig,
    tags=["audio"],
)
async def run_audio_trim_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Trim an audio file to a specific time range."""
    return await _process("trim", "trimmed", config, context)


@registry.register(
    "audio_convert",
    category="audio",
    description="Convert audio format",
    parallelizable=True,
    config_model=AudioConvertConfig,
    tags=["audio"],
)
async def run_audio_convert_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Convert audio file to a different format."""
    return await _process("convert", "converted", config, context)


@registry.register(
    "audio_extract",
    category="audio",
    description="Extract audio from video",
    parallelizable=True,
    config_model=AudioExtractConfig,
    tags=["audio"],
)
async def run_audio_extract_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Extract audio track from a video file."""
    return await _process("extract", "extracted", config, context)


@registry.register(
    "audio_mix",
    category="audio",
    description="Mix multiple audio tracks",
    parallelizable=False,
    config_model=AudioMixConfig,
    tags=["audio"],
)
async def run_audio_mix_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Mix multiple audio tracks together."""
    return await _process("mix", "mixed", config, context)
