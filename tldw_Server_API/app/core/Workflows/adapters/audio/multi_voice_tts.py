"""Multi-voice TTS adapter.

Per-section speech synthesis with different voices, concatenation, and
EBU R128 normalization for podcast/briefing-style audio output.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import subprocess
import tempfile
import uuid
import wave
from pathlib import Path
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.exceptions import AdapterError
from tldw_Server_API.app.core.TTS.tts_exceptions import (
    TTSConfigurationError,
    TTSError,
    TTSGenerationError,
    TTSProviderUnavailableError,
    is_retryable_error,
)
from tldw_Server_API.app.core.TTS.tts_request_resolution import (
    infer_tts_provider_from_model,
    normalize_tts_provider,
    resolve_tts_request_defaults,
)
from tldw_Server_API.app.core.TTS.utils import clean_text_for_tts
from tldw_Server_API.app.core.Workflows.adapters._common import (
    AsyncFileWriter,
    public_program_artifact_metadata,
    resolve_artifacts_dir,
    resolve_context_user_int,
    resolve_workflow_file_path,
    resolve_workflow_file_uri,
    watchlist_artifact_metadata,
)
from tldw_Server_API.app.core.Workflows.adapters._registry import registry
from tldw_Server_API.app.core.Workflows.adapters.audio._config import MultiVoiceTTSConfig
from tldw_Server_API.app.core.Workflows.subprocess_utils import run_checked_async

_MULTI_TTS_NONCRITICAL_EXCEPTIONS = (
    AttributeError,
    ConnectionError,
    KeyError,
    OSError,
    RuntimeError,
    TimeoutError,
    subprocess.TimeoutExpired,
    TypeError,
    UnicodeDecodeError,
    ValueError,
)


async def _generate_silence(duration_seconds: float, output_path: Path, fmt: str = "mp3") -> bool:
    """Generate a silent audio segment using ffmpeg."""
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        return False

    cmd = [
        ffmpeg_path,
        "-y",
        "-nostdin",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=24000:cl=mono",
        "-t",
        str(duration_seconds),
        str(output_path),
    ]
    try:
        proc = await run_checked_async(cmd, timeout=30, check=False)
        return proc.returncode == 0
    except _MULTI_TTS_NONCRITICAL_EXCEPTIONS:
        return False


async def _synthesize_section(
    text: str,
    model: str,
    voice: str,
    fmt: str,
    speed: float,
    output_path: Path,
    provider: str | None = None,
    *,
    user_id: int | None = None,
) -> dict[str, str | None]:
    """Write a complete section and return the route reported by its provider."""
    from tldw_Server_API.app.core.TTS.adapter_registry import TTSAdapterRegistry
    from tldw_Server_API.app.core.TTS.speech_schemas import OpenAISpeechRequest
    from tldw_Server_API.app.core.TTS.tts_service_v2 import get_tts_service_v2

    # A named gateway must use the explicit backend route. An unknown legacy
    # provider hint otherwise falls through to the model's inferred provider.
    backend = provider if provider and TTSAdapterRegistry.resolve_provider(provider) is None else None
    req = OpenAISpeechRequest(
        backend=backend,
        allow_fallback=False,
        model=model,
        input=text,
        voice=voice,
        response_format=fmt,
        speed=speed,
        stream=True,
    )

    size_bytes = 0
    service = await get_tts_service_v2()
    stream = service.generate_speech(req, provider=provider, fallback=False, user_id=user_id)
    async with contextlib.aclosing(stream), AsyncFileWriter(output_path) as writer:
        async for chunk in stream:
            data = bytes(chunk)
            if getattr(service, "_stream_errors_as_audio", False) and data.startswith(b"ERROR: "):
                # The service can explicitly emit a failure as a text chunk in
                # compatibility mode. It no longer carries a retry classification.
                raise TTSError("tts_stream_error")
            await writer.write(data)
            size_bytes += len(data)
    if not size_bytes:
        raise TTSProviderUnavailableError("tts_empty_output")
    if output_path.stat().st_size != size_bytes:
        raise OSError("incomplete_section_file")
    actual = getattr(req, "_tts_metadata", {}) or {}
    return {
        "provider": actual.get("provider") or provider or infer_tts_provider_from_model(model),
        "model": actual.get("model") or model,
        "voice": actual.get("voice") or voice,
    }


def _fallback_route(config: dict[str, Any]) -> tuple[str, str, str] | None:
    """Resolve the configured alternate without silently selecting a different backend."""
    provider = normalize_tts_provider(config.get("fallback_provider"))
    if not provider:
        return None

    from tldw_Server_API.app.core.TTS.adapter_registry import TTSAdapterRegistry
    from tldw_Server_API.app.core.TTS.tts_config import get_tts_config_manager

    canonical = TTSAdapterRegistry.resolve_provider(provider)
    manager = get_tts_config_manager()
    model = config.get("fallback_model")
    voice = config.get("fallback_voice")
    if canonical:
        provider = canonical.value
        configured = manager.get_provider_config(provider)
        model = model or getattr(configured, "model", None)
    else:
        gateway = manager.get_gateway_spec(provider)
        if gateway:
            model = model or gateway.default_model
            voice = voice or gateway.default_voice_for_model(model)
    defaults = resolve_tts_request_defaults(
        provider=provider, model=model, voice=voice or ("nova" if provider == "openai" else None)
    )
    # Providers outside the shared defaults table can use their own model
    # alias or an explicit fallback_model. Do not borrow another backend's model.
    if not model and infer_tts_provider_from_model(defaults.model) != provider:
        return provider, provider, defaults.voice
    return provider, defaults.model, defaults.voice


def _cancelled(context: dict[str, Any]) -> bool:
    """Read the engine's cancellation flag between attempts and before publication."""
    probe = context.get("is_cancelled")
    return bool(callable(probe) and probe())


def _has_audio(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _system_tts_fallback_enabled(value: Any) -> bool:
    """Return true when the workflow explicitly permits host speech fallback."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "on"}


def _normalize_audio_format(value: Any) -> str:
    """Normalize user/workflow audio format input to a supported container."""
    fmt = str(value or "mp3").strip().lower().lstrip(".")
    return fmt if fmt in {"mp3", "wav", "opus", "flac", "aac"} else "mp3"


async def _convert_wav_to_format(wav_path: Path, output_path: Path, fmt: str) -> bool:
    """Convert a local WAV fallback to the requested output format."""
    fmt = _normalize_audio_format(fmt)
    if fmt == "wav" and wav_path.suffix.lower() == ".wav":
        if wav_path != output_path:
            wav_path.replace(output_path)
        return output_path.exists()

    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        return False
    cmd = [
        ffmpeg_path,
        "-y",
        "-nostdin",
        "-i",
        str(wav_path),
        *_codec_args_for_format(fmt),
        str(output_path),
    ]
    try:
        proc = await run_checked_async(cmd, timeout=120, check=False)
        return proc.returncode == 0 and output_path.exists()
    except _MULTI_TTS_NONCRITICAL_EXCEPTIONS:
        return False


async def _synthesize_section_with_system_tts(text: str, fmt: str, speed: float, output_path: Path) -> int:
    """Synthesize speech with a local host TTS binary when provider TTS is unavailable."""
    fmt = _normalize_audio_format(fmt)
    tts_path = shutil.which("espeak-ng") or shutil.which("espeak")
    say_path = shutil.which("say")
    if not tts_path and not say_path:
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    words_per_minute = max(80, min(260, int(175 * max(0.5, min(2.0, speed)))))
    spoken_text = " ".join(str(text or "").split())[:4000]
    if not spoken_text:
        return 0

    try:
        with contextlib.ExitStack() as cleanup:
            cwd = None
            if tts_path:
                synth_path = output_path.with_suffix(".system.wav")
                # eSpeak can silently truncate -w paths at 199 bytes. Keep the
                # intermediate on the destination volume for atomic WAV moves.
                if len(bytes(synth_path)) > 199:
                    cwd = Path(cleanup.enter_context(tempfile.TemporaryDirectory(dir=output_path.parent)))
                    synth_path = cwd / "speech.wav"
                wav_target = synth_path.name if cwd else str(synth_path)
                cmd = [tts_path, "-w", wav_target, "-s", str(words_per_minute), spoken_text]
            else:
                synth_path = output_path.with_suffix(".system.aiff")
                cmd = [str(say_path), "-o", str(synth_path), "-r", str(words_per_minute), spoken_text]
            cleanup.callback(synth_path.unlink, missing_ok=True)
            proc = await run_checked_async(cmd, timeout=120, check=False, cwd=cwd)
            if proc.returncode != 0 or not synth_path.is_file():
                return 0
            if tts_path:
                with wave.open(str(synth_path), "rb") as audio:
                    if not audio.getnframes():
                        return 0
                    audio.setpos(audio.getnframes() - 1)
                    if len(audio.readframes(1)) != audio.getnchannels() * audio.getsampwidth():
                        return 0
            if not await _convert_wav_to_format(synth_path, output_path, fmt):
                return 0
            return output_path.stat().st_size if output_path.exists() else 0
    except (*_MULTI_TTS_NONCRITICAL_EXCEPTIONS, wave.Error, EOFError):
        return 0


async def _recover_system_tts_orphan(output_path: Path, fmt: str) -> int:
    """Recover valid local TTS files left next to an empty requested output."""
    candidates = [
        output_path.with_suffix(".system.wav"),
        output_path.with_suffix(".system.aiff"),
        output_path.with_name(f"{output_path.stem}.system."),
        output_path.with_name(f"{output_path.stem}.system"),
    ]
    for candidate in candidates:
        if candidate == output_path or not candidate.exists() or candidate.stat().st_size <= 0:
            continue
        if await _convert_wav_to_format(candidate, output_path, fmt):
            if candidate != output_path:
                with contextlib.suppress(OSError):
                    candidate.unlink()
            return output_path.stat().st_size if output_path.exists() else 0
    return 0


async def _system_speech_written(text: str, fmt: str, speed: float, path: Path) -> bool:
    """Recover a completed host recording if its final format conversion was interrupted."""
    size = await _synthesize_section_with_system_tts(text, fmt, speed, path)
    if size <= 0:
        size = await _recover_system_tts_orphan(path, fmt)
    return size > 0 and _has_audio(path)


# Each input to the concat filter owns a decoder and file descriptor.
_MAX_CONCAT_INPUTS = 32


async def _audio_dimensions(path: Path) -> tuple[int, int]:
    """Read the input rate and channel count without decoding the recording."""
    try:
        import soundfile

        info = await asyncio.to_thread(soundfile.info, path)
        return info.samplerate, info.channels
    except (ImportError, OSError, RuntimeError):
        # Some FFmpeg encodings, such as AAC, are unavailable in libsndfile.
        ffprobe = shutil.which("ffprobe")
        if not ffprobe:
            raise ValueError("audio_stream_info_unavailable") from None
        probe = await run_checked_async(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=sample_rate,channels",
                "-of",
                "json",
                str(path),
            ],
            timeout=30,
            check=False,
        )
        streams = json.loads(probe.stdout).get("streams") if probe.returncode == 0 else None
        if not streams:
            raise ValueError("audio_stream_info_unavailable") from None
        return int(streams[0]["sample_rate"]), int(streams[0]["channels"])


async def _concat_files(file_paths: list[Path], output_path: Path, fmt: str = "mp3") -> bool:
    """Decode each input with its own stream parameters before concatenating."""
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path or not file_paths:
        return False

    async def concatenate(paths: list[Path], output: Path, codec_args: list[str]) -> bool:
        args = [ffmpeg_path, "-y", "-nostdin"]
        for path in paths:
            args.extend(("-i", str(path)))
        inputs = [f"[{index}:a:0]{audio_format},asetpts=PTS-STARTPTS[a{index}]" for index in range(len(paths))]
        streams = "".join(f"[a{index}]" for index in range(len(paths)))
        graph = ";".join([*inputs, f"{streams}concat=n={len(paths)}:v=0:a=1[audio]"])
        args.extend(("-filter_complex", graph, "-map", "[audio]", *codec_args, str(output)))
        proc = await run_checked_async(args, timeout=600, check=False)
        return proc.returncode == 0 and _has_audio(output)

    try:
        dimensions = [await _audio_dimensions(path) for path in dict.fromkeys(file_paths)]
        audio_format = f"aformat=sample_rates={max(rate for rate, _ in dimensions)}"
        channels = {count for _, count in dimensions}
        if len(channels) > 1:
            # Otherwise a mono first input can downmix a later stereo speaker.
            audio_format += f":channel_layouts={max(channels)}c"
        codec = _codec_args_for_format(fmt)
        if len(file_paths) <= _MAX_CONCAT_INPUTS:
            return await concatenate(file_paths, output_path, codec)

        # Keep large briefings bounded. Float PCM intermediates avoid repeated
        # lossy encoding and preserve channel layout across successive batches.
        with tempfile.TemporaryDirectory(dir=output_path.parent) as working_dir:
            paths = file_paths
            generation = 0
            while len(paths) > _MAX_CONCAT_INPUTS:
                merged = []
                for start in range(0, len(paths), _MAX_CONCAT_INPUTS):
                    batch = paths[start : start + _MAX_CONCAT_INPUTS]
                    if len(batch) == 1:
                        merged.append(batch[0])
                        continue
                    intermediate = Path(working_dir) / f"{generation}_{start}.wav"
                    if not await concatenate(batch, intermediate, ["-c:a", "pcm_f32le"]):
                        return False
                    merged.append(intermediate)
                paths = merged
                generation += 1
            return await concatenate(paths, output_path, codec)
    except _MULTI_TTS_NONCRITICAL_EXCEPTIONS:
        return False


async def _normalize_audio(input_path: Path, output_path: Path, target_lufs: float = -16.0) -> bool:
    """Run EBU R128 loudness normalization via ffmpeg."""
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        return False

    cmd = [
        ffmpeg_path,
        "-y",
        "-nostdin",
        "-i",
        str(input_path),
        "-af",
        f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11",
        str(output_path),
    ]
    try:
        proc = await run_checked_async(cmd, timeout=120, check=False)
        return proc.returncode == 0
    except _MULTI_TTS_NONCRITICAL_EXCEPTIONS:
        return False


def _codec_args_for_format(fmt: str) -> list[str]:
    codec_map = {
        "mp3": ["-c:a", "libmp3lame", "-q:a", "2"],
        "wav": ["-c:a", "pcm_s16le"],
        "opus": ["-c:a", "libopus"],
        "flac": ["-c:a", "flac"],
        "aac": ["-c:a", "aac", "-b:a", "128k"],
    }
    return codec_map.get(fmt, ["-c:a", "libmp3lame", "-q:a", "2"])


def _group_speaker_segments(speaker_segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group synthesized section segments by speaker while preserving first-seen order."""
    groups_by_id: dict[str, dict[str, Any]] = {}
    ordered_groups: list[dict[str, Any]] = []

    for segment in speaker_segments:
        speaker_id = str(segment.get("speaker_id") or "").strip()
        if not speaker_id:
            continue

        group = groups_by_id.get(speaker_id)
        if group is None:
            group = {
                "speaker_id": speaker_id,
                "label": segment.get("label") or speaker_id.replace("_", " ").title(),
                "voice": segment.get("voice"),
                "model": segment.get("model"),
                "provider": segment.get("provider"),
                "fallback": False,
                "fallback_reason": None,
                "segments": [],
            }
            groups_by_id[speaker_id] = group
            ordered_groups.append(group)

        group["fallback"] = bool(group["fallback"] or segment.get("fallback"))
        if segment.get("fallback_reason") and not group.get("fallback_reason"):
            group["fallback_reason"] = segment.get("fallback_reason")
        group["segments"].append(segment)

    return ordered_groups


def _speaker_section_metadata(segment: dict[str, Any]) -> dict[str, Any]:
    """Return per-section metadata embedded in one per-speaker artifact record."""
    section_metadata = {
        "section_index": segment["section_index"],
        "voice": segment["voice"],
        "model": segment["model"],
        "provider": segment["provider"],
        "fallback": bool(segment["fallback"]),
    }
    if segment.get("fallback_reason"):
        section_metadata["fallback_reason"] = segment.get("fallback_reason")
    return section_metadata


async def _probe_duration_seconds(path: Path) -> float | None:
    ffprobe_path = shutil.which("ffprobe")
    if not ffprobe_path:
        return None
    cmd = [
        ffprobe_path,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    try:
        proc = await run_checked_async(cmd, timeout=30, check=False)
        if proc.returncode != 0:
            return None
        text = (proc.stdout or b"").decode("utf-8", errors="ignore").strip()
        if not text:
            return None
        parsed = float(text)
        if parsed <= 0:
            return None
        return parsed
    except _MULTI_TTS_NONCRITICAL_EXCEPTIONS:
        return None


async def _mix_background_track(
    *,
    speech_path: Path,
    background_audio_uri: str,
    output_path: Path,
    fmt: str,
    volume: float,
    delay_ms: int,
    fade_seconds: float,
    context: dict[str, Any],
    config: dict[str, Any],
) -> bool:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        return False

    try:
        if background_audio_uri.startswith("file://"):
            background_path = resolve_workflow_file_uri(background_audio_uri, context, config)
        else:
            background_path = resolve_workflow_file_path(background_audio_uri, context, config)
    except _MULTI_TTS_NONCRITICAL_EXCEPTIONS:
        return False

    if not background_path.exists():
        return False

    speech_duration = await _probe_duration_seconds(speech_path)
    delay_ms = max(0, int(delay_ms))
    fade_seconds = max(0.0, float(fade_seconds))
    volume = max(0.0, min(2.0, float(volume)))

    bg_filters: list[str] = [f"volume={volume:.4f}"]
    if delay_ms > 0:
        bg_filters.append(f"adelay={delay_ms}|{delay_ms}")
    if fade_seconds > 0:
        bg_filters.append(f"afade=t=in:st=0:d={fade_seconds:.3f}")
        if speech_duration is not None and speech_duration > fade_seconds:
            fade_out_start = max(0.0, speech_duration - fade_seconds)
            bg_filters.append(f"afade=t=out:st={fade_out_start:.3f}:d={fade_seconds:.3f}")
    if speech_duration is not None:
        bg_filters.append(f"atrim=0:{speech_duration:.3f}")
    bg_filters.append("asetpts=N/SR/TB")
    filter_complex = (
        f"[1:a]{','.join(bg_filters)}[bg];" "[0:a][bg]amix=inputs=2:duration=first:dropout_transition=2[mix]"
    )

    cmd = [
        ffmpeg_path,
        "-y",
        "-nostdin",
        "-i",
        str(speech_path),
        "-stream_loop",
        "-1",
        "-i",
        str(background_path),
        "-filter_complex",
        filter_complex,
        "-map",
        "[mix]",
        *_codec_args_for_format(fmt),
        str(output_path),
    ]
    try:
        proc = await run_checked_async(cmd, timeout=180, check=False)
        return proc.returncode == 0 and output_path.exists()
    except _MULTI_TTS_NONCRITICAL_EXCEPTIONS:
        return False


@registry.register(
    "multi_voice_tts",
    category="audio",
    description="Multi-voice TTS: per-section synthesis + concatenation + normalization",
    parallelizable=True,
    config_model=MultiVoiceTTSConfig,
    tags=["audio", "speech", "multi-voice"],
)
async def run_multi_voice_tts_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Multi-voice TTS: synthesize per-section, concatenate, normalize.

    Config:
      - sections: list[{voice, text}] - Sections from compose step
      - voice_assignments: dict - Voice marker -> Kokoro voice ID
      - default_provider: str | None = None - Preferred TTS provider for primary synthesis
      - provider: str | None = None - Legacy alias for default_provider
      - default_model: str = "kokoro"
      - default_voice: str = "af_heart"
      - fallback_provider: str | None = None - Only alternate provider for eligible section failures
      - fallback_model: str | None = None - Uses the selected provider's model default when omitted
      - fallback_voice: str | None = None - Voice for the alternate provider
      - response_format: str = "mp3"
      - speed: float = 1.0
      - pause_duration_seconds: float = 1.0
      - normalize: bool = True
      - target_lufs: float = -16.0
    Output:
      - audio_uri, format, sections_generated, size_bytes, normalized
    """
    if _cancelled(context):
        return {"__status__": "cancelled"}

    sections = config.get("sections") or []
    if not sections:
        prev = context.get("prev") or context.get("last") or {}
        if isinstance(prev, dict):
            sections = prev.get("sections") or []

    if not sections:
        raise AdapterError("missing_sections")

    voice_assignments = config.get("voice_assignments") or {}
    if not voice_assignments:
        prev = context.get("prev") or context.get("last") or {}
        if isinstance(prev, dict):
            voice_assignments = prev.get("voice_assignments") or {}

    default_model = str(config.get("default_model") or "kokoro")
    default_provider = str(config.get("default_provider") or config.get("provider") or "").strip() or None
    default_voice = str(config.get("default_voice") or "af_heart")
    fmt = _normalize_audio_format(config.get("response_format"))
    ext = fmt
    try:
        speed = float(config.get("speed", 1.0))
    except (TypeError, ValueError):
        speed = 1.0
    pause_duration = float(config.get("pause_duration_seconds", 1.0))
    do_normalize = bool(config.get("normalize", True))
    target_lufs = float(config.get("target_lufs", -16.0))
    fallback_route = _fallback_route(config)
    background_audio_uri = config.get("background_audio_uri")
    allow_system_tts_fallback = _system_tts_fallback_enabled(config.get("allow_system_tts_fallback"))
    if isinstance(background_audio_uri, str):
        normalized_bg_uri = background_audio_uri.strip()
        if normalized_bg_uri.lower() in {"", "none", "null"}:
            background_audio_uri = None
        else:
            background_audio_uri = normalized_bg_uri
    else:
        background_audio_uri = None
    try:
        background_volume = float(config.get("background_volume", 0.15))
    except (TypeError, ValueError):
        background_volume = 0.15
    background_volume = max(0.0, min(2.0, background_volume))
    try:
        background_delay_ms = int(config.get("background_delay_ms", 0))
    except (TypeError, ValueError):
        background_delay_ms = 0
    background_delay_ms = max(0, min(120000, background_delay_ms))
    try:
        background_fade_seconds = float(config.get("background_fade_seconds", 2.0))
    except (TypeError, ValueError):
        background_fade_seconds = 2.0
    background_fade_seconds = max(0.0, min(30.0, background_fade_seconds))

    import time as _time

    step_run_id = str(context.get("step_run_id") or f"mvtts_{int(_time.time() * 1000)}")
    out_dir = resolve_artifacts_dir(step_run_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Generate per-section audio files
    speaker_segments: list[dict[str, Any]] = []
    retry_system_texts: list[str] = []
    system_tts_fallback_used = False

    for idx, section in enumerate(sections):
        text = section.get("text", "").strip()
        if not text:
            continue

        voice_marker = section.get("voice", "HOST")
        kokoro_voice = voice_assignments.get(voice_marker, default_voice)
        section_path = out_dir / f"section_{idx:03d}.{ext}"

        # Strip [pause] markers from text; we'll insert silence between sections.
        # Then apply speech-focused text cleanup.
        clean_text = clean_text_for_tts(text.replace("[pause]", " "))
        if not clean_text:
            continue

        routes = [(default_provider, default_model, kokoro_voice)]
        if fallback_route:
            routes.append(fallback_route)
        speech: dict[str, str | bool | None] | None = None
        try_system = allow_system_tts_fallback
        for attempt, (provider, model, voice) in enumerate(routes):
            if _cancelled(context):
                return {"__status__": "cancelled"}
            try:
                route = await _synthesize_section(
                    clean_text, model, voice, fmt, speed, section_path, provider=provider,
                    user_id=resolve_context_user_int(context),
                )
            except Exception as exc:  # noqa: BLE001 - optional host engines also handle legacy SDK initialization errors.
                if attempt:
                    logger.warning("Section {} fallback TTS also failed", idx)
                else:
                    logger.warning("Section {} TTS failed with {}/{}", idx, model, voice)
                if is_retryable_error(exc):
                    continue
                # Explicit host fallback has historically covered legacy provider
                # initialization failures as well. Invalid input never goes to it.
                if isinstance(exc, TTSError):
                    try_system = try_system and isinstance(exc, (TTSConfigurationError, TTSGenerationError))
                elif isinstance(exc, (ValueError, TypeError, OSError)):
                    try_system = False
                break
            else:
                speech = {**route, "fallback": bool(attempt)}
                if attempt:
                    speech["fallback_reason"] = "primary_tts_failed"
                break

        if speech is None and try_system:
            if _cancelled(context):
                return {"__status__": "cancelled"}
            if await _system_speech_written(clean_text, fmt, speed, section_path):
                speech = {
                    "provider": "system",
                    "voice": "system",
                    "model": "system_tts",
                    "fallback": True,
                    "fallback_reason": "system_tts_fallback",
                }
                system_tts_fallback_used = True
            else:
                retry_system_texts.append(clean_text)
        if speech is not None:
            speaker_segments.append(
                {
                    **speech,
                    "path": section_path,
                    "section_index": idx,
                    "speaker_id": str(voice_marker),
                    "label": str(voice_marker).replace("_", " ").title(),
                }
            )

    concat_path = out_dir / f"briefing_raw.{ext}"
    if _cancelled(context):
        return {"__status__": "cancelled"}
    if not speaker_segments and retry_system_texts:
        if await _system_speech_written(" ".join(retry_system_texts), fmt, speed, concat_path):
            speaker_segments.append(
                {
                    "path": concat_path,
                    "section_index": 0,
                    "speaker_id": "system",
                    "label": "System",
                    "provider": "system",
                    "voice": "system",
                    "model": "system_tts",
                    "fallback": True,
                    "fallback_reason": "system_tts_final_fallback",
                }
            )
            system_tts_fallback_used = True

    sections_generated = len(speaker_segments)
    if not sections_generated:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise AdapterError("no_sections_generated")

    segment_files = [segment["path"] for segment in speaker_segments]
    if sections_generated > 1 and pause_duration > 0:
        silence_path = out_dir / f"silence.{ext}"
        if await _generate_silence(pause_duration, silence_path, fmt):
            with_pauses = [segment_files[0]]
            for path in segment_files[1:]:
                with_pauses.extend((silence_path, path))
            segment_files = with_pauses

    if len(segment_files) == 1:
        # Single file, just rename
        source_path = segment_files[0]
        if source_path != concat_path:
            source_path.rename(concat_path)
        for segment in speaker_segments:
            if segment.get("path") == source_path:
                segment["path"] = concat_path
    else:
        concat_ok = await _concat_files(segment_files, concat_path, fmt)
        if not concat_ok or not _has_audio(concat_path):
            shutil.rmtree(out_dir, ignore_errors=True)
            raise AdapterError("concat_failed")

    # Normalize
    final_path = concat_path
    normalized = False
    if do_normalize:
        norm_path = out_dir / f"briefing.{ext}"
        if await _normalize_audio(concat_path, norm_path, target_lufs) and _has_audio(norm_path):
            final_path = norm_path
            normalized = True
        else:
            final_path = concat_path

    background_mixed = False
    if background_audio_uri:
        mixed_path = out_dir / f"briefing_mixed.{ext}"
        mixed_ok = await _mix_background_track(
            speech_path=final_path,
            background_audio_uri=background_audio_uri,
            output_path=mixed_path,
            fmt=ext,
            volume=background_volume,
            delay_ms=background_delay_ms,
            fade_seconds=background_fade_seconds,
            context=context,
            config=config,
        )
        if mixed_ok and _has_audio(mixed_path):
            final_path = mixed_path
            background_mixed = True
        else:
            logger.warning("multi_voice_tts: background mix requested but failed; returning narration-only audio")

    if _cancelled(context):
        return {"__status__": "cancelled"}
    size_bytes = final_path.stat().st_size

    # Register artifacts
    audio_artifact_id = None
    try:
        if callable(context.get("add_artifact")):
            import mimetypes

            watchlist_metadata = watchlist_artifact_metadata(context)
            for ordinal, speaker_group in enumerate(_group_speaker_segments(speaker_segments)):
                valid_segments = [
                    segment
                    for segment in speaker_group["segments"]
                    if isinstance(segment.get("path"), Path) and segment["path"].exists()
                ]
                if not valid_segments:
                    continue

                if len(valid_segments) == 1:
                    speaker_path = valid_segments[0]["path"]
                else:
                    speaker_path = out_dir / f"speaker_{ordinal:03d}.{ext}"
                    speaker_concat_ok = await _concat_files(
                        [segment["path"] for segment in valid_segments],
                        speaker_path,
                        fmt,
                    )
                    if not speaker_concat_ok or not _has_audio(speaker_path):
                        logger.warning(
                            f"multi_voice_tts: failed to aggregate speaker artifact for {speaker_group['speaker_id']}"
                        )
                        continue

                speaker_sections = [_speaker_section_metadata(segment) for segment in valid_segments]
                speaker_mime, _ = mimetypes.guess_type(str(speaker_path))
                context["add_artifact"](
                    type="tts_audio",
                    uri=f"file://{speaker_path}",
                    size_bytes=speaker_path.stat().st_size,
                    mime_type=speaker_mime or "application/octet-stream",
                    metadata={
                        **watchlist_metadata,
                        "speaker_artifact": True,
                        "speaker_id": speaker_group["speaker_id"],
                        "label": speaker_group["label"],
                        "voice": speaker_group["voice"],
                        "model": speaker_group["model"],
                        "provider": speaker_group["provider"],
                        "sections_count": len(speaker_sections),
                        "sections": speaker_sections,
                        "format": ext,
                        "multi_voice": True,
                        "fallback_artifact": speaker_group["fallback"],
                        "fallback_reason": speaker_group.get("fallback_reason"),
                        "system_tts_fallback": bool(system_tts_fallback_used),
                    },
                    artifact_id=f"mvtts_speaker_{uuid.uuid4()}",
                )

            mime, _ = mimetypes.guess_type(str(final_path))
            audio_artifact_id = f"mvtts_{uuid.uuid4()}"
            program_metadata = public_program_artifact_metadata(
                config.get("program_metadata"),
                speech_ready=True,
            )
            context["add_artifact"](
                type="tts_audio",
                uri=f"file://{final_path}",
                size_bytes=size_bytes,
                mime_type=mime or "application/octet-stream",
                metadata={
                    **watchlist_metadata,
                    **program_metadata,
                    "model": default_model,
                    "sections_generated": sections_generated,
                    "format": ext,
                    "multi_voice": True,
                    "background_mixed": background_mixed,
                    "system_tts_fallback": bool(system_tts_fallback_used),
                    "final_artifact": True,
                },
                artifact_id=audio_artifact_id,
            )
    except _MULTI_TTS_NONCRITICAL_EXCEPTIONS:
        audio_artifact_id = None

    outputs: dict[str, Any] = {
        "audio_uri": f"file://{final_path}",
        "audio_path": str(final_path),
        "format": ext,
        "sections_generated": sections_generated,
        "size_bytes": size_bytes,
        "normalized": normalized,
        "background_mixed": background_mixed,
        "system_tts_fallback": system_tts_fallback_used,
    }

    if audio_artifact_id:
        outputs["artifact_id"] = audio_artifact_id
        outputs["download_url"] = f"/api/v1/workflows/artifacts/{audio_artifact_id}/download"

    return outputs
