from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import tempfile
import time
from bisect import bisect_right
from dataclasses import asdict, dataclass
from functools import partial
from operator import attrgetter
from pathlib import Path
from typing import Any, TypedDict

from loguru import logger
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.schemas.audio_schemas import OpenAISpeechRequest
from tldw_Server_API.app.api.v1.schemas.audiobook_schemas import AlignmentPayload, ChapterPreview
from tldw_Server_API.app.core.Audiobooks.alignment_utils import (
    AlignmentAnchor,
    apply_alignment_anchors_to_payload,
    scale_alignment_payload,
    stitch_alignment_payloads,
)
from tldw_Server_API.app.core.Audiobooks.chapter_detection import detect_chapters as _detect_chapters
from tldw_Server_API.app.core.Audiobooks.publication import (
    OUTPUT_TYPE_ALIGNMENT,
    OUTPUT_TYPE_AUDIO,
    OUTPUT_TYPE_PACKAGE,
    OUTPUT_TYPE_SUBTITLE,
    AudiobookJobError,
    audiobook_quota,
)
from tldw_Server_API.app.core.Audiobooks.publication import (
    AudiobookArtifactQuota as AudiobookArtifactQuota,
)
from tldw_Server_API.app.core.Audiobooks.publication import (
    publish_audiobook_output as _create_output_and_link,
)
from tldw_Server_API.app.core.Audiobooks.subtitle_generator import generate_subtitles
from tldw_Server_API.app.core.Audiobooks.subtitle_parser import normalize_subtitle_source
from tldw_Server_API.app.core.Audiobooks.tag_parser import (
    ScalarMarker,
    SpeedMarker,
    TagParseResult,
    TimestampMarker,
    build_chapters_from_markers,
    parse_tagged_text,
)
from tldw_Server_API.app.core.config import get_config_value
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.Collections_DB import AudiobookProjectOwnershipConflict, CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.Ingestion_Media_Processing.Books.Book_Processing_Lib import (
    extract_epub_metadata_from_text,
    process_epub,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.path_utils import resolve_safe_local_path
from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF.PDF_Processing_Lib import (
    extract_text_and_format_from_pdf,
)
from tldw_Server_API.app.core.Jobs.event_stream import emit_job_event
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerLeaseLost
from tldw_Server_API.app.core.Metrics.metrics_logger import log_counter, log_histogram
from tldw_Server_API.app.core.TTS.adapter_registry import TTSProvider
from tldw_Server_API.app.core.TTS.audio_converter import AudioConverter
from tldw_Server_API.app.core.TTS.gateway_preflight import gateway_route_provenance
from tldw_Server_API.app.core.TTS.tts_exceptions import (
    TTSAuthenticationError,
    TTSError,
    TTSModelNotFoundError,
    TTSProviderNotConfiguredError,
    TTSValidationError,
)
from tldw_Server_API.app.core.TTS.tts_job_output import AudioSpool, SpeechWriteError
from tldw_Server_API.app.core.TTS.tts_request_resolution import normalize_tts_provider as normalize_tts_provider_name
from tldw_Server_API.app.core.TTS.tts_service_v2 import get_tts_service_v2
from tldw_Server_API.app.core.TTS.tts_validation import TTSInputValidator
from tldw_Server_API.app.core.Usage.audio_quota import can_start_job, finish_job, increment_jobs_started

_AUDIOBOOK_JOBS_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    EOFError,
    FileNotFoundError,
    ImportError,
    IndexError,
    json.JSONDecodeError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
)

DOMAIN = "audiobooks"
JOB_TYPE = "audiobook_generate"

SUPPORTED_TTS_FORMATS = {"mp3", "wav", "flac", "opus", "aac", "pcm"}


@dataclass
class ChapterPlanItem:
    chapter_id: str
    title: str | None
    text: str
    start_offset: int
    end_offset: int
    voice: str | None
    speed: float | None
    tts_backend: str | None
    tts_allow_fallback: bool | None
    voice_profile_id: str | None
    index: int
    total: int
    alignment_anchors: list[AlignmentAnchor]


@dataclass
class VoiceProfileConfig:
    profile_id: str
    default_voice: str | None
    default_speed: float | None
    overrides: dict[str, dict[str, Any | None]]


@dataclass(frozen=True)
class ChapterSegment:
    text: str
    start_offset: int
    end_offset: int


DEFAULT_KITTEN_TTS_MODEL = "KittenML/kitten-tts-nano-0.8"
DEFAULT_KITTEN_TTS_VOICE = "Bella"
DEFAULT_KITTEN_TTS_PROVIDER = "kitten_tts"
DEFAULT_OPENAI_TTS_VOICE = "alloy"
DEFAULT_KOKORO_TTS_VOICE = "af_heart"
DEFAULT_OMNIVOICE_TTS_MODEL = "omnivoice"
DEFAULT_OMNIVOICE_TTS_VOICE = "auto"
CLONE_REQUIRED_TTS_VOICE = "clone_required"


def _is_concrete_tts_voice(voice: str | None) -> bool:
    if voice is None:
        return False
    normalized = str(voice).strip()
    if not normalized:
        return False
    if normalized.lower() == "clone_required":
        return False
    if normalized.lower().startswith("custom:"):
        return bool(normalized.split(":", 1)[-1].strip())
    return True


def _resolve_audiobook_generation_defaults(
    provider: str | None,
    model: str | None,
    voice: str | None,
) -> tuple[str, str, str]:
    provider_hint = _normalize_tts_provider(provider) or _infer_tts_provider_from_model(model)
    if provider_hint is None:
        return DEFAULT_KITTEN_TTS_PROVIDER, DEFAULT_KITTEN_TTS_MODEL, voice or DEFAULT_KITTEN_TTS_VOICE

    resolved_model = _resolve_tts_model(provider_hint, model)
    resolved_voice = _resolve_tts_voice(provider_hint, voice)
    return provider_hint, resolved_model, resolved_voice


def _normalize_tts_provider(value: str | None) -> str | None:
    if value is None:
        return None
    provider = normalize_tts_provider_name(value)
    if provider is None:
        return None
    if not provider:
        return None
    try:
        TTSProvider(provider)
    except ValueError as exc:
        raise AudiobookJobError(f"unknown_tts_provider:{provider}", retryable=False) from exc
    return provider


def _is_kokoro_request(provider: str | None, model: str | None) -> bool:
    if provider:
        return str(provider).strip().lower() == "kokoro"
    if model:
        return str(model).strip().lower().startswith("kokoro")
    return False


def _canonicalize_omnivoice_model(model: str | None) -> str | None:
    if model is None:
        return None
    normalized = str(model).strip()
    collapsed = normalized.lower().replace("-", "").replace("_", "")
    if collapsed == "omnivoice":
        return DEFAULT_OMNIVOICE_TTS_MODEL
    return normalized


def _resolve_tts_model(provider: str | None, model: str | None) -> str:
    provider_norm = str(provider).strip().lower() if provider else ""
    if model is not None:
        model_value = _canonicalize_omnivoice_model(model)
        if model_value is not None:
            return model_value
    if provider_norm == "openai":
        return "tts-1"
    if provider_norm == "kitten_tts":
        return DEFAULT_KITTEN_TTS_MODEL
    if provider_norm == "":
        return DEFAULT_KITTEN_TTS_MODEL
    if provider_norm == "kokoro":
        return "kokoro"
    if provider_norm == "omnivoice":
        return DEFAULT_OMNIVOICE_TTS_MODEL
    if provider_norm == "pocket_tts_cpp":
        return "pocket_tts_cpp"
    if provider_norm == "pocket_tts":
        return "pocket_tts"
    return ""


def _resolve_tts_voice(provider: str | None, voice: str | None) -> str:
    if voice is not None:
        return str(voice)
    provider_norm = str(provider).strip().lower() if provider else ""
    if provider_norm in {"", "kitten_tts"}:
        return DEFAULT_KITTEN_TTS_VOICE
    if provider_norm == "openai":
        return DEFAULT_OPENAI_TTS_VOICE
    if provider_norm == "kokoro":
        return DEFAULT_KOKORO_TTS_VOICE
    if provider_norm == "omnivoice":
        return DEFAULT_OMNIVOICE_TTS_VOICE
    if provider_norm in {"pocket_tts_cpp", "pocket_tts"}:
        return CLONE_REQUIRED_TTS_VOICE
    return DEFAULT_KITTEN_TTS_VOICE


def _infer_tts_provider_from_model(model: str | None) -> str | None:
    canonical = _canonicalize_omnivoice_model(model)
    if not canonical:
        return None
    m = canonical.lower()
    if m in {"tts-1", "tts-1-hd"}:
        return "openai"
    if (
        m.startswith("kitten_tts")
        or m.startswith("kitten-tts")
        or m.startswith("kittentts")
        or m.startswith("kittenml/kitten-tts")
    ):
        return "kitten_tts"
    if m.startswith("kokoro"):
        return "kokoro"
    if m.startswith("omnivoice") or m.startswith("omni-voice") or m.startswith("omni_voice"):
        return "omnivoice"
    if m.startswith("higgs"):
        return "higgs"
    if m.startswith("dia"):
        return "dia"
    if m.startswith("chatterbox"):
        return "chatterbox"
    if m.startswith("vibevoice"):
        return "vibevoice"
    if m.startswith("neutts"):
        return "neutts"
    if m.startswith("eleven"):
        return "elevenlabs"
    if m.startswith("index_tts") or m.startswith("indextts"):
        return "index_tts"
    if m.startswith("supertonic2") or m.startswith("supertonic-2") or m.startswith("tts-supertonic2"):
        return "supertonic2"
    if m.startswith("supertonic") or m.startswith("tts-supertonic"):
        return "supertonic"
    if m.startswith("pocket_tts_cpp") or m.startswith("pocket-tts-cpp"):
        return "pocket_tts_cpp"
    if m.startswith("pocket"):
        return "pocket_tts"
    if m.startswith("echo-tts") or m.startswith("echo_tts") or m.startswith("jordand/echo-tts"):
        return "echo_tts"
    return None


def _sanitize_filename(value: str) -> str:
    cleaned = value.replace("\x00", "").strip()
    cleaned = cleaned.replace(os.sep, "_")
    if os.altsep:
        cleaned = cleaned.replace(os.altsep, "_")
    out = []
    for ch in cleaned:
        if ch.isalnum() or ch in {"_", "-", "."}:
            out.append(ch)
        else:
            out.append("_")
    name = "".join(out).strip("._")
    while "__" in name:
        name = name.replace("__", "_")
    return name[:80] or "output"


def _build_filename(prefix: str, suffix: str, ext: str) -> str:
    base = _sanitize_filename(prefix)
    tag = _sanitize_filename(suffix)
    ext_clean = _sanitize_filename(ext)
    tail = f"_{tag}.{ext_clean}"
    # Keep the role and extension when a Unicode display title fills a basename.
    remaining = 255 - len(tail.encode("utf-8"))
    return base.encode("utf-8")[:remaining].decode("utf-8", errors="ignore") + tail


def _resolve_item_title(item_metadata: dict[str, Any], source_metadata: dict[str, Any]) -> str | None:
    for key in ("title", "project_title", "name"):
        value = item_metadata.get(key)
        if value:
            return str(value)
    value = source_metadata.get("title")
    if value:
        return str(value)
    return None


def _build_item_tag(item_index: int, item_title: str | None) -> str:
    tag = f"item_{item_index + 1}"
    if item_title:
        tag = f"{tag}_{item_title}"
    return tag


def _resolve_item_requests(payload: dict[str, Any]) -> list[dict[str, Any]]:
    items = payload.get("items")
    default_output = payload.get("output") or {}
    default_subtitles = payload.get("subtitles") or {}
    default_metadata = payload.get("metadata") or {}
    default_voice_profile_id = payload.get("voice_profile_id")
    default_tts_backend = payload.get("tts_backend")
    default_tts_allow_fallback = payload.get("tts_allow_fallback")
    default_tts_voice = payload.get("tts_voice")
    default_tts_provider = None if default_tts_backend else _normalize_tts_provider(
        payload.get("tts_provider") or default_metadata.get("tts_provider")
    )
    default_tts_model = payload.get("tts_model") or default_metadata.get("tts_model")

    if items is None:
        source = payload.get("source") or {}
        if not source:
            raise AudiobookJobError("missing_source", retryable=False)
        if not default_output:
            raise AudiobookJobError("missing_output", retryable=False)
        if not default_tts_backend and _is_kokoro_request(default_tts_provider, default_tts_model) and not default_subtitles:
            raise AudiobookJobError("missing_subtitles", retryable=False)
        return [
            {
                "source": source,
                "output": default_output,
                "subtitles": default_subtitles,
                "chapters": payload.get("chapters"),
                "voice_profile_id": default_voice_profile_id,
                "metadata": default_metadata,
                "tts_provider": default_tts_provider,
                "tts_model": default_tts_model,
                "tts_backend": default_tts_backend,
                "tts_allow_fallback": default_tts_allow_fallback,
                "tts_voice": default_tts_voice,
            }
        ]

    if not isinstance(items, list) or not items:
        raise AudiobookJobError("items_empty", retryable=False)

    resolved: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise AudiobookJobError("invalid_item", retryable=False)
        source = item.get("source") or {}
        if not source:
            raise AudiobookJobError("missing_item_source", retryable=False)
        item_override = item.get("metadata") or {}
        tts_backend = item.get("tts_backend") or default_tts_backend
        tts_allow_fallback = item.get("tts_allow_fallback")
        if tts_allow_fallback is None:
            tts_allow_fallback = default_tts_allow_fallback
        tts_voice = item.get("tts_voice") or default_tts_voice
        tts_provider = None if tts_backend else _normalize_tts_provider(
            item.get("tts_provider") or item_override.get("tts_provider") or default_tts_provider
        )
        tts_model = item.get("tts_model") or item_override.get("tts_model") or default_tts_model
        output_cfg = item.get("output") or default_output
        subtitle_cfg = item.get("subtitles") if "subtitles" in item else default_subtitles
        if not output_cfg:
            raise AudiobookJobError("missing_item_output", retryable=False)
        if not tts_backend and _is_kokoro_request(tts_provider, tts_model) and not subtitle_cfg:
            raise AudiobookJobError("missing_item_subtitles", retryable=False)
        item_metadata = {}
        if default_metadata:
            item_metadata.update(default_metadata)
        if item_override:
            item_metadata.update(item_override)
        resolved.append(
            {
                "source": source,
                "output": output_cfg,
                "subtitles": subtitle_cfg,
                "chapters": item.get("chapters"),
                "voice_profile_id": item.get("voice_profile_id") or default_voice_profile_id,
                "metadata": item_metadata,
                "item_index": idx,
                "tts_provider": tts_provider,
                "tts_model": tts_model,
                "tts_backend": tts_backend,
                "tts_allow_fallback": tts_allow_fallback,
                "tts_voice": tts_voice,
            }
        )
    return resolved


def _progress_percent(
    item_index: int,
    item_total: int,
    chapter_index: int,
    chapter_total: int,
    offset: float,
) -> int:
    item_total = max(1, item_total)
    chapter_total = max(1, chapter_total)
    within = (chapter_index + offset) / chapter_total
    return int(((item_index + within) / item_total) * 100)


def _progress_message(
    stage: str,
    *,
    chapter_index: int | None = None,
    chapters_total: int | None = None,
    item_index: int | None = None,
    items_total: int | None = None,
) -> str:
    payload: dict[str, Any] = {"stage": stage}
    if chapter_index is not None:
        payload["chapter_index"] = int(chapter_index)
    if chapters_total is not None:
        payload["chapters_total"] = int(chapters_total)
    if item_index is not None:
        payload["item_index"] = int(item_index)
    if items_total is not None:
        payload["items_total"] = int(items_total)
    return json.dumps(payload)


def _get_chapter_chunk_max_chars() -> int | None:
    env_val = os.getenv("AUDIOBOOK_CHAPTER_MAX_CHARS")
    cfg_val = get_config_value("Audiobooks", "chapter_max_chars")
    if env_val is None and cfg_val is None:
        env_val = os.getenv("AUDIOBOOK_MAX_CHARS")
        cfg_val = get_config_value("Audiobooks", "max_chars")
    raw = env_val if env_val is not None else cfg_val
    if raw is None:
        return None
    try:
        max_chars = int(raw)
    except (TypeError, ValueError):
        return None
    if max_chars <= 0:
        return None
    return max_chars


def _split_text_by_max_chars(text: str, max_chars: int) -> list[ChapterSegment]:
    if max_chars <= 0 or len(text) <= max_chars:
        return [ChapterSegment(text=text, start_offset=0, end_offset=len(text))]
    segments: list[ChapterSegment] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + max_chars, length)
        if end < length:
            window = text[start:end]
            split_candidates = [
                window.rfind("\n"),
                window.rfind(". "),
                window.rfind("! "),
                window.rfind("? "),
                window.rfind(" "),
            ]
            best = max(split_candidates)
            split_at = start + best + 1 if best > 0 else end
        else:
            split_at = end
        if split_at <= start:
            split_at = end
        segments.append(
            ChapterSegment(
                text=text[start:split_at],
                start_offset=start,
                end_offset=split_at,
            )
        )
        start = split_at
    return segments


async def _resolve_segment_duration_ms(
    alignment_payload: dict | None,
    audio_path: Path | None,
) -> int:
    if alignment_payload:
        words = alignment_payload.get("words") or []
        if words:
            try:
                end_ms = int(words[-1].get("end_ms") or 0)
                if end_ms > 0:
                    return end_ms
            except _AUDIOBOOK_JOBS_NONCRITICAL_EXCEPTIONS:
                pass
    if audio_path is not None:
        duration = await AudioConverter.get_duration(audio_path)
        if duration > 0:
            return int(round(duration * 1000))
    return 0


def _build_segment_offsets_ms(durations_ms: list[int]) -> list[int]:
    offsets: list[int] = []
    total = 0
    for duration in durations_ms:
        offsets.append(total)
        total += max(0, int(duration))
    return offsets


def _resolve_upload_path(upload_id: str, user_id: int) -> Path | None:
    if not upload_id:
        return None
    base_dir = DatabasePaths.get_user_temp_outputs_dir(user_id)
    safe_path = resolve_safe_local_path(Path(upload_id), base_dir)
    if safe_path is None:
        return None
    if not safe_path.exists():
        return None
    return safe_path


def _normalize_subtitles(text: str, input_type: str) -> str:
    return normalize_subtitle_source(text, input_type)


def _load_source_text(source: dict[str, Any], user_id: int) -> tuple[str, dict[str, Any], TagParseResult]:
    input_type = source.get("input_type")
    metadata: dict[str, Any] = {"source_type": input_type}
    text: str | None = None

    raw_text = source.get("raw_text")
    if raw_text:
        text = raw_text
        title, author = extract_epub_metadata_from_text(text)
        if title:
            metadata["title"] = title
        if author:
            metadata["author"] = author
    else:
        media_id = source.get("media_id")
        upload_id = source.get("upload_id")
        if media_id is not None:
            try:
                media_id_int = int(media_id)
            except (TypeError, ValueError) as exc:
                raise AudiobookJobError("invalid_media_id", retryable=False) from exc
            db_path = DatabasePaths.get_media_db_path(user_id)
            with managed_media_database(
                "audiobook_worker",
                db_path=str(db_path),
                initialize=False,
            ) as media_db:
                record = media_db.get_media_by_id(media_id_int)
            if not record:
                raise AudiobookJobError("media_not_found", retryable=False)
            text = record.get("content") or ""
            metadata["title"] = record.get("title")
            if record.get("author"):
                metadata["author"] = record.get("author")
        elif upload_id:
            upload_path = _resolve_upload_path(upload_id, user_id)
            if upload_path is None:
                raise AudiobookJobError("upload_not_found", retryable=False)
            try:
                if input_type == "epub":
                    result = process_epub(str(upload_path), perform_chunking=False)
                    text = result.get("content") or ""
                    meta = result.get("metadata") or {}
                    if meta.get("title"):
                        metadata["title"] = meta.get("title")
                    if meta.get("author"):
                        metadata["author"] = meta.get("author")
                elif input_type == "pdf":
                    text = extract_text_and_format_from_pdf(str(upload_path))
                else:
                    text = upload_path.read_text(encoding="utf-8", errors="ignore")
            except _AUDIOBOOK_JOBS_NONCRITICAL_EXCEPTIONS as exc:
                raise AudiobookJobError("parse_failed", retryable=False) from exc

    if text is None:
        raise AudiobookJobError("no_source_text", retryable=False)
    normalized = _normalize_subtitles(text, str(input_type or "txt").lower())
    tag_result = parse_tagged_text(normalized)
    if tag_result.chapter_markers or tag_result.voice_markers or tag_result.speed_markers or tag_result.ts_markers:
        metadata["tag_markers"] = tag_result.as_metadata()
    return tag_result.clean_text, metadata, tag_result


def _build_chapter_plan(
    text: str,
    chapter_specs: list[dict[str, Any]] | None,
    *,
    language: str | None = None,
    custom_pattern: str | None = None,
    tag_result: TagParseResult | None = None,
    voice_profile: VoiceProfileConfig | None = None,
) -> list[ChapterPlanItem]:
    """Build chapter work items from explicit specs, tags, or detected headings."""
    detected: list[ChapterPreview]
    if tag_result and tag_result.chapter_markers:
        detected = build_chapters_from_markers(
            text,
            tag_result.chapter_markers,
            warnings=tag_result.warnings,
        )
    else:
        detected = _detect_chapters(text, language=language, custom_pattern=custom_pattern)
    if not detected:
        detected = [
            ChapterPreview(
                chapter_id="ch_001",
                title=None,
                start_offset=0,
                end_offset=len(text),
                word_count=max(1, len(text.split())),
            )
        ]
    chapter_map = {chapter.chapter_id: chapter for chapter in detected}

    selected: list[dict[str, Any]]
    if chapter_specs:
        invalid_ids = [
            str(spec.get("chapter_id"))
            for spec in chapter_specs
            if spec.get("chapter_id") not in chapter_map
        ]
        if invalid_ids:
            raise AudiobookJobError(f"unknown_chapter_id:{invalid_ids[0]}", retryable=False)
        selected = [spec for spec in chapter_specs if spec.get("include") is not False]
    else:
        selected = [
            {"chapter_id": chapter.chapter_id, "include": True}
            for chapter in detected
        ]

    if not selected:
        raise AudiobookJobError("no_chapters_selected", retryable=False)

    voices = sorted(tag_result.voice_markers, key=attrgetter("offset")) if tag_result else []
    speeds = sorted(tag_result.speed_markers, key=attrgetter("offset")) if tag_result else []
    timestamps = _index_chapter_timestamps(detected, tag_result.ts_markers) if tag_result else {}

    plan: list[ChapterPlanItem] = []
    for spec in selected:
        chapter_id = spec.get("chapter_id") or "ch_001"
        preview = chapter_map.get(chapter_id)
        if preview:
            chapter_text = text[preview.start_offset : preview.end_offset]
            title = preview.title
            start_offset = preview.start_offset
            end_offset = preview.end_offset
            tag_voice = _resolve_marker_value(voices, start_offset)
            tag_speed = _resolve_marker_value(speeds, start_offset)
            anchors = [
                AlignmentAnchor(offset=marker.offset - start_offset, time_ms=marker.time_ms)
                for marker in timestamps.get(chapter_id, ())
            ]
        else:
            chapter_text = text
            title = None
            start_offset = 0
            end_offset = len(text)
            tag_voice = None
            tag_speed = None
            anchors = []
        profile_voice = voice_profile.default_voice if voice_profile else None
        profile_speed = voice_profile.default_speed if voice_profile else None
        if voice_profile and chapter_id in voice_profile.overrides:
            override = voice_profile.overrides[chapter_id]
            if override.get("voice") is not None:
                profile_voice = override.get("voice")
            if override.get("speed") is not None:
                profile_speed = override.get("speed")
        voice_override = (
            spec.get("voice")
            if spec.get("voice") is not None
            else tag_voice if tag_voice is not None else profile_voice
        )
        speed_override = (
            spec.get("speed")
            if spec.get("speed") is not None
            else tag_speed if tag_speed is not None else profile_speed
        )
        plan.append(
            ChapterPlanItem(
                chapter_id=chapter_id,
                title=title,
                text=chapter_text,
                start_offset=start_offset,
                end_offset=end_offset,
                voice=voice_override,
                speed=speed_override,
                tts_backend=spec.get("tts_backend"),
                tts_allow_fallback=spec.get("tts_allow_fallback"),
                voice_profile_id=voice_profile.profile_id if voice_profile else None,
                index=len(plan),
                total=len(selected),
                alignment_anchors=anchors,
            )
        )

    total = len(plan)
    plan = [
        ChapterPlanItem(
            chapter_id=item.chapter_id,
            title=item.title,
            text=item.text,
            start_offset=item.start_offset,
            end_offset=item.end_offset,
            voice=item.voice,
            speed=item.speed,
            tts_backend=item.tts_backend,
            tts_allow_fallback=item.tts_allow_fallback,
            voice_profile_id=item.voice_profile_id,
            index=i,
            total=total,
            alignment_anchors=item.alignment_anchors,
        )
        for i, item in enumerate(plan)
    ]
    return plan


def _refresh_tag_marker_metadata(metadata: dict[str, Any], tag_result: TagParseResult) -> None:
    """Refresh copied tag metadata after chapter planning mutates warnings."""
    if "tag_markers" in metadata:
        metadata["tag_markers"] = tag_result.as_metadata()


def _sanitize_source_ref(source: dict[str, Any]) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    input_type = source.get("input_type")
    if input_type:
        sanitized["input_type"] = input_type
    if source.get("upload_id"):
        sanitized["upload_id"] = source.get("upload_id")
    if source.get("media_id") is not None:
        sanitized["media_id"] = source.get("media_id")
    if source.get("raw_text"):
        sanitized["raw_text_len"] = len(str(source.get("raw_text")))
    return sanitized


def _build_project_source_ref(item_requests: list[dict[str, Any]]) -> str | None:
    if not item_requests:
        return None
    if len(item_requests) == 1:
        source = item_requests[0].get("source") or {}
        return json.dumps(_sanitize_source_ref(source))
    items: list[dict[str, Any]] = []
    for idx, item in enumerate(item_requests):
        item_meta = item.get("metadata") or {}
        item_title = _resolve_item_title(item_meta, {})
        items.append(
            {
                "item_index": idx,
                "title": item_title,
                "source": _sanitize_source_ref(item.get("source") or {}),
            }
        )
    return json.dumps({"mode": "batch", "items": items})


def _load_voice_profile(
    collections_db: CollectionsDatabase,
    profile_id: str | None,
) -> VoiceProfileConfig | None:
    if not profile_id:
        return None
    try:
        row = collections_db.get_voice_profile(str(profile_id))
    except KeyError as exc:
        raise AudiobookJobError("voice_profile_not_found", retryable=False) from exc
    overrides: dict[str, dict[str, Any | None]] = {}
    raw_overrides: list[Any] = []
    if row.chapter_overrides_json:
        try:
            raw_overrides = json.loads(row.chapter_overrides_json) or []
        except json.JSONDecodeError:
            raw_overrides = []
    for entry in raw_overrides:
        if not isinstance(entry, dict):
            continue
        chapter_id = entry.get("chapter_id")
        if not chapter_id:
            continue
        overrides[str(chapter_id)] = {
            "voice": entry.get("voice"),
            "speed": entry.get("speed"),
        }
    return VoiceProfileConfig(
        profile_id=str(row.profile_id),
        default_voice=row.default_voice,
        default_speed=float(row.default_speed) if row.default_speed is not None else None,
        overrides=overrides,
    )


async def _time_stretch_chapter(base_path: Path, speed_ratio: float) -> bool:
    """Replace a chapter's audio only when its optional conversion succeeds."""
    published = False
    try:
        # Keep each conversion on the destination filesystem and isolate concurrent attempts.
        with tempfile.TemporaryDirectory(
            dir=base_path.parent, prefix=".stretch-", ignore_cleanup_errors=True
        ) as directory:
            stage = Path(directory) / base_path.name
            if await AudioConverter.time_stretch(base_path, stage, speed_ratio):
                stage.replace(base_path)
                published = True
    except OSError as exc:
        logger.debug("Audiobook time-stretch filesystem error ({})", type(exc).__name__)
    return published


def _resolve_marker_value(
    markers: list[ScalarMarker] | list[SpeedMarker], start_offset: int,
) -> str | float | None:
    """Return the last marker at or before the chapter start from a stable offset sort."""
    index = bisect_right(markers, start_offset, key=attrgetter("offset"))
    return markers[index - 1].value if index else None


def _index_chapter_timestamps(
    chapters: list[ChapterPreview],
    markers: list[TimestampMarker],
) -> dict[str, list[TimestampMarker]]:
    """Group timestamps by detected chapter range, preserving their original order."""
    by_chapter: dict[str, list[TimestampMarker]] = {}
    # Chapter starts and ends are each in source order. Expanded grapheme ends may overlap.
    for marker in markers:
        first = bisect_right(chapters, marker.offset, key=attrgetter("end_offset"))
        stop = bisect_right(chapters, marker.offset, key=attrgetter("start_offset"))
        for chapter in chapters[first:stop]:
            by_chapter.setdefault(chapter.chapter_id, []).append(marker)
    return by_chapter


def _get_time_stretch_max_ratio() -> float | None:
    env_val = os.getenv("AUDIOBOOK_TIME_STRETCH_MAX_RATIO")
    cfg_val = get_config_value("Audiobooks", "time_stretch_max_ratio")
    raw = env_val if env_val is not None else cfg_val
    if raw is None:
        return None
    try:
        ratio = float(raw)
    except (TypeError, ValueError):
        return None
    if ratio <= 1.0:
        return None
    return ratio


def _resolve_time_stretch_ratio(speed: float | None) -> float | None:
    if speed is None:
        return None
    max_ratio = _get_time_stretch_max_ratio()
    if max_ratio is None:
        return None
    if speed == 1.0:
        return None
    lower = 1.0 / max_ratio
    upper = max_ratio
    if lower <= speed <= upper:
        return speed
    return None


def _resolve_output_formats(output_cfg: dict[str, Any]) -> tuple[list[str], bool]:
    formats = output_cfg.get("formats") or []
    resolved: list[str] = []
    wants_m4b = False
    for fmt in formats:
        fmt_lower = str(fmt).lower()
        if fmt_lower == "m4b":
            wants_m4b = True
            continue
        resolved.append(fmt_lower)
    return resolved, wants_m4b


def _explicit_text_validation_backend(
    item_backend: str | None,
    chapter_specs: Any,
) -> str | None:
    """Select neutral text validation when any chapter uses an explicit gateway."""
    if item_backend:
        return item_backend
    if isinstance(chapter_specs, list):
        for chapter in chapter_specs:
            if isinstance(chapter, dict) and chapter.get("tts_backend"):
                return str(chapter["tts_backend"])
    return None


def _validate_text(
    text: str,
    *,
    provider: str | None,
    model: str | None,
    backend: str | None = None,
) -> str:
    validator = TTSInputValidator({"strict_validation": True})
    provider_hint = None
    if not backend:
        provider_hint, _resolved_model, _resolved_voice = _resolve_audiobook_generation_defaults(
            provider,
            model,
            None,
        )
    sanitized = validator.sanitize_text(text, provider=provider_hint)
    if not sanitized or not sanitized.strip():
        raise AudiobookJobError("empty_text_after_sanitization", retryable=False)
    return sanitized


async def _generate_tts_audio(
    *,
    text: str,
    model: str | None,
    provider: str | None,
    backend: str | None,
    allow_fallback: bool | None,
    voice: str | None,
    speed: float | None,
    response_format: str,
    user_id: int | None,
    spool: AudioSpool | None = None,
) -> tuple[bytes, dict | None, dict[str, Any]]:
    """Send chapters directly to their spool. Preserve bytes for direct callers without one."""
    if backend:
        provider_hint = None
        resolved_model = str(model or "")
        resolved_voice = str(voice or "")
    else:
        provider_hint, resolved_model, resolved_voice = _resolve_audiobook_generation_defaults(
            provider,
            model,
            voice,
        )
    request_values: dict[str, Any] = {
        "model": resolved_model,
        "input": text,
        "voice": resolved_voice,
        "response_format": response_format,
        "stream": False,
    }
    if speed is not None:
        request_values["speed"] = float(speed)
    if backend:
        request_values["backend"] = backend
        request_values["allow_fallback"] = bool(allow_fallback)
    request = OpenAISpeechRequest(**request_values)
    tts_service = await get_tts_service_v2()
    audio_iter = tts_service.generate_speech(
        request,
        provider=provider_hint,
        fallback=not bool(backend),
        user_id=user_id,
    )
    chunks: list[bytes] = []
    async with contextlib.aclosing(audio_iter):
        async for chunk in audio_iter:
            if spool is None:
                chunks.append(chunk)
            else:
                await spool.write(chunk)
    metadata = getattr(request, "_tts_metadata", None)
    alignment = metadata.get("alignment") if isinstance(metadata, dict) else None
    route = gateway_route_provenance(
        requested_backend=backend,
        requested_model=resolved_model,
        metadata=metadata,
    )
    return b"".join(chunks), alignment, route


async def _write_tts_segment(segment_path: Path, **options: Any) -> tuple[dict | None, dict[str, Any]]:
    """Publish a complete segment only after all audio and final metadata have arrived."""
    try:
        async with AudioSpool(segment_path.parent) as spool:
            generated = await _generate_tts_audio(spool=spool, **options)
            # Older synthesizers return complete audio, sometimes without routing metadata.
            if len(generated) == 3:
                data, alignment, route = generated
            else:
                data, alignment = generated
                route = {}
            if data:
                await spool.write(data)
            if not spool.size:
                raise AudiobookJobError("empty_audio", retryable=True)
            await spool.publish_segment(segment_path)
            return alignment, route
    except SpeechWriteError as exc:
        raise AudiobookJobError("write_failed", retryable=True) from exc


def _merge_route_metadata(current: dict[str, Any], update: dict[str, Any]) -> None:
    """Merge per-segment route identity while retaining any fallback/conversion use."""
    fallback_used = bool(current.get("fallback_used") or update.get("fallback_used"))
    conversion_used = bool(current.get("conversion_used") or update.get("conversion_used"))
    identity_fields = (
        "requested_backend",
        "requested_model",
        "actual_backend",
        "actual_model",
    )
    mixed_fields = {
        field
        for field in identity_fields
        if current.get(field) is not None
        and update.get(field) is not None
        and current[field] != update[field]
    }
    current.update(update)
    for field in mixed_fields:
        current[field] = "mixed"
    if mixed_fields or current.get("mixed_route"):
        current["mixed_route"] = True
    current["fallback_used"] = fallback_used
    current["conversion_used"] = conversion_used


def _mark_route_metadata_mixed(current: dict[str, Any]) -> None:
    """Mark an aggregate containing routed and unrouted audio as heterogeneous."""
    if not current:
        return
    for field in (
        "requested_backend",
        "requested_model",
        "actual_backend",
        "actual_model",
    ):
        if field in current:
            current[field] = "mixed"
    current["mixed_route"] = True


@dataclass(frozen=True)
class _AudiobookDelivery:
    jm: JobManager
    job_id: int
    job_uuid: str
    lease_id: str
    worker_id: str

    @contextlib.contextmanager
    def lock(self):
        with self.jm.lock_live_lease(self.job_id, self.lease_id) as live:
            if not live:
                raise WorkerLeaseLost("audiobook delivery lost")
            yield

    def check(self) -> None:
        if not self.jm.owns_live_lease(self.job_id, self.lease_id):
            raise WorkerLeaseLost("audiobook delivery lost")

    def progress(self, **values: Any) -> None:
        if not self.jm.update_job_progress(self.job_id, lease_id=self.lease_id, **values):
            raise WorkerLeaseLost("audiobook delivery lost")

    def checkpoints(self, user_id: int) -> Path:
        return DatabasePaths.get_user_temp_outputs_dir(user_id) / f".audiobook-{self.job_uuid}"

    @contextlib.contextmanager
    def render_directories(self, publish_dir: Path, checkpoints: Path):
        """Retire only prior attempt directories belonging to this immutable job."""
        output_root = publish_dir / ".audiobook-staging" / self.job_uuid
        render_root = checkpoints / "attempts"
        with contextlib.ExitStack() as cleanup:
            with self.lock():
                output_root.mkdir(parents=True, exist_ok=True)
                render_root.mkdir(parents=True, exist_ok=True)
                old_stages = [*output_root.iterdir(), *render_root.iterdir()]
                files = cleanup.enter_context(tempfile.TemporaryDirectory(dir=output_root))
                work = cleanup.enter_context(tempfile.TemporaryDirectory(dir=render_root))
            for stage in old_stages:
                shutil.rmtree(stage, ignore_errors=True)
            yield Path(files), Path(work)
        with contextlib.suppress(OSError):
            output_root.rmdir()

    def save_chapter(self, checkpoint: Path, audio: Path, work: Path, route: dict, alignment: dict | None) -> None:
        with tempfile.TemporaryDirectory(dir=work) as directory:
            stage = Path(directory) / "chapter"
            stage.mkdir()
            shutil.copyfile(audio, stage / "audio")
            (stage / "metadata.json").write_text(json.dumps({"route": route, "alignment": alignment}), encoding="utf-8")
            with self.lock():
                stage.rename(checkpoint)

    async def renew(self, seconds: int) -> None:
        while True:
            await asyncio.sleep(seconds / 3)
            if not await asyncio.to_thread(self.jm.renew_live_lease, self.job_id, self.lease_id, seconds=seconds):
                return

    def settle_lost_delivery(self) -> bool:
        current = self.jm.get_job(self.job_id)
        if current and str(current.get("uuid")) == self.job_uuid:
            if current.get("status") in {"completed", "failed", "quarantined", "cancelled"}:
                return True
            if not current.get("cancel_requested_at"):
                return False
            return self.jm.finalize_cancelled(
                self.job_id, expected_uuid=self.job_uuid, worker_id=self.worker_id, lease_id=self.lease_id,
            )
        return False


async def process_audiobook_job(
    job: dict[str, Any], *, job_manager: JobManager | None = None, worker_id: str = "audiobook-worker",
) -> None:
    jm = job_manager or JobManager()
    delivery = _AudiobookDelivery(jm, int(job["id"]), str(job["uuid"]), str(job["lease_id"]), worker_id)
    seconds = max(1, int(os.getenv("JOBS_LEASE_SECONDS", "120") or "120"))
    if not await asyncio.to_thread(jm.renew_live_lease, delivery.job_id, delivery.lease_id, seconds=seconds):
        return
    render = asyncio.create_task(_process_owned_job(job, delivery))
    heartbeat = asyncio.create_task(delivery.renew(seconds))
    try:
        await asyncio.wait((render, heartbeat), return_when=asyncio.FIRST_COMPLETED)
        if render.done():
            await render
        else:
            try:
                await heartbeat
            finally:
                render.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await render
                if delivery.settle_lost_delivery():
                    shutil.rmtree(delivery.checkpoints(int(job["owner_user_id"])), ignore_errors=True)
    finally:
        render.cancel()
        heartbeat.cancel()
        await asyncio.gather(render, heartbeat, return_exceptions=True)


class _AudiobookAck(TypedDict):
    worker_id: str
    lease_id: str
    completion_token: str
    expected_uuid: str
    enforce: bool
    require_live_lease: bool


async def _process_owned_job(job: dict[str, Any], delivery: _AudiobookDelivery) -> None:
    jm = delivery.jm
    worker_id = delivery.worker_id
    ack: _AudiobookAck = {
        "worker_id": worker_id, "lease_id": delivery.lease_id, "completion_token": delivery.lease_id,
        "expected_uuid": delivery.job_uuid, "enforce": True, "require_live_lease": True,
    }
    acquired_slot = False
    user_id = None
    db = None
    project_id = None
    terminal = False
    try:
        delivery.check()
        try:
            user_id = int(job["owner_user_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise AudiobookJobError("invalid owner_user_id", retryable=False) from exc
        payload = job.get("payload")
        if not isinstance(payload, dict):
            raise AudiobookJobError("invalid payload", retryable=False)
        project_id = payload.get("project_id") or f"abk_{delivery.job_id}"
        try:
            item_requests = _resolve_item_requests(payload)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise AudiobookJobError("invalid_audiobook_items", retryable=False) from exc
        ok, message = await can_start_job(user_id)
        if not ok:
            raise AudiobookJobError(message or "concurrency limit")
        await increment_jobs_started(user_id)
        acquired_slot = True
        opening = asyncio.create_task(asyncio.to_thread(CollectionsDatabase, user_id))
        try:
            db = await asyncio.shield(opening)
        except asyncio.CancelledError:
            # The constructor owns a backend reference as soon as its thread returns.
            db = await opening
            raise
        publish_dir = DatabasePaths.get_user_outputs_dir(user_id)
        result = await _render_audiobook(job, delivery, db, user_id, project_id, item_requests, publish_dir)
        delivery.check()
        terminal = jm.complete_job(delivery.job_id, result=result, **ack)
        if terminal:
            try:
                project = db.find_audiobook_job_project(project_id, delivery.job_id, delivery.job_uuid)
                if project is not None:
                    db.update_audiobook_project_status(project.id, status="completed")
                else:
                    logger.warning("Audiobook project missing after Jobs recorded completion")
            except (DatabaseError, *_AUDIOBOOK_JOBS_NONCRITICAL_EXCEPTIONS):
                logger.warning("Audiobook completion stored in Jobs; project status will be read from its receipt")
        else:
            terminal = delivery.settle_lost_delivery()
    except WorkerLeaseLost:
        terminal = delivery.settle_lost_delivery()
    except (AudiobookJobError, TTSError, DatabaseError, *_AUDIOBOOK_JOBS_NONCRITICAL_EXCEPTIONS) as exc:
        if not jm.owns_live_lease(delivery.job_id, delivery.lease_id):
            terminal = delivery.settle_lost_delivery()
            return
        retryable = exc.retryable if isinstance(exc, AudiobookJobError) else not isinstance(
            exc, (AudiobookProjectOwnershipConflict, ValidationError, TTSValidationError, TTSAuthenticationError,
                  TTSModelNotFoundError, TTSProviderNotConfiguredError),
        )
        if isinstance(exc, TTSError):
            reason = (
                "empty_text_after_sanitization"
                if isinstance(exc, TTSValidationError) and str(exc) in {
                    "Text cannot be empty or whitespace only", "Text became empty after sanitization",
                }
                else f"Audiobook synthesis failed ({type(exc).__name__})"
            )
        elif isinstance(exc, ValidationError):
            reason = "invalid_audiobook_request"
        else:
            reason = str(exc)
        if jm.fail_job(delivery.job_id, error=reason, retryable=retryable, **ack):
            current = jm.get_job(delivery.job_id) or {}
            terminal = current.get("status") in {"failed", "quarantined", "cancelled"}
            if terminal and db is not None and project_id is not None and not isinstance(exc, AudiobookProjectOwnershipConflict):
                try:
                    project = db.find_audiobook_job_project(project_id, delivery.job_id, delivery.job_uuid)
                    if project:
                        db.update_audiobook_project_status(project.id, status="failed")
                except (DatabaseError, *_AUDIOBOOK_JOBS_NONCRITICAL_EXCEPTIONS):
                    logger.warning("Audiobook project status unavailable after Jobs recorded its failure")
        else:
            terminal = delivery.settle_lost_delivery()
    finally:
        if acquired_slot and user_id is not None:
            try:
                await finish_job(user_id)
            except _AUDIOBOOK_JOBS_NONCRITICAL_EXCEPTIONS as exc:
                logger.warning("Failed to release audiobook job slot: {}", exc)
        if terminal and user_id is not None:
            shutil.rmtree(delivery.checkpoints(user_id), ignore_errors=True)
        if db is not None:
            db.close()


async def _run_file_operation(operation, *args, **kwargs):
    """Keep the attempt directory and DB open until an admitted thread has finished."""
    pending = asyncio.create_task(asyncio.to_thread(operation, *args, **kwargs))
    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError:
        await asyncio.gather(pending, return_exceptions=True)
        raise


async def _render_audiobook(
    job: dict[str, Any], delivery: _AudiobookDelivery, collections_db: CollectionsDatabase,
    user_id: int, project_id: str, item_requests: list[dict[str, Any]], publish_dir: Path,
) -> dict[str, Any]:
    job_id = delivery.job_id
    payload = job["payload"]
    project_title = payload.get("project_title") or project_id
    language = payload.get("language")
    custom_pattern = payload.get("custom_chapter_pattern")
    total_items = len(item_requests)
    quota_tracker = audiobook_quota(collections_db)
    outputs: list[dict[str, Any]] = []
    job_route: dict[str, Any] = {}
    job_had_unrouted_route = False
    checkpoints = delivery.checkpoints(user_id)
    with delivery.render_directories(publish_dir, checkpoints) as (outputs_dir, temp_outputs_dir):
        project_source_ref = _build_project_source_ref(item_requests)
        queue_settings: dict[str, Any] = {}
        queue_payload = payload.get("queue")
        if isinstance(queue_payload, dict):
            queue_settings = {k: v for k, v in queue_payload.items() if v is not None}
        if "priority" not in queue_settings:
            try:
                job_priority = job.get("priority")
                if job_priority is not None:
                    queue_settings["priority"] = int(job_priority)
            except (TypeError, ValueError):
                pass
        if "batch_group" not in queue_settings:
            batch_group = job.get("batch_group")
            if batch_group:
                queue_settings["batch_group"] = str(batch_group)

        project_settings = {
            "project_id": project_id,
            "project_title": project_title,
            "language": language,
            "custom_chapter_pattern": custom_pattern,
            "output": payload.get("output"),
            "subtitles": payload.get("subtitles"),
            "items_count": total_items,
            "metadata": payload.get("metadata") or {},
            "voice_profile_id": payload.get("voice_profile_id"),
            "tts_provider": payload.get("tts_provider") or (payload.get("metadata") or {}).get("tts_provider"),
            "tts_model": payload.get("tts_model") or (payload.get("metadata") or {}).get("tts_model"),
            "tts_backend": payload.get("tts_backend"),
            "tts_allow_fallback": payload.get("tts_allow_fallback"),
            "tts_voice": payload.get("tts_voice"),
        }
        if queue_settings:
            project_settings["queue"] = queue_settings
        with delivery.lock():
            project_row = collections_db.find_audiobook_job_project(project_id, job_id, delivery.job_uuid)
            resumed = project_row is not None
            prior_outputs = {}
            if project_row is None:
                project_settings["worker_job_uuid"] = delivery.job_uuid
                project_row = collections_db.create_audiobook_project(
                    project_id=project_id, title=project_title, source_ref=project_source_ref,
                    status="processing", settings_json=json.dumps(project_settings),
                )
            else:
                previous_settings = json.loads(project_row.settings_json or "{}")
                if "worker_result" in previous_settings:
                    saved_result = previous_settings["worker_result"]
                    if not isinstance(saved_result, dict):
                        raise AudiobookJobError("invalid saved audiobook result", retryable=False)
                    return saved_result
                prior_outputs = collections_db.audiobook_job_output_ids(project_row.id, job_id)
                project_settings["worker_job_uuid"] = delivery.job_uuid
                collections_db.update_audiobook_project_status(
                    project_row.id, status="processing", settings_json=json.dumps(project_settings),
                )
        project_db_id = project_row.id
        publish_output = partial(
            _create_output_and_link, publish_dir=publish_dir, claim=delivery.lock, prior_outputs=prior_outputs, resuming=resumed,
        )
        global_chapter_index = 0

        delivery.progress(
            progress_message=_progress_message("audiobook_parse"),
            progress_percent=0,
        )
        for item_pos, item in enumerate(item_requests):
            item_index = int(item.get("item_index", item_pos))
            item_source = item.get("source") or {}
            item_output_cfg = item.get("output") or {}
            item_subtitle_cfg_raw = item.get("subtitles")
            item_subtitle_cfg = item_subtitle_cfg_raw or {}
            item_chapter_specs = item.get("chapters")
            item_voice_profile_id = item.get("voice_profile_id")
            item_metadata = item.get("metadata") or {}
            item_tts_backend = item.get("tts_backend")
            item_tts_allow_fallback = item.get("tts_allow_fallback")
            item_tts_voice = item.get("tts_voice")
            item_tts_provider = None if item_tts_backend else _normalize_tts_provider(
                item.get("tts_provider") or item_metadata.get("tts_provider")
            )
            item_tts_model = item.get("tts_model") or item_metadata.get("tts_model")
            item_route: dict[str, Any] = {}
            item_had_unrouted_route = False

            delivery.progress(
                progress_message=_progress_message(
                    "audiobook_parse",
                    item_index=item_index,
                    items_total=total_items,
                ),
                progress_percent=_progress_percent(item_index, total_items, 0, 1, 0.0),
            )
            saved_plan = checkpoints / f"item-{item_pos}.json"
            if saved_plan.exists():
                plan = json.loads(saved_plan.read_text(encoding="utf-8"))
                source_metadata = plan["source"]
                chapter_plan = []
                for spec in plan["chapters"]:
                    spec["alignment_anchors"] = [AlignmentAnchor(**anchor) for anchor in spec["alignment_anchors"]]
                    chapter_plan.append(ChapterPlanItem(**spec))
            else:
                text, source_metadata, tag_result = await _run_file_operation(_load_source_text, item_source, user_id)
                normalized_text = _validate_text(
                    text,
                    provider=item_tts_provider,
                    model=item_tts_model,
                    backend=_explicit_text_validation_backend(
                        item_tts_backend,
                        item_chapter_specs,
                    ),
                )
                voice_profile = _load_voice_profile(collections_db, item_voice_profile_id)
                chapter_plan = _build_chapter_plan(
                    normalized_text,
                    item_chapter_specs,
                    language=language,
                    custom_pattern=custom_pattern,
                    tag_result=tag_result,
                    voice_profile=voice_profile,
                )
                _refresh_tag_marker_metadata(source_metadata, tag_result)
                pending_plan = temp_outputs_dir / saved_plan.name
                await _run_file_operation(
                    pending_plan.write_text,
                    json.dumps({"source": source_metadata, "chapters": [asdict(chapter) for chapter in chapter_plan]}),
                    "utf-8",
                )
                with delivery.lock():
                    pending_plan.replace(saved_plan)

            item_title = _resolve_item_title(item_metadata, source_metadata)
            item_tag = _build_item_tag(item_index, item_title)
            # Database-allocated IDs isolate submissions and retries. Ordinals
            # keep paths distinct even when user-supplied labels normalize alike.
            item_prefix = f"abk_j{job_id}_p{project_db_id}_i{item_pos}"
            download_prefix = f"{project_title}_{item_tag}"
            item_display_title = f"{project_title} {item_tag}"

            per_chapter = bool(item_output_cfg.get("per_chapter", True))
            output_formats, wants_m4b = _resolve_output_formats(item_output_cfg)
            merge = bool(item_output_cfg.get("merge", False) or wants_m4b)
            effective_per_chapter = bool(per_chapter and output_formats)
            if not output_formats and not wants_m4b:
                raise AudiobookJobError("no_output_formats", retryable=False)
            if not effective_per_chapter and not merge:
                raise AudiobookJobError("no_output_targets", retryable=False)
            if output_formats:
                if len(output_formats) > 1 and "wav" in output_formats:
                    base_format = "wav"
                else:
                    base_format = next((fmt for fmt in output_formats if fmt in SUPPORTED_TTS_FORMATS), None)
            else:
                base_format = "wav"
            if base_format is None or base_format not in SUPPORTED_TTS_FORMATS:
                raise AudiobookJobError("no_supported_output_formats", retryable=False)

            subtitle_formats = [str(fmt).lower() for fmt in (item_subtitle_cfg.get("formats") or [])]
            alignment_supported = not item_tts_backend and _is_kokoro_request(
                item_tts_provider,
                item_tts_model,
            )
            if subtitle_formats and not alignment_supported:
                raise AudiobookJobError("subtitles_not_supported_for_provider", retryable=False)
            chapter_audio_paths: list[Path] = []
            chapter_titles: list[str] = []

            total_chapters = len(chapter_plan)
            for chapter in chapter_plan:
                chapter_global_index = global_chapter_index
                chapter_prefix = f"{item_prefix}_c{chapter.index}"
                global_chapter_index += 1
                chapter_backend = chapter.tts_backend or item_tts_backend
                chapter_allow_fallback = chapter.tts_allow_fallback
                if chapter_allow_fallback is None:
                    chapter_allow_fallback = item_tts_allow_fallback
                chapter_voice = chapter.voice or item_tts_voice
                chapter_metadata = {
                    "chapter_id": chapter.chapter_id,
                    "chapter_index": chapter_global_index,
                    "item_index": item_index,
                    "item_tag": item_tag,
                    "item_title": item_title,
                    "voice": chapter_voice,
                    "speed": chapter.speed,
                    "voice_profile_id": chapter.voice_profile_id,
                    "tts_provider": item_tts_provider,
                    "tts_model": item_tts_model,
                }
                if chapter_backend:
                    chapter_metadata["requested_backend"] = chapter_backend
                delivery.progress(
                    progress_message=_progress_message(
                        "audiobook_tts",
                        chapter_index=chapter.index,
                        chapters_total=total_chapters,
                        item_index=item_index,
                        items_total=total_items,
                    ),
                    progress_percent=_progress_percent(
                        item_index,
                        total_items,
                        chapter.index,
                        total_chapters,
                        0.0,
                    ),
                )
                requested_speed = chapter.speed
                time_stretch_ratio = _resolve_time_stretch_ratio(requested_speed)
                tts_speed = 1.0 if time_stretch_ratio else requested_speed
                alignment_payload = None
                chapter_title = chapter.title or f"Chapter {chapter.index + 1}"
                chapter_titles.append(chapter_title)

                base_filename = f"{chapter_prefix}_audio{'' if effective_per_chapter else '_tmp'}.{base_format}"
                base_path = (outputs_dir if effective_per_chapter else temp_outputs_dir) / base_filename

                chapter_route: dict[str, Any]
                checkpoint = checkpoints / str(chapter_global_index)
                if checkpoint.exists():
                    saved = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
                    await _run_file_operation(shutil.copyfile, checkpoint / "audio", base_path)
                    chapter_route = saved["route"]
                    alignment_payload = saved["alignment"]
                else:
                    max_chars = _get_chapter_chunk_max_chars()
                    segments = (
                        _split_text_by_max_chars(chapter.text, max_chars)
                        if max_chars is not None
                        else [ChapterSegment(text=chapter.text, start_offset=0, end_offset=len(chapter.text))]
                    )
                    segment_paths: list[Path] = []
                    segment_alignments: list[dict | None] = []
                    segment_durations: list[int] = []
                    segment_offsets: list[int] = []
                    chapter_route = {}
                    for seg_idx, segment in enumerate(segments):
                        if base_format not in SUPPORTED_TTS_FORMATS:
                            raise AudiobookJobError("unsupported_base_format", retryable=False)
                        delivery.check()
                        if len(segments) == 1:
                            segment_path = base_path
                        else:
                            segment_filename = f"{chapter_prefix}_seg{seg_idx + 1}.{base_format}"
                            segment_path = temp_outputs_dir / segment_filename
                        seg_alignment, segment_route = await _write_tts_segment(
                            segment_path,
                            text=segment.text,
                            model=item_tts_model,
                            provider=item_tts_provider,
                            backend=chapter_backend,
                            allow_fallback=chapter_allow_fallback,
                            voice=chapter_voice,
                            speed=tts_speed,
                            response_format=base_format,
                            user_id=user_id,
                        )
                        if segment_route:
                            _merge_route_metadata(chapter_route, segment_route)
                        if not alignment_supported:
                            seg_alignment = None
                        segment_paths.append(segment_path)
                        segment_offsets.append(segment.start_offset)
                        segment_alignments.append(seg_alignment)
                        segment_durations.append(await _resolve_segment_duration_ms(seg_alignment, segment_path))

                    if len(segment_paths) > 1:
                        ok_concat = await AudioConverter.concat_audio_files(segment_paths, base_path, base_format)
                        if not ok_concat:
                            raise AudiobookJobError("merge_failed", retryable=True)
                        for path in segment_paths:
                            if path == base_path:
                                continue
                            with contextlib.suppress(*_AUDIOBOOK_JOBS_NONCRITICAL_EXCEPTIONS):
                                path.unlink(missing_ok=True)

                    if segment_alignments and all(segment_alignments):
                        payloads = [AlignmentPayload(**payload) for payload in segment_alignments if payload]
                        offsets_ms = _build_segment_offsets_ms(segment_durations)
                        if len(payloads) == len(segment_alignments):
                            alignment_payload = stitch_alignment_payloads(
                                payloads,
                                segment_offsets_ms=offsets_ms,
                                segment_offsets_chars=segment_offsets,
                            ).model_dump()
                    elif len(segment_alignments) == 1 and segment_alignments[0]:
                        alignment_payload = segment_alignments[0]
                    elif segment_alignments and not all(segment_alignments):
                        logger.warning(
                            'audiobook worker: missing alignment for one or more segments in {}',
                            chapter.chapter_id,
                        )

                    if alignment_payload and chapter.alignment_anchors:
                        alignment_model = AlignmentPayload(**alignment_payload)
                        alignment_model = apply_alignment_anchors_to_payload(
                            alignment_model,
                            chapter.alignment_anchors,
                        )
                        alignment_payload = alignment_model.model_dump()
                    if not alignment_supported:
                        alignment_payload = None
                    await _run_file_operation(delivery.save_chapter, checkpoint, base_path, temp_outputs_dir, chapter_route, alignment_payload)

                if chapter_route:
                    chapter_metadata.update(chapter_route)
                    _merge_route_metadata(item_route, chapter_route)
                    _merge_route_metadata(job_route, chapter_route)
                    if item_had_unrouted_route:
                        _mark_route_metadata_mixed(item_route)
                    if job_had_unrouted_route:
                        _mark_route_metadata_mixed(job_route)
                    with contextlib.suppress(*_AUDIOBOOK_JOBS_NONCRITICAL_EXCEPTIONS):
                        emit_job_event(
                            "audiobook.tts.route",
                            job={"id": job_id},
                            attrs={
                                "chapter_id": chapter.chapter_id,
                                "item_index": item_index,
                                **chapter_route,
                            },
                        )
                elif not chapter_backend:
                    item_had_unrouted_route = True
                    job_had_unrouted_route = True
                    _mark_route_metadata_mixed(item_route)
                    _mark_route_metadata_mixed(job_route)
                with delivery.lock():
                    collections_db.create_audiobook_chapter(
                        project_id=project_db_id, chapter_index=chapter_global_index, title=chapter.title,
                        start_offset=chapter.start_offset, end_offset=chapter.end_offset,
                        voice_profile_id=chapter.voice_profile_id, speed=chapter.speed,
                        metadata_json=json.dumps(chapter_metadata), reuse_existing=True,
                    )

                chapter_audio_paths.append(base_path)

                if time_stretch_ratio:
                    if not await _time_stretch_chapter(base_path, time_stretch_ratio):
                        logger.warning(
                            'audiobook worker: keeping original audio and timing for {} (stretch ratio={})',
                            chapter.chapter_id,
                            time_stretch_ratio,
                        )
                    elif alignment_payload:
                        alignment_model = AlignmentPayload(**alignment_payload)
                        alignment_model = scale_alignment_payload(alignment_model, time_stretch_ratio)
                        alignment_payload = alignment_model.model_dump()

                if effective_per_chapter:
                    if base_format not in SUPPORTED_TTS_FORMATS:
                        raise AudiobookJobError("unsupported_base_format", retryable=False)
                    base_meta = {
                        "project_id": project_id,
                        "chapter_id": chapter.chapter_id,
                        "chapter_index": chapter_global_index,
                        "scope": "chapter",
                        "artifact_type": "audio",
                        "source": source_metadata,
                        "format": base_format,
                        "item_index": item_index,
                        "item_tag": item_tag,
                        "item_title": item_title,
                        "tts_provider": item_tts_provider,
                        "tts_model": item_tts_model,
                        **chapter_route,
                    }
                    base_row = await _run_file_operation(
                        publish_output,
                        collections_db,
                        output_type=OUTPUT_TYPE_AUDIO,
                        title=f"{item_display_title} {chapter.chapter_id}",
                        format_=base_format,
                        storage_path=base_filename,
                        download_filename=_build_filename(download_prefix, f"{chapter.chapter_id}_audio", base_format),
                        metadata_json=json.dumps(base_meta),
                        job_id=job_id,
                        project_db_id=project_db_id,
                        outputs_dir=outputs_dir,
                        quota_tracker=quota_tracker,
                    )
                    original_audio = publish_dir / base_row.storage_path
                    if not base_path.samefile(original_audio):
                        await _run_file_operation(shutil.copyfile, original_audio, base_path)
                    outputs.append(
                        {
                            "output_id": base_row.id,
                            "type": OUTPUT_TYPE_AUDIO,
                            "format": base_format,
                            "item_index": item_index,
                            **chapter_route,
                        }
                    )

                    for fmt in output_formats:
                        if fmt == base_format:
                            continue
                        if fmt not in SUPPORTED_TTS_FORMATS:
                            logger.warning(f"audiobook worker: unsupported tts format {fmt}; skipping")
                            continue
                        target_filename = f"{chapter_prefix}_audio.{fmt}"
                        target_path = outputs_dir / target_filename
                        conv_labels = {
                            "from_format": base_format,
                            "to_format": fmt,
                            "chapter_id": chapter.chapter_id,
                        }
                        log_counter("audiobook_audio_convert_attempt", labels=conv_labels)
                        start_convert = time.perf_counter()
                        ok_convert = await AudioConverter.convert_format(base_path, target_path, fmt)
                        duration = time.perf_counter() - start_convert
                        log_histogram("audiobook_audio_convert_duration_seconds", duration, labels=conv_labels)
                        if not ok_convert:
                            log_counter(
                                "audiobook_audio_convert_error",
                                labels={**conv_labels, "error": "conversion_failed"},
                            )
                            logger.warning(
                                f"audiobook worker: conversion failed for {base_format} -> {fmt} ({chapter.chapter_id})"
                            )
                            continue
                        log_counter("audiobook_audio_convert_success", labels=conv_labels)
                        try:
                            size_bytes = target_path.stat().st_size
                            log_histogram("audiobook_audio_convert_bytes", size_bytes, labels=conv_labels)
                        except _AUDIOBOOK_JOBS_NONCRITICAL_EXCEPTIONS:
                            pass
                        meta = {
                            "project_id": project_id,
                            "chapter_id": chapter.chapter_id,
                            "chapter_index": chapter_global_index,
                            "scope": "chapter",
                            "artifact_type": "audio",
                            "source": source_metadata,
                            "format": fmt,
                            "converted_from": base_format,
                            "item_index": item_index,
                            "item_tag": item_tag,
                            "item_title": item_title,
                            "tts_provider": item_tts_provider,
                            "tts_model": item_tts_model,
                            **chapter_route,
                        }
                        row = await _run_file_operation(
                            publish_output,
                            collections_db,
                            output_type=OUTPUT_TYPE_AUDIO,
                            title=f"{item_display_title} {chapter.chapter_id}",
                            format_=fmt,
                            storage_path=target_filename,
                            download_filename=_build_filename(download_prefix, f"{chapter.chapter_id}_audio", fmt),
                            metadata_json=json.dumps(meta),
                            job_id=job_id,
                            project_db_id=project_db_id,
                            outputs_dir=outputs_dir,
                            quota_tracker=quota_tracker,
                        )
                        outputs.append(
                            {
                                "output_id": row.id,
                                "type": OUTPUT_TYPE_AUDIO,
                                "format": fmt,
                                "item_index": item_index,
                                **chapter_route,
                            }
                        )

                if alignment_payload:
                    delivery.progress(
                        progress_message=_progress_message(
                            "audiobook_alignment",
                            chapter_index=chapter.index,
                            chapters_total=total_chapters,
                            item_index=item_index,
                            items_total=total_items,
                        ),
                        progress_percent=_progress_percent(
                            item_index,
                            total_items,
                            chapter.index,
                            total_chapters,
                            0.5,
                        ),
                    )
                    alignment_filename = f"{chapter_prefix}_alignment.json"
                    alignment_path = outputs_dir / alignment_filename
                    await _run_file_operation(
                        alignment_path.write_text,
                        json.dumps(alignment_payload),
                        "utf-8",
                    )
                    align_meta = {
                        "project_id": project_id,
                        "chapter_id": chapter.chapter_id,
                        "chapter_index": chapter_global_index,
                        "scope": "chapter",
                        "artifact_type": "alignment",
                        "format": "json",
                        "item_index": item_index,
                        "item_tag": item_tag,
                        "item_title": item_title,
                        "tts_provider": item_tts_provider,
                        "tts_model": item_tts_model,
                        **chapter_route,
                    }
                    align_row = await _run_file_operation(
                        publish_output,
                        collections_db,
                        output_type=OUTPUT_TYPE_ALIGNMENT,
                        title=f"{item_display_title} {chapter.chapter_id} alignment",
                        format_="json",
                        storage_path=alignment_filename,
                        download_filename=_build_filename(download_prefix, f"{chapter.chapter_id}_alignment", "json"),
                        metadata_json=json.dumps(align_meta),
                        job_id=job_id,
                        project_db_id=project_db_id,
                        outputs_dir=outputs_dir,
                        quota_tracker=quota_tracker,
                    )
                    outputs.append(
                        {
                            "output_id": align_row.id,
                            "type": OUTPUT_TYPE_ALIGNMENT,
                            "format": "json",
                            "item_index": item_index,
                            **chapter_route,
                        }
                    )

                    if subtitle_formats:
                        delivery.progress(
                            progress_message=_progress_message(
                                "audiobook_subtitles",
                                chapter_index=chapter.index,
                                chapters_total=total_chapters,
                                item_index=item_index,
                                items_total=total_items,
                            ),
                            progress_percent=_progress_percent(
                                item_index,
                                total_items,
                                chapter.index,
                                total_chapters,
                                0.75,
                            ),
                        )
                        alignment_model = AlignmentPayload(**alignment_payload)
                        for fmt in subtitle_formats:
                            subtitle_text = generate_subtitles(
                                alignment_model,
                                format=fmt,
                                mode=item_subtitle_cfg.get("mode", "sentence"),
                                variant=item_subtitle_cfg.get("variant", "wide"),
                                source_text=chapter.text,
                                words_per_cue=item_subtitle_cfg.get("words_per_cue"),
                                max_chars=item_subtitle_cfg.get("max_chars"),
                                max_lines=item_subtitle_cfg.get("max_lines"),
                            )
                            subtitle_filename = f"{chapter_prefix}_subtitle.{fmt}"
                            subtitle_path = outputs_dir / subtitle_filename
                            await _run_file_operation(subtitle_path.write_text, subtitle_text, "utf-8")
                            subtitle_meta = {
                                "project_id": project_id,
                                "chapter_id": chapter.chapter_id,
                                "chapter_index": chapter_global_index,
                                "scope": "chapter",
                                "artifact_type": "subtitle",
                                "format": fmt,
                                "item_index": item_index,
                                "item_tag": item_tag,
                                "item_title": item_title,
                                "tts_provider": item_tts_provider,
                                "tts_model": item_tts_model,
                                **chapter_route,
                            }
                            subtitle_row = await _run_file_operation(
                                publish_output,
                                collections_db,
                                output_type=OUTPUT_TYPE_SUBTITLE,
                                title=f"{item_display_title} {chapter.chapter_id} subtitle",
                                format_=fmt,
                                storage_path=subtitle_filename,
                                download_filename=_build_filename(download_prefix, f"{chapter.chapter_id}_subtitle", fmt),
                                metadata_json=json.dumps(subtitle_meta),
                                job_id=job_id,
                                project_db_id=project_db_id,
                                outputs_dir=outputs_dir,
                                quota_tracker=quota_tracker,
                            )
                            outputs.append(
                                {
                                    "output_id": subtitle_row.id,
                                    "type": OUTPUT_TYPE_SUBTITLE,
                                    "format": fmt,
                                    "item_index": item_index,
                                    **chapter_route,
                                }
                            )

                delivery.progress(
                    progress_message=_progress_message(
                        "audiobook_chapter_complete",
                        chapter_index=chapter.index,
                        chapters_total=total_chapters,
                        item_index=item_index,
                        items_total=total_items,
                    ),
                    progress_percent=_progress_percent(
                        item_index,
                        total_items,
                        chapter.index,
                        total_chapters,
                        1.0,
                    ),
                )

            if merge and not per_chapter:
                logger.info("audiobook worker: merge-only output requested for {}", item_tag)

            if merge:
                merged_base_path: Path | None = None
                merged_base_filename: str | None = None
                if output_formats:
                    merged_base_filename = f"{item_prefix}_merged_audio.{base_format}"
                    merged_base_path = outputs_dir / merged_base_filename
                    ok_merge = await AudioConverter.concat_audio_files(
                        chapter_audio_paths,
                        merged_base_path,
                        base_format,
                    )
                    if not ok_merge:
                        raise AudiobookJobError("merge_failed", retryable=True)

                    merged_meta = {
                        "project_id": project_id,
                        "scope": "merged",
                        "artifact_type": "audio",
                        "format": base_format,
                        "item_index": item_index,
                        "item_tag": item_tag,
                        "item_title": item_title,
                        "tts_provider": item_tts_provider,
                        "tts_model": item_tts_model,
                        **item_route,
                    }
                    merged_row = await _run_file_operation(
                        publish_output,
                        collections_db,
                        output_type=OUTPUT_TYPE_AUDIO,
                        title=f"{item_display_title} merged audio",
                        format_=base_format,
                        storage_path=merged_base_filename,
                        download_filename=_build_filename(download_prefix, "merged_audio", base_format),
                        metadata_json=json.dumps(merged_meta),
                        job_id=job_id,
                        project_db_id=project_db_id,
                        outputs_dir=outputs_dir,
                        quota_tracker=quota_tracker,
                    )
                    outputs.append(
                        {
                            "output_id": merged_row.id,
                            "type": OUTPUT_TYPE_AUDIO,
                            "format": base_format,
                            "item_index": item_index,
                            **item_route,
                        }
                    )

                    for fmt in output_formats:
                        if fmt == base_format:
                            continue
                        if fmt not in SUPPORTED_TTS_FORMATS:
                            logger.warning("audiobook worker: unsupported merged format {}; skipping", fmt)
                            continue
                        merged_filename = f"{item_prefix}_merged_audio.{fmt}"
                        merged_path = outputs_dir / merged_filename
                        ok_convert = await AudioConverter.convert_format(merged_base_path, merged_path, fmt)
                        if not ok_convert:
                            logger.warning("audiobook worker: merge conversion failed for {} -> {}", base_format, fmt)
                            continue
                        merged_meta = {
                            "project_id": project_id,
                            "scope": "merged",
                            "artifact_type": "audio",
                            "format": fmt,
                            "converted_from": base_format,
                            "item_index": item_index,
                            "item_tag": item_tag,
                            "item_title": item_title,
                            "tts_provider": item_tts_provider,
                            "tts_model": item_tts_model,
                            **item_route,
                        }
                        merged_row = await _run_file_operation(
                            publish_output,
                            collections_db,
                            output_type=OUTPUT_TYPE_AUDIO,
                            title=f"{item_display_title} merged audio",
                            format_=fmt,
                            storage_path=merged_filename,
                            download_filename=_build_filename(download_prefix, "merged_audio", fmt),
                            metadata_json=json.dumps(merged_meta),
                            job_id=job_id,
                            project_db_id=project_db_id,
                            outputs_dir=outputs_dir,
                            quota_tracker=quota_tracker,
                        )
                        outputs.append(
                            {
                                "output_id": merged_row.id,
                                "type": OUTPUT_TYPE_AUDIO,
                                "format": fmt,
                                "item_index": item_index,
                                **item_route,
                            }
                        )

                if wants_m4b:
                    m4b_filename = f"{item_prefix}_merged_audio.m4b"
                    m4b_path = outputs_dir / m4b_filename
                    m4b_metadata = {
                        "title": item_title or project_title,
                        "artist": source_metadata.get("author"),
                    }
                    ok_m4b = await AudioConverter.package_m4b_with_chapters(
                        chapter_audio_paths,
                        m4b_path,
                        chapter_titles,
                        metadata=m4b_metadata,
                    )
                    if not ok_m4b:
                        raise AudiobookJobError("m4b_packaging_failed", retryable=False)
                    else:
                        m4b_meta = {
                            "project_id": project_id,
                            "scope": "merged",
                            "artifact_type": "package",
                            "format": "m4b",
                            "item_index": item_index,
                            "item_tag": item_tag,
                            "item_title": item_title,
                            "tts_provider": item_tts_provider,
                            "tts_model": item_tts_model,
                            **item_route,
                        }
                        m4b_row = await _run_file_operation(
                            publish_output,
                            collections_db,
                            output_type=OUTPUT_TYPE_PACKAGE,
                            title=f"{item_display_title} m4b",
                            format_="m4b",
                            storage_path=m4b_filename,
                            download_filename=_build_filename(download_prefix, "merged_audio", "m4b"),
                            metadata_json=json.dumps(m4b_meta),
                            job_id=job_id,
                            project_db_id=project_db_id,
                            outputs_dir=outputs_dir,
                            quota_tracker=quota_tracker,
                        )
                        outputs.append(
                            {
                                "output_id": m4b_row.id,
                                "type": OUTPUT_TYPE_PACKAGE,
                                "format": "m4b",
                                "item_index": item_index,
                                **item_route,
                            }
                        )

                if not effective_per_chapter:
                    for path in chapter_audio_paths:
                        try:
                            if path.exists():
                                path.unlink()
                        except _AUDIOBOOK_JOBS_NONCRITICAL_EXCEPTIONS:
                            pass

        result = {"project_id": project_id, "outputs": outputs, **job_route}
        with delivery.lock():
            project_settings["worker_result"] = result
            collections_db.update_audiobook_project_status(
                project_db_id, status="processing", settings_json=json.dumps(project_settings),
            )
        return result


async def run_audiobook_jobs_worker(stop_event: asyncio.Event | None = None) -> None:
    jm = JobManager()
    worker_id = "audiobook-worker"
    poll_sleep = float(os.getenv("JOBS_POLL_INTERVAL_SECONDS", "1.0") or "1.0")

    logger.info("Starting Audiobook Jobs worker")
    while True:
        if stop_event and stop_event.is_set():
            logger.info("Stopping Audiobook Jobs worker on shutdown signal")
            return
        try:
            lease_seconds = int(os.getenv("JOBS_LEASE_SECONDS", "120") or "120")
            job = await asyncio.to_thread(jm.acquire_next_job, domain=DOMAIN, queue="default", lease_seconds=lease_seconds, worker_id=worker_id)
            if not job:
                await asyncio.sleep(poll_sleep)
                continue
            if str(job.get("job_type", "")).lower() != JOB_TYPE:
                jm.fail_job(
                    int(job["id"]),
                    error="unsupported job type",
                    retryable=False,
                    worker_id=worker_id,
                    lease_id=str(job.get("lease_id")),
                    completion_token=str(job.get("lease_id")),
                )
                continue
            await process_audiobook_job(job, job_manager=jm, worker_id=worker_id)
        except _AUDIOBOOK_JOBS_NONCRITICAL_EXCEPTIONS as exc:
            logger.error(f"Audiobook worker loop error: {exc}")


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run_audiobook_jobs_worker())
