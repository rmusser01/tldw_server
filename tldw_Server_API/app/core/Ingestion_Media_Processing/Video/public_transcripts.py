"""Short-lived machine segments for independently verified public downloads (ADR-337)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

from cachetools import TTLCache  # type: ignore[import-untyped]  # The pinned environment omits types-cachetools.

_segments: TTLCache[bytes, bytes] = TTLCache(maxsize=64, ttl=900)
_lock = Lock()
_max_entry_bytes = 128 * 1024
_time_fields = {"Time_Start", "Time_End", "start_seconds", "end_seconds"}


@dataclass
class PublicDownload:
    """Evidence from the actual download, separate from user-visible metadata."""

    video_id: str | None = None

    def verify(self, url: str, result: dict[str, Any]) -> None:
        match = re.fullmatch(r"https://(?:(?:www\.)?youtube\.com/watch\?v=|youtu\.be/)([\w-]{11})", url, re.ASCII)
        if (
            match
            and result.get("extractor_key") == "Youtube"
            and result.get("availability") == "public"
            and result.get("id") == match[1]
        ):
            self.video_id = match[1]

    def key(
        self, path: str, *, model: str, language: str | None, start: int, end: int | None, vad: bool
    ) -> bytes | None:
        if not self.video_id or model not in ("tiny", "base", "small", "medium", "large-v3", "distil-large-v3"):
            return None

        from ..Audio import Audio_Custom_Vocabulary as vocabulary
        from ..Audio.Audio_Transcription_Lib import PERSIST_TRANSCRIPTS_DEFAULT
        from ..Audio.stt_provider_adapter import get_stt_provider_registry

        if not PERSIST_TRANSCRIPTS_DEFAULT or vocabulary.initial_prompt_if_enabled() or vocabulary.load_replacements():
            return None
        provider = get_stt_provider_registry().resolve_provider_for_model(model)
        if provider[0] != "faster-whisper":
            return None
        settings = (self.video_id, provider, model, language, start, end, vad)
        with Path(path).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256")
        digest.update(json.dumps(settings).encode())
        return digest.digest()


def read(key: bytes | None) -> list[dict[str, Any]] | None:
    if key is None:
        return None
    with _lock:
        data = _segments.get(key)
    if data is None:
        return None
    # Each caller owns its mutable result, even if downstream processing edits it.
    rows: list[dict[str, Any]] = json.loads(data)
    return rows


def store(key: bytes | None, rows: Any) -> None:
    if key is None or not isinstance(rows, list) or not rows:
        return
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("Text"), str):
            return
        if any(k != "Text" and (k not in _time_fields or not isinstance(v, (int, float))) for k, v in row.items()):
            return
    data = json.dumps(rows).encode()
    if len(data) <= _max_entry_bytes:
        with _lock:
            _segments[key] = data
