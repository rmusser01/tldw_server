"""Shared inference bounds and model-scoped style loading for Supertonic ONNX."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from threading import Lock
from typing import Any, NamedTuple

import numpy as np

from ..tts_exceptions import TTSValidationError

MAX_STEPS = 20


def validate_steps(value: object, provider: str, maximum: int = MAX_STEPS) -> int:
    """Validate request and deployment values without truncation or boolean coercion."""
    if type(value) is not int or not 1 <= value <= maximum:
        raise TTSValidationError(f"Supertonic step count must be an integer from 1 to {maximum}", provider=provider)
    return value


_SENTENCE_BOUNDARY = re.compile(
    r"(?<!Mr\.)(?<!Mrs\.)(?<!Ms\.)(?<!Dr\.)(?<!Prof\.)(?<!Sr\.)(?<!Jr\.)(?<!Ph\.D\.)(?<!etc\.)"
    r"(?<!e\.g\.)(?<!i\.e\.)(?<!vs\.)(?<!Inc\.)(?<!Ltd\.)(?<!Co\.)(?<!Corp\.)(?<!St\.)(?<!Ave\.)"
    r"(?<!Blvd\.)(?<!\b[A-Z]\.)(?<=[.!?])\s+"
)


def chunk_text(text: str, max_len: int = 300) -> list[str]:
    """Group sentences by paragraph and split oversized sentences at words or code points."""
    if max_len < 1:
        raise ValueError("Chunk length must be positive")
    chunks = []
    for paragraph in re.split(r"\n\s*\n+", text.strip()):
        current = ""
        for sentence in _SENTENCE_BOUNDARY.split(paragraph.strip()):
            if current and len(current) + len(sentence) + 1 <= max_len:
                current += " " + sentence
                continue
            if current:
                chunks.append(current)
            start = 0
            while len(sentence) - start > max_len:
                end = start + max_len
                boundary = end
                while boundary > start and not sentence[boundary].isspace():
                    boundary -= 1
                if boundary == start:
                    boundary = end
                part = sentence[start:boundary].strip()
                if part:
                    chunks.append(part)
                start = boundary
                while start < len(sentence) and sentence[start].isspace():
                    start += 1
            current = sentence[start:].strip()
        if current:
            chunks.append(current)
    return chunks


def assemble_audio(
    segments: Iterable[tuple[np.ndarray, np.ndarray]],
    sample_rate: int,
    silence_duration: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Join once while preserving the engine's duration estimates and silence rounding."""
    parts: list[np.ndarray] = []
    silence = None
    for wave, duration in segments:
        if not parts:
            total = duration.copy()
        else:
            if silence is None:
                silence = np.zeros((1, int(silence_duration * sample_rate)), dtype=np.float32)
            parts.append(silence)
            total += duration + silence_duration
        parts.append(wave)
    if not parts:
        raise TTSValidationError("Supertonic requires non-empty text")
    return (parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)), total


class Style(NamedTuple):
    """Read-only voice tensors consumed by both ONNX pipelines."""

    ttl: np.ndarray
    dp: np.ndarray


def _style_tensor(field: dict[str, Any]) -> np.ndarray:
    """Validate one single-speaker tensor before batching."""
    dims = field["dims"]
    if len(dims) != 3 or any(type(d) is not int or d < 1 for d in dims) or dims[0] != 1:
        raise ValueError("Invalid Supertonic voice dimensions")
    data = np.asarray(field["data"], dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("Invalid Supertonic voice values")
    return data.reshape(dims[1], dims[2])


def load_voice_style(voice_style_paths: list[str], verbose: bool = False) -> Style:
    """Read each style once and return a batch of matching tensor shapes."""
    ttl, dp = [], []
    for path in voice_style_paths:
        with Path(path).open(encoding="utf-8") as stream:
            style = json.load(stream)
        ttl.append(_style_tensor(style["style_ttl"]))
        dp.append(_style_tensor(style["style_dp"]))
    result = Style(np.stack(ttl), np.stack(dp))
    for tensor in result:
        tensor.flags.writeable = False
    if verbose:
        print(f"Loaded {len(ttl)} voice styles")
    return result


def _version(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class VoiceStyleCache:
    """One current style per configured path for the lifetime of one loaded model."""

    def __init__(self, loader: Callable[[list[str], bool], Style]) -> None:
        self._loader = loader
        self._lock = Lock()
        self._styles: dict[Path, tuple[tuple[int, ...], Style]] = {}

    def clear(self) -> None:
        """Release all cached voice-style tensors."""
        with self._lock:
            self._styles.clear()

    def __call__(self, path: Path) -> Style:
        """Run in a worker thread so file access and concurrent first loads stay off the loop."""
        with self._lock:
            version = _version(path)
            cached = self._styles.get(path)
            if cached and cached[0] == version:
                return cached[1]
            # Drop stale tensors immediately on version mismatch so a failed reload cannot
            # leave behind an old entry that collides on same-tick in-place writes.
            self._styles.pop(path, None)
            style = self._loader([str(path)], False)
            if version != _version(path):
                raise ValueError("Supertonic voice style changed while loading")
            self._styles[path] = version, style
            return style
