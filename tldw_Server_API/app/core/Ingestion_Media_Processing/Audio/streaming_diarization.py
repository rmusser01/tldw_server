"""Bounded live diarization and session-local speaker identity reconciliation."""

from __future__ import annotations

import os
import tempfile
import wave
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np


@dataclass
class _Interval:
    """Sample offsets within the unique PCM stream, excluding decoder overlap."""

    segment_id: int
    start: int
    end: int
    text: str
    speaker: int | None = None


class DiarizationWindow:
    """Keep the last 30 seconds for inference and compact statistics for older turns."""

    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self.limit = sample_rate * 30
        self.samples = np.empty(0, dtype=np.float32)
        self._position = 0
        self._intervals: deque[_Interval] = deque()
        self._speakers: dict[int, dict[str, Any]] = {}
        self.mapping: dict[int, dict[str, Any]] = {}

    def append(self, samples: np.ndarray, segment_id: int, text: str) -> list[dict[str, Any]]:
        """Append a bounded block and return transcript intervals relative to the WAV."""
        start = self._position
        self._position += samples.size
        self._intervals.append(_Interval(segment_id, start, self._position, text))
        retained = max(0, self.samples.size + samples.size - self.limit)
        self.samples = np.concatenate((self.samples[retained:], samples))
        origin = self._position - self.samples.size
        while self._intervals[0].end <= origin:
            self._intervals.popleft()
        return [
            {
                "segment_id": turn.segment_id,
                "text": turn.text,
                "start": max(0, turn.start - origin) / self.sample_rate,
                "end": (turn.end - origin) / self.sample_rate,
            }
            for turn in self._intervals
        ]

    def identify(self, result: dict[str, Any]) -> int | None:
        """Match local clusters one-to-one by shared labeled duration in the window."""
        # Long input segments can span several blocks with the same public ID.
        by_end = {}
        labels = {}
        for seg in result.get("segments") or []:
            segment_id = seg.get("segment_id", seg.get("id"))
            end = round(seg["end"] * self.sample_rate) if seg.get("end") is not None else None
            local = seg.get("speaker_id")
            by_end[segment_id, end] = local
            if local is not None:
                labels[local] = seg.get("speaker_label")
        origin = self._position - self.samples.size
        votes: Counter[tuple[int, int]] = Counter()
        current: int | None = None
        for turn in self._intervals:
            current = by_end.get((turn.segment_id, turn.end - origin), by_end.get((turn.segment_id, None)))
            if current is not None and turn.speaker is not None:
                votes[current, turn.speaker] += turn.end - max(origin, turn.start)

        assigned: dict[int, int] = {}
        used: set[int] = set()
        for (local, stable), _ in votes.most_common():
            if local not in assigned and stable not in used:
                assigned[local] = stable
                used.add(stable)

        # Keep the service's original numbering when no shared turn or prior session speaker contradicts it.
        reserved = used | set(self._speakers)
        for local in dict.fromkeys([current, *(s.get("speaker_id") for s in result.get("speakers") or [])]):
            if local is None or local in assigned:
                continue
            stable = local
            if stable in reserved:
                stable = next(i for i in range(len(reserved) + 1) if i not in reserved)
            assigned[local] = stable
            used.add(stable)
            reserved.add(stable)
        for local, stable in assigned.items():
            name = labels.get(local) if stable == local else None
            self._speakers.setdefault(stable, {"speaker_id": stable, "speaker_label": name or f"SPEAKER_{stable}"})
        speaker = assigned.get(current) if current is not None else None
        self._intervals[-1].speaker = speaker
        return speaker

    def record(self, segment_id: int, speaker: int | None, start: float, end: float) -> dict[str, Any]:
        """Count each transcript interval once, irrespective of how many windows include it."""
        label = {
            "speaker_id": speaker,
            "speaker_label": None if speaker is None else self._speakers[speaker]["speaker_label"],
        }
        self.mapping[segment_id] = label
        if speaker is not None:
            stats = self._speakers[speaker]
            stats.setdefault("first_appearance", start)
            stats["last_appearance"] = end
            stats["segment_count"] = stats.get("segment_count", 0) + 1
            stats["total_time"] = stats.get("total_time", 0.0) + max(0.0, end - start)
        return label

    def speakers(self) -> list[dict[str, Any]]:
        """Return a snapshot in the offline service's descending talk-time order."""
        return sorted((s.copy() for s in self._speakers.values()), key=lambda s: s.get("total_time", 0), reverse=True)


def _pcm16(samples: np.ndarray) -> bytes:
    """Convert one bounded block to little-endian PCM."""
    return bytes((np.clip(samples, -1.0, 1.0) * 32767).astype("<i2"))


def write_window(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """Write the mono window consumed by the offline service."""
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        writer.writeframes(_pcm16(samples))


class ReplayAudio:
    """Stage only uncommitted, explicitly requested replay audio in a disk-backed file."""

    def __init__(self, sample_rate: int, directory: Path | None) -> None:
        self.sample_rate = sample_rate
        self.directory = directory
        self.method: str | None = None
        self._pending = tempfile.TemporaryFile()
        self._path = ""
        self._output: BinaryIO | None = None
        self._wave_writer: wave.Wave_write | None = None

    def append(self, samples: np.ndarray) -> None:
        """Store only new samples, leaving an already published WAV unchanged."""
        self._pending.write(_pcm16(samples))

    def publish(self) -> str:
        """Extend the WAV by the pending suffix, then discard the temporary PCM."""
        if self._output is None:
            if self.directory is not None:
                self.directory.mkdir(parents=True, exist_ok=True)
            fd, self._path = tempfile.mkstemp(prefix="stream_", suffix=".wav", dir=self.directory)
            self._output = os.fdopen(fd, "w+b")
        if self._pending.tell():
            self._pending.seek(0)
            try:
                if self._wave_writer is None:
                    self._write_soundfile(self._output)
                else:
                    self._write_wave(self._output)
            except (ImportError, ValueError, OSError, RuntimeError):
                if self.method:
                    raise
                self._pending.seek(0)
                self._output.seek(0)
                self._output.truncate()
                self._write_wave(self._output)
            self._output.flush()
            self._pending.seek(0)
            self._pending.truncate()
        return self._path

    def _write_soundfile(self, output: BinaryIO) -> None:
        """Reopen on commit to flush the correct WAV header for readers."""
        import soundfile as sf

        output.seek(0)
        handle = (
            sf.SoundFile(output, "r+")
            if self.method
            else sf.SoundFile(output, "w", samplerate=self.sample_rate, channels=1, format="WAV", subtype="PCM_16")
        )
        with handle:
            handle.seek(0, 2)
            while block := self._pending.read(65536):
                handle.write(np.frombuffer(block, dtype="<i2"))
        self.method = "soundfile"

    def _write_wave(self, output: BinaryIO) -> None:
        """Use the standard library writer when soundfile is unavailable."""
        if self._wave_writer is None:
            self._wave_writer = wave.open(output, "wb")
            self._wave_writer.setparams((1, 2, self.sample_rate, 0, "NONE", "not compressed"))
        while block := self._pending.read(65536):
            self._wave_writer.writeframes(block)
        self.method = "wave"

    def close(self) -> None:
        """Release the pending spool and retain only successfully published audio."""
        self._pending.close()
        try:
            if self._wave_writer is not None:
                self._wave_writer.close()
        finally:
            if self._output is not None:
                self._output.close()
                if self.method is None:
                    Path(self._path).unlink(missing_ok=True)
