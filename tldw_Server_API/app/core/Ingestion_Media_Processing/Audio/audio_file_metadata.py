"""Header-only metadata shared by remote speech-to-text uploads."""

from pathlib import Path

import soundfile as sf


def audio_duration_seconds(path: Path) -> float:
    """Return the duration from the container header, or zero when unavailable."""
    try:
        info = sf.info(str(path))
        return info.frames / info.samplerate if info.frames > 0 and info.samplerate > 0 else 0.0
    except (OSError, RuntimeError, TypeError, ValueError):
        return 0.0
