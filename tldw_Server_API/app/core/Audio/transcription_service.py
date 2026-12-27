from functools import lru_cache
from typing import Optional

from tldw_Server_API.app.core.Audio.whisper_models import normalize_whisper_model


@lru_cache(maxsize=1)
def _valid_whisper_model_sizes() -> set[str]:
    """Cached lookup of known faster-whisper model sizes."""
    try:
        from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Lib import (  # type: ignore
            WhisperModel as _WhisperModel,
        )

        return set(getattr(_WhisperModel, "valid_model_sizes", []))
    except Exception:
        # If the import fails (e.g., dependencies missing), fall back to empty set
        return set()


def _map_openai_audio_model_to_whisper(model: Optional[str]) -> str:
    """Resolve a Whisper request without importing the provider at module load."""
    return normalize_whisper_model(model, _valid_whisper_model_sizes() if model else None)
