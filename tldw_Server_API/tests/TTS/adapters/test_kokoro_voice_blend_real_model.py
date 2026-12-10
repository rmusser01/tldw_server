import io
import os
from pathlib import Path

import numpy as np
import pytest

from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSRequest
from tldw_Server_API.app.core.TTS.adapters.kokoro_adapter import KokoroAdapter

_DIR = Path(os.getenv("KOKORO_ONNX_DIR", "models/kokoro/onnx"))
_MODEL = _DIR / "model.onnx"
_VOICES = _DIR / "voices-v1.0.bin"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(
        not (_MODEL.exists() and _VOICES.exists()),
        reason="Kokoro ONNX model files not available",
    ),
]


async def test_blended_recipe_synthesizes_audible_audio():
    import soundfile as sf

    adapter = KokoroAdapter(
        {"kokoro_use_onnx": True, "kokoro_model_path": str(_MODEL), "kokoro_voices_json": str(_VOICES)}
    )
    assert await adapter.initialize()
    resp = await adapter.generate(
        TTSRequest(
            text="Hello there.",
            voice="af_nicole+af_aoede(0.2)",
            format=AudioFormat.WAV,
            stream=False,
        )
    )
    assert len(resp.audio_data) > 1000
    samples, _ = sf.read(io.BytesIO(resp.audio_data))
    assert np.abs(samples).max() > 0.01
