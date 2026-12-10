import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSRequest
from tldw_Server_API.app.core.TTS.adapters.kokoro_adapter import KokoroAdapter
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSInvalidInputError

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]
RECIPE = "af_bella(2)+af_sky(1)"
STYLES = {
    "af_bella": np.full((510, 1, 256), 1.0, np.float32),
    "af_sky": np.full((510, 1, 256), 4.0, np.float32),
}


def _onnx_adapter():
    a = KokoroAdapter({"kokoro_use_onnx": True})
    a._ensure_audio_normalizer()
    inst = MagicMock()
    inst.voices = STYLES
    inst.create.return_value = (np.zeros(2400, np.float32), 24000)
    a.kokoro_instance = inst
    return a, inst


async def test_onnx_complete_receives_blended_float32_style():
    a, inst = _onnx_adapter()
    await a._generate_complete_kokoro(
        "hi", RECIPE, "en-us", TTSRequest(text="hi", voice=RECIPE, format=AudioFormat.WAV, speed=1.0)
    )
    style = inst.create.call_args.args[1]
    assert isinstance(style, np.ndarray) and style.dtype == np.float32 and np.allclose(style, 2.0)


async def test_onnx_stream_receives_blended_style():
    a, inst = _onnx_adapter()
    inst.create_stream.return_value = iter([(np.zeros(2400, np.float32), 24000)])
    req = TTSRequest(text="hi", voice=RECIPE, format=AudioFormat.WAV, speed=1.0)
    _ = [c async for c in a._stream_audio_kokoro("hi", RECIPE, "en-us", req)]
    assert np.allclose(inst.create_stream.call_args.kwargs["voice"], 2.0)


async def test_recipe_with_unavailable_voice_is_a_400_naming_it():
    a, _ = _onnx_adapter()
    with pytest.raises(TTSInvalidInputError, match="af_nope"):
        await a._generate_complete_kokoro(
            "hi", "af_bella+af_nope", "en-us", TTSRequest(text="x", voice="x", format=AudioFormat.WAV, speed=1.0)
        )


async def test_known_voice_missing_from_bundle_is_a_400_naming_it():
    a, _ = _onnx_adapter()
    with pytest.raises(TTSInvalidInputError, match="af_heart"):
        await a._generate_complete_kokoro(
            "hi", "af_bella+af_heart", "en-us", TTSRequest(text="x", voice="x", format=AudioFormat.WAV, speed=1.0)
        )


async def test_pytorch_pipeline_receives_blended_tensor_and_base_language(monkeypatch):
    seen = {}

    class FakePipeline:
        def __init__(self, lang_code, **_):
            seen["lang"] = lang_code

        def load_voice(self, ref):
            return torch.full((510, 1, 256), 1.0 if "af_bella" in ref else 4.0)

        def __call__(self, text, voice, speed, model):
            seen["voice"] = voice
            return iter([])

    monkeypatch.setitem(sys.modules, "kokoro", types.ModuleType("kokoro"))
    monkeypatch.setitem(sys.modules, "kokoro.pipeline", types.SimpleNamespace(KPipeline=FakePipeline))
    a = KokoroAdapter({"kokoro_use_onnx": False})
    a.kokoro_pt_model = object()
    req = TTSRequest(text="hi", voice=RECIPE, format=AudioFormat.WAV, speed=1.0)
    _ = [c async for c in a._stream_audio_kokoro("hi", RECIPE, "en-us", req)]
    assert seen["lang"] == "a" and torch.allclose(seen["voice"], torch.tensor(2.0))
