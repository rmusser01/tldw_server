import asyncio
import base64
import sys
import threading
import types
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

from tldw_Server_API.app.core.TTS import tts_resource_manager
from tldw_Server_API.app.core.TTS import utils as tts_utils
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSRequest
from tldw_Server_API.app.core.TTS.adapters.qwen3_tts_adapter import Qwen3TTSAdapter
from tldw_Server_API.app.core.TTS.tts_exceptions import (
    TTSGenerationError,
    TTSInvalidVoiceReferenceError,
    TTSProviderInitializationError,
    TTSValidationError,
)


class _FakeBackend:
    def __init__(self) -> None:
        self.calls = []

    def generate_custom_voice(self, text, language=None, speaker=None, instruct=None, **_kwargs):
        self.calls.append(
            {
                "mode": "custom",
                "text": text,
                "language": language,
                "speaker": speaker,
                "instruct": instruct,
            }
        )
        return np.zeros(160, dtype=np.float32)

    def generate_voice_design(self, text, language=None, instruct=None, **_kwargs):
        self.calls.append(
            {
                "mode": "design",
                "text": text,
                "language": language,
                "instruct": instruct,
            }
        )
        return np.zeros(160, dtype=np.float32)

    def generate_voice_clone(
        self,
        text,
        language=None,
        ref_audio=None,
        ref_text=None,
        x_vector_only_mode=False,
        voice_clone_prompt=None,
        **_kwargs,
    ):
        self.calls.append(
            {
                "mode": "clone",
                "text": text,
                "language": language,
                "ref_audio": ref_audio,
                "ref_text": ref_text,
                "x_vector_only_mode": x_vector_only_mode,
                "voice_clone_prompt": voice_clone_prompt,
            }
        )
        return np.zeros(160, dtype=np.float32)


@pytest.fixture
def fake_qwen_module(monkeypatch):
    holder = {"backend": None, "last_model_id": None}
    module = types.ModuleType("qwen_tts")

    class FakeQwen3TTS:
        @classmethod
        def from_pretrained(cls, model_id, **_kwargs):
            holder["last_model_id"] = model_id
            backend = _FakeBackend()
            holder["backend"] = backend
            return backend

    module.Qwen3TTS = FakeQwen3TTS
    monkeypatch.setitem(sys.modules, "qwen_tts", module)
    return holder


@pytest.fixture
def fake_qwen_model_module(monkeypatch):
    holder = {"backend": None, "last_model_id": None}
    module = types.ModuleType("qwen_tts")

    class FakeQwen3TTSModel:
        @classmethod
        def from_pretrained(cls, model_id, **_kwargs):
            holder["last_model_id"] = model_id
            backend = _FakeBackend()
            holder["backend"] = backend
            return backend

    module.Qwen3TTSModel = FakeQwen3TTSModel
    monkeypatch.setitem(sys.modules, "qwen_tts", module)
    return holder


@pytest.mark.asyncio
async def test_cancelled_clone_keeps_reference_until_worker_finishes(fake_qwen_module):
    adapter = Qwen3TTSAdapter({"runtime": "upstream", "device": "cpu"})
    await adapter.ensure_initialized()
    model = adapter.MODEL_BASE_06B
    pipeline = await adapter._get_pipeline(model)
    started, release = threading.Event(), threading.Event()
    paths, reads = [], []

    def clone(text, ref_audio_path, **kwargs):
        paths.append(Path(ref_audio_path))
        started.set()
        assert release.wait(5)
        reads.append(paths[0].read_bytes())
        return np.zeros(128, dtype=np.int16)

    pipeline.generate_voice_clone = clone
    request = TTSRequest(text="Read", voice="Vivian", format=AudioFormat.PCM, stream=False,
                         voice_reference=b"RIFFvoice", extra_params={"reference_text": "Hello"})
    task = asyncio.create_task(adapter._generate_pcm_for_text(request, model, request.text))
    try:
        assert await asyncio.to_thread(started.wait, 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert paths[0].exists()
    finally:
        release.set()
    async with asyncio.timeout(5):
        async with tts_utils.tts_generation_lock(pipeline):
            assert reads == [b"RIFFvoice"]
            assert not paths[0].exists()


@pytest.mark.asyncio
async def test_retirement_detaches_aliases_and_rejects_stale_waiter(fake_qwen_module):
    adapter = Qwen3TTSAdapter({"runtime": "upstream", "device": "cpu"})
    await adapter.ensure_initialized()
    model, alias = adapter.MODEL_CUSTOMVOICE_06B, adapter.MODEL_CUSTOMVOICE_17B
    pipeline = await adapter._get_pipeline(model)
    adapter._pipelines[alias] = pipeline
    closes = []
    pipeline.close = lambda: closes.append(threading.get_ident())
    pipeline.shutdown = lambda: closes.append("duplicate")
    request = TTSRequest(text="Read", voice="Vivian", format=AudioFormat.PCM, stream=False)
    async with asyncio.timeout(5):
        async with tts_utils.tts_generation_lock(pipeline):
            waiter = asyncio.create_task(adapter._generate_pcm_for_text(request, alias, request.text))
            await asyncio.sleep(0)
            adapter._drop_pipeline(model, pipeline)
            adapter._drop_pipeline(alias, pipeline)
            assert not closes
            assert not adapter._pipelines
            replacement = await adapter._get_pipeline(model)
            adapter._drop_pipeline(model, pipeline)
            assert (await adapter._generate_pcm_for_text(request, model, request.text)).size
            assert len(replacement.calls) == 1
        with pytest.raises(TTSGenerationError):
            await waiter
        await adapter._cleanup_resources()
        assert not pipeline.calls
        assert len(closes) == 1 and closes[0] != threading.get_ident()


@pytest.mark.asyncio
@pytest.mark.parametrize("capacity", [1, 2])
async def test_shared_pipeline_retired_once_across_adapters(fake_qwen_module, monkeypatch, capacity):
    manager = tts_resource_manager.TTSResourceManager({"model_cache_max_entries": capacity})
    monkeypatch.setattr(manager.memory_monitor, "is_memory_critical", lambda: False)
    monkeypatch.setattr(tts_resource_manager, "get_resource_manager", AsyncMock(return_value=manager))
    first, second = (Qwen3TTSAdapter({"runtime": "upstream"}) for _ in range(2))
    await first.ensure_initialized()
    await second.ensure_initialized()
    pipeline = await first._get_pipeline(first.MODEL_CUSTOMVOICE_06B)
    second._pipeline_builders = [("shared", lambda _: pipeline)]
    closed = []

    async def close():
        closed.append(True)

    pipeline.close = close
    if capacity == 1:
        # Registering the second alias evicts the first inside register_model.
        with pytest.raises(TTSProviderInitializationError, match="evicted"):
            await second._get_pipeline(second.MODEL_CUSTOMVOICE_17B)
    else:
        assert await second._get_pipeline(second.MODEL_CUSTOMVOICE_17B) is pipeline
        first._drop_pipeline(first.MODEL_CUSTOMVOICE_06B, pipeline)
    assert not first._pipelines
    assert not second._pipelines
    await asyncio.wait_for(second._cleanup_resources(), 5)
    assert not manager._model_cache
    await asyncio.wait_for(asyncio.gather(first.close(), second.close()), 5)
    assert closed == [True]


@pytest.mark.asyncio
async def test_cancelled_factory_disposes_late_coroutine_before_retirement(fake_qwen_module):
    adapter = Qwen3TTSAdapter({"runtime": "upstream", "device": "cpu"})
    await adapter.ensure_initialized()
    model = adapter.MODEL_CUSTOMVOICE_06B
    pipeline = await adapter._get_pipeline(model)
    started, release = threading.Event(), threading.Event()
    results, events = [], []

    async def generate():
        pytest.fail("disconnected generation must not start")

    def factory(**kwargs):
        started.set()
        assert release.wait(5)
        results.append(generate())
        return results[0]

    def close():
        events.append("closed" if results and results[0].cr_frame is None else "premature")

    pipeline.generate_custom_voice = factory
    pipeline.close = close
    request = TTSRequest(text="Read", voice="Vivian", stream=False, format=AudioFormat.PCM)
    task = asyncio.create_task(adapter._generate_pcm_for_text(request, model, request.text))
    try:
        assert await asyncio.to_thread(started.wait, 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        adapter._drop_pipeline(model, pipeline)
        await asyncio.sleep(0)
        assert not events
    finally:
        release.set()
    await asyncio.wait_for(adapter._cleanup_resources(), 5)
    try:
        assert events == ["closed"]
    finally:
        for coroutine in results:
            coroutine.close()


@pytest.mark.asyncio
async def test_auto_model_selects_customvoice_cpu(fake_qwen_module):
    adapter = Qwen3TTSAdapter({"runtime": "upstream", "device": "cpu", "model": "auto"})
    await adapter.ensure_initialized()

    request = TTSRequest(
        text="Hello",
        voice="Vivian",
        language="en",
        format=AudioFormat.PCM,
        stream=False,
    )
    request.model = "auto"

    response = await adapter.generate(request)
    assert response.audio_content
    assert fake_qwen_module["last_model_id"] == adapter.MODEL_CUSTOMVOICE_06B


def test_resolve_torch_dtype_falls_back_for_partial_torch_module(monkeypatch):
    module = types.ModuleType("torch")
    monkeypatch.setitem(sys.modules, "torch", module)
    adapter = Qwen3TTSAdapter({"device": "cpu", "model": "auto", "dtype": "float16"})

    assert adapter._resolve_torch_dtype() == "float16"


@pytest.mark.parametrize("model_alias", ["qwen3_tts", "qwen3-tts"])
def test_provider_style_model_aliases_resolve_to_canonical_model(model_alias):
    adapter = Qwen3TTSAdapter({"device": "cpu", "model": "auto"})

    request = TTSRequest(
        text="Hello",
        voice="Vivian",
        language="en",
        format=AudioFormat.PCM,
        stream=False,
    )
    request.model = model_alias

    assert adapter._resolve_model(request) == adapter.MODEL_CUSTOMVOICE_06B


@pytest.mark.asyncio
async def test_voice_design_requires_instruct(fake_qwen_module):
    adapter = Qwen3TTSAdapter({"runtime": "upstream", "device": "cpu", "model": "auto"})
    await adapter.ensure_initialized()

    request = TTSRequest(
        text="Hello",
        voice=None,
        language="en",
        format=AudioFormat.PCM,
        stream=False,
        extra_params={},
    )
    request.model = Qwen3TTSAdapter.MODEL_VOICEDESIGN_17B.lower()

    with pytest.raises(TTSValidationError):
        await adapter.generate(request)


@pytest.mark.asyncio
async def test_voice_clone_maps_reference_and_prompt(fake_qwen_module):
    adapter = Qwen3TTSAdapter({"runtime": "upstream", "device": "cpu", "model": "auto"})
    await adapter.ensure_initialized()

    voice_bytes = b"VOICE_BYTES"
    prompt_bytes = b"PROMPT_BYTES"
    prompt_b64 = base64.b64encode(prompt_bytes).decode("utf-8")

    request = TTSRequest(
        text="Hello",
        voice=None,
        language=None,
        format=AudioFormat.PCM,
        stream=False,
        voice_reference=voice_bytes,
        extra_params={
            "reference_text": "ref transcript",
            "voice_clone_prompt": prompt_b64,
            "language": "ja",
        },
    )
    request.model = Qwen3TTSAdapter.MODEL_BASE_06B.lower()

    response = await adapter.generate(request)
    assert response.audio_content

    backend = fake_qwen_module["backend"]
    assert backend is not None
    assert backend.calls
    call = backend.calls[-1]
    assert call["mode"] == "clone"
    assert call["language"] == "ja"
    assert call["ref_audio"] == base64.b64encode(voice_bytes).decode("ascii")
    assert call["ref_text"] == "ref transcript"
    assert call["voice_clone_prompt"] == prompt_bytes


@pytest.mark.asyncio
async def test_streaming_transcode_fallback_buffers_output(fake_qwen_module, monkeypatch):
    adapter = Qwen3TTSAdapter({"runtime": "upstream", "device": "cpu", "model": "auto"})
    await adapter.ensure_initialized()

    async def fake_generate_pcm(_request, _model_id):
        return np.zeros(480, dtype=np.int16)

    async def fake_convert(_audio, target_format, sample_rate):
        return b"converted-bytes"

    monkeypatch.setattr(adapter, "_can_stream_transcode", lambda _fmt: (False, "no-writer"))
    monkeypatch.setattr(adapter, "_generate_pcm", fake_generate_pcm)
    monkeypatch.setattr(adapter, "convert_audio_format", fake_convert)

    request = TTSRequest(
        text="Hello",
        voice="Vivian",
        language="en",
        format=AudioFormat.MP3,
        stream=True,
    )
    request.model = "auto"

    response = await adapter.generate(request)
    assert response.audio_stream is not None

    chunks = []
    async for chunk in response.audio_stream:
        chunks.append(chunk)
    assert b"".join(chunks) == b"converted-bytes"
    assert response.metadata.get("streaming_fallback") == "buffered"


@pytest.mark.asyncio
async def test_voice_clone_requires_reference_even_with_x_vector_only(fake_qwen_module):
    adapter = Qwen3TTSAdapter({"runtime": "upstream", "device": "cpu", "model": "auto"})
    adapter._resolve_torch_dtype = lambda: "float32"
    await adapter.ensure_initialized()

    request = TTSRequest(
        text="Hello",
        voice=None,
        language="en",
        format=AudioFormat.PCM,
        stream=False,
        extra_params={"x_vector_only_mode": True},
    )
    request.model = Qwen3TTSAdapter.MODEL_BASE_06B.lower()

    with pytest.raises(TTSInvalidVoiceReferenceError):
        await adapter.generate(request)


@pytest.mark.asyncio
async def test_voice_clone_requires_reference_text_unless_x_vector_only(fake_qwen_module):
    adapter = Qwen3TTSAdapter({"runtime": "upstream", "device": "cpu", "model": "auto"})
    adapter._resolve_torch_dtype = lambda: "float32"
    await adapter.ensure_initialized()

    request = TTSRequest(
        text="Hello",
        voice=None,
        language="en",
        format=AudioFormat.PCM,
        stream=False,
        voice_reference=b"RIFF" + b"\x00" * 1000,
        extra_params={},
    )
    request.model = Qwen3TTSAdapter.MODEL_BASE_06B.lower()

    with pytest.raises(TTSValidationError):
        await adapter.generate(request)


@pytest.mark.asyncio
async def test_builder_discovers_qwen3_tts_model(fake_qwen_model_module):
    adapter = Qwen3TTSAdapter({"runtime": "upstream", "device": "cpu", "model": "auto"})
    adapter._resolve_torch_dtype = lambda: "float32"
    await adapter.ensure_initialized()

    request = TTSRequest(
        text="Hello",
        voice="Vivian",
        language="en",
        format=AudioFormat.PCM,
        stream=False,
    )
    request.model = "auto"

    response = await adapter.generate(request)
    assert response.audio_content
    assert fake_qwen_model_module["last_model_id"] == adapter.MODEL_CUSTOMVOICE_06B


@pytest.mark.asyncio
@pytest.mark.parametrize(("text", "expected"), [("日本語です" * 32, ["日本語です"] * 32), ("A. B. End.", ["A. B.", "End."])])
@pytest.mark.parametrize("fade", [0, 1])
async def test_upstream_bounded_segments_reach_qwen_in_order(fake_qwen_module, text, expected, fade):
    adapter = Qwen3TTSAdapter({"runtime": "upstream", "device": "cpu", "model": "auto", "max_text_length": 5})
    request = TTSRequest(
        text=text, voice="Vivian", language="ja", format=AudioFormat.PCM, stream=False,
        extra_params={"chunk_max_chars": 250, "chunk_crossfade_ms": fade, "audio_checks": False},
    )
    with patch.object(np, "concatenate", wraps=np.concatenate) as joins:
        response = await adapter.generate(request)
    copied = sum(array.size for call in joins.call_args_list for array in call.args[0])
    assert copied <= 3 * len(expected) * 160
    assert len(response.audio_content) == 2 * (160 * len(expected) - 24 * fade * (len(expected) - 1))
    assert [call["text"] for call in fake_qwen_module["backend"].calls] == expected
