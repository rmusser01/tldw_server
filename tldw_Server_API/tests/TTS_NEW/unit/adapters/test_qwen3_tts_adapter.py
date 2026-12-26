import asyncio
import base64
import sys
import threading
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSRequest
from tldw_Server_API.app.core.TTS.adapters.qwen3_tts_adapter import Qwen3TTSAdapter
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSInvalidVoiceReferenceError, TTSValidationError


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


@pytest.mark.asyncio
async def test_sync_stream_stops_at_consumer_demand_and_closes(fake_qwen_module, monkeypatch):
    """Pausing PCM reads must queue no additional frames, payload bytes or callbacks."""
    adapter = Qwen3TTSAdapter({"runtime": "upstream", "device": "cpu"})
    produced = []
    posted = []
    overran = threading.Event()
    closed = threading.Event()
    loop = asyncio.get_running_loop()
    post = loop.call_soon_threadsafe

    def track_frames(callback, *args, **kwargs):
        posted.extend(arg.nbytes for arg in args if isinstance(arg, np.ndarray))
        return post(callback, *args, **kwargs)

    def stream(self, **kwargs):
        try:
            for index in range(64):
                if index == 2:
                    overran.set()
                frame = np.full(1024, index, dtype=np.int16)
                produced.append(frame.nbytes)
                yield frame
        finally:
            closed.set()

    monkeypatch.setattr(_FakeBackend, "stream_custom_voice", stream, raising=False)
    monkeypatch.setattr(loop, "call_soon_threadsafe", track_frames)
    request = TTSRequest(text="Hello", voice="Vivian", format=AudioFormat.PCM, stream=True)
    audio = (await adapter.generate(request)).audio_stream
    try:
        chunks = [await audio.__anext__(), await audio.__anext__()]
        assert not await asyncio.to_thread(overran.wait, 0.05)  # nosec B101
        assert produced == [len(chunk) for chunk in chunks] == [2048, 2048]  # nosec B101
        assert not posted  # nosec B101
    finally:
        await asyncio.wait_for(audio.aclose(), timeout=2)
    assert closed.is_set() and len(produced) == 2  # nosec B101


@pytest.mark.asyncio
async def test_sync_stream_forwards_failure_once_after_ordered_audio(fake_qwen_module, monkeypatch):
    """A producer exception outside the old worker allowlist reaches its reader intact."""
    error = ArithmeticError("synthesis failed")

    def stream(self, **kwargs):
        yield b"aa"
        yield b"bb"
        raise error

    monkeypatch.setattr(_FakeBackend, "stream_custom_voice", stream, raising=False)
    adapter = Qwen3TTSAdapter({"runtime": "upstream", "device": "cpu"})
    request = TTSRequest(text="Hello", voice="Vivian", format=AudioFormat.PCM, stream=True)
    audio = (await adapter.generate(request)).audio_stream
    assert [await audio.__anext__(), await audio.__anext__()] == [b"aa", b"bb"]  # nosec B101
    with pytest.raises(ArithmeticError) as caught:
        await audio.__anext__()
    assert caught.value is error  # nosec B101
    with pytest.raises(StopAsyncIteration):
        await audio.__anext__()


@pytest.mark.asyncio
@pytest.mark.parametrize("block_at", ["factory", "next"])
async def test_cancelled_sync_stream_retains_reference_until_active_read_finishes(
    fake_qwen_module, monkeypatch, block_at
):
    """Disconnect promptly without closing a running generator or deleting its input early."""
    started = asyncio.Event()
    release = threading.Event()
    closed = threading.Event()
    loop = asyncio.get_running_loop()
    paths: list[Path] = []
    reads: list[bytes] = []
    main = threading.get_ident()

    def use_reference():
        if threading.get_ident() == main:
            loop.call_soon(started.set)
            raise RuntimeError("blocking synthesis on the event loop")
        loop.call_soon_threadsafe(started.set)
        release.wait(timeout=5)
        reads.append(paths[0].read_bytes())

    class LateFrames:
        def __iter__(self):
            reads.append(b"unexpected first pull")
            return iter(())

        def close(self):
            closed.set()

    def frames():
        try:
            use_reference()
            yield b"aa"
            reads.append(b"unexpected second pull")
        finally:
            closed.set()

    def stream(self, ref_audio_path, **kwargs):
        paths.append(Path(ref_audio_path))
        if block_at == "factory":
            use_reference()
            return LateFrames()
        return frames()

    monkeypatch.setattr(_FakeBackend, "stream_voice_clone", stream, raising=False)
    adapter = Qwen3TTSAdapter({"runtime": "upstream", "device": "cpu"})
    request = TTSRequest(
        text="Hello",
        voice=None,
        format=AudioFormat.PCM,
        stream=True,
        voice_reference=b"reference",
        extra_params={"reference_text": "hello"},
    )
    request.model = adapter.MODEL_BASE_06B
    audio = (await adapter.generate(request)).audio_stream
    pull = asyncio.create_task(audio.__anext__())
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        pull.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(pull, timeout=1)
        assert paths[0].exists() and not closed.is_set()  # nosec B101
    finally:
        release.set()
    assert await asyncio.to_thread(closed.wait, 2)  # nosec B101
    assert reads == [b"reference"]  # nosec B101
    async with asyncio.timeout(2):
        while paths[0].exists():
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize("transcode", [False, True])
async def test_early_close_reaches_direct_async_stream(fake_qwen_module, monkeypatch, transcode):
    """Closing either byte wrapper must promptly close a native generator on its own loop."""
    loop = asyncio.get_running_loop()
    closed = asyncio.Event()

    async def stream(self, **kwargs):
        assert asyncio.get_running_loop() is loop  # nosec B101
        try:
            yield b"aa"
            yield b"bb"
        finally:
            closed.set()

    monkeypatch.setattr(_FakeBackend, "stream_custom_voice", stream, raising=False)
    adapter = Qwen3TTSAdapter({"runtime": "upstream", "device": "cpu"})
    request = TTSRequest(text="Hello", voice="Vivian", format=AudioFormat.PCM, stream=True)
    if transcode:
        await adapter.ensure_initialized()
        pcm = adapter._generate_pcm_stream(request, adapter.MODEL_CUSTOMVOICE_06B)
        audio = adapter._stream_transcoded_pcm(pcm, AudioFormat.PCM)
    else:
        audio = (await adapter.generate(request)).audio_stream
    assert await audio.__anext__() == b"aa"  # nosec B101
    await audio.aclose()
    assert closed.is_set()  # nosec B101


@pytest.mark.asyncio
async def test_sync_stream_opens_and_closes_iterator_off_loop(fake_qwen_module, monkeypatch):
    """Even a custom iterable's setup and teardown may perform blocking model work."""
    calls = []
    main = threading.get_ident()

    class Frames:
        def __init__(self):
            calls.append(("factory", threading.get_ident() != main))
            self.chunks = iter((b"aa", b"bb"))

        def __iter__(self):
            calls.append(("open", threading.get_ident() != main))
            return self

        def __next__(self):
            return next(self.chunks)

        def close(self):
            calls.append(("close", threading.get_ident() != main))

    monkeypatch.setattr(_FakeBackend, "stream_custom_voice", lambda self, **kwargs: Frames(), raising=False)
    adapter = Qwen3TTSAdapter({"runtime": "upstream", "device": "cpu"})
    request = TTSRequest(text="Hello", voice="Vivian", format=AudioFormat.PCM, stream=True)
    audio = (await adapter.generate(request)).audio_stream
    assert [chunk async for chunk in audio] == [b"aa", b"bb"]  # nosec B101
    assert calls == [("factory", True), ("open", True), ("close", True)]  # nosec B101
