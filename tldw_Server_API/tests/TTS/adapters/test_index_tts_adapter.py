import asyncio
import base64
import io
import tempfile
import threading
import wave
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import anyio
import numpy as np
import pytest

from tldw_Server_API.app.core.TTS.adapter_registry import TTSAdapterRegistry, TTSProvider
from tldw_Server_API.app.core.TTS.adapters import index_tts_adapter as index_tts_mod
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, ProviderStatus, TTSRequest
from tldw_Server_API.app.core.TTS.adapters.index_tts_adapter import IndexTTS2Adapter
from tldw_Server_API.app.core.TTS.tts_exceptions import (
    TTSFormatConversionError,
    TTSGenerationError,
    TTSUnsupportedFormatError,
    TTSValidationError,
)


def _make_wav_bytes(duration_seconds: float = 0.2, sample_rate: int = 16000) -> bytes:
    """Create a simple sine wave WAV payload for testing."""
    total_frames = int(duration_seconds * sample_rate)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * total_frames)
    return buffer.getvalue()


def _capture_index_tts_logs(level: str = "DEBUG") -> tuple[list[str], int]:
    messages: list[str] = []

    def capture(message):
        exception = message.record.get("exception")
        exception_text = ""
        if exception:
            exception_text = f"\n{exception.type.__name__}: {exception.value}"
        messages.append(
            f"{message.record['message']}\n{message.record.get('extra', {})}{exception_text}"
        )

    sink_id = index_tts_mod.logger.add(
        capture,
        level=level,
    )
    return messages, sink_id


@pytest.fixture
def adapter(tmp_path) -> IndexTTS2Adapter:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("model: dummy")
    model_dir = tmp_path / "checkpoints"
    model_dir.mkdir()

    adapter = IndexTTS2Adapter(
        {
            "index_tts_cfg_path": str(cfg_path),
            "index_tts_model_dir": str(model_dir),
        }
    )
    adapter._initialized = True
    adapter._status = ProviderStatus.AVAILABLE
    adapter._engine = MagicMock()
    return adapter



def _reference_request(**options):
    return TTSRequest(
        text="Read a sentence", voice="demo", format=AudioFormat.WAV,
        voice_reference=_make_wav_bytes(), **options,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["success", "inference", "binding", "emotion", "first_stream", "unstarted"])
async def test_reference_lifetime_on_early_exits(adapter, tmp_path, monkeypatch, failure):
    scratch = tmp_path / "references"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    borrowed = tmp_path / "borrowed.wav"
    initial = _make_wav_bytes()
    borrowed.write_bytes(initial)
    extras = {"emo_audio_path": str(borrowed)}
    if failure == "binding":
        extras["emo_alpha"] = "invalid"
    elif failure == "emotion":
        extras = {"emo_audio_reference": object()}
    request = _reference_request(extra_params=extras, stream=failure in {"first_stream", "unstarted"})

    def infer(speaker, text, output, **kwargs):
        assert Path(speaker).read_bytes() == initial
        assert Path(kwargs["emo_audio_prompt"]).read_bytes() == initial
        if failure in {"inference", "first_stream"}:
            raise ValueError("unavailable")
        return (22050, np.zeros(64, dtype=np.int16))

    adapter._engine.infer = infer
    if failure in {"success", "unstarted"}:
        result = await adapter.generate(request)
        if request.stream:
            await result.audio_stream.aclose()
    else:
        with pytest.raises((TTSGenerationError, TTSValidationError)):
            result = await adapter.generate(request)
            if request.stream:
                await result.audio_stream.__anext__()
    assert borrowed.exists() and borrowed.read_bytes() == initial
    assert list(scratch.iterdir()) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_cancel_keeps_references_until_engine_call_returns(adapter, tmp_path, monkeypatch, stream):
    scratch = tmp_path / "references"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    paths = []
    read_after_cancel = []
    borrowed = tmp_path / "borrowed.wav"
    borrowed.write_bytes(_make_wav_bytes())

    def read_references():
        entered.set()
        try:
            assert release.wait(5)
            read_after_cancel.extend(path.is_file() for path in paths)
            return np.zeros(128, dtype=np.int16)
        finally:
            finished.set()

    def infer(speaker, text, output, **kwargs):
        paths.extend([Path(speaker), Path(kwargs["emo_audio_prompt"])])
        if stream:
            return (read_references() for _ in range(1))
        return 22050, read_references()

    adapter._engine.infer = infer
    request = _reference_request(stream=stream, extra_params={"emo_audio_path": str(borrowed)})
    if stream:
        response = await adapter.generate(request)
        pending = asyncio.create_task(response.audio_stream.__anext__())
    else:
        pending = asyncio.create_task(adapter.generate(request))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(pending, 2)
        assert all(path.is_file() for path in paths)
    finally:
        release.set()
        assert await asyncio.to_thread(finished.wait, 5)
    async with asyncio.timeout(3):
        while list(scratch.iterdir()):
            await asyncio.sleep(0.01)
    assert read_after_cancel == [True, True]
    assert borrowed.read_bytes() == _make_wav_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize("path_result", [False, True])
@pytest.mark.parametrize("target", [AudioFormat.WAV, AudioFormat.MP3])
async def test_requested_container_matches_engine_output(adapter, tmp_path, path_result, target):
    wav = tmp_path / "engine.wav"
    wav.write_bytes(_make_wav_bytes(sample_rate=22050))
    adapter._engine.infer.return_value = str(wav) if path_result else (22050, np.zeros(4096, dtype=np.int16))
    request = _reference_request(stream=False)
    request.format = target
    response = await adapter.generate(request)
    assert response.format == target
    if target == AudioFormat.WAV:
        with wave.open(io.BytesIO(response.audio_data), "rb") as parsed:
            assert parsed.getnframes() > 0
    else:
        result = tmp_path / "result.mp3"
        result.write_bytes(response.audio_data)
        assert (await index_tts_mod.AudioConverter.get_audio_info(result))["codec"] == "mp3"


@pytest.mark.asyncio
async def test_unrecognized_engine_payload_is_rejected(adapter):
    adapter._engine.infer.return_value = b"unrecognized engine response"
    with pytest.raises(TTSGenerationError):
        await adapter.generate(_reference_request(stream=False))


@pytest.mark.asyncio
async def test_output_relative_to_engine_working_files_is_consumed_before_cleanup(adapter):
    def infer(speaker, *args, **kwargs):
        result = Path(speaker).with_name("returned.wav")
        result.write_bytes(_make_wav_bytes())
        return str(result)

    adapter._engine.infer = infer
    response = await adapter.generate(_reference_request(stream=False))
    assert response.audio_data == _make_wav_bytes()


@pytest.mark.asyncio
async def test_failed_mp3_encoding_reports_typed_error(adapter, monkeypatch):
    adapter._engine.infer.return_value = (22050, np.zeros(64, dtype=np.int16))
    request = _reference_request(stream=False)
    request.format = AudioFormat.MP3
    monkeypatch.setattr(index_tts_mod.AudioConverter, "convert_format", AsyncMock(return_value=False))
    with pytest.raises(TTSFormatConversionError):
        await adapter.generate(request)

@pytest.mark.asyncio
async def test_generate_requires_voice_reference(adapter):
    request = TTSRequest(
        text="Hello world",
        voice="demo",
        format=AudioFormat.WAV,
        speed=1.0,
    )

    with pytest.raises(TTSValidationError):
        await adapter.generate(request)


@pytest.mark.asyncio
async def test_generate_basic_wav(adapter):
    voice_bytes = _make_wav_bytes()
    emo_bytes = _make_wav_bytes(sample_rate=8000)

    infer_calls = []

    def fake_infer(spk_audio_prompt, text, output_path, **kwargs):

        infer_calls.append((spk_audio_prompt, text, output_path, kwargs))
        audio = np.ones((22050, 1), dtype=np.int16)
        return (22050, audio)

    adapter._engine.infer = fake_infer

    request = TTSRequest(
        text="Test line",
        voice="demo",
        format=AudioFormat.WAV,
        speed=1.0,
        stream=False,
        voice_reference=voice_bytes,
        extra_params={
            "emo_audio_reference": base64.b64encode(emo_bytes).decode("ascii"),
            "emo_alpha": 0.7,
        },
    )

    response = await adapter.generate(request)

    assert response.audio_data and len(response.audio_data) > 0
    assert response.format == AudioFormat.WAV
    assert response.duration_seconds is not None
    assert response.duration_seconds > 0
    assert response.sample_rate == adapter.output_sample_rate

    assert infer_calls, "IndexTTS2 infer was not invoked"
    spk_path = infer_calls[0][0]
    emo_path = infer_calls[0][3]["emo_audio_prompt"]
    assert Path(spk_path).exists() is False
    if emo_path:
        assert Path(emo_path).exists() is False


@pytest.mark.asyncio
async def test_generate_unsupported_format(adapter):
    adapter._engine.infer = MagicMock(return_value=(22050, np.zeros((10, 1), dtype=np.int16)))

    request = TTSRequest(
        text="Hello",
        voice="demo",
        format=AudioFormat.FLAC,
        stream=False,
        voice_reference=_make_wav_bytes(),
    )

    with pytest.raises(TTSUnsupportedFormatError):
        await adapter.generate(request)


@pytest.mark.asyncio
async def test_initialize_registration_failure_log_sanitizes_exception_extra(tmp_path, monkeypatch):
    raw_marker = "RAW_INDEX_TTS_REGISTER_SECRET_MARKER token=secret"
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("model: dummy")
    model_dir = tmp_path / "checkpoints"
    model_dir.mkdir()

    class FailingResourceManager:
        def register_model(self, **kwargs):
            raise RuntimeError(raw_marker)

    async def fake_get_resource_manager():
        return FailingResourceManager()

    monkeypatch.setattr(IndexTTS2Adapter, "_create_engine", lambda self: object())
    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.tts_resource_manager.get_resource_manager",
        fake_get_resource_manager,
    )
    test_adapter = IndexTTS2Adapter(
        {
            "index_tts_cfg_path": str(cfg_path),
            "index_tts_model_dir": str(model_dir),
        }
    )
    messages, sink_id = _capture_index_tts_logs()

    try:
        assert await test_adapter.initialize() is True
    finally:
        index_tts_mod.logger.remove(sink_id)

    rendered_logs = "\n".join(messages)
    assert "IndexTTS provider registration failed" in rendered_logs
    assert "RAW_INDEX_TTS_REGISTER_SECRET_MARKER" not in rendered_logs
    assert "token=secret" not in rendered_logs


@pytest.mark.asyncio
async def test_generate_failure_log_sanitizes_exception_text(adapter):
    raw_marker = "RAW_INDEX_TTS_GENERATION_SECRET_MARKER token=secret"

    def fail_infer(*args, **kwargs):
        raise RuntimeError(raw_marker)

    adapter._engine.infer = fail_infer
    request = TTSRequest(
        text="Hello",
        voice="demo",
        format=AudioFormat.WAV,
        stream=False,
        voice_reference=_make_wav_bytes(),
    )
    messages, sink_id = _capture_index_tts_logs(level="ERROR")

    try:
        with pytest.raises(TTSGenerationError) as exc_info:
            await adapter.generate(request)
    finally:
        index_tts_mod.logger.remove(sink_id)

    assert raw_marker in exc_info.value.details["error"]
    rendered_logs = "\n".join(messages)
    assert "IndexTTS2 generation failed" in rendered_logs
    assert "RAW_INDEX_TTS_GENERATION_SECRET_MARKER" not in rendered_logs
    assert "token=secret" not in rendered_logs


@pytest.mark.asyncio
@pytest.mark.parametrize("via_anyio_scope", [False, True], ids=["task-cancel", "anyio-scope"])
async def test_stream_holds_only_its_engine_through_cancelled_close(adapter, monkeypatch, via_anyio_scope):
    closing, release, closed = threading.Event(), threading.Event(), threading.Event()
    calls = []
    samples = np.zeros(256, dtype=np.int16)

    loop_thread = threading.get_ident()

    def chunks():
        try:
            yield samples
        finally:
            assert threading.get_ident() != loop_thread
            closing.set()
            assert release.wait(5)
            closed.set()

    def infer(*args, stream_return, **kwargs):
        calls.append(stream_return)
        return chunks() if stream_return else (22050, samples)

    engine = adapter._engine
    engine.infer = infer
    # WAV buffers until finalization. Emit the first converted chunk immediately
    # so the consumer can disconnect while the native iterator is suspended.
    monkeypatch.setattr(index_tts_mod.StreamingAudioWriter, "write_chunk", lambda self, pcm: pcm.tobytes())
    stream = (await adapter.generate(_reference_request(stream=True))).audio_stream
    assert calls == []
    lock = index_tts_mod.tts_generation_lock(engine)
    assert not lock.locked()
    async with asyncio.timeout(5):
        assert await stream.__anext__() == samples.tobytes()
        # Another engine on the same adapter must not wait for the paused stream.
        adapter._engine = MagicMock()
        adapter._engine.infer.return_value = (22050, samples)
        assert (await adapter.generate(_reference_request(stream=False))).audio_data
        adapter._engine = engine

        waiter = asyncio.create_task(adapter.generate(_reference_request(stream=False)))
        await asyncio.sleep(0)
        assert lock._waiters
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

        scope = anyio.CancelScope()

        async def close_stream():
            if via_anyio_scope:
                with scope:
                    await stream.aclose()
            else:
                await stream.aclose()

        retry = asyncio.create_task(adapter.generate(_reference_request(stream=False)))
        closer = asyncio.create_task(close_stream())
        try:
            assert await asyncio.to_thread(closing.wait, 2)
            if via_anyio_scope:
                scope.cancel()
                await closer
                assert scope.cancelled_caught
            else:
                closer.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await closer
            assert calls == [True]
            assert not retry.done()
            assert lock.locked() and lock._waiters
        finally:
            release.set()
        assert (await retry).audio_data
        assert closed.is_set()
        assert calls == [True, False]


@pytest.mark.asyncio
async def test_failed_stream_pull_releases_engine_for_retry(adapter):
    def broken():
        raise ValueError("failed pull")
        yield

    adapter._engine.infer.return_value = broken()
    stream = (await adapter.generate(_reference_request(stream=True))).audio_stream
    with pytest.raises(TTSGenerationError):
        await stream.__anext__()
    adapter._engine.infer.return_value = (22050, np.zeros(128, dtype=np.int16))
    assert (await asyncio.wait_for(adapter.generate(_reference_request(stream=False)), 5)).audio_data


@pytest.mark.asyncio
async def test_generate_streaming_wav(adapter, monkeypatch):
    voice_bytes = _make_wav_bytes()

    chunks = [
        np.ones(512, dtype=np.float32) * 1000.0,
        np.zeros(256, dtype=np.float32),
    ]

    def fake_infer(*args, **kwargs):

        assert kwargs.get("stream_return") is True

        return iter(chunks)

    adapter._engine.infer = fake_infer

    class DummyWriter:
        def __init__(self, format: str, sample_rate: int, channels: int):
            self.format = format
            self.sample_rate = sample_rate
            self.channels = channels

        def write_chunk(self, audio_data=None, finalize: bool = False):
            if finalize:
                return b"EOF"
            if audio_data is None:
                return b""
            return audio_data.tobytes()

        def close(self):

            pass

    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.adapters.index_tts_adapter.StreamingAudioWriter",
        DummyWriter,
    )

    request = TTSRequest(
        text="Stream request",
        voice="demo",
        format=AudioFormat.WAV,
        speed=1.0,
        voice_reference=voice_bytes,
        stream=True,
    )

    response = await adapter.generate(request)
    assert response.audio_stream is not None

    collected = bytearray()
    async for chunk in response.audio_stream:
        collected.extend(chunk)

    assert collected  # Should receive streamed bytes


@pytest.mark.asyncio
async def test_generate_streaming_failure_log_sanitizes_exception_text(adapter):
    raw_marker = "RAW_INDEX_TTS_STREAMING_SECRET_MARKER token=secret"

    def fake_infer(*args, **kwargs):
        def iterator():
            yield np.ones(16, dtype=np.int16)
            raise RuntimeError(raw_marker)

        return iterator()

    adapter._engine.infer = fake_infer
    request = TTSRequest(
        text="Stream request",
        voice="demo",
        format=AudioFormat.WAV,
        speed=1.0,
        voice_reference=_make_wav_bytes(),
        stream=True,
    )
    messages, sink_id = _capture_index_tts_logs(level="ERROR")

    try:
        response = await adapter.generate(request)
        assert response.audio_stream is not None
        with pytest.raises(TTSGenerationError) as exc_info:
            async for _ in response.audio_stream:
                pass
    finally:
        index_tts_mod.logger.remove(sink_id)

    assert raw_marker in exc_info.value.details["error"]
    rendered_logs = "\n".join(messages)
    assert "IndexTTS2 streaming failed" in rendered_logs
    assert "RAW_INDEX_TTS_STREAMING_SECRET_MARKER" not in rendered_logs
    assert "token=secret" not in rendered_logs


def test_streaming_chunk_conversion_error_log_sanitizes_exception_text(adapter):
    raw_marker = "RAW_INDEX_TTS_CHUNK_CONVERSION_SECRET_MARKER token=secret"

    class BadChunk:
        def __array__(self, dtype=None):
            raise RuntimeError(raw_marker)

    result = None
    messages, sink_id = _capture_index_tts_logs(level="WARNING")

    try:
        result = adapter._convert_stream_chunk(
            BadChunk(),
            index_tts_mod.AudioNormalizer(),
            target_sample_rate=adapter.STREAM_SAMPLE_RATE,
        )
    finally:
        index_tts_mod.logger.remove(sink_id)

    assert result is None
    rendered_logs = "\n".join(messages)
    assert "IndexTTS2 streaming chunk conversion error" in rendered_logs
    assert "RAW_INDEX_TTS_CHUNK_CONVERSION_SECRET_MARKER" not in rendered_logs
    assert "token=secret" not in rendered_logs


def test_streaming_numpy_resample_fallback_log_sanitizes_exception_text(adapter, monkeypatch):
    raw_marker = "RAW_INDEX_TTS_RESAMPLE_FALLBACK_SECRET_MARKER token=secret"

    real_import = __import__

    def fail_torchaudio_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "torchaudio":
            raise RuntimeError(raw_marker)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", fail_torchaudio_import)
    messages, sink_id = _capture_index_tts_logs(level="WARNING")

    try:
        result = adapter._convert_stream_chunk(
            np.ones(16, dtype=np.int16),
            index_tts_mod.AudioNormalizer(),
            target_sample_rate=16000,
        )
    finally:
        index_tts_mod.logger.remove(sink_id)

    assert result.dtype == np.int16
    assert result.size == round(16 * 16000 / adapter.STREAM_SAMPLE_RATE)
    rendered_logs = "\n".join(messages)
    assert "IndexTTS2 streaming using numpy resample fallback" in rendered_logs
    assert "RAW_INDEX_TTS_RESAMPLE_FALLBACK_SECRET_MARKER" not in rendered_logs
    assert "token=secret" not in rendered_logs


def test_streaming_interpolation_failure_log_sanitizes_exception_text(adapter, monkeypatch):
    raw_resample_marker = "RAW_INDEX_TTS_RESAMPLE_FALLBACK_SECRET_MARKER token=secret"
    raw_interp_marker = "RAW_INDEX_TTS_INTERPOLATION_SECRET_MARKER token=secret"

    real_import = __import__

    def fail_torchaudio_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "torchaudio":
            raise RuntimeError(raw_resample_marker)
        return real_import(name, globals, locals, fromlist, level)

    def fail_interp(*args, **kwargs):
        raise RuntimeError(raw_interp_marker)

    monkeypatch.setattr("builtins.__import__", fail_torchaudio_import)
    monkeypatch.setattr(index_tts_mod.np, "interp", fail_interp)
    messages, sink_id = _capture_index_tts_logs(level="WARNING")

    try:
        result = adapter._convert_stream_chunk(
            np.ones(16, dtype=np.int16),
            index_tts_mod.AudioNormalizer(),
            target_sample_rate=16000,
        )
    finally:
        index_tts_mod.logger.remove(sink_id)

    assert result.dtype == np.int16
    assert result.size == 16
    rendered_logs = "\n".join(messages)
    assert "IndexTTS2 streaming interpolation failed" in rendered_logs
    assert "RAW_INDEX_TTS_RESAMPLE_FALLBACK_SECRET_MARKER" not in rendered_logs
    assert "RAW_INDEX_TTS_INTERPOLATION_SECRET_MARKER" not in rendered_logs
    assert "token=secret" not in rendered_logs


def test_registry_includes_index_tts_provider():


    registry = TTSAdapterRegistry(config={"index_tts_enabled": False})
    assert TTSProvider.INDEX_TTS.value in registry._adapter_specs
