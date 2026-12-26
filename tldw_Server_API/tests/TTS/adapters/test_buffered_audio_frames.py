"""Offline contracts for local TTS frame collection and streaming."""

from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.TTS.adapter_registry import TTSAdapterRegistry, TTSProvider
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSRequest
from tldw_Server_API.tests.helpers.tts_frames import EncodedFrame

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


@pytest.mark.parametrize("provider", [TTSProvider.DIA, TTSProvider.HIGGS, TTSProvider.VIBEVOICE, TTSProvider.KOKORO])
@pytest.mark.parametrize("count", [0, 128])
@pytest.mark.parametrize("fmt", [AudioFormat.WAV, AudioFormat.MP3])
async def test_local_adapter_buffers_once_or_streams_frames(
    monkeypatch: pytest.MonkeyPatch, provider: TTSProvider, count: int, fmt: AudioFormat
) -> None:
    """Exercise the registered adapter with only model loading and synthesis stubbed."""
    registry = TTSAdapterRegistry()
    adapter_cls = registry._resolve_adapter_class(registry.DEFAULT_ADAPTERS[provider])
    adapter = adapter_cls({"kokoro_use_onnx": False})
    monkeypatch.setattr(adapter, "ensure_initialized", AsyncMock(return_value=True))
    if provider == TTSProvider.KOKORO:
        adapter.use_onnx = False
        adapter.kokoro_pt_model = object()

    frames = [EncodedFrame(bytes([index, 255])) for index in range(count)]

    async def encoded_frames(*_args, alignment_out=None, **_kwargs) -> AsyncIterator[bytes]:
        if frames and alignment_out is not None:
            alignment_out.append(SimpleNamespace(text="Hello", start_ts=0.0, end_ts=0.5))
        for frame in frames:
            yield frame

    monkeypatch.setattr(adapter, f"_stream_audio_{provider.value}", encoded_frames)
    request = TTSRequest(text="Hello", voice="af_bella", format=fmt, stream=False)
    response = await adapter.generate(request)
    assert response.format == fmt
    assert response.audio_stream is None
    assert isinstance(response.audio_data, bytes)
    assert response.audio_data == b"".join(frames)
    assert sum(frame.recopied_bytes for frame in frames) <= len(response.audio_data)

    if provider == TTSProvider.KOKORO:
        if frames:
            alignment = response.metadata["alignment"]
            assert alignment["sample_rate"] == response.sample_rate
            assert alignment["words"] == [
                {"word": "Hello", "start_ms": 0, "end_ms": 500, "char_start": 0, "char_end": 5}
            ]
        else:
            assert "alignment" not in response.metadata
        direct = await adapter._generate_complete_kokoro("Hello", "af_bella", "en", request)
        assert isinstance(direct, bytes)
        assert direct == response.audio_data
        assert sum(frame.recopied_bytes for frame in frames) <= 2 * len(direct)

    request.stream = True
    streamed = await adapter.generate(request)
    assert streamed.format == fmt
    assert streamed.audio_data is None
    assert streamed.audio_stream is not None
    assert [frame async for frame in streamed.audio_stream] == frames
