"""Check Echo's inference budget before setup and inside each generation path."""

from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSRequest
from tldw_Server_API.app.core.TTS.adapters.echo_tts_adapter import EchoTTSAdapter
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSValidationError

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


def request_for(stream, chunks, extras):
    return TTSRequest(
        text="one two" if chunks else "hello",
        format=AudioFormat.PCM,
        stream=stream,
        voice_reference=b"RIFF" + bytes(100),
        extra_params={**extras, "chunk_max_chars": 4 if chunks else 768, "chunk_text": chunks},
    )


@pytest.fixture
def unloaded_echo_adapter(monkeypatch):
    adapter = EchoTTSAdapter()
    load = AsyncMock(side_effect=AssertionError("model loaded"))
    monkeypatch.setattr(adapter, "ensure_initialized", AsyncMock(return_value=True))
    monkeypatch.setattr(adapter, "_ensure_models_loaded", load)
    return adapter, load


@pytest.mark.parametrize("stream,chunks", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("key,max_value", [("sequence_length", 640), ("num_steps", 80)])
@pytest.mark.parametrize("invalid", [0, -1, "over", "invalid", 1.5, True, None])
async def test_invalid_controls_stop_before_model_or_encoder(
    unloaded_echo_adapter, stream, chunks, key, max_value, invalid
):
    adapter, load = unloaded_echo_adapter
    value = max_value + 1 if invalid == "over" else invalid
    with pytest.raises(TTSValidationError, match=key):
        await adapter.generate(request_for(stream, chunks, {key: value}))
    load.assert_not_awaited()


@pytest.fixture
def echo_backend(monkeypatch):
    adapter = EchoTTSAdapter()
    model = Mock(device="cpu", speaker_patch_size=4)
    adapter.device = "cpu"
    inference = Mock()
    adapter._model = model
    adapter._echo_inference = inference
    adapter._echo_blockwise = Mock()
    adapter._echo_modules_loaded = True
    monkeypatch.setattr(adapter, "ensure_initialized", AsyncMock(return_value=True))
    monkeypatch.setattr(adapter, "_ensure_models_loaded", AsyncMock())
    monkeypatch.setattr(adapter, "_prepare_voice_reference", AsyncMock(return_value=b"reference"))
    monkeypatch.setattr(adapter, "_get_cached_speaker_latent", AsyncMock(return_value=(Mock(), Mock())))
    monkeypatch.setattr(adapter, "_import_torch", Mock())
    monkeypatch.setattr(adapter, "_prepare_text_inputs", Mock(return_value=(Mock(), Mock(), "hello")))
    monkeypatch.setattr(adapter, "_latent_to_audio_np", AsyncMock(return_value=np.ones(4, dtype=np.float32)))
    return adapter, model, inference


@pytest.mark.parametrize("stream,chunks", [(False, False), (False, True), (True, True)])
@pytest.mark.parametrize(
    "options,expected",
    [
        ({}, (640, 40)),
        ({"sequence_length": "640", "num_steps": "80"}, (640, 80)),
        ({"sequence_length": 160, "num_steps": 1}, (160, 1)),
    ],
)
async def test_buffered_or_chunked_sampler_receives_checked_controls(echo_backend, stream, chunks, options, expected):
    adapter, _, inference = echo_backend
    response = await adapter.generate(request_for(stream, chunks, options))
    data = b"".join([chunk async for chunk in response.audio_stream]) if stream else response.audio_data
    assert data
    calls = inference.sample_euler_cfg_independent_guidances.call_args_list
    assert [(c.kwargs["sequence_length"], c.kwargs["num_steps"]) for c in calls] == [expected] * (2 if chunks else 1)


@pytest.fixture
def blockwise_echo_backend(echo_backend, monkeypatch):
    torch = pytest.importorskip("torch")
    adapter, model, inference = echo_backend
    monkeypatch.setattr(adapter, "_import_torch", lambda: torch)
    model.dtype = torch.float32

    def encode_prefix(latent):
        # Echo's prefix encoder reshapes whole patches before building its KV cache.
        latent.reshape(latent.shape[0], latent.shape[1] // 4, 4 * 80)
        return []

    model.get_kv_cache_latent.side_effect = encode_prefix
    model.side_effect = lambda **kwargs: torch.zeros_like(kwargs["x"])
    inference.ae_decode.side_effect = lambda ae, pca, latent: latent[:, :, 0]
    mask = torch.ones((1, 1), dtype=torch.bool)
    monkeypatch.setattr(adapter, "_get_cached_speaker_latent", AsyncMock(return_value=(torch.zeros(1, 1, 80), mask)))
    monkeypatch.setattr(adapter, "_prepare_text_inputs", Mock(return_value=(torch.ones(1, 1), mask, "hello")))
    return adapter, model


@pytest.mark.parametrize(
    "options,length,steps",
    [
        ({}, 640, 40),
        ({"num_steps": 80}, 640, 80),
        ({"sequence_length": 1, "num_steps": 1}, 1, 1),
        ({"sequence_length": 161, "num_steps": 5}, 161, 5),
    ],
)
async def test_blockwise_sampler_applies_length_and_steps(blockwise_echo_backend, options, length, steps):
    adapter, model = blockwise_echo_backend
    response = await adapter.generate(request_for(True, False, options))
    audio = b"".join([chunk async for chunk in response.audio_stream])
    assert len(audio) == length * 2
    blocks = (length + adapter.DEFAULT_BLOCK_SIZE - 1) // adapter.DEFAULT_BLOCK_SIZE
    assert model.call_count == blocks * steps


@pytest.mark.parametrize("stream,chunks", [(False, False), (False, True), (True, True)])
async def test_echo_inference_allows_event_loop_progress(echo_backend, stream, chunks):
    import asyncio
    import threading

    adapter, _, inference = echo_backend
    loop = asyncio.get_running_loop()

    def sample(**kwargs):
        pulse = threading.Event()
        loop.call_soon_threadsafe(pulse.set)
        assert pulse.wait(2), "sampling blocked other requests"
        return object()

    inference.sample_euler_cfg_independent_guidances.side_effect = sample
    response = await adapter.generate(request_for(stream, chunks, {}))
    assert b"".join([part async for part in response.audio_stream]) if stream else response.audio_data


async def test_echo_blockwise_waits_for_consumer_and_runs_off_loop(blockwise_echo_backend):
    import threading

    adapter, model = blockwise_echo_backend
    calls = []
    generate = model.side_effect

    def tracked(**kwargs):
        calls.append(threading.get_ident())
        return generate(**kwargs)

    model.side_effect = tracked
    response = await adapter.generate(request_for(True, False, {"num_steps": 1, "sequence_length": 320}))
    stream = response.audio_stream
    try:
        assert await stream.__anext__()
        assert len(calls) == 1
        assert calls[0] != threading.get_ident()
    finally:
        await stream.aclose()
