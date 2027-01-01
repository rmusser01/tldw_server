"""Exercise VibeVoice request controls through the real registry and audio writer."""

import io
import wave
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tldw_Server_API.app.core.TTS.adapter_registry import TTSAdapterRegistry
from tldw_Server_API.app.core.TTS.adapters import vibevoice_adapter
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSRequest
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSValidationError

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
def voice_registry(monkeypatch, tmp_path):
    state = SimpleNamespace(steps=20, seed=None)
    model = Mock()

    def set_steps(*, num_steps):
        state.steps = num_steps

    def samples(**kwargs):
        rng = np.random.default_rng(state.seed)
        waveform = rng.uniform(-1, 1, 128).astype(np.float32)
        state.calls.append((state.steps, state.seed, kwargs))
        return SimpleNamespace(speech_outputs=[Mock(cpu=lambda: Mock(numpy=lambda: waveform))])

    state.calls = []
    model.set_ddpm_inference_steps.side_effect = set_steps
    model.generate.side_effect = samples
    processor = Mock(return_value={})
    fake_torch = SimpleNamespace(
        manual_seed=lambda seed: setattr(state, "seed", seed),
        no_grad=nullcontext,
        is_tensor=lambda _: False,
    )
    monkeypatch.setattr(vibevoice_adapter, "_get_torch", lambda **_: fake_torch)

    async def load_fakes(adapter):
        adapter.model, adapter.processor = model, processor
        adapter.available_voices = {"speaker_1": "one.wav", "speaker_2": "two.wav"}
        return True

    monkeypatch.setattr(vibevoice_adapter.VibeVoiceAdapter, "initialize", load_fakes)
    registry = TTSAdapterRegistry({"vibevoice_enabled": True})
    registry.register_adapter(
        "vibevoice",
        vibevoice_adapter.VibeVoiceAdapter,
        config_override={
            "vibevoice_device": "cpu",
            "vibevoice_auto_cleanup": False,
            "vibevoice_voices_dir": str(tmp_path),
            "vibevoice_speakers_to_voices": {"1": "speaker_1", "2": "other.wav"},
        },
    )
    return registry, state, processor


async def test_buffered_and_streamed_model_controls_and_samples(voice_registry):
    registry, state, processor = voice_registry
    sample_data = []
    for stream in (False, True):
        adapter = await registry.get_adapter("vibevoice")
        request = TTSRequest(
            text="Speaker 1: Hello\nSpeaker 2: Hi",
            voice="speaker_1",
            format=AudioFormat.WAV,
            stream=stream,
            seed=0,
            cfg_scale=1.8,
            temperature=0.7,
            top_p=0.6,
            diffusion_steps=9,
            extra_params={"speakers_to_voices": {"2": "speaker_2"}},
        )
        response = await adapter.generate(request)
        data = b"".join([chunk async for chunk in response.audio_stream]) if stream else response.audio_data
        with wave.open(io.BytesIO(data)) as wav:
            assert wav.getframerate() == response.sample_rate
            samples = wav.readframes(wav.getnframes())
            assert len(samples) == 256
            sample_data.append(samples)
        assert response.metadata["seed"] == 0
        assert response.metadata["diffusion_steps"] == 9
    assert sample_data[0] == sample_data[1]
    assert len(state.calls) == processor.call_count == 2
    for (steps, seed, args), call in zip(state.calls, processor.call_args_list, strict=True):
        assert (steps, seed, args["cfg_scale"]) == (9, 0, 1.8)
        assert args["generation_config"] == {
            "temperature": 0.7,
            "top_p": 0.6,
            "top_k": 50,
            "do_sample": True,
        }
        assert call.kwargs["voice_samples"] == [["one.wav", "two.wav"]]


async def test_unconsumed_stream_applies_its_own_scheduler_and_next_call_uses_defaults(voice_registry):
    registry, state, _ = voice_registry
    adapter = await registry.get_adapter("vibevoice")
    options = {"text": "Hello", "voice": "speaker_1", "format": AudioFormat.WAV}
    delayed = await adapter.generate(TTSRequest(**options, stream=True, diffusion_steps=5))
    buffered = await adapter.generate(TTSRequest(**options, stream=False, diffusion_steps=100))
    assert b"".join([chunk async for chunk in delayed.audio_stream])
    default = await adapter.generate(TTSRequest(**options, stream=False))
    assert (
        [call[0] for call in state.calls]
        == [
            buffered.metadata["diffusion_steps"],
            delayed.metadata["diffusion_steps"],
            default.metadata["diffusion_steps"],
        ]
        == [100, 5, 20]
    )
    assert state.calls[-1][2]["cfg_scale"] == 1.3
    assert state.calls[-1][2]["generation_config"]["temperature"] == 1.0
    assert state.calls[-1][2]["generation_config"]["top_p"] == 0.95


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "options",
    [
        {"speed": -1},
        {"extra_params": {"diffusion_steps": "invalid"}},
        {"top_p": float("nan")},
        {"extra_params": {"top_k": True}},
        {"seed": "invalid"},
        {"seed": 2**64},
        {"seed": -(2**63) - 1},
    ],
)
async def test_invalid_options_rejected_before_generation(voice_registry, stream, options):
    registry, state, _ = voice_registry
    adapter = await registry.get_adapter("vibevoice")
    with pytest.raises(TTSValidationError):
        await adapter.generate(TTSRequest(text="Hello", voice="speaker_1", stream=stream, **options))
    assert not state.calls
