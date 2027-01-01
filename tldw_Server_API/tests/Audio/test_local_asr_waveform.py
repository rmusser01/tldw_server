"""Waveform contracts shared by the local Qwen3-ASR and VibeVoice batch adapters."""

from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import array_shapes, arrays
from loguru import logger

from tldw_Server_API.app.core.exceptions import BadRequestError, CancelCheckError, TranscriptionCancelled
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import (
    Audio_Transcription_Qwen3ASR as qwen,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import (
    Audio_Transcription_VibeVoice as vibevoice,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.stt_provider_adapter import (
    Qwen3ASRAdapter,
    VibeVoiceAdapter,
)


@pytest.fixture(params=[(qwen, Qwen3ASRAdapter), (vibevoice, VibeVoiceAdapter)], ids=["qwen", "vibevoice"])
def provider(request, monkeypatch):
    module, adapter = request.param
    monkeypatch.setattr(module, "_resolve_settings", lambda: {"enabled": True, "sample_rate": 16000})
    # Stop at model inference, after the normal adapter has selected and loaded the local file.
    monkeypatch.setattr(module, "_transcribe_local", lambda **kwargs: kwargs)
    return module, adapter()


def write_audio(path, channels, rate):
    source = np.linspace(-0.9, 0.7, 31 * channels, dtype=np.float32).reshape(31, channels)
    sf.write(path, source, rate, subtype="FLOAT")
    return source.mean(axis=1, dtype=np.float64).astype(np.float32)


def stub_resampler(monkeypatch, convert):
    """Replace just the optional tensor/resampler imports for deterministic backend outcomes."""
    torch = ModuleType("torch")
    torchaudio = ModuleType("torchaudio")
    functional = ModuleType("torchaudio.functional")
    torch.from_numpy = lambda samples: Mock(unsqueeze=lambda axis: np.expand_dims(samples, axis))

    def resample(batched, source_rate, target_rate):
        result = Mock()
        result.squeeze.return_value.cpu.return_value.numpy.return_value = convert(batched, source_rate, target_rate)
        return result

    functional.resample = resample
    torchaudio.functional = functional
    for module in (torch, torchaudio, functional):
        monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.mark.parametrize("channels", [1, 2, 3])
def test_local_adapter_decodes_float32_at_native_rate(provider, monkeypatch, tmp_path, channels):
    module, adapter = provider
    path = tmp_path / "native.wav"
    expected = write_audio(path, channels, 16000)
    decoded = []
    sf_read = sf.read

    def read(*args, **kwargs):
        samples, rate = sf_read(*args, **kwargs)
        decoded.append((kwargs.get("dtype"), samples.dtype, samples.nbytes))
        return samples, rate

    monkeypatch.setattr(sf, "read", read)
    monkeypatch.setattr(module, "_maybe_resample", lambda *_: pytest.fail("native rate should bypass resampling"))
    artifact = adapter.transcribe_batch(str(path), base_dir=tmp_path, model="test")
    np.testing.assert_allclose(artifact["audio_np"], expected, atol=1e-7, rtol=1e-7)
    assert artifact["audio_np"].dtype == np.float32
    assert (artifact["sample_rate"], artifact["duration_seconds"]) == (16000, len(expected) / 16000)
    assert decoded == [("float32", np.float32, len(expected) * channels * 4)]


@pytest.mark.parametrize("backend", ["available", "error", "missing"])
def test_local_adapter_reports_rate_and_duration_of_returned_samples(provider, monkeypatch, tmp_path, backend):
    module, adapter = provider
    path = tmp_path / "different-rate.wav"
    original = write_audio(path, 2, 32000)
    calls = []

    def convert(batched, source_rate, target_rate):
        calls.append((batched.dtype, source_rate, target_rate))
        np.testing.assert_allclose(batched, original[None, :], atol=1e-7, rtol=1e-7)
        if backend == "error":
            raise RuntimeError("resampler unavailable")
        return batched[0, ::2]

    if backend == "missing":
        monkeypatch.setitem(sys.modules, "torchaudio.functional", None)
    else:
        stub_resampler(monkeypatch, convert)
    warnings = []
    sink = logger.add(warnings.append, level="WARNING", format="{message}")
    try:
        artifact = adapter.transcribe_batch(str(path), base_dir=tmp_path, model="test")
    finally:
        logger.remove(sink)
    expected, rate = (original[::2], 16000) if backend == "available" else (original, 32000)
    if backend != "available":
        label = "Qwen3-ASR" if module is qwen else "VibeVoice"
        assert any(line.startswith(f"{label}: resampling from 32000 Hz to 16000 Hz failed") for line in warnings)
    np.testing.assert_allclose(artifact["audio_np"], expected, atol=1e-7, rtol=1e-7)
    assert artifact["audio_np"].dtype == np.float32
    assert (artifact["sample_rate"], artifact["duration_seconds"]) == (rate, len(expected) / rate)
    assert calls == ([] if backend == "missing" else [(np.float32, 32000, 16000)])


@settings(max_examples=40)
@given(arrays(np.float32, array_shapes(min_dims=2, max_dims=2, max_side=12), elements=st.floats(-1, 1, width=32)))
def test_downmix_matches_the_channel_mean_for_float_wavs(frames):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "audio.wav"
        sf.write(path, frames, 16000, subtype="FLOAT")
        output, rate, duration = qwen._load_audio(path, target_sample_rate=16000)
    np.testing.assert_allclose(output, frames.mean(axis=1, dtype=np.float64), atol=1e-7, rtol=1e-7)
    assert output.dtype == np.float32
    assert (rate, duration) == (16000, len(frames) / 16000)


def test_full_scale_float_wav_downmix_stays_finite(provider, tmp_path):
    _, adapter = provider
    path = tmp_path / "full-scale.wav"
    extreme = np.finfo(np.float32).max
    frames = np.array([[extreme, extreme], [-extreme, -extreme], [extreme, -extreme]], dtype=np.float32)
    sf.write(path, frames, 16000, subtype="FLOAT")
    artifact = adapter.transcribe_batch(str(path), base_dir=tmp_path, model="test")
    np.testing.assert_array_equal(artifact["audio_np"], frames.mean(axis=1, dtype=np.float64).astype(np.float32))


def test_installed_torchaudio_resamples_real_stereo(provider, tmp_path):
    torch = pytest.importorskip("torch", reason="optional local inference backend")
    functional = pytest.importorskip("torchaudio.functional", reason="optional native audio resampler")
    _, adapter = provider
    path = tmp_path / "real-resample.wav"
    original = write_audio(path, 2, 22050)
    expected = functional.resample(torch.from_numpy(original), 22050, 16000).numpy()
    artifact = adapter.transcribe_batch(str(path), base_dir=tmp_path, model="test")
    np.testing.assert_allclose(artifact["audio_np"], expected, atol=1e-7, rtol=1e-6)
    assert artifact["audio_np"].dtype == np.float32
    assert (artifact["sample_rate"], artifact["duration_seconds"]) == (16000, len(expected) / 16000)


def test_local_adapter_preserves_read_error(provider, tmp_path):
    _, adapter = provider
    path = tmp_path / "invalid.wav"
    path.write_bytes(b"invalid audio")
    with pytest.raises(BadRequestError, match="Failed to read audio file") as error:
        adapter.transcribe_batch(str(path), base_dir=tmp_path, model="test")
    assert str(path) in str(error.value)
    assert isinstance(error.value.__cause__, sf.LibsndfileError)


@pytest.mark.parametrize("broken", [False, True], ids=["cancelled", "callback-failure"])
def test_local_provider_checks_cancellation_before_decode(provider, monkeypatch, tmp_path, broken):
    module, _ = provider
    path = tmp_path / "cancel.wav"
    write_audio(path, 1, 16000)
    monkeypatch.setattr(sf, "read", lambda *args, **kwargs: pytest.fail("cancelled before decode"))

    def cancel():
        if broken:
            raise RuntimeError("callback failed")
        return True

    transcribe = qwen.transcribe_with_qwen3_asr if module is qwen else vibevoice.transcribe_with_vibevoice
    with pytest.raises(CancelCheckError if broken else TranscriptionCancelled, match="audio loading") as error:
        transcribe(str(path), base_dir=tmp_path, cancel_check=cancel)
    if broken:
        assert isinstance(error.value.__cause__, RuntimeError)


def test_optional_resampler_preserves_provider_specific_lookup_errors(monkeypatch):
    def missing_kernel(*_args):
        raise KeyError("missing kernel")

    stub_resampler(monkeypatch, missing_kernel)
    samples = np.zeros(5, dtype=np.float32)
    result, actual_rate = qwen._maybe_resample(samples, 32000, 16000)
    assert result is samples and actual_rate == 32000
    with pytest.raises(KeyError, match="missing kernel"):
        vibevoice._maybe_resample(samples, 32000, 16000)
