"""Parakeet's public ONNX transcription entry prepares audio for the declared graph."""

import math
import sys
from itertools import chain, repeat
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import (
    Audio_Transcription_Parakeet_ONNX as parakeet,
)


def _channels(frames, rate, channels):
    time = np.arange(frames, dtype=np.float64) / rate
    return np.column_stack([np.sin(2 * np.pi * (211 + 94 * ch) * time) / (2 + ch) for ch in range(channels)]).astype(
        np.float32
    )


def _resample(audio, *, orig_sr, target_sr, axis=-1):
    """Linearly resample along librosa's default axis in the offline suite."""
    source = np.moveaxis(audio, axis, -1)
    count = math.ceil(source.shape[-1] * target_sr / orig_sr)
    times = np.arange(count) * orig_sr / target_sr
    left = times.astype(np.intp)
    right = np.minimum(left + 1, source.shape[-1] - 1)
    result = source[..., left] + (times - left) * (source[..., right] - source[..., left])
    return np.moveaxis(result, -1, axis)


@pytest.mark.parametrize(
    ("rate", "target", "channels", "frames", "chunk_seconds", "lengths"),
    [
        (48000, 16000, 2, 48000, None, [16000]),
        (44100, 16000, 1, 44101, None, [16001]),
        (16000, 16000, 2, 16001, None, [16001]),
        (8000, 24000, 3, 8001, None, [24003]),
        (48000, 16000, 2, 52800, 0.5, [8000, 8000, 1600]),
    ],
)
def test_wav_uses_target_frame_clock(tmp_path, monkeypatch, rate, target, channels, frames, chunk_seconds, lengths):
    samples = _channels(frames, rate, channels)
    source = tmp_path / "channels.wav"
    sf.write(source, samples, rate, subtype="FLOAT")
    # Independently resample each physical channel, then mix at the destination.
    source_times = np.arange(frames) / rate
    target_times = np.arange(sum(lengths)) / target
    expected = np.mean([np.interp(target_times, source_times, channel) for channel in samples.T], axis=0)
    monkeypatch.setitem(sys.modules, "librosa", SimpleNamespace(resample=_resample))
    recognize = Mock(return_value="heard")
    runtime = SimpleNamespace(transcribe=recognize)
    monkeypatch.setattr(parakeet, "load_parakeet_onnx_model", lambda *a, **kw: (runtime, object()))
    result = parakeet.transcribe_with_parakeet_onnx(source, target, chunk_duration=chunk_seconds, overlap_duration=0)
    assert result == " ".join(["heard"] * len(lengths))  # nosec B101
    assert [(len(call.args[0]), call.args[1]) for call in recognize.call_args_list] == [  # nosec B101
        (size, target) for size in lengths
    ]
    np.testing.assert_allclose(
        np.concatenate([call.args[0] for call in recognize.call_args_list]),
        expected,
        atol=3e-7,
    )


def _assert_padded_features(actual, real, padded):
    """Features describe the real audio alone; the filler repeats each band's lowest level."""
    features = parakeet.get_mel_features(real, 16000)
    assert actual.shape == parakeet.get_mel_features(padded, 16000).shape  # nosec B101
    np.testing.assert_array_equal(actual[: len(features)], features, strict=True)
    filler = actual[len(features) :]
    np.testing.assert_array_equal(filler, np.broadcast_to(features.min(axis=0), filler.shape))


def _session(monkeypatch, name, rank):
    metadata = [
        SimpleNamespace(name="seq_len", shape=[1]),
        SimpleNamespace(name=name, shape=[None] * rank),
        SimpleNamespace(name="batch_size", shape=[1]),
    ]
    session = SimpleNamespace(
        get_inputs=Mock(return_value=metadata),
        get_outputs=lambda: [SimpleNamespace(name="tokens")],
        run=Mock(return_value=[np.array([[1]], dtype=np.int64)]),
    )
    tokenizer = SimpleNamespace(decode=lambda tokens: "heard" if tokens == [1] else "")
    monkeypatch.setattr(parakeet, "load_parakeet_onnx_model", lambda *a, **kw: (session, tokenizer))
    return session


@pytest.mark.parametrize(("name", "chunk_size"), [("waveforms", None), ("signal", 1600)])
def test_waveform_graph_only_prepares_real_samples(monkeypatch, name, chunk_size):
    samples = _channels(3999, 16000, 2)
    mono = samples.mean(axis=1)
    session = _session(monkeypatch, name, 2)
    mel = Mock(wraps=parakeet.get_mel_features)
    monkeypatch.setattr(parakeet, "get_mel_features", mel)
    result = parakeet.transcribe_with_parakeet_onnx(
        samples, 16000, chunk_duration=chunk_size / 16000 if chunk_size else None, overlap_duration=0
    )
    width = chunk_size or len(mono)
    windows = [mono[start : start + width] for start in range(0, len(mono), width)]
    assert result == " ".join(["heard"] * len(windows))  # nosec B101
    mel.assert_not_called()
    session.get_inputs.assert_called_once_with()
    for call, window in zip(session.run.call_args_list, windows, strict=True):
        feed = call.args[1]
        assert set(feed) == {name, "seq_len", "batch_size"}  # nosec B101
        np.testing.assert_array_equal(feed[name], np.pad(window, (0, width - len(window)))[None])
        assert feed[name].dtype == np.float32  # nosec B101
        np.testing.assert_array_equal(feed["seq_len"], np.array([len(window)], dtype=np.int64), strict=True)
        np.testing.assert_array_equal(feed["batch_size"], np.array([1], dtype=np.int64), strict=True)


@pytest.mark.parametrize("chunk_size", [None, 1600])
@pytest.mark.parametrize("samples_in_tail", [79, 799, 801])
@pytest.mark.parametrize("centered", [False, True], ids=["fallback", "centered"])
def test_feature_graph_preserves_ordered_features_and_valid_frames(monkeypatch, chunk_size, samples_in_tail, centered):
    def centered_spectrogram(*, y, hop_length, n_mels, **_):
        # A centered FFT places a frame at each hop through the right boundary.
        energy = np.square(np.pad(y, (0, 1))[::hop_length]) + 0.01
        return np.broadcast_to(energy, (n_mels, len(energy)))

    optional = SimpleNamespace(feature=SimpleNamespace(melspectrogram=centered_spectrogram))
    monkeypatch.setitem(sys.modules, "librosa", optional if centered else None)
    samples = _channels(3200 + samples_in_tail, 16000, 1)[:, 0]
    width = chunk_size or len(samples)
    expected = []
    for start in range(0, len(samples), width):
        window = samples[start : start + width]
        padded = np.pad(window, (0, width - len(window)))
        expected.append((window, padded))
    session = _session(monkeypatch, "audio_signal", 3)
    extract = Mock(wraps=parakeet.get_mel_features)
    monkeypatch.setattr(parakeet, "get_mel_features", extract)
    result = parakeet.transcribe_with_parakeet_onnx(
        samples, 16000, chunk_duration=chunk_size / 16000 if chunk_size else None, overlap_duration=0
    )
    assert result == " ".join(["heard"] * len(expected))  # nosec B101
    assert extract.call_count == len(expected)  # nosec B101
    for call, (window, padded) in zip(session.run.call_args_list, expected, strict=True):
        feed = call.args[1]
        _assert_padded_features(feed["audio_signal"][0], window, padded)
        frames = len(parakeet.get_mel_features(window, 16000))
        np.testing.assert_array_equal(feed["seq_len"], np.array([frames], dtype=np.int64), strict=True)
        assert feed["batch_size"].tolist() == [1]  # nosec B101
    session.get_inputs.assert_called_once_with()


def test_chunked_graph_can_recover_after_metadata_read_failure(monkeypatch):
    session = _session(monkeypatch, "samples", 2)
    session.get_inputs.side_effect = chain(
        [RuntimeError("metadata unavailable")], repeat(session.get_inputs.return_value)
    )
    progress = Mock()
    result = parakeet.transcribe_with_parakeet_onnx(
        np.ones(4000), chunk_duration=0.1, overlap_duration=0, chunk_callback=progress
    )
    assert result == "heard heard"  # nosec B101
    assert session.get_inputs.call_count == 2  # nosec B101
    assert [call.args for call in progress.call_args_list] == [(1, 3), (2, 3), (3, 3)]  # nosec B101


def test_empty_waveform_never_reaches_inference(monkeypatch):
    session = _session(monkeypatch, "waveforms", 2)
    result = parakeet.transcribe_with_parakeet_onnx(np.array([], dtype=np.float32))
    assert result == "[Error: Parakeet ONNX transcription failed]"  # nosec B101
    session.run.assert_not_called()


@given(st.integers(min_value=1, max_value=1599))
def test_partial_feature_lengths_match_unpadded_audio(samples_in_tail):
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setitem(sys.modules, "librosa", None)
        session = _session(monkeypatch, "features", 3)
        audio = np.ones(1600 + samples_in_tail, dtype=np.float32)
        parakeet.transcribe_with_parakeet_onnx(audio, chunk_duration=0.1, overlap_duration=0)
        final = session.run.call_args.args[1]
        assert final["seq_len"].item() == len(parakeet.get_mel_features(audio[1600:]))  # nosec B101


def test_installed_librosa_stereo_feature_windows(tmp_path, monkeypatch):
    librosa = pytest.importorskip("librosa")
    source_rate, target = 48000, 16000
    samples = _channels(12003, source_rate, 2)
    source = tmp_path / "librosa.wav"
    sf.write(source, samples, source_rate, subtype="FLOAT")
    mono = librosa.resample(
        samples.sum(axis=1, dtype=np.float64) / samples.shape[1],
        orig_sr=source_rate,
        target_sr=target,
    )
    session = _session(monkeypatch, "features", 3)
    result = parakeet.transcribe_with_parakeet_onnx(source, target, chunk_duration=0.1, overlap_duration=0)
    assert result == "heard heard heard"  # nosec B101
    for start, call in zip(range(0, len(mono), 1600), session.run.call_args_list, strict=True):
        real = mono[start : start + 1600]
        padded = np.pad(real, (0, 1600 - len(real)))
        _assert_padded_features(call.args[1]["features"][0], real, padded)
        assert call.args[1]["seq_len"].item() == len(parakeet.get_mel_features(real, target))  # nosec B101
