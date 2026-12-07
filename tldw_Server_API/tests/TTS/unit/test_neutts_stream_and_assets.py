"""Exercise the vendored NeuTTS streaming and file-loader contracts without model weights."""

import re
import sys
import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tldw_Server_API.app.core.TTS.vendors.neuttsair import neutts


def _engine():
    model = neutts.NeuTTSAir.__new__(neutts.NeuTTSAir)
    model._auto_download = False
    model.max_context = 2048
    model.streaming_frames_per_chunk = 4
    model.streaming_overlap_frames = 1
    model.streaming_lookforward = 2
    model.streaming_lookback = 3
    model.hop_length = 4
    model.streaming_stride_samples = 16
    model.watermarker = None
    model._to_phones = str
    return model


def _tokens(start, count):
    return ({"choices": [{"text": f"<|speech_{i}|>"}]} for i in range(start, start + count))


def _decode(codes):
    ids = [int(i) for i in re.findall(r"<\|speech_(\d+)\|>", codes)]
    # Context-sensitive decoding makes a wrong token window or crossfade observable.
    return np.repeat(np.array(ids, dtype=np.float32) + ids[0] / 10, 4)


def _reference_audio(count, ref, *, watermark=None):
    """Whole-prefix overlap-add oracle for this engine's chunk, lookaround and hop sizes."""
    tokens = [*ref, *range(10, 10 + count)]
    frames = []
    emitted = 0
    cursor = len(ref)

    def emit(frame, final):
        nonlocal emitted
        frames.append(frame)
        size = max(16 * i + len(f) for i, f in enumerate(frames))
        output = np.zeros(size, dtype=np.float32)
        weights = np.zeros_like(output)
        for i, f in enumerate(frames):
            ramp = 1 - np.linspace(0, 1, len(f) + 2, dtype=np.float32)[1:-1]
            target = slice(i * 16, i * 16 + len(f))
            output[target] += f * ramp
            weights[target] += ramp
        end = size if final else len(frames) * 16
        part = (output / weights)[emitted:end]
        emitted = end
        return part

    def decode(start, end):
        audio = _decode("".join(f"<|speech_{token}|>" for token in tokens[start:end]))
        return watermark(audio) if watermark else audio

    while len(tokens) - cursor >= 6:
        start = max(0, cursor - 4)
        offset = 4 * (cursor - start)
        yield emit(decode(start, cursor + 6)[offset : offset + 24], False)
        cursor += 4
    if cursor < len(tokens):
        start = max(0, cursor - 4)
        yield emit(decode(start, len(tokens))[(cursor - start - 1) * 4 :], True)


@pytest.mark.parametrize("ref", [[], [3], [1, 2, 3, 4, 5, 6]])
@pytest.mark.parametrize("count", [0, 1, 5, 6, 7, 10, 33])
def test_stream_matches_prefix_oracle_for_chunk_edges(ref, count):
    model = _engine()
    model.backbone = lambda *args, **kwargs: _tokens(10, count)
    model._decode = _decode
    actual = list(model._infer_stream_ggml(ref, "ref", "text"))
    reference = list(_reference_audio(count, ref))
    assert [len(f) for f in actual] == [len(f) for f in reference]
    for a, b in zip(actual, reference, strict=True):
        np.testing.assert_allclose(a, b, rtol=2e-6, atol=1e-6)


def test_stream_watermarks_each_decoded_window_before_trimming():
    model = _engine()
    model.backbone = lambda *args, **kwargs: _tokens(10, 13)
    model._decode = _decode

    def with_marker(audio):
        return audio + np.arange(len(audio), dtype=audio.dtype)

    def watermark(audio, *, sample_rate):
        assert sample_rate == 24_000
        return with_marker(audio)

    model.watermarker = SimpleNamespace(apply_watermark=watermark)
    actual = list(model._infer_stream_ggml([1], "ref", "text"))
    expected = list(_reference_audio(13, [1], watermark=with_marker))
    for frame, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(frame, reference, rtol=2e-6, atol=1e-6)


def test_long_stream_has_constant_decoder_storage_and_linear_weight_work(monkeypatch):
    model = _engine()
    model.backbone = lambda *args, **kwargs: _tokens(10, 4096)
    live = weakref.WeakValueDictionary()
    peak = 0
    weighted_samples = 0
    original = np.linspace

    def decode(codes):
        nonlocal peak
        assert len(re.findall(r"<\|speech_\d+\|>", codes)) <= 10
        frame = _decode(codes)
        live[id(frame)] = frame
        peak = max(peak, len(live))
        return frame

    def linspace(start, stop, num, **kwargs):
        nonlocal weighted_samples
        weighted_samples += num
        return original(start, stop, num, **kwargs)

    model._decode = decode
    monkeypatch.setattr(neutts.np, "linspace", linspace)
    stream = model._infer_stream_ggml([1, 2, 3], "ref", "text")
    for _ in range(200):
        next(stream)
    stream.close()
    assert peak <= 3
    assert weighted_samples <= 200 * 26
    assert len(live) == 0


def test_stream_close_closes_the_backbone_iterator():
    model = _engine()
    model._decode = _decode
    tokens = _tokens(10, 400)
    stream_handle = Mock(__iter__=lambda self: tokens)
    model.backbone = lambda *args, **kwargs: stream_handle
    stream = model._infer_stream_ggml([1], "ref", "text")
    next(stream)
    stream.close()
    stream_handle.close.assert_called_once_with()


@pytest.mark.parametrize("source", ["file", "directory", "cached"])
def test_gguf_uses_a_local_model_path_for_offline_sources(tmp_path, monkeypatch, source):
    import huggingface_hub

    path = tmp_path / "weights.gguf"
    path.touch()
    llama = Mock()
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=llama))
    snapshot = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    configured = {"file": str(path), "directory": str(tmp_path), "cached": "neuphonic/neutts-air-q4-gguf"}[source]
    model = _engine()
    model._load_backbone(configured, "cpu")
    assert model._is_quantized_model
    assert llama.call_args.kwargs["model_path"] == str(path)
    llama.from_pretrained.assert_not_called()
    if source == "cached":
        assert snapshot.call_args.kwargs["local_files_only"] is True
    else:
        snapshot.assert_not_called()


@pytest.mark.parametrize("source", ["file", "directory", "cached"])
def test_onnx_codec_uses_local_decoder_without_remote_lookup(tmp_path, monkeypatch, source):
    import huggingface_hub

    path = tmp_path / "model.onnx"
    path.touch()
    codec = Mock()
    monkeypatch.setitem(sys.modules, "neucodec", SimpleNamespace(NeuCodecOnnxDecoder=codec))
    snapshot = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    model = _engine()
    configured = {"file": str(path), "directory": str(tmp_path), "cached": "neuphonic/neucodec-onnx-decoder"}[source]
    model._load_codec(configured, "cpu")
    codec.assert_called_once_with(str(path))
    assert model._is_onnx_codec
    if source == "cached":
        assert snapshot.call_args.kwargs["local_files_only"] is True
    else:
        snapshot.assert_not_called()
