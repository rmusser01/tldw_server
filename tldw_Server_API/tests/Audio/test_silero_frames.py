"""Streaming and file Silero adapters must agree on the sample clock."""

import configparser
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import (
    Audio_Streaming_Unified as stream,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import (
    Diarization_Lib as diarization,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import (
    VAD_Lib as vad,
)

pytestmark = pytest.mark.unit


def detector(rate=16000):
    return stream.SileroTurnDetector(
        rate,
        enabled=True,
        vad_threshold=0.6,
        min_silence_ms=32,
        turn_stop_secs=0.064,
        min_utterance_secs=0.064,
    )


def file_service(**overrides):
    service = object.__new__(diarization.DiarizationService)
    service.config = dict(
        vad_threshold=0.6,
        vad_min_silence_duration=0.032,
        vad_speech_pad_ms=0,
        speech_pad_ms=0,
        allow_vad_fallback=False,
        **overrides,
    )
    service._vad_model = object()
    service._vad_utils = {"VADIterator": Iterator, "get_speech_timestamps": None}
    return service


class Iterator:
    """Emit absolute sample transitions with no public triggered attribute."""

    def __init__(self, sampling_rate, **kwargs):
        self.width = sampling_rate * 32 // 1000
        self.windows = []

    def __call__(self, audio, return_seconds):
        self.return_seconds = return_seconds
        self.windows.append(np.asarray(audio))
        return {1: {"start": 0}, 10: {"end": self.width * 9}, 13: {"start": self.width * 12}}.get(len(self.windows))

    def reset_states(self):
        pass


@settings(max_examples=16, deadline=None)
@given(rate=st.sampled_from([8000, 16000]), sizes=st.lists(st.integers(1, 2100), min_size=1, max_size=15))
def test_sample_clock_is_independent_of_packet_boundaries_and_pauses(rate, sizes):
    width = rate * 32 // 1000
    audio = np.arange(width * 12, dtype=np.float32)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(vad, "_lazy_import_silero_vad", lambda: (object(), [None] * 3 + [Iterator]))
        patch.setattr(stream, "_get_torch_module", lambda: None)
        patch.setattr(stream, "load_comprehensive_config", lambda: None)
        patch.setattr(stream, "time", SimpleNamespace(time=lambda: 42))
        gate = detector(rate)
        offset = 0
        commits = []
        for size in [*sizes, len(audio)]:
            chunk = audio[offset : offset + size]
            if gate.observe(chunk.tobytes()):
                commits.append(offset + len(chunk))
            offset += len(chunk)
        assert len(commits) == 1 and commits[0] >= 11 * width
        assert not gate._iterator.return_seconds
        assert [len(window) for window in gate._iterator.windows] == [width] * 12
        np.testing.assert_array_equal(np.concatenate(gate._iterator.windows), audio)


def test_network_pause_is_not_audio_silence(monkeypatch):
    monkeypatch.setattr(vad, "_lazy_import_silero_vad", lambda: (object(), [None] * 3 + [Iterator]))
    monkeypatch.setattr(stream, "load_comprehensive_config", lambda: None)
    gate = detector()
    for i in range(9):
        monkeypatch.setattr(stream, "time", SimpleNamespace(time=lambda i=i: 10 + i))
        assert not gate.observe(np.ones(512, np.float32).tobytes())


@pytest.mark.parametrize("rate", [8000, 16000])
def test_file_pairs_absolute_transitions_and_clips_open_eof(rate):
    width = rate * 32 // 1000
    audio = np.ones(width * 12 + 7, dtype=np.float32)
    assert file_service()._detect_speech(audio, rate, streaming=True) == [
        {"start": 0.0, "end": 9 * width / rate},
        {"start": 12 * width / rate, "end": len(audio) / rate},
    ]


def meta(name, shape, dtype="float"):
    return SimpleNamespace(name=name, shape=shape, type=f"tensor({dtype})")


class Graph:
    def __init__(self):
        self.inputs = [meta("sr", [], "int64"), meta("state", [2, None, 128]), meta("input", [None, None])]
        self.outputs = [meta("stateN", [None] * 3), meta("output", [None, 1])]
        self.calls = []

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    def run(self, names, feed):
        self.calls.append(feed)
        width = int(feed["sr"]) * 32 // 1000
        outputs = {"stateN": feed["state"] + 1, "output": feed["input"][:, -width:].mean(axis=1)}
        return [outputs[name] for name in names or ["stateN", "output"]]


@pytest.fixture
def graph(monkeypatch, tmp_path):
    session = Graph()
    ort = SimpleNamespace(InferenceSession=lambda *args, **kwargs: session, get_available_providers=lambda: [])
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setattr(diarization, "_lazy_import_onnxruntime", lambda: ort)
    path = tmp_path / "model.onnx"
    path.touch()
    config = {"onnx_model_path": str(path), "vad_backend": "onnx_silero"}
    cfg = configparser.ConfigParser()
    cfg.read_dict({"Diarization": config})
    monkeypatch.setattr(stream, "load_comprehensive_config", lambda: cfg)
    return session, config


@pytest.mark.parametrize("rate", [8000, 16000])
def test_onnx_recurrence_is_per_stream_and_tail_is_preserved(rate, graph):
    session, config = graph
    width = rate * 32 // 1000
    first, second = detector(rate), detector(rate)
    audio = np.repeat(np.array([1, 1, 0, 0], np.float32), width)
    assert not first.observe(audio[: width + 17].tobytes())
    assert not second.observe(audio[:width].tobytes())
    assert first.observe(audio[width + 17 :].tobytes())
    assert [call["state"][0, 0, 0] for call in session.calls] == [0, 0, 1, 2, 3]
    for feed in session.calls:
        assert feed["sr"].dtype == np.int64 and feed["sr"].ndim == 0
        assert feed["input"].shape == (1, width + width // 8)
        assert feed["state"].shape == (2, 1, 128)
    assert not session.calls[1]["input"][0, : width // 8].any()
    assert session.calls[2]["input"][0, : width // 8].all()
    session.calls.clear()
    result = file_service(**config)._detect_speech(audio[:-7], rate)
    assert result == [{"start": 0, "end": 0.064}]
    assert [call["state"][0, 0, 0] for call in session.calls] == [0, 1, 2, 3]


def test_stateless_export_pads_only_the_last_frame(graph):
    session, config = graph
    session.inputs = [meta("waveform", [1, 1, 512])]
    session.outputs = [meta("prob", [1])]

    def run(names, feed):
        session.calls.append(feed["waveform"])
        return [np.array([0.9])]

    session.run = run
    assert file_service(**config)._detect_speech(np.ones(515), 16000) == [{"start": 0, "end": 515 / 16000}]
    assert [w.shape for w in session.calls] == [(1, 1, 512)] * 2
    assert session.calls[-1].sum() == 3


@pytest.mark.parametrize("defect", ["extra", "rank", "dtype", "output", "width"])
def test_bad_signature_is_rejected_before_inference(graph, defect):
    session, config = graph
    if defect == "extra":
        session.inputs.append(meta("mystery", [2]))
    elif defect == "rank":
        session.inputs[1].shape = [1]
    elif defect == "dtype":
        session.inputs[0].type = "tensor(float)"
    elif defect == "output":
        session.outputs.pop(0)
    else:
        session.inputs[2].shape = [1, 777]
    gate = detector()
    assert not gate.available
    assert gate.unavailable_reason == "unsupported_onnx_signature"
    with pytest.raises(diarization.DiarizationError, match="unsupported_onnx_signature"):
        file_service(**config)._detect_speech(np.ones(512), 16000)
    assert not session.calls


def test_split_recurrent_inputs_advance_together_and_reset_on_manual_commit(graph):
    session, _ = graph
    session.inputs = [meta("input", [1, 512]), meta("sr", [1], "int64")]
    session.outputs = [meta("output", [1])]
    for key, shape in (("h", [2, 1, 64]), ("c", [2, 1, 64]), ("context", [1, 64])):
        session.inputs.append(meta(key, shape))
        session.outputs.append(meta(key + "n", shape))

    def run(names, feed):
        session.calls.append(feed)
        updated = {"output": np.array([0.8]), "hn": feed["h"] + 1, "cn": feed["c"] + 2, "contextn": feed["context"] + 3}
        return [updated[name] for name in names]

    session.run = run
    gate = detector()
    assert gate.available
    assert not gate.observe(np.ones(1025, np.float32).tobytes())
    gate.reset()
    assert not gate.observe(np.zeros(511, np.float32).tobytes())
    assert len(session.calls) == 2
    assert not gate.observe(np.zeros(1, np.float32).tobytes())
    for name, increment in (("h", 1), ("c", 2), ("context", 3)):
        assert [feed[name].flat[0] for feed in session.calls] == [0, increment, 0]
    np.testing.assert_array_equal(session.calls[-1]["sr"], [16000])


def test_file_legacy_frame_offsets_and_iterator_cleanup():
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.silero_frames import iterator_spans

    class Legacy:
        resets = 0

        def __call__(self, frame, **kwargs):
            return {"speech_timestamps": [{"start": 2, "end": 300}]}

        def reset_states(self):
            self.resets += 1

    legacy = Legacy()
    assert iterator_spans(legacy, np.ones(520), 16000) == [{"start": 2, "end": 300}, {"start": 514, "end": 520}]
    assert legacy.resets == 1


def test_inference_failure_leaves_manual_commit_available(graph):
    session, _ = graph

    def fail(*args):
        raise RuntimeError("private provider diagnostic")

    session.run = fail
    gate = detector()
    assert not gate.observe(np.ones(512, np.float32).tobytes())
    assert not gate.available
    assert gate.unavailable_reason == "vad_runtime_error"
    assert gate.last_trigger_at is None


def test_all_silent_file_does_not_trigger_full_span_fallback(graph):
    _, config = graph
    assert file_service(**config)._detect_speech(np.zeros(1010), 16000) == []
