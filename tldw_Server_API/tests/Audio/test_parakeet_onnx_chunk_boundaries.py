"""Long Parakeet ONNX audio is split between words, so no text is repeated or cut."""
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Parakeet_ONNX as onnx

pytestmark = pytest.mark.unit

RATE = 1000
_WORD_LEVEL_BASE, _WORD_LEVEL_STEP = 0.1, 1e-4


def _speech(word_count: int, pause_ms: int = 500) -> np.ndarray:
    """Build audio whose word ``i`` is a burst at a level that identifies ``i``."""
    parts = []
    for i in range(word_count):
        parts.append(np.full(200, _WORD_LEVEL_BASE + i * _WORD_LEVEL_STEP))
        # Short gaps inside a phrase, a clear pause after every tenth word.
        parts.append(np.zeros(pause_ms if i % 10 == 9 else 50))
    return np.concatenate(parts)


def _heard_words(waveform: np.ndarray) -> list[int]:
    """Recognise without errors; a word split across chunks is heard in both."""
    active = np.concatenate(([False], np.asarray(waveform) > _WORD_LEVEL_BASE / 2, [False]))
    starts = np.flatnonzero(active[1:] & ~active[:-1])
    return [round((float(waveform[s]) - _WORD_LEVEL_BASE) / _WORD_LEVEL_STEP) for s in starts]


def _bundle() -> tuple[SimpleNamespace, SimpleNamespace]:
    """TDT bundle runtime: takes a waveform and returns text."""
    return SimpleNamespace(
        transcribe=lambda waveform, _rate: " ".join(f"w{i}" for i in _heard_words(waveform)),
    ), SimpleNamespace()


def _single_graph() -> tuple[SimpleNamespace, SimpleNamespace]:
    """Standalone graph runtime: takes ONNX inputs and returns token ids."""
    return SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="waveforms", shape=["batch", "time"])],
        get_outputs=lambda: [SimpleNamespace(name="tokens")],
        run=lambda _names, inputs: [np.array([_heard_words(inputs["waveforms"][0])], dtype=np.int64)],
    ), SimpleNamespace(decode=lambda ids: " ".join(f"w{i}" for i in ids))


@pytest.mark.parametrize("runtime", [_bundle, _single_graph])
def test_long_audio_returns_each_word_once(monkeypatch, runtime):
    monkeypatch.setattr(onnx, "load_parakeet_onnx_model", lambda *_args, **_kwargs: runtime())

    text = onnx.transcribe_with_parakeet_onnx(
        _speech(1500), RATE, chunk_duration=120.0, overlap_duration=15.0,
    )

    assert text.split() == [f"w{i}" for i in range(1500)]


@pytest.mark.parametrize("pause_ms", [50, 100, 120, 140])
def test_short_pauses_are_used_when_there_is_no_long_one(monkeypatch, pause_ms):
    monkeypatch.setattr(onnx, "load_parakeet_onnx_model", lambda *_args, **_kwargs: _bundle())

    text = onnx.transcribe_with_parakeet_onnx(
        _speech(1500, pause_ms), RATE, chunk_duration=120.0, overlap_duration=15.0,
    )

    assert text.split() == [f"w{i}" for i in range(1500)]


def test_a_long_pause_is_split_near_its_middle():
    noise = np.random.default_rng(0).normal(0.0, 1e-3, 16_000)
    noise[:6_000] += 0.5
    noise[-6_000:] += 0.5  # 250 ms of room noise is left between two words

    cut = onnx._quietest_sample(noise, 0, len(noise), 16_000)

    assert abs(cut - 8_000) < 500


def test_the_short_default_search_window_still_splits_between_words(monkeypatch):
    monkeypatch.setattr(onnx, "load_parakeet_onnx_model", lambda *_args, **_kwargs: _bundle())

    text = onnx.transcribe_with_parakeet_onnx(_speech(1500), RATE, chunk_duration=120.0)

    assert text.split() == [f"w{i}" for i in range(1500)]


# Loaded CI runners trip Hypothesis's timing checks, not this property.
@settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    total=st.integers(0, 3000),
    rate=st.sampled_from([1, 7, 100, 1000]),
    chunk_duration=st.floats(0.01, 20.0),
    overlap_duration=st.floats(0.0, 40.0),
    quiet=st.booleans(),
)
def test_planned_chunks_cover_the_audio_once(total, rate, chunk_duration, overlap_duration, quiet):
    audio = np.zeros(total) if quiet else np.sin(np.arange(total) / 7.0)

    spans = onnx._chunk_spans(audio, rate, chunk_duration, overlap_duration, "middle")

    chunk = max(1, int(chunk_duration * rate))
    assert spans[0][0] == 0
    assert spans[-1][1] == total
    assert all(left[1] == right[0] for left, right in zip(spans, spans[1:]))
    assert all(0 < end - start <= chunk for start, end in spans) or total == 0


@pytest.mark.parametrize("overlap_duration", [0.0, 15.0, 120.0, 500.0])
def test_audio_without_pauses_is_covered_once(monkeypatch, overlap_duration):
    heard = []

    def transcribe(waveform, _rate):
        # Four chunks are enough; stop a planner that barely advances.
        assert len(heard) < 10
        heard.append(waveform)
        return "x"

    runtime = SimpleNamespace(transcribe=transcribe)
    monkeypatch.setattr(onnx, "load_parakeet_onnx_model", lambda *_args, **_kwargs: (runtime, SimpleNamespace()))
    audio = np.sin(np.arange(400 * RATE) / 7.0)

    onnx.transcribe_with_parakeet_onnx(
        audio, RATE, chunk_duration=120.0, overlap_duration=overlap_duration,
    )

    np.testing.assert_array_equal(np.concatenate(heard), audio)
    assert max(map(len, heard)) <= 120 * RATE


@pytest.mark.parametrize("extra", [1, 200, 5000, 14999])
def test_last_chunk_keeps_enough_context(monkeypatch, extra):
    heard = []
    runtime = SimpleNamespace(transcribe=lambda waveform, _rate: heard.append(waveform) or "x")
    monkeypatch.setattr(onnx, "load_parakeet_onnx_model", lambda *_args, **_kwargs: (runtime, SimpleNamespace()))
    audio = np.sin(np.arange(120 * RATE + extra) / 7.0)
    # The best pause is just before the chunk limit, which would leave a sliver.
    audio[119_400:119_900] = 0.0

    onnx.transcribe_with_parakeet_onnx(audio, RATE, chunk_duration=120.0, overlap_duration=15.0)

    np.testing.assert_array_equal(np.concatenate(heard), audio)
    assert len(heard) == 2
    assert 15 * RATE <= len(heard[-1]) <= 120 * RATE
