import numpy as np
import pytest


@pytest.mark.unit
def test_nemo_streaming_suppresses_error_sentinel(monkeypatch):
    """
    NemoStreamingTranscriber should not treat STT error sentinel strings as real user text.

    When the underlying transcriber returns a sentinel like "[Transcription error] ...",
    the streaming transcriber should ignore it (and log) rather than appending it to
    the accumulated transcript.
    """
    import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Live_Transcription_Nemo as nemo_mod

    def fake_transcribe_with_nemo(audio_data, sample_rate=16000, model="parakeet", variant="standard", language=None, chunk_duration=None, overlap_duration=15.0, chunk_callback=None):  # noqa: D401,E501
        return "[Transcription error] Nemo backend unavailable"

    monkeypatch.setattr(nemo_mod, "transcribe_with_nemo", fake_transcribe_with_nemo)

    tx = nemo_mod.NemoStreamingTranscriber(
        model="parakeet",
        variant="standard",
        language=None,
        chunk_duration=0.1,
        overlap_duration=0.0,
    )

    # Provide enough audio to trigger a chunk transcription
    samples = int(tx.sample_rate * tx.chunk_duration)
    audio_chunk = np.zeros(samples, dtype=np.float32)

    result = tx.process_chunk(audio_chunk)

    # Error sentinel should be filtered out and not returned/accumulated
    assert result is None
    assert tx.get_full_transcription() == ""


@pytest.mark.unit
def test_parakeet_rnnt_eou_token_stripped():
    """
    The helper used by the Parakeet RNNT streaming path should strip the
    literal `<EOU>` token emitted by Parakeet-Realtime-EOU style models.
    """
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified import (
        _strip_parakeet_eou_token,
    )

    assert _strip_parakeet_eou_token("hello<EOU>") == "hello"
    assert _strip_parakeet_eou_token(" hi <EOU> ") == "hi"
    assert _strip_parakeet_eou_token("<EOU>") == ""
    # Non-EOU text should be unchanged aside from surrounding whitespace
    assert _strip_parakeet_eou_token("  just text  ") == "just text"


@pytest.fixture
def recorded_stream(monkeypatch):
    import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Live_Transcription_Nemo as nemo

    calls = []

    def transcribe(samples, **kwargs):
        calls.append(samples.tolist())
        return str(int(samples[0]))

    monkeypatch.setattr(nemo, "transcribe_with_nemo", transcribe)

    def make_stream(overlap):
        stream = nemo.NemoStreamingTranscriber(chunk_duration=5, overlap_duration=overlap)
        stream.sample_rate = 10
        return stream, calls

    return make_stream


@pytest.mark.unit
@pytest.mark.parametrize("sizes", [[120], [3, 0, 18, 43, 5, 0, 51]])
@pytest.mark.parametrize("overlap,starts", [(0, [0, 50, 100]), (0.5, [0, 45, 90])])
def test_window_coverage_is_independent_of_push_size(recorded_stream, sizes, overlap, starts):
    stream, calls = recorded_stream(overlap)
    samples = np.arange(120)
    emitted = []
    offset = 0
    for size in sizes:
        emitted.append(stream.process_chunk(samples[offset:offset + size]))
        offset += size
    emitted.append(stream.flush())
    assert stream.flush() is None
    assert calls == [samples[start:start + 50].tolist() for start in starts]
    assert " ".join(filter(None, emitted)) == stream.get_full_transcription() == " ".join(map(str, starts))


@pytest.mark.unit
@pytest.mark.parametrize("overlap,end", [(0, 100), (0.5, 95)])
def test_exact_window_end_does_not_emit_context_on_flush(recorded_stream, overlap, end):
    stream, calls = recorded_stream(overlap)
    assert stream.process_chunk(np.arange(end)) == f"0 {end - 50}"
    assert stream.process_chunk(np.array([])) is None
    assert stream.flush() is None
    assert len(calls) == 2
    stream.process_chunk(np.arange(2))
    assert stream.flush() == "0"
    assert calls[-1] == [0, 1]


@pytest.mark.unit
def test_retry_starts_at_failed_window_and_reset_drops_context(recorded_stream, monkeypatch):
    import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Live_Transcription_Nemo as nemo

    stream, calls = recorded_stream(0.5)
    original = nemo.transcribe_with_nemo

    def fail_second(samples, **kwargs):
        if samples[0] == 45:
            raise RuntimeError("temporary model failure")
        return original(samples, **kwargs)

    monkeypatch.setattr(nemo, "transcribe_with_nemo", fail_second)
    with pytest.raises(RuntimeError, match="temporary model failure"):
        stream.process_chunk(np.arange(120))
    assert stream.get_full_transcription() == "0"
    monkeypatch.setattr(nemo, "transcribe_with_nemo", original)
    assert stream.flush() == "45 90"
    assert [window[0] for window in calls] == [0, 45, 90]
    stream.process_chunk(np.arange(50))
    stream.reset()
    assert stream.get_full_transcription() == ""
    stream.process_chunk(np.arange(3))
    assert stream.flush() == "0"
    assert calls[-1] == [0, 1, 2]


@pytest.mark.unit
@pytest.mark.parametrize("duration,overlap", [(0, 0), (5, -1), (5, 5), (5, float("inf")), (0.01, 0), (0.15, 0.12)])
def test_invalid_window_cannot_stall_stream(recorded_stream, duration, overlap):
    stream, calls = recorded_stream(overlap)
    stream.chunk_duration = duration
    with pytest.raises(ValueError):
        stream.process_chunk(np.arange(10))
    assert calls == []


@pytest.mark.unit
def test_sentinel_in_middle_of_push_preserves_subsequent_text(recorded_stream, monkeypatch):
    import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Live_Transcription_Nemo as nemo

    stream, _ = recorded_stream(0)
    responses = iter(["first", "[Transcription error] unavailable", "last"])
    monkeypatch.setattr(nemo, "transcribe_with_nemo", lambda *args, **kwargs: next(responses))
    assert stream.process_chunk(np.arange(150)) == "first last"
    assert stream.flush() is None
    assert stream.get_full_transcription() == "first last"


@pytest.mark.unit
def test_stream_rejects_a_nonpositive_sample_rate(recorded_stream):
    stream, calls = recorded_stream(0)
    stream.sample_rate = 0
    with pytest.raises(ValueError, match="sample rate"):
        stream.process_chunk(np.arange(10))
    assert calls == []
