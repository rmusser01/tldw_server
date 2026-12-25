"""Offline contracts for stitched MLX windows, timed speech and untimed text."""

import sys
from functools import cache
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Buffered_Transcription as abt

pytestmark = pytest.mark.unit


def token(text, start, end, token_id=1):
    return {"id": token_id, "text": text, "start": start, "end": end, "confidence": 0.9}


def recognize(monkeypatch, artifacts, *, buffer=1.0, algorithm="middle"):
    replies = iter(artifacts)
    pkg = abt.__package__
    monkeypatch.setitem(
        sys.modules,
        f"{pkg}.Audio_Transcription_Parakeet_MLX",
        SimpleNamespace(transcribe_with_parakeet_mlx=lambda *_a, **_kw: next(replies)),
    )
    stride = 1 - (buffer - 1) / 2
    audio = np.zeros(round(len(artifacts) * stride * 16_000), dtype=np.float32)
    return abt.transcribe_long_audio(
        audio, chunk_duration=1, total_buffer=buffer, merge_algo=algorithm, return_structured=True
    )


@pytest.mark.parametrize("untimed", ["middle words", {"text": "middle words", "sentences": [], "tokens": []}])
def test_interleaved_timing_reaches_public_segments_without_inventing_words(monkeypatch, untimed):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Lib import (
        create_segments_from_parakeet_mlx_artifact,
    )

    result = recognize(
        monkeypatch,
        [
            {"tokens": [token("first", 0.1, 0.3)]},
            untimed,
            {"sentences": [{"tokens": [token("last", 0.2, 0.6)]}]},
        ],
    )
    assert result["text"] == "first middle words last"  # nosec B101
    assert [(t["text"], t["start"]) for t in result["tokens"]] == [("first", 0.1), ("last", 2.2)]  # nosec B101
    segments = create_segments_from_parakeet_mlx_artifact(result, audio_duration=3)
    assert [s["text"] for s in segments] == ["first", "middle words", "last"]  # nosec B101
    assert [(s["start_seconds"], s["end_seconds"]) for s in segments] == [(0.1, 0.3), (1, 2), (2.2, 2.6)]  # nosec B101
    assert segments[1]["timing_source"] == "chunk" and "words" not in segments[1]  # nosec B101
    assert [w["word"] for s in segments for w in s.get("words", [])] == ["first", "last"]  # nosec B101


def test_overlapping_text_and_timed_chunks_prefer_observed_word_times(monkeypatch):
    # With 1 s chunks and 1.5 s buffers the actual windows are [0,1.25], [.5,2], [1.25,2.25].
    result = recognize(
        monkeypatch,
        [
            {"tokens": [token("early", 0.1, 0.2), token(" echo", 0.8, 0.9)]},
            {"text": "echo middle later"},
            {"tokens": [token("later", 0.15, 0.25), token(" end", 0.8, 0.9)]},
        ],
        buffer=1.5,
    )
    assert result["text"] == "early echo middle later end"  # nosec B101
    assert [t["text"].strip() for t in result["tokens"]] == ["early", "echo", "later", "end"]  # nosec B101
    assert [s["text"] for s in result["sentences"]] == ["early echo", "middle", "later end"]  # nosec B101


@pytest.mark.parametrize(
    ("chunks", "buffer", "text"),
    [
        (["a boundary", "boundary b"], 1.5, "a boundary b"),
        (["again", "again"], 1.0, "again again"),
        (["", "", {"text": ""}], 1.5, ""),
        ([{"text": None}, None, ""], 1.5, ""),
        (["before", "", {"text": "after"}], 1.0, "before after"),
    ],
)
def test_text_only_and_silence_keep_the_compatible_artifact(monkeypatch, chunks, buffer, text):
    assert recognize(monkeypatch, chunks, buffer=buffer) == {"text": text, "sentences": [], "tokens": []}  # nosec B101


def clock(t, field, default):
    try:
        return float(t.get(field))
    except (TypeError, ValueError):
        return default


def reference(existing, incoming, mode, overlap):
    """Straightforward exhaustive alignment with the previous tie and splice rules."""
    if not existing or not incoming:
        return existing or incoming
    e = clock(existing[-1], "end", -np.inf)
    s = clock(incoming[0], "start", np.inf)
    if e <= s:
        return existing + incoming
    a = [t for t in existing if clock(t, "end", -np.inf) > s - overlap]
    b = [t for t in incoming if clock(t, "start", np.inf) < e + overlap]

    def matches(i, j):
        return (
            a[i]["id"] >= 0
            and a[i]["id"] == b[j]["id"]
            and abs(clock(a[i], "start", 0) - clock(b[j], "start", 0)) < overlap / 2
        )

    @cache
    def subsequence(i, j):
        if not i or not j:
            return ()
        if matches(i - 1, j - 1):
            return subsequence(i - 1, j - 1) + ((i - 1, j - 1),)
        skip_left, skip_right = subsequence(i - 1, j), subsequence(i, j - 1)
        return skip_left if len(skip_left) > len(skip_right) else skip_right

    pairs = ()
    if min(len(a), len(b)) >= 2:
        if mode == "lcs":
            pairs = subsequence(len(a), len(b))
        else:
            for i in range(len(a)):
                for j in range(len(b)):
                    k = 0
                    while i + k < len(a) and j + k < len(b) and matches(i + k, j + k):
                        k += 1
                    if k > len(pairs):
                        pairs = tuple((i + d, j + d) for d in range(k))
            if len(pairs) < len(a) // 2:
                pairs = ()
    if not pairs:
        mid = (clock(existing[-1], "end", 0) + clock(incoming[0], "start", 0)) / 2
        return [t for t in existing if clock(t, "end", 0) <= mid] + [t for t in incoming if clock(t, "start", 0) >= mid]
    offset = len(existing) - len(a)
    out = existing[: offset + pairs[0][0] + 1]
    for (i, j), (ni, nj) in zip(pairs, pairs[1:]):
        egap, igap = existing[offset + i + 1 : offset + ni], incoming[j + 1 : nj]
        out.extend(igap if len(igap) > len(egap) else egap)
        out.append(existing[offset + ni])
    return out + incoming[pairs[-1][1] + 1 :]


time_value = st.one_of(st.none(), st.just("bad"), st.integers(-3, 8))
token_rows = st.lists(st.tuples(st.integers(-1, 3), time_value, time_value), max_size=8)


@pytest.mark.parametrize("mode", ["middle", "lcs"])
@settings(max_examples=175, deadline=None)
@given(left=token_rows, right=token_rows)
def test_token_alignment_matches_reference_on_irregular_times_and_ties(mode, left, right):
    a = [token(f"a{i}", start, end, n) for i, (n, start, end) in enumerate(left)]
    b = [token(f"b{i}", start, end, n) for i, (n, start, end) in enumerate(right)]
    fn = abt._merge_tokens_longest_common_subsequence if mode == "lcs" else abt._merge_tokens_longest_contiguous
    assert fn(a, b, overlap_duration=3) == reference(a, b, mode, 3)  # nosec B101


@pytest.mark.parametrize("size", [16, 32])
def test_repeated_token_matches_are_quadratic(monkeypatch, size, record_property):
    calls = 0
    match = abt._token_match

    def count(*args):
        nonlocal calls
        calls += 1
        return match(*args)

    monkeypatch.setattr(abt, "_token_match", count)
    data = [token(f" {i}", 0, 1) for i in range(size)]
    assert abt._merge_tokens_longest_contiguous(data, data, overlap_duration=1) == data  # nosec B101
    record_property("overlap_comparisons", calls)
    assert calls <= size * size  # nosec B101


@pytest.mark.parametrize("mode", ["middle", "lcs"])
@pytest.mark.parametrize("overlapping", [False, True])
def test_many_windows_touch_only_the_transcript_tail(monkeypatch, mode, overlapping, record_property):
    windows = 100
    reads = copies = 0

    class CountedToken(dict):
        def get(self, *args):
            nonlocal reads
            reads += 1
            return super().get(*args)

    class CountedList(list):
        def __add__(self, other):
            nonlocal copies
            copies += len(self) + len(other)
            return CountedList(super().__add__(other))

        def __setitem__(self, key, value):
            nonlocal copies
            if isinstance(key, slice):
                copies += len(value)
            super().__setitem__(key, value)

        def __getitem__(self, key):
            nonlocal copies
            result = super().__getitem__(key)
            if isinstance(key, slice):
                copies += len(result)
            return result

    extract = abt._extract_tokens_from_mlx_artifact
    monkeypatch.setattr(
        abt,
        "_extract_tokens_from_mlx_artifact",
        lambda artifact: CountedList(CountedToken(t) for t in extract(artifact)),
    )
    data = [
        {
            "tokens": (
                [token(f" {i}a", 0, 0.1), token(f" {i}b", 0.4, 0.5), token(f" {i}c", 0.9, 1.1)]
                if overlapping
                else [token(f" {i}", 0, 0.1)]
            )
        }
        for i in range(windows)
    ]
    result = recognize(monkeypatch, data, algorithm=mode)
    assert len(result["tokens"]) > windows // 3  # nosec B101
    record_property("copied_references", copies)
    record_property("token_reads", reads)
    assert copies <= windows * 8 and reads < windows * 80  # nosec B101


@pytest.mark.parametrize(("rate", "use_librosa"), [(16_000, False), (48_000, False), (48_000, True)])
@pytest.mark.parametrize("structured", [False, True])
def test_one_second_wav_keeps_its_duration_and_pitch(tmp_path, monkeypatch, rate, structured, use_librosa):
    import soundfile as sf

    if use_librosa:
        pytest.importorskip("librosa")
    else:
        monkeypatch.setitem(sys.modules, "librosa", None)
    pcm = 0.3 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)
    path = tmp_path / "tone.wav"
    sf.write(path, pcm, rate)
    calls = []

    def recognize_tone(chunk, sample_rate, **kwargs):
        calls.append((len(chunk), sample_rate, int(np.argmax(np.abs(np.fft.rfft(chunk))))))
        return {"tokens": [token("tone", 0, len(chunk) / sample_rate)]} if structured else "tone"

    monkeypatch.setitem(
        sys.modules,
        f"{abt.__package__}.Audio_Transcription_Parakeet_MLX",
        SimpleNamespace(transcribe_with_parakeet_mlx=recognize_tone),
    )
    result = abt.transcribe_long_audio(path, chunk_duration=1, total_buffer=1, return_structured=structured)
    assert calls == [(16_000, 16_000, 440)]  # nosec B101
    if structured:
        assert result["text"] == "tone" and result["tokens"][0]["end"] == 1  # nosec B101
    else:
        assert result == "tone"  # nosec B101


@pytest.mark.parametrize("final_timed", [False, True])
def test_overlap_can_span_two_previous_text_windows(monkeypatch, final_timed):
    final = (
        {"tokens": [token("b", 0.01, 0.05), token(" c", 0.1, 0.2), token(" d", 0.3, 0.4)]} if final_timed else "b c d"
    )
    result = recognize(monkeypatch, ["a b", "b c", final], buffer=2.0)
    assert result["text"] == "a b c d"  # nosec B101
    if final_timed:
        assert [t["text"].strip() for t in result["tokens"]] == ["b", "c", "d"]  # nosec B101


def test_native_wav_buffered_caller_keeps_untimed_and_timed_segments(tmp_path, monkeypatch):
    import soundfile as sf

    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as library

    path = tmp_path / "three-windows.wav"
    sf.write(path, np.zeros(36_000), 16_000)
    events = iter([{"tokens": [token("first", 0.1, 0.2)]}, {"text": "middle"}, {"tokens": [token("last", 0.3, 0.4)]}])
    module = SimpleNamespace(
        check_mlx_available=lambda: True, transcribe_with_parakeet_mlx=lambda *a, **kw: next(events)
    )
    monkeypatch.setitem(sys.modules, f"{abt.__package__}.Audio_Transcription_Parakeet_MLX", module)
    monkeypatch.setattr(library, "get_stt_config", lambda: {"mlx_chunk_duration": "1", "mlx_overlap_duration": "0.25"})
    result = library.speech_to_text_parakeet(str(path), variant="mlx", base_dir=tmp_path)
    assert [part["Text"] for part in result] == ["first", "middle", "last"]  # nosec B101
    assert result[1]["timing_source"] == "chunk" and "words" not in result[1]  # nosec B101
    assert [entry["start"] for part in result for entry in part.get("words", [])] == [0.1, 1.55]  # nosec B101


@pytest.mark.parametrize("mode", ["middle", "lcs"])
@pytest.mark.parametrize(
    ("left_ids", "right_ids", "delta"),
    [
        ([1, 2, 1, 2], [1, 2, 3, 1, 2], 0.0),
        ([1, 2, 3], [2, 3, 4], 0.0),
        ([1, 2, 3], [4, 5, 6], 0.0),
        ([1, 2], [1, 2], 0.5),
    ],
)
def test_tied_runs_timestamp_tolerance_and_midpoint_keep_the_reference_tokens(mode, left_ids, right_ids, delta):
    previous = [token(f"first{i}", 1, 2, n) for i, n in enumerate(left_ids)]
    current = [token(f"next{i}", 1 + delta, 2.5, n) for i, n in enumerate(right_ids)]
    merge = abt._merge_tokens_longest_common_subsequence if mode == "lcs" else abt._merge_tokens_longest_contiguous
    assert merge(previous, current, overlap_duration=1) == reference(previous, current, mode, 1)  # nosec B101


def test_simple_mode_explicitly_concatenates_recognized_repetitions(monkeypatch):
    result = recognize(monkeypatch, [{"tokens": [token("repeat", 0.8, 0.9)]}, "repeat"], buffer=1.5, algorithm="simple")
    assert result["text"] == "repeat repeat"  # nosec B101
    assert [s["tokens"] for s in result["sentences"]] == [result["tokens"], []]  # nosec B101


@pytest.mark.parametrize("chunk_text", ["second third", ""])
def test_sentences_without_words_keep_recognized_text_and_model_bounds(monkeypatch, chunk_text):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Lib import (
        create_segments_from_parakeet_mlx_artifact,
    )

    result = recognize(
        monkeypatch,
        [
            {"tokens": [token("first", 0.1, 0.3)]},
            {
                "text": chunk_text,
                "sentences": [
                    {"text": "second", "start": 0.1, "end": 0.2, "tokens": None},
                    {"text": "third", "start": 0.5, "end": 0.8},
                ],
            },
            {"tokens": [token("fourth", 0.2, 0.6)]},
        ],
    )
    parts = create_segments_from_parakeet_mlx_artifact(result)
    assert result["text"] == "first second third fourth"  # nosec B101
    assert [(s["text"], s["Time_Start"], s["Time_End"]) for s in parts[1:3]] == [  # nosec B101
        ("second", 1.1, 1.2),
        ("third", 1.5, 1.8),
    ]
    assert all("words" not in s and "timing_source" not in s for s in parts[1:3])  # nosec B101


def test_partial_sentence_metadata_preserves_the_full_recognized_text(monkeypatch):
    chunk = {"text": "first second", "sentences": [{"text": "first", "start": 0.1, "end": 0.2}]}
    result = recognize(monkeypatch, [chunk, {"tokens": [token("third", 0.1, 0.2)]}])
    assert result["text"] == "first second third"  # nosec B101
    assert result["sentences"][0]["timing_source"] == "chunk"  # nosec B101


def test_model_sentences_keep_repetitions_inside_a_single_recognizer_result(monkeypatch):
    chunk = {
        "text": "again again",
        "sentences": [
            {"text": "again", "start": 0.2, "end": 0.6},
            {"text": "again", "start": 0.55, "end": 0.85},
        ],
    }
    result = recognize(monkeypatch, [chunk])
    assert result["text"] == "again again"  # nosec B101
    assert [(s["start"], s["end"]) for s in result["sentences"]] == [(0.2, 0.6), (0.55, 0.85)]  # nosec B101
    assert result["tokens"] == []  # nosec B101


def public_recognition(monkeypatch, windows, *, buffer=1):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Lib import (
        create_segments_from_parakeet_mlx_artifact,
    )
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX import (
        _as_structured_artifact,
    )

    artifact = recognize(monkeypatch, [_as_structured_artifact(window) for window in windows], buffer=buffer)
    return artifact, create_segments_from_parakeet_mlx_artifact(artifact)


def test_partial_sentence_timings_survive_the_real_provider_and_public_converter(monkeypatch):
    north = token("North", 0.1, 0.25)
    first = {
        "text": "North South",
        "sentences": [
            {"text": "North", "start": 0.1, "end": 0.25, "tokens": [north]},
            {"text": "South", "start": 0.6, "end": 0.8, "tokens": []},
        ],
    }
    artifact, parts = public_recognition(monkeypatch, [first, {"text": "West"}])
    assert artifact["text"] == "North South West"  # nosec B101
    assert [(s["text"], s["Time_Start"], s["Time_End"]) for s in parts] == [  # nosec B101
        ("North", 0.1, 0.25),
        ("South", 0.6, 0.8),
        ("West", 1, 2),
    ]
    assert [w["word"] for s in parts for w in s.get("words", [])] == ["North"]  # nosec B101


@pytest.mark.parametrize("object_result", [False, True])
def test_lexical_tokens_without_times_remain_speech_without_word_times(monkeypatch, object_result):
    south = {"text": "South", "id": 2}
    lexical = (
        SimpleNamespace(text="South", tokens=[SimpleNamespace(**south)])
        if object_result
        else {"text": "South", "tokens": [south]}
    )
    artifact, parts = public_recognition(
        monkeypatch, [{"text": "North", "tokens": [token("North", 0.1, 0.2)]}, lexical]
    )
    assert artifact["text"] == "North South"  # nosec B101
    assert [(s["text"], s.get("timing_source")) for s in parts] == [("North", None), ("South", "chunk")]  # nosec B101
    assert [w["word"] for s in parts for w in s.get("words", [])] == ["North"]  # nosec B101


def test_observed_sentence_time_replaces_the_overlapping_coarse_duplicate(monkeypatch):
    _, parts = public_recognition(
        monkeypatch,
        [{"text": "first"}, {"text": "first", "sentences": [{"text": "first", "start": 0.1, "end": 0.21}]}],
        buffer=1.5,
    )
    assert [(s["text"], s["Time_Start"], s["Time_End"]) for s in parts] == [("first", 0.6, 0.71)]  # nosec B101
    assert "words" not in parts[0] and "timing_source" not in parts[0]  # nosec B101


def test_provider_failure_remains_a_typed_error_in_buffered_file_ingestion(tmp_path, monkeypatch):
    import soundfile as sf

    from tldw_Server_API.app.core.exceptions import STTTranscriptionError
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as library

    path = tmp_path / "provider-failure.wav"
    sf.write(path, np.zeros(36_000), 16_000)
    sentinel = "[Error: Parakeet MLX transcription failed]"
    events = iter([{"tokens": [token("first", 0.1, 0.2)]}, sentinel])
    module = SimpleNamespace(
        check_mlx_available=lambda: True, transcribe_with_parakeet_mlx=lambda *a, **kw: next(events)
    )
    monkeypatch.setitem(sys.modules, f"{abt.__package__}.Audio_Transcription_Parakeet_MLX", module)
    monkeypatch.setattr(library, "get_stt_config", lambda: {"mlx_chunk_duration": "1", "mlx_overlap_duration": "0.25"})
    with pytest.raises(STTTranscriptionError, match="Parakeet MLX transcription failed"):
        library.speech_to_text_parakeet(str(path), variant="mlx", base_dir=tmp_path)


def test_partly_timed_tokens_preserve_remaining_text_in_one_recognition(monkeypatch):
    artifact, parts = public_recognition(
        monkeypatch,
        [
            {
                "text": "North East West",
                "tokens": [
                    token("North", 0.1, 0.2),
                    {"id": 2, "text": " East"},
                    token(" West", 0.7, 0.8),
                ],
            }
        ],
    )
    assert artifact["text"] == "North East West"  # nosec B101
    assert [w["word"] for s in parts for w in s.get("words", [])] == ["North", "West"]  # nosec B101


def test_timed_overlap_replaces_only_the_duplicate_from_a_partly_timed_window(monkeypatch):
    initial = {"text": "North East", "tokens": [token("North", 0.2, 0.3), {"text": " East", "id": 2}]}
    final = {"text": "East West", "tokens": [token("East", 0.1, 0.2, 2), token(" West", 0.5, 0.6, 3)]}
    artifact, parts = public_recognition(monkeypatch, [initial, final], buffer=1.5)
    assert artifact["text"] == "North East West"  # nosec B101
    assert [(w["word"], w["start"]) for s in parts for w in s.get("words", [])] == [  # nosec B101
        ("North", 0.2),
        ("East", 0.6),
        ("West", 1.0),
    ]


@pytest.mark.parametrize("mode", ["middle", "lcs"])
@pytest.mark.parametrize("kind", ["words", "sentence", "partial"])
def test_real_file_padding_keeps_text_and_only_reports_observed_intersections(tmp_path, monkeypatch, mode, kind):
    import soundfile as sf

    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as library
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX import (
        _as_structured_artifact,
    )

    path = tmp_path / "ends-in-midword.wav"
    sf.write(path, np.zeros(36_000), 16_000)
    # Real 2.25 s WAV. The last window begins at 1.25 s, has 1 s of source
    # and is padded to 1.5 s before recognition. "page." crosses its true edge.
    words = [
        token(" read", 0.25, 0.45, 1),
        token(" p", 0.8, 1.12, 2),
        token("age", 1.12, 1.22, 3),
        token(".", 1.22, 1.41, 4),
    ]
    if kind == "words":
        final = {"text": "read page.", "tokens": words}
    else:
        final = {
            "text": "read page. afterward",
            "sentences": [
                {"text": "read page.", "start": 0.25, "end": 1.41, "tokens": words[:2] if kind == "partial" else []},
                {"text": "afterward", "start": 1.42, "end": 1.49, "tokens": []},
            ],
        }
    events = iter([{"text": "begin", "tokens": [token("begin", 0.1, 0.3)]}, {"text": ""}, final])
    recognized = []

    def recognize_window(audio, **kwargs):
        recognized.append(len(audio))
        return _as_structured_artifact(next(events))

    monkeypatch.setitem(
        sys.modules,
        f"{abt.__package__}.Audio_Transcription_Parakeet_MLX",
        SimpleNamespace(
            check_mlx_available=lambda: True,
            transcribe_with_parakeet_mlx=recognize_window,
        ),
    )
    monkeypatch.setattr(
        library,
        "get_stt_config",
        lambda: {"mlx_chunk_duration": "1", "mlx_overlap_duration": "0.25", "buffered_merge_algo": mode},
    )
    public = library.speech_to_text_parakeet(str(path), variant="mlx", base_dir=tmp_path)
    assert recognized == [24_000, 24_000, 24_000]  # nosec B101
    assert " ".join(s["Text"] for s in public) == "begin " + final["text"]  # nosec B101
    assert all(0 <= s["Time_Start"] <= s["Time_End"] <= 2.25 for s in public)  # nosec B101
    expected = (
        [("begin", 0.1, 0.3)] if kind == "sentence" else [("begin", 0.1, 0.3), ("read", 1.5, 1.7), ("p", 2.05, 2.25)]
    )
    assert [(w["word"], w["start"], w["end"]) for s in public for w in s.get("words", [])] == expected  # nosec B101
    if kind != "words":
        assert public[-2]["Time_Start"] == 1.5 and public[-2]["Time_End"] == 2.25  # nosec B101
        assert public[-1]["timing_source"] == "chunk" and "words" not in public[-1]  # nosec B101


def test_padding_of_an_earlier_window_is_not_word_evidence_even_when_the_recording_continues(monkeypatch):
    # The first call receives 1.25 s of actual input plus 0.25 s of zeros.
    # The recording itself lasts 2.25 s, beyond this predicted sentence.
    observed, parts = public_recognition(
        monkeypatch,
        [
            {"text": "North.", "tokens": [token("North.", 1.3, 1.4)]},
            {"text": ""},
            {"text": "South", "tokens": [token(" South", 0.3, 0.4)]},
        ],
        buffer=1.5,
    )
    assert observed["text"] == "North. South"  # nosec B101
    assert [t["text"].strip() for t in observed["tokens"]] == ["South"]  # nosec B101
    assert (parts[0]["Time_Start"], parts[0]["Time_End"], parts[0]["timing_source"]) == (0, 1.25, "chunk")  # nosec B101
    assert "words" not in parts[0]  # nosec B101
