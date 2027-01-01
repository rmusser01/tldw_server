"""Regression oracles for speaker similarity and transcript interval alignment."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Diarization_Lib as diarization


def _service():
    # The algorithms use only the configuration and supplied embeddings/segments.
    service = object.__new__(diarization.DiarizationService)
    service.config = {"similarity_threshold": 0.85, "merge_threshold": 0.1}
    return service


@pytest.mark.parametrize("rows", [0, 1, 2, 8, 31])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_similarity_matches_pairwise_oracle(rows, dtype):
    vectors = np.random.default_rng(8321).normal(size=(rows, 8)).astype(dtype)
    if rows > 1:
        vectors[0] = 0
        vectors[-1] = vectors[1]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors /= np.where(norms == 0, 1, norms)
    service = _service()
    if rows < 2:
        assert bool(service._is_single_speaker(vectors)) == (rows == 1)
        return
    dense = vectors.astype(np.float64) @ vectors.astype(np.float64).T
    score = (dense.sum() - rows) / (rows * (rows - 1))
    assert service._is_single_speaker(vectors, score - 1e-6)
    assert not service._is_single_speaker(vectors, score + 1e-6)


def test_legacy_disk_window_with_explicit_valid_ceiling(monkeypatch):
    monkeypatch.setattr(
        diarization, "loaded_config_data", {"diarization": {"segment_duration": 30.0, "max_segment_duration": 3.0}}
    )
    monkeypatch.setattr(diarization.DiarizationService, "_check_availability", lambda self: True)
    service = diarization.DiarizationService(config={"max_segment_duration": 45.0})
    assert service.config["segment_duration"] == 30.0


def test_float32_cosine_roundoff_cannot_exceed_unit_threshold():
    vectors = np.array([[3, 4], [3, 4]], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    assert not _service()._is_single_speaker(vectors, threshold=1.0)


def test_single_speaker_ties_and_zero_rows():
    service = _service()
    assert not service._is_single_speaker(np.ones((4, 1)), threshold=1.0)
    assert not service._is_single_speaker(np.zeros((2, 3)), threshold=-1.0)
    assert service._is_single_speaker(np.zeros((2, 3)), threshold=-1.01)


def test_large_single_speaker_cluster_only_normalizes_once(monkeypatch):
    class GuardedRows(np.ndarray):
        def __matmul__(self, other):
            if self.ndim == 2 and other.ndim == 2:
                pytest.fail("speaker detection requested a pairwise matrix")
            return super().__matmul__(other)

    calls = []

    def normalize(rows, **kwargs):
        calls.append(rows.shape)
        return rows.view(GuardedRows)

    monkeypatch.setattr(diarization, "_lazy_import_sklearn", lambda: {"normalize": normalize})
    vectors = np.zeros((24000, 8), dtype=np.float32)
    vectors[:, 0] = 1
    labels = _service()._cluster_speakers(vectors)
    assert calls == [vectors.shape]
    assert labels.shape == (len(vectors),)
    assert np.array_equal(labels, np.zeros(len(vectors), dtype=int))


def _exhaustive(turns, transcript):
    expected = []
    for segment in transcript:
        best = 0
        match = None
        for turn in turns:
            overlap = min(segment["end"], turn["end"]) - max(segment["start"], turn["start"])
            if overlap > best:
                best, match = overlap, turn["speaker_id"]
        expected.append(segment if match is None else dict(segment, speaker_id=match, speaker_label=f"SPEAKER_{match}"))
    return expected


_intervals = st.lists(st.tuples(st.integers(-4, 12), st.integers(-4, 12)), max_size=22)


@given(_intervals, _intervals)
def test_alignment_matches_exhaustive_for_arbitrary_turns(turn_intervals, transcript_intervals):
    turns = [{"start": a, "end": b, "speaker_id": i} for i, (a, b) in enumerate(turn_intervals)]
    transcript = [{"start": a, "end": b, "text": str(i)} for i, (a, b) in enumerate(transcript_intervals)]
    assert _service()._align_with_transcription(turns, transcript) == _exhaustive(turns, transcript)


def test_alignment_preserves_first_input_on_ties_and_leaves_unmatched_entries_intact():
    turns = [{"start": 2, "end": 4, "speaker_id": 9}, {"start": 0, "end": 2, "speaker_id": 1}]
    transcript = [{"start": 4, "end": 5, "text": "untouched"}, {"start": 0, "end": 4, "word_ids": [7]}]
    actual = _service()._align_with_transcription(turns, transcript)
    assert actual[0] is transcript[0]
    assert actual[1] == dict(transcript[1], speaker_id=9, speaker_label="SPEAKER_9")
    assert "speaker_id" not in transcript[1]


def test_ordered_disjoint_turns_do_linear_timestamp_work():
    reads = 0

    class CountedSegment(dict):
        def __getitem__(self, key):
            nonlocal reads
            if key in {"start", "end"}:
                reads += 1
            return super().__getitem__(key)

    size = 400
    turns = [CountedSegment(start=2 * i, end=2 * i + 1, speaker_id=i) for i in range(size)]
    transcript = [CountedSegment(start=2 * i, end=2 * i + 1, text=str(i)) for i in range(size)]
    actual = _service()._align_with_transcription(turns, transcript)
    assert [segment["speaker_id"] for segment in actual] == list(range(size))
    assert reads <= 16 * size


@pytest.mark.parametrize(
    ("window", "ceiling", "expected"),
    [(30.0, 3.0, diarization.DEFAULT_SEGMENT_DURATION), (30.0, 45.0, 30.0), (2.5, 3.0, 2.5)],
)
def test_existing_diarization_profiles_initialize(monkeypatch, window, ceiling, expected):
    monkeypatch.setattr(
        diarization,
        "loaded_config_data",
        {
            "diarization": {"segment_duration": window, "max_segment_duration": ceiling},
        },
    )
    monkeypatch.setattr(diarization.DiarizationService, "_check_availability", lambda self: True)
    service = diarization.DiarizationService()
    assert service.config["segment_duration"] == expected
    assert service.is_available
    with pytest.raises(ValueError, match="segment_duration must be <="):
        diarization.DiarizationService(config={"segment_duration": ceiling + 1})


@pytest.mark.parametrize("device", ["auto", "cpu", "cuda", "cuda:0", "cuda:2"])
def test_restored_constructor_accepts_documented_embedding_devices(monkeypatch, device):
    monkeypatch.setattr(diarization.DiarizationService, "_check_availability", lambda self: True)
    service = diarization.DiarizationService(config={"embedding_device": device})
    assert service.config["embedding_device"] == device
    with pytest.raises(ValueError, match="embedding_device"):
        diarization.DiarizationService(config={"embedding_device": "cuda:x"})


def test_disabled_vad_fallback_propagates_model_unavailability(monkeypatch):
    monkeypatch.setattr(diarization.DiarizationService, "_check_availability", lambda self: True)
    service = diarization.DiarizationService(config={"enable_torch_hub_fetch": False, "allow_vad_fallback": False})
    with pytest.raises(diarization.DiarizationError, match="Silero VAD load skipped"):
        service._detect_speech(np.zeros(16000, dtype=np.float32), sample_rate=16000)


@pytest.mark.asyncio
async def test_repeated_stream_alignment_keeps_single_speaker_labels(monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Streaming_Unified as streaming

    monkeypatch.setattr(diarization.DiarizationService, "_check_availability", lambda self: True)
    service = diarization.DiarizationService()
    monkeypatch.setattr(streaming, "DiarizationService", lambda: service)
    monkeypatch.setattr(service, "_load_audio", lambda path: np.zeros(32000, dtype=np.float32))
    monkeypatch.setattr(service, "_detect_speech", lambda *args, **kwargs: [{"start": 0, "end": 2}])
    monkeypatch.setattr(service, "_create_segments", lambda *args: [{"start": 0, "end": 1}, {"start": 1, "end": 2}])
    monkeypatch.setattr(service, "_extract_embeddings", lambda *args: np.array([[3.0, 4.0], [3.0, 4.0]]))
    stream = streaming.StreamingDiarizer(sample_rate=16000)
    for index in (1, 2):
        label = await stream.label_segment(
            np.zeros(16000, dtype=np.float32),
            {
                "segment_id": index,
                "segment_start": index - 1,
                "segment_end": index,
                "text": str(index),
            },
        )
        assert label and label["speaker_id"] == 0
    mapping, _, speakers = await stream.finalize()
    assert [mapping[i]["speaker_label"] for i in (1, 2)] == ["SPEAKER_0", "SPEAKER_0"]
    assert [speaker["total_time"] for speaker in speakers] == [2]
