"""Real input and video ingestion regressions with offline STT and speaker labels."""

import importlib.util
import json
import os
import shutil
import struct
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as stt
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Diarization_Nemo_Multitalk as nemo

requires_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires local ffmpeg")


def recording(path: Path, level: int = 1000, channels: int = 1, rate: int = 16000) -> Path:
    """Create two seconds of PCM with distinguishable first and second halves."""
    path.parent.mkdir(exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((channels, 2, rate, 0, "NONE", ""))
        for value in (level, -level):
            stream.writeframes(struct.pack("<h", value) * rate * channels)
    return path


@pytest.fixture
def provider(monkeypatch):
    """Label every invocation so unexpected cache hits are observable."""
    calls = Mock(side_effect=lambda *a, **kw: {"segments": [{"Text": str(calls.call_count)}]})
    monkeypatch.setattr(stt, "run_stt_batch_via_registry", calls)
    monkeypatch.setattr(stt, "DIARIZATION_AVAILABLE", True)
    monkeypatch.setattr(stt, "PERSIST_TRANSCRIPTS_DEFAULT", True)
    monkeypatch.setattr(stt, "load_diarization_config", lambda: {"backend": "embedding"})
    service = SimpleNamespace(
        is_available=True,
        diarize=lambda **kw: {"segments": [dict(kw["transcription_segments"][0], speaker_id=0)]},
    )
    monkeypatch.setattr(stt, "DiarizationService", lambda: service)
    return calls


def transcribe(root: Path, path: Path, **options) -> str:
    """Use the ingestion path, including conversion and file-backed reuse."""
    defaults = {"offset": 0, "transcription_model": "tiny", "vad_use": False, "temp_dir": str(root)}
    _, segments = stt.perform_transcription(str(path), **(defaults | options))
    return segments[0]["Text"]


@pytest.mark.unit
@pytest.mark.parametrize("diarize", [False, True])
def test_source_and_settings_isolation(tmp_path, provider, diarize):
    first = recording(tmp_path / "one" / "clip.wav")
    second = recording(tmp_path / "two" / "clip.wav")
    cache = tmp_path / stt.TRANSCRIPT_CACHE_DIR_NAME
    cache.mkdir()
    suffix = "diarized" if diarize else "segments"
    legacy = cache / f"clip-transcription_model-tiny.{suffix}.json"
    legacy.write_text(json.dumps({"segments": [{"Text": "unverified"}]}))

    def run(path=first, **settings):
        return transcribe(tmp_path, path, diarize=diarize, **settings)

    assert run() == run() == "1"  # nosec B101
    assert run(second) == "2"  # nosec B101
    before = first.stat()
    recording(first, level=999)
    os.utime(first, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert run() == "3"  # nosec B101
    assert run(transcription_language="es") == "4"  # nosec B101
    assert run(vad_use=True) == "5"  # nosec B101
    assert run(transcription_model="a/b") == "6"  # nosec B101
    assert run(transcription_model="a_b") == "7"  # nosec B101
    assert run(hotwords=["alpha", "beta"]) == run(hotwords="alpha,beta") == "8"  # nosec B101
    assert run(hotwords="beta,alpha") == "9"  # nosec B101
    assert run() == "3"  # nosec B101


@pytest.mark.unit
def test_configuration_changes_and_corrupt_artifact(tmp_path, provider, monkeypatch):
    source = recording(tmp_path / "talk.wav")
    config = {"backend": "embedding", "min_speakers": 1}
    monkeypatch.setattr(stt, "load_diarization_config", lambda: config)
    assert transcribe(tmp_path, source, diarize=True) == "1"  # nosec B101
    config["min_speakers"] = 2
    assert transcribe(tmp_path, source, diarize=True) == "2"  # nosec B101
    assert transcribe(tmp_path, source) == "3"  # nosec B101
    (artifact,) = (tmp_path / stt.TRANSCRIPT_CACHE_DIR_NAME).glob("*.segments.json")
    artifact.write_text("broken")
    assert transcribe(tmp_path, source) == "4"  # nosec B101
    monkeypatch.setattr(stt, "get_stt_config", lambda: {"default_stt_provider": "new-provider"})
    assert transcribe(tmp_path, source) == "5"  # nosec B101


def ingest_video(
    source: Path,
    *,
    diarize: bool = False,
    language: str = "en",
    end_seconds: int | None = None,
    keep_intermediate_audio: bool = False,
) -> dict[str, Any]:
    """Exercise the real video path without analysis or chunking."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Video.Video_DL_Ingestion_Lib import (
        process_single_video,
    )

    return process_single_video(
        video_input=str(source),
        temp_dir=str(source.parent),
        start_seconds=0,
        end_seconds=end_seconds,
        keep_intermediate_audio=keep_intermediate_audio,
        diarize=diarize,
        vad_use=False,
        transcription_model="tiny",
        transcription_language=language,
        perform_analysis=False,
        custom_prompt=None,
        system_prompt=None,
        perform_chunking=False,
        chunk_method=None,
        max_chunk_size=10,
        chunk_overlap=0,
        use_adaptive_chunking=False,
        use_multi_level_chunking=False,
        chunk_language=None,
        summarize_recursively=False,
        api_name=None,
        use_cookies=False,
        cookies=None,
        timestamp_option=False,
    )


@pytest.mark.integration
@pytest.mark.parametrize("diarize", [False, True])
def test_video_cache_opt_out_and_original_survives(tmp_path, provider, monkeypatch, diarize):
    source = recording(tmp_path / "source.wav")
    original = source.read_bytes()
    assert transcribe(tmp_path, source, diarize=diarize) == "1"  # nosec B101
    cache = tmp_path / stt.TRANSCRIPT_CACHE_DIR_NAME
    before = {p.name: p.read_bytes() for p in cache.iterdir()}
    monkeypatch.setattr(stt, "PERSIST_TRANSCRIPTS_DEFAULT", False)
    for n, lang in enumerate(("es", "en"), start=2):
        result = ingest_video(source, diarize=diarize, language=lang)
        assert source.read_bytes() == original  # nosec B101
        assert result["segments"][0]["Text"] == str(n)  # nosec B101
    assert {p.name: p.read_bytes() for p in cache.iterdir()} == before  # nosec B101


@pytest.mark.unit
def test_disabled_multitalk_never_receives_a_cache_path(tmp_path, monkeypatch):
    source = recording(tmp_path / "talk.wav")
    backend = Mock(return_value={"segments": [{"Text": "speaker"}]})
    monkeypatch.setattr(stt, "load_diarization_config", lambda: {"backend": "nemo_multitalk"})
    monkeypatch.setattr(stt, "PERSIST_TRANSCRIPTS_DEFAULT", False)
    monkeypatch.setattr(nemo, "transcribe_with_nemo_multitalk", backend)
    assert transcribe(tmp_path, source, transcription_model="parakeet", diarize=True) == "speaker"  # nosec B101
    assert backend.call_args.kwargs.get("output_path") is None  # nosec B101
    assert not list(tmp_path.rglob("*.json"))  # nosec B101


@pytest.mark.unit
def test_pruning_across_families_preserves_current_and_unrelated(tmp_path):
    def seed(name: str, seconds: int) -> Path:
        path = tmp_path / name
        path.write_bytes(b"x" * 10)
        stamp = time.time() - seconds
        os.utime(path, (stamp, stamp))
        return path

    current = seed("a-transcription_model-v1.diarized.json", 200000)
    seed("a-whisper_model-tiny.segments_pretty.json", 1)
    seed("a-transcription_model-large.segments.json", 2)
    seed("b-transcription_model-tiny.diarized.json", 200000)
    other = seed("c-whisper_model-medium.segments.json", 10)
    keep = seed("d-transcription_model-tiny.segments.json", 3)
    unrelated = seed("manual.segments.json", 200000)
    extra = seed("manual-whisper_model-test.segments.backup.json", 200000)
    stt.prune_transcript_cache(tmp_path, current_file=current, max_files_per_source=1, max_age_days=1)
    assert set(tmp_path.iterdir()) == {current, other, keep, unrelated, extra}  # nosec B101
    stt.prune_transcript_cache(tmp_path, current_file=current, max_total_mb=20 / 1024**2)
    assert set(tmp_path.iterdir()) == {current, keep, unrelated, extra}  # nosec B101


@pytest.mark.unit
def test_inline_pruning_groups_models_and_diarization(tmp_path, provider, monkeypatch):
    source = recording(tmp_path / "talk.wav")
    monkeypatch.setattr(stt, "CACHE_MAX_FILES_PER_SOURCE", 1)
    assert transcribe(tmp_path, source) == "1"  # nosec B101
    assert transcribe(tmp_path, source, transcription_model="base", diarize=True) == "2"  # nosec B101
    (current,) = (tmp_path / stt.TRANSCRIPT_CACHE_DIR_NAME).glob("*.json")
    assert current.name.endswith(".diarized.json")  # nosec B101


@pytest.mark.unit
def test_only_untrimmed_compatible_wav_skips_ffmpeg(tmp_path, monkeypatch):
    source = recording(tmp_path / "clip.wav")
    monkeypatch.setattr(stt, "_find_ffmpeg", lambda: pytest.fail("unexpected conversion"))
    assert stt.convert_to_wav(str(source)) == str(source)  # nosec B101
    for offset, end in [(1, 1), (2, 1), (-1, 2), (0, float("nan"))]:
        with pytest.raises(stt.ConversionError):
            stt.convert_to_wav(str(source), offset=offset, end_time=end)


@pytest.mark.integration
@requires_ffmpeg
@pytest.mark.parametrize("extension", ["wav", "bin"])
def test_real_pcm_windows_and_source_replacement(tmp_path, monkeypatch, extension):
    source = recording(tmp_path / f"clip.{extension}", channels=2, rate=8000)
    original = source.read_bytes()
    sibling = source.with_suffix(".wav")
    if sibling != source:
        sibling.write_bytes(b"unrelated")
    clips = []

    def capture(path, *args, **kwargs):
        with wave.open(path, "rb") as stream:
            clips.append((stream.getparams()[:4], struct.unpack_from("<h", stream.readframes(1))[0]))
        return {"segments": [{"Text": str(len(clips))}]}

    monkeypatch.setattr(stt, "run_stt_batch_via_registry", capture)
    assert transcribe(tmp_path, source, end_seconds=1) == "1"  # nosec B101
    assert clips == [((1, 2, 16000, 16000), 1000)]  # nosec B101
    assert transcribe(tmp_path, source, offset=1, end_seconds=2) == "2"  # nosec B101
    assert transcribe(tmp_path, source, end_seconds=1) == "1"  # nosec B101
    assert source.read_bytes() == original  # nosec B101
    recording(source, channels=2, rate=8000, level=2000)
    assert transcribe(tmp_path, source, end_seconds=1) == "3"  # nosec B101
    expected = (1, 2, 16000, 16000)
    assert clips == [(expected, 1000), (expected, -1000), (expected, 2000)]  # nosec B101
    if sibling != source:
        assert sibling.read_bytes() == b"unrelated"  # nosec B101


@pytest.mark.integration
def test_disk_reuse_after_fresh_module_load(tmp_path, provider, monkeypatch):
    monkeypatch.delenv("STT_DISABLE_TRANSCRIPT_CACHE", raising=False)
    source = recording(tmp_path / "talk.wav")
    assert transcribe(tmp_path, source) == "1"  # nosec B101
    spec = importlib.util.spec_from_file_location(stt.__name__, stt.__file__)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    fresh.run_stt_batch_via_registry = lambda *a, **kw: pytest.fail("unexpected STT after restart")
    _, segments = fresh.perform_transcription(str(source), 0, "tiny", False, temp_dir=str(tmp_path))
    assert segments == [{"Text": "1"}]  # nosec B101


@pytest.mark.unit
def test_whisper_video_writes_only_the_outer_artifact(tmp_path, monkeypatch):
    """The transient WAV name must not create a separate source retention group."""
    source = recording(tmp_path / "talk.wav")
    segment = SimpleNamespace(start=0.0, end=1.0, text="hello")
    model = Mock()
    model.transcribe.return_value = ([segment], SimpleNamespace(language="en", language_probability=1.0))
    monkeypatch.setattr(stt, "get_whisper_model", lambda *a, **kw: model)
    assert "hello" in transcribe(tmp_path, source)  # nosec B101
    assert len(list(tmp_path.rglob("*.json"))) == 1  # nosec B101


@pytest.mark.unit
def test_zero_age_disables_expiry(tmp_path):
    artifact = tmp_path / "a-whisper_model-tiny.segments.json"
    artifact.write_text("{}")
    os.utime(artifact, (100, 100))
    stt.prune_transcript_cache(tmp_path, max_age_days=0)
    assert artifact.exists()  # nosec B101


@pytest.mark.unit
def test_refresh_replaces_the_entry_reused_by_normal_requests(tmp_path, provider):
    source = recording(tmp_path / "talk.wav")
    assert transcribe(tmp_path, source) == "1"  # nosec B101
    assert transcribe(tmp_path, source, overwrite=True) == "2"  # nosec B101
    assert transcribe(tmp_path, source) == "2"  # nosec B101


@pytest.mark.integration
@requires_ffmpeg
@pytest.mark.parametrize("channels, rate", [(2, 16000), (1, 8000)])
def test_incompatible_wav_without_trim_is_converted(tmp_path, channels, rate):
    source = recording(tmp_path / "talk.wav", channels=channels, rate=rate)
    original = source.read_bytes()
    converted = stt.convert_to_wav(str(source))
    assert Path(converted) != source  # nosec B101
    with wave.open(converted, "rb") as stream:
        assert stream.getparams()[:4] == (1, 2, 16000, 32000)  # nosec B101
    assert source.read_bytes() == original  # nosec B101


@pytest.mark.unit
@pytest.mark.parametrize("diarize", [False, True])
def test_expired_cache_hit_is_regenerated_when_pruning_enabled(tmp_path, provider, monkeypatch, diarize):
    source = recording(tmp_path / "talk.wav")
    assert transcribe(tmp_path, source, diarize=diarize) == "1"  # nosec B101
    (artifact,) = tmp_path.rglob("*.json")
    os.utime(artifact, (100, 100))
    monkeypatch.setattr(stt, "DISABLE_TRANSCRIPT_CACHE_PRUNING", True)
    assert transcribe(tmp_path, source, diarize=diarize) == "1"  # nosec B101
    monkeypatch.setattr(stt, "DISABLE_TRANSCRIPT_CACHE_PRUNING", False)
    assert transcribe(tmp_path, source, diarize=diarize) == "2"  # nosec B101


@pytest.mark.integration
@requires_ffmpeg
def test_identical_samples_from_different_windows_have_distinct_cache_entries(tmp_path, provider):
    source = recording(tmp_path / "quiet.wav", level=0)
    assert transcribe(tmp_path, source, end_seconds=1) == "1"  # nosec B101
    assert transcribe(tmp_path, source, offset=1, end_seconds=2) == "2"  # nosec B101


@pytest.mark.integration
@pytest.mark.parametrize("trim", [False, pytest.param(True, marks=requires_ffmpeg)])
def test_cancelled_transcription_releases_only_its_conversion(tmp_path, monkeypatch, trim):
    source = recording(tmp_path / "clip.wav")
    original = source.read_bytes()
    monkeypatch.setattr(
        stt, "run_stt_batch_via_registry", Mock(side_effect=stt.TranscriptionCancelled("STT cancelled"))
    )
    with pytest.raises(stt.TranscriptionCancelled, match="STT cancelled"):
        transcribe(tmp_path, source, end_seconds=1 if trim else None)
    assert list(tmp_path.glob("*.wav")) == [source]  # nosec B101
    assert source.read_bytes() == original  # nosec B101


@pytest.mark.unit
@pytest.mark.parametrize("result", ["empty", "truncated", "failed", "exception"])
def test_conversion_errors_clean_reserved_wav(tmp_path, monkeypatch, result):
    source = recording(tmp_path / "input.wav")

    def fake_ffmpeg(command, **kwargs):
        if "-i" in command and result == "exception":
            raise stt.ConversionError("conversion error")
        if "-i" in command and result == "truncated":
            output = recording(Path(command[-1]))
            output.write_bytes(output.read_bytes()[:-1])
        failed = "-i" in command and result == "failed"
        return SimpleNamespace(returncode=int(failed), stderr="failed" if failed else "", stdout="")

    monkeypatch.setattr(stt, "SKIP_AUDIO_PREVALIDATION", True)
    monkeypatch.setattr(stt, "_find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(stt.subprocess, "run", fake_ffmpeg)
    with pytest.raises(stt.ConversionError):
        stt.convert_to_wav(str(source), end_time=1)
    assert list(tmp_path.glob("*.wav")) == [source]  # nosec B101


@pytest.mark.integration
@requires_ffmpeg
def test_trim_past_end_never_transcribes_an_empty_wav(tmp_path, provider):
    """FFmpeg can succeed and write a header even when the clip contains no samples."""
    source = recording(tmp_path / "clip.wav")
    original = source.read_bytes()
    result = stt.perform_transcription(str(source), 3, "tiny", False, temp_dir=str(tmp_path))
    provider.assert_not_called()
    assert result == (None, None)  # nosec B101 - pytest conversion contract
    assert list(tmp_path.iterdir()) == [source]  # nosec B101 - no conversion or cached transcript
    assert source.read_bytes() == original  # nosec B101 - source integrity


@pytest.mark.unit
def test_truncated_source_is_not_passed_through(tmp_path, monkeypatch):
    """The declared frame count alone cannot prove the last sample is present."""
    source = recording(tmp_path / "clip.wav")
    source.write_bytes(source.read_bytes()[:-1])
    monkeypatch.setattr(stt, "_find_ffmpeg", Mock(side_effect=FileNotFoundError("conversion required")))
    with pytest.raises(RuntimeError, match="conversion required"):
        stt.convert_to_wav(str(source))


@pytest.mark.integration
@requires_ffmpeg
@pytest.mark.parametrize("keep", [False, True])
def test_video_transcription_failure_respects_intermediate_cleanup(tmp_path, provider, keep):
    """An unsuccessful STT call can still return a request-owned WAV."""
    source = recording(tmp_path / "source.wav")
    original = source.read_bytes()
    provider.side_effect = None
    provider.return_value = {"segments": []}
    result = ingest_video(source, end_seconds=1, keep_intermediate_audio=keep)
    provider.assert_called_once()
    converted = Path(provider.call_args.args[0])
    assert result["status"] == "Error"  # nosec B101 - verify failure response
    assert converted.exists() is keep  # nosec B101 - explicit retention policy
    assert source.read_bytes() == original  # nosec B101 - preserve original
