"""Section editing manifest and timeline invariants."""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from tldw_Server_API.app.core.Audio_Studio.section_editor import (
    SectionAudioSource,
    SectionEditManifest,
    WavInfo,
    validate_section_manifest,
)

pytestmark = pytest.mark.unit


def _wav(frames: int = 48_000, rate: int = 48_000, channels: int = 1) -> WavInfo:
    return WavInfo(
        frames=frames,
        sample_rate_hz=rate,
        channels=channels,
        sample_width_bytes=2,
        byte_length=44 + frames * channels * 2,
        sha256="a" * 64,
    )


def _clip(clip_id: str = "clip-a", **changes: Any) -> dict[str, Any]:
    return {
        "clip_id": clip_id,
        "track_id": "track-a",
        "source": {"artifact_id": "art-a"},
        "source_in_frame": 4,
        "source_out_frame": 18,
        "start_frame": 13,
        **changes,
    }


def _manifest(**changes: Any) -> SectionEditManifest:
    return SectionEditManifest.model_validate(
        {"tracks": [{"track_id": "track-a", "label": "Voice"}], "clips": [_clip()], **changes}
    )


def test_section_manifest_returns_exact_last_frame_with_a_staged_source() -> None:
    manifest = _manifest(clips=[_clip(source={"stage_id": "source-a"})])

    assert validate_section_manifest(manifest, {SectionAudioSource(stage_id="source-a"): _wav()}) == 27


def test_empty_arrangement_is_saveable() -> None:
    assert validate_section_manifest(SectionEditManifest(), {}) == 0


@given(
    native_frames=st.integers(min_value=4, max_value=20_000),
    rate=st.sampled_from([8_000, 22_050, 44_100, 48_000, 96_000, 192_000]),
    data=st.data(),
)
def test_source_trim_uses_frames_rounded_down(native_frames: int, rate: int, data: st.DataObject) -> None:
    available_frames = native_frames * 48_000 // rate
    first_frame = data.draw(st.integers(min_value=0, max_value=available_frames - 1))
    clip_length = data.draw(st.integers(min_value=1, max_value=available_frames - first_frame))
    start = data.draw(st.integers(min_value=0, max_value=5 * 60 * 48_000 - clip_length))
    sources = {SectionAudioSource(artifact_id="art-a"): _wav(native_frames, rate)}

    valid = _manifest(
        clips=[_clip(source_in_frame=first_frame, source_out_frame=first_frame + clip_length, start_frame=start)]
    )
    assert validate_section_manifest(valid, sources) == start + clip_length

    outside_source = _manifest(clips=[_clip(source_in_frame=first_frame, source_out_frame=available_frames + 1)])
    with pytest.raises(ValueError, match="section_audio_invalid_trim"):
        validate_section_manifest(outside_source, sources)

    outside_timeline = _manifest(
        clips=[
            _clip(
                source_in_frame=first_frame,
                source_out_frame=first_frame + clip_length,
                start_frame=5 * 60 * 48_000 - clip_length + 1,
            )
        ]
    )
    with pytest.raises(ValueError, match="section_audio_timeline_limit"):
        validate_section_manifest(outside_timeline, sources)


@pytest.mark.parametrize("bad_value", [True, 1.0, "1", -1])
def test_clip_frame_position_requires_a_nonnegative_integer(bad_value: Any) -> None:
    with pytest.raises(ValidationError, match="start_frame"):
        _manifest(clips=[_clip(start_frame=bad_value)])


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"schema_version": 2}, "schema_version"),
        ({"schema_version": True}, "schema_version"),
        ({"sample_rate_hz": 44_100}, "sample_rate_hz"),
        ({"sample_rate_hz": 48_000.0}, "sample_rate_hz"),
        ({"master_gain": float("nan")}, "master_gain"),
        ({"clips": [_clip(gain=float("inf"))]}, "gain"),
        ({"clips": [_clip(gain=-1)]}, "gain"),
        ({"tracks": [{"track_id": "track-a", "label": "Voice", "pan": 1.5}]}, "pan"),
        ({"tracks": [{"track_id": "track-a", "label": "x" * 161}]}, "label"),
        ({"clips": [_clip()] * 65}, "clips"),
        ({"tracks": [{"track_id": "track-a", "label": "Voice"}] * 9}, "tracks"),
        ({"markers": [{"marker_id": "marker-a", "frame": 14_400_001, "label": "End"}]}, "frame"),
    ],
)
def test_manifest_rejects_unsupported_shape(changes: dict[str, Any], field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        _manifest(**changes)


@pytest.mark.parametrize(
    "ref",
    [
        {},
        {"stage_id": None},
        {"artifact_id": "art-a", "stage_id": "stage-a"},
        {"artifact_id": "art-a", "stage_id": None},
        {"artifact_id": ""},
        {"artifact_id": "art-a", "url": "/file.wav"},
    ],
)
def test_source_ref_requires_exactly_one_local_identity(ref: dict[str, Any]) -> None:
    assert not Draft202012Validator(SectionAudioSource.model_json_schema()).is_valid(ref)
    with pytest.raises(ValidationError):
        SectionAudioSource.model_validate(ref)


@pytest.mark.parametrize("identity", [{"artifact_id": "art-a"}, {"stage_id": "stage-a"}])
def test_source_ref_contract_accepts_both_valid_forms(identity: dict[str, str]) -> None:
    source = SectionAudioSource.model_validate(identity)

    assert Draft202012Validator(SectionAudioSource.model_json_schema()).is_valid(identity)
    assert source.model_dump() == identity


def test_stage_identity_cannot_reuse_a_matching_artifact_identity() -> None:
    manifest = _manifest(clips=[_clip(source={"stage_id": "art-a"})])

    with pytest.raises(ValueError, match="section_audio_missing_source"):
        validate_section_manifest(manifest, {SectionAudioSource(artifact_id="art-a"): _wav()})


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        (
            {"tracks": [{"track_id": "track-a", "label": "Voice"}] * 2},
            "section_audio_duplicate_track",
        ),
        ({"clips": [_clip(), _clip()]}, "section_audio_duplicate_clip"),
        ({"clips": [_clip(track_id="foreign-track")]}, "section_audio_invalid_track"),
        ({"clips": [_clip(source_in_frame=18)]}, "section_audio_invalid_trim"),
        ({"clips": [_clip(fade_in_frames=9, fade_out_frames=6)]}, "section_audio_invalid_fade"),
        (
            {"markers": [{"marker_id": "marker-a", "frame": 4, "label": "Start"}] * 2},
            "section_audio_duplicate_marker",
        ),
    ],
)
def test_manifest_rejects_inconsistent_arrangement(changes: dict[str, Any], error: str) -> None:
    with pytest.raises(ValueError, match=error):
        validate_section_manifest(_manifest(**changes), {SectionAudioSource(artifact_id="art-a"): _wav()})


@pytest.mark.parametrize(
    ("pairs", "error"),
    [
        ([{"first_clip_id": "clip-a", "second_clip_id": "missing"}], "section_audio_invalid_crossfade"),
        ([{"first_clip_id": "clip-a", "second_clip_id": "clip-a"}], "section_audio_invalid_crossfade"),
        (
            [
                {"first_clip_id": "clip-a", "second_clip_id": "clip-b"},
                {"first_clip_id": "clip-b", "second_clip_id": "clip-a"},
            ],
            "section_audio_duplicate_crossfade",
        ),
    ],
)
def test_crossfade_pairs_require_distinct_members_and_unique_unordered_pairs(
    pairs: list[dict[str, str]], error: str
) -> None:
    manifest = _manifest(clips=[_clip(), _clip("clip-b")], crossfades=pairs)

    with pytest.raises(ValueError, match=error):
        validate_section_manifest(manifest, {SectionAudioSource(artifact_id="art-a"): _wav()})


@pytest.mark.parametrize("second_track", ["track-a", "track-b"])
def test_inactive_crossfade_and_source_identity_survive_json_round_trip(second_track: str) -> None:
    pair = {"first_clip_id": "clip-a", "second_clip_id": "clip-b"}
    manifest = _manifest(
        tracks=[{"track_id": "track-b", "label": "<Bed>"}, {"track_id": "track-a", "label": "Voice"}],
        clips=[_clip(), _clip("clip-b", track_id=second_track, start_frame=200)],
        crossfades=[pair],
        markers=[{"marker_id": "marker-a", "frame": 10, "label": "<Marker>"}],
    )
    restored = SectionEditManifest.model_validate_json(manifest.model_dump_json())

    assert restored == manifest
    assert restored.model_dump()["clips"][0]["source"] == {"artifact_id": "art-a"}
    assert validate_section_manifest(restored, {SectionAudioSource(artifact_id="art-a"): _wav()}) == 214


def test_multiple_clips_of_one_artifact_share_the_decoded_byte_budget() -> None:
    manifest = _manifest(clips=[_clip(f"clip-{idx}") for idx in range(4)])
    wav = _wav(frames=9_000_000, channels=2)

    assert validate_section_manifest(manifest, {SectionAudioSource(artifact_id="art-a"): wav}) == 27


def test_distinct_sources_use_their_full_decoded_byte_budget_even_when_trimmed() -> None:
    manifest = _manifest(clips=[_clip(f"clip-{idx}", source={"artifact_id": f"art-{idx}"}) for idx in range(4)])
    sources = {SectionAudioSource(artifact_id=f"art-{idx}"): _wav(frames=9_000_000, channels=2) for idx in range(4)}

    with pytest.raises(ValueError, match="section_audio_decoded_byte_limit"):
        validate_section_manifest(manifest, sources)


def test_low_rate_file_can_exceed_the_decoded_budget_after_resampling() -> None:
    sources = {SectionAudioSource(artifact_id="art-a"): _wav(frames=6_000_000, rate=8_000, channels=2)}

    with pytest.raises(ValueError, match="section_audio_decoded_byte_limit"):
        validate_section_manifest(_manifest(), sources)


def test_oversized_source_is_rejected_even_when_the_trim_fits() -> None:
    sources = {SectionAudioSource(artifact_id="art-a"): _wav(frames=17_000_000, rate=96_000, channels=2)}

    with pytest.raises(ValueError, match="section_audio_source_byte_limit"):
        validate_section_manifest(_manifest(), sources)


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("frames", 0),
        ("sample_rate_hz", 0),
        ("channels", 3),
        ("sample_width_bytes", 4),
        ("byte_length", 45),
        ("sha256", "z" * 64),
    ],
)
def test_wav_metadata_describes_real_pcm_bytes(field: str, invalid: Any) -> None:
    fields = _wav().model_dump()
    fields[field] = invalid

    with pytest.raises(ValidationError):
        WavInfo.model_validate(fields)
