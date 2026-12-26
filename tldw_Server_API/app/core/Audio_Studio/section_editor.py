"""Manifest and frame validation for saved Audio Studio section edits."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

SECTION_SAMPLE_RATE_HZ: Final = 48_000
MAX_SECTION_FRAMES = 5 * 60 * SECTION_SAMPLE_RATE_HZ
MAX_SECTION_SOURCE_BYTES = 64 * 1024 * 1024
MAX_SECTION_DECODED_BYTES = 256 * 1024 * 1024
MAX_SECTION_TRACKS = 8
MAX_SECTION_CLIPS = 64
MAX_SECTION_MARKERS = 64
MAX_SECTION_CROSSFADE_PAIRS = MAX_SECTION_CLIPS * (MAX_SECTION_CLIPS - 1) // 2

_Identifier = Annotated[str, Field(min_length=1, max_length=120)]
_Label = Annotated[str, Field(max_length=160)]
_Gain = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
_SourceFrame = Annotated[int, Field(ge=0)]
_SectionFrame = Annotated[int, Field(ge=0, le=MAX_SECTION_FRAMES)]


def _omit_default(schema: dict[str, Any]) -> None:
    """Optional source keys have no serialized value when absent."""
    schema.pop("default", None)


_SourceId = Annotated[
    _Identifier | SkipJsonSchema[None],
    Field(exclude_if=lambda value: value is None, json_schema_extra=_omit_default),
]


class _SectionAudioModel(BaseModel):
    """Forbid undeclared fields and enforce JSON types at the manifest boundary."""

    model_config = ConfigDict(extra="forbid", strict=True)


class SectionAudioSource(_SectionAudioModel):
    """Identify a committed artifact or an uploaded stage in an authorized scope."""

    model_config = ConfigDict(
        frozen=True,
        json_schema_extra={"oneOf": [{"required": ["artifact_id"]}, {"required": ["stage_id"]}]},
    )

    artifact_id: _SourceId = None
    stage_id: _SourceId = None

    @model_validator(mode="after")
    def _check_identity(self) -> Self:
        if len(self.model_fields_set) != 1 or (self.artifact_id is None and self.stage_id is None):
            raise ValueError("section_audio_invalid_source")
        return self


class WavInfo(_SectionAudioModel):
    """Trusted PCM metadata derived from the WAV on disk."""

    model_config = ConfigDict(frozen=True)

    frames: int = Field(gt=0)
    sample_rate_hz: int = Field(gt=0)
    channels: int = Field(ge=1, le=2)
    sample_width_bytes: int = Field(ge=2, le=3)
    byte_length: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _check_pcm_size(self) -> Self:
        if self.byte_length < 44 + self.frames * self.channels * self.sample_width_bytes:
            raise ValueError("section_audio_invalid_pcm_size")
        return self

    @property
    def frames_at_48k(self) -> int:
        """Return the last allowed exclusive trim position on the editing timebase."""
        return self.frames * SECTION_SAMPLE_RATE_HZ // self.sample_rate_hz

    @property
    def decoded_byte_estimate(self) -> int:
        """Round up before estimating the full resampled Web Audio float buffer."""
        resampled_frames = (self.frames * SECTION_SAMPLE_RATE_HZ + self.sample_rate_hz - 1) // self.sample_rate_hz
        return resampled_frames * self.channels * 4


class SectionEditTrack(_SectionAudioModel):
    """An ordered multitrack lane and its mix settings."""

    track_id: _Identifier
    label: _Label
    gain: _Gain = 1.0
    pan: float = Field(0.0, ge=-1.0, le=1.0, allow_inf_nan=False)
    muted: bool = False
    solo: bool = False


class SectionEditClip(_SectionAudioModel):
    """An audio occurrence with its source trim, placement, and fades in frames."""

    clip_id: _Identifier
    track_id: _Identifier
    source: SectionAudioSource
    source_in_frame: _SourceFrame
    source_out_frame: _SourceFrame
    start_frame: _SectionFrame
    gain: _Gain = 1.0
    muted: bool = False
    fade_in_frames: _SectionFrame = 0
    fade_out_frames: _SectionFrame = 0


class SectionEditCrossfade(_SectionAudioModel):
    """A configured pair, active during a qualifying same-track overlap."""

    first_clip_id: _Identifier
    second_clip_id: _Identifier


class SectionEditMarker(_SectionAudioModel):
    """A named timeline position."""

    marker_id: _Identifier
    frame: _SectionFrame
    label: _Label


class SectionEditManifest(_SectionAudioModel):
    """Serializable section arrangement in the pilot's 48 kHz timebase."""

    schema_version: Literal[1] = 1
    sample_rate_hz: Literal[48_000] = SECTION_SAMPLE_RATE_HZ
    master_gain: _Gain = 1.0
    tracks: list[SectionEditTrack] = Field(default_factory=list, max_length=MAX_SECTION_TRACKS)
    clips: list[SectionEditClip] = Field(default_factory=list, max_length=MAX_SECTION_CLIPS)
    crossfades: list[SectionEditCrossfade] = Field(default_factory=list, max_length=MAX_SECTION_CROSSFADE_PAIRS)
    markers: list[SectionEditMarker] = Field(default_factory=list, max_length=MAX_SECTION_MARKERS)

    @field_validator("schema_version", "sample_rate_hz", mode="before")
    @classmethod
    def _strict_integer_literal(cls, value: object) -> int:
        # Pydantic literals accept equal bools and floats even in strict mode.
        if type(value) is not int:
            raise ValueError("expected an integer")
        return value


def validate_section_manifest(
    manifest: SectionEditManifest,
    source_info: Mapping[SectionAudioSource, WavInfo],
) -> int:
    """Validate arrangement and source bounds, returning the exact output frame count.

    Callers supply metadata resolved from the current authorized project and
    section. Stage and artifact identities are distinct even when their text
    is identical.
    """
    tracks = {track.track_id for track in manifest.tracks}
    if len(tracks) != len(manifest.tracks):
        raise ValueError("section_audio_duplicate_track")
    clips = {clip.clip_id for clip in manifest.clips}
    if len(clips) != len(manifest.clips):
        raise ValueError("section_audio_duplicate_clip")
    if len({marker.marker_id for marker in manifest.markers}) != len(manifest.markers):
        raise ValueError("section_audio_duplicate_marker")

    frames = 0
    decoded_bytes = 0
    seen_sources: set[SectionAudioSource] = set()
    for clip in manifest.clips:
        if clip.track_id not in tracks:
            raise ValueError("section_audio_invalid_track")
        wav = source_info.get(clip.source)
        if wav is None:
            raise ValueError("section_audio_missing_source")
        if clip.source not in seen_sources:
            if wav.byte_length > MAX_SECTION_SOURCE_BYTES:
                raise ValueError("section_audio_source_byte_limit")
            seen_sources.add(clip.source)
            decoded_bytes += wav.decoded_byte_estimate
            if decoded_bytes > MAX_SECTION_DECODED_BYTES:
                raise ValueError("section_audio_decoded_byte_limit")

        if not clip.source_in_frame < clip.source_out_frame <= wav.frames_at_48k:
            raise ValueError("section_audio_invalid_trim")
        clip_frames = clip.source_out_frame - clip.source_in_frame
        if clip.fade_in_frames + clip.fade_out_frames > clip_frames:
            raise ValueError("section_audio_invalid_fade")
        frames = max(frames, clip.start_frame + clip_frames)
        if frames > MAX_SECTION_FRAMES:
            raise ValueError("section_audio_timeline_limit")

    seen_pairs: set[frozenset[str]] = set()
    for crossfade in manifest.crossfades:
        pair = frozenset((crossfade.first_clip_id, crossfade.second_clip_id))
        if len(pair) != 2 or not pair <= clips:
            raise ValueError("section_audio_invalid_crossfade")
        if pair in seen_pairs:
            raise ValueError("section_audio_duplicate_crossfade")
        seen_pairs.add(pair)

    return frames
