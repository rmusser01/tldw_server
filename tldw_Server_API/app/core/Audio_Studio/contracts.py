"""Shared Audio Studio section editing and export contracts."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator

from tldw_Server_API.app.core.Audio_Studio.section_editor import SectionAudioSource, SectionEditManifest, WavInfo


class AudioStudioResourceKind(str, Enum):
    """Project resource kinds that can participate in revisions and jobs."""

    SECTION = "section"
    TRACK = "track"
    CLIP = "clip"
    ARTIFACT = "artifact"
    RENDER = "render"
    EXPORT = "export"


class _BaseAudioStudioModel(BaseModel):
    model_config = {"use_enum_values": False, "extra": "forbid"}


SectionAudioRequestKey = Annotated[str, Field(min_length=16, max_length=200)]
SectionAudioStageId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
SectionAudioReceiptOperation = Literal["save_edit", "publish_mix", "change_ready"]
ReadyAudioId = Annotated[str, Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9_-]+$")]
ReadyAudioHash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
ReadyAudioArtifactType = Literal["generated_audio", "section_audio_mix"]
ReadyAudioProvenance = Literal["current_mix", "earlier_mix", "current_take", "older_take", "unverified_take"]


class StageAudioRequest(_BaseAudioStudioModel):
    """Declare the immutable size and digest before sending WAV bytes."""

    request_key: SectionAudioRequestKey
    byte_length: int = Field(strict=True, ge=44)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    derived_from: SectionAudioSource | None = None


class SectionAudioStage(_BaseAudioStudioModel):
    """Recoverable stage identity and confirmed WAV metadata."""

    stage_id: SectionAudioStageId
    expires_at: datetime
    status: Literal["reserved", "uploaded", "promoted"]
    wav_info: WavInfo | None = None


class SaveSectionEdit(_BaseAudioStudioModel):
    """Save the manifest against its observed section audio version."""

    expected_audio_state_version: int = Field(strict=True, ge=0, le=2**63 - 1)
    manifest: SectionEditManifest
    request_key: SectionAudioRequestKey


class SavedSectionEdit(_BaseAudioStudioModel):
    """Committed revision and its canonical artifact references."""

    edit_id: str
    audio_state_version: int
    manifest: SectionEditManifest


class SectionAudioReceipt(_BaseAudioStudioModel):
    """Original committed result identified by its request key."""

    operation: SectionAudioReceiptOperation
    request_key: SectionAudioRequestKey
    result: dict[str, Any]


class SectionEditorRead(_BaseAudioStudioModel):
    """Current saved edit and optional replay from the same snapshot."""

    audio_state_version: int
    edit_id: str | None
    manifest: SectionEditManifest | None
    sources: dict[str, WavInfo] = Field(default_factory=dict)
    ready_artifact_id: str | None
    receipt: SectionAudioReceipt | None = None


class PublishSectionMix(_BaseAudioStudioModel):
    """Attach rendered PCM to the current committed revision."""

    edit_id: str = Field(min_length=1, max_length=120)
    stage_id: SectionAudioStageId
    request_key: SectionAudioRequestKey


class ChangeSectionReady(_BaseAudioStudioModel):
    """Set or clear a section's explicit export choice at the observed version."""

    expected_audio_state_version: int = Field(strict=True, ge=0, le=2**63 - 1)
    artifact_id: ReadyAudioId | None
    request_key: SectionAudioRequestKey


class SectionReady(_BaseAudioStudioModel):
    """Committed Ready pointer and the section version that contains it."""

    audio_state_version: int
    ready_artifact_id: str | None
    edit_id: str | None


class ReadyExportReviewRequest(_BaseAudioStudioModel):
    """Omit named live sections for this review only."""

    omitted_section_ids: list[ReadyAudioId] = Field(default_factory=list, max_length=10_000)

    @field_validator("omitted_section_ids")
    @classmethod
    def canonical_omissions(cls, omission_ids: list[str]) -> list[str]:
        return sorted(set(omission_ids))


class ReadyExportSection(_BaseAudioStudioModel):
    """One live section in playback order, including omitted sections."""

    section_id: str
    title: str
    included: bool
    audio_state_version: int
    edit_id: str | None
    ready_artifact_id: str | None
    artifact_type: ReadyAudioArtifactType | None
    content_hash: ReadyAudioHash | None
    source_revision_id: str | None
    provenance: ReadyAudioProvenance | None
    eligible: bool


class ReadyExportReview(_BaseAudioStudioModel):
    """An owner-scoped review and the digest of the exact export inputs."""

    project_id: str
    project_revision_id: str
    review_id: ReadyAudioHash
    sections: list[ReadyExportSection]
    can_queue: bool


class ReadyExportCreate(ReadyExportReviewRequest):
    """Confirm a specific review with an owner-scoped idempotency key."""

    review_id: ReadyAudioHash
    idempotency_key: SectionAudioRequestKey


class AudioStudioArtifactResponse(_BaseAudioStudioModel):
    """Audio Studio artifact index response."""

    artifact_id: str
    artifact_type: str
    provider: str | None = None
    mime_type: str | None = None
    size_bytes: int | None = None
    source_resource_kind: AudioStudioResourceKind | None = None
    source_resource_id: str | None = None
    source_revision_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str
