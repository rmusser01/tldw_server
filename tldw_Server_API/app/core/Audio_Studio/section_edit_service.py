"""Coordinate section audio manifests with scoped Collections transactions."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any
from uuid import uuid4

from tldw_Server_API.app.core.Audio_Studio.contracts import (
    AudioStudioArtifactResponse,
    PublishSectionMix,
    SavedSectionEdit,
    SaveSectionEdit,
    SectionAudioReceipt,
    SectionAudioReceiptOperation,
    SectionEditorRead,
)
from tldw_Server_API.app.core.Audio_Studio.section_audio_storage import SectionAudioScope
from tldw_Server_API.app.core.Audio_Studio.section_editor import (
    SectionAudioSource,
    SectionEditManifest,
    WavInfo,
    validate_section_manifest,
)
from tldw_Server_API.app.core.DB_Management.Collections_DB import (
    AudioStudioArtifactRow,
    AudioStudioSectionStageRow,
    require_audio_studio_section_source,
)

ArtifactWavInfo = Callable[[AudioStudioArtifactRow], WavInfo]


def _request_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_section_editor(
    scope: SectionAudioScope,
    operation: SectionAudioReceiptOperation | None = None,
    request_key: str | None = None,
) -> SectionEditorRead:
    """Read the owned arrangement and original receipt without opening media."""
    saved = scope.db.read_audio_studio_section_edit(scope.project_row_id, scope.section_id, operation, request_key)
    head = saved.section.head
    manifest = None
    sources = {}
    if saved.revision is not None:
        payload = json.loads(saved.revision.payload_json)
        manifest = SectionEditManifest.model_validate(payload["manifest"])
        if any(clip.source.artifact_id is None for clip in manifest.clips):
            raise ValueError("section_audio_invalid_saved_reference")
        sources = {key: WavInfo.model_validate(info) for key, info in payload["sources"].items()}
    receipt = None
    if saved.receipt is not None and operation is not None and request_key is not None:
        receipt = SectionAudioReceipt(
            operation=operation, request_key=request_key, result=json.loads(saved.receipt.response_json)
        )
    return SectionEditorRead(
        audio_state_version=head.audio_state_version,
        edit_id=head.edit_revision_id,
        ready_artifact_id=head.ready_artifact_id,
        manifest=manifest,
        sources=sources,
        receipt=receipt,
    )


def save_section_edit(
    scope: SectionAudioScope,
    request: SaveSectionEdit,
    read_wav_info: ArtifactWavInfo,
) -> SavedSectionEdit:
    """Resolve submitted audio references before saving a canonical artifact-only manifest."""
    request_hash = _request_hash(request.model_dump(mode="json"))
    saved = scope.db.read_audio_studio_section_edit(
        scope.project_row_id,
        scope.section_id,
        "save_edit",
        request.request_key,
    )
    if saved.receipt is not None:
        if saved.receipt.request_hash != request_hash:
            raise ValueError("audio_studio_idempotency_conflict")
        return SavedSectionEdit.model_validate_json(saved.receipt.response_json)
    if saved.section.project.archived_at is not None:
        raise KeyError("audio_studio_project_not_found")
    if saved.section.head.audio_state_version != request.expected_audio_state_version:
        raise ValueError("section_audio_stale_version")

    refs = {clip.source for clip in request.manifest.clips}
    # Walk the immutable stage lineage to include any original artifact pins.
    existing_ids = {ref.artifact_id for ref in refs if ref.artifact_id is not None}
    pending_ids = [ref.stage_id for ref in refs if ref.stage_id is not None]
    seen_stages: set[str] = set()
    while pending_ids:
        stage_id = pending_ids.pop()
        if stage_id in seen_stages:
            continue
        seen_stages.add(stage_id)
        if len(seen_stages) > 128:
            raise ValueError("section_audio_source_lineage_limit")
        stage = scope.db.get_audio_studio_section_stage(scope.project_row_id, scope.section_id, stage_id)
        if stage.state == "promoted" or stage.derived_from_json is None:
            continue
        original = SectionAudioSource.model_validate_json(stage.derived_from_json)
        if original.artifact_id is not None:
            existing_ids.add(original.artifact_id)
        elif original.stage_id is not None:
            pending_ids.append(original.stage_id)

    existing = scope.db.get_audio_studio_section_artifacts(
        scope.project_row_id,
        scope.section_id,
        existing_ids,
    )
    existing_info = {}
    for key, artifact in existing.items():
        require_audio_studio_section_source(artifact, scope.section_id)
        existing_info[key] = read_wav_info(artifact)

    def prepare(
        stage: Callable[[str], AudioStudioSectionStageRow],
        source: Callable[[str], AudioStudioArtifactRow],
        promote: Callable[[str, str | None], AudioStudioArtifactRow],
        now: str,
    ) -> tuple[dict[str, Any], dict[str, str], dict[str, Any], int]:
        details: dict[SectionAudioSource, WavInfo] = {}
        resolved: dict[SectionAudioSource, AudioStudioArtifactRow] = {}
        visiting: set[SectionAudioSource] = set()

        def resolve(ref: SectionAudioSource) -> AudioStudioArtifactRow:
            if ref in resolved:
                return resolved[ref]
            if ref in visiting:
                raise ValueError("section_audio_source_lineage_cycle")
            visiting.add(ref)
            if ref.artifact_id is not None:
                artifact = source(ref.artifact_id)
                if artifact != existing.get(ref.artifact_id):
                    raise ValueError("section_audio_artifact_changed")
                info = existing_info[ref.artifact_id]
            else:
                if ref.stage_id is None:
                    raise ValueError("section_audio_invalid_source")
                upload = stage(ref.stage_id)
                if upload.state != "promoted" and (upload.state in {"retired", "expired"} or upload.expires_at <= now):
                    raise ValueError("section_audio_stage_expired")
                if upload.wav_info_json is None:
                    raise ValueError("section_audio_stage_not_uploaded")
                info = WavInfo.model_validate_json(upload.wav_info_json)
                original_id = None
                if upload.state != "promoted" and upload.derived_from_json is not None:
                    original_id = resolve(SectionAudioSource.model_validate_json(upload.derived_from_json)).artifact_id
                artifact = promote(upload.stage_id, original_id)
            visiting.remove(ref)
            details[ref] = info
            resolved[ref] = artifact
            return artifact

        for ref in refs:
            resolve(ref)
        clips = []
        canonical_info = {}
        saved_sources = {}
        for clip in request.manifest.clips:
            artifact = resolved[clip.source]
            ref = SectionAudioSource(artifact_id=artifact.artifact_id)
            clips.append(clip.model_copy(update={"source": ref}))
            canonical_info[ref] = details[clip.source]
            saved_sources[artifact.artifact_id] = details[clip.source].model_dump(mode="json")
        source_hashes = {artifact.artifact_id: artifact.content_hash for artifact in resolved.values()}
        manifest = request.manifest.model_copy(update={"clips": clips})
        frames = validate_section_manifest(manifest, canonical_info)
        return manifest.model_dump(mode="json"), source_hashes, saved_sources, frames

    return SavedSectionEdit.model_validate(
        scope.db.save_audio_studio_section_edit(
            project_row_id=scope.project_row_id,
            section_id=scope.section_id,
            edit_id=f"rev_{uuid4().hex}",
            expected_version=request.expected_audio_state_version,
            request_key=request.request_key,
            request_hash=request_hash,
            prepare_manifest=prepare,
        )
    )


def publish_section_mix(
    scope: SectionAudioScope,
    request: PublishSectionMix,
    format_artifact: Callable[[AudioStudioArtifactRow], AudioStudioArtifactResponse],
) -> AudioStudioArtifactResponse:
    """Publish the upload only if it matches the current saved section edit."""
    return AudioStudioArtifactResponse.model_validate(
        scope.db.publish_audio_studio_section_mix(
            project_row_id=scope.project_row_id,
            section_id=scope.section_id,
            edit_id=request.edit_id,
            stage_id=request.stage_id,
            request_key=request.request_key,
            request_hash=_request_hash(request.model_dump(mode="json")),
            format_artifact=lambda artifact: format_artifact(artifact).model_dump(mode="json"),
        )
    )
