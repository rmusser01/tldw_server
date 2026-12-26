"""Ready selection, consistent export review, and durable Jobs admission."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any, TypeGuard, get_args

from tldw_Server_API.app.core.Audio_Studio.contracts import (
    ChangeSectionReady,
    ReadyAudioArtifactType,
    ReadyAudioProvenance,
    ReadyExportCreate,
    ReadyExportReview,
    ReadyExportSection,
    SectionReady,
)
from tldw_Server_API.app.core.Audio_Studio.jobs import AUDIO_STUDIO_DOMAIN, AUDIO_STUDIO_QUEUE, JOB_TYPE_READY_EXPORT
from tldw_Server_API.app.core.Audio_Studio.section_audio_storage import SectionAudioScope, section_editor_enabled
from tldw_Server_API.app.core.DB_Management.Collections_DB import (
    AudioStudioProjectRow,
    AudioStudioReadySection,
    CollectionsDatabase,
)
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Utils.jobs_operation_contracts import (
    CreateJobCommand,
    IdempotentOperationCommand,
    IdempotentOperationUnavailableError,
)


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
    ).hexdigest()


def change_section_ready(scope: SectionAudioScope, request: ChangeSectionReady) -> SectionReady:
    """Commit or replay the owner's explicit section selection."""
    return SectionReady.model_validate(scope.db.change_audio_studio_section_ready(
        project_row_id=scope.project_row_id,
        section_id=scope.section_id,
        expected_version=request.expected_audio_state_version,
        artifact_id=request.artifact_id,
        request_key=request.request_key,
        request_hash=_digest(request.model_dump(mode="json")),
        allow_new_project=section_editor_enabled(),
    ))


def _object(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _settings(raw: str) -> dict[str, Any]:
    value = _object(raw)
    if "settings" in value:
        value = value["settings"]
    return value if isinstance(value, dict) else {}


def _provenance(project_settings: dict[str, Any], row: AudioStudioReadySection) -> ReadyAudioProvenance | None:
    artifact = row.ready
    if artifact is None:
        return None
    if artifact.artifact_type == "section_audio_mix":
        return "current_mix" if artifact.source_revision_id == row.head.edit_revision_id else "earlier_mix"

    generated = _object(artifact.metadata_json)
    speech = project_settings.get("speech")
    speech = speech if isinstance(speech, dict) else {}
    text_hash = hashlib.sha256((row.section.body_text or "").encode("utf-8")).hexdigest()
    if isinstance(generated.get("source_text_hash"), str) and generated["source_text_hash"] != text_hash:
        return "older_take"

    current = (
        text_hash, speech.get("model"), _settings(row.section.settings_json).get("voice") or speech.get("voice"),
        speech.get("provider_hint"),
    )
    original = tuple(generated.get(key) for key in ("source_text_hash", "model", "voice", "source_provider_hint"))
    if any(isinstance(old, str) and old and isinstance(new, str) and new and old != new for old, new in zip(original, current)):
        return "older_take"
    if not all(isinstance(value, str) and value for value in (*current, *original)):
        return "unverified_take"
    return "current_take"


def _is_ready_artifact_type(value: str) -> TypeGuard[ReadyAudioArtifactType]:
    return value in get_args(ReadyAudioArtifactType)


def build_ready_export_review(
    collections_db: CollectionsDatabase,
    project_row_id: int,
    omitted_section_ids: list[str],
) -> ReadyExportReview:
    """Project the review from one ordered snapshot without reading audio files."""
    project, rows = collections_db.get_audio_studio_ready_snapshot(
        project_row_id,
        allow_new_project=section_editor_enabled(),
    )
    omitted = set(omitted_section_ids)
    if omitted - {row.section.section_id for row in rows}:
        raise ValueError("ready_export_unknown_omission")
    if not project.current_revision_id:
        raise ValueError("ready_export_project_revision_missing")

    settings = _settings(project.settings_json)
    sections = []
    included_inputs = []
    for row in rows:
        artifact = row.ready
        artifact_type = artifact.artifact_type if artifact else None
        if artifact_type is not None and not _is_ready_artifact_type(artifact_type):
            raise ValueError("invalid_ready_artifact_type")
        section = ReadyExportSection(
            section_id=row.section.section_id,
            title=row.section.title or row.section.section_id,
            included=row.section.section_id not in omitted,
            audio_state_version=row.head.audio_state_version,
            edit_id=row.head.edit_revision_id,
            ready_artifact_id=row.head.ready_artifact_id,
            artifact_type=artifact_type,
            content_hash=artifact.content_hash.lower() if artifact else None,
            source_revision_id=artifact.source_revision_id if artifact else None,
            provenance=_provenance(settings, row),
            eligible=artifact is not None,
        )
        sections.append(section)
        if section.included:
            # A reorder can rewrite every section revision. Compare the included
            # content in playback order, independent of absolute positions.
            included_inputs.append(
                {
                    "audio": section.model_dump(mode="json"),
                    "body_text": row.section.body_text,
                    "speaker_id": row.section.speaker_id,
                    "settings": _settings(row.section.settings_json),
                }
            )
    review_id = _digest(
        {
            "project_id": project.project_id,
            "workflow": project.workflow,
            "title": project.title,
            "settings": _settings(project.settings_json),
            "omitted_section_ids": sorted(omitted),
            "sections": included_inputs,
        }
    )
    return ReadyExportReview(
        project_id=project.project_id,
        project_revision_id=project.current_revision_id,
        review_id=review_id,
        sections=sections,
        can_queue=bool(included_inputs) and all(section.eligible for section in sections if section.included),
    )


def get_ready_export_job(
    job_manager: JobManager, project: AudioStudioProjectRow, job_id: str,
) -> dict[str, Any] | None:
    """Resolve an exact owned Ready Job from active or archived storage."""
    job = job_manager.get_job_or_archived_by_uuid(
        job_id, domain=AUDIO_STUDIO_DOMAIN, owner_user_id=project.user_id,
    )
    if (
        job is None or job.get("job_type") != JOB_TYPE_READY_EXPORT
        or not isinstance(job.get("payload"), dict) or job["payload"].get("project_id") != project.project_id
    ):
        return None
    return job


def enqueue_ready_export(
    job_manager: JobManager, collections_db: CollectionsDatabase, project: AudioStudioProjectRow,
    request: ReadyExportCreate,
) -> dict[str, Any]:
    """Replay first, or admit the exact included rows approved by the owner."""
    scope = f"audio-studio:{project.project_id}"
    command = IdempotentOperationCommand(
        job=CreateJobCommand(
            domain=AUDIO_STUDIO_DOMAIN, queue=AUDIO_STUDIO_QUEUE, job_type=JOB_TYPE_READY_EXPORT,
            payload=None, owner_user_id=project.user_id, batch_group=scope, priority=5,
        ),
        key_digest=_digest([project.project_id, request.idempotency_key]),
        request_fingerprint=_digest([request.review_id, request.omitted_section_ids]),
        operation_scope=scope,
        receipt_expires_at=datetime.now(UTC) + timedelta(days=31),
        require_exact_payload=True,
    )
    admission = job_manager.replay_idempotent_operation(command)
    if admission is None:
        try:
            review = build_ready_export_review(collections_db, project.id, request.omitted_section_ids)
            if review.review_id != request.review_id:
                raise ValueError("ready_export_stale_review")
            if not review.can_queue:
                raise ValueError("ready_export_incomplete")
        except (KeyError, ValueError):
            # An identical submit may have committed while the latest review was changing.
            admission = job_manager.replay_idempotent_operation(command)
            if admission is None:
                raise
        else:
            job = replace(command.job, payload={
                "project_id": project.project_id,
                "target_resource_kind": "project",
                "target_resource_id": project.project_id,
                "target_revision_id": review.project_revision_id,
                "review_id": review.review_id,
                "sections": [
                    {
                        "section_id": section.section_id, "title": section.title,
                        "artifact_id": section.ready_artifact_id, "artifact_type": section.artifact_type,
                        "content_hash": section.content_hash, "source_revision_id": section.source_revision_id,
                        "audio_state_version": section.audio_state_version, "edit_id": section.edit_id,
                        "provenance": section.provenance,
                    }
                    for section in review.sections if section.included
                ],
            })
            admission = job_manager.admit_idempotent_operation(replace(command, job=job))
    authoritative = get_ready_export_job(job_manager, project, str(admission.job.get("uuid") or ""))
    if authoritative is None:
        raise IdempotentOperationUnavailableError("Ready export receipt did not resolve to an owned Job")
    return authoritative
