"""Assemble pinned Ready audio into one durable WAV per Jobs UUID."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import wave
from collections.abc import AsyncIterator
from contextlib import ExitStack, asynccontextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, TypeGuard, get_args
from uuid import uuid4

from filelock import FileLock, Timeout
from loguru import logger

from tldw_Server_API.app.core import get_storage_service
from tldw_Server_API.app.core.Audio_Studio.artifact_read_guard import audio_studio_artifact_read_lock
from tldw_Server_API.app.core.Audio_Studio.artifact_storage import (
    AudioStudioArtifactPathError,
    resolve_owned_audio_studio_artifact_path,
)
from tldw_Server_API.app.core.Audio_Studio.contracts import ReadyAudioProvenance
from tldw_Server_API.app.core.Audio_Studio.section_audio_storage import (
    SECTION_AUDIO_ARTIFACT_TYPES,
    SECTION_AUDIO_WAV_MIMES,
    ReadyExportPaths,
    _publish_file,
    ready_export_paths,
    reserve_ready_export_bytes,
    run_ready_export_file_io,
    settle_ready_export_attempt,
    try_settle_ready_export_attempt,
)
from tldw_Server_API.app.core.Audio_Studio.section_wav import UnsupportedSectionWav, inspect_float_wav_frames
from tldw_Server_API.app.core.AuthNZ.exceptions import QuotaExceededError, StorageError
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.Collections_DB import (
    AudioStudioArtifactRow,
    AudioStudioReadyExportAttemptRow,
    CollectionsDatabase,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.exceptions import StoragePathValidationError
from tldw_Server_API.app.core.TTS.audio_converter import AudioConversionError, AudioConversionLimitError, AudioConverter

if TYPE_CHECKING:
    from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService

READY_EXPORT_FAILURE_CODE = "audio_studio_ready_export_failed"
_SAMPLE_RATE = 48_000
_CHANNELS = 2
_SAMPLE_WIDTH = 2
_FRAME_BYTES = _CHANNELS * _SAMPLE_WIDTH
_BLOCK_BYTES = 1024 * 1024
_RIFF_LIMIT = 2**32 - 1
_ID = re.compile(r"[A-Za-z0-9_-]{1,120}")
_SHA256 = re.compile(r"[a-f0-9]{64}")
_INPUT_TYPES = {"generated_audio", "section_audio_mix"}
_REVIEWED_PROVENANCE = get_args(ReadyAudioProvenance)
_ATTEMPT_LIFETIME = timedelta(hours=24)


class _ReadyExportError(ValueError):
    """A stable, owner-visible failure for a captured section or the export."""

    def __init__(self, reason: str, section_id: str | None = None) -> None:
        super().__init__(reason)
        self.section_id = section_id


@dataclass(frozen=True)
class _Part:
    path: Path
    section_id: str
    frames: int
    encoding: Literal["wav", "resample", "pcm"]


def _riff_size(frames: int) -> int:
    """Return the complete WAV reservation, checking the 32-bit RIFF field first."""
    riff_size = 36 + _FRAME_BYTES * frames
    if frames < 1 or riff_size > _RIFF_LIMIT:
        raise _ReadyExportError("riff_limit")
    return riff_size + 8


def _is_id(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def _is_hash(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _read_pins(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate captured section IDs and retain only the approved ordered provenance."""
    rows = payload.get("sections")
    if not isinstance(rows, list) or not rows:
        raise _ReadyExportError("invalid_payload")
    seen = set()
    pins = []
    for row in rows:
        if not isinstance(row, dict):
            raise _ReadyExportError("invalid_payload")
        section_id = row.get("section_id")
        artifact_type = row.get("artifact_type")
        revision_id = row.get("source_revision_id")
        audio_state_version = row.get("audio_state_version")
        edit_id = row.get("edit_id")
        if (
            not _is_id(section_id)
            or section_id in seen
            or not _is_id(row.get("artifact_id"))
            or not _is_hash(row.get("content_hash"))
            or not isinstance(artifact_type, str)
            or artifact_type not in _INPUT_TYPES
            or (revision_id is not None and not _is_id(revision_id))
            or not isinstance(row.get("title"), str)
            or type(audio_state_version) is not int
            or audio_state_version < 1
            or (edit_id is not None and not _is_id(edit_id))
            or row.get("provenance") not in _REVIEWED_PROVENANCE
        ):
            raise _ReadyExportError("invalid_payload")
        seen.add(section_id)
        pins.append({key: row.get(key) for key in (
            "section_id", "title", "artifact_id", "artifact_type", "source_revision_id", "content_hash",
            "audio_state_version", "edit_id", "provenance",
        )})
    return pins


def _resolve_pinned_artifact(
    db: CollectionsDatabase, project_row_id: int, pin: dict[str, Any],
) -> AudioStudioArtifactRow:
    section_id = pin["section_id"]
    rows = db.list_audio_studio_artifacts(project_row_id=project_row_id, artifact_id=pin["artifact_id"], limit=1)
    if not rows:
        raise _ReadyExportError("source_missing", section_id)
    artifact = rows[0]
    if (
        artifact.artifact_type != pin["artifact_type"]
        or artifact.archived_at is not None
        or artifact.source_resource_kind != "section"
        or artifact.source_resource_id != section_id
        or artifact.source_revision_id != pin["source_revision_id"]
        or (artifact.content_hash or "").lower() != pin["content_hash"]
        or (artifact.mime_type or "").partition(";")[0].strip().lower() not in SECTION_AUDIO_WAV_MIMES
        or type(artifact.size_bytes) is not int
        or not 44 <= artifact.size_bytes <= _RIFF_LIMIT + 8
    ):
        raise _ReadyExportError("source_changed", section_id)
    return artifact


def _bounded_hash(source: BinaryIO, size: int, *, copy_to: BinaryIO | None = None) -> str | None:
    digest = hashlib.sha256()
    remaining = size
    while remaining:
        chunk = source.read(min(remaining, _BLOCK_BYTES))
        if not chunk:
            return None
        digest.update(chunk)
        if copy_to is not None:
            copy_to.write(chunk)
        remaining -= len(chunk)
    return None if source.read(1) else digest.hexdigest()


def _copy_verified_source(
    db: CollectionsDatabase, artifact: AudioStudioArtifactRow, output: Path,
) -> _Part:
    if artifact.artifact_type not in SECTION_AUDIO_ARTIFACT_TYPES:
        return _copy_pinned_wav(db, artifact, output)

    root = DatabasePaths.resolve_audio_studio_section_audio_dir(db.user_id)
    allocation = (artifact.storage_path or "").removesuffix(".wav")
    with ExitStack() as stack:
        try:
            stack.enter_context(audio_studio_artifact_read_lock(root, allocation))
        except (BlockingIOError, ValueError) as exc:
            raise _ReadyExportError("source_changed", artifact.source_resource_id) from exc
        rows = db.list_audio_studio_artifacts(
            project_row_id=artifact.project_row_id, artifact_id=artifact.artifact_id, limit=1,
        )
        if not rows:
            raise _ReadyExportError("source_missing", artifact.source_resource_id)
        return _copy_pinned_wav(db, artifact, output)


def _pinned_size(artifact: AudioStudioArtifactRow) -> int:
    if artifact.size_bytes is None:
        raise _ReadyExportError("source_changed", artifact.source_resource_id)
    return artifact.size_bytes


def _copy_pinned_wav(db: CollectionsDatabase, artifact: AudioStudioArtifactRow, output: Path) -> _Part:
    section_id = artifact.source_resource_id
    if section_id is None:
        raise _ReadyExportError("source_changed")
    size = _pinned_size(artifact)
    try:
        source = resolve_owned_audio_studio_artifact_path(collections_db=db, user_id=db.user_id, artifact=artifact)
        handle = source.open("rb")
    except AudioStudioArtifactPathError as exc:
        reason = "source_missing" if exc.status_code == 404 else "source_changed"
        raise _ReadyExportError(reason, section_id) from exc
    except FileNotFoundError as exc:
        raise _ReadyExportError("source_missing", section_id) from exc

    # Decode the very bytes that passed the pin check, even if the source path is replaced.
    with handle, output.open("xb") as snapshot:
        if _bounded_hash(handle, size, copy_to=snapshot) != artifact.content_hash.lower():
            raise _ReadyExportError("source_changed", section_id)

    try:
        with wave.open(str(output), "rb") as wav:
            rate, channels, width, frames = wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()
            if rate < 1 or not 0 < frames * channels * width <= size - 44:
                raise _ReadyExportError("invalid_wav", section_id)
            # wave floors the declared count to whole frames. Check for a partial final frame.
            wav.setpos(frames - 1)
            if len(wav.readframes(2)) != channels * width:
                raise _ReadyExportError("invalid_wav", section_id)
    except (EOFError, wave.Error) as exc:
        if artifact.artifact_type != "generated_audio":
            raise _ReadyExportError("invalid_wav", section_id) from exc
        try:
            rate, frames = inspect_float_wav_frames(output)
        except UnsupportedSectionWav as invalid_float:
            raise _ReadyExportError("invalid_wav", section_id) from invalid_float
    else:
        if (rate, channels, width) == (_SAMPLE_RATE, _CHANNELS, _SAMPLE_WIDTH):
            return _Part(output, section_id, frames, "wav")
        if artifact.artifact_type != "generated_audio":
            raise _ReadyExportError("invalid_wav", section_id)
    max_frames = (frames * _SAMPLE_RATE + rate - 1) // rate
    return _Part(output, section_id, max_frames, "resample")


async def _convert_part(part: _Part) -> _Part:
    limit = part.frames * _FRAME_BYTES
    raw = part.path.with_suffix(".pcm")
    try:
        written = await AudioConverter.convert_to_bounded_pcm16(
            part.path, raw, sample_rate=_SAMPLE_RATE, channels=_CHANNELS, max_output_bytes=limit,
        )
    except AudioConversionLimitError as exc:
        raise _ReadyExportError("conversion_limit", part.section_id) from exc
    except AudioConversionError as exc:
        raise _ReadyExportError("conversion_failed", part.section_id) from exc
    if written > limit:
        raise _ReadyExportError("conversion_limit", part.section_id)
    if written < _FRAME_BYTES or written % _FRAME_BYTES:
        raise _ReadyExportError("conversion_failed", part.section_id)
    return replace(part, path=raw, frames=written // _FRAME_BYTES, encoding="pcm")


def _append_frames(writer: wave.Wave_write, part: _Part) -> int:
    """Copy one verified section in bounded blocks and count the frames written."""
    remaining = part.frames
    with part.path.open("rb") as source:
        if part.encoding == "pcm":
            if os.fstat(source.fileno()).st_size != part.frames * _FRAME_BYTES:
                raise _ReadyExportError("conversion_failed", part.section_id)
            while remaining:
                block = source.read(min(remaining * _FRAME_BYTES, _BLOCK_BYTES))
                if not block or len(block) % _FRAME_BYTES:
                    raise _ReadyExportError("conversion_failed", part.section_id)
                writer.writeframesraw(block)
                remaining -= len(block) // _FRAME_BYTES
        else:
            with wave.open(source, "rb") as reader:
                while remaining:
                    block = reader.readframes(min(remaining, _BLOCK_BYTES // _FRAME_BYTES))
                    if not block or len(block) % _FRAME_BYTES:
                        raise _ReadyExportError("invalid_wav", part.section_id)
                    writer.writeframesraw(block)
                    remaining -= len(block) // _FRAME_BYTES
    return part.frames - remaining


def _join_ready_wav(paths: ReadyExportPaths, parts: list[_Part], frames: int, byte_length: int) -> str:
    """Write the reserved RIFF file, then fsync it before making the path publishable."""
    temp = paths.scratch / "output.wav"
    with temp.open("x+b") as output:
        with wave.open(output, "wb") as wav:
            wav.setparams((_CHANNELS, _SAMPLE_WIDTH, _SAMPLE_RATE, frames, "NONE", "not compressed"))
            written_frames = sum(_append_frames(wav, part) for part in parts)
        if written_frames != frames or output.tell() != byte_length:
            raise StorageError("ready_export_output_length_changed")
        output.flush()
        os.fsync(output.fileno())
        output.seek(0)
        digest = _bounded_hash(output, byte_length)
        if digest is None:
            raise StorageError("ready_export_output_length_changed")
    _publish_file(temp, paths.output)
    return digest


async def _assemble_attempt(
    db: CollectionsDatabase,
    attempt: AudioStudioReadyExportAttemptRow,
    paths: ReadyExportPaths,
    quota: StorageQuotaService,
    revision_id: str,
    review_id: str,
    pins: list[dict[str, Any]],
    inputs: list[AudioStudioArtifactRow],
) -> AudioStudioArtifactRow:
    await reserve_ready_export_bytes(quota, attempt, "input", sum(_pinned_size(artifact) for artifact in inputs))
    paths.scratch.mkdir(mode=0o700)
    parts = [
        await run_ready_export_file_io(_copy_verified_source, db, artifact, paths.scratch / f"source-{index}.wav")
        for index, artifact in enumerate(inputs)
    ]
    _riff_size(sum(part.frames for part in parts))
    conversion_bytes = sum(part.frames * _FRAME_BYTES for part in parts if part.encoding == "resample")
    if conversion_bytes:
        await reserve_ready_export_bytes(quota, attempt, "pcm", conversion_bytes)
        parts = [await _convert_part(part) if part.encoding == "resample" else part for part in parts]
    frames = sum(part.frames for part in parts)
    byte_length = _riff_size(frames)
    await reserve_ready_export_bytes(quota, attempt, "output", byte_length)
    digest = await run_ready_export_file_io(_join_ready_wav, paths, parts, frames, byte_length)
    metadata = {
        "job_id": attempt.job_uuid,
        "review_id": review_id,
        "sections": pins,
        "frames": frames,
        "channels": _CHANNELS,
        "sample_rate_hz": _SAMPLE_RATE,
        "sample_width_bytes": _SAMPLE_WIDTH,
    }
    try:
        return db.publish_audio_studio_ready_export(
            attempt=attempt, target_revision_id=revision_id, review_id=review_id, size_bytes=byte_length,
            content_hash=digest, metadata_json=json.dumps(metadata, sort_keys=True),
        )
    except ValueError as exc:
        if str(exc) == "ready_export_attempt_inactive":
            raise StorageError("ready_export_attempt_inactive") from exc
        if str(exc) == "ready_export_artifact_changed":
            raise _ReadyExportError("artifact_unavailable") from exc
        raise


def _completed(artifact: AudioStudioArtifactRow) -> dict[str, Any]:
    return {
        "status": "completed", "artifact_id": artifact.artifact_id, "mime_type": artifact.mime_type,
        "size_bytes": artifact.size_bytes, "content_hash": artifact.content_hash,
    }


def _check_previous_output(db: CollectionsDatabase, artifact: AudioStudioArtifactRow) -> None:
    try:
        root = DatabasePaths.resolve_audio_studio_section_audio_dir(db.user_id)
        allocation = (artifact.storage_path or "").removesuffix(".wav")
        with audio_studio_artifact_read_lock(root, allocation):
            rows = db.list_audio_studio_artifacts(
                project_row_id=artifact.project_row_id, artifact_id=artifact.artifact_id, limit=1,
            )
            if not rows:
                raise _ReadyExportError("artifact_unavailable")
            path = resolve_owned_audio_studio_artifact_path(collections_db=db, user_id=db.user_id, artifact=artifact)
            size = artifact.size_bytes
            if type(size) is not int or not 44 <= size <= _RIFF_LIMIT + 8 or path.stat().st_size != size:
                raise _ReadyExportError("artifact_unavailable")
            with path.open("rb") as source:
                if _bounded_hash(source, size) != artifact.content_hash.lower():
                    raise _ReadyExportError("artifact_unavailable")
    except (FileNotFoundError, BlockingIOError, ValueError) as exc:
        raise _ReadyExportError("artifact_unavailable") from exc


@asynccontextmanager
async def _ready_export_job_lock(root: Path, job_uuid: str) -> AsyncIterator[None]:
    """Wait for an earlier worker without blocking the current Jobs heartbeat."""
    job_key = hashlib.sha256(job_uuid.encode("ascii")).hexdigest()
    lock = FileLock(root / f"ready-job-{job_key}.lock", timeout=0)
    async with asyncio.timeout(_ATTEMPT_LIFETIME.total_seconds()):
        while True:
            try:
                lock.acquire()
                break
            except Timeout:
                await asyncio.sleep(0.2)
    try:
        yield
    finally:
        lock.release()


async def _run_ready_export(
    payload: dict[str, Any], job_uuid: str, db: CollectionsDatabase, owner: int, root: Path,
) -> dict[str, Any]:
    project_id, revision_id, review_id = payload.get("project_id"), payload.get("target_revision_id"), payload.get("review_id")
    if (
        not _is_id(project_id) or not _is_id(revision_id) or not _is_hash(review_id)
        or payload.get("target_resource_kind") != "project" or payload.get("target_resource_id") != project_id
    ):
        raise _ReadyExportError("invalid_payload")

    project = db.get_audio_studio_project_by_project_id(project_id, include_archived=True)
    try:
        previous = db.get_audio_studio_ready_export_result(project_row_id=project.id, job_uuid=job_uuid, review_id=review_id)
    except KeyError as exc:
        raise _ReadyExportError("artifact_unavailable") from exc
    except ValueError as exc:
        if str(exc) == "ready_export_artifact_changed":
            raise _ReadyExportError("artifact_unavailable") from exc
        raise
    if previous is not None:
        await run_ready_export_file_io(_check_previous_output, db, previous)
        return _completed(previous)
    if project.archived_at is not None:
        raise _ReadyExportError("project_unavailable")

    pins = _read_pins(payload)
    user = await (await AuthnzUsersRepo.from_pool()).get_user_by_id(owner)
    if not user or not user.get("uuid"):
        raise _ReadyExportError("project_unavailable")
    quota = await get_storage_service()
    # A previous process may have died while its scratch files still counted against quota.
    for abandoned in db.list_unpublished_audio_studio_ready_export_attempts(project_row_id=project.id, job_uuid=job_uuid):
        if not await try_settle_ready_export_attempt(db, root, abandoned, quota):
            raise StorageError("ready_export_attempt_cleanup_pending")
    inputs = [_resolve_pinned_artifact(db, project.id, pin) for pin in pins]
    paths = ready_export_paths(root, uuid4().hex)
    with FileLock(paths.lock, timeout=0):
        attempt = db.begin_audio_studio_ready_export_attempt(
            project_row_id=project.id, attempt_id=paths.output.stem, user_uuid=str(user["uuid"]), job_uuid=job_uuid,
            expires_at=(datetime.now(UTC) + _ATTEMPT_LIFETIME).isoformat(),
        )
        try:
            artifact = await _assemble_attempt(db, attempt, paths, quota, revision_id, review_id, pins, inputs)
            if artifact.artifact_id != f"art_{attempt.attempt_id}":
                await run_ready_export_file_io(_check_previous_output, db, artifact)
            return _completed(artifact)
        finally:
            await settle_ready_export_attempt(db, attempt, paths, quota)


async def run_ready_export(job: dict[str, Any], *, collections_db: CollectionsDatabase) -> dict[str, Any]:
    """Run the admitted snapshot without revisiting current Ready selections or section order."""
    try:
        owner = str(job.get("owner_user_id") or "")
        if owner != str(collections_db.user_id) or not re.fullmatch(r"[1-9][0-9]{0,18}", owner):
            raise _ReadyExportError("project_unavailable")
        job_uuid, payload = job.get("uuid"), job.get("payload")
        if not _is_id(job_uuid) or not isinstance(payload, dict):
            raise _ReadyExportError("invalid_payload")
        user_id = int(owner)
        with scoped_context(user_id=user_id):
            root = DatabasePaths.resolve_audio_studio_section_audio_dir(user_id)
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            # Check the receipt before reserving bytes, after any prior attempt has settled.
            async with _ready_export_job_lock(root, job_uuid):
                return await _run_ready_export(payload, job_uuid, collections_db, user_id, root)
    except _ReadyExportError as exc:
        failure = {"status": "failed", "reason": str(exc)}
        if exc.section_id is not None:
            failure["section_id"] = exc.section_id
        return failure
    except KeyError:
        return {"status": "failed", "reason": "project_unavailable"}
    except QuotaExceededError:
        return {"status": "failed", "reason": "quota_exceeded"}
    except (DatabaseError, StorageError, OSError, Timeout, StoragePathValidationError) as exc:
        logger.warning("Ready export attempt failed at the storage boundary ({})", type(exc).__name__)
        return {"status": "failed", "reason": "storage_error", "retryable": True}
