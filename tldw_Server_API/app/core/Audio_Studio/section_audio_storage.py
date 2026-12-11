"""Stage section WAVs under one durable Collections and AuthNZ allocation."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
from collections.abc import AsyncIterable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar
from uuid import uuid4

import anyio
from filelock import FileLock, Timeout
from loguru import logger

from tldw_Server_API.app.core.Audio_Studio.section_editor import MAX_SECTION_SOURCE_BYTES, WavInfo
from tldw_Server_API.app.core.Audio_Studio.section_wav import (
    SectionAudioTooLarge,
    UnsupportedSectionWav,
    inspect_section_wav,
)
from tldw_Server_API.app.core.AuthNZ.exceptions import StorageError
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.Collections_DB import (
    AudioStudioReadyExportAttemptRow,
    AudioStudioSectionStageRow,
    CollectionsDatabase,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import NativeQuotaOwner
from tldw_Server_API.app.core.exceptions import StoragePathValidationError
from tldw_Server_API.app.core.Ingestion_Media_Processing.Upload_Sink import get_default_file_validator
from tldw_Server_API.app.core.Utils.coercion import env_bool
from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService, get_storage_service

if TYPE_CHECKING:
    from tldw_Server_API.app.api.v1.schemas.audio_studio_schemas import StageAudioRequest

SECTION_AUDIO_UPLOAD_SECONDS = 120
_SECTION_AUDIO_STAGE_BUDGET = 256 * 1024 * 1024
READY_EXPORT_ARTIFACT_TYPE = "ready_export_wav"
SECTION_AUDIO_ARTIFACT_TYPES = frozenset({"section_audio_source", "section_audio_mix", READY_EXPORT_ARTIFACT_TYPE})
SECTION_AUDIO_WAV_MIMES = frozenset({"audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"})


def section_editor_enabled() -> bool:
    """Read the default-off editing capability."""
    return env_bool("TLDW_AUDIO_STUDIO_SECTION_EDITOR_ENABLED", default=False)


@dataclass(frozen=True)
class SectionAudioScope:
    """Already owner-authorized project and section."""

    db: CollectionsDatabase
    project_row_id: int
    section_id: str


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _stage_path(root: Path, stage_id: str) -> Path:
    if re.fullmatch(r"[0-9a-f]{32}", stage_id) is None:
        raise KeyError("section_audio_stage_not_found")
    return root / f"{stage_id}.wav"


def _partial_path(path: Path) -> Path:
    return path.with_suffix(".part.wav")


def _quota_owner(stage: AudioStudioSectionStageRow) -> NativeQuotaOwner:
    return NativeQuotaOwner(int(stage.user_id), f"audio-studio:{stage.user_id}", stage.user_uuid)


def _quota_key(stage: AudioStudioSectionStageRow) -> str:
    return "audio-studio-section:" + stage.stage_id


def _read_stage(scope: SectionAudioScope, stage_id: str) -> AudioStudioSectionStageRow:
    stage = scope.db.get_audio_studio_section_stage(scope.project_row_id, scope.section_id, stage_id)
    if stage.state != "promoted" and (stage.expires_at <= _now() or stage.state in {"retired", "expired"}):
        raise ValueError("section_audio_stage_expired")
    return stage


def _check_stage_file(path: Path, stage: AudioStudioSectionStageRow) -> WavInfo:
    validator = get_default_file_validator()
    if not validator.validate_file(
        path,
        original_filename="section.wav",
        media_type_key="audio",
        allowed_extensions_override={".wav"},
        allowed_mimetypes_override=set(SECTION_AUDIO_WAV_MIMES),
        max_size_mb_override=64,
    ):
        raise UnsupportedSectionWav("section_audio_unsupported_wav")
    wav = inspect_section_wav(path)
    if wav.byte_length != stage.byte_length or wav.sha256 != stage.sha256:
        raise ValueError("section_audio_stage_digest_mismatch")
    return wav


async def reserve_section_stage(
    scope: SectionAudioScope,
    request: StageAudioRequest,
    quota: StorageQuotaService,
) -> AudioStudioSectionStageRow:
    """Persist the allocation intent and confirm the original quota charge."""
    if request.byte_length > MAX_SECTION_SOURCE_BYTES:
        raise SectionAudioTooLarge("section_audio_byte_limit")
    user_id = int(scope.db.user_id)
    user = await (await AuthnzUsersRepo.from_pool()).get_user_by_id(user_id)
    if not user or not user.get("uuid"):
        raise KeyError("section_audio_owner_unavailable")
    root = DatabasePaths.resolve_audio_studio_section_audio_dir(user_id)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    now = datetime.now(UTC)
    origin = request.derived_from
    stage = scope.db.begin_audio_studio_section_stage(
        project_row_id=scope.project_row_id,
        section_id=scope.section_id,
        stage_id=uuid4().hex,
        user_uuid=str(user["uuid"]),
        request_key=request.request_key,
        byte_length=request.byte_length,
        sha256=request.sha256,
        derived_from_json=origin.model_dump_json() if origin else None,
        expires_at=(now + timedelta(hours=24)).isoformat(),
        now=now.isoformat(),
        owner_budget=_SECTION_AUDIO_STAGE_BUDGET,
    )
    if stage.state in {"uploaded", "promoted"}:
        return stage
    path = _stage_path(root, stage.stage_id)
    try:
        with FileLock(path.with_suffix(".lock"), timeout=0):
            stage = _read_stage(scope, stage.stage_id)
            if stage.state in {"uploaded", "promoted"}:
                return stage
            allocation = await quota.reserve_native_bytes(_quota_owner(stage), _quota_key(stage), stage.byte_length)
            if allocation.state != "active":
                raise ValueError("section_audio_stage_expired")
            if stage.state == "pending":
                stage = scope.db.advance_audio_studio_section_stage(stage, "reserved")
            if path.is_file():
                # A crash can occur after publishing the verified file and before its row commit.
                info = await anyio.to_thread.run_sync(_check_stage_file, path, stage)
                return scope.db.advance_audio_studio_section_stage(
                    stage, "uploaded", wav_info_json=info.model_dump_json()
                )
            return stage
    except Timeout as exc:
        raise ValueError("section_audio_stage_busy") from exc


async def write_section_stage(
    scope: SectionAudioScope,
    stage_id: str,
    body: AsyncIterable[bytes],
    quota: StorageQuotaService,
) -> AudioStudioSectionStageRow:
    """Stream one reserved upload, verify it, and publish it on the same filesystem."""
    stage = _read_stage(scope, stage_id)
    if stage.state in {"uploaded", "promoted"}:
        return stage
    root = DatabasePaths.resolve_audio_studio_section_audio_dir(stage.user_id)
    path = _stage_path(root, stage.stage_id)
    temp = _partial_path(path)
    try:
        with FileLock(path.with_suffix(".lock"), timeout=0):
            stage = _read_stage(scope, stage_id)
            if stage.state in {"uploaded", "promoted"}:
                return stage
            if stage.state != "reserved":
                raise ValueError("section_audio_stage_unreserved")
            snapshot = scope.db.get_audio_studio_section_audio_snapshot(scope.project_row_id, scope.section_id)
            if snapshot.project.archived_at is not None:
                raise KeyError("audio_studio_project_not_found")
            allocation = await quota.resolve_native_reservation(_quota_owner(stage), _quota_key(stage))
            if allocation is None or allocation.state != "active" or allocation.size_bytes != stage.byte_length:
                raise ValueError("section_audio_stage_unreserved")
            if path.is_file():
                wav = await anyio.to_thread.run_sync(_check_stage_file, path, stage)
                return scope.db.advance_audio_studio_section_stage(
                    stage, "uploaded", wav_info_json=wav.model_dump_json()
                )
            temp.unlink(missing_ok=True)
            try:
                with anyio.fail_after(SECTION_AUDIO_UPLOAD_SECONDS):
                    await _write_body(temp, stage.byte_length, body)
                    wav = await anyio.to_thread.run_sync(_check_stage_file, temp, stage)
                    _read_stage(scope, stage_id)
                    await anyio.to_thread.run_sync(_publish_file, temp, path)
                    return scope.db.advance_audio_studio_section_stage(
                        stage,
                        "uploaded",
                        wav_info_json=wav.model_dump_json(),
                    )
            finally:
                try:
                    temp.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("Section audio upload temporary file cleanup failed ({})", type(exc).__name__)
    except Timeout as exc:
        raise ValueError("section_audio_stage_busy") from exc


async def _write_body(path: Path, byte_length: int, body: AsyncIterable[bytes]) -> None:
    written = 0
    async with await anyio.open_file(path, "xb") as handle:
        async for chunk in body:
            if written + len(chunk) > byte_length:
                raise SectionAudioTooLarge("section_audio_byte_limit")
            await handle.write(chunk)
            written += len(chunk)
        if written != byte_length:
            raise ValueError("section_audio_stage_length_mismatch")
        await handle.flush()
        await anyio.to_thread.run_sync(os.fsync, handle.wrapped.fileno())


def _publish_file(temp: Path, final: Path) -> None:
    os.replace(temp, final)
    _sync_parent_directory(final.parent)


def _sync_parent_directory(path: Path) -> None:
    if hasattr(os, "O_DIRECTORY"):
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


async def sweep_expired_section_audio(
    db: CollectionsDatabase,
    now: datetime,
    quota: StorageQuotaService,
) -> int:
    """Drain one owner's expired stage page while retaining charges on unlink errors."""
    root = DatabasePaths.resolve_audio_studio_section_audio_dir(db.user_id)
    cutoff = now.astimezone(UTC).isoformat()
    reclaimed = 0
    for candidate in db.list_expired_audio_studio_section_stages(cutoff):
        path = _stage_path(root, candidate.stage_id)
        try:
            # A missing directory means no application writers are holding a lock there.
            lock = FileLock(path.with_suffix(".lock"), timeout=0)
            if not root.exists():
                root.mkdir(mode=0o700, parents=True, exist_ok=True)
            with lock:
                retired = db.retire_audio_studio_section_stage(candidate, cutoff)
                if retired is None:
                    continue
                _partial_path(path).unlink(missing_ok=True)
                path.unlink(missing_ok=True)
                _sync_parent_directory(root)
                await quota.release_native_bytes(_quota_owner(retired), _quota_key(retired))
                db.advance_audio_studio_section_stage(retired, "expired")
                reclaimed += 1
        except Timeout:
            continue
        except (OSError, StoragePathValidationError) as exc:
            logger.warning("Section audio expiry could not remove stage files ({})", type(exc).__name__)
        except (StorageError, DatabaseError) as exc:
            logger.warning("Section audio expiry could not settle a reservation ({})", type(exc).__name__)
    return reclaimed + await _sweep_ready_export_attempts(db, root, cutoff, quota)


@dataclass(frozen=True)
class ReadyExportPaths:
    """Private output and scratch paths guarded by a single attempt lock."""

    output: Path
    scratch: Path
    lock: Path


def ready_export_paths(root: Path, attempt_id: str) -> ReadyExportPaths:
    """Reuse the owner section-audio path and file naming contract."""
    output = _stage_path(root, attempt_id)
    return ReadyExportPaths(output, output.with_suffix(".ready"), output.with_suffix(".ready.lock"))


_FileResult = TypeVar("_FileResult")


async def run_ready_export_file_io(operation: Callable[..., _FileResult], *args: object) -> _FileResult:
    """Wait for active disk I/O before releasing the attempt guard on cancellation."""
    task = asyncio.create_task(asyncio.to_thread(operation, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.gather(task, return_exceptions=True)
        raise


def _ready_export_quota_owner(attempt: AudioStudioReadyExportAttemptRow) -> NativeQuotaOwner:
    return NativeQuotaOwner(int(attempt.user_id), f"audio-studio:{attempt.user_id}", attempt.user_uuid)


def _ready_export_quota_key(attempt: AudioStudioReadyExportAttemptRow, purpose: str) -> str:
    return f"audio-studio-ready:{attempt.attempt_id}:{purpose}"


async def reserve_ready_export_bytes(
    quota: StorageQuotaService,
    attempt: AudioStudioReadyExportAttemptRow,
    purpose: str,
    byte_length: int,
) -> None:
    """Reserve each attempt file group before any bytes are written."""
    reservation = await quota.reserve_native_bytes(
        _ready_export_quota_owner(attempt), _ready_export_quota_key(attempt, purpose), byte_length,
    )
    if reservation.state != "active":
        raise StorageError("ready_export_attempt_unreserved")


def _remove_ready_export_files(paths: ReadyExportPaths, published: bool) -> None:
    try:
        shutil.rmtree(paths.scratch)
    except FileNotFoundError:
        pass
    if not published:
        paths.output.unlink(missing_ok=True)
    _sync_parent_directory(paths.output.parent)


async def settle_ready_export_attempt(
    db: CollectionsDatabase,
    attempt: AudioStudioReadyExportAttemptRow,
    paths: ReadyExportPaths,
    quota: StorageQuotaService,
) -> bool:
    """Reconcile a finished attempt under its file guard before releasing any quota."""
    try:
        # Re-read the durable state in case publication committed before a response was lost.
        retired = db.retire_audio_studio_ready_export_attempt(attempt)
        published = retired.state in {"published", "published_clean"}
        await run_ready_export_file_io(_remove_ready_export_files, paths, published)
        owner = _ready_export_quota_owner(retired)
        purposes = ("input", "pcm") if published else ("input", "pcm", "output")
        for purpose in purposes:
            await quota.release_native_bytes(owner, _ready_export_quota_key(retired, purpose))
        db.settle_audio_studio_ready_export_attempt(retired)
        return True
    except (DatabaseError, OSError, StorageError) as exc:
        logger.warning("Ready export attempt cleanup deferred ({})", type(exc).__name__)
        return False


async def _sweep_ready_export_attempts(
    db: CollectionsDatabase, root: Path, cutoff: str, quota: StorageQuotaService,
) -> int:
    reclaimed = 0
    for attempt in db.list_expired_audio_studio_ready_export_attempts(cutoff):
        paths = ready_export_paths(root, attempt.attempt_id)
        try:
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            with FileLock(paths.lock, timeout=0):
                reclaimed += await settle_ready_export_attempt(db, attempt, paths, quota)
        except Timeout:
            continue
        except OSError as exc:
            logger.warning("Ready export expiry could not lock attempt ({})", type(exc).__name__)
    return reclaimed


async def sweep_expired_section_audio_owners() -> None:
    """Discover owners by their private directories, including PostgreSQL users."""
    base = DatabasePaths.resolve_user_db_base_dir()
    if not base.is_dir():
        return
    now = datetime.now(UTC)
    for user_dir in base.iterdir():
        name = user_dir.name
        if re.fullmatch(r"[1-9][0-9]{0,18}", name) is None or user_dir.is_symlink():
            continue
        if not (user_dir / DatabasePaths.SECTION_AUDIO_SUBDIR).is_dir():
            continue
        try:
            with scoped_context(user_id=int(name)):
                db = CollectionsDatabase.for_user(name)
                try:
                    await sweep_expired_section_audio(db, now, await get_storage_service())
                finally:
                    db.close()
        except (DatabaseError, StorageError, OSError, StoragePathValidationError, ValueError) as exc:
            logger.warning("Section audio expiry could not reconcile owner {} ({})", name, type(exc).__name__)
