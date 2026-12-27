"""Stage section WAVs under one durable Collections and AuthNZ allocation."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
from collections.abc import AsyncIterable, Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar
from uuid import uuid4

import anyio
from filelock import FileLock, Timeout
from loguru import logger

from tldw_Server_API.app.core import get_storage_service
from tldw_Server_API.app.core.Audio_Studio.artifact_read_guard import audio_studio_artifact_read_lock
from tldw_Server_API.app.core.Audio_Studio.section_editor import MAX_SECTION_SOURCE_BYTES, WavInfo
from tldw_Server_API.app.core.Audio_Studio.section_wav import (
    SectionAudioTooLarge,
    UnsupportedSectionWav,
    inspect_section_wav,
)
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, await_cancellation_safe_cleanup
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError as AuthDatabaseError
from tldw_Server_API.app.core.AuthNZ.exceptions import QuotaExceededError, StorageError
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.config_sections.audio import audio_studio_section_editor_enabled
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.Collections_DB import (
    AudioStudioReadyExportAttemptRow,
    AudioStudioSectionAudioPurge,
    AudioStudioSectionStageRow,
    CollectionsDatabase,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import (
    NativeQuotaOwner,
    NativeQuotaReservationStore,
)
from tldw_Server_API.app.core.exceptions import StoragePathValidationError
from tldw_Server_API.app.core.Ingestion_Media_Processing.Upload_Sink import get_default_file_validator

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Audio_Studio.contracts import StageAudioRequest
    from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService

SECTION_AUDIO_UPLOAD_SECONDS = 120
_SECTION_AUDIO_STAGE_BUDGET = 256 * 1024 * 1024
READY_EXPORT_ARTIFACT_TYPE = "ready_export_wav"
SECTION_AUDIO_ARTIFACT_TYPES = frozenset({"section_audio_source", "section_audio_mix", READY_EXPORT_ARTIFACT_TYPE})
SECTION_AUDIO_WAV_MIMES = frozenset({"audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"})
_FileResult = TypeVar("_FileResult")


def section_editor_enabled() -> bool:
    """Read the default-off editing capability."""
    return audio_studio_section_editor_enabled()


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
            try:
                allocation = await quota.reserve_native_bytes(_quota_owner(stage), _quota_key(stage), stage.byte_length)
            except QuotaExceededError:
                scope.db.discard_denied_audio_studio_section_stage(stage)
                raise
            if allocation.state != "active":
                raise ValueError("section_audio_stage_expired")
            if stage.state == "pending":
                stage = scope.db.advance_audio_studio_section_stage(stage, "reserved")
            if path.is_file():
                # A crash can occur after publishing the verified file and before its row commit.
                info = await finish_audio_studio_stream_io(anyio.to_thread.run_sync(_check_stage_file, path, stage))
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
                wav = await finish_audio_studio_stream_io(anyio.to_thread.run_sync(_check_stage_file, path, stage))
                return scope.db.advance_audio_studio_section_stage(
                    stage, "uploaded", wav_info_json=wav.model_dump_json()
                )
            return await finish_audio_studio_stream_io(_stream_stage_file(scope, stage, path, body))
    except Timeout as exc:
        raise ValueError("section_audio_stage_busy") from exc


async def finish_audio_studio_stream_io(operation: Awaitable[_FileResult]) -> _FileResult:
    """Cancel a transfer and drain its file threads before the caller releases its guard."""
    io_scope = anyio.CancelScope()

    async def transfer() -> _FileResult:
        with io_scope:
            return await operation
        raise asyncio.CancelledError

    task = asyncio.create_task(transfer())
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # AnyIO scope cancellation waits for file threads, while Task.cancel() can abandon them.
        io_scope.cancel()
        with anyio.CancelScope(shield=True):
            await await_cancellation_safe_cleanup(asyncio.gather(task, return_exceptions=True))
        raise


async def _stream_stage_file(
    scope: SectionAudioScope,
    stage: AudioStudioSectionStageRow,
    path: Path,
    body: AsyncIterable[bytes],
) -> AudioStudioSectionStageRow:
    """Validate and publish one reserved WAV under the caller's file guard."""
    temp = _partial_path(path)
    temp.unlink(missing_ok=True)
    try:
        with anyio.fail_after(SECTION_AUDIO_UPLOAD_SECONDS):
            await _write_body(temp, stage.byte_length, body)
            wav = await anyio.to_thread.run_sync(_check_stage_file, temp, stage)
            _read_stage(scope, stage.stage_id)
            await anyio.to_thread.run_sync(_publish_file, temp, path)
            return scope.db.advance_audio_studio_section_stage(stage, "uploaded", wav_info_json=wav.model_dump_json())
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Section audio upload temporary file cleanup failed ({})", type(exc).__name__)


async def _write_body(path: Path, byte_length: int, body: AsyncIterable[bytes]) -> None:
    written = 0
    with anyio.CancelScope(shield=True):
        handle = await anyio.open_file(path, "xb")
    try:
        async for chunk in body:
            if written + len(chunk) > byte_length:
                raise SectionAudioTooLarge("section_audio_byte_limit")
            await handle.write(chunk)
            written += len(chunk)
        if written != byte_length:
            raise ValueError("section_audio_stage_length_mismatch")
        await handle.flush()
        await anyio.to_thread.run_sync(os.fsync, handle.wrapped.fileno())
    finally:
        with anyio.CancelScope(shield=True):
            await handle.aclose()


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
    if not root.is_dir():
        return 0
    cutoff = now.astimezone(UTC).isoformat()
    reclaimed = 0
    for candidate in db.list_expired_audio_studio_section_stages(cutoff):
        reclaimed += await _settle_section_stage(db, root, candidate, cutoff, quota)
    return reclaimed + await _sweep_ready_export_attempts(db, root, cutoff, quota)


def _remove_stage_files(path: Path) -> None:
    _partial_path(path).unlink(missing_ok=True)
    path.unlink(missing_ok=True)
    _sync_parent_directory(path.parent)


async def _settle_section_stage(
    db: CollectionsDatabase, root: Path, stage: AudioStudioSectionStageRow, cutoff: str, quota: StorageQuotaService,
) -> bool:
    try:
        path = _stage_path(root, stage.stage_id)
        with FileLock(path.with_suffix(".lock"), timeout=0):
            retired = db.retire_audio_studio_section_stage(stage, cutoff)
            if retired is None:
                return False
            with audio_studio_artifact_read_lock(root, stage.stage_id, exclusive=True):
                await run_ready_export_file_io(_remove_stage_files, path)
                await quota.release_native_bytes(_quota_owner(retired), _quota_key(retired))
                db.advance_audio_studio_section_stage(retired, "expired")
        return True
    except (Timeout, BlockingIOError):
        return False
    except (OSError, StoragePathValidationError, StorageError, AuthDatabaseError, DatabaseError, KeyError) as exc:
        logger.warning("Section audio cleanup deferred ({})", type(exc).__name__)
        return False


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


async def run_ready_export_file_io(operation: Callable[..., _FileResult], *args: object) -> _FileResult:
    """Wait for active disk I/O before releasing the attempt guard on cancellation."""
    return await await_cancellation_safe_cleanup(asyncio.to_thread(operation, *args))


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
        if published:
            await run_ready_export_file_io(_remove_ready_export_files, paths, True)
        else:
            with audio_studio_artifact_read_lock(paths.output.parent, retired.attempt_id, exclusive=True):
                await run_ready_export_file_io(_remove_ready_export_files, paths, False)
        owner = _ready_export_quota_owner(retired)
        purposes = ("input", "pcm") if published else ("input", "pcm", "output")
        for purpose in purposes:
            await quota.release_native_bytes(owner, _ready_export_quota_key(retired, purpose))
        db.settle_audio_studio_ready_export_attempt(retired)
        return True
    except BlockingIOError:
        return False
    except (AuthDatabaseError, DatabaseError, OSError, StorageError) as exc:
        logger.warning("Ready export attempt cleanup deferred ({})", type(exc).__name__)
        return False


async def _sweep_ready_export_attempts(
    db: CollectionsDatabase, root: Path, cutoff: str, quota: StorageQuotaService,
) -> int:
    reclaimed = 0
    for attempt in db.list_expired_audio_studio_ready_export_attempts(cutoff):
        reclaimed += await try_settle_ready_export_attempt(db, root, attempt, quota)
    return reclaimed


async def try_settle_ready_export_attempt(
    db: CollectionsDatabase, root: Path, attempt: AudioStudioReadyExportAttemptRow, quota: StorageQuotaService,
) -> bool:
    """Try to acquire the attempt guard and reconcile its files and quota."""
    try:
        paths = ready_export_paths(root, attempt.attempt_id)
        with FileLock(paths.lock, timeout=0):
            return await settle_ready_export_attempt(db, attempt, paths, quota)
    except Timeout:
        return False
    except (OSError, KeyError) as exc:
        logger.warning("Ready export cleanup deferred ({})", type(exc).__name__)
        return False


@dataclass(frozen=True)
class PurgeSummary:
    """Pilot artifact count and the reserved bytes for the allocations still in scope."""

    artifacts: int
    pending_allocations: int
    reserved_bytes: int


async def _validate_purge_owners(allocations: AudioStudioSectionAudioPurge, ledger: NativeQuotaReservationStore) -> None:
    owners = {_quota_owner(stage) for stage in allocations.stages}
    owners.update(_ready_export_quota_owner(attempt) for attempt in allocations.exports)
    for owner in owners:
        await ledger.user(owner)


async def _summarize_archived_allocations(
    allocations: AudioStudioSectionAudioPurge, pool: DatabasePool, *, artifacts: int,
) -> PurgeSummary:
    keys = [(_quota_owner(stage), _quota_key(stage)) for stage in allocations.stages]
    keys.extend(
        (_ready_export_quota_owner(attempt), _ready_export_quota_key(attempt, purpose))
        for attempt in allocations.exports
        for purpose in ("input", "pcm", "output")
    )
    reserved = 0
    ledger = NativeQuotaReservationStore(pool)
    await _validate_purge_owners(allocations, ledger)
    for owner, key in keys:
        allocation = await ledger.resolve(owner, key)
        if allocation is not None and allocation.state == "active":
            reserved += allocation.size_bytes
    return PurgeSummary(artifacts, len(allocations.stages) + len(allocations.exports), reserved)


async def inspect_archived_section_audio(owner: int, project_id: str) -> PurgeSummary:
    """Inspect one archived project without initializing a catalog or reserving bytes."""
    with scoped_context(user_id=owner), CollectionsDatabase.existing_for_audio_studio_purge(owner, read_only=True) as db:
        allocations = db.inspect_archived_audio_studio_section_audio(project_id)
    if not allocations.stages and not allocations.exports:
        return PurgeSummary(allocations.artifacts, 0, 0)
    pool = DatabasePool()
    try:
        await pool.initialize(read_only=True)
        return await _summarize_archived_allocations(allocations, pool, artifacts=allocations.artifacts)
    finally:
        await pool.close()


async def purge_archived_section_audio(owner: int, project_id: str) -> PurgeSummary:
    """Retire pilot state, then reclaim available allocations or leave them for retry."""
    with scoped_context(user_id=owner), CollectionsDatabase.existing_for_audio_studio_purge(owner, read_only=False) as db:
        root = DatabasePaths.resolve_audio_studio_section_audio_dir(owner)
        preview = db.inspect_archived_audio_studio_section_audio(project_id)
        if not preview.stages and not preview.exports:
            retired = db.retire_archived_audio_studio_section_audio(project_id)
            return PurgeSummary(retired.artifacts, 0, 0)
        if not root.is_dir():
            raise StorageError("section_audio_storage_unavailable")
        quota = await get_storage_service()
        pool = quota.db_pool
        if pool is None:
            raise StorageError("section_audio_quota_unavailable")
        await _validate_purge_owners(preview, NativeQuotaReservationStore(pool))
        allocations = db.retire_archived_audio_studio_section_audio(project_id)
        cutoff = _now()
        for stage in allocations.stages:
            await _settle_section_stage(db, root, stage, cutoff, quota)
        for attempt in allocations.exports:
            await try_settle_ready_export_attempt(db, root, attempt, quota)
        remaining = db.inspect_archived_audio_studio_section_audio(project_id)
        return await _summarize_archived_allocations(remaining, pool, artifacts=allocations.artifacts)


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
        except (AuthDatabaseError, DatabaseError, StorageError, OSError, StoragePathValidationError, ValueError) as exc:
            logger.warning("Section audio expiry could not reconcile owner {} ({})", name, type(exc).__name__)
