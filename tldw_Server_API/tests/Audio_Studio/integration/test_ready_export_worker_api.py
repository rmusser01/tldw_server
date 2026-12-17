"""Exercise Ready export through the Jobs handler and real content and quota stores."""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import struct
import threading
import wave
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from filelock import FileLock

from tldw_Server_API.app.core.Audio_Studio import ready_export_worker, section_audio_storage
from tldw_Server_API.app.core.Audio_Studio.jobs import AUDIO_STUDIO_DOMAIN, AUDIO_STUDIO_QUEUE
from tldw_Server_API.app.core.Audio_Studio.jobs_worker import (
    AudioStudioJobError,
    build_audio_studio_job_handler,
    handle_audio_studio_job,
)
from tldw_Server_API.app.core.Audio_Studio.providers.registry import build_audio_studio_provider_registry
from tldw_Server_API.app.core.AuthNZ.database import reset_db_pool
from tldw_Server_API.app.core.AuthNZ.db_config import AuthDatabaseConfig
from tldw_Server_API.app.core.AuthNZ.exceptions import QuotaExceededError
from tldw_Server_API.app.core.AuthNZ.initialize import bootstrap_single_user_profile, setup_database
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.AuthNZ.settings import get_settings, reset_settings
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope
from tldw_Server_API.app.core.DB_Management.Users_DB import reset_users_db
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK
from tldw_Server_API.app.core.Usage import quota_resolver
from tldw_Server_API.app.services.storage_quota_service import get_storage_service, reset_storage_service

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
async def project_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[tuple]:
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users.db'}")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    monkeypatch.setenv("USER_DATA_BASE_PATH", str(tmp_path / "owners"))
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    reset_settings()
    AuthDatabaseConfig().reset()
    await reset_storage_service()
    await reset_users_db()
    await reset_db_pool()
    try:
        assert await setup_database()
        assert await bootstrap_single_user_profile()
        owner = get_settings().SINGLE_USER_FIXED_ID
        with CollectionsDatabase.for_user(owner) as db:
            project = db.create_audio_studio_project(
                project_id="read-aloud", title="Read aloud", workflow="narration", revision_id="p1",
                mutation_kind="project.create", resource_kind="project", resource_id="read-aloud",
                content_hash="fixture", payload_json="{}",
            )
            yield db, project, await get_storage_service()
    finally:
        await reset_storage_service()
        await reset_users_db()
        await reset_db_pool()
        AuthDatabaseConfig().reset()
        reset_settings()


def _pinned_take(
    db, project, section: str, pcm: bytes, *, rate: int = 48_000, channels: int = 2,
    generated: bool = False, storage_override: str | None = None, wav_bytes: bytes | None = None,
) -> tuple[dict, Path]:
    # Deliberately rely on the captured array order, independent of current section positions.
    token = uuid4().hex
    if generated:
        kind = "generated_audio"
        path = DatabasePaths.get_user_outputs_dir(db.user_id) / f"{token}.wav"
        storage_path = str(path)
    else:
        kind = "section_audio_mix"
        path = DatabasePaths.resolve_audio_studio_section_audio_dir(db.user_id) / f"{token}.wav"
        storage_path = path.name
    path.parent.mkdir(parents=True, exist_ok=True)
    if wav_bytes is None:
        with wave.open(str(path), "wb") as writer:
            writer.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
            writer.writeframes(pcm)
    else:
        path.write_bytes(wav_bytes)
    wav = path.read_bytes()
    row = db.create_audio_studio_artifact(
        project_row_id=project.id, artifact_id=f"art_{token}", artifact_type=kind, provider=None,
        output_id=None, storage_path=storage_override or storage_path, mime_type="audio/wav", size_bytes=len(wav),
        source_resource_kind="section", source_resource_id=section, source_revision_id="p1",
        content_hash=hashlib.sha256(wav).hexdigest(), metadata_json="{}",
    )
    return {
        "section_id": section, "title": section.title(), "artifact_id": row.artifact_id,
        "artifact_type": kind, "source_revision_id": row.source_revision_id, "content_hash": row.content_hash,
        "audio_state_version": 1 if generated else 3,
        "edit_id": None if generated else f"rev_{token}",
        "provenance": "unverified_take" if generated else "current_mix",
    }, path


def _job(db, project, *sections: dict) -> dict:
    return {
        "uuid": str(uuid4()), "owner_user_id": db.user_id, "job_type": "audio_studio_ready_export",
        "payload": {
            "project_id": project.project_id, "target_revision_id": "p1", "target_resource_kind": "project",
            "target_resource_id": project.project_id, "review_id": "a" * 64, "sections": list(sections),
        },
    }


async def _handle(db, job: dict) -> dict:
    return await handle_audio_studio_job(job, collections_db=db, provider_registry=build_audio_studio_provider_registry())


def _exports(db, project) -> list:
    return [
        row for row in db.list_audio_studio_artifacts(project_row_id=project.id)
        if row.artifact_type == "ready_export_wav"
    ]


def _output_path(db, artifact) -> Path:
    return DatabasePaths.resolve_audio_studio_section_audio_dir(db.user_id) / artifact.storage_path


def _float_wav(*, extensible: bool = False) -> bytes:
    """Half-scale mono IEEE float WAV as returned by a speech provider."""
    frames = 64
    samples = struct.pack("<f", 0.5) * frames
    if extensible:
        fmt = struct.pack("<HHIIHHHHI", 0xFFFE, 1, 24_000, 96_000, 4, 32, 22, 32, 4)
        fmt += bytes.fromhex("0300000000001000800000aa00389b71")
    else:
        fmt = struct.pack("<HHIIHHH", 3, 1, 24_000, 96_000, 4, 32, 0)
    chunks = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
    chunks += b"fact" + struct.pack("<II", 4, frames)
    chunks += b"data" + struct.pack("<I", len(samples)) + samples
    return b"RIFF" + struct.pack("<I", len(chunks)) + chunks


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required for PCM conversion")
@pytest.mark.parametrize("extensible", [False, True], ids=["ieee-float", "extensible-ieee-float"])
async def test_ready_job_normalizes_generated_float_wav(project_context, extensible: bool) -> None:
    db, project, quota = project_context
    take, _ = _pinned_take(db, project, "spoken", b"", generated=True, wav_bytes=_float_wav(extensible=extensible))

    await _handle(db, _job(db, project, take))

    [artifact] = _exports(db, project)
    with wave.open(str(_output_path(db, artifact)), "rb") as reader:
        assert reader.getparams()[:4] == (2, 2, 48_000, 128)  # nosec B101
        assert any(reader.readframes(128))  # nosec B101
    assert (await quota.native_usage(int(db.user_id)))["bytes"] == artifact.size_bytes  # nosec B101


async def test_ready_job_rejects_truncated_generated_float_wav(project_context) -> None:
    db, project, quota = project_context
    truncated = _float_wav()[:-4]
    # Keep the RIFF size accurate but retain the data chunk's original, longer size.
    truncated = truncated[:4] + struct.pack("<I", len(truncated) - 8) + truncated[8:]
    take, _ = _pinned_take(db, project, "spoken", b"", generated=True, wav_bytes=truncated)

    with pytest.raises(AudioStudioJobError) as caught:
        await _handle(db, _job(db, project, take))

    assert json.loads(str(caught.value)) == {  # nosec B101
        "status": "failed", "reason": "invalid_wav", "section_id": "spoken",
    }
    assert not _exports(db, project)  # nosec B101
    assert (await quota.native_usage(int(db.user_id)))["bytes"] == 0  # nosec B101


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required for PCM conversion")
async def test_ready_job_joins_reviewed_pcm_then_resampled_take_then_silence(project_context) -> None:
    db, project, quota = project_context
    mix_pcm = b"\x11\x00\x20\x00" * 5
    mix, _ = _pinned_take(db, project, "edited", mix_pcm)
    generated, _ = _pinned_take(db, project, "spoken", b"\x00\x10" * 32, rate=24_000, channels=1, generated=True)
    silence, _ = _pinned_take(db, project, "silence", bytes(12))

    result = await _handle(db, _job(db, project, mix, generated, silence))

    [artifact] = _exports(db, project)
    assert result["status"] == "completed"
    assert result["artifact_id"] == artifact.artifact_id
    assert json.loads(artifact.metadata_json)["sections"] == [mix, generated, silence]
    output = _output_path(db, artifact)
    assert artifact.content_hash == hashlib.sha256(output.read_bytes()).hexdigest()
    with wave.open(str(output), "rb") as reader:
        assert (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) == (48_000, 2, 2)
        assert reader.getnframes() == 72
        assert reader.readframes(5) == mix_pcm
        assert any(reader.readframes(64))
        assert reader.readframes(3) == bytes(12)
    assert (await quota.native_usage(int(db.user_id)))["bytes"] == output.stat().st_size


@pytest.mark.parametrize(("fault", "reason"), [("missing", "source_missing"), ("changed", "source_changed"), ("wrong_section", "source_changed")])
async def test_pinned_input_failure_is_terminal_and_section_scoped(project_context, fault: str, reason: str) -> None:
    db, project, quota = project_context
    take, path = _pinned_take(db, project, "chapter", b"\x10\x00\x20\x00" * 8)
    if fault == "missing":
        path.unlink()
    elif fault == "changed":
        path.write_bytes(path.read_bytes()[:-1] + b"\xff")
    else:
        take["section_id"] = "other-section"

    with pytest.raises(AudioStudioJobError) as caught:
        await _handle(db, _job(db, project, take))

    assert not caught.value.retryable
    assert json.loads(str(caught.value)) == {"status": "failed", "reason": reason, "section_id": take["section_id"]}
    assert not _exports(db, project)
    assert (await quota.native_usage(int(db.user_id)))["bytes"] == 0


async def test_archive_at_publication_prevents_export_and_releases_attempt(project_context, monkeypatch) -> None:
    db, project, quota = project_context
    take, _ = _pinned_take(db, project, "chapter", b"\x10\x00\x20\x00" * 8)
    publish = db.publish_audio_studio_ready_export

    def archive_then_publish(*args, **kwargs):
        db.archive_audio_studio_project(
            project_row_id=project.id, base_revision_id="p1", revision_id="archived", content_hash="archive", payload_json="{}",
        )
        return publish(*args, **kwargs)

    monkeypatch.setattr(db, "publish_audio_studio_ready_export", archive_then_publish)
    with pytest.raises(AudioStudioJobError) as caught:
        await _handle(db, _job(db, project, take))

    assert json.loads(str(caught.value))["reason"] == "project_unavailable"
    assert not _exports(db, project)
    assert (await quota.native_usage(int(db.user_id)))["bytes"] == 0


async def test_retry_after_publication_before_jobs_completion_returns_committed_wav(project_context, monkeypatch) -> None:
    db, project, quota = project_context
    take, _ = _pinned_take(db, project, "chapter", b"\x10\x00\x20\x00" * 8)
    job = _job(db, project, take)
    publish = db.publish_audio_studio_ready_export

    def lose_response(*args, **kwargs):
        publish(*args, **kwargs)
        raise TimeoutError("Lost response to committed publication")

    with monkeypatch.context() as patch:
        patch.setattr(db, "publish_audio_studio_ready_export", lose_response)
        with pytest.raises(AudioStudioJobError) as caught:
            await _handle(db, job)
        assert caught.value.retryable

    [artifact] = _exports(db, project)
    result = await _handle(db, job)

    assert result["artifact_id"] == artifact.artifact_id
    assert _output_path(db, artifact).is_file()
    assert (await quota.native_usage(int(db.user_id)))["bytes"] == artifact.size_bytes


async def test_overlapping_leases_share_published_wav_when_quota_only_fits_one_attempt(project_context, monkeypatch) -> None:
    db, project, quota = project_context
    take, source = _pinned_take(db, project, "chapter", b"\x10\x00\x20\x00" * 8)
    job = _job(db, project, take)
    join = ready_export_worker._join_ready_wav
    reserve = quota.reserve_native_bytes
    limit = source.stat().st_size * 2
    assembling = threading.Event()
    resume = threading.Event()

    def pause_after_reserving_output(*args):
        assembling.set()
        if not resume.wait(timeout=5):
            raise AssertionError("The Ready worker never resumed")
        return join(*args)

    async def reserve_with_tight_quota(owner, candidate_key, byte_count):
        active = (await quota.native_usage(owner.user_id))["bytes"]
        if active + byte_count > limit:
            raise QuotaExceededError((active + byte_count) / 2**20, limit / 2**20)
        return await reserve(owner, candidate_key, byte_count)

    monkeypatch.setattr(ready_export_worker, "_join_ready_wav", pause_after_reserving_output)
    monkeypatch.setattr(quota, "reserve_native_bytes", reserve_with_tight_quota)
    first = asyncio.create_task(_handle(db, job))
    try:
        assert await asyncio.to_thread(assembling.wait, 5)
        second = asyncio.create_task(_handle(db, job))
        await asyncio.wait({second}, timeout=0.5)
    finally:
        resume.set()
        left = await first
    right = await second

    [artifact] = _exports(db, project)
    assert left == right
    assert left["artifact_id"] == artifact.artifact_id
    assert (await quota.native_usage(int(db.user_id)))["bytes"] == artifact.size_bytes


async def test_expiry_retries_abandoned_attempt_cleanup_before_releasing_bytes(project_context, monkeypatch) -> None:
    db, project, quota = project_context
    take, _ = _pinned_take(db, project, "chapter", bytes(32))
    job = _job(db, project, take)
    expires = datetime.now(UTC) + timedelta(minutes=1)
    user = await (await AuthnzUsersRepo.from_pool()).get_user_by_id(int(db.user_id))
    attempt = db.begin_audio_studio_ready_export_attempt(
        project_row_id=project.id, attempt_id=uuid4().hex, user_uuid=user["uuid"], job_uuid=job["uuid"],
        expires_at=expires.isoformat(),
    )
    root = DatabasePaths.resolve_audio_studio_section_audio_dir(db.user_id)
    paths = section_audio_storage.ready_export_paths(root, attempt.attempt_id)
    await section_audio_storage.reserve_ready_export_bytes(quota, attempt, "input", 10)
    await section_audio_storage.reserve_ready_export_bytes(quota, attempt, "output", 76)
    paths.scratch.mkdir()
    (paths.scratch / "source-0.wav").write_bytes(b"incomplete")
    paths.output.write_bytes(b"interrupted")
    cutoff = expires + timedelta(seconds=1)

    with FileLock(paths.lock, timeout=0):
        assert await section_audio_storage.sweep_expired_section_audio(db, cutoff, quota) == 0
    assert paths.output.exists()

    def unavailable(*args):
        raise PermissionError("synthetic unlink failure")

    with monkeypatch.context() as patch:
        patch.setattr(section_audio_storage, "_remove_ready_export_files", unavailable)
        assert await section_audio_storage.sweep_expired_section_audio(db, cutoff, quota) == 0
    assert (await quota.native_usage(int(db.user_id)))["bytes"] == 86
    assert paths.output.exists()

    assert await section_audio_storage.sweep_expired_section_audio(db, cutoff, quota) == 1
    assert (await quota.native_usage(int(db.user_id)))["bytes"] == 0
    assert not paths.output.exists()
    assert not paths.scratch.exists()
    assert (await _handle(db, job))["status"] == "completed"


async def test_ready_retry_reclaims_unpublished_attempt_before_reserving_quota(project_context, monkeypatch) -> None:
    db, project, quota = project_context
    take, source = _pinned_take(db, project, "chapter", bytes(32))
    job = _job(db, project, take)
    source_wav = source.read_bytes()
    user = await (await AuthnzUsersRepo.from_pool()).get_user_by_id(int(db.user_id))
    attempt = db.begin_audio_studio_ready_export_attempt(
        project_row_id=project.id, attempt_id=uuid4().hex, user_uuid=user["uuid"], job_uuid=job["uuid"],
        expires_at=(datetime.now(UTC) + timedelta(hours=24)).isoformat(),
    )
    root = DatabasePaths.resolve_audio_studio_section_audio_dir(db.user_id)
    paths = section_audio_storage.ready_export_paths(root, attempt.attempt_id)

    async def quota_for_one_attempt(user_id, quota_key, *, db_pool):
        return 2 * len(source_wav) / 2**20

    monkeypatch.setattr(quota_resolver, "uncached_user_quota", quota_for_one_attempt)
    await section_audio_storage.reserve_ready_export_bytes(quota, attempt, "input", len(source_wav))
    await section_audio_storage.reserve_ready_export_bytes(quota, attempt, "output", len(source_wav))
    paths.scratch.mkdir()
    (paths.scratch / "source-0.wav").write_bytes(source_wav)
    paths.output.write_bytes(source_wav)

    with FileLock(paths.lock, timeout=0):
        with pytest.raises(AudioStudioJobError) as caught:
            await _handle(db, job)
        assert caught.value.retryable  # nosec B101
        assert (await quota.native_usage(int(db.user_id)))["bytes"] == 2 * len(source_wav)  # nosec B101

    result = await _handle(db, job)

    [artifact] = _exports(db, project)
    assert result["artifact_id"] == artifact.artifact_id  # nosec B101
    assert not paths.scratch.exists()  # nosec B101
    assert not paths.output.exists()  # nosec B101
    assert (await quota.native_usage(int(db.user_id)))["bytes"] == len(source_wav)  # nosec B101


async def test_lease_renews_during_pinned_wav_disk_copy(project_context, monkeypatch, tmp_path: Path) -> None:
    db, project, _quota = project_context
    take, _ = _pinned_take(db, project, "chapter", bytes(32))
    job = _job(db, project, take)
    manager = JobManager(db_path=tmp_path / "jobs.db", backend="sqlite", enforce_leases=True)
    admitted = manager.create_job(
        domain=AUDIO_STUDIO_DOMAIN, queue=AUDIO_STUDIO_QUEUE, job_type=job["job_type"],
        payload=job["payload"], owner_user_id=str(db.user_id), max_retries=0,
    )
    sdk = WorkerSDK(manager, WorkerConfig(
        domain=AUDIO_STUDIO_DOMAIN, queue=AUDIO_STUDIO_QUEUE, worker_id="ready-test-worker",
        lease_seconds=4, renew_jitter_seconds=0, renew_threshold_seconds=3,
    ))
    copying = threading.Event()
    renewed = threading.Event()
    copy_source = ready_export_worker._copy_verified_source
    renew_lease = manager.renew_job_lease
    begin = CollectionsDatabase.begin_audio_studio_ready_export_attempt

    def begin_with_owner_scope(collections_db, **kwargs):
        scope = get_scope()
        assert scope is not None and scope.user_id == int(collections_db.user_id) and not scope.is_admin
        return begin(collections_db, **kwargs)

    def slow_copy(*args):
        copying.set()
        if not renewed.wait(timeout=5):
            raise AssertionError("No Jobs heartbeat during the disk copy")
        return copy_source(*args)

    def renew_during_copy(**kwargs):
        result = renew_lease(**kwargs)
        if result and copying.is_set():
            renewed.set()
        return result

    async def stop_on_terminal(*args):
        sdk.stop()

    monkeypatch.setattr(CollectionsDatabase, "begin_audio_studio_ready_export_attempt", begin_with_owner_scope)
    monkeypatch.setattr(ready_export_worker, "_copy_verified_source", slow_copy)
    monkeypatch.setattr(manager, "renew_job_lease", renew_during_copy)
    await asyncio.wait_for(sdk.run(
        handler=build_audio_studio_job_handler(), on_completed=stop_on_terminal, on_failed=stop_on_terminal,
    ), timeout=10)

    completed = manager.get_job_or_archived_by_uuid(admitted["uuid"])
    assert renewed.is_set()
    assert completed["status"] == "completed"
    assert completed["result"]["artifact_id"] == _exports(db, project)[0].artifact_id


async def test_oversized_ready_wav_fails_before_creating_output(project_context) -> None:
    db, project, quota = project_context
    take, _ = _pinned_take(db, project, "chapter", bytes(44_740), rate=1, channels=1, generated=True)

    with pytest.raises(AudioStudioJobError) as caught:
        await _handle(db, _job(db, project, take))

    assert json.loads(str(caught.value))["reason"] == "riff_limit"
    assert not _exports(db, project)
    assert (await quota.native_usage(int(db.user_id)))["bytes"] == 0


async def test_replay_rejects_same_size_changes_to_published_wav(project_context) -> None:
    db, project, quota = project_context
    take, _ = _pinned_take(db, project, "chapter", bytes(32))
    job = _job(db, project, take)
    completed = await _handle(db, job)
    [artifact] = _exports(db, project)
    path = _output_path(db, artifact)
    path.write_bytes(path.read_bytes()[:-1] + b"\xff")

    with pytest.raises(AudioStudioJobError) as caught:
        await _handle(db, job)

    assert json.loads(str(caught.value))["reason"] == "artifact_unavailable"
    assert [row.artifact_id for row in _exports(db, project)] == [completed["artifact_id"]]
    assert (await quota.native_usage(int(db.user_id)))["bytes"] == artifact.size_bytes


@pytest.mark.parametrize(("error", "reason", "retryable"), [
    ("ready_export_attempt_inactive", "storage_error", True),
    ("ready_export_artifact_changed", "artifact_unavailable", False),
])
async def test_publication_rejection_uses_stable_jobs_failure(project_context, monkeypatch, error, reason, retryable) -> None:
    db, project, quota = project_context
    take, _ = _pinned_take(db, project, "chapter", bytes(32))

    def reject_publication(**kwargs):
        raise ValueError(error)

    monkeypatch.setattr(db, "publish_audio_studio_ready_export", reject_publication)
    with pytest.raises(AudioStudioJobError) as caught:
        await _handle(db, _job(db, project, take))

    assert json.loads(str(caught.value))["reason"] == reason
    assert caught.value.retryable is retryable
    assert not _exports(db, project)
    assert (await quota.native_usage(int(db.user_id)))["bytes"] == 0


async def test_compatible_take_with_partial_pcm_frame_fails_with_its_section(project_context) -> None:
    db, project, quota = project_context
    take, _ = _pinned_take(db, project, "partial", b"\x00\x00\x00\x00\xff", generated=True)

    with pytest.raises(AudioStudioJobError) as caught:
        await _handle(db, _job(db, project, take))

    assert json.loads(str(caught.value)) == {"status": "failed", "reason": "invalid_wav", "section_id": "partial"}
    assert not _exports(db, project)
    assert (await quota.native_usage(int(db.user_id)))["bytes"] == 0
