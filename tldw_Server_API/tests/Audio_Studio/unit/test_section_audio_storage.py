"""Exercise the independent Collections and AuthNZ commits for staged WAV files."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import threading
import wave
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tldw_Server_API.app.api.v1.schemas.audio_studio_schemas import StageAudioRequest
from tldw_Server_API.app.core.Audio_Studio import section_audio_storage as storage
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
from tldw_Server_API.app.core.AuthNZ.exceptions import QuotaExceededError
from tldw_Server_API.app.core.AuthNZ.initialize import bootstrap_single_user_profile, setup_database
from tldw_Server_API.app.core.AuthNZ.settings import get_settings, reset_settings
from tldw_Server_API.app.core.DB_Management.Collections_DB import (
    AudioStudioSectionStageRow,
    CollectionsDatabase,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Users_DB import reset_users_db
from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
async def stage_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[storage.SectionAudioScope, StorageQuotaService]]:
    """Use real SQLite content storage and the single-user quota authority."""
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users.sqlite'}")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    await reset_users_db()
    await reset_db_pool()
    try:
        assert await setup_database()  # nosec B101
        assert await bootstrap_single_user_profile()  # nosec B101
        owner_id = get_settings().SINGLE_USER_FIXED_ID
        quota = StorageQuotaService(await get_db_pool())
        db = CollectionsDatabase.for_user(owner_id)
        try:
            project = db.create_audio_studio_project(
                project_id="narration-test",
                title="Narration",
                workflow="narration",
                revision_id="project-created",
                mutation_kind="project.create",
                resource_kind="project",
                resource_id="narration-test",
                content_hash="project-hash",
                payload_json="{}",
            )
            db.upsert_audio_studio_section(
                project_row_id=project.id,
                section_id="opening",
                base_revision_id="project-created",
                revision_id="section-created",
                workflow="narration",
                title="Opening",
                body_text="Once upon a time",
                speaker_id=None,
                order_index=0,
                settings_json="{}",
                content_hash="section-hash",
                payload_json="{}",
            )
            yield storage.SectionAudioScope(db, project.id, "opening"), quota
        finally:
            db.close()
    finally:
        await reset_users_db()
        await reset_db_pool()
        reset_settings()


@pytest.fixture
def wav() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setparams((1, 2, 48_000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x01\x02" * 256)
    return buffer.getvalue()


def _request(wav: bytes) -> StageAudioRequest:
    return StageAudioRequest(
        request_key="fixture-stage-request",
        byte_length=len(wav),
        sha256=hashlib.sha256(wav).hexdigest(),
    )


async def _body(wav: bytes) -> AsyncIterator[bytes]:
    yield wav


def _expiry(stage: AudioStudioSectionStageRow) -> datetime:
    return datetime.fromisoformat(stage.expires_at) + timedelta(seconds=1)


def _stage(scope: storage.SectionAudioScope, stage_id: str) -> AudioStudioSectionStageRow:
    return scope.db.get_audio_studio_section_stage(scope.project_row_id, scope.section_id, stage_id)


async def test_denied_quota_does_not_consume_the_staging_budget(
    stage_context: tuple[storage.SectionAudioScope, StorageQuotaService],
    wav: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope, quota = stage_context
    owner_id = int(scope.db.user_id)
    monkeypatch.setattr(storage, "_SECTION_AUDIO_STAGE_BUDGET", len(wav))
    await quota.set_user_quota(owner_id, 0)
    request = _request(wav)
    with pytest.raises(QuotaExceededError):
        await storage.reserve_section_stage(scope, request, quota)

    await quota.set_user_quota(owner_id, 1)
    new_request = request.model_copy(update={"request_key": "replacement-stage-request"})
    stage = await storage.reserve_section_stage(scope, new_request, quota)
    assert stage.state == "reserved"  # nosec B101
    assert (await quota.native_usage(owner_id))["bytes"] == len(wav)  # nosec B101


@pytest.mark.parametrize("operation", ["reserve", "release"])
async def test_stage_reconciles_a_committed_quota_call_after_response_loss(
    stage_context: tuple[storage.SectionAudioScope, StorageQuotaService],
    wav: bytes,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    scope, quota = stage_context
    owner_id = int(scope.db.user_id)
    request = _request(wav)
    method = f"{operation}_native_bytes"
    original = getattr(quota, method)

    async def committed_without_response(*args):
        await original(*args)
        raise TimeoutError("Synthetic lost AuthNZ response")

    if operation == "reserve":
        with monkeypatch.context() as patch:
            patch.setattr(quota, method, committed_without_response)
            with pytest.raises(TimeoutError, match="Synthetic lost AuthNZ response"):
                await storage.reserve_section_stage(scope, request, quota)

        cutoff = datetime.now(UTC) + timedelta(hours=25)
        [pending] = scope.db.list_expired_audio_studio_section_stages(cutoff.isoformat())
        assert pending.state == "pending"
        assert (await quota.native_usage(owner_id))["bytes"] == len(wav)

        recovered = await storage.reserve_section_stage(scope, request, quota)

        assert recovered.stage_id == pending.stage_id
        assert recovered.state == "reserved"
        assert (await quota.native_usage(owner_id))["bytes"] == len(wav)
        return

    stage = await storage.reserve_section_stage(scope, request, quota)
    await storage.write_section_stage(scope, stage.stage_id, _body(wav), quota)
    with monkeypatch.context() as patch:
        patch.setattr(quota, method, committed_without_response)
        assert await storage.sweep_expired_section_audio(scope.db, _expiry(stage), quota) == 0
    assert _stage(scope, stage.stage_id).state == "retired"
    assert (await quota.native_usage(owner_id))["bytes"] == 0

    assert await storage.sweep_expired_section_audio(scope.db, _expiry(stage), quota) == 1
    assert _stage(scope, stage.stage_id).state == "expired"


@pytest.mark.parametrize("operation", ["reserve", "upload"])
async def test_expiry_cannot_reclaim_an_allocation_or_upload_in_progress(
    stage_context: tuple[storage.SectionAudioScope, StorageQuotaService],
    wav: bytes,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    scope, quota = stage_context
    request = _request(wav)
    reached_guard = asyncio.Event()
    finish = asyncio.Event()

    if operation == "reserve":
        original = quota.reserve_native_bytes

        async def reserve_with_pause(*args):
            allocation = await original(*args)
            reached_guard.set()
            await finish.wait()
            return allocation

        monkeypatch.setattr(quota, "reserve_native_bytes", reserve_with_pause)
        work = storage.reserve_section_stage(scope, request, quota)
    else:
        stage = await storage.reserve_section_stage(scope, request, quota)

        async def suspended_upload() -> AsyncIterator[bytes]:
            yield wav[:44]
            reached_guard.set()
            await finish.wait()
            yield wav[44:]

        work = storage.write_section_stage(scope, stage.stage_id, suspended_upload(), quota)

    task = asyncio.create_task(work)
    try:
        await asyncio.wait_for(reached_guard.wait(), timeout=5)
        cutoff = datetime.now(UTC) + timedelta(hours=25)
        [candidate] = scope.db.list_expired_audio_studio_section_stages(cutoff.isoformat())

        assert await storage.sweep_expired_section_audio(scope.db, cutoff, quota) == 0
        assert _stage(scope, candidate.stage_id).state == candidate.state
        assert (await quota.native_usage(int(scope.db.user_id)))["bytes"] == len(wav)
    finally:
        finish.set()
        complete = await task

    assert complete.state == ("reserved" if operation == "reserve" else "uploaded")
    assert await storage.sweep_expired_section_audio(scope.db, _expiry(complete), quota) == 1


async def test_cancelled_upload_holds_the_stage_guard_while_publication_is_running(
    stage_context: tuple[storage.SectionAudioScope, StorageQuotaService],
    wav: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope, quota = stage_context
    stage = await storage.reserve_section_stage(scope, _request(wav), quota)
    loop = asyncio.get_running_loop()
    publishing = asyncio.Event()
    published = asyncio.Event()
    resume = threading.Event()
    publish = storage._publish_file

    def pause_publication(temporary: Path, final: Path) -> None:
        loop.call_soon_threadsafe(publishing.set)
        try:
            if not resume.wait(timeout=5):
                raise TimeoutError("Stage publication did not resume")
            publish(temporary, final)
        finally:
            loop.call_soon_threadsafe(published.set)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "_publish_file", pause_publication)
        upload = asyncio.create_task(storage.write_section_stage(scope, stage.stage_id, _body(wav), quota))
        try:
            await asyncio.wait_for(publishing.wait(), timeout=5)
            upload.cancel()
            await asyncio.sleep(0)
            assert await storage.sweep_expired_section_audio(scope.db, _expiry(stage), quota) == 0  # nosec B101
            assert (await quota.native_usage(int(scope.db.user_id)))["bytes"] == len(wav)  # nosec B101
        finally:
            resume.set()
            await asyncio.wait_for(published.wait(), timeout=5)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(upload, timeout=5)

    retried = await storage.write_section_stage(scope, stage.stage_id, _body(wav), quota)
    assert retried.state == "uploaded"  # nosec B101


async def test_cancelled_upload_stops_waiting_for_the_request_body(
    stage_context: tuple[storage.SectionAudioScope, StorageQuotaService],
    wav: bytes,
) -> None:
    scope, quota = stage_context
    stage = await storage.reserve_section_stage(scope, _request(wav), quota)
    reading = asyncio.Event()
    resume = asyncio.Event()
    closed = asyncio.Event()

    async def paused_body() -> AsyncIterator[bytes]:
        try:
            yield wav[:44]
            reading.set()
            await resume.wait()
            yield wav[44:]
        finally:
            closed.set()

    first = asyncio.create_task(storage.write_section_stage(scope, stage.stage_id, paused_body(), quota))
    try:
        await asyncio.wait_for(reading.wait(), timeout=5)
        first.cancel()
        await asyncio.wait_for(closed.wait(), timeout=5)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(first, timeout=5)
    finally:
        resume.set()
        await asyncio.wait_for(asyncio.gather(first, return_exceptions=True), timeout=5)

    retried = await storage.write_section_stage(scope, stage.stage_id, _body(wav), quota)
    assert retried.state == "uploaded"  # nosec B101


@pytest.mark.parametrize("retry", ["reserve", "upload"])
async def test_retry_reconciles_a_verified_file_left_before_the_stage_commit(
    stage_context: tuple[storage.SectionAudioScope, StorageQuotaService],
    wav: bytes,
    monkeypatch: pytest.MonkeyPatch,
    retry: str,
) -> None:
    scope, quota = stage_context
    request = _request(wav)
    stage = await storage.reserve_section_stage(scope, request, quota)

    def interrupt_before_commit(*args, **kwargs) -> None:
        raise RuntimeError("Synthetic interruption before stage commit")

    with monkeypatch.context() as patch:
        patch.setattr(scope.db, "advance_audio_studio_section_stage", interrupt_before_commit)
        with pytest.raises(RuntimeError, match="Synthetic interruption before stage commit"):
            await storage.write_section_stage(scope, stage.stage_id, _body(wav), quota)
    assert _stage(scope, stage.stage_id).state == "reserved"

    async def unneeded_body() -> AsyncIterator[bytes]:
        pytest.fail("The completed file should be recovered before consuming the upload body")
        yield b""

    if retry == "reserve":
        recovered = await storage.reserve_section_stage(scope, request, quota)
    else:
        recovered = await storage.write_section_stage(scope, stage.stage_id, unneeded_body(), quota)

    assert recovered.stage_id == stage.stage_id
    assert recovered.state == "uploaded"
    assert recovered.wav_info_json is not None
    assert json.loads(recovered.wav_info_json)["sha256"] == request.sha256
    assert (await quota.native_usage(int(scope.db.user_id)))["bytes"] == len(wav)


async def test_failed_unlink_keeps_stage_retired_and_charged_until_retry(
    stage_context: tuple[storage.SectionAudioScope, StorageQuotaService],
    wav: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope, quota = stage_context
    stage = await storage.reserve_section_stage(scope, _request(wav), quota)
    await storage.write_section_stage(scope, stage.stage_id, _body(wav), quota)
    path = DatabasePaths.resolve_audio_studio_section_audio_dir(scope.db.user_id) / f"{stage.stage_id}.wav"
    original_unlink = Path.unlink

    def unlink_with_failure(self: Path, missing_ok: bool = False) -> None:
        if self == path:
            raise PermissionError("Synthetic staged WAV unlink failure")
        original_unlink(self, missing_ok=missing_ok)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", unlink_with_failure)
        assert await storage.sweep_expired_section_audio(scope.db, _expiry(stage), quota) == 0

    assert path.read_bytes() == wav
    assert _stage(scope, stage.stage_id).state == "retired"
    assert (await quota.native_usage(int(scope.db.user_id)))["bytes"] == len(wav)
    with pytest.raises(ValueError, match="section_audio_stage_expired"):
        await storage.write_section_stage(scope, stage.stage_id, _body(wav), quota)

    assert await storage.sweep_expired_section_audio(scope.db, _expiry(stage), quota) == 1
    assert not path.exists()
    assert (await quota.native_usage(int(scope.db.user_id)))["bytes"] == 0
