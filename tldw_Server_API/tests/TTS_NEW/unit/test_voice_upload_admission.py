"""Voice-library admission across async requests and independent API workers."""

import asyncio
import multiprocessing
import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from tldw_Server_API.app.core.TTS import voice_manager as vm


def _library(root: Path, owner: int) -> Path:
    path = root / str(owner)
    for folder in ("uploads", "processed", "temp"):
        (path / folder).mkdir(parents=True, exist_ok=True)
    return path


def _manager(root: Path) -> vm.VoiceManager:
    manager = vm.VoiceManager()
    manager.get_user_voices_path = lambda user_id: _library(root, user_id)
    manager._is_persistent_registry_enabled = lambda: False
    manager._get_audio_duration = AsyncMock(return_value=5.0)
    return manager


async def _upload(manager: vm.VoiceManager, owner: int = 1) -> vm.VoiceUploadResponse:
    return await manager.upload_voice(
        owner, b"sample", "input.wav", vm.VoiceUploadRequest(name="test", provider="higgs")
    )


async def _convert(source: Path, target: Path, provider: str) -> Path:
    target.write_bytes(source.read_bytes())
    return target


def _compete(root: Path, barrier, results) -> None:
    """Run the production admission path in a fresh process for each side of the race."""

    async def run() -> None:
        manager = _manager(root)

        async def convert(source: Path, target: Path, provider: str) -> Path:
            await asyncio.sleep(0.1)
            target.write_bytes(b"expanded" if owner == 4 else source.read_bytes())
            return target

        manager._process_for_provider = convert
        with patch.object(vm, "get_storage_service", AsyncMock()):
            for owner in (1, 2, 3, 4):
                barrier.wait(timeout=30)
                try:
                    await _upload(manager, owner)
                except vm.VoiceQuotaExceededError:
                    results.put((owner, False))
                else:
                    results.put((owner, True))

            # Keep one converter per process live while each worker tries to
            # claim a third slot. Both attempts must see the same full owner.
            started = asyncio.Event()
            release = asyncio.Event()

            async def hold(source: Path, target: Path, provider: str) -> Path:
                started.set()
                await release.wait()
                return await _convert(source, target, provider)

            manager._process_for_provider = hold
            held = asyncio.create_task(_upload(manager, 5))
            await asyncio.wait_for(started.wait(), timeout=10)
            barrier.wait(timeout=30)
            manager._process_for_provider = _convert
            try:
                await _upload(manager, 5)
            except vm.VoiceQuotaExceededError:
                results.put((5, False))
            else:
                results.put((5, True))
            barrier.wait(timeout=30)
            release.set()
            await held

    asyncio.run(run())


def test_independent_workers_cannot_both_take_last_capacity(tmp_path):
    """Import existing files, then race for hourly, count, estimated and actual bytes."""
    for i in range(4):
        (_library(tmp_path, 1) / "uploads" / f"existing{i}.wav").touch()
    for i in range(49):
        (_library(tmp_path, 2) / "processed" / f"existing{i}.wav").touch()
    # One 12-byte pair fits. In the second case both estimates fit but only
    # one expanded 14-byte pair can be retained.
    for owner, remaining in ((3, 12), (4, 26)):
        with (_library(tmp_path, owner) / "imported.dat").open("wb") as existing:
            existing.truncate(500 * 1024 * 1024 - remaining)

    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    results = ctx.Queue()
    workers = [ctx.Process(target=_compete, args=(tmp_path, barrier, results)) for _ in range(2)]
    for worker in workers:
        worker.start()
    try:
        for worker in workers:
            worker.join(timeout=60)
            assert worker.exitcode == 0
        outcomes = [results.get(timeout=3) for _ in range(10)]
        assert [ok for user, ok in outcomes if user == 5] == [False, False]
        for owner in (1, 2, 3, 4):
            assert sorted(ok for user, ok in outcomes if user == owner) == [False, True]
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()


@pytest.mark.asyncio
async def test_processing_slots_follow_live_converters_and_release_on_cancel(tmp_path, monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()
    active = 0

    async def slow(source, target, provider):
        nonlocal active
        active += 1
        try:
            if active == 2:
                started.set()
            await _convert(source, target, provider)
            await release.wait()
            return target
        finally:
            active -= 1

    monkeypatch.setattr(vm, "get_storage_service", AsyncMock())
    tasks = []
    for _ in range(2):
        manager = _manager(tmp_path)
        manager._process_for_provider = slow
        tasks.append(asyncio.create_task(_upload(manager)))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        other = _manager(tmp_path)
        other._process_for_provider = _convert
        with pytest.raises(vm.VoiceQuotaExceededError, match="concurrent"):
            await _upload(other)
        await asyncio.wait_for(_upload(other, owner=2), timeout=5)
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[0]
        await _upload(other)
        release.set()
        await tasks[1]
        for folder in ("uploads", "processed"):
            assert len(list((tmp_path / "1" / folder).iterdir())) == 2
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_expansion_and_registration_failures_release_capacity(tmp_path, monkeypatch):
    """Local bytes include both copies. Generated-file accounting charges only the output."""
    storage = AsyncMock()
    monkeypatch.setattr(vm, "get_storage_service", AsyncMock(return_value=storage))
    monkeypatch.setitem(vm.VOICE_RATE_LIMITS, "total_storage_mb", 12 / 1024**2)
    monkeypatch.setitem(vm.VOICE_RATE_LIMITS, "upload_per_hour", 1)
    manager = _manager(tmp_path)

    async def expand(source, target, provider):
        target.write_bytes(b"expanded")
        return target

    manager._process_for_provider = expand
    with pytest.raises(vm.VoiceQuotaExceededError, match="Storage"):
        await _upload(manager)
    storage.register_generated_file.assert_not_awaited()
    manager._process_for_provider = _convert
    storage.register_generated_file.side_effect = RuntimeError("failed")
    with pytest.raises(vm.VoiceProcessingError, match="failed"):
        await _upload(manager)
    storage.register_generated_file.side_effect = None
    await _upload(manager)
    assert storage.register_generated_file.await_args.kwargs["file_size_bytes"] == 6
    # Deleting an upload does not reset the hourly limit for a new worker.
    for folder in ("uploads", "processed"):
        for item in (tmp_path / "1" / folder).iterdir():
            item.unlink()
    with pytest.raises(vm.VoiceQuotaExceededError, match="hour"):
        await _upload(_manager(tmp_path))
    for marker in (tmp_path / "1" / ".admission").glob("*.done"):
        os.utime(marker, (1, 1))
    await _upload(manager)


def _abandon_conversion(root: Path) -> None:
    """Leave a real leased staging area behind when the owning process exits."""
    manager = _manager(root)
    admission = vm.VoiceUploadAdmission(
        manager.get_user_voices_path(1), vm.VOICE_RATE_LIMITS, vm.VoiceFileValidator.ALLOWED_EXTENSIONS
    )
    staging = admission.reserve("dead-worker", 10)
    (staging / "partial.wav").write_bytes(b"unfinished")
    # FileLock owns a raw descriptor, closed by the OS on process exit.


@pytest.mark.asyncio
async def test_dead_worker_staging_reclaimed_before_admission(tmp_path, monkeypatch):
    worker = multiprocessing.get_context("spawn").Process(target=_abandon_conversion, args=(tmp_path,))
    worker.start()
    worker.join(timeout=30)
    assert worker.exitcode == 0
    state = tmp_path / "1" / ".admission"
    assert list(state.glob("*.pending/partial.wav"))
    monkeypatch.setitem(vm.VOICE_RATE_LIMITS, "concurrent_processing", 1)
    monkeypatch.setattr(vm, "get_storage_service", AsyncMock())
    manager = _manager(tmp_path)
    manager._process_for_provider = _convert
    await _upload(manager)
    assert not list(state.glob("*.pending"))


@pytest.mark.asyncio
async def test_local_bytes_reject_before_conversion_and_after_metadata(tmp_path, monkeypatch):
    monkeypatch.setitem(vm.VOICE_RATE_LIMITS, "total_storage_mb", 12 / 1024**2)
    storage = AsyncMock()
    storage.get_generated_files_repo.return_value.list_files.return_value = ([], 0)
    monkeypatch.setattr(vm, "get_storage_service", AsyncMock(return_value=storage))
    manager = _manager(tmp_path)
    manager._process_for_provider = AsyncMock(side_effect=_convert)
    root = manager.get_user_voices_path(1)
    imported = root / "other.dat"
    imported.write_bytes(b"x")
    with pytest.raises(vm.VoiceQuotaExceededError, match="Storage"):
        await _upload(manager)
    manager._process_for_provider.assert_not_awaited()
    imported.unlink()
    with pytest.raises(vm.VoiceQuotaExceededError, match="Storage"):
        await manager.upload_voice(
            1, b"sample", "input.wav", vm.VoiceUploadRequest(name="test", provider="higgs", reference_text="hello")
        )
    for folder in ("uploads", "processed"):
        assert not list((root / folder).iterdir())
    # Metadata writers can retain a stable lock inode across removal.
    for entry in (root / "metadata").iterdir():
        assert entry.suffix == ".lock" and entry.stat().st_size == 0
    await _upload(manager)


def test_admission_scans_ignore_concurrently_vanished_files(tmp_path, monkeypatch):
    root = tmp_path / "voices"
    (root / "uploads").mkdir(parents=True)
    (root / "processed").mkdir(parents=True)
    (root / ".admission").mkdir(parents=True)
    upload_file = root / "uploads" / "gone_sample.wav"
    upload_file.write_bytes(b"12345")
    marker = root / ".admission" / "gone.done"
    marker.write_text("1", encoding="utf-8")

    admission = vm.VoiceUploadAdmission(root, vm.VOICE_RATE_LIMITS, vm.VoiceFileValidator.ALLOWED_EXTENSIONS)
    orig_lstat = Path.lstat

    def racing_lstat(self: Path, *args, **kwargs):
        if self in (upload_file, marker):
            raise FileNotFoundError(str(self))
        return orig_lstat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", racing_lstat)
    assert admission._recent() == 0
    assert admission._library_bytes() == 0


@pytest.mark.asyncio
async def test_upload_rollback_unregisters_before_release_and_cleans_up_if_release_raises(tmp_path, monkeypatch):
    storage = AsyncMock()
    storage.get_generated_files_repo.return_value.list_files.return_value = ([], 0)
    monkeypatch.setattr(vm, "get_storage_service", AsyncMock(return_value=storage))
    manager = _manager(tmp_path)
    manager._process_for_provider = AsyncMock(side_effect=_convert)

    events: list[str] = []
    orig_unregister = manager._unregister_voice_clone_generated_files
    orig_remove = manager.registry.remove_voice
    orig_delete = manager._delete_persisted_voice

    async def tracked_unregister(**kwargs):
        events.append("unregister")
        return await orig_unregister(**kwargs)

    async def tracked_remove(uid, vid):
        events.append("remove_voice")
        return await orig_remove(uid, vid)

    async def tracked_delete(uid, vid):
        events.append("delete_persisted")
        return await orig_delete(uid, vid)

    monkeypatch.setattr(manager, "_unregister_voice_clone_generated_files", tracked_unregister)
    monkeypatch.setattr(manager.registry, "remove_voice", tracked_remove)
    monkeypatch.setattr(manager, "_delete_persisted_voice", tracked_delete)

    orig_complete = vm.VoiceUploadAdmission.complete
    orig_release = vm.VoiceUploadAdmission.release

    def fail_complete(self):
        raise vm.UploadRejected("quota after metadata")

    def fail_release(self, committed: bool):
        events.append("release")
        orig_release(self, committed)
        raise OSError("release disk error")

    monkeypatch.setattr(vm.VoiceUploadAdmission, "complete", fail_complete)
    monkeypatch.setattr(vm.VoiceUploadAdmission, "release", fail_release)

    with pytest.raises(OSError, match="release disk error"):
        await manager.upload_voice(
            1, b"sample", "input.wav", vm.VoiceUploadRequest(name="test", provider="higgs", reference_text="hello")
        )

    assert events.index("unregister") < events.index("release")
    assert "remove_voice" in events and "delete_persisted" in events
    assert [v for v in await manager.list_user_voices(1) if v.voice_id != vm.DEFAULT_NEUTTS_VOICE_ID] == []
    _ = orig_complete


@pytest.mark.asyncio
async def test_upload_validates_known_size_before_admission_and_reserves_provider_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(vm, "get_storage_service", AsyncMock())
    monkeypatch.setitem(vm.VOICE_RATE_LIMITS, "total_storage_mb", 1)
    manager = _manager(tmp_path)
    manager._process_for_provider = _convert

    with pytest.raises(vm.VoiceProcessingError, match="empty") as empty_exc:
        await manager.upload_voice(1, b"", "input.wav", vm.VoiceUploadRequest(name="empty", provider="higgs"))
    assert not isinstance(empty_exc.value, vm.VoiceQuotaExceededError)

    provider_limit = vm.VoiceFileValidator.size_limit("higgs")
    oversized = type("SizedStream", (), {"size": provider_limit + 1, "read": AsyncMock(return_value=b"")})()
    with pytest.raises(vm.VoiceProcessingError, match="exceeds limit") as big_exc:
        await manager.upload_voice(1, oversized, "input.wav", vm.VoiceUploadRequest(name="big", provider="higgs"))
    assert not isinstance(big_exc.value, vm.VoiceQuotaExceededError)

    reserved_args: list[int] = []
    orig_reserve = vm.VoiceUploadAdmission.reserve

    def capture_reserve(self, voice_id: str, original_bytes: int):
        reserved_args.append(original_bytes)
        return orig_reserve(self, voice_id, original_bytes)

    monkeypatch.setattr(vm.VoiceUploadAdmission, "reserve", capture_reserve)
    monkeypatch.setitem(vm.VOICE_RATE_LIMITS, "total_storage_mb", 500)
    chunks = iter([b"sample", b""])

    class UnsizedStream:
        async def read(self, _size: int) -> bytes:
            return next(chunks)

    await manager.upload_voice(1, UnsizedStream(), "input.wav", vm.VoiceUploadRequest(name="stream", provider="higgs"))
    assert reserved_args == [provider_limit]


def test_release_removes_published_files_even_when_guard_lock_fails(tmp_path, monkeypatch):
    root = tmp_path / "voices"
    root.mkdir()
    admission = vm.VoiceUploadAdmission(root, vm.VOICE_RATE_LIMITS, vm.VoiceFileValidator.ALLOWED_EXTENSIONS)
    staging = admission.reserve("voice.with.dots", 10)
    original = staging / "voice.with.dots_input.wav"
    output = staging / "voice.with.dots.wav"
    original.write_bytes(b"orig")
    output.write_bytes(b"proc")
    published = admission.publish(original, output)
    assert published.exists()
    assert admission.original is not None and admission.original.exists()

    class FailingGuard:
        def __enter__(self):
            raise TimeoutError("library.lock timeout")

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(admission, "guard", FailingGuard())
    with pytest.raises(TimeoutError, match="library.lock timeout"):
        admission.release(success=False)
    assert not published.exists()
    assert not admission.original.exists()
    probe = vm.VoiceUploadAdmission(root, vm.VOICE_RATE_LIMITS, vm.VoiceFileValidator.ALLOWED_EXTENSIONS)
    assert probe._pending() == {}
