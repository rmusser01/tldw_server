from __future__ import annotations

import errno
import hashlib
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.Local_LLM.llamacpp_acquisition_jobs import (
    LLAMACPP_DOWNLOAD_JOB_TYPE,
)

pytestmark = pytest.mark.unit


class _FakeDownloadStream:
    def __init__(self, chunks: list[bytes], *, total_bytes: int | None = None) -> None:
        self._chunks = chunks
        self.total_bytes = total_bytes

    async def __aenter__(self) -> _FakeDownloadStream:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False

    async def aiter_bytes(self):
        for chunk in self._chunks:
            yield chunk


class _RecordingJobManager:
    def __init__(self, *, status: str = "processing") -> None:
        self.status = status
        self.progress_updates: list[dict[str, Any]] = []
        self.cancelled: list[dict[str, Any]] = []

    def update_job_progress(
        self,
        job_id: int,
        *,
        progress_percent: float | None = None,
        progress_message: str | None = None,
    ) -> bool:
        self.progress_updates.append(
            {
                "job_id": job_id,
                "progress_percent": progress_percent,
                "progress_message": progress_message,
            }
        )
        return True

    def owns_live_lease(self, job_id, lease_id):
        return self.status == "processing"

    def replace_job_payload(self, job_id, *, payload, **guards):
        return self.status == "processing"

    def get_job(self, job_id: int) -> dict[str, Any]:
        return {"id": job_id, "status": self.status}

    def finalize_cancelled(
        self,
        job_id: int,
        *,
        expected_uuid: str,
        reason: str | None = None,
        worker_id: str | None = None,
        lease_id: str | None = None,
    ) -> bool:
        self.cancelled.append(
            {
                "job_id": job_id,
                "reason": reason,
                "expected_uuid": expected_uuid,
                "worker_id": worker_id,
                "lease_id": lease_id,
            }
        )
        self.status = "cancelled"
        return True


def _job_for(final_path: Path, *, payload_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "operation": "download",
        "source_url": "https://example.com/releases/model.gguf",
        "source_label": "Example model",
        "destination_path": str(final_path),
        "expected_sha256": None,
        "expected_size_bytes": None,
        "overwrite": False,
        "register_asset": True,
        "warnings": ["dns warning"],
    }
    if payload_overrides:
        payload.update(payload_overrides)
    return {
        "id": 41,
        "uuid": "job-uuid-41",
        "worker_id": "llamacpp-acquisition-worker",
        "lease_id": "lease-41",
        "job_type": LLAMACPP_DOWNLOAD_JOB_TYPE,
        "payload": payload,
        "status": "processing",
    }


def _asset_payload(path: Path) -> dict[str, object]:
    return {
        "asset_id": "gguf:registered",
        "kind": "gguf",
        "identity_basis": "resolved_path",
        "path": str(path),
        "resolved_path": str(path),
        "display_name": path.name,
        "source": "registered_path",
        "metadata": {},
        "capabilities": ["unknown"],
        "mmproj_asset_ids": [],
        "base_model_asset_ids": [],
        "warnings": [],
    }


def _allow_destination(monkeypatch: pytest.MonkeyPatch, worker: Any, models_dir: Path) -> None:
    monkeypatch.setattr(
        worker.acquisition_service,
        "_read_saved_config",
        lambda: {"models_dir": str(models_dir), "allowed_paths": []},
    )


def _allow_example_dot_com_dns(monkeypatch: pytest.MonkeyPatch, worker: Any) -> None:
    def fake_getaddrinfo(host: str, *_args, **_kwargs):
        if host == "example.com":
            return [(None, None, None, None, ("93.184.216.34", 0))]
        raise AssertionError(f"unexpected host lookup: {host}")

    monkeypatch.setattr(worker.acquisition_service.socket, "getaddrinfo", fake_getaddrinfo)


@pytest.mark.asyncio
async def test_worker_downloads_validates_promotes_registers_and_reports_progress(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from tldw_Server_API.app.services import llamacpp_acquisition_jobs_worker as worker

    content = b"llama-bytes"
    digest = hashlib.sha256(content).hexdigest()
    final_path = tmp_path / "models" / "model.gguf"
    final_path.parent.mkdir()
    _allow_destination(monkeypatch, worker, final_path.parent)
    _allow_example_dot_com_dns(monkeypatch, worker)
    registered: list[Path] = []

    def _register(path: Path):
        registered.append(path)
        return _asset_payload(path)

    monkeypatch.setattr(worker.acquisition_service, "register_completed_download", _register)

    def _stream_factory(url: str, *, timeout_seconds: float):
        assert url == "https://example.com/releases/model.gguf"
        assert timeout_seconds > 0
        return _FakeDownloadStream([content[:5], content[5:]], total_bytes=len(content))

    job_manager = _RecordingJobManager()
    progress = worker._ProgressState()

    result = await worker.process_llamacpp_acquisition_job(
        _job_for(
            final_path,
            payload_overrides={
                "expected_sha256": digest,
                "expected_size_bytes": len(content),
            },
        ),
        job_manager=job_manager,
        progress=progress,
        stream_factory=_stream_factory,
    )

    assert final_path.read_bytes() == content
    assert list(final_path.parent.glob("*.partial")) == []
    assert registered == [final_path]
    assert result["status"] == "ready"
    assert result["asset_id"] == "gguf:registered"
    assert result["bytes"] == len(content)
    assert result["warnings"] == ["dns warning"]
    assert result["progress"]["bytes_downloaded"] == len(content)
    assert result["progress"]["total_bytes"] == len(content)
    assert "source_url" not in result
    assert progress.bytes_downloaded == len(content)
    assert progress.total_bytes == len(content)
    assert any(update["progress_message"] == "downloading" for update in job_manager.progress_updates)


@pytest.mark.asyncio
async def test_worker_checksum_mismatch_removes_partial_and_final_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from tldw_Server_API.app.services import llamacpp_acquisition_jobs_worker as worker

    final_path = tmp_path / "models" / "model.gguf"
    final_path.parent.mkdir()
    _allow_destination(monkeypatch, worker, final_path.parent)
    _allow_example_dot_com_dns(monkeypatch, worker)
    registered: list[Path] = []
    monkeypatch.setattr(
        worker.acquisition_service,
        "register_completed_download",
        lambda path: registered.append(path) or _asset_payload(path),
    )

    def _stream_factory(_url: str, *, timeout_seconds: float):
        del timeout_seconds
        return _FakeDownloadStream([b"wrong-bytes"], total_bytes=len(b"wrong-bytes"))

    with pytest.raises(worker.LlamaCppAcquisitionJobError) as exc_info:
        await worker.process_llamacpp_acquisition_job(
            _job_for(final_path, payload_overrides={"expected_sha256": "0" * 64}),
            job_manager=_RecordingJobManager(),
            progress=worker._ProgressState(),
            stream_factory=_stream_factory,
        )

    assert exc_info.value.retryable is False
    assert "checksum" in str(exc_info.value).lower()
    assert not final_path.exists()
    assert list(final_path.parent.glob("*.partial")) == []
    assert registered == []


@pytest.mark.asyncio
async def test_worker_cancellation_deletes_partial_and_skips_registration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from tldw_Server_API.app.services import llamacpp_acquisition_jobs_worker as worker

    final_path = tmp_path / "models" / "model.gguf"
    final_path.parent.mkdir()
    _allow_destination(monkeypatch, worker, final_path.parent)
    _allow_example_dot_com_dns(monkeypatch, worker)
    registered: list[Path] = []
    monkeypatch.setattr(
        worker.acquisition_service,
        "register_completed_download",
        lambda path: registered.append(path) or _asset_payload(path),
    )

    def _stream_factory(_url: str, *, timeout_seconds: float):
        del timeout_seconds
        return _FakeDownloadStream([b"first", b"second"], total_bytes=len(b"firstsecond"))

    calls = 0

    def _cancel_check() -> bool:
        nonlocal calls
        calls += 1
        return calls > 1

    job_manager = _RecordingJobManager()
    result = await worker.process_llamacpp_acquisition_job(
        _job_for(final_path),
        job_manager=job_manager,
        progress=worker._ProgressState(),
        stream_factory=_stream_factory,
        cancel_check=_cancel_check,
    )

    assert result == {}
    assert not final_path.exists()
    assert list(final_path.parent.glob("*.partial")) == []
    assert registered == []
    assert job_manager.cancelled == [
        {
            "job_id": 41,
            "reason": "cancel requested during download",
            "expected_uuid": "job-uuid-41",
            "worker_id": "llamacpp-acquisition-worker",
            "lease_id": "lease-41",
        }
    ]


@pytest.mark.asyncio
async def test_worker_cancel_check_error_falls_back_to_jobs_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from tldw_Server_API.app.services import llamacpp_acquisition_jobs_worker as worker

    final_path = tmp_path / "models" / "model.gguf"
    final_path.parent.mkdir()
    _allow_destination(monkeypatch, worker, final_path.parent)
    _allow_example_dot_com_dns(monkeypatch, worker)

    def _stream_factory(_url: str, *, timeout_seconds: float):
        del timeout_seconds
        raise AssertionError("download should not start when Jobs status is cancelled")

    def _cancel_check() -> bool:
        raise RuntimeError("transient cancel callback failure")

    job_manager = _RecordingJobManager(status="cancelled")
    result = await worker.process_llamacpp_acquisition_job(
        _job_for(final_path),
        job_manager=job_manager,
        progress=worker._ProgressState(),
        stream_factory=_stream_factory,
        cancel_check=_cancel_check,
    )

    assert result == {}
    assert not final_path.exists()
    assert list(final_path.parent.glob("*.partial")) == []
    assert job_manager.cancelled == [
        {
            "job_id": 41,
            "reason": "cancel requested before download",
            "expected_uuid": "job-uuid-41",
            "worker_id": "llamacpp-acquisition-worker",
            "lease_id": "lease-41",
        }
    ]


@pytest.mark.asyncio
async def test_worker_throttles_small_chunk_progress_updates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from tldw_Server_API.app.services import llamacpp_acquisition_jobs_worker as worker

    final_path = tmp_path / "models" / "model.gguf"
    final_path.parent.mkdir()
    _allow_destination(monkeypatch, worker, final_path.parent)
    _allow_example_dot_com_dns(monkeypatch, worker)
    chunks = [b"x"] * 20

    def _stream_factory(_url: str, *, timeout_seconds: float):
        del timeout_seconds
        return _FakeDownloadStream(chunks, total_bytes=1_000_000_000)

    job_manager = _RecordingJobManager()
    progress = worker._ProgressState()
    result = await worker.process_llamacpp_acquisition_job(
        _job_for(final_path, payload_overrides={"register_asset": False}),
        job_manager=job_manager,
        progress=progress,
        stream_factory=_stream_factory,
    )

    downloading_updates = [
        update for update in job_manager.progress_updates if update["progress_message"] == "downloading"
    ]
    assert len(downloading_updates) == 1
    assert job_manager.progress_updates[-1]["progress_message"] == "completed"
    assert progress.bytes_downloaded == len(chunks)
    assert result["bytes"] == len(chunks)


@pytest.mark.asyncio
async def test_worker_existing_destination_without_overwrite_fails_terminally(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from tldw_Server_API.app.services import llamacpp_acquisition_jobs_worker as worker

    final_path = tmp_path / "models" / "model.gguf"
    final_path.parent.mkdir()
    _allow_destination(monkeypatch, worker, final_path.parent)
    _allow_example_dot_com_dns(monkeypatch, worker)
    final_path.write_bytes(b"existing")

    def _stream_factory(_url: str, *, timeout_seconds: float):
        del timeout_seconds
        raise AssertionError("download should not start when destination exists")

    with pytest.raises(worker.LlamaCppAcquisitionJobError) as exc_info:
        await worker.process_llamacpp_acquisition_job(
            _job_for(final_path),
            job_manager=_RecordingJobManager(),
            progress=worker._ProgressState(),
            stream_factory=_stream_factory,
        )

    assert exc_info.value.retryable is False
    assert "already exists" in str(exc_info.value).lower()
    assert final_path.read_bytes() == b"existing"
    assert list(final_path.parent.glob("*.partial")) == []


@pytest.mark.asyncio
async def test_worker_errors_never_echo_source_url_credentials(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from tldw_Server_API.app.services import llamacpp_acquisition_jobs_worker as worker

    final_path = tmp_path / "models" / "model.gguf"
    final_path.parent.mkdir()
    _allow_destination(monkeypatch, worker, final_path.parent)

    with pytest.raises(worker.LlamaCppAcquisitionJobError) as exc_info:
        await worker.process_llamacpp_acquisition_job(
            _job_for(
                final_path,
                payload_overrides={
                    "source_url": "https://user:pass@example.com/releases/model.gguf?token=secret",
                    "source_label": "bad source",
                },
            ),
            job_manager=_RecordingJobManager(),
            progress=worker._ProgressState(),
            stream_factory=lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("download should not start")
            ),
        )

    message = str(exc_info.value)
    assert "user" not in message
    assert "pass" not in message
    assert "secret" not in message
    assert "token=secret" not in message
    assert not final_path.exists()
    assert list(final_path.parent.glob("*.partial")) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("error_number", [errno.ENOSPC, errno.EDQUOT], ids=["disk-full", "quota-exceeded"])
@pytest.mark.parametrize("failure_phase", ["prepare", "write", "promote"])
async def test_worker_model_storage_failure_is_terminal_and_preserves_existing_asset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error_number: int,
    failure_phase: str,
) -> None:
    from tldw_Server_API.app.services import llamacpp_acquisition_jobs_worker as worker

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    final_path = models_dir / "model.gguf"
    final_path.write_bytes(b"retained model")
    partial = worker.acquisition_service.partial_download_path(final_path, worker.publication.attempt_token(_job_for(final_path)))
    _allow_destination(monkeypatch, worker, models_dir)
    _allow_example_dot_com_dns(monkeypatch, worker)
    registered = []
    monkeypatch.setattr(worker.acquisition_service, "register_completed_download", lambda path: registered.append(path))
    opened, replaced, mkdir = Path.open, Path.replace, Path.mkdir
    stream_calls = []

    class FailingWrite:
        def __init__(self, handle):
            self.handle = handle
            self.writes = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self.handle.__exit__(*args)

        def write(self, data):
            self.writes += 1
            if self.writes == 2:
                raise OSError(error_number, "bounded storage failure")
            return self.handle.write(data)

    def fault_open(path, mode="r", *args, **kwargs):
        handle = opened(path, mode, *args, **kwargs)
        return FailingWrite(handle) if path == partial and mode == "wb" else handle

    def fault_replace(path, target):
        if path == partial:
            raise OSError(error_number, "bounded storage failure")
        return replaced(path, target)

    def fault_mkdir(path, *args, **kwargs):
        if path == models_dir:
            raise OSError(error_number, "bounded storage failure")
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(
        Path,
        {"prepare": "mkdir", "write": "open", "promote": "replace"}[failure_phase],
        {"prepare": fault_mkdir, "write": fault_open, "promote": fault_replace}[failure_phase],
    )

    def stream_factory(_url, *, timeout_seconds):
        stream_calls.append(timeout_seconds)
        return _FakeDownloadStream([b"a", b"b"], total_bytes=2)

    with pytest.raises(worker.LlamaCppAcquisitionJobError, match="[Ii]nsufficient.*storage") as caught:
        await worker.process_llamacpp_acquisition_job(
            _job_for(final_path, payload_overrides={"overwrite": True}),
            job_manager=_RecordingJobManager(),
            stream_factory=stream_factory,
        )
    assert (
        caught.value.retryable,
        caught.value.failure_code,
        partial.exists(),
        final_path.read_bytes(),
        registered,
        len(stream_calls),
    ) == (False, "insufficient_storage", False, b"retained model", [], 0 if failure_phase == "prepare" else 1)  # nosec B101 -- storage failure preserves the old asset and bounds work.


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapped", [False, True], ids=["raw-os-error", "download-error"])
async def test_worker_preserves_non_storage_error_retry_behavior(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    wrapped: bool,
) -> None:
    from tldw_Server_API.app.services import llamacpp_acquisition_jobs_worker as worker

    final_path = tmp_path / "models" / "model.gguf"
    final_path.parent.mkdir()
    _allow_destination(monkeypatch, worker, final_path.parent)
    _allow_example_dot_com_dns(monkeypatch, worker)
    original = OSError(errno.EIO, "unrelated I/O failure")

    async def fail_download(*args, **kwargs):
        if wrapped:
            raise worker.acquisition_service.LlamaCppDownloadError("Download failed.") from original
        raise original

    monkeypatch.setattr(worker.acquisition_service, "download_to_partial", fail_download)
    expected = worker.LlamaCppAcquisitionJobError if wrapped else OSError
    with pytest.raises(expected) as caught:
        await worker.process_llamacpp_acquisition_job(_job_for(final_path), job_manager=_RecordingJobManager())
    if wrapped:
        assert (caught.value.retryable, caught.value.failure_code) == (True, "download_failed")  # nosec B101 -- retain ordinary download retries.
    else:
        assert caught.value is original  # nosec B101 -- unrelated raw errors keep their existing SDK behavior.


@pytest.mark.asyncio
async def test_checksum_allows_lease_renewal_before_publication(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Require a live event loop while the worker verifies a staged model."""
    import asyncio
    import threading

    from tldw_Server_API.app.services import llamacpp_acquisition_jobs_worker as worker

    final = tmp_path / "model.gguf"
    _allow_destination(monkeypatch, worker, tmp_path)
    _allow_example_dot_com_dns(monkeypatch, worker)
    content = b"abc" * 400_000
    job = _job_for(
        final,
        payload_overrides={
            "expected_sha256": hashlib.sha256(content).hexdigest(),
            "expected_size_bytes": len(content),
            "register_asset": False,
        },
    )
    loop = asyncio.get_running_loop()
    hashing = asyncio.Event()
    renewed = threading.Event()
    verified = []
    checksum = worker.acquisition_service.download_sha256

    def stalled_checksum(path: Path) -> str:
        loop.call_soon_threadsafe(hashing.set)
        assert renewed.wait(timeout=5), "the lease could not renew while hashing"
        verified.append(path)
        return checksum(path)

    class Manager(_RecordingJobManager):
        def renew_job_lease(self, **kwargs: Any) -> bool:
            assert asyncio.get_running_loop() is loop
            assert kwargs["lease_id"] == job["lease_id"]
            assert not final.exists()
            renewed.set()
            return True

    async def wait_for_hash(_delay: float) -> None:
        await hashing.wait()

    monkeypatch.setattr(worker.acquisition_service, "download_sha256", stalled_checksum)
    manager = Manager()
    sdk = worker.WorkerSDK(manager, worker._build_worker_config(worker_id=job["worker_id"], queue="default"))
    sdk._max_iters = 1
    sdk._sleep = wait_for_hash
    heartbeat = asyncio.create_task(sdk._auto_renew(job))
    try:
        await worker.process_llamacpp_acquisition_job(
            job,
            job_manager=manager,
            stream_factory=lambda *_args, **_kwargs: _FakeDownloadStream([content]),
        )
        await asyncio.wait_for(heartbeat, timeout=5)
    finally:
        heartbeat.cancel()
        await asyncio.gather(heartbeat, return_exceptions=True)
    assert len(verified) == 1
    assert final.read_bytes() == content
