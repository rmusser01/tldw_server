"""Cancellation and storage-quota behaviour of the ingestion persistence layer.

_PERSISTENCE_NONCRITICAL_EXCEPTIONS once listed asyncio.CancelledError (a
BaseException), so a client disconnect mid-/media/add was logged as a "non-fatal"
quota-check failure and the request kept writing for a client that was gone.

The tuple deliberately keeps HTTPException: inside process_document_like_item a
per-item rejection (SSRF block, per-URL quota) is reported as that item's Error
result, which is the batch contract the /media/add gather, the ingest-jobs worker
and the reading service all consume. Request-level rejections (the aggregate
upload quota) re-raise before the tuple catch and reach the client as 413.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import BackgroundTasks, HTTPException

from tldw_Server_API.app.core.Ingestion_Media_Processing import Upload_Sink as upload_sink
from tldw_Server_API.app.core.Ingestion_Media_Processing import (
    download_utils,
    input_sourcing,
    persistence,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.Upload_Sink import ValidationResult
from tldw_Server_API.app.services import storage_quota_service

pytestmark = pytest.mark.unit

_OVER_QUOTA_INFO = {
    "current_usage_mb": 10,
    "new_size_mb": 1,
    "quota_mb": 10,
    "available_mb": 0,
}


class _FakeDB:
    db_path_str = ":memory:"
    client_id = "test-client"


class _RejectingQuotaService:
    async def check_quota(self, user_id: int, new_bytes: int, raise_on_exceed: bool = False):
        return False, dict(_OVER_QUOTA_INFO)


class _BlockingQuotaService:
    """Parks inside check_quota so the test can cancel the request mid-persistence."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()

    async def check_quota(self, user_id: int, new_bytes: int, raise_on_exceed: bool = False):
        self.entered.set()
        await asyncio.Event().wait()


def _patch_upload(monkeypatch: pytest.MonkeyPatch, quota_service: Any) -> list[str]:
    processed: list[str] = []

    async def fake_save_uploaded_files(_files: list[Any], temp_dir: Path, **_kwargs: Any):
        path = Path(temp_dir) / "doc.txt"
        path.write_text("hello", encoding="utf-8")
        return [{"path": path, "original_filename": "doc.txt"}], []

    async def fake_process_doc_item(*, item_input_ref: str, **_kwargs: Any) -> dict[str, Any]:
        processed.append(item_input_ref)
        return {"status": "Success", "input_ref": item_input_ref, "db_id": 1}

    monkeypatch.setattr(input_sourcing, "save_uploaded_files", fake_save_uploaded_files)
    monkeypatch.setattr(persistence, "process_document_like_item", fake_process_doc_item)
    monkeypatch.setattr(storage_quota_service, "get_storage_quota_service", lambda: quota_service)
    return processed


def _orchestrate(media_type: str = "document", **kwargs: Any) -> Any:
    form_data = SimpleNamespace(
        media_type=media_type,
        urls=[],
        keep_original_file=False,
        perform_chunking=False,
        perform_analysis=False,
        generate_embeddings=False,
    )
    return persistence.add_media_orchestrate(
        background_tasks=BackgroundTasks(),
        form_data=form_data,
        files=[object()],
        db=_FakeDB(),
        current_user=SimpleNamespace(id=1),
        usage_log=SimpleNamespace(log_event=lambda *_args, **_kwargs: None),
        **kwargs,
    )


@pytest.mark.asyncio
async def test_cancelling_add_media_mid_persistence_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "0")
    quota_service = _BlockingQuotaService()
    processed = _patch_upload(monkeypatch, quota_service)

    task = asyncio.create_task(_orchestrate())
    await asyncio.wait_for(quota_service.entered.wait(), timeout=10)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=10)
    assert processed == [], "ingestion kept going after the request was cancelled"


@pytest.mark.asyncio
async def test_over_quota_upload_is_rejected_with_413(monkeypatch: pytest.MonkeyPatch) -> None:
    processed = _patch_upload(monkeypatch, _RejectingQuotaService())

    with pytest.raises(HTTPException) as exc_info:
        await _orchestrate()

    assert exc_info.value.status_code == 413
    assert "Storage quota exceeded" in str(exc_info.value.detail)
    assert processed == []


@pytest.mark.asyncio
async def test_analysis_refusal_does_not_record_upload_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    quota_service = AsyncMock()
    quota_service.check_quota.return_value = (True, {})
    processed = _patch_upload(monkeypatch, quota_service)
    admit_analysis = AsyncMock(side_effect=HTTPException(status_code=429, detail="Monthly token quota exceeded"))
    record_bytes = AsyncMock()
    monkeypatch.setattr(persistence, "_enforce_and_record_media_bytes", record_bytes)
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "0")

    with pytest.raises(HTTPException) as exc_info:
        await _orchestrate(admit_after_duplicate_check=admit_analysis)

    assert exc_info.value.status_code == 429
    admit_analysis.assert_awaited_once()
    record_bytes.assert_not_awaited()
    assert processed == []


@pytest.mark.asyncio
@pytest.mark.parametrize("has_new_item", [False, True])
async def test_batch_records_upload_bytes_once_after_precheck(monkeypatch: pytest.MonkeyPatch, has_new_item: bool) -> None:
    quota_service = AsyncMock()
    quota_service.check_quota.return_value = (True, {})
    _patch_upload(monkeypatch, quota_service)
    admit_analysis = AsyncMock()
    record_bytes = AsyncMock()

    async def batch(**kwargs: Any) -> list[dict[str, Any]]:
        results = [{"status": "Skipped"}, {"status": "Error"}]
        if has_new_item:
            await kwargs["prepare_new_items"]()
            results.append({"status": "Success"})
        return results

    monkeypatch.setattr(persistence, "process_batch_media", batch)
    monkeypatch.setattr(persistence, "_enforce_and_record_media_bytes", record_bytes)
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "0")

    await _orchestrate(media_type="audio", admit_after_duplicate_check=admit_analysis)

    assert admit_analysis.await_count == int(has_new_item)
    record_bytes.assert_awaited_once_with(1, 5)


@pytest.mark.asyncio
async def test_over_quota_url_item_is_reported_as_that_items_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "https://example.com/file.txt"
    downloaded_file = tmp_path / "downloaded.txt"
    downloaded_file.write_text("hello from url", encoding="utf-8")

    async def _fake_download_url_async(**_kwargs: Any) -> Path:
        return downloaded_file

    monkeypatch.setattr(download_utils, "download_url_async", _fake_download_url_async)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Security.url_validation.assert_url_safe",
        lambda _url: None,
    )
    monkeypatch.setattr(
        upload_sink,
        "process_and_validate_file",
        lambda *_a, **_k: ValidationResult(True, file_path=downloaded_file),
    )
    monkeypatch.setattr(
        storage_quota_service,
        "get_storage_quota_service",
        lambda: _RejectingQuotaService(),
    )

    result = await persistence.process_document_like_item(
        item_input_ref=url,
        processing_source=url,
        media_type="document",
        is_url=True,
        form_data=SimpleNamespace(title=None, author=None, keywords=None),
        chunk_options=None,
        temp_dir=tmp_path,
        loop=asyncio.get_running_loop(),
        db_path=":memory:",
        client_id="test-client",
        user_id=1,
    )

    assert result["status"] == "Error"
    assert "Storage quota exceeded" in result["error"]


@pytest.mark.asyncio
async def test_upload_admitted_past_stale_column_when_quotas_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Quotas off: a real StorageQuotaService admits a 5 GB + 1 MB upload although users.storage_quota_mb says 5120."""
    from tldw_Server_API.app.core import config as config_module

    class _Pool:
        """One users row: used 100 MB, stale legacy column 5120."""

        async def fetchone(self, sql: str, user_id: int):
            """Keep legacy usage and the empty retained-storage ledger distinct."""
            assert user_id == 1
            if "native_chat_quota_reservations" in sql:
                return {"bytes": 0, "count": 0}
            assert "users" in sql
            return {"storage_used_mb": 100.0, "storage_quota_mb": 5120}

    monkeypatch.delenv("USAGE_QUOTAS_ENABLED", raising=False)
    monkeypatch.delenv("LIMIT_ENFORCEMENT_ENABLED", raising=False)
    monkeypatch.setattr(
        config_module, "load_comprehensive_config", lambda *a, **k: None
    )
    svc = storage_quota_service.StorageQuotaService(db_pool=_Pool())
    svc._initialized = True
    processed = _patch_upload(monkeypatch, svc)

    async def sparse_upload(_files: list[Any], temp_dir: Path, **_kwargs: Any):
        """Save a sparse 5 GB + 1 MB file."""
        path = Path(temp_dir) / "doc.txt"
        with path.open("wb") as fh:
            fh.truncate(5 * 1024 * 1024 * 1024 + 1024 * 1024)
        return [{"path": path, "original_filename": "doc.txt"}], []

    monkeypatch.setattr(input_sourcing, "save_uploaded_files", sparse_upload)
    await _orchestrate()
    assert processed, "the upload was rejected although quotas are off"


@pytest.fixture()
def one_ingest_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """limits.media_concurrent_jobs = 1 for every user, with a fresh in-memory lease store (TASK-13435)."""
    from tldw_Server_API.app.core.Resource_Governance.governor import MemoryResourceGovernor
    from tldw_Server_API.app.core.Usage import concurrency_quota

    async def _one(_user_id: int, key: str) -> object:
        """A limit of 1 for concurrent media ingests; every other key unset."""
        return 1 if key == "limits.media_concurrent_jobs" else None

    monkeypatch.setattr(concurrency_quota, "user_quota", _one)
    monkeypatch.setattr(concurrency_quota, "_governor", MemoryResourceGovernor(policy_loader=concurrency_quota._QuotaPolicies()))


@pytest.mark.asyncio
async def test_second_ingest_is_refused_while_the_first_runs_and_admitted_once_it_is_cancelled(
    monkeypatch: pytest.MonkeyPatch, one_ingest_at_a_time: None
) -> None:
    """At limit 1 a second /media/add gets 429 before any work; cancelling the first frees the slot."""
    quota_service = _BlockingQuotaService()
    _patch_upload(monkeypatch, quota_service)
    first = asyncio.create_task(_orchestrate())
    await asyncio.wait_for(quota_service.entered.wait(), timeout=10)
    processed = _patch_upload(monkeypatch, _RejectingQuotaService())
    metrics: list[tuple[Any, str]] = []
    monkeypatch.setattr(
        persistence, "_emit_ingestion_request_metric", lambda *, media_type, outcome: metrics.append((media_type, outcome))
    )

    with pytest.raises(HTTPException) as refused:
        await _orchestrate()
    assert metrics == [("document", "error")]
    assert refused.value.status_code == 429
    assert refused.value.detail == "Media ingestion concurrency limit reached."
    assert int(refused.value.headers["Retry-After"]) >= 1

    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(first, timeout=10)
    with pytest.raises(HTTPException) as after_cancel:
        await _orchestrate()
    assert after_cancel.value.status_code == 413
    assert processed == []


@pytest.mark.asyncio
async def test_a_finished_ingest_gives_its_slot_back(monkeypatch: pytest.MonkeyPatch, one_ingest_at_a_time: None) -> None:
    """At limit 1, two ingests one after the other both run: a successful request releases its slot."""

    class _AdmittingQuotaService:
        """A storage quota with room for everything."""

        async def check_quota(self, user_id: int, new_bytes: int, raise_on_exceed: bool = False):
            """Admit the upload."""
            return True, {"current_usage_mb": 0, "new_size_mb": 1, "quota_mb": None, "available_mb": None}

    processed = _patch_upload(monkeypatch, _AdmittingQuotaService())
    await _orchestrate()
    await _orchestrate()
    assert len(processed) == 2


@pytest.mark.asyncio
async def test_a_rejected_ingest_gives_its_slot_back(monkeypatch: pytest.MonkeyPatch, one_ingest_at_a_time: None) -> None:
    """An ingest that fails after admission (413) releases its slot: the next one fails on its own merits, not 429."""
    _patch_upload(monkeypatch, _RejectingQuotaService())
    for _ in range(2):
        with pytest.raises(HTTPException) as exc_info:
            await _orchestrate()
        assert exc_info.value.status_code == 413


@pytest.mark.asyncio
async def test_add_media_hands_the_download_limits_to_every_document(monkeypatch: pytest.MonkeyPatch) -> None:
    """Losing them would lift a Radar paper's size and type limits and its visual-analysis opt-out."""
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "0")
    seen: list[Any] = []

    async def fake_process_doc_item(*, item_input_ref: str, download_options: Any, **_kwargs: Any) -> dict[str, Any]:
        seen.append(download_options)
        return {"status": "Error", "input_ref": item_input_ref, "error": "stop here"}

    _patch_upload(monkeypatch, None)
    monkeypatch.setattr(persistence, "process_document_like_item", fake_process_doc_item)
    options = persistence.DocumentDownloadOptions(max_bytes=10, allow_visual_analysis=False)
    await _orchestrate(download_options=options)
    assert seen == [options]
