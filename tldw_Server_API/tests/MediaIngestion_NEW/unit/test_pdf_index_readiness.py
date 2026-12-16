"""PDF ingestion must finish requested indexing before publishing the outline."""

import asyncio
from unittest.mock import AsyncMock

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
@pytest.mark.parametrize("indexed", [True, False])
async def test_pdf_job_waits_for_index_before_publishing_saved_media(monkeypatch, tmp_path, indexed):
    """A completed upload must not leave a detached task able to invalidate its outline."""
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.services import media_ingest_jobs_worker as worker

    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setattr(worker.DatabasePaths, "get_media_db_path", lambda _: tmp_path / "media.db")
    monkeypatch.setattr(worker, "_enforce_and_record_media_bytes", AsyncMock())
    monkeypatch.setattr(worker, "async_resolve_chunking_options_and_plan", AsyncMock(return_value=(None, None)))
    monkeypatch.setattr(worker, "process_document_like_item", AsyncMock(return_value={
        "status": "Success", "db_id": 99, "warnings": ["Original warning"],
    }))
    upload = tmp_path / "incoming.pdf"
    upload.write_bytes(b"%PDF-1.7")
    manager = JobManager()
    manager.create_job(
        domain="media_ingest", queue="default", job_type="media_ingest_item", owner_user_id="1",
        payload={"source": str(upload), "source_kind": "file", "input_ref": upload.name,
                 "temp_dir": str(tmp_path), "options": {"media_type": "pdf", "perform_analysis": False,
                                                       "generate_embeddings": True}},
    )
    job = manager.acquire_next_job(domain="media_ingest", queue="default", lease_seconds=120, worker_id="pdf")
    started, release = asyncio.Event(), asyncio.Event()

    async def index(**kwargs):
        started.set()
        await release.wait()
        return indexed

    monkeypatch.setattr(worker, "_schedule_embeddings", index)
    task = asyncio.create_task(worker._handle_job(job, manager, worker._ProgressState()))
    try:
        await asyncio.wait_for(started.wait(), 20)
        state = manager.get_job(job["id"])
        assert not task.done()
        assert state["progress_message"] == "embedding"
        assert 90 < state["progress_percent"] < 100
    finally:
        release.set()
        result = await task
    assert result["media_id"] == 99
    assert result["status"] == ("Success" if indexed else "Warning")
    assert result["warnings"][0] == "Original warning"
    if not indexed:
        assert "text search" in result["warnings"][-1].lower()
