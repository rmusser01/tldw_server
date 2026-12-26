"""End-to-end coverage for MCP submission to the media Jobs worker."""

from __future__ import annotations

import asyncio
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import (
    create_media_database,
    fetch_keywords_for_media,
    get_media_by_id,
)
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.media_module import MediaModule
from tldw_Server_API.app.core.MCP_unified.protocol_types import RequestContext

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
SOURCE = "https://example.com/lecture"


@pytest.fixture(autouse=True)
def isolated_ingest(monkeypatch, tmp_path):
    """Use a fresh shared file for all producers, consumers and status readers."""
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("MEDIA_INGEST_JOBS_DEFAULT_QUEUE", "low")
    monkeypatch.delenv("MEDIA_INGEST_JOBS_QUEUE", raising=False)
    monkeypatch.setattr(MediaModule, "_validate_url", lambda self, url: url == SOURCE)


async def submit(owner: str = "47", **options):
    """Submit from an independent MCP module and authenticated request."""
    mod = MediaModule(ModuleConfig(name="media"))
    await mod.on_initialize()
    try:
        return await mod.execute_tool(
            "ingest_media", {"url": SOURCE, **options}, RequestContext(request_id="submit-" + owner, user_id=owner)
        )
    finally:
        await mod.on_shutdown()
        mod.db.close_connection()


async def test_ingest_media_worker_resumes_after_producer_exit(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints.media.ingest_jobs import get_media_ingest_job
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Video import Video_DL_Ingestion_Lib as video
    from tldw_Server_API.app.core.Security import egress
    from tldw_Server_API.app.services.media_ingest_jobs_worker import run_media_ingest_jobs_worker

    options = {"title": "Lecture", "tags": ["science", "lecture"], "priority": "high"}
    receipt = await submit(**options)
    assert receipt["status"] == "queued" and receipt["duplicate"] is False  # nosec B101
    replay = await submit(**options)
    assert replay["duplicate"] is True and replay["job_id"] == receipt["job_id"]  # nosec B101

    reader = JobManager()
    [queued] = reader.list_jobs(domain="media_ingest")
    assert queued["owner_user_id"] == "47" and queued["priority"] < 5  # nosec B101
    assert queued["id"] == receipt["job_id"] and queued["uuid"] == receipt["job_uuid"]  # nosec B101
    assert queued["queue"] == "low"  # nosec B101

    def download(*, download_path: str, **kwargs):
        path = Path(download_path) / "lecture.wav"
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", ""))
            audio.writeframes(bytes(32000))
        return str(path)

    def allow(*args, **kwargs):
        return SimpleNamespace(allowed=True, reason=None)

    monkeypatch.setattr(egress, "evaluate_url_policy", allow)
    monkeypatch.setattr(video, "evaluate_url_policy", allow)
    monkeypatch.setattr(video, "extract_metadata", lambda url, *_: {"url": url, "author": "Speaker"})
    monkeypatch.setattr(video, "download_video", download)
    monkeypatch.setattr(video, "_enforce_download_quota", lambda *_: None)
    monkeypatch.setattr(
        video, "perform_transcription", lambda **_: (None, [{"Time_Start": 0, "Time_End": 1, "Text": "Neutron stars"}])
    )

    stop = asyncio.Event()
    worker = asyncio.create_task(run_media_ingest_jobs_worker(stop))
    try:
        async with asyncio.timeout(20):
            while reader.get_job(receipt["job_id"])["status"] in {"queued", "processing"}:
                await asyncio.sleep(0.05)
    finally:
        stop.set()
        await asyncio.wait_for(worker, timeout=5)

    status = await get_media_ingest_job(
        receipt["job_id"], SimpleNamespace(id=47), SimpleNamespace(roles=[], permissions=[]), reader
    )
    assert status.status == "completed", status.error_message  # nosec B101
    media_id = status.result["media_id"]
    with scoped_context(user_id=47, is_admin=False):
        db = create_media_database(client_id="47", db_path=str(DatabasePaths.get_media_db_path("47")))
        try:
            item = get_media_by_id(db, media_id)
            assert item["owner_user_id"] == 47  # nosec B101
            assert item["title"] == "Lecture" and "Neutron stars" in item["content"]  # nosec B101
            assert set(fetch_keywords_for_media(db, media_id)) >= {"science", "lecture"}  # nosec B101
        finally:
            db.close_connection()

    completed = await submit(**options)
    assert completed["status"] == "completed" and completed["job_id"] == receipt["job_id"]  # nosec B101
    assert len(reader.list_jobs(domain="media_ingest")) == 1  # nosec B101


async def test_ingest_media_replay_is_owner_and_option_specific(monkeypatch):
    from tldw_Server_API.app.core.config import settings

    monkeypatch.setitem(settings, "default_api", "ollama")
    first = await submit()
    second = await submit("48")
    edited = await submit(title="New title")
    assert edited["job_id"] != first["job_id"]  # nosec B101
    analyzed = await submit(process_type="both", priority="low")
    assert len({first["job_id"], second["job_id"], analyzed["job_id"]}) == 3  # nosec B101
    reader = JobManager()
    assert reader.get_job(first["job_id"])["payload"]["options"]["perform_analysis"] is False  # nosec B101
    assert reader.get_job(second["job_id"])["owner_user_id"] == "48"  # nosec B101
    job = reader.get_job(analyzed["job_id"])
    assert job["priority"] > 5  # nosec B101
    assert job["payload"]["options"]["perform_analysis"] is True  # nosec B101
    assert job["payload"]["options"]["api_name"] == "ollama"  # nosec B101


async def test_ingest_media_refuses_analysis_without_provider(monkeypatch):
    from tldw_Server_API.app.core.config import settings

    monkeypatch.setitem(settings, "default_api", "None")
    with pytest.raises(ValueError, match="provider"):
        await submit(process_type="both")
    assert not JobManager().list_jobs(domain="media_ingest")  # nosec B101


async def test_ingest_media_failed_admission_has_no_receipt(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="queue"):
        await submit()


async def test_ingest_media_priority_and_failed_replay(monkeypatch):
    """An urgent job runs first and a retry reports its terminal state."""
    monkeypatch.setenv("MEDIA_INGEST_JOBS_QUEUE", "high")
    low = await submit(priority="low")
    normal = await submit()
    urgent = await submit(priority="high")
    manager = JobManager()
    claim = {"domain": "media_ingest", "queue": "high", "lease_seconds": 120, "worker_id": "test"}
    job = manager.acquire_next_job(**claim)
    assert job["id"] == urgent["job_id"]  # nosec B101
    manager.fail_job(
        job["id"],
        error="Unsupported source",
        retryable=False,
        quarantine=False,
        worker_id="test",
        lease_id=job["lease_id"],
    )
    replay = await submit(priority="high")
    assert replay["duplicate"] and replay["status"] == "failed"  # nosec B101
    assert replay["job_id"] == urgent["job_id"]  # nosec B101
    assert manager.acquire_next_job(**claim)["id"] == normal["job_id"]  # nosec B101
    assert manager.acquire_next_job(**claim)["id"] == low["job_id"]  # nosec B101
