"""PDF visual detections through authenticated media upload and the media Jobs worker."""

import asyncio
from types import SimpleNamespace

import pymupdf
import pytest

from tldw_Server_API.app.api.v1.endpoints.media import ingest_jobs
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.Ingestion_Media_Processing import visual_ingestion
from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerSDK
from tldw_Server_API.app.services import media_ingest_jobs_worker as worker
from tldw_Server_API.tests.MediaIngestion_NEW.integration.test_email_authenticated_access import (
    authenticated_email as _authenticated_users,
)

authenticated_users = _authenticated_users
pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.mark.parametrize("queued", [False, True], ids=["media-add", "media-ingest-job"])
async def test_pdf_visuals_are_persisted_for_the_upload_owner(authenticated_users, monkeypatch, tmp_path, queued):
    env = authenticated_users
    alice, bob = env.users
    monkeypatch.setenv("VISUAL_RAG_ENABLE", "true")
    monkeypatch.setenv("VISUAL_RAG_MAX_IMAGES_PER_MEDIA", "1")
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.sqlite"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    visual_ingestion._visual_rag_settings.cache_clear()
    env.app.include_router(ingest_jobs.router, prefix="/api/v1/media")

    detections = [{"label": "table", "score": score, "bbox": [1, 2, 3, 4]} for score in [0.9, 0.4]]
    backend = SimpleNamespace(
        name="local-test",
        process_pdf=lambda _path, **_kw: SimpleNamespace(extra={"by_page": [{"page": 1, "detections": detections}]}),
    )
    monkeypatch.setattr(pdf, "_get_vlm_backend", lambda _name: backend)
    with pymupdf.open() as document:
        document.new_page().insert_text((60, 80), "An offline PDF with one table.")
        raw = document.tobytes()
    key = await env.manager.create_api_key(user_id=alice.id, name="visual-write", scope="write")
    form = {
        "media_type": "pdf",
        "title": "Report already exists in the bibliography",
        "perform_analysis": "false",
        "perform_chunking": "false",
        "generate_embeddings": "false",
    }
    url = "/api/v1/media/ingest/jobs" if queued else "/api/v1/media/add"
    try:
        response = await env.client.post(
            url,
            files={"files": ("tables.pdf", raw, "application/pdf")},
            headers={"X-API-KEY": key["key"]},
            data=form,
        )
        assert response.status_code == 200, response.text
        if queued:
            manager = worker._jobs_manager()
            job_id = response.json()["jobs"][0]["id"]
            queued_job = manager.get_job(job_id)
            sdk = WorkerSDK(
                manager, worker._build_worker_config(worker_id="pdf-visual-test", queue=queued_job["queue"])
            )

            async def handle(job):
                try:
                    return await worker._handle_job(job, manager, worker._ProgressState())
                finally:
                    sdk.stop()

            await asyncio.wait_for(sdk.run(handler=handle), timeout=15)
            completed = manager.get_job(job_id)
            assert completed["status"] == "completed", completed.get("error")
            media_id = completed["result"]["media_id"]
        else:
            media_id = response.json()["results"][0]["db_id"]

        assert media_id
        with managed_media_database(str(alice.id), db_path=str(alice.path), initialize=False) as db:
            assert "An offline PDF" in db.get_media_by_id(media_id)["content"]
            rows = db.list_visual_documents_for_media(media_id)
            assert [(row["caption"], row["page_number"], row["media_id"]) for row in rows] == [
                ("Detected table", 1, media_id)
            ]
            original_rows = rows
        if not queued:
            for overwrite in ("false", "true"):
                replay = await env.client.post(
                    url,
                    files={"files": ("tables.pdf", raw, "application/pdf")},
                    headers={"X-API-KEY": key["key"]},
                    data={**form, "overwrite_existing": overwrite},
                )
                assert replay.status_code == 200, replay.text
                assert replay.json()["results"][0]["db_id"] == media_id
            with managed_media_database(str(alice.id), db_path=str(alice.path), initialize=False) as db:
                assert db.list_visual_documents_for_media(media_id, include_deleted=True) == original_rows
        with managed_media_database(str(bob.id), db_path=str(bob.path), initialize=False) as db:
            assert db.list_visual_documents_for_media(media_id) == []
    finally:
        visual_ingestion._visual_rag_settings.cache_clear()


@pytest.mark.parametrize("mode", ["disabled", "empty", "failed-media-write", "failed-visual-write", "document"])
async def test_ingestion_without_a_saved_pdf_scan_creates_no_visuals(authenticated_users, monkeypatch, mode):
    env = authenticated_users
    owner = env.users[0]
    monkeypatch.setenv("VISUAL_RAG_ENABLE", "false" if mode == "disabled" else "true")
    visual_ingestion._visual_rag_settings.cache_clear()
    calls = []

    def detect(_path, **_kwargs):
        calls.append(1)
        detections = [] if mode == "empty" else [{"label": "table", "score": 1, "bbox": [1, 2, 3, 4]}]
        return SimpleNamespace(extra={"by_page": [{"page": 1, "detections": detections}]})

    monkeypatch.setattr(pdf, "_get_vlm_backend", lambda _name: SimpleNamespace(name="offline", process_pdf=detect))
    with managed_media_database(str(owner.id), db_path=str(owner.path), initialize=False) as db:
        if mode == "failed-media-write":
            with db.transaction() as conn:
                conn.execute("""CREATE TRIGGER reject_pdf BEFORE INSERT ON Media WHEN NEW.type='pdf'
                                BEGIN SELECT RAISE(ABORT, 'test rejected PDF write'); END""")
        if mode == "failed-visual-write":
            with db.transaction() as conn:
                conn.execute("""CREATE TRIGGER reject_visual BEFORE INSERT ON VisualDocuments
                                BEGIN SELECT RAISE(ABORT, 'test rejected visual write'); END""")
    with pymupdf.open() as document:
        document.new_page().insert_text((60, 80), "A second report with a table.")
        raw = document.tobytes()
    key = await env.manager.create_api_key(user_id=owner.id, name="visual-write", scope="write")
    is_plain = mode == "document"
    source = ("plain.txt", b"Plain text only", "text/plain") if is_plain else ("second.pdf", raw, "application/pdf")
    try:
        response = await env.client.post(
            "/api/v1/media/add",
            files={"files": source},
            headers={"X-API-KEY": key["key"]},
            data={
                "media_type": "document" if is_plain else "pdf",
                "perform_analysis": "false",
                "perform_chunking": "false",
                "generate_embeddings": "false",
            },
        )
        item = response.json()["results"][0]
        assert bool(item["db_id"]) == (mode not in {"failed-media-write", "failed-visual-write"}), item
        assert bool(calls) == (mode not in {"disabled", "document"})
        with managed_media_database(str(owner.id), db_path=str(owner.path), initialize=False) as db:
            with db.transaction() as conn:
                assert conn.execute("SELECT count(*) FROM VisualDocuments").fetchone()[0] == 0
                if mode.startswith("failed-"):
                    assert conn.execute("SELECT count(*) FROM Media WHERE type='pdf'").fetchone()[0] == 0
    finally:
        visual_ingestion._visual_rag_settings.cache_clear()


@pytest.mark.parametrize(
    "failure", ["document-prefix", "page-render", "reported-partial", "incomplete-page", "completed-empty"]
)
async def test_pdf_reprocessing_preserves_last_complete_scan(authenticated_users, monkeypatch, failure):
    env = authenticated_users
    owner = env.users[0]
    key = await env.manager.create_api_key(user_id=owner.id, name="rescan", scope="write")
    monkeypatch.setenv("VISUAL_RAG_ENABLE", "true")
    visual_ingestion._visual_rag_settings.cache_clear()
    detection = {"label": "table", "score": 0.9, "bbox": [1, 2, 3, 4]}
    first = [{"page": page, "detections": [detection]} for page in (1, 2)]
    backend = SimpleNamespace(process_pdf=lambda *a, **kw: SimpleNamespace(extra={"by_page": first}))
    monkeypatch.setattr(pdf, "_get_vlm_backend", lambda _name: backend)
    with pymupdf.open() as document:
        for page in (1, 2):
            document.new_page().insert_text((60, 80), f"Report page {page}.")
        raw = document.tobytes()

    async def submit():
        response = await env.client.post(
            "/api/v1/media/add",
            headers={"X-API-KEY": key["key"]},
            files={"files": ("rescan.pdf", raw, "application/pdf")},
            data={
                "media_type": "pdf",
                "perform_analysis": "false",
                "perform_chunking": "false",
                "generate_embeddings": "false",
                "overwrite_existing": "true",
            },
        )
        assert response.status_code in (200, 207), response.text
        return response.json()["results"][0]["db_id"]

    try:
        media_id = await submit()
        with managed_media_database(str(owner.id), db_path=str(owner.path), initialize=False) as db:
            before = db.list_visual_documents_for_media(media_id)
            assert len(before) == 2
            if failure == "document-prefix":
                second = [first[0], {"page": 2, "detections": [{**detection, "score": "invalid score"}]}]
                backend.process_pdf = lambda *a, **kw: SimpleNamespace(extra={"by_page": second})
            elif failure == "reported-partial":
                backend.process_pdf = lambda *a, **kw: SimpleNamespace(extra={"by_page": first[:1], "complete": False})
            elif failure in {"page-render", "incomplete-page"}:

                def detect_page(_image, *, context):
                    if context["page"] == 2:
                        if failure == "incomplete-page":
                            return SimpleNamespace(detections=[], extra={"complete": False})
                        raise ValueError("second page failed")
                    return SimpleNamespace(detections=[SimpleNamespace(**detection)])

                backend = SimpleNamespace(process_image=detect_page)
            else:
                backend.process_pdf = lambda *a, **kw: SimpleNamespace(extra={"by_page": []}, detections=[])
            assert await submit() == media_id
            assert db.list_visual_documents_for_media(media_id) == ([] if failure == "completed-empty" else before)
    finally:
        visual_ingestion._visual_rag_settings.cache_clear()
