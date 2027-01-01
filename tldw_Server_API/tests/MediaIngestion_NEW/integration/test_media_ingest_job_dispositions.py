"""Real Jobs and Collections dispositions for media ingestion attempts."""

import asyncio
import json
import sqlite3
import zipfile
from contextlib import closing
from email.message import EmailMessage
from uuid import uuid4

import httpx
import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Ingestion_Media_Processing import staged_upload
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services import media_ingest_jobs_worker as worker
from tldw_Server_API.tests.helpers.offline_network import allow_egress_hosts, stub_host_resolution

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]

OWNER = "172"
REDACTION_PROBE = "fixture-private-value"


@pytest.fixture
def stores(tmp_path, request, monkeypatch):
    stub_host_resolution(monkeypatch)
    allow_egress_hosts(monkeypatch, "example.org")
    root = tmp_path / request.node.name
    root.mkdir()
    monkeypatch.setenv("USER_DB_BASE_DIR", str(root / "owners"))
    monkeypatch.setenv("JOBS_DB_PATH", str(root / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("MEDIA_INGEST_JOBS_RETRY_BACKOFF_SECONDS", "0")
    monkeypatch.setattr(
        staged_upload, "upload_staging_directory", lambda identity: root / f"media_ingest_job_{identity}"
    )
    manager = JobManager(enforce_leases=True)
    monkeypatch.setattr(worker, "_jobs_manager", lambda: manager)
    collections = CollectionsDatabase.for_user(user_id=OWNER)
    collection = collections.create_media_collection(name="Ingestion outcomes", kind="conference")
    try:
        yield manager, collections, collection
    finally:
        collections.close()


def queue(
    stores, *, upload=False, media_type="video", retries=1, overwrite=False, source="https://example.org/fixture"
):
    manager, collections, collection = stores
    identity = uuid4()
    extra = {}
    if upload:
        directory = staged_upload.upload_staging_directory(identity)
        directory.mkdir()
        local = directory / "upload.txt"
        local.write_text("Locally provided transcript.", encoding="utf-8")
        source = str(local)
        extra = {"temp_dir": str(directory), "cleanup_temp_dir": True}
    item = collections.add_media_collection_item(collection_id=collection.id, source_url=source)
    job = manager.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        owner_user_id=OWNER,
        job_uuid=identity,
        max_retries=retries,
        payload={
            "source": source,
            "source_kind": "file" if upload else "url",
            "input_ref": "fixture.txt" if upload else source,
            "planned_item_id": item.id,
            "collection_id": collection.id,
            "media_type": media_type,
            "options": {
                "media_type": media_type,
                "generate_embeddings": False,
                "overwrite_existing": overwrite,
                "accept_archives": media_type == "email",
            },
            **extra,
        },
    )
    return job, item


async def run_one_attempt(manager, monkeypatch):
    stop = asyncio.Event()
    acquire = manager.acquire_next_job

    def acquire_once(**kwargs):
        job = acquire(**kwargs)
        stop.set()
        return job

    with monkeypatch.context() as local:
        local.setattr(manager, "acquire_next_job", acquire_once)
        await asyncio.wait_for(worker.run_media_ingest_jobs_worker(stop, worker_id="receipt-test"), timeout=8)


@pytest.mark.parametrize(
    "results, terminal, collection_status",
    [
        ([{"status": "Success", "db_id": 42}], "completed", "completed"),
        ([{"status": "Skipped", "db_id": 42}], "completed", "skipped_existing"),
        ([{"status": "Warning", "db_id": 42, "warnings": ["optional analysis omitted"]}], "completed", "completed"),
        ([{"status": "Error", "error": "Invalid input token=" + REDACTION_PROBE}], "failed", "failed"),
        ([{"status": "Success"}], "failed", "failed"),
        ([], "failed", "failed"),
        ([None], "failed", "failed"),
        ([{"status": "Success", "db_id": True}], "failed", "failed"),
        ([{"status": "Success", "db_id": 7.8}], "failed", "failed"),
        ([{"status": "Success", "media_id": "42"}], "completed", "completed"),
        ([{"status": "Success", "db_id": 42, "message": "Already exists"}], "completed", "skipped_existing"),
        ([{"status": "Cancelled", "db_id": 42}], "failed", "failed"),
    ],
    ids=[
        "saved",
        "duplicate",
        "warning",
        "invalid",
        "missing-id",
        "empty",
        "malformed",
        "boolean-id",
        "fractional-id",
        "decimal-string-id",
        "legacy-duplicate",
        "processor-cancelled",
    ],
)
async def test_sdk_terminal_and_collection_agree(stores, monkeypatch, results, terminal, collection_status):
    manager, collections, _ = stores
    job, item = queue(stores, retries=2)

    async def convert(**kwargs):
        return results

    monkeypatch.setattr(worker, "process_batch_media", convert)
    await run_one_attempt(manager, monkeypatch)
    stored = manager.get_job(job["id"])
    projection = collections.get_media_collection_item(item.id)
    assert (stored["status"], projection.status) == (terminal, collection_status)  # nosec B101
    assert stored["retry_count"] == 0  # nosec B101
    assert projection.latest_job_id == str(job["id"])  # nosec B101
    if terminal == "failed":
        assert stored["error_message"] and stored["error_code"].startswith("media_ingest_")  # nosec B101
        assert projection.error_summary == stored["error_message"]  # nosec B101
        assert REDACTION_PROBE not in stored["error_message"]  # nosec B101
        assert stored["progress_message"] != "completed"  # nosec B101
    else:
        assert projection.media_id == stored["result"]["media_id"] == 42  # nosec B101


@pytest.mark.parametrize("recover", [True, False], ids=["recover", "exhaust"])
async def test_retry_keeps_bound_upload_until_durable_disposition(stores, monkeypatch, recover):
    manager, collections, _ = stores
    job, item = queue(stores, upload=True, media_type="document")
    source = staged_upload.bound_upload_source(job, json.loads(job["payload"]))
    reads = []

    async def convert(**kwargs):
        reads.append(source.read_text(encoding="utf-8"))
        if len(reads) == 1 or not recover:
            return {
                "status": "Error",
                "error": "Temporary extraction error token=" + REDACTION_PROBE,
                "retryable": True,
            }
        return {"status": "Success", "db_id": 91}

    monkeypatch.setattr(worker, "process_document_like_item", convert)
    await run_one_attempt(manager, monkeypatch)
    first = manager.get_job(job["id"])
    interim = collections.get_media_collection_item(item.id)
    assert first["status"] == "queued" and first["retry_count"] == 1  # nosec B101
    assert interim.status in {"submitted", "processing"} and not interim.error_summary  # nosec B101
    assert source.is_file() and REDACTION_PROBE not in first["error_message"]  # nosec B101
    await run_one_attempt(manager, monkeypatch)
    final = manager.get_job(job["id"])
    projection = collections.get_media_collection_item(item.id)
    assert len(reads) == 2 and reads[0] == reads[1]  # nosec B101
    assert (final["status"], projection.status) == (("completed", "completed") if recover else ("failed", "failed"))  # nosec B101
    assert not source.parent.exists()  # nosec B101
    if not recover:
        assert projection.error_summary == final["error_message"]  # nosec B101


async def test_processor_exception_retries_once_and_reuses_persisted_media(stores, monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Video import Video_DL_Ingestion_Lib as video

    manager, collections, _ = stores
    job, item = queue(stores)
    calls = []

    async def convert(**kwargs):
        calls.append(kwargs["inputs"])
        if len(calls) == 1:
            raise TimeoutError("synthetic source timeout")
        return {
            "results": [
                {
                    "status": "Success",
                    "input_ref": item.source_url,
                    "processing_source": item.source_url,
                    "transcript": "Locally transcribed speech.",
                    "metadata": {"title": "Meeting"},
                }
            ]
        }

    monkeypatch.setattr(video, "process_videos", convert)
    await run_one_attempt(manager, monkeypatch)
    assert manager.get_job(job["id"])["status"] == "queued"  # nosec B101
    assert collections.get_media_collection_item(item.id).status != "failed"  # nosec B101
    await run_one_attempt(manager, monkeypatch)
    saved_job = manager.get_job(job["id"])
    assert saved_job["status"] == "completed"  # nosec B101
    repeated, item2 = queue(stores)
    await run_one_attempt(manager, monkeypatch)
    second = manager.get_job(repeated["id"])
    assert len(calls) == 2  # nosec B101
    assert (  # nosec B101
        second["status"] == "completed" and collections.get_media_collection_item(item2.id).status == "skipped_existing"
    )
    assert second["result"]["media_id"] == saved_job["result"]["media_id"]  # nosec B101
    with closing(sqlite3.connect(DatabasePaths.get_media_db_path(OWNER))) as conn:
        assert conn.execute("SELECT count(*) FROM Media").fetchone() == (1,)  # nosec B101
        assert conn.execute("SELECT count(*) FROM DocumentVersions").fetchone() == (1,)  # nosec B101


@pytest.mark.parametrize("outcome", ["success", "failure"])
async def test_rejected_settlement_keeps_bound_upload_and_collection_processing(stores, monkeypatch, outcome):
    manager, collections, _ = stores
    job, item = queue(stores, upload=True, media_type="document", retries=0)
    source = staged_upload.bound_upload_source(job, json.loads(job["payload"]))

    async def convert(**kwargs):
        if outcome == "failure":
            return {"status": "Error", "error": "Invalid document"}
        return {"status": "Success", "db_id": 42}

    monkeypatch.setattr(worker, "process_document_like_item", convert)
    monkeypatch.setattr(manager, "complete_job" if outcome == "success" else "fail_job", lambda *a, **kw: False)
    await run_one_attempt(manager, monkeypatch)
    assert manager.get_job(job["id"])["status"] == "processing"  # nosec B101
    assert collections.get_media_collection_item(item.id).status == "processing"  # nosec B101
    assert source.is_file()  # nosec B101


@pytest.mark.parametrize("overwrite", [False, True], ids=["deduplicate", "explicit-overwrite"])
async def test_retry_after_saved_media_reuses_committed_version(stores, monkeypatch, overwrite):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Video import Video_DL_Ingestion_Lib as video

    manager, collections, _ = stores
    job, item = queue(stores, overwrite=overwrite)
    calls = []
    receipts = []

    async def convert(**kwargs):
        calls.extend(kwargs["inputs"])
        return {
            "results": [
                {
                    "status": "Success",
                    "input_ref": item.source_url,
                    "processing_source": item.source_url,
                    "transcript": "Persisted before receipt.",
                    "metadata": {"title": "Recap"},
                }
            ]
        }

    process_batch = worker.process_batch_media

    async def interrupt_receipt(**kwargs):
        result = await process_batch(**kwargs)
        receipts.append(result[0]["db_id"])
        if len(receipts) == 1:
            return [{"status": "Error", "error": "Receipt unavailable", "retryable": True}]
        return result

    monkeypatch.setattr(video, "process_videos", convert)
    monkeypatch.setattr(worker, "process_batch_media", interrupt_receipt)
    await run_one_attempt(manager, monkeypatch)
    assert manager.get_job(job["id"])["status"] == "queued"  # nosec B101
    assert collections.get_media_collection_item(item.id).status == "processing"  # nosec B101
    await run_one_attempt(manager, monkeypatch)
    stored = manager.get_job(job["id"])
    expected = "completed" if overwrite else "skipped_existing"
    assert stored["status"] == "completed" and collections.get_media_collection_item(item.id).status == expected  # nosec B101
    assert receipts == [stored["result"]["media_id"]] * 2 and calls == [item.source_url] * (2 if overwrite else 1)  # nosec B101
    with closing(sqlite3.connect(DatabasePaths.get_media_db_path(OWNER))) as conn:
        assert conn.execute("SELECT count(*) FROM Media").fetchone() == (1,)  # nosec B101
        assert conn.execute("SELECT count(*) FROM DocumentVersions").fetchone() == (1,)  # nosec B101


@pytest.mark.parametrize(
    "classified, expected",
    [
        (HTTPException(503, "Unavailable"), "queued"),
        (HTTPException(422, "Invalid"), "failed"),
        ({"status": "Error", "error": "Temporarily busy", "retryable": True}, "queued"),
        ({"status": "Timeout", "error": "Not retryable", "retryable": False}, "failed"),
    ],
    ids=["http-temporary", "http-permanent", "structured-temporary", "explicit-permanent"],
)
async def test_batch_processor_classification_survives_normalization(stores, monkeypatch, classified, expected):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Video import Video_DL_Ingestion_Lib as video

    manager, collections, _ = stores
    job, item = queue(stores)

    async def convert(**kwargs):
        if isinstance(classified, Exception):
            raise classified
        return {"results": [dict(classified, input_ref=item.source_url, processing_source=item.source_url)]}

    monkeypatch.setattr(video, "process_videos", convert)
    await run_one_attempt(manager, monkeypatch)
    assert manager.get_job(job["id"])["status"] == expected  # nosec B101
    assert collections.get_media_collection_item(item.id).status == ("processing" if expected == "queued" else "failed")  # nosec B101


@pytest.mark.parametrize("user_cancelled", [False, True], ids=["shutdown", "user-cancelled"])
async def test_cancelled_attempt_preserves_jobs_ownership(stores, monkeypatch, user_cancelled):
    manager, collections, _ = stores
    job, item = queue(stores, upload=True, media_type="document")
    source = staged_upload.bound_upload_source(job, json.loads(job["payload"]))

    async def convert(**kwargs):
        if user_cancelled:
            assert manager.cancel_job(job["id"], reason="User cancelled")  # nosec B101
            return {"status": "Cancelled", "error": "Cancelled by user"}
        raise asyncio.CancelledError

    monkeypatch.setattr(worker, "process_document_like_item", convert)
    if user_cancelled:
        await run_one_attempt(manager, monkeypatch)
        assert (  # nosec B101
            manager.get_job(job["id"])["status"] == collections.get_media_collection_item(item.id).status == "cancelled"
        )
        assert not source.parent.exists()  # nosec B101
    else:
        with pytest.raises(asyncio.CancelledError):
            await run_one_attempt(manager, monkeypatch)
        assert (  # nosec B101
            manager.get_job(job["id"])["status"]
            == collections.get_media_collection_item(item.id).status
            == "processing"
        )
        assert source.is_file()  # nosec B101


async def test_mounted_upload_reports_sanitized_durable_failure(stores, test_client, auth_headers, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints.media import ingest_jobs

    manager, _, _ = stores
    monkeypatch.setattr(ingest_jobs, "upload_staging_directory", staged_upload.upload_staging_directory)

    async def convert(**kwargs):
        return {"status": "Error", "error": "Invalid document token=" + REDACTION_PROBE}

    monkeypatch.setattr(worker, "process_document_like_item", convert)
    with closing(CollectionsDatabase.for_user(user_id="1")) as collections:
        collection = collections.create_media_collection(name="Submitted uploads", kind="conference")
        item = collections.add_media_collection_item(
            collection_id=collection.id, source_url="minutes.txt", source_kind="file", title="Public upload"
        )
        submitted = test_client.post(
            "/api/v1/media/ingest/jobs",
            data={
                "media_type": "document",
                "media_collection_id": str(collection.id),
                "media_collection_item_id": str(item.id),
            },
            files={"files": ("minutes.txt", b"Typed meeting notes.", "text/plain")},
            headers=auth_headers,
        )
        assert submitted.status_code == 200, submitted.text  # nosec B101
        job_id = submitted.json()["jobs"][0]["id"]
        row = manager.get_job(job_id)
        source = staged_upload.bound_upload_source(row, row["payload"])
        assert source.is_file()  # nosec B101
        await run_one_attempt(manager, monkeypatch)
        response = test_client.get(f"/api/v1/media/ingest/jobs/{job_id}", headers=auth_headers)
        assert response.status_code == 200  # nosec B101
        result = response.json()
        projection = collections.get_media_collection_item(item.id)
        assert result["status"] == projection.status == "failed"  # nosec B101
        assert result["error_message"] == projection.error_summary == "Invalid document token=[redacted]"  # nosec B101
        assert not source.parent.exists()  # nosec B101


def _install_offline_document_download(monkeypatch, upstream):
    from tldw_Server_API.app.core import http_client
    from tldw_Server_API.app.core.Ingestion_Media_Processing import download_utils

    async def afetch(**kwargs):
        kwargs["retry"] = http_client.RetryPolicy(attempts=1)
        return await http_client.afetch(**kwargs)

    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    monkeypatch.setattr(download_utils, "is_test_mode", lambda: False)
    monkeypatch.setattr(
        download_utils, "_create_async_client", lambda **_: httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    )
    monkeypatch.setattr(download_utils, "_m_afetch", afetch)


@pytest.mark.parametrize("response", [404, 429, 503, "timeout"])
async def test_real_document_download_errors_have_safe_dispositions(stores, monkeypatch, response):
    manager, collections, _ = stores
    job, item = queue(stores, media_type="document", source=f"https://example.org/notes.txt?token={REDACTION_PROBE}")
    attempts = []

    def upstream(request):
        attempts.append(request.url.path)
        if response == "timeout":
            raise httpx.ReadTimeout("Fixture timeout", request=request)
        return httpx.Response(response, headers={"Content-Type": "text/plain"}, content=b"Local fixture")

    _install_offline_document_download(monkeypatch, upstream)
    await run_one_attempt(manager, monkeypatch)
    first = manager.get_job(job["id"])
    assert attempts == ["/notes.txt"]  # nosec B101
    assert first["status"] == ("failed" if response == 404 else "queued")  # nosec B101
    assert first["error_code"] == "media_ingest_processing_failed" and REDACTION_PROBE not in first["error_message"]  # nosec B101
    if response != 404:
        assert collections.get_media_collection_item(item.id).status == "processing"  # nosec B101
        await run_one_attempt(manager, monkeypatch)
        assert len(attempts) == 2  # nosec B101
    stored = manager.get_job(job["id"])
    projection = collections.get_media_collection_item(item.id)
    assert stored["status"] == projection.status == "failed"  # nosec B101
    assert stored["error_message"] == projection.error_summary == first["error_message"]  # nosec B101


@pytest.mark.parametrize("kind, recover", [("zip", False), ("mbox", False), ("zip", True)])
async def test_email_archive_job_keeps_child_receipts_without_a_parent(stores, monkeypatch, kind, recover):
    from tldw_Server_API.app.api.v1.endpoints.media.collections import _recover_plan_job

    manager, collections, _ = stores
    filename = "meetings." + kind
    identity = uuid4()
    stage = staged_upload.upload_staging_directory(identity)
    stage.mkdir()
    source = stage / filename
    messages = []
    for number in (1, 2):
        message = EmailMessage()
        message["From"], message["To"] = "author@example.org", "reader@example.org"
        message["Subject"], message["Message-ID"] = f"Meeting {number}", f"<{number}@example.org>"
        message.set_content(f"Notes from meeting {number}.")
        messages.append(message.as_bytes())
    if kind == "zip":
        with zipfile.ZipFile(source, "w") as archive:
            for number, content in enumerate(messages):
                archive.writestr(f"{number}.eml", content)
    else:
        source.write_bytes(
            b"".join(b"From author@example.org Sat Jan 01 00:00:00 2022\n" + msg + b"\n" for msg in messages)
        )
    coll, items = collections.put_quick_ingest_plan(
        "draft", {"name": "Meetings", "kind": "conference"}, [("archive", {"source_url": "local://" + filename})]
    )
    item = items["archive"]
    token = {"retry_count": 0, "idempotency_key": item.idempotency_key, "transport": "jobs"}
    collections.claim_quick_ingest_source("draft", "archive")
    collections.begin_quick_ingest_dispatch("draft", "archive", **token)
    row = manager.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        owner_user_id=OWNER,
        job_uuid=identity,
        idempotency_key=f"media-upload:{OWNER}:{item.idempotency_key}",
        payload={
            "source": str(source),
            "source_kind": "file",
            "input_ref": filename,
            "original_filename": filename,
            "temp_dir": str(stage),
            "cleanup_temp_dir": True,
            "collection_id": str(coll),
            "planned_item_id": item.id,
            "idempotency_key": item.idempotency_key,
            "media_type": "email",
            "options": {
                "media_type": "email",
                "accept_archives": True,
                "accept_mbox": True,
                "perform_analysis": False,
                "perform_chunking": False,
                "generate_embeddings": False,
            },
        },
    )
    collections.finish_quick_ingest_dispatch(
        "draft", "archive", status="processing", latest_job_id=str(row["id"]), **token
    )
    if recover:

        async def interrupted(*args):
            return None

        monkeypatch.setattr(worker, "_sync_settled_media_job", interrupted, raising=False)
    await run_one_attempt(manager, monkeypatch)
    stored = manager.get_job(row["id"])
    with closing(sqlite3.connect(DatabasePaths.get_media_db_path(OWNER))) as conn:
        saved = conn.execute("SELECT id,uuid,title FROM Media ORDER BY id").fetchall()
    assert [r[2] for r in saved] == ["Meeting 1", "Meeting 2"]  # nosec B101
    assert stored["status"] == "completed" and stored["result"]["media_id"] is None  # nosec B101
    assert [(r["db_id"], r["media_uuid"]) for r in stored["result"]["child_db_results"]] == [  # nosec B101
        (r[0], r[1]) for r in saved
    ]
    current = collections.get_quick_ingest_source("draft", "archive")
    if recover:
        assert current.dispatch_state == "jobs"  # nosec B101
        for persist in (False, True):
            recovered = _recover_plan_job(collections, "draft", "archive", current, lambda: manager, persist=persist)
            assert (recovered.dispatch_state, recovered.status, recovered.media_id) == ("settled", "completed", None)  # nosec B101
    current = collections.get_quick_ingest_source("draft", "archive")
    assert (current.dispatch_state, current.status, current.media_id) == ("settled", "completed", None)  # nosec B101
    assert collections.claim_quick_ingest_source("draft", "archive", retry_count=1, idempotency_key="other")[0] is False  # nosec B101


@pytest.mark.parametrize("result_status", ["Success", "Error"])
async def test_user_cancellation_wins_during_settlement(stores, monkeypatch, result_status):
    manager, collections, _ = stores
    job, item = queue(stores, upload=True, media_type="document")
    source = staged_upload.bound_upload_source(job, json.loads(job["payload"]))
    settlement = "complete_job" if result_status == "Success" else "fail_job"
    original = getattr(manager, settlement)

    def cancel_before_ack(*args, **kwargs):
        assert manager.cancel_job(job["id"], reason="User cancelled", expected_uuid=job["uuid"])  # nosec B101
        return original(*args, **kwargs)

    async def convert(**kwargs):
        return {"status": result_status, "db_id": 42, "error": None if result_status == "Success" else "Invalid input"}

    monkeypatch.setattr(worker, "process_document_like_item", convert)
    monkeypatch.setattr(manager, settlement, cancel_before_ack)
    await run_one_attempt(manager, monkeypatch)
    assert manager.get_job(job["id"])["status"] == collections.get_media_collection_item(item.id).status == "cancelled"  # nosec B101
    assert not source.parent.exists()  # nosec B101


@pytest.mark.parametrize("children", [[], [{"db_id": True}], [{"db_id": 1.5}], [{"db_id": 42, "status": "Failed"}]])
async def test_invalid_archive_receipts_do_not_complete(stores, monkeypatch, children):
    manager, collections, _ = stores
    job, item = queue(stores, media_type="email")

    async def convert(**kwargs):
        return {"status": "Success", "child_db_results": children}

    monkeypatch.setattr(worker, "process_document_like_item", convert)
    await run_one_attempt(manager, monkeypatch)
    assert manager.get_job(job["id"])["status"] == collections.get_media_collection_item(item.id).status == "failed"  # nosec B101
