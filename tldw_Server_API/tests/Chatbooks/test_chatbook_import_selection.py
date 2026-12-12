"""Verify selected records and counts across multipart, staged, and queued Chatbook imports."""

import asyncio
import io
import json
import zipfile
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import chatbooks
from tldw_Server_API.app.core.Chatbooks.chatbook_models import (
    ChatbookManifest,
    ChatbookVersion,
    ConflictResolution,
    ContentItem,
    ContentType,
    ImportJob,
    ImportStatus,
)
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.Chatbooks.services import jobs_worker
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK
from tldw_Server_API.app.services import core_jobs_worker

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def archive() -> bytes:
    manifest = ChatbookManifest(version=ChatbookVersion.V1, name="Selected records", description="Selection fixture")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for key, title in [("a", "First note"), ("b", "Second note")]:
            path = f"content/notes/note_{key}.md"
            manifest.content_items.append(ContentItem(id=key, type=ContentType.NOTE, title=title, file_path=path))
            zf.writestr(path, f"---\ntitle: {title}\n---\nBody of {title}")
        path = "content/conversations/conversation_c.json"
        manifest.content_items.append(
            ContentItem(id="c", type=ContentType.CONVERSATION, title="Discussion", file_path=path)
        )
        zf.writestr(path, json.dumps({"title": "Discussion", "character_id": 1, "messages": []}))
        zf.writestr("manifest.json", json.dumps(manifest.to_dict()))
    return buffer.getvalue()


@pytest.fixture
def destination(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("JOBS_POLL_INTERVAL_SECONDS", "0.01")
    db = CharactersRAGDB(DatabasePaths.get_chacha_db_path(1), client_id="1")
    try:
        service = ChatbookService("1", db, user_id_int=1)
        # Keep worker cache entries scoped to this test's database.
        monkeypatch.setitem(jobs_worker._SERVICE_CACHE, "1", service)
        yield service
    finally:
        db.close_all_connections()


@pytest.fixture
def client(destination):
    app = FastAPI()
    app.include_router(chatbooks.router)
    app.dependency_overrides[chatbooks.get_chatbook_service] = lambda: destination
    app.dependency_overrides[chatbooks.get_request_user] = lambda: chatbooks.User(id=1, username="tester")
    app.dependency_overrides[chatbooks.get_audit_service_for_user] = lambda: AsyncMock()
    with TestClient(app) as http:
        yield http


async def _consume_job(worker, job_id):
    manager = JobManager()
    if worker == "sdk":
        sdk = WorkerSDK(manager, WorkerConfig(domain="chatbooks", queue="default", worker_id="selection-test"))

        async def stop_after_completion(*_args):
            sdk.stop()

        await asyncio.wait_for(sdk.run(handler=jobs_worker._handle_job, on_completed=stop_after_completion), timeout=10)
    else:
        stop = asyncio.Event()

        async def stop_when_consumed():
            while manager.get_job(job_id)["status"] in {"queued", "processing"}:
                await asyncio.sleep(0.01)
            stop.set()

        async with asyncio.timeout(10):
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(stop_when_consumed())
                tasks.create_task(core_jobs_worker.run_chatbooks_core_jobs_worker(stop))
    assert manager.get_job(job_id)["status"] == "completed"  # nosec B101 -- Verify the durable job outcome.


def _assert_rows(service, notes, conversations):
    assert sorted(row["title"] for row in service.db.list_notes()) == notes  # nosec B101 -- Exact restored notes.
    assert [row["title"] for row in service.db.get_conversations_for_user("1")] == conversations  # nosec B101


def _assert_job(service, job_id, counts):
    job = service._get_import_job(job_id)
    assert job.status is ImportStatus.COMPLETED, job.error_message  # nosec B101 -- Verify the Chatbooks job.
    assert job.metadata["imported_items"] == counts  # nosec B101
    assert job.total_items == job.processed_items == job.successful_items == sum(counts.values())  # nosec B101
    assert job.failed_items == job.skipped_items == 0  # nosec B101


SELECTION_CASES = [
    pytest.param(None, ["First note", "Second note"], ["Discussion"], {"note": 2, "conversation": 1}, id="omitted"),
    pytest.param({}, [], [], {}, id="empty"),
    pytest.param({"note": ["b"]}, ["Second note"], [], {"note": 1}, id="single"),
]


@pytest.mark.parametrize("worker", ["sync", "sdk", "core"])
@pytest.mark.parametrize("selection,notes,conversations,counts", SELECTION_CASES)
async def test_uploaded_archive_selection(
    client, destination, archive, worker, selection, notes, conversations, counts
):
    data = {} if selection is None else {"content_selections": json.dumps(selection)}
    result = client.post(
        "/chatbooks/import",
        files={"file": ("records.chatbook", archive, "application/zip")},
        data={**data, "async_mode": str(worker != "sync").lower()},
    )
    assert result.status_code == 200, result.text  # nosec B101
    response = result.json()
    assert response["success"], response  # nosec B101
    if worker == "sync":
        assert response["imported_items"] == counts  # nosec B101
    else:
        (queued,) = JobManager().list_jobs(domain="chatbooks", job_type="import")
        await _consume_job(worker, queued["id"])
        _assert_job(destination, response["job_id"], counts)
    _assert_rows(destination, notes, conversations)


@pytest.mark.parametrize("selection,notes,conversations,counts", SELECTION_CASES)
async def test_staged_import_selection(destination, archive, selection, notes, conversations, counts):
    path = destination.import_dir / "staged.chatbook"
    path.write_bytes(archive)
    job = ImportJob(job_id="staged", user_id="1", status=ImportStatus.PENDING, chatbook_path=str(path))
    destination._save_import_job(job)
    await destination._import_chatbook_async(
        job.job_id, str(path), selection, ConflictResolution.SKIP, False, True, True
    )
    _assert_job(destination, job.job_id, counts)
    _assert_rows(destination, notes, conversations)


@pytest.mark.parametrize("worker", ["sdk", "core"])
@pytest.mark.parametrize(
    "legacy_fields,notes,conversations,counts",
    [
        pytest.param({}, ["First note", "Second note"], ["Discussion"], {"note": 2, "conversation": 1}, id="missing"),
        pytest.param(
            {"content_selections": None},
            ["First note", "Second note"],
            ["Discussion"],
            {"note": 2, "conversation": 1},
            id="null",
        ),
        pytest.param(
            {"content_selections": {}},
            ["First note", "Second note"],
            ["Discussion"],
            {"note": 2, "conversation": 1},
            id="old-empty-object",
        ),
        pytest.param({"content_selections": {"note": ["b"]}}, ["Second note"], [], {"note": 1}, id="single"),
        pytest.param({"content_selections": {"note": []}}, [], [], {}, id="no-note-ids"),
    ],
)
async def test_legacy_queued_archive_selection(
    destination, archive, worker, legacy_fields, notes, conversations, counts
):
    path = destination.import_dir / "queued.chatbook"
    path.write_bytes(archive)
    job = ImportJob(job_id="old", user_id="1", status=ImportStatus.PENDING, chatbook_path=str(path))
    destination._save_import_job(job)
    queued = JobManager().create_job(
        domain="chatbooks",
        queue="default",
        job_type="import",
        owner_user_id="1",
        payload={
            "action": "import",
            "chatbooks_job_id": job.job_id,
            "file_token": f"import/{path.name}",
            **legacy_fields,
        },
    )
    await _consume_job(worker, queued["id"])
    _assert_job(destination, job.job_id, counts)
    _assert_rows(destination, notes, conversations)


@pytest.mark.parametrize("interrupt_copy", [False, True])
def test_async_upload_without_queue_owner_removes_partial_file(client, destination, monkeypatch, interrupt_copy):
    if interrupt_copy:
        def interrupt(source, target):
            target.write(source.read(1))
            raise OSError("interrupted test upload")
        monkeypatch.setattr(chatbooks.shutil, "copyfileobj", interrupt)
    response = client.post(
        "/chatbooks/import",
        files={"file": ("chats.json", b"[]", "application/json")},
        data={"async_mode": "true", "source_format": "openwebui_json",
              "content_selections": json.dumps({"conversation": ["existing"]})},
    )
    assert response.status_code == (500 if interrupt_copy else 400)
    assert JobManager().list_jobs(domain="chatbooks", job_type="import") == []
    assert not list(destination.temp_dir.glob("import_*"))
