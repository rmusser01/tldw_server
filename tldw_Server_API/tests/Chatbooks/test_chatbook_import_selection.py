"""Verify selected records and counts across multipart, staged, and queued Chatbook imports."""

import asyncio
import io
import json
import zipfile
from functools import partial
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
from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import encode_native_admission
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK
from tldw_Server_API.app.services import core_jobs_worker
from tldw_Server_API.tests.Chatbooks.test_chatbook_service import bind_test_chat_copy_identity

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
        bind_test_chat_copy_identity(monkeypatch, service)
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

        handler = partial(jobs_worker._handle_job, jobs_manager=manager)
        await asyncio.wait_for(sdk.run(handler=handler, on_completed=stop_after_completion), timeout=10)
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
    original = destination.db.capture_chat_write_admission()
    token = destination._build_import_file_token(path)
    job = destination._accept_import_job(ImportJob(
        job_id="staged", user_id="1", status=ImportStatus.PENDING, chatbook_path=token,
        metadata={
            "chat_write_admission": encode_native_admission(original),
            "import_parameters": {
                "file_token": token, "source_format": "chatbook", "content_selections": selection,
                "selection_mode": "all" if selection is None else "allowlist",
                "conflict_resolution": "skip", "prefix_imported": False,
                "import_media": True, "import_embeddings": True,
            },
        },
    ))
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
    destination, archive, worker, legacy_fields, notes, conversations, counts, monkeypatch
):
    path = destination.import_dir / "queued.chatbook"
    path.write_bytes(archive)
    authority = bind_test_chat_copy_identity(monkeypatch, destination)
    token = destination._build_import_file_token(path)
    job = destination._accept_import_job(ImportJob(
        job_id="old", user_id="1", status=ImportStatus.PENDING, chatbook_path=token,
        metadata={
            "chat_write_admission": encode_native_admission(authority.admission),
            "import_parameters": {"source_format": "chatbook", "file_token": token, **legacy_fields},
        },
    ))
    queued = JobManager().create_job(
        domain="chatbooks", queue="default", job_type="import", owner_user_id="1",
        idempotency_key="chatbooks:import:legacy-selection",
        chat_copy_admission=authority,
        payload=destination._import_delivery_payload(job.job_id, "import", authority.admission),
    )
    await _consume_job(worker, queued["id"])
    _assert_job(destination, job.job_id, counts)
    _assert_rows(destination, notes, conversations)
