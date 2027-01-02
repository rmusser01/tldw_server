from pathlib import Path
from unittest.mock import AsyncMock

import pytest


pytestmark = pytest.mark.unit


@pytest.mark.asyncio
@pytest.mark.parametrize("processing_status,has_quota", [("Success", True), ("Warning", True), ("Success", False)])
async def test_worker_retains_original_after_staging_cleanup_and_reopen(
    monkeypatch, tmp_path, processing_status, has_quota,
):
    from tldw_Server_API.app.core import Storage
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.core.Storage.filesystem_storage import FileSystemStorage
    from tldw_Server_API.app.services import storage_quota_service
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setattr(worker.DatabasePaths, "get_media_db_path", lambda _: tmp_path / "media.db")
    staging = tmp_path / "staging"
    staging.mkdir()
    upload = staging / "book.pdf"
    original = b"%PDF-1.7 retained original"
    upload.write_bytes(original)
    storage = FileSystemStorage(base_path=tmp_path / "originals")
    monkeypatch.setattr(Storage, "get_storage_backend", lambda: storage)
    attempted_paths = []

    class Quota:
        async def register_media_original(self, user_id, db, **metadata):
            from tldw_Server_API.app.core.AuthNZ.exceptions import QuotaExceededError

            assert user_id == 1
            assert metadata["file_size"] == len(original)
            attempted_paths.append(metadata["storage_path"])
            if not has_quota:
                raise QuotaExceededError(used_mb=2, quota_mb=1)
            db.insert_media_file(file_type="original", replace_original=True, **metadata)

    monkeypatch.setattr(storage_quota_service, "get_storage_quota_service", Quota)

    async def no_usage(*args, **kwargs):
        pass

    async def no_chunking(*args, **kwargs):
        return None, None

    async def process(**kwargs):
        db = worker._create_db("1")
        try:
            media_id, media_uuid, message = db.add_media_with_keywords(
                url="book.pdf", title="Book", media_type="pdf", content="Original text", keywords=[],
            )
        finally:
            db.close_connection()
        return {
            "status": processing_status, "db_id": media_id, "media_uuid": media_uuid,
            "db_message": message, "input_ref": "book.pdf", "processing_source": str(upload),
            "warnings": ["Partial metadata"] if processing_status == "Warning" else [],
        }

    monkeypatch.setattr(worker, "_enforce_and_record_media_bytes", no_usage)
    monkeypatch.setattr(worker, "async_resolve_chunking_options_and_plan", no_chunking)
    monkeypatch.setattr(worker, "process_document_like_item", process)
    jm = JobManager()
    row = jm.create_job(
        domain="media_ingest", queue="default", job_type="media_ingest_item", owner_user_id="1",
        payload={
            "source": str(upload), "source_kind": "file", "input_ref": "book.pdf",
            "temp_dir": str(staging), "cleanup_temp_dir": True,
            "options": {"media_type": "pdf", "keep_original_file": True, "perform_analysis": False},
        },
    )
    job = jm.acquire_next_job(domain="media_ingest", queue="default", worker_id="pdf-worker", lease_seconds=120)
    assert job and job["id"] == row["id"]
    result = await worker._handle_job(job, jm, worker._ProgressState())
    assert len(attempted_paths) == 1
    assert not staging.exists()
    reopened = worker._create_db("1")
    try:
        record = reopened.get_media_file(result["media_id"], "original")
        if has_quota:
            assert record is not None
            assert record["storage_path"] == attempted_paths[0]
            stream = await storage.retrieve(record["storage_path"])
            try:
                assert stream.read() == original
            finally:
                stream.close()
            assert result["original_file_stored"] is True
        else:
            assert record is None
            assert not await storage.exists(attempted_paths[0])
            assert result["original_file_stored"] is False
            assert result["status"] == "Warning"
            assert any("quota" in warning for warning in result["warnings"])
    finally:
        reopened.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize("request_user_id", [2, 3])
async def test_worker_media_is_searchable_only_by_its_owner(monkeypatch, tmp_path, request_user_id):
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker
    from tldw_Server_API.app.core.DB_Management.media_db.api import search_media
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
    from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import (
        MediaDBRetriever,
        RetrievalConfig,
    )

    monkeypatch.setattr(worker.DatabasePaths, "get_media_db_path", lambda _: tmp_path / "media.db")
    db = worker._create_db("2")
    try:
        media_id, _, _ = db.add_media_with_keywords(
            url="https://example.test/cedar",
            title="Project Cedar",
            media_type="document",
            content="Project Cedar launches in October.",
            keywords=[],
        )
        with scoped_context(user_id=request_user_id, is_admin=False):
            results, _ = search_media(db, "Cedar", search_fields=["title", "content"])
            retriever = MediaDBRetriever(
                str(tmp_path / "media.db"),
                config=RetrievalConfig(use_vector=False),
                user_id=str(request_user_id),
                media_db=db,
            )
            documents = await retriever.retrieve("Cedar", allowed_media_ids=[media_id])

        expected_ids = [str(media_id)] if request_user_id == 2 else []
        assert [str(item["id"]) for item in results] == expected_ids
        assert [item.id for item in documents] == expected_ids
    finally:
        db.close_connection()


class _CollectionUpdateRecorder:
    def __init__(self) -> None:
        self.status_updates: list[dict] = []
        self.resolutions: list[dict] = []

    def update_media_collection_item_status(self, item_id: int, **kwargs):
        self.status_updates.append({"item_id": item_id, **kwargs})
        return {"id": item_id, **kwargs}

    def resolve_media_collection_item(self, item_id: int, **kwargs):
        self.resolutions.append({"item_id": item_id, **kwargs})
        return {"id": item_id, **kwargs}

    def close(self):
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize("analysis", [False, True])
@pytest.mark.parametrize(
    ("same_job", "same_file", "indexed", "skipped", "schedules", "original"),
    [
        # A retry finishes its own first attempt, and indexes only when that is still to do.
        (True, True, False, False, True, b"Report text."),
        (True, True, True, False, False, b"Report text."),
        # Another upload stays a duplicate. Only the same bytes may fill in the original.
        (False, True, False, True, False, b"Report text."),
        (False, False, False, True, False, None),
    ],
)
async def test_retry_finishes_the_item_its_first_attempt_saved(
    monkeypatch, tmp_path, analysis, same_job, same_file, indexed, skipped, schedules, original,
):
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker
    from tldw_Server_API.app.core import Storage
    from tldw_Server_API.app.core.DB_Management.media_db.legacy_state import mark_media_as_processed
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.core.Storage.filesystem_storage import FileSystemStorage
    from tldw_Server_API.app.services import storage_quota_service

    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setattr(worker.DatabasePaths, "get_media_db_path", lambda _: tmp_path / "media.db")
    storage = FileSystemStorage(base_path=tmp_path / "originals")
    monkeypatch.setattr(Storage, "get_storage_backend", lambda: storage)

    class Quota:
        async def register_media_original(self, user_id, db, **metadata):
            db.insert_media_file(file_type="original", replace_original=True, **metadata)

    monkeypatch.setattr(storage_quota_service, "get_storage_quota_service", Quota)
    monkeypatch.setattr(worker, "_enforce_and_record_media_bytes", AsyncMock())
    monkeypatch.setattr(worker, "_admit_or_refuse_analysis", AsyncMock(return_value=None))
    schedule = AsyncMock()
    monkeypatch.setattr(worker, "_schedule_embeddings", schedule)
    upload = tmp_path / "upload.txt"
    jm = JobManager()

    def acquire(perform_analysis):
        jm.create_job(
            domain="media_ingest", queue="default", job_type="media_ingest_item", owner_user_id="1",
            payload={
                "source": str(upload), "source_kind": "file", "input_ref": "report.txt", "temp_dir": str(tmp_path),
                "options": {
                    "media_type": "document", "keep_original_file": True, "perform_analysis": perform_analysis,
                    "api_name": "openai", "generate_embeddings": True,
                },
            },
        )
        return jm.acquire_next_job(domain="media_ingest", queue="default", worker_id="w", lease_seconds=120)

    upload.write_bytes(b"Report text.")
    first = acquire(False)
    with monkeypatch.context() as died:
        died.setattr(worker, "store_original_files", AsyncMock(side_effect=RuntimeError("worker lost")))
        with pytest.raises(RuntimeError, match="worker lost"):
            await worker._handle_job(first, jm, worker._ProgressState())
    db = worker._create_db("1")
    try:
        media_id = db.execute_query("SELECT id FROM Media").fetchone()["id"]
        if indexed:
            mark_media_as_processed(db, media_id)
        if not same_file:
            upload.write_bytes(b"Another report.")
        second = acquire(analysis)
        job = {**second, "uuid": first["uuid"]} if same_job else second
        result = await worker._handle_job(job, jm, worker._ProgressState())

        assert result["media_id"] == media_id
        assert worker._is_skipped_existing_result(result) is skipped
        assert schedule.called is schedules
        record = db.get_media_file(media_id, "original")
        assert (record and (storage.base_path / record["storage_path"]).read_bytes()) == original
        assert result["original_file_stored"] is (original is not None)
        if same_job:
            assert result["status"] == "Success"
            assert not result["warnings"]
        assert db.get_media_by_id(media_id)["content"] == "Report text."
    finally:
        db.close_connection()


def test_title_words_do_not_make_a_new_item_a_duplicate():
    from tldw_Server_API.app.services import media_ingest_jobs_worker as worker

    assert not worker._is_skipped_existing_result({"status": "Success", "db_message": "Media 'Duplicate keys' added."})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("media_type", "source_kind", "input_ref", "owner", "overwrite", "skipped"),
    [
        ("pdf", "file", "report.pdf", "2", False, True),
        ("pdf", "url", "https://example.com/report.pdf", "2", False, True),
        ("video", "url", "https://example.com/video.mp4", "2", False, True),
        ("pdf", "file", "report.pdf", "2", True, False),
        ("pdf", "file", "new-report.pdf", "2", False, False),
        ("pdf", "file", "report.pdf", "3", False, False),
    ],
)
async def test_worker_checks_existing_media_before_analysis(
    monkeypatch, tmp_path, media_type, source_kind, input_ref, owner, overwrite, skipped,
):
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.services import media_ingest_jobs_worker as worker

    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setattr(worker.DatabasePaths, "get_media_db_path", lambda user: tmp_path / f"media-{user}.db")
    db = worker._create_db("2")
    try:
        media_id, media_uuid, _ = db.add_media_with_keywords(
            url="report.pdf" if source_kind == "file" else input_ref,
            title="Report",
            media_type=media_type,
            content="Previously saved report.",
            keywords=[],
        )
    finally:
        db.close_connection()

    upload = tmp_path / "staged-upload.pdf"
    upload.write_bytes(b"%PDF-1.7")
    monkeypatch.setattr(worker, "_enforce_and_record_media_bytes", AsyncMock())
    admit_analysis = AsyncMock(return_value=None)
    process_document = AsyncMock(return_value={"status": "Success", "db_id": 99})
    schedule_embeddings = AsyncMock()
    monkeypatch.setattr(worker, "_admit_or_refuse_analysis", admit_analysis)
    monkeypatch.setattr(worker, "process_document_like_item", process_document)
    monkeypatch.setattr(worker, "_schedule_embeddings", schedule_embeddings)
    plan_chunks = AsyncMock(return_value=(None, None))
    monkeypatch.setattr(worker, "async_resolve_chunking_options_and_plan", plan_chunks)
    manager = JobManager()
    job = manager.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        owner_user_id=owner,
        payload={
            "source": str(upload) if source_kind == "file" else input_ref,
            "source_kind": source_kind,
            "input_ref": input_ref,
            "temp_dir": str(tmp_path),
            "options": {
                "media_type": media_type,
                "perform_chunking": True,
                "chunking_mode": "auto",
                "auto_chunking_use_llm": True,
                "perform_analysis": True,
                "api_name": "deepseek",
                "overwrite_existing": overwrite,
                "generate_embeddings": skipped,
            },
        },
    )

    acquired = manager.acquire_next_job(
        domain="media_ingest", queue="default", lease_seconds=120, worker_id="duplicate-test",
    )
    assert acquired and acquired["id"] == job["id"]
    result = await worker._handle_job(acquired, manager, worker._ProgressState())

    if skipped:
        assert result["status"] == "Skipped"
        assert result["media_id"] == media_id
        if media_type == "pdf":
            assert result["media_uuid"] == media_uuid
        assert result["warnings"] == ["Analysis skipped because this item is already in your library."]
        admit_analysis.assert_not_awaited()
        plan_chunks.assert_not_awaited()
        process_document.assert_not_awaited()
        schedule_embeddings.assert_not_called()
    else:
        assert result["status"] == "Success"
        assert result["media_id"] == 99
        admit_analysis.assert_awaited_once()
        plan_chunks.assert_awaited_once()
        process_document.assert_awaited_once()


def test_media_ingest_worker_defaults_to_responsive_idle_backoff(monkeypatch):
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    monkeypatch.delenv("MEDIA_INGEST_JOBS_BACKOFF_BASE_SECONDS", raising=False)
    monkeypatch.delenv("MEDIA_INGEST_JOBS_BACKOFF_MAX_SECONDS", raising=False)

    config = worker._build_worker_config(worker_id="media-worker", queue="default")

    assert config.backoff_base_seconds == 2
    assert config.backoff_max_seconds == 2


def _install_fake_collections_db(monkeypatch, worker, recorder: _CollectionUpdateRecorder):
    class _FakeCollectionsDatabase:
        @classmethod
        def for_user(cls, user_id):  # noqa: ARG003
            return recorder

    monkeypatch.setattr(worker, "CollectionsDatabase", _FakeCollectionsDatabase, raising=False)


def test_truncate_collection_error_redacts_sensitive_details():
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    raw = (
        "failed token=super-secret at /private/tmp/video.mp4 "
        "url=https://example.com/watch?api_key=secret-value "
        "hash=0123456789abcdef0123456789abcdef"
    )

    sanitized = worker._truncate_collection_error(raw)

    assert sanitized is not None
    assert "super-secret" not in sanitized
    assert "secret-value" not in sanitized
    assert "/private/tmp/video.mp4" not in sanitized
    assert "0123456789abcdef0123456789abcdef" not in sanitized
    assert "[redacted]" in sanitized
    assert "[redacted-path]" in sanitized
    assert "[redacted-hex]" in sanitized


@pytest.mark.asyncio
async def test_media_ingest_worker_honors_cancel_before_processing(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)

    from tldw_Server_API.app.core.Jobs.manager import JobManager
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    jm = JobManager()
    payload = {
        "batch_id": "batch-1",
        "media_type": "document",
        "source": str(tmp_path / "cancelled.txt"),
        "source_kind": "file",
        "input_ref": "cancelled.txt",
        "temp_dir": str(tmp_path / "staging"),
        "cleanup_temp_dir": False,
        "options": {"media_type": "document"},
    }
    row = jm.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        payload=payload,
        owner_user_id="1",
    )
    job_id = int(row.get("id"))
    jm.cancel_job(job_id, reason="test cancel")

    def _boom(*_args, **_kwargs):
        raise AssertionError("processing called despite cancellation")

    monkeypatch.setattr(worker, "process_batch_media", _boom, raising=True)
    monkeypatch.setattr(worker, "process_document_like_item", _boom, raising=True)

    job = jm.get_job(job_id)
    progress = worker._ProgressState()
    result = await worker._handle_job(job, jm, progress)

    assert result == {}
    updated = jm.get_job(job_id)
    assert updated is not None
    assert updated.get("status") == "cancelled"


@pytest.mark.asyncio
async def test_media_ingest_worker_marks_planned_collection_item_completed(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)

    from tldw_Server_API.app.core.Jobs.manager import JobManager
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    recorder = _CollectionUpdateRecorder()
    _install_fake_collections_db(monkeypatch, worker, recorder)

    class _DummyDB:
        db_path_str = str(tmp_path / "media.db")
        client_id = "media_ingest_test"

        def close_connection(self):
            return None

    async def _fake_process_batch_media(**_kwargs):
        return [
            {
                "status": "Success",
                "db_id": 456,
                "media_uuid": "media-uuid-456",
                "warnings": None,
                "db_message": "Media added to database.",
            }
        ]

    async def _fake_chunking_resolver(*_args, **_kwargs):
        return None, None

    monkeypatch.setattr(worker, "_create_db", lambda _user_id: _DummyDB(), raising=True)
    monkeypatch.setattr(worker, "process_batch_media", _fake_process_batch_media, raising=True)
    monkeypatch.setattr(
        worker,
        "async_resolve_chunking_options_and_plan",
        _fake_chunking_resolver,
        raising=True,
    )

    jm = JobManager()
    row = jm.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        payload={
            "batch_id": "batch-conf-complete",
            "media_type": "video",
            "source": "https://example.com/talk-1",
            "source_kind": "url",
            "input_ref": "https://example.com/talk-1",
            "collection_id": "42",
            "planned_item_id": "101",
            "idempotency_key": "conference-42-101-0",
            "options": {"media_type": "video"},
        },
        owner_user_id="1",
    )

    result = await worker._handle_job(
        jm.get_job(int(row.get("id"))),
        jm,
        worker._ProgressState(),
    )

    assert result["media_id"] == 456
    await worker._sync_settled_media_job(row, result)
    assert recorder.status_updates == [
        {
            "item_id": 101,
            "status": "processing",
            "latest_job_id": str(row.get("id")),
        }
    ]
    assert recorder.resolutions == [
        {
            "item_id": 101,
            "media_id": 456,
            "status": "completed",
            "latest_job_id": str(row.get("id")),
        }
    ]


@pytest.mark.asyncio
async def test_media_ingest_worker_marks_duplicate_result_skipped_existing(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)

    from tldw_Server_API.app.core.Jobs.manager import JobManager
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    recorder = _CollectionUpdateRecorder()
    _install_fake_collections_db(monkeypatch, worker, recorder)

    class _DummyDB:
        db_path_str = str(tmp_path / "media.db")
        client_id = "media_ingest_test"

        def close_connection(self):
            return None

    async def _fake_process_batch_media(**_kwargs):
        return [
            {
                "status": "Skipped",
                "db_id": 789,
                "media_uuid": "existing-media-uuid",
                "warnings": None,
                "db_message": "Media already exists.",
            }
        ]

    async def _fake_chunking_resolver(*_args, **_kwargs):
        return None, None

    monkeypatch.setattr(worker, "_create_db", lambda _user_id: _DummyDB(), raising=True)
    monkeypatch.setattr(worker, "process_batch_media", _fake_process_batch_media, raising=True)
    monkeypatch.setattr(
        worker,
        "async_resolve_chunking_options_and_plan",
        _fake_chunking_resolver,
        raising=True,
    )

    jm = JobManager()
    row = jm.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        payload={
            "batch_id": "batch-conf-skip",
            "media_type": "video",
            "source": "https://example.com/talk-2",
            "source_kind": "url",
            "input_ref": "https://example.com/talk-2",
            "collection_id": "42",
            "planned_item_id": "102",
            "options": {"media_type": "video"},
        },
        owner_user_id="1",
    )

    result = await worker._handle_job(jm.get_job(int(row.get("id"))), jm, worker._ProgressState())
    await worker._sync_settled_media_job(row, result)

    assert recorder.resolutions == [
        {
            "item_id": 102,
            "media_id": 789,
            "status": "skipped_existing",
            "latest_job_id": str(row.get("id")),
        }
    ]


@pytest.mark.asyncio
async def test_media_ingest_worker_marks_missing_media_id_failed(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)

    from tldw_Server_API.app.core.Jobs.manager import JobManager
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    recorder = _CollectionUpdateRecorder()
    _install_fake_collections_db(monkeypatch, worker, recorder)

    class _DummyDB:
        db_path_str = str(tmp_path / "media.db")
        client_id = "media_ingest_test"

        def close_connection(self):
            return None

    async def _fake_process_batch_media(**_kwargs):
        return [
            {
                "status": "Success",
                "media_uuid": None,
                "warnings": None,
                "db_message": "Media was accepted without a row id.",
            }
        ]

    async def _fake_chunking_resolver(*_args, **_kwargs):
        return None, None

    monkeypatch.setattr(worker, "_create_db", lambda _user_id: _DummyDB(), raising=True)
    monkeypatch.setattr(worker, "process_batch_media", _fake_process_batch_media, raising=True)
    monkeypatch.setattr(
        worker,
        "async_resolve_chunking_options_and_plan",
        _fake_chunking_resolver,
        raising=True,
    )

    jm = JobManager()
    row = jm.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        payload={
            "batch_id": "batch-conf-no-media-id",
            "media_type": "video",
            "source": "https://example.com/talk-no-media-id",
            "source_kind": "url",
            "input_ref": "https://example.com/talk-no-media-id",
            "collection_id": "42",
            "planned_item_id": "104",
            "options": {"media_type": "video"},
        },
        owner_user_id="1",
    )

    with pytest.raises(worker.MediaIngestJobError, match="No media id returned") as failed:
        await worker._handle_job(jm.get_job(int(row.get("id"))), jm, worker._ProgressState())
    await worker._sync_settled_media_job(row, failed.value)

    assert recorder.resolutions == []
    assert recorder.status_updates[-1] == {
        "item_id": 104,
        "acknowledged_job": True,
        "status": "failed",
        "latest_job_id": str(row.get("id")),
        "error_summary": "No media id returned",
    }


@pytest.mark.asyncio
async def test_workspace_source_ingest_job_reports_existing_media_readiness(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)

    from tldw_Server_API.app.core.Jobs.manager import JobManager
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    class _WorkspaceMediaDB:
        def __init__(self) -> None:
            self.closed = False

        def get_media_by_id(
            self,
            media_id: int,
            *,
            include_deleted: bool = False,
            include_trash: bool = False,
        ):
            _ = (include_deleted, include_trash)
            assert media_id == 123
            return {
                "id": 123,
                "title": "Ready workspace source",
                "content": "Evidence text",
                "chunking_status": "completed",
                "vector_processing": 1,
                "summary": "Short summary",
            }

        def close_connection(self) -> None:
            self.closed = True

    media_db = _WorkspaceMediaDB()
    monkeypatch.setattr(worker, "_create_db", lambda _user_id: media_db, raising=True)

    def _boom(*_args, **_kwargs):
        raise AssertionError("workspace source readiness jobs must not re-ingest media")

    monkeypatch.setattr(worker, "process_batch_media", _boom, raising=True)
    monkeypatch.setattr(worker, "process_document_like_item", _boom, raising=True)

    jm = JobManager()
    row = jm.create_job(
        domain="media_ingest",
        queue="default",
        job_type="workspace_source_ingest",
        payload={
            "workspace_id": "ws-ready",
            "workspace_source_id": "src-ready",
            "source_id": "src-ready",
            "media_id": 123,
            "source_type": "pdf",
            "title": "Ready workspace source",
            "requested_stages": ["ingestion", "extraction", "chunking", "indexing"],
        },
        owner_user_id="1",
    )

    job = jm.get_job(int(row.get("id")))
    progress = worker._ProgressState()
    result = await worker._handle_job(job, jm, progress)

    assert result == {
        "status": "ready",
        "workspace_id": "ws-ready",
        "workspace_source_id": "src-ready",
        "media_id": 123,
        "state": "queryable",
        "readiness": {
            "metadata_ready": True,
            "text_extracted": True,
            "fts_ready": True,
            "vector_ready": True,
            "citation_ready": True,
            "summary_ready": True,
            "tool_accessible": True,
        },
    }
    updated = jm.get_job(int(row.get("id")))
    assert updated is not None
    assert updated.get("progress_message") == "completed"
    assert float(updated.get("progress_percent") or 0.0) == 100.0
    assert media_db.closed is True


@pytest.mark.unit
async def test_workspace_source_ingest_job_missing_media_sets_stable_failure_code(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)

    from tldw_Server_API.app.core.Jobs.manager import JobManager
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    class _MissingWorkspaceMediaDB:
        def __init__(self) -> None:
            self.closed = False

        def get_media_by_id(
            self,
            media_id: int,
            *,
            include_deleted: bool = False,
            include_trash: bool = False,
        ) -> dict[str, object] | None:
            _ = (include_deleted, include_trash)
            assert media_id == 404
            return None

        def close_connection(self) -> None:
            self.closed = True

    media_db = _MissingWorkspaceMediaDB()
    monkeypatch.setattr(worker, "_create_db", lambda _user_id: media_db, raising=True)

    jm = JobManager()
    row = jm.create_job(
        domain="media_ingest",
        queue="default",
        job_type="workspace_source_ingest",
        payload={
            "workspace_id": "ws-missing",
            "workspace_source_id": "src-missing",
            "media_id": 404,
            "source_type": "pdf",
            "title": "Missing workspace source",
        },
        owner_user_id="1",
    )

    job = jm.get_job(int(row.get("id")))
    with pytest.raises(worker.MediaIngestJobError) as exc_info:
        await worker._handle_job(job, jm, worker._ProgressState())

    assert str(exc_info.value) == "workspace source media item not found"
    assert exc_info.value.retryable is False
    assert exc_info.value.failure_code == "workspace_source_media_not_found"
    assert media_db.closed is True


@pytest.mark.unit
def test_media_ingest_job_error_exposes_optional_failure_code() -> None:
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    exc = worker.MediaIngestJobError("fallback failure")

    assert exc.failure_code is None


@pytest.mark.asyncio
async def test_media_ingest_worker_marks_planned_collection_item_failed_on_exception(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)

    from tldw_Server_API.app.core.Jobs.manager import JobManager
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    recorder = _CollectionUpdateRecorder()
    _install_fake_collections_db(monkeypatch, worker, recorder)

    class _DummyDB:
        db_path_str = str(tmp_path / "media.db")
        client_id = "media_ingest_test"

        def close_connection(self):
            return None

    async def _fake_process_batch_media(**_kwargs):
        raise RuntimeError("private video")

    async def _fake_chunking_resolver(*_args, **_kwargs):
        return None, None

    monkeypatch.setattr(worker, "_create_db", lambda _user_id: _DummyDB(), raising=True)
    monkeypatch.setattr(worker, "process_batch_media", _fake_process_batch_media, raising=True)
    monkeypatch.setattr(
        worker,
        "async_resolve_chunking_options_and_plan",
        _fake_chunking_resolver,
        raising=True,
    )

    jm = JobManager()
    row = jm.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        payload={
            "batch_id": "batch-conf-fail",
            "media_type": "video",
            "source": "https://example.com/private-talk",
            "source_kind": "url",
            "input_ref": "https://example.com/private-talk",
            "collection_id": "42",
            "planned_item_id": "103",
            "options": {"media_type": "video"},
        },
        owner_user_id="1",
    )

    with pytest.raises(RuntimeError, match="private video") as failed:
        await worker._handle_job(jm.get_job(int(row.get("id"))), jm, worker._ProgressState())
    await worker._sync_settled_media_job(row, failed.value)

    assert recorder.status_updates[-1] == {
        "item_id": 103,
        "acknowledged_job": True,
        "status": "failed",
        "latest_job_id": str(row.get("id")),
        "error_summary": "private video",
    }


@pytest.mark.asyncio
async def test_media_ingest_worker_updates_progress_fields(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)

    from tldw_Server_API.app.core.Jobs.manager import JobManager
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    class _DummyDB:
        def __init__(self, path: str):
            self.db_path_str = path
            self.client_id = "media_ingest_test"

        def close_connection(self):
            return None

    def _fake_create_db(_user_id: str):
        return _DummyDB(str(tmp_path / "media.db"))

    async def _fake_process_document_like_item(**_kwargs):
        return {
            "status": "Success",
            "db_id": 123,
            "media_uuid": "media-uuid-123",
            "warnings": None,
            "db_message": "Media added to database.",
        }

    monkeypatch.setattr(worker, "_create_db", _fake_create_db, raising=True)
    monkeypatch.setattr(worker, "process_document_like_item", _fake_process_document_like_item, raising=True)
    monkeypatch.setattr(worker, "prepare_chunking_options_dict", lambda _form: None, raising=True)

    (tmp_path / "doc.txt").touch()
    jm = JobManager()
    payload = {
        "batch_id": "batch-2",
        "media_type": "document",
        "source": str(tmp_path / "doc.txt"),
        "source_kind": "file",
        "input_ref": "doc.txt",
        "options": {"media_type": "document"},
    }
    row = jm.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        payload=payload,
        owner_user_id="1",
    )

    job = jm.get_job(int(row.get("id")))
    progress = worker._ProgressState()
    result = await worker._handle_job(job, jm, progress)

    assert result.get("status") == "Success"
    assert result.get("db_message") == "Media added to database."
    updated = jm.get_job(int(row.get("id")))
    assert updated is not None
    assert updated.get("progress_message") == "completed"
    assert float(updated.get("progress_percent") or 0.0) >= 100.0


@pytest.mark.asyncio
async def test_media_ingest_worker_returns_auto_chunking_plan(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)

    from tldw_Server_API.app.core.Jobs.manager import JobManager
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    class _DummyDB:
        def __init__(self, path: str):
            self.db_path_str = path
            self.client_id = "media_ingest_test"

        def close_connection(self):
            return None

    def _fake_create_db(_user_id: str):
        return _DummyDB(str(tmp_path / "media.db"))

    seen: dict[str, object] = {}

    async def _fake_process_document_like_item(**kwargs):
        seen["chunk_options"] = kwargs.get("chunk_options")
        return {
            "status": "Success",
            "db_id": 234,
            "media_uuid": "media-uuid-234",
            "warnings": None,
            "db_message": "Media added to database.",
            "content": "# Intro\n\nChunkable body.",
            "metadata": {
                "chunking_plan": {
                    "mode": "auto",
                    "goal": "navigation_summary",
                    "used_llm": False,
                    "method": "structure_aware",
                    "max_size": 1400,
                    "overlap": 100,
                    "fallback_reason": None,
                    "derived_views": ["section_titles", "outline"],
                    "profile": {"media_type": "document"},
                }
            },
        }

    monkeypatch.setattr(worker, "_create_db", _fake_create_db, raising=True)
    monkeypatch.setattr(
        worker,
        "process_document_like_item",
        _fake_process_document_like_item,
        raising=True,
    )

    (tmp_path / "doc.md").touch()
    jm = JobManager()
    payload = {
        "batch_id": "batch-auto",
        "media_type": "document",
        "source": str(tmp_path / "doc.md"),
        "source_kind": "file",
        "input_ref": "doc.md",
        "options": {
            "media_type": "document",
            "perform_chunking": True,
            "chunking_mode": "auto",
            "auto_chunking_goal": "qa_search",
            "auto_chunking_use_llm": True,
            "chunk_method": "words",
            "chunk_size": 333,
            "chunk_overlap": 1,
        },
    }
    row = jm.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        payload=payload,
        owner_user_id="1",
    )

    job = jm.get_job(int(row.get("id")))
    progress = worker._ProgressState()
    result = await worker._handle_job(job, jm, progress)

    assert seen["chunk_options"]["method"] == "semantic"
    assert seen["chunk_options"]["max_size"] == 700
    assert result["chunking_plan"]["mode"] == "auto"
    assert result["chunking_plan"]["goal"] == "navigation_summary"
    assert result["chunking_plan"]["method"] == "structure_aware"
    assert result["chunking_plan"]["max_size"] == 1400
    assert result["chunking_plan"]["used_llm"] is False
    assert "ai_assist_unavailable" not in str(result["chunking_plan"]["fallback_reason"])


@pytest.mark.asyncio
async def test_media_ingest_worker_uses_async_auto_chunking_resolver(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)

    from tldw_Server_API.app.core.Jobs.manager import JobManager
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    class _DummyDB:
        def __init__(self, path: str):
            self.db_path_str = path
            self.client_id = "media_ingest_test"

        def close_connection(self):
            return None

    async_resolver_calls = []
    seen: dict[str, object] = {}

    async def _fake_async_resolver(*args, **kwargs):
        async_resolver_calls.append((args, kwargs))
        return (
            {
                "method": "semantic",
                "max_size": 820,
                "overlap": 82,
                "adaptive": False,
                "multi_level": False,
                "language": None,
            },
            {
                "mode": "auto",
                "goal": "balanced",
                "used_llm": True,
                "method": "semantic",
                "max_size": 820,
                "overlap": 82,
                "template_name": None,
                "derived_views": ["topic_sections"],
                "fallback_reason": None,
                "rationale": "Assistant selected topic shifts.",
                "profile": {"media_type": "document"},
                "provider": "openai",
                "model": "gpt-test",
            },
        )

    async def _fake_process_document_like_item(**kwargs):
        seen["chunk_options"] = kwargs.get("chunk_options")
        return {
            "status": "Success",
            "db_id": 235,
            "media_uuid": "media-uuid-235",
            "warnings": None,
            "db_message": "Media added to database.",
            "metadata": {},
        }

    monkeypatch.setattr(worker, "_create_db", lambda _user_id: _DummyDB(str(tmp_path / "media.db")), raising=True)
    monkeypatch.setattr(worker, "async_resolve_chunking_options_and_plan", _fake_async_resolver, raising=True)
    monkeypatch.setattr(worker, "process_document_like_item", _fake_process_document_like_item, raising=True)

    (tmp_path / "doc.md").touch()
    jm = JobManager()
    row = jm.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        payload={
            "batch_id": "batch-auto-async",
            "media_type": "document",
            "source": str(tmp_path / "doc.md"),
            "source_kind": "file",
            "input_ref": "doc.md",
            "options": {
                "media_type": "document",
                "perform_chunking": True,
                "chunking_mode": "auto",
                "auto_chunking_use_llm": True,
            },
        },
        owner_user_id="1",
    )

    result = await worker._handle_job(jm.get_job(int(row.get("id"))), jm, worker._ProgressState())

    assert async_resolver_calls
    assert seen["chunk_options"]["method"] == "semantic"
    assert seen["chunk_options"]["max_size"] == 820
    assert result["chunking_plan"]["used_llm"] is True
    assert result["chunking_plan"]["provider"] == "openai"


@pytest.mark.asyncio
async def test_media_ingest_worker_returns_existing_media_id_for_skipped_dedupe_result(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)

    from tldw_Server_API.app.core.Jobs.manager import JobManager
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    class _DummyDB:
        def __init__(self, path: str):
            self.db_path_str = path
            self.client_id = "media_ingest_test"

        def close_connection(self):
            return None

    def _fake_create_db(_user_id: str):
        return _DummyDB(str(tmp_path / "media.db"))

    async def _fake_process_batch_media(**_kwargs):
        return [
            {
                "status": "Skipped",
                "db_id": 321,
                "media_uuid": "existing-media-uuid",
                "db_message": "Media already exists.",
                "warnings": None,
            }
        ]

    monkeypatch.setattr(worker, "_create_db", _fake_create_db, raising=True)
    monkeypatch.setattr(worker, "process_batch_media", _fake_process_batch_media, raising=True)
    monkeypatch.setattr(worker, "prepare_chunking_options_dict", lambda _form: None, raising=True)

    jm = JobManager()
    payload = {
        "batch_id": "batch-skip",
        "media_type": "video",
        "source": "https://example.com/video?id=123",
        "source_kind": "url",
        "input_ref": "https://example.com/video?id=123",
        "options": {"media_type": "video", "transcription_model": "whisper-test"},
    }
    row = jm.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        payload=payload,
        owner_user_id="1",
    )

    job = jm.get_job(int(row.get("id")))
    progress = worker._ProgressState()
    result = await worker._handle_job(job, jm, progress)

    assert result == {
        "status": "Skipped",
        "media_id": 321,
        "media_uuid": "existing-media-uuid",
        "error": None,
        "warnings": None,
        "db_message": "Media already exists.",
    }


@pytest.mark.asyncio
async def test_media_ingest_heavy_worker_uses_configured_queue(monkeypatch):
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    monkeypatch.setenv("MEDIA_INGEST_JOBS_HEAVY_QUEUE", "media-heavy-q")
    monkeypatch.setenv("MEDIA_INGEST_HEAVY_JOBS_CONCURRENCY", "1")
    called = {}

    async def _fake_run_media_ingest_jobs_worker(
        stop_event,
        *,
        queue=None,
        worker_id=None,
    ):
        called["stop_event"] = stop_event
        called["queue"] = queue
        called["worker_id"] = worker_id

    monkeypatch.setattr(
        worker,
        "run_media_ingest_jobs_worker",
        _fake_run_media_ingest_jobs_worker,
        raising=True,
    )

    await worker.run_media_ingest_heavy_jobs_worker(None)
    assert called["queue"] == "media-heavy-q"
    assert called["worker_id"] == "media-ingest-worker-media-heavy-q"


@pytest.mark.asyncio
async def test_media_ingest_worker_clears_stale_acquire_gate_on_start(monkeypatch):
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    class _DummySDK:
        def __init__(self, jm, cfg):
            self.jm = jm
            self.cfg = cfg

        def stop(self):
            return None

        async def run(self, **_kwargs):
            assert JobManager._ACQUIRE_GATE_ENABLED is False

    monkeypatch.setattr(worker, "WorkerSDK", _DummySDK, raising=True)

    try:
        JobManager.set_acquire_gate(True)
        await worker.run_media_ingest_jobs_worker()
    finally:
        JobManager.set_acquire_gate(False)


@pytest.mark.asyncio
async def test_media_ingest_schedule_embeddings_marks_media_processed(monkeypatch):
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    class _DummyDB:
        def __init__(self) -> None:
            self.errors: list[tuple[int, str]] = []

        def mark_embeddings_error(self, media_id: int, detail: str) -> None:
            self.errors.append((media_id, detail))

    captured: dict[str, object] = {}

    async def _fake_get_media_content(media_id: int, db):  # noqa: ARG001
        return {"media_item": {"title": f"Doc {media_id}"}, "content": {"content": "hello world"}}

    async def _fake_generate_embeddings_for_media(**kwargs):
        captured["kwargs"] = dict(kwargs)
        return {"status": "success", "embedding_count": 1, "chunks_processed": 1}

    def _fake_mark_media_as_processed(*, db_instance, media_id):  # noqa: ANN001
        captured["processed"] = (db_instance, media_id)

    monkeypatch.setattr(worker, "mark_media_as_processed", _fake_mark_media_as_processed, raising=True)

    import tldw_Server_API.app.core.Embeddings.media_embeddings as media_embeddings

    monkeypatch.setattr(media_embeddings, "get_media_content", _fake_get_media_content, raising=True)
    monkeypatch.setattr(
        media_embeddings,
        "generate_embeddings_for_media",
        _fake_generate_embeddings_for_media,
        raising=True,
    )

    db = _DummyDB()
    await worker._schedule_embeddings(
        media_id=55,
        user_id="77",
        db=db,
        form_data=type(
            "FormData",
            (),
            {
                "embedding_model": None,
                "embedding_provider": None,
                "chunk_size": 64,
                "overlap": 16,
            },
        )(),
    )

    assert captured["processed"] == (db, 55)
    assert captured["kwargs"]["user_id"] == "77"
    assert db.errors == []


@pytest.mark.asyncio
async def test_media_ingest_schedule_embeddings_marks_error_on_failure(monkeypatch):
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker

    class _DummyDB:
        def __init__(self) -> None:
            self.errors: list[tuple[int, str]] = []

        def mark_embeddings_error(self, media_id: int, detail: str) -> None:
            self.errors.append((media_id, detail))

    async def _fake_get_media_content(media_id: int, db):  # noqa: ARG001
        return {"media_item": {"title": f"Doc {media_id}"}, "content": {"content": "hello world"}}

    async def _fake_generate_embeddings_for_media(**_kwargs):
        return {"status": "error", "error": "embedding backend unavailable"}

    def _fail_if_processed(**_kwargs):  # noqa: ANN001
        raise AssertionError("mark_media_as_processed should not run for failed embeddings")

    monkeypatch.setattr(worker, "mark_media_as_processed", _fail_if_processed, raising=True)

    import tldw_Server_API.app.core.Embeddings.media_embeddings as media_embeddings

    monkeypatch.setattr(media_embeddings, "get_media_content", _fake_get_media_content, raising=True)
    monkeypatch.setattr(
        media_embeddings,
        "generate_embeddings_for_media",
        _fake_generate_embeddings_for_media,
        raising=True,
    )

    db = _DummyDB()
    await worker._schedule_embeddings(
        media_id=91,
        user_id="12",
        db=db,
        form_data=type(
            "FormData",
            (),
            {
                "embedding_model": None,
                "embedding_provider": None,
                "chunk_size": 64,
                "overlap": 16,
            },
        )(),
    )

    assert db.errors == [(91, "embedding backend unavailable")]


@pytest.mark.asyncio
async def test_media_ingest_schedule_embeddings_retries_conflict_without_marking_error(monkeypatch):
    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker
    from tldw_Server_API.app.core.DB_Management.media_db.errors import ConflictError

    class _DummyDB:
        def __init__(self) -> None:
            self.errors: list[tuple[int, str]] = []

        def mark_embeddings_error(self, media_id: int, detail: str) -> None:
            self.errors.append((media_id, detail))

    attempts = {"processed": 0}
    captured: dict[str, object] = {}

    async def _fake_get_media_content(media_id: int, db):  # noqa: ARG001
        return {"media_item": {"title": f"Doc {media_id}"}, "content": {"content": "hello world"}}

    async def _fake_generate_embeddings_for_media(**kwargs):
        captured["kwargs"] = dict(kwargs)
        return {"status": "success", "embedding_count": 1, "chunks_processed": 1}

    def _flaky_mark_media_as_processed(*, db_instance, media_id):  # noqa: ANN001
        attempts["processed"] += 1
        if attempts["processed"] == 1:
            raise ConflictError("Media", media_id)
        captured["processed"] = (db_instance, media_id)

    monkeypatch.setattr(worker, "mark_media_as_processed", _flaky_mark_media_as_processed, raising=True)

    import tldw_Server_API.app.core.Embeddings.media_embeddings as media_embeddings

    monkeypatch.setattr(media_embeddings, "get_media_content", _fake_get_media_content, raising=True)
    monkeypatch.setattr(
        media_embeddings,
        "generate_embeddings_for_media",
        _fake_generate_embeddings_for_media,
        raising=True,
    )

    db = _DummyDB()
    await worker._schedule_embeddings(
        media_id=73,
        user_id="22",
        db=db,
        form_data=type(
            "FormData",
            (),
            {
                "embedding_model": None,
                "embedding_provider": None,
                "chunk_size": 64,
                "overlap": 16,
            },
        )(),
    )

    assert attempts["processed"] == 2
    assert captured["processed"] == (db, 73)
    assert captured["kwargs"]["user_id"] == "22"
    assert db.errors == []


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ("denied", "admitted", "url"))
async def test_media_worker_applies_staged_file_daily_quota(monkeypatch, tmp_path, case):
    """The Jobs path must reach the same quota boundary before processing."""
    from types import SimpleNamespace

    from fastapi import HTTPException

    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    source = tmp_path / "staged.txt"
    source.write_bytes(b"12345")
    calls = []
    processed = []

    async def quota_probe(user_id, size, *, op_id):
        calls.append((user_id, size, op_id))
        if case == "denied":
            raise HTTPException(429, "Daily ingestion size budget exceeded.")

    async def process(**kwargs):
        processed.append(kwargs)
        return {"status": "Success", "db_id": 9}

    async def chunking(*args, **kwargs):
        return None, None

    monkeypatch.setattr(worker, "_enforce_and_record_media_bytes", quota_probe, raising=False)
    monkeypatch.setattr(worker, "_create_db", lambda uid: SimpleNamespace(db_path_str=str(tmp_path / "media.db"), client_id=uid, close_connection=lambda: None))
    monkeypatch.setattr(worker, "process_document_like_item", process)
    monkeypatch.setattr(worker, "async_resolve_chunking_options_and_plan", chunking)
    jm = JobManager()
    row = jm.create_job(domain="media_ingest", queue="default", job_type="media_ingest_item", owner_user_id="3", payload={"media_type": "document", "source": "https://example.test/document" if case == "url" else str(source), "source_kind": "url" if case == "url" else "file", "temp_dir": str(tmp_path), "cleanup_temp_dir": False, "options": {"media_type": "document"}})
    job = jm.get_job(row["id"])
    if case == "denied":
        with pytest.raises(worker.MediaIngestJobError, match="Daily ingestion size budget exceeded") as caught:
            await worker._handle_job(job, jm, worker._ProgressState())
        assert caught.value.retryable is False and not processed  # nosec B101 - Permanent quota refusal precedes processing.
    else:
        await worker._handle_job(job, jm, worker._ProgressState())
        if case == "admitted":
            await worker._handle_job(job, jm, worker._ProgressState())
        assert len(processed) == (2 if case == "admitted" else 1)  # nosec B101 - Existing legitimate processing path.
    expected = [] if case == "url" else [("3", 5, "media-ingestion-job:3:" + job["uuid"])] * (2 if case == "admitted" else 1)
    assert calls == expected  # nosec B101 - Actual staged size, owner and stable retry receipt.


@pytest.mark.asyncio
async def test_heavy_ingest_runs_second_analysis_while_default_serves_ordinary_uploads(monkeypatch, tmp_path):
    import asyncio

    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("MEDIA_INGEST_JOBS_HEAVY_QUEUE", "low")
    monkeypatch.delenv("MEDIA_INGEST_HEAVY_JOBS_CONCURRENCY", raising=False)
    monkeypatch.setenv("MEDIA_INGEST_JOBS_BACKOFF_BASE_SECONDS", "1")

    long_entered = asyncio.Event()
    release_long = asyncio.Event()
    stop = asyncio.Event()
    workers = {}
    jm = JobManager()

    def enqueue(source, media_type, queue):
        job = jm.create_job(
            domain="media_ingest", queue=queue, job_type="media_ingest_item", owner_user_id="1",
            payload={"source": source, "options": {"media_type": media_type, "perform_analysis": queue == "low"}},
        )
        return int(job["id"])

    async def handle(job, _manager, _progress):
        source = job["payload"]["source"]
        workers[source] = job["worker_id"]
        if source == "long.pdf":
            long_entered.set()
            await release_long.wait()
        return {"source": source}

    async def wait_for_completion(*jobs):
        while any(jm.get_job(job_id)["status"] != "completed" for job_id in jobs):
            await asyncio.sleep(0.01)

    monkeypatch.setattr(worker, "_handle_job", handle)
    long_id = enqueue("long.pdf", "pdf", "low")
    heavy = asyncio.create_task(worker.run_media_ingest_heavy_jobs_worker(stop))
    ordinary = asyncio.create_task(worker.run_media_ingest_jobs_worker(stop, queue="default"))
    try:
        await asyncio.wait_for(long_entered.wait(), timeout=5)
        short_id = enqueue("short.txt", "document", "low")
        ordinary_id = enqueue("ordinary.txt", "document", "default")
        await asyncio.wait_for(wait_for_completion(short_id, ordinary_id), timeout=4)

        assert jm.get_job(long_id)["status"] == "processing"
        assert len(set(workers.values())) == 3
    finally:
        stop.set()
        release_long.set()
        await asyncio.wait_for(asyncio.gather(heavy, ordinary), timeout=5)

    assert jm.get_job(long_id)["status"] == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stop_at", [None, "extract", "analysis", "claims", "save", "refused_save", "retry", "expired_extract", "expired_analysis"],
)
async def test_pdf_ingest_worker_reports_progress_and_stops_at_cancellation(monkeypatch, tmp_path, stop_at):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import pymupdf

    import tldw_Server_API.app.services.media_ingest_jobs_worker as worker
    from tldw_Server_API.app.core import Chunking
    from tldw_Server_API.app.core.Ingestion_Media_Processing import persistence
    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setattr(worker, "_enforce_and_record_media_bytes", AsyncMock())
    monkeypatch.setattr(worker, "_admit_or_refuse_analysis", AsyncMock(return_value=None))
    monkeypatch.setattr(worker.DatabasePaths, "get_media_db_path", lambda _: tmp_path / "media.db")

    staging_dir = tmp_path / "staged"
    staging_dir.mkdir()
    source = staging_dir / "paper.pdf"
    with pymupdf.open() as doc:
        doc.new_page()
        doc.save(source)

    collection_updates = []
    monkeypatch.setattr(worker, "_mark_collection_item_status", lambda **update: collection_updates.append(update))
    jm = JobManager()
    row = jm.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        owner_user_id="1",
        max_retries=0 if stop_at == "expired_analysis" else 1,
        payload={
            "source": str(source),
            "source_kind": "file",
            "input_ref": source.name,
            "planned_item_id": 1234,
            "temp_dir": str(staging_dir),
            "cleanup_temp_dir": True,
            "options": {
                "media_type": "pdf",
                "api_name": "openai",
                "perform_chunking": True,
                "perform_analysis": True,
                "summarize_recursively": True,
                "generate_embeddings": stop_at is None,
            },
        },
    )
    job_id = int(row["id"])
    acquire = {"domain": "media_ingest", "queue": "default", "lease_seconds": 120}
    job = jm.acquire_next_job(**acquire, worker_id="pdf-worker")
    assert job and job["id"] == job_id
    calls = []
    progress = []

    def observe(stage):
        calls.append(stage)
        row = jm.get_job(job_id)
        progress.append((row["progress_percent"], row["progress_message"]))

    def cancel():
        assert jm.cancel_job(job_id, reason="user cancelled")

    def expire_lease():
        conn = jm._connect()
        try:
            with conn:
                conn.execute("UPDATE jobs SET leased_until = DATETIME('now', '-1 second') WHERE id = ?", (job_id,))
        finally:
            conn.close()

    def parse(_path, *, page_chunks=False):
        observe("extract")
        if stop_at == "extract":
            cancel()
        if stop_at == "expired_extract":
            expire_lease()
        return "Extracted content from the PDF."

    def split(_content, _options):
        observe("chunk")
        return [{"text": f"Chunk {i}", "metadata": {}} for i in range(1, 4)]

    def analyze(**kwargs):
        observe(kwargs["input_data"])
        if kwargs["input_data"] == "Chunk 1":
            if stop_at == "analysis":
                cancel()
            if stop_at == "expired_analysis":
                expire_lease()
            if stop_at == "retry":
                assert jm.release_job(job_id, worker_id="pdf-worker", lease_id=job["lease_id"], enforce=True)
                retry = jm.acquire_next_job(**acquire, worker_id="replacement")
                assert retry and retry["id"] == job_id
                assert jm.update_job_progress(job_id, progress_percent=5, progress_message="replacement")
        return "Summary"

    async def claims(*_args):
        if stop_at == "claims":
            cancel()

    def open_db_session(*, operation, **_kwargs):
        if stop_at == "save":
            cancel()
        return operation(None)

    def save(**_kwargs):
        observe("save")
        return 123, "media-uuid-123", "Media saved"

    monkeypatch.setattr(pdf, "pymupdf4llm_parse_pdf", parse)
    monkeypatch.setattr(Chunking, "improved_chunking_process", split)
    monkeypatch.setattr(pdf, "analyze", analyze)
    monkeypatch.setattr(persistence, "extract_claims_if_requested", claims)
    monkeypatch.setattr(persistence, "_with_media_db_session", open_db_session)
    monkeypatch.setattr(persistence, "_resolve_media_writer", lambda _: SimpleNamespace(add_media_with_keywords=save))
    monkeypatch.setattr(persistence, "_enforce_chunk_consistency_after_persist", AsyncMock())

    async def run_embeddings(*, on_batch, **_kwargs):
        for done in (2, 4, 5):
            on_batch(done, 5)
            observe("index")
        return True

    monkeypatch.setattr(worker, "_schedule_embeddings", run_embeddings)

    if stop_at == "refused_save":
        original_update = jm.update_job_progress

        def deny_save(*args, **kwargs):
            if kwargs.get("progress_message") == "Saving media":
                return False
            return original_update(*args, **kwargs)

        monkeypatch.setattr(jm, "update_job_progress", deny_save)
        with pytest.raises(worker.MediaIngestJobError) as refusal:
            await worker._handle_job(job, jm, worker._ProgressState())
        assert refusal.value.retryable and "cancel" not in str(refusal.value).lower()
        assert "save" not in calls
        assert jm.get_job(job_id)["progress_percent"] < 90
        return

    if stop_at in {"retry", "expired_extract", "expired_analysis"}:
        with pytest.raises(worker.WorkerLeaseLost):
            await worker._handle_job(job, jm, worker._ProgressState())
        result = None
    else:
        result = await worker._handle_job(job, jm, worker._ProgressState())
    updated = jm.get_job(job_id)

    if stop_at:
        assert not result
        assert "save" not in calls
        if stop_at in {"extract", "expired_extract"}:
            assert calls == ["extract"]
        if stop_at in {"analysis", "retry", "expired_analysis"}:
            assert calls == ["extract", "chunk", "Chunk 1"]
        if stop_at == "retry":
            assert updated["progress_message"] == "replacement"
            assert source.is_file()
        elif stop_at.startswith("expired_"):
            assert updated["status"] == ("failed" if stop_at == "expired_analysis" else "queued")
            assert updated["retry_count"] == (0 if stop_at == "expired_analysis" else 1)
            assert source.is_file() == (stop_at == "expired_extract")
            if stop_at == "expired_analysis":
                assert collection_updates[-1] == {
                    "user_id": "1", "item_id": 1234, "status": "failed",
                    "latest_job_id": str(job_id), "error_summary": updated["error_message"],
                }
            else:
                assert collection_updates[-1]["status"] == "processing"
            assert not jm.complete_job(job_id, result={}, expected_uuid=job["uuid"],
                                       worker_id=job["worker_id"], lease_id=job["lease_id"], enforce=True)
        else:
            assert updated["status"] == "cancelled"
    else:
        assert result["media_id"] == 123
        assert [message for _, message in progress] == [
            "Extracting PDF text",
            "Chunking PDF text",
            "Analyzing chunk 1 of 3",
            "Analyzing chunk 2 of 3",
            "Analyzing chunk 3 of 3",
            "Combining PDF analysis",
            "Saving media",
            "Indexing for search: 2 of 5 passages",
            "Indexing for search: 4 of 5 passages",
            "Saving search index: 5 of 5 passages",
        ]
        assert 95 < progress[-3][0] < progress[-2][0] < progress[-1][0] < 100
        percentages = [percent for percent, _ in progress]
        assert percentages == sorted(percentages)
        assert len(set(percentages)) == len(percentages)
        assert updated["progress_percent"] == 100


@pytest.mark.asyncio
async def test_document_chunk_preparation_allows_lease_heartbeat(monkeypatch):
    import asyncio
    import threading

    from tldw_Server_API.app.core.Chunking.chunker import Chunker
    from tldw_Server_API.app.core.Ingestion_Media_Processing import persistence

    loop = asyncio.get_running_loop()
    heartbeat = threading.Event()
    beats = []

    def slow_chunker(self, content, **kwargs):
        loop.call_soon_threadsafe(heartbeat.set)
        beats.append(heartbeat.wait(2))
        return []

    monkeypatch.setattr(Chunker, "chunk_text_hierarchical_flat", slow_chunker)
    rows = await persistence._prepare_document_chunk_rows("Body", {"method": "sentences"}, {})
    assert rows == []
    assert beats == [True]
