from __future__ import annotations

import asyncio
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import AsyncMock

import pytest
from fastapi import BackgroundTasks, HTTPException
from fastapi import status

from tldw_Server_API.app.core.Ingestion_Media_Processing import (
    input_sourcing,
    persistence as ingestion_persistence,
)
from tldw_Server_API.app.core import Storage
from tldw_Server_API.app.core.DB_Management.media_db.api import create_media_database
from tldw_Server_API.app.core.Ingestion_Media_Processing.media_request_models import AddMediaForm
from tldw_Server_API.app.core.Storage.filesystem_storage import FileSystemStorage
from tldw_Server_API.app.services import storage_quota_service


class _FakeStorage:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.delete_calls: list[str] = []
        self.delete_error: BaseException | None = None
        self.delete_result = True
        self.store_error: BaseException | None = None

    async def store(
        self,
        *,
        user_id: str,
        media_id: int,
        filename: str,
        data: bytes,
        mime_type: str,
    ) -> str:
        if self.store_error is not None:
            raise self.store_error
        payload = data
        if hasattr(data, "read") and not isinstance(data, (bytes, bytearray)):
            payload = data.read()
            if hasattr(data, "seek"):
                data.seek(0)
        if isinstance(payload, bytearray):
            payload = bytes(payload)
        self.calls.append(
            {
                "user_id": user_id,
                "media_id": media_id,
                "filename": filename,
                "data": payload,
                "mime_type": mime_type,
            }
        )
        return f"storage/{media_id}/{filename}"

    async def get_size(self, path: str) -> int:
        return len(self.calls[-1]["data"])

    async def delete(self, path: str) -> bool:
        """Record attempted compensating deletion and simulate its configured outcome."""
        self.delete_calls.append(path)
        if self.delete_error is not None:
            raise self.delete_error
        return self.delete_result


class _FakeDB:
    def __init__(self) -> None:
        self.db_path_str = ":memory:"
        self.client_id = "test-client"
        self.insert_calls: List[Dict[str, Any]] = []

    def insert_media_file(self, **kwargs: Any) -> None:
        self.insert_calls.append(kwargs)

    def get_media_files(self, media_id: int, *, include_deleted: bool = False) -> list[dict[str, Any]]:
        """Return no previous originals for this minimal registration fixture."""
        return []


class _FailingMediaFileDB(_FakeDB):
    """Expose the attempted registration while simulating its database failure."""

    def __init__(self, error: BaseException | None = None) -> None:
        """Configure the registration exception used by failure-path tests."""
        super().__init__()
        self.error = error or RuntimeError("media file registration failed")

    def insert_media_file(self, **kwargs: Any) -> None:
        """Record registration arguments before raising the configured failure."""
        super().insert_media_file(**kwargs)
        raise self.error


class _FakeUploadQuotaService:
    async def register_media_original(self, user_id: int, db: Any, **metadata: Any) -> None:
        db.insert_media_file(file_type="original", replace_original=True, **metadata)

    async def check_quota(
        self,
        user_id: int,
        new_bytes: int,
        raise_on_exceed: bool = False,
    ) -> tuple[bool, Dict[str, Any]]:
        _ = (user_id, new_bytes, raise_on_exceed)
        return True, {"current_usage_mb": 0, "new_size_mb": 0, "quota_mb": 1024, "available_mb": 1024}


@pytest.fixture
def fake_storage() -> _FakeStorage:
    return _FakeStorage()


@pytest.fixture
def fake_db() -> _FakeDB:
    return _FakeDB()


@pytest.fixture(autouse=True)
def _isolate_external_services(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep collection hooks and upload quotas independent of cached external services."""
    def _noop(*_args: Any, **_kwargs: Any) -> None:
        """Replace unrelated collection synchronization with a no-op."""
        return None

    monkeypatch.setattr(
        ingestion_persistence,
        "sync_media_add_results_to_collections",
        _noop,
    )
    monkeypatch.setattr(storage_quota_service, "get_storage_quota_service", _FakeUploadQuotaService)


@pytest.mark.unit
def test_extract_analysis_extra_chunks_for_indexing_emits_table_and_media_chunks():
    process_result = {
        "analysis_details": {
            "ocr": {
                "structured": {
                    "tables": [
                        {"format": "markdown", "content": "| a | b |"},
                    ],
                    "pages": [
                        {"page": 2, "tables": [{"format": "csv", "content": "x,y"}]},
                    ],
                }
            },
            "vlm": {
                "by_page": [
                    {
                        "page": 4,
                        "detections": [
                            {"label": "table", "caption": "Revenue by quarter"},
                            {"label": "chart", "description": "A line chart"},
                        ],
                    }
                ]
            },
        }
    }

    chunks = ingestion_persistence._extract_analysis_extra_chunks_for_indexing(process_result)
    assert chunks

    table_chunks = [chunk for chunk in chunks if chunk.get("chunk_type") == "table"]
    media_chunks = [chunk for chunk in chunks if chunk.get("chunk_type") == "media"]

    assert any((chunk.get("metadata") or {}).get("source") == "ocr_structured_table" for chunk in table_chunks)
    assert any((chunk.get("metadata") or {}).get("source") == "ocr_structured_page_table" for chunk in table_chunks)
    assert any((chunk.get("metadata") or {}).get("source") == "vlm_detection" for chunk in table_chunks)
    assert any((chunk.get("metadata") or {}).get("source") == "vlm_detection" for chunk in media_chunks)


@pytest.mark.unit
def test_extract_analysis_extra_chunks_for_indexing_dedupes_by_content_key():
    process_result = {
        "analysis_details": {
            "vlm": {
                "by_page": [
                    {
                        "page": 1,
                        "detections": [
                            {"label": "chart", "caption": "Duplicated caption"},
                            {"label": "chart", "caption": "Duplicated caption"},
                        ],
                    }
                ]
            }
        }
    }

    chunks = ingestion_persistence._extract_analysis_extra_chunks_for_indexing(process_result)
    assert len(chunks) == 1
    assert chunks[0]["chunk_type"] == "media"
    assert "Duplicated caption" in str(chunks[0]["text"])


@pytest.mark.unit
@pytest.mark.asyncio
async def test_original_storage_uses_processing_source(monkeypatch, fake_db, fake_storage):
    storage = fake_storage
    db = fake_db

    async def fake_save_uploaded_files(_files, temp_dir, **_kwargs):
        file_one = Path(temp_dir) / "stored_one.pdf"
        file_two = Path(temp_dir) / "stored_two.pdf"
        file_one.write_bytes(b"file-one")
        file_two.write_bytes(b"file-two")
        saved = [
            {"path": file_one, "original_filename": "duplicate.pdf"},
            {"path": file_two, "original_filename": "duplicate.pdf"},
        ]
        return saved, []

    async def fake_process_doc_item_fn(
        *,
        item_input_ref: str,
        processing_source: str,
        media_type: Any,
        **_kwargs: Any,
    ) -> Dict[str, Any]:
        media_id = 1 if "stored_one.pdf" in str(processing_source) else 2
        return {
            "status": "Success",
            "input_ref": item_input_ref,
            "processing_source": str(processing_source),
            "media_type": media_type,
            "metadata": {},
            "content": "content",
            "analysis": None,
            "summary": None,
            "analysis_details": None,
            "db_id": media_id,
            "db_message": "ok",
        }

    monkeypatch.setattr(input_sourcing, "save_uploaded_files", fake_save_uploaded_files)
    monkeypatch.setattr(ingestion_persistence, "process_document_like_item", fake_process_doc_item_fn)
    monkeypatch.setattr(Storage, "get_storage_backend", lambda: storage)

    form_data = SimpleNamespace(
        media_type="pdf",
        urls=[],
        keep_original_file=True,
        perform_chunking=False,
        perform_analysis=False,
        generate_embeddings=False,
    )

    response = await ingestion_persistence.add_media_orchestrate(
        background_tasks=BackgroundTasks(),
        form_data=form_data,
        files=[object(), object()],
        db=db,
        current_user=SimpleNamespace(id=1),
        usage_log=SimpleNamespace(log_event=lambda *_args, **_kwargs: None),
    )

    assert response.status_code == 200
    stored_payloads = {call["data"] for call in storage.calls}
    assert stored_payloads == {b"file-one", b"file-two"}
    assert len(db.insert_calls) == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_original_storage_deletes_blob_when_media_file_registration_fails(monkeypatch: pytest.MonkeyPatch, fake_storage: _FakeStorage) -> None:
    """A failed registration removes its attempted blob and reports original storage failure."""
    storage = fake_storage
    db = _FailingMediaFileDB()

    async def fake_save_uploaded_files(_files: list[Any], temp_dir: str | Path, **_kwargs: Any) -> tuple[list[dict[str, Any]], list[Any]]:
        """Stage one uploaded PDF and preserve its original filename."""
        file_path = Path(temp_dir) / "stored_one.pdf"
        file_path.write_bytes(b"file-one")
        return [{"path": file_path, "original_filename": "source.pdf"}], []

    async def fake_process_doc_item_fn(
        *,
        item_input_ref: str,
        processing_source: str,
        media_type: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        """Report a successfully persisted document without external document processing."""
        return {
            "status": "Success",
            "input_ref": item_input_ref,
            "processing_source": str(processing_source),
            "media_type": media_type,
            "metadata": {},
            "content": "content",
            "analysis": None,
            "summary": None,
            "analysis_details": None,
            "db_id": 1,
            "db_message": "ok",
        }

    monkeypatch.setattr(input_sourcing, "save_uploaded_files", fake_save_uploaded_files)
    monkeypatch.setattr(ingestion_persistence, "process_document_like_item", fake_process_doc_item_fn)
    monkeypatch.setattr(Storage, "get_storage_backend", lambda: storage)

    form_data = SimpleNamespace(
        media_type="pdf",
        urls=[],
        keep_original_file=True,
        perform_chunking=False,
        perform_analysis=False,
        generate_embeddings=False,
    )

    response = await ingestion_persistence.add_media_orchestrate(
        background_tasks=BackgroundTasks(),
        form_data=form_data,
        files=[object()],
        db=db,
        current_user=SimpleNamespace(id=1),
        usage_log=SimpleNamespace(log_event=lambda *_args, **_kwargs: None),
    )

    body = json.loads(response.body)
    result = body["results"][0]

    assert storage.delete_calls == [db.insert_calls[0]["storage_path"]]
    assert result["original_file_stored"] is False
    assert "original_file_path" not in result
    assert len(db.insert_calls) == 1


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("cancellation_stage", [None, "store", "cleanup"])
async def test_original_storage_preserves_registration_errors_and_cancellation(
    monkeypatch: pytest.MonkeyPatch, fake_storage: _FakeStorage, cancellation_stage: str | None
) -> None:
    """Generic cleanup errors preserve registration failure while cancellation propagates."""
    storage = fake_storage
    storage.delete_error = (
        asyncio.CancelledError("cleanup cancelled")
        if cancellation_stage == "cleanup" else Exception("generic cleanup failure")
    )
    if cancellation_stage == "store":
        storage.store_error = asyncio.CancelledError("storage cancelled")
    db = _FailingMediaFileDB(error=Exception("generic registration failure"))

    async def fake_save_uploaded_files(_files: list[Any], temp_dir: str | Path, **_kwargs: Any) -> tuple[list[dict[str, Any]], list[Any]]:
        """Stage one uploaded PDF and preserve its original filename."""
        file_path = Path(temp_dir) / "stored_one.pdf"
        file_path.write_bytes(b"file-one")
        return [{"path": file_path, "original_filename": "source.pdf"}], []

    async def fake_process_doc_item_fn(
        *,
        item_input_ref: str,
        processing_source: str,
        media_type: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        """Report a successfully persisted document without external document processing."""
        return {
            "status": "Success",
            "input_ref": item_input_ref,
            "processing_source": str(processing_source),
            "media_type": media_type,
            "metadata": {},
            "content": "content",
            "analysis": None,
            "summary": None,
            "analysis_details": None,
            "db_id": 1,
            "db_message": "ok",
        }

    monkeypatch.setattr(input_sourcing, "save_uploaded_files", fake_save_uploaded_files)
    monkeypatch.setattr(ingestion_persistence, "process_document_like_item", fake_process_doc_item_fn)
    monkeypatch.setattr(Storage, "get_storage_backend", lambda: storage)

    form_data = SimpleNamespace(
        media_type="pdf",
        urls=[],
        keep_original_file=True,
        perform_chunking=False,
        perform_analysis=False,
        generate_embeddings=False,
    )

    expected_error = (
        storage.store_error or storage.delete_error if cancellation_stage else db.error
    )
    with pytest.raises(type(expected_error)) as raised:
        await ingestion_persistence.add_media_orchestrate(
            background_tasks=BackgroundTasks(),
            form_data=form_data,
            files=[object()],
            db=db,
            current_user=SimpleNamespace(id=1),
            usage_log=SimpleNamespace(log_event=lambda *_args, **_kwargs: None),
        )

    assert raised.value is expected_error
    if cancellation_stage == "store":
        assert storage.delete_calls == []
        assert db.insert_calls == []
    else:
        assert storage.delete_calls == [db.insert_calls[0]["storage_path"]]
        assert len(db.insert_calls) == 1


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("delete_error", "delete_result", "expected_log"),
    [
        (
            Exception("delete failed"),
            True,
            "Failed to delete stored original file",
        ),
        (
            None,
            False,
            "was not deleted after registration failure",
        ),
    ],
)
async def test_original_storage_cleanup_failure_is_logged_without_masking_registration_error(
    monkeypatch: pytest.MonkeyPatch,
    fake_storage: _FakeStorage,
    delete_error: Exception | None,
    delete_result: bool,
    expected_log: str,
) -> None:
    """Failed compensation is logged without replacing the original registration error."""
    storage = fake_storage
    storage.delete_error = delete_error
    storage.delete_result = delete_result
    db = _FailingMediaFileDB()
    warning_messages: list[str] = []
    sink_id = ingestion_persistence.logger.add(
        lambda message: warning_messages.append(str(message)),
        level="WARNING",
    )

    async def fake_save_uploaded_files(_files: list[Any], temp_dir: str | Path, **_kwargs: Any) -> tuple[list[dict[str, Any]], list[Any]]:
        """Stage one uploaded PDF and preserve its original filename."""
        file_path = Path(temp_dir) / "stored_one.pdf"
        file_path.write_bytes(b"file-one")
        return [{"path": file_path, "original_filename": "source.pdf"}], []

    async def fake_process_doc_item_fn(
        *,
        item_input_ref: str,
        processing_source: str,
        media_type: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        """Report a successfully persisted document without external document processing."""
        return {
            "status": "Success",
            "input_ref": item_input_ref,
            "processing_source": str(processing_source),
            "media_type": media_type,
            "metadata": {},
            "content": "content",
            "analysis": None,
            "summary": None,
            "analysis_details": None,
            "db_id": 1,
            "db_message": "ok",
        }

    monkeypatch.setattr(input_sourcing, "save_uploaded_files", fake_save_uploaded_files)
    monkeypatch.setattr(ingestion_persistence, "process_document_like_item", fake_process_doc_item_fn)
    monkeypatch.setattr(Storage, "get_storage_backend", lambda: storage)

    form_data = SimpleNamespace(
        media_type="pdf",
        urls=[],
        keep_original_file=True,
        perform_chunking=False,
        perform_analysis=False,
        generate_embeddings=False,
    )

    try:
        response = await ingestion_persistence.add_media_orchestrate(
            background_tasks=BackgroundTasks(),
            form_data=form_data,
            files=[object()],
            db=db,
            current_user=SimpleNamespace(id=1),
            usage_log=SimpleNamespace(log_event=lambda *_args, **_kwargs: None),
        )
    finally:
        ingestion_persistence.logger.remove(sink_id)

    body = json.loads(response.body)
    result = body["results"][0]

    assert storage.delete_calls == [db.insert_calls[0]["storage_path"]]
    assert result["original_file_stored"] is False
    assert any(
        expected_log in message and db.insert_calls[0]["storage_path"] in message
        for message in warning_messages
    )


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("failure_stage", [None, "registration", "source", "supersede", "supersede-ignored", "rename-cancel", "cleanup", "snapshot", "retirement"])
@pytest.mark.parametrize("previous_filename", ["original.pdf", "original-previous.pdf"])
async def test_original_storage_replaces_binary_and_preserves_plaintext_history(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure_stage: str | None, previous_filename: str
) -> None:
    """Replace binary content safely across failures while leaving plaintext versions unchanged."""
    registration_fails = failure_stage in {"registration", "source", "supersede", "supersede-ignored"}
    storage = FileSystemStorage(base_path=tmp_path / "storage")
    db = create_media_database(db_path=str(tmp_path / "media.db"), client_id="original-storage-test")
    try:
        media_id, _, _ = db.add_media_with_keywords(
            title="Existing PDF", content="existing", media_type="pdf", url="file:///source.pdf"
        )
        previous_path = await storage.store("1", media_id, previous_filename, b"previous original")
        db.insert_media_file(media_id, "original", previous_path, file_size=len(b"previous original"),
                             checksum=sha256(b"previous original").hexdigest())
        db.create_document_version(media_id=media_id, content="updated plaintext")
        plaintext_versions = db.get_all_document_versions(media_id, include_content=True)
        assert len(plaintext_versions) == 2
        upload_dirs = []

        async def save_uploads(_files: list[Any], temp_dir: str | Path, **_kwargs: Any) -> tuple[list[dict[str, Any]], list[Any]]:
            """Stage replacement bytes and record the temporary directory for cleanup checks."""
            upload_dirs.append(Path(temp_dir))
            source = Path(temp_dir) / "upload.pdf"
            source.write_bytes(b"new original")
            return [{"path": source, "original_filename": "source.pdf"}], []

        async def process_document(**kwargs: Any) -> dict[str, Any]:
            """Reuse the existing media record as a successful document-processing result."""
            return {
                "status": "Success",
                "db_id": media_id,
                "input_ref": kwargs["item_input_ref"],
                "processing_source": kwargs["processing_source"],
                "media_type": "pdf",
            }

        class InterruptedReader:
            def __init__(self, source):
                self.source = source

            def read(self, size):
                if self.source.tell():
                    raise OSError("interrupted source read")
                return self.source.read(min(size, 3))

            def seek(self, offset):
                return self.source.seek(offset)

            def close(self):
                self.source.close()

        async def fail_cleanup(*_args: Any, **_kwargs: Any) -> Any:
            """Simulate an ordinary post-registration cleanup failure."""
            raise RuntimeError("cleanup unavailable")

        monkeypatch.setattr(input_sourcing, "save_uploaded_files", save_uploads)
        monkeypatch.setattr(ingestion_persistence, "process_document_like_item", process_document)
        monkeypatch.setattr(Storage, "get_storage_backend", lambda: storage)
        if failure_stage == "registration":
            db.get_connection().execute("CREATE TRIGGER reject_file BEFORE INSERT ON MediaFiles "
                                        "BEGIN SELECT RAISE(ABORT, 'registration unavailable'); END")
        elif failure_stage == "supersede-ignored":
            db.get_connection().execute("CREATE TRIGGER reject_file BEFORE UPDATE OF deleted ON MediaFiles "
                                        "BEGIN SELECT RAISE(IGNORE); END")
        elif failure_stage == "supersede":
            db.get_connection().execute("CREATE TRIGGER reject_file BEFORE UPDATE OF deleted ON MediaFiles "
                                        "BEGIN SELECT RAISE(ABORT, 'supersede unavailable'); END")
        elif failure_stage == "retirement":
            db.get_connection().execute("CREATE TRIGGER reject_file BEFORE DELETE ON MediaFiles "
                                        "BEGIN SELECT RAISE(ABORT, 'retirement unavailable'); END")
        elif failure_stage == "source":
            opener = ingestion_persistence.open_safe_local_path
            monkeypatch.setattr(ingestion_persistence, "open_safe_local_path",
                                lambda *args, **kwargs: InterruptedReader(opener(*args, **kwargs)))
        delete = storage.delete
        cleanup = ingestion_persistence.cleanup_superseded_original_files
        if failure_stage == "cleanup":
            monkeypatch.setattr(storage, "delete", fail_cleanup)
        elif failure_stage == "snapshot":
            monkeypatch.setattr(ingestion_persistence, "cleanup_superseded_original_files", fail_cleanup)

        renamed, finish = asyncio.Event(), asyncio.Event()
        if failure_stage == "rename-cancel":
            from tldw_Server_API.app.core.Storage import filesystem_storage

            replace = filesystem_storage.aiofiles.os.replace

            async def hold_committed_rename(source, dest):
                await replace(source, dest)
                renamed.set()
                await finish.wait()

            monkeypatch.setattr(filesystem_storage.aiofiles.os, "replace", hold_committed_rename)

        ingest = ingestion_persistence.add_media_orchestrate(
            background_tasks=BackgroundTasks(),
            form_data=SimpleNamespace(
                media_type="pdf", urls=[], keep_original_file=True,
                perform_chunking=False, perform_analysis=False, generate_embeddings=False,
            ),
            files=[object()], db=db, current_user=SimpleNamespace(id=1),
            usage_log=SimpleNamespace(log_event=lambda *_args, **_kwargs: None),
        )

        if failure_stage == "rename-cancel":
            pending = asyncio.create_task(ingest)
            try:
                await asyncio.wait_for(renamed.wait(), 5)
                pending.cancel()
            finally:
                finish.set()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert db.get_media_file(media_id)["storage_path"] == previous_path  # nosec B101
            assert [p for p in storage.base_path.rglob("*") if p.is_file()] == [storage.base_path / previous_path]  # nosec B101
            return
        response = await ingest
        if failure_stage and failure_stage != "retirement":
            assert (storage.base_path / previous_path).read_bytes() == b"previous original"
        else:
            assert not (storage.base_path / previous_path).exists()
        result = json.loads(response.body)["results"][0]
        assert result["original_file_stored"] is not registration_fails
        current = db.get_media_file(media_id, "original")
        expected = b"previous original" if registration_fails else b"new original"
        assert (storage.base_path / current["storage_path"]).read_bytes() == expected
        assert current["checksum"] == sha256(expected).hexdigest()  # nosec B101
        assert current["file_size"] == len(expected)  # nosec B101
        assert db.get_media_files(media_id) == [current]  # nosec B101
        if failure_stage == "retirement":
            db.get_connection().execute("DROP TRIGGER reject_file")
        if failure_stage in {"cleanup", "snapshot", "retirement"}:
            assert any("cleanup" in warning for warning in result["warnings"])
            assert len(db.get_media_files(media_id, include_deleted=True)) == 2
            monkeypatch.setattr(storage, "delete", delete)
            assert await cleanup(db, storage, media_id) == []
        registered_paths = {record["storage_path"] for record in db.get_media_files(media_id)}
        actual_paths = {str(path.relative_to(storage.base_path)) for path in storage.base_path.rglob("*.pdf")}
        assert actual_paths == registered_paths
        assert len(registered_paths) == 1
        assert db.get_all_document_versions(media_id, include_content=True) == plaintext_versions
        assert all(not directory.exists() for directory in upload_dirs)
    finally:
        db.close_connection()


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("include_new", [False, True])
async def test_add_media_analysis_admission_follows_existing_source_check(monkeypatch, tmp_path, include_new):
    existing_url = "https://example.com/report.pdf"
    new_url = "https://example.com/new-report.pdf"
    db = create_media_database(client_id="2", db_path=str(tmp_path / "media.db"))
    try:
        media_id, _, _ = db.add_media_with_keywords(
            url=existing_url, title="Report", media_type="pdf", content="Saved report.", keywords=[],
        )
        admit = AsyncMock()
        process_document = AsyncMock(return_value={"status": "Success", "db_id": None})
        monkeypatch.setattr(ingestion_persistence, "process_document_like_item", process_document)
        response = await ingestion_persistence.add_media_orchestrate(
            background_tasks=BackgroundTasks(),
            form_data=AddMediaForm(
                media_type="pdf",
                urls=[existing_url, new_url] if include_new else [existing_url],
                perform_analysis=True,
                api_name="deepseek",
            ),
            files=None,
            db=db,
            current_user=SimpleNamespace(id=2),
            usage_log=None,
            admit_after_duplicate_check=admit,
        )
    finally:
        db.close_connection()

    skipped, *remaining = json.loads(response.body)["results"]
    assert skipped["status"] == "Skipped"
    assert skipped["db_id"] == media_id
    assert skipped["warnings"] == ["Analysis skipped because this item is already in your library."]
    if include_new:
        assert remaining[0]["status"] == "Success"
        admit.assert_awaited_once()
        process_document.assert_awaited_once()
        assert process_document.await_args.kwargs["processing_source"] == new_url
    else:
        assert not remaining
        admit.assert_not_awaited()
        process_document.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_media_orchestrate_handles_document_exceptions(monkeypatch, tmp_path, fake_db, fake_storage):
    db = fake_db

    async def fake_save_uploaded_files(_files, temp_dir, **_kwargs):
        ok_path = Path(temp_dir) / "ok.txt"
        ok_path.write_text("ok")
        return [{"path": ok_path, "original_filename": "ok.txt"}], []

    async def fake_process_doc_item_fn(
        *,
        item_input_ref: str,
        processing_source: str,
        media_type: Any,
        **_kwargs: Any,
    ) -> Dict[str, Any]:
        if str(processing_source).startswith("https://fail.test"):
            raise RuntimeError("boom")
        return {
            "status": "Success",
            "input_ref": item_input_ref,
            "processing_source": str(processing_source),
            "media_type": media_type,
            "metadata": {},
            "content": "content",
            "analysis": None,
            "summary": None,
            "analysis_details": None,
            "db_id": 1,
            "db_message": "ok",
        }

    monkeypatch.setattr(input_sourcing, "save_uploaded_files", fake_save_uploaded_files)
    monkeypatch.setattr(ingestion_persistence, "process_document_like_item", fake_process_doc_item_fn)

    form_data = SimpleNamespace(
        media_type="document",
        urls=["https://fail.test/doc"],
        keep_original_file=False,
        perform_chunking=False,
        perform_analysis=False,
        generate_embeddings=False,
    )

    response = await ingestion_persistence.add_media_orchestrate(
        background_tasks=BackgroundTasks(),
        form_data=form_data,
        files=[object()],
        db=db,
        current_user=SimpleNamespace(id=1),
        usage_log=SimpleNamespace(log_event=lambda *_args, **_kwargs: None),
    )

    assert response.status_code == status.HTTP_207_MULTI_STATUS
    body = json.loads(response.body)
    results = body.get("results") or []

    assert any(
        result.get("status") == "Error"
        and result.get("input_ref") == "https://fail.test/doc"
        for result in results
    )
    assert any(
        result.get("status") == "Success" and result.get("input_ref") == "ok.txt"
        for result in results
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_media_orchestrate_passes_auto_chunk_options_to_document_processor(
    monkeypatch,
    fake_db,
):
    captured: Dict[str, Any] = {}

    def fail_legacy_prepare(_form_data: Any) -> None:
        raise AssertionError("legacy chunk option preparation should not run for Auto mode")

    async def fake_process_doc_item_fn(
        *,
        chunk_options: Dict[str, Any] | None,
        item_input_ref: str,
        processing_source: str,
        media_type: Any,
        **_kwargs: Any,
    ) -> Dict[str, Any]:
        captured["chunk_options"] = dict(chunk_options or {})
        return {
            "status": "Success",
            "input_ref": item_input_ref,
            "processing_source": str(processing_source),
            "media_type": media_type,
            "metadata": {},
            "content": "content",
            "analysis": None,
            "summary": None,
            "analysis_details": None,
            "db_id": 1,
            "db_message": "ok",
        }

    monkeypatch.setattr(
        ingestion_persistence,
        "prepare_chunking_options_dict",
        fail_legacy_prepare,
    )
    monkeypatch.setattr(ingestion_persistence, "process_document_like_item", fake_process_doc_item_fn)

    form_data = SimpleNamespace(
        media_type="document",
        urls=["https://example.test/auto.md"],
        keep_original_file=False,
        perform_chunking=True,
        chunking_mode="auto",
        auto_chunking_goal="navigation_summary",
        auto_chunking_use_llm=False,
        chunk_method="words",
        chunk_size=333,
        chunk_overlap=1,
        chunk_language=None,
        transcription_language=None,
        chunking_template_name=None,
        auto_apply_template=True,
        hierarchical_chunking=False,
        hierarchical_template=None,
        use_adaptive_chunking=False,
        use_multi_level_chunking=False,
        custom_chapter_pattern=None,
        enable_contextual_chunking=False,
        contextual_llm_model=None,
        context_window_size=None,
        context_strategy=None,
        context_token_budget=None,
        perform_analysis=False,
        generate_embeddings=False,
        keywords=[],
        title=None,
        author=None,
        overwrite_existing=False,
    )

    response = await ingestion_persistence.add_media_orchestrate(
        background_tasks=BackgroundTasks(),
        form_data=form_data,
        files=[],
        db=fake_db,
        current_user=SimpleNamespace(id=1),
        usage_log=SimpleNamespace(log_event=lambda *_args, **_kwargs: None),
    )

    assert response.status_code == status.HTTP_200_OK
    assert captured["chunk_options"]["method"] == "semantic"
    assert captured["chunk_options"]["max_size"] == 1400
    assert captured["chunk_options"]["overlap"] == 100
    assert captured["chunk_options"]["method"] != "words"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_media_orchestrate_passes_auto_chunk_options_to_batch_processor(
    monkeypatch,
    fake_db,
):
    captured: Dict[str, Any] = {}

    def fail_legacy_prepare(_form_data: Any) -> None:
        raise AssertionError("legacy chunk option preparation should not run for Auto mode")

    async def fake_process_batch_media(**kwargs: Any) -> List[Dict[str, Any]]:
        captured["chunk_options"] = dict(kwargs.get("chunk_options") or {})
        return [
            {
                "status": "Success",
                "input_ref": "https://example.test/audio.mp3",
                "processing_source": "https://example.test/audio.mp3",
                "media_type": "audio",
                "metadata": {},
                "content": "transcript",
                "analysis": None,
                "summary": None,
                "analysis_details": None,
                "db_id": 1,
                "db_message": "ok",
            }
        ]

    monkeypatch.setattr(
        ingestion_persistence,
        "prepare_chunking_options_dict",
        fail_legacy_prepare,
    )
    monkeypatch.setattr(ingestion_persistence, "process_batch_media", fake_process_batch_media)

    form_data = SimpleNamespace(
        media_type="audio",
        urls=["https://example.test/audio.mp3"],
        keep_original_file=False,
        perform_chunking=True,
        chunking_mode="auto",
        auto_chunking_goal="qa_search",
        auto_chunking_use_llm=False,
        chunk_method="words",
        chunk_size=333,
        chunk_overlap=1,
        chunk_language=None,
        transcription_language=None,
        chunking_template_name=None,
        auto_apply_template=True,
        hierarchical_chunking=False,
        hierarchical_template=None,
        use_adaptive_chunking=False,
        use_multi_level_chunking=False,
        custom_chapter_pattern=None,
        enable_contextual_chunking=False,
        contextual_llm_model=None,
        context_window_size=None,
        context_strategy=None,
        context_token_budget=None,
        perform_analysis=False,
        generate_embeddings=False,
        keywords=[],
        title=None,
        author=None,
        overwrite_existing=False,
    )

    response = await ingestion_persistence.add_media_orchestrate(
        background_tasks=BackgroundTasks(),
        form_data=form_data,
        files=[],
        db=fake_db,
        current_user=SimpleNamespace(id=1),
        usage_log=SimpleNamespace(log_event=lambda *_args, **_kwargs: None),
    )

    assert response.status_code == status.HTTP_200_OK
    assert captured["chunk_options"]["method"] == "sentences"
    assert captured["chunk_options"]["max_size"] == 700
    assert captured["chunk_options"]["overlap"] == 140
    assert captured["chunk_options"]["method"] != "words"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_media_orchestrate_partial_upload_errors_returns_multi_status(monkeypatch, fake_db, fake_storage):
    db = fake_db

    async def fake_save_uploaded_files(_files, temp_dir, **_kwargs):
        ok_path = Path(temp_dir) / "ok.pdf"
        ok_path.write_bytes(b"ok")
        return (
            [{"path": ok_path, "original_filename": "ok.pdf"}],
            [
                {
                    "original_filename": "bad.exe",
                    "input_ref": "bad.exe",
                    "status": "Error",
                    "error": "File type '.exe' is not allowed for security reasons",
                }
            ],
        )

    async def fake_process_doc_item_fn(
        *,
        item_input_ref: str,
        processing_source: str,
        media_type: Any,
        **_kwargs: Any,
    ) -> Dict[str, Any]:
        return {
            "status": "Success",
            "input_ref": item_input_ref,
            "processing_source": str(processing_source),
            "media_type": media_type,
            "metadata": {},
            "content": "content",
            "analysis": None,
            "summary": None,
            "analysis_details": None,
            "db_id": 1,
            "db_message": "ok",
        }

    monkeypatch.setattr(input_sourcing, "save_uploaded_files", fake_save_uploaded_files)
    monkeypatch.setattr(ingestion_persistence, "process_document_like_item", fake_process_doc_item_fn)

    form_data = SimpleNamespace(
        media_type="pdf",
        urls=[],
        keep_original_file=False,
        perform_chunking=False,
        perform_analysis=False,
        generate_embeddings=False,
    )

    response = await ingestion_persistence.add_media_orchestrate(
        background_tasks=BackgroundTasks(),
        form_data=form_data,
        files=[object(), object()],
        db=db,
        current_user=SimpleNamespace(id=1),
        usage_log=SimpleNamespace(log_event=lambda *_args, **_kwargs: None),
    )

    assert response.status_code == status.HTTP_207_MULTI_STATUS
    body = json.loads(response.body)
    results = body.get("results") or []
    assert any(r.get("status") == "Error" and r.get("input_ref") == "bad.exe" for r in results)
    assert any(r.get("status") == "Success" and r.get("input_ref") == "ok.pdf" for r in results)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_media_orchestrate_document_concurrency_limit(monkeypatch, fake_db, fake_storage):
    db = fake_db
    monkeypatch.setenv("DOCUMENT_LIKE_CONCURRENCY", "2")

    async def fake_save_uploaded_files(_files, temp_dir, **_kwargs):
        saved = []
        for idx in range(5):
            path = Path(temp_dir) / f"doc_{idx}.txt"
            path.write_text("ok")
            saved.append({"path": path, "original_filename": f"doc_{idx}.txt"})
        return saved, []

    state = {"current": 0, "max": 0}
    lock = asyncio.Lock()

    async def fake_process_doc_item_fn(
        *,
        item_input_ref: str,
        processing_source: str,
        media_type: Any,
        **_kwargs: Any,
    ) -> Dict[str, Any]:
        async with lock:
            state["current"] += 1
            state["max"] = max(state["max"], state["current"])
        await asyncio.sleep(0.05)
        async with lock:
            state["current"] -= 1
        return {
            "status": "Success",
            "input_ref": item_input_ref,
            "processing_source": str(processing_source),
            "media_type": media_type,
            "metadata": {},
            "content": "content",
            "analysis": None,
            "summary": None,
            "analysis_details": None,
            "db_id": 1,
            "db_message": "ok",
        }

    monkeypatch.setattr(input_sourcing, "save_uploaded_files", fake_save_uploaded_files)
    monkeypatch.setattr(ingestion_persistence, "process_document_like_item", fake_process_doc_item_fn)

    form_data = SimpleNamespace(
        media_type="document",
        urls=[],
        keep_original_file=False,
        perform_chunking=False,
        perform_analysis=False,
        generate_embeddings=False,
    )

    response = await ingestion_persistence.add_media_orchestrate(
        background_tasks=BackgroundTasks(),
        form_data=form_data,
        files=[object() for _ in range(5)],
        db=db,
        current_user=SimpleNamespace(id=1),
        usage_log=SimpleNamespace(log_event=lambda *_args, **_kwargs: None),
    )

    assert response.status_code == status.HTTP_200_OK
    assert state["max"] <= 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_media_orchestrate_records_ingestion_bytes_in_shared_ledger(monkeypatch, fake_db):
    async def fake_save_uploaded_files(_files, temp_dir, **_kwargs):
        path = Path(temp_dir) / "doc.txt"
        path.write_bytes(b"hello-world")
        return [{"path": path, "original_filename": "doc.txt"}], []

    async def fake_process_doc_item_fn(
        *,
        item_input_ref: str,
        processing_source: str,
        media_type: Any,
        **_kwargs: Any,
    ) -> Dict[str, Any]:
        return {
            "status": "Success",
            "input_ref": item_input_ref,
            "processing_source": str(processing_source),
            "media_type": media_type,
            "metadata": {},
            "content": "content",
            "analysis": None,
            "summary": None,
            "analysis_details": None,
            "db_id": 1,
            "db_message": "ok",
        }

    monkeypatch.setattr(input_sourcing, "save_uploaded_files", fake_save_uploaded_files)
    monkeypatch.setattr(ingestion_persistence, "process_document_like_item", fake_process_doc_item_fn)
    monkeypatch.setattr(storage_quota_service, "get_storage_quota_service", lambda: _FakeUploadQuotaService())

    recorded: dict[str, Any] = {}

    async def _fake_record(
        *,
        entity_scope: str,
        entity_value: str,
        units: int,
        op_id: str,
    ) -> bool:
        recorded["entity_scope"] = entity_scope
        recorded["entity_value"] = entity_value
        recorded["units"] = units
        recorded["op_id"] = op_id
        return True

    monkeypatch.setattr(
        ingestion_persistence,
        "_record_media_ingestion_bytes_ledger_entry",
        _fake_record,
    )

    form_data = SimpleNamespace(
        media_type="document",
        urls=[],
        keep_original_file=False,
        perform_chunking=False,
        perform_analysis=False,
        generate_embeddings=False,
    )

    # add_media_orchestrate accepts `request` but never reads it (no rg_governor /
    # rg_policy_loader lookups remain); omit it rather than faking fields production
    # doesn't consult.
    response = await ingestion_persistence.add_media_orchestrate(
        background_tasks=BackgroundTasks(),
        form_data=form_data,
        files=[object()],
        db=fake_db,
        current_user=SimpleNamespace(id=42),
        usage_log=SimpleNamespace(log_event=lambda *_args, **_kwargs: None),
    )

    assert response.status_code == status.HTTP_200_OK
    assert recorded["entity_scope"] == "user"
    assert recorded["entity_value"] == "42"
    assert recorded["units"] == len(b"hello-world")
    # Server-generated: a client-repeatable X-Request-ID would dedupe away later charges.
    assert "req-abc" not in recorded["op_id"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_process_batch_media_test_mode_accepts_single_letter_y(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("TEST_MODE", "y")
    monkeypatch.delenv("TESTING", raising=False)

    captured: dict[str, Any] = {}

    def _fake_evaluate_url_policy(url: str, block_private_override: bool | None = None):
        captured["url"] = url
        captured["block_private_override"] = block_private_override
        return SimpleNamespace(allowed=False, reason="blocked-for-test")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Security.egress.evaluate_url_policy",
        _fake_evaluate_url_policy,
        raising=True,
    )

    url = "https://example.com/demo.mp3"
    results = await ingestion_persistence.process_batch_media(
        media_type="audio",
        urls=[url],
        uploaded_file_paths=[],
        source_to_ref_map={url: url},
        form_data=SimpleNamespace(overwrite_existing=False, transcription_model=None),
        chunk_options=None,
        loop=asyncio.get_running_loop(),
        db_path=str(tmp_path / "media.db"),
        client_id="test-client",
        temp_dir=tmp_path,
    )

    assert captured.get("url") == url
    assert captured.get("block_private_override") is False
    assert len(results) == 1
    assert "URL blocked by security policy" in str(results[0].get("error"))

@pytest.mark.unit
@pytest.mark.parametrize(
    ("saved_files", "expected"),
    [(None, None), ([], None), ([{}], None), ([{"original_filename": "first.txt"}, {"original_filename": "later.txt"}], "first.txt")],
)
def test_first_saved_filename_preserves_upload_selection(saved_files, expected):
    assert input_sourcing.first_saved_filename(saved_files) == expected  # nosec B101 -- Preserve first-upload selection and absence.


@pytest.mark.unit
def test_first_saved_filename_leaves_malformed_input_to_the_callers_error_policy():
    with pytest.raises(AttributeError):
        input_sourcing.first_saved_filename([None])


@pytest.mark.unit
@pytest.mark.asyncio
async def test_original_copy_hashes_one_pass_outside_event_loop(monkeypatch, tmp_path: Path) -> None:
    """A multi-chunk copy must yield to the loop and hash exactly the bytes stored."""
    import threading

    source = tmp_path / "upload.pdf"
    data = bytes(range(256)) * 8193
    source.write_bytes(data)
    storage = FileSystemStorage(tmp_path / "store")
    loop = asyncio.get_running_loop()
    main = threading.get_ident()
    resumed = threading.Event()
    reads = []
    opener = ingestion_persistence.open_safe_local_path

    class CountingFile:
        def __init__(self, handle):
            self.handle = handle

        def read(self, size=-1):
            if not reads and threading.get_ident() != main:
                loop.call_soon_threadsafe(resumed.set)
                if not resumed.wait(5):
                    raise TimeoutError("Loop blocked during source read")
            chunk = self.handle.read(size)
            reads.append((threading.get_ident(), len(chunk)))
            return chunk

        def __getattr__(self, name):
            return getattr(self.handle, name)

    monkeypatch.setattr(
        ingestion_persistence, "open_safe_local_path", lambda *args, **kwargs: CountingFile(opener(*args, **kwargs))
    )
    key, checksum = await ingestion_persistence._hash_and_store_original_file(
        storage, source, tmp_path, user_id="18", media_id=7, mime_type="application/pdf"
    )
    assert sum(size for _, size in reads) == len(data)
    assert len([size for _, size in reads if size]) >= 3
    assert resumed.is_set() and all(thread != main for thread, _ in reads)
    assert checksum == sha256(data).hexdigest()
    assert await storage.get_size(key) == len(data)
    assert (await storage.retrieve(key)).read() == data
    assert Path(key).parent == Path("18/media/7")
    assert Path(key).suffix == ".pdf"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_original_storage_digest_tracks_copy_after_backend_preview(tmp_path: Path) -> None:
    """Backends can inspect the first bytes, rewind, then consume a reusable buffer."""
    source = tmp_path / "input.pdf"
    payload = b"%PDF contents"
    source.write_bytes(payload)
    copied = bytearray()

    async def copy_with_preview(*, data, filename, **kwargs):
        data.read(4)
        data.seek(0)
        buf = bytearray(5)
        while count := data.readinto(buf):
            copied.extend(buf[:count])
        data.seek(0)
        return filename

    _, checksum = await ingestion_persistence._hash_and_store_original_file(
        SimpleNamespace(store=copy_with_preview), source, tmp_path, user_id="1", media_id=9, mime_type="application/pdf"
    )
    assert copied == payload
    assert checksum == sha256(payload).hexdigest()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_original_storage_retains_blob_when_commitment_lookup_fails(
    monkeypatch: pytest.MonkeyPatch, fake_storage: _FakeStorage
) -> None:
    """#5026: Uncertain MediaFiles lookup during rollback must retain the stored blob."""
    storage = fake_storage

    class _LookupFailingDB(_FailingMediaFileDB):
        def get_media_files(self, media_id: int, *, include_deleted: bool = False) -> list[dict[str, Any]]:
            raise RuntimeError("transient db error")

    db = _LookupFailingDB(RuntimeError("registration failed"))

    async def fake_save_uploaded_files(_files: list[Any], temp_dir: str | Path, **_kwargs: Any):
        file_path = Path(temp_dir) / "stored_one.pdf"
        file_path.write_bytes(b"file-one")
        return [{"path": file_path, "original_filename": "source.pdf"}], []

    async def fake_process_doc_item_fn(*, item_input_ref: str, processing_source: str, media_type: Any, **_kwargs: Any):
        return {
            "status": "Success",
            "input_ref": item_input_ref,
            "processing_source": str(processing_source),
            "media_type": media_type,
            "metadata": {},
            "content": "content",
            "analysis": None,
            "summary": None,
            "analysis_details": None,
            "db_id": 11,
            "db_message": "ok",
        }

    monkeypatch.setattr(input_sourcing, "save_uploaded_files", fake_save_uploaded_files)
    monkeypatch.setattr(ingestion_persistence, "process_document_like_item", fake_process_doc_item_fn)
    monkeypatch.setattr(Storage, "get_storage_backend", lambda: storage)

    form_data = SimpleNamespace(
        media_type="pdf",
        urls=[],
        keep_original_file=True,
        perform_chunking=False,
        perform_analysis=False,
        generate_embeddings=False,
    )
    response = await ingestion_persistence.add_media_orchestrate(
        background_tasks=BackgroundTasks(),
        form_data=form_data,
        files=[object()],
        db=db,
        current_user=SimpleNamespace(id=1),
        usage_log=SimpleNamespace(log_event=lambda *_args, **_kwargs: None),
    )
    assert response.status_code == 200
    assert storage.delete_calls == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_original_storage_keeps_original_stored_when_post_commit_reconcile_fails(
    monkeypatch: pytest.MonkeyPatch, fake_storage: _FakeStorage
) -> None:
    """#5026: Committed original stays original_file_stored=True with a warning if reconcile fails."""
    storage = fake_storage

    class _CommittedDB(_FakeDB):
        def get_media_files(self, media_id: int, *, include_deleted: bool = False) -> list[dict[str, Any]]:
            return [{"storage_path": f"storage/{media_id}/{storage.calls[-1]['filename']}"}]

    class _LostAckQuotaService(_FakeUploadQuotaService):
        async def register_media_original(self, user_id: int, db: Any, **metadata: Any) -> None:
            raise RuntimeError("lost ack after commit")

        async def reconcile_media_originals(self, user_id: int, db: Any) -> int:
            raise RuntimeError("reconcile unavailable")

    db = _CommittedDB()
    monkeypatch.setattr(storage_quota_service, "get_storage_quota_service", _LostAckQuotaService)

    async def fake_save_uploaded_files(_files: list[Any], temp_dir: str | Path, **_kwargs: Any):
        file_path = Path(temp_dir) / "stored_one.pdf"
        file_path.write_bytes(b"file-one")
        return [{"path": file_path, "original_filename": "source.pdf"}], []

    async def fake_process_doc_item_fn(*, item_input_ref: str, processing_source: str, media_type: Any, **_kwargs: Any):
        return {
            "status": "Success",
            "input_ref": item_input_ref,
            "processing_source": str(processing_source),
            "media_type": media_type,
            "metadata": {},
            "content": "content",
            "analysis": None,
            "summary": None,
            "analysis_details": None,
            "db_id": 12,
            "db_message": "ok",
        }

    monkeypatch.setattr(input_sourcing, "save_uploaded_files", fake_save_uploaded_files)
    monkeypatch.setattr(ingestion_persistence, "process_document_like_item", fake_process_doc_item_fn)
    monkeypatch.setattr(Storage, "get_storage_backend", lambda: storage)

    form_data = SimpleNamespace(
        media_type="pdf",
        urls=[],
        keep_original_file=True,
        perform_chunking=False,
        perform_analysis=False,
        generate_embeddings=False,
    )
    response = await ingestion_persistence.add_media_orchestrate(
        background_tasks=BackgroundTasks(),
        form_data=form_data,
        files=[object()],
        db=db,
        current_user=SimpleNamespace(id=1),
        usage_log=SimpleNamespace(log_event=lambda *_args, **_kwargs: None),
    )
    payload = json.loads(response.body)
    item_result = payload["results"][0]
    assert item_result["original_file_stored"] is True
    assert any("reconciliation failed" in w for w in (item_result.get("warnings") or []))
    assert storage.delete_calls == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_original_storage_deletes_unreferenced_blob_under_cancel(
    monkeypatch: pytest.MonkeyPatch, fake_storage: _FakeStorage
) -> None:
    """#5026: Cancellation during unreferenced registration shields blob deletion and re-raises."""
    storage = fake_storage
    db = _FakeDB()

    class _CancellingQuotaService(_FakeUploadQuotaService):
        async def register_media_original(self, user_id: int, db: Any, **metadata: Any) -> None:
            raise asyncio.CancelledError()

    monkeypatch.setattr(storage_quota_service, "get_storage_quota_service", _CancellingQuotaService)

    async def fake_save_uploaded_files(_files: list[Any], temp_dir: str | Path, **_kwargs: Any):
        file_path = Path(temp_dir) / "stored_one.pdf"
        file_path.write_bytes(b"file-one")
        return [{"path": file_path, "original_filename": "source.pdf"}], []

    async def fake_process_doc_item_fn(*, item_input_ref: str, processing_source: str, media_type: Any, **_kwargs: Any):
        return {
            "status": "Success",
            "input_ref": item_input_ref,
            "processing_source": str(processing_source),
            "media_type": media_type,
            "metadata": {},
            "content": "content",
            "analysis": None,
            "summary": None,
            "analysis_details": None,
            "db_id": 13,
            "db_message": "ok",
        }

    monkeypatch.setattr(input_sourcing, "save_uploaded_files", fake_save_uploaded_files)
    monkeypatch.setattr(ingestion_persistence, "process_document_like_item", fake_process_doc_item_fn)
    monkeypatch.setattr(Storage, "get_storage_backend", lambda: storage)

    form_data = SimpleNamespace(
        media_type="pdf",
        urls=[],
        keep_original_file=True,
        perform_chunking=False,
        perform_analysis=False,
        generate_embeddings=False,
    )
    with pytest.raises(asyncio.CancelledError):
        await ingestion_persistence.add_media_orchestrate(
            background_tasks=BackgroundTasks(),
            form_data=form_data,
            files=[object()],
            db=db,
            current_user=SimpleNamespace(id=1),
            usage_log=SimpleNamespace(log_event=lambda *_args, **_kwargs: None),
        )
    assert len(storage.delete_calls) == 1
    assert storage.delete_calls[0] == f"storage/13/{storage.calls[-1]['filename']}"
