import io
import json
import zipfile
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import chatbooks as chatbooks_endpoints
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Chatbooks.chatbook_models import (
    ChatbookManifest,
    ChatbookVersion,
    ExportJob,
    ExportStatus,
    ImportJob,
    ImportStatus,
)
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.Chatbooks.exceptions import JobError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.unit


class _DummyAuditService:
    async def log_event(self, *args, **kwargs) -> None:
        return None


async def _override_user() -> User:
    return User(id=1, username="tester", email=None, is_active=True)


def _make_app(service) -> FastAPI:
    app = FastAPI()
    app.include_router(chatbooks_endpoints.router, prefix="/api/v1")
    app.dependency_overrides[chatbooks_endpoints.get_chatbook_service] = lambda: service
    app.dependency_overrides[chatbooks_endpoints.get_request_user] = _override_user
    app.dependency_overrides[chatbooks_endpoints.get_audit_service_for_user] = lambda: _DummyAuditService()
    return app


def _make_chatbook_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w") as zf:
        manifest = {
            "version": "1.0.0",
            "name": "Preview Test",
            "description": "Test manifest",
            "created_at": "2024-01-01T00:00:00",
            "updated_at": "2024-01-01T00:00:00",
            "content_items": [],
            "configuration": {},
            "statistics": {},
            "metadata": {},
            "user_info": {"user_id": "test"},
        }
        zf.writestr("manifest.json", json.dumps(manifest))
    return buf.getvalue()


class _MissingJobService:
    db = None

    def cancel_export_job(self, job_id: str):
        raise JobError(f"Export job {job_id} not found", job_id=job_id)

    def cancel_import_job(self, job_id: str):
        raise JobError(f"Import job {job_id} not found", job_id=job_id)

    def delete_export_job(self, job_id: str):
        raise JobError(f"Export job {job_id} not found", job_id=job_id)

    def delete_import_job(self, job_id: str):
        raise JobError(f"Import job {job_id} not found", job_id=job_id)


class _InvalidTransitionService:
    db = None

    def cancel_export_job(self, _job_id: str):
        return False

    def cancel_import_job(self, _job_id: str):
        return False

    def delete_export_job(self, _job_id: str):
        return False

    def delete_import_job(self, _job_id: str):
        return False


class _PreviewStatsService:
    db = None

    def preview_chatbook(self, _file_path: str):
        manifest = ChatbookManifest(
            version=ChatbookVersion.V1,
            name="stats",
            description="preview",
            created_at=datetime(2024, 1, 1),
            updated_at=datetime(2024, 1, 1),
            total_prompts=7,
            total_evaluations=5,
            total_embeddings=9,
        )
        return manifest, None


class _PreviewInvalidManifestService:
    db = None

    def preview_chatbook(self, _file_path: str):
        return None, "Invalid chatbook manifest"


class _PreviewExplodingService:
    db = None

    def preview_chatbook(self, _file_path: str):
        raise RuntimeError("preview exploded")


class _OpenWebUIPreviewService:
    db = None

    def preview_openwebui_json(self, file_path: str):
        self.preview_path = file_path
        return {
            "chat_count": 1,
            "message_count": 2,
            "branched_chat_count": 1,
            "duplicate_chat_count": 0,
            "attachment_reference_count": 0,
            "malformed_chat_count": 0,
            "warnings": [],
            "items": [
                {
                    "external_ref": "chat-1",
                    "title": "OpenWebUI chat",
                    "message_count": 2,
                    "branched": True,
                    "duplicate": False,
                    "warning_count": 0,
                }
            ],
        }, None


class _OpenWebUIImportService:
    db = None

    def __init__(self) -> None:
        self.called_kwargs = None

    async def import_chatbook(self, **kwargs):
        self.called_kwargs = kwargs
        assert kwargs["source_format"] == "openwebui_json"
        return True, "ok", {
            "imported_chats": 1,
            "skipped_chats": 0,
            "failed_chats": 0,
            "imported_messages": 2,
            "skipped_messages": 0,
            "duplicate_chats": 0,
            "warnings": [],
        }


class _ListJobsService:
    db = None

    def __init__(self) -> None:
        created = datetime(2024, 1, 1)
        self._export_jobs = [
            ExportJob(
                job_id=f"export-{index}",
                user_id="1",
                status=ExportStatus.PENDING,
                chatbook_name=f"Export {index}",
                created_at=created,
            )
            for index in range(3)
        ]
        self._import_jobs = [
            ImportJob(
                job_id=f"import-{index}",
                user_id="1",
                status=ImportStatus.PENDING,
                chatbook_path=f"/tmp/import-{index}.chatbook",
                created_at=created,
            )
            for index in range(3)
        ]
        self._import_jobs[0].chatbook_path = (
            "/private/tmp/import_0123456789abcdef0123456789abcdef_Family-backup.chatbook"
        )
        self._import_jobs[0].metadata = {
            "source_filename": "/Users/tester/Family-backup.chatbook",
            "chatbook_name": "Family research backup",
            "diagnostics": {
                "path": r"\\fileserver\team share\import logs\import.log",
                r"C:\Program Data\chatbooks\source.db": "metadata key",
                "review": r"Review C:\Program Data\chatbooks\import log.txt",
            },
        }
        self._import_jobs[0].error_message = (
            'Import failed at "C:\\Users\\tester\\My Backups\\Family backup.chatbook" '
            r"from \\fileserver\team share\Family backup.chatbook"
        )
        self._import_jobs[0].warnings = [
            r"Review C:\Program Data\chatbooks\import log.txt"
        ]
        self._import_jobs[0].conflicts = [
            {"detail": r"Existing item C:\Users\tester\Account Data\account.db"}
        ]

    def count_export_jobs(self) -> int:
        return len(self._export_jobs)

    def list_export_jobs(self, *, limit: int, offset: int):
        return self._export_jobs[offset:offset + limit]

    def count_import_jobs(self) -> int:
        return len(self._import_jobs)

    def list_import_jobs(self, *, limit: int, offset: int):
        return self._import_jobs[offset:offset + limit]


class _BulkRemoveFinishedJobsService:
    def delete_finished_jobs(self):
        return {
            "export_jobs_removed": 75,
            "import_jobs_removed": 64,
        }


class _ContinuationFailedService:
    db = None

    async def continue_chatbook_export(self, **kwargs):
        _ = kwargs
        return False, "continuation backend exploded at /private/db/path", None


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/chatbooks/export/jobs/missing",
        "/api/v1/chatbooks/import/jobs/missing",
        "/api/v1/chatbooks/export/jobs/missing/remove",
        "/api/v1/chatbooks/import/jobs/missing/remove",
    ],
)
def test_job_endpoints_map_joberror_to_404(path):
    app = _make_app(_MissingJobService())

    with TestClient(app) as client:
        response = client.delete(path)

    assert response.status_code == 404
    assert "not found" in response.json().get("detail", "").lower()


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/chatbooks/export/jobs/test-job",
        "/api/v1/chatbooks/import/jobs/test-job",
        "/api/v1/chatbooks/export/jobs/test-job/remove",
        "/api/v1/chatbooks/import/jobs/test-job/remove",
    ],
)
def test_job_endpoints_keep_invalid_transition_as_400(path):
    app = _make_app(_InvalidTransitionService())

    with TestClient(app) as client:
        response = client.delete(path)

    assert response.status_code == 400


def test_preview_preserves_prompt_eval_embedding_stats():
    app = _make_app(_PreviewStatsService())
    files = {"file": ("preview.chatbook", _make_chatbook_bytes(), "application/zip")}

    with TestClient(app) as client:
        response = client.post("/api/v1/chatbooks/preview", files=files)

    assert response.status_code == 200, response.text
    manifest = response.json().get("manifest", {})
    assert manifest.get("total_prompts") == 7
    assert manifest.get("total_evaluations") == 5
    assert manifest.get("total_embeddings") == 9


def test_preview_maps_service_validation_errors_to_400():
    app = _make_app(_PreviewInvalidManifestService())
    files = {"file": ("preview.chatbook", _make_chatbook_bytes(), "application/zip")}

    with TestClient(app) as client:
        response = client.post("/api/v1/chatbooks/preview", files=files)

    assert response.status_code == 400
    assert response.json().get("detail") == "Invalid chatbook manifest"


def test_preview_maps_unexpected_service_failures_to_500():
    app = _make_app(_PreviewExplodingService())
    files = {"file": ("preview.chatbook", _make_chatbook_bytes(), "application/zip")}

    with TestClient(app) as client:
        response = client.post("/api/v1/chatbooks/preview", files=files)

    assert response.status_code == 500
    assert response.json().get("detail") == "An error occurred while previewing the chatbook"


def test_preview_openwebui_json_source_format_skips_archive_validation(monkeypatch):
    app = _make_app(_OpenWebUIPreviewService())

    def _fail_zip_validation(_path: str):
        raise AssertionError("OpenWebUI JSON preview must not validate as a ZIP archive")

    monkeypatch.setattr(chatbooks_endpoints.ChatbookValidator, "validate_zip_file", _fail_zip_validation)

    files = {"file": ("openwebui.json", b"[]", "application/json")}
    data = {"source_format": "openwebui_json"}

    with TestClient(app) as client:
        response = client.post("/api/v1/chatbooks/preview", files=files, data=data)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source_format"] == "openwebui_json"
    assert body["manifest"] is None
    assert body["openwebui_preview"]["chat_count"] == 1
    assert body["openwebui_preview"]["items"][0]["branched"] is True


def test_import_openwebui_json_source_format_skips_archive_validation(monkeypatch):
    service = _OpenWebUIImportService()
    app = _make_app(service)

    def _fail_zip_validation(_path: str):
        raise AssertionError("OpenWebUI JSON import must not validate as a ZIP archive")

    monkeypatch.setattr(chatbooks_endpoints.ChatbookValidator, "validate_zip_file", _fail_zip_validation)

    files = {"file": ("openwebui.json", b"[]", "application/json")}
    data = {
        "source_format": "openwebui_json",
        "import_media": "false",
        "import_embeddings": "false",
        "async_mode": "false",
    }

    with TestClient(app) as client:
        response = client.post("/api/v1/chatbooks/import", files=files, data=data)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source_format"] == "openwebui_json"
    assert body["openwebui_result"]["imported_chats"] == 1
    assert service.called_kwargs["source_format"] == "openwebui_json"
    assert service.called_kwargs["source_filename"] == "openwebui.json"


@pytest.mark.parametrize(
    ("content_selections", "expected_detail"),
    [
        (
            json.dumps({"not_a_content_type": ["item-1"]}),
            "Unsupported content type in content_selections: not_a_content_type",
        ),
        (
            json.dumps({"conversation": ["conv-1", 42]}),
            "content_selections values must be lists of strings",
        ),
    ],
)
def test_import_rejects_invalid_multipart_content_selections(content_selections, expected_detail):
    service = _OpenWebUIImportService()
    app = _make_app(service)
    files = {"file": ("openwebui.json", b"[]", "application/json")}
    data = {
        "source_format": "openwebui_json",
        "content_selections": content_selections,
        "import_media": "false",
        "import_embeddings": "false",
        "async_mode": "false",
    }

    with TestClient(app) as client:
        response = client.post("/api/v1/chatbooks/import", files=files, data=data)

    assert response.status_code == 400
    assert response.json().get("detail") == expected_detail
    assert service.called_kwargs is None


def test_job_list_routes_include_canonical_pagination():
    app = _make_app(_ListJobsService())

    with TestClient(app) as client:
        export_response = client.get("/api/v1/chatbooks/export/jobs?limit=2&offset=0")
        import_response = client.get("/api/v1/chatbooks/import/jobs?limit=1&offset=1")

    assert export_response.status_code == 200, export_response.text
    export_payload = export_response.json()
    assert len(export_payload["jobs"]) == 2
    assert export_payload["total"] == 3
    assert export_payload["has_more"] is True
    assert export_payload["next_offset"] == 2
    assert export_payload["pagination"] == {
        "mode": "offset",
        "total": 3,
        "limit": 2,
        "offset": 0,
        "has_more": True,
        "next_offset": 2,
    }

    assert import_response.status_code == 200, import_response.text
    import_payload = import_response.json()
    assert len(import_payload["jobs"]) == 1
    assert import_payload["total"] == 3
    assert import_payload["has_more"] is True
    assert import_payload["next_offset"] == 2
    assert import_payload["pagination"] == {
        "mode": "offset",
        "total": 3,
        "limit": 1,
        "offset": 1,
        "has_more": True,
        "next_offset": 2,
    }


def test_import_job_list_exposes_redacted_human_readable_identity():
    app = _make_app(_ListJobsService())

    with TestClient(app) as client:
        response = client.get("/api/v1/chatbooks/import/jobs?limit=1&offset=0")

    assert response.status_code == 200, response.text
    job = response.json()["jobs"][0]
    assert job["source_filename"] == "Family-backup.chatbook"
    assert job["chatbook_name"] == "Family research backup"
    assert job["chatbook_path"] == "Family-backup.chatbook"
    assert "/private/" not in job["chatbook_path"]
    assert "/private/" not in job["source_filename"]
    assert "/Users/" not in job["source_filename"]
    assert job["error_message"] == "Import failed at [redacted-path] from [redacted-path]"
    serialized_job = json.dumps(job)
    assert "/Users/" not in serialized_job
    assert "/private/" not in serialized_job
    assert "/var/" not in serialized_job
    assert "/tmp/" not in serialized_job
    assert "C:\\\\Users" not in serialized_job
    assert "fileserver" not in serialized_job
    assert "Program Data" not in serialized_job
    assert "Account Data" not in serialized_job
    assert "My Backups" not in serialized_job
    assert job["metadata"]["source_filename"] == "Family-backup.chatbook"


def test_import_job_list_redacts_path_like_chatbook_name():
    service = _ListJobsService()
    service._import_jobs[0].metadata["chatbook_name"] = (
        r"C:\Program Data\chatbooks\Family backup.chatbook"
    )
    app = _make_app(service)

    with TestClient(app) as client:
        response = client.get("/api/v1/chatbooks/import/jobs?limit=1&offset=0")

    assert response.status_code == 200, response.text
    assert response.json()["jobs"][0]["chatbook_name"] == "[redacted-path]"


def test_remove_finished_job_history_offloads_server_side_bulk_operation(monkeypatch):
    service = _BulkRemoveFinishedJobsService()
    to_thread = AsyncMock(
        return_value={
            "export_jobs_removed": 75,
            "import_jobs_removed": 64,
        }
    )
    monkeypatch.setattr(chatbooks_endpoints.asyncio, "to_thread", to_thread)
    app = _make_app(service)

    with TestClient(app) as client:
        response = client.delete("/api/v1/chatbooks/jobs/finished")

    assert response.status_code == 200, response.text
    assert response.json() == {
        "success": True,
        "message": "Removed 139 finished Chatbook job records",
        "export_jobs_removed": 75,
        "import_jobs_removed": 64,
    }
    to_thread.assert_awaited_once_with(service.delete_finished_jobs)


def _evaluation_page(evaluation_id, cursor):
    return {"evaluation_id": evaluation_id, "continuation_token": cursor}


@pytest.mark.parametrize("continuations", [
    [{"evaluation_id": "eval"}],
    [_evaluation_page(" ", "cursor")],
    [_evaluation_page("eval", 123)],
    [_evaluation_page("eval", "  ")],
    [_evaluation_page("eval", "first"), _evaluation_page("eval", "second")],
])
def test_continue_export_rejects_invalid_pages_before_dispatch(continuations):
    service = AsyncMock()
    service.continue_chatbook_export.return_value = (False, "unexpected dispatch", None)
    with TestClient(_make_app(service)) as client:
        response = client.post(
            "/api/v1/chatbooks/export/continue",
            json={"export_id": "export-1", "continuations": continuations},
        )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert isinstance(detail, list) and detail
    assert any("continuations" in err.get("loc", ()) for err in detail)
    service.continue_chatbook_export.assert_not_awaited()


def test_continue_export_sanitizes_service_failure_message():
    app = _make_app(_ContinuationFailedService())

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/chatbooks/export/continue",
            json={
                "export_id": "export-1",
                "continuations": [_evaluation_page("eval", "cursor")],
            },
        )

    assert response.status_code == 500
    assert response.json().get("detail") == "An error occurred while continuing the chatbook export"


def test_health_sanitizes_storage_base_failure(monkeypatch):
    def _explode_storage_base():
        raise RuntimeError("chatbook storage exploded at /private/chatbooks")

    monkeypatch.setattr(
        chatbooks_endpoints.DatabasePaths,
        "get_user_db_base_dir",
        _explode_storage_base,
    )
    app = _make_app(object())

    with TestClient(app) as client:
        response = client.get("/api/v1/chatbooks/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "unhealthy"
    assert body["error"] == "Chatbooks health check failed"


@pytest.mark.parametrize("route", ["import", "preview"])
@pytest.mark.parametrize("fail_first", [False, True])
def test_invalid_archive_only_counts_failed_removal(route, fail_first, monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    events = []
    attempts = []
    original = Path.unlink

    def unlink(path, *args, **kwargs):
        if path.name.startswith(route + "_") and path.name.endswith("invalid.chatbook"):
            attempts.append(path)
            if fail_first and len(attempts) == 1:
                raise PermissionError("temporary removal failure")
        return original(path, *args, **kwargs)

    def record(metric_name, *args, labels=None, **kwargs):
        if metric_name == "app_warning_events_total" and labels and labels.get("component") == "chatbooks":
            events.append(labels["event"])

    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr("tldw_Server_API.app.core.Metrics.metrics_manager.increment_counter", record)
    files = {"file": ("invalid.chatbook", b"not a zip", "application/zip")}
    db = CharactersRAGDB(tmp_path / "chatbook.db", client_id="1", owner_user_id="1")
    try:
        service = ChatbookService(user_id="1", user_id_int=1, db=db)
        with TestClient(_make_app(service)) as client:
            response = client.post(f"/api/v1/chatbooks/{route}", files=files)
    finally:
        db.close_all_connections()

    assert response.status_code == 400
    assert attempts and not attempts[0].exists()
    assert events == ([f"{route}_invalid_upload_cleanup_failed"] if fail_first else [])
