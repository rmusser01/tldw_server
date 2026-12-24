import asyncio
import base64
import shutil
import threading
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import files as files_endpoint
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

pytestmark = pytest.mark.integration

BASE_OPTIONS = {"persist": True}


_FILES_SENSITIVE_MARKERS = (
    "files path leaked",
    "local-export-dir",
    "777",
)


class _LoggerStub:
    def __init__(self):
        self.errors: list[tuple[str, tuple[object, ...], dict[str, object]]] = []
        self.warnings: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    def error(self, message: str, *args: object, **kwargs: object) -> None:
        self.errors.append((message, args, kwargs))

    def warning(self, message: str, *args: object, **kwargs: object) -> None:
        self.warnings.append((message, args, kwargs))


class _UnresolvableBaseDir:
    def resolve(self, *, strict: bool = False):
        raise RuntimeError("files path leaked local-export-dir 777")


@pytest.fixture()
def client_with_user(monkeypatch, fresh_services):
    async def override_user():
        return User(id=321, username="tester", email=None, is_active=True)

    monkeypatch.setenv("MINIMAL_TEST_APP", "0")
    monkeypatch.setenv("ULTRA_MINIMAL_APP", "0")
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SINGLE_USER_FIXED_ID", "321")

    base_dir = Path.cwd() / "Databases" / "test_user_dbs_files"
    shutil.rmtree(base_dir, ignore_errors=True)
    base_dir.mkdir(parents=True, exist_ok=True)
    users_db_path = base_dir / "users.db"
    prev_base_dir = settings.get("USER_DB_BASE_DIR")
    settings.USER_DB_BASE_DIR = str(base_dir)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{users_db_path}")

    app = None
    try:
        from importlib import import_module, reload

        from tldw_Server_API.app.core.AuthNZ.initialize import ensure_single_user_rbac_seed_if_needed
        from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
        from tldw_Server_API.app.core.DB_Management.Users_DB import reset_users_db

        # Ensure settings/pools pick up the test database and seed the single-user row at id=321.
        reset_settings()
        asyncio.run(reset_users_db())
        asyncio.run(ensure_single_user_rbac_seed_if_needed())

        mod = import_module("tldw_Server_API.app.main")
        mod = reload(mod)
        app = mod.app
        app.dependency_overrides[get_request_user] = override_user
        with TestClient(app) as client:
            yield client
    finally:
        if app is not None:
            app.dependency_overrides.clear()
        if prev_base_dir is not None:
            settings.USER_DB_BASE_DIR = prev_base_dir
        else:
            try:
                del settings.USER_DB_BASE_DIR
            except AttributeError:
                pass


def test_resolve_export_path_sanitizes_base_dir_failure_log(monkeypatch):
    logger_stub = _LoggerStub()
    monkeypatch.setattr(files_endpoint, "logger", logger_stub)
    monkeypatch.setattr(
        files_endpoint.DatabasePaths,
        "get_user_temp_outputs_dir",
        lambda _user_id: _UnresolvableBaseDir(),
    )

    with pytest.raises(HTTPException) as exc_info:
        files_endpoint._resolve_export_path_for_user(777, "export.md")

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "storage_unavailable"
    assert logger_stub.errors == [("files: failed to resolve temp outputs base dir", (), {})]
    rendered = " ".join([logger_stub.errors[0][0], *(str(arg) for arg in logger_stub.errors[0][1])])
    for marker in _FILES_SENSITIVE_MARKERS:
        assert marker not in rendered


def test_finish_download_sanitizes_store_failure(monkeypatch):
    def unavailable(user_id):
        raise RuntimeError("export cleanup leaked /private/files/export-state.db")

    logger_stub = _LoggerStub()
    monkeypatch.setattr(files_endpoint, "logger", logger_stub)
    monkeypatch.setattr(CollectionsDatabase, "for_user", staticmethod(unavailable))
    files_endpoint._finish_download(files_endpoint.FileExportRef(123, "export.md", "old"), 777)
    assert logger_stub.warnings == [("files.export: failed to clear export state", (), {})]


@pytest.mark.parametrize("action", ["expired", "background", "delete", "purge"])
@pytest.mark.parametrize("failure", ["invalid", "unlink"])
def test_cleanup_failure_preserves_a_retry_and_sanitizes_logs(client_with_user, monkeypatch, action, failure):
    from tldw_Server_API.app.services.file_artifacts_export_gc_service import _purge_expired_exports_for_user

    user_id = 321
    now = datetime.now(timezone.utc)
    past = (now - timedelta(days=1)).isoformat()
    future = (now + timedelta(days=1)).isoformat()
    target = DatabasePaths.get_user_temp_outputs_dir(user_id) / "private-name.csv"
    target.write_bytes(b"payload")
    with CollectionsDatabase.for_user(user_id) as db:
        row = db.create_file_artifact(
            file_type="data_table",
            title="title",
            structured_json="{}",
            validation_json="{}",
            export_status="ready",
            export_storage_path=target.name,
            export_format="csv",
            export_expires_at=past if action == "expired" else future,
            retention_until=past,
        )
    logger_stub = _LoggerStub()
    resolve = files_endpoint._resolve_export_path_for_user
    unlink = Path.unlink
    path_reads = 0

    def invalid(uid, name):
        nonlocal path_reads
        path_reads += 1
        if action == "background" and path_reads == 1:
            return resolve(uid, name)
        raise HTTPException(status_code=400, detail="private-name.csv")

    def denied(self, *args, **kwargs):
        if self == target:
            raise PermissionError("private-name.csv")
        return unlink(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(files_endpoint, "logger", logger_stub)
        if failure == "invalid":
            patch.setattr(files_endpoint, "_resolve_export_path_for_user", invalid)
        else:
            patch.setattr(Path, "unlink", denied)
        route = f"/api/v1/files/{row.id}"
        if action in {"expired", "background"}:
            response = client_with_user.get(f"{route}/export?format=csv")
            if action == "expired":
                assert response.status_code == 404
                assert response.json()["detail"] == "export_expired"
            else:
                assert response.status_code == 200
                assert response.content == b"payload"
                assert client_with_user.get(f"{route}/export?format=csv").status_code == 409
        elif action == "delete":
            response = client_with_user.delete(f"{route}?hard=true&delete_file=true")
            assert response.json() == {"success": True, "file_deleted": False}
        else:
            response = client_with_user.post("/api/v1/files/purge", json={"delete_files": True})
            assert response.json() == {"removed": 1, "files_deleted": 0}
        assert target.exists()
        assert len(logger_stub.warnings) == 1
        assert "private-name.csv" not in str(logger_stub.warnings)
    at = datetime.now(timezone.utc).isoformat()
    assert asyncio.run(_purge_expired_exports_for_user(user_id, at)) == (1, 1)
    assert not target.exists()
    assert asyncio.run(_purge_expired_exports_for_user(user_id, at)) == (0, 0)


def test_create_and_export_markdown_table(client_with_user):
    payload = {
        "file_type": "markdown_table",
        "title": "Roster",
        "payload": {"columns": ["Name", "Score"], "rows": [["Ada", 95]]},
        "export": {"format": "md", "mode": "url", "async_mode": "sync"},
        "options": BASE_OPTIONS,
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code == 200, response.text
    data = response.json()
    artifact = data["artifact"]
    assert artifact["file_type"] == "markdown_table"
    assert artifact["export"]["status"] == "ready"
    export_url = artifact["export"]["url"]
    assert export_url

    download = client_with_user.get(export_url)
    assert download.status_code == 200, download.text
    assert "| Name | Score |" in download.text

    download_again = client_with_user.get(export_url)
    assert download_again.status_code == 409, download_again.text


def test_export_one_time_concurrent_downloads(client_with_user):
    payload = {
        "file_type": "markdown_table",
        "title": "Roster",
        "payload": {"columns": ["Name", "Score"], "rows": [["Ada", 95]]},
        "export": {"format": "md", "mode": "url", "async_mode": "sync"},
        "options": BASE_OPTIONS,
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code == 200, response.text
    export_url = response.json()["artifact"]["export"]["url"]
    assert export_url

    results = []
    errors = []
    lock = threading.Lock()
    barrier = threading.Barrier(2)

    def _download():
        try:
            barrier.wait(timeout=5)
            resp = client_with_user.get(export_url)
            with lock:
                results.append(resp.status_code)
        except Exception as exc:
            with lock:
                errors.append(str(exc))

    threads = [threading.Thread(target=_download) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert not errors, f"errors: {errors}"
    assert len(results) == 2
    assert results.count(200) == 1
    assert results.count(409) == 1


def test_get_file_artifact(client_with_user):
    payload = {
        "file_type": "markdown_table",
        "title": "Roster",
        "payload": {"columns": ["Name", "Score"], "rows": [["Ada", 95]]},
        "options": BASE_OPTIONS,
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code == 200, response.text
    artifact_id = response.json()["artifact"]["file_id"]

    fetch = client_with_user.get(f"/api/v1/files/{artifact_id}")
    assert fetch.status_code == 200, fetch.text
    artifact = fetch.json()["artifact"]
    assert artifact["file_id"] == artifact_id
    assert artifact["export"]["status"] == "none"


def test_export_not_ready_returns_404(client_with_user):
    payload = {
        "file_type": "markdown_table",
        "title": "Roster",
        "payload": {"columns": ["Name", "Score"], "rows": [["Ada", 95]]},
        "options": BASE_OPTIONS,
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code == 200, response.text
    artifact_id = response.json()["artifact"]["file_id"]

    export = client_with_user.get(f"/api/v1/files/{artifact_id}/export?format=md")
    assert export.status_code == 404, export.text


def test_async_export_returns_pending(client_with_user):
    payload = {
        "file_type": "markdown_table",
        "title": "Roster",
        "payload": {"columns": ["Name", "Score"], "rows": [["Ada", 95]]},
        "export": {"format": "md", "mode": "url", "async_mode": "async"},
        "options": BASE_OPTIONS,
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code == 202, response.text
    artifact = response.json()["artifact"]
    assert artifact["export"]["status"] == "pending"
    assert artifact["export"]["job_id"]


def test_delete_file_artifact_soft(client_with_user):
    payload = {
        "file_type": "markdown_table",
        "title": "Roster",
        "payload": {"columns": ["Name", "Score"], "rows": [["Ada", 95]]},
        "options": BASE_OPTIONS,
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code == 200, response.text
    artifact_id = response.json()["artifact"]["file_id"]

    delete = client_with_user.delete(f"/api/v1/files/{artifact_id}")
    assert delete.status_code == 200, delete.text
    assert delete.json()["success"] is True

    fetch = client_with_user.get(f"/api/v1/files/{artifact_id}")
    assert fetch.status_code == 404, fetch.text


def test_create_and_export_xlsx(client_with_user):
    pytest.importorskip("openpyxl", reason="openpyxl not installed")
    payload = {
        "file_type": "xlsx",
        "title": "Roster",
        "payload": {
            "sheets": [
                {
                    "name": "Roster",
                    "columns": ["Name", "Score", "=Note"],
                    "rows": [["Ada", 95, None], ["Béa", -3.5, " =1+2"]],
                },
                {
                    "name": "Archive",
                    "columns": ["Status", "Reason"],
                    "rows": [[False, "+text"], [True, "-text"], [None, "@text"]],
                },
            ]
        },
        "export": {"format": "xlsx", "mode": "url", "async_mode": "sync"},
        "options": BASE_OPTIONS,
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code == 200, response.text
    artifact = response.json()["artifact"]
    export_url = artifact["export"]["url"]
    assert export_url

    download = client_with_user.get(export_url)
    assert download.status_code == 200, download.text

    from openpyxl import load_workbook

    wb = load_workbook(BytesIO(download.content), read_only=True)
    try:
        assert wb.sheetnames == ["Roster", "Archive"]
        assert list(wb["Roster"].values) == [
            ("Name", "Score", "'=Note"),
            ("Ada", 95, None),
            ("Béa", -3.5, "' =1+2"),
        ]
        assert list(wb["Archive"].values) == [
            ("Status", "Reason"),
            (False, "'+text"),
            (True, "'-text"),
            (None, "'@text"),
        ]
    finally:
        wb.close()


def test_create_and_export_csv_table(client_with_user):
    payload = {
        "file_type": "data_table",
        "title": "Roster",
        "payload": {"columns": ["Name", "Score"], "rows": [["Ada", 95]]},
        "export": {"format": "csv", "mode": "url", "async_mode": "sync"},
        "options": BASE_OPTIONS,
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code == 200, response.text
    artifact = response.json()["artifact"]
    export_url = artifact["export"]["url"]
    assert export_url

    download = client_with_user.get(export_url)
    assert download.status_code == 200, download.text
    assert "Name,Score" in download.text
    assert "Ada,95" in download.text


def test_create_and_export_json_table(client_with_user):
    payload = {
        "file_type": "data_table",
        "title": "Roster",
        "payload": {"columns": ["Name", "Score"], "rows": [["Ada", 95]]},
        "export": {"format": "json", "mode": "url", "async_mode": "sync"},
        "options": BASE_OPTIONS,
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code in (200, 201), response.text
    data = response.json()
    artifact = data["artifact"]
    assert artifact["export"]["status"] == "ready"
    assert artifact["export"]["format"] == "json"
    export_url = artifact["export"]["url"]
    assert export_url

    download = client_with_user.get(export_url)
    assert download.status_code == 200, download.text
    exported = download.json()
    expected_rows = [
        dict(zip(payload["payload"]["columns"], payload["payload"]["rows"][0], strict=True))
    ]
    assert exported == expected_rows


def test_create_requires_options(client_with_user):
    payload = {
        "file_type": "markdown_table",
        "title": "Roster",
        "payload": {"columns": ["Name", "Score"], "rows": [["Ada", 95]]},
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code == 422, response.text


def test_create_rejects_persist_false(client_with_user):
    payload = {
        "file_type": "markdown_table",
        "title": "Roster",
        "payload": {"columns": ["Name", "Score"], "rows": [["Ada", 95]]},
        "options": {"persist": False},
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code == 422, response.text


def test_auto_async_uses_size_estimate(client_with_user):
    payload = {
        "file_type": "data_table",
        "title": "Big",
        "payload": {"columns": ["Name", "Blob"], "rows": [["Ada", "x" * 5000]]},
        "export": {"format": "csv", "mode": "url", "async_mode": "auto"},
        "options": {"persist": True, "max_bytes": 100},
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code == 202, response.text
    artifact = response.json()["artifact"]
    assert artifact["export"]["status"] == "pending"


def test_create_warnings_on_duplicate_columns(client_with_user):
    payload = {
        "file_type": "data_table",
        "title": "Dupes",
        "payload": {"columns": ["Name", "Name"], "rows": [["Ada", 95]]},
        "options": BASE_OPTIONS,
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code == 200, response.text
    warnings = response.json()["artifact"]["validation"]["warnings"]
    assert warnings
    assert warnings[0]["code"] == "duplicate_columns"


def test_inline_export_returns_content_b64(client_with_user, monkeypatch):
    monkeypatch.setenv("FILES_INLINE_MAX_BYTES", "1024")
    payload = {
        "file_type": "markdown_table",
        "title": "Roster",
        "payload": {"columns": ["Name"], "rows": [["Ada"]]},
        "export": {"format": "md", "mode": "inline", "async_mode": "sync"},
        "options": BASE_OPTIONS,
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code == 200, response.text
    artifact = response.json()["artifact"]
    export_info = artifact["export"]
    assert export_info["content_b64"]
    assert export_info["status"] == "none"
    assert export_info["url"] is None
    decoded = base64.b64decode(export_info["content_b64"]).decode("utf-8")
    assert "| Name |" in decoded
    artifact_id = artifact["file_id"]
    fetch = client_with_user.get(f"/api/v1/files/{artifact_id}")
    assert fetch.status_code == 200, fetch.text
    assert fetch.json()["artifact"]["export"]["status"] == "none"
    export = client_with_user.get(f"/api/v1/files/{artifact_id}/export?format=md")
    assert export.status_code == 409, export.text


def test_inline_export_falls_back_to_url(client_with_user, monkeypatch):
    monkeypatch.setenv("FILES_INLINE_MAX_BYTES", "10")
    payload = {
        "file_type": "markdown_table",
        "title": "Roster",
        "payload": {"columns": ["Name"], "rows": [["Ada Lovelace"]]},
        "export": {"format": "md", "mode": "inline", "async_mode": "sync"},
        "options": BASE_OPTIONS,
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code == 200, response.text
    export_info = response.json()["artifact"]["export"]
    assert export_info["url"]
    assert export_info["content_b64"] is None


def test_export_expired_clears_state(client_with_user):
    payload = {
        "file_type": "markdown_table",
        "title": "Roster",
        "payload": {"columns": ["Name"], "rows": [["Ada"]]},
        "export": {"format": "md", "mode": "url", "async_mode": "sync"},
        "options": BASE_OPTIONS,
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code == 200, response.text
    artifact = response.json()["artifact"]
    artifact_id = artifact["file_id"]
    export_url = artifact["export"]["url"]
    assert export_url

    cdb = CollectionsDatabase.for_user(user_id=321)
    row = cdb.get_file_artifact(artifact_id)
    past = (datetime.now(timezone.utc) - timedelta(seconds=1)).replace(microsecond=0).isoformat()
    cdb.update_file_artifact_export(
        artifact_id,
        export_status="ready",
        export_format=row.export_format,
        export_storage_path=row.export_storage_path,
        export_bytes=row.export_bytes,
        export_content_type=row.export_content_type,
        export_job_id=row.export_job_id,
        export_expires_at=past,
        export_consumed_at=None,
    )

    outputs_dir = DatabasePaths.get_user_temp_outputs_dir(321)
    if row.export_storage_path:
        export_path = outputs_dir / row.export_storage_path
        assert export_path.exists()
    expired = client_with_user.get(export_url)
    assert expired.status_code == 404, expired.text
    assert expired.json().get("detail") == "export_expired"
    if row.export_storage_path:
        assert not export_path.exists()

    fetch = client_with_user.get(f"/api/v1/files/{artifact_id}")
    assert fetch.status_code == 200, fetch.text
    assert fetch.json()["artifact"]["export"]["status"] == "none"


def test_invalid_export_format_returns_422(client_with_user):
    payload = {
        "file_type": "markdown_table",
        "title": "Roster",
        "payload": {"columns": ["Name"], "rows": [["Ada"]]},
        "export": {"format": "csv", "mode": "url", "async_mode": "sync"},
        "options": BASE_OPTIONS,
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code == 422, response.text


def test_export_size_exceeded_returns_422(client_with_user):
    payload = {
        "file_type": "data_table",
        "title": "Roster",
        "payload": {"columns": ["Name"], "rows": [["Ada"]]},
        "export": {"format": "csv", "mode": "url", "async_mode": "sync"},
        "options": {"persist": True, "max_bytes": 1},
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code == 422, response.text


def test_create_and_export_html_table(client_with_user):
    payload = {
        "file_type": "html_table",
        "title": "Roster",
        "payload": {"columns": ["Name", "Score"], "rows": [["Ada", 95]]},
        "export": {"format": "html", "mode": "url", "async_mode": "sync"},
        "options": BASE_OPTIONS,
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code == 200, response.text
    export_url = response.json()["artifact"]["export"]["url"]
    assert export_url

    download = client_with_user.get(export_url)
    assert download.status_code == 200, download.text
    assert "<table>" in download.text
    assert "<th>Name</th>" in download.text


def test_create_and_export_ical(client_with_user):
    pytest.importorskip("icalendar", reason="icalendar not installed")
    payload = {
        "file_type": "ical",
        "title": "Schedule",
        "payload": {
            "calendar": {
                "prodid": "-//tldw//files//EN",
                "version": "2.0",
                "timezone": "UTC",
                "events": [
                    {
                        "uid": "event-1",
                        "summary": "Kickoff",
                        "start": "2026-01-01T10:00:00",
                        "end": "2026-01-01T11:00:00",
                    }
                ],
            }
        },
        "export": {"format": "ics", "mode": "url", "async_mode": "sync"},
        "options": BASE_OPTIONS,
    }
    response = client_with_user.post("/api/v1/files/create", json=payload)
    assert response.status_code == 200, response.text
    export_url = response.json()["artifact"]["export"]["url"]
    assert export_url

    download = client_with_user.get(export_url)
    assert download.status_code == 200, download.text
    assert "BEGIN:VCALENDAR" in download.text
    assert "BEGIN:VEVENT" in download.text


def test_async_file_request_replay_returns_the_same_artifact(client_with_user):
    payload = {
        "file_type": "markdown_table",
        "payload": {"columns": ["Name"], "rows": [["Ada"]]},
        "export": {"format": "md", "mode": "url", "async_mode": "async"},
        "options": {"persist": True},
    }
    headers = {"Idempotency-Key": "one-async-file"}
    first = client_with_user.post("/api/v1/files/create", json=payload, headers=headers)
    replay = client_with_user.post("/api/v1/files/create", json=payload, headers=headers)
    assert first.status_code == replay.status_code == 202  # nosec B101
    assert replay.json()["artifact"]["file_id"] == first.json()["artifact"]["file_id"]  # nosec B101
    assert replay.json()["artifact"]["export"]["job_id"] == first.json()["artifact"]["export"]["job_id"]  # nosec B101
