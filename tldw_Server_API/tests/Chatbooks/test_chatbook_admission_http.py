"""HTTP admission failures for ordinary, queued and continuation Chatbook requests."""

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zipfile import ZipFile

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import chatbooks
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Chatbooks.exceptions import DispatchUnconfirmed, QuotaExceededError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

pytestmark = pytest.mark.integration


def _app(service: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    """Use real request parsing and upload cleanup with an isolated service."""
    app = FastAPI()
    app.include_router(chatbooks.router, prefix="/api/v1")
    app.dependency_overrides[chatbooks.get_chatbook_service] = lambda: service
    app.dependency_overrides[chatbooks.get_request_user] = lambda: User(id=1, username="tester", is_active=True)
    app.dependency_overrides[chatbooks.get_audit_service_for_user] = lambda: None
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    return app


@pytest.mark.parametrize("quota", ["daily", "concurrent"])
@pytest.mark.parametrize(
    ("route", "mode", "method"),
    [
        ("export", False, "create_chatbook"),
        ("export", True, "create_chatbook"),
        ("export/continue", False, "continue_chatbook_export"),
        ("import", False, "import_chatbook"),
        ("import", True, "import_chatbook"),
    ],
)
def test_rejected_chatbook_admission(
    route: str, mode: bool, method: str, quota: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Return the service refusal as 429 and clean up uploads with no queue owner."""
    operation = route.split("/")[0]
    quota_type = f"daily_{operation}" if quota == "daily" else "concurrent_jobs"
    detail = (
        f"Daily {operation} limit (2) reached. Try again tomorrow."
        if quota == "daily"
        else "Maximum concurrent jobs (2) reached. Wait for current jobs to complete."
    )
    reject = AsyncMock(side_effect=QuotaExceededError(detail, quota_type, limit=2, current=2))
    service = SimpleNamespace(db=None, **{method: reject})
    url = f"/api/v1/chatbooks/{route}"
    with TestClient(_app(service, tmp_path, monkeypatch)) as client:
        if route == "import":
            archive = BytesIO()
            with ZipFile(archive, "w") as output:
                output.writestr("manifest.json", "{}")
            response = client.post(
                url,
                data={"async_mode": str(mode).lower()},
                files={"file": ("sample.chatbook", archive.getvalue(), "application/zip")},
            )
        elif route == "export/continue":
            last_run_id = 42
            response = client.post(
                url,
                json={
                    "export_id": "export-1",
                    "continuations": [{"evaluation_id": "eval-1", "continuation_token": str(last_run_id)}],
                },
            )
        else:
            response = client.post(url, json={"name": "Sample", "description": "Test export", "async_mode": mode})

    reject.assert_awaited_once()
    assert reject.await_args is not None
    assert reject.await_args.kwargs["async_mode"] is mode
    assert response.status_code == 429, response.text
    assert response.json()["detail"] == detail
    if route == "import":
        temp_dir = DatabasePaths.get_user_chatbooks_temp_dir("1")
        assert not list(temp_dir.iterdir())


@pytest.mark.parametrize("unconfirmed", [True, False])
def test_queued_import_preserves_upload_only_when_dispatch_is_uncertain(
    unconfirmed: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lost acknowledgment may still leave a real worker needing the uploaded file."""
    job_id = "import-1"
    submit = AsyncMock(return_value=(False, "Not queued", job_id))
    if unconfirmed:
        submit.side_effect = DispatchUnconfirmed(job_id)
    service = SimpleNamespace(db=None, import_chatbook=submit)

    with TestClient(_app(service, tmp_path, monkeypatch)) as client:
        response = client.post(
            "/api/v1/chatbooks/import",
            data={"async_mode": "true", "source_format": "openwebui_json"},
            files={"file": ("chats.json", b"[]", "application/json")},
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is False
    assert body["job_id"] == job_id
    assert body["source_format"] == "openwebui_json"
    assert submit.await_args is not None
    upload = Path(submit.await_args.kwargs["file_path"])
    if unconfirmed:
        assert body["message"] == "Import queue confirmation pending. Check job status before retrying."
        assert upload.read_bytes() == b"[]"
    else:
        assert body["message"] == "Not queued"
        assert not upload.exists()
