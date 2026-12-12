import io
import json
import zipfile

import httpx
import pytest

from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.tests.Chatbooks.test_import_original_admission import (
    _app,
)
from tldw_Server_API.tests.Chatbooks.test_import_original_admission import (
    jobs_manager as jobs_manager,
)
from tldw_Server_API.tests.Chatbooks.test_import_original_admission import (
    sqlite_receipt_setup as sqlite_receipt_setup,
)


def _make_chatbook_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w") as zf:
        manifest = {
            "version": "1.0.0",
            "name": "Cancel Import",
            "description": "Test",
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


@pytest.mark.integration
async def test_cancel_export_job_flow(sqlite_receipt_setup, jobs_manager, monkeypatch):
    db, owner = sqlite_receipt_setup["db"], sqlite_receipt_setup["user_id"]
    service = ChatbookService(db.client_id, db, user_id_int=owner)
    service._core_jobs = jobs_manager
    note_id = db.add_note("Exported note", "Cancellation fixture")
    app = _app(service, owner, jobs_manager)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chatbooks/export",
            json={
                "name": "Cancel Test", "description": "Testing cancellation", "async_mode": True,
                "content_selections": {"note": [note_id]},
            },
        )
        assert response.status_code == 200, response.text
        assert response.json()["success"] is True
        path = f"/api/v1/chatbooks/export/jobs/{response.json()['job_id']}"
        cancelled = await client.delete(path)
        assert cancelled.status_code == 200, cancelled.text
        # Keep the lagging queue read covered after actual durable cancellation.
        monkeypatch.setattr(service._jobs_adapter, "_get_job", lambda *_args: {"status": "processing"})

        status = await client.get(path)
        assert status.status_code == 200, status.text
        assert status.json()["status"] == "cancelled"


@pytest.mark.integration
@pytest.mark.parametrize("claim_during_cancel", [False, True])
async def test_cancel_import_job_flow(sqlite_receipt_setup, jobs_manager, monkeypatch, claim_during_cancel):
    db, owner = sqlite_receipt_setup["db"], sqlite_receipt_setup["user_id"]
    service = ChatbookService(db.client_id, db, user_id_int=owner)
    service._core_jobs = jobs_manager
    app = _app(service, owner, jobs_manager)

    files = {"file": ("test.chatbook", _make_chatbook_bytes(), "application/zip")}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        # Keep the legacy query-parameter entry point covered.
        response = await client.post("/api/v1/chatbooks/import?async_mode=true", files=files)
        assert response.status_code == 200, response.text
        assert response.json()["success"] is True
        job_id = response.json()["job_id"]
        path = f"/api/v1/chatbooks/import/jobs/{job_id}"
        staged = service._resolve_import_upload_path(service._get_import_job(job_id).chatbook_path)
        assert staged.is_file()
        if claim_during_cancel:
            read = service._get_import_job

            def claim_after_read(requested_id, **kwargs):
                pending = read(requested_id, **kwargs)
                assert pending is not None and pending.status.value == "pending"
                active = jobs_manager.acquire_next_job(
                    domain="chatbooks", queue="default", worker_id="cancel-race", lease_seconds=60,
                )
                assert active is not None and active["payload"]["chatbooks_job_id"] == job_id
                claim = read(job_id)
                admission = service.restore_import_admission(claim, owner_user_id=service.user_id)
                assert service._claim_import_job(
                    job_id, admission=admission, accepted=claim, lease_id=active["lease_id"],
                )
                return pending

            with monkeypatch.context() as patch:
                patch.setattr(service, "_get_import_job", claim_after_read)
                cancelled = await client.delete(path)
        else:
            cancelled = await client.delete(path)
        assert cancelled.status_code == 200, cancelled.text

        status = await client.get(path)
        assert status.status_code == 200, status.text
        assert status.json()["status"] == "cancelled"
        if claim_during_cancel:
            assert service._get_import_job(job_id).metadata["claim_lease_id"]
        assert staged.exists() == claim_during_cancel
        repeated = await client.delete(path)
        assert repeated.status_code == 200, repeated.text
