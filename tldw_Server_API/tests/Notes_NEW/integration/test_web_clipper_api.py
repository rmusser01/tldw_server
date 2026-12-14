"""Integration tests for web clipper API endpoints."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_rate_limiter_dep
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import try_get_media_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.jobs_deps import try_get_job_manager
from tldw_Server_API.app.api.v1.endpoints import web_clipper as web_clipper_endpoint
from tldw_Server_API.app.api.v1.schemas.web_clipper_schemas import WebClipperSaveRequest, WebClipperSaveResponse
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    BackendManagedTransaction,
    BackendType,
    CharactersRAGDB,
    KeywordPublicationBusyError,
    TransactionContextManager,
)
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.Notes.organization_capture import stable_note_id
from tldw_Server_API.app.core.Notes_Graph.semantic_content import semantic_content_fingerprint
from tldw_Server_API.app.core.Sync.v2 import server_origin
from tldw_Server_API.tests.Notes_Graph.integration.test_semantic_note_lifecycle_postgres import (
    DATASET_ID,
    _activate_semantic_generation,
)

pytestmark = pytest.mark.integration


class _JobManagerDouble:
    def __init__(self):
        self.created_jobs: list[dict] = []

    def create_job(self, **kwargs):
        self.created_jobs.append(kwargs)
        return {"id": len(self.created_jobs), **kwargs}


@pytest.fixture()
def client_with_web_clipper_db(tmp_path, request, monkeypatch):
    db_path = tmp_path / "web_clipper_integration.db"
    backend = (
        request.getfixturevalue("pg_restricted_backend")
        if getattr(request, "param", None) == "postgres"
        else None
    )
    client_id = "1" if backend is not None else "web_clipper_user"
    db = CharactersRAGDB(str(db_path), client_id=client_id, backend=backend)
    db.workspace_store.upsert_workspace("ws-1", "Research Workspace")
    media_db = MediaDatabase(db_path=str(tmp_path / "web_clipper_media.db"), client_id="1")
    media_db.initialize_db()
    job_manager = _JobManagerDouble()

    async def override_user():
        return User(id=1, username="tester", email="t@e.com", is_active=True, is_admin=True)

    class _NoopRateLimiter:
        async def check_user_rate_limit(self, *_args, **_kwargs):
            return True, {}

    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user

    def override_db_dep():
        return db

    async def override_media_db_dep():
        yield media_db

    fastapi_app = FastAPI()
    if backend is not None:
        fastapi_app.add_middleware(ChaChaOperationMiddleware)
    fastapi_app.include_router(web_clipper_endpoint.router, prefix="/api/v1/web-clipper")

    fastapi_app.dependency_overrides[get_request_user] = override_user
    fastapi_app.dependency_overrides[get_chacha_db_for_user] = override_db_dep
    fastapi_app.dependency_overrides[try_get_media_db_for_user] = override_media_db_dep
    fastapi_app.dependency_overrides[try_get_job_manager] = lambda: job_manager
    fastapi_app.dependency_overrides[get_rate_limiter_dep] = lambda: _NoopRateLimiter()
    fastapi_app.state.web_clipper_db = db
    fastapi_app.state.web_clipper_media_db = media_db
    fastapi_app.state.web_clipper_job_manager = job_manager

    monkeypatch.setattr(server_origin, "get_active_server_origin_sync_service_for_user", lambda _: None)
    try:
        with TestClient(fastapi_app) as client:
            yield client
    finally:
        fastapi_app.dependency_overrides.clear()
        db.close_all_connections()
        media_db.close_connection()


def _save_payload(
    *,
    clip_id: str = "clip-123",
    destination_mode: str = "both",
    include_attachment: bool = False,
    default_review_state: str | None = None,
):
    attachments = []
    if include_attachment:
        attachments.append(
            {
                "slot": "page-screenshot",
                "file_name": "page-screenshot.txt",
                "media_type": "text/plain",
                "text_content": "captured attachment payload",
            }
        )
    payload = {
        "clip_id": clip_id,
        "clip_type": "article",
        "source_url": "https://example.com/story",
        "source_title": "Example Story",
        "destination_mode": destination_mode,
        "note": {
            "title": "Example Story",
            "comment": "Saved from the browser clipper.",
            "keywords": ["example"],
        },
        "content": {
            "visible_body": "Alpha paragraph.",
            "full_extract": "Alpha paragraph.\n\nBeta paragraph.",
            "selected_text": "Alpha paragraph.",
        },
        "attachments": attachments,
        "enhancements": {"run_ocr": False, "run_vlm": False},
        "capture_metadata": {"fallback_path": ["article"]},
    }
    if destination_mode in {"workspace", "both"}:
        payload["workspace"] = {"workspace_id": "ws-1"}
        if default_review_state is not None:
            payload["workspace"]["default_review_state"] = default_review_state
    return payload


def test_web_clipper_save_and_status_flow(client_with_web_clipper_db: TestClient):
    client = client_with_web_clipper_db
    expected_note_id = stable_note_id("web-clipper", "1\0clip-123")

    response = client.post("/api/v1/web-clipper/save", json=_save_payload(include_attachment=True))
    assert response.status_code == 200, response.text
    data = response.json()

    assert data["status"] == "saved"
    assert data["note"]["id"] == expected_note_id
    assert data["workspace_placement"]["workspace_id"] == "ws-1"
    assert len(data["attachments"]) == 1

    status_response = client.get("/api/v1/web-clipper/clip-123")
    assert status_response.status_code == 200, status_response.text
    status_data = status_response.json()
    assert status_data["note"]["id"] == expected_note_id
    assert len(status_data["workspace_placements"]) == 1
    assert len(status_data["attachments"]) == 1


def test_web_clipper_workspace_save_creates_media_backed_workspace_source(client_with_web_clipper_db: TestClient):
    client = client_with_web_clipper_db
    db = client.app.state.web_clipper_db

    response = client.post(
        "/api/v1/web-clipper/save",
        json=_save_payload(clip_id="clip-source-api", destination_mode="workspace"),
    )

    assert response.status_code == 200, response.text
    assert response.json()["status"] == "saved"

    sources = db.workspace_store.list_workspace_sources("ws-1")
    assert len(sources) == 1
    assert sources[0]["id"] == "web-clipper:clip-source-api"
    assert sources[0]["media_id"] > 0
    assert sources[0]["source_type"] == "web_clip"
    assert sources[0]["review_state"] == "unset"


def test_web_clipper_workspace_save_can_default_source_to_needs_review(
    client_with_web_clipper_db: TestClient,
):
    client = client_with_web_clipper_db
    db = client.app.state.web_clipper_db

    response = client.post(
        "/api/v1/web-clipper/save",
        json=_save_payload(
            clip_id="clip-source-review-api",
            destination_mode="workspace",
            default_review_state="needs_review",
        ),
    )

    assert response.status_code == 200, response.text
    sources = db.workspace_store.list_workspace_sources("ws-1")
    assert len(sources) == 1
    assert sources[0]["review_state"] == "needs_review"


def test_web_clipper_workspace_save_enqueues_workspace_source_ingest_job(client_with_web_clipper_db: TestClient):
    client = client_with_web_clipper_db
    db = client.app.state.web_clipper_db
    job_manager = client.app.state.web_clipper_job_manager

    response = client.post(
        "/api/v1/web-clipper/save",
        json=_save_payload(clip_id="clip-source-job-api", destination_mode="workspace"),
    )

    assert response.status_code == 200, response.text
    sources = db.workspace_store.list_workspace_sources("ws-1")
    assert len(sources) == 1
    source = sources[0]

    assert len(job_manager.created_jobs) == 1
    job = job_manager.created_jobs[0]
    assert job["job_type"] == "workspace_source_ingest"
    assert job["domain"] == "media_ingest"
    assert job["idempotency_key"] == f"workspace-source:ws-1:{source['id']}:{source['media_id']}"
    assert job["payload"]["workspace_id"] == "ws-1"
    assert job["payload"]["workspace_source_id"] == source["id"]
    assert job["payload"]["media_id"] == source["media_id"]


def test_web_clipper_save_retry_reuses_note_and_attachment(client_with_web_clipper_db: TestClient):
    client = client_with_web_clipper_db
    expected_note_id = stable_note_id("web-clipper", "1\0clip-123")

    first = client.post("/api/v1/web-clipper/save", json=_save_payload(include_attachment=True))
    second = client.post("/api/v1/web-clipper/save", json=_save_payload(include_attachment=True))

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.json()["note"]["id"] == second.json()["note"]["id"] == expected_note_id
    assert (
        first.json()["workspace_placement"]["workspace_note_id"]
        == second.json()["workspace_placement"]["workspace_note_id"]
    )

    status_response = client.get("/api/v1/web-clipper/clip-123")
    assert status_response.status_code == 200, status_response.text
    assert len(status_response.json()["attachments"]) == 1


def test_web_clipper_enrichment_conflict_flow(client_with_web_clipper_db: TestClient):
    client = client_with_web_clipper_db
    db = client.app.state.web_clipper_db

    save_response = client.post("/api/v1/web-clipper/save", json=_save_payload(destination_mode="note"))
    assert save_response.status_code == 200, save_response.text
    saved = save_response.json()

    note_id = saved["note"]["id"]
    current_note = db.get_note_by_id(note_id)
    assert current_note is not None
    db.update_note(
        note_id=note_id,
        update_data={"content": f"{current_note['content']}\n\nUser edit."},
        expected_version=int(current_note["version"]),
    )

    enrichment_response = client.post(
        "/api/v1/web-clipper/clip-123/enrichments",
        json={
            "clip_id": "clip-123",
            "enrichment_type": "ocr",
            "status": "complete",
            "inline_summary": "Captured text summary.",
            "structured_payload": {"raw_text": "Captured text summary."},
            "source_note_version": saved["note"]["version"],
        },
    )

    assert enrichment_response.status_code == 200, enrichment_response.text
    enrichment_data = enrichment_response.json()
    assert enrichment_data["inline_applied"] is False
    assert enrichment_data["conflict_reason"] == "source_note_version_mismatch"

    status_response = client.get("/api/v1/web-clipper/clip-123")
    assert status_response.status_code == 200, status_response.text
    assert status_response.json()["analysis"]["ocr"]["structured_payload"]["raw_text"] == "Captured text summary."


_LOCAL_CLIP_BACKENDS = pytest.mark.parametrize(
    "client_with_web_clipper_db",
    ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)],
    indirect=True,
)


@_LOCAL_CLIP_BACKENDS
@pytest.mark.parametrize("operation", ["capture", "recapture", "enrich"])
def test_local_clip_write_settles_note_document_and_outbox_together(
    client_with_web_clipper_db: TestClient, monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    client = client_with_web_clipper_db
    db: CharactersRAGDB = client.app.state.web_clipper_db
    db.task_store.bind_local_task_graph_to_dataset(owner_user_id=db.owner_user_id, target_dataset_id=DATASET_ID)
    generation_id = _activate_semantic_generation(db)
    clip_id = "atomic-clip"
    note_id = stable_note_id("web-clipper", f"1\0{clip_id}")
    path = "/api/v1/web-clipper/save"
    body = _save_payload(clip_id=clip_id, destination_mode="note")
    if operation != "capture":
        seeded = client.post(path, json=body)
        assert seeded.status_code == 200, seeded.text
        assert seeded.json()["note"]["version"] == 1
    if operation == "enrich":
        path = f"/api/v1/web-clipper/{clip_id}/enrichments"
        body = {
            "clip_id": clip_id,
            "enrichment_type": "ocr",
            "status": "complete",
            "inline_summary": "Measured evidence from the page.",
            "structured_payload": {"raw_text": "Measured evidence from the page."},
            "source_note_version": 1,
        }
    elif operation == "recapture":
        body["note"]["title"] = "Changed capture title"
        body["content"]["visible_body"] = "Revised content for the existing clip."

    def snapshot(conn: Any) -> dict[str, Any]:
        db.note_semantic_store._set_scope(conn, DATASET_ID)
        scope = (db.owner_user_id, DATASET_ID, note_id)
        state = conn.execute(
            "SELECT content_version,content_fingerprint,dirty_generation,state "
            "FROM note_semantic_note_state WHERE owner_user_id=? AND dataset_id=? AND note_id=?",
            scope,
        ).fetchone()
        work = conn.execute(
            "SELECT id,kind,generation_id,dirty_generation,fencing_token,claim_state "
            "FROM note_semantic_work WHERE owner_user_id=? AND dataset_id=? AND note_id=? ORDER BY kind",
            scope,
        ).fetchall()
        legacy = []
        if db.backend_type == BackendType.SQLITE:
            legacy = [dict(row) for row in conn.execute(
                "SELECT operation,version,payload FROM sync_log WHERE entity='notes' AND entity_id=? ORDER BY change_id",
                (note_id,),
            ).fetchall()]
        return {
            "note": db.get_note_by_id(note_id),
            "document": db._fetch_note_clipper_document_row(column="clip_id", value=clip_id, conn=conn),
            "state": dict(state) if state else None,
            "outbox": [dict(row) for row in work],
            "legacy": legacy,
        }

    with db.transaction() as conn:
        before = snapshot(conn)
    pending = []
    write_method = "update_note_clipper_analysis" if operation == "enrich" else "upsert_note_clipper_document"
    write_document = getattr(db, write_method)

    def fail_after_clip_document_write(**fields):
        write_document(**fields)
        pending.append(snapshot(fields["conn"]))
        error = BackendDatabaseError if db.backend_type == BackendType.POSTGRESQL else sqlite3.OperationalError
        raise error("Injected failure after note, outbox and clip document writes")

    with monkeypatch.context() as patch:
        patch.setattr(db, write_method, fail_after_clip_document_write)
        failed = client.post(path, json=body)

    assert failed.status_code == 500, failed.text
    assert "Injected failure" not in failed.text
    assert len(pending) == 1
    with db.transaction() as conn:
        assert snapshot(conn) == before

    retried = client.post(path, json=body)
    assert retried.status_code == 200, retried.text
    with db.transaction() as conn:
        saved = snapshot(conn)

    version = 1 if operation == "capture" else 2
    state_content = {
        "capture": "Alpha paragraph.",
        "recapture": "Revised content for the existing clip.",
        "enrich": "Measured evidence from the page.",
    }[operation]
    for observed in (pending[0], saved):
        note = observed["note"]
        assert note["version"] == observed["document"]["source_note_version"] == version
        assert observed["document"]["note_id"] == note["id"] == note_id
        assert state_content in note["content"]
        assert observed["state"]["content_version"] == version
        assert observed["state"]["content_fingerprint"] == semantic_content_fingerprint(
            note["title"], note["content"], version,
        )
        [work] = observed["outbox"]
        assert (work["kind"], work["generation_id"], work["dirty_generation"], work["claim_state"]) == (
            "index_note", generation_id, version, "pending",
        )
        if db.backend_type == BackendType.SQLITE:
            assert len(observed["legacy"]) == version
            entry = observed["legacy"][-1]
            assert (entry["operation"], entry["version"]) == ("create" if version == 1 else "update", version)
            assert json.loads(entry["payload"])["content"] == note["content"]


@_LOCAL_CLIP_BACKENDS
def test_local_clip_save_does_not_overwrite_a_newer_clip_after_commit(
    client_with_web_clipper_db: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = client_with_web_clipper_db
    db: CharactersRAGDB = client.app.state.web_clipper_db
    clip_id = "overlapping-clip"
    path = "/api/v1/web-clipper/save"
    first_body = _save_payload(clip_id=clip_id, destination_mode="note")
    next_body = _save_payload(clip_id=clip_id, destination_mode="note")
    next_body["source_title"] = "Updated source title"
    next_body["note"]["title"] = "Updated capture"
    next_body["capture_metadata"] = {"fallback_path": ["newer"]}
    paused = Event()
    release = Event()
    persist_attachments = web_clipper_endpoint.WebClipperService._persist_attachments

    def pause_first_save(service, **kwargs):
        if not paused.is_set():
            paused.set()
            assert release.wait(15), "Timed out waiting for the newer clip to finish"
        return persist_attachments(service, **kwargs)

    monkeypatch.setattr(web_clipper_endpoint.WebClipperService, "_persist_attachments", pause_first_save)
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(client.post, path, json=first_body)
        try:
            assert paused.wait(15), "The first clip did not reach its post-commit step"
            later = client.post(path, json=next_body)
            assert later.status_code == 200, later.text
            assert later.json()["note"]["version"] == 2
            newer_document = db.get_note_clipper_document_by_clip_id(clip_id)
            assert newer_document is not None
        finally:
            release.set()
        first_response = first.result(timeout=15)

    assert first_response.status_code == 200, first_response.text
    assert first_response.json()["note"]["version"] == 1
    saved_document = db.get_note_clipper_document_by_clip_id(clip_id)
    assert saved_document == newer_document
    assert saved_document["source_note_version"] == 2
    assert saved_document["capture_metadata_json"]["fallback_path"] == ["newer"]


@pytest.mark.parametrize(
    ("client_with_web_clipper_db", "outcome_first"),
    [
        ("sqlite", False),
        pytest.param("postgres", False, marks=pytest.mark.postgres),
        pytest.param("postgres", True, marks=pytest.mark.postgres),
    ],
    indirect=["client_with_web_clipper_db"],
)
def test_local_enrichment_and_save_outcome_do_not_overwrite_each_other(
    client_with_web_clipper_db: TestClient, monkeypatch: pytest.MonkeyPatch, outcome_first: bool,
) -> None:
    client = client_with_web_clipper_db
    clip_id = "enrichment-overlap"
    clip_path = f"/api/v1/web-clipper/{clip_id}"
    body = _save_payload(clip_id=clip_id, destination_mode="note")
    saving = Event()
    release_save = Event()
    enriching = Event()
    release_enrichment = Event()

    def pause_save(_service, *, warnings, **_kwargs):
        warnings.append("Optional file was not saved.")
        saving.set()
        assert release_save.wait(15), "Timed out waiting to record the save outcome"
        return []

    def pause_enrichment(_service, *_args):
        enriching.set()
        assert release_enrichment.wait(15), "Timed out waiting to finish enrichment"
        return None

    monkeypatch.setattr(web_clipper_endpoint.WebClipperService, "_persist_attachments", pause_save)
    if outcome_first:
        monkeypatch.setattr(web_clipper_endpoint.WebClipperService, "_truncate_inline_summary", pause_enrichment)
    with ThreadPoolExecutor(max_workers=2) as executor:
        save = executor.submit(client.post, "/api/v1/web-clipper/save", json=body)
        try:
            assert saving.wait(15), "The save did not reach its post-commit step"
            pending = client.get(clip_path)
            assert pending.status_code == 200, pending.text
            assert not any(key.startswith("_") for key in pending.json()["content_budget"])

            def unavailable_sync(_owner):
                raise AssertionError("A status-only enrichment does not use Sync capture")

            monkeypatch.setattr(server_origin, "get_active_server_origin_sync_service_for_user", unavailable_sync)
            enrichment = executor.submit(
                client.post,
                f"{clip_path}/enrichments",
                json={
                    "clip_id": clip_id,
                    "enrichment_type": "ocr",
                    "status": "failed",
                    "error": "OCR unavailable",
                    "source_note_version": 1,
                },
            )
            if outcome_first:
                assert enriching.wait(15), "Enrichment did not read the pending capture"
                release_save.set()
                saved = save.result(timeout=15)
                release_enrichment.set()
                enriched = enrichment.result(timeout=15)
            else:
                enriched = enrichment.result(timeout=15)
                release_save.set()
                saved = save.result(timeout=15)
        finally:
            release_save.set()
            release_enrichment.set()

    assert enriched.status_code == 200, enriched.text
    assert saved.status_code == 200, saved.text
    assert saved.json()["status"] == "saved_with_warnings"
    status = client.get(clip_path)
    assert status.status_code == 200, status.text
    result = status.json()
    assert result["status"] == saved.json()["status"]
    assert result["content_budget"]["warnings"] == saved.json()["warnings"]
    assert result["analysis"]["ocr"]["error"] == "OCR unavailable"


@pytest.mark.parametrize("operation", ["save", "enrichment"])
def test_local_clip_publication_contention_is_retryable(
    client_with_web_clipper_db: TestClient, monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    client = client_with_web_clipper_db
    db: CharactersRAGDB = client.app.state.web_clipper_db
    clip_id = "busy-clip"
    path = "/api/v1/web-clipper/save"
    body = _save_payload(clip_id=clip_id, destination_mode="note")
    if operation == "enrichment":
        initial = client.post(path, json=body)
        assert initial.status_code == 200, initial.text
        path = f"/api/v1/web-clipper/{clip_id}/enrichments"
        body = {
            "clip_id": clip_id,
            "enrichment_type": "ocr",
            "status": "complete",
            "inline_summary": "A summary",
            "source_note_version": initial.json()["note"]["version"],
        }

    def busy():
        raise KeywordPublicationBusyError("Internal publication lock details")

    monkeypatch.setattr(db, "_keyword_publication", busy)
    response = client.post(path, json=body)
    assert response.status_code == 503, response.text
    assert response.headers["Retry-After"] == "1"
    assert "Internal publication lock details" not in response.text


@_LOCAL_CLIP_BACKENDS
@pytest.mark.parametrize("fault", ["checkout_cleanup", "outcome"])
def test_local_clip_save_reports_a_committed_note_after_later_failure(
    client_with_web_clipper_db: TestClient, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    client = client_with_web_clipper_db
    db: CharactersRAGDB = client.app.state.web_clipper_db
    discarded = []
    if fault == "checkout_cleanup":
        manager = BackendManagedTransaction if db.backend_type == BackendType.POSTGRESQL else TransactionContextManager
        finish = manager._finish_publication

        def discard_after_commit(transaction, *, discard=False):
            admission = transaction._publication_admission
            if admission.native_outcome == "committed":
                discarded.append(admission.connection)
                discard = True
            return finish(transaction, discard=discard)

        monkeypatch.setattr(manager, "_finish_publication", discard_after_commit)
    else:
        def fail_outcome(**_fields):
            raise BackendDatabaseError("Injected failure in post-commit outcome")

        monkeypatch.setattr(db, "record_note_clipper_save_outcome", fail_outcome)

    body = _save_payload(clip_id="settled-clip", destination_mode="note")
    body["note"]["keywords"] = []
    response = client.post("/api/v1/web-clipper/save", json=body)

    assert response.status_code == 200, response.text
    saved = response.json()
    if fault == "checkout_cleanup":
        assert len(discarded) == 1
        assert saved["status"] == "saved"
    else:
        assert saved["status"] == "saved_with_warnings"
        assert saved["warnings"] == ["Clip saved, but its final status could not be recorded."]
    note = db.get_note_by_id(saved["note_id"])
    document = db.get_note_clipper_document_by_clip_id("settled-clip")
    assert note is not None and document is not None
    assert document["note_id"] == note["id"] == saved["note_id"]
    assert document["source_note_version"] == note["version"] == 1


def test_web_clipper_rate_limiter_failure_returns_503(client_with_web_clipper_db: TestClient):
    client = client_with_web_clipper_db

    class _ExplodingRateLimiter:
        async def check_user_rate_limit(self, *_args, **_kwargs):
            raise RuntimeError("rate limiter unavailable")

    client.app.dependency_overrides[get_rate_limiter_dep] = lambda: _ExplodingRateLimiter()

    response = client.post("/api/v1/web-clipper/save", json=_save_payload())

    assert response.status_code == 503, response.text
    assert response.json()["detail"] == "Rate limiter unavailable"


def test_web_clipper_save_returns_500_for_failed_canonical_save_payload(
    client_with_web_clipper_db: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    client = client_with_web_clipper_db

    def _failed_save(*_args, **_kwargs):
        return WebClipperSaveResponse(
            clip_id="clip-123",
            status="failed",
            note=None,
            workspace_placement=None,
            attachments=[],
            warnings=["Canonical note save failed: write failed at /private/clipper.db"],
            note_id="clip-123",
            workspace_placement_saved=False,
            workspace_placement_count=0,
        )

    monkeypatch.setattr(web_clipper_endpoint.WebClipperService, "save_clip", _failed_save)

    response = client.post("/api/v1/web-clipper/save", json=_save_payload())

    assert response.status_code == 500, response.text
    assert response.json()["detail"] == "Canonical note save failed."


@pytest.mark.parametrize(
    ("expected_user_id", "authenticated_user_id", "expected_status"),
    [("1", 1, 200), (None, 1, 200), ("2", 1, 412), ("1", 2, 412)],
    ids=["matching-principal", "legacy-without-header", "mismatched-principal", "changed-principal"],
)
def test_web_clipper_save_expected_principal_boundary(
    client_with_web_clipper_db: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    expected_user_id: str | None,
    authenticated_user_id: int,
    expected_status: int,
) -> None:
    """Check the captured principal before any canonical clip save or side effect."""
    client = client_with_web_clipper_db

    async def authenticated_user() -> User:
        return User(id=authenticated_user_id, username="tester", email="t@e.com", is_active=True, is_admin=True)

    client.app.dependency_overrides[get_request_user] = authenticated_user
    saved_payloads: list[WebClipperSaveRequest] = []
    original_save = web_clipper_endpoint.WebClipperService.save_clip

    def track_save(
        service: web_clipper_endpoint.WebClipperService, payload: WebClipperSaveRequest
    ) -> WebClipperSaveResponse:
        saved_payloads.append(payload)
        return original_save(service, payload)

    monkeypatch.setattr(web_clipper_endpoint.WebClipperService, "save_clip", track_save)
    headers = {"X-TLDW-Expected-User-ID": expected_user_id} if expected_user_id is not None else {}
    response = client.post(
        "/api/v1/web-clipper/save",
        json=_save_payload(clip_id="clip-owner-boundary", include_attachment=True),
        headers=headers,
    )
    assert response.status_code == expected_status, response.text
    db = client.app.state.web_clipper_db
    document = db.get_note_clipper_document_by_clip_id("clip-owner-boundary")
    if expected_status == 412:
        assert response.json()["detail"]["code"] == "request_config_scope_changed"
        assert response.headers["Cache-Control"] == "no-store"
        assert saved_payloads == []
        assert document is None
        assert db.workspace_store.list_workspace_sources("ws-1") == []
        assert client.app.state.web_clipper_job_manager.created_jobs == []
    else:
        assert len(saved_payloads) == 1
        expected_note_id = stable_note_id("web-clipper", f"{authenticated_user_id}\0clip-owner-boundary")
        assert response.json()["note_id"] == document["note_id"] == expected_note_id
        assert response.json()["status"] == "saved"


@pytest.mark.parametrize(("digest", "expected"), [("0" * 64, 400), ("A" * 64, 422)])
def test_web_capture_invalid_descriptor_or_digest_persists_nothing(client_with_web_clipper_db, digest, expected):
    client = client_with_web_clipper_db
    payload = _save_payload(clip_id="capture-invalid", destination_mode="workspace")
    payload["capture_metadata"] = {
        "web_capture_v1": {
            "mode": "server_article",
            "requested_url": payload["source_url"],
            "captured_at": "2026-10-07T18:00:00Z",
            "content_sha256": digest,
            "refresh_of": None,
        }
    }
    response = client.post("/api/v1/web-clipper/save", json=payload)
    assert response.status_code == expected, response.text
    db = client.app.state.web_clipper_db
    assert db.get_note_clipper_document_by_clip_id("capture-invalid") is None
    assert db.get_note_by_id(stable_note_id("web-clipper", "1\0capture-invalid")) is None
    assert db.workspace_store.list_workspace_sources("ws-1") == []


def test_web_capture_save_status_and_exact_retry(client_with_web_clipper_db):
    client = client_with_web_clipper_db
    payload = _save_payload(clip_id="capture-api", destination_mode="workspace")
    payload["capture_metadata"] = {
        "web_capture_v1": {
            "mode": "server_article",
            "requested_url": payload["source_url"],
            "captured_at": "2026-10-07T18:00:00Z",
            "content_sha256": hashlib.sha256(payload["content"]["full_extract"].strip().encode("utf-8")).hexdigest(),
            "refresh_of": None,
        }
    }
    first = client.post("/api/v1/web-clipper/save", json=payload)
    retry = client.post("/api/v1/web-clipper/save", json=payload)
    assert first.status_code == retry.status_code == 200
    assert first.json()["note"] == retry.json()["note"]
    status = client.get("/api/v1/web-clipper/capture-api")
    assert status.status_code == 200
    assert status.json()["note"]["id"] == first.json()["note"]["id"]
    assert len(client.app.state.web_clipper_db.workspace_store.list_workspace_sources("ws-1")) == 1
