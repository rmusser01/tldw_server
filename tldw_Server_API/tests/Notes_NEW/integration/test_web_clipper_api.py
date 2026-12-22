"""Integration tests for web clipper API endpoints."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_rate_limiter_dep
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import try_get_media_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.jobs_deps import try_get_job_manager
from tldw_Server_API.app.api.v1.endpoints import notes as notes_endpoint
from tldw_Server_API.app.api.v1.endpoints import web_clipper as web_clipper_endpoint
from tldw_Server_API.app.api.v1.schemas.web_clipper_schemas import WebClipperSaveRequest, WebClipperSaveResponse
from tldw_Server_API.app.core import config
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
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.legacy_attachment_source import LegacyAttachmentSource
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


def test_saved_clip_status_returns_exact_overflow_and_replaces_it_on_edit(client_with_web_clipper_db):
    client = client_with_web_clipper_db
    clip_id = "clip-budget-api"
    payload = _save_payload(clip_id=clip_id, destination_mode="note")
    original = "  " + "文" * 15_000 + "\r\n"
    payload["content"] = {"visible_body": original, "full_extract": "short alternative"}
    save = client.post("/api/v1/web-clipper/save", json=payload)
    assert save.status_code == 200, save.text

    status = client.get(f"/api/v1/web-clipper/{clip_id}")
    assert status.status_code == 200, status.text
    budget = status.json()["content_budget"]
    assert budget["visible_body_spillover"] == original
    assert budget["full_extract_spillover"] is None
    reopened = CharactersRAGDB(client.app.state.web_clipper_db.db_path, client_id="web_clipper_reader")
    try:
        document = reopened.note_clipper_store.get_note_clipper_document_by_clip_id(clip_id)
        assert document["content_budget_json"] == budget
    finally:
        reopened.close_connection()

    payload["content"]["visible_body"] = "edited note"
    edited = client.post("/api/v1/web-clipper/save", json=payload)
    assert edited.status_code == 200, edited.text
    status = client.get(f"/api/v1/web-clipper/{clip_id}")
    assert status.status_code == 200, status.text
    budget = status.json()["content_budget"]
    assert budget["visible_body"] == "edited note"
    assert budget.get("visible_body_spillover") is None
    assert budget["full_extract_spillover"] is None


def test_status_preserves_a_legacy_alternate_extract(client_with_web_clipper_db: TestClient):
    client = client_with_web_clipper_db
    db = client.app.state.web_clipper_db
    clip_id = "legacy-alternate"
    payload = _save_payload(clip_id=clip_id, destination_mode="note")
    payload["content"] = {"visible_body": "A" * 20_001}
    save = client.post("/api/v1/web-clipper/save", json=payload)
    assert save.status_code == 200, save.text  # nosec B101

    # Older writers could store a different extraction even when both lengths matched.
    document = db.note_clipper_store.get_note_clipper_document_by_clip_id(clip_id)
    legacy_budget = {**document["content_budget_json"], "full_extract_spillover": "B" * 20_001}
    db.note_clipper_store.upsert_note_clipper_document(
        clip_id=clip_id,
        note_id=document["note_id"],
        clip_type=document["clip_type"],
        content_budget=legacy_budget,
    )

    status = client.get(f"/api/v1/web-clipper/{clip_id}")
    assert status.status_code == 200, status.text  # nosec B101
    assert status.json()["content_budget"] == legacy_budget  # nosec B101
    assert "visible_body_spillover" not in status.json()["content_budget"]  # nosec B101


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


def test_web_clipper_rejects_occupied_canonical_id_without_claiming_note(client_with_web_clipper_db):
    client = client_with_web_clipper_db
    db = client.app.state.web_clipper_db
    clip_id = "canonical-collision"
    note_id = stable_note_id("web-clipper", f"1\0{clip_id}")
    db.add_note(note_id=note_id, title="Independent note", content="Keep this body")
    before = db.get_note_by_id(note_id)
    assert before is not None

    response = client.post("/api/v1/web-clipper/save", json=_save_payload(clip_id=clip_id, destination_mode="note"))

    assert response.status_code == 409, response.text
    assert db.get_note_by_id(note_id) == before
    assert db.count_notes(include_deleted=True) == 1
    assert db.note_clipper_store.get_note_clipper_document_by_clip_id(clip_id) is None
    assert db.note_clipper_store.get_note_clipper_document_by_note_id(note_id) is None


def test_new_clipper_slot_preserves_simultaneous_manual_upload(client_with_web_clipper_db, monkeypatch, tmp_path):
    client = client_with_web_clipper_db
    monkeypatch.setattr(DatabasePaths, "get_user_base_directory", lambda _owner: tmp_path)
    client.app.include_router(notes_endpoint.router, prefix="/api/v1/notes")
    request = _save_payload(clip_id="slot", destination_mode="note")
    first = client.post("/api/v1/web-clipper/save", json=request)
    first.raise_for_status()
    note_id = first.json()["note"]["id"]
    route = f"/api/v1/notes/{note_id}/attachments"
    target = notes_endpoint._get_note_attachments_dir(1, note_id) / "page-screenshot.txt"
    link = os.link
    paused = threading.Event()
    resume = threading.Event()

    def delay_publication(source, destination):
        if destination == target:
            paused.set()
            if not resume.wait(timeout=10):
                raise TimeoutError("Web Clipper did not finish publishing its slot")
        return link(source, destination)

    with monkeypatch.context() as publication:
        publication.setattr(os, "link", delay_publication)
        with TestClient(client.app) as uploader, ThreadPoolExecutor(max_workers=1) as worker:
            pending = worker.submit(
                uploader.post, route, files={"file": ("page-screenshot.txt", b"manual", "application/octet-stream")}
            )
            try:
                assert paused.wait(timeout=10)  # nosec B101
                request = _save_payload(clip_id="slot", destination_mode="note", include_attachment=True)
                client.post("/api/v1/web-clipper/save", json=request).raise_for_status()
            finally:
                resume.set()
            response = pending.result(timeout=10)
    response.raise_for_status()
    manual = response.json()
    assert (manual["file_name"], manual["size_bytes"], manual["content_type"]) == (  # nosec B101
        "page-screenshot-1.txt",
        6,
        "application/octet-stream",
    )
    assert notes_endpoint._read_attachment_metadata(target)["slot"] == "page-screenshot"  # nosec B101
    assert client.get(f"{route}/page-screenshot.txt").content == b"captured attachment payload"  # nosec B101
    request["attachments"][0]["text_content"] = "retried capture"
    client.post("/api/v1/web-clipper/save", json=request).raise_for_status()
    assert client.get(f"{route}/page-screenshot.txt").content == b"retried capture"  # nosec B101
    assert client.get(manual["url"]).content == b"manual"  # nosec B101
    assert manual in client.get(route).json()["attachments"]  # nosec B101


@pytest.fixture
def mounted_attachment_namespace(client_with_web_clipper_db, monkeypatch, tmp_path):
    client = client_with_web_clipper_db
    monkeypatch.setattr(DatabasePaths, "get_user_base_directory", lambda _owner: tmp_path)
    client.app.include_router(notes_endpoint.router, prefix="/api/v1/notes")
    request = _save_payload(clip_id="namespace", destination_mode="note", include_attachment=True)
    response = client.post("/api/v1/web-clipper/save", json=request)
    response.raise_for_status()
    note_id = response.json()["note"]["id"]
    return client, f"/api/v1/notes/{note_id}/attachments", notes_endpoint._get_note_attachments_dir(1, note_id), request


def test_existing_metadata_named_document_keeps_its_url_in_both_readers(mounted_attachment_namespace):
    client, route, directory, _request = mounted_attachment_namespace
    name = "archive.txt.meta.json"
    data = b'{"archive":true}'
    path = directory / name
    path.write_bytes(data)
    metadata = {"original_file_name": name, "content_type": "application/json", "size_bytes": len(data)}
    sidecar = directory / f"{name}.meta.json"
    sidecar.write_text(json.dumps(metadata), encoding="utf-8")
    ordinary = client.post(route, files={"file": ("archive.txt", b"ordinary", "text/plain")})
    ordinary.raise_for_status()
    assert ordinary.json()["file_name"] == "archive-1.txt"  # nosec B101
    url = f"{route}/{name}"
    for listing in (route, "/api/v1/web-clipper/namespace"):
        rows = {row["file_name"]: row for row in client.get(listing).json()["attachments"]}
        assert set(rows) == {name, "archive-1.txt", "page-screenshot.txt"}  # nosec B101
        assert (rows[name]["url"], rows[name]["content_type"], rows[name]["size_bytes"]) == (  # nosec B101
            url, "application/json", len(data)
        )
    assert client.get(url).content == data  # nosec B101
    assert client.get(f"{url}.meta.json").status_code == 404  # nosec B101
    assert client.delete(f"{url}.meta.json").status_code == 404  # nosec B101
    client.delete(url).raise_for_status()
    assert not path.exists() and not sidecar.exists()  # nosec B101
    assert client.get(ordinary.json()["url"]).content == b"ordinary"  # nosec B101


def test_ambiguous_old_metadata_is_private_and_survives_deletion_and_retry(mounted_attachment_namespace):
    client, route, directory, request = mounted_attachment_namespace
    name = "page-screenshot.txt"
    original = directory / name
    metadata = directory / f"{name}.meta.json"
    older = directory / f"{name}.meta.json.meta.json"
    older.write_text('{"content_type":"application/json"}', encoding="utf-8")
    before = [file.read_bytes() for file in (original, metadata, older)]
    assert client.get(f"{route}/{metadata.name}").status_code == 404  # nosec B101
    assert client.delete(f"{route}/{metadata.name}").status_code == 404  # nosec B101
    assert client.delete(f"{route}/{name}").status_code == 409  # nosec B101
    request["attachments"][0]["text_content"] = "replacement"
    result = client.post("/api/v1/web-clipper/save", json=request)
    result.raise_for_status()
    assert result.json()["warnings"]  # nosec B101
    assert [file.read_bytes() for file in (original, metadata, older)] == before  # nosec B101


@pytest.mark.parametrize("has_base", [True, False], ids=["private-sidecar", "historical-document"])
def test_clipper_does_not_replace_sidecar_or_historical_document(mounted_attachment_namespace, has_base):
    client, route, directory, request = mounted_attachment_namespace
    name = "page-screenshot.txt"
    target = directory / f"{name}.meta.json"
    if has_base:
        request["attachments"][0].update(file_name="export.txt.meta.json", media_type="application/json")
    else:
        (directory / name).unlink()
        target.write_bytes(b'{"archive":42}')
        (directory / f"{target.name}.meta.json").write_text('{"content_type":"application/json"}', encoding="utf-8")
    before = {item.name: item.read_bytes() for item in directory.iterdir()}
    result = client.post("/api/v1/web-clipper/save", json=request)
    result.raise_for_status()
    assert target.read_bytes() == before[target.name]  # nosec B101
    assert all((directory / filename).read_bytes() == data for filename, data in before.items())  # nosec B101
    if not has_base:
        assert client.get(f"{route}/{target.name}").content == before[target.name]  # nosec B101


def test_delete_file_without_sidecar_preserves_independent_nested_document(mounted_attachment_namespace):
    client, route, directory, _request = mounted_attachment_namespace
    (directory / "plain.txt").write_bytes(b"ordinary attachment without metadata")
    name = "plain.txt.meta.json.meta.json"
    (directory / name).write_bytes(b'{"document":42}')
    metadata = directory / f"{name}.meta.json"
    metadata.write_bytes(b'{"content_type":"application/json"}')
    assert client.get(f"{route}/{name}").content == b'{"document":42}'  # nosec B101
    client.delete(f"{route}/plain.txt").raise_for_status()
    assert client.get(f"{route}/plain.txt").status_code == 404  # nosec B101
    assert client.get(f"{route}/{name}").content == b'{"document":42}'  # nosec B101
    assert metadata.read_bytes() == b'{"content_type":"application/json"}'  # nosec B101


@pytest.mark.parametrize("has_sidecar", [True, False], ids=["with-metadata", "bare-document"])
def test_mixed_case_historical_suffix_follows_native_file_identity(mounted_attachment_namespace, has_sidecar):
    client, route, directory, _request = mounted_attachment_namespace
    canonical = directory / "page-screenshot.txt.meta.json"
    document = directory / "page-screenshot.txt.META.json"
    sidecar = directory / f"{document.name}.meta.json"
    db = client.app.state.web_clipper_db
    source = LegacyAttachmentSource(db, owner_user_id=db.client_id, user_root=directory.parent.parent)
    try:
        with document.open("xb") as stream:
            stream.write(b'{"history":42}')
    except FileExistsError:
        assert document.samefile(canonical)  # nosec B101
        if has_sidecar:
            sidecar.write_bytes(b'{"content_type":"application/json"}')
        assert client.get(f"{route}/{document.name}").status_code == 404  # nosec B101
        assert client.delete(f"{route}/{document.name}").status_code == 404  # nosec B101
        return
    private = canonical.read_bytes()
    if has_sidecar:
        sidecar.write_bytes(b'{"content_type":"application/json"}')
    for listing in (route, "/api/v1/web-clipper/namespace"):
        names = {row["file_name"] for row in client.get(listing).json()["attachments"]}
        assert document.name in names and canonical.name not in names  # nosec B101
    assert {item.file_name for item in source.list_candidates(directory.name)} == {  # nosec B101
        "page-screenshot.txt", document.name
    }
    assert client.get(f"{route}/{document.name}").content == b'{"history":42}'  # nosec B101
    client.delete(f"{route}/{document.name}").raise_for_status()
    assert canonical.read_bytes() == private  # nosec B101


def test_clipper_reserved_slot_reads_and_retries_its_own_old_file(mounted_attachment_namespace):
    client, route, directory, request = mounted_attachment_namespace
    file_name = "snapshot.meta.json"
    request["attachments"] = [
        {"slot": "snapshot", "file_name": file_name, "media_type": "application/json", "text_content": '{"attempt":2}'}
    ]
    missing = client.post("/api/v1/web-clipper/save", json=request)
    missing.raise_for_status()
    assert ".meta.json" in missing.json()["warnings"][0]  # nosec B101
    path = directory / file_name
    assert not path.exists()  # nosec B101
    path.write_bytes(b'{"attempt":1}')
    metadata = {"slot": "snapshot", "content_type": "application/json"}
    (directory / f"{file_name}.meta.json").write_text(json.dumps(metadata), encoding="utf-8")
    existing = client.post("/api/v1/web-clipper/save", json=request)
    existing.raise_for_status()
    row = existing.json()["attachments"][0]
    assert (row["file_name"], row["slot"], row["url"]) == (file_name, "snapshot", f"{route}/{file_name}")  # nosec B101
    assert client.get(row["url"]).content == b'{"attempt":2}'  # nosec B101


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
            "document": db.note_clipper_store._fetch_note_clipper_document_row(column="clip_id", value=clip_id, conn=conn),
            "state": dict(state) if state else None,
            "outbox": [dict(row) for row in work],
            "legacy": legacy,
        }

    with db.transaction() as conn:
        before = snapshot(conn)
    pending = []
    write_method = "update_note_clipper_analysis" if operation == "enrich" else "upsert_note_clipper_document"
    write_document = getattr(db.note_clipper_store, write_method)

    def fail_after_clip_document_write(**fields):
        write_document(**fields)
        pending.append(snapshot(fields["conn"]))
        error = BackendDatabaseError if db.backend_type == BackendType.POSTGRESQL else sqlite3.OperationalError
        raise error("Injected failure after note, outbox and clip document writes")

    with monkeypatch.context() as patch:
        patch.setattr(db.note_clipper_store, write_method, fail_after_clip_document_write)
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
            newer_document = db.note_clipper_store.get_note_clipper_document_by_clip_id(clip_id)
            assert newer_document is not None
        finally:
            release.set()
        first_response = first.result(timeout=15)

    assert first_response.status_code == 200, first_response.text
    assert first_response.json()["note"]["version"] == 1
    saved_document = db.note_clipper_store.get_note_clipper_document_by_clip_id(clip_id)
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

    service = web_clipper_endpoint.WebClipperService
    persist = service.persist_enrichment

    def pause_enrichment(self, *args, **kwargs):
        # Pause before the note lock: the current writer holds it through the analysis update.
        enriching.set()
        assert release_enrichment.wait(15), "Timed out waiting to finish enrichment"
        return persist(self, *args, **kwargs)

    monkeypatch.setattr(web_clipper_endpoint.WebClipperService, "_persist_attachments", pause_save)
    if outcome_first:
        monkeypatch.setattr(service, "persist_enrichment", pause_enrichment)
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
                assert enriching.wait(15), "Enrichment did not reach the writer"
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

        monkeypatch.setattr(db.note_clipper_store, "record_note_clipper_save_outcome", fail_outcome)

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
    document = db.note_clipper_store.get_note_clipper_document_by_clip_id("settled-clip")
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
    document = db.note_clipper_store.get_note_clipper_document_by_clip_id("clip-owner-boundary")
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
    assert db.note_clipper_store.get_note_clipper_document_by_clip_id("capture-invalid") is None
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


def test_attachment_limit_across_clipper_slots_and_notes_uploads(
    client_with_web_clipper_db: TestClient, tmp_path, monkeypatch: pytest.MonkeyPatch,
):
    client = client_with_web_clipper_db
    client.app.include_router(notes_endpoint.router, prefix="/api/v1/notes")
    monkeypatch.setattr(DatabasePaths, "get_user_base_directory", lambda _user: tmp_path)
    monkeypatch.setitem(config.settings, "NOTES_ATTACHMENT_MAX_BYTES", "4")
    payload = _save_payload(clip_id="bounded-slots", destination_mode="note")
    slots = [
        ("binary", {"content_base64": "YWJjZA=="}),  # abcd
        ("binary-over", {"content_base64": "YWJjZGU="}),
        ("utf8", {"text_content": "éé"}),
        ("utf8-over", {"text_content": "ééa"}),
        ("bad-small", {"content_base64": "??=="}),
        ("bad-over", {"content_base64": "YW?jZGU="}),
        ("bad-padding", {"content_base64": "YQ=A"}),
    ]
    payload["attachments"] = [
        {"slot": slot, "file_name": f"{slot}.txt", "media_type": "text/plain", **content}
        for slot, content in slots
    ]
    response = client.post("/api/v1/web-clipper/save", json=payload)
    assert response.status_code == 200, response.text
    saved = response.json()
    assert saved["status"] == "saved_with_warnings"
    attachments = {item["slot"]: item["url"] for item in saved["attachments"]}
    assert set(attachments) == {"binary", "utf8"}
    for slot in ("binary-over", "utf8-over"):
        assert any(f"'{slot}'" in warning and "4 bytes" in warning for warning in saved["warnings"])
    for slot in ("bad-small", "bad-over", "bad-padding"):
        assert any(f"'{slot}'" in warning and "invalid" in warning for warning in saved["warnings"])
    assert client.get(attachments["binary"]).content == b"abcd"
    assert client.get(attachments["utf8"]).content == "éé".encode()

    # An oversize replacement keeps the existing slot, even if a later duplicate fits.
    payload["attachments"] = [
        {**payload["attachments"][0], "content_base64": "YWJjZGU="},
        {**payload["attachments"][0], "content_base64": "WA=="},
    ]
    retry = client.post("/api/v1/web-clipper/save", json=payload).json()
    assert retry["status"] == "saved_with_warnings"
    assert retry["attachments"] == []
    assert client.get(attachments["binary"]).content == b"abcd"
    status = client.get("/api/v1/web-clipper/bounded-slots").json()
    assert {item["slot"] for item in status["attachments"]} == {"binary", "utf8"}

    path = f"/api/v1/notes/{saved['note_id']}/attachments"
    accepted = client.post(path, files={"file": ("manual.txt", b"1234", "text/plain")})
    assert accepted.status_code == 201, accepted.text
    rejected = client.post(path, files={"file": ("too-long.txt", b"12345", "text/plain")})
    assert rejected.status_code == 413, rejected.text
