"""Integration tests for web clipper API endpoints."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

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
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.Notes.legacy_attachment_source import LegacyAttachmentSource
from tldw_Server_API.app.core.Notes.organization_capture import stable_note_id

pytestmark = pytest.mark.integration


class _JobManagerDouble:
    def __init__(self):
        self.created_jobs: list[dict] = []

    def create_job(self, **kwargs):
        self.created_jobs.append(kwargs)
        return {"id": len(self.created_jobs), **kwargs}


@pytest.fixture()
def client_with_web_clipper_db(tmp_path):
    db_path = tmp_path / "web_clipper_integration.db"
    db = CharactersRAGDB(str(db_path), client_id="web_clipper_user")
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
    fastapi_app.include_router(web_clipper_endpoint.router, prefix="/api/v1/web-clipper")

    fastapi_app.dependency_overrides[get_request_user] = override_user
    fastapi_app.dependency_overrides[get_chacha_db_for_user] = override_db_dep
    fastapi_app.dependency_overrides[try_get_media_db_for_user] = override_media_db_dep
    fastapi_app.dependency_overrides[try_get_job_manager] = lambda: job_manager
    fastapi_app.dependency_overrides[get_rate_limiter_dep] = lambda: _NoopRateLimiter()
    fastapi_app.state.web_clipper_db = db
    fastapi_app.state.web_clipper_media_db = media_db
    fastapi_app.state.web_clipper_job_manager = job_manager

    with TestClient(fastapi_app) as client:
        yield client

    fastapi_app.dependency_overrides.clear()
    db.close_connection()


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
        document = reopened.get_note_clipper_document_by_clip_id(clip_id)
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
    document = db.get_note_clipper_document_by_clip_id(clip_id)
    legacy_budget = {**document["content_budget_json"], "full_extract_spillover": "B" * 20_001}
    db.upsert_note_clipper_document(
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
    assert db.get_note_clipper_document_by_clip_id(clip_id) is None
    assert db.get_note_clipper_document_by_note_id(note_id) is None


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


def test_attachment_limit_across_clipper_slots_and_notes_uploads(
    client_with_web_clipper_db: TestClient, tmp_path, monkeypatch: pytest.MonkeyPatch,
):
    client = client_with_web_clipper_db
    client.app.include_router(notes_endpoint.router, prefix="/api/v1/notes")
    monkeypatch.setattr(notes_endpoint.DatabasePaths, "get_user_base_directory", lambda _user: tmp_path)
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
