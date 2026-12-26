"""Integration tests for Notes Studio API endpoints."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import AsyncMock
import time
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_rate_limiter_dep
from tldw_Server_API.app.api.v1.endpoints import notes as notes_endpoint
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.Notes.studio_service import NotesStudioService
from tldw_Server_API.app.core.Workflows.adapters.content import generation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    BackendManagedTransaction,
    BackendType,
    CharactersRAGDB,
    CharactersRAGDBError,
    TransactionContextManager,
)
from tldw_Server_API.app.core.Notes.studio_service import stable_content_hash
from tldw_Server_API.app.core.Sync_Contracts.notes_moodboard_studio_contract import diagram_render_hash

pytestmark = pytest.mark.integration
_NATIVE = pytest.mark.parametrize("client_with_notes_studio_db", ["sqlite", "postgres"], indirect=True)


async def _test_generation_adapter(request: dict[str, object], _context: dict[str, object]) -> dict[str, object]:
    excerpt = str(request.get("excerpt_text") or "").strip()
    title = str(request.get("derived_title") or "Study Notes")
    source_note_id = str(request.get("source_note_id") or "").strip()
    template_type = str(request.get("template_type") or "lined")
    cue_item = "Recall prompt: What is the key idea?" if template_type == "cornell" else "What is the key idea?"
    return {
        "payload": {
            "meta": {"title": title, "source_note_id": source_note_id},
            "sections": [
                {"id": "cue-1", "kind": "cue", "title": "Key Questions", "items": [cue_item]},
                {"id": "notes-1", "kind": "notes", "title": "Notes", "content": excerpt},
                {"id": "summary-1", "kind": "summary", "title": "Summary", "content": excerpt},
            ],
        }
    }


async def _test_diagram_adapter(_request: dict[str, object], _context: dict[str, object]) -> dict[str, object]:
    return {"diagram": "graph TD; A-->B", "format": "mermaid"}


@pytest.fixture()
def client_with_notes_studio_db(tmp_path, monkeypatch, request):
    db_path = tmp_path / "notes_studio_integration.db"
    backend = (
        request.getfixturevalue("pg_restricted_backend")
        if getattr(request, "param", None) == "postgres"
        else None
    )
    client_id = "1" if backend is not None else "notes_studio_user"
    db = CharactersRAGDB(str(db_path), client_id=client_id, backend=backend)

    async def override_user():
        return User(id=1, username="tester", email="t@e.com", is_active=True, is_admin=True)

    class _NoopRateLimiter:
        async def check_user_rate_limit(self, *_args, **_kwargs):
            return True, {}

    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user

    def override_db_dep():
        return db

    service_cls = notes_endpoint.NotesStudioService

    def _service_factory(*, db, user_id):
        return service_cls(
            db=db,
            user_id=user_id,
            generation_adapter=fastapi_app.state.generation_adapter,
            diagram_adapter=fastapi_app.state.diagram_adapter,
        )

    monkeypatch.setattr("tldw_Server_API.app.core.Notes.studio_service.NotesStudioService", _service_factory)

    fastapi_app = FastAPI()
    fastapi_app.add_middleware(ChaChaOperationMiddleware)
    fastapi_app.state.generation_adapter = _test_generation_adapter
    fastapi_app.state.diagram_adapter = _test_diagram_adapter
    fastapi_app.include_router(notes_endpoint.router, prefix="/api/v1/notes")

    fastapi_app.dependency_overrides[get_request_user] = override_user
    fastapi_app.dependency_overrides[get_chacha_db_for_user] = override_db_dep
    fastapi_app.dependency_overrides[get_rate_limiter_dep] = lambda: _NoopRateLimiter()
    fastapi_app.state.notes_studio_db = db

    try:
        with TestClient(fastapi_app) as client:
            yield client
    finally:
        fastapi_app.dependency_overrides.clear()
        db.close_all_connections()


def _create_source_note(client: TestClient, *, title: str, content: str) -> str:
    response = client.post("/api/v1/notes/", json={"title": title, "content": content})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_notes_studio_derive_fetch_and_regenerate_flow(client_with_notes_studio_db: TestClient):
    client = client_with_notes_studio_db
    excerpt = "The mitochondrion is the powerhouse of the cell."
    source_note_id = _create_source_note(
        client,
        title="Biology",
        content=(
            "Cells need energy.\n"
            "The mitochondrion is the powerhouse of the cell.\n"
            "ATP supports cellular work."
        ),
    )

    derive_response = client.post(
        "/api/v1/notes/studio/derive",
        json={
            "source_note_id": source_note_id,
            "excerpt_text": excerpt,
            "template_type": "cornell",
            "handwriting_mode": "accented",
        },
    )
    assert derive_response.status_code == 201, derive_response.text
    derived = derive_response.json()
    note_id = derived["note"]["id"]

    assert derived["note"]["title"] == "Biology Study Notes"
    assert derived["studio_document"]["source_note_id"] == source_note_id
    assert derived["studio_document"]["excerpt_snapshot"] == excerpt
    assert derived["studio_document"]["excerpt_hash"].startswith("sha256:")
    assert derived["studio_document"]["payload_json"]["layout"] == {
        "template_type": "cornell",
        "handwriting_mode": "accented",
        "render_version": 1,
    }
    assert derived["is_stale"] is False

    note_response = client.get(f"/api/v1/notes/{note_id}")
    assert note_response.status_code == 200
    note_payload = note_response.json()
    assert note_payload["studio"]["source_note_id"] == source_note_id

    fetch_response = client.get(f"/api/v1/notes/{note_id}/studio")
    assert fetch_response.status_code == 200
    fetched = fetch_response.json()
    assert fetched["studio_document"]["note_id"] == note_id
    assert fetched["is_stale"] is False

    manual_markdown = (
        "# Biology Refined Study Notes\n\n"
        "## Key Questions\n\n"
        "- Why do cells need ATP?\n"
        "- Which organelle supports cellular energy production?\n\n"
        "## Notes\n\n"
        "The mitochondrion is the powerhouse of the cell.\n"
        "ATP supports cellular work.\n\n"
        "## Summary\n\n"
        "Mitochondria help cells access usable energy."
    )
    drift_response = client.patch(
        f"/api/v1/notes/{note_id}",
        json={"content": manual_markdown},
    )
    assert drift_response.status_code == 200, drift_response.text

    stale_response = client.get(f"/api/v1/notes/{note_id}/studio")
    assert stale_response.status_code == 200
    assert stale_response.json()["is_stale"] is True
    assert stale_response.json()["stale_reason"] == "companion_content_hash_mismatch"

    regenerate_response = client.post(
        f"/api/v1/notes/{note_id}/studio/regenerate",
        json={"expected_version": int(drift_response.json()["version"])},
    )
    assert regenerate_response.status_code == 200, regenerate_response.text
    regenerated = regenerate_response.json()
    assert regenerated["is_stale"] is False
    assert regenerated["note"]["title"] == "Biology Refined Study Notes"
    assert regenerated["note"]["content"] == manual_markdown
    assert regenerated["studio_document"]["payload_json"]["meta"]["title"] == "Biology Refined Study Notes"
    assert regenerated["studio_document"]["payload_json"]["layout"] == {
        "template_type": "cornell",
        "handwriting_mode": "accented",
        "render_version": 1,
    }
    assert regenerated["studio_document"]["payload_json"]["sections"] == [
        {
            "id": "cue-1",
            "kind": "cue",
            "title": "Key Questions",
            "items": [
                "Why do cells need ATP?",
                "Which organelle supports cellular energy production?",
            ],
        },
        {
            "id": "notes-1",
            "kind": "notes",
            "title": "Notes",
            "content": "The mitochondrion is the powerhouse of the cell.\nATP supports cellular work.",
        },
        {
            "id": "summary-1",
            "kind": "summary",
            "title": "Summary",
            "content": "Mitochondria help cells access usable energy.",
        },
    ]
    note_after_regenerate = client.get(f"/api/v1/notes/{note_id}")
    assert note_after_regenerate.status_code == 200
    assert note_after_regenerate.json()["title"] == "Biology Refined Study Notes"


def test_notes_studio_regenerate_accepts_current_markdown_override(client_with_notes_studio_db: TestClient):
    client = client_with_notes_studio_db
    source_note_id = _create_source_note(
        client,
        title="Biology",
        content="Cells use mitochondria to produce ATP.",
    )

    derive_response = client.post(
        "/api/v1/notes/studio/derive",
        json={
            "source_note_id": source_note_id,
            "excerpt_text": "Cells use mitochondria to produce ATP.",
            "template_type": "cornell",
            "handwriting_mode": "accented",
        },
    )
    assert derive_response.status_code == 201, derive_response.text
    derived_note = derive_response.json()["note"]
    note_id = derived_note["id"]

    override_markdown = (
        "# Biology Refined Study Notes\n\n"
        "## Key Questions\n\n"
        "- What organelle helps produce ATP?\n\n"
        "## Notes\n\n"
        "Cells use mitochondria to produce ATP.\n\n"
        "## Summary\n\n"
        "Mitochondria support cellular energy."
    )

    regenerate_response = client.post(
        f"/api/v1/notes/{note_id}/studio/regenerate",
        json={
            "expected_version": int(derived_note["version"]),
            "current_markdown": override_markdown,
        },
    )
    assert regenerate_response.status_code == 200, regenerate_response.text
    regenerated = regenerate_response.json()

    assert regenerated["is_stale"] is False
    assert regenerated["note"]["title"] == "Biology Refined Study Notes"
    assert regenerated["note"]["content"] == override_markdown
    assert regenerated["studio_document"]["payload_json"]["meta"]["title"] == "Biology Refined Study Notes"

    note_response = client.get(f"/api/v1/notes/{note_id}")
    assert note_response.status_code == 200
    assert note_response.json()["content"] == override_markdown


def test_notes_studio_regenerate_treats_empty_current_markdown_as_an_explicit_override(
    client_with_notes_studio_db: TestClient,
):
    client = client_with_notes_studio_db
    source_note_id = _create_source_note(
        client,
        title="Biology",
        content="Cells use mitochondria to produce ATP.",
    )

    derive_response = client.post(
        "/api/v1/notes/studio/derive",
        json={
            "source_note_id": source_note_id,
            "excerpt_text": "Cells use mitochondria to produce ATP.",
            "template_type": "cornell",
            "handwriting_mode": "accented",
        },
    )
    assert derive_response.status_code == 201, derive_response.text
    derived_note = derive_response.json()["note"]
    note_id = derived_note["id"]

    regenerate_response = client.post(
        f"/api/v1/notes/{note_id}/studio/regenerate",
        json={"expected_version": int(derived_note["version"]), "current_markdown": ""},
    )
    assert regenerate_response.status_code == 200, regenerate_response.text
    regenerated = regenerate_response.json()

    assert regenerated["is_stale"] is False
    assert regenerated["note"]["title"] == "Biology Study Notes"
    assert regenerated["note"]["content"] == "# Biology Study Notes"
    assert regenerated["studio_document"]["payload_json"]["sections"] == []


def test_notes_studio_regenerate_requires_expected_version(client_with_notes_studio_db: TestClient):
    client = client_with_notes_studio_db
    source_note_id = _create_source_note(
        client,
        title="Biology",
        content="Cells use mitochondria to produce ATP.",
    )

    derive_response = client.post(
        "/api/v1/notes/studio/derive",
        json={
            "source_note_id": source_note_id,
            "excerpt_text": "Cells use mitochondria to produce ATP.",
            "template_type": "cornell",
            "handwriting_mode": "accented",
        },
    )
    assert derive_response.status_code == 201, derive_response.text
    note_id = derive_response.json()["note"]["id"]

    response = client.post(f"/api/v1/notes/{note_id}/studio/regenerate")

    assert response.status_code == 422


def test_notes_studio_regenerate_rejects_stale_expected_version(client_with_notes_studio_db: TestClient):
    client = client_with_notes_studio_db
    source_note_id = _create_source_note(
        client,
        title="Biology",
        content="Cells use mitochondria to produce ATP.",
    )

    derive_response = client.post(
        "/api/v1/notes/studio/derive",
        json={
            "source_note_id": source_note_id,
            "excerpt_text": "Cells use mitochondria to produce ATP.",
            "template_type": "cornell",
            "handwriting_mode": "accented",
        },
    )
    assert derive_response.status_code == 201, derive_response.text
    derived_note = derive_response.json()["note"]
    note_id = derived_note["id"]

    drift_response = client.patch(
        f"/api/v1/notes/{note_id}",
        json={"content": "# Edited elsewhere"},
    )
    assert drift_response.status_code == 200, drift_response.text

    response = client.post(
        f"/api/v1/notes/{note_id}/studio/regenerate",
        json={
            "expected_version": int(derived_note["version"]),
            "current_markdown": "# Stale editor body",
        },
    )

    assert response.status_code == 409


def test_notes_studio_derive_rolls_back_note_when_sidecar_persistence_fails(
    client_with_notes_studio_db: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    client = client_with_notes_studio_db
    db = client.app.state.notes_studio_db
    source_note_id = _create_source_note(
        client,
        title="Physics",
        content="Velocity describes speed with direction.",
    )

    def _raise_sidecar_failure(**_kwargs):
        raise CharactersRAGDBError("sidecar write failed")

    monkeypatch.setattr(db, "create_note_studio_document", _raise_sidecar_failure)

    response = client.post(
        "/api/v1/notes/studio/derive",
        json={
            "source_note_id": source_note_id,
            "excerpt_text": "Velocity describes speed with direction.",
            "template_type": "lined",
            "handwriting_mode": "accented",
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "A database error occurred while processing your request for note studio."
    assert [note["id"] for note in db.list_notes()] == [source_note_id]


def test_notes_studio_regenerate_rolls_back_note_update_when_sidecar_upsert_fails(
    client_with_notes_studio_db: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    client = client_with_notes_studio_db
    db = client.app.state.notes_studio_db
    source_note_id = _create_source_note(
        client,
        title="Astronomy",
        content="Stars form inside dense molecular clouds.",
    )

    derive_response = client.post(
        "/api/v1/notes/studio/derive",
        json={
            "source_note_id": source_note_id,
            "excerpt_text": "Stars form inside dense molecular clouds.",
            "template_type": "lined",
            "handwriting_mode": "accented",
        },
    )
    assert derive_response.status_code == 201, derive_response.text
    note_id = derive_response.json()["note"]["id"]

    draft_markdown = (
        "# Astronomy Refined Study Notes\n\n"
        "## Key Questions\n\n"
        "* Where do stars form?\n"
        "* What is dense inside the cloud?\n\n"
        "## Notes\n\n"
        "Stars form inside dense molecular clouds.\n"
        "Gravity compresses the gas over time.\n\n"
        "## Summary\n\n"
        "Dense clouds can collapse into new stars."
    )
    drift_response = client.patch(
        f"/api/v1/notes/{note_id}",
        json={"content": draft_markdown},
    )
    assert drift_response.status_code == 200, drift_response.text

    def _raise_sidecar_failure(**_kwargs):
        raise CharactersRAGDBError("sidecar upsert failed")

    monkeypatch.setattr(db, "upsert_note_studio_document", _raise_sidecar_failure)

    regenerate_response = client.post(
        f"/api/v1/notes/{note_id}/studio/regenerate",
        json={"expected_version": int(drift_response.json()["version"])},
    )
    assert regenerate_response.status_code == 500
    assert regenerate_response.json()["detail"] == "A database error occurred while processing your request for note studio."

    note_after_failure = db.get_note_by_id(note_id)
    assert note_after_failure is not None
    assert note_after_failure["title"] == "Astronomy Study Notes"
    assert note_after_failure["content"] == draft_markdown


def _seed_regeneration_note(db: CharactersRAGDB) -> tuple[dict[str, Any], dict[str, Any]]:
    original_markdown = "# Original study notes\n\n## Notes\n\nOriginal observation."
    note_id = db.add_note(title="Original study notes", content=original_markdown)
    assert note_id is not None
    # Seed the sidecar directly; derive has a separate transaction owner.
    before_studio = db.create_note_studio_document(
        note_id=note_id,
        payload_json={"sections": [
            {"id": "notes-1", "kind": "notes", "title": "Notes", "content": "Original observation."},
        ]},
        template_type="lined",
        handwriting_mode="off",
        companion_content_hash=stable_content_hash(original_markdown),
        render_version=1,
    )
    before_note = db.get_note_by_id(note_id)
    assert before_note is not None
    return before_note, before_studio


@pytest.mark.parametrize(
    "client_with_notes_studio_db",
    ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)],
    indirect=True,
)
@pytest.mark.parametrize("discard_checkout", [False, True], ids=["normal-commit", "cleanup-failure"])
def test_local_regeneration_settles_note_and_studio_together(
    client_with_notes_studio_db: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    discard_checkout: bool,
) -> None:
    client = client_with_notes_studio_db
    db: CharactersRAGDB = client.app.state.notes_studio_db
    before_note, before_studio = _seed_regeneration_note(db)
    note_id = before_note["id"]

    markdown = "# Revised study notes\n\n## Notes\n\nRevised observation."
    url = f"/api/v1/notes/{note_id}/studio/regenerate"
    body = {"expected_version": before_note["version"], "current_markdown": markdown}
    upsert = db.upsert_note_studio_document
    pending = {}

    def fail_after_studio_write(**fields):
        pending["studio"] = upsert(**fields)
        pending["note"] = db.get_note_by_id(note_id)
        raise CharactersRAGDBError("injected failure after writing the Studio document")

    with monkeypatch.context() as patch:
        patch.setattr(db, "upsert_note_studio_document", fail_after_studio_write)
        failed = client.post(url, json=body)

    assert failed.status_code == 500, failed.text
    assert failed.json()["detail"] == "A database error occurred while processing your request for note studio."
    assert pending["note"]["title"] == "Revised study notes"
    assert pending["note"]["content"] == markdown
    assert pending["note"]["version"] == before_note["version"] + 1
    assert pending["studio"]["version"] == before_studio["version"] + 1
    assert pending["studio"]["note_revision"] == pending["note"]["version"]
    assert pending["studio"]["companion_content_hash"] == stable_content_hash(markdown)
    assert db.get_note_by_id(note_id) == before_note
    assert db.get_note_studio_document(note_id) == before_studio

    manager_type = BackendManagedTransaction if db.backend_type == BackendType.POSTGRESQL else TransactionContextManager
    finish = manager_type._finish_publication
    discarded = []

    def discard_after_commit(manager, *, discard=False):
        admission = manager._publication_admission
        if admission.native_outcome == "committed":
            discarded.append(admission.connection)
            discard = True
        return finish(manager, discard=discard)

    with monkeypatch.context() as patch:
        if discard_checkout:
            patch.setattr(manager_type, "_finish_publication", discard_after_commit)
        retried = client.post(url, json=body)

    assert len(discarded) == int(discard_checkout)
    assert retried.status_code == 200, retried.text
    response = retried.json()
    assert response["is_stale"] is False
    committed_note = db.get_note_by_id(note_id)
    committed_studio = db.get_note_studio_document(note_id)
    assert committed_note is not None and committed_studio is not None
    assert committed_note["title"] == "Revised study notes"
    assert committed_note["content"] == markdown
    assert committed_note["version"] == response["note"]["version"] == before_note["version"] + 1
    assert committed_studio["version"] == before_studio["version"] + 1
    assert committed_studio["note_revision"] == committed_note["version"]
    assert committed_studio["companion_content_hash"] == response["studio_document"]["companion_content_hash"]
    assert committed_studio["companion_content_hash"] == stable_content_hash(committed_note["content"])
    assert committed_studio["payload_json"]["sections"][0]["content"] == "Revised observation."


@pytest.mark.postgres
@pytest.mark.parametrize("client_with_notes_studio_db", ["postgres"], indirect=True)
def test_local_regeneration_preserves_concurrent_diagram(client_with_notes_studio_db: TestClient) -> None:
    client = client_with_notes_studio_db
    db: CharactersRAGDB = client.app.state.notes_studio_db
    note, _ = _seed_regeneration_note(db)
    note_id = note["id"]
    dataset_id = "studio-regeneration-test"
    db.moodboard_sync_store.bind_local_studio_graph_to_dataset(
        owner_user_id=db.client_id, target_dataset_id=dataset_id,
    )
    studio = db.get_note_studio_document(note_id)
    assert studio is not None and studio["dataset_id"] == dataset_id
    diagram = "graph TD; A-->B"
    manifest = {
        "diagram_type": "flowchart",
        "source_section_ids": ["notes-1"],
        "source_graph": studio["payload_json"]["sections"],
        "diagram": diagram,
        "format": "mermaid",
        "status": "ready",
        "render_hash": diagram_render_hash(
            diagram_type="flowchart", context="Notes\nOriginal observation.", diagram=diagram,
        ),
    }
    with ThreadPoolExecutor(max_workers=1) as executor:
        with db.transaction() as conn:
            writer_pid = conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
            updated = db.update_note_studio_diagram_manifest(
                note_id=note_id,
                diagram_manifest_json=manifest,
                expected_companion_content_hash=studio["companion_content_hash"],
                expected_last_modified=studio["last_modified"],
                conn=conn,
            )
            pending = executor.submit(
                client.post,
                f"/api/v1/notes/{note_id}/studio/regenerate",
                json={
                    "expected_version": note["version"],
                    "current_markdown": "# Revised study notes\n\n## Notes\n\nOriginal observation.",
                },
            )
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and not pending.done():
                with db.backend.transaction() as observer:
                    blocked = observer.execute(
                        "SELECT EXISTS(SELECT 1 FROM pg_stat_activity "
                        "WHERE datname=current_database() AND pid<>pg_backend_pid() "
                        "AND %s=ANY(pg_blocking_pids(pid))) AS waiting",
                        (writer_pid,),
                    ).fetchone()["waiting"]
                if blocked:
                    break
                time.sleep(0.02)
            else:
                pytest.fail("Regeneration did not wait for the in-flight diagram write")
        response = pending.result(timeout=15)

    assert response.status_code == 200, response.text
    assert response.json()["studio_document"]["diagram_manifest_json"]["diagram"] == diagram
    saved = db.get_note_studio_document(note_id)
    assert saved is not None
    assert saved["dataset_id"] == dataset_id
    assert saved["diagram_manifest_json"] == updated["diagram_manifest_json"]
    assert saved["note_revision"] == note["version"] + 1
    assert saved["canonical_revision"] == updated["canonical_revision"] + 1


def test_notes_studio_diagram_manifest_round_trip(client_with_notes_studio_db: TestClient):
    client = client_with_notes_studio_db
    source_note_id = _create_source_note(
        client,
        title="History",
        content="The printing press accelerated the spread of written knowledge across Europe.",
    )

    derive_response = client.post(
        "/api/v1/notes/studio/derive",
        json={
            "source_note_id": source_note_id,
            "excerpt_text": "The printing press accelerated the spread of written knowledge across Europe.",
            "template_type": "lined",
            "handwriting_mode": "off",
        },
    )
    assert derive_response.status_code == 201, derive_response.text
    payload = derive_response.json()
    note_id = payload["note"]["id"]
    sections = payload["studio_document"]["payload_json"]["sections"]

    diagram_response = client.post(
        f"/api/v1/notes/{note_id}/studio/diagrams",
        json={
            "diagram_type": "flowchart",
            "source_section_ids": [sections[0]["id"], sections[1]["id"]],
        },
    )
    assert diagram_response.status_code == 200, diagram_response.text
    manifest = diagram_response.json()["studio_document"]["diagram_manifest_json"]

    assert manifest["diagram_type"] == "flowchart"
    assert manifest["source_section_ids"] == [sections[0]["id"], sections[1]["id"]]
    assert manifest["source_graph"]
    assert manifest["cached_svg"].startswith("<svg")
    assert manifest["render_hash"].startswith("sha256:")
    assert manifest["generation_status"] == "ready"


@pytest.mark.parametrize("excerpt_text", ["   ", "Excerpt missing from source"])
def test_notes_studio_rejects_invalid_excerpt_requests(
    client_with_notes_studio_db: TestClient,
    excerpt_text: str,
):
    client = client_with_notes_studio_db
    source_note_id = _create_source_note(
        client,
        title="Source",
        content="Useful content for excerpt validation.",
    )

    response = client.post(
        "/api/v1/notes/studio/derive",
        json={
            "source_note_id": source_note_id,
            "excerpt_text": excerpt_text,
            "template_type": "lined",
            "handwriting_mode": "accented",
        },
    )

    assert response.status_code == 400


def test_notes_studio_derive_rejects_oversized_provider_override(
    client_with_notes_studio_db: TestClient,
):
    client = client_with_notes_studio_db
    source_note_id = _create_source_note(
        client,
        title="Source",
        content="Useful content for provider validation.",
    )

    response = client.post(
        "/api/v1/notes/studio/derive",
        json={
            "source_note_id": source_note_id,
            "excerpt_text": "Useful content for provider validation.",
            "template_type": "lined",
            "handwriting_mode": "accented",
            "provider": "p" * 101,
        },
    )

    assert response.status_code == 422


def _derive_for_edit(client):
    excerpt = "First observation"
    source_id = _create_source_note(client, title="Experiment", content=excerpt)
    derived = client.post("/api/v1/notes/studio/derive", json={"source_note_id": source_id, "excerpt_text": excerpt})
    assert derived.status_code == 201, derived.text  # nosec B101 - pytest assertion
    return derived.json()["note"]


@_NATIVE
def test_regenerate_preserves_intro_and_literal_heading_lines(client_with_notes_studio_db):
    client = client_with_notes_studio_db
    note = _derive_for_edit(client)
    url = f"/api/v1/notes/{note['id']}/studio"
    intro = "Introductory prose.  \nSecond line with a hard break above."
    code = (
        "    ## indented example\n\n````md\n# one\n## two  \n```\n## still inside\n````\n\n~~~rst\n## also literal\n~~~"
    )
    response = client.post(
        f"{url}/regenerate",
        json={
            "expected_version": note["version"],
            "current_markdown": f"# Field notes\n\n{intro}\n\n## Results\n\n{code}\n\n## Summary\n\nSaved",
        },
    )
    assert response.status_code == 200, response.text  # nosec B101 - pytest assertion
    state = client.get(url).json()
    sections = state["studio_document"]["payload_json"]["sections"]
    assert [(s["title"], s["content"]) for s in sections] == [  # nosec B101 - pytest assertion
        ("Introduction", intro),
        ("Results", code),
        ("Summary", "Saved"),
    ]
    assert (  # nosec B101 - pytest assertion
        state["note"]["content"]
        == f"# Field notes\n\n## Introduction\n\n{intro}\n\n## Results\n\n{code}\n\n## Summary\n\nSaved"
    )
    assert state["is_stale"] is False  # nosec B101 - pytest assertion


@_NATIVE
@pytest.mark.parametrize("bullet", ["-", "*", "+"])
def test_list_item_fences_keep_section_and_cue_boundaries(client_with_notes_studio_db, bullet):
    client = client_with_notes_studio_db
    note = _derive_for_edit(client)
    url = f"/api/v1/notes/{note['id']}/studio"
    cue_code = "~~~text\n  ## cue example\n  - literal bullet\n  ~~~"
    notes = (
        f"Examples\n\n{bullet} ```md\n  ## note example\n  ```"
        f"\n\n  {bullet} ~~~text\n    ## indented example\n    ~~~\n\nAfter the list."
    )
    suffix = f"\n\n## Notes\n\n{notes}\n\n## Summary\n\nKeep this section."
    authored = f"# Study\n\n## Key Questions\n\n- Before\n{bullet} {cue_code}\n* After{suffix}"
    canonical = f"# Study\n\n## Key Questions\n\n- Before\n- {cue_code}\n- After{suffix}"
    for edit in ({"current_markdown": authored}, {}):
        response = client.post(f"{url}/regenerate", json={"expected_version": note["version"], **edit})
        assert response.status_code == 200, response.text  # nosec B101 - pytest assertion
        saved = client.get(url).json()
        sections = saved["studio_document"]["payload_json"]["sections"]
        assert [section["id"] for section in sections] == ["cue-1", "notes-1", "summary-1"]  # nosec B101 - pytest assertion
        assert sections[0]["items"] == ["Before", cue_code, "After"]  # nosec B101 - pytest assertion
        assert sections[1]["content"] == notes  # nosec B101 - pytest assertion
        note = saved["note"]
        assert note["content"] == canonical  # nosec B101 - pytest assertion


@_NATIVE
def test_inserted_preamble_keeps_an_existing_introduction_and_its_diagram(client_with_notes_studio_db):
    client = client_with_notes_studio_db
    note = _derive_for_edit(client)
    url = f"/api/v1/notes/{note['id']}/studio"
    authored = "## Introduction\n\nOriginal source.\n\n## Introduction 2\n\nOther authored section."
    original = client.post(
        f"{url}/regenerate",
        json={
            "expected_version": note["version"],
            "current_markdown": f"# Study\n\n{authored}",
        },
    )
    assert original.status_code == 200, original.text  # nosec B101 - pytest assertion
    before = original.json()
    sections = before["studio_document"]["payload_json"]["sections"]
    ready = client.post(f"{url}/diagrams", json={"source_section_ids": [sections[0]["id"]]})
    assert ready.status_code == 200, ready.text  # nosec B101 - pytest assertion
    manifest = ready.json()["studio_document"]["diagram_manifest_json"]
    version = before["note"]["version"]
    for editor in ({"current_markdown": f"# Study\n\nNew editor preamble.\n\n{authored}"}, {}):
        response = client.post(f"{url}/regenerate", json={"expected_version": version, **editor})
        assert response.status_code == 200, response.text  # nosec B101 - pytest assertion
        saved = client.get(url).json()
        version = saved["note"]["version"]
        rebuilt = saved["studio_document"]["payload_json"]["sections"]
        assert rebuilt[1:] == sections  # nosec B101 - pytest assertion
        assert (rebuilt[0]["title"], rebuilt[0]["content"]) == ("Introduction 3", "New editor preamble.")  # nosec B101 - pytest assertion
        assert saved["studio_document"]["diagram_manifest_json"] == manifest  # nosec B101 - pytest assertion


@_NATIVE
@pytest.mark.parametrize("changed_source", [False, True], ids=["unrelated-edit", "diagram-source-edited"])
def test_regenerate_reconciles_diagram_committed_after_initial_read(
    client_with_notes_studio_db, monkeypatch, changed_source
):
    client = client_with_notes_studio_db
    note = _derive_for_edit(client)
    url = f"/api/v1/notes/{note['id']}/studio"
    read = Event()
    resume = Event()
    rebuild = NotesStudioService._rebuild_studio_markdown

    def pause_after_read(**kwargs):
        result = rebuild(**kwargs)
        read.set()
        assert resume.wait(15)  # nosec B101 - pytest assertion
        return result

    monkeypatch.setattr(NotesStudioService, "_rebuild_studio_markdown", staticmethod(pause_after_read))
    markdown = (
        note["content"].replace("First observation", "New observation", 1)
        if changed_source
        else note["content"] + " (more detail)"
    )
    with TestClient(client.app) as second, ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(
            second.post, f"{url}/regenerate", json={"expected_version": note["version"], "current_markdown": markdown}
        )
        try:
            assert read.wait(15)  # nosec B101 - pytest assertion
            generated = client.post(f"{url}/diagrams", json={"source_section_ids": ["notes-1"]})
            assert generated.status_code == 200, generated.text  # nosec B101 - pytest assertion
        finally:
            resume.set()
        edited = pending.result(timeout=15)
    assert edited.status_code == 200, edited.text  # nosec B101 - pytest assertion
    state = client.get(url).json()
    assert state["note"]["content"] == markdown  # nosec B101 - pytest assertion
    expected = None if changed_source else generated.json()["studio_document"]["diagram_manifest_json"]
    assert state["studio_document"]["diagram_manifest_json"] == expected  # nosec B101 - pytest assertion
    assert state["is_stale"] is False  # nosec B101 - pytest assertion


@_NATIVE
@pytest.mark.parametrize("edit", ["first-regeneration", "regenerate", "ordinary-save", "second-diagram"])
def test_late_provider_cannot_publish_over_a_new_revision(client_with_notes_studio_db, monkeypatch, edit):
    client = client_with_notes_studio_db
    note = _derive_for_edit(client)
    url = f"/api/v1/notes/{note['id']}/studio"
    entered = Event()
    resume = Event()
    db = client.app.state.notes_studio_db
    now = db.ctx.utc_now_iso()
    monkeypatch.setattr(db.ctx, "utc_now_iso", lambda: now)
    # Establish a real predecessor at the same stored millisecond as both competitors.
    if edit != "first-regeneration":
        assert client.post(f"{url}/diagrams", json={}).status_code == 200  # nosec B101 - pytest assertion

    async def slow_diagram(_request, _context):
        assert not db.get_connection().in_transaction  # nosec B101 - pytest assertion
        entered.set()
        assert await asyncio.to_thread(resume.wait, 15)  # nosec B101 - pytest assertion
        return {"diagram": "graph TD; late-->diagram", "format": "mermaid"}

    client.app.state.diagram_adapter = slow_diagram
    with TestClient(client.app) as second, ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(second.post, f"{url}/diagrams", json={})
        try:
            assert entered.wait(15)  # nosec B101 - pytest assertion
            if edit in {"first-regeneration", "regenerate"}:
                newer = client.post(
                    f"{url}/regenerate",
                    json={"expected_version": note["version"], "current_markdown": "# New\n\n## Notes\n\nNew text"},
                )
            elif edit == "ordinary-save":
                newer = client.patch(f"/api/v1/notes/{note['id']}", json={"content": "New author text"})
            else:
                client.app.state.diagram_adapter = _test_diagram_adapter
                newer = client.post(f"{url}/diagrams", json={"diagram_type": "sequence"})
            assert newer.status_code == 200, newer.text  # nosec B101 - pytest assertion
            before = client.get(url).json()
        finally:
            resume.set()
        late = pending.result(timeout=15)
    assert late.status_code == 409, late.text  # nosec B101 - pytest assertion
    assert client.get(url).json() == before  # nosec B101 - pytest assertion
    assert before["is_stale"] == (edit == "ordinary-save")  # nosec B101 - pytest assertion


@_NATIVE
def test_real_diagram_adapter_preserves_last_good_manifest_on_provider_failure(
    client_with_notes_studio_db, monkeypatch
):
    client = client_with_notes_studio_db
    note = _derive_for_edit(client)
    url = f"/api/v1/notes/{note['id']}/studio"
    client.app.state.diagram_adapter = generation.run_diagram_generate_adapter
    chat = AsyncMock(
        side_effect=[
            {"choices": [{"message": {"content": "graph TD; first-->valid"}}]},
            {"choices": [{"message": {"content": "```mermaid\n  \n```"}}]},
            RuntimeError("unavailable"),
        ]
    )
    monkeypatch.setattr(generation, "perform_chat_api_call_async", chat)
    local = client.post(f"{url}/diagrams", json={})
    assert local.status_code == 200, local.text  # nosec B101 - pytest assertion
    manifest = local.json()["studio_document"]["diagram_manifest_json"]
    assert manifest["status"] == "ready" and manifest["diagram"].strip()  # nosec B101 - pytest assertion
    chat.assert_not_awaited()
    provider = {"provider": "openai", "model": "test-local"}
    accepted = client.post(f"{url}/diagrams", json=provider)
    assert accepted.status_code == 200, accepted.text  # nosec B101 - pytest assertion
    good = client.get(url).json()
    assert good["studio_document"]["diagram_manifest_json"]["diagram"] == "graph TD; first-->valid"  # nosec B101 - pytest assertion
    for _ in range(2):
        failed = client.post(f"{url}/diagrams", json=provider)
        assert failed.status_code == 400, failed.text  # nosec B101 - pytest assertion
        assert client.get(url).json() == good  # nosec B101 - pytest assertion


@_NATIVE
def test_code_first_cue_items_survive_two_persisted_regenerations(client_with_notes_studio_db):
    client = client_with_notes_studio_db
    items = ["A question", "````md\n## fenced heading\n- literal bullet\n````", "    ## indented code", "A final question"]

    async def generate(request, context):
        result = await _test_generation_adapter(request, context)
        result["payload"]["sections"][0]["items"] = items
        return result

    client.app.state.generation_adapter = generate
    note = _derive_for_edit(client)
    url = f"/api/v1/notes/{note['id']}/studio"
    for _ in range(2):
        response = client.post(f"{url}/regenerate", json={"expected_version": note["version"]})
        assert response.status_code == 200, response.text  # nosec B101 - pytest assertion
        state = client.get(url).json()
        sections = state["studio_document"]["payload_json"]["sections"]
        assert [section["id"] for section in sections] == ["cue-1", "notes-1", "summary-1"]  # nosec B101 - pytest assertion
        assert sections[0]["items"] == items  # nosec B101 - pytest assertion
        note = state["note"]


@_NATIVE
@pytest.mark.parametrize("diagram_source", ["custom-cue", "notes-1"])
def test_renaming_a_custom_cue_keeps_its_identity_and_validates_the_diagram_title(
    client_with_notes_studio_db, diagram_source
):
    client = client_with_notes_studio_db
    original = {"id": "custom-cue", "kind": "cue", "title": "Field prompts", "items": ["Which finding matters?"]}

    async def generate(request, context):
        result = await _test_generation_adapter(request, context)
        result["payload"]["sections"][0] = original
        return result

    client.app.state.generation_adapter = generate
    note = _derive_for_edit(client)
    url = f"/api/v1/notes/{note['id']}/studio"
    accepted = client.post(f"{url}/diagrams", json={"source_section_ids": [diagram_source]})
    assert accepted.status_code == 200, accepted.text  # nosec B101 - pytest assertion
    manifest = accepted.json()["studio_document"]["diagram_manifest_json"]
    edited = note["content"].replace("## Field prompts", "Added preamble.\n\n## Observations to revisit")
    response = client.post(f"{url}/regenerate", json={"expected_version": note["version"], "current_markdown": edited})
    assert response.status_code == 200, response.text  # nosec B101 - pytest assertion
    saved = client.get(url).json()["studio_document"]
    assert saved["payload_json"]["sections"][1] == {**original, "title": "Observations to revisit"}  # nosec B101 - pytest assertion
    assert saved["diagram_manifest_json"] == (None if diagram_source == "custom-cue" else manifest)  # nosec B101 - pytest assertion


@_NATIVE
def test_diagram_request_checks_the_complete_padded_source_id_length(client_with_notes_studio_db):
    client = client_with_notes_studio_db
    note = _derive_for_edit(client)
    url = f"/api/v1/notes/{note['id']}/studio"
    at_limit = "notes-1".rjust(128)
    accepted = client.post(f"{url}/diagrams", json={"source_section_ids": [at_limit]})
    assert accepted.status_code == 200, accepted.text  # nosec B101 - pytest assertion
    before = client.get(url).json()
    assert before["studio_document"]["diagram_manifest_json"]["source_section_ids"] == ["notes-1"]  # nosec B101 - pytest assertion
    too_long = client.post(f"{url}/diagrams", json={"source_section_ids": [at_limit + " "]})
    assert too_long.status_code == 422, too_long.text  # nosec B101 - pytest assertion
    assert client.get(url).json() == before  # nosec B101 - pytest assertion


@_NATIVE
@pytest.mark.parametrize("padding", ["  ", "\n  "], ids=["spaces", "outer-line-breaks"])
def test_unrelated_edit_retains_exact_padded_graph_and_selected_edit_invalidates_it(
    client_with_notes_studio_db, padding
):
    client = client_with_notes_studio_db
    content = padding + "Exact source text" + padding[::-1]
    selected = {"id": "notes-1", "kind": "notes", "title": "  Field notes  ", "content": content}

    async def generate(request, context):
        result = await _test_generation_adapter(request, context)
        result["payload"]["sections"][1] = selected
        return result

    client.app.state.generation_adapter = generate
    note = _derive_for_edit(client)
    url = f"/api/v1/notes/{note['id']}/studio"
    accepted = client.post(f"{url}/diagrams", json={"source_section_ids": [selected["id"]]})
    assert accepted.status_code == 200, accepted.text  # nosec B101 - pytest assertion
    manifest = accepted.json()["studio_document"]["diagram_manifest_json"]
    assert manifest["source_graph"] == [selected]  # nosec B101 - pytest assertion
    unchanged = note["content"] + "\nNew summary line."
    edits = [(unchanged, manifest), (unchanged.replace(content, "Exact source text"), None)]
    for markdown, expected in edits:
        response = client.post(f"{url}/regenerate", json={"expected_version": note["version"], "current_markdown": markdown})
        assert response.status_code == 200, response.text  # nosec B101 - pytest assertion
        state = client.get(url).json()
        assert state["studio_document"]["diagram_manifest_json"] == expected  # nosec B101 - pytest assertion
        note = state["note"]
