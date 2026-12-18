from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints import flashcards as flashcards_endpoints
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.StudyPacks.source_resolver import StudySourceResolver

pytestmark = pytest.mark.integration


@pytest.fixture
def db(tmp_path):
    chacha = CharactersRAGDB(str(tmp_path / "study-pack-endpoints.db"), client_id="study-pack-endpoints-tests")
    chacha.workspace_store.upsert_workspace("ws-1", "Workspace 1")
    try:
        yield chacha
    finally:
        chacha.close_connection()


@pytest.fixture
def jobs_db_path(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "study-pack-jobs.db"
    monkeypatch.setenv("JOBS_DB_PATH", str(path))
    return path


@pytest.fixture
def client(db: CharactersRAGDB, jobs_db_path: Path):
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(flashcards_endpoints.router, prefix="/api/v1")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db

    async def _override_user() -> User:
        return User(id=1, username="tester", email="t@example.com", is_active=True, roles=["admin"], is_admin=True)

    async def _override_principal() -> AuthPrincipal:
        return AuthPrincipal(kind="user", user_id=1, roles=["admin"], permissions=["*"], is_admin=True)

    app.dependency_overrides[get_request_user] = _override_user
    app.dependency_overrides[get_auth_principal] = _override_principal
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()


def _jobs_manager(jobs_db_path: Path) -> JobManager:
    return JobManager(db_path=jobs_db_path)


def _complete_job(jm: JobManager, job_id: int) -> dict[str, object]:
    acquired = jm.acquire_next_job(domain="study_packs", queue="default", lease_seconds=30, worker_id="study-pack-test")
    assert acquired is not None  # nosec B101
    assert int(acquired["id"]) == job_id  # nosec B101
    return acquired


def _seed_pack(db: CharactersRAGDB, *, title: str = "Networks 101") -> tuple[int, int]:
    deck_id = db.flashcard_store.add_deck(f"{title} Deck", workspace_id="ws-1")
    pack_id = db.flashcard_store.create_study_pack(
        title=title,
        workspace_id="ws-1",
        deck_id=deck_id,
        source_bundle_json={
            "items": [
                {
                    "source_type": "note",
                    "source_id": "note-1",
                    "label": "Seed note",
                    "locator": {"note_id": "note-1"},
                }
            ]
        },
        generation_options_json={"deck_mode": "new"},
    )
    return pack_id, deck_id


def test_create_study_pack_job_enqueues_user_scoped_job(
    client: TestClient,
    jobs_db_path: Path,
):
    response = client.post(
        "/api/v1/flashcards/study-packs/jobs",
        json={
            "title": "Biology",
            "workspace_id": "ws-1",
            "source_items": [{"source_type": "note", "source_id": "note-1"}],
        },
    )

    assert response.status_code == 202  # nosec B101
    body = response.json()
    assert body["job"]["status"] in {"queued", "running"}  # nosec B101

    job = _jobs_manager(jobs_db_path).get_job(int(body["job"]["id"]))

    assert job is not None  # nosec B101
    assert job["domain"] == "study_packs"  # nosec B101
    assert job["job_type"] == "study_pack_generate"  # nosec B101
    assert str(job["owner_user_id"]) == "1"  # nosec B101
    assert job["payload"]["title"] == "Biology"  # nosec B101


def test_get_study_pack_job_status_returns_completed_pack_result(
    client: TestClient,
    db: CharactersRAGDB,
    jobs_db_path: Path,
):
    pack_id, deck_id = _seed_pack(db, title="TCP Fundamentals")
    jm = _jobs_manager(jobs_db_path)
    job = jm.create_job(
        domain="study_packs",
        queue="default",
        job_type="study_pack_generate",
        payload={
            "title": "TCP Fundamentals",
            "workspace_id": "ws-1",
            "source_items": [{"source_type": "note", "source_id": "note-1"}],
        },
        owner_user_id="1",
        priority=5,
        max_retries=2,
    )
    acquired = _complete_job(jm, int(job["id"]))
    jm.complete_job(
        int(job["id"]),
        result={"pack_id": pack_id, "deck_id": deck_id},
        worker_id="study-pack-test",
        lease_id=str(acquired["lease_id"]),
    )

    response = client.get(f"/api/v1/flashcards/study-packs/jobs/{job['id']}")

    assert response.status_code == 200  # nosec B101
    body = response.json()
    assert body["job"]["status"] == "completed"  # nosec B101
    assert int(body["study_pack"]["id"]) == pack_id  # nosec B101
    assert int(body["study_pack"]["deck_id"]) == deck_id  # nosec B101


def test_get_study_pack_detail_returns_persisted_pack(
    client: TestClient,
    db: CharactersRAGDB,
):
    pack_id, deck_id = _seed_pack(db, title="Routing Basics")

    response = client.get(f"/api/v1/flashcards/study-packs/{pack_id}")

    assert response.status_code == 200  # nosec B101
    body = response.json()
    assert int(body["id"]) == pack_id  # nosec B101
    assert int(body["deck_id"]) == deck_id  # nosec B101
    assert body["title"] == "Routing Basics"  # nosec B101


def test_browse_study_pack_deck_cards_pages_live_chapter_sets(client: TestClient, db: CharactersRAGDB):
    _, deck_id = _seed_pack(db)
    original_revision = "a" * 64
    edited_revision = "b" * 64
    chapter_cards = []
    for front, chapter_title, revision in (
        ("First card", "Chapter 1", original_revision),
        ("Second card", "Chapter 1", original_revision),
        ("Deleted card", "Chapter 1", original_revision),
        ("Intro card", "Introduction", edited_revision),
    ):
        uuid = db.flashcard_store.add_flashcard({"deck_id": deck_id, "front": front, "back": "Answer"})
        chapter_cards.append(uuid)
        db.flashcard_store.add_flashcard_citations(uuid, [{
            "source_type": "media",
            "source_id": "7",
            "locator": {"study_pack_chapter": {
                "section_index": 0,
                "section_revision": revision,
                "title": chapter_title,
                "source_title": "Book",
            }},
        }])
    db.flashcard_store.soft_delete_flashcard(chapter_cards[2], expected_version=1)
    other_device = CharactersRAGDB(db.db_path, client_id="another-device")
    try:
        other_device.flashcard_store.update_flashcard(chapter_cards[0], {"front": "First card edited"})
    finally:
        other_device.close_connection()
    db.flashcard_store.add_flashcard({"deck_id": deck_id, "front": "Uncategorized card", "back": "Answer"})
    db.flashcard_store.add_flashcard({"deck_id": db.flashcard_store.add_deck("Other deck"), "front": "Other card", "back": "Answer"})

    path = f"/api/v1/flashcards/study-packs/decks/{deck_id}/cards"
    response = client.get(path)
    assert response.status_code == 200  # nosec B101
    body = response.json()
    assert body["all_cards_count"] == body["total"] == 4  # nosec B101
    assert [card["front"] for card in body["items"]] == [  # nosec B101
        "First card edited", "Second card", "Intro card", "Uncategorized card",
    ]
    first_chapter_id = f"7:0:{original_revision}"
    assert [(c["id"], c["title"], c["card_count"]) for c in body["chapters"]] == [  # nosec B101
        (first_chapter_id, "Chapter 1", 2),
        (f"7:0:{edited_revision}", "Introduction", 1),
    ]

    response = client.get(path, params={"chapter_id": first_chapter_id, "limit": 1, "offset": 1})
    assert response.status_code == 200  # nosec B101
    body = response.json()
    assert (body["count"], body["total"], body["all_cards_count"]) == (1, 2, 4)  # nosec B101
    assert [card["front"] for card in body["items"]] == ["Second card"]  # nosec B101
    assert client.get("/api/v1/flashcards/study-packs/decks/9999/cards").status_code == 404  # nosec B101


def test_regenerate_study_pack_job_uses_stored_source_bundle(
    client: TestClient,
    db: CharactersRAGDB,
    jobs_db_path: Path,
):
    pack_id, _deck_id = _seed_pack(db, title="OSI Model")

    response = client.post(f"/api/v1/flashcards/study-packs/{pack_id}/regenerate")

    assert response.status_code == 202  # nosec B101
    body = response.json()
    assert body["job"]["status"] in {"queued", "running"}  # nosec B101

    job = _jobs_manager(jobs_db_path).get_job(int(body["job"]["id"]))

    assert job is not None  # nosec B101
    assert int(job["payload"]["regenerate_from_pack_id"]) == pack_id  # nosec B101
    assert int(job["payload"]["expected_version"]) == 1  # nosec B101
    assert job["payload"]["title"] == "OSI Model"  # nosec B101
    assert job["payload"]["source_items"] == [  # nosec B101
        {
            "source_type": "note",
            "source_id": "note-1",
            "label": "Seed note",
            "locator": {"note_id": "note-1"},
        }
    ]


def test_regenerate_study_pack_returns_400_when_job_payload_is_too_large(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("JOBS_MAX_JSON_BYTES", "64")
    deck_id = db.flashcard_store.add_deck("Oversized Deck", workspace_id="ws-1")
    pack_id = db.flashcard_store.create_study_pack(
        title="Oversized",
        workspace_id="ws-1",
        deck_id=deck_id,
        source_bundle_json={
            "items": [
                {
                    "source_type": "note",
                    "source_id": "note-large",
                    "label": "Large note",
                    "locator": {"note_id": "note-large"},
                    "evidence_text": "x" * 200,
                }
            ]
        },
        generation_options_json={"deck_mode": "new"},
    )

    response = client.post(f"/api/v1/flashcards/study-packs/{pack_id}/regenerate")

    assert response.status_code == 400  # nosec B101
    assert "too large" in response.json()["detail"]  # nosec B101


@pytest.mark.parametrize(
    ("error_code", "expected"),
    [
        (None, "Study pack generation failed."),
        ("study_pack_sections_changed", "The saved source changed. Review its sections again before creating a Study Pack."),
    ],
)
def test_failed_study_pack_jobs_return_diagnostics_without_partial_pack(
    client: TestClient,
    jobs_db_path: Path,
    error_code: str | None,
    expected: str,
):
    jm = _jobs_manager(jobs_db_path)
    job = jm.create_job(
        domain="study_packs",
        queue="default",
        job_type="study_pack_generate",
        payload={
            "title": "Failure Case",
            "workspace_id": "ws-1",
            "source_items": [{"source_type": "note", "source_id": "note-1"}],
        },
        owner_user_id="1",
        priority=5,
        max_retries=2,
    )
    acquired = _complete_job(jm, int(job["id"]))
    jm.fail_job(
        int(job["id"]),
        error="llm exploded",
        error_code=error_code,
        retryable=False,
        worker_id="study-pack-test",
        lease_id=str(acquired["lease_id"]),
    )

    response = client.get(f"/api/v1/flashcards/study-packs/jobs/{job['id']}")

    assert response.status_code == 200  # nosec B101
    body = response.json()
    assert body["job"]["status"] == "failed"  # nosec B101
    assert body["error"] == expected  # nosec B101
    assert body["study_pack"] is None  # nosec B101


@pytest.mark.parametrize("backend", ["sqlite", "postgresql"])
@pytest.mark.parametrize("lookup", ["detail", "list"])
@pytest.mark.parametrize(("error_code", "public_error"), [
    ("worker_exception", "Study pack generation failed."),
    (
        "study_pack_invalid_citations",
        "The generated cards could not be verified against their sources. No Study Pack was saved.",
    ),
])
def test_quarantined_study_pack_job_is_a_public_terminal_failure(
    client: TestClient,
    jobs_db_path: Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    lookup: str,
    error_code: str,
    public_error: str,
):
    """A real quarantined job must stop polling without exposing diagnostics."""
    monkeypatch.setenv("JOBS_QUARANTINE_THRESHOLD", "1")
    if backend == "postgresql":
        pg = request.getfixturevalue("pg_temp_db")
        jm = JobManager(backend="postgres", db_url=pg["dsn"])
    else:
        jm = JobManager(db_path=jobs_db_path, backend="sqlite")
    client.app.dependency_overrides[flashcards_endpoints.get_job_manager] = lambda: jm
    job = jm.create_job(
        domain="study_packs", queue="default", job_type="study_pack_generate",
        payload={"title": "Quarantine case"}, owner_user_id="1", max_retries=3,
    )
    acquired = _complete_job(jm, int(job["id"]))
    assert jm.fail_job(
        int(job["id"]), error="private backend diagnostic", retryable=True,
        worker_id="study-pack-test", lease_id=str(acquired["lease_id"]),
        error_code=error_code,
    )
    assert jm.get_job(int(job["id"]))["status"] == "quarantined"

    suffix = f"/{job['id']}" if lookup == "detail" else ""
    response = client.get(f"/api/v1/flashcards/study-packs/jobs{suffix}")
    assert response.status_code == 200
    body = response.json()
    public_job = body["job"] if lookup == "detail" else body["jobs"][0]
    assert public_job["status"] == "failed"
    assert "private backend diagnostic" not in response.text
    if lookup == "detail":
        assert body["error"] == public_error
        assert body["study_pack"] is None
    else:
        assert body["total"] == 1


def test_admin_job_status_reads_completed_pack_from_owner_database(
    jobs_db_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    admin_db = CharactersRAGDB(str(tmp_path / "study-pack-admin.db"), client_id="study-pack-admin-tests")
    owner_db = CharactersRAGDB(str(tmp_path / "study-pack-owner.db"), client_id="study-pack-owner-tests")
    admin_db.workspace_store.upsert_workspace("ws-1", "Workspace 1")
    owner_db.workspace_store.upsert_workspace("ws-1", "Workspace 1")

    async def _override_user() -> User:
        return User(id=1, username="admin", email="admin@example.com", is_active=True, roles=["admin"], is_admin=True)

    async def _override_principal() -> AuthPrincipal:
        return AuthPrincipal(kind="user", user_id=1, roles=["admin"], permissions=["*"], is_admin=True)

    async def _owner_db_lookup(owner_user_id: int):
        assert owner_user_id == 2  # nosec B101
        return owner_db

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps.get_chacha_db_for_owner", _owner_db_lookup, raising=False)

    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(flashcards_endpoints.router, prefix="/api/v1")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: admin_db
    app.dependency_overrides[get_request_user] = _override_user
    app.dependency_overrides[get_auth_principal] = _override_principal

    try:
        pack_id, deck_id = _seed_pack(owner_db, title="Owner Networks 101")
        jm = _jobs_manager(jobs_db_path)
        job = jm.create_job(
            domain="study_packs",
            queue="default",
            job_type="study_pack_generate",
            payload={
                "title": "Owner Networks 101",
                "workspace_id": "ws-1",
                "source_items": [{"source_type": "note", "source_id": "note-1"}],
            },
            owner_user_id="2",
            priority=5,
            max_retries=2,
        )
        acquired = _complete_job(jm, int(job["id"]))
        jm.complete_job(
            int(job["id"]),
            result={"pack_id": pack_id, "deck_id": deck_id},
            worker_id="study-pack-test",
            lease_id=str(acquired["lease_id"]),
        )

        with TestClient(app) as test_client:
            response = test_client.get(f"/api/v1/flashcards/study-packs/jobs/{job['id']}")

        assert response.status_code == 200  # nosec B101
        body = response.json()
        assert body["job"]["status"] == "completed"  # nosec B101
        assert int(body["study_pack"]["id"]) == pack_id  # nosec B101
        assert int(body["study_pack"]["deck_id"]) == deck_id  # nosec B101
    finally:
        app.dependency_overrides.clear()
        admin_db.close_connection()
        owner_db.close_connection()


def test_preview_saved_media_sections_returns_titles_without_book_text(client: TestClient, tmp_path, monkeypatch):
    monkeypatch.setenv("STUDY_PACK_MAX_EVIDENCE_CHARS_PER_SOURCE", "80")
    media_db = MediaDatabase(db_path=str(tmp_path / "preview.db"), client_id="study-pack-preview")
    title = "Study guide"
    book = "# Introduction\nIntroductory material.\nChapter 1: Seedlings\n" + "Seeds germinate with water. " * 8
    media_id, _, _ = media_db.add_media_with_keywords(title=title, content=book, media_type="ebook", keywords=[])
    app = client.app
    assert isinstance(app, FastAPI)  # nosec B101

    async def media_db_with_request_scope():
        with scoped_context(user_id=1, org_ids=[4], team_ids=[7], is_admin=True, session_role="media_reader"):
            yield media_db

    original_resolve = StudySourceResolver.resolve

    def resolve_in_worker_equivalent_scope(resolver, selections):
        scope = get_scope()
        assert scope is not None and scope.user_id == 1  # nosec B101
        assert not scope.org_ids and not scope.team_ids and not scope.is_admin  # nosec B101
        assert scope.session_role == "media_reader"  # nosec B101
        return original_resolve(resolver, selections)

    app.dependency_overrides[get_media_db_for_user] = media_db_with_request_scope
    monkeypatch.setattr(StudySourceResolver, "resolve", resolve_in_worker_equivalent_scope)
    try:
        response = client.get(f"/api/v1/flashcards/study-packs/media/{media_id}/sections")
    finally:
        media_db.close_connection()

    assert response.status_code == 200  # nosec B101
    preview = response.json()
    assert [section["title"] for section in preview["sections"]] == ["Introduction", "Chapter 1: Seedlings"]  # nosec B101
    assert all(section["character_count"] > 0 for section in preview["sections"])  # nosec B101
    assert "Seeds germinate with water" not in response.text  # nosec B101
    assert len(preview["revision"]) == 64  # nosec B101
    assert preview["pass_chars"] == 80  # nosec B101


def test_preview_missing_media_sections_is_not_found(client: TestClient, tmp_path):
    media_db = MediaDatabase(db_path=str(tmp_path / "missing.db"), client_id="study-pack-missing")
    app = client.app
    assert isinstance(app, FastAPI)  # nosec B101
    app.dependency_overrides[get_media_db_for_user] = lambda: media_db
    try:
        response = client.get("/api/v1/flashcards/study-packs/media/9999/sections")
    finally:
        media_db.close_connection()

    assert response.status_code == 404  # nosec B101


def test_preview_media_sections_only_reads_the_requesting_users_media(client: TestClient, tmp_path, monkeypatch):
    monkeypatch.setenv("STUDY_PACK_MAX_EVIDENCE_CHARS_PER_SOURCE", "80")
    owner_media = MediaDatabase(db_path=str(tmp_path / "owner-media.db"), client_id="owner")
    other_media = MediaDatabase(db_path=str(tmp_path / "other-media.db"), client_id="other")
    book = "# Private Owner Chapter\n" + "Owner only text. " * 8 + "\n# Second\n" + "More text. " * 8
    owner_id, _, _ = owner_media.add_media_with_keywords(title="Owner", content=book, media_type="ebook", keywords=[])
    app = client.app
    assert isinstance(app, FastAPI)  # nosec B101
    path = f"/api/v1/flashcards/study-packs/media/{owner_id}/sections"
    try:
        app.dependency_overrides[get_media_db_for_user] = lambda: other_media
        assert client.get(path).status_code == 404  # nosec B101

        other_book = "# Other Chapter\n" + "Other text. " * 9 + "\n# Another\n" + "Other more. " * 9
        other_id, _, _ = other_media.add_media_with_keywords(
            title="Other", content=other_book, media_type="ebook", keywords=[]
        )
        assert other_id == owner_id  # nosec B101  (per-user databases reuse ids)
        response = client.get(path)
    finally:
        owner_media.close_connection()
        other_media.close_connection()

    assert response.status_code == 200  # nosec B101
    assert [section["title"] for section in response.json()["sections"]] == ["Other Chapter", "Another"]  # nosec B101
    assert "Private Owner Chapter" not in response.text  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True], ids=["two-chunks", "legacy-identity"])
async def test_regeneration_rechecks_the_original_media_selections(
    client: TestClient, db: CharactersRAGDB, jobs_db_path: Path, tmp_path, monkeypatch, legacy,
):
    """Regenerate through the API and worker, then reject the same source after deletion."""
    import json

    from tldw_Server_API.app.services import study_pack_jobs_worker as worker

    media_path = tmp_path / ("legacy-media.db" if legacy else "selected-clips.db")
    media = MediaDatabase(db_path=str(media_path), client_id="selected-clips")
    excerpts = ["Blue takes the first turn.", "Green takes the second turn."]
    content = "The whole recording has unrelated material. " + " ".join(excerpts)
    media_fields = {
        "title": "Recording", "media_type": "ebook", "content": content, "keywords": [],
        "chunks": [{"text": f"Extra context. {text}", "chunk_type": "text"} for text in excerpts],
    }
    media_id, _, _ = media.add_media_with_keywords(**media_fields)
    media.close_connection()
    selected = [
        {"source_type": "media", "source_id": str(media_id), "locator": {"chunk_index": index},
         "label": f"Selection {index}", "excerpt_text": text}
        for index, text in enumerate(excerpts)
    ]
    prompts = []

    async def get_notes(owner):
        assert owner == 1
        return db

    async def model(self, *, system_prompt, user_prompt):
        if system_prompt.startswith("Verify each flashcard"):
            return json.dumps({"supported": [True] * len(json.loads(user_prompt))})
        items = json.loads(user_prompt.split("Allowed source bundle:\n", 1)[1].split("\n\n", 1)[0])["items"]
        prompts.append(items)
        return json.dumps({"cards": [
            {"front": item["label"], "back": item["evidence_text"], "citations": [{
                "source_type": "media", "source_id": item["source_id"], "citation_text": item["evidence_text"],
                "locator": item["locator"],
            }]} for item in items
        ]})

    monkeypatch.setattr(worker, "get_chacha_db_for_user_id", get_notes)
    monkeypatch.setattr(worker, "get_media_db_for_owner", lambda _: MediaDatabase(db_path=str(media_path), client_id="selected-clips"))
    monkeypatch.setattr(worker.StudyPackGenerationService, "_call_generation_model", model)
    jm = _jobs_manager(jobs_db_path)

    def queued(response):
        assert response.status_code == 202, response.text
        return jm.get_job(int(response.json()["job"]["id"]))

    if legacy:
        deck = db.flashcard_store.add_deck("Original", workspace_id="ws-1")
        pack_id = db.flashcard_store.create_study_pack(
            title="Selection study", workspace_id="ws-1", deck_id=deck,
            source_bundle_json=[{"source_type": "media", "source_id": str(media_id)}],
            generation_options_json={"deck_mode": "new"},
        )
    else:
        first = queued(client.post("/api/v1/flashcards/study-packs/jobs", json={
            "title": "Selection study", "workspace_id": "ws-1", "source_items": selected,
        }))
        pack_id = (await worker.handle_study_pack_job(first))["pack_id"]
    job = queued(client.post(f"/api/v1/flashcards/study-packs/{pack_id}/regenerate"))
    result = await worker.handle_study_pack_job(job)
    assert result["regenerated_from_pack_id"] == pack_id
    if legacy:
        assert [item["evidence_text"] for item in prompts[-1]] == [content]
    else:
        assert prompts[1] == prompts[0]
        assert [item["evidence_text"] for item in prompts[1]] == excerpts
        assert [item["label"] for item in prompts[1]] == ["Selection 0", "Selection 1"]
        assert [item["locator"]["chunk_index"] for item in prompts[1]] == [0, 1]
        assert all(item["locator"]["chunk_id"] for item in prompts[1])
    media = MediaDatabase(db_path=str(media_path), client_id="selected-clips")
    try:
        if not legacy:
            # Re-chunking can leave the same words under a new UUID or only in the full source.
            replaced_id, _, _ = media.add_media_with_keywords(**media_fields, overwrite=True)
            assert replaced_id == media_id
            regenerate = f"/api/v1/flashcards/study-packs/{result['pack_id']}/regenerate"
            calls = len(prompts)
            with pytest.raises(ValueError, match="chunk"):
                await worker.handle_study_pack_job(queued(client.post(regenerate)))
            media.clear_unvectorized_chunks(media_id)
            with pytest.raises(ValueError, match="chunk"):
                await worker.handle_study_pack_job(queued(client.post(regenerate)))
            assert len(prompts) == calls
        assert media.soft_delete_media(media_id)
    finally:
        media.close_connection()
    calls = len(prompts)
    stale = queued(client.post(f"/api/v1/flashcards/study-packs/{result['pack_id']}/regenerate"))
    with pytest.raises(ValueError, match=f"Media {media_id} not found"):
        await worker.handle_study_pack_job(stale)
    assert len(prompts) == calls
