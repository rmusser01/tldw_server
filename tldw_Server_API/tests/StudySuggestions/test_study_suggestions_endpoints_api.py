from __future__ import annotations

import json
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user, try_get_media_db_for_user
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    KeywordPublicationCommittedCleanupError,
)
from tldw_Server_API.app.core.Jobs.manager import JobManager

pytestmark = pytest.mark.integration


def _load_modules():
    try:
        endpoints_mod = import_module("tldw_Server_API.app.api.v1.endpoints.study_suggestions")
        quizzes_mod = import_module("tldw_Server_API.app.api.v1.endpoints.quizzes")
        flashcards_mod = import_module("tldw_Server_API.app.api.v1.endpoints.flashcards")
        snapshot_service_mod = import_module("tldw_Server_API.app.core.StudySuggestions.snapshot_service")
        jobs_mod = import_module("tldw_Server_API.app.core.StudySuggestions.jobs")
        actions_mod = import_module("tldw_Server_API.app.core.StudySuggestions.actions")
    except ModuleNotFoundError as exc:
        pytest.fail(f"Study suggestions endpoint modules are missing: {exc}")
    except ImportError as exc:
        pytest.fail(f"Study suggestions endpoint imports are not yet usable: {exc}")
    return endpoints_mod, quizzes_mod, flashcards_mod, snapshot_service_mod, jobs_mod, actions_mod


@pytest.fixture
def db(tmp_path, request):
    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if getattr(request, "param", None) == "postgres"
        else None
    )
    chacha = CharactersRAGDB(str(tmp_path / "study-suggestions-endpoints.db"), client_id="1", backend=backend)
    try:
        yield chacha
    finally:
        chacha.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


@pytest.fixture
def live_media_db(db, tmp_path):
    backend = db.backend if db.backend_type.name == "POSTGRESQL" else None
    media = MediaDatabase(db_path=tmp_path / "study-suggestions-media.db", client_id="1", backend=backend)
    try:
        yield media
    finally:
        media.close_connection()


@pytest.fixture
def jobs_db_path(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "study-suggestions-jobs.db"
    monkeypatch.setenv("JOBS_DB_PATH", str(path))
    return path


@pytest.fixture
def client(db: CharactersRAGDB, jobs_db_path: Path):
    endpoints_mod, quizzes_mod, flashcards_mod, _snapshot_service_mod, _jobs_mod, _actions_mod = _load_modules()
    app = FastAPI()
    app.include_router(endpoints_mod.router, prefix="/api/v1")
    app.include_router(quizzes_mod.router, prefix="/api/v1")
    app.include_router(flashcards_mod.router, prefix="/api/v1")
    def override_chacha_db():
        return db

    def override_media_db():
        return object()

    app.dependency_overrides[get_chacha_db_for_user] = override_chacha_db
    app.dependency_overrides[get_media_db_for_user] = override_media_db
    app.dependency_overrides[try_get_media_db_for_user] = lambda: None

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


class _LoggerStub:
    def __init__(self) -> None:
        self.warnings: list[str] = []

    def warning(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.warnings.append(message.format(*args) if args else message)


class _FailingJobManager:
    def create_job(self, **kwargs: Any) -> None:
        raise RuntimeError("study suggestions backend exploded at /private/study-jobs.db")

    def admit_idempotent_operation(self, command: Any) -> None:
        raise RuntimeError("study suggestions backend exploded at /private/study-jobs.db")


def _test_user() -> User:
    return User(id=1, username="tester", email="t@example.com", is_active=True, roles=["admin"], is_admin=True)


def _create_snapshot(
    db: CharactersRAGDB,
    *,
    anchor_type: str = "quiz_attempt",
    anchor_id: int = 101,
    refreshed_from_snapshot_id: int | None = None,
) -> int:
    return db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type=anchor_type,
        anchor_id=anchor_id,
        suggestion_type="study_suggestions",
        payload_json={
            "summary": {"score": 7},
            "topics": [
                {
                    "display_label": "Renal basics",
                    "source_type": "note",
                    "source_id": "note-7",
                    "selected": True,
                }
            ],
        },
        user_selection_json={"selected_topic_ids": ["topic-1"]},
        refreshed_from_snapshot_id=refreshed_from_snapshot_id,
    )


def _create_quiz_attempt(db: CharactersRAGDB) -> int:
    quiz_id = db.create_quiz(
        name="Renal Quiz",
        source_bundle_json=[{"source_type": "note", "source_id": "note-7", "label": "Renal basics"}],
    )
    db.create_question(
        quiz_id=quiz_id,
        question_type="multiple_choice",
        question_text="Which organ filters blood?",
        options=["Heart", "Kidney", "Lung"],
        correct_answer=1,
        explanation="The kidney filters blood.",
        tags=["Renal basics"],
        source_citations=[{"source_type": "note", "source_id": "note-7", "label": "Renal basics"}],
    )
    attempt = db.start_attempt(quiz_id)
    return int(attempt["id"])


def test_anchor_status_returns_none_pending_ready_and_failed_states(
    client: TestClient,
    db: CharactersRAGDB,
    jobs_db_path: Path,
):
    _endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, jobs_mod, _actions_mod = _load_modules()
    pending_payload = jobs_mod.build_study_suggestions_job_payload(
        job_type=jobs_mod.STUDY_SUGGESTIONS_REFRESH_JOB_TYPE,
        anchor_type="quiz_attempt",
        anchor_id=101,
    )
    failed_payload = jobs_mod.build_study_suggestions_job_payload(
        job_type=jobs_mod.STUDY_SUGGESTIONS_REFRESH_JOB_TYPE,
        anchor_type="quiz_attempt",
        anchor_id=202,
    )
    jm = _jobs_manager(jobs_db_path)
    pending_job = jm.create_job(
        domain=jobs_mod.STUDY_SUGGESTIONS_DOMAIN,
        queue=jobs_mod.study_suggestions_jobs_queue(),
        job_type=jobs_mod.STUDY_SUGGESTIONS_REFRESH_JOB_TYPE,
        payload=pending_payload,
        owner_user_id="1",
        priority=5,
        max_retries=1,
    )
    failed_job = jm.create_job(
        domain=jobs_mod.STUDY_SUGGESTIONS_DOMAIN,
        queue=jobs_mod.study_suggestions_jobs_queue(),
        job_type=jobs_mod.STUDY_SUGGESTIONS_REFRESH_JOB_TYPE,
        payload=failed_payload,
        owner_user_id="1",
        priority=5,
        max_retries=1,
    )
    acquired = jm.acquire_next_job(
        domain=jobs_mod.STUDY_SUGGESTIONS_DOMAIN,
        queue=jobs_mod.study_suggestions_jobs_queue(),
        lease_seconds=30,
        worker_id="study-suggestions-test",
    )
    assert acquired is not None  # nosec B101
    if int(acquired["id"]) != int(failed_job["id"]):
        acquired = jm.acquire_next_job(
            domain=jobs_mod.STUDY_SUGGESTIONS_DOMAIN,
            queue=jobs_mod.study_suggestions_jobs_queue(),
            lease_seconds=30,
            worker_id="study-suggestions-test-2",
        )
    assert acquired is not None  # nosec B101
    assert int(acquired["id"]) == int(failed_job["id"])  # nosec B101
    jm.fail_job(
        int(failed_job["id"]),
        error="refresh failed",
        retryable=False,
        worker_id=str(acquired["worker_id"]),
        lease_id=str(acquired["lease_id"]),
    )

    ready_snapshot_id = _create_snapshot(db, anchor_id=303)

    none_response = client.get("/api/v1/study-suggestions/anchors/quiz_attempt/404/status")
    pending_response = client.get("/api/v1/study-suggestions/anchors/quiz_attempt/101/status")
    ready_response = client.get("/api/v1/study-suggestions/anchors/quiz_attempt/303/status")
    failed_response = client.get("/api/v1/study-suggestions/anchors/quiz_attempt/202/status")

    assert none_response.status_code == 200  # nosec B101
    assert none_response.json()["status"] == "none"  # nosec B101

    assert pending_response.status_code == 200  # nosec B101
    assert pending_response.json()["status"] == "pending"  # nosec B101
    assert int(pending_response.json()["job_id"]) == int(pending_job["id"])  # nosec B101

    assert ready_response.status_code == 200  # nosec B101
    assert ready_response.json()["status"] == "ready"  # nosec B101
    assert int(ready_response.json()["snapshot_id"]) == ready_snapshot_id  # nosec B101

    assert failed_response.status_code == 200  # nosec B101
    assert failed_response.json()["status"] == "failed"  # nosec B101
    assert int(failed_response.json()["job_id"]) == int(failed_job["id"])  # nosec B101


@pytest.mark.parametrize("db", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
def test_snapshot_read_returns_frozen_payload_plus_live_evidence(
    client: TestClient,
    db: CharactersRAGDB,
    live_media_db: MediaDatabase,
):
    client.app.dependency_overrides[try_get_media_db_for_user] = lambda: live_media_db
    note_id = db.add_note("Storage notes", "Live note excerpt")
    media_id, _, _ = live_media_db.add_media_with_keywords(
        title="Storage lecture", media_type="text", content="Live media excerpt", keywords=None
    )
    conversation_id = db.add_conversation({"title": "Storage discussion"})
    message_id = db.add_message({"conversation_id": conversation_id, "sender": "user", "content": "Live message excerpt"})
    db.workspace_store.upsert_workspace("study-workspace", "Study workspace")
    workspace_conversation = db.add_conversation(
        {"title": "Workspace discussion", "scope_type": "workspace", "workspace_id": "study-workspace"}
    )
    workspace_message = db.add_message(
        {"conversation_id": workspace_conversation, "sender": "user", "content": "Scoped discussion excerpt"}
    )
    topics = [
        {"id": "note", "source_type": "note", "source_id": note_id},
        {"id": "media", "source_type": "media", "source_id": str(media_id)},
        {"id": "message", "source_type": "message", "source_id": message_id},
        {"id": "workspace", "source_type": "message", "source_id": workspace_message},
        {"id": "external", "source_type": "external", "source_id": "reference"},
    ]
    snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={"summary": {"score": 7}, "topics": topics},
    )
    url = f"/api/v1/study-suggestions/snapshots/{snapshot_id}"

    response = client.get(url)

    assert response.status_code == 200  # nosec B101
    body = response.json()
    assert body["snapshot"]["payload"]["topics"] == topics  # nosec B101
    for kind in ("note", "media", "message"):
        assert body["live_evidence"][kind]["source_available"] is True, kind  # nosec B101
        assert body["live_evidence"][kind]["excerpt_text"] == f"Live {kind} excerpt"  # nosec B101
    unavailable = {"source_available": False, "reason": "unavailable"}
    assert body["live_evidence"]["workspace"] == unavailable  # nosec B101
    assert body["live_evidence"]["external"] == unavailable  # nosec B101

    db.soft_delete_note(note_id, expected_version=1)
    live_media_db.soft_delete_media(media_id)

    reopened = client.get(url)
    assert reopened.status_code == 200  # nosec B101
    assert reopened.json()["snapshot"] == body["snapshot"]  # nosec B101
    assert reopened.json()["live_evidence"]["note"] == unavailable  # nosec B101
    assert reopened.json()["live_evidence"]["media"] == unavailable  # nosec B101


def test_refresh_enqueues_job_for_existing_snapshot(
    client: TestClient,
    db: CharactersRAGDB,
    jobs_db_path: Path,
):
    _endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, jobs_mod, _actions_mod = _load_modules()
    snapshot_id = _create_snapshot(db)

    refresh = client.post(f"/api/v1/study-suggestions/snapshots/{snapshot_id}/refresh", json={})

    assert refresh.status_code == 202  # nosec B101
    assert refresh.json()["job"]["status"] == "queued"  # nosec B101
    job = _jobs_manager(jobs_db_path).get_job(int(refresh.json()["job"]["id"]))
    assert job is not None  # nosec B101
    assert job["domain"] == jobs_mod.STUDY_SUGGESTIONS_DOMAIN  # nosec B101
    assert job["job_type"] == jobs_mod.STUDY_SUGGESTIONS_REFRESH_JOB_TYPE  # nosec B101
    assert int(job["payload"]["snapshot_id"]) == snapshot_id  # nosec B101
    assert int(job["payload"]["anchor_id"]) == 101  # nosec B101


def test_refresh_maps_job_manager_validation_errors_to_http_400(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    snapshot_id = _create_snapshot(db)

    def fail_create_job(self, *args, **kwargs):  # noqa: ANN001, ARG001
        raise ValueError("invalid refresh request")

    monkeypatch.setattr(JobManager, "create_job", fail_create_job)

    refresh = client.post(f"/api/v1/study-suggestions/snapshots/{snapshot_id}/refresh", json={})

    assert refresh.status_code == 400  # nosec B101
    assert refresh.json()["detail"] == "invalid refresh request"  # nosec B101


@pytest.mark.parametrize("lookup_error", [PermissionError, OverflowError])
def test_live_evidence_lookup_failures_degrade_to_source_unavailable(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    lookup_error: type[Exception],
):
    snapshot_id = _create_snapshot(db)

    def fail_note_lookup(note_id):
        raise lookup_error("evidence lookup failed")

    monkeypatch.setattr(db, "get_note_by_id", fail_note_lookup)

    response = client.get(f"/api/v1/study-suggestions/snapshots/{snapshot_id}")

    assert response.status_code == 200  # nosec B101
    body = response.json()
    assert body["snapshot"]["id"] == snapshot_id  # nosec B101
    assert body["live_evidence"]["topic-1"] == {"source_available": False, "reason": "unavailable"}  # nosec B101


def test_snapshot_live_evidence_marks_deleted_deck_source_unavailable(
    client: TestClient,
    db: CharactersRAGDB,
):
    deck_id = db.flashcard_store.add_deck("Deleted Evidence Deck", "desc")
    snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="flashcards",
        activity_type="flashcard_review_session",
        anchor_type="flashcard_review_session",
        anchor_id=202,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "display_label": "Renal basics",
                    "source_type": "flashcard_deck",
                    "source_id": str(deck_id),
                    "selected": True,
                }
            ],
        },
    )
    db.flashcard_store.soft_delete_deck_by_id(deck_id)

    response = client.get(f"/api/v1/study-suggestions/snapshots/{snapshot_id}")

    assert response.status_code == 200  # nosec B101
    body = response.json()
    assert body["snapshot"]["payload"]["topics"][0]["source_id"] == str(deck_id)  # nosec B101
    assert body["live_evidence"]["topic-1"] == {"source_available": False, "reason": "unavailable"}  # nosec B101


def test_snapshot_live_evidence_db_failure_marks_source_unavailable(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    deck_id = db.flashcard_store.add_deck("Evidence Lookup Failure Deck", "desc")
    snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="flashcards",
        activity_type="flashcard_review_session",
        anchor_type="flashcard_review_session",
        anchor_id=203,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "display_label": "Renal basics",
                    "source_type": "flashcard_deck",
                    "source_id": str(deck_id),
                    "selected": True,
                }
            ],
        },
    )

    def fail_get_deck(deck_id_arg: int):
        raise CharactersRAGDBError(f"deck lookup failed for {deck_id_arg}")

    monkeypatch.setattr(db.flashcard_store, "get_deck", fail_get_deck)

    response = client.get(f"/api/v1/study-suggestions/snapshots/{snapshot_id}")

    assert response.status_code == 200  # nosec B101
    body = response.json()
    assert body["snapshot"]["payload"]["topics"][0]["source_id"] == str(deck_id)  # nosec B101
    assert body["live_evidence"]["topic-1"] == {"source_available": False, "reason": "unavailable"}  # nosec B101


def test_submit_attempt_enqueues_study_suggestions_refresh_job(
    client: TestClient,
    db: CharactersRAGDB,
    jobs_db_path: Path,
):
    _endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, jobs_mod, _actions_mod = _load_modules()
    attempt_id = _create_quiz_attempt(db)

    response = client.put(
        f"/api/v1/quizzes/attempts/{attempt_id}",
        json={"answers": [{"question_id": 1, "user_answer": 1, "time_spent_ms": 800}]},
    )

    assert response.status_code == 200  # nosec B101
    job = _jobs_manager(jobs_db_path).list_jobs(
        domain=jobs_mod.STUDY_SUGGESTIONS_DOMAIN,
        queue=jobs_mod.study_suggestions_jobs_queue(),
        owner_user_id="1",
        job_type=jobs_mod.STUDY_SUGGESTIONS_REFRESH_JOB_TYPE,
        limit=10,
    )[0]
    assert job["job_type"] == jobs_mod.STUDY_SUGGESTIONS_REFRESH_JOB_TYPE  # nosec B101
    assert job["payload"]["anchor_type"] == "quiz_attempt"  # nosec B101
    assert int(job["payload"]["anchor_id"]) == attempt_id  # nosec B101


def test_quiz_suggestions_enqueue_failure_log_is_sanitized(monkeypatch):
    _endpoints_mod, quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, _actions_mod = _load_modules()
    logger = _LoggerStub()
    monkeypatch.setattr(quizzes_mod, "logger", logger)

    quizzes_mod._enqueue_study_suggestions_refresh(
        jm=_FailingJobManager(),
        current_user=_test_user(),
        anchor_type="quiz_attempt",
        anchor_id=101,
    )

    assert logger.warnings == ["Study-suggestions refresh enqueue skipped"]  # nosec B101
    warning_text = "\n".join(logger.warnings)
    assert "study suggestions backend exploded" not in warning_text  # nosec B101
    assert "/private/study-jobs.db" not in warning_text  # nosec B101


def test_flashcard_suggestions_enqueue_failure_log_is_sanitized(monkeypatch):
    _endpoints_mod, _quizzes_mod, flashcards_mod, _snapshot_service_mod, _jobs_mod, _actions_mod = _load_modules()
    logger = _LoggerStub()
    monkeypatch.setattr(flashcards_mod, "logger", logger)

    flashcards_mod._enqueue_study_suggestions_refresh(
        jm=_FailingJobManager(),
        queue="default",
        current_user=_test_user(),
        anchor_type="flashcard_review_session",
        anchor_id=202,
    )

    assert logger.warnings == ["Study-suggestions refresh enqueue skipped"]  # nosec B101
    warning_text = "\n".join(logger.warnings)
    assert "study suggestions backend exploded" not in warning_text  # nosec B101
    assert "/private/study-jobs.db" not in warning_text  # nosec B101


@pytest.mark.parametrize("engine", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def test_flashcard_follow_up_atomic_publication(tmp_path, request, engine, monkeypatch):
    endpoints, *_ = _load_modules()
    backend = request.getfixturevalue("pg_restricted_backend") if engine == "postgres" else None
    db = CharactersRAGDB(str(tmp_path / "follow-up.db"), client_id="1", backend=backend)
    request.addfinalizer(db.close_all_connections)
    db.merge_keywords(
        source_keyword_id=db.add_keyword("old"),
        target_keyword_id=db.add_keyword("canonical"),
        expected_source_version=1,
    )
    store = db.flashcard_store
    insert = store.add_flashcards_bulk
    pending = []
    logger = _LoggerStub()
    monkeypatch.setattr(endpoints, "logger", logger)

    def persist():
        return endpoints._persist_flashcard_deck(
            db, snapshot_row={"id": 99}, selected_topics=["topic"],
            raw_flashcards=[
                {"front": "One", "back": "First", "tags": ["old", "canonical"]},
                {"front": "Two", "back": "Second", "tags": "extra"},
            ],
        )

    def check_cards(ids):
        for uid, tag in zip(ids, ["canonical", "extra"], strict=True):
            tags = json.loads(store.get_flashcard(uid)["tags_json"])
            assert sorted(tags) == [tag, "topic"]
            assert sorted(row["keyword"] for row in store.get_keywords_for_flashcard(uid)) == sorted(tags)

    def fail_after_insert(cards):
        pending.extend(insert(cards))
        check_cards(pending)
        raise RuntimeError("flashcard insert failed at /private/study-suggestions.db")

    name = endpoints.build_follow_up_flashcard_deck_name(db, snapshot_id=99, selected_topics=["topic"])
    with monkeypatch.context() as patch:
        patch.setattr(store, "add_flashcards_bulk", fail_after_insert)
        with pytest.raises(RuntimeError, match="flashcard insert failed"):
            persist()
    with chacha_operation(independent=True):
        assert store.get_deck_by_name(name, include_deleted=True) is None
        for uid in pending:
            assert store.get_flashcard(uid) is None
            assert store.get_keywords_for_flashcard(uid) == []
        assert db.get_keyword_by_text("topic") is None
        assert db.get_keyword_by_text("extra") is None

    assert logger.warnings == []
    deck_id = int(persist())
    with chacha_operation(independent=True):
        assert store.get_deck_by_name(name)["id"] == deck_id
        cards = sorted(store.list_flashcards(deck_id=deck_id), key=lambda card: card["front"])
        assert [card["front"] for card in cards] == ["One", "Two"]
        check_cards([card["uuid"] for card in cards])


def test_flashcard_follow_up_retries_name_conflict_in_fresh_transaction(db, monkeypatch):
    endpoints, *_ = _load_modules()
    existing = db.flashcard_store.add_deck("Claimed")
    candidates = iter(["Claimed", "Available"])
    monkeypatch.setattr(endpoints, "build_follow_up_flashcard_deck_name", lambda *a, **kw: next(candidates))
    deck_id = endpoints._persist_flashcard_deck(
        db, snapshot_row={"id": 99}, selected_topics=["topic"],
        raw_flashcards=[{"front": "One", "back": "First"}],
    )
    with chacha_operation(independent=True):
        assert db.flashcard_store.get_deck_by_name("Available")["id"] == int(deck_id)
        assert db.flashcard_store.count_flashcards(deck_id=existing) == 0
        assert db.flashcard_store.count_flashcards(deck_id=int(deck_id)) == 1


def test_flashcard_follow_up_rejects_partial_batch(db, monkeypatch):
    endpoints, *_ = _load_modules()
    store = db.flashcard_store
    insert = store.add_flashcards_bulk
    monkeypatch.setattr(store, "add_flashcards_bulk", lambda cards: insert(cards[:1]))
    with pytest.raises(CharactersRAGDBError, match="Incomplete follow-up"):
        endpoints._persist_flashcard_deck(
            db, snapshot_row={"id": 99}, selected_topics=["topic"],
            raw_flashcards=[{"front": "One", "back": "First"}, {"front": "Two", "back": "Second"}],
        )
    with chacha_operation(independent=True):
        assert store.list_decks(include_deleted=True) == []
        assert store.list_flashcards(include_deleted=True) == []
        assert db.get_keyword_by_text("topic") is None


def test_flashcard_follow_up_committed_cleanup_returns_deck(db, monkeypatch):
    endpoints, *_ = _load_modules()
    publication = db._keyword_publication

    @contextmanager
    def fail_cleanup():
        with publication() as conn:
            yield conn
        raise KeywordPublicationCommittedCleanupError("Injected after commit")

    monkeypatch.setattr(db, "_keyword_publication", fail_cleanup)
    deck_id = endpoints._persist_flashcard_deck(
        db, snapshot_row={"id": 99}, selected_topics=["topic"],
        raw_flashcards=[{"front": "One", "back": "First"}],
    )
    with chacha_operation(independent=True):
        assert db.flashcard_store.count_flashcards(deck_id=int(deck_id)) == 1


def test_review_session_end_completes_session_and_enqueues_suggestions(
    client: TestClient,
    db: CharactersRAGDB,
    jobs_db_path: Path,
):
    _endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, jobs_mod, _actions_mod = _load_modules()
    deck_id = db.flashcard_store.add_deck("Session Deck", "desc")
    session = db.flashcard_store.get_or_create_flashcard_review_session(
        deck_id=deck_id,
        review_mode="due",
        tag_filter=None,
        scope_key=f"due:deck:{deck_id}",
    )

    response = client.post(
        "/api/v1/flashcards/review-sessions/end",
        json={"review_session_id": int(session["id"])},
    )

    assert response.status_code == 200  # nosec B101
    assert response.json()["status"] == "completed"  # nosec B101
    assert int(response.json()["id"]) == int(session["id"])  # nosec B101
    job = _jobs_manager(jobs_db_path).list_jobs(
        domain=jobs_mod.STUDY_SUGGESTIONS_DOMAIN,
        queue=jobs_mod.study_suggestions_jobs_queue(),
        owner_user_id="1",
        job_type=jobs_mod.STUDY_SUGGESTIONS_REFRESH_JOB_TYPE,
        limit=10,
    )[0]
    assert job["payload"]["anchor_type"] == "flashcard_review_session"  # nosec B101
    assert int(job["payload"]["anchor_id"]) == int(session["id"])  # nosec B101


def test_review_sessions_list_route_returns_db_sessions_with_filters(
    client: TestClient,
    db: CharactersRAGDB,
):
    deck_id = db.flashcard_store.add_deck("Review Route Deck", "desc")
    active_session = db.flashcard_store.get_or_create_flashcard_review_session(
        deck_id=deck_id,
        review_mode="due",
        tag_filter=None,
        scope_key=f"due:deck:{deck_id}",
    )
    completed_session = db.flashcard_store.get_or_create_flashcard_review_session(
        deck_id=deck_id,
        review_mode="due",
        tag_filter="renal",
        scope_key=f"due:deck:{deck_id}:tag:renal",
    )
    db.flashcard_store.mark_flashcard_review_session_completed(int(completed_session["id"]))
    db.flashcard_store.update_deck(deck_id, name="Renamed Review Route Deck")

    response = client.get(
        "/api/v1/flashcards/review-sessions",
        params={"deck_id": deck_id, "status": "completed", "limit": 5},
    )

    assert response.status_code == 200  # nosec B101
    body = response.json()
    assert isinstance(body, list)  # nosec B101
    assert len(body) == 1  # nosec B101
    assert int(body[0]["id"]) == int(completed_session["id"])  # nosec B101
    assert body[0]["status"] == "completed"  # nosec B101
    assert body[0]["tag_filter"] == "renal"  # nosec B101
    assert body[0]["deck_name_snapshot"] == "Review Route Deck"  # nosec B101
    assert int(active_session["id"]) != int(body[0]["id"])  # nosec B101


def test_snapshot_actions_open_existing_generation_link_when_fingerprint_matches(
    client: TestClient,
    db: CharactersRAGDB,
):
    _endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, actions_mod = _load_modules()
    ancestor_quiz_id = db.create_quiz(name="Ancestor Quiz", source_bundle_json=[])
    unrelated_quiz_id = db.create_quiz(name="Unrelated Quiz", source_bundle_json=[])
    snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "topic_key": "renal:kidney-functions",
                    "canonical_label": "kidney functions",
                    "display_label": " Renal Basics ",
                    "selected": True,
                },
                {
                    "id": "topic-2",
                    "topic_key": "renal:acid-base",
                    "canonical_label": "acid base",
                    "display_label": "Acid Base",
                    "selected": True,
                },
            ]
        },
    )
    fingerprint = actions_mod.build_selection_fingerprint(
        snapshot_id=snapshot_id,
        target_service="quiz",
        target_type="quiz",
        selected_topics=["renal:acid-base", "renal:kidney-functions"],
        action_kind="follow_up_quiz",
        generator_version="v1",
    )
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=snapshot_id,
        target_service="quiz",
        target_type="quiz",
        target_id=str(ancestor_quiz_id),
        selection_fingerprint=fingerprint,
    )
    unrelated_snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "topic_key": "renal:kidney-functions",
                    "canonical_label": "kidney functions",
                    "display_label": " Renal Basics ",
                    "selected": True,
                },
                {
                    "id": "topic-2",
                    "topic_key": "renal:acid-base",
                    "canonical_label": "acid base",
                    "display_label": "Acid Base",
                    "selected": True,
                },
            ]
        },
    )
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=unrelated_snapshot_id,
        target_service="quiz",
        target_type="quiz",
        target_id=str(unrelated_quiz_id),
        selection_fingerprint=fingerprint,
    )

    response = client.post(
        f"/api/v1/study-suggestions/snapshots/{snapshot_id}/actions",
        json={
            "target_service": "quiz",
            "target_type": "quiz",
            "action_kind": "follow_up_quiz",
            "selected_topic_ids": ["topic-1", "topic-2"],
            "generator_version": "v1",
            "force_regenerate": False,
        },
    )

    assert response.status_code == 200  # nosec B101
    assert response.json()["disposition"] == "opened_existing"  # nosec B101
    assert response.json()["target_id"] == str(ancestor_quiz_id)  # nosec B101
    assert response.json()["selection_fingerprint"] == fingerprint  # nosec B101


def test_snapshot_actions_use_selected_topic_edits_and_manual_labels_for_generation_and_fingerprint(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, actions_mod = _load_modules()
    snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "topic_key": "renal:basics",
                    "canonical_label": "renal basics",
                    "display_label": "Renal Basics",
                    "selected": True,
                },
                {
                    "id": "topic-2",
                    "topic_key": "renal:acid-base",
                    "canonical_label": "acid base",
                    "display_label": "Acid Base",
                    "selected": True,
                },
            ]
        },
    )

    expected_topics = ["acid base remix", "electrolyte ladder"]
    expected_fingerprint = actions_mod.build_selection_fingerprint(
        snapshot_id=snapshot_id,
        target_service="quiz",
        target_type="quiz",
        selected_topics=["electrolyte ladder", "renal:acid-base"],
        action_kind="follow_up_quiz",
        generator_version="v2",
    )

    async def fake_dispatch_action(*, note_db, snapshot_row, request_body, media_db=None, publish):
        assert int(snapshot_row["id"]) == snapshot_id  # nosec B101
        assert request_body["selected_topics"] == expected_topics  # nosec B101
        assert request_body["selected_topic_edits"] == [{"id": "topic-2", "label": " Acid Base Remix "}]  # nosec B101
        assert request_body["manual_topic_labels"] == [" Electrolyte Ladder "]  # nosec B101
        return {
            "target_service": "quiz",
            "target_type": "quiz",
            "target_id": publish(lambda: "quiz-77"),
        }

    monkeypatch.setattr(endpoints_mod, "_dispatch_follow_up_action", fake_dispatch_action)

    response = client.post(
        f"/api/v1/study-suggestions/snapshots/{snapshot_id}/actions",
        json={
            "target_service": "quiz",
            "target_type": "quiz",
            "action_kind": "follow_up_quiz",
            "selected_topic_ids": ["topic-2"],
            "selected_topic_edits": [{"id": "topic-2", "label": " Acid Base Remix "}],
            "manual_topic_labels": [" Electrolyte Ladder "],
            "has_explicit_selection": True,
            "generator_version": "v2",
            "force_regenerate": True,
        },
    )

    assert response.status_code == 200  # nosec B101
    assert response.json()["disposition"] == "generated"  # nosec B101
    assert response.json()["target_id"] == "quiz-77"  # nosec B101
    assert response.json()["selection_fingerprint"] == expected_fingerprint  # nosec B101


def test_snapshot_actions_respect_explicit_empty_selection_without_falling_back_to_defaults(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, actions_mod = _load_modules()
    snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {"id": "topic-1", "display_label": "Renal Basics", "selected": True},
                {"id": "topic-2", "display_label": "Acid Base", "selected": True},
            ]
        },
    )

    expected_fingerprint = actions_mod.build_selection_fingerprint(
        snapshot_id=snapshot_id,
        target_service="quiz",
        target_type="quiz",
        selected_topics=[],
        action_kind="follow_up_quiz",
        generator_version="v1",
    )

    async def fake_dispatch_action(*, note_db, snapshot_row, request_body, media_db=None, publish):
        assert int(snapshot_row["id"]) == snapshot_id  # nosec B101
        assert request_body["selected_topics"] == []  # nosec B101
        return {
            "target_service": "quiz",
            "target_type": "quiz",
            "target_id": publish(lambda: "quiz-empty"),
        }

    monkeypatch.setattr(endpoints_mod, "_dispatch_follow_up_action", fake_dispatch_action)

    response = client.post(
        f"/api/v1/study-suggestions/snapshots/{snapshot_id}/actions",
        json={
            "target_service": "quiz",
            "target_type": "quiz",
            "action_kind": "follow_up_quiz",
            "selected_topic_ids": [],
            "selected_topic_edits": [],
            "manual_topic_labels": [],
            "has_explicit_selection": True,
            "generator_version": "v1",
            "force_regenerate": True,
        },
    )

    assert response.status_code == 200  # nosec B101
    assert response.json()["target_id"] == "quiz-empty"  # nosec B101
    assert response.json()["selection_fingerprint"] == expected_fingerprint  # nosec B101


def test_snapshot_actions_force_regenerate_bypasses_duplicate_open_behavior(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, actions_mod = _load_modules()
    snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={"topics": [{"id": "topic-1", "display_label": "Renal Basics", "selected": True}]},
    )
    fingerprint = actions_mod.build_selection_fingerprint(
        snapshot_id=snapshot_id,
        target_service="quiz",
        target_type="quiz",
        selected_topics=["renal basics"],
        action_kind="follow_up_quiz",
        generator_version="v1",
    )
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=snapshot_id,
        target_service="quiz",
        target_type="quiz",
        target_id="quiz-55",
        selection_fingerprint=fingerprint,
    )

    async def fake_dispatch_action(*, note_db, snapshot_row, request_body, media_db=None, publish):
        assert int(snapshot_row["id"]) == snapshot_id  # nosec B101
        assert request_body["force_regenerate"] is True  # nosec B101
        return {
            "target_service": "quiz",
            "target_type": "quiz",
            "target_id": publish(lambda: "quiz-99"),
        }

    monkeypatch.setattr(endpoints_mod, "_dispatch_follow_up_action", fake_dispatch_action)

    response = client.post(
        f"/api/v1/study-suggestions/snapshots/{snapshot_id}/actions",
        json={
            "target_service": "quiz",
            "target_type": "quiz",
            "action_kind": "follow_up_quiz",
            "selected_topic_ids": ["topic-1"],
            "generator_version": "v1",
            "force_regenerate": True,
        },
    )

    assert response.status_code == 200  # nosec B101
    assert response.json()["disposition"] == "generated"  # nosec B101
    assert response.json()["target_id"] == "quiz-99"  # nosec B101
    created_link = db.flashcard_store.find_suggestion_generation_link(
        snapshot_id=snapshot_id,
        target_service="quiz",
        target_type="quiz",
        target_id="quiz-99",
        selection_fingerprint=fingerprint,
    )
    assert created_link is not None  # nosec B101


@pytest.mark.parametrize("db", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
def test_flashcard_follow_up_force_regenerate_creates_real_deck_and_link(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, actions_mod = _load_modules()
    attempt_id = _create_quiz_attempt(db)
    snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=attempt_id,
        suggestion_type="study_suggestions",
        payload_json={"topics": [{"id": "topic-1", "display_label": "Renal Basics", "selected": True}]},
    )

    async def fake_generate_flashcards(payload, context):
        assert "which organ filters blood?" in str(payload["text"]).lower()  # nosec B101
        assert payload["focus_topics"] == ["renal basics"]  # nosec B101
        return {
            "flashcards": [
                {"front": "What does the kidney do?", "back": "Filters blood.", "tags": ["renal"]},
                {"front": "What maintains homeostasis?", "back": "Kidneys help regulate fluids.", "tags": ["renal"]},
            ]
        }

    monkeypatch.setattr(endpoints_mod, "run_flashcard_generate_adapter", fake_generate_flashcards)

    response = client.post(
        f"/api/v1/study-suggestions/snapshots/{snapshot_id}/actions",
        json={
            "target_service": "flashcards",
            "target_type": "deck",
            "action_kind": "follow_up_flashcards",
            "selected_topic_ids": ["topic-1"],
            "generator_version": "v1",
            "force_regenerate": True,
        },
    )

    assert response.status_code == 200  # nosec B101
    assert response.json()["disposition"] == "generated"  # nosec B101
    deck_id = int(response.json()["target_id"])
    deck = db.flashcard_store.get_deck(deck_id)
    assert deck is not None  # nosec B101
    cards = db.flashcard_store.list_flashcards(deck_id=deck_id)
    assert len(cards) == 2  # nosec B101

    fingerprint = actions_mod.build_selection_fingerprint(
        snapshot_id=snapshot_id,
        target_service="flashcards",
        target_type="deck",
        selected_topics=["renal basics"],
        action_kind="follow_up_flashcards",
        generator_version="v1",
    )
    linked = db.flashcard_store.find_suggestion_generation_link(
        snapshot_id=snapshot_id,
        target_service="flashcards",
        target_type="deck",
        target_id=str(deck_id),
        selection_fingerprint=fingerprint,
    )
    assert linked is not None  # nosec B101


@pytest.mark.parametrize("db", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
def test_flashcard_follow_up_finalization_failure_rolls_back_generated_deck(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, _actions_mod = _load_modules()
    attempt_id = _create_quiz_attempt(db)
    snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=attempt_id,
        suggestion_type="study_suggestions",
        payload_json={"topics": [{"id": "topic-1", "display_label": "Renal Basics", "selected": True}]},
    )

    async def fake_generate_flashcards(payload, context):
        return {"flashcards": [{"front": "What filters blood?", "back": "Kidney."}]}

    def fail_finalize_generation_link(*args, **kwargs):
        raise RuntimeError("link finalization failed")

    monkeypatch.setattr(endpoints_mod, "run_flashcard_generate_adapter", fake_generate_flashcards)
    monkeypatch.setattr(endpoints_mod, "finalize_generation_link", fail_finalize_generation_link)

    with pytest.raises(RuntimeError, match="link finalization failed"):
        client.post(
            f"/api/v1/study-suggestions/snapshots/{snapshot_id}/actions",
            json={
                "target_service": "flashcards",
                "target_type": "deck",
                "action_kind": "follow_up_flashcards",
                "selected_topic_ids": ["topic-1"],
                "generator_version": "v1",
                "force_regenerate": False,
            },
        )

    generated_decks = [
        deck
        for deck in db.flashcard_store.list_decks(include_deleted=True)
        if str(deck.get("name") or "").startswith(f"Study Suggestions {snapshot_id}")
    ]
    assert generated_decks == []  # nosec B101


def test_action_failure_logs_reservation_release_failures(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, _actions_mod = _load_modules()
    logger = _LoggerStub()
    monkeypatch.setattr(endpoints_mod, "logger", logger)
    attempt_id = _create_quiz_attempt(db)
    snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=attempt_id,
        suggestion_type="study_suggestions",
        payload_json={"topics": [{"id": "topic-1", "display_label": "Renal Basics", "selected": True}]},
    )

    async def fake_generate_flashcards(payload, context):
        return {"flashcards": [{"front": "What filters blood?", "back": "Kidney."}]}

    def fail_finalize_generation_link(*args, **kwargs):
        raise RuntimeError("link finalization failed")

    def fail_release_generation_link_reservation(*args, **kwargs):
        raise RuntimeError("reservation release failed")

    monkeypatch.setattr(endpoints_mod, "run_flashcard_generate_adapter", fake_generate_flashcards)
    monkeypatch.setattr(endpoints_mod, "finalize_generation_link", fail_finalize_generation_link)
    monkeypatch.setattr(endpoints_mod, "release_generation_link_reservation", fail_release_generation_link_reservation)

    with pytest.raises(RuntimeError, match="link finalization failed"):
        client.post(
            f"/api/v1/study-suggestions/snapshots/{snapshot_id}/actions",
            json={
                "target_service": "flashcards",
                "target_type": "deck",
                "action_kind": "follow_up_flashcards",
                "selected_topic_ids": ["topic-1"],
                "generator_version": "v1",
                "force_regenerate": False,
            },
        )

    warning_text = "\n".join(logger.warnings)
    assert "Failed to release study suggestion generation reservation" in warning_text  # nosec B101
    assert "reservation release failed" not in warning_text  # nosec B101
    assert f"snapshot_id={snapshot_id}" in warning_text  # nosec B101


def _review_action(client: TestClient, snapshot_id: int, service: str):
    return client.post(
        f"/api/v1/study-suggestions/snapshots/{snapshot_id}/actions",
        json={
            "target_service": service,
            "target_type": "deck" if service == "flashcards" else "quiz",
            "action_kind": f"follow_up_{service}",
            "selected_topic_ids": ["topic-1"],
            "generator_version": "v1",
        },
    )


def _finish_review_snapshot(db: CharactersRAGDB, session_id: int) -> int:
    db.flashcard_store.mark_flashcard_review_session_completed(session_id)
    return int(db.flashcard_store.create_suggestion_snapshot(
        service="flashcards",
        activity_type="flashcard_review_session",
        anchor_type="flashcard_review_session",
        anchor_id=session_id,
        suggestion_type="study_suggestions",
        payload_json={"topics": [{"id": "topic-1", "display_label": "Renal Basics", "selected": True}]},
    ))


@pytest.mark.parametrize("db", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
@pytest.mark.parametrize("tag", [None, "renal"])
def test_session_follow_ups_use_first_25_distinct_reviewed_cards_off_page(
    client: TestClient, db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, tag: str | None,
) -> None:
    endpoints, *_ = _load_modules()
    db.workspace_store.upsert_workspace("study-workspace", "Study workspace")
    store = db.flashcard_store
    deck_id = store.add_deck("Session Deck", workspace_id="study-workspace")
    cards = store.add_flashcards_bulk([
        {
            "deck_id": deck_id, "front": f"Question {i}", "back": f"Answer {i}",
            "tags": ["renal"], "due_at": "2020-01-01T00:00:00Z",
        }
        for i in range(51)
    ])
    session_id: int | None = None
    for index in [50, 50, *range(49, 24, -1)]:
        review = store.review_flashcard(
            cards[index], rating=4, review_mode="due", review_deck_id=deck_id,
            review_tag_filter=tag, review_session_id=session_id,
        )
        session_id = review["review_session_id"]
    assert session_id is not None  # nosec B101 -- fixture created a linked review
    snapshot_id = _finish_review_snapshot(db, session_id)
    page = store.list_flashcards(deck_id=deck_id, tag=tag, limit=25)
    assert {c["uuid"] for c in page} == set(cards[:25])  # nosec B101 -- verify fixture order

    prompts: list[str] = []
    quizzes: list[tuple[str, list[dict[str, str]]]] = []

    async def generate_cards(payload, context):
        prompts.append(payload["text"])
        return {"flashcards": [{"front": "Kidney", "back": "Filters blood"}]}

    async def generate_quiz(**kwargs):
        quizzes.append((kwargs["workspace_id"], kwargs["sources"]))
        return kwargs["publish_questions"](lambda: {"quiz": {"id": 88}})

    monkeypatch.setattr(endpoints, "run_flashcard_generate_adapter", generate_cards)
    monkeypatch.setattr(endpoints, "generate_quiz_from_sources", generate_quiz)
    for service in ("flashcards", "quiz"):
        response = _review_action(client, snapshot_id, service)
        assert response.status_code == 200, response.text  # nosec B101 -- API contract
    expected = range(50, 25, -1)
    sources = [{"source_type": "flashcard_card", "source_id": cards[i]} for i in expected]
    lines = [line for line in prompts[0].splitlines() if line.startswith(("Front:", "Back:"))]
    evidence = [line for i in expected for line in (f"Front: Question {i}", f"Back: Answer {i}")]
    assert (lines, quizzes) == (evidence, [("study-workspace", sources)])  # nosec B101 -- generated evidence


@pytest.mark.parametrize("db", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
@pytest.mark.parametrize("stale", ["deleted", "moved", "undone", "purged"])
def test_session_follow_ups_never_replace_stale_reviews_with_deck_cards(
    client: TestClient, db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, stale: str,
) -> None:
    endpoints, *_ = _load_modules()
    store = db.flashcard_store
    deck_id = store.add_deck("Session Deck")
    card = store.add_flashcard({"deck_id": deck_id, "front": "Reviewed", "back": "Answer"})
    store.add_flashcard({"deck_id": deck_id, "front": "Unrelated", "back": "Another answer"})
    review = store.review_flashcard(card, rating=4)
    snapshot_id = _finish_review_snapshot(db, review["review_session_id"])
    if stale == "deleted":
        store.soft_delete_flashcard(card, expected_version=store.get_flashcard(card)["version"])
    elif stale == "purged":
        # A hard delete cascades the review link but leaves the session count.
        with db.transaction() as conn:
            conn.execute("DELETE FROM flashcards WHERE uuid = ?", (card,))
    elif stale == "moved":
        store.update_flashcard(card, {"deck_id": store.add_deck("Other Deck")})
    else:
        store.undo_last_flashcard_review(card)

    async def unexpected_generation(*args, **kwargs):
        raise AssertionError("Stale evidence reached a generator")

    monkeypatch.setattr(endpoints, "run_flashcard_generate_adapter", unexpected_generation)
    monkeypatch.setattr(endpoints, "generate_quiz_from_sources", unexpected_generation)
    for service in ("flashcards", "quiz"):
        response = _review_action(client, snapshot_id, service)
        assert response.status_code == 404  # nosec B101 -- unavailable evidence
        assert response.json() == {"detail": "Study suggestion resource not found"}  # nosec B101 -- generic error


def test_global_session_follow_ups_stay_in_personal_scope(db: CharactersRAGDB) -> None:
    endpoints, *_, actions = _load_modules()
    db.workspace_store.upsert_workspace("study-workspace", "Study workspace")
    store = db.flashcard_store
    deck = store.add_deck("Scoped", workspace_id="study-workspace")
    scoped = store.add_flashcard({"deck_id": deck, "front": "Workspace", "back": "Private"})
    personal = store.add_flashcard({"front": "Kidney", "back": "A" * 9000})
    review = store.review_flashcard(scoped, rating=4, review_mode="due", review_deck_id=None)
    session_id = review["review_session_id"]
    store.review_flashcard(personal, rating=4, review_mode="due", review_deck_id=None, review_session_id=session_id)
    snapshot = {"anchor_type": "flashcard_review_session", "anchor_id": session_id}
    sources, workspace, _ = endpoints._resolve_quiz_sources(db, snapshot)
    prompt = actions.build_follow_up_flashcard_source_text(db, snapshot_row=snapshot, selected_topics=[])
    assert workspace is None  # nosec B101 -- global session
    assert sources == [{"source_type": "flashcard_card", "source_id": personal}]  # nosec B101 -- scope
    assert "Kidney" in prompt and "Workspace" not in prompt  # nosec B101 -- scope
    assert len(prompt) == 8000  # nosec B101 -- prompt budget


def test_legacy_tagged_review_uses_only_matching_cards(db: CharactersRAGDB) -> None:
    endpoints, *_, actions = _load_modules()
    store = db.flashcard_store
    deck = store.add_deck("Legacy")
    store.add_flashcard({"deck_id": deck, "front": "Unrelated", "back": "Other"})
    card = store.add_flashcard({"deck_id": deck, "front": "Kidney", "back": "Filters blood", "tags": ["renal"]})
    session = store.get_or_create_flashcard_review_session(
        deck_id=deck, review_mode="due", tag_filter="renal", scope_key=f"due:deck:{deck}:tag:renal",
    )
    snapshot = {"anchor_type": "flashcard_review_session", "anchor_id": session["id"]}
    sources, _, _ = endpoints._resolve_quiz_sources(db, snapshot)
    prompt = actions.build_follow_up_flashcard_source_text(db, snapshot_row=snapshot, selected_topics=[])
    assert sources == [{"source_type": "flashcard_card", "source_id": card}]  # nosec B101 -- legacy quiz scope
    assert "Kidney" in prompt and "Unrelated" not in prompt  # nosec B101 -- legacy prompt scope


def test_flashcard_session_snapshot_can_generate_follow_up_quiz(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, _actions_mod = _load_modules()
    deck_id = db.flashcard_store.add_deck("Session Deck", "desc")
    db.flashcard_store.add_flashcard(
        {
            "deck_id": deck_id,
            "front": "Kidney",
            "back": "Filters blood",
            "tags_json": '["renal basics"]',
        }
    )
    session = db.flashcard_store.get_or_create_flashcard_review_session(
        deck_id=deck_id,
        review_mode="due",
        tag_filter=None,
        scope_key=f"due:deck:{deck_id}",
    )
    snapshot_id = _finish_review_snapshot(db, int(session["id"]))

    async def fake_generate_quiz_from_sources(**kwargs):
        assert kwargs["sources"] == [{"source_type": "flashcard_deck", "source_id": str(deck_id)}]  # nosec B101
        assert kwargs["focus_topics"] == ["renal basics"]  # nosec B101
        return kwargs["publish_questions"](lambda: {"quiz": {"id": 88}})

    monkeypatch.setattr(endpoints_mod, "generate_quiz_from_sources", fake_generate_quiz_from_sources)

    response = client.post(
        f"/api/v1/study-suggestions/snapshots/{snapshot_id}/actions",
        json={
            "target_service": "quiz",
            "target_type": "quiz",
            "action_kind": "follow_up_quiz",
            "selected_topic_ids": ["topic-1"],
            "generator_version": "v1",
            "force_regenerate": True,
        },
    )

    assert response.status_code == 200  # nosec B101
    assert response.json()["disposition"] == "generated"  # nosec B101
    assert response.json()["target_service"] == "quiz"  # nosec B101
    assert response.json()["target_type"] == "quiz"  # nosec B101
    assert response.json()["target_id"] == "88"  # nosec B101


def test_snapshot_actions_reject_mismatched_action_contract(
    client: TestClient,
    db: CharactersRAGDB,
):
    _endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, _actions_mod = _load_modules()
    snapshot_id = _create_snapshot(db)

    response = client.post(
        f"/api/v1/study-suggestions/snapshots/{snapshot_id}/actions",
        json={
            "target_service": "quiz",
            "target_type": "deck",
            "action_kind": "follow_up_quiz",
            "selected_topic_ids": ["topic-1"],
            "generator_version": "v1",
            "force_regenerate": False,
        },
    )

    assert response.status_code == 400  # nosec B101
    assert "must target quiz/quiz" in response.json()["detail"].lower()  # nosec B101


def test_snapshot_actions_return_conflict_when_matching_generation_is_already_reserved(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, actions_mod = _load_modules()
    attempt_id = _create_quiz_attempt(db)
    snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=attempt_id,
        suggestion_type="study_suggestions",
        payload_json={"topics": [{"id": "topic-1", "display_label": "Renal Basics", "selected": True}]},
    )
    fingerprint = actions_mod.build_selection_fingerprint(
        snapshot_id=snapshot_id,
        target_service="quiz",
        target_type="quiz",
        selected_topics=["renal basics"],
        action_kind="follow_up_quiz",
        generator_version="v1",
    )
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=snapshot_id,
        target_service="quiz",
        target_type="quiz",
        target_id=actions_mod.build_pending_generation_target_id(fingerprint),
        selection_fingerprint=fingerprint,
    )

    async def fail_if_called(*args, **kwargs):
        pytest.fail("Generation should not run when the selection fingerprint is already reserved")

    monkeypatch.setattr(endpoints_mod, "_dispatch_follow_up_action", fail_if_called)

    response = client.post(
        f"/api/v1/study-suggestions/snapshots/{snapshot_id}/actions",
        json={
            "target_service": "quiz",
            "target_type": "quiz",
            "action_kind": "follow_up_quiz",
            "selected_topic_ids": ["topic-1"],
            "generator_version": "v1",
            "force_regenerate": False,
        },
    )

    assert response.status_code == 409  # nosec B101
    assert "already in progress" in response.json()["detail"].lower()  # nosec B101


def test_snapshot_actions_use_snapshot_semantics_for_fingerprint_and_edit_labels_for_generation(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, _actions_mod = _load_modules()
    snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "topic_key": "renal:kidney-functions",
                    "normalization_version": "norm-v2",
                    "canonical_label": "kidney functions",
                    "display_label": "Kidney Functions",
                    "selected": True,
                }
            ]
        },
    )

    expected_fingerprint = "semantic-fingerprint"

    def fake_build_selection_fingerprint(
        *,
        snapshot_id: int,
        target_service: str,
        target_type: str,
        selected_topics,
        action_kind: str,
        generator_version: str | None = None,
        normalization_version: str | None = None,
        include_normalization_version: bool = True,
    ) -> str:
        assert snapshot_id == snapshot_id_value  # nosec B101
        assert target_service == "quiz"  # nosec B101
        assert target_type == "quiz"  # nosec B101
        assert list(selected_topics) == ["renal:kidney-functions"]  # nosec B101
        assert action_kind == "follow_up_quiz"  # nosec B101
        assert generator_version == "v2"  # nosec B101
        assert normalization_version == "norm-v2"  # nosec B101
        assert include_normalization_version in {True, False}  # nosec B101
        return expected_fingerprint

    snapshot_id_value = snapshot_id
    monkeypatch.setattr(endpoints_mod, "build_selection_fingerprint", fake_build_selection_fingerprint)

    async def fake_dispatch_action(*, note_db, snapshot_row, request_body, media_db=None, publish):
        assert int(snapshot_row["id"]) == snapshot_id  # nosec B101
        assert request_body["selected_topics"] == ["renal remix"]  # nosec B101
        assert request_body["selected_topic_edits"] == [{"id": "topic-1", "label": "Renal Remix"}]  # nosec B101
        return {
            "target_service": "quiz",
            "target_type": "quiz",
            "target_id": publish(lambda: "quiz-77"),
        }

    monkeypatch.setattr(endpoints_mod, "_dispatch_follow_up_action", fake_dispatch_action)

    response = client.post(
        f"/api/v1/study-suggestions/snapshots/{snapshot_id}/actions",
        json={
            "target_service": "quiz",
            "target_type": "quiz",
            "action_kind": "follow_up_quiz",
            "selected_topic_ids": ["topic-1"],
            "selected_topic_edits": [{"id": "topic-1", "label": "Renal Remix"}],
            "manual_topic_labels": [],
            "has_explicit_selection": True,
            "generator_version": "v2",
            "force_regenerate": True,
        },
    )

    assert response.status_code == 200  # nosec B101
    assert response.json()["disposition"] == "generated"  # nosec B101
    assert response.json()["selection_fingerprint"] == expected_fingerprint  # nosec B101


def test_snapshot_actions_reopen_existing_links_written_before_normalization_version_fingerprints(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, actions_mod = _load_modules()
    existing_quiz_id = db.create_quiz(name="Existing Quiz", source_bundle_json=[])
    snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "topic_key": "renal:kidney-functions",
                    "normalization_version": "norm-v2",
                    "canonical_label": "kidney functions",
                    "display_label": "Kidney Functions",
                    "selected": True,
                }
            ]
        },
    )
    legacy_fingerprint = (
        f"snapshot_id={snapshot_id}|target_service=quiz|target_type=quiz|"
        "topics=renal:kidney-functions|action_kind=follow_up_quiz|generator_version=v1"
    )
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=snapshot_id,
        target_service="quiz",
        target_type="quiz",
        target_id=str(existing_quiz_id),
        selection_fingerprint=legacy_fingerprint,
    )

    async def fake_dispatch_action(*, note_db, snapshot_row, request_body, media_db=None, publish):
        assert int(snapshot_row["id"]) == snapshot_id  # nosec B101
        return {
            "target_service": "quiz",
            "target_type": "quiz",
            "target_id": publish(lambda: "quiz-generated"),
        }

    monkeypatch.setattr(endpoints_mod, "_dispatch_follow_up_action", fake_dispatch_action)

    response = client.post(
        f"/api/v1/study-suggestions/snapshots/{snapshot_id}/actions",
        json={
            "target_service": "quiz",
            "target_type": "quiz",
            "action_kind": "follow_up_quiz",
            "selected_topic_ids": ["topic-1"],
            "generator_version": "v1",
            "force_regenerate": False,
        },
    )

    expected_fingerprint = actions_mod.build_selection_fingerprint(
        snapshot_id=snapshot_id,
        target_service="quiz",
        target_type="quiz",
        selected_topics=["renal:kidney-functions"],
        action_kind="follow_up_quiz",
        generator_version="v1",
        normalization_version="norm-v2",
    )

    assert response.status_code == 200  # nosec B101
    assert response.json()["disposition"] == "opened_existing"  # nosec B101
    assert response.json()["target_id"] == str(existing_quiz_id)  # nosec B101
    assert response.json()["selection_fingerprint"] == expected_fingerprint  # nosec B101


def test_snapshot_actions_prefer_live_legacy_links_when_stale_current_fingerprint_rows_exist(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, actions_mod = _load_modules()
    live_deck_id = db.flashcard_store.add_deck("Live Deck", "desc")
    stale_deck_id = db.flashcard_store.add_deck("Stale Deck", "desc")
    db.flashcard_store.soft_delete_deck_by_id(stale_deck_id)
    snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="flashcards",
        activity_type="flashcard_review_session",
        anchor_type="flashcard_review_session",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "topic_key": "renal:kidney-functions",
                    "normalization_version": "norm-v2",
                    "canonical_label": "kidney functions",
                    "display_label": "Kidney Functions",
                    "selected": True,
                }
            ]
        },
    )
    current_fingerprint = actions_mod.build_selection_fingerprint(
        snapshot_id=snapshot_id,
        target_service="flashcards",
        target_type="deck",
        selected_topics=["renal:kidney-functions"],
        action_kind="follow_up_flashcards",
        generator_version="v1",
        normalization_version="norm-v2",
    )
    legacy_fingerprint = actions_mod.build_selection_fingerprint(
        snapshot_id=snapshot_id,
        target_service="flashcards",
        target_type="deck",
        selected_topics=["renal:kidney-functions"],
        action_kind="follow_up_flashcards",
        generator_version="v1",
        normalization_version="norm-v2",
        include_normalization_version=False,
    )
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=snapshot_id,
        target_service="flashcards",
        target_type="deck",
        target_id=str(stale_deck_id),
        selection_fingerprint=current_fingerprint,
    )
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=snapshot_id,
        target_service="flashcards",
        target_type="deck",
        target_id=str(live_deck_id),
        selection_fingerprint=legacy_fingerprint,
    )

    async def fake_dispatch_action(*, note_db, snapshot_row, request_body, media_db=None, publish):
        assert int(snapshot_row["id"]) == snapshot_id  # nosec B101
        return {
            "target_service": "flashcards",
            "target_type": "deck",
            "target_id": publish(lambda: "deck-generated"),
        }

    monkeypatch.setattr(endpoints_mod, "_dispatch_follow_up_action", fake_dispatch_action)

    response = client.post(
        f"/api/v1/study-suggestions/snapshots/{snapshot_id}/actions",
        json={
            "target_service": "flashcards",
            "target_type": "deck",
            "action_kind": "follow_up_flashcards",
            "selected_topic_ids": ["topic-1"],
            "generator_version": "v1",
            "force_regenerate": False,
        },
    )

    assert response.status_code == 200  # nosec B101
    assert response.json()["disposition"] == "opened_existing"  # nosec B101
    assert response.json()["target_id"] == str(live_deck_id)  # nosec B101
    assert response.json()["selection_fingerprint"] == current_fingerprint  # nosec B101


def test_snapshot_actions_reserve_conflict_rechecks_live_legacy_links_before_opening_existing(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, actions_mod = _load_modules()
    live_deck_id = db.flashcard_store.add_deck("Live Deck", "desc")
    stale_deck_id = db.flashcard_store.add_deck("Stale Deck", "desc")
    db.flashcard_store.soft_delete_deck_by_id(stale_deck_id)
    snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="flashcards",
        activity_type="flashcard_review_session",
        anchor_type="flashcard_review_session",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "topic_key": "renal:kidney-functions",
                    "normalization_version": "norm-v2",
                    "canonical_label": "kidney functions",
                    "display_label": "Kidney Functions",
                    "selected": True,
                }
            ]
        },
    )
    current_fingerprint = actions_mod.build_selection_fingerprint(
        snapshot_id=snapshot_id,
        target_service="flashcards",
        target_type="deck",
        selected_topics=["renal:kidney-functions"],
        action_kind="follow_up_flashcards",
        generator_version="v1",
        normalization_version="norm-v2",
    )
    legacy_fingerprint = actions_mod.build_selection_fingerprint(
        snapshot_id=snapshot_id,
        target_service="flashcards",
        target_type="deck",
        selected_topics=["renal:kidney-functions"],
        action_kind="follow_up_flashcards",
        generator_version="v1",
        normalization_version="norm-v2",
        include_normalization_version=False,
    )
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=snapshot_id,
        target_service="flashcards",
        target_type="deck",
        target_id=str(stale_deck_id),
        selection_fingerprint=current_fingerprint,
    )
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=snapshot_id,
        target_service="flashcards",
        target_type="deck",
        target_id=str(live_deck_id),
        selection_fingerprint=legacy_fingerprint,
    )

    def fake_reserve_generation_link(*args, **kwargs):
        raise RuntimeError("simulated reservation race")

    async def fake_dispatch_action(*, note_db, snapshot_row, request_body, media_db=None, publish):
        assert int(snapshot_row["id"]) == snapshot_id  # nosec B101
        return {
            "target_service": "flashcards",
            "target_type": "deck",
            "target_id": publish(lambda: "deck-generated"),
        }

    monkeypatch.setattr(endpoints_mod, "reserve_generation_link", fake_reserve_generation_link)
    monkeypatch.setattr(endpoints_mod, "_dispatch_follow_up_action", fake_dispatch_action)

    response = client.post(
        f"/api/v1/study-suggestions/snapshots/{snapshot_id}/actions",
        json={
            "target_service": "flashcards",
            "target_type": "deck",
            "action_kind": "follow_up_flashcards",
            "selected_topic_ids": ["topic-1"],
            "generator_version": "v1",
            "force_regenerate": False,
        },
    )

    assert response.status_code == 200  # nosec B101
    assert response.json()["disposition"] == "opened_existing"  # nosec B101
    assert response.json()["target_id"] == str(live_deck_id)  # nosec B101
    assert response.json()["selection_fingerprint"] == current_fingerprint  # nosec B101


def test_snapshot_actions_reopen_refreshed_ancestor_link_without_writing_child_alias_rows(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, actions_mod = _load_modules()
    ancestor_quiz_id = db.create_quiz(name="Ancestor Quiz", source_bundle_json=[])
    unrelated_quiz_id = db.create_quiz(name="Unrelated Quiz", source_bundle_json=[])
    original_snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "topic_key": "renal:kidney-functions",
                    "normalization_version": "norm-v2",
                    "canonical_label": "kidney functions",
                    "display_label": "Kidney Functions",
                    "selected": True,
                }
            ]
        },
    )
    fingerprint = actions_mod.build_selection_fingerprint(
        snapshot_id=original_snapshot_id,
        target_service="quiz",
        target_type="quiz",
        selected_topics=["renal:kidney-functions"],
        action_kind="follow_up_quiz",
        generator_version="v1",
        normalization_version="norm-v2",
    )
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=original_snapshot_id,
        target_service="quiz",
        target_type="quiz",
        target_id=str(ancestor_quiz_id),
        selection_fingerprint=fingerprint,
    )
    unrelated_snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "topic_key": "renal:kidney-functions",
                    "normalization_version": "norm-v2",
                    "canonical_label": "kidney functions",
                    "display_label": "Kidney Functions",
                    "selected": True,
                }
            ]
        },
    )
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=unrelated_snapshot_id,
        target_service="quiz",
        target_type="quiz",
        target_id=str(unrelated_quiz_id),
        selection_fingerprint=fingerprint,
    )
    child_snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "topic_key": "renal:kidney-functions",
                    "normalization_version": "norm-v2",
                    "canonical_label": "kidney functions",
                    "display_label": "Kidney Functions",
                    "selected": True,
                }
            ]
        },
        refreshed_from_snapshot_id=original_snapshot_id,
    )

    async def fake_dispatch_action(*, note_db, snapshot_row, request_body, media_db=None, publish):
        assert int(snapshot_row["id"]) == child_snapshot_id  # nosec B101
        return {
            "target_service": "quiz",
            "target_type": "quiz",
            "target_id": publish(lambda: "quiz-generated"),
        }

    monkeypatch.setattr(endpoints_mod, "_dispatch_follow_up_action", fake_dispatch_action)

    response = client.post(
        f"/api/v1/study-suggestions/snapshots/{child_snapshot_id}/actions",
        json={
            "target_service": "quiz",
            "target_type": "quiz",
            "action_kind": "follow_up_quiz",
            "selected_topic_ids": ["topic-1"],
            "generator_version": "v1",
            "force_regenerate": False,
        },
    )

    assert response.status_code == 200  # nosec B101
    assert response.json()["disposition"] == "opened_existing"  # nosec B101
    assert response.json()["target_id"] == str(ancestor_quiz_id)  # nosec B101
    expected_child_fingerprint = actions_mod.build_selection_fingerprint(
        snapshot_id=child_snapshot_id,
        target_service="quiz",
        target_type="quiz",
        selected_topics=["renal:kidney-functions"],
        action_kind="follow_up_quiz",
        generator_version="v1",
        normalization_version="norm-v2",
    )
    assert response.json()["selection_fingerprint"] == expected_child_fingerprint  # nosec B101

    child_link = db.execute_query(
        """
        SELECT COUNT(*) AS count
          FROM suggestion_generation_links
         WHERE snapshot_id = ? AND deleted = 0
        """,
        (child_snapshot_id,),
    ).fetchone()
    assert int(child_link["count"]) == 0  # nosec B101


def test_snapshot_actions_reopen_refreshed_ancestor_links_written_before_normalization_version_fingerprints(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, actions_mod = _load_modules()
    ancestor_quiz_id = db.create_quiz(name="Ancestor Quiz", source_bundle_json=[])
    original_snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "topic_key": "renal:kidney-functions",
                    "normalization_version": "norm-v2",
                    "canonical_label": "kidney functions",
                    "display_label": "Kidney Functions",
                    "selected": True,
                }
            ]
        },
    )
    legacy_fingerprint = (
        f"snapshot_id={original_snapshot_id}|target_service=quiz|target_type=quiz|"
        "topics=renal:kidney-functions|action_kind=follow_up_quiz|generator_version=v1"
    )
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=original_snapshot_id,
        target_service="quiz",
        target_type="quiz",
        target_id=str(ancestor_quiz_id),
        selection_fingerprint=legacy_fingerprint,
    )
    child_snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "topic_key": "renal:kidney-functions",
                    "normalization_version": "norm-v2",
                    "canonical_label": "kidney functions",
                    "display_label": "Kidney Functions",
                    "selected": True,
                }
            ]
        },
        refreshed_from_snapshot_id=original_snapshot_id,
    )

    async def fake_dispatch_action(*, note_db, snapshot_row, request_body, media_db=None, publish):
        assert int(snapshot_row["id"]) == child_snapshot_id  # nosec B101
        return {
            "target_service": "quiz",
            "target_type": "quiz",
            "target_id": publish(lambda: "quiz-generated"),
        }

    monkeypatch.setattr(endpoints_mod, "_dispatch_follow_up_action", fake_dispatch_action)

    response = client.post(
        f"/api/v1/study-suggestions/snapshots/{child_snapshot_id}/actions",
        json={
            "target_service": "quiz",
            "target_type": "quiz",
            "action_kind": "follow_up_quiz",
            "selected_topic_ids": ["topic-1"],
            "generator_version": "v1",
            "force_regenerate": False,
        },
    )

    expected_fingerprint = actions_mod.build_selection_fingerprint(
        snapshot_id=child_snapshot_id,
        target_service="quiz",
        target_type="quiz",
        selected_topics=["renal:kidney-functions"],
        action_kind="follow_up_quiz",
        generator_version="v1",
        normalization_version="norm-v2",
    )

    assert response.status_code == 200  # nosec B101
    assert response.json()["disposition"] == "opened_existing"  # nosec B101
    assert response.json()["target_id"] == str(ancestor_quiz_id)  # nosec B101
    assert response.json()["selection_fingerprint"] == expected_fingerprint  # nosec B101


def test_snapshot_actions_ignore_deleted_targets_when_reopening_existing_links(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, actions_mod = _load_modules()
    deck_id = db.flashcard_store.add_deck("Session Deck", "desc")
    snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="flashcards",
        activity_type="flashcard_review_session",
        anchor_type="flashcard_review_session",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "topic_key": "renal:kidney-functions",
                    "canonical_label": "kidney functions",
                    "display_label": "Kidney Functions",
                    "selected": True,
                }
            ]
        },
    )
    fingerprint = actions_mod.build_selection_fingerprint(
        snapshot_id=snapshot_id,
        target_service="flashcards",
        target_type="deck",
        selected_topics=["renal:kidney-functions"],
        action_kind="follow_up_flashcards",
        generator_version="v1",
    )
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=snapshot_id,
        target_service="flashcards",
        target_type="deck",
        target_id=str(deck_id),
        selection_fingerprint=fingerprint,
    )
    db.flashcard_store.soft_delete_deck_by_id(deck_id)

    monkeypatch.setattr(endpoints_mod, "build_selection_fingerprint", lambda **_: fingerprint)

    async def fake_dispatch_action(*, note_db, snapshot_row, request_body, media_db=None, publish):
        assert int(snapshot_row["id"]) == snapshot_id  # nosec B101
        return {
            "target_service": "flashcards",
            "target_type": "deck",
            "target_id": publish(lambda: "deck-999"),
        }

    monkeypatch.setattr(endpoints_mod, "_dispatch_follow_up_action", fake_dispatch_action)

    response = client.post(
        f"/api/v1/study-suggestions/snapshots/{snapshot_id}/actions",
        json={
            "target_service": "flashcards",
            "target_type": "deck",
            "action_kind": "follow_up_flashcards",
            "selected_topic_ids": ["topic-1"],
            "generator_version": "v1",
            "force_regenerate": False,
        },
    )

    assert response.status_code == 200  # nosec B101
    assert response.json()["disposition"] == "generated"  # nosec B101
    assert response.json()["target_id"] == "deck-999"  # nosec B101
    active_link = db.execute_query(
        """
        SELECT COUNT(*) AS count
          FROM suggestion_generation_links
         WHERE snapshot_id = ? AND deleted = 0
        """,
        (snapshot_id,),
    ).fetchone()
    assert int(active_link["count"]) == 1  # nosec B101


def test_snapshot_actions_ignore_deleted_ancestor_targets_in_refreshed_lineage_lookup(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, actions_mod = _load_modules()
    deleted_deck_id = db.flashcard_store.add_deck("Deleted Ancestor Deck", "desc")
    original_snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="flashcards",
        activity_type="flashcard_review_session",
        anchor_type="flashcard_review_session",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "topic_key": "renal:kidney-functions",
                    "normalization_version": "norm-v2",
                    "canonical_label": "kidney functions",
                    "display_label": "Kidney Functions",
                    "selected": True,
                }
            ]
        },
    )
    fingerprint = actions_mod.build_selection_fingerprint(
        snapshot_id=original_snapshot_id,
        target_service="flashcards",
        target_type="deck",
        selected_topics=["renal:kidney-functions"],
        action_kind="follow_up_flashcards",
        generator_version="v1",
        normalization_version="norm-v2",
    )
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=original_snapshot_id,
        target_service="flashcards",
        target_type="deck",
        target_id=str(deleted_deck_id),
        selection_fingerprint=fingerprint,
    )
    db.flashcard_store.soft_delete_deck_by_id(deleted_deck_id)
    child_snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="flashcards",
        activity_type="flashcard_review_session",
        anchor_type="flashcard_review_session",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "topic_key": "renal:kidney-functions",
                    "normalization_version": "norm-v2",
                    "canonical_label": "kidney functions",
                    "display_label": "Kidney Functions",
                    "selected": True,
                }
            ]
        },
        refreshed_from_snapshot_id=original_snapshot_id,
    )

    monkeypatch.setattr(endpoints_mod, "build_selection_fingerprint", lambda **_: fingerprint)

    async def fake_dispatch_action(*, note_db, snapshot_row, request_body, media_db=None, publish):
        assert int(snapshot_row["id"]) == child_snapshot_id  # nosec B101
        return {
            "target_service": "flashcards",
            "target_type": "deck",
            "target_id": publish(lambda: "deck-1234"),
        }

    monkeypatch.setattr(endpoints_mod, "_dispatch_follow_up_action", fake_dispatch_action)

    response = client.post(
        f"/api/v1/study-suggestions/snapshots/{child_snapshot_id}/actions",
        json={
            "target_service": "flashcards",
            "target_type": "deck",
            "action_kind": "follow_up_flashcards",
            "selected_topic_ids": ["topic-1"],
            "generator_version": "v1",
            "force_regenerate": False,
        },
    )

    assert response.status_code == 200  # nosec B101
    assert response.json()["disposition"] == "generated"  # nosec B101
    assert response.json()["target_id"] == "deck-1234"  # nosec B101


def test_snapshot_actions_generate_new_output_for_refreshed_ancestor_requests_with_manual_topic_labels(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, actions_mod = _load_modules()
    ancestor_quiz_id = db.create_quiz(name="Ancestor Quiz", source_bundle_json=[])
    original_snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "topic_key": "renal:kidney-functions",
                    "normalization_version": "norm-v2",
                    "canonical_label": "kidney functions",
                    "display_label": "Kidney Functions",
                    "selected": True,
                }
            ]
        },
    )
    fingerprint = actions_mod.build_selection_fingerprint(
        snapshot_id=original_snapshot_id,
        target_service="quiz",
        target_type="quiz",
        selected_topics=["electrolyte ladder", "renal:kidney-functions"],
        action_kind="follow_up_quiz",
        generator_version="v1",
        normalization_version="norm-v2",
    )
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=original_snapshot_id,
        target_service="quiz",
        target_type="quiz",
        target_id=str(ancestor_quiz_id),
        selection_fingerprint=fingerprint,
    )
    child_snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "topic_key": "renal:kidney-functions",
                    "normalization_version": "norm-v2",
                    "canonical_label": "kidney functions",
                    "display_label": "Kidney Functions",
                    "selected": True,
                }
            ]
        },
        refreshed_from_snapshot_id=original_snapshot_id,
    )

    async def fake_dispatch_action(*, note_db, snapshot_row, request_body, media_db=None, publish):
        assert int(snapshot_row["id"]) == child_snapshot_id  # nosec B101
        return {
            "target_service": "quiz",
            "target_type": "quiz",
            "target_id": publish(lambda: "quiz-generated"),
        }

    monkeypatch.setattr(endpoints_mod, "_dispatch_follow_up_action", fake_dispatch_action)

    response = client.post(
        f"/api/v1/study-suggestions/snapshots/{child_snapshot_id}/actions",
        json={
            "target_service": "quiz",
            "target_type": "quiz",
            "action_kind": "follow_up_quiz",
            "selected_topic_ids": ["topic-1"],
            "manual_topic_labels": [" Electrolyte Ladder "],
            "generator_version": "v1",
            "force_regenerate": False,
        },
    )

    expected_fingerprint = actions_mod.build_selection_fingerprint(
        snapshot_id=child_snapshot_id,
        target_service="quiz",
        target_type="quiz",
        selected_topics=["electrolyte ladder", "renal:kidney-functions"],
        action_kind="follow_up_quiz",
        generator_version="v1",
        normalization_version="norm-v2",
    )

    assert response.status_code == 200  # nosec B101
    assert response.json()["disposition"] == "generated"  # nosec B101
    assert response.json()["target_id"] == "quiz-generated"  # nosec B101
    assert response.json()["selection_fingerprint"] == expected_fingerprint  # nosec B101


def test_snapshot_actions_force_regenerate_replaces_active_direct_link(
    client: TestClient,
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
):
    endpoints_mod, _quizzes_mod, _flashcards_mod, _snapshot_service_mod, _jobs_mod, actions_mod = _load_modules()
    existing_quiz_id = db.create_quiz(name="Existing Quiz", source_bundle_json=[])
    snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz",
        activity_type="quiz_attempt",
        anchor_type="quiz_attempt",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={
            "topics": [
                {
                    "id": "topic-1",
                    "topic_key": "renal:kidney-functions",
                    "canonical_label": "kidney functions",
                    "display_label": "Kidney Functions",
                    "selected": True,
                }
            ]
        },
    )
    fingerprint = actions_mod.build_selection_fingerprint(
        snapshot_id=snapshot_id,
        target_service="quiz",
        target_type="quiz",
        selected_topics=["renal:kidney-functions"],
        action_kind="follow_up_quiz",
        generator_version="v1",
    )
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=snapshot_id,
        target_service="quiz",
        target_type="quiz",
        target_id=str(existing_quiz_id),
        selection_fingerprint=fingerprint,
    )

    monkeypatch.setattr(endpoints_mod, "build_selection_fingerprint", lambda **_: fingerprint)

    async def fake_dispatch_action(*, note_db, snapshot_row, request_body, media_db=None, publish):
        assert int(snapshot_row["id"]) == snapshot_id  # nosec B101
        assert request_body["force_regenerate"] is True  # nosec B101
        return {
            "target_service": "quiz",
            "target_type": "quiz",
            "target_id": publish(lambda: "quiz-99"),
        }

    monkeypatch.setattr(endpoints_mod, "_dispatch_follow_up_action", fake_dispatch_action)

    response = client.post(
        f"/api/v1/study-suggestions/snapshots/{snapshot_id}/actions",
        json={
            "target_service": "quiz",
            "target_type": "quiz",
            "action_kind": "follow_up_quiz",
            "selected_topic_ids": ["topic-1"],
            "generator_version": "v1",
            "force_regenerate": True,
        },
    )

    assert response.status_code == 200  # nosec B101
    assert response.json()["disposition"] == "generated"  # nosec B101
    assert response.json()["target_id"] == "quiz-99"  # nosec B101
    active_links = db.execute_query(
        """
        SELECT COUNT(*) AS count
          FROM suggestion_generation_links
         WHERE snapshot_id = ? AND selection_fingerprint = ? AND deleted = 0
        """,
        (snapshot_id, fingerprint),
    ).fetchone()
    assert int(active_links["count"]) == 1  # nosec B101


@pytest.mark.parametrize(
    ("labels", "saved_label", "saved_key", "expect_ancestor"),
    [
        (["Café"], "Cafe\u0301", None, True),
        (["Café"], "Cafe\u0301", "general:cafe", True),
        (["心脏", "肾脏"], "心脏", "general:general", False),
        pytest.param(
            ["肺" * 249 + "甲", "肺" * 249 + "乙"], "肺" * 249 + "甲", "general:general", False,
            id="two-in-range-labels-with-overlong-keys",
        ),
        pytest.param(
            ["肺" * 250], "肺" * 250, "general:general", True,
            id="unambiguous-legacy-overlong-key",
        ),
    ],
)
def test_refreshed_unicode_topic_selections_reopen_only_their_own_persisted_targets(
    client, db, monkeypatch, labels, saved_label, saved_key, expect_ancestor,
):
    endpoints, _, _, snapshots, _, actions = _load_modules()
    quiz_id = db.create_quiz(name="Source quiz", source_bundle_json=[])
    db.create_question(
        quiz_id=quiz_id, question_type="multiple_choice", question_text="Choose",
        options=["A", "B"], correct_answer=0, tags=labels,
    )
    anchor_id = db.start_attempt(quiz_id)["id"]
    saved_topic = {"display_label": saved_label}
    if saved_key is not None:
        saved_topic.update(id="original-topic", canonical_label=saved_label, topic_key=saved_key, normalization_version="norm-v2")
    saved_id = saved_topic.get("id", "topic-1")
    ancestor_id = db.flashcard_store.create_suggestion_snapshot(
        service="quiz", activity_type="quiz_attempt", anchor_type="quiz_attempt", anchor_id=anchor_id,
        suggestion_type="study_suggestions",
        payload_json={"topics": [saved_topic]},
        user_selection_json={
            "selected_topic_ids": [saved_id],
            "selected_topic_edits": [{"id": saved_id, "label": "My choice"}],
            "manual_topic_labels": ["Custom"],
        },
    )
    old_target = db.create_quiz(name="Saved follow-up", source_bundle_json=[])
    contract = {"target_service": "quiz", "target_type": "quiz", "action_kind": "follow_up_quiz"}
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=ancestor_id, target_service="quiz", target_type="quiz", target_id=str(old_target),
        selection_fingerprint=actions.build_selection_fingerprint(
            snapshot_id=ancestor_id, selected_topics=[saved_key or saved_label],
            normalization_version="norm-v2" if saved_key else "legacy", **contract,
        ),
    )
    original = client.post(
        f"/api/v1/study-suggestions/snapshots/{ancestor_id}/actions",
        json={**contract, "selected_topic_ids": [saved_id]},
    )
    assert original.status_code == 200, original.text  # nosec B101
    assert original.json()["disposition"] == "opened_existing"  # nosec B101
    assert original.json()["target_id"] == str(old_target)  # nosec B101
    snapshot_id = snapshots.refresh_snapshot_for_anchor(
        note_db=db, anchor_type="quiz_attempt", anchor_id=anchor_id, refreshed_from_snapshot_id=ancestor_id,
        principal=AuthPrincipal(kind="user", user_id=1, roles=["admin"], permissions=["*"], is_admin=True),
    )

    async def generate_quiz(*, note_db, snapshot_row, request_body, media_db=None, publish):
        target_id = publish(lambda: note_db.create_quiz(name=request_body["selected_topics"][0], source_bundle_json=[]))
        return {"target_type": "quiz", "target_service": "quiz", "target_id": str(target_id)}

    monkeypatch.setattr(endpoints, "_dispatch_follow_up_action", generate_quiz)
    child = db.flashcard_store.get_suggestion_snapshot(snapshot_id)
    topics = child["payload_json"]["topics"]
    assert child["user_selection_json"] == {  # nosec B101
        "selected_topic_ids": [topics[0]["id"]] if expect_ancestor else [],
        "selected_topic_edits": [{"id": topics[0]["id"], "label": "My choice"}] if expect_ancestor else [],
        "manual_topic_labels": ["Custom"],
    }
    assert {t["display_label"] for t in topics} == set(labels)  # nosec B101
    persisted_keys = {topic.get("topic_key") for topic in topics}
    assert all(isinstance(key, str) and len(key) <= 256 for key in persisted_keys)  # nosec B101
    assert len(persisted_keys) == len(labels)  # nosec B101
    assert all(topic["normalization_version"] == "norm-v3" for topic in topics)  # nosec B101
    target_ids = set()
    for topic in topics:
        path = f"/api/v1/study-suggestions/snapshots/{snapshot_id}/actions"
        selection = {**contract, "selected_topic_ids": [topic["id"]]}
        first = client.post(path, json=selection)
        assert first.status_code == 200, first.text  # nosec B101
        result = first.json()
        assert result["disposition"] == ("opened_existing" if expect_ancestor else "generated")  # nosec B101
        assert (result["target_id"] == str(old_target)) is expect_ancestor  # nosec B101
        target_ids.add(result["target_id"])
        reopened = client.post(path, json=selection).json()
        assert reopened["disposition"] == "opened_existing"  # nosec B101
        assert reopened["target_id"] == result["target_id"]  # nosec B101
    assert len(target_ids) == len(labels)  # nosec B101
