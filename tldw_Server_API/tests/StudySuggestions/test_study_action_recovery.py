"""Exercise interrupted follow-up actions using real owner-selected ChaCha stores."""

import asyncio
import threading
from contextlib import contextmanager

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints import study_suggestions as api
from tldw_Server_API.app.api.v1.schemas.study_suggestions import SuggestionActionRequest
from tldw_Server_API.app.core.Character_Chat import chacha_db_provider
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_errors import NotFoundError
from tldw_Server_API.app.core.StudySuggestions.actions import build_selection_fingerprint, is_pending_generation_target_id
from tldw_Server_API.app.core.Workflows.adapters.content import generation

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
def study(request, tmp_path, monkeypatch):
    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if request.param == "postgres"
        else None
    )
    db = CharactersRAGDB(str(tmp_path / "study.db"), client_id="1", backend=backend)
    try:
        deck = db.flashcard_store.add_deck("Science")
        db.flashcard_store.add_flashcard(
            {"deck_id": deck, "front": "Water freezes at 0 C.", "back": "At standard pressure."}
        )
        session = db.flashcard_store.get_or_create_flashcard_review_session(
            deck_id=deck, review_mode="due", scope_key="science", tag_filter=None
        )
        snapshot_id = db.flashcard_store.create_suggestion_snapshot(
            service="flashcards",
            activity_type="flashcard_review_session",
            anchor_type="flashcard_review_session",
            anchor_id=session["id"],
            suggestion_type="study_suggestions",
            payload_json={"topics": [{"id": "water", "display_label": "Water", "selected": True}]},
        )
        app = FastAPI()
        app.add_middleware(ChaChaOperationMiddleware)
        app.include_router(api.router)

        async def user_database(user_id: int):
            assert user_id == 1
            return db

        monkeypatch.setattr(chacha_db_provider, "get_chacha_db_for_user_id", user_database)
        app.dependency_overrides[get_request_user] = lambda: User(
            id=1, username="student", roles=["user"], is_admin=False
        )
        app.dependency_overrides[get_media_db_for_user] = lambda: None

        async def cards(**kwargs):
            return '[{"front": "Water?", "back": "Liquid."}]'

        monkeypatch.setattr(generation, "perform_chat_api_call_async", cards)
        monkeypatch.setenv("TEST_MODE", "true")
        with TestClient(app) as client:
            yield db, snapshot_id, client
    finally:
        db.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


def action(service, force=False):
    return SuggestionActionRequest(
        target_service=service,
        target_type="quiz" if service == "quiz" else "deck",
        action_kind="follow_up_quiz" if service == "quiz" else "follow_up_flashcards",
        selected_topic_ids=["water"],
        generator_version="v1",
        force_regenerate=force,
    )


def send(study, payload):
    _, snapshot_id, client = study
    return client.post(f"/study-suggestions/snapshots/{snapshot_id}/actions", json=payload.model_dump(mode="json"))


def expire(db, snapshot_id):
    with db.transaction() as conn:
        conn.execute(
            "UPDATE suggestion_generation_links SET last_modified = ? WHERE snapshot_id = ? AND target_id LIKE ?",
            ("2000-01-01T00:00:00+00:00", snapshot_id, "pending:%"),
        )


def target_counts(db):
    quizzes = db.execute_query("SELECT COUNT(*) AS n FROM quizzes WHERE deleted = FALSE", read_only=True)
    decks = db.execute_query("SELECT COUNT(*) AS n FROM decks WHERE deleted = FALSE", read_only=True)
    return quizzes.fetchone()["n"], decks.fetchone()["n"]


def test_expired_legacy_reservation_recovers_and_replays(study):
    db, snapshot_id, _ = study
    payload = action("flashcards")
    fp = build_selection_fingerprint(
        snapshot_id=snapshot_id,
        target_service="flashcards",
        target_type="deck",
        selected_topics=["water"],
        action_kind="follow_up_flashcards",
        generator_version="v1",
    )
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=snapshot_id,
        target_service="flashcards",
        target_type="deck",
        selection_fingerprint=fp,
        target_id=f"pending:{fp}",
    )
    assert send(study, payload).status_code == 409
    expire(db, snapshot_id)
    result = send(study, payload)
    assert result.status_code == 200, result.text
    assert send(study, payload).json()["target_id"] == result.json()["target_id"]
    assert target_counts(db) == (0, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("service", ["quiz", "flashcards"])
async def test_interruption_after_target_commit_reopens_original(study, monkeypatch, service):
    db, snapshot_id, _ = study
    payload = action(service)
    # Flashcards commit in the keyword publication around the snapshot lock, quizzes in the lock itself.
    owner, scope = (
        (db.flashcard_store, "suggestion_action_transaction") if service == "quiz" else (db, "_keyword_publication")
    )
    transaction = getattr(owner, scope)
    expect = (1, 1) if service == "quiz" else (0, 2)

    committed_id = None

    @contextmanager
    def interrupt_after_publication(*args, **kwargs):
        nonlocal committed_id
        with transaction(*args, **kwargs) as conn:
            yield conn
        # The first transaction only reserves the attempt. Interrupt once the target is durable.
        receipt = db.execute_query(
            "SELECT target_id FROM suggestion_generation_links WHERE snapshot_id = ? AND deleted = FALSE",
            (snapshot_id,),
            read_only=True,
        ).fetchone()
        assert receipt and receipt["target_id"]
        if not is_pending_generation_target_id(receipt["target_id"]):
            committed_id = receipt["target_id"]
            raise asyncio.CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(owner, scope, interrupt_after_publication)
        with pytest.raises(asyncio.CancelledError):
            await api.trigger_suggestion_action(snapshot_id, payload, db, None)
    assert target_counts(db) == expect
    result = send(study, payload)
    assert result.status_code == 200, result.text
    assert result.json()["disposition"] == "opened_existing"
    assert result.json()["target_id"] == committed_id
    assert target_counts(db) == expect


@pytest.mark.asyncio
async def test_active_force_and_delayed_old_publisher_are_fenced(study, monkeypatch):
    db, snapshot_id, _ = study
    payload = action("flashcards")
    entered = asyncio.Event()
    resume = asyncio.Event()
    original = generation.perform_chat_api_call_async

    async def slow_provider(**kwargs):
        entered.set()
        await resume.wait()
        return await original(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(generation, "perform_chat_api_call_async", slow_provider)
        first = asyncio.create_task(api.trigger_suggestion_action(snapshot_id, payload, db, None))
        await asyncio.wait_for(entered.wait(), 10)
        patch.setattr(generation, "perform_chat_api_call_async", original)
        try:
            assert send(study, action("flashcards", force=True)).status_code == 409
            expire(db, snapshot_id)
            successor = send(study, payload)
            assert successor.status_code == 200, successor.text
        finally:
            resume.set()
            await asyncio.wait({first}, timeout=10)
        with pytest.raises(HTTPException) as rejected:
            await first
        assert rejected.value.status_code == 409
    assert send(study, payload).json()["target_id"] == successor.json()["target_id"]
    assert target_counts(db) == (0, 2)


def test_abandoned_attempt_cannot_clear_successors_pending_marker(study):
    db, snapshot_id, _ = study
    payload = action("flashcards")
    *_, first = api._prepare_action(db, snapshot_id, payload)
    assert send(study, payload).status_code == 409
    expire(db, snapshot_id)
    *_, second = api._prepare_action(db, snapshot_id, payload)
    assert second.marker != first.marker
    api._release_failed_action(db, first)
    assert send(study, payload).status_code == 409
    with pytest.raises(HTTPException) as rejected:
        api._publish_action(db, first, lambda: pytest.fail("Stale writer ran"))
    assert rejected.value.status_code == 409
    api._release_failed_action(db, second)
    completed = send(study, payload).json()
    receipt = {
        "snapshot_id": snapshot_id,
        "target_service": "flashcards",
        "target_type": "deck",
        "selection_fingerprint": completed["selection_fingerprint"],
        "expected_target_id": completed["target_id"],
    }
    assert db.flashcard_store.finalize_suggestion_generation_link(**receipt, final_target_id="999") == 0
    db.flashcard_store.release_suggestion_generation_link_reservation(**receipt)
    assert send(study, payload).json()["target_id"] == completed["target_id"]


def test_force_preserves_existing_result_on_rollback_and_expiry(study, monkeypatch):
    db, snapshot_id, _ = study
    payload = action("flashcards")
    original = send(study, payload).json()["target_id"]

    finalize = db.flashcard_store.finalize_suggestion_generation_link

    def fail_after_cards(**kwargs):
        # The release path uses this same store method to restore the prior target.
        if kwargs["final_target_id"] == original:
            return finalize(**kwargs)
        raise RuntimeError("synthetic write failure")

    with monkeypatch.context() as patch:
        patch.setattr(db.flashcard_store, "finalize_suggestion_generation_link", fail_after_cards)
        with pytest.raises(RuntimeError, match="synthetic write failure"):
            send(study, action("flashcards", force=True))
    assert send(study, payload).json()["target_id"] == original
    assert target_counts(db) == (0, 2)
    api._prepare_action(db, snapshot_id, action("flashcards", force=True))
    expire(db, snapshot_id)
    assert send(study, payload).json()["target_id"] == original
    replacement = send(study, action("flashcards", force=True)).json()["target_id"]
    assert replacement != original
    assert send(study, payload).json()["target_id"] == replacement
    assert db.flashcard_store.get_deck(int(original))["deleted"] == 0


@pytest.mark.asyncio
async def test_cancelled_provider_releases_its_own_attempt(study, monkeypatch):
    db, snapshot_id, _ = study
    entered = asyncio.Event()

    async def wait_for_cancellation(**kwargs):
        entered.set()
        await asyncio.Event().wait()

    payload = action("flashcards")
    with monkeypatch.context() as patch:
        patch.setattr(generation, "perform_chat_api_call_async", wait_for_cancellation)
        task = asyncio.create_task(api.trigger_suggestion_action(snapshot_id, payload, db, None))
        await asyncio.wait_for(entered.wait(), 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert target_counts(db) == (0, 1)
    assert send(study, payload).status_code == 200
    assert target_counts(db) == (0, 2)


def test_followup_publication_requires_still_live_owned_snapshot(study):
    db, snapshot_id, _ = study
    *_, claim = api._prepare_action(db, snapshot_id, action("flashcards"))
    with db.transaction() as conn:
        conn.execute("UPDATE suggestion_snapshots SET deleted = TRUE WHERE id = ?", (snapshot_id,))
    with pytest.raises(NotFoundError):
        api._publish_action(db, claim, lambda: pytest.fail("Deleted snapshot published a target"))
    assert target_counts(db) == (0, 1)


def test_slow_generation_can_finish_if_nobody_reclaimed_its_attempt(study):
    db, snapshot_id, _ = study
    *_, claim = api._prepare_action(db, snapshot_id, action("flashcards"))
    expire(db, snapshot_id)
    target = api._publish_action(db, claim, lambda: db.flashcard_store.add_deck("Slow result"))
    assert send(study, action("flashcards")).json()["target_id"] == str(target)


@pytest.mark.asyncio
async def test_cancelled_prepare_releases_a_claim_committed_before_return(study, monkeypatch):
    db, snapshot_id, _ = study
    payload = action("flashcards")
    transaction = db.flashcard_store.suggestion_action_transaction
    committed = threading.Event()
    return_to_caller = threading.Event()

    @contextmanager
    def delay_return(snapshot):
        with transaction(snapshot):
            yield
        committed.set()
        assert return_to_caller.wait(10)

    with monkeypatch.context() as patch:
        patch.setattr(db.flashcard_store, "suggestion_action_transaction", delay_return)
        first = asyncio.create_task(api.trigger_suggestion_action(snapshot_id, payload, db, None))
        try:
            assert await asyncio.to_thread(committed.wait, 10)
            first.cancel()
        finally:
            return_to_caller.set()
        with pytest.raises(asyncio.CancelledError):
            await first
    result = send(study, payload)
    assert result.status_code == 200, result.text
    assert target_counts(db) == (0, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("service", ["quiz", "flashcards"])
async def test_cancel_during_atomic_publication_preserves_committed_target(study, monkeypatch, service):
    db, snapshot_id, _ = study
    payload = action(service)
    original = db.flashcard_store.finalize_suggestion_generation_link
    writing = threading.Event()
    complete = threading.Event()

    def pause_before_receipt(**kwargs):
        writing.set()
        assert complete.wait(10)
        return original(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(db.flashcard_store, "finalize_suggestion_generation_link", pause_before_receipt)
        first = asyncio.create_task(api.trigger_suggestion_action(snapshot_id, payload, db, None))
        try:
            assert await asyncio.to_thread(writing.wait, 10)
            first.cancel()
        finally:
            complete.set()
        with pytest.raises(asyncio.CancelledError):
            await first
    assert send(study, payload).json()["disposition"] == "opened_existing"
    assert target_counts(db) == ((1, 1) if service == "quiz" else (0, 2))


def test_expired_versioned_marker_retires_while_reopening_older_quiz(study):
    db, snapshot_id, _ = study
    fields = {"snapshot_id": snapshot_id, "target_service": "quiz", "target_type": "quiz"}
    selection = {"selected_topics": ["water"], "action_kind": "follow_up_quiz", "generator_version": "v1"}
    current = build_selection_fingerprint(**fields, **selection)
    older = build_selection_fingerprint(**fields, **selection, include_normalization_version=False)
    target = db.create_quiz(name="Prior quiz", source_bundle_json=[])
    db.flashcard_store.create_suggestion_generation_link(**fields, selection_fingerprint=older, target_id=str(target))
    db.flashcard_store.create_suggestion_generation_link(
        **fields, selection_fingerprint=current, target_id=f"pending:{current}"
    )
    expire(db, snapshot_id)
    result = send(study, action("quiz"))
    assert result.json()["target_id"] == str(target)
    assert result.json()["disposition"] == "opened_existing"
    assert (
        db.flashcard_store.find_suggestion_generation_link_by_fingerprint(**fields, selection_fingerprint=current)
        is None
    )
    assert target_counts(db) == (1, 1)
