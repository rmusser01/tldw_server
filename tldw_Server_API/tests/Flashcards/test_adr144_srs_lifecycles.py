"""Tests for ADR-144 Flashcards SRS undo, suspend/bury/restore, versioned FSRS-5, Study Packs CRUD, and BYOK parity."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import flashcards as flashcards_endpoints
from tldw_Server_API.app.api.v1.schemas.flashcards import (
    Flashcard,
    FlashcardReviewResponse,
    FsrsSchedulerSettings,
)
from tldw_Server_API.app.core.DB_Management.backends.base import (
    BackendType,
    DatabaseError as BackendDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
)
from tldw_Server_API.app.core.DB_Management.db_errors import NotFoundError
from tldw_Server_API.app.core.Flashcards.scheduler_fsrs import (
    normalize_fsrs_settings,
    simulate_fsrs_review_transition,
)
from tldw_Server_API.app.core.Flashcards.scheduler_sm2 import parse_iso_datetime, to_iso_z


@pytest.fixture
def chacha_db(tmp_path: Path) -> CharactersRAGDB:
    db = CharactersRAGDB(db_path=str(tmp_path / "chacha_adr144.db"), client_id="test_client")
    yield db
    db.close_connection()


@pytest.mark.unit
def test_fsrs_leech_autosuspend_and_deterministic_fuzz() -> None:
    now = parse_iso_datetime("2026-04-01T12:00:00Z")
    card = {
        "uuid": "fsrs-leech-card",
        "queue_state": "review",
        "interval_days": 14,
        "repetitions": 5,
        "lapses": 7,
        "ef": 2.5,
        "last_reviewed_at": "2026-03-18T12:00:00Z",
        "due_at": "2026-04-01T12:00:00Z",
        "scheduler_state_json": "{}",
    }
    res = simulate_fsrs_review_transition(card, {"leech_threshold": 8}, 0, now=now)
    assert res["queue_state"] == "suspended"
    assert res["suspended_reason"] == "leech"
    assert res["due_at"] is None
    assert res["lapses"] == 8

    # Deterministic fuzz produces stable interval across calls
    fuzz_card = {**card, "lapses": 0, "interval_days": 40}
    r1 = simulate_fsrs_review_transition(fuzz_card, {"enable_fuzz": True}, 3, now=now)
    r2 = simulate_fsrs_review_transition(fuzz_card, {"enable_fuzz": True}, 3, now=now)
    assert r1["interval_days"] == r2["interval_days"]


@pytest.mark.unit
def test_fsrs_reference_math_and_settings_validation() -> None:
    now = parse_iso_datetime("2026-04-01T12:00:00Z")
    card = {
        "uuid": "fsrs5-card-1",
        "queue_state": "review",
        "interval_days": 10,
        "repetitions": 4,
        "lapses": 0,
        "ef": 2.5,
        "last_reviewed_at": "2026-03-22T12:00:00Z",
        "due_at": "2026-04-01T12:00:00Z",
        "scheduler_state_json": json.dumps({"stability": 10.0, "difficulty": 5.0, "retrievability": 0.9}),
    }
    good_default = simulate_fsrs_review_transition(card, {"target_retention": 0.9}, 3, now=now)
    good_strict = simulate_fsrs_review_transition(card, {"target_retention": 0.95}, 3, now=now)
    easy_default = simulate_fsrs_review_transition(card, {"target_retention": 0.9}, 5, now=now)
    again_default = simulate_fsrs_review_transition(card, {"target_retention": 0.9}, 0, now=now)

    assert good_default["interval_days"] > good_strict["interval_days"]
    assert easy_default["interval_days"] >= good_default["interval_days"]
    assert again_default["interval_days"] < good_default["interval_days"]
    assert again_default["was_lapse"] is True
    state = json.loads(good_default["scheduler_state_json"])
    assert state["fsrs_version"] == 6
    assert state["stability"] > 10.0
    assert 1.0 <= state["difficulty"] <= 10.0

    normalized = normalize_fsrs_settings({"leech_threshold": 6, "enable_fuzz": True})
    assert "fsrs_version" not in normalized
    assert normalized["leech_threshold"] == 6
    assert normalized["enable_fuzz"] is True
    parsed_schema = FsrsSchedulerSettings.model_validate(normalized)
    assert parsed_schema.leech_threshold == 6
    assert parsed_schema.enable_fuzz is True


@pytest.mark.unit
def test_atomic_review_undo_restores_card_analytics_and_session(chacha_db: CharactersRAGDB) -> None:
    deck_id = chacha_db.flashcard_store.add_deck("Undo Deck", scheduler_type="fsrs")
    card_uuid = chacha_db.flashcard_store.add_flashcard({
        "deck_id": deck_id,
        "front": "What is ATP?",
        "back": "Adenosine triphosphate",
    })
    before = chacha_db.flashcard_store.get_flashcard(card_uuid)
    assert before is not None
    assert before["queue_state"] == "new"

    reviewed = chacha_db.flashcard_store.review_flashcard(card_uuid, rating=3, answer_time_ms=1500)
    assert reviewed["repetitions"] >= 1
    session_id = reviewed["review_session_id"]
    assert session_id is not None

    summary_after_review = chacha_db.flashcard_store.get_flashcard_analytics_summary(deck_id=deck_id)
    assert summary_after_review["reviewed_today"] == 1

    undone = chacha_db.flashcard_store.undo_last_flashcard_review(card_uuid)
    assert undone["queue_state"] == before["queue_state"]
    assert undone["repetitions"] == before["repetitions"]
    assert undone["interval_days"] == before["interval_days"]
    assert undone["lapses"] == before["lapses"]
    assert undone["undone_review_id"] >= 1

    summary_after_undo = chacha_db.flashcard_store.get_flashcard_analytics_summary(deck_id=deck_id)
    assert summary_after_undo["reviewed_today"] == 0

    sessions = chacha_db.flashcard_store.list_flashcard_review_sessions(deck_id=deck_id)
    assert sessions[0]["cards_reviewed"] == 0
    assert sessions[0]["correct_count"] == 0

    # Second undo fails cleanly with ConflictError
    with pytest.raises(ConflictError):
        chacha_db.flashcard_store.undo_last_flashcard_review(card_uuid)


@pytest.mark.unit
def test_suspend_unsuspend_bury_restore_and_fsrs_schema_telemetry(chacha_db: CharactersRAGDB) -> None:
    deck_id = chacha_db.flashcard_store.add_deck("Lifecycle Deck", scheduler_type="fsrs")
    card_uuid = chacha_db.flashcard_store.add_flashcard({
        "deck_id": deck_id,
        "front": "Front Q",
        "back": "Back A",
    })
    # Review into review state
    chacha_db.flashcard_store.review_flashcard(card_uuid, rating=5)
    review_resp = chacha_db.flashcard_store.review_flashcard(card_uuid, rating=3)
    parsed_review = FlashcardReviewResponse.model_validate(review_resp)
    assert parsed_review.fsrs_state is not None
    assert parsed_review.stability is not None and parsed_review.stability > 0
    assert parsed_review.difficulty is not None and 1.0 <= parsed_review.difficulty <= 10.0

    # Suspend preserves repetitions/interval
    assert chacha_db.flashcard_store.set_flashcard_queue_state(card_uuid, "suspend") is True
    suspended_card = chacha_db.flashcard_store.get_flashcard(card_uuid)
    assert suspended_card is not None
    assert suspended_card["queue_state"] == "suspended"
    assert suspended_card["suspended_reason"] == "manual"
    assert suspended_card["repetitions"] >= 1

    # Filter suspended cards
    suspended_list = chacha_db.flashcard_store.list_flashcards(deck_id=deck_id, due_status="suspended")
    assert len(suspended_list) == 1
    parsed_card = Flashcard.model_validate(suspended_list[0])
    assert parsed_card.fsrs_state is not None

    # Analytics includes suspended count
    summary = chacha_db.flashcard_store.get_flashcard_analytics_summary(deck_id=deck_id)
    assert summary["decks"][0]["suspended"] == 1

    # Unsuspend restores review state without wiping repetitions
    assert chacha_db.flashcard_store.set_flashcard_queue_state(card_uuid, "unsuspend") is True
    unsuspended = chacha_db.flashcard_store.get_flashcard(card_uuid)
    assert unsuspended is not None
    assert unsuspended["queue_state"] == "review"
    assert unsuspended["suspended_reason"] is None
    assert unsuspended["repetitions"] >= 1

    # Bury postpones a new card out of get_next_review_card
    new_uuid = chacha_db.flashcard_store.add_flashcard({
        "deck_id": deck_id,
        "front": "New buried",
        "back": "Tomorrow",
    })
    assert chacha_db.flashcard_store.set_flashcard_queue_state(new_uuid, "bury") is True
    next_card, _ = chacha_db.get_next_review_card(deck_id=deck_id)
    assert next_card is None or next_card["uuid"] != new_uuid

    # Soft delete + server-backed Trash listing + restore
    current = chacha_db.flashcard_store.get_flashcard(new_uuid)
    assert current is not None
    assert chacha_db.flashcard_store.soft_delete_flashcard(new_uuid, current["version"]) is True
    trashed = chacha_db.flashcard_store.list_flashcards(deck_id=deck_id, only_deleted=True)
    assert [c["uuid"] for c in trashed] == [new_uuid]
    assert chacha_db.flashcard_store.restore_flashcard(new_uuid) is True
    assert chacha_db.flashcard_store.get_flashcard(new_uuid) is not None


@pytest.mark.unit
def test_study_packs_list_and_soft_delete(chacha_db: CharactersRAGDB) -> None:
    deck_id = chacha_db.flashcard_store.add_deck("Pack Deck")
    pack_id = chacha_db.flashcard_store.create_study_pack(
        title="Neuroscience Pack",
        workspace_id=None,
        deck_id=deck_id,
        source_bundle_json={"items": [{"source_type": "note", "source_id": "n-1"}]},
        generation_options_json=None,
    )
    packs = chacha_db.flashcard_store.list_study_packs()
    assert len(packs) == 1
    assert packs[0]["id"] == pack_id
    assert chacha_db.flashcard_store.count_study_packs() == 1

    assert chacha_db.flashcard_store.soft_delete_study_pack(pack_id) is True
    assert chacha_db.flashcard_store.list_study_packs() == []
    assert chacha_db.flashcard_store.count_study_packs() == 0
    # Preserves deck
    assert chacha_db.flashcard_store.get_deck(deck_id) is not None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_study_pack_generation_service_forwards_byok_credentials(chacha_db: CharactersRAGDB) -> None:
    from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
        PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
    )
    from tldw_Server_API.app.core.StudyPacks.generation_service import StudyPackGenerationService

    sentinel_creds = object()
    service = StudyPackGenerationService(
        note_db=chacha_db,
        media_db=None,
        provider="openai",
        model="gpt-4o-mini",
        provider_credentials=sentinel_creds,
    )
    mock_call = AsyncMock(return_value={"choices": [{"message": {"content": '{"cards":[]}'}, "finish_reason": "stop"}]})
    with patch(
        "tldw_Server_API.app.core.StudyPacks.generation_service.perform_chat_api_call_async",
        mock_call,
    ):
        await service._call_generation_model(system_prompt="sys", user_prompt="usr")

    assert mock_call.await_count == 1
    assert mock_call.await_args.kwargs.get(PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY) is sentinel_creds


def _build_flashcards_test_client(db: CharactersRAGDB, *, state_user_id: int | str | None = None) -> TestClient:
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)

    @app.middleware("http")
    async def _attach_user_state(request, call_next):
        if state_user_id is not None:
            request.state.user_id = state_user_id
        return await call_next(request)

    app.include_router(flashcards_endpoints.router, prefix="/api/v1")
    app.dependency_overrides[flashcards_endpoints.get_chacha_db_for_user] = lambda: db
    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.unit
def test_set_flashcard_queue_state_edge_cases(chacha_db: CharactersRAGDB) -> None:
    deck_id = chacha_db.flashcard_store.add_deck("Queue Edge Deck")

    # Invalid action raises InputError
    new_uuid = chacha_db.flashcard_store.add_flashcard({"deck_id": deck_id, "front": "Q1", "back": "A1"})
    with pytest.raises(InputError):
        chacha_db.flashcard_store.set_flashcard_queue_state(new_uuid, "invalid_action")

    # Missing card returns False (not ConflictError)
    assert chacha_db.flashcard_store.set_flashcard_queue_state("missing-card-uuid", "suspend") is False
    assert chacha_db.flashcard_store.restore_flashcard("missing-card-uuid") is False
    with pytest.raises(NotFoundError):
        chacha_db.flashcard_store.undo_last_flashcard_review("missing-card-uuid")

    # Idempotent unsuspend on an active card does not bump version or stamp due_at
    before_new = chacha_db.flashcard_store.get_flashcard(new_uuid)
    assert before_new is not None
    assert chacha_db.flashcard_store.set_flashcard_queue_state(new_uuid, "unsuspend") is True
    after_noop = chacha_db.flashcard_store.get_flashcard(new_uuid)
    assert after_noop is not None
    assert after_noop["version"] == before_new["version"]
    assert after_noop["due_at"] is None

    # Suspend a learning card clears step_index; unsuspend with 0 reps restores 'new' with due_at=None
    learning_uuid = chacha_db.flashcard_store.add_flashcard({
        "deck_id": deck_id,
        "front": "Q2",
        "back": "A2",
        "queue_state": "learning",
        "step_index": 1,
    })
    assert chacha_db.flashcard_store.set_flashcard_queue_state(learning_uuid, "suspend") is True
    suspended_learning = chacha_db.flashcard_store.get_flashcard(learning_uuid)
    assert suspended_learning is not None
    assert suspended_learning["queue_state"] == "suspended"
    assert suspended_learning["step_index"] is None
    assert suspended_learning["suspended_reason"] == "manual"

    # Cannot bury or unbury a suspended card
    with pytest.raises(ConflictError):
        chacha_db.flashcard_store.set_flashcard_queue_state(learning_uuid, "bury")
    with pytest.raises(ConflictError):
        chacha_db.flashcard_store.set_flashcard_queue_state(learning_uuid, "unbury")

    assert chacha_db.flashcard_store.set_flashcard_queue_state(learning_uuid, "unsuspend") is True
    unsuspended_new = chacha_db.flashcard_store.get_flashcard(learning_uuid)
    assert unsuspended_new is not None
    assert unsuspended_new["queue_state"] == "new"
    assert unsuspended_new["step_index"] is None
    assert unsuspended_new["due_at"] is None

    # Burying a card due far in the future never pulls due_at backward
    far_future = to_iso_z(datetime.now(timezone.utc) + timedelta(days=30))
    future_uuid = chacha_db.flashcard_store.add_flashcard({
        "deck_id": deck_id,
        "front": "Q3",
        "back": "A3",
        "queue_state": "review",
        "repetitions": 3,
        "interval_days": 30,
        "due_at": far_future,
    })
    assert chacha_db.flashcard_store.set_flashcard_queue_state(future_uuid, "bury") is True
    still_future = chacha_db.flashcard_store.get_flashcard(future_uuid)
    assert still_future is not None
    assert still_future["due_at"] == far_future

    # Bury then unbury a new card restores due_at=None so get_next_review_card sees it again
    assert chacha_db.flashcard_store.set_flashcard_queue_state(new_uuid, "bury") is True
    assert chacha_db.flashcard_store.get_flashcard(new_uuid)["due_at"] is not None
    assert chacha_db.flashcard_store.set_flashcard_queue_state(new_uuid, "unbury") is True
    assert chacha_db.flashcard_store.get_flashcard(new_uuid)["due_at"] is None


@pytest.mark.unit
def test_flashcards_endpoints_map_404_vs_409_accurately(chacha_db: CharactersRAGDB) -> None:
    deck_id = chacha_db.flashcard_store.add_deck("HTTP Mapping Deck")
    card_uuid = chacha_db.flashcard_store.add_flashcard({"deck_id": deck_id, "front": "Q", "back": "A"})

    with _build_flashcards_test_client(chacha_db) as client:
        # Missing cards map to 404 (not 409)
        assert client.post("/api/v1/flashcards/nonexistent-uuid/state", json={"action": "suspend"}).status_code == 404
        assert client.post("/api/v1/flashcards/nonexistent-uuid/restore", json={}).status_code == 404
        assert client.post("/api/v1/flashcards/nonexistent-uuid/undo-last-review").status_code == 404

        # Existing card conflicts map to 409
        assert client.post(f"/api/v1/flashcards/{card_uuid}/undo-last-review").status_code == 409
        assert client.post(
            f"/api/v1/flashcards/{card_uuid}/state",
            json={"action": "suspend", "expected_version": 999},
        ).status_code == 409
        assert client.post(f"/api/v1/flashcards/{card_uuid}/state", json={"action": "suspend"}).status_code == 200
        assert client.post(f"/api/v1/flashcards/{card_uuid}/state", json={"action": "bury"}).status_code == 409


@pytest.mark.unit
def test_backend_database_errors_wrap_as_characters_rag_db_error(chacha_db: CharactersRAGDB) -> None:
    deck_id = chacha_db.flashcard_store.add_deck("PG Error Deck")
    card_uuid = chacha_db.flashcard_store.add_flashcard({"deck_id": deck_id, "front": "Q", "back": "A"})

    class _FailingSavepoint:
        def __enter__(self):
            raise BackendDatabaseError("simulated postgres failure")

        def __exit__(self, exc_type, exc, tb):
            return False

    with patch.object(chacha_db.flashcard_store._ctx, "savepoint_transaction", return_value=_FailingSavepoint()):
        with pytest.raises(CharactersRAGDBError):
            chacha_db.flashcard_store.set_flashcard_queue_state(card_uuid, "suspend")
        with pytest.raises(CharactersRAGDBError):
            chacha_db.flashcard_store.restore_flashcard(card_uuid)
        with pytest.raises(CharactersRAGDBError):
            chacha_db.flashcard_store.undo_last_flashcard_review(card_uuid)


@pytest.mark.unit
def test_list_decks_shared_with_me_fails_closed_and_pg_predicate_is_safe(chacha_db: CharactersRAGDB) -> None:
    owned_deck_id = chacha_db.flashcard_store.add_deck("Owned Private Deck")
    shared_deck_id = chacha_db.flashcard_store.add_deck("Shared With User 42")
    chacha_db.flashcard_store.upsert_deck_share(shared_deck_id, user_id=42, shared_by=1, role="viewer")

    # Without a resolvable user_id, shared_with_me=true must fail closed (return []) rather than leaking owned decks
    with _build_flashcards_test_client(chacha_db, state_user_id=None) as client:
        resp = client.get("/api/v1/flashcards/decks", params={"shared_with_me": True})
        assert resp.status_code == 200
        assert resp.json() == []

    # Non-integer / non-positive user_id also fails closed
    with _build_flashcards_test_client(chacha_db, state_user_id="not-an-int") as client:
        assert client.get("/api/v1/flashcards/decks", params={"shared_with_me": True}).json() == []
    with _build_flashcards_test_client(chacha_db, state_user_id=0) as client:
        assert client.get("/api/v1/flashcards/decks", params={"shared_with_me": True}).json() == []

    # Valid user_id returns only decks shared with that user
    with _build_flashcards_test_client(chacha_db, state_user_id=42) as client:
        resp = client.get("/api/v1/flashcards/decks", params={"shared_with_me": True})
        assert resp.status_code == 200
        assert [row["id"] for row in resp.json()] == [shared_deck_id]
        assert owned_deck_id not in [row["id"] for row in resp.json()]

    # Verify PostgreSQL SQL predicates for both owner-scoped and cross-owner shared queries
    captured: list[tuple[str, tuple]] = []
    mock_cursor = MagicMock()
    mock_cursor.fetchall.return_value = []

    def _capture_query(sql: str, params: tuple, **_kwargs):
        captured.append((sql, params))
        return mock_cursor

    with (
        patch.object(
            type(chacha_db.flashcard_store._ctx),
            "backend_type",
            new_callable=PropertyMock,
            return_value=BackendType.POSTGRESQL,
        ),
        patch.object(chacha_db.flashcard_store._ctx, "execute_query", side_effect=_capture_query),
    ):
        # Owner-scoped call retains d.client_id = ? AND ds.client_id = d.client_id AND d.deleted = FALSE
        chacha_db.flashcard_store.list_decks(shared_with_user_id=42)
        owner_sql, owner_params = captured[-1]
        assert "ds.client_id = d.client_id" in owner_sql
        assert "d.client_id = ?" in owner_sql
        assert "d.deleted = FALSE" in owner_sql
        assert "d.deleted = 0" not in owner_sql
        assert owner_params[:2] == (42, "test_client")

        # Cross-owner shared_with_me call drops d.client_id = ? while keeping ds.client_id = d.client_id & ds.user_id = ?
        chacha_db.flashcard_store.list_decks(shared_with_user_id=42, include_cross_owner_shares=True)
        cross_sql, cross_params = captured[-1]
        assert "ds.user_id = ?" in cross_sql
        assert "ds.client_id = d.client_id" in cross_sql
        assert "d.client_id = ?" not in cross_sql
        assert "d.deleted = FALSE" in cross_sql
        assert cross_params[0] == 42
