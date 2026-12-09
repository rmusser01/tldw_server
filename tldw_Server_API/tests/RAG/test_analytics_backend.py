from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import threading
from typing import Any, List, Tuple
from unittest.mock import AsyncMock, MagicMock

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.RAG.rag_service.analytics_db import AnalyticsDatabase
from tldw_Server_API.app.core.RAG.rag_service.analytics_system import UnifiedFeedbackSystem, UserFeedbackStore


@pytest.mark.parametrize("backend", [BackendType.SQLITE, BackendType.POSTGRESQL])
def test_user_feedback_store_construction_does_not_touch_database(backend) -> None:
    db = MagicMock(backend_type=backend)
    assert UserFeedbackStore(db).db is db
    assert db.mock_calls == []


@pytest.mark.asyncio
async def test_feedback_idempotency_claim_finalize_roundtrip_sqlite(tmp_path: Path) -> None:
    db = CharactersRAGDB(tmp_path / "feedback-idempotency.sqlite", client_id="1")
    try:
        store = UserFeedbackStore(db)
        reserved, record = await store.claim_idempotency(
            "idem:test-key",
            ["missing_details"],
            "Initial note",
            ttl_seconds=300,
        )
        assert reserved is True
        assert record["feedback_id"] is None
        assert record["pending"] is True

        reserved_again, record_again = await store.claim_idempotency(
            "idem:test-key",
            [],
            None,
            ttl_seconds=300,
        )
        assert reserved_again is False
        assert record_again["pending"] is True

        await store.update_idempotency(
            "idem:test-key",
            ["missing_details", "incorrect_information"],
            "Merged note",
        )
        character_id = db.add_character_card({"name": "Roundtrip Test", "description": "Fixture"})
        conversation_id = db.add_conversation({"character_id": character_id, "title": "Roundtrip"})
        feedback_id = await store.add_feedback(conversation_id, "query", [], [], issues=["missing_details"])
        issues, notes, has_pending_merge = await store.finalize_idempotency(
            "idem:test-key",
            feedback_id,
            ["missing_details"],
            "Initial note",
        )
        assert set(issues) == {"missing_details", "incorrect_information"}
        assert notes == "Merged note"
        assert has_pending_merge is True

        reserved_final, record_final = await store.claim_idempotency(
            "idem:test-key",
            [],
            None,
            ttl_seconds=300,
        )
        assert reserved_final is False
        assert record_final["feedback_id"] == feedback_id
        assert record_final["pending"] is False
    finally:
        db.close_connection()


def test_record_search_sqlite_writes_row(tmp_path: Path) -> None:
    db_path = tmp_path / "analytics.sqlite"
    analytics = AnalyticsDatabase(str(db_path))
    try:
        analytics.record_search(
            {
                "query": "backend coverage",
                "results_count": 3,
                "response_time_ms": 42,
                "cache_hit": False,
            }
        )
        conn = analytics.backend.connect()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT query_hash, results_count FROM search_analytics")
            row = cursor.fetchone()
            assert row is not None
            assert row[1] == 3
        finally:
            conn.close()
    finally:
        analytics.close()


def test_record_search_postgres_calls_backend_execute() -> None:

    analytics = AnalyticsDatabase.__new__(AnalyticsDatabase)
    analytics._local = threading.local()
    analytics._backend = MagicMock()
    analytics._backend.backend_type = BackendType.POSTGRESQL

    calls: List[Tuple[str, Any]] = []

    def transaction_factory():

        @contextmanager
        def _ctx():
            yield object()

        return _ctx()

    analytics.transaction = transaction_factory  # type: ignore[assignment]

    def record_execute(_conn: Any, query: str, params: Any = None):
        calls.append((query, params))
        return MagicMock()

    analytics._execute = MagicMock(side_effect=record_execute)  # type: ignore[attr-defined]

    analytics.record_search(
        {
            "query": "backend coverage",
            "results_count": 3,
            "response_time_ms": 42,
            "cache_hit": True,
        }
    )

    analytics._execute.assert_called_once()
    inserted_query = calls[0][0]
    assert "INSERT INTO search_analytics" in inserted_query
    assert "%s" in inserted_query


def test_record_event_sqlite_writes_row(tmp_path: Path) -> None:
    db_path = tmp_path / "analytics.sqlite"
    analytics = AnalyticsDatabase(str(db_path))
    try:
        analytics.record_event(
            {
                "event_type": "feedback",
                "query_hash": "abc123",
                "metrics": {"rank": 2, "dwell_ms": 3000},
            }
        )
        conn = analytics.backend.connect()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT event_type, query_hash, metrics FROM analytics_events")
            row = cursor.fetchone()
            assert row is not None
            assert row[0] == "feedback"
            assert row[1] == "abc123"
        finally:
            conn.close()
    finally:
        analytics.close()


@pytest.fixture
def feedback_system() -> UnifiedFeedbackSystem:
    """A feedback system with analytics enabled and every analytics write mocked."""
    system = UnifiedFeedbackSystem.__new__(UnifiedFeedbackSystem)
    system.enable_analytics = True
    system.analytics = MagicMock()
    system.user_feedback = None
    system.analytics.record_search_quality = AsyncMock(return_value=True)
    system.analytics.record_document_performance_batch = AsyncMock(return_value=True)
    system.analytics.record_feedback = AsyncMock(return_value=True)
    system.analytics.record_event = AsyncMock(return_value=True)
    return system


@pytest.mark.asyncio
async def test_submit_feedback_maps_issues_to_analytics(feedback_system: UnifiedFeedbackSystem) -> None:
    system = feedback_system

    await system.submit_feedback(
        conversation_id="",
        query="reset auth",
        document_ids=[],
        chunk_ids=[],
        feedback_type="report",
        issues=["missing_details"],
        user_notes="Need the new flow",
        session_id="sess-1",
    )

    system.analytics.record_feedback.assert_awaited()
    payload = system.analytics.record_feedback.await_args.args[0]
    assert payload["feedback_type"] == "report"
    assert payload["categories"] == ["missing_details"]
    assert payload["improvement_areas"] == ["missing_details"]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(("stars", "stored"), [(1, 0.2), (5, 1.0)])
async def test_submit_feedback_keeps_stars_over_five_for_stored_trends(
    feedback_system: UnifiedFeedbackSystem, stars: int, stored: float
) -> None:
    """1 and 5 stars store as 0.2 and 1.0: stored analytics history uses stars/5 (TASK-13371)."""
    system = feedback_system

    await system.submit_feedback(
        conversation_id="",
        query="q",
        document_ids=["doc-1"],
        chunk_ids=[],
        relevance_score=stars,
    )

    assert system.analytics.record_search_quality.await_args.kwargs["relevance_score"] == stored
    ids, doc = system.analytics.record_document_performance_batch.await_args.args
    assert ids == ["doc-1"]
    assert doc["relevance_score"] == stored
