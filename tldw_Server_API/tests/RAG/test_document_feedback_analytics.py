"""Document feedback uses bounded, atomic writes on both analytics backends."""

import asyncio
import hashlib
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import feedback
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.RAG.rag_service import analytics_system
from tldw_Server_API.app.core.RAG.rag_service.analytics_db import AnalyticsDatabase

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def backend(request, tmp_path):
    if request.param == "postgres":
        config = request.getfixturevalue("pg_database_config")
    else:
        config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "analytics.db"))
    backend = DatabaseBackendFactory.create_backend(config)
    yield backend
    backend.get_pool().close_all()


@pytest.fixture
def db(backend, tmp_path):
    return AnalyticsDatabase(str(tmp_path / "analytics.db"), backend=backend)


@pytest.fixture
def system(db, monkeypatch):
    monkeypatch.setattr(analytics_system, "get_analytics_db", lambda path: db)
    return analytics_system.UnifiedFeedbackSystem()


def document_hash(document_id):
    return hashlib.sha256(document_id.encode()).hexdigest()[:16]


def rows(db):
    with db.transaction() as conn:
        return db._fetchall(conn, "SELECT * FROM document_performance ORDER BY id")


def _record_write_activity(db, monkeypatch):
    loop = asyncio.get_running_loop()
    activity = SimpleNamespace(handoffs=0, transactions=0, statements=[])
    run_in_executor = loop.run_in_executor
    transaction = db.transaction
    execute = db._execute

    def wrapped_run_in_executor(*args, **kwargs):
        activity.handoffs += 1
        return run_in_executor(*args, **kwargs)

    def wrapped_transaction(*args, **kwargs):
        activity.transactions += 1
        return transaction(*args, **kwargs)

    def wrapped_execute(conn, query, params=None):
        activity.statements.append((query, params))
        return execute(conn, query, params)

    monkeypatch.setattr(loop, "run_in_executor", wrapped_run_in_executor)
    monkeypatch.setattr(db, "transaction", wrapped_transaction)
    monkeypatch.setattr(db, "_execute", wrapped_execute)
    return activity


@pytest.mark.parametrize(("size", "writes"), [(1, 1), (100, 1), (1000, 4)])
async def test_feedback_batches_real_executor_transactions_and_statements(db, system, monkeypatch, size, writes):
    document_ids = [f"private-source-{i}" for i in range(size)]
    activity = _record_write_activity(db, monkeypatch)
    await system.submit_feedback("", "query", document_ids, [], relevance_score=4, helpful=True)

    # Each submission also writes a quality event, feedback summary, and feedback event.
    assert activity.handoffs == 4
    assert activity.transactions == 4
    document_calls = [(query, params) for query, params in activity.statements if "document_performance" in query]
    assert len(document_calls) == writes
    assert all(len(params) <= 999 for _, params in document_calls)
    found = rows(db)
    assert {row["document_hash"] for row in found} == {document_hash(i) for i in document_ids}
    assert all(
        (row["feedback_positive"], row["relevance_score_count"], row["avg_relevance_score"]) == (1, 1, 0.8)
        for row in found
    )


@pytest.mark.parametrize("order", ["ABCDF", "DFBCA", "CADFB"])
async def test_scored_votes_and_unscored_events_commute(db, system, order):
    for event in order:
        if event == "D":
            await system.record_citation_usage(["doc"], [], "apa")
        elif event == "F":
            await system.analytics.record_document_performance(document_id="doc", retrieved=True)
        else:
            score, helpful = {"A": (5, True), "B": (2, False), "C": (None, True)}[event]
            await system.submit_feedback("", "query", ["doc"], [], relevance_score=score, helpful=helpful)

    (row,) = rows(db)
    assert row["avg_relevance_score"] == pytest.approx(0.7)
    assert row["relevance_score_sum"] == pytest.approx(1.4)
    assert row["relevance_score_count"] == 2
    assert (row["retrieval_count"], row["citation_count"], row["feedback_positive"], row["feedback_negative"]) == (
        1,
        1,
        2,
        1,
    )


def test_migrates_legacy_unknown_and_duplicate_rows_exactly_once(backend, tmp_path):
    pk = "INTEGER PRIMARY KEY" if backend.backend_type == BackendType.SQLITE else "BIGSERIAL PRIMARY KEY"
    with backend.transaction() as conn:
        backend.create_tables(
            """CREATE TABLE document_performance (
                id PK_TYPE, timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP, document_hash TEXT NOT NULL,
                document_type TEXT, chunk_size INTEGER, retrieval_count INTEGER DEFAULT 0,
                avg_relevance_score REAL, citation_count INTEGER DEFAULT 0, feedback_positive INTEGER DEFAULT 0,
                feedback_negative INTEGER DEFAULT 0, last_accessed TIMESTAMP);""".replace("PK_TYPE", pk),
            connection=conn,
        )
        for doc, score, metadata in [
            ("legacy", 0.5, "oldest"),
            ("legacy", None, None),
            ("legacy", 1.0, "newer"),
            ("unknown", None, None),
        ]:
            backend.execute(
                "INSERT INTO document_performance (document_hash, document_type, avg_relevance_score,"
                " retrieval_count, citation_count, feedback_positive, feedback_negative, last_accessed)"
                " VALUES (?, ?, ?, 8, 3, 2, 1, CURRENT_TIMESTAMP)",
                (document_hash(doc), metadata, score),
                connection=conn,
            )
    path = str(tmp_path / "analytics.db")
    barrier = Barrier(3)

    def open_existing(_):
        barrier.wait(timeout=10)
        return AnalyticsDatabase(path, backend=backend)

    with ThreadPoolExecutor(max_workers=3) as pool:
        db, *_ = pool.map(open_existing, range(3))
    db.record_document_performance({"document_id": "unknown", "cited": True})
    legacy, unknown = rows(db)
    assert (legacy["document_type"], legacy["relevance_score_count"], legacy["avg_relevance_score"]) == (
        "oldest",
        2,
        0.75,
    )
    assert (
        legacy["retrieval_count"],
        legacy["citation_count"],
        legacy["feedback_positive"],
        legacy["feedback_negative"],
    ) == (24, 9, 6, 3)
    assert (unknown["avg_relevance_score"], unknown["relevance_score_count"]) == (None, 0)
    db.record_document_performance({"document_id": "unknown", "relevance_score": 0})
    db.record_document_performance({"document_id": "legacy", "relevance_score": 0})
    # Simulate a cold start against the migrated database.
    db._bootstrap_backend_schema(backend)
    legacy, unknown = rows(db)
    assert (legacy["relevance_score_count"], legacy["avg_relevance_score"]) == (3, 0.5)
    assert (unknown["relevance_score_count"], unknown["avg_relevance_score"]) == (1, 0)


def test_concurrent_overlapping_votes_converge_for_new_documents(db):
    document_ids = [str(i) for i in range(270)]
    barrier = Barrier(4)

    def vote(i):
        ids = document_ids if i % 2 else list(reversed(document_ids))
        barrier.wait(timeout=10)
        db.record_document_performance_batch(ids, {"feedback": "positive", "relevance_score": i / 4})

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(vote, range(4)))
    found = rows(db)
    assert len(found) == len(document_ids)
    assert all(
        (row["feedback_positive"], row["relevance_score_count"], row["avg_relevance_score"]) == (4, 4, 0.375)
        for row in found
    )


@pytest.mark.parametrize("fail", [True, False])
def test_explicit_retry_preserves_committed_feedback_and_atomic_analytics(db, system, tmp_path, monkeypatch, fail):
    shared_content = db.backend if db.backend_type == BackendType.POSTGRESQL else None
    user_db = CharactersRAGDB(str(tmp_path / "feedback.db"), client_id="1", backend=shared_content)
    character = user_db.add_character_card({"name": "Doc feedback", "client_id": "1"})
    conversation = user_db.add_conversation({"character_id": character, "client_id": "1"})
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(feedback.router, prefix="/feedback")
    app.dependency_overrides[feedback.get_chacha_db_for_user] = lambda: user_db
    app.dependency_overrides[feedback.get_request_user] = lambda: SimpleNamespace(id=1, username="owner")
    app.dependency_overrides[feedback.check_rate_limit] = lambda: None
    execute = db._execute
    seen = 0

    def fail_second_chunk(conn, statement, params=None):
        nonlocal seen
        if "INSERT INTO document_performance" in statement:
            seen += 1
            if fail and seen == 2:
                # Exercise the actual driver exception after the preceding chunk wrote.
                return execute(conn, "INSERT INTO document_performance (document_hash) VALUES (NULL)")
        return execute(conn, statement, params)

    monkeypatch.setattr(db, "_execute", fail_second_chunk)
    payload = {
        "conversation_id": conversation,
        "query": "what",
        "feedback_type": "helpful",
        "helpful": True,
        "document_ids": ["doc-0", *[f"doc-{index}" for index in range(251)]],
        "idempotency_key": "one-submission",
    }
    try:
        with TestClient(app) as client:
            first = client.post("/feedback/explicit", json=payload)
            retry = client.post("/feedback/explicit", json=payload)
        assert (first.status_code, retry.status_code) == (200, 200)
        feedback_id = first.json()["feedback_id"]
        assert feedback_id and retry.json()["feedback_id"] == feedback_id
        all_feedback = user_db.execute_query("SELECT id FROM conversation_feedback").fetchall()
        assert [row["id"] for row in all_feedback] == [feedback_id]
        with db.transaction() as conn:
            assert db._fetchone(conn, "SELECT COUNT(*) AS n FROM feedback_analytics")["n"] == 1
        assert seen == 2
        found = rows(db)
        assert len(found) == (0 if fail else 251)
        assert all((row["feedback_positive"], row["avg_relevance_score"]) == (1, None) for row in found)
    finally:
        user_db.close_connection()
