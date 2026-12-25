"""Exercise the conversation bibliography with real message and metadata storage."""

import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def citation_db(request, tmp_path):
    """Use a per-test database and the normal ChaCha query adapters."""
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(str(tmp_path / "citations.db"), client_id="1", backend=backend)
    try:
        yield db
    finally:
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


@pytest.fixture
def citation_client(citation_db):
    """Use the production route with a local owner database."""
    from tldw_Server_API.app.api.v1.endpoints import chat

    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(chat.router, prefix="/api/v1/chat")
    app.dependency_overrides[chat.get_chacha_db_for_user] = lambda: citation_db
    app.dependency_overrides[chat.get_request_user] = lambda: SimpleNamespace(id=1)
    with TestClient(app) as client:
        yield client


def _messages(db: CharactersRAGDB, conversation: str, ids: list[str]) -> None:
    """Tie both sort timestamps so that message ID determines order."""
    with db.transaction():
        db.execute_many(
            """INSERT INTO messages
               (id, conversation_id, sender, content, timestamp, last_modified, client_id)
               VALUES (?, ?, 'assistant', 'response', '2026-01-01 01:02:03', '2026-01-01 01:02:04', '1')""",
            [(mid, conversation) for mid in ids],
        )


def test_only_citation_after_first_thousand_reaches_http(citation_db, citation_client):
    conversation = citation_db.add_conversation({"title": "Long chat"})
    _messages(citation_db, conversation, [f"m-{i:04d}" for i in range(1001)])
    citation_db.set_message_rag_context("m-1000", {"retrieved_documents": [{"id": "late"}]})
    response = citation_client.get(f"/api/v1/chat/conversations/{conversation}/citations")
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["total_count"] == 1
    assert data["citations"][0]["id"] == "late"
    assert data["citations"][0]["message_ids"] == ["m-1000"]


def test_citation_order_preserves_first_document_and_live_sources(citation_db):
    conversation = citation_db.add_conversation({"title": "Ordered"})
    _messages(citation_db, conversation, ["d", "c", "b", "a"])
    citation_db.add_message_metadata("c", tool_calls=None, extra={"unrelated": 1})
    assert citation_db.get_conversation_citations(conversation) == []
    first = {"id": "first", "title": "Original", "revision_id": "v1"}
    chunk = {"chunk_id": "second"}
    citation_db.set_message_rag_context("a", {"retrieved_documents": [first, chunk, first]})
    citation_db.set_message_rag_context("b", {"retrieved_documents": [{"id": "gone"}]})
    citation_db.set_message_rag_context("d", {"retrieved_documents": [chunk, {"id": "first"}]})
    assert citation_db.soft_delete_message("b", expected_version=1)
    timestamp = citation_db.get_message_by_id("a")["timestamp"]
    assert citation_db.get_conversation_citations(conversation) == [
        {**doc, "message_ids": ["a", "d"], "first_cited_at": timestamp} for doc in (first, chunk)
    ]
    assert citation_db.soft_delete_conversation(conversation, expected_version=1)
    assert citation_db.get_conversation_citations(conversation) == []


def test_citations_span_fetch_batches_without_merging_anonymous_sources(citation_db):
    conversation = citation_db.add_conversation({"title": "Repeated source"})
    ids = [f"m-{i:04d}" for i in range(513)]
    _messages(citation_db, conversation, ids)
    citation_db.ensure_message_metadata_table()
    documents = [{"id": "anon_0"}, {"id": "anon_0"}]
    with citation_db.transaction():
        citation_db.execute_many(
            "INSERT INTO message_metadata (message_id, extra_json) VALUES (?, ?)",
            [
                (mid, json.dumps({"rag_context": {"retrieved_documents": [{"title": mid}, *documents]}}))
                for mid in ids
            ],
        )
    citations = citation_db.get_conversation_citations(conversation)
    assert len(citations) == len(ids) + 1
    assert citations[1]["message_ids"] == ids
    assert [doc["title"] for doc in citations if "title" in doc] == ids


def test_citation_query_projects_only_metadata(citation_db, monkeypatch):
    conversation = citation_db.add_conversation({"title": "Projection"})
    _messages(citation_db, conversation, [str(i) for i in range(50)])
    citation_db.set_message_rag_context("4", {"retrieved_documents": [{"id": "source"}]})
    reads = []
    execute = citation_db.execute_query

    def trace(query, *args, **kwargs):
        sql = " ".join(query.lower().split())
        if sql.startswith("select"):
            reads.append(sql)
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(citation_db, "execute_query", trace)
    assert citation_db.get_conversation_citations(conversation)[0]["id"] == "source"
    assert len(reads) == 1, reads
    assert "message_metadata" in reads[0]
    assert all(name not in reads[0] for name in ("content", "image_", "message_images", "tool_calls", "*"))


def test_citation_storage_failure_is_not_an_empty_bibliography(citation_db, citation_client, monkeypatch):
    conversation = citation_db.add_conversation({"title": "Failure"})
    _messages(citation_db, conversation, ["one"])
    execute = citation_db.execute_query

    def unavailable(query, *args, **kwargs):
        if "message_metadata" in query.lower() and query.lstrip().lower().startswith("select"):
            raise CharactersRAGDBError("private storage details")
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(citation_db, "execute_query", unavailable)
    response = citation_client.get(f"/api/v1/chat/conversations/{conversation}/citations")
    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to retrieve citations"
    assert citation_client.get("/api/v1/chat/conversations/missing/citations").status_code == 404


def test_citations_respect_backend_conversation_ownership(citation_db):
    conversation = citation_db.add_conversation({"title": "Device or other user", "client_id": "2"})
    _messages(citation_db, conversation, ["other"])
    # Seed a second owner independently of the current owner's guarded write API.
    citation_db.ensure_message_metadata_table()
    with citation_db.transaction():
        citation_db.execute_query(
            "INSERT INTO message_metadata (message_id, extra_json) VALUES (?, ?)",
            ("other", json.dumps({"rag_context": {"retrieved_documents": [{"id": "other-doc"}]}})),
        )
    docs = citation_db.get_conversation_citations(conversation)
    # SQLite stores each owner separately. Its client ID can name another device.
    assert [doc["id"] for doc in docs] == (["other-doc"] if citation_db.backend_type == BackendType.SQLITE else [])


def test_citations_ignore_string_valued_documents_heal_dropped_table_and_close_cursor(citation_db, monkeypatch):
    conversation = citation_db.add_conversation({"title": "EdgeCases"})
    _messages(citation_db, conversation, ["str-json", "str-plain", "valid"])
    citation_db.set_message_rag_context("str-json", {"retrieved_documents": '[{"id": "phantom"}]'})
    citation_db.set_message_rag_context("str-plain", {"retrieved_documents": "not-json"})
    citation_db.set_message_rag_context("valid", {"retrieved_documents": [{"id": "real-doc"}]})

    closed = []
    real_exec = citation_db.execute_query

    class TrackingCursor:
        def __init__(self, inner):
            self._inner = inner

        def fetchmany(self, size):
            return self._inner.fetchmany(size)

        def close(self):
            closed.append(True)
            close_fn = getattr(self._inner, "close", None)
            if callable(close_fn):
                close_fn()

    def wrapped_exec(query, *args, **kwargs):
        cur = real_exec(query, *args, **kwargs)
        if "message_metadata" in query.lower() and query.lstrip().lower().startswith("select"):
            return TrackingCursor(cur)
        return cur

    monkeypatch.setattr(citation_db, "execute_query", wrapped_exec)
    docs = citation_db.get_conversation_citations(conversation)
    assert [doc["id"] for doc in docs] == ["real-doc"]
    assert closed == [True]

    # Dropping message_metadata post-init must heal transparently on SQLite
    if citation_db.backend_type == BackendType.SQLITE:
        with citation_db.transaction():
            citation_db.execute_query("DROP TABLE message_metadata")
        assert citation_db.get_conversation_citations(conversation) == []
