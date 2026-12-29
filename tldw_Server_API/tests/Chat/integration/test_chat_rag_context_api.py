"""Mounted Chat API tests for message-bound Knowledge QA citations."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import chat
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def db(request, tmp_path):
    """Use the real chat store and the project's isolated PostgreSQL fixture."""
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    store = CharactersRAGDB(tmp_path / "chat.db", client_id="1", backend=backend)
    try:
        yield store
    finally:
        store.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


@pytest.fixture
def client(db):
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(chat.router, prefix="/api/v1/chat")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=1)
    with TestClient(app) as client:
        yield client


def _payload(message_id: str) -> dict:
    return {
        "message_id": message_id,
        "rag_context": {
            "search_query": "Which report?",
            "citations": [{"index": 1, "documentId": "report"}],
        },
    }


def test_mismatched_ids_leave_both_messages_unchanged(client, db):
    conversation = db.add_conversation({"client_id": "1", "title": "Two answers"})
    first, second = [
        db.add_message({"conversation_id": conversation, "sender": "assistant", "content": text})
        for text in ("First answer", "Second answer")
    ]
    db.set_message_rag_context(first, {"search_query": "Earlier search"})
    assert db.get_message_rag_context(first) == {"search_query": "Earlier search"}
    before = [db.get_message_metadata(mid) for mid in (first, second)]

    response = client.post(f"/api/v1/chat/messages/{first}/rag-context", json=_payload(second))

    assert response.status_code == 400, response.text
    assert response.json() == {"detail": "Body message_id must match the path message_id"}
    assert [db.get_message_metadata(mid) for mid in (first, second)] == before


@pytest.mark.parametrize("timestamp", [None, "2026-01-02T03:04:05Z"])
def test_matching_ids_preserve_citations_and_search_time(client, db, timestamp):
    conversation = db.add_conversation({"client_id": "1", "title": "Answer"})
    mid = db.add_message({"conversation_id": conversation, "sender": "assistant", "content": "Answer [1]"})
    payload = _payload(mid)
    if timestamp:
        payload["rag_context"]["timestamp"] = timestamp

    start = datetime.now(timezone.utc)
    response = client.post(f"/api/v1/chat/messages/{mid}/rag-context", json=payload)
    end = datetime.now(timezone.utc)

    assert response.status_code == 200, response.text
    assert response.json() == {"success": True, "message_id": mid, "error": None}
    stored = db.get_message_rag_context(mid)
    assert stored["citations"] == payload["rag_context"]["citations"]
    if timestamp:
        assert stored["timestamp"] == timestamp
    else:
        assert start <= datetime.fromisoformat(stored["timestamp"]) <= end


def test_matching_ids_still_require_ownership_and_exact_workspace(client, db):
    db.workspace_store.upsert_workspace("ws-1", "Research")
    conversation = db.add_conversation(
        {"client_id": "1", "title": "Research", "scope_type": "workspace", "workspace_id": "ws-1"}
    )
    mid = db.add_message({"conversation_id": conversation, "sender": "assistant", "content": "Answer"})
    path = f"/api/v1/chat/messages/{mid}/rag-context"
    payload = _payload(mid)
    scope = {"scope_type": "workspace", "workspace_id": "ws-1"}

    assert client.post(path, json=payload).status_code == 404
    assert client.post(path, json=payload, params={"scope_type": "workspace"}).status_code == 400
    assert client.post(path, json=payload, params={**scope, "workspace_id": "ws-2"}).status_code == 404
    client.app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=2)
    assert client.post(path, json=payload, params=scope).status_code == 403
    assert db.get_message_rag_context(mid) is None

    client.app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=1)
    assert client.post(path, json=payload, params=scope).status_code == 200
    assert db.get_message_rag_context(mid)["search_query"] == "Which report?"
