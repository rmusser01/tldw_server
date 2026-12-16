"""Integration tests for the chat knowledge save endpoint."""

import asyncio
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, status

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import chat
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import (
    ChaChaOperationMiddleware,
    current_operation_is_open,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    ConflictError,
    KeywordPublicationBusyError,
)
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context

pytestmark = pytest.mark.integration
SAVE_PATH = "/api/v1/chat/knowledge/save"


@pytest.fixture(params=["sqlite", "postgres"])
def knowledge_db(tmp_path, request):
    """Use a separate file or the project's restricted PostgreSQL fixture."""
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    db = CharactersRAGDB(str(tmp_path / "knowledge.db"), client_id="1", owner_user_id="1", backend=backend)
    try:
        yield db
    finally:
        db.close_all_connections()


@pytest.fixture
def snippet(knowledge_db):
    character = knowledge_db.add_character_card({"name": "Test character", "description": "A test character"})
    conversation = knowledge_db.add_conversation({"character_id": character, "title": "Test conversation"})
    message = knowledge_db.add_message({"conversation_id": conversation, "sender": "user", "content": "A fact"})
    return {
        "conversation_id": conversation,
        "message_id": message,
        "snippet": "A fact",
        "tags": ["foo"],
        "make_flashcard": True,
        "flashcard_front": "What should be remembered?",
        "flashcard_back": "A fact",
    }


def test_save_chat_knowledge_creates_note_and_flashcard(test_client, knowledge_db, snippet, auth_headers, monkeypatch):
    monkeypatch.setitem(test_client.app.dependency_overrides, get_chacha_db_for_user, lambda: knowledge_db)
    resp = test_client.post(SAVE_PATH, json=snippet, headers=auth_headers)
    assert resp.status_code == status.HTTP_201_CREATED, resp.text
    data = resp.json()
    assert (data["export_status"], data["export_job_id"]) == ("not_requested", None)
    note = knowledge_db.get_note_by_id(data["note_id"])
    card = knowledge_db.flashcard_store.get_flashcard(data["flashcard_id"])
    assert card["source_ref_id"] == data["note_id"]
    assert card["source_ref_type"] == "note"
    assert card["conversation_id"] == note["conversation_id"] == snippet["conversation_id"]
    assert card["message_id"] == note["message_id"] == snippet["message_id"]
    assert [row["keyword"] for row in knowledge_db.get_keywords_for_note(data["note_id"])] == snippet["tags"]


def test_save_chat_knowledge_retries_an_entry_conflict(test_client, knowledge_db, snippet, auth_headers, monkeypatch):
    real_transaction = knowledge_db._keyword_publication
    conflicted = False

    @contextmanager
    def busy_once(*args, **kwargs):
        nonlocal conflicted
        if not conflicted:
            conflicted = True
            raise KeywordPublicationBusyError("publication admission")
        with real_transaction(*args, **kwargs) as conn:
            yield conn

    monkeypatch.setitem(test_client.app.dependency_overrides, get_chacha_db_for_user, lambda: knowledge_db)
    monkeypatch.setattr(knowledge_db, "_keyword_publication", busy_once)
    resp = test_client.post(SAVE_PATH, json=snippet, headers=auth_headers)
    assert resp.status_code == 201, resp.text
    assert conflicted
    assert knowledge_db.count_notes() == 1
    assert len(knowledge_db.flashcard_store.list_flashcards()) == 1


def test_save_chat_knowledge_stops_after_three_busy_entries(test_client, knowledge_db, snippet, auth_headers, monkeypatch):
    """A persistently busy writer must leave the snippet and flashcard untouched."""
    attempts = []

    def busy():
        attempts.append(True)
        raise KeywordPublicationBusyError("publication admission")

    monkeypatch.setitem(test_client.app.dependency_overrides, get_chacha_db_for_user, lambda: knowledge_db)
    monkeypatch.setattr(knowledge_db, "_keyword_publication", busy)
    response = test_client.post(SAVE_PATH, json=snippet, headers=auth_headers)
    assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    assert len(attempts) == 3
    assert knowledge_db.count_notes() == 0
    assert knowledge_db.flashcard_store.list_flashcards() == []


@pytest.mark.parametrize("error_type", [RuntimeError, ConflictError])
def test_save_chat_knowledge_rolls_back_on_flashcard_error(
    test_client, knowledge_db, snippet, auth_headers, monkeypatch, error_type
):
    private_diagnostic = "private snippet from a failing flashcard driver"
    calls = []

    def failing_card(_card):
        calls.append(True)
        raise error_type(private_diagnostic)

    monkeypatch.setenv("CHAT_CONNECTORS_V2_ENABLED", "true")
    monkeypatch.setitem(test_client.app.dependency_overrides, get_chacha_db_for_user, lambda: knowledge_db)
    monkeypatch.setattr(knowledge_db.flashcard_store, "add_flashcard", failing_card)
    logs = []
    sink = chat.logger.add(logs.append, level="WARNING", format="{message}")
    try:
        resp = test_client.post(SAVE_PATH, json={**snippet, "export_to": "wiki"}, headers=auth_headers)
    finally:
        chat.logger.remove(sink)
    assert resp.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    assert resp.json().get("detail") == "Failed to save snippet"
    assert "export_job_id" not in resp.json()
    assert calls == [True]
    assert all(private_diagnostic not in message for message in logs)
    assert knowledge_db.count_notes() == 0
    assert knowledge_db.get_keyword_by_text("foo") is None
    assert knowledge_db.flashcard_store.list_flashcards() == []


@pytest.mark.asyncio
async def test_knowledge_save_keeps_one_scoped_worker_and_serves_another_request(knowledge_db, snippet, monkeypatch):
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(chat.router, prefix="/api/v1/chat")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: knowledge_db

    async def request_user():
        with scoped_context(user_id=1, team_ids=[17]):
            yield SimpleNamespace(id=1)

    app.dependency_overrides[chat.get_request_user] = request_user
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    entered = asyncio.Event()
    release = threading.Event()
    resumed = []
    operations = []
    caller_connection = knowledge_db.get_connection() if knowledge_db.backend_type == BackendType.SQLITE else None
    transaction_connections = []

    def record(stage):
        scope = get_scope()
        operations.append((stage, threading.get_ident(), scope, current_operation_is_open()))

    def trace(target, name):
        original = getattr(target, name)

        def traced(*args, **kwargs):
            record(name)
            if name == "get_conversation_by_id" and not resumed:
                loop.call_soon_threadsafe(entered.set)
                resumed.append(release.wait(timeout=4))
            return original(*args, **kwargs)

        monkeypatch.setattr(target, name, traced)

    for name in ("get_conversation_by_id", "get_message_by_id", "add_note", "link_note_to_keyword"):
        trace(knowledge_db, name)
    trace(knowledge_db.flashcard_store, "add_flashcard")
    transaction = knowledge_db._keyword_publication

    @contextmanager
    def traced_transaction(*args, **kwargs):
        record("begin")
        with transaction(*args, **kwargs) as conn:
            transaction_connections.append(conn)
            yield conn
        record("commit")

    monkeypatch.setattr(knowledge_db, "_keyword_publication", traced_transaction)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        saving = asyncio.create_task(client.post(SAVE_PATH, json=snippet))
        try:
            await asyncio.wait_for(entered.wait(), timeout=10)
            assert (await client.get("/docs")).status_code == 200
        finally:
            release.set()
            response = await saving

    assert response.status_code == 201, response.text
    assert resumed == [True], "the second HTTP request must finish while the save is waiting"
    assert {stage for stage, *_ in operations} == {
        "get_conversation_by_id", "get_message_by_id", "begin", "add_note", "link_note_to_keyword", "add_flashcard", "commit"
    }
    threads = {thread for _, thread, _, _ in operations}
    assert len(threads) == 1 and loop_thread not in threads
    assert all(scope.user_id == 1 and scope.team_ids == [17] and active for _, _, scope, active in operations)
    if caller_connection is not None:
        assert all(conn is not caller_connection for conn in transaction_connections)
