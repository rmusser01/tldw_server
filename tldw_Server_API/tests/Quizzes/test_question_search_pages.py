"""Check the question-search page returned by the REST and MCP adapters."""

import asyncio
from contextlib import contextmanager

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import quizzes
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.quizzes_module import QuizzesModule


@contextmanager
def search_clients(open_db, monkeypatch):
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(quizzes.router, prefix="/api/v1")

    def provide_db():
        db = open_db()
        try:
            yield db
        finally:
            db.close_all_connections()

    app.dependency_overrides[quizzes.get_chacha_db_for_user] = provide_db
    module = QuizzesModule(ModuleConfig(name="quizzes", description="Search contract"))
    monkeypatch.setattr(module, "_open_db", lambda _: open_db())
    with TestClient(app) as client:

        def pages(quiz_id, **params):
            rest = client.get(f"/api/v1/quizzes/{quiz_id}/questions", params=params)
            assert rest.status_code == 200, rest.text
            mcp = asyncio.run(module.execute_tool("quizzes.questions.list", {"quiz_id": quiz_id, **params}))
            body = rest.json()
            return (
                (body["items"], body["count"], body["has_more"], body["next_offset"]),
                (mcp["questions"], mcp["total"], mcp["has_more"], mcp["next_offset"]),
            )

        yield pages


def test_empty_postgres_tokens_return_empty_pages_without_a_search_query(tmp_path, monkeypatch):
    # A named parent is the only DB lookup needed before the real PostgreSQL normalizer
    # returns no tokens. Fail on any attempt to execute a question search.
    db = CharactersRAGDB(str(tmp_path / "quiz.db"), client_id="101")
    quiz_id = db.create_quiz(name="Stored quiz", client_id="101")
    parent = db.get_quiz(quiz_id)
    monkeypatch.setattr(CharactersRAGDB, "backend_type", property(lambda _: BackendType.POSTGRESQL))
    monkeypatch.setattr(db, "get_quiz", lambda *_args, **_kwargs: parent)
    monkeypatch.setattr(db, "execute_query", lambda *_args, **_kwargs: pytest.fail("unexpected question query"))
    with search_clients(lambda: db, monkeypatch) as pages:
        assert pages(quiz_id, q="   ", offset=4) == (([], 0, False, None), ([], 0, False, None))


@pytest.mark.parametrize("backend", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def test_question_search_pagination_and_answer_visibility(backend, tmp_path, request, monkeypatch):
    if backend == "postgres":
        config = request.getfixturevalue("pg_database_config")

        def open_db():
            return CharactersRAGDB(":memory:", client_id="101", backend=DatabaseBackendFactory.create_backend(config))
    else:

        def open_db():
            return CharactersRAGDB(str(tmp_path / "quizzes.db"), client_id="101")

    db = open_db()
    try:
        quiz_id = db.create_quiz(name="Biology", client_id="101")
        for index, text in enumerate(("Bird feathers?", "Bird anatomy?", "Other topic?")):
            db.create_question(
                quiz_id=quiz_id,
                question_type="true_false",
                question_text=text,
                correct_answer=True,
                client_id="101",
                order_index=index,
            )
    finally:
        db.close_all_connections()

    with search_clients(open_db, monkeypatch) as pages:
        if backend == "postgres":
            assert pages(quiz_id, q="   ", offset=4) == (([], 0, False, None), ([], 0, False, None))
        for items, count, more, next_offset in pages(quiz_id, q="bird", limit=1):
            assert (count, more, next_offset) == (2, True, 1)
            assert items[0]["question_text"] == "Bird feathers?"
            assert "correct_answer" not in items[0]
        for items, count, more, next_offset in pages(quiz_id, q="bird", limit=1, offset=1, include_answers=True):
            assert (count, more, next_offset) == (2, False, None)
            assert items[0]["question_text"] == "Bird anatomy?"
            assert str(items[0]["correct_answer"]).lower() == "true"
        assert pages(quiz_id, q="penguin") == (([], 0, False, None), ([], 0, False, None))
