"""Notes graph suggestion routes leave the request's checkout to its operation (W7-2 review, #3101).

Each suggestion route runs its application call on a worker thread. When the call
ended, the worker released the database connection. On PostgreSQL every request
runs in one ChaCha operation, and ``run_in_threadpool`` copies the request's
context into the worker, so that release retired the request's own connection
state and any later database call in the request raised
``ClosedChaChaOperationError``. On SQLite it closed the worker thread's
connection, which checkpoints the WAL on every suggestion call. The worker now
releases only a checkout it took for itself, as the off-loop graph build does.
"""

from __future__ import annotations

import threading

import pytest

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User
from tldw_Server_API.app.api.v1.endpoints import notes_graph_suggestions as endpoint
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration

USER = User(id=1, username="owner")


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def db(request, tmp_path):
    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if request.param == "postgres"
        else None
    )
    database = CharactersRAGDB(str(tmp_path / "suggestion-worker.db"), client_id="1", backend=backend)
    try:
        yield database
    finally:
        database.close_connection()
        if backend:
            backend.get_pool().close_all()


@pytest.fixture(autouse=True)
def bare_api(monkeypatch):
    """The suggestion service does not matter here; each call only reads the database."""
    monkeypatch.setattr("tldw_Server_API.app.core.Notes_Graph.suggestion_api.build_notes_graph_suggestions_api", lambda **_kwargs: None)


def _count_notes(db: CharactersRAGDB) -> int:
    return db.execute_query("SELECT COUNT(*) AS notes FROM notes WHERE client_id = ?", ("1",)).fetchone()["notes"]


def _record_releases(db: CharactersRAGDB, monkeypatch) -> list[int]:
    """Record the thread of each connection release."""
    releases: list[int] = []
    close = db.close_connection

    def recording_close():
        releases.append(threading.get_ident())
        close()

    monkeypatch.setattr(db, "close_connection", recording_close)
    return releases


@pytest.mark.asyncio
async def test_a_suggestion_call_leaves_the_request_operation_usable(db) -> None:
    db.add_note("Focus", "focus body")

    with chacha_operation(independent=True):
        during = await endpoint._call_api(
            user=USER, db=db, jobs=None, dataset_id=None, operation=lambda _api: _count_notes(db)
        )
        after = _count_notes(db)

    assert (during, after) == (1, 1)


@pytest.mark.asyncio
async def test_a_suggestion_call_keeps_the_worker_sqlite_connection(tmp_path, monkeypatch) -> None:
    db = CharactersRAGDB(str(tmp_path / "suggestion-worker.db"), client_id="1")
    releases = _record_releases(db, monkeypatch)
    calls: list[int] = []

    try:
        await endpoint._call_api(
            user=USER, db=db, jobs=None, dataset_id=None, operation=lambda _api: calls.append(threading.get_ident())
        )
    finally:
        monkeypatch.undo()
        db.close_connection()

    assert calls and calls[0] not in releases


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_a_suggestion_call_returns_its_own_checkout_outside_an_operation(
    pg_database_config, tmp_path, monkeypatch
) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(str(tmp_path / "suggestion-worker.db"), client_id="1", backend=backend)
    releases = _record_releases(db, monkeypatch)
    calls: list[int] = []

    try:
        await endpoint._call_api(
            user=USER, db=db, jobs=None, dataset_id=None, operation=lambda _api: calls.append(threading.get_ident())
        )
    finally:
        monkeypatch.undo()
        db.close_connection()
        backend.get_pool().close_all()

    assert calls and calls[0] in releases
