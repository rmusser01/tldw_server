"""Selected-note downloads preserve order and fail as a unit on read errors."""

import csv
import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import notes
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.tests.Notes.test_notes_organization_sync_api import _NoopRateLimiter

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def db(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[CharactersRAGDB]:
    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if request.param == "postgres"
        else None
    )
    database = CharactersRAGDB(tmp_path / "export.db", client_id="930012", backend=backend)
    try:
        yield database
    finally:
        database.close_all_connections()
        if backend:
            backend.get_pool().close_all()


@pytest.fixture
def client(db: CharactersRAGDB) -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(notes.router)
    app.dependency_overrides[notes.get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[notes.get_request_user] = lambda: notes.User(id=930012, username="export", is_admin=True)
    app.dependency_overrides[notes.get_rate_limiter_dep] = _NoopRateLimiter
    with TestClient(app) as http:
        yield http


@pytest.mark.parametrize("failure", ["second_batch", "keywords"])
def test_download_rejects_incomplete_data(
    client: TestClient, db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    first = db.add_note(title="Keep", content="Visible")
    execute = db.execute_query
    reads = 0

    def intercept(query: str, *args: Any, **kwargs: Any) -> Any:
        nonlocal reads
        if "FROM notes WHERE id IN" in query:
            reads += 1
            if failure == "second_batch" and reads == 2:
                raise CharactersRAGDBError("second batch unavailable")
        if failure == "keywords" and "JOIN note_keywords" in query:
            raise CharactersRAGDBError("keyword lookup unavailable")
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(db, "execute_query", intercept)
    ids = [first, *(f"missing-{i}" for i in range(500))]
    for path in ("/export", "/export.csv"):
        reads = 0
        response = client.post(path, json={"note_ids": ids, "include_keywords": True})
        assert response.status_code == 500
        assert "database error" in response.json()["detail"].lower()
        assert "content-disposition" not in response.headers


def test_thousand_selected_notes_in_bounded_batches(
    client: TestClient, db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    with db.transaction() as conn:
        ids = [db.add_note(title=f"Title {i}", content="Body", conn=conn) for i in range(998)]
    assert db.soft_delete_note(ids[1], expected_version=1)
    db.link_note_to_keyword(ids[0], db.add_keyword("alpha"))
    requested = [*ids, "missing", ids[0]]
    expected = [ids[0], *ids[2:], ids[0]]
    queries = []
    execute = db.execute_query

    def record(query: str, *args: Any, **kwargs: Any) -> Any:
        queries.append(" ".join(query.lower().split()))
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(db, "execute_query", record)
    for path in ("/export", "/export.csv"):
        queries.clear()
        response = client.post(path, json={"note_ids": requested, "include_keywords": True})
        assert response.status_code == 200, response.text[:200]
        if path.endswith("csv"):
            assert "attachment; filename=notes_export_" in response.headers["content-disposition"]
            rows = list(csv.DictReader(io.StringIO(response.text)))
            assert rows[0]["keywords"] == rows[-1]["keywords"] == "alpha"
        else:
            rows = response.json()["notes"]
            assert [k["keyword"] for k in rows[0]["keywords"]] == ["alpha"]
            assert rows[0] == rows[-1]
        assert [r["id"] for r in rows] == expected
        assert sum("from notes where id in" in q for q in queries) == 2
        assert sum("join note_keywords" in q for q in queries) == 2
        assert sum("from notes_knowledge_provenance" in q for q in queries) == 2
