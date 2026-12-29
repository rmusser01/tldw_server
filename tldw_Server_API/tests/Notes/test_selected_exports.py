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
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.tests.Notes.test_notes_organization_sync_api import _NoopRateLimiter

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def db(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[CharactersRAGDB]:
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    database = CharactersRAGDB(
        tmp_path / "export.db",
        client_id="930012",
        owner_user_id="930012",
        backend=backend,
    )
    try:
        yield database
    finally:
        database.close_all_connections()


@pytest.fixture
def client(db: CharactersRAGDB) -> Iterator[TestClient]:
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(notes.router)
    app.dependency_overrides[notes.get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[notes.get_request_user] = lambda: notes.User(id=930012, username="export", is_admin=True)
    app.dependency_overrides[notes.get_rate_limiter_dep] = _NoopRateLimiter
    with TestClient(app) as http:
        yield http


@pytest.mark.parametrize("failure", ["second_batch", "keywords", "provenance"])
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
        if failure == "provenance" and "FROM notes_knowledge_provenance" in query:
            raise CharactersRAGDBError("provenance lookup unavailable")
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
    active_payload = {"origin": "knowledge_qa", "question": "export-active"}
    tombstoned_payload = {"origin": "knowledge_qa", "question": "export-tombstoned"}
    db.note_provenance_store.put(ids[0], active_payload, expected_version=0)
    db.note_provenance_store.put(ids[2], tombstoned_payload, expected_version=0)
    db.note_provenance_store.tombstone(ids[2], expected_version=1)
    foreign_db = CharactersRAGDB(
        db.db_path_str,
        client_id="930013",
        owner_user_id="930013",
        backend=db.backend,
    )
    try:
        foreign_note_id = foreign_db.add_note(title="Foreign", content="Secret")
        foreign_db.note_provenance_store.put(
            foreign_note_id,
            {"origin": "knowledge_qa", "question": "foreign-secret"},
            expected_version=0,
        )
    finally:
        foreign_db.close_connection()
    assert foreign_note_id not in db.note_provenance_store.get_retained_for_notes([ids[0], ids[2], foreign_note_id])
    is_postgres = db.backend_type == BackendType.POSTGRESQL
    requested = [*ids, *([foreign_note_id] if is_postgres else []), "missing", ids[0]]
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
        assert "foreign-secret" not in response.text
        if path.endswith("csv"):
            assert "attachment; filename=notes_export_" in response.headers["content-disposition"]
            rows = list(csv.DictReader(io.StringIO(response.text)))
            assert rows[0]["keywords"] == rows[-1]["keywords"] == "alpha"
        else:
            rows = response.json()["notes"]
            assert [k["keyword"] for k in rows[0]["keywords"]] == ["alpha"]
            assert rows[0]["knowledge_provenance_state"] == "active"
            assert rows[0]["knowledge_provenance"]["question"] == "export-active"
            assert rows[1]["knowledge_provenance_state"] == "deleted"
            assert rows[1]["knowledge_provenance"] is None
            assert rows[0] == rows[-1]
            if is_postgres:
                assert foreign_note_id not in {r["id"] for r in rows}
        assert [r["id"] for r in rows] == expected
        assert sum("from notes where id in" in q for q in queries) == 2
        assert sum("join note_keywords" in q for q in queries) == 2
        assert sum("from notes_knowledge_provenance" in q for q in queries) == 2
