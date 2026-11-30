"""Bulk test-case creation through the mounted API and both storage engines."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.prompt_studio_deps import get_prompt_studio_db, get_prompt_studio_user
from tldw_Server_API.app.api.v1.endpoints.prompt_studio.prompt_studio_test_cases import router
from tldw_Server_API.app.core.DB_Management.prompt_studio_db.repositories import test_cases as case_repository
from tldw_Server_API.app.core.DB_Management.prompt_studio_db.repositories.test_cases import TestCasesRepository
from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import ConflictError, InputError, PromptStudioDatabase

BULK_URL = "/api/v1/prompt-studio/test-cases/bulk"


@pytest.fixture
def cases_api(prompt_studio_dual_backend_db):
    engine, db = prompt_studio_dual_backend_db
    project = db.create_project("Bulk test corpus", user_id="7")
    app = FastAPI()
    app.include_router(router)
    async def leased_db():
        try:
            yield db
        finally:
            db.close_connection()

    app.dependency_overrides[get_prompt_studio_db] = leased_db
    app.dependency_overrides[get_prompt_studio_user] = lambda: {"user_id": "7", "is_admin": False}
    with TestClient(app, raise_server_exceptions=False) as client:
        yield engine, db, project["id"], client


def post_cases(client, project_id, cases):
    return client.post(BULK_URL, json={"project_id": project_id, "test_cases": cases})


def stored_names(db, project_id):
    return sorted(row["name"] for row in db.list_test_cases(project_id))


def sync_state(engine, db):
    with db.transaction() as conn:
        if db._sync_log_exists(conn):
            return [tuple(row) for row in conn.execute("SELECT * FROM sync_log ORDER BY change_id").fetchall()]
        assert engine == "postgres"
        return []


@pytest.mark.parametrize("preexisting", [False, True], ids=["in_batch", "in_project"])
def test_late_duplicate_rejects_entire_request_and_allows_corrected_retry(cases_api, preexisting):
    engine, db, project_id, client = cases_api
    first = {"name": " First ", "inputs": {"index": 1}}
    if preexisting:
        db.create_test_case(project_id, "Taken", inputs={"original": True})
    before_names = stored_names(db, project_id)
    before_sync = sync_state(engine, db)
    duplicate = {"name": " Taken " if preexisting else "First", "inputs": {"index": 2}}

    response = post_cases(client, project_id, [first, duplicate])

    assert response.status_code == 409, response.text
    assert stored_names(db, project_id) == before_names
    assert sync_state(engine, db) == before_sync
    corrected = post_cases(client, project_id, [first, {**duplicate, "name": "Corrected"}])
    assert corrected.status_code == 201, corrected.text
    assert [row["name"] for row in corrected.json()["data"]] == ["First", "Corrected"]
    assert stored_names(db, project_id) == sorted([*before_names, "First", "Corrected"])


def test_late_database_constraint_rolls_back_and_returns_conflict(cases_api, monkeypatch):
    engine, db, project_id, client = cases_api
    before = sync_state(engine, db)
    cases = [{"name": "One", "inputs": {}}, {"name": "Two", "inputs": {}}]
    collision = uuid4()
    with monkeypatch.context() as patch:
        patch.setattr(case_repository, "uuid", SimpleNamespace(uuid4=lambda: collision))
        response = post_cases(client, project_id, cases)
    assert response.status_code == 409, response.text
    assert response.json()["detail"] == "Test case conflicts with an existing record"
    assert stored_names(db, project_id) == []
    assert sync_state(engine, db) == before
    assert post_cases(client, project_id, cases).status_code == 201
    assert stored_names(db, project_id) == ["One", "Two"]


def test_bulk_keeps_project_scope_soft_delete_and_unnamed_cases(cases_api):
    _, db, project_id, client = cases_api
    other_id = db.create_project("Other corpus", user_id="7")["id"]
    db.create_test_case(other_id, "Reusable", inputs={})
    removed = db.create_test_case(project_id, "Reusable", inputs={})
    assert db.delete_test_case(removed["id"])
    cases = [{"name": "Reusable", "inputs": {}}, {"inputs": {"n": 1}}, {"inputs": {"n": 2}}]
    response = post_cases(client, project_id, cases)
    assert response.status_code == 201, response.text
    assert [r["name"] for r in response.json()["data"]] == ["Reusable", "", ""]
    assert stored_names(db, other_id) == ["Reusable"]


def test_typed_input_error_reaches_http_boundary(cases_api, monkeypatch):
    _, db, project_id, client = cases_api

    def reject(*args, **kwargs):
        raise InputError("internal row detail", safe_message="Invalid test case")

    monkeypatch.setattr(db, "create_bulk_test_cases", reject)
    response = post_cases(client, project_id, [{"name": "One", "inputs": {}}])
    assert response.status_code == 400, response.text
    assert "internal row detail" not in response.text


def test_failure_leaves_the_callers_transaction_usable(cases_api, monkeypatch):
    _, db, project_id, _ = cases_api
    collision = uuid4()
    with db.transaction() as conn:
        conn.execute("CREATE TEMP TABLE test_case_caller_work (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO test_case_caller_work (id) VALUES (1)")
        with monkeypatch.context() as patch, pytest.raises(ConflictError):
            patch.setattr(case_repository, "uuid", SimpleNamespace(uuid4=lambda: collision))
            db.create_bulk_test_cases(project_id, [{"name": "One"}, {"name": "Two"}])
        conn.execute("INSERT INTO test_case_caller_work (id) VALUES (2)")
        markers = conn.execute("SELECT id FROM test_case_caller_work ORDER BY id").fetchall()
        assert [row[0] for row in markers] == [1, 2]
        conn.execute("DROP TABLE test_case_caller_work")
    assert stored_names(db, project_id) == []


def test_single_and_bulk_writers_cannot_use_the_same_active_name(cases_api, monkeypatch):
    _, db, project_id, client = cases_api
    peer = PromptStudioDatabase(db.db_path, "concurrent-writer", backend=db.backend)
    inserted, finish, competing = Event(), Event(), Event()
    original = TestCasesRepository._insert

    def hold_first_insert(repo, conn, parent, case, client_id):
        row = original(repo, conn, parent, case, client_id)
        if case["name"] == "Bulk first":
            inserted.set()
            assert finish.wait(10), "bulk transaction was not released"
        return row

    def single_create():
        competing.set()
        return peer.create_test_case(project_id, "Shared", inputs={})

    monkeypatch.setattr(TestCasesRepository, "_insert", hold_first_insert)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            bulk = pool.submit(post_cases, client, project_id, [
                {"name": "Bulk first", "inputs": {}}, {"name": "Shared", "inputs": {}},
            ])
            try:
                assert inserted.wait(10)
                single = pool.submit(single_create)
                assert competing.wait(10)
                # Give the other connection the chance to commit if it lacks the project lock.
                try:
                    single.result(timeout=0.25)
                except TimeoutError:
                    pass
            finally:
                finish.set()
            response = bulk.result(timeout=10)
            assert response.status_code == 201, response.text
            with pytest.raises(ConflictError):
                single.result(timeout=10)
        assert stored_names(db, project_id) == ["Bulk first", "Shared"]
    finally:
        peer.close_connection()
