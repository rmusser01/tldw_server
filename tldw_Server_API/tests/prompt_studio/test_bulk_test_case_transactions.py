"""Bulk test-case creation through the mounted API and both storage engines."""

import asyncio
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


def bound_project_lock_wait(engine, db, monkeypatch):
    if engine == "postgres":
        establish_session = db._impl._apply_tenant_session

        def bounded_wait(conn):
            establish_session(conn)
            conn.execute("SET LOCAL lock_timeout = '150ms'")

        monkeypatch.setattr(db._impl, "_apply_tenant_session", bounded_wait)


@pytest.mark.parametrize("commit", [True, False], ids=["commit", "rollback"])
def test_caller_owns_cases_when_it_already_holds_the_project_row(cases_api, monkeypatch, commit):
    engine, db, project_id, _ = cases_api
    peer = PromptStudioDatabase(db.db_path, "independent-reader", backend=db.backend)
    bound_project_lock_wait(engine, db, monkeypatch)

    class DiscardCallerWork(Exception):
        pass

    try:
        try:
            with db.transaction() as conn:
                conn.execute("UPDATE prompt_studio_projects SET description = ? WHERE id = ?", ("owned", project_id))
                db.create_bulk_test_cases(project_id, [{"name": "Bulk", "inputs": {}}])
                db.create_test_case(project_id, "Single", inputs={})
                visible = conn.execute(
                    "SELECT name FROM prompt_studio_test_cases WHERE project_id = ? ORDER BY name", (project_id,),
                ).fetchall()
                assert [row[0] for row in visible] == ["Bulk", "Single"]
                assert stored_names(peer, project_id) == []
                if not commit:
                    raise DiscardCallerWork
        except DiscardCallerWork:
            pass
        assert stored_names(peer, project_id) == (["Bulk", "Single"] if commit else [])
        assert (peer.get_project(project_id)["description"] == "owned") is commit
    finally:
        peer.close_connection()


@pytest.mark.parametrize("discard_inner", [False, True], ids=["keep_inner", "discard_inner"])
def test_explicit_nested_scope_shares_the_project_lock_and_preserves_outer_work(cases_api, monkeypatch, discard_inner):
    engine, db, project_id, _ = cases_api
    peer = PromptStudioDatabase(db.db_path, "nested-reader", backend=db.backend)
    bound_project_lock_wait(engine, db, monkeypatch)

    class DiscardInner(Exception):
        pass

    expected = ["Outer"] if discard_inner else ["Inner", "Outer"]
    try:
        with db.transaction():
            db.create_test_case(project_id, "Outer", inputs={})
            try:
                with db.transaction():
                    db.create_test_case(project_id, "Inner", inputs={})
                    if discard_inner:
                        raise DiscardInner
            except DiscardInner:
                pass
            assert stored_names(db, project_id) == expected
            assert stored_names(peer, project_id) == []
        assert stored_names(peer, project_id) == expected
    finally:
        peer.close_connection()


@pytest.mark.asyncio
async def test_postgres_async_tasks_do_not_join_another_callers_transaction(prompt_studio_pg_shared_db):
    db = prompt_studio_pg_shared_db
    project_id = db.create_project("Separate native writer " + str(uuid4()), user_id="7")["id"]

    async def concurrent_write():
        db.create_bulk_test_cases(project_id, [{"name": "Independent"}])

    class DiscardOuterTransaction(Exception):
        pass

    try:
        with pytest.raises(DiscardOuterTransaction), db.transaction():
            await asyncio.create_task(concurrent_write())
            raise DiscardOuterTransaction
        assert stored_names(db, project_id) == ["Independent"]
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_sqlite_other_task_can_retry_after_the_connection_owner_finishes(isolated_db):
    db = isolated_db
    project_id = db.create_project("SQLite async writers", user_id="7")["id"]

    async def independent_write():
        return db.create_bulk_test_cases(project_id, [{"name": "Independent"}])

    async def independent_read():
        return stored_names(db, project_id)

    with db.transaction():
        db.create_test_case(project_id, "Owned", inputs={})
        with pytest.raises(ConflictError):
            await asyncio.create_task(independent_write())
        with pytest.raises(ConflictError):
            await asyncio.create_task(independent_read())
        assert stored_names(db, project_id) == ["Owned"]
    inserted = await asyncio.create_task(independent_write())
    assert [row["name"] for row in inserted] == ["Independent"]
    assert await asyncio.create_task(independent_read()) == ["Independent", "Owned"]


@pytest.mark.parametrize("prime_reader", [False, True], ids=["fresh", "cached"])
def test_caller_reads_pending_creates_through_public_database_methods(cases_api, prime_reader):
    _, db, project_id, _ = cases_api
    peer = PromptStudioDatabase(db.db_path, "outside-transaction", backend=db.backend)
    try:
        if prime_reader:
            assert stored_names(db, project_id) == []
        with db.transaction():
            created = db.create_test_case(project_id, "Pending", inputs={})
            assert db.get_test_case(created["id"])["name"] == "Pending"
            assert stored_names(db, project_id) == ["Pending"]
            assert stored_names(peer, project_id) == []
        assert stored_names(peer, project_id) == ["Pending"]
    finally:
        peer.close_connection()


@pytest.mark.asyncio
async def test_cancelled_owner_releases_the_connection_for_a_new_batch(cases_api):
    _, db, project_id, _ = cases_api
    peer = PromptStudioDatabase(db.db_path, "after-cancellation", backend=db.backend)

    async def cancelled_write():
        with db.transaction():
            db.create_bulk_test_cases(project_id, [{"name": "Cancelled"}])
            raise asyncio.CancelledError

    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.create_task(cancelled_write())
        db.create_bulk_test_cases(project_id, [{"name": "Retry"}])
        assert stored_names(db, project_id) == ["Retry"]
        assert stored_names(peer, project_id) == ["Retry"]
    finally:
        peer.close_connection()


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
