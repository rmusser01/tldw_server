"""Verify project admission and row outcomes through real Prompt Studio endpoints."""

import json
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import Response

from tldw_Server_API.app.api.v1.API_Deps import prompt_studio_deps as deps
from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_test_cases as routes
from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import DatabaseError, PromptStudioDatabase

pytestmark = pytest.mark.integration
ROOT = "/api/v1/prompt-studio/test-cases"
Corpus = tuple[PromptStudioDatabase, int, TestClient]


@contextmanager
def mounted(db: PromptStudioDatabase, limit: int = 2) -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(routes.router)

    async def lease() -> AsyncIterator[PromptStudioDatabase]:
        try:
            yield db
        finally:
            db.close_connection()

    app.dependency_overrides[deps.get_prompt_studio_db] = lease
    app.dependency_overrides[deps.get_prompt_studio_user] = lambda: {"user_id": "7", "is_admin": False}
    app.dependency_overrides[deps.get_security_config] = lambda: deps.SecurityConfig(max_test_cases=limit)
    app.dependency_overrides[routes._rl_generate] = lambda: True
    with TestClient(app) as client:
        yield client


@pytest.fixture
def corpus(prompt_studio_dual_backend_db: tuple[str, PromptStudioDatabase]) -> Iterator[Corpus]:
    _, db = prompt_studio_dual_backend_db
    project_id = db.create_project("Import corpus", user_id="7")["id"]
    with mounted(db) as client:
        yield db, project_id, client


def upload(client: TestClient, project_id: int, fmt: str, *names: str) -> Response:
    data = "name,input.q\n" + "".join(f"{name},question\n" for name in names)
    if fmt == "multipart":
        return client.post(
            ROOT + "/import/csv-upload",
            data={"project_id": project_id},
            files={"file": ("cases.csv", data, "text/csv")},
        )
    if fmt == "json":
        data = json.dumps([{"name": name, "inputs": {"q": "question"}} for name in names])
    return client.post(ROOT + "/import", json={"project_id": project_id, "format": fmt, "data": data})


@pytest.mark.parametrize("fmt", ["csv", "json", "multipart"])
def test_conflict_and_retry_keep_row_positions_even_at_capacity(corpus: Corpus, fmt: str) -> None:
    db, project_id, client = corpus
    names = ("first", "first", "second")
    positions = ["Test case 0", "Test case 1", "Test case 2"] if fmt == "json" else ["Row 2", "Row 3", "Row 4"]
    for imported, expected in [(2, positions[1:2]), (0, positions)]:
        response = upload(client, project_id, fmt, *names)
        assert response.status_code == 200, response.text  # nosec B101
        data = response.json()["data"]
        assert data["imported"] == imported and data["total_test_cases"] == 2  # nosec B101
        assert [msg.split(":")[0] for msg in data["errors"]] == expected  # nosec B101
        assert all("already exists" in msg for msg in data["errors"])  # nosec B101
    assert sorted(row["name"] for row in db.list_test_cases(project_id)) == ["first", "second"]  # nosec B101


@pytest.mark.parametrize("fmt", ["csv", "json", "multipart"])
def test_partial_import_obeys_active_limit(corpus: Corpus, fmt: str) -> None:
    db, project_id, client = corpus
    discarded = db.create_test_case(project_id, "discarded", inputs={})
    db.delete_test_case(discarded["id"])
    db.create_test_case(project_id, "existing", inputs={})
    response = upload(client, project_id, fmt, "accepted", "over", "also over")
    assert response.status_code == 200, response.text  # nosec B101
    data = response.json()["data"]
    assert data["imported"] == 1 and data["total_test_cases"] == 2  # nosec B101
    assert len(data["errors"]) == 2 and all("limit" in error for error in data["errors"])  # nosec B101
    assert sorted(row["name"] for row in db.list_test_cases(project_id)) == ["accepted", "existing"]  # nosec B101


def test_admission_is_atomic_for_bulk_and_generated_cases(corpus: Corpus) -> None:
    db, project_id, client = corpus
    payload = {"project_id": project_id, "name": "original", "inputs": {}}
    assert client.post(ROOT, json=payload).status_code == 201  # nosec B101
    generated = {"project_id": project_id, "num_cases": 2, "base_on_description": "Translate"}
    batch = {"project_id": project_id, "test_cases": [{"inputs": {}}, {"inputs": {}}]}
    for route, body in [("/bulk", batch), ("/generate", generated)]:
        response = client.post(ROOT + route, json=body)
        assert response.status_code == 400, response.text  # nosec B101
        assert "limit" in response.json()["detail"]  # nosec B101
    assert len(db.list_test_cases(project_id)) == 1  # nosec B101
    response = client.post(ROOT + "/generate", json={**generated, "num_cases": 1})
    assert response.status_code == 200, response.text  # nosec B101
    assert response.json()["data"][0]["is_generated"] is True  # nosec B101
    denied = client.post(ROOT + "/create", json={**payload, "name": "over"})
    assert denied.status_code == 400 and "limit" in denied.json()["detail"]  # nosec B101
    assert len(db.list_test_cases(project_id)) == 2  # nosec B101


def test_competing_imports_share_final_slot(corpus: Corpus) -> None:
    db, project_id, client = corpus
    db.create_test_case(project_id, "taken", inputs={})
    other = PromptStudioDatabase(db.db_path, "other-writer", backend=db.backend)
    gate = Barrier(2)

    def race(api: TestClient, fmt: str) -> dict:
        gate.wait(timeout=10)
        result = upload(api, project_id, fmt, fmt)
        assert result.status_code == 200, result.text  # nosec B101
        return result.json()["data"]

    try:
        with mounted(other) as second, ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(race, client, "json"), pool.submit(race, second, "multipart")]
            results = [future.result(timeout=20) for future in futures]
        assert sorted(row["imported"] for row in results) == [0, 1]  # nosec B101
        assert [row["total_test_cases"] for row in results] == [2, 2]  # nosec B101
        assert len(db.list_test_cases(project_id)) == 2  # nosec B101
    finally:
        other.close_connection()


@pytest.mark.parametrize("fmt", ["csv", "json", "multipart"])
def test_storage_failure_stops_with_confirmed_progress(
    corpus: Corpus, monkeypatch: pytest.MonkeyPatch, fmt: str
) -> None:
    db, project_id, client = corpus
    original = db.create_test_case

    def fail(project: int, name: str, **kwargs) -> dict:
        if name == "outage":
            raise DatabaseError("private outage details")
        return original(project, name, **kwargs)

    monkeypatch.setattr(db, "create_test_case", fail)
    response = upload(client, project_id, fmt, "first", "outage", "unattempted")
    assert response.status_code == 500  # nosec B101
    assert "private" not in response.text  # nosec B101
    detail = response.json()["detail"]
    assert detail["imported"] == 1 and detail["errors"] == []  # nosec B101
    assert detail["stopped_at"] == ("Test case 1" if fmt == "json" else "Row 3")  # nosec B101
    assert [row["name"] for row in db.list_test_cases(project_id)] == ["first"]  # nosec B101


@pytest.mark.parametrize("size", [1, 10000])
def test_capacity_reads_only_active_count_even_for_tagged_corpora(
    corpus: Corpus, monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    db, project_id, _ = corpus
    db.create_bulk_test_cases(project_id, [{"tags": ["tagged"]}] * size, limit=10000)
    selects = []
    execute, cursor = db._impl._execute, db._impl._cursor_exec

    def trace(sql: str) -> None:
        query = " ".join(sql.lower().split())
        if query.startswith("select") and "from prompt_studio_test_cases" in query:
            selects.append(query)

    def tracked(sql, *args, **kwargs):
        trace(sql)
        return execute(sql, *args, **kwargs)

    def tracked_cursor(conn, sql, *args, **kwargs):
        trace(sql)
        return cursor(conn, sql, *args, **kwargs)

    with monkeypatch.context() as patch, mounted(db, limit=10000) as client:
        patch.setattr(db._impl, "_execute", tracked)
        patch.setattr(db._impl, "_cursor_exec", tracked_cursor)
        result = upload(client, project_id, "multipart", "single")
        assert result.status_code == 200, result.text  # nosec B101
        assert result.json()["data"]["total_test_cases"] == min(size + 1, 10000)  # nosec B101
    counts = [sql for sql in selects if sql.startswith("select count(*)")]
    assert len(counts) == 2  # nosec B101
    assert all("deleted = false" in query and "tags" not in query and "signature" not in query for query in selects)  # nosec B101
    assert db.get_test_case_stats(project_id)["top_tags"] == [("tagged", size)]  # nosec B101


def test_direct_generation_uses_configured_limit_and_does_not_leave_partial_batches(
    corpus: Corpus, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_Server_API.app.core.config import settings
    from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import InputError
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_case_generator import TestCaseGenerator
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_case_manager import TestCaseManager

    db, project_id, client = corpus
    monkeypatch.setitem(settings, "PROMPT_STUDIO_MAX_TEST_CASES", 2)
    generator = TestCaseGenerator(TestCaseManager(db))
    db.create_test_case(project_id, "taken", inputs={})
    with pytest.raises(InputError, match="limit"):
        generator.generate_from_existing_data(project_id, [{"n": 1}, {"n": 2}])
    assert len(db.list_test_cases(project_id)) == 1  # nosec B101
    assert upload(client, project_id, "csv", "replacement").json()["data"]["imported"] == 1  # nosec B101
    with pytest.raises(InputError, match="limit"):
        db.create_test_case(project_id, "full", inputs={})


def test_total_outage_reports_confirmed_progress(corpus: Corpus, monkeypatch: pytest.MonkeyPatch) -> None:
    db, project_id, client = corpus

    def outage(project_id: int) -> None:
        raise DatabaseError("private details")

    monkeypatch.setattr(db, "count_test_cases", outage)
    response = upload(client, project_id, "json", "saved")
    assert response.status_code == 500 and "private" not in response.text  # nosec B101
    assert response.json()["detail"]["imported"] == 1  # nosec B101
    assert response.json()["detail"]["stopped_at"] == "total_test_cases"  # nosec B101
    assert len(db.list_test_cases(project_id)) == 1  # nosec B101


def test_native_statement_failure_preserves_previous_errors_and_releases_capacity(
    corpus: Corpus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A driver-level statement failure stops the import and rolls back the interrupted row."""
    db, project_id, client = corpus
    execute = db._impl._cursor_exec

    def fail_insert(conn, query, params=None):
        if query.lstrip().startswith("INSERT INTO prompt_studio_test_cases") and "outage" in params:
            return execute(conn, "SELECT * FROM private_missing_table_for_import_test")
        return execute(conn, query, params)

    with monkeypatch.context() as patch:
        patch.setattr(db._impl, "_cursor_exec", fail_insert)
        result = upload(client, project_id, "json", "first", "first", "outage", "last")
    assert result.status_code == 500 and "private" not in result.text  # nosec B101
    detail = result.json()["detail"]
    assert detail["imported"] == 1 and detail["stopped_at"] == "Test case 2"  # nosec B101
    assert detail["errors"] == ["Test case 1: Test case already exists"]  # nosec B101
    assert upload(client, project_id, "csv", "last").json()["data"]["imported"] == 1  # nosec B101


@pytest.mark.parametrize("fmt", ["csv", "json"])
def test_invalid_case_does_not_claim_a_slot(corpus: Corpus, fmt: str) -> None:
    db, project_id, client = corpus
    data = "name,input.q\nfirst,x\n   ,y\nsecond,z\n"
    if fmt == "json":
        data = json.dumps([{"name": name, "inputs": {"q": "question"}} for name in ["first", "   ", "second"]])
    result = client.post(
        ROOT + "/import", json={"project_id": project_id, "format": fmt, "data": data, "auto_generate_names": False}
    )
    assert result.status_code == 200, result.text  # nosec B101
    outcome = result.json()["data"]
    assert outcome["imported"] == 2 and len(outcome["errors"]) == 1  # nosec B101
    assert outcome["errors"][0].startswith("Test case 1:" if fmt == "json" else "Row 3:")  # nosec B101
    assert db.count_test_cases(project_id) == 2  # nosec B101


def test_signature_generation_uses_atomic_batch(corpus: Corpus) -> None:
    db, project_id, client = corpus
    sig = db.create_signature(project_id, "schema", input_schema=[{"name": "x"}], output_schema=[{"name": "y"}])
    payload = {"project_id": project_id, "signature_id": sig["id"], "num_cases": 2}
    result = client.post(ROOT + "/generate", json=payload)
    assert result.status_code == 200, result.text  # nosec B101
    assert len(result.json()["data"]) == 2  # nosec B101
    assert all(row["signature_id"] == sig["id"] and row["is_generated"] for row in result.json()["data"])  # nosec B101
    assert client.post(ROOT + "/generate", json=payload).status_code == 400  # nosec B101
    assert db.get_test_case_stats(project_id)["generated"] == 2  # nosec B101


@pytest.mark.parametrize("source", ["description", "signature", "existing"])
def test_generated_provenance_is_inserted_once(corpus: Corpus, monkeypatch: pytest.MonkeyPatch, source: str) -> None:
    """Generated cases carry their flag on insert. A client cannot supply it."""
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_case_generator import TestCaseGenerator
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_case_manager import TestCaseManager

    db, project_id, client = corpus
    generator = TestCaseGenerator(TestCaseManager(db))
    sig = db.create_signature(project_id, "schema", input_schema=[{"name": "x"}], output_schema=[{"name": "y"}])
    execute = db._impl._cursor_exec
    writes = []

    def record(conn, query, params=None):
        if query.lstrip().startswith(("INSERT INTO prompt_studio_test_cases", "UPDATE prompt_studio_test_cases")):
            writes.append(query.split()[0])
        return execute(conn, query, params)

    with monkeypatch.context() as patch:
        patch.setattr(db._impl, "_cursor_exec", record)
        if source == "description":
            rows = generator.generate_from_description(project_id, "Translate", num_cases=1)
        elif source == "signature":
            rows = generator.generate_diverse_cases(project_id, sig["id"], num_cases=1)
        else:
            rows = generator.generate_from_existing_data(project_id, [{"inputs": {"x": "example"}}])
    assert writes == ["INSERT"]  # nosec B101
    (row,) = rows
    assert row["is_generated"] is db.get_test_case(row["id"])["is_generated"] is True  # nosec B101
    manual = {"project_id": project_id, "name": "manual", "inputs": {}, "is_generated": True}
    response = client.post(ROOT, json=manual)
    assert response.status_code == 201, response.text  # nosec B101
    assert db.get_test_case(response.json()["id"])["is_generated"] is False  # nosec B101


def test_import_and_generator_whitespace_name_and_null_limit_handling(corpus, monkeypatch):
    from tldw_Server_API.app.core import config as core_config
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_case_generator import TestCaseGenerator
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_case_io import TestCaseIO
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_case_manager import TestCaseManager

    db, project_id, client = corpus
    manager = TestCaseManager(db)
    io = TestCaseIO(manager)
    generator = TestCaseGenerator(manager)

    # Explicit None in settings falls back to default 1000 capacity instead of raising TypeError.
    monkeypatch.setitem(core_config.settings, "PROMPT_STUDIO_MAX_TEST_CASES", None)

    # Bulk create also ignores caller-supplied is_generated=True.
    bulk_resp = client.post(
        f"{ROOT}/bulk",
        json={
            "project_id": project_id,
            "test_cases": [{"name": "manual-bulk", "inputs": {}, "is_generated": True}],
        },
    )
    assert bulk_resp.status_code == 201, bulk_resp.text
    bulk_created = bulk_resp.json()["data"]
    assert len(bulk_created) == 1
    assert db.get_test_case(bulk_created[0]["id"])["is_generated"] is False

    # JSON import with whitespace name + auto_generate_names=True falls back like CSV.
    imported, errors = io.import_from_json(
        project_id,
        json.dumps([{"name": "   ", "inputs": {"q": "hi"}}]),
        auto_generate_names=True,
    )
    assert imported == 1
    assert errors == []

    # JSON import with whitespace name + auto_generate_names=False surfaces specific safe message.
    imported_bad, errors_bad = io.import_from_json(
        project_id,
        json.dumps([{"name": "   ", "inputs": {"q": "hi"}}]),
        auto_generate_names=False,
    )
    assert imported_bad == 0
    assert errors_bad == ["Test case 0: Test case name cannot be empty"]

    # Generator normalizes whitespace-only name to default fallback instead of inserting empty string.
    generated = generator.generate_from_existing_data(
        project_id, [{"name": "   ", "inputs": {"x": "example"}}]
    )
    assert len(generated) == 1
    assert generated[0]["name"] == "Test from Data 1"
