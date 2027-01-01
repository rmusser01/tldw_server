"""Preset pages, timestamps and legacy A/B totals across evaluation storage backends."""

import time
from contextlib import contextmanager
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.evaluations.evaluations_rag_pipeline import pipeline_router
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase, _EvaluationsBackendConnection
from tldw_Server_API.app.core.Evaluations import unified_evaluation_service

pytestmark = pytest.mark.integration

PRESETS = "/api/v1/evaluations/rag/pipeline/presets"
EPOCH = 1767225600


@pytest.fixture(params=["sqlite", "mapping", "postgres"])
def database(request, tmp_path, monkeypatch):
    """Exercise the mapping cursor on SQLite as well as on the native PostgreSQL fixture."""
    path = str(tmp_path / "evals.db")
    config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=path)
    if request.param == "postgres":
        config = request.getfixturevalue("pg_database_config")
    backend = DatabaseBackendFactory.create_backend(config)
    monkeypatch.setenv("EVALS_ABTEST_PERSISTENCE", "off")
    try:
        db = EvaluationsDatabase(path, backend=backend)
        if request.param == "mapping":
            original = db.get_connection

            @contextmanager
            def mapping_connection():
                with original() as raw:
                    yield _EvaluationsBackendConnection(db, raw)

            monkeypatch.setattr(db, "get_connection", mapping_connection)
        yield db
    finally:
        backend.get_pool().close_all()


@pytest.fixture(params=["UTC", "America/Los_Angeles"])
def host_timezone(request, monkeypatch):
    if not hasattr(time, "tzset"):
        pytest.skip("host timezone switching requires tzset")
    try:
        with monkeypatch.context() as patch:
            patch.setenv("TZ", request.param)
            time.tzset()
            yield
    finally:
        time.tzset()


@pytest.fixture
def preset_client(database, auth_headers, monkeypatch):
    app = FastAPI()
    app.include_router(pipeline_router, prefix="/api/v1/evaluations")
    service = SimpleNamespace(db=database)
    monkeypatch.setattr(unified_evaluation_service, "get_unified_evaluation_service_for_user", lambda _owner: service)
    with TestClient(app, headers=auth_headers) as client:
        yield client


def test_preset_pages_count_only_the_requesting_user(database, preset_client):
    database.upsert_pipeline_preset("private", {}, user_id="other")

    def page(offset):
        response = preset_client.get(PRESETS, params={"limit": 1, "offset": offset})
        assert response.status_code == 200, response.text
        return response.json()

    empty = page(0)
    assert (empty["total"], empty["items"]) == (0, [])
    for name in ("older", "newer"):
        database.upsert_pipeline_preset(name, {}, user_id="1")
    with database.get_connection() as conn:
        conn.execute("UPDATE pipeline_presets SET updated_at = ? WHERE name = ?", ("2020-01-01 00:00:00", "older"))
        conn.commit()

    first, last, past = (page(offset) for offset in range(3))
    assert [row["name"] for row in first["items"]] == ["newer"]
    assert [row["name"] for row in last["items"]] == ["older"]
    assert past["items"] == []
    for offset, result in enumerate((first, last, past)):
        assert result["total"] == result["pagination"]["total"] == 2
        assert result["pagination"]["offset"] == offset
        assert result["has_more"] is (offset == 0)
        assert result["next_offset"] == (1 if offset == 0 else None)


def test_stored_timestamps_agree_across_api_and_resources(database, preset_client, host_timezone):
    db = database
    payload = {"name": "epoch", "config": {"chunking": {}}}
    created = preset_client.post(PRESETS, json=payload)
    assert created.status_code == 200, created.text
    assert isinstance(created.json()["created_at"], int)
    assert preset_client.get(PRESETS + "/epoch").json() == created.json()
    dataset_id = db.create_dataset("sample", [], created_by="1")
    eval_id = db.create_evaluation("score", "exact_match", {}, dataset_id=dataset_id, created_by="1")
    run_id = db.create_run(eval_id)
    stored_utc: str | datetime = "2026-01-01 00:00:00"
    offset: str | datetime = "2026-01-01T05:30:00+05:30"
    if db.backend_type == BackendType.POSTGRESQL:
        stored_utc = datetime(2026, 1, 1, tzinfo=timezone.utc)
        offset = datetime.fromisoformat(offset)
    with db.get_connection() as conn:
        conn.execute(
            "UPDATE pipeline_presets SET created_at = ?, updated_at = ? WHERE name = ?", (stored_utc, offset, "epoch")
        )
        conn.execute("UPDATE evaluations SET created_at = ? WHERE id = ?", (stored_utc, eval_id))
        conn.execute("UPDATE datasets SET created_at = ? WHERE id = ?", (offset, dataset_id))
        conn.execute(
            "UPDATE evaluation_runs SET created_at = ?, started_at = ? WHERE id = ?", (stored_utc, offset, run_id)
        )
        conn.commit()
    stored = db.get_pipeline_preset("epoch", user_id="1")
    assert isinstance(stored["created_at"], datetime if db.backend_type == BackendType.POSTGRESQL else str)
    row = preset_client.get(PRESETS + "/epoch").json()
    assert row["created_at"] == row["updated_at"] == EPOCH
    assert preset_client.get(PRESETS).json()["items"] == [row]
    assert preset_client.post(PRESETS, json=payload).json()["created_at"] == EPOCH
    assert db.get_evaluation(eval_id)["created"] == db.get_dataset(dataset_id)["created"] == EPOCH
    run = db.get_run(run_id)
    assert run["created"] == run["started_at"] == EPOCH
    assert run["completed_at"] is None


def test_preset_preserves_nullable_legacy_timestamps(database, preset_client):
    database.upsert_pipeline_preset("legacy", {}, user_id="1")
    invalid = None if database.backend_type == BackendType.POSTGRESQL else "invalid legacy date"
    with database.get_connection() as conn:
        conn.execute(
            "UPDATE pipeline_presets SET created_at = NULL, updated_at = ? WHERE name = ?", (invalid, "legacy")
        )
        conn.commit()
    row = preset_client.get(PRESETS + "/legacy").json()
    assert row["created_at"] is None and row["updated_at"] is None
    assert preset_client.get(PRESETS).json()["items"] == [row]


def test_legacy_abtest_result_count_scopes_and_pages(database):
    test_id = database.create_abtest("search", {}, created_by="owner")
    arm_id = database.upsert_abtest_arm(test_id, 0, "local", "test")
    (query_id,) = database.insert_abtest_queries(test_id, [{"text": "search text"}])
    database.insert_abtest_result(test_id, arm_id, query_id, ["id-one"])
    assert database.list_abtest_results(test_id, created_by="other") == ([], 0)
    assert database.list_abtest_results(test_id, offset=1, created_by="owner") == ([], 1)
    rows, total = database.list_abtest_results(test_id)
    assert total == 1
    assert [row["query_id"] for row in rows] == [query_id]
