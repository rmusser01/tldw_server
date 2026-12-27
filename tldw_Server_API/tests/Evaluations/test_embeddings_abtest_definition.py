"""Exercise complete A/B definition admission through the API and both persistence modes."""

import copy
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI, Header
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_embeddings_abtest as api
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import get_settings, reset_settings
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations import audit_adapter, embeddings_abtest_jobs, unified_evaluation_service
from tldw_Server_API.app.core.Evaluations import embeddings_abtest_jobs_worker as worker

pytestmark = pytest.mark.integration
URL = "/embeddings/abtest"
CONFIG = {
    "arms": [{"provider": "local", "model": "a"}, {"provider": "local", "model": "b"}],
    "queries": [{"text": "first", "expected_ids": [21]}, {"text": "second", "expected_ids": [22]}],
    "retrieval": {"k": 1},
}


@pytest.fixture(params=["repo", "legacy"])
def state(tmp_path, monkeypatch, request):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("EVALS_ABTEST_PERSISTENCE", request.param)
    monkeypatch.setenv("TESTING", "false")
    monkeypatch.setenv("EVALS_HEAVY_ADMIN_ONLY", "false")
    monkeypatch.setenv("AUTH_MODE", "single_user")
    reset_settings()
    path = tmp_path / "evals.db"
    result = SimpleNamespace(path=path, db=EvaluationsDatabase(str(path)), jobs=Mock(), audit=AsyncMock())
    assert bool(result.db._abtest_store) == (request.param == "repo")  # nosec B101
    app = FastAPI()
    app.include_router(api.abtest_router)
    app.dependency_overrides[api.get_media_db_for_user] = lambda: None
    app.dependency_overrides[api.get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=17, roles=["admin"], is_admin=True
    )
    app.dependency_overrides[api.verify_api_key] = lambda: "fixture"
    app.dependency_overrides[api.check_evaluation_rate_limit] = lambda: None

    def user(x_owner: int = Header(default=17)):
        return User(id=x_owner, username=str(x_owner), is_active=True)

    app.dependency_overrides[api.get_eval_request_user] = user
    monkeypatch.setattr(unified_evaluation_service, "get_unified_evaluation_service_for_user", lambda uid: result)
    monkeypatch.setattr(audit_adapter, "log_evaluation_created_async", result.audit)
    monkeypatch.setattr(audit_adapter, "log_run_started_async", AsyncMock())
    monkeypatch.setattr(embeddings_abtest_jobs, "abtest_jobs_manager", lambda: result.jobs)
    result.jobs.create_job.return_value = {"id": 42}
    with TestClient(app, raise_server_exceptions=False) as client:
        client.headers["X-API-KEY"] = get_settings().SINGLE_USER_API_KEY
        result.client = client
        yield result
    reset_settings()


def create(state, *, key="key", owner=17, name="experiment", config=CONFIG):
    return state.client.post(
        URL, json={"name": name, "config": config}, headers={"Idempotency-Key": key, "X-Owner": str(owner)}
    )


def counts(state):
    with state.db.get_connection() as conn:
        row = conn.execute("""
            SELECT (SELECT count(*) FROM embedding_abtests) AS definitions,
                   (SELECT count(*) FROM embedding_abtest_arms) AS arms,
                   (SELECT count(*) FROM embedding_abtest_queries) AS queries,
                   (SELECT count(*) FROM idempotency_keys) AS claims
        """).fetchone()
        return tuple(row[key] for key in ("definitions", "arms", "queries", "claims"))


def test_mid_batch_rollback_and_retry(state):
    with sqlite3.connect(state.path) as conn:
        conn.execute("""CREATE TRIGGER reject_second BEFORE INSERT ON embedding_abtest_queries
                        WHEN NEW.text = 'second' BEGIN SELECT RAISE(ABORT, 'second query rejected'); END""")
    assert create(state).status_code == 500  # nosec B101
    assert counts(state) == (0, 0, 0, 0)  # nosec B101
    state.audit.assert_not_called()
    with sqlite3.connect(state.path) as conn:
        conn.execute("DROP TRIGGER reject_second")
    assert create(state).status_code == 200  # nosec B101
    assert create(state).headers["X-Idempotent-Replay"] == "true"  # nosec B101
    assert counts(state) == (1, 2, 2, 1)  # nosec B101
    state.audit.assert_awaited_once()


def test_one_transaction_for_one_hundred_queries(state, monkeypatch):
    statements = []
    connect = sqlite3.connect

    def traced(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", traced)
    cfg = {**CONFIG, "queries": [{"text": str(i)} for i in range(100)]}
    monkeypatch.setenv("EVALS_ABTEST_MAX_QUERIES", "100")
    assert create(state, config=cfg).status_code == 200  # nosec B101
    assert sum("INSERT INTO embedding_abtest_queries" in sql for sql in statements) == 100  # nosec B101
    assert statements.count("COMMIT") == 1  # nosec B101
    assert counts(state) == (1, 2, 100, 1)  # nosec B101


def check_concurrent_creates(state):
    start = Barrier(2)

    def race(_):
        start.wait(timeout=10)
        return create(state)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(race, range(2)))
    assert [result.status_code for result in results] == [200, 200]  # nosec B101
    test_id = results[0].json()["test_id"]
    assert results[1].json()["test_id"] == test_id  # nosec B101
    assert sum("X-Idempotent-Replay" in r.headers for r in results) == 1  # nosec B101
    assert counts(state) == (1, 2, 2, 1)  # nosec B101
    assert create(state, name="different").status_code == 409  # nosec B101
    assert create(state, config={**CONFIG, "queries": [{"text": "changed"}]}).status_code == 409  # nosec B101
    assert create(state, owner=18).json()["test_id"] != test_id  # nosec B101
    return test_id


def test_concurrent_create_owner_and_payload(state):
    check_concurrent_creates(state)


@pytest.mark.postgres
def test_postgres_concurrent_create_and_jsonb_replay(state, pg_database_config):
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    try:
        state.db = EvaluationsDatabase(None, backend=backend)
        test_id = check_concurrent_creates(state)
        run = state.client.post(f"{URL}/{test_id}/run", json={"config": CONFIG})
        assert run.status_code == 200, run.text  # nosec B101
        payload = run.json()
        assert payload["test_id"] == test_id  # nosec B101
        assert payload["status"] == "running"  # nosec B101
    finally:
        backend.get_pool().close_all()


def check_run_stats(state, *, postgres):
    test_id = create(state).json()["test_id"]
    path = f"{URL}/{test_id}"
    headers = {"Idempotency-Key": "start"}
    run = state.client.post(f"{path}/run", json={"config": CONFIG}, headers=headers)
    assert run.status_code == 200, run.text  # nosec B101
    state.jobs.create_job.assert_called_once()
    replay = state.client.post(f"{path}/run", json={"config": CONFIG}, headers=headers)
    assert replay.headers["X-Idempotent-Replay"] == "true"  # nosec B101
    assert replay.json()["progress"] == {"phase": 0.01}  # nosec B101
    state.jobs.create_job.assert_called_once()
    assert state.client.get(path).json()["status"] == "running"  # nosec B101

    arm_id = state.db.upsert_abtest_arm(
        test_id, 0, "local", "a", status="ready",
        stats_json={"doc_count": 2, "chunk_count": 3}, metadata_json={"source": "café"},
    )
    query_id = state.db.get_abtest_queries(test_id)[0]["query_id"]
    state.db.insert_abtest_result(
        test_id, arm_id, query_id, ["21"], scores=[0.8], metrics={"hit": 1.0},
        ranked_distances=[0.2], ranked_metadatas=[{"source": "café"}],
        ranked_documents=["café"], rerank_scores=[0.6],
    )
    metrics = {"recall": 0.5}
    stats = {"progress": {"phase": 1.0}, "aggregates": {arm_id: metrics}}
    state.db.set_abtest_status(test_id, "completed", stats_json=stats, created_by="17")
    with state.db.get_connection() as conn:
        stored = conn.execute("SELECT stats_json FROM embedding_abtests WHERE test_id = ?", (test_id,)).fetchone()
    if postgres:
        assert stored["stats_json"] == stats  # nosec B101
    else:
        assert isinstance(stored["stats_json"], str)  # nosec B101
        assert json.loads(stored["stats_json"]) == stats  # nosec B101
        if state.db._abtest_store:
            assert stored["stats_json"] == json.dumps(stats, sort_keys=True)  # nosec B101
    summary = state.client.get(path).json()
    assert summary["status"] == "completed"  # nosec B101
    assert summary["arms"][0]["metrics"] == metrics  # nosec B101
    assert summary["arms"][0]["doc_counts"] == {"docs": 2, "chunks": 3}  # nosec B101
    result = state.client.get(f"{path}/results").json()
    assert result["summary"]["arms"][0]["metrics"] == metrics  # nosec B101
    row = result["results"][0]
    expected = {
        "ranked_ids": ["21"], "scores": [0.8], "metrics": {"hit": 1.0},
        "ranked_distances": [0.2], "ranked_metadatas": [{"source": "café"}],
        "ranked_documents": ["café"], "rerank_scores": [0.6],
    }
    assert {key: row[key] for key in expected} == expected  # nosec B101
    assert isinstance(row["created_at"], str)  # nosec B101


def test_sqlite_run_persists_readable_stats(state):
    check_run_stats(state, postgres=False)


@pytest.mark.postgres
def test_postgres_run_persists_readable_stats(state, pg_database_config):
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    try:
        state.db = EvaluationsDatabase(None, backend=backend)
        check_run_stats(state, postgres=True)
    finally:
        backend.get_pool().close_all()


@pytest.mark.parametrize("change", ["text", "expected_ids", "arms"])
def test_divergent_run_is_rejected_even_on_replay(state, change):
    test_id = create(state).json()["test_id"]
    url = f"{URL}/{test_id}/run"
    headers = {"Idempotency-Key": "run-1"}
    cfg = copy.deepcopy(CONFIG)
    accepted = state.client.post(url, json={"config": cfg}, headers=headers)
    assert accepted.status_code == 200, accepted.text  # nosec B101
    if change == "arms":
        cfg["arms"].pop()
    else:
        cfg["queries"][0][change] = "changed" if change == "text" else [23]
    for candidate_headers in ({}, headers):
        response = state.client.post(url, json={"config": cfg}, headers=candidate_headers)
        assert response.status_code == 409, response.text  # nosec B101
    state.jobs.create_job.assert_called_once()
    assert len(state.db.get_abtest_arms(test_id)) == 2  # nosec B101


def test_legacy_definition_and_actual_query_quota(state, monkeypatch):
    # Before atomic creation, callers wrote all three parts separately.
    test_id = state.db.create_abtest("legacy", CONFIG, created_by="17")
    for index, arm in enumerate(CONFIG["arms"]):
        state.db.upsert_abtest_arm(test_id, index, arm["provider"], arm["model"])
    state.db.insert_abtest_queries(test_id, CONFIG["queries"])
    url = f"{URL}/{test_id}/run"
    monkeypatch.setenv("EVALS_ABTEST_MAX_QUERIES", "1")
    assert state.client.post(url, json={"config": {**CONFIG, "queries": CONFIG["queries"][:1]}}).status_code == 409  # nosec B101
    assert state.client.post(url, json={"config": CONFIG}).status_code == 429  # nosec B101
    monkeypatch.setenv("EVALS_ABTEST_MAX_QUERIES", "2")
    assert state.client.post(url, json={"config": CONFIG}).status_code == 200  # nosec B101
    assert state.jobs.create_job.call_args.kwargs["payload"]["config"]["queries"][1]["expected_ids"] == [22]  # nosec B101
    state.db.insert_abtest_queries(test_id, [{"text": "stray"}])
    assert state.client.post(url, json={"config": CONFIG}).status_code == 409  # nosec B101
    state.jobs.create_job.assert_called_once()


@pytest.mark.asyncio
async def test_old_job_with_divergent_snapshot_stops_before_vector_work(state, monkeypatch):
    test_id = create(state).json()["test_id"]
    monkeypatch.setattr(worker, "get_unified_evaluation_service_for_user", lambda uid: state)
    build_media = Mock(side_effect=AssertionError("vector work started"))
    monkeypatch.setattr(worker, "_build_media_db", build_media)
    job = {
        "job_type": worker.ABTEST_JOBS_JOB_TYPE,
        "owner_user_id": "17",
        "payload": {
            "test_id": test_id,
            "config": {**CONFIG, "queries": [{"text": "changed"}]},
        },
    }
    with pytest.raises(worker.EmbeddingsABTestJobError) as error:
        await worker.handle_abtest_job(job)
    assert not error.value.retryable  # nosec B101
    build_media.assert_not_called()


def test_replay_of_created_definition_after_quota_change(state, monkeypatch):
    test_id = create(state).json()["test_id"]
    monkeypatch.setenv("EVALS_ABTEST_MAX_QUERIES", "1")
    replay = create(state)
    assert replay.status_code == 200 and replay.json()["test_id"] == test_id  # nosec B101
    assert replay.headers["X-Idempotent-Replay"] == "true"  # nosec B101
    assert create(state, key="new").status_code == 429  # nosec B101
    assert counts(state) == (1, 2, 2, 1)  # nosec B101


def test_suppressed_query_insert_cannot_publish_a_partial_definition(state):
    with sqlite3.connect(state.path) as conn:
        conn.execute("""CREATE TRIGGER skip_query BEFORE INSERT ON embedding_abtest_queries
                        WHEN NEW.text = 'second' BEGIN SELECT RAISE(IGNORE); END""")
    assert create(state).status_code == 500  # nosec B101
    assert counts(state) == (0, 0, 0, 0)  # nosec B101


def test_run_key_for_one_definition_cannot_acknowledge_another(state):
    first = create(state, key="first").json()["test_id"]
    second = create(state, key="second").json()["test_id"]
    headers = {"Idempotency-Key": "run"}
    assert state.client.post(f"{URL}/{first}/run", json={"config": CONFIG}, headers=headers).status_code == 200  # nosec B101
    assert state.client.post(f"{URL}/{second}/run", json={"config": CONFIG}, headers=headers).status_code == 409  # nosec B101
    state.jobs.create_job.assert_called_once()
