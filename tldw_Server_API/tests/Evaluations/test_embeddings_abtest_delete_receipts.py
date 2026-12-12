"""Mount the public A/B delete route with native Evaluations persistence."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI, Header
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_unified as route
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations import embeddings_abtest_service as service

pytestmark = pytest.mark.integration
DELETE_TYPE = "emb_abtest_delete"


@pytest.fixture(params=["legacy", "repo"])
def api(request, tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("EVALS_ABTEST_PERSISTENCE", request.param)
    state = SimpleNamespace(path=tmp_path / "evals.db", audit=AsyncMock(), vectors=Mock())
    state.db = EvaluationsDatabase(str(state.path))
    assert (state.db._abtest_store is not None) == (request.param == "repo")  # nosec B101
    app = FastAPI()
    app.include_router(route.router, prefix="/api/v1")

    def user(x_owner: int = Header(default=17)):
        return User(id=x_owner, username=f"reader-{x_owner}", is_active=True)

    app.dependency_overrides[route.get_eval_request_user] = user
    app.dependency_overrides[route.verify_api_key] = lambda: "fixture"
    app.dependency_overrides[route.check_evaluation_rate_limit] = lambda: None
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=17, roles=["admin"], is_admin=True
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.unified_evaluation_service.get_unified_evaluation_service_for_user",
        lambda owner: state,
    )
    monkeypatch.setattr(service, "get_collection_manager", lambda **kwargs: state.vectors)
    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.audit_adapter.log_evaluation_deleted_async", state.audit)
    with TestClient(app, raise_server_exceptions=False) as client:
        state.client = client
        yield state


def create(api, name, owner="17"):
    test_id = api.db.create_abtest(name, {}, created_by=owner)
    api.db.upsert_abtest_arm(test_id, 0, "fixture", "tiny", collection_name=name, status="ready")
    return test_id


def delete(api, target, key=None, owner="17"):
    headers = {"X-Owner": owner}
    if key is not None:
        headers["Idempotency-Key"] = key
    return api.client.delete(f"/api/v1/evaluations/embeddings/abtest/{target}", headers=headers)


def test_retry_after_reopen_returns_identical_body_without_repeating_effects(api):
    test_id = create(api, "one")
    first = delete(api, test_id, "one-key")
    assert first.status_code == 200 and "X-Idempotent-Replay" not in first.headers  # nosec B101
    assert first.json() == {"status": "deleted", "test_id": test_id}  # nosec B101
    api.db = EvaluationsDatabase(str(api.path))
    assert api.db.get_abtest(test_id) is None  # nosec B101
    replay = delete(api, test_id, "one-key")
    assert (replay.status_code, replay.content) == (200, first.content)  # nosec B101
    assert replay.headers["X-Idempotent-Replay"] == "true"  # nosec B101
    assert replay.headers["Idempotency-Key"] == "one-key"  # nosec B101
    api.vectors.delete_collection.assert_called_once_with("one")
    api.audit.assert_awaited_once_with(user_id="17", eval_id=test_id)


def test_key_is_bound_to_owner_and_target_and_unknowns_stay_missing(api):
    first, second = create(api, "first"), create(api, "second")
    foreign = create(api, "foreign", owner="18")
    assert delete(api, first, "shared").status_code == 200  # nosec B101
    assert delete(api, second, "shared").status_code == 409  # nosec B101
    assert api.db.get_abtest(second) is not None  # nosec B101
    assert delete(api, first, "shared", owner="18").status_code == 404  # nosec B101
    assert delete(api, foreign, "unused").status_code == 404  # nosec B101
    assert delete(api, "abtest_unknown", "unused").status_code == 404  # nosec B101
    assert delete(api, first).status_code == 404  # nosec B101
    assert delete(api, second, "unused").status_code == 200  # nosec B101
    assert delete(api, foreign, "shared", owner="18").status_code == 200  # nosec B101
    assert api.audit.await_count == 3  # nosec B101


def test_preupgrade_mapping_on_absent_target_replays_only_its_own_delete(api):
    target = "abtest_historical"
    api.db.record_idempotency(DELETE_TYPE, "legacy", target, "17")
    api.db = EvaluationsDatabase(str(api.path))
    replay = delete(api, target, "legacy")
    assert replay.status_code == 200 and replay.headers["X-Idempotent-Replay"] == "true"  # nosec B101
    assert replay.json() == {"status": "deleted", "test_id": target}  # nosec B101
    live = create(api, "untouched")
    assert delete(api, live, "legacy").status_code == 409  # nosec B101
    assert api.db.get_abtest(live) is not None  # nosec B101
    api.vectors.delete_collection.assert_not_called()
    api.audit.assert_not_called()


def test_failed_receipt_commit_keeps_history_and_allows_retry(api):
    target = api.db.create_abtest("retry", {}, created_by="17")
    api.db.insert_abtest_queries(target, [{"text": "original"}])
    with sqlite3.connect(api.path) as conn:
        conn.executescript("""
            CREATE TABLE prerequisite(id INTEGER PRIMARY KEY);
            CREATE TABLE pending(parent INTEGER REFERENCES prerequisite(id) DEFERRABLE INITIALLY DEFERRED);
            CREATE TRIGGER fail_receipt AFTER INSERT ON idempotency_keys
            WHEN NEW.entity_type = 'emb_abtest_delete'
            BEGIN INSERT INTO pending VALUES (1); END;
        """)
    assert delete(api, target, "retry").status_code == 500  # nosec B101
    assert api.db.get_abtest(target) is not None  # nosec B101
    assert len(api.db.get_abtest_queries(target)) == 1  # nosec B101
    assert api.db.lookup_idempotency(DELETE_TYPE, "retry", "17") is None  # nosec B101
    api.audit.assert_not_called()
    with sqlite3.connect(api.path) as conn:
        conn.execute("DROP TRIGGER fail_receipt")
    assert delete(api, target, "retry").status_code == 200  # nosec B101
    assert delete(api, target, "retry").headers["X-Idempotent-Replay"] == "true"  # nosec B101
    api.audit.assert_awaited_once()


@pytest.mark.parametrize("same_target", [True, False])
def test_concurrent_requests_preserve_the_winning_target_and_effects(api, same_target):
    first = create(api, "one")
    second = first if same_target else create(api, "two")
    start = Barrier(2)

    def run(target):
        start.wait(timeout=10)
        return delete(api, target, "race")

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(run, [first, second]))
    assert sorted(r.status_code for r in responses) == ([200, 200] if same_target else [200, 409])  # nosec B101
    assert sum(r.headers.get("X-Idempotent-Replay") == "true" for r in responses) == int(same_target)  # nosec B101
    completed = next(r.json()["test_id"] for r in responses if r.status_code == 200)
    assert api.db.lookup_idempotency(DELETE_TYPE, "race", "17") == completed  # nosec B101
    assert api.db.get_abtest(completed) is None  # nosec B101
    if not same_target:
        assert api.db.get_abtest(second if completed == first else first) is not None  # nosec B101
    api.vectors.delete_collection.assert_called_once()
    api.audit.assert_awaited_once_with(user_id="17", eval_id=completed)


def test_partially_released_test_keeps_its_key_across_worker_restart(api):
    target = create(api, "released-first")
    api.db.upsert_abtest_arm(target, 1, "fixture", "tiny", collection_name="retry-second", status="ready")
    other = create(api, "unrelated")
    physical = {"released-first", "retry-second", "unrelated"}

    def offline_once(name):
        if name == "retry-second":
            raise RuntimeError("Temporarily offline")
        physical.remove(name)

    api.vectors.delete_collection.side_effect = offline_once
    api.vectors.list_collections.side_effect = lambda: sorted(physical)
    interrupted = delete(api, target, "interrupted")
    assert interrupted.status_code == 500  # nosec B101
    assert interrupted.json() == {"detail": "Failed to delete A/B test"}  # nosec B101
    assert physical == {"retry-second", "unrelated"}  # nosec B101
    api.db = EvaluationsDatabase(str(api.path))
    assert api.db.get_abtest(target) is not None  # nosec B101
    assert api.db.lookup_idempotency(DELETE_TYPE, "interrupted", "17") is None  # nosec B101
    assert delete(api, other, "interrupted").status_code == 409  # nosec B101
    api.audit.assert_not_called()

    api.vectors.delete_collection.side_effect = physical.remove
    assert delete(api, target, "interrupted").status_code == 200  # nosec B101
    assert delete(api, target, "interrupted").headers["X-Idempotent-Replay"] == "true"  # nosec B101
    assert [call.args[0] for call in api.vectors.delete_collection.call_args_list] == [  # nosec B101
        "released-first",
        "retry-second",
        "retry-second",
    ]
    assert physical == {"unrelated"}  # nosec B101
    api.audit.assert_awaited_once_with(user_id="17", eval_id=target)


@pytest.mark.postgres
def test_postgres_delete_binds_key_before_history_disappears(api, pg_database_config):
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    api.db = EvaluationsDatabase(None, backend=backend)
    try:
        first, second = create(api, "first"), create(api, "second")
        original = delete(api, first, "native")
        assert original.status_code == 200  # nosec B101
        api.db = EvaluationsDatabase(None, backend=backend)
        replay = delete(api, first, "native")
        assert replay.content == original.content and replay.headers["X-Idempotent-Replay"] == "true"  # nosec B101
        assert delete(api, second, "native").status_code == 409  # nosec B101
        assert delete(api, first, "native", owner="18").status_code == 404  # nosec B101
        assert api.db.get_abtest(second, created_by="17") is not None  # nosec B101
        api.vectors.delete_collection.assert_called_once_with("first")
        api.audit.assert_awaited_once_with(user_id="17", eval_id=first)
    finally:
        backend.get_pool().close_all()
