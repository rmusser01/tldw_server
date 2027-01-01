"""Mounted embedding recommendation apply must commit only its owner's audit field."""

from __future__ import annotations

import base64
import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_recipes as endpoint
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_single_user_instance
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations import recipe_runs_service
from tldw_Server_API.app.core.Evaluations.evaluation_recipe_schemas import RecommendationSlot
from tldw_Server_API.app.core.Evaluations.recipes import embeddings_recipe_hints as hints
from tldw_Server_API.app.core.Evaluations.run_state import RunStatus

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

BODY = {
    "slot_name": "best_overall",
    "candidate_run_id": "arm-1",
    "confirmed_provider": "openai",
    "confirmed_model": "example",
}


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def audit_db(request, tmp_path):
    if request.param == "sqlite":
        yield EvaluationsDatabase(str(tmp_path / "apply.db"))
        return
    from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend

    backend = PostgreSQLBackend(request.getfixturevalue("pg_database_config"))
    try:
        yield EvaluationsDatabase(None, backend=backend)
    finally:
        backend.get_pool().close_all()


@pytest.fixture
def mounted(audit_db, monkeypatch):
    from tldw_Server_API.app.main import app

    monkeypatch.setattr(
        recipe_runs_service,
        "get_recipe_runs_service_for_user",
        lambda user_id: recipe_runs_service.RecipeRunsService(db=audit_db, user_id=user_id),
    )
    monkeypatch.setattr(hints, "get_current_embedding_config", lambda: {"provider": "local", "model": "previous"})
    for key in ("EMBEDDINGS_DEFAULT_PROVIDER", "EMBEDDINGS_PROVIDER", "EMBEDDINGS_DEFAULT_MODEL", "EMBEDDINGS_MODEL"):
        monkeypatch.delenv(key, raising=False)
    updater = Mock(return_value=None)
    monkeypatch.setitem(app.dependency_overrides, endpoint.get_recipe_config_updater, lambda: updater)
    return updater


def _run(db, metadata):
    return db.create_recipe_run(
        recipe_id="embeddings_model_selection",
        recipe_version="1",
        status=RunStatus.COMPLETED,
        dataset_content_hash="test-snapshot",
        metadata=metadata,
        recommendation_slots={
            "best_overall": RecommendationSlot(
                candidate_run_id="arm-1",
                metadata={"provider": "openai", "model": "example", "apply_eligible": True},
            )
        },
    )


def _notify_before_write(get_connection, event):
    """Signal after any projected reads and immediately before the actual row write."""

    @contextmanager
    def connect():
        with get_connection() as conn:

            class Cursor:
                def __init__(self):
                    self.inner = conn.cursor()

                def execute(self, query, *args):
                    if "UPDATE EVALUATION_RECIPE_RUNS" in " ".join(query.upper().split()):
                        event.set()
                    return self.inner.execute(query, *args)

                def __getattr__(self, key):
                    return getattr(self.inner, key)

            class Connection:
                cursor = Cursor

                def __getattr__(self, key):
                    return getattr(conn, key)

            yield Connection()

    return connect


@pytest.mark.parametrize("outcome", ["applied", "failed", "owner_changed", "invalid_owner"])
async def test_apply_preserves_concurrent_metadata_and_checks_current_owner(
    audit_db,
    mounted,
    async_api_client,
    auth_headers,
    monkeypatch,
    outcome,
):
    owner = get_single_user_instance().id_str
    audit_key = hints.APPLY_AUDIT_METADATA_KEY
    monkeypatch.setattr(get_settings(), "BYOK_ENCRYPTION_KEY", base64.b64encode(secrets.token_bytes(32)).decode())
    private_config = {"provider_options": {"worker_only": "original execution data"}}
    envelope = recipe_runs_service.encrypt_recipe_run_config_for_metadata(private_config)
    metadata = {
        "owner_user_id": owner,
        "run_config_internal": {"private": "legacy execution data"},
        "run_config_encrypted": envelope,
        "inline_dataset": [{"input": "captured"}],
        "unrelated": {"version": 1},
        audit_key: {"previous_attempt_only": True},
    }
    run_id = _run(audit_db, metadata)
    path = f"/api/v1/evaluations/recipe-runs/{run_id}"
    raw_connection = audit_db.get_connection
    write_attempt, lock_held = Event(), Event()
    monkeypatch.setattr(audit_db, "get_connection", _notify_before_write(raw_connection, write_attempt))
    concurrent = {**metadata, "unrelated": {"version": 2}}
    if outcome == "owner_changed":
        concurrent["owner_user_id"] = "another-owner"
    elif outcome == "invalid_owner":
        concurrent["owner_user_id"] = True

    def concurrent_edit():
        with raw_connection() as conn:
            conn.cursor().execute(
                "UPDATE evaluation_recipe_runs SET metadata_json = ? WHERE run_id = ?",
                (json.dumps(concurrent), run_id),
            )
            lock_held.set()
            assert write_attempt.wait(8)
            conn.commit()

    observed_pending = []

    def config_update(*args, **kwargs):
        observed_pending.append(audit_db.get_recipe_run(run_id).metadata.copy())
        if outcome == "failed":
            raise OSError("updater unavailable")

    mounted.side_effect = config_update
    with ThreadPoolExecutor(max_workers=1) as executor:
        updater = executor.submit(concurrent_edit)
        assert lock_held.wait(8)
        try:
            response = await async_api_client.post(f"{path}/apply", json=BODY, headers=auth_headers)
        finally:
            write_attempt.set()
        updater.result(timeout=8)

    stored = audit_db.get_recipe_run(run_id).metadata
    if outcome in {"owner_changed", "invalid_owner"}:
        assert response.status_code == 404
        mounted.assert_not_called()
        assert stored == concurrent
        return

    assert response.status_code == (200 if outcome == "applied" else 500)
    assert len(observed_pending) == 1
    for state, status in ((observed_pending[0], "pending"), (stored, outcome)):
        assert {k: v for k, v in state.items() if k != audit_key} == {
            k: v for k, v in concurrent.items() if k != audit_key
        }
        assert state[audit_key]["status"] == status
        assert "previous_attempt_only" not in state[audit_key]
    detail = await async_api_client.get(path, headers=auth_headers)
    assert detail.status_code == 200
    assert "run_config_internal" not in detail.json()["metadata"]
    assert "run_config_encrypted" not in detail.json()["metadata"]
    assert recipe_runs_service.decrypt_recipe_run_config_from_metadata(stored) == private_config


@pytest.mark.parametrize(("single_user", "expected"), [(True, 200), (False, 404)])
async def test_legacy_unowned_apply_obeys_mode(
    audit_db,
    mounted,
    async_api_client,
    auth_headers,
    monkeypatch,
    single_user,
    expected,
):
    monkeypatch.setattr(recipe_runs_service, "is_single_user_mode", lambda: single_user)
    run_id = _run(audit_db, {"legacy": True})
    response = await async_api_client.post(
        f"/api/v1/evaluations/recipe-runs/{run_id}/apply",
        json=BODY,
        headers=auth_headers,
    )
    assert response.status_code == expected
    stored = audit_db.get_recipe_run(run_id).metadata
    if single_user:
        assert stored[hints.APPLY_AUDIT_METADATA_KEY]["status"] == "applied"
        assert "owner_user_id" not in stored
    else:
        assert stored == {"legacy": True}
        mounted.assert_not_called()


async def test_late_unrelated_metadata_writer_preserves_completed_apply(
    audit_db,
    mounted,
    async_api_client,
    auth_headers,
):
    owner = get_single_user_instance().id_str
    audit_key = hints.APPLY_AUDIT_METADATA_KEY
    run_id = _run(audit_db, {"owner_user_id": owner, audit_key: {"stale_key": True}})
    started, can_commit = Event(), Event()

    def other_writer():
        prior = audit_db.get_recipe_run(run_id).metadata
        started.set()
        assert can_commit.wait(8)
        assert audit_db.update_recipe_run(run_id, metadata={**prior, "other_update": True})

    with ThreadPoolExecutor(max_workers=1) as executor:
        late = executor.submit(other_writer)
        assert started.wait(8)
        try:
            response = await async_api_client.post(
                f"/api/v1/evaluations/recipe-runs/{run_id}/apply",
                json=BODY,
                headers=auth_headers,
            )
            committed = audit_db.get_recipe_run(run_id).metadata[audit_key]
        finally:
            can_commit.set()
        late.result(timeout=8)
    assert response.status_code == 200
    assert committed["status"] == "applied"
    stored = audit_db.get_recipe_run(run_id)
    assert stored.metadata["other_update"]
    assert stored.metadata[audit_key] == committed
