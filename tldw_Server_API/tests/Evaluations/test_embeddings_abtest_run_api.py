import json
import os
from typing import Tuple
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException, Response
from fastapi.testclient import TestClient


class _StoredDefinition:
    def resolve_abtest_run_config(self, row, requested):
        return requested.with_default_chunking()


@pytest.fixture()
def evals_client() -> Tuple[TestClient, dict]:
    """Provide a minimal FastAPI app mounting the evaluations router directly.

    Avoid main.py route gating by including the router here.
    """
    os.environ.setdefault("AUTH_MODE", "single_user")
    os.environ.setdefault("TESTING", "true")
    os.environ.setdefault("TEST_MODE", "true")

    from fastapi import FastAPI
    from tldw_Server_API.app.api.v1.endpoints.evaluations.evaluations_unified import router as evals_router
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings

    app = FastAPI()
    app.include_router(evals_router, prefix="/api/v1")

    api_key = get_settings().SINGLE_USER_API_KEY
    headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}
    client = TestClient(app)
    return client, headers


@pytest.mark.integration
def test_run_embeddings_abtest_synchronous_success(evals_client, monkeypatch):
    client, headers = evals_client

    # Patch evaluation service and runner to no-op
    class _DBStub(_StoredDefinition):
        def get_abtest(self, test_id, created_by=None):
            return {"test_id": test_id, "created_by": created_by or "tester"}
        def lookup_idempotency(self, *a, **kw):
            return None
        def record_idempotency(self, *a, **kw):
            return None
        def set_abtest_status(self, *a, **kw):
            return None

    class _SvcStub:
        def __init__(self):
            self.db = _DBStub()

    import tldw_Server_API.app.api.v1.endpoints.evaluations.evaluations_embeddings_abtest as ab
    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.unified_evaluation_service.get_unified_evaluation_service_for_user", lambda uid: _SvcStub())

    async def _fake_run_abtest_full(db, cfg, test_id, user_id, media_db, *, execution_id):
        assert execution_id.startswith("sync:")
        return None

    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.embeddings_abtest_service.run_abtest_full", _fake_run_abtest_full)

    payload = {
        "config": {
            "arms": [{"provider": "openai", "model": "text-embedding-3-small"}],
            "media_ids": [],
            "retrieval": {"k": 5, "search_mode": "vector"},
            "queries": [{"text": "hello"}],
            "metric_level": "media",
            "reuse_existing": True
        }
    }
    # Request should complete synchronously in TESTING mode
    r = client.post("/api/v1/evaluations/embeddings/abtest/mytest/run", json=payload, headers=headers)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["test_id"] == "mytest"
    assert body["status"] in ("completed", "running")
    # In TESTING env this should be completed
    if body["status"] == "completed":
        assert body.get("progress", {}).get("phase") == 1.0


@pytest.mark.integration
def test_run_embeddings_abtest_treats_testing_y_as_synchronous(evals_client, monkeypatch):
    client, headers = evals_client
    monkeypatch.setenv("TESTING", "y")

    class _DBStub(_StoredDefinition):
        def get_abtest(self, test_id, created_by=None):
            return {"test_id": test_id, "created_by": created_by or "tester"}
        def lookup_idempotency(self, *a, **kw):
            return None
        def record_idempotency(self, *a, **kw):
            return None
        def set_abtest_status(self, *a, **kw):
            return None

    class _SvcStub:
        def __init__(self):
            self.db = _DBStub()

    import tldw_Server_API.app.api.v1.endpoints.evaluations.evaluations_embeddings_abtest as ab

    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.unified_evaluation_service.get_unified_evaluation_service_for_user", lambda uid: _SvcStub())

    def _unexpected_jobs_manager():
        raise AssertionError("jobs path should not run")

    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.embeddings_abtest_jobs.abtest_jobs_manager", _unexpected_jobs_manager)

    calls = {"run": 0}

    async def _fake_run_abtest_full(db, cfg, test_id, user_id, media_db, *, execution_id):
        assert execution_id.startswith("sync:")
        calls["run"] += 1
        return None

    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.embeddings_abtest_service.run_abtest_full", _fake_run_abtest_full)

    payload = {
        "config": {
            "arms": [{"provider": "openai", "model": "text-embedding-3-small"}],
            "media_ids": [],
            "retrieval": {"k": 5, "search_mode": "vector"},
            "queries": [{"text": "hello"}],
            "metric_level": "media",
            "reuse_existing": True,
        }
    }
    r = client.post("/api/v1/evaluations/embeddings/abtest/mytest/run", json=payload, headers=headers)
    assert r.status_code == 200, r.text
    assert calls["run"] == 1


@pytest.mark.asyncio
async def test_run_embeddings_abtest_idempotent_replay_uses_stored_normalized_status(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_embeddings_abtest as ab
    from tldw_Server_API.app.api.v1.schemas.embeddings_abtest_schemas import EmbeddingsABTestRunRequest
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

    class _DBStub(_StoredDefinition):
        def get_abtest(self, test_id, created_by=None):
            return {
                "test_id": test_id,
                "created_by": created_by or "tenant-user",
                "status": "canceled",
                "stats_json": json.dumps({"progress": {"phase": 0.75}}),
            }

        def lookup_idempotency(self, *args, **kwargs):
            _ = (args, kwargs)
            return "mytest"

    class _SvcStub:
        def __init__(self):
            self.db = _DBStub()

    monkeypatch.setattr(ab, "enforce_heavy_evaluations_admin", lambda _principal: None)
    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.unified_evaluation_service.get_unified_evaluation_service_for_user", lambda _user_id: _SvcStub())

    result = await ab.run_embeddings_abtest(
        test_id="mytest",
        payload=EmbeddingsABTestRunRequest(
            config={
                "arms": [{"provider": "openai", "model": "text-embedding-3-small"}],
                "media_ids": [],
                "retrieval": {"k": 5, "search_mode": "vector"},
                "queries": [{"text": "hello"}],
            }
        ),
        user_ctx="tenant-user",
        _=None,
        __=None,
        media_db=None,
        principal=object(),
        current_user=User(id="tenant-user", username="tester", email=None, is_active=True),
        idempotency_key="idem-run-1",
        response=Response(),
    )

    assert result.status == "cancelled"
    assert result.progress == {"phase": 0.75}


@pytest.mark.asyncio
async def test_run_embeddings_abtest_sanitizes_enqueue_failure_log(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_embeddings_abtest as ab
    from tldw_Server_API.app.api.v1.schemas.embeddings_abtest_schemas import EmbeddingsABTestRunRequest
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

    class _LoggerStub:
        def __init__(self):
            self.errors = []

        def error(self, message, *args, **kwargs):
            self.errors.append((message, args, kwargs))

        def info(self, *args, **kwargs):
            pass

    class _DBStub(_StoredDefinition):
        def get_abtest(self, test_id, created_by=None):
            return {"test_id": test_id, "created_by": created_by or "tenant-user"}

        def lookup_idempotency(self, *args, **kwargs):
            return None

    class _SvcStub:
        def __init__(self):
            self.db = _DBStub()

    logger = _LoggerStub()

    monkeypatch.setenv("TESTING", "false")
    monkeypatch.setattr(ab, "logger", logger)
    monkeypatch.setattr(ab, "enforce_heavy_evaluations_admin", lambda _principal: None)
    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.unified_evaluation_service.get_unified_evaluation_service_for_user", lambda _user_id: _SvcStub())
    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.audit_adapter.log_run_started_async", AsyncMock())

    def _raise_queue_error():
        raise RuntimeError("queue backend leaked /private/evals-abtest-jobs.db")

    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.embeddings_abtest_jobs.abtest_jobs_manager", _raise_queue_error)

    with pytest.raises(HTTPException) as exc_info:
        await ab.run_embeddings_abtest(
            test_id="sensitive-test-id",
            payload=EmbeddingsABTestRunRequest(
                config={
                    "arms": [{"provider": "openai", "model": "text-embedding-3-small"}],
                    "media_ids": [],
                    "retrieval": {"k": 5, "search_mode": "vector"},
                    "queries": [{"text": "hello"}],
                }
            ),
            user_ctx="tenant-user",
            _=None,
            __=None,
            media_db=None,
            principal=object(),
            current_user=User(id="tenant-user", username="tester", email=None, is_active=True),
            idempotency_key=None,
            response=Response(),
        )

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "Failed to enqueue A/B test job"
    assert logger.errors == [("Failed to enqueue A/B test job", (), {})]
    logged = repr(logger.errors)
    assert "sensitive-test-id" not in logged
    assert "queue backend leaked" not in logged
    assert "/private/evals-abtest-jobs.db" not in logged


@pytest.mark.asyncio
async def test_run_embeddings_abtest_sanitizes_synchronous_failure_warning(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_embeddings_abtest as ab
    from tldw_Server_API.app.api.v1.schemas.embeddings_abtest_schemas import EmbeddingsABTestRunRequest
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

    class _LoggerStub:
        def __init__(self):
            self.infos = []
            self.warnings = []

        def info(self, message, *args, **kwargs):
            self.infos.append((message, args, kwargs))

        def warning(self, message, *args, **kwargs):
            self.warnings.append((message, args, kwargs))

    class _DBStub(_StoredDefinition):
        def __init__(self):
            self.status_updates = []

        def get_abtest(self, test_id, created_by=None):
            return {"test_id": test_id, "created_by": created_by or "tenant-user"}

        def lookup_idempotency(self, *args, **kwargs):
            return None

        def record_idempotency(self, *args, **kwargs):
            return None

        def set_abtest_status(self, *args, **kwargs):
            self.status_updates.append((args, kwargs))

    class _SvcStub:
        def __init__(self, db):
            self.db = db

    async def _raise_run_error(*args, **kwargs):
        raise RuntimeError("runner leaked /private/evals-abtest-run.db")

    logger = _LoggerStub()
    db = _DBStub()

    monkeypatch.setenv("TESTING", "true")
    monkeypatch.setattr(ab, "logger", logger)
    monkeypatch.setattr(ab, "enforce_heavy_evaluations_admin", lambda _principal: None)
    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.unified_evaluation_service.get_unified_evaluation_service_for_user", lambda _user_id: _SvcStub(db))
    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.audit_adapter.log_run_started_async", AsyncMock())
    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.embeddings_abtest_service.run_abtest_full", _raise_run_error)

    result = await ab.run_embeddings_abtest(
        test_id="sensitive-test-id",
        payload=EmbeddingsABTestRunRequest(
            config={
                "arms": [{"provider": "openai", "model": "text-embedding-3-small"}],
                "media_ids": [],
                "retrieval": {"k": 5, "search_mode": "vector"},
                "queries": [{"text": "hello"}],
            }
        ),
        user_ctx="tenant-user",
        _=None,
        __=None,
        media_db=None,
        principal=object(),
        current_user=User(id="tenant-user", username="tester", email=None, is_active=True),
        idempotency_key=None,
        response=Response(),
    )

    assert result.status == "failed"
    assert logger.warnings == [("A/B test synchronous run failed", (), {})]
    logged = repr(logger.warnings)
    assert "sensitive-test-id" not in logged
    assert "runner leaked" not in logged
    assert "/private/evals-abtest-run.db" not in logged


@pytest.mark.integration
@pytest.mark.parametrize("persistence", ["sqlalchemy", "legacy"])
def test_mounted_chunk_judgment_is_persisted(tmp_path, monkeypatch, evals_client, persistence):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
    from tldw_Server_API.app.core.Evaluations import unified_evaluation_service

    monkeypatch.setenv("EVALS_ABTEST_PERSISTENCE", persistence)
    db = EvaluationsDatabase(str(tmp_path / "evals.db"))
    monkeypatch.setattr(
        unified_evaluation_service, "get_unified_evaluation_service_for_user", lambda _: SimpleNamespace(db=db)
    )
    client, headers = evals_client
    url = "/api/v1/evaluations/embeddings/abtest"
    cfg = {
        "arms": [{"provider": "openai", "model": "text-embedding-3-small"}],
        "retrieval": {"k": 2},
        "queries": [{"text": "find", "expected_chunk_ids": ["mid1_ch0"]}],
        "metric_level": "chunk",
    }
    created = client.post(url, headers=headers, json={"name": "chunk truth", "config": cfg})
    assert created.status_code == 200, created.text  # nosec B101
    tid = created.json()["test_id"]
    (row,) = db.get_abtest_queries(tid)
    assert json.loads(row["ground_truth_ids"]) == ["mid1_ch0"]  # nosec B101
    cfg["queries"] = [{"text": "find", "expected_ids": [1]}]
    assert client.post(f"{url}/{tid}/run", headers=headers, json={"config": cfg}).status_code == 422  # nosec B101
