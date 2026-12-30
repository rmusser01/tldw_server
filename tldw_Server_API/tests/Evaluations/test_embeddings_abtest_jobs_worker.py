from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

import tldw_Server_API.app.core.Evaluations.embeddings_abtest_jobs_worker as worker
from tldw_Server_API.app.core.Evaluations.embeddings_abtest_jobs import ABTEST_JOBS_JOB_TYPE


@pytest.mark.unit
@pytest.mark.asyncio
async def test_handle_abtest_job_invokes_runner(monkeypatch):
    called = {}

    async def _fake_run_abtest_full(db, config, test_id, user_id, media_db, *, execution_id=None):
        called["db"] = db
        called["config"] = config
        called["test_id"] = test_id
        called["user_id"] = user_id
        called["media_db"] = media_db

    class _Svc:
        def __init__(self):
            self.db = SimpleNamespace(
                get_abtest=lambda test_id, created_by: {"test_id": test_id, "created_by": created_by},
                resolve_abtest_run_config=lambda row, requested: requested.with_default_chunking(),
            )

    monkeypatch.setattr(worker, "get_unified_evaluation_service_for_user", lambda uid: _Svc())
    monkeypatch.setattr(worker, "_build_media_db", lambda user_id: object())
    monkeypatch.setattr(worker, "run_abtest_full", _fake_run_abtest_full)

    payload = {
        "test_id": "abtest_123",
        "config": {
            "arms": [{"provider": "openai", "model": "text-embedding-3-small"}],
            "media_ids": [],
            "retrieval": {"k": 3, "search_mode": "vector"},
            "queries": [{"text": "hello"}],
            "metric_level": "media",
        },
    }
    job = {
        "job_type": ABTEST_JOBS_JOB_TYPE,
        "payload": payload,
        "owner_user_id": "1",
    }

    result = await worker.handle_abtest_job(job)
    assert result["test_id"] == "abtest_123"
    assert called["test_id"] == "abtest_123"
    assert called["user_id"] == "1"
    assert called["config"].chunking is not None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_handle_abtest_job_preserves_string_owner_scope_for_bindings(monkeypatch):
    captured = {}

    async def _fake_run_abtest_full(db, config, test_id, user_id, media_db, *, execution_id=None):
        captured["db"] = db
        captured["config"] = config
        captured["test_id"] = test_id
        captured["run_user_id"] = user_id
        captured["media_db"] = media_db

    class _Svc:
        def __init__(self):
            self.db = SimpleNamespace(
                get_abtest=lambda test_id, created_by: {"test_id": test_id, "created_by": created_by},
                resolve_abtest_run_config=lambda row, requested: requested.with_default_chunking(),
            )

    def _service_for_user(user_id):
        captured["service_user_id"] = user_id
        return _Svc()

    def _build_media_db(user_id):
        captured["media_db_user_id"] = user_id
        return {"user_id": user_id}

    monkeypatch.setattr(worker, "get_unified_evaluation_service_for_user", _service_for_user)
    monkeypatch.setattr(worker, "_build_media_db", _build_media_db)
    monkeypatch.setattr(worker, "run_abtest_full", _fake_run_abtest_full)

    payload = {
        "test_id": "abtest_tenant",
        "config": {
            "arms": [{"provider": "openai", "model": "text-embedding-3-small"}],
            "media_ids": [],
            "retrieval": {"k": 3, "search_mode": "vector"},
            "queries": [{"text": "hello"}],
            "metric_level": "media",
        },
    }
    job = {
        "job_type": ABTEST_JOBS_JOB_TYPE,
        "payload": payload,
        "owner_user_id": "tenant-user",
    }

    result = await worker.handle_abtest_job(job)
    assert result["test_id"] == "abtest_tenant"
    assert captured["service_user_id"] == "tenant-user"
    assert captured["media_db_user_id"] == "tenant-user"
    assert captured["run_user_id"] == "tenant-user"
    assert captured["media_db"] == {"user_id": "tenant-user"}


@pytest.mark.asyncio
async def test_inline_configuration_does_not_bypass_abtest_ownership(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase

    db = EvaluationsDatabase(str(tmp_path / "shared.db"))
    test_id = db.create_abtest("private", {}, created_by="7")
    monkeypatch.setattr(worker, "get_unified_evaluation_service_for_user", lambda _: SimpleNamespace(db=db))
    media = Mock()
    runner = AsyncMock()
    monkeypatch.setattr(worker, "_build_media_db", media)
    monkeypatch.setattr(worker, "run_abtest_full", runner)
    job = {
        "job_type": ABTEST_JOBS_JOB_TYPE,
        "owner_user_id": "8",
        "payload": {
            "test_id": test_id,
            "user_id": "8",
            "config": {
                "arms": [{"provider": "openai", "model": "text-embedding-3-small"}],
                "media_ids": [],
                "retrieval": {"k": 3, "search_mode": "vector"},
                "queries": [{"text": "hello"}],
                "metric_level": "media",
            },
        },
    }
    with pytest.raises(worker.EmbeddingsABTestJobError) as exc:
        await worker.handle_abtest_job(job)
    assert not exc.value.retryable
    runner.assert_not_awaited()
    media.assert_not_called()
    assert db.get_abtest(test_id, created_by="7")["status"] == "pending"


@pytest.mark.asyncio
@pytest.mark.parametrize("job_type", [ABTEST_JOBS_JOB_TYPE, worker.ABTEST_JOBS_CLEANUP_TYPE])
async def test_payload_is_not_an_authority_for_ownerless_multi_user_jobs(monkeypatch, job_type):
    """Reject both job types before resolving any account database."""
    monkeypatch.setattr(
        "tldw_Server_API.app.core.AuthNZ.User_DB_Handling.is_single_user_mode", lambda: False,
    )
    service = Mock()
    monkeypatch.setattr(worker, "get_unified_evaluation_service_for_user", service)
    monkeypatch.setattr(worker, "cleanup_abtest_resources", Mock())
    with pytest.raises(worker.EmbeddingsABTestJobError) as exc:
        await worker.handle_abtest_job({
            "job_type": job_type,
            "payload": {"user_id": "7", "test_id": "a1"},
        })
    assert not exc.value.retryable
    service.assert_not_called()
