import json

import pytest

from tldw_Server_API.app.api.v1.schemas.embeddings_abtest_schemas import (
    ABTestArm,
    ABTestChunking,
    ABTestQuery,
    ABTestRetrieval,
    EmbeddingsABTestConfig,
)
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.Jobs.manager import JobManager
import tldw_Server_API.app.core.Evaluations.embeddings_abtest_jobs_worker as worker


@pytest.mark.integration
@pytest.mark.asyncio
async def test_abtest_job_retries_then_marks_failed(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("TESTING", "false")
    monkeypatch.setenv("EVALS_HEAVY_ADMIN_ONLY", "false")
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("EVALUATIONS_TEST_DB_PATH", str(tmp_path / "evals.db"))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_db"))
    reset_settings()

    config = EmbeddingsABTestConfig(
        arms=[ABTestArm(provider="openai", model="text-embedding-3-small")],
        media_ids=[],
        chunking=ABTestChunking(method="sentences", size=200, overlap=20, language="en"),
        retrieval=ABTestRetrieval(k=3, search_mode="vector"),
        queries=[ABTestQuery(text="hello", expected_ids=[1])],
        metric_level="media",
        reuse_existing=True,
    )

    svc = worker.get_unified_evaluation_service_for_user(1)
    test_id, _ = svc.db.create_or_get_abtest(name="retry-test", config=config, created_by="1")

    async def _boom(*args, **kwargs):
        raise worker.EmbeddingsABTestRunError("boom", retryable=True)

    monkeypatch.setattr(worker, "run_abtest_full", _boom)
    monkeypatch.setattr(worker, "_build_media_db", lambda user_id: None)

    jm = JobManager()
    from tldw_Server_API.app.core.Jobs.manager import JobManager as _JM
    _JM.set_acquire_gate(False)

    jm.create_job(
        domain="evaluations",
        queue="default",
        job_type="embeddings_abtest_run",
        payload={"test_id": test_id, "config": config.model_dump(), "user_id": "1"},
        owner_user_id="1",
        max_retries=1,
    )

    job = jm.acquire_next_job(domain="evaluations", queue="default", lease_seconds=10, worker_id="w1")
    assert job is not None
    with pytest.raises(worker.EmbeddingsABTestRunError) as exc:
        await worker.handle_abtest_job(job)
    jm.fail_job(
        int(job["id"]),
        error=str(exc.value),
        retryable=bool(getattr(exc.value, "retryable", True)),
        backoff_seconds=0,
        worker_id="w1",
        lease_id=str(job.get("lease_id")),
        enforce=False,
    )

    row = svc.db.get_abtest(test_id)
    assert row is not None
    assert row.get("status") != "failed"

    job2 = jm.acquire_next_job(domain="evaluations", queue="default", lease_seconds=10, worker_id="w2")
    assert job2 is not None
    with pytest.raises(worker.EmbeddingsABTestRunError) as exc2:
        await worker.handle_abtest_job(job2)
    jm.fail_job(
        int(job2["id"]),
        error=str(exc2.value),
        retryable=bool(getattr(exc2.value, "retryable", True)),
        backoff_seconds=0,
        worker_id="w2",
        lease_id=str(job2.get("lease_id")),
        enforce=False,
    )

    row2 = svc.db.get_abtest(test_id)
    assert row2 is not None
    assert row2.get("status") == "failed"
    stats = json.loads(row2.get("stats_json") or "{}")
    assert "error" in stats
    reset_settings()



class _ArmBuildManager:
    """A collection manager with nothing stored: the arm build never reaches it once the embedding is refused."""

    def delete_collection(self, _name):
        return None

    def list_collections(self):
        return []


@pytest.fixture
def denied_model_job_env(tmp_path, monkeypatch):
    """Single-user Jobs and Evaluations DBs under tmp_path, a one-document media DB, and an admin denial."""
    from types import SimpleNamespace

    import tldw_Server_API.app.core.Evaluations.embeddings_abtest_service as service
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
        LLMProviderOverride,
        set_llm_provider_overrides_cache_for_tests,
    )

    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("TESTING", "false")
    monkeypatch.setenv("EVALS_HEAVY_ADMIN_ONLY", "false")
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("EVALUATIONS_TEST_DB_PATH", str(tmp_path / "evals.db"))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_db"))
    reset_settings()
    # The admin denies the arm's model; the runtime refuses it before any provider call.
    set_llm_provider_overrides_cache_for_tests(
        {"openai": LLMProviderOverride(provider="openai", denied_models=["text-embedding-3-small"])}, healthy=True
    )
    monkeypatch.setattr(service, "get_collection_manager", lambda **_kwargs: _ArmBuildManager())
    media_db = SimpleNamespace(get_media_by_id=lambda _media_id: {"content": "Alpha starts the alphabet."})
    monkeypatch.setattr(worker, "_build_media_db", lambda user_id: media_db)
    yield
    reset_settings()


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["arm_build", "vector_query", "hybrid_query"])
async def test_abtest_job_fails_once_on_an_embeddings_refusal(denied_model_job_env, monkeypatch, stage):
    """An admin-denied model fails the run with its code; the job is not retried (TASK-13950.221)."""
    from fastapi import HTTPException

    import tldw_Server_API.app.core.Evaluations.embeddings_abtest_service as service
    import tldw_Server_API.app.core.RAG.rag_service.unified_pipeline as unified_pipeline
    from tldw_Server_API.app.core.Jobs.manager import JobManager as _JM

    config = EmbeddingsABTestConfig(
        arms=[ABTestArm(provider="openai", model="text-embedding-3-small")],
        media_ids=[1] if stage == "arm_build" else [],
        chunking=ABTestChunking(method="words", size=200, overlap=20, language="en"),
        retrieval=ABTestRetrieval(k=3, search_mode="hybrid" if stage == "hybrid_query" else "vector"),
        queries=[ABTestQuery(text="hello", expected_ids=[1])],
        metric_level="media",
        reuse_existing=False,
    )
    svc = worker.get_unified_evaluation_service_for_user(1)
    test_id, _ = svc.db.create_or_get_abtest(name=f"refusal-{stage}", config=config, created_by="1")

    async def built_collections(*_args, **_kwargs):
        return [{"arm_id": "arm-1", "collection_name": "abtest-refusal"}]

    hybrid_queries: list[str] = []

    async def denied_pipeline(rcfg):
        # The hybrid query's Media DB vector search, refused by the same policy.
        hybrid_queries.append(rcfg.request.query)
        raise HTTPException(
            status_code=403,
            detail={"error_code": "model_denied", "message": "The selected model is disabled by administrator policy."},
        )

    if stage != "arm_build":
        monkeypatch.setattr(service, "build_collections_vector_only", built_collections)
    monkeypatch.setattr(unified_pipeline, "run_rag_pipeline", denied_pipeline)

    jm = JobManager()
    _JM.set_acquire_gate(False)
    jm.create_job(
        domain="evaluations",
        queue="default",
        job_type="embeddings_abtest_run",
        payload={"test_id": test_id, "config": config.model_dump(), "user_id": "1"},
        owner_user_id="1",
        max_retries=3,
    )
    job = jm.acquire_next_job(domain="evaluations", queue="default", lease_seconds=10, worker_id="w1")
    assert job is not None
    with pytest.raises(worker.EmbeddingsABTestRunError) as exc:
        await worker.handle_abtest_job(job)
    assert exc.value.retryable is False
    jm.fail_job(
        int(job["id"]),
        error=str(exc.value),
        retryable=bool(getattr(exc.value, "retryable", True)),
        backoff_seconds=0,
        worker_id="w1",
        lease_id=str(job.get("lease_id")),
        enforce=False,
    )

    assert jm.acquire_next_job(domain="evaluations", queue="default", lease_seconds=10, worker_id="w2") is None
    row = svc.db.get_abtest(test_id)
    stats = json.loads(row.get("stats_json") or "{}")
    assert (row.get("status"), stats.get("error")) == (
        "failed", "model_denied: The selected model is disabled by administrator policy."
    )
    assert hybrid_queries == (["hello"] if stage == "hybrid_query" else [])
