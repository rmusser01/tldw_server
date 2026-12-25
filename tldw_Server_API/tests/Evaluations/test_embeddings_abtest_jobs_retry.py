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


_ARM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # in process: a provider call would run the engine
_REFUSALS = {
    "policy_refusal": (403, "model_denied", "The selected model is disabled by administrator policy."),
    "store_outage": (503, "credential_store_unavailable", "Provider credential storage is temporarily unavailable."),
}


@pytest.fixture
def refused_model_job_env(tmp_path, monkeypatch):
    """Single-user Jobs and Evaluations DBs under tmp_path, a one-document media DB and an engine that must not run.

    The test then makes the override store deny the arm's model, or be unreadable.
    """
    from types import SimpleNamespace

    import tldw_Server_API.app.core.Embeddings.engine_execution as engine_execution
    import tldw_Server_API.app.core.Evaluations.embeddings_abtest_service as service

    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("TESTING", "false")
    monkeypatch.setenv("EVALS_HEAVY_ADMIN_ONLY", "false")
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("EVALUATIONS_TEST_DB_PATH", str(tmp_path / "evals.db"))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_db"))
    reset_settings()
    engine_calls: list[str] = []

    async def _engine(*_args, **_kwargs):
        engine_calls.append("called")
        raise AssertionError("the refused model ran")

    monkeypatch.setattr(engine_execution, "run_engine_embeddings", _engine)
    monkeypatch.setattr(service, "get_collection_manager", lambda **_kwargs: _ArmBuildManager())
    media_db = SimpleNamespace(get_media_by_id=lambda _media_id: {"content": "Alpha starts the alphabet."})
    monkeypatch.setattr(worker, "_build_media_db", lambda user_id: media_db)
    yield engine_calls
    reset_settings()


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", list(_REFUSALS))
@pytest.mark.parametrize("stage", ["arm_build", "vector_query", "hybrid_query"])
async def test_abtest_job_fails_once_on_a_refusal_and_retries_a_store_outage(
    refused_model_job_env, monkeypatch, stage, refusal
):
    """A policy refusal fails the run with its code and no retry; an unreadable override store retries (TASK-13950.221)."""
    from fastapi import HTTPException

    import tldw_Server_API.app.core.Evaluations.embeddings_abtest_service as service
    import tldw_Server_API.app.core.RAG.rag_service.unified_pipeline as unified_pipeline
    from tldw_Server_API.app.core.Jobs.manager import JobManager as _JM
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
        LLMProviderOverride,
        set_llm_provider_overrides_cache_for_tests,
    )

    status_code, code, message = _REFUSALS[refusal]
    if refusal == "policy_refusal":  # the admin denies the arm's model
        overrides = {"huggingface": LLMProviderOverride(provider="huggingface", denied_models=[_ARM_MODEL])}
        set_llm_provider_overrides_cache_for_tests(overrides, healthy=True)
    else:  # the override store cannot be read
        set_llm_provider_overrides_cache_for_tests({}, healthy=False)

    config = EmbeddingsABTestConfig(
        arms=[ABTestArm(provider="huggingface", model=_ARM_MODEL)],
        media_ids=[1] if stage == "arm_build" else [],
        chunking=ABTestChunking(method="words", size=200, overlap=20, language="en"),
        retrieval=ABTestRetrieval(k=3, search_mode="hybrid" if stage == "hybrid_query" else "vector"),
        queries=[ABTestQuery(text="hello", expected_ids=[1])],
        metric_level="media",
        reuse_existing=False,
    )
    svc = worker.get_unified_evaluation_service_for_user(1)
    test_id, _ = svc.db.create_or_get_abtest(name=f"{refusal}-{stage}", config=config, created_by="1")

    async def built_collections(*_args, **_kwargs):
        return [{"arm_id": "arm-1", "collection_name": "abtest-refusal"}]

    hybrid_queries: list[str] = []

    async def refused_pipeline(rcfg):
        # The hybrid query's Media DB vector search, refused by the same runtime.
        hybrid_queries.append(rcfg.request.query)
        raise HTTPException(status_code=status_code, detail={"error_code": code, "message": message})

    if stage != "arm_build":
        monkeypatch.setattr(service, "build_collections_vector_only", built_collections)
    monkeypatch.setattr(unified_pipeline, "run_rag_pipeline", refused_pipeline)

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
    outage = refusal == "store_outage"
    assert exc.value.retryable is outage
    jm.fail_job(
        int(job["id"]),
        error=str(exc.value),
        retryable=bool(getattr(exc.value, "retryable", True)),
        backoff_seconds=0,
        worker_id="w1",
        lease_id=str(job.get("lease_id")),
        enforce=False,
    )

    retried = jm.acquire_next_job(domain="evaluations", queue="default", lease_seconds=10, worker_id="w2")
    assert (retried is not None) is outage
    row = svc.db.get_abtest(test_id)
    stats = json.loads(row.get("stats_json") or "{}")
    # The worker records a retried failure as last_error on a running test, a final one as error on a failed test.
    recorded = ("running", stats.get("last_error")) if outage else ("failed", stats.get("error"))
    assert (row.get("status"), recorded[1]) == (recorded[0], f"{code}: {message}")
    assert hybrid_queries == (["hello"] if stage == "hybrid_query" else [])
    assert refused_model_job_env == []  # the engine never ran
