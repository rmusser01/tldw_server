import json

import pytest

from tldw_Server_API.app.api.v1.schemas.embeddings_abtest_schemas import (
    ABTestArm,
    ABTestChunking,
    ABTestQuery,
    ABTestRetrieval,
    EmbeddingsABTestConfig,
)
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations.embeddings_abtest_service import (
    build_collections_vector_only,
    EmbeddingsABTestPolicyError,
    EmbeddingsABTestRunError,
)


class _StubMediaDB:
    def get_media_by_id(self, mid):
        return None


class _DummyChroma:
    def __init__(self, user_id, user_embedding_config):
        pass

    def list_collections(self):
        return []

    def delete_collection(self, collection_name: str):
        return None

    def store_in_chroma(self, **kwargs):
        return None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_arm_status_failed_on_build_error(tmp_path, monkeypatch):
    monkeypatch.setenv("TESTING", "true")

    db = EvaluationsDatabase(str(tmp_path / "evals.db"))
    config = EmbeddingsABTestConfig(
        arms=[ABTestArm(provider="openai", model="text-embedding-3-small")],
        media_ids=[],
        chunking=ABTestChunking(method="sentences", size=200, overlap=20, language="en"),
        retrieval=ABTestRetrieval(k=3, search_mode="vector"),
        queries=[ABTestQuery(text="hello", expected_ids=[1])],
        metric_level="media",
        reuse_existing=False,
    )
    test_id = db.create_abtest(name="status-fail", config=config.model_dump(), created_by="tester")

    import tldw_Server_API.app.core.Evaluations.embeddings_abtest_service as service

    monkeypatch.setattr(service, "ChromaDBManager", _DummyChroma)

    async def _fail_embed(*args, **kwargs):
        raise EmbeddingsABTestRunError("embed failed", retryable=True)

    monkeypatch.setattr(service, "_embed_texts", _fail_embed)

    with pytest.raises(EmbeddingsABTestRunError):
        await build_collections_vector_only(db, config, test_id, "1", _StubMediaDB())

    arms = db.get_abtest_arms(test_id)
    assert arms
    arm = arms[0]
    assert arm.get("status") == "failed"
    stats_raw = arm.get("stats_json")
    if isinstance(stats_raw, str):
        stats = json.loads(stats_raw or "{}")
    elif isinstance(stats_raw, dict):
        stats = stats_raw
    else:
        stats = {}
    assert "error" in stats


@pytest.mark.unit
@pytest.mark.asyncio
async def test_an_admin_denied_arm_is_refused_without_running_the_model(tmp_path, monkeypatch):
    import tldw_Server_API.app.core.Embeddings.engine_execution as engine_execution
    import tldw_Server_API.app.core.Evaluations.embeddings_abtest_service as service
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
        LLMProviderOverride,
        set_llm_provider_overrides_cache_for_tests,
    )

    model = "sentence-transformers/all-MiniLM-L6-v2"
    stored: list[dict] = []

    class _RecordingChroma(_DummyChroma):
        def store_in_chroma(self, **kwargs):
            stored.append(kwargs)

    async def _engine(*_args, **_kwargs):
        raise AssertionError("denied model ran")

    monkeypatch.setenv("TESTING", "true")
    monkeypatch.setattr(engine_execution, "run_engine_embeddings", _engine)
    monkeypatch.setattr(service, "ChromaDBManager", _RecordingChroma)
    set_llm_provider_overrides_cache_for_tests(
        {"huggingface": LLMProviderOverride(provider="huggingface", denied_models=[model])}
    )
    db = EvaluationsDatabase(str(tmp_path / "evals.db"))
    config = EmbeddingsABTestConfig(
        arms=[ABTestArm(provider="huggingface", model=model)],
        media_ids=[],
        chunking=ABTestChunking(method="sentences", size=200, overlap=20, language="en"),
        retrieval=ABTestRetrieval(k=3, search_mode="vector"),
        queries=[ABTestQuery(text="hello", expected_ids=[1])],
        metric_level="media",
        reuse_existing=False,
    )
    test_id = db.create_abtest(name="denied-arm", config=config.model_dump(), created_by="tester")

    # The refusal fails the run once with its code: the A/B jobs worker does not retry it (TASK-13950.221).
    with pytest.raises(EmbeddingsABTestPolicyError) as excinfo:
        await build_collections_vector_only(db, config, test_id, "1", _StubMediaDB())

    assert str(excinfo.value) == "model_denied: The selected model is disabled by administrator policy."
    assert (excinfo.value.status_code, excinfo.value.retryable) == (403, False)
    assert excinfo.value.details == {"error_code": "model_denied"}
    assert stored == []
    assert [arm.get("status") for arm in db.get_abtest_arms(test_id)] == ["failed"]
