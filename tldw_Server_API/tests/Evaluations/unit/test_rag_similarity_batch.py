"""Exercise the embeddings runtime through asynchronous RAG similarity (TASK-13950.222: the pair is awaited in the
evaluator's frame; only the cosine runs in a worker)."""

import asyncio
import threading
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Embeddings import provider_runtime
from tldw_Server_API.app.core.Evaluations import rag_evaluator as rag

MODEL = "text-embedding-3-small"
MODEL_ID = f"openai:{MODEL}"


@pytest.fixture
def provider(monkeypatch):
    """The evaluator's default model configured, and the runtime's batch function recording probes and pairs."""
    probes, batches = [], []

    async def batch(texts, _provider, model_id=None, *_args, **_kwargs):
        if list(texts) == ["test"]:
            probes.append(texts[0])
            return [[1.0, 0.0]]
        batches.append((tuple(texts), model_id))
        return [[1.0, 0.0], [0.0, 1.0]]

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", batch)
    monkeypatch.setattr(
        rag,
        "get_embedding_config",
        lambda: {"embedding_config": {"models": {MODEL_ID: {"provider": "openai", "model_name_or_path": MODEL}}}},
    )
    monkeypatch.setattr(rag, "_run_bounded_rag_analyze", AsyncMock(return_value="4"))
    return probes, batches


@pytest.mark.asyncio
async def test_one_off_loop_embedding_batch_per_request(provider, monkeypatch):
    evaluator = rag.RAGEvaluator()
    loop_thread = threading.get_ident()
    cosine_threads = []
    batches = []
    bounded_cosine = rag._bounded_cosine

    async def delayed(texts, _provider, model_id=None, *_args, **_kwargs):
        batches.append((tuple(texts), model_id))
        await asyncio.sleep(0)  # both requests are in flight together
        return [[1.0, 0.0], [0.0, 1.0]]

    def recording_cosine(value):
        cosine_threads.append(threading.get_ident())
        return bounded_cosine(value)

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", delayed)
    monkeypatch.setattr(rag, "_bounded_cosine", recording_cosine)
    outputs = await asyncio.gather(*(evaluator._evaluate_answer_similarity(text, "ref") for text in ("one", "two")))
    assert sorted(batches) == [(("one", "ref"), MODEL_ID), (("two", "ref"), MODEL_ID)]
    assert len(cosine_threads) == 2 and loop_thread not in cosine_threads  # the cosine runs off the loop
    assert all(output["score"] == 0 and output["method"] == "embeddings" for _, output in outputs)
    assert evaluator.embedding_available is True
    assert provider[0] == []


@pytest.mark.asyncio
async def test_transient_error_retries_real_text_and_explicit_disable_skips_backend(provider, monkeypatch):
    evaluator = rag.RAGEvaluator()
    batches = []

    async def flaky(texts, *_args, **_kwargs):
        batches.append(tuple(texts))
        if len(batches) == 1:
            raise ConnectionError("fixture unavailable")
        return [[1, 0], [1, 0]]

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", flaky)
    _, first = await evaluator._evaluate_answer_similarity("first attempt", "first attempt")
    assert first["method"] != "embeddings"
    assert evaluator.embedding_available is False
    _, second = await evaluator._evaluate_answer_similarity("second attempt", "reference")
    assert second["method"] == "embeddings"
    assert evaluator.embedding_available is True
    evaluator.embedding_available = False
    _, disabled = await evaluator._evaluate_answer_similarity("disabled", "disabled")
    assert disabled["method"] != "embeddings"
    assert batches == [("first attempt", "first attempt"), ("second attempt", "reference")]
    assert provider[0] == []


@pytest.mark.asyncio
async def test_explicit_failed_readiness_probe_does_not_prevent_a_real_request(provider, monkeypatch):
    evaluator = rag.RAGEvaluator()
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_blocking", lambda *args, **kwargs: [])
    assert evaluator.embedding_available is False
    _, result = await evaluator._evaluate_answer_similarity("answer", "reference")
    assert result["method"] == "embeddings"
    assert evaluator.embedding_available is True
    assert provider[1] == [(("answer", "reference"), MODEL_ID)]


@pytest.mark.asyncio
async def test_inherited_service_embedding_configuration_scores_the_real_pair(provider, tmp_path):
    from tldw_Server_API.app.core.Evaluations.unified_evaluation_service import UnifiedEvaluationService

    service = UnifiedEvaluationService(db_path=str(tmp_path / "eval.db"), enable_webhooks=False)
    result = await service.evaluate_rag(
        query="query",
        contexts=["context"],
        response="answer",
        ground_truth="reference",
        metrics=["answer_similarity"],
        api_name="openai",
    )
    assert result["results"]["metrics"]["answer_similarity"]["method"] == "embeddings"
    assert provider[0] == []
    assert [texts for texts, _ in provider[1]] == [("answer", "reference")]


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_backend", [False, True])
async def test_unconfigured_embeddings_stay_disabled(provider, monkeypatch, missing_backend):
    if missing_backend:
        monkeypatch.setattr(rag, "_RAG_EMBEDDINGS_AVAILABLE", False)
    evaluator = rag.RAGEvaluator(embedding_provider="openai" if missing_backend else None)
    assert evaluator.embedding_available is False
    evaluator.embedding_available = True
    _, result = await evaluator._evaluate_answer_similarity("same", "same")
    assert evaluator.embedding_available is False
    assert result["method"] != "embeddings"
    assert provider == ([], [])


@pytest.mark.asyncio
async def test_daemon_capacity_error_propagates_without_fallback(provider, monkeypatch):
    from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import DaemonCapacityError

    evaluator = rag.RAGEvaluator()
    evaluator._embedding_available = True
    fallback = AsyncMock(return_value="4")
    monkeypatch.setattr(rag, "_run_bounded_rag_analyze", fallback)

    async def fail_capacity(*_args, **_kwargs):
        raise DaemonCapacityError("RAG similarity embedding capacity is exhausted")

    monkeypatch.setattr(rag, "await_bounded_sync_call", fail_capacity)
    with pytest.raises(DaemonCapacityError, match="capacity is exhausted"):
        await evaluator._evaluate_answer_similarity("answer", "reference")
    assert evaluator._embedding_available is True
    fallback.assert_not_awaited()
