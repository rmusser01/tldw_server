"""TASK-13950.222/.221 (R3, I5, N8, M4, I8): the RAG evaluator embeds through the runtime, and only a configured model.

Answer similarity awaits ``create_embeddings_batch_async`` in its async frame (only the cosine runs in a worker); the
readiness probe uses the blocking function on the shared loop thread. An unconfigured model, or a spec for another
provider, never reaches the runtime: the LLM judge scores instead. A refusal is never turned into a synthetic vector.
No test reaches a provider.
"""

from __future__ import annotations

import asyncio
import copy
from unittest.mock import AsyncMock

import pytest
from loguru import logger

from tldw_Server_API.app.core.Evaluations import rag_evaluator as rag
from tldw_Server_API.tests.helpers.embedding_policy import (
    DENIAL_CASES,
    deny,
    engine_must_not_run,  # noqa: F401 - a pytest fixture, used by name
    provider_503,
    record_runtime_calls,
    set_provider_override,
)

pytestmark = pytest.mark.unit

MODEL = "text-embedding-3-small"
OPENAI_ONLY = {
    "embedding_config": {
        "default_model_id": f"openai:{MODEL}",
        "models": {f"openai:{MODEL}": {"provider": "openai", "model_name_or_path": MODEL}},
    }
}
HF_ONLY = {
    "embedding_config": {
        "default_model_id": "huggingface:sentence-transformers/all-MiniLM-L6-v2",
        "models": {
            "huggingface:sentence-transformers/all-MiniLM-L6-v2": {
                "provider": "huggingface",
                "model_name_or_path": "sentence-transformers/all-MiniLM-L6-v2",
            }
        },
    }
}


@pytest.fixture
def judge(monkeypatch) -> AsyncMock:
    """The LLM judge the evaluator falls back to."""
    judge = AsyncMock(return_value="4")
    monkeypatch.setattr(rag, "_run_bounded_rag_analyze", judge)
    return judge


@pytest.fixture
def server_config(monkeypatch):
    def use(config: dict) -> None:
        monkeypatch.setattr(rag, "get_embedding_config", lambda: copy.deepcopy(config))

    return use


@pytest.fixture
def warnings_log():
    records: list[str] = []
    handler = logger.add(lambda message: records.append(message.record["message"]), level="WARNING")
    yield records
    logger.remove(handler)


def _similarity(evaluator: rag.RAGEvaluator) -> dict:
    _, result = asyncio.run(evaluator._evaluate_answer_similarity("the answer", "a reference"))
    return result


# ---- only a configured model reaches the batch function (I5, N8) -------------------------


def test_answer_similarity_reaches_the_batch_function_with_the_key(monkeypatch, server_config, judge):
    runtime_calls = record_runtime_calls(monkeypatch)
    server_config(HF_ONLY)  # a keyed evaluator configures its own model
    evaluator = rag.RAGEvaluator(api_key="eval-key")

    result = _similarity(evaluator)

    assert result["method"] == "embeddings"
    (call,) = runtime_calls
    assert call["thread"] != "embeddings-sync-loop"  # awaited in the evaluator's own frame
    assert (call["texts"], call["provider"], call["model_id"], call["api_key"], call["cache_scope_sensitive"]) == (
        ["the answer", "a reference"],
        "openai",
        f"openai:{MODEL}",
        "eval-key",
        True,
    )
    judge.assert_not_awaited()


def test_embedding_probe_runs_on_the_shared_loop_thread(monkeypatch, server_config):
    runtime_calls = record_runtime_calls(monkeypatch)
    server_config(OPENAI_ONLY)
    evaluator = rag.RAGEvaluator()

    assert evaluator.embedding_available is True

    (call,) = runtime_calls
    assert (call["texts"], call["provider"], call["model_id"], call["api_key"], call["thread"]) == (
        ["test"],
        "openai",
        f"openai:{MODEL}",
        None,
        "embeddings-sync-loop",
    )


def test_unconfigured_default_model_never_reaches_the_runtime(monkeypatch, server_config, judge):
    runtime_calls = record_runtime_calls(monkeypatch)
    server_config(HF_ONLY)  # the default openai model has no spec, and no key adds one

    result = _similarity(rag.RAGEvaluator())

    assert result["method"] != "embeddings"
    judge.assert_awaited_once()
    assert runtime_calls == []


def test_a_spec_for_another_provider_never_reaches_the_runtime(monkeypatch, server_config, judge):
    runtime_calls = record_runtime_calls(monkeypatch)
    server_config(
        {
            "embedding_config": {
                "models": {"local_api:shared-model": {"provider": "local_api", "model_name_or_path": "shared-model"}},
            }
        }
    )

    result = _similarity(rag.RAGEvaluator(embedding_model="shared-model"))

    assert result["method"] != "embeddings"
    judge.assert_awaited_once()
    assert runtime_calls == []


def test_rag_evaluator_degrades_on_a_provider_503_as_before(monkeypatch, server_config, judge):
    monkeypatch.setenv("USE_REAL_OPENAI_IN_TESTS", "1")  # reach the (stubbed) adapter, not the test-mode vectors
    provider_503(monkeypatch)
    server_config(OPENAI_ONLY)

    result = _similarity(rag.RAGEvaluator())

    assert result["method"] != "embeddings"
    judge.assert_awaited_once()


# ---- a refusal falls back to the LLM judge, never to a synthetic vector (M4, I8) ---------


@pytest.mark.parametrize("case", DENIAL_CASES)
@pytest.mark.usefixtures("engine_must_not_run")
def test_answer_similarity_falls_back_to_the_llm_judge_on_a_refusal(case, monkeypatch, server_config, judge, warnings_log):
    monkeypatch.setenv("TEST_MODE", "true")  # with a key, a swallowed refusal would synthesize test-mode vectors
    server_config(HF_ONLY)
    deny(case, "openai", MODEL)

    result = _similarity(rag.RAGEvaluator(api_key="eval-key"))

    assert result["method"] != "embeddings"
    judge.assert_awaited_once()
    assert f"embedding_refused code={case}" in warnings_log


@pytest.mark.usefixtures("engine_must_not_run")
def test_raw_key_keeps_the_allowlist(server_config, judge, warnings_log):
    # A raw request key is not the user's own stored key, so allowed_models still applies (O2).
    server_config(HF_ONLY)
    set_provider_override("openai", allowed_models=["some-other-model"])

    result = _similarity(rag.RAGEvaluator(api_key="eval-key"))

    assert result["method"] != "embeddings"
    assert "embedding_refused code=model_not_allowed" in warnings_log
