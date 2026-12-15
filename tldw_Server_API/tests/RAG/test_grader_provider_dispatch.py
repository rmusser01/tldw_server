"""Exercise RAG graders through the actual prompt builder and adapter dispatch."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as sgl
from tldw_Server_API.app.core.RAG.rag_service.document_grader import DocumentGrader
from tldw_Server_API.app.core.RAG.rag_service.quality_graders import (
    check_fast_groundedness,
    grade_utility,
)

QUERY = "query-marker-138"
ANSWER = "answer-marker-217"
SOURCE = "source-marker-309"
DOCUMENT = SimpleNamespace(id="doc", content=SOURCE, score=0.83, metadata={})
VERDICTS = {
    "grading": {"is_relevant": False, "relevance_score": 0.07, "reasoning": "provider verdict"},
    "groundedness": {"is_grounded": False, "confidence": 0.96, "rationale": "provider verdict"},
    "utility": {"utility_score": 2, "explanation": "provider verdict"},
}


async def grade(stage, **options):
    if stage == "grading":
        return await DocumentGrader().grade_document(QUERY, DOCUMENT, **options)
    if stage == "groundedness":
        result, _ = await check_fast_groundedness(QUERY, ANSWER, [DOCUMENT], **options)
    else:
        result, _ = await grade_utility(QUERY, ANSWER, **options)
    return result


@pytest.fixture
def registry(monkeypatch):
    registry = Mock()
    monkeypatch.setattr(sgl, "get_registry", lambda: registry)
    return registry


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", VERDICTS)
@pytest.mark.parametrize("selection", ["rag", "stage", "request"])
async def test_grading_request_reaches_only_the_selected_adapter(monkeypatch, registry, stage, selection):
    monkeypatch.setenv("RAG_DEFAULT_LLM_PROVIDER", "llama")
    monkeypatch.setenv("RAG_DEFAULT_LLM_MODEL", "rag-model")
    provider, model = "llama.cpp", "rag-model"
    options = {}
    if selection in {"stage", "request"}:
        monkeypatch.setenv(f"RAG_{stage.upper()}_PROVIDER", "ollama")
        monkeypatch.setenv(f"RAG_{stage.upper()}_MODEL", "stage-model")
        provider, model = "ollama", "stage-model"
    if selection == "request":
        options = {"provider": "llama"}
        provider, model = "llama.cpp", "rag-model"

    adapter = registry.get_adapter.return_value
    adapter.chat.return_value = {"choices": [{"message": {"content": json.dumps(VERDICTS[stage])}}]}
    result = await grade(stage, **options)

    registry.get_adapter.assert_called_once_with(provider)
    adapter.chat.assert_called_once()
    request = adapter.chat.call_args.args[0]
    assert request["model"] == model
    user_prompt, = [message["content"] for message in request["messages"] if message["role"] == "user"]
    assert user_prompt.count(QUERY) == 1
    assert user_prompt.count(ANSWER) == int(stage != "grading")
    assert user_prompt.count(SOURCE) == int(stage != "utility")
    assert result.method == "llm"
    for field, expected in VERDICTS[stage].items():
        assert getattr(result, field) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", VERDICTS)
async def test_failed_adapter_uses_each_graders_documented_fallback(registry, stage):
    registry.get_adapter.return_value.chat.side_effect = ConnectionError("unavailable")
    result = await grade(stage, provider="llama", model="explicit-model")

    registry.get_adapter.return_value.chat.assert_called_once()
    assert result.method == ("score_fallback" if stage == "grading" else "heuristic")
    assert result.metadata["verification_available"] is False
    if stage == "grading":
        assert result.relevance_score == DOCUMENT.score


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["groundedness", "utility"])
async def test_no_config_preserves_openai_and_injected_analyzer(monkeypatch, stage):
    monkeypatch.setattr(config, "load_and_log_configs", lambda: {})
    callback = Mock(return_value=json.dumps(VERDICTS[stage]))
    result = await grade(stage, analyze_fn=callback)
    assert callback.call_args.args[0] == "openai"
    assert callback.call_args.kwargs["model_override"] is None
    assert result.method == "llm"


@pytest.mark.asyncio
@pytest.mark.parametrize("change_provider", [False, True])
async def test_file_model_follows_its_provider_across_environment_overrides(monkeypatch, registry, change_provider):
    parser = deepcopy(config.load_comprehensive_config())
    parser.set("RAG", "groundedness_provider", "ollama")
    parser.set("RAG", "groundedness_model", "file-grader-model")
    monkeypatch.setattr(config, "load_comprehensive_config", lambda: parser)
    monkeypatch.setenv("RAG_DEFAULT_LLM_PROVIDER", "llama")
    monkeypatch.setenv("RAG_DEFAULT_LLM_MODEL", "llama-rag-model")
    if change_provider:
        monkeypatch.setenv("RAG_GROUNDEDNESS_PROVIDER", "llama.cpp")
    else:
        monkeypatch.delenv("RAG_GROUNDEDNESS_PROVIDER", raising=False)
    monkeypatch.delenv("RAG_GROUNDEDNESS_MODEL", raising=False)
    adapter = registry.get_adapter.return_value
    verdict = json.dumps(VERDICTS["groundedness"])
    adapter.chat.return_value = {"choices": [{"message": {"content": verdict}}]}

    result = await grade("groundedness")

    registry.get_adapter.assert_called_once_with("llama.cpp" if change_provider else "ollama")
    assert adapter.chat.call_args.args[0]["model"] == ("llama-rag-model" if change_provider else "file-grader-model")
    assert result.method == "llm"
