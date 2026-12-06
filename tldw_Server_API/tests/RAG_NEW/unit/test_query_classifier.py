import asyncio
import io
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.provider_credential_runtime import (
    PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
)
from tldw_Server_API.app.core.RAG.rag_service.query_classifier import (
    _parse_classification_response,
    classify_and_reformulate,
    classify_query,
    reformulate_query,
)
from tldw_Server_API.tests.RAG_NEW.unit.test_generation_executor import (
    _install_blocking_sync_chat_adapter,
    _install_explicit_chat_capture,
    _RecordingCredentialRuntime,
)

pytestmark = pytest.mark.unit


def test_parse_classification_response_parses_fenced_json_with_think_tags():
    raw = (
        "<think>reasoning</think>\n"
        "```json\n"
        "{"
        '"skip_search": false,'
        '"search_local_db": true,'
        '"search_web": true,'
        '"search_academic": false,'
        '"search_discussions": false,'
        '"standalone_query": "what is rag",'
        '"detected_intent": "definitional",'
        '"confidence": 0.9,'
        '"reasoning": "needs retrieval"'
        "}\n"
        "```"
    )

    parsed = _parse_classification_response(raw)
    assert parsed["search_web"] is True
    assert parsed["standalone_query"] == "what is rag"


def test_parse_classification_response_accepts_list_wrapped_object():
    raw = '[{"skip_search": true, "search_local_db": false, "search_web": false}]'
    parsed = _parse_classification_response(raw)
    assert parsed["skip_search"] is True
    assert parsed["search_local_db"] is False


@pytest.mark.asyncio
async def test_classify_query_fallback_log_sanitizes_llm_exception(monkeypatch):
    from tldw_Server_API.app.core.Chat import chat_service

    async def fail_chat_call(**_kwargs):
        raise RuntimeError(
            "provider rejected sk-classify-secret at "
            "/tmp/private/user_databases/42/Media_DB_v2.db"
        )

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", fail_chat_call)
    log_stream = io.StringIO()
    sink_id = logger.add(log_stream, level="WARNING", format="{message}")
    try:
        result = await classify_query("latest research news", llm_provider="openai")
    finally:
        logger.remove(sink_id)

    log_output = log_stream.getvalue()

    assert result.standalone_query == "latest research news"
    assert result.search_local_db is True
    assert result.search_web is True
    assert result.reasoning == "Heuristic classification (no LLM)"
    assert "LLM query classification failed" in log_output
    assert "RuntimeError" in log_output
    assert "sk-classify-secret" not in log_output
    assert "/tmp/private/user_databases/42/Media_DB_v2.db" not in log_output
    assert "provider rejected" not in log_output


@pytest.mark.asyncio
async def test_reformulate_query_fallback_log_sanitizes_llm_exception(monkeypatch):
    from tldw_Server_API.app.core.Chat import chat_service

    async def fail_chat_call(**_kwargs):
        raise ValueError(
            "reformulation failed with token sk-reformulate-secret from "
            "/Users/example/private/prompts/history.txt"
        )

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", fail_chat_call)
    log_stream = io.StringIO()
    sink_id = logger.add(log_stream, level="WARNING", format="{message}")
    try:
        result = await reformulate_query(
            "what about it?",
            [{"role": "user", "content": "Tell me about retrieval augmented generation."}],
        )
    finally:
        logger.remove(sink_id)

    log_output = log_stream.getvalue()

    assert result == "what about it?"
    assert "Query reformulation failed" in log_output
    assert "ValueError" in log_output
    assert "sk-reformulate-secret" not in log_output
    assert "/Users/example/private/prompts/history.txt" not in log_output
    assert "reformulation failed with token" not in log_output


@pytest.mark.asyncio
async def test_classify_query_uses_explicit_runtime_credentials(monkeypatch):
    runtime = _RecordingCredentialRuntime()
    stage_metadata: dict[str, object] = {}
    captured = _install_explicit_chat_capture(
        monkeypatch,
        (
            '{"skip_search":false,"search_local_db":true,"search_web":false,'
            '"search_academic":false,"search_discussions":false,'
            '"standalone_query":"credential runtime research",'
            '"detected_intent":"factual","confidence":0.9,'
            '"reasoning":"requires retrieval"}'
        ),
    )

    result = await classify_query(
        "credential runtime research",
        llm_provider="anthropic",
        llm_model="claude-test",
        credential_runtime=runtime,
        stage_metadata=stage_metadata,
    )

    assert result.reasoning == "requires retrieval"
    assert runtime.resolved == ["anthropic"]
    assert runtime.resolved_models == ["claude-test"]
    assert runtime.marked == [runtime.handle]
    assert captured["kwargs"]["api_key"] == "runtime-only-key"
    assert captured["kwargs"]["app_config"] == runtime.handle.app_config
    assert captured["kwargs"]["credentials_resolved"] is True
    assert captured["kwargs"][PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY] is runtime.handle
    assert stage_metadata == {"verification_available": True}


@pytest.mark.asyncio
async def test_classify_query_runtime_failure_lowers_trust_without_detail():
    class FailingRuntime:
        async def resolve(self, _provider):
            raise RuntimeError("secret-key /private/credential-store.db")

    stage_metadata: dict[str, object] = {}
    result = await classify_query(
        "latest credential runtime research",
        llm_provider="anthropic",
        llm_model="claude-test",
        credential_runtime=FailingRuntime(),
        stage_metadata=stage_metadata,
    )

    assert result.confidence <= 0.5
    assert result.reasoning == "provider_unavailable"
    assert stage_metadata == {
        "failure_code": "provider_unavailable",
        "verification_available": False,
    }
    assert "secret-key" not in str(result)
    assert "/private/" not in str(result)


@pytest.mark.asyncio
async def test_reformulate_query_runtime_failure_records_bounded_trust():
    class FailingRuntime:
        async def resolve(self, _provider):
            raise RuntimeError("secret-key /private/credential-store.db")

    stage_metadata: dict[str, object] = {}
    result = await reformulate_query(
        "what about it?",
        [{"role": "user", "content": "Explain credential runtimes."}],
        llm_provider="anthropic",
        llm_model="claude-test",
        credential_runtime=FailingRuntime(),
        stage_metadata=stage_metadata,
    )

    assert result == "what about it?"
    assert stage_metadata == {
        "failure_code": "provider_unavailable",
        "verification_available": False,
    }
    assert "secret-key" not in str(stage_metadata)
    assert "/private/" not in str(stage_metadata)


@pytest.mark.asyncio
async def test_reformulate_query_runtime_success_records_verified(monkeypatch):
    runtime = _RecordingCredentialRuntime()
    _install_explicit_chat_capture(monkeypatch, "standalone credential runtime query")
    stage_metadata: dict[str, object] = {}

    result = await reformulate_query(
        "what about it?",
        [{"role": "user", "content": "Explain credential runtimes."}],
        llm_provider="anthropic",
        llm_model="claude-test",
        credential_runtime=runtime,
        stage_metadata=stage_metadata,
    )

    assert result == "standalone credential runtime query"
    assert runtime.resolved_models == ["claude-test"]
    assert stage_metadata == {"verification_available": True}


@pytest.mark.asyncio
async def test_combined_reformulation_does_not_erase_classification_unavailability(
    monkeypatch,
):
    from tldw_Server_API.app.core.Chat import chat_service

    runtime = _RecordingCredentialRuntime()
    responses = iter(
        [
            RuntimeError("secret-key /private/credential-store.db"),
            "standalone credential runtime question",
        ]
    )

    async def fake_chat_call(**_kwargs):
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", fake_chat_call)
    stage_metadata: dict[str, object] = {}

    result = await classify_and_reformulate(
        "what about it",
        [{"role": "user", "content": "Explain credential runtimes."}],
        llm_provider="anthropic",
        llm_model="claude-test",
        credential_runtime=runtime,
        stage_metadata=stage_metadata,
    )

    assert result.standalone_query == "standalone credential runtime question"
    assert result.confidence <= 0.5
    assert result.reasoning == "provider_unavailable"
    assert stage_metadata == {
        "failure_code": "provider_unavailable",
        "verification_available": False,
    }
    assert "secret-key" not in str(result)
    assert "/private/" not in str(result)


@pytest.mark.asyncio
async def test_classify_query_without_runtime_keeps_legacy_call_shape(monkeypatch):
    from tldw_Server_API.app.core.Chat import chat_service

    captured: dict[str, object] = {}

    async def fake_chat_call(**kwargs):
        captured.update(kwargs)
        return (
            '{"skip_search":false,"search_local_db":true,"search_web":false,'
            '"standalone_query":"legacy config","confidence":0.8}'
        )

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", fake_chat_call)

    await classify_query(
        "legacy config",
        llm_provider="openai",
        llm_model="gpt-test",
    )

    assert "api_key" not in captured
    assert "app_config" not in captured
    assert "credentials_resolved" not in captured


@pytest.mark.parametrize("stage", ["classify", "reformulate"])
@pytest.mark.asyncio
async def test_query_stage_cancellation_marks_completed_sync_adapter(
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    runtime = _RecordingCredentialRuntime()
    response = (
        '{"skip_search":false,"search_local_db":true,"search_web":false,'
        '"standalone_query":"runtime query","confidence":0.9}'
        if stage == "classify"
        else "standalone runtime query"
    )
    entered, release = _install_blocking_sync_chat_adapter(monkeypatch, response)
    if stage == "classify":
        operation = classify_query(
            "latest runtime credential research",
            llm_provider="anthropic",
            llm_model="claude-test",
            credential_runtime=runtime,
        )
    else:
        operation = reformulate_query(
            "what about its concurrency behavior?",
            [{"role": "user", "content": "Explain credential runtimes."}],
            llm_provider="anthropic",
            llm_model="claude-test",
            credential_runtime=runtime,
        )
    task = asyncio.create_task(operation)
    try:
        assert await asyncio.to_thread(entered.wait, 1.0)
        task.cancel()
        await asyncio.sleep(0.03)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1.0)
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert runtime.marked == [runtime.handle]


@pytest.mark.parametrize("query", ["HI!", "hello there...", "Good morning, team!", "Greetings!", "27 + 4 ="])
@pytest.mark.asyncio
async def test_greetings_and_arithmetic_bypass_the_classifier_provider(monkeypatch, query):
    from tldw_Server_API.app.core.Chat import chat_service

    provider = AsyncMock()
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", provider)
    result = await classify_query(query)
    assert result.skip_search
    assert not any((result.search_local_db, result.search_web, result.search_academic, result.search_discussions))
    provider.assert_not_awaited()


@pytest.mark.asyncio
async def test_greeted_follow_up_keeps_history_for_classification_and_reformulation(monkeypatch):
    from tldw_Server_API.app.core.Chat import chat_service

    question = "What did it say?"
    history = [{"role": "user", "content": "Find the notes from project Orion."}]
    provider = AsyncMock(
        side_effect=[
            json.dumps({"search_local_db": True, "standalone_query": question}),
            "What did the project Orion notes say?",
        ]
    )
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", provider)
    result = await classify_and_reformulate("Hey there! " + question, history)
    assert result.standalone_query == "What did the project Orion notes say?"
    assert provider.await_count == 2
    first, second = [c.kwargs["messages"][-1]["content"] for c in provider.await_args_list]
    assert "Current query: " + question in first
    assert "Follow-up question: " + question in second
    assert history[0]["content"] in first and history[0]["content"] in second


@pytest.mark.parametrize(
    "bad_field",
    [
        {"search_web": "nope"},
        {"search_academic": 1},
        {"search_discussions": []},
        {"skip_search": None},
        {"search_local_db": {}},
        {"confidence": True},
        {"confidence": "NaN"},
        {"confidence": -0.01},
        {"confidence": 1.01},
        {"detected_intent": "unrecognized"},
        {"standalone_query": ["wrong type"]},
    ],
)
@pytest.mark.asyncio
async def test_invalid_provider_fields_cannot_route_search_or_replace_query(monkeypatch, bad_field):
    from tldw_Server_API.app.core.Chat import chat_service

    payload = {"search_local_db": False, "search_web": True, "standalone_query": "Untrusted rewrite", **bad_field}
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", AsyncMock(return_value=json.dumps(payload)))
    query = "What did the project notes say?"
    result = await classify_query(query)
    assert (
        result.skip_search,
        result.search_local_db,
        result.search_web,
        result.search_academic,
        result.search_discussions,
    ) == (False, True, False, False, False)
    assert result.standalone_query == query
    assert result.confidence <= 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["Hi, what did it say?", "What did it say?"])
async def test_invalid_classifier_with_history_preserves_original_without_a_second_provider_call(monkeypatch, query):
    from tldw_Server_API.app.core.Chat import chat_service

    provider = AsyncMock(side_effect=['{"search_web":"nope"}', "Wrong rewritten question"])
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", provider)
    result = await classify_and_reformulate(query, [{"role": "assistant", "content": "Project Orion notes."}])
    assert result.standalone_query == query
    assert result.search_local_db and not result.skip_search and not result.search_web
    provider.assert_awaited_once()


@pytest.mark.parametrize("response", ["invalid JSON", "{}", "", {"choices": ["invalid"]}])
@pytest.mark.asyncio
async def test_unusable_response_keeps_local_retrieval_and_marks_runtime_unverified(monkeypatch, response):
    from tldw_Server_API.app.core.Chat import chat_service

    provider = AsyncMock(return_value=response)
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", provider)
    stage = {}
    result = await classify_query(
        "latest project notes", credential_runtime=_RecordingCredentialRuntime(), stage_metadata=stage
    )
    assert result.search_local_db and not result.search_web and not result.skip_search
    assert stage["verification_available"] is False


@pytest.mark.parametrize(
    ("query", "payload", "expected_routes", "provider_calls"),
    [
        ("What did the project notes say?", {"search_local_db": True, "search_web": False}, (True, False, False), 1),
        (
            "HI, what did the project notes say?",
            {"skip_search": "false", "search_local_db": "true", "search_web": "false"},
            (True, False, False),
            1,
        ),
        ("Good evening, team! What did the project notes say?", {"search_local_db": True}, (True, False, False), 1),
        (
            "Search recent prices",
            {"skip_search": "false", "search_local_db": "false", "search_web": "true"},
            (False, True, False),
            1,
        ),
        ("Look in my project notes", {"search_local_db": False, "search_web": "malformed"}, (True, False, False), 1),
        (
            "Hi, latest project notes?",
            {"search_local_db": False, "search_web": True, "confidence": "invalid"},
            (True, False, False),
            1,
        ),
        ("Hello there!", {}, (False, False, True), 0),
        ("Write a short poem", {"skip_search": True, "search_web": True}, (False, False, True), 1),
    ],
)
@pytest.mark.asyncio
async def test_provider_response_routes_the_unified_pipeline(
    monkeypatch, query, payload, expected_routes, provider_calls
):
    from tldw_Server_API.app.core.Chat import chat_service
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document
    from tldw_Server_API.app.core.Web_Scraping import WebSearch_APIs

    expected_local, expected_web, expected_skip = expected_routes
    payload = {"search_academic": "false", "search_discussions": "false", **payload}
    provider = AsyncMock(return_value=json.dumps(payload))
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", provider)
    doc = Document(id="local-note", content="Project notes", metadata={}, source=DataSource.NOTES, score=0.99)
    retrieve = AsyncMock(return_value=[doc])
    monkeypatch.setattr(
        unified_pipeline, "MultiDatabaseRetriever", Mock(return_value=SimpleNamespace(retrieve=retrieve))
    )
    external = Mock(return_value={"results": []})
    discussions = AsyncMock(return_value=[])
    monkeypatch.setattr(WebSearch_APIs, "perform_websearch", external)
    monkeypatch.setattr(WebSearch_APIs, "process_web_search_results", Mock(return_value={"results": []}))
    monkeypatch.setattr(WebSearch_APIs, "search_discussions", discussions)

    result = await unified_pipeline.unified_rag_pipeline(
        query=query,
        sources=["notes"],
        enable_query_classification=True,
        enable_generation=False,
        enable_reranking=False,
        enable_cache=False,
        enable_pre_retrieval_clarification=False,
    )
    decision = result.metadata["query_classification"]
    assert decision["skip_search"] is expected_skip
    assert decision["search_local_db"] is expected_local
    assert decision["search_web"] is expected_web
    assert decision["search_academic"] is False and decision["search_discussions"] is False
    assert retrieve.await_count == int(expected_local)
    assert external.call_count == int(expected_web)
    discussions.assert_not_awaited()
    assert provider.await_count == provider_calls


@pytest.mark.parametrize("query", ["Hello Kitty notebooks", "Hey Jude lyrics", '"Hello, World!" tutorials'])
@pytest.mark.asyncio
async def test_classifier_preserves_greeting_words_in_names_and_quoted_text(monkeypatch, query):
    from tldw_Server_API.app.core.Chat import chat_service

    provider = AsyncMock(return_value='{"search_local_db":true}')
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", provider)
    result = await classify_query(query)
    assert provider.await_args.kwargs["messages"][-1]["content"] == "Current query: " + query
    assert result.standalone_query == query
    assert result.search_local_db and not result.skip_search


@pytest.mark.parametrize("quoted", [False, True])
@pytest.mark.asyncio
async def test_classifier_decodes_all_route_fields_and_bounded_confidence(monkeypatch, quoted):
    from tldw_Server_API.app.core.Chat import chat_service

    routes = {
        "skip_search": False,
        "search_local_db": True,
        "search_web": False,
        "search_academic": True,
        "search_discussions": True,
    }
    payload = {key: str(value).upper() if quoted else value for key, value in routes.items()}
    payload.update(detected_intent="comparative", confidence="1.0" if quoted else 1.0)
    response = {"choices": [{"message": {"content": json.dumps(payload)}}]}
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", AsyncMock(return_value=response))
    result = await classify_query("Compare these studies")
    assert {key: getattr(result, key) for key in routes} == routes
    assert result.detected_intent == "comparative"
    assert result.confidence == 1.0
