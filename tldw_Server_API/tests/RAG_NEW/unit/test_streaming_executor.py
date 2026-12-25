import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

import tldw_Server_API.app.core.RAG.rag_service.streaming_executor as streaming_executor
from tldw_Server_API.app.core.Chat.Chat_Deps import ChatAuthenticationError
from tldw_Server_API.app.core.RAG.rag_service.generation import (
    GenerationConfig,
    LLMGenerator,
    StreamingGenerator,
)
from tldw_Server_API.app.core.RAG.rag_service.request_resolution import ResolvedRAGRequest
from tldw_Server_API.app.core.RAG.rag_service.retrieval_plan import RetrievalPlan
from tldw_Server_API.app.core.RAG.rag_service.streaming_executor import (
    _PUBLIC_STREAM_ERROR_MESSAGE,
    stream_rag_events,
)
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document
from tldw_Server_API.app.core.RAG.rag_service.unified_pipeline import UnifiedSearchResult
from tldw_Server_API.tests.provider_credential_test_helpers import (
    issue_provider_call_credentials_async,
)


def _resolved_request(strategy: str = "standard") -> ResolvedRAGRequest:
    return ResolvedRAGRequest(
        query="stream query",
        strategy=strategy,
        payload={
            "query": "stream query",
            "strategy": strategy,
            "sources": ["media_db"],
            "search_mode": "hybrid",
            "top_k": 3,
            "min_score": 0.0,
            "enable_generation": True,
            "generation_provider": "test-provider",
            "generation_model": "test-model",
        },
        index_namespace=None,
        rag_profile=None,
        user_id="1",
        feedback_user_id="1",
    )


def _retrieval_plan() -> RetrievalPlan:
    return RetrievalPlan(
        query="stream query",
        sources=("media_db",),
        search_mode="hybrid",
        top_k=3,
        min_score=0.0,
        index_namespace=None,
        collection_names={"media_db": "user_1_media_embeddings"},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("with_progress", [False, True])
async def test_slow_retrieval_emits_keepalive_and_preserves_result(monkeypatch, with_progress):
    monkeypatch.setattr(streaming_executor, "_RETRIEVAL_HEARTBEAT_SECONDS", 0.01, raising=False)
    request = _resolved_request()
    request.payload["enable_research_progress"] = with_progress
    release, started = asyncio.Event(), asyncio.Event()

    async def retrieve(**kwargs):
        started.set()
        await release.wait()
        # A heartbeat can arrive after release while retrieval finishes.
        await asyncio.sleep(0.05)
        return UnifiedSearchResult(query=kwargs["query"], documents=[], metadata={})

    stream = stream_rag_events(
        resolved_request=request, retrieval_plan=_retrieval_plan(), standard_pipeline=retrieve,
        extra_context={"generate_streaming_response": _fake_generate_streaming_response},
    )
    first = asyncio.ensure_future(stream.__anext__())
    await started.wait()
    try:
        assert await asyncio.wait_for(asyncio.shield(first), 0.2) == {"type": "heartbeat"}
        assert await asyncio.wait_for(stream.__anext__(), 0.2) == {"type": "heartbeat"}
        release.set()
        events = [event async for event in stream]
        assert [event["type"] for event in events if event["type"] != "heartbeat"] == [
            "contexts", "reasoning", "delta", "complete",
        ]
        delta_event = events[-2]
        assert delta_event["type"] == "delta"
        assert delta_event.get("text") == "answer text"
    finally:
        release.set()
        await first
        await stream.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_progress", [False, True])
async def test_retrieval_keepalive_closes_owned_work_when_consumer_stops(monkeypatch, with_progress):
    monkeypatch.setattr(streaming_executor, "_RETRIEVAL_HEARTBEAT_SECONDS", 0.01, raising=False)
    request = _resolved_request()
    request.payload["enable_research_progress"] = with_progress
    stopped = asyncio.Event()

    async def retrieve(**_kwargs):
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    stream = stream_rag_events(
        resolved_request=request, retrieval_plan=_retrieval_plan(), standard_pipeline=retrieve,
    )
    try:
        assert await asyncio.wait_for(stream.__anext__(), 0.2) == {"type": "heartbeat"}
    finally:
        await stream.aclose()
    assert stopped.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_progress", [False, True])
@pytest.mark.parametrize("retained", [False, True])
async def test_stream_preserves_source_failures_with_only_public_fields(with_progress, retained):
    request = _resolved_request()
    request.payload["enable_research_progress"] = with_progress
    request.payload["enable_generation"] = False
    document = Document(id="owned", content="Rowan Observatory", source=DataSource.MEDIA_DB, metadata={})
    statuses = {
        "media_db": {"status": "searched" if retained else "empty", "count": int(retained)},
        "characters": {
            "status": "error", "count": 0, "reason": "retrieval_failed",
            "exception": "private credential", "path": "/private/database",
        },
        "chats": {"status": "error", "count": 1, "reason": "retrieval_failed", "filtered_artifact_count": 2},
        "private-source-name": {"status": "error", "count": 0},
    }

    async def retrieve(**kwargs):
        return UnifiedSearchResult(
            query=kwargs["query"], documents=[document] if retained else [],
            metadata={"source_status": statuses},
        )

    events = [event async for event in stream_rag_events(
        resolved_request=request, retrieval_plan=_retrieval_plan(), standard_pipeline=retrieve,
    )]
    context = next(event for event in events if event["type"] == "contexts")
    assert context["type"] == "contexts"
    source_status = context.get("source_status")
    assert isinstance(source_status, dict)
    assert source_status == {
        "media_db": statuses["media_db"],
        "characters": {"status": "error", "count": 0, "reason": "retrieval_failed"},
        "chats": statuses["chats"],
    }
    contexts = context.get("contexts")
    assert isinstance(contexts, list)
    assert len(contexts) == int(retained)
    assert "private" not in str(events)


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [None, [], {"status": "private-error", "count": 0},
                                     {"status": "error", "count": -1},
                                     {"status": "error", "count": True}])
async def test_stream_omits_invalid_source_status_entries(invalid):
    request = _resolved_request()
    request.payload["enable_generation"] = False

    async def retrieve(**kwargs):
        return UnifiedSearchResult(query=kwargs["query"], documents=[], metadata={"source_status": {
            "characters": invalid,
            "notes": {"status": "empty", "count": 0, "reason": "/private/error", "filtered_artifact_count": -1},
        }})

    events = [event async for event in stream_rag_events(
        resolved_request=request, retrieval_plan=_retrieval_plan(), standard_pipeline=retrieve,
    )]
    context = next(event for event in events if event["type"] == "contexts")
    assert context["type"] == "contexts"
    source_status = context.get("source_status")
    assert isinstance(source_status, dict)
    assert source_status == {"notes": {"status": "empty", "count": 0}}


@pytest.mark.asyncio
@pytest.mark.parametrize("with_progress", [False, True])
@pytest.mark.parametrize("retained,excluded", [(0, 1), (1, 1), (0, 0)])
async def test_stream_preserves_safe_security_filter_outcome(retained, excluded, with_progress):
    request = _resolved_request()
    request.payload["enable_research_progress"] = with_progress
    allowed = Document(id="public", content="Public release notice", source=DataSource.MEDIA_DB, metadata={})

    async def retrieve(**kwargs):
        return UnifiedSearchResult(
            documents=[allowed] if retained else [],
            query=kwargs["query"],
            metadata={
                "security_filter": {
                    "excluded_count": excluded,
                    "retained_count": retained,
                    "excluded_ids": ["secret-id"],
                    "excluded_text": "secret-text",
                },
                "source_status": {
                    "notes": {
                        "status": "empty",
                        "count": 0,
                        "reason": "security_filtered" if excluded else "no_matching_entries",
                        "excluded_ids": ["secret-id"],
                        "excluded_text": "secret-text",
                        "path": "/private/database",
                        "exception": "private credential",
                    },
                    "media_db": {"status": "searched" if retained else "empty", "count": retained},
                },
            },
        )

    calls = []

    async def generate(context, **kwargs):
        calls.append(kwargs)
        assert "secret" not in str(context)
        if retained:
            assert "Public release notice" in str(context)
        return await _fake_generate_streaming_response(context, **kwargs)

    events = [event async for event in stream_rag_events(
        resolved_request=request, retrieval_plan=_retrieval_plan(),
        standard_pipeline=retrieve,
        extra_context={"generate_streaming_response": generate},
    )]
    context = next(event for event in events if event["type"] == "contexts")
    assert context["type"] == "contexts"
    source_status = context.get("source_status")
    assert isinstance(source_status, dict)
    assert context.get("security_filter") == {"excluded_count": excluded, "retained_count": retained}
    assert source_status["notes"] == {
        "status": "empty",
        "count": 0,
        "reason": "security_filtered" if excluded else "no_matching_entries",
    }
    assert source_status["media_db"] == {"status": "searched" if retained else "empty", "count": retained}
    assert "private" not in str(events)
    assert "secret-id" not in str(events)
    assert "secret-text" not in str(events)
    assert bool(calls) is not (excluded > 0 and retained == 0)
    assert events[-1]["output_emitted"] is bool(calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_progress", [False, True])
async def test_stream_preserves_clarification_without_dispatching_provider(with_progress):
    request = _resolved_request()
    request.payload["enable_research_progress"] = with_progress

    async def clarify(**kwargs):
        return UnifiedSearchResult(
            documents=[],
            query=kwargs["query"],
            generated_answer="Which document do you mean?",
            metadata={"clarification": {"required": True, "stage": "pre_retrieval"}},
        )

    async def forbidden_generation(*args, **kwargs):
        raise AssertionError("Clarification must not dispatch a provider")

    events = [
        event
        async for event in stream_rag_events(
            resolved_request=request,
            retrieval_plan=_retrieval_plan(),
            standard_pipeline=clarify,
            extra_context={"generate_streaming_response": forbidden_generation},
        )
    ]
    assert [event["type"] for event in events] == ["clarification", "delta", "complete"]
    delta_event = events[1]
    assert delta_event["type"] == "delta"
    assert delta_event.get("text") == "Which document do you mean?"
    # The public stream contract conservatively marks any emitted text as
    # dispatched, preventing retries after a visible clarification response.
    assert events[-1]["allow_non_stream_fallback"] is False


def test_stream_context_preserves_inspectable_evidence_without_internal_metadata():
    document = Document(
        id="chunk-1",
        content="Project Juniper launches on 18 October 2026. " * 200,
        source=DataSource.MEDIA_DB,
        metadata={
            "source_id": "1",
            "chunk_id": "chunk-1",
            "source_type": "media_db",
            "evidence_origin": "retrieved",
            "internal_secret": "must-not-leak",
        },
    )
    event = streaming_executor._context_events(docs=[document], payload={}, request_defaults={})[0]
    context = event["contexts"][0]
    assert context["source_id"] == "1"
    assert context["source"] == "media_db"
    assert context["chunk_id"] == "chunk-1"
    assert context["excerpt"] == document.content[:4000]
    assert "must-not-leak" not in str(event)


def test_stream_context_keeps_late_chunk_parent_identity():
    document = Document(
        id="late_chunk:2:0", content="Public release notice", source=DataSource.MEDIA_DB,
        metadata={"media_id": 2, "chunk_id": "late_chunk:2:0"},
    )
    context = streaming_executor._context_events(docs=[document], payload={}, request_defaults={})[0]["contexts"][0]
    assert context["source_id"] == "2"


@pytest.mark.asyncio
@pytest.mark.parametrize("enable_citations", [True, False])
async def test_stream_provider_prompt_matches_numbered_source_contract(monkeypatch, enable_citations):
    from tldw_Server_API.app.core.RAG.rag_service import generation as generation_mod

    request = _resolved_request()
    request.payload.update({
        "enable_citations": enable_citations, "generation_prompt": "operator", "top_k": 1,
        "claims_top_k": 3, "claims_max": 10, "claims_concurrency": 8,
    })
    monkeypatch.setattr(
        generation_mod.PromptTemplates, "get_template",
        lambda _name: "Operator instruction: answer briefly.\n{context}\nQuestion: {question}",
    )
    prompts = []

    async def capture_prompt(self, prompt, **kwargs):
        prompts.append(prompt)
        return "The release is in November."

    monkeypatch.setattr(generation_mod.LLMGenerator, "_call_llm", capture_prompt)

    async def retrieve(**kwargs):
        return UnifiedSearchResult(documents=[
            Document(id="allowed", content="Cedar launches in November.", metadata={"title": "Cedar", "source": "media_db"}, source=DataSource.MEDIA_DB),
            Document(id="over-limit", content="Additional source outside visible limit.", metadata={}, source=DataSource.MEDIA_DB),
        ], query=kwargs["query"])

    events = [event async for event in stream_rag_events(
        resolved_request=request, retrieval_plan=_retrieval_plan(), standard_pipeline=retrieve,
    )]
    contexts_event = events[0]
    assert contexts_event["type"] == "contexts"
    contexts = contexts_event.get("contexts")
    assert isinstance(contexts, list)
    assert len(contexts) == 1
    assert "Operator instruction: answer briefly." in prompts[0]
    if enable_citations:
        assert "Additional source outside visible limit" not in prompts[0]
        assert "[1] Cedar (media_db)" in prompts[0]
        assert "inline numbered citations" in prompts[0]
        assert "Only cite the provided source numbers" in prompts[0]
    else:
        assert "Additional source outside visible limit" in prompts[0]
        assert "[Source 1: Cedar (media_db)]" in prompts[0]
        assert "inline numbered citations" not in prompts[0]


class _StreamingRuntime:
    def __init__(self) -> None:
        self.handle: Any = None
        self.marked: list[Any] = []

    async def resolve(self, provider: str, *, model: str | None = None) -> Any:
        if self.handle is None:
            self.handle = await issue_provider_call_credentials_async(
                provider,
                api_key="runtime-stream-key",
                app_config={"TestProvider": {"api_timeout": 9}},
                model=model,
            )
        return self.handle

    async def mark_used(self, handle: Any) -> None:
        self.marked.append(handle)


class _CloseTrackingAsyncStream:
    def __init__(self, label: str = "answer") -> None:
        self.label = label
        self.close_calls = 0
        self.next_calls = 0
        self.waiting = asyncio.Event()
        self.release = asyncio.Event()

    def __aiter__(self) -> "_CloseTrackingAsyncStream":
        return self

    async def __anext__(self) -> str:
        self.next_calls += 1
        if self.next_calls == 1:
            return self.label
        self.waiting.set()
        await self.release.wait()
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self.close_calls += 1
        self.release.set()


class _CloseTrackingSyncStream:
    def __init__(self) -> None:
        self.close_calls = 0
        self.next_calls = 0

    def __iter__(self) -> "_CloseTrackingSyncStream":
        return self

    def __next__(self) -> str:
        self.next_calls += 1
        if self.next_calls == 1:
            return "answer"
        raise StopIteration

    def close(self) -> None:
        self.close_calls += 1


async def _consume_tracked_stream(
    monkeypatch: pytest.MonkeyPatch,
    upstream: Any,
    runtime: _StreamingRuntime,
) -> list[Any]:
    async def fake_chat_call(**kwargs: Any) -> Any:
        return upstream

    import tldw_Server_API.app.core.Chat.chat_service as chat_service

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", fake_chat_call)
    tracked = await LLMGenerator(
        GenerationConfig(provider="test-provider", model="test-model", streaming=True)
    )._call_llm("prompt", credential_runtime=runtime)
    return [chunk async for chunk in tracked]


@pytest.mark.parametrize("stream_kind", ["async", "sync"])
@pytest.mark.asyncio
async def test_runtime_tracked_stream_closes_raw_iterator_on_early_close(
    monkeypatch: pytest.MonkeyPatch,
    stream_kind: str,
) -> None:
    raw: Any = (
        _CloseTrackingAsyncStream()
        if stream_kind == "async"
        else _CloseTrackingSyncStream()
    )

    async def fake_chat_call(**_kwargs: Any) -> Any:
        return raw

    import tldw_Server_API.app.core.Chat.chat_service as chat_service

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", fake_chat_call)
    tracked = await LLMGenerator(
        GenerationConfig(provider="test-provider", model="test-model", streaming=True)
    )._call_llm("prompt", credential_runtime=_StreamingRuntime())

    assert await tracked.__anext__() == "answer"  # nosec B101
    await tracked.aclose()

    assert raw.close_calls == 1  # nosec B101


@pytest.mark.parametrize("stream_kind", ["async", "sync"])
@pytest.mark.asyncio
async def test_runtime_stream_acquisition_cancellation_closes_late_raw_stream(
    monkeypatch: pytest.MonkeyPatch,
    stream_kind: str,
) -> None:
    raw: Any = (
        _CloseTrackingAsyncStream()
        if stream_kind == "async"
        else _CloseTrackingSyncStream()
    )
    acquisition_started = asyncio.Event()
    release_acquisition = asyncio.Event()

    async def fake_chat_call(**_kwargs: Any) -> Any:
        acquisition_started.set()
        await release_acquisition.wait()
        return raw

    import tldw_Server_API.app.core.Chat.chat_service as chat_service

    runtime = _StreamingRuntime()
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", fake_chat_call)
    task = asyncio.create_task(
        LLMGenerator(
            GenerationConfig(
                provider="test-provider",
                model="test-model",
                streaming=True,
            )
        )._call_llm("prompt", credential_runtime=runtime)
    )

    await acquisition_started.wait()
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()  # nosec B101 - acquisition remains owned until it exits
    release_acquisition.set()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert raw.close_calls == 1  # nosec B101
    assert runtime.marked == []  # nosec B101


@pytest.mark.parametrize("runtime_bound", [False, True])
@pytest.mark.asyncio
async def test_streaming_generator_closes_raw_iterator_on_early_close(
    monkeypatch: pytest.MonkeyPatch,
    runtime_bound: bool,
) -> None:
    raw = _CloseTrackingAsyncStream()

    async def fake_chat_call(**_kwargs: Any) -> Any:
        return raw

    import tldw_Server_API.app.core.Chat.chat_service as chat_service

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", fake_chat_call)
    generator = StreamingGenerator(
        GenerationConfig(provider="test-provider", model="test-model")
    )
    kwargs = {"credential_runtime": _StreamingRuntime()} if runtime_bound else {}
    stream = generator.generate_stream(SimpleNamespace(documents=[]), "query", **kwargs)

    assert await stream.__anext__() == "answer"  # nosec B101
    await stream.aclose()

    assert raw.close_calls == 1  # nosec B101
    assert generator.config.streaming is False  # nosec B101


@pytest.mark.asyncio
async def test_streaming_generator_cancellation_closes_raw_iterator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _CloseTrackingAsyncStream()

    async def fake_chat_call(**_kwargs: Any) -> Any:
        return raw

    import tldw_Server_API.app.core.Chat.chat_service as chat_service

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", fake_chat_call)
    stream = StreamingGenerator(
        GenerationConfig(provider="test-provider", model="test-model")
    ).generate_stream(
        SimpleNamespace(documents=[]),
        "query",
        credential_runtime=_StreamingRuntime(),
    )

    assert await stream.__anext__() == "answer"  # nosec B101
    pending = asyncio.ensure_future(stream.__anext__())
    await raw.waiting.wait()
    pending.cancel()

    with pytest.raises(asyncio.CancelledError):
        await pending

    assert raw.close_calls == 1  # nosec B101


@pytest.mark.asyncio
@pytest.mark.concurrent
async def test_concurrent_streaming_generators_close_only_their_raw_iterator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def build(label: str) -> tuple[Any, _CloseTrackingAsyncStream]:
        raw = _CloseTrackingAsyncStream(label)
        generator = StreamingGenerator(
            GenerationConfig(provider="test-provider", model="test-model")
        )

        async def fake_call(_prompt: str, **_kwargs: Any) -> Any:
            return raw

        monkeypatch.setattr(generator, "_call_llm", fake_call)
        stream = generator.generate_stream(SimpleNamespace(documents=[]), "query")
        assert await stream.__anext__() == label  # nosec B101
        return stream, raw

    (stream_a, raw_a), (stream_b, raw_b) = await asyncio.gather(
        build("answer-a"),
        build("answer-b"),
    )

    await stream_a.aclose()
    assert (raw_a.close_calls, raw_b.close_calls) == (1, 0)  # nosec B101

    await stream_b.aclose()
    assert (raw_a.close_calls, raw_b.close_calls) == (1, 1)  # nosec B101


@pytest.mark.parametrize(
    "control_chunks",
    [
        [": keepalive\n\n", "event: message\n", "id: 7\n", "retry: 1000\n"],
        ["keepalive", "event: ping"],
        ["data: ping\n\n", "data: pong\n\n", "data: heartbeat\n\n", "data: keepalive\n\n"],
    ],
)
@pytest.mark.parametrize("stream_kind", ["sync", "async"])
@pytest.mark.asyncio
async def test_stream_controls_then_failure_remain_unmarked(
    monkeypatch: pytest.MonkeyPatch,
    control_chunks: list[str],
    stream_kind: str,
) -> None:
    runtime = _StreamingRuntime()

    if stream_kind == "async":
        async def async_upstream() -> Any:
            for chunk in control_chunks:
                yield chunk
            raise ChatAuthenticationError("private upstream", provider="test-provider")

        upstream: Any = async_upstream()
    else:
        def sync_upstream() -> Any:
            yield from control_chunks
            raise ChatAuthenticationError("private upstream", provider="test-provider")

        upstream = sync_upstream()

    with pytest.raises(ChatAuthenticationError):
        await _consume_tracked_stream(monkeypatch, upstream, runtime)

    assert runtime.marked == []  # nosec B101


@pytest.mark.asyncio
async def test_stream_preoutput_failure_remains_unmarked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _StreamingRuntime()

    async def upstream() -> Any:
        if False:
            yield "unreachable"
        raise ChatAuthenticationError("private upstream", provider="test-provider")

    with pytest.raises(ChatAuthenticationError):
        await _consume_tracked_stream(monkeypatch, upstream(), runtime)

    assert runtime.marked == []  # nosec B101


@pytest.mark.parametrize("stream_kind", ["sync", "async"])
@pytest.mark.parametrize(
    "control_chunk",
    ["keepalive", ": keepalive\n\n", "data: ping\n\n"],
)
@pytest.mark.asyncio
async def test_stream_controls_then_cancellation_remain_unmarked(
    monkeypatch: pytest.MonkeyPatch,
    stream_kind: str,
    control_chunk: str,
) -> None:
    runtime = _StreamingRuntime()

    if stream_kind == "async":
        async def async_upstream() -> Any:
            yield control_chunk
            raise asyncio.CancelledError

        upstream: Any = async_upstream()
    else:
        def sync_upstream() -> Any:
            yield control_chunk
            raise asyncio.CancelledError

        upstream = sync_upstream()

    with pytest.raises(asyncio.CancelledError):
        await _consume_tracked_stream(monkeypatch, upstream, runtime)

    assert runtime.marked == []  # nosec B101


@pytest.mark.parametrize("stream_kind", ["sync", "async"])
@pytest.mark.parametrize("terminal_kind", ["failure", "cancellation"])
@pytest.mark.parametrize(
    ("content", "expected_mark_count"),
    [
        ("ping", 1),
        ("pong", 1),
        ("heartbeat", 1),
        ("keepalive", 1),
        ("", 0),
        ("answer", 1),
    ],
)
@pytest.mark.asyncio
async def test_openai_delta_tracking_classifies_content_before_interruption(
    monkeypatch: pytest.MonkeyPatch,
    stream_kind: str,
    terminal_kind: str,
    content: str,
    expected_mark_count: int,
) -> None:
    runtime = _StreamingRuntime()
    chunk = {"choices": [{"delta": {"content": content}}]}

    def interrupt() -> None:
        if terminal_kind == "failure":
            raise ChatAuthenticationError("private upstream", provider="test-provider")
        raise asyncio.CancelledError

    if stream_kind == "async":
        async def async_upstream() -> Any:
            yield chunk
            interrupt()

        upstream: Any = async_upstream()
    else:
        def sync_upstream() -> Any:
            yield chunk
            interrupt()

        upstream = sync_upstream()

    expected_error = (
        ChatAuthenticationError if terminal_kind == "failure" else asyncio.CancelledError
    )
    with pytest.raises(expected_error):
        await _consume_tracked_stream(monkeypatch, upstream, runtime)

    assert runtime.marked == [runtime.handle] * expected_mark_count  # nosec B101


@pytest.mark.parametrize("stream_kind", ["sync", "async"])
@pytest.mark.asyncio
async def test_clean_empty_stream_marks_once(
    monkeypatch: pytest.MonkeyPatch,
    stream_kind: str,
) -> None:
    runtime = _StreamingRuntime()

    if stream_kind == "async":
        async def empty_async() -> Any:
            if False:
                yield "unreachable"

        upstream: Any = empty_async()
    else:
        upstream = iter(())

    chunks = await _consume_tracked_stream(monkeypatch, upstream, runtime)

    assert chunks == []  # nosec B101
    assert runtime.marked == [runtime.handle]  # nosec B101


@pytest.mark.asyncio
async def test_mixed_sse_controls_then_data_marks_once_before_later_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _StreamingRuntime()

    async def upstream() -> Any:
        yield "event: message\n"
        yield 'data: {"choices":[{"delta":{"content":"answer"}}]}'
        raise ChatAuthenticationError("private upstream", provider="test-provider")

    with pytest.raises(ChatAuthenticationError):
        await _consume_tracked_stream(monkeypatch, upstream(), runtime)

    assert runtime.marked == [runtime.handle]  # nosec B101


@pytest.mark.asyncio
async def test_plain_data_sse_content_marks_once_before_later_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _StreamingRuntime()

    async def upstream() -> Any:
        yield "data: legitimate provider text\n\n"
        raise ChatAuthenticationError("private upstream", provider="test-provider")

    with pytest.raises(ChatAuthenticationError):
        await _consume_tracked_stream(monkeypatch, upstream(), runtime)

    assert runtime.marked == [runtime.handle]  # nosec B101


async def _fake_generate_streaming_response(context: Any, **kwargs: Any) -> Any:  # noqa: ARG001
    async def _gen():
        yield "answer text"

    context.stream_generator = _gen()
    context.metadata = {"streaming": True}
    return context


@pytest.mark.asyncio
async def test_stream_rag_events_wraps_standard_stream_result_in_order():
    async def fake_standard_pipeline(**kwargs: Any) -> UnifiedSearchResult:
        return UnifiedSearchResult(
            documents=[
                Document(
                    id="doc-1",
                    content="Context content",
                    metadata={"title": "Doc"},
                    source=DataSource.MEDIA_DB,
                    score=0.9,
                )
            ],
            query=str(kwargs.get("query", "")),
        )

    events = [
        event
        async for event in stream_rag_events(
            resolved_request=_resolved_request("standard"),
            retrieval_plan=_retrieval_plan(),
            standard_pipeline=fake_standard_pipeline,
            extra_context={"generate_streaming_response": _fake_generate_streaming_response},
        )
    ]

    assert [event["type"] for event in events] == [  # nosec B101
        "contexts",
        "reasoning",
        "delta",
        "complete",
    ]
    contexts_event = events[0]
    assert contexts_event["type"] == "contexts"
    contexts = contexts_event.get("contexts")
    assert isinstance(contexts, list)
    assert contexts[0]["id"] == "doc-1"  # nosec B101
    reasoning_event = events[1]
    assert reasoning_event["type"] == "reasoning"
    assert reasoning_event.get("plan") == [  # nosec B101
        "Gather top-k contexts",
        "Rerank using strategy=flashrank",
        "Ground claims from sources",
        "Synthesize final answer",
    ]
    delta_event = events[2]
    assert delta_event["type"] == "delta"
    assert delta_event.get("text") == "answer text"  # nosec B101


@pytest.mark.asyncio
async def test_stream_rag_events_closes_generation_stream_when_consumer_stops() -> None:
    lifecycle: list[str] = []

    async def empty_standard_pipeline(**kwargs: Any) -> UnifiedSearchResult:
        return UnifiedSearchResult(documents=[], query=str(kwargs.get("query", "")))

    async def capture_generation(context: Any, **_kwargs: Any) -> Any:
        async def generation_stream():
            try:
                yield "answer"
                await asyncio.Event().wait()
            finally:
                lifecycle.append("generation_stream_close")

        context.stream_generator = generation_stream()
        return context

    stream = stream_rag_events(
        resolved_request=_resolved_request("standard"),
        retrieval_plan=_retrieval_plan(),
        standard_pipeline=empty_standard_pipeline,
        extra_context={"generate_streaming_response": capture_generation},
    )
    try:
        while True:
            event = await stream.__anext__()
            if event["type"] == "delta":
                break
    finally:
        await stream.aclose()

    assert lifecycle == ["generation_stream_close"]


@pytest.mark.asyncio
async def test_stream_rag_events_emits_structured_error():
    sentinel = "sk-secret-must-not-appear-in-stream-logs"

    async def empty_standard_pipeline(**kwargs: Any) -> UnifiedSearchResult:
        return UnifiedSearchResult(documents=[], query=str(kwargs.get("query", "")))

    async def failing_generate_streaming_response(context: Any, **kwargs: Any) -> Any:  # noqa: ARG001
        raise RuntimeError(sentinel)

    logs: list[str] = []
    sink_id = streaming_executor.logger.add(logs.append, format="{message}")
    try:
        events = [
            event
            async for event in stream_rag_events(
                resolved_request=_resolved_request("standard"),
                retrieval_plan=_retrieval_plan(),
                standard_pipeline=empty_standard_pipeline,
                extra_context={"generate_streaming_response": failing_generate_streaming_response},
            )
        ]
    finally:
        streaming_executor.logger.remove(sink_id)

    assert [event["type"] for event in events] == ["contexts", "reasoning", "error"]  # nosec B101
    assert events[2] == {  # nosec B101
        "schema_version": 1,
        "type": "error",
        "code": "stream_internal_error",
        "upstream_dispatched": True,
        "output_emitted": False,
        "allow_non_stream_fallback": False,
        "message": _PUBLIC_STREAM_ERROR_MESSAGE,
    }
    assert sentinel not in "".join(logs)  # nosec B101


@pytest.mark.asyncio
async def test_streaming_generation_marks_partial_output_and_propagates_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class RecordingRuntime:
        def __init__(self) -> None:
            self.handle: Any = None
            self.resolved: list[str] = []
            self.marked: list[Any] = []

        async def resolve(self, provider: str, *, model: str | None = None) -> Any:
            self.resolved.append(provider)
            if self.handle is None:
                self.handle = await issue_provider_call_credentials_async(
                    provider,
                    api_key="runtime-stream-key",
                    app_config={"TestProvider": {"api_timeout": 9}},
                    model=model,
                )
            return self.handle

        async def mark_used(self, handle: Any) -> None:
            self.marked.append(handle)

    runtime = RecordingRuntime()

    async def empty_standard_pipeline(**kwargs: Any) -> UnifiedSearchResult:
        return UnifiedSearchResult(documents=[], query=str(kwargs.get("query", "")))

    async def fake_chat_call(**kwargs: Any) -> Any:
        captured.update(kwargs)

        async def upstream():
            yield {"choices": [{"delta": {"content": "partial answer"}}]}
            raise ChatAuthenticationError("raw provider secret", provider="test-provider")

        return upstream()

    import tldw_Server_API.app.core.Chat.chat_service as chat_service

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", fake_chat_call)
    resolved_request = _resolved_request("standard")
    resolved_request.payload.update(
        {"claims_top_k": 3, "claims_max": 10, "claims_concurrency": 4}
    )

    events = [
        event
        async for event in stream_rag_events(
            resolved_request=resolved_request,
            retrieval_plan=_retrieval_plan(),
            standard_pipeline=empty_standard_pipeline,
            extra_context={"credential_runtime": runtime},
        )
    ]

    assert [event["type"] for event in events] == [  # nosec B101
        "contexts",
        "reasoning",
        "delta",
        "error",
    ]
    delta_event = events[2]
    assert delta_event["type"] == "delta"
    assert delta_event.get("text") == "partial answer"  # nosec B101
    assert events[3]["code"] == "provider_authentication_failed"  # nosec B101
    assert events[3]["status_code"] == 502  # nosec B101
    assert events[3]["schema_version"] == 1  # nosec B101
    assert events[3]["upstream_dispatched"] is True  # nosec B101
    assert events[3]["output_emitted"] is True  # nosec B101
    assert events[3]["allow_non_stream_fallback"] is False  # nosec B101
    assert "raw provider secret" not in str(events)  # nosec B101
    assert runtime.resolved == ["test-provider"]  # nosec B101
    assert runtime.marked == [runtime.handle]  # nosec B101
    assert captured["api_key"] == "runtime-stream-key"  # nosec B101
    assert captured["credentials_resolved"] is True  # nosec B101


@pytest.mark.asyncio
async def test_stream_rag_events_reports_standard_prefetch_failure_without_generation():
    from loguru import logger

    async def failing_standard_pipeline(**kwargs: Any) -> UnifiedSearchResult:  # noqa: ARG001
        raise RuntimeError("private-database-path query-secret")

    calls = []

    async def generate(context, **kwargs):
        calls.append(True)
        return await _fake_generate_streaming_response(context, **kwargs)

    records = []
    sink = logger.add(lambda message: records.append(message.record))
    try:
        events = [
            event
            async for event in stream_rag_events(
                resolved_request=_resolved_request("standard"),
                retrieval_plan=_retrieval_plan(),
                standard_pipeline=failing_standard_pipeline,
                extra_context={"generate_streaming_response": generate},
            )
        ]
    finally:
        logger.remove(sink)

    assert [event["type"] for event in events] == ["error"]
    assert not calls
    assert events[0]["allow_non_stream_fallback"] is False
    assert "private-database-path" not in str(events)
    failures = [record for record in records if record["level"].name == "ERROR"]
    assert len(failures) == 1
    assert failures[0]["extra"]["operation"] == "rag_standard_retrieval"
    assert failures[0]["extra"]["exception_type"] == "RuntimeError"
    assert "RuntimeError" in failures[0]["message"]
    assert failures[0]["exception"] is None
    assert "private-database-path" not in str(failures)
    assert "query-secret" not in str(failures)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_progress", [False, True])
@pytest.mark.parametrize("error_code", ["document_retrieval_failed", "pipeline_failed"])
async def test_stream_reports_empty_failed_retrieval_result(error_code, with_progress):
    request = _resolved_request()
    request.payload["enable_research_progress"] = with_progress

    async def retrieve(**kwargs):
        return UnifiedSearchResult(documents=[], query=kwargs["query"], errors=[error_code])

    calls = []

    async def generate(context, **kwargs):
        calls.append(True)
        return await _fake_generate_streaming_response(context, **kwargs)

    events = [event async for event in stream_rag_events(
        resolved_request=request, retrieval_plan=_retrieval_plan(),
        standard_pipeline=retrieve,
        extra_context={"generate_streaming_response": generate},
    )]
    assert [event["type"] for event in events] == ["error"]
    assert not calls
    assert events[0]["allow_non_stream_fallback"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [True, False])
async def test_agentic_stream_without_retrieved_evidence_never_starts_generation(failure):
    from unittest.mock import AsyncMock

    async def retrieve(**kwargs):
        if failure:
            raise RuntimeError("private retrieval details")
        return UnifiedSearchResult(documents=[], query=kwargs["query"])

    generate = AsyncMock(side_effect=AssertionError("Generation requires evidence"))
    events = [
        event
        async for event in stream_rag_events(
            resolved_request=_resolved_request("agentic"),
            retrieval_plan=_retrieval_plan(),
            agentic_pipeline=retrieve,
            extra_context={"generate_streaming_response": generate},
        )
    ]

    generate.assert_not_awaited()
    assert events[-1]["type"] == ("error" if failure else "complete")
    assert events[-1]["output_emitted"] is False
    if failure:
        assert len(events) == 1
        assert events[0]["code"] == "stream_internal_error"
        assert "private retrieval details" not in str(events)
    else:
        assert [event["contexts"] for event in events if event["type"] == "contexts"] == [[]]


@pytest.mark.asyncio
async def test_agentic_stream_reports_partial_retrieval_alongside_real_contexts():
    source_status = {"notes": {"status": "error", "reason": "retrieval_failed", "count": 0}}

    async def partial(**kwargs):
        return UnifiedSearchResult(
            documents=[Document(id="real-hit", content="Owner evidence", metadata={})],
            query=kwargs["query"], errors=["document_retrieval_failed"], metadata={"source_status": source_status},
        )

    events = [
        event async for event in stream_rag_events(
            resolved_request=_resolved_request("agentic"), retrieval_plan=_retrieval_plan(), agentic_pipeline=partial,
            extra_context={"generate_streaming_response": _fake_generate_streaming_response},
        )
    ]
    contexts = next(event for event in events if event["type"] == "contexts")
    assert [doc["id"] for doc in contexts["contexts"]] == ["real-hit"]
    assert contexts["source_status"] == source_status
    assert events[-1]["type"] == "complete"


@pytest.mark.asyncio
async def test_stream_rag_events_skips_standard_prefetch_for_agentic_strategy():
    calls: list[str] = []

    async def standard_pipeline(**kwargs: Any) -> UnifiedSearchResult:  # noqa: ARG001
        calls.append("standard")
        return UnifiedSearchResult(documents=[], query="standard")

    async def agentic_pipeline(**kwargs: Any) -> UnifiedSearchResult:
        calls.append("agentic")
        return UnifiedSearchResult(
            documents=[
                Document(
                    id="agentic-doc",
                    content="Agentic context",
                    metadata={"title": "Agentic"},
                    source=DataSource.MEDIA_DB,
                    score=0.8,
                )
            ],
            query=str(kwargs.get("query", "")),
            metadata={"agentic_metrics": {"steps": 1}},
        )

    events = [
        event
        async for event in stream_rag_events(
            resolved_request=_resolved_request("agentic"),
            retrieval_plan=_retrieval_plan(),
            standard_pipeline=standard_pipeline,
            agentic_pipeline=agentic_pipeline,
            extra_context={"generate_streaming_response": _fake_generate_streaming_response},
        )
    ]

    assert calls == ["agentic"]  # nosec B101
    assert [event["type"] for event in events] == [  # nosec B101
        "plan",
        "contexts",
        "reasoning",
        "delta",
        "complete",
    ]
    contexts_event = events[1]
    assert contexts_event["type"] == "contexts"
    contexts = contexts_event.get("contexts")
    assert isinstance(contexts, list)
    assert contexts[0]["id"] == "agentic-doc"  # nosec B101


def test_generation_config_logs_config_load_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[str, object]] = []

    class FakeLogger:
        def opt(self, **kwargs: object) -> "FakeLogger":
            events.append(("opt", kwargs))
            return self

        def warning(self, message: str) -> None:
            events.append(("warning", message))

    def fail_load_and_log_configs() -> dict[str, Any]:
        raise RuntimeError("config unavailable")

    import tldw_Server_API.app.core.config as core_config

    monkeypatch.setattr(core_config, "load_and_log_configs", fail_load_and_log_configs)
    monkeypatch.setattr(streaming_executor, "logger", FakeLogger())

    config = streaming_executor._generation_config(payload={}, request_defaults={})

    assert config["provider"] == "openai"  # nosec B101
    assert config["model"] == "gpt-4o-mini"  # nosec B101
    assert any(name == "opt" for name, _ in events)  # nosec B101
    assert ("warning", "RAG streaming config load failed; using request/env defaults") in events  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["standard", "agentic"])
async def test_environment_citation_floor_closes_oversized_stream(
    monkeypatch: pytest.MonkeyPatch, strategy: str
) -> None:
    monkeypatch.setenv("RAG_GUARDRAILS_STRICT", "true")
    closed = asyncio.Event()

    async def retrieve(**kwargs: Any) -> UnifiedSearchResult:
        return UnifiedSearchResult(
            query=kwargs["query"], documents=[Document(id="one", content="Evidence.", metadata={})]
        )

    async def generate(context: Any, **kwargs: Any) -> None:
        async def chunks():
            try:
                yield "Evidence."
                context.metadata["claims_overlay"] = {"text": "private draft"}
                yield "x" * 10001
                pytest.fail("Oversized stream must stop at the verification limit")
            finally:
                closed.set()

        context.stream_generator = chunks()

    events = [
        event
        async for event in stream_rag_events(
            resolved_request=_resolved_request(strategy),
            retrieval_plan=_retrieval_plan(),
            standard_pipeline=retrieve,
            agentic_pipeline=retrieve,
            extra_context={"generate_streaming_response": generate},
        )
    ]
    assert closed.is_set()
    assert events[-1]["code"] == "insufficient_evidence"
    assert not events[-1]["output_emitted"]
    assert not any(event["type"] in {"delta", "claims_overlay", "final_claims"} for event in events)


@pytest.mark.asyncio
async def test_hard_citations_suppress_stream_claims_verification() -> None:
    request = _resolved_request()
    request.payload["require_hard_citations"] = True
    request.payload["enable_claims"] = True
    seen_enable_claims: list[bool] = []

    async def retrieve(**kwargs: Any) -> UnifiedSearchResult:
        return UnifiedSearchResult(
            query=kwargs["query"],
            documents=[Document(id="doc-1", content="Project Juniper launches in October.", metadata={})],
        )

    async def generate(context: Any, **kwargs: Any) -> None:
        seen_enable_claims.append(bool(kwargs.get("enable_claims")))

        async def chunks():
            yield "Project Juniper launches in October."

        context.stream_generator = chunks()

    events = [
        event
        async for event in stream_rag_events(
            resolved_request=request,
            retrieval_plan=_retrieval_plan(),
            standard_pipeline=retrieve,
            extra_context={"generate_streaming_response": generate},
        )
    ]
    assert seen_enable_claims == [False]
    assert any(event["type"] == "hard_citations" for event in events)
    assert events[-1]["type"] == "complete"


@pytest.mark.asyncio
@pytest.mark.parametrize("env_key,env_val", [("ENVIRONMENT", "production"), ("TLDW_PRODUCTION", "1")])
async def test_production_env_preserves_incremental_streaming_for_paraphrased_answers(
    monkeypatch: pytest.MonkeyPatch, env_key: str, env_val: str
) -> None:
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.delenv("TLDW_PRODUCTION", raising=False)
    monkeypatch.setenv(env_key, env_val)
    monkeypatch.delenv("RAG_GUARDRAILS_STRICT", raising=False)
    monkeypatch.delenv("RAG_REQUIRE_HARD_CITATIONS", raising=False)
    monkeypatch.delenv("RAG_LOW_CONFIDENCE_BEHAVIOR", raising=False)

    async def retrieve(**kwargs: Any) -> UnifiedSearchResult:
        return UnifiedSearchResult(
            query=kwargs["query"],
            documents=[Document(id="doc-1", content="Project Juniper launches in October.", metadata={})],
        )

    async def generate(context: Any, **kwargs: Any) -> None:
        async def chunks():
            yield "Based on the notes, "
            yield "Juniper ships this autumn."

        context.stream_generator = chunks()

    events = [
        event
        async for event in stream_rag_events(
            resolved_request=_resolved_request(),
            retrieval_plan=_retrieval_plan(),
            standard_pipeline=retrieve,
            extra_context={"generate_streaming_response": generate},
        )
    ]
    assert [e["text"] for e in events if e["type"] == "delta"] == [
        "Based on the notes, ",
        "Juniper ships this autumn.",
    ]
    citations = [e for e in events if e["type"] == "hard_citations"]
    assert len(citations) == 1
    assert events[-1]["type"] == "complete" and events[-1]["output_emitted"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "profile,behavior,expect_note,expect_decline",
    [
        ("production", "ask", True, False),
        ("research", "continue", False, False),
        ("accuracy", "continue", False, False),
        ("production", "decline", False, True),
    ],
)
async def test_profile_and_low_confidence_behavior_control_hard_citation_gating(
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    behavior: str,
    expect_note: bool,
    expect_decline: bool,
) -> None:
    monkeypatch.delenv("RAG_GUARDRAILS_STRICT", raising=False)
    monkeypatch.delenv("RAG_REQUIRE_HARD_CITATIONS", raising=False)
    monkeypatch.delenv("RAG_LOW_CONFIDENCE_BEHAVIOR", raising=False)
    request = _resolved_request()
    request.rag_profile = profile
    request.payload["require_hard_citations"] = True
    request.payload["low_confidence_behavior"] = behavior
    request.payload["enable_claims"] = profile in ("research", "accuracy")
    if behavior == "decline":
        request.explicit_fields = frozenset({"low_confidence_behavior"})
    seen_enable_claims: list[bool] = []

    async def retrieve(**kwargs: Any) -> UnifiedSearchResult:
        return UnifiedSearchResult(
            query=kwargs["query"],
            documents=[Document(id="doc-1", content="Project Juniper launches in October.", metadata={})],
        )

    async def generate(context: Any, **kwargs: Any) -> None:
        seen_enable_claims.append(bool(kwargs.get("enable_claims")))

        async def chunks():
            yield "Juniper ships this fall."

        context.stream_generator = chunks()

    events = [
        event
        async for event in stream_rag_events(
            resolved_request=request,
            retrieval_plan=_retrieval_plan(),
            standard_pipeline=retrieve,
            extra_context={"generate_streaming_response": generate},
        )
    ]
    deltas = [e["text"] for e in events if e["type"] == "delta"]
    if expect_decline:
        assert deltas == []
        assert events[-1]["type"] == "error" and events[-1]["code"] == "insufficient_evidence"
    else:
        assert deltas[0] == "Juniper ships this fall."
        assert any(e["type"] == "hard_citations" for e in events)
        assert events[-1]["type"] == "complete"
        if expect_note:
            assert any("lack supporting citations" in d for d in deltas)
        else:
            assert len(deltas) == 1
        if profile in ("research", "accuracy"):
            assert seen_enable_claims == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "profile,behavior",
    [
        ("production", "ask"),
        ("accuracy", "continue"),
        ("research", "continue"),
        (None, "continue"),
        (None, "ask"),
    ],
)
async def test_rag_guardrails_strict_cannot_be_bypassed_by_profile_or_client_behavior(
    monkeypatch: pytest.MonkeyPatch,
    profile: str | None,
    behavior: str,
) -> None:
    monkeypatch.setenv("RAG_GUARDRAILS_STRICT", "true")
    monkeypatch.delenv("RAG_REQUIRE_HARD_CITATIONS", raising=False)
    monkeypatch.delenv("RAG_LOW_CONFIDENCE_BEHAVIOR", raising=False)
    request = _resolved_request()
    request.rag_profile = profile
    request.payload["low_confidence_behavior"] = behavior
    request.explicit_fields = frozenset({"low_confidence_behavior"})
    if profile is not None:
        request.payload["require_hard_citations"] = True

    async def retrieve(**kwargs: Any) -> UnifiedSearchResult:
        return UnifiedSearchResult(
            query=kwargs["query"],
            documents=[Document(id="doc-1", content="Project Juniper launches in October.", metadata={})],
        )

    async def generate(context: Any, **kwargs: Any) -> None:
        async def chunks():
            yield "Unverified paraphrase."

        context.stream_generator = chunks()

    events = [
        event
        async for event in stream_rag_events(
            resolved_request=request,
            retrieval_plan=_retrieval_plan(),
            standard_pipeline=retrieve,
            extra_context={"generate_streaming_response": generate},
        )
    ]
    assert not any(e["type"] == "delta" for e in events)
    assert events[-1]["type"] == "error" and events[-1]["code"] == "insufficient_evidence"


@pytest.mark.asyncio
async def test_stream_claims_merge_across_overlays_and_survive_timeout_and_hard_decline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAG_GUARDRAILS_STRICT", raising=False)
    monkeypatch.delenv("RAG_REQUIRE_HARD_CITATIONS", raising=False)
    monkeypatch.delenv("RAG_LOW_CONFIDENCE_BEHAVIOR", raising=False)
    doc = Document(id="doc-1", content="Project Juniper launches in October. Budget is approved.", metadata={})

    async def retrieve(**kwargs: Any) -> UnifiedSearchResult:
        return UnifiedSearchResult(query=kwargs["query"], documents=[doc])

    # 1) Incremental mode merges rolling overlays and ignores late claims_timeout wipe
    req_inc = _resolved_request()
    req_inc.rag_profile = "accuracy"
    req_inc.payload["require_hard_citations"] = True
    req_inc.payload["enable_claims"] = True

    async def generate_overlays(context: Any, **kwargs: Any) -> None:
        async def chunks():
            context.metadata["claims_overlay"] = {
                "claims": [
                    {
                        "text": "Juniper ships this fall.",
                        "status": "verified",
                        "label": "supported",
                        "citations": [{"doc_id": "doc-1", "start": 0, "end": 36}],
                        "evidence": [
                            {
                                "doc_id": "doc-1",
                                "snippet": "Project Juniper launches in October.",
                                "stance": "supports",
                            }
                        ],
                    }
                ],
                "verification_available": True,
            }
            yield "Juniper ships this fall. "
            context.metadata["claims_overlay"] = {
                "claims": [
                    {
                        "text": "Funding is cleared.",
                        "status": "verified",
                        "label": "supported",
                        "citations": [{"doc_id": "doc-1", "start": 37, "end": 56}],
                        "evidence": [
                            {
                                "doc_id": "doc-1",
                                "snippet": "Budget is approved.",
                                "stance": "supports",
                            }
                        ],
                    }
                ],
                "verification_available": True,
            }
            yield "Funding is cleared."
            context.metadata["claims_overlay"] = {
                "claims": [],
                "verification_available": False,
                "failure_code": "claims_timeout",
            }

        context.stream_generator = chunks()

    inc_events = [
        event
        async for event in stream_rag_events(
            resolved_request=req_inc,
            retrieval_plan=_retrieval_plan(),
            standard_pipeline=retrieve,
            extra_context={"generate_streaming_response": generate_overlays},
        )
    ]
    inc_hc = [e for e in inc_events if e["type"] == "hard_citations"]
    assert len(inc_hc) == 1 and inc_hc[0]["coverage"] == 1.0

    # 2) hard_decline + enable_claims=True verifies buffered paraphrase via _verify_buffered_claims
    req_dec = _resolved_request()
    req_dec.payload["require_hard_citations"] = True
    req_dec.payload["low_confidence_behavior"] = "decline"
    req_dec.payload["enable_claims"] = True
    req_dec.explicit_fields = frozenset({"require_hard_citations", "low_confidence_behavior"})

    async def generate_paraphrase(context: Any, **kwargs: Any) -> None:
        assert kwargs.get("enable_claims") is False

        async def chunks():
            yield "Juniper ships this fall."

        context.stream_generator = chunks()

    async def fake_verify(**kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "text": "Juniper ships this fall.",
                "status": "verified",
                "label": "supported",
                "citations": [{"doc_id": "doc-1", "start": 0, "end": 36}],
                "evidence": [
                    {
                        "doc_id": "doc-1",
                        "snippet": "Project Juniper launches in October.",
                        "stance": "supports",
                    }
                ],
            }
        ]

    monkeypatch.setattr(streaming_executor, "_verify_buffered_claims", fake_verify)
    dec_events = [
        event
        async for event in stream_rag_events(
            resolved_request=req_dec,
            retrieval_plan=_retrieval_plan(),
            standard_pipeline=retrieve,
            extra_context={"generate_streaming_response": generate_paraphrase},
        )
    ]
    dec_hc = [e for e in dec_events if e["type"] == "hard_citations"]
    assert len(dec_hc) == 1 and dec_hc[0]["coverage"] == 1.0
    assert [e["text"] for e in dec_events if e["type"] == "delta"] == ["Juniper ships this fall."]
    assert dec_events[-1]["type"] == "complete"


@pytest.mark.asyncio
async def test_advisory_ask_mode_emits_hard_citations_and_note_when_docs_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAG_GUARDRAILS_STRICT", raising=False)
    request = _resolved_request()
    request.rag_profile = "production"
    request.payload["require_hard_citations"] = True
    request.payload["low_confidence_behavior"] = "ask"

    async def retrieve(**kwargs: Any) -> UnifiedSearchResult:
        return UnifiedSearchResult(query=kwargs["query"], documents=[])

    async def generate(context: Any, **kwargs: Any) -> None:
        async def chunks():
            yield "Answer without sources."

        context.stream_generator = chunks()

    events = [
        event
        async for event in stream_rag_events(
            resolved_request=request,
            retrieval_plan=_retrieval_plan(),
            standard_pipeline=retrieve,
            extra_context={"generate_streaming_response": generate},
        )
    ]
    hc = [e for e in events if e["type"] == "hard_citations"]
    deltas = [e["text"] for e in events if e["type"] == "delta"]
    assert len(hc) == 1 and hc[0]["coverage"] == 0.0
    assert any("lack supporting citations" in d for d in deltas)
    assert events[-1]["type"] == "complete"


@pytest.mark.asyncio
async def test_strict_extractive_hard_citations_handle_unpunctuated_multidoc_and_empty_leading_docs() -> None:
    request = _resolved_request()
    request.payload["strict_extractive"] = True
    request.payload["require_hard_citations"] = True
    request.payload["top_k"] = 10

    async def retrieve(**kwargs: Any) -> UnifiedSearchResult:
        docs = [
            Document(id=f"empty-{i}", content="   ", metadata={}) for i in range(5)
        ] + [
            Document(id="doc-1", content="Observatory Director: Rowan", metadata={}),
            Document(id="doc-2", content="The observatory opened in 2024.", metadata={}),
        ]
        return UnifiedSearchResult(query=kwargs["query"], documents=docs)

    async def should_not_call(*args: Any, **kwargs: Any) -> None:
        pytest.fail("strict_extractive must not invoke LLM provider")

    events = [
        event
        async for event in stream_rag_events(
            resolved_request=request,
            retrieval_plan=_retrieval_plan(),
            standard_pipeline=retrieve,
            extra_context={"generate_streaming_response": should_not_call},
        )
    ]
    citations = [e for e in events if e["type"] == "hard_citations"]
    assert len(citations) == 1
    assert citations[0]["coverage"] == 1.0
    assert {c["doc_id"] for s in citations[0]["sentences"] for c in s["citations"]} == {"doc-1", "doc-2"}
    assert [e["text"] for e in events if e["type"] == "delta"] == [
        "Observatory Director: Rowan The observatory opened in 2024."
    ]
    assert events[-1]["type"] == "complete" and events[-1]["output_emitted"] is True

    # Also verify extract_answer_spans enforces the 5-span cap after skipping leading empty docs
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.generation import extract_answer_spans

    many_docs = [Document(id=f"empty-{i}", content=" ", metadata={}) for i in range(5)] + [
        Document(id=f"doc-{i}", content=f"Fact number {i}", metadata={}) for i in range(7)
    ]
    spans = extract_answer_spans("Fact", many_docs)
    assert len(spans) == 5
    assert [doc_id for doc_id, _ in spans] == [f"doc-{i}" for i in range(5)]

