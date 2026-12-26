"""Integration coverage for `/rag/search/stream` profile and event parity."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import check_rate_limit
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    ProviderCredentialRuntime as _RealProviderCredentialRuntime,
)
from tldw_Server_API.app.core.RAG.rag_service.streaming_executor import (
    is_valid_rag_terminal_event,
    may_replay_non_stream,
)
from tldw_Server_API.app.main import app as fastapi_app

pytestmark = pytest.mark.integration

_TERMINAL_EVENT_FIXTURE = (
    Path(__file__).resolve().parents[2] / "fixtures" / "rag_terminal_stream_events.json"
)


def test_rag_terminal_stream_contract_matches_shared_fixture() -> None:
    fixture = json.loads(_TERMINAL_EVENT_FIXTURE.read_text(encoding="utf-8"))

    assert fixture["schema_version"] == 1
    for case in fixture["cases"]:
        assert is_valid_rag_terminal_event(case["event"]) is case["valid"], case["name"]
        assert may_replay_non_stream(case["event"]) is case["may_replay"], case["name"]


@pytest.fixture(autouse=True)
def _set_test_mode_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_MODE", "1")
    monkeypatch.setenv("RAG_DEFAULT_LLM_PROVIDER", "test-provider")
    monkeypatch.setenv("RAG_DEFAULT_LLM_MODEL", "default-model")


@pytest.fixture()
def client_with_stream_overrides(
    monkeypatch: pytest.MonkeyPatch,
    auth_headers: dict[str, str],
) -> Iterator[TestClient]:
    async def override_user():
        return User(id=1, username="tester", email=None, is_active=True)

    async def _noop():
        return None

    fastapi_app.dependency_overrides[get_request_user] = override_user
    fastapi_app.dependency_overrides[check_rate_limit] = _noop
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime.ProviderCredentialRuntime",
        lambda *_args, **_kwargs: None,
    )

    try:
        from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user as _get_chacha_db
        from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user as _get_media_db

        class StubDB:
            def __init__(self, path: str):
                self.db_path = path

        async def _stub_media_db():
            return StubDB("stub_media.db")

        async def _stub_chacha_db():
            return StubDB("stub_chacha.db")

        fastapi_app.dependency_overrides[_get_media_db] = _stub_media_db
        fastapi_app.dependency_overrides[_get_chacha_db] = _stub_chacha_db
    except Exception:
        _ = None

    with TestClient(fastapi_app, headers=auth_headers) as client:
        yield client

    fastapi_app.dependency_overrides.clear()


def test_rag_streaming_parity_generation_and_hybrid_sources(
    monkeypatch: pytest.MonkeyPatch,
    client_with_stream_overrides: TestClient,
) -> None:


    import tldw_Server_API.app.api.v1.endpoints.rag_unified as rag_ep
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

    captured = {"retrieve_kwargs": None, "generation_config": None}

    class StubRetriever:
        def __init__(self, *args, **kwargs):
            self.retrievers = {}

        async def retrieve(self, query, **kwargs):
            captured["retrieve_kwargs"] = {"query": query, **kwargs}
            return [
                Document(
                    id="doc-1",
                    content="Context content",
                    metadata={"title": "Doc"},
                    source=DataSource.MEDIA_DB,
                    score=0.9,
                )
            ]

    async def fake_generate_streaming_response(context: Any, **kwargs: Any) -> Any:
        captured["generation_config"] = context.config.get("generation")

        async def _gen():
            yield "chunk"

        context.stream_generator = _gen()
        context.metadata = {"streaming": True}
        return context

    monkeypatch.setattr(unified_pipeline, "MultiDatabaseRetriever", StubRetriever)
    monkeypatch.setattr(rag_ep, "generate_streaming_response", fake_generate_streaming_response)

    payload = {
        "query": "Hybrid streaming parity",
        "search_mode": "hybrid",
        "sources": ["media_db", "notes"],
        "enable_generation": True,
        "top_k": 7,
        "min_score": 0.12,
        "generation_model": "explicit-model",
        "generation_prompt": "concise",
        "max_generation_tokens": 256,
    }

    with client_with_stream_overrides.stream("POST", "/api/v1/rag/search/stream", json=payload) as resp:
        assert resp.status_code == 200
        stream_events = [json.loads(raw) for raw in resp.iter_lines() if raw]

    assert stream_events[-1]["type"] == "complete"

    retrieve_kwargs = captured["retrieve_kwargs"]
    assert retrieve_kwargs is not None
    config = retrieve_kwargs.get("config")
    assert config.max_results == 7
    assert config.min_score == 0.12
    assert config.use_fts is True
    assert config.use_vector is True
    sources = retrieve_kwargs.get("sources")
    assert DataSource.MEDIA_DB in sources
    assert DataSource.NOTES in sources

    generation_config = captured["generation_config"]
    assert generation_config["provider"] == "test-provider"
    assert generation_config["model"] == "explicit-model"
    assert generation_config["max_tokens"] == 256
    assert generation_config["prompt_template"] == "concise"
    assert generation_config["streaming"] is True


def test_rag_streaming_generation_provider_override(
    monkeypatch: pytest.MonkeyPatch,
    client_with_stream_overrides: TestClient,
) -> None:
    import tldw_Server_API.app.api.v1.endpoints.rag_unified as rag_ep
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline
    from tldw_Server_API.tests.helpers.offline_network import block_live_network

    captured = {"generation_config": None}

    class StubRetriever:
        def __init__(self, *args, **kwargs):
            self.retrievers = {}

        async def retrieve(self, query, **kwargs):
            from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

            return [
                Document(
                    id="doc-1",
                    content="Context content",
                    metadata={"title": "Doc"},
                    source=DataSource.MEDIA_DB,
                    score=0.9,
                )
            ]

    async def fake_generate_streaming_response(context: Any, **kwargs: Any) -> Any:
        captured["generation_config"] = context.config.get("generation")

        async def _gen():
            yield "chunk"

        context.stream_generator = _gen()
        context.metadata = {"streaming": True}
        return context

    monkeypatch.setattr(unified_pipeline, "MultiDatabaseRetriever", StubRetriever)
    monkeypatch.setattr(rag_ep, "generate_streaming_response", fake_generate_streaming_response)

    payload = {
        "query": "Provider override parity",
        "search_mode": "hybrid",
        "sources": ["media_db"],
        "enable_generation": True,
        "generation_provider": "groq",
        "generation_model": "llama-3.3-70b-versatile",
    }

    with (
        block_live_network() as attempts,
        client_with_stream_overrides.stream("POST", "/api/v1/rag/search/stream", json=payload) as resp,
    ):
        assert resp.status_code == 200
        list(resp.iter_lines())

    assert attempts == []
    generation_config = captured["generation_config"]
    assert generation_config is not None
    assert generation_config["provider"] == "groq"
    assert generation_config["model"] == "llama-3.3-70b-versatile"


def test_rag_streaming_generation_uses_shared_resolved_payload(
    monkeypatch: pytest.MonkeyPatch,
    client_with_stream_overrides: TestClient,
) -> None:
    import tldw_Server_API.app.api.v1.endpoints.rag_unified as rag_ep
    from tldw_Server_API.app.core.RAG.rag_service.request_bundle import ResolvedRequestBundle
    from tldw_Server_API.app.core.RAG.rag_service.request_resolution import ResolvedRAGRequest
    from tldw_Server_API.app.core.RAG.rag_service.retrieval_plan import build_retrieval_plan

    captured = {"pipeline_kwargs": None, "generation_config": None}

    async def fake_unified_pipeline(**kwargs: Any) -> Any:
        from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

        captured["pipeline_kwargs"] = kwargs
        return rag_ep.UnifiedSearchResult(
            documents=[
                Document(
                    id="doc-1",
                    content="Resolved defaults context",
                    metadata={"title": "Doc"},
                    source=DataSource.MEDIA_DB,
                    score=0.8,
                )
            ],
            query=str(kwargs.get("query", "")),
            expanded_queries=[],
            metadata={},
            timings={},
            citations=[],
            feedback_id=None,
            generated_answer=None,
            cache_hit=False,
            errors=[],
            security_report=None,
            total_time=0.0,
        )

    async def fake_generate_streaming_response(context: Any, **kwargs: Any) -> Any:  # noqa: ARG001
        captured["generation_config"] = context.config.get("generation")

        async def _gen():
            yield "chunk"

        context.stream_generator = _gen()
        context.metadata = {"streaming": True}
        return context

    def _resolved_request_for_test(query: str) -> ResolvedRAGRequest:
        payload = {
            "query": query,
            "strategy": "standard",
            "sources": ["media_db"],
            "search_mode": "hybrid",
            "top_k": 4,
            "min_score": 0.25,
            "generation_prompt": "resolved-prompt",
            "max_generation_tokens": 777,
            "generation_model": "resolved-model",
            "generation_provider": "resolved-provider",
            "enable_generation": True,
            "index_namespace": "resolved-namespace",
            "user_id": "1",
            "feedback_user_id": "1",
        }
        return ResolvedRAGRequest(
            query=query,
            strategy="standard",
            payload=payload,
            index_namespace="resolved-namespace",
            rag_profile="fast",
            user_id="1",
            feedback_user_id="1",
        )

    def fake_build_standard_request_bundle(
        request: Any,
        *,
        current_user: Any,  # noqa: ARG001
        db_paths: dict[str, Any],
        media_db: Any,
        chacha_db: Any,
        prompts_db: Any = None,  # noqa: ARG001
    ) -> ResolvedRequestBundle:
        resolved_request = _resolved_request_for_test(request.query)
        retrieval_plan = build_retrieval_plan(resolved_request)
        pipeline_kwargs = rag_ep._build_unified_pipeline_kwargs(
            request=request,
            db_paths=db_paths,
            media_db=media_db,
            chacha_db=chacha_db,
            current_user=current_user,
            resolved_request=resolved_request,
            retrieval_plan=retrieval_plan,
        )
        return ResolvedRequestBundle(
            resolved_request=resolved_request,
            retrieval_plan=retrieval_plan,
            pipeline_kwargs=pipeline_kwargs,
        )

    monkeypatch.setattr(rag_ep, "_build_standard_request_bundle", fake_build_standard_request_bundle)
    monkeypatch.setattr("tldw_Server_API.app.core.RAG.rag_service.unified_pipeline.unified_rag_pipeline", fake_unified_pipeline)
    monkeypatch.setattr(rag_ep, "generate_streaming_response", fake_generate_streaming_response)

    payload = {
        "query": "Shared contract generation defaults",
        "enable_generation": True,
    }

    with client_with_stream_overrides.stream("POST", "/api/v1/rag/search/stream", json=payload) as resp:
        assert resp.status_code == 200
        list(resp.iter_lines())

    pipeline_kwargs = captured["pipeline_kwargs"]
    assert pipeline_kwargs is not None
    assert pipeline_kwargs["index_namespace"] == "resolved-namespace"
    assert pipeline_kwargs["top_k"] == 4
    assert pipeline_kwargs["min_score"] == 0.25
    assert pipeline_kwargs["resolved_request"].index_namespace == "resolved-namespace"
    assert pipeline_kwargs["retrieval_plan"].index_namespace == "resolved-namespace"
    assert pipeline_kwargs["retrieval_plan"].top_k == 4
    assert pipeline_kwargs["retrieval_plan"].min_score == 0.25

    generation_config = captured["generation_config"]
    assert generation_config is not None
    assert generation_config["provider"] == "resolved-provider"
    assert generation_config["model"] == "resolved-model"
    assert generation_config["max_tokens"] == 777
    assert generation_config["prompt_template"] == "resolved-prompt"


def _stream_on_recorded_providers(
    monkeypatch: pytest.MonkeyPatch,
    client: TestClient,
    payload: dict[str, Any],
    *,
    evidence: str | None = "Rowan directs the observatory.",
    tokens: tuple[str, ...] = ("The streamed answer.",),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream one retrieved document through the real pipeline and generator; record each provider call."""
    from tldw_Server_API.app.core.Chat import chat_service
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

    calls: list[dict[str, Any]] = []

    class OneDocumentRetriever:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.retrievers: dict[str, Any] = {}

        async def retrieve(self, query: str, **kwargs: Any) -> list[Document]:
            if evidence is None:
                raise RuntimeError("private retrieval failure")
            if not evidence:
                return []
            return [
                Document(
                    id="doc-1",
                    content=evidence,
                    metadata={"title": "Observatory"},
                    source=DataSource.MEDIA_DB,
                    score=0.9,
                )
            ]

    async def provider_call(**kwargs: Any) -> Any:
        calls.append(kwargs)
        if not kwargs.get("stream"):
            return {"choices": [{"message": {"content": "A discarded answer."}}]}

        async def chunks() -> Any:
            for token in tokens:
                yield {"choices": [{"delta": {"content": token}}]}

        return chunks()

    monkeypatch.setattr(unified_pipeline, "MultiDatabaseRetriever", OneDocumentRetriever)
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", provider_call)
    request = {"sources": ["media_db"], "enable_generation": True, "enable_cache": False, "enable_query_classification": False, **payload}
    with client.stream("POST", "/api/v1/rag/search/stream", json=request) as resp:
        assert resp.status_code == 200
        events = [json.loads(raw) for raw in resp.iter_lines() if raw]
    return events, calls


def test_rag_stream_makes_one_provider_call_the_streamed_answer(
    monkeypatch: pytest.MonkeyPatch,
    client_with_stream_overrides: TestClient,
) -> None:
    """The stream's retrieval step makes no answer call, so the one call is the streamed answer (TASK-15482)."""
    events, calls = _stream_on_recorded_providers(
        monkeypatch,
        client_with_stream_overrides,
        {"query": "Who directs the observatory?", "enable_suggestions": True},
    )

    assert [call["stream"] for call in calls] == [True]
    assert [event["text"] for event in events if event["type"] == "delta"] == ["The streamed answer."]
    assert events[-1]["type"] == "complete"


@pytest.mark.parametrize(
    "extra",
    [
        {"query": "Who dirrects the observatory?", "spell_check": True},
        {
            "query": "Who directs it?",
            "chat_history": [{"role": "user", "content": "Tell me about the observatory."}],
        },
    ],
    ids=["spell-correction", "chat-history-reformulation"],
)
def test_rag_stream_answers_the_effective_query(
    monkeypatch: pytest.MonkeyPatch,
    client_with_stream_overrides: TestClient,
    extra: dict[str, Any],
) -> None:
    """The streamed answer's prompt carries the corrected or reformulated query, not the raw one (TASK-15482)."""
    from tldw_Server_API.app.core.RAG.rag_service import query_classifier, unified_pipeline

    async def effective_query(*_args: Any, **_kwargs: Any) -> str:
        return "Who directs the observatory?"

    monkeypatch.setattr(unified_pipeline, "spell_check_query", effective_query)
    monkeypatch.setattr(query_classifier, "reformulate_query", effective_query)
    _events, calls = _stream_on_recorded_providers(monkeypatch, client_with_stream_overrides, extra)

    prompts = [call["messages"][-1]["content"] for call in calls if call["stream"]]
    assert len(prompts) == 1
    assert "Who directs the observatory?" in prompts[0]
    assert extra["query"] not in prompts[0]


@pytest.mark.parametrize(
    ("setting", "clarified"),
    [({}, True), ({"enable_pre_retrieval_clarification": False}, False)],
    ids=["unset-follows-generation", "turned-off"],
)
def test_rag_stream_keeps_its_pre_retrieval_clarification(
    monkeypatch: pytest.MonkeyPatch,
    client_with_stream_overrides: TestClient,
    setting: dict[str, Any],
    clarified: bool,
) -> None:
    """Unset, the clarification gate follows the request's generation switch; an explicit False wins (TASK-15482)."""
    events, calls = _stream_on_recorded_providers(
        monkeypatch,
        client_with_stream_overrides,
        {"query": "Who directs it?", **setting},
    )

    if clarified:
        assert [event["type"] for event in events] == ["clarification", "delta", "complete"]
        assert calls == []
    else:
        assert [call["stream"] for call in calls] == [True]


def test_rag_streaming_emits_research_progress_before_generation(
    monkeypatch: pytest.MonkeyPatch,
    client_with_stream_overrides: TestClient,
) -> None:
    import asyncio
    from types import SimpleNamespace

    import tldw_Server_API.app.api.v1.endpoints.rag_unified as rag_ep
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

    async def _fake_unified_pipeline(**kwargs: Any) -> Any:
        callback = kwargs.get("research_progress_callback")
        if callback:
            await callback(SimpleNamespace(event_type="research_reasoning", data={"step": 1, "text": "plan"}))
            await asyncio.sleep(0)
            await callback(SimpleNamespace(event_type="research_searching", data={"queries": ["rag updates"]}))
            await asyncio.sleep(0)
            await callback(SimpleNamespace(event_type="research_results", data={"count": 1}))
            await asyncio.sleep(0)
            await callback(SimpleNamespace(event_type="research_complete", data={"total_iterations": 1}))
        return rag_ep.UnifiedSearchResult(
            documents=[
                Document(
                    id="doc-live-1",
                    content="RAG streaming context",
                    metadata={"title": "Live doc"},
                    source=DataSource.MEDIA_DB,
                    score=0.91,
                )
            ],
            query=str(kwargs.get("query", "")),
            expanded_queries=[],
            metadata={},
            timings={},
            citations=[],
            feedback_id=None,
            generated_answer=None,
            cache_hit=False,
            errors=[],
            security_report=None,
            total_time=0.0,
        )

    async def _fake_generate_streaming_response(context: Any, **kwargs: Any) -> Any:
        async def _gen():
            yield "stream token"

        context.stream_generator = _gen()
        context.metadata = {"streaming": True}
        return context

    monkeypatch.setattr("tldw_Server_API.app.core.RAG.rag_service.unified_pipeline.unified_rag_pipeline", _fake_unified_pipeline)
    monkeypatch.setattr(rag_ep, "generate_streaming_response", _fake_generate_streaming_response)

    payload = {
        "query": "live research progress check",
        "enable_generation": True,
        "enable_research_progress": True,
    }

    events = []
    with client_with_stream_overrides.stream("POST", "/api/v1/rag/search/stream", json=payload) as resp:
        assert resp.status_code == 200
        for raw in resp.iter_lines():
            if not raw:
                continue
            import json as _json

            evt = _json.loads(raw)
            events.append(evt)
    types = [evt.get("type") for evt in events]
    assert "research_reasoning" in types
    assert "research_searching" in types
    assert "research_results" in types
    assert "research_complete" in types
    assert "contexts" in types
    assert "delta" in types
    assert types[-1] == "complete"
    assert events[-1] == {
        "schema_version": 1,
        "type": "complete",
        "code": "complete",
        "upstream_dispatched": True,
        "output_emitted": True,
        "allow_non_stream_fallback": False,
        "message": "Search completed.",
    }
    assert types.index("research_reasoning") < types.index("contexts")
    assert types.index("research_complete") < types.index("delta")


def test_rag_streaming_preserves_delta_and_claim_events(
    monkeypatch: pytest.MonkeyPatch,
    client_with_stream_overrides: TestClient,
) -> None:
    import tldw_Server_API.app.api.v1.endpoints.rag_unified as rag_ep
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

    async def _fake_unified_pipeline(**kwargs: Any) -> Any:
        return rag_ep.UnifiedSearchResult(
            documents=[
                Document(
                    id="doc-claims-1",
                    content="Claims context",
                    metadata={"title": "Claims doc"},
                    source=DataSource.MEDIA_DB,
                    score=0.88,
                )
            ],
            query=str(kwargs.get("query", "")),
            expanded_queries=[],
            metadata={},
            timings={},
            citations=[],
            feedback_id=None,
            generated_answer=None,
            cache_hit=False,
            errors=[],
            security_report=None,
            total_time=0.0,
        )

    async def _fake_generate_streaming_response(context: Any, **kwargs: Any) -> Any:
        context.metadata = {}

        async def _gen():
            context.metadata["claims_overlay"] = {"claim_count": 1, "supported": 1}
            yield "hello"
            context.metadata["claims_overlay"] = {"claim_count": 2, "supported": 2}
            yield " world"

        context.stream_generator = _gen()
        return context

    monkeypatch.setattr("tldw_Server_API.app.core.RAG.rag_service.unified_pipeline.unified_rag_pipeline", _fake_unified_pipeline)
    monkeypatch.setattr(rag_ep, "generate_streaming_response", _fake_generate_streaming_response)

    payload = {
        "query": "claims stream check",
        "enable_generation": True,
        "enable_claims": True,
    }

    events = []
    with client_with_stream_overrides.stream("POST", "/api/v1/rag/search/stream", json=payload) as resp:
        assert resp.status_code == 200
        for raw in resp.iter_lines():
            if not raw:
                continue
            import json as _json

            events.append(_json.loads(raw))

    delta_events = [evt for evt in events if evt.get("type") == "delta"]
    overlay_events = [evt for evt in events if evt.get("type") == "claims_overlay"]
    final_events = [evt for evt in events if evt.get("type") == "final_claims"]

    assert len(delta_events) == 2
    assert len(overlay_events) >= 2
    assert len(final_events) == 1
    assert final_events[0].get("claim_count") == 2
    assert events[-1]["type"] == "complete"
    assert events[-1]["output_emitted"] is True


def test_rag_streaming_emits_explicit_clean_empty_completion(
    monkeypatch: pytest.MonkeyPatch,
    client_with_stream_overrides: TestClient,
) -> None:
    import tldw_Server_API.app.api.v1.endpoints.rag_unified as rag_ep

    async def _fake_unified_pipeline(**kwargs: Any) -> Any:
        return rag_ep.UnifiedSearchResult(
            documents=[],
            query=str(kwargs.get("query", "")),
            expanded_queries=[],
            metadata={},
            timings={},
            citations=[],
            feedback_id=None,
            generated_answer=None,
            cache_hit=False,
            errors=[],
            security_report=None,
            total_time=0.0,
        )

    async def _fake_generate_streaming_response(context: Any, **kwargs: Any) -> Any:
        async def _gen():
            if False:
                yield ""

        context.stream_generator = _gen()
        context.metadata = {"streaming": True}
        return context

    monkeypatch.setattr("tldw_Server_API.app.core.RAG.rag_service.unified_pipeline.unified_rag_pipeline", _fake_unified_pipeline)
    monkeypatch.setattr(rag_ep, "generate_streaming_response", _fake_generate_streaming_response)

    events = []
    with client_with_stream_overrides.stream(
        "POST",
        "/api/v1/rag/search/stream",
        json={"query": "empty stream", "enable_generation": True},
    ) as resp:
        assert resp.status_code == 200
        events = [json.loads(raw) for raw in resp.iter_lines() if raw]

    assert events[-1] == {
        "schema_version": 1,
        "type": "complete",
        "code": "complete",
        "upstream_dispatched": True,
        "output_emitted": False,
        "allow_non_stream_fallback": False,
        "message": "Search completed.",
    }


def test_rag_streaming_partial_provider_error_is_terminal_and_sanitized(
    monkeypatch: pytest.MonkeyPatch,
    client_with_stream_overrides: TestClient,
) -> None:
    import tldw_Server_API.app.api.v1.endpoints.rag_unified as rag_ep
    from tldw_Server_API.app.core.Chat.Chat_Deps import ChatAuthenticationError

    sentinel = "sk-secret-must-not-cross-stream-boundary"

    async def _fake_unified_pipeline(**kwargs: Any) -> Any:
        return rag_ep.UnifiedSearchResult(
            documents=[],
            query=str(kwargs.get("query", "")),
            expanded_queries=[],
            metadata={},
            timings={},
            citations=[],
            feedback_id=None,
            generated_answer=None,
            cache_hit=False,
            errors=[],
            security_report=None,
            total_time=0.0,
        )

    async def _fake_generate_streaming_response(context: Any, **kwargs: Any) -> Any:
        async def _gen():
            yield "partial"
            raise ChatAuthenticationError(sentinel, provider="openai")

        context.stream_generator = _gen()
        context.metadata = {"streaming": True}
        return context

    monkeypatch.setattr("tldw_Server_API.app.core.RAG.rag_service.unified_pipeline.unified_rag_pipeline", _fake_unified_pipeline)
    monkeypatch.setattr(rag_ep, "generate_streaming_response", _fake_generate_streaming_response)

    with client_with_stream_overrides.stream(
        "POST",
        "/api/v1/rag/search/stream",
        json={"query": "partial failure", "enable_generation": True},
    ) as resp:
        assert resp.status_code == 200
        raw_events = [raw for raw in resp.iter_lines() if raw]
        events = [json.loads(raw) for raw in raw_events]

    assert events[-1] == {
        "schema_version": 1,
        "type": "error",
        "code": "provider_authentication_failed",
        "status_code": 502,
        "upstream_dispatched": True,
        "output_emitted": True,
        "allow_non_stream_fallback": False,
        "message": "The selected provider credentials could not be authenticated.",
    }
    assert sentinel not in "".join(raw_events)


def test_rag_streaming_profile_defaults_affect_generation_config(
    monkeypatch: pytest.MonkeyPatch,
    client_with_stream_overrides: TestClient,
) -> None:
    import tldw_Server_API.app.api.v1.endpoints.rag_unified as rag_ep
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline

    captured = {"generation_config": None}

    class StubRetriever:
        def __init__(self, *args, **kwargs):
            self.retrievers = {}

        async def retrieve(self, query, **kwargs):
            from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

            return [
                Document(
                    id="doc-1",
                    content="Context content",
                    metadata={"title": "Doc"},
                    source=DataSource.MEDIA_DB,
                    score=0.9,
                )
            ]

    async def fake_generate_streaming_response(context: Any, **kwargs: Any) -> Any:
        captured["generation_config"] = context.config.get("generation")

        async def _gen():
            yield "chunk"

        context.stream_generator = _gen()
        context.metadata = {"streaming": True}
        return context

    monkeypatch.setattr(unified_pipeline, "MultiDatabaseRetriever", StubRetriever)
    monkeypatch.setattr(rag_ep, "generate_streaming_response", fake_generate_streaming_response)

    payload = {
        "query": "Profile streaming parity",
        "search_mode": "hybrid",
        "sources": ["media_db"],
        "enable_generation": True,
        "generation_model": "explicit-model",
        "rag_profile": "balanced",
    }

    with client_with_stream_overrides.stream("POST", "/api/v1/rag/search/stream", json=payload) as resp:
        assert resp.status_code == 200
        list(resp.iter_lines())

    generation_config = captured["generation_config"]
    assert generation_config is not None
    assert generation_config["max_tokens"] == 1000
    assert generation_config["prompt_template"] == "multi_hop_compact"


def test_rag_streaming_profile_fast_applies_instruction_prompt(
    monkeypatch: pytest.MonkeyPatch,
    client_with_stream_overrides: TestClient,
) -> None:
    import tldw_Server_API.app.api.v1.endpoints.rag_unified as rag_ep
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline

    captured = {"generation_config": None}

    class StubRetriever:
        def __init__(self, *args, **kwargs):
            self.retrievers = {}

        async def retrieve(self, query, **kwargs):
            from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

            return [
                Document(
                    id="doc-1",
                    content="Context content",
                    metadata={"title": "Doc"},
                    source=DataSource.MEDIA_DB,
                    score=0.9,
                )
            ]

    async def fake_generate_streaming_response(context: Any, **kwargs: Any) -> Any:
        captured["generation_config"] = context.config.get("generation")

        async def _gen():
            yield "chunk"

        context.stream_generator = _gen()
        context.metadata = {"streaming": True}
        return context

    monkeypatch.setattr(unified_pipeline, "MultiDatabaseRetriever", StubRetriever)
    monkeypatch.setattr(rag_ep, "generate_streaming_response", fake_generate_streaming_response)

    payload = {
        "query": "Fast profile streaming parity",
        "search_mode": "hybrid",
        "sources": ["media_db"],
        "enable_generation": True,
        "rag_profile": "fast",
    }

    with client_with_stream_overrides.stream("POST", "/api/v1/rag/search/stream", json=payload) as resp:
        assert resp.status_code == 200
        list(resp.iter_lines())

    generation_config = captured["generation_config"]
    assert generation_config is not None
    assert generation_config["max_tokens"] == 440
    assert generation_config["prompt_template"] == "instruction_tuned"


def test_rag_streaming_agentic_path_uses_profile_resolved_defaults(
    monkeypatch: pytest.MonkeyPatch,
    client_with_stream_overrides: TestClient,
) -> None:
    from types import SimpleNamespace

    import tldw_Server_API.app.api.v1.endpoints.rag_unified as rag_ep
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

    captured: dict[str, Any] = {"agentic_kwargs": None}

    async def fake_agentic_rag_pipeline(**kwargs: Any) -> Any:
        captured["agentic_kwargs"] = kwargs
        return SimpleNamespace(
            documents=[
                Document(
                    id="agentic-doc-1",
                    content="Agentic context",
                    metadata={"title": "Agentic"},
                    source=DataSource.MEDIA_DB,
                    score=0.95,
                )
            ],
            metadata={"agentic_metrics": {"steps": 1}, "provenance": []},
        )

    async def fake_generate_streaming_response(context: Any, **kwargs: Any) -> Any:
        async def _gen():
            yield "chunk"

        context.stream_generator = _gen()
        context.metadata = {"streaming": True}
        return context

    monkeypatch.setattr("tldw_Server_API.app.core.RAG.rag_service.agentic_chunker.agentic_rag_pipeline", fake_agentic_rag_pipeline)
    monkeypatch.setattr(rag_ep, "generate_streaming_response", fake_generate_streaming_response)

    payload = {
        "query": "Agentic profile defaults parity",
        "strategy": "agentic",
        "rag_profile": "fast",
        "enable_generation": True,
    }

    with client_with_stream_overrides.stream("POST", "/api/v1/rag/search/stream", json=payload) as resp:
        assert resp.status_code == 200
        list(resp.iter_lines())

    agentic_kwargs = captured["agentic_kwargs"]
    assert agentic_kwargs is not None
    assert agentic_kwargs["top_k"] == 6


def test_rag_streaming_agentic_path_uses_bundle_contracts_without_re_resolving(
    monkeypatch: pytest.MonkeyPatch,
    client_with_stream_overrides: TestClient,
) -> None:
    from types import SimpleNamespace

    import tldw_Server_API.app.api.v1.endpoints.rag_unified as rag_ep
    from tldw_Server_API.app.core.RAG.rag_service.request_bundle import ResolvedRequestBundle
    from tldw_Server_API.app.core.RAG.rag_service.request_resolution import ResolvedRAGRequest
    from tldw_Server_API.app.core.RAG.rag_service.retrieval_plan import RetrievalPlan
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

    canonical_resolved = ResolvedRAGRequest(
        query="bundle agentic query",
        strategy="agentic",
        payload={
            "query": "bundle agentic query",
            "strategy": "agentic",
            "sources": ["notes"],
            "search_mode": "vector",
            "top_k": 5,
            "min_score": 0.17,
            "debug_mode": True,
            "index_namespace": "bundle-tenant",
            "user_id": "1",
            "feedback_user_id": "1",
        },
        index_namespace="bundle-tenant",
        rag_profile="balanced",
        user_id="1",
        feedback_user_id="1",
    )
    canonical_plan = RetrievalPlan(
        query="bundle agentic query",
        sources=("notes",),
        search_mode="vector",
        top_k=5,
        min_score=0.17,
        index_namespace="bundle-tenant",
    )
    bundle = ResolvedRequestBundle(
        resolved_request=canonical_resolved,
        retrieval_plan=canonical_plan,
        pipeline_kwargs={
            "query": canonical_resolved.query,
            "sources": list(canonical_plan.sources),
            "search_mode": canonical_plan.search_mode,
            "top_k": canonical_plan.top_k,
            "min_score": canonical_plan.min_score,
            "index_namespace": canonical_plan.index_namespace,
            "media_db_path": "stub_media.db",
            "notes_db_path": "stub_chacha.db",
            "character_db_path": "stub_chacha.db",
            "kanban_db_path": None,
            "enable_generation": True,
            "resolved_request": canonical_resolved,
            "retrieval_plan": canonical_plan,
            "user_id": "1",
            "feedback_user_id": "1",
        },
    )

    captured: dict[str, Any] = {
        "agentic_kwargs": None,
        "context_builder_calls": 0,
    }

    def fake_build_standard_request_bundle(*args: Any, **kwargs: Any) -> ResolvedRequestBundle:  # noqa: ARG001
        return bundle

    def fake_build_agentic_execution_context(*, resolved_request, retrieval_plan, payload_override=None):  # noqa: ANN001
        captured["context_builder_calls"] = int(captured["context_builder_calls"]) + 1
        captured["context_builder_resolved_request"] = resolved_request
        captured["context_builder_retrieval_plan"] = retrieval_plan
        payload = dict(payload_override or resolved_request.payload)
        payload["agentic_enable_tools"] = True
        payload["agentic_max_tool_calls"] = 9
        payload["agentic_coverage_target"] = 0.88
        return (
            payload,
            rag_ep.AgenticConfig(
                top_k_docs=3,
                enable_tools=True,
                max_tool_calls=9,
                coverage_target=0.88,
            ),
        )

    async def fake_unified_rag_pipeline(**kwargs: Any) -> Any:  # noqa: ARG001
        return rag_ep.UnifiedSearchResult(
            documents=[
                Document(
                    id="doc-prefetch-1",
                    content="prefetched",
                    metadata={"title": "Prefetch"},
                    source=DataSource.NOTES,
                    score=0.9,
                )
            ],
            query=canonical_resolved.query,
            expanded_queries=[],
            metadata={},
            timings={},
            citations=[],
            feedback_id=None,
            generated_answer=None,
            cache_hit=False,
            errors=[],
            security_report=None,
            total_time=0.0,
        )

    async def fake_agentic_rag_pipeline(**kwargs: Any) -> Any:
        captured["agentic_kwargs"] = kwargs
        return SimpleNamespace(
            documents=[
                Document(
                    id="agentic-doc",
                    content="agentic",
                    metadata={"title": "Agentic"},
                    source=DataSource.NOTES,
                    score=0.95,
                )
            ],
            metadata={"agentic_metrics": {"steps": 1}, "provenance": []},
        )

    async def fake_generate_streaming_response(context: Any, **kwargs: Any) -> Any:  # noqa: ARG001
        async def _gen():
            yield "chunk"

        context.stream_generator = _gen()
        context.metadata = {"streaming": True}
        return context

    monkeypatch.setattr(rag_ep, "_build_standard_request_bundle", fake_build_standard_request_bundle)
    monkeypatch.setattr(rag_ep, "build_agentic_execution_context", fake_build_agentic_execution_context)
    monkeypatch.setattr("tldw_Server_API.app.core.RAG.rag_service.unified_pipeline.unified_rag_pipeline", fake_unified_rag_pipeline)
    monkeypatch.setattr("tldw_Server_API.app.core.RAG.rag_service.agentic_chunker.agentic_rag_pipeline", fake_agentic_rag_pipeline)
    monkeypatch.setattr(rag_ep, "generate_streaming_response", fake_generate_streaming_response)

    payload = {
        "query": "stream via bundle",
        "strategy": "agentic",
        "enable_generation": True,
    }

    with client_with_stream_overrides.stream("POST", "/api/v1/rag/search/stream", json=payload) as resp:
        assert resp.status_code == 200
        list(resp.iter_lines())

    assert captured["context_builder_calls"] == 1
    agentic_kwargs = captured["agentic_kwargs"]
    assert agentic_kwargs is not None
    assert captured["context_builder_resolved_request"] is canonical_resolved
    assert captured["context_builder_retrieval_plan"] is canonical_plan
    assert agentic_kwargs["resolved_request"] is canonical_resolved
    assert agentic_kwargs["retrieval_plan"] is canonical_plan
    assert agentic_kwargs["query"] == "bundle agentic query"
    assert agentic_kwargs["sources"] == ["notes"]
    assert agentic_kwargs["search_mode"] == "vector"
    assert agentic_kwargs["top_k"] == 5
    assert agentic_kwargs["min_score"] == 0.17
    assert agentic_kwargs["index_namespace"] == "bundle-tenant"
    assert agentic_kwargs["agentic"].enable_tools is True
    assert agentic_kwargs["agentic"].max_tool_calls == 9
    assert agentic_kwargs["agentic"].coverage_target == 0.88


def test_rag_search_stream_refuses_an_over_quota_user_with_a_real_402(
    monkeypatch: pytest.MonkeyPatch,
    client_with_stream_overrides: TestClient,
) -> None:
    """The quota check runs before the streaming response starts, so the client gets a real 402."""
    import tldw_Server_API.app.api.v1.endpoints.rag_unified as rag_ep
    from tldw_Server_API.tests.helpers.llm_quota import assert_llm_quota_402, refuse_llm_work

    calls: list[dict[str, Any]] = []

    async def recording_generate_streaming_response(context: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return context

    monkeypatch.setattr(rag_ep, "generate_streaming_response", recording_generate_streaming_response)
    refuse_llm_work(monkeypatch)

    resp = client_with_stream_overrides.post("/api/v1/rag/search/stream", json={"query": "q", "enable_generation": True})

    assert_llm_quota_402(resp)
    assert calls == []


@pytest.mark.parametrize(
    ("profile", "admitted"),
    [("accuracy", False), ("fast", True), ("balanced", True)],
    ids=["accuracy", "fast", "balanced"],
)
def test_rag_search_stream_names_the_providers_of_the_resolved_request(
    monkeypatch: pytest.MonkeyPatch,
    client_with_stream_overrides: TestClient,
    profile: str,
    admitted: bool,
) -> None:
    """A profile that turns on another LLM stage keeps the 402 on the stream, as on search (TASK-13956)."""
    from fastapi import HTTPException

    import tldw_Server_API.app.api.v1.endpoints.rag_unified as rag_ep
    from tldw_Server_API.app.core.Provider_Credentials import own_key as own_key_module
    from tldw_Server_API.app.core.Usage.llm_call_context import current_llm_call_context
    from tldw_Server_API.tests.helpers.llm_quota import assert_llm_quota_402, refuse_llm_work

    asked: list[str] = []
    marked: list[bool] = []

    async def own_key(_uid: object, provider: str) -> bool:
        """The user has their own OpenAI key (the boundary is under test)."""
        asked.append(provider)
        return provider == "openai"

    def past_the_check(*_args: Any, **_kwargs: Any) -> Any:
        """The stream's next step after the quota check: stop an admitted request before any work."""
        marked.append(current_llm_call_context().prechecked)
        raise HTTPException(status_code=418, detail="the quota check let the request through")

    monkeypatch.setattr(own_key_module, "users_own_key_serves", own_key)
    monkeypatch.setattr(rag_ep, "_apply_media_collection_scope", past_the_check)
    refuse_llm_work(monkeypatch)

    resp = client_with_stream_overrides.post(
        "/api/v1/rag/search/stream",
        json={"query": "q", "enable_generation": True, "generation_provider": "openai", "rag_profile": profile},
    )

    if admitted:
        assert resp.status_code == 418, resp.text
        assert marked == [False]
        assert asked == ["openai"]
    else:
        assert_llm_quota_402(resp)
        assert marked == []
        assert asked == []


def _install_cloud_claims_stream_harness(
    monkeypatch: pytest.MonkeyPatch,
    *,
    docs: list[Any],
    answer_stream: Any,
    chat_handler: Any,
    settings_overrides: dict[str, Any],
    on_resolve: Any = None,
    on_mark_used: Any = None,
    on_close: Any = None,
    on_usage: Any = None,
    disable_local_nli: bool = False,
    final_overlay_grace: float | None = None,
) -> Any:
    """Wire a streaming RAG request to a real ProviderCredentialRuntime and instrumented provider."""
    from tldw_Server_API.app.core import config
    from tldw_Server_API.app.core.AuthNZ.byok_runtime import ByokResolutionStatus, ResolvedByokCredentials
    from tldw_Server_API.app.core.Chat import chat_service
    from tldw_Server_API.app.core.Claims_Extraction import claims_engine
    from tldw_Server_API.app.core.LLM_Calls import usage_accounting
    from tldw_Server_API.app.core.Provider_Credentials import provider_credential_runtime
    from tldw_Server_API.app.core.RAG.rag_service import generation, stream_claims, unified_pipeline

    async def retrieve(**kwargs: Any) -> Any:
        return unified_pipeline.UnifiedSearchResult(documents=docs, query=kwargs["query"], metadata={})

    async def resolver(provider: str, **kwargs: Any) -> ResolvedByokCredentials:
        if on_resolve is not None:
            on_resolve(provider, kwargs)
        return ResolvedByokCredentials(
            provider=provider,
            api_key="test-claims-key",
            app_config={},
            credential_fields={},
            source="user",
            allowlisted=True,
            status=ByokResolutionStatus.RESOLVED,
            auth_source="api_key",
        )

    class Runtime(_RealProviderCredentialRuntime):
        async def mark_used(self, handle: Any) -> None:
            if on_mark_used is not None:
                on_mark_used(handle)

        async def close(self) -> None:
            if on_close is not None:
                on_close()
            await super().close()

    class Provider:
        name = "openai"

        def chat(self, request: dict[str, Any]) -> dict[str, Any]:
            return chat_handler(**request)

    usage_accounting.instrument_provider_class(Provider)
    provider = Provider()
    runtime = Runtime(user_id=1, team_ids=[], org_ids=[], trusted_base_url_override=False, resolver=resolver)

    monkeypatch.setattr(provider_credential_runtime, "ProviderCredentialRuntime", lambda *_args, **_kwargs: runtime)
    monkeypatch.setattr(unified_pipeline, "unified_rag_pipeline", retrieve)
    monkeypatch.setattr(generation, "create_generator", lambda _: answer_stream)
    monkeypatch.setattr(claims_engine, "should_throttle_claims_provider", lambda **_: (False, None))
    if disable_local_nli:
        monkeypatch.setattr(claims_engine, "_claims_local_nli_enabled", lambda: False)
    if final_overlay_grace is not None:
        monkeypatch.setattr(stream_claims, "FINAL_OVERLAY_GRACE", final_overlay_grace)
    for name, value in settings_overrides.items():
        monkeypatch.setitem(config.settings, name, value)
    monkeypatch.setattr(chat_service, "perform_chat_api_call", lambda **kwargs: provider.chat(kwargs))
    if on_usage is not None:
        monkeypatch.setattr(usage_accounting, "_submit_record", on_usage)

    def update_settings(updates: dict[str, Any]) -> None:
        for key, val in updates.items():
            monkeypatch.setitem(config.settings, key, val)

    return update_settings


def _install_local_claims_stream_harness(
    monkeypatch: pytest.MonkeyPatch,
    *,
    docs: list[Any],
    pieces: list[str],
) -> tuple[Any, Any]:
    """Wire a streaming RAG request with an unavailable cloud runtime and a local NLI verifier."""
    from unittest.mock import AsyncMock, Mock

    from tldw_Server_API.app.core.Claims_Extraction import claims_engine
    from tldw_Server_API.app.core.Provider_Credentials import provider_credential_runtime
    from tldw_Server_API.app.core.RAG.rag_service import generation, unified_pipeline

    runtime = Mock()
    runtime.resolve = AsyncMock(side_effect=RuntimeError("claims cloud provider disabled"))
    runtime.close = AsyncMock()
    runtime.mark_used = AsyncMock()
    local_nli = Mock(return_value=[[{"label": "entailment", "score": 0.99}]])

    async def retrieve(**kwargs: Any) -> Any:
        return unified_pipeline.UnifiedSearchResult(documents=docs, query=kwargs["query"])

    class Answers:
        async def generate_stream(self, *_args: Any, **_kwargs: Any) -> Any:
            for piece in pieces:
                yield piece

    monkeypatch.setattr(provider_credential_runtime, "ProviderCredentialRuntime", lambda *_args, **_kwargs: runtime)
    monkeypatch.setattr(unified_pipeline, "unified_rag_pipeline", retrieve)
    monkeypatch.setattr(generation, "create_generator", lambda _: Answers())
    monkeypatch.setattr(claims_engine.HybridClaimVerifier, "_get_nli", AsyncMock(return_value=local_nli))
    return runtime, local_nli


@pytest.mark.parametrize("judge", ["refuted", "malformed", "timeout", "disabled", "aps_budget", "reload"])
def test_streamed_claims_use_scoped_provider_and_actual_judgment(
    monkeypatch,
    client_with_stream_overrides,
    judge,
):
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document
    from tldw_Server_API.app.core.Usage.llm_call_context import current_llm_user_id

    statement = "The observations came from the northern hemisphere."
    pieces = [statement + " ", "The same observation appeared in the report. " * 5, "終。"]
    calls, usage, resolved, marked = [], [], [], []
    docs = [Document(id="north", content=statement, source=DataSource.MEDIA_DB, score=0.99, metadata={})]

    class Answers:
        async def generate_stream(self, *_args, **_kwargs):
            for piece in pieces:
                yield piece

    update_settings: Any = None

    def chat(**kwargs):
        calls.append((kwargs, current_llm_user_id()))
        if len(calls) == 1:
            if judge == "reload":
                update_settings({"CLAIMS_LLM_PROVIDER": "anthropic", "CLAIMS_LLM_MODEL": "new-model"})
            text = json.dumps({"claims": [{"text": statement}]})
        elif judge == "timeout":
            raise TimeoutError("private-upstream-diagnostic")
        elif judge == "malformed":
            text = '{"claims":[]}'
        else:
            text = json.dumps({"label": "refuted", "confidence": 0.99, "rationale": "Contrary observation"})
        return {"choices": [{"message": {"content": text}}]}

    update_settings = _install_cloud_claims_stream_harness(
        monkeypatch,
        docs=docs,
        answer_stream=Answers(),
        chat_handler=chat,
        settings_overrides={
            "CLAIMS_LLM_PROVIDER": "openai",
            "CLAIMS_LLM_MODEL": "judge-model",
            "CLAIMS_JOB_BUDGET_ENABLED": True,
            "CLAIMS_JOB_MAX_TOKENS": 1 if judge == "aps_budget" else 10000,
        },
        on_resolve=lambda provider, kwargs: resolved.append((provider, kwargs["user_id"])),
        on_mark_used=marked.append,
        on_usage=lambda _provider, plan, _request, **_kwargs: usage.append((plan.user_id, plan.credential_source)),
        disable_local_nli=True,
    )
    response = client_with_stream_overrides.post(
        "/api/v1/rag/search/stream",
        json={
            "query": "Observations?",
            "enable_generation": True,
            "enable_claims": judge != "disabled",
            "generation_provider": "anthropic",
            "generation_model": "answer-model",
            "claim_extractor": "aps" if judge == "aps_budget" else "claimify",
            "claim_verifier": "llm",
            "claims_max": 1,
            "claims_conf_threshold": 0.95,
        },
    )
    assert response.status_code == 200  # nosec B101 - pytest assertion
    events = [json.loads(s) for s in response.text.splitlines()]
    assert [e["text"] for e in events if e["type"] == "delta"] == pieces  # nosec B101 - pytest assertion
    assert events[-1]["type"] == "complete"  # nosec B101 - pytest assertion
    overlays = [e for e in events if e["type"] in {"claims_overlay", "final_claims"}]
    if judge == "disabled":
        assert not (calls or resolved or marked or overlays)  # nosec B101 - pytest assertion
        return
    if judge == "aps_budget":
        assert not (resolved or calls or usage or marked)  # nosec B101 - pytest assertion
        assert overlays[-1]["failure_code"] == "claims_budget_exhausted"  # nosec B101 - pytest assertion
        assert overlays[-1]["summary"]["budget"]["exhausted"] is True  # nosec B101 - pytest assertion
        return
    assert resolved == [("openai", 1)]  # nosec B101 - pytest assertion
    assert len(calls) == 2  # nosec B101 - pytest assertion
    assert all(  # nosec B101 - pytest assertion
        k["api_endpoint"] == "openai"
        and k["model"] == "judge-model"
        and k["api_key"] == "test-claims-key"
        and k["credentials_resolved"]
        and k["llm_surface"] == "rag.auxiliary"
        and uid == 1
        for k, uid in calls
    )
    assert all(k["_provider_call_credentials"] is marked[0] for k, _ in calls)  # nosec B101 - pytest assertion
    assert usage == [(1, "user")] * (1 if judge == "timeout" else 2)  # nosec B101 - pytest assertion
    assert [e["type"] for e in overlays][-2:] == ["claims_overlay", "final_claims"]  # nosec B101 - pytest assertion
    result = overlays[-1]
    assert result["summary"]["budget"]["used_tokens"] > 0  # nosec B101 - pytest assertion
    assert result["claims"][0]["status"] == ("refuted" if judge in {"refuted", "reload"} else "unverified")  # nosec B101 - pytest assertion
    if judge == "timeout":
        assert result["failure_code"] == "claims_unavailable"  # nosec B101 - pytest assertion
    assert result["claims"][0]["text"] == statement  # nosec B101 - pytest assertion
    assert "verifications" not in result and "private-upstream-diagnostic" not in response.text  # nosec B101 - pytest assertion


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", ["eof", "disconnect", "late_failure"])
async def test_slow_claims_worker_releases_credentials_after_the_last_answer_delta(monkeypatch, finish):
    import asyncio
    import threading
    from types import SimpleNamespace

    from starlette.requests import Request

    import tldw_Server_API.app.api.v1.endpoints.rag_unified as rag_ep
    from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import SYNC_ADAPTER_CALL_POOL
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

    loop = asyncio.get_running_loop()
    judge_started = asyncio.Event()
    release_judge = threading.Event()
    lifecycle, usage = [], []
    text = "The observatory is north of the river."
    answer = [text + " " + "The report confirms the measurements. " * 6, "another delta"]
    initial_capacity = SYNC_ADAPTER_CALL_POOL.active_count
    docs = [Document(id="d1", content=text, metadata={}, source=DataSource.MEDIA_DB, score=0.99)]

    class Answers:
        async def generate_stream(self, *_args, **_kwargs):
            try:
                yield answer[0]
                await asyncio.wait_for(judge_started.wait(), 5)
                yield answer[1]
            finally:
                lifecycle.append("answer_closed")

    def chat(**_request):
        if "extract" not in lifecycle:
            lifecycle.append("extract")
            reply = {"claims": [{"text": text}]}
        else:
            lifecycle.append("judge")
            loop.call_soon_threadsafe(judge_started.set)
            if not release_judge.wait(8):
                raise RuntimeError("test judge did not receive release")
            lifecycle.append("judge_returned")
            if finish == "late_failure":
                raise RuntimeError("private late provider error")
            reply = {"label": "refuted", "confidence": 0.99}
        return {
            "choices": [{"message": {"content": json.dumps(reply)}}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 6},
        }

    _install_cloud_claims_stream_harness(
        monkeypatch,
        docs=docs,
        answer_stream=Answers(),
        chat_handler=chat,
        settings_overrides={"CLAIMS_LLM_PROVIDER": "openai", "CLAIMS_LLM_MODEL": "judge-model"},
        on_mark_used=lambda _handle: lifecycle.append("marked"),
        on_close=lambda: lifecycle.append("runtime_closed"),
        on_usage=lambda _p, plan, _req, **kw: usage.append((plan.user_id, plan.credential_source, kw["completion_tokens"])),
        final_overlay_grace=0.02,
    )
    request = Request({"type": "http", "method": "POST", "path": "/api/v1/rag/search/stream", "headers": []})
    response = await rag_ep.unified_search_stream_endpoint(
        request,
        rag_ep.UnifiedRAGRequest(
            query="Where?",
            enable_generation=True,
            enable_claims=True,
            claim_extractor="claimify",
            claim_verifier="llm",
            claims_max=1,
        ),
        User(id=1, username="tester", is_active=True),
        SimpleNamespace(db_path="media"),
        SimpleNamespace(db_path="notes"),
        None,
        None,
    )
    lines = response.body_iterator
    events = []
    try:
        while not events or (events[-1]["type"], events[-1].get("text")) != ("delta", answer[1]):
            events.append(json.loads(await asyncio.wait_for(lines.__anext__(), 6)))
        assert judge_started.is_set() and "judge_returned" not in lifecycle  # nosec B101 - pytest assertion
        assert SYNC_ADAPTER_CALL_POOL.active_count > initial_capacity  # nosec B101 - pytest assertion
        if finish != "disconnect":
            while events[-1]["type"] != "complete":
                events.append(json.loads(await asyncio.wait_for(lines.__anext__(), 1)))
            assert events[-2]["type"] == "final_claims" and events[-2]["failure_code"] == "claims_timeout"  # nosec B101 - pytest assertion
        cleanup = asyncio.create_task(lines.aclose())
        await asyncio.sleep(0.05)
        assert "answer_closed" in lifecycle and "runtime_closed" not in lifecycle and not cleanup.done()  # nosec B101 - pytest assertion
    finally:
        release_judge.set()
        if "cleanup" in locals():
            await asyncio.wait_for(cleanup, 3)
        else:
            await lines.aclose()
    assert [event["text"] for event in events if event["type"] == "delta"] == answer  # nosec B101 - pytest assertion
    assert lifecycle.count("judge") == lifecycle.count("extract") == lifecycle.count("marked") == 1  # nosec B101 - pytest assertion
    assert lifecycle[-1] == "runtime_closed" and lifecycle.index("judge_returned") < lifecycle.index("marked")  # nosec B101 - pytest assertion
    assert usage == [(1, "user", 6)] * (1 if finish == "late_failure" else 2)  # nosec B101 - pytest assertion
    assert "private late provider error" not in json.dumps(events)  # nosec B101 - pytest assertion
    assert SYNC_ADAPTER_CALL_POOL.active_count == initial_capacity  # nosec B101 - pytest assertion


def test_stream_local_claims_ignore_unavailable_cloud_credentials(monkeypatch, client_with_stream_overrides):
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

    # Automatic extraction for this no-space language uses the real sentence heuristic.
    claim = "天文台位于北部并持续观测星空。"
    pieces = [(claim * 16) + ". ", "结束。"]
    docs = [Document(id="d", content=claim, metadata={}, source=DataSource.MEDIA_DB, score=0.99)]
    runtime, local_nli = _install_local_claims_stream_harness(monkeypatch, docs=docs, pieces=pieces)
    response = client_with_stream_overrides.post(
        "/api/v1/rag/search/stream",
        json={
            "query": "在哪里？",
            "enable_generation": True,
            "enable_claims": True,
            "claim_extractor": "auto",
            "claim_verifier": "nli",
            "claims_max": 1,
        },
    )
    events = [json.loads(line) for line in response.text.splitlines()]
    assert [event["text"] for event in events if event["type"] == "delta"] == pieces  # nosec B101
    assert [event["type"] for event in events[-3:]] == ["claims_overlay", "final_claims", "complete"]  # nosec B101
    assert events[-2]["claims"][0]["status"] == "verified"  # nosec B101
    local_nli.assert_called_once()
    runtime.resolve.assert_not_awaited()
    runtime.mark_used.assert_not_awaited()
    runtime.close.assert_awaited_once()


@pytest.mark.parametrize("flag", ["strict_extractive", "require_hard_citations"])
@pytest.mark.parametrize("evidence", [None, "", "   "])
def test_grounded_stream_requires_evidence(
    monkeypatch: pytest.MonkeyPatch, client_with_stream_overrides: TestClient, flag: str, evidence: str | None
) -> None:
    events, calls = _stream_on_recorded_providers(
        monkeypatch,
        client_with_stream_overrides,
        {"query": "Who directs the observatory?", flag: True},
        evidence=evidence,
    )
    assert calls == []
    assert not any(event["type"] == "delta" for event in events)
    assert is_valid_rag_terminal_event(events[-1]) and not events[-1]["output_emitted"]
    assert not may_replay_non_stream(events[-1])


@pytest.mark.parametrize("hard", [True, False])
def test_grounded_stream_uses_extracted_sentences_without_provider(
    monkeypatch: pytest.MonkeyPatch, client_with_stream_overrides: TestClient, hard: bool
) -> None:
    events, calls = _stream_on_recorded_providers(
        monkeypatch,
        client_with_stream_overrides,
        {"query": "Who directs the observatory?", "strict_extractive": True, "require_hard_citations": hard},
        evidence="An introduction. Rowan directs the observatory.",
    )
    assert not calls
    assert [e["text"] for e in events if e["type"] == "delta"] == ["Rowan directs the observatory."]
    assert events[-1]["output_emitted"]


@pytest.mark.parametrize("suffix", ["", " Invented fact."])
def test_grounded_stream_checks_complete_answer_before_emitting(
    monkeypatch: pytest.MonkeyPatch, client_with_stream_overrides: TestClient, suffix: str
) -> None:
    events, calls = _stream_on_recorded_providers(
        monkeypatch,
        client_with_stream_overrides,
        {"query": "Who directs the observatory?", "require_hard_citations": True},
        tokens=("Rowan directs ", "the observatory." + suffix),
    )
    assert len(calls) == 1
    assert [e["text"] for e in events if e["type"] == "delta"] == (
        [] if suffix else ["Rowan directs the observatory."]
    )
    assert is_valid_rag_terminal_event(events[-1])
    citations = [event for event in events if event["type"] == "hard_citations"]
    if suffix:
        assert not citations and events[-1]["code"] == "insufficient_evidence"
    else:
        assert citations[0]["coverage"] == 1.0
        assert citations[0]["sentences"][0]["citations"][0]["doc_id"] == "doc-1"
    assert events[-1]["output_emitted"] is (not suffix)
    assert not may_replay_non_stream(events[-1])
