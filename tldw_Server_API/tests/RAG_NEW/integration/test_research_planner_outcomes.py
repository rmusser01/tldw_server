"""Research planner outcomes through its action registry and the RAG pipeline."""

import json

import pytest

from tldw_Server_API.app.core.Chat import chat_service
from tldw_Server_API.app.core.RAG.rag_service import research_agent as ra
from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up
from tldw_Server_API.app.core.RAG.rag_service.query_classifier import QueryClassification
from tldw_Server_API.app.core.Web_Scraping import WebSearch_APIs as web

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


def action(name, **params):
    return json.dumps({"action": name, "params": params})


@pytest.mark.parametrize(
    ("decisions", "reason", "completed", "steps"),
    [
        ([RuntimeError("private-provider-detail")], "provider_unavailable", False, 0),
        ([TimeoutError("private-provider-detail")], "planner_timeout", False, 0),
        (["   "], "empty_response", False, 0),
        ([None], "empty_response", False, 0),
        (["Error: private-provider-detail"], "provider_unavailable", False, 0),
        (
            [{"choices": [{"message": {"content": [{"type": {}, "text": "private-provider-detail"}]}}]}],
            "invalid_response",
            False,
            0,
        ),
        ([{"choices": "malformed"}], "invalid_response", False, 0),
        (
            [
                {
                    "choices": [
                        {
                            "message": {
                                "content": [{"type": "text", "text": action("done", reason="sufficient evidence")}]
                            }
                        }
                    ]
                }
            ],
            "done",
            True,
            1,
        ),
        ([{"error": {"message": "private-provider-detail"}}], "provider_unavailable", False, 0),
        ([{"choices": [{"message": {"content": ["malformed"]}}]}], "invalid_response", False, 0),
        (["invalid private-provider-detail"], "invalid_response", False, 0),
        ([{"stop_reason": "refusal"}], "llm_policy_refused", False, 0),
        ([action("web_search", query="maps")], "iteration_limit", True, 1),
        ([action("done", reason="sufficient evidence")], "done", True, 1),
    ],
)
async def test_planner_outcome_and_single_terminal_event(monkeypatch, decisions, reason, completed, steps):
    events = []

    async def chat(**kwargs):
        reply = decisions[0]
        if isinstance(reply, BaseException):
            raise reply
        return reply

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", chat)
    monkeypatch.setattr(web, "perform_websearch", lambda **kwargs: {"results": []})
    result = await ra.research_loop(
        "maps",
        QueryClassification(standalone_query="maps"),
        mode="speed",
        max_iterations=1 if reason == "iteration_limit" else 25,
        on_progress=events.append,
    )
    assert result.metadata["terminal_reason"] == reason
    assert result.completed is completed
    assert result.total_iterations == steps
    (terminal,) = [e.data for e in events if e.event_type == "research_complete"]
    assert (terminal["terminal_reason"], terminal["completed"], terminal["total_iterations"]) == (
        reason,
        completed,
        steps,
    )
    if reason == "done":
        assert terminal["reason"] == result.final_reasoning == "sufficient evidence"
    assert "private-provider-detail" not in repr((result, events))


@pytest.mark.parametrize("through_pipeline", [False, True])
@pytest.mark.parametrize(("provider", "model"), [("openai", None), ("ollama", "local-planner")])
async def test_media_uses_planner_provider_and_reuses_only_equivalent_queries(
    monkeypatch, through_pipeline, provider, model
):
    actions = iter(
        [action(kind, query=q) for kind in ("image_search", "video_search") for q in ("alpha", "beta", " BETA ")]
        + [action("done", reason="enough")]
    )
    providers = []
    searches = []

    async def chat(*, api_provider, model=None, max_tokens, messages, **kwargs):
        providers.append((api_provider, model))
        return next(actions) if max_tokens == 500 else messages[-1]["content"]

    def search(*, search_query, **kwargs):
        searches.append(search_query)
        return {"results": [{"title": search_query, "url": f"https://example.test/{len(searches)}"}]}

    classification = QueryClassification(standalone_query="maps", search_local_db=False, search_web=True)

    async def classify(**kwargs):
        return classification

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", chat)
    monkeypatch.setattr(web, "perform_websearch", search)
    if through_pipeline:
        monkeypatch.setattr(up, "classify_and_reformulate", classify)
        result = await up.unified_rag_pipeline(
            query="maps",
            sources=["media_db"],
            enable_cache=False,
            enable_query_classification=True,
            enable_research_loop=True,
            research_max_iterations=7,
            search_depth_mode="speed",
            classifier_provider=provider,
            classifier_model=model,
            generation_provider="other",
            enable_image_search=True,
            enable_video_search=True,
            enable_generation=False,
            enable_reranking=False,
            enable_pre_retrieval_clarification=False,
        )
        assert result.metadata["research"]["completed"]
        rows = result.metadata["images"] + result.metadata["videos"]
    else:
        research = await ra.research_loop(
            "maps",
            classification,
            mode="speed",
            llm_provider=provider,
            llm_model=model,
            enable_image_search=True,
            enable_video_search=True,
            max_iterations=7,
        )
        rows = [s.output.results[0] for s in research.steps if s.output]
    assert [row["title"] for row in rows] == [
        "alpha images",
        "beta images",
        "beta images",
        "site:youtube.com alpha",
        "site:youtube.com beta",
        "site:youtube.com beta",
    ]
    assert searches == ["alpha images", "beta images", "site:youtube.com alpha", "site:youtube.com beta"]
    assert providers == [(provider, model)] * 11


async def test_second_planner_failure_preserves_prior_evidence_in_pipeline(monkeypatch):
    events = []
    decisions = iter([action("web_search", query="maps"), "invalid private-provider-detail"])

    async def chat(**kwargs):
        return next(decisions)

    async def classify(**kwargs):
        return QueryClassification(standalone_query="maps", search_local_db=False, search_web=True)

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", chat)
    monkeypatch.setattr(up, "classify_and_reformulate", classify)
    monkeypatch.setattr(
        web,
        "perform_websearch",
        lambda **kwargs: {"results": [{"title": "Map", "url": "https://example.test/map", "content": "Kept evidence"}]},
    )
    result = await up.unified_rag_pipeline(
        query="maps",
        sources=["media_db"],
        enable_cache=False,
        enable_query_classification=True,
        enable_research_loop=True,
        search_depth_mode="speed",
        research_max_iterations=25,
        enable_research_progress=True,
        research_progress_callback=events.append,
        enable_generation=False,
        enable_reranking=False,
        enable_pre_retrieval_clarification=False,
    )
    meta = result.metadata["research"]
    assert (meta["completed"], meta["terminal_reason"], meta["total_iterations"]) == (False, "invalid_response", 1)
    assert [doc["content"] for doc in result.documents] == ["Kept evidence"]
    assert events[-1].data["terminal_reason"] == "invalid_response"
    assert "private-provider-detail" not in repr((meta, events))


@pytest.mark.parametrize("factory", [ra.create_default_registry, ra.create_configured_registry])
@pytest.mark.parametrize("action_name", ["image_search", "video_search"])
async def test_registry_default_provider_ignores_planner_supplied_model(monkeypatch, factory, action_name):
    providers = []

    async def chat(*, api_provider, model=None, **kwargs):
        providers.append((api_provider, model))
        return "map"

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", chat)
    monkeypatch.setattr(web, "perform_websearch", lambda **kwargs: {"results": []})
    registry = factory(enable_image_search=True, enable_video_search=True)
    output = await registry.execute(action_name, {"query": "map", "llm_provider": "other", "llm_model": "other"})
    assert output.success is True
    assert output.action_name == action_name
    assert output.metadata["type"] == ("images" if action_name == "image_search" else "videos")
    assert providers == [("openai", None)]


@pytest.mark.asyncio
async def test_media_only_then_planner_failure_preserves_images_and_falls_back(monkeypatch):
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

    decisions = iter(
        [
            json.dumps(
                {
                    "skip_search": False,
                    "search_local_db": False,
                    "search_web": False,
                    "search_academic": True,
                    "search_discussions": False,
                    "standalone_query": "maps",
                    "detected_intent": "factual",
                    "confidence": 0.9,
                    "reasoning": "needs academic sources",
                }
            ),
            action("image_search", query="maps"),
            "invalid planner decision",
        ]
    )
    retrieval = []

    async def chat(*, max_tokens, **kwargs):
        return next(decisions) if max_tokens == 500 else "maps"

    class LocalRetriever:
        def __init__(self, *args, **kwargs):
            pass

        async def retrieve(self, query, *args, **kwargs):
            retrieval.append(query)
            return [Document(id="fallback", content="Text about maps", metadata={}, source=DataSource.MEDIA_DB)]

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", chat)
    monkeypatch.setattr(up, "MultiDatabaseRetriever", LocalRetriever)
    monkeypatch.setattr(
        web,
        "perform_websearch",
        lambda **kwargs: {
            "results": [{"title": "A map", "url": "https://example.test/map.png", "snippet": "A map thumbnail."}]
        },
    )
    result = await up.unified_rag_pipeline(
        query="maps",
        sources=["media_db"],
        enable_cache=False,
        enable_query_classification=True,
        enable_research_loop=True,
        search_depth_mode="speed",
        research_max_iterations=25,
        enable_image_search=True,
        enable_generation=False,
        enable_reranking=False,
        enable_pre_retrieval_clarification=False,
    )
    assert result.metadata["research"]["terminal_reason"] == "invalid_response"
    assert result.metadata["images"][0]["title"] == "A map"
    assert retrieval == ["maps"]
    assert [doc["id"] for doc in result.documents] == ["fallback"]
