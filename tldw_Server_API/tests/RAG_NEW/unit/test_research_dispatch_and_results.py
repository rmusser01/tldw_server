"""Research actions preserve request scope, capabilities, and full-text evidence."""

import json
from contextlib import ExitStack
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.Chat import chat_service
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.media_db.media_database import MediaDatabase
from tldw_Server_API.app.core.RAG.rag_service import database_retrievers
from tldw_Server_API.app.core.RAG.rag_service import research_agent as ra
from tldw_Server_API.app.core.RAG.rag_service.query_classifier import QueryClassification
from tldw_Server_API.app.core.Web_Scraping import WebSearch_APIs, orchestration

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def planner(monkeypatch, *choices):
    call = AsyncMock(side_effect=[json.dumps({"action": name, "params": params}) for name, params in choices])
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", call)
    return call


@pytest.mark.parametrize("action", ["local_db_search", "web_search", "academic_search", "discussion_search"])
async def test_disabled_classification_action_never_runs(monkeypatch, action):
    planner(monkeypatch, (action, {"query": "weather"}), ("done", {}))
    registry = ra.create_default_registry()
    backend = AsyncMock()
    registry.get(action).execute = backend
    result = await ra.research_loop(
        "weather", QueryClassification(search_local_db=False), mode="speed", max_iterations=2, registry=registry
    )
    backend.assert_not_awaited()
    assert result.steps[0].output.error == "action_unavailable"
    assert result.steps[1].action_name == "done"


async def test_failed_capability_check_prevents_reuse_of_a_previous_success(monkeypatch):
    planner(monkeypatch, ("web_search", {}), ("web_search", {}), ("done", {}))
    registry = ra.create_default_registry()
    action = registry.get("web_search")
    available = True

    def enabled(_classification):
        if not available:
            raise RuntimeError("capability unavailable")
        return True

    async def execute(_params):
        nonlocal available
        available = False
        return ra.ActionOutput("web_search", results=[{"content": "weather"}], result_count=1)

    action.enabled = enabled
    action.execute = AsyncMock(side_effect=execute)
    result = await ra.research_loop(
        "weather", QueryClassification(search_web=True), mode="speed", max_iterations=3, registry=registry
    )
    action.execute.assert_awaited_once()
    assert result.steps[1].output.error == "action_unavailable"
    assert result.metadata["action_dedup"]["duplicates_skipped"] == 0


@pytest.mark.parametrize("retry", [False, True])
async def test_following_a_discovered_url_extracts_full_text_once(monkeypatch, retry):
    url = "https://example.com/copper"
    snippet = "Opening paragraph."
    article = snippet + " Detailed measurements." * 50
    web = Mock(return_value={"results": [{"url": url, "title": "Search title", "snippet": snippet}]})
    monkeypatch.setattr(WebSearch_APIs, "perform_websearch", web)
    extractions = [{"extraction_successful": True, "url": url, "title": "Article title", "content": article}]
    if retry:
        extractions.insert(0, {"extraction_successful": False, "error": "temporarily unavailable"})
    scrape = AsyncMock(side_effect=extractions)
    monkeypatch.setattr(orchestration, "scrape_article", scrape)
    scrape_step = ("scrape_url", {"url": url})
    steps = [("web_search", {"query": "copper"}), *([scrape_step] * (2 + retry)), ("done", {})]
    planner(monkeypatch, *steps)
    output = await ra.research_loop(
        "copper", QueryClassification(search_web=True), mode="speed", max_iterations=len(steps)
    )
    assert scrape.await_count == 1 + retry
    assert web.call_count == 1
    (merged,) = output.all_results
    assert merged["content"] == article
    assert merged["source"] == "scraped_url"
    assert output.steps[0].output.results[0]["content"] == snippet
    assert output.metadata["url_dedup"]["duplicate_fetches_skipped"] == 1


async def test_scoped_sqlite_action_searches_requested_user_sources_once_and_releases_retriever(monkeypatch, tmp_path):
    # Use the same adapters through two complete research requests with disjoint user stores.
    with ExitStack() as cleanup:
        scopes = {}
        for owner in ("101", "202"):
            media_path = tmp_path / f"media-{owner}.db"
            notes_path = tmp_path / f"notes-{owner}.db"
            media = MediaDatabase(db_path=str(media_path), client_id=owner)
            notes = CharactersRAGDB(db_path=str(notes_path), client_id=owner, owner_user_id=owner)
            cleanup.callback(media.close_connection)
            cleanup.callback(notes.close_all_connections)
            media_id, _, _ = media.add_media_with_keywords(
                title=f"{owner} accepted", media_type="text", content=f"Copper selected media {owner}.", keywords=[]
            )
            media.add_media_with_keywords(
                title=f"{owner} other", media_type="text", content=f"Copper excluded media {owner}.", keywords=[]
            )
            note_id = notes.add_note("Copper selected", f"Copper selected note {owner}.")
            notes.add_note("Copper excluded", f"Copper excluded note {owner}.")
            conv = notes.add_conversation({"title": "Copper", "root_id": None})
            notes.add_message({"conversation_id": conv, "sender": "user", "content": f"Copper conversation {owner}."})
            scopes[owner] = {
                "user_id": owner,
                "media_db": media,
                "chacha_db": notes,
                "allowed_sources": ["media_db", "notes", "chat_history"],
                "allowed_media_ids": [media_id],
                "allowed_note_ids": [note_id],
                "search_mode": "fts",
            }
            if owner == "101":
                scopes[owner].update(media_db_path=str(media_path), notes_db_path=str(notes_path))

        lookups = []
        closed = []
        original = database_retrievers.MultiDatabaseRetriever.retrieve
        original_close = database_retrievers.MultiDatabaseRetriever.close

        async def count(retriever, query, **kwargs):
            # Retain all four wrappers so a destructor cannot satisfy the close check.
            lookups.append(retriever)
            return await original(retriever, query, **kwargs)

        def close(retriever):
            if retriever.retrievers:
                closed.append(len(retriever.retrievers))
            original_close(retriever)

        monkeypatch.setattr(database_retrievers.MultiDatabaseRetriever, "retrieve", count)
        monkeypatch.setattr(database_retrievers.MultiDatabaseRetriever, "close", close)
        for owner, context in scopes.items():
            choices = [
                ("local_db_search", {"query": "copper", "sources": ["media", "notes_db"], "top_k": 10}),
                ("local_db_search", {"query": "copper", "sources": ["chats"], "top_k": 1}),
                ("done", {}),
            ]
            captured = planner(monkeypatch, *choices)
            output = await ra.research_loop(
                "copper", QueryClassification(search_local_db=True), mode="speed", max_iterations=3, db_context=context
            )
            local, chat, done = output.steps
            assert done.action_name == "done"
            assert {row["source"] for row in local.output.results} == {"media_db", "notes"}
            assert len(local.output.results) == 2
            assert all(owner in row["content"] and "selected" in row["content"] for row in local.output.results)
            assert len(chat.output.results) == 1 and owner in chat.output.results[0]["content"]
            assert chat.output.results[0]["source"] == "chat_history"
            assert "db_path" not in str(captured.await_args_list)
            assert str(tmp_path) not in str(captured.await_args_list)
            assert context["chacha_db"].get_connection().execute("SELECT 1").fetchone()[0] == 1
        assert len(lookups) == len(closed) == 4
        assert all(not retriever.retrievers for retriever in lookups)


async def test_local_research_applies_workspace_filter_before_next_planner_turn(monkeypatch):
    from tldw_Server_API.app.core.RAG.rag_service.types import Document

    rows = [
        Document(id="a", content="Selected evidence.", metadata={"workspace_id": "one"}),
        Document(id="b", content="Separate workspace evidence.", metadata={"workspace_id": "two"}),
    ]
    monkeypatch.setattr(database_retrievers.MultiDatabaseRetriever, "retrieve", AsyncMock(return_value=rows))
    captured = planner(monkeypatch, ("local_db_search", {"query": "evidence"}), ("done", {}))
    result = await ra.research_loop(
        "evidence", QueryClassification(), mode="speed", max_iterations=2, db_context={"workspace_id": "one"}
    )
    assert [item["id"] for item in result.all_results] == ["a"]
    assert rows[1].content not in str(captured.await_args_list)


async def test_redirected_article_merges_both_discovered_urls_and_reuses_either_name(monkeypatch):
    old, canonical = "https://example.com/report", "https://example.com/final-report"
    monkeypatch.setattr(
        WebSearch_APIs,
        "perform_websearch",
        Mock(
            return_value={
                "results": [
                    {"url": old, "snippet": "First snippet."},
                    {"url": canonical, "snippet": "Second snippet."},
                ]
            }
        ),
    )
    scrape = AsyncMock(
        return_value={"extraction_successful": True, "url": canonical, "content": "The complete research report."}
    )
    monkeypatch.setattr(orchestration, "scrape_article", scrape)
    planner(
        monkeypatch,
        ("web_search", {}),
        ("scrape_url", {"url": old}),
        ("scrape_url", {"url": canonical}),
        ("scrape_url", {"url": old}),
        ("done", {}),
    )
    output = await ra.research_loop("report", QueryClassification(search_web=True), mode="speed", max_iterations=5)
    scrape.assert_awaited_once_with(old)
    (article,) = output.all_results
    assert (article["url"], article["content"]) == (canonical, "The complete research report.")
    assert output.metadata["url_dedup"]["duplicate_fetches_skipped"] == 2


async def test_unified_research_loop_uses_the_requested_notes_scope(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline

    path = tmp_path / "ChaChaNotes.db"
    db = CharactersRAGDB(db_path=str(path), client_id="101", owner_user_id="101")
    try:
        first = db.add_note("Copper study", "Copper measurements in the first notebook.")
        db.add_note("Copper second study", "Copper alternate values.")
        classifier = AsyncMock(return_value=QueryClassification(search_local_db=True, standalone_query="Copper"))
        monkeypatch.setattr(unified_pipeline, "classify_and_reformulate", classifier)
        planner(
            monkeypatch,
            ("local_db_search", {"query": "Copper", "sources": ["notes", "chats"], "top_k": 10}),
            ("done", {}),
        )
        result = await unified_pipeline.unified_rag_pipeline(
            query="Copper",
            sources=["notes"],
            include_note_ids=[first],
            search_mode="fts",
            top_k=1,
            chacha_db=db,
            notes_db_path=str(path),
            user_id="101",
            enable_query_classification=True,
            enable_research_loop=True,
            research_max_iterations=2,
            enable_pre_retrieval_clarification=False,
            enable_generation=False,
            enable_citations=False,
            enable_reranking=False,
            enable_cache=False,
        )
        assert result.metadata["retrieval_bypassed"]["reason"] == "research_loop"
        (doc,) = result.documents
        assert doc["id"] == "note_" + first
        assert doc["source"] == "notes"
        assert doc["metadata"]["title"] == "Copper study"
    finally:
        db.close_all_connections()


async def test_local_evidence_is_unique_and_bounded_across_searches(monkeypatch):
    from tldw_Server_API.app.core.RAG.rag_service.types import Document

    common = Document(id="common", content="Copper controls", metadata={})
    other = Document(id="other", content="Copper second report", metadata={})
    backend = AsyncMock(side_effect=[[common], [common, other]])
    monkeypatch.setattr(database_retrievers.MultiDatabaseRetriever, "retrieve", backend)
    planner(
        monkeypatch,
        ("local_db_search", {"query": "copper"}),
        ("local_db_search", {"query": "copper"}),
        ("local_db_search", {"query": "second"}),
        ("done", {}),
    )
    result = await ra.research_loop(
        "copper", QueryClassification(), mode="speed", max_iterations=4, db_context={"max_results": 1}
    )
    assert backend.await_count == 2
    assert result.total_results == 1
    assert [doc["id"] for doc in result.all_results] == ["common"]


async def test_research_media_preserves_score_policy_and_citation_url(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline

    media = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="101")
    url = "https://example.com/copper"
    try:
        media.add_media_with_keywords(
            url=url, title="Copper", media_type="text", content="Copper measurements.", keywords=[]
        )
        captured = []
        original = database_retrievers.MultiDatabaseRetriever.retrieve

        async def observe(retriever, query, **kwargs):
            captured.append(kwargs["config"].min_score)
            return await original(retriever, query, **kwargs)

        monkeypatch.setattr(database_retrievers.MultiDatabaseRetriever, "retrieve", observe)
        monkeypatch.setattr(unified_pipeline, "classify_and_reformulate", AsyncMock(return_value=QueryClassification()))
        planner(monkeypatch, ("local_db_search", {}), ("done", {}))
        result = await unified_pipeline.unified_rag_pipeline(
            query="Copper",
            sources=["media_db"],
            media_db=media,
            media_db_path=str(tmp_path / "media.db"),
            user_id="101",
            search_mode="fts",
            min_score=0.4,
            enable_query_classification=True,
            enable_research_loop=True,
            research_max_iterations=2,
            enable_pre_retrieval_clarification=False,
            enable_generation=False,
            enable_cache=False,
            enable_reranking=False,
        )
        (doc,) = result.documents
        assert doc["metadata"]["url"] == url
        assert captured == [0.4]
    finally:
        media.close_connection()


@pytest.mark.parametrize("source", ["prompts", "world_books", "dictionaries"])
async def test_extended_local_sources_use_the_request_databases(monkeypatch, tmp_path, source):
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline
    from tldw_Server_API.tests.RAG_NEW.unit.test_knowledge_source_retrieval_coverage import (
        _create_chacha_source_db,
        _create_prompts_db,
    )

    path = tmp_path / "source.db"
    if source == "prompts":
        _create_prompts_db(path)
    else:
        _create_chacha_source_db(path)
    monkeypatch.setattr(unified_pipeline, "classify_and_reformulate", AsyncMock(return_value=QueryClassification()))
    planner(monkeypatch, ("local_db_search", {}), ("done", {}))
    result = await unified_pipeline.unified_rag_pipeline(
        query="release" if source == "prompts" else "retrieval",
        sources=[source],
        prompts_db_path=str(path),
        world_books_db_path=str(path),
        chat_dictionaries_db_path=str(path),
        user_id="101",
        search_mode="fts",
        enable_query_classification=True,
        enable_research_loop=True,
        research_max_iterations=2,
        enable_pre_retrieval_clarification=False,
        enable_generation=False,
        enable_cache=False,
        enable_reranking=False,
    )
    assert result.metadata["retrieval_bypassed"]["reason"] == "research_loop"
    assert result.documents and {doc["source"] for doc in result.documents} == {source}


@pytest.mark.parametrize("source", ["sql", "claims"])
async def test_specialized_sources_keep_their_standard_retrieval_path(monkeypatch, source):
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

    row = Document(id="selected", content="Copper report.", metadata={}, source=DataSource(source), score=1.0)
    monkeypatch.setattr(unified_pipeline, "classify_and_reformulate", AsyncMock(return_value=QueryClassification()))
    backend = AsyncMock(return_value=[row])
    monkeypatch.setattr(database_retrievers.MultiDatabaseRetriever, "retrieve", backend)
    choice = planner(monkeypatch, ("local_db_search", {}), ("done", {}))
    result = await unified_pipeline.unified_rag_pipeline(
        query="Copper",
        sources=[source],
        search_mode="fts",
        enable_query_classification=True,
        enable_research_loop=True,
        research_max_iterations=2,
        enable_pre_retrieval_clarification=False,
        enable_generation=False,
        enable_cache=False,
        enable_reranking=False,
    )
    choice.assert_not_awaited()
    assert result.documents[0]["id"] == "selected"
    assert backend.await_count == 1
