"""Search endpoints keep request identity without retaining unused database sessions."""

from collections.abc import Iterator
from io import StringIO
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps import DB_Deps
from tldw_Server_API.app.api.v1.endpoints import paper_search, research
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user

pytestmark = pytest.mark.integration

QUERY = "query-marker-ab735"
AUTHOR = "author-marker-ce256"
UPSTREAM = "private-provider-marker-f13"


@pytest.fixture
def search_app(paper_search_app: FastAPI) -> Iterator[FastAPI]:
    paper_search_app.include_router(research.router, prefix="/api/v1/research")
    paper_search_app.dependency_overrides[get_request_user] = lambda: User(
        id=1, username="tester", email="tester@example.com", is_active=True, is_admin=True
    )
    try:
        yield paper_search_app
    finally:
        research.shutdown_websearch_executor()


@pytest.mark.parametrize("kind", ["arxiv", "raw", "aggregate"])
@pytest.mark.parametrize("authenticated", [True, False])
def test_search_only_needs_identity(
    search_app: FastAPI, monkeypatch: pytest.MonkeyPatch, kind: str, authenticated: bool
) -> None:
    def deny() -> None:
        raise HTTPException(status_code=401, detail="Authentication required")

    if not authenticated:
        search_app.dependency_overrides[get_request_user] = deny
    open_db = Mock(return_value=object())
    monkeypatch.setattr(DB_Deps, "_resolve_media_db_for_user", open_db)
    papers = Mock(return_value=([], 0, None))
    results = {"web_search_results_dict": {"results": []}, "sub_query_dict": {"query": QUERY}}
    search = Mock(return_value=results)
    aggregate = AsyncMock(
        return_value={**results, "final_answer": {"text": "answer", "confidence": 0.9}, "relevant_results": {}}
    )
    monkeypatch.setattr(paper_search.Arxiv, "search_arxiv_custom_api", papers)
    monkeypatch.setattr(research, "generate_and_search", search)
    monkeypatch.setattr(research, "analyze_and_aggregate", aggregate)
    with TestClient(search_app) as client:
        if kind == "arxiv":
            response = client.get("/api/v1/research/arxiv-search", params={"query": QUERY})
        else:
            response = client.post(
                "/api/v1/research/websearch",
                json={
                    "query": QUERY,
                    "engine": "google",
                    "aggregate": kind == "aggregate",
                    "final_answer_llm": "openai",
                },
            )
    if not authenticated:
        assert response.status_code == 401
        papers.assert_not_called()
        search.assert_not_called()
        aggregate.assert_not_awaited()
    else:
        assert response.status_code == 200
        if kind == "arxiv":
            assert response.json()["query_echo"]["query"] == QUERY
        elif kind == "aggregate":
            assert response.json()["final_answer"]["text"] == "answer"
        else:
            assert response.json() == results
    open_db.assert_not_called()


@pytest.mark.parametrize(
    ("route", "adapter", "query_name", "upstream_status"),
    [
        ("research/arxiv-search", "Arxiv.search_arxiv_custom_api", "query", 502),
        ("paper-search/arxiv", "Arxiv.search_arxiv_custom_api", "query", 429),
        ("research/semantic-scholar-search", "Semantic_Scholar.search_papers_semantic_scholar", "query", 429),
        ("paper-search/semantic-scholar", "Semantic_Scholar.search_papers_semantic_scholar", "query", 429),
        ("paper-search/biorxiv", "BioRxiv.search_biorxiv", "q", 429),
        ("paper-search/biorxiv-pubs", "BioRxiv.search_biorxiv_pubs", "q", 502),
        ("paper-search/pubmed", "PubMed.search_pubmed", "q", 429),
    ],
)
@pytest.mark.parametrize("outcome", ["success", "timeout", "upstream", "unexpected", "http_exception"])
@pytest.mark.asyncio
async def test_paper_search_diagnostics_exclude_private_values(
    search_app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    adapter: str,
    query_name: str,
    upstream_status: int,
    outcome: str,
) -> None:
    def provider(*args: Any, **kwargs: Any) -> tuple[Any, ...]:
        if outcome == "http_exception":
            raise HTTPException(status_code=429, detail=UPSTREAM)
        if outcome == "unexpected":
            raise RuntimeError(UPSTREAM)
        error = {"timeout": f"timed out: {UPSTREAM}", "upstream": f"HTTP Error 429 {UPSTREAM}"}.get(outcome)
        if "semantic-scholar" in route:
            return {"data": [], "total": 12, "offset": 3}, error
        return [], 12, error

    monkeypatch.setattr(f"tldw_Server_API.app.core.Third_Party.{adapter}", provider)
    monkeypatch.setattr(DB_Deps, "_resolve_media_db_for_user", lambda user: object())
    params = {query_name: QUERY, "page": "2", "results_per_page": "3"}
    if adapter.startswith("Arxiv"):
        params["author"] = AUTHOR
    # Drive ASGI directly so the test client's own request URL is never logged.
    request = httpx.Request("GET", f"http://testserver/api/v1/{route}", params=params)
    sink = StringIO()
    async with httpx.ASGITransport(app=search_app) as transport:
        handle = logger.add(sink, level="INFO", format="{level} {message} {extra}")
        try:
            response = await transport.handle_async_request(request)
            await response.aread()
        finally:
            logger.remove(handle)
    log = sink.getvalue()
    assert f"operation={route} page=2 size=3" in log
    if outcome == "success":
        assert response.status_code == 200
        data = response.json()
        assert data["pagination"]["page"] == 2
        assert data["query_echo"][query_name] == QUERY
        if adapter.startswith("Arxiv"):
            assert data["query_echo"]["author"] == AUTHOR
    else:
        assert (
            response.status_code
            == {"timeout": 504, "upstream": upstream_status, "unexpected": 500, "http_exception": 429}[outcome]
        )
        assert "ERROR" in log
        assert all(marker not in response.text for marker in (QUERY, AUTHOR, UPSTREAM))
    assert all(marker not in log for marker in (QUERY, AUTHOR, UPSTREAM))
