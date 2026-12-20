"""Exercise both PubMed workflow calls using only local HTTP responses."""

from functools import partial

import httpx
import pytest

from tldw_Server_API.app.core.http_client import RetryPolicy
from tldw_Server_API.app.core.Workflows.adapters.research import search

pytestmark = pytest.mark.asyncio
_IDS = {"esearchresult": {"idlist": ["42", "23"]}}
_RECORDS = {"23": {"title": "Second"}, "42": {"title": "First"}}


@pytest.fixture
def pubmed(monkeypatch):
    """Script the two E-utilities calls and record their request order."""
    calls = []

    async def run(*responses):
        def respond(request):
            calls.append(request)
            status, data = responses[len(calls) - 1]
            return httpx.Response(status, json=data)

        monkeypatch.setattr(search, "_is_test_mode", lambda: False)
        # Count adapter calls independently of the central transport's retry policy.
        monkeypatch.setattr(search, "afetch", partial(search.afetch, retry=RetryPolicy(attempts=1)))
        monkeypatch.setattr(
            search,
            "create_async_client",
            lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(respond), **kw),
        )
        return await search.run_pubmed_search_adapter({"query": "topic"}, {})

    return run, calls


@pytest.mark.parametrize(
    "reply",
    [
        (429, _IDS),
        (200, {"error": "private", **_IDS}),
        (200, {"esearchresult": {"ERROR": "private", "idlist": []}}),
        (200, {"esearchresult": {"errorlist": {"fieldsnotfound": ["private"]}, "idlist": []}}),
        (200, {}),
        (200, {"esearchresult": {}}),
        (200, {"esearchresult": {"idlist": "42"}}),
        (200, {"esearchresult": {"idlist": [""]}}),
        (200, {"esearchresult": {"count": "2", "idlist": []}}),
    ],
)
async def test_search_failure_stops_before_summary(pubmed, reply):
    run, calls = pubmed
    result = await run(reply, (200, {"result": _RECORDS}))
    assert result == {"papers": [], "error": "PubMed search failed"}
    assert len(calls) == 1


@pytest.mark.parametrize(
    "reply",
    [
        (503, {"result": _RECORDS}),
        (200, {"error": "private", "result": _RECORDS}),
        (200, {"result": {"error": "private", **_RECORDS}}),
        (200, {"result": {**_RECORDS, "42": {"error": "private"}}}),
        (200, {"result": {"42": {"title": "First"}}}),
        (200, {"result": {**_RECORDS, "42": {}}}),
        (200, {}),
    ],
)
async def test_summary_failure_discards_partial_results(pubmed, reply):
    run, calls = pubmed
    result = await run((200, _IDS), reply)
    assert result == {"papers": [], "error": "PubMed search failed"}
    assert len(calls) == 2


async def test_empty_search_skips_summary(pubmed):
    run, calls = pubmed
    result = await run((200, {"esearchresult": {"idlist": [], "count": "0"}}))
    assert result == {"papers": [], "query": "topic", "total_results": 0}
    assert len(calls) == 1


async def test_empty_search_with_phrasesnotfound_is_zero_match_not_error(pubmed):
    run, calls = pubmed
    result = await run(
        (
            200,
            {
                "esearchresult": {
                    "idlist": [],
                    "count": "0",
                    "errorlist": {"phrasesnotfound": ["unmatched term"], "fieldsnotfound": []},
                }
            },
        )
    )
    assert result == {"papers": [], "query": "topic", "total_results": 0}
    assert len(calls) == 1


async def test_partial_match_with_phrasesnotfound_returns_matching_papers(pubmed):
    run, calls = pubmed
    result = await run(
        (
            200,
            {
                "esearchresult": {
                    "idlist": ["42", "23"],
                    "count": "2",
                    "errorlist": {"phrasesnotfound": ["unmatched phrase"], "fieldsnotfound": []},
                }
            },
        ),
        (200, {"result": _RECORDS}),
    )
    assert len(calls) == 2
    assert "error" not in result
    assert [p["pmid"] for p in result["papers"]] == ["42", "23"]


async def test_papers_follow_search_order_and_keep_metadata(pubmed):
    run, calls = pubmed
    records = {
        **_RECORDS,
        "42": {
            "title": "First",
            "authors": [{"name": "A"}],
            "source": "Journal",
            "pubdate": "2020",
            "elocationid": "doi",
        },
    }
    result = await run((200, _IDS), (200, {"result": records}))
    assert [r.url.path.split("/")[-1] for r in calls] == ["esearch.fcgi", "esummary.fcgi"]
    assert calls[1].url.params["id"] == "42,23"
    assert result["total_results"] == 2
    assert [p["pmid"] for p in result["papers"]] == ["42", "23"]
    assert result["papers"][0] == {
        "pmid": "42",
        "title": "First",
        "authors": ["A"],
        "source": "Journal",
        "pubdate": "2020",
        "doi": "doi",
    }
