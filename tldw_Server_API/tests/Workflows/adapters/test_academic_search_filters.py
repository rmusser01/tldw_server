"""Provider requests and bounded page filtering for academic workflow searches."""

import sys
from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pytest

from tldw_Server_API.app.core.Workflows.adapters.research import search

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def real_adapters(monkeypatch):
    monkeypatch.setattr(search, "_is_test_mode", lambda: False)


@pytest.fixture
def replies(monkeypatch):
    calls = []
    data = []

    async def fetch(**kwargs):
        calls.append(kwargs)
        return httpx.Response(200, json=data.pop(0), request=httpx.Request("GET", kwargs["url"]))

    monkeypatch.setattr(search, "_managed_afetch", fetch)
    return data, calls


async def test_arxiv_bounds_and_categories(monkeypatch):
    def item(day, category):
        return SimpleNamespace(
            entry_id="https://arxiv.org/abs/" + day,
            title=day,
            authors=[],
            summary="",
            published=datetime.fromisoformat(day).replace(tzinfo=timezone.utc),
            updated=None,
            pdf_url="",
            categories=[category],
            doi=None,
        )

    items = [
        item("2023-12-31", "cs.AI"),
        item("2024-01-01", "cs.AI"),
        item("2024-01-02", "cs.LG"),
        item("2024-01-02", "math.AG"),
        item("2024-01-03", "cs.AI"),
    ]
    sdk = SimpleNamespace(
        Search=lambda **kw: SimpleNamespace(results=lambda: iter(items)),
        SortCriterion=SimpleNamespace(Relevance=1, LastUpdatedDate=2, SubmittedDate=3),
        SortOrder=SimpleNamespace(Ascending=1, Descending=2),
    )
    monkeypatch.setitem(sys.modules, "arxiv", sdk)
    result = await search.run_arxiv_search_adapter(
        {"query": "q", "start_date": "2024-01-01", "end_date": "2024-01-02", "categories": ["cs.LG", "cs.AI"]}, {}
    )
    assert [p["arxiv_id"] for p in result["papers"]] == ["2024-01-01", "2024-01-02"]
    assert result["total_results"] == 2


async def test_pubmed_restricts_search_before_summary(replies):
    data, calls = replies
    data.append({"esearchresult": {"idlist": []}})
    result = await search.run_pubmed_search_adapter(
        {
            "query": "one OR two",
            "date_range": "2020:2024",
            "article_types": ["Review", "Clinical Trial"],
            "sort_by": "date",
        },
        {},
    )
    assert result["total_results"] == 0
    assert len(calls) == 1
    params = calls[0]["params"]
    assert params["term"] == '(one OR two) AND 2020:2024[dp] AND ("Review"[pt] OR "Clinical Trial"[pt])'
    assert params["sort"] == "pub date"


@pytest.mark.parametrize("open_access", [True, False])
async def test_semantic_scholar_fields_and_restrictions(replies, open_access):
    data, calls = replies
    good = {"paperId": "one", "year": 2020, "venue": "AAAI", "isOpenAccess": open_access}
    data.append(
        {
            "total": 100,
            "data": [
                good,
                {**good, "year": 2019},
                {**good, "venue": "Other"},
                {**good, "isOpenAccess": not open_access},
                {"year": 2020, "venue": "AAAI"},
            ],
        }
    )
    result = await search.run_semantic_scholar_search_adapter(
        {"query": "q", "fields": ["title"], "year_range": "2020-2024", "venue": "aaai", "open_access": open_access}, {}
    )
    assert set(calls[0]["params"]["fields"].split(",")) == {"title", "year", "venue", "isOpenAccess"}
    assert [p["paper_id"] for p in result["papers"]] == ["one"]
    assert result["total_results"] == 1


async def test_scholar_year_limits_and_sort_reach_sdk(monkeypatch):
    calls = []

    def search_pubs(query, **kwargs):
        calls.append((query, kwargs))
        return iter([{"bib": {"title": "First paper", "pub_year": "2011"}}])

    monkeypatch.setitem(sys.modules, "scholarly", SimpleNamespace(scholarly=SimpleNamespace(search_pubs=search_pubs)))
    result = await search.run_google_scholar_search_adapter(
        {"query": "q", "year_from": 2010, "year_to": 2013, "sort_by_date": True}, {}
    )
    defaults = search.GoogleScholarSearchConfig(query="q").model_dump()
    unfiltered = await search.run_google_scholar_search_adapter(defaults, {})
    assert result == unfiltered
    assert result["papers"][0]["title"] == "First paper"
    assert result["papers"][0]["year"] == "2011"
    assert calls == [("q", {"year_low": 2010, "year_high": 2013, "sort_by": "date"}), ("q", {})]


@pytest.mark.parametrize("office,prefix", [("USPTO", "US"), ("EPO", "EP"), ("WIPO", "WO")])
async def test_patent_office_and_publication_year_filter(replies, office, prefix):
    data, _ = replies
    patents = [{"publication_number": code + "1", "publication_date": "2020-05-06"} for code in ["EP", "US", "WO"]]
    patents.extend(
        [{"publication_number": prefix + "2", "publication_date": "2019-12-31"}, {"publication_number": prefix + "3"}]
    )
    data.append({"results": {"cluster": [{"result": {"patent": p}} for p in patents]}})
    result = await search.run_patent_search_adapter(
        {"query": "q", "patent_office": office, "date_range": "2020:2024"}, {}
    )
    assert [p["patent_id"] for p in result["patents"]] == [prefix + "1"]
    assert result["total_results"] == 1


@pytest.mark.parametrize(
    "provider,options",
    [
        ("arxiv", {"start_date": "2023-02-29"}),
        ("arxiv", {"categories": [""]}),
        ("pubmed", {"date_range": "2025:2024"}),
        ("pubmed", {"article_types": ["Review[pt] OR all"]}),
        ("semantic_scholar", {"year_range": "2020"}),
        ("semantic_scholar", {"venue": "  "}),
        ("google_scholar", {"year_from": 2020, "year_to": 2000}),
        ("google_scholar", {"country": "us"}),
        ("patent", {"patent_office": "other"}),
        ("patent", {"classification": "G06F"}),
        ("patent", {"date_range": "yesterday"}),
    ],
)
async def test_invalid_or_unsupported_limits_are_explicit_before_dispatch(provider, options, monkeypatch):
    monkeypatch.setattr(search, "_is_test_mode", lambda: True)
    run = getattr(search, f"run_{provider}_search_adapter")
    result = await run({"query": "q", **options}, {})
    unsupported = "classification" in options or "country" in options
    assert result["error"] == ("unsupported_search_filter" if unsupported else "invalid_search_filter")
    assert not result.get("papers") and not result.get("patents")
