"""Exercise mounted paper-search pagination with offline bioRxiv API envelopes."""

import asyncio
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from httpx import ASGITransport, AsyncClient
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.core.Third_Party import BioRxiv

pytestmark = pytest.mark.asyncio

LISTINGS = [
    ("biorxiv", {}, "details/biorxiv"),
    ("medrxiv", {}, "details/medrxiv"),
    ("biorxiv-pubs", {"server": "medrxiv"}, "pubs/medrxiv"),
    ("biorxiv/publisher", {"publisher_prefix": "10.1234"}, "publisher/10.1234"),
    ("biorxiv/pub", {}, "pub"),
    ("biorxiv/funder", {"server": "medrxiv", "ror_id": "02mhbdp94"}, "funder/medrxiv"),
]


def setup_provider(monkeypatch, size, batch_size, message, *, matches=(), category="other"):
    """Use the actual upstream start cursor for every synthetic envelope."""
    calls = []

    def read(url, params=None, timeout=15):
        path, end = urlsplit(url).path.rsplit("/", 1)
        cursor = int(end)
        calls.append((path.strip("/"), cursor, params))
        collection = []
        for i in range(cursor, min(cursor + batch_size, size)):
            title = "matching paper" if i in matches else "other"
            collection.append(
                {
                    "doi": f"10.1101/{i}",
                    "biorxiv_doi": f"10.1101/{i}",
                    "title": title,
                    "preprint_title": title,
                    "category": category if i in matches else "other",
                }
            )
        return {"messages": [message(len(collection))], "collection": collection}

    monkeypatch.setattr(BioRxiv, "_get_json", read)
    monkeypatch.setattr(BioRxiv, "time", SimpleNamespace(sleep=lambda _: None))
    return calls


async def page(app, route, params, number=1, size=100):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get(
            f"/api/v1/paper-search/{route}",
            params={**params, "page": number, "results_per_page": size, "recent_days": 7},
        )
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize(("route", "params", "prefix"), LISTINGS)
async def test_interval_total_and_blank_final_page(monkeypatch, paper_search_app, route, params, prefix):
    calls = setup_provider(monkeypatch, 1200, 100, lambda n: {"count": str(n), "total": "1200"})
    for number in (2, 12, 13):
        result = await page(paper_search_app, route, params, number)
        assert result["total_results"] == result["pagination"]["total"] == 1200
        assert result["total_pages"] == result["pagination"]["total_pages"] == 12
        assert result["pagination"]["has_more"] is (number < 12)
        assert len(result["items"]) == (0 if number == 13 else 100)
    expected_path = f"{prefix}/7d" + ("/02mhbdp94" if "/funder" in route else "")
    assert [(path, cursor) for path, cursor, _ in calls] == [(expected_path, n) for n in (100, 1100, 1200)]


@pytest.mark.parametrize(("route", "params", "prefix"), LISTINGS)
@pytest.mark.parametrize(
    "message,expected",
    [({"total": "0", "count": "70"}, 0), ({"count": "70"}, 70), ({"total": "bad", "count": "70"}, 70), ({}, None)],
)
async def test_count_fallback_for_empty_distant_page(
    monkeypatch, paper_search_app, route, params, prefix, message, expected
):
    setup_provider(monkeypatch, 0, 100, lambda _: message)
    result = await page(paper_search_app, route, params, 3)
    assert result["items"] == []
    assert result["total_results"] == result["pagination"]["total"] == expected
    assert result["total_pages"] == (None if expected is None else int(expected > 0))
    assert result["pagination"]["has_more"] is False


@pytest.mark.parametrize(
    "route,params",
    [
        ("biorxiv", {}),
        ("medrxiv", {}),
        ("biorxiv-pubs", {"server": "biorxiv"}),
        ("biorxiv-pubs", {"server": "medrxiv"}),
    ],
)
async def test_sparse_filtered_pages_cross_raw_cursors(monkeypatch, paper_search_app, route, params):
    calls = setup_provider(monkeypatch, 301, 100, lambda n: {"count": n, "total": 301}, matches={3, 107, 280})
    responses = [await page(paper_search_app, route, {**params, "q": "matching"}, number, 2) for number in (1, 2)]
    key = "biorxiv_doi" if "pubs" in route else "doi"
    assert [[item[key] for item in result["items"]] for result in responses] == [
        ["10.1101/3", "10.1101/107"],
        ["10.1101/280"],
    ]
    assert responses[0]["pagination"]["has_more"] is True
    assert responses[1]["pagination"]["has_more"] is False
    assert responses[1]["total_results"] == 3
    assert [cursor for _, cursor, _ in calls].count(0) == 2


@pytest.mark.parametrize("category", ["cell biology", "cell_biology"])
async def test_filtered_offset_above_100_counts_matches_and_normalizes_categories(
    monkeypatch, paper_search_app, category
):
    calls = setup_provider(
        monkeypatch, 349, 100, lambda n: {"count": n}, matches=range(0, 349, 2), category="cell_biology"
    )
    result = await page(paper_search_app, "medrxiv", {"category": category}, 2, 100)
    assert [item["doi"] for item in result["items"]] == [f"10.1101/{i}" for i in range(200, 349, 2)]
    assert result["total_results"] == 175
    assert all(params == {"category": "cell_biology"} for _, _, params in calls)
    assert [cursor for _, cursor, _ in calls][:4] == [0, 100, 200, 300]


@pytest.mark.parametrize("route,batch_size", [("medrxiv", 30), ("biorxiv-pubs", 100)])
async def test_five_batch_budget_distinguishes_incomplete_from_exhausted(
    monkeypatch, paper_search_app, route, batch_size
):
    matches = {12, 5 * batch_size}
    for size, expected in [(5 * batch_size + 1, None), (5 * batch_size, 1)]:
        calls = setup_provider(
            monkeypatch, size, batch_size, lambda n, total=size: {"count": n, "total": total}, matches=matches
        )
        result = await page(paper_search_app, route, {"q": "matching"}, size=1)
        assert result["total_results"] == result["pagination"]["total"] == expected
        assert result["total_pages"] == expected
        assert result["pagination"]["has_more"] is False
        assert [cursor for _, cursor, _ in calls] == [batch_size * i for i in range(5)]


async def test_batch_count_alone_with_lookahead_is_not_an_interval_total(monkeypatch, paper_search_app):
    calls = setup_provider(monkeypatch, 130, 100, lambda n: {"count": n})
    result = await page(paper_search_app, "biorxiv/pub", {}, size=10)
    assert result["total_results"] is None
    assert result["pagination"]["has_more"] is True
    assert len(result["items"]) == 10
    assert [cursor for _, cursor, _ in calls] == [0]


async def test_explicit_total_survives_a_later_count_only_envelope(monkeypatch, paper_search_app):
    messages = iter(({"count": "30", "total": "1200"}, {"count": "250"}))
    setup_provider(monkeypatch, 1200, 30, lambda _: next(messages))
    result = await page(paper_search_app, "biorxiv", {}, size=35)
    assert len(result["items"]) == 35
    assert result["total_results"] == 1200


async def test_missing_collection_and_total_are_not_evidence_of_an_empty_interval(monkeypatch, paper_search_app):
    monkeypatch.setattr(BioRxiv, "_get_json", lambda *args, **kwargs: {"messages": []})
    result = await page(paper_search_app, "biorxiv", {})
    assert result["items"] == []
    assert result["total_results"] is result["total_pages"] is None


@settings(max_examples=36, deadline=None)
@given(
    size=st.integers(min_value=0, max_value=650),
    batch=st.sampled_from([30, 100]),
    stride=st.integers(min_value=1, max_value=12),
    offset=st.integers(min_value=0, max_value=200),
    limit=st.integers(min_value=1, max_value=100),
)
async def test_provider_pages_match_bounded_source_slice(size, batch, stride, offset, limit):
    matches = range(0, size, stride)
    with pytest.MonkeyPatch.context() as patch:
        calls = setup_provider(patch, size, batch, lambda n: {"count": n, "total": size}, matches=matches)
        items, total, error = await asyncio.to_thread(BioRxiv.search_biorxiv, "matching", offset=offset, limit=limit)
    expected = range(0, min(size, batch * 5), stride)[offset : offset + limit]
    assert error is None
    assert [item["doi"] for item in items] == [f"10.1101/{i}" for i in expected]
    assert [cursor for _, cursor, _ in calls] == [i * batch for i in range(len(calls))]
    assert len(calls) <= 5
    if total is not None:
        assert total == len(matches)


@pytest.mark.parametrize("route", ["medrxiv", "biorxiv-pubs"])
async def test_short_raw_batches_follow_explicit_total_and_unaligned_offset(monkeypatch, paper_search_app, route):
    calls = setup_provider(monkeypatch, 126, 7, lambda n: {"count": n, "total": 126})
    result = await page(paper_search_app, route, {}, 2, 13)
    key = "biorxiv_doi" if "pubs" in route else "doi"
    assert [item[key] for item in result["items"]] == [f"10.1101/{i}" for i in range(13, 26)]
    assert result["total_results"] == 126
    assert result["pagination"]["has_more"] is True
    assert [cursor for _, cursor, _ in calls] == [13, 20]


async def test_sparse_matches_remain_reachable_after_short_upstream_page(monkeypatch, paper_search_app):
    calls = setup_provider(monkeypatch, 18, 7, lambda n: {"count": n, "total": 18}, matches={1, 15})
    result = await page(paper_search_app, "biorxiv", {"q": "matching"}, size=2)
    assert [item["doi"] for item in result["items"]] == ["10.1101/1", "10.1101/15"]
    assert result["total_results"] == 2
    assert result["pagination"]["has_more"] is False
    assert [cursor for _, cursor, _ in calls] == [0, 7, 14]
