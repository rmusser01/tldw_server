"""Publication-year searches through the mounted paper API and captured provider HTTP requests."""

import httpx
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.Third_Party import _http_helpers
from tldw_Server_API.app.core.Third_Party._publication_years import publication_year_bounds

QUERY = "robotics OR climate"
ALL_YEARS = [1781, 2018, 2020, 2022, 2150]
# Golden wire representations from the providers' published search contracts.
CASES = [
    pytest.param(2020, None, {"start_year": "2020"}, "datefrom:2020-01-01",
                 {"query": f"({QUERY}) AND PUBYEAR > 2019"}, ("2020", "9999"), [2020, 2022, 2150], id="since"),
    pytest.param(None, 2020, {"end_year": "2020"}, "dateto:2020-12-31",
                 {"query": f"({QUERY}) AND PUBYEAR < 2021"}, ("0001", "2020"), [1781, 2018, 2020], id="through"),
    pytest.param(2018, 2020, {"start_year": "2018", "end_year": "2020"}, "datefrom:2018-01-01 dateto:2020-12-31",
                 {"query": QUERY, "date": "2018-2020"}, ("2018", "2020"), [2018, 2020], id="between"),
    pytest.param(2020, 2020, {"start_year": "2020", "end_year": "2020"}, "datefrom:2020-01-01 dateto:2020-12-31",
                 {"query": QUERY, "date": "2020-2020"}, ("2020", "2020"), [2020], id="equal"),
    pytest.param(2020, 2018, {"start_year": "2018", "end_year": "2020"}, "datefrom:2018-01-01 dateto:2020-12-31",
                 {"query": QUERY, "date": "2018-2020"}, ("2020", "2018"), [2018, 2020], id="reversed"),
    pytest.param(None, None, {}, "", {"query": QUERY}, None, ALL_YEARS, id="unfiltered"),
]


def _search_response(provider, years):
    """Emit each provider's search payload, using the publication year as a stable record ID."""
    if provider == "ieee":
        return {"total_records": len(years), "articles": [
            {"article_number": str(y), "title": str(y), "publication_year": y} for y in years
        ]}
    if provider == "springer":
        return {"result": [{"total": str(len(years))}], "records": [
            {"identifier": str(y), "title": str(y), "publicationDate": str(y)} for y in years
        ]}
    if provider == "scopus":
        return {"search-results": {"opensearch:totalResults": str(len(years)), "entry": [
            {"eid": str(y), "dc:title": str(y), "prism:coverDate": str(y)} for y in years
        ]}}
    return {"esearchresult": {"count": str(len(years)), "idlist": [str(y) for y in years]}}


@pytest.mark.parametrize("provider", ["ieee", "springer", "scopus", "pubmed"])
@pytest.mark.parametrize(("start", "end", "ieee", "springer", "scopus", "pubmed", "years"), CASES)
@pytest.mark.asyncio
async def test_mounted_publication_year_interval(
    paper_search_app, monkeypatch, provider, start, end, ieee, springer, scopus, pubmed, years,
):
    """Match the exact upstream search and return only its fixture records, before pagination."""
    for key in ("IEEE_API_KEY", "SPRINGER_NATURE_API_KEY", "ELSEVIER_API_KEY"):
        monkeypatch.setenv(key, "offline")
    expected = {
        "ieee": {"querytext": QUERY, **ieee},
        "springer": {"q": f"({QUERY}) {springer}" if springer else QUERY},
        "scopus": scopus,
        "pubmed": {"term": QUERY, **({"datetype": "pdat", "mindate": pubmed[0], "maxdate": pubmed[1]} if pubmed else {})},
    }[provider]
    if provider == "pubmed" and start is not None and end is not None and start > end:
        years = []  # PubMed historically receives reversed bounds unchanged and finds no records.

    captured = []

    def fetch(*, method, url, params, **kwargs):
        request = httpx.Request(method, url, params=params)
        wire = dict(request.url.params)
        if request.url.path.endswith("/esummary.fcgi"):
            ids = wire["id"].split(",")
            data = {"result": {"uids": ids, **{uid: {"title": uid, "pubdate": uid} for uid in ids}}}
        else:
            ignored = {"apikey", "api_key", "format", "start_record", "max_records", "p", "s", "start", "count",
                       "view", "db", "retmode", "retstart", "retmax", "sort"}
            actual = {key: value for key, value in wire.items() if key not in ignored}
            captured.append(actual)
            data = _search_response(provider, years if actual == expected else [])
        return httpx.Response(200, json=data, request=request)

    monkeypatch.setattr(_http_helpers, "fetch", fetch)
    monkeypatch.setattr(http_client, "fetch", fetch)
    params = {"q": QUERY}
    if start is not None:
        params["from_year"] = start
    if end is not None:
        params["to_year"] = end
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=paper_search_app), base_url="http://test") as client:
        response = await client.get(f"/api/v1/paper-search/{provider}", params=params)

    assert response.status_code == 200, response.text
    assert captured == [expected]
    body = response.json()
    assert [int(item["pub_date"]) for item in body["items"]] == years
    assert body["total_results"] == body["pagination"]["total"] == len(years)
    assert (body["query_echo"]["from_year"], body["query_echo"]["to_year"]) == (start, end)


@pytest.mark.parametrize(("provider", "filters", "wire_fields"), [
    ("ieee", {"authors": "Lee"}, {"querytext": "authors:Lee", "start_year": "2020"}),
    ("springer", {}, {"q": "datefrom:2020-01-01"}),
    ("scopus", {"open_access_only": True}, {"query": "PUBYEAR > 2019 AND OPENACCESS(1)"}),
])
@pytest.mark.asyncio
async def test_year_filter_without_keywords(paper_search_app, monkeypatch, provider, filters, wire_fields):
    for key in ("IEEE_API_KEY", "SPRINGER_NATURE_API_KEY", "ELSEVIER_API_KEY"):
        monkeypatch.setenv(key, "offline")
    captured = []

    def fetch(*, method, url, params, **kwargs):
        wire = httpx.Request(method, url, params=params).url.params
        captured.append({key: wire.get(key) for key in wire_fields})
        return httpx.Response(200, json=_search_response(provider, []))

    monkeypatch.setattr(_http_helpers, "fetch", fetch)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=paper_search_app), base_url="http://test") as client:
        response = await client.get(f"/api/v1/paper-search/{provider}", params={"from_year": 2020, **filters})
    assert response.status_code == 200
    assert captured == [wire_fields]


@given(start=st.none() | st.integers(1800, 2100), end=st.none() | st.integers(1800, 2100))
def test_optional_bounds_keep_missing_sides_and_preserve_provider_reversal(start, end):
    assert publication_year_bounds(start, end, sort_reversed=False) == (start, end)
    expected = (start, end) if None in (start, end) else (min(start, end), max(start, end))
    assert publication_year_bounds(start, end) == expected
