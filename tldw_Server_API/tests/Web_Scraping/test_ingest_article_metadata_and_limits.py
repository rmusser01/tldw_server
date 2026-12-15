"""Article metadata and sitemap limits through the public, nonpersisting media route."""

import json
from types import SimpleNamespace

import pytest
from fastapi import BackgroundTasks, Request

from tldw_Server_API.app.api.v1.endpoints.media import ingest_web_content as endpoint
from tldw_Server_API.app.api.v1.schemas.media_request_models import IngestWebContentRequest
from tldw_Server_API.app.core.Web_Scraping.orchestration import article
from tldw_Server_API.app.core.Web_Scraping.runtime import DefaultFetchClient, FetchResponse
from tldw_Server_API.app.services import web_scraping_service as service

pytestmark = pytest.mark.integration
ROUTE = "/api/v1/media/ingest-web-content"
# Numeric public address avoids DNS. The fixture handles every fetch in-process.
BASE = "https://93.184.216.34"
MAP = BASE + "/sitemap.xml"
FIRST, SECOND, MISSING = (BASE + "/" + name for name in ("first", "second", "missing"))
FAIL = BASE + "/failure"


def page(label, *, metadata=True):
    body = f"Full article body for {label}."
    node = {"@type": "Article", "articleBody": body}
    if metadata:
        node.update(headline=f"Headline {label}", author={"@type": "Person", "name": f"Writer {label}"})
    return (
        f'<html><head><script type="application/ld+json">{json.dumps(node)}</script></head><body>{body}</body></html>'
    )


@pytest.fixture
def site(monkeypatch):
    config = {
        "web_scraper": {
            "web_scraper_default_backend": "httpx",
            "web_scraper_respect_robots": False,
            "web_crawl_max_pages": 1,
        }
    }
    monkeypatch.setenv("WEB_BROWSER_TRANSPORT_MODE", "disabled")
    monkeypatch.setattr(service, "load_and_log_configs", lambda: config)
    monkeypatch.setattr(article, "load_and_log_configs", lambda: config)
    state = SimpleNamespace(urls=[FIRST, SECOND], status=200, fetches=[])

    def fetch(_client, request):
        state.fetches.append(request.url)
        if request.url == MAP:
            items = "".join(f"<url><loc>{url}</loc></url>" for url in state.urls)
            text = f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{items}</urlset>'
            return FetchResponse(url=MAP, status=state.status, text=text)
        if request.url == FAIL:
            return FetchResponse(url=FAIL, status=404)
        labels = {FIRST: "First", SECOND: "Second", MISSING: "Missing"}
        return FetchResponse(
            url=request.url, status=200, text=page(labels[request.url], metadata=request.url != MISSING)
        )

    monkeypatch.setattr(DefaultFetchClient, "fetch", fetch)
    monkeypatch.setattr(service, "analyze", lambda *, input_data, **kwargs: f"Summary of {input_data}")
    return state


def post(client, urls, **options):
    return client.post(ROUTE, json={"urls": urls, "perform_chunking": False, "perform_analysis": False, **options})


@pytest.mark.parametrize(
    ("options", "expected"), [({}, [FIRST]), ({"max_pages": 1}, [FIRST]), ({"max_pages": 2}, [FIRST, SECOND])]
)
def test_sitemap_caps_fetches_before_summary(client_with_single_user, site, options, expected):
    client, _ = client_with_single_user
    response = post(client, [MAP], scrape_method="sitemap", perform_analysis=True, api_name="openai", **options)
    assert response.status_code == 200
    articles = response.json()["results"]
    assert site.fetches == [MAP, *expected]
    assert [item["url"] for item in articles] == expected
    for item in articles:
        label = item["url"].rsplit("/", 1)[1].title()
        assert item["title"] == f"Headline {label}"
        assert item["content"] == f"Full article body for {label}."
        assert item["analysis"] == f"Summary of {item['content']}"


@pytest.mark.parametrize("upstream_status", [200, 503])
def test_empty_sitemap_distinguishes_failed_fetch(client_with_single_user, site, upstream_status):
    client, _ = client_with_single_user
    site.urls, site.status = [], upstream_status
    response = post(client, [MAP], scrape_method="sitemap")
    if upstream_status == 200:
        assert response.status_code == 200
        assert response.json()["status"] == "warning"
        assert response.json()["results"] == []
        assert response.json()["crawl_outcome"]["state"] == "completed"
    else:
        assert response.status_code >= 500
        assert response.json()["detail"]["crawl_outcome"]["state"] == "failed"


@pytest.mark.parametrize(
    ("overrides", "first_metadata"),
    [
        ({}, ("Headline First", "Writer First")),
        ({"titles": [], "authors": []}, ("Headline First", "Writer First")),
        ({"titles": [""], "authors": [" "]}, ("Headline First", "Writer First")),
        ({"titles": ["Override"], "authors": ["Byline"]}, ("Override", "Byline")),
    ],
)
def test_individual_keeps_extracted_fields_and_fills_missing_metadata(
    client_with_single_user, site, overrides, first_metadata
):
    client, _ = client_with_single_user
    response = post(client, [FIRST, SECOND, MISSING], **overrides)
    assert response.status_code == 200
    articles = response.json()["results"]
    assert [(a["title"], a["author"]) for a in articles] == [
        first_metadata,
        ("Headline Second", "Writer Second"),
        ("Untitled", "Unknown"),
    ]


async def test_short_overrides_keep_the_request_and_failed_url_positions(site):
    request = IngestWebContentRequest(
        urls=[FIRST, FAIL, SECOND],
        titles=["First override"],
        authors=["First byline", "Never applied"],
        keywords=["first"],
        perform_analysis=False,
        perform_chunking=False,
    )
    original = request.model_dump()
    response = await endpoint.ingest_web_content(
        request,
        Request({"type": "http"}),
        BackgroundTasks(),
        db=SimpleNamespace(),
        usage_log=SimpleNamespace(),
        current_user=SimpleNamespace(id=1),
    )
    assert request.model_dump() == original
    assert [(a["url"], a["title"], a["author"], a["keywords"]) for a in response["results"]] == [
        (FIRST, "First override", "First byline", "first"),
        (SECOND, "Headline Second", "Writer Second", "no_keyword_set"),
    ]


def test_sitemap_reports_summary_provider_failure_with_extracted_article(client_with_single_user, site, monkeypatch):
    client, _ = client_with_single_user
    monkeypatch.setattr(service, "analyze", lambda **kwargs: "Error: summarizer unavailable")
    response = post(client, [MAP], scrape_method="sitemap", perform_analysis=True, api_name="openai")
    assert response.status_code == 200
    (item,) = response.json()["results"]
    assert (item["url"], item["title"], item["content"]) == (FIRST, "Headline First", "Full article body for First.")
    assert item["analysis"] is None
    assert item["analysis_status"] == "failed"
