"""Check the contents of Watchlist feeds through the same routes users call."""

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.api.v1.endpoints import collections_feeds, watchlists
from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.exceptions import WatchlistFeedValidationError
from tldw_Server_API.app.core.Watchlists import feed_validation

BASE = "https://feeds.example.org"
SOURCES = "/watchlists/sources"
RSS = b'<rss version="2.0"><channel><title>Empty</title></channel></rss>'
ATOM = b'<feed xmlns="http://www.w3.org/2005/Atom"><title>Empty</title></feed>'
RDF = b"""<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
    xmlns="http://purl.org/rss/1.0/"><channel rdf:about="urn:feed"><title>News</title></channel>
    <item rdf:about="urn:one"><title>One</title><link>https://example.org/one</link></item></rdf:RDF>"""
HTML = b'<html><head><link rel="alternate" type="application/rss+xml" href="/rss"/></head><body/></html>'


@pytest.fixture
def offline_feed_documents(monkeypatch):
    """Exercise the real validator against an in-memory publisher."""
    documents = {
        "/news": (200, RSS),
        "/atom": (200, ATOM),
        "/rdf": (200, RDF),
        "/website.xml": (200, HTML),
        "/unrelated": (200, b"<document><item><title>One</title></item></document>"),
        "/malformed": (200, b"<rss><channel>"),
        "/no-channel": (200, b"<rss/>"),
        "/wrong-namespace": (200, b'<feed xmlns="urn:unrelated"/>'),
        "/gone": (404, RSS),
        "/oversized": (200, RSS + b" " * 1024),
    }
    fetched = []

    def publish(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        fetched.append(str(request.url))
        if path == "/redirect":
            return httpx.Response(301, headers={"location": "/atom"})
        if path == "/blocked-redirect":
            return httpx.Response(302, headers={"location": "https://blocked.example.org/feed"})
        if path == "/timeout":
            raise httpx.ReadTimeout("publisher unavailable")
        if path == "/latin":
            xml = "<rss><channel><item><title>Café</title></item></channel></rss>"
            return httpx.Response(
                200, content=xml.encode("latin-1"), headers={"content-type": "text/xml; charset=iso-8859-1"}
            )
        status, body = documents[path]
        # The body decides. Both legitimate feeds and HTML can be mislabeled.
        mime = "application/rss+xml" if path == "/website.xml" else "text/plain"
        return httpx.Response(status, content=body, headers={"content-type": mime})

    transport = httpx.MockTransport(publish)
    create_async_client = http_client.create_async_client

    def create_publisher_client(**kwargs) -> httpx.AsyncClient:
        return create_async_client(transport=transport, **kwargs)

    monkeypatch.setattr(http_client, "create_async_client", create_publisher_client)

    async def fetch_for_preview(*, url, **_kwargs):
        async with create_publisher_client() as client:
            return await client.get(url)

    monkeypatch.setattr(http_client, "afetch", fetch_for_preview)
    monkeypatch.setenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE", "0")
    monkeypatch.setenv("WORKFLOWS_EGRESS_PROFILE", "permissive")
    monkeypatch.setenv("WORKFLOWS_EGRESS_ALLOWLIST", "feeds.example.org,blocked.example.org")
    monkeypatch.setenv("WORKFLOWS_EGRESS_DENYLIST_EDITOR", "blocked.example.org")
    return fetched


@pytest.fixture
def client(tmp_path, monkeypatch, offline_feed_documents):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    app = FastAPI()
    app.include_router(watchlists.router)
    app.include_router(collections_feeds.router)
    app.dependency_overrides[get_request_user] = lambda: User(id=7, username="reader", tenant_id="editor")
    monkeypatch.setattr(watchlists, "record_watchlist_source_created", lambda **_kw: None)
    monkeypatch.setattr(watchlists, "record_watchlist_source_updated", lambda **_kw: None)
    monkeypatch.setattr(watchlists, "record_companion_activity_events_bulk", lambda **_kw: None)
    with TestClient(app) as test_client:
        yield test_client


def source(path: str, kind: str = "rss") -> dict:
    return {"name": "News", "url": BASE + path, "source_type": kind}


@pytest.mark.unit
@given(st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=12))
def test_embedding_a_feed_in_an_unrelated_xml_document_does_not_make_it_a_feed(name):
    with pytest.raises(WatchlistFeedValidationError, match="RSS or Atom"):
        feed_validation.parse_feed_document(f"<doc_{name}>{RSS.decode()}</doc_{name}>")


@pytest.mark.unit
def test_accepts_xml_declared_encoding_and_rejects_unsafe_xml():
    latin1 = '<?xml version="1.0" encoding="iso-8859-1"?><rss><channel><title>Café</title></channel></rss>'
    assert feed_validation.parse_feed_document(latin1.encode("latin-1")).findtext("channel/title") == "Café"
    with pytest.raises(WatchlistFeedValidationError):
        feed_validation.parse_feed_document(
            b'<!DOCTYPE rss [<!ENTITY title "news">]><rss><channel>&title;</channel></rss>'
        )


@pytest.mark.integration
def test_oversized_feed_is_rejected_before_save(client, monkeypatch):
    monkeypatch.setattr(feed_validation, "_MAX_FEED_BYTES", 256)
    response = client.post(SOURCES, json=source("/oversized"))
    assert response.status_code == 422
    assert "limit" in response.json()["detail"]
    assert client.get(SOURCES).json()["total"] == 0


@pytest.mark.integration
@pytest.mark.parametrize("path", ["/website.xml", "/unrelated", "/malformed", "/no-channel", "/wrong-namespace"])
def test_rejects_non_feeds_before_saving(client, path):
    response = client.post(SOURCES, json=source(path))
    assert response.status_code == 422
    assert "RSS or Atom" in response.json()["detail"]
    assert client.get(SOURCES).json()["items"] == []


@pytest.mark.integration
@pytest.mark.parametrize("path", ["/news", "/atom", "/rdf", "/redirect"])
def test_accepts_supported_feeds_even_without_items_or_a_feed_suffix(client, path):
    response = client.post(SOURCES, json=source(path))
    assert response.status_code == 200, response.text
    assert response.json()["url"] == BASE + path


@pytest.mark.integration
@pytest.mark.parametrize("path", ["/timeout", "/gone", "/blocked-redirect"])
def test_failed_verification_is_actionable_and_creates_no_source(client, offline_feed_documents, path):
    response = client.post(SOURCES, json=source(path))
    assert response.status_code == 422
    assert "feed" in response.json()["detail"].lower()
    assert "choose Website" not in response.json()["detail"]
    assert all("blocked.example.org" not in url for url in offline_feed_documents)
    assert client.get(SOURCES).json()["total"] == 0


@pytest.mark.integration
def test_source_edits_only_validate_a_changed_feed_and_preserve_the_saved_source(client, offline_feed_documents):
    site = client.post(SOURCES, json=source("/website.xml", "site")).json()
    assert not offline_feed_documents
    site_url = f"{SOURCES}/{site['id']}"
    assert client.patch(site_url, json={"source_type": "rss"}).status_code == 422
    assert client.get(site_url).json()["source_type"] == "site"
    feed = client.patch(site_url, json={"source_type": "rss", "url": BASE + "/news"}).json()
    assert feed["url"] == BASE + "/news"
    offline_feed_documents.clear()
    assert client.patch(site_url, json={**source("/news"), "name": "Renamed"}).status_code == 200
    assert not offline_feed_documents
    assert client.patch(site_url, json={"url": BASE + "/website.xml", "name": "Bad edit"}).status_code == 422
    saved = client.get(site_url).json()
    assert (saved["url"], saved["name"]) == (BASE + "/news", "Renamed")


@pytest.mark.integration
def test_source_changed_during_validation_keeps_the_newer_url_and_type(client, monkeypatch):
    saved = client.post(SOURCES, json=source("/news", "site")).json()
    path = f"{SOURCES}/{saved['id']}"
    validate = watchlists.feed_validation_error

    async def validate_while_another_edit_finishes(url, tenant_id):
        db = watchlists.WatchlistsDatabase.for_user(user_id=7)
        db.update_source(saved["id"], {"url": BASE + "/website.xml"})
        return await validate(url, tenant_id)

    monkeypatch.setattr(watchlists, "feed_validation_error", validate_while_another_edit_finishes)
    assert client.patch(path, json={"source_type": "rss"}).status_code == 409
    latest = client.get(path).json()
    assert (latest["url"], latest["source_type"]) == (BASE + "/website.xml", "site")


@pytest.mark.integration
@pytest.mark.parametrize("batch", ["bulk", "import"])
def test_mixed_import_reports_each_result_in_order(client, batch):
    entries = [source("/website.xml"), source("/atom"), source("/gone")]
    if batch == "bulk":
        response = client.post(f"{SOURCES}/bulk", json={"sources": entries})
    else:
        outlines = "".join(f'<outline xmlUrl="{entry["url"]}"/>' for entry in entries)
        file = ("feeds.opml", f"<opml><body>{outlines}</body></opml>", "application/xml")
        response = client.post(f"{SOURCES}/import", files={"file": file})
    assert response.status_code == 200, response.text
    result = response.json()
    assert (result["created"], result["errors"]) == (1, 2)
    assert [item["status"] for item in result["items"]] == ["error", "created", "error"]
    assert "RSS or Atom" in result["items"][0]["error"]
    assert [item["url"] for item in client.get(SOURCES).json()["items"]] == [BASE + "/atom"]


@pytest.mark.integration
def test_batch_checks_a_repeated_url_once_and_allows_the_same_url_as_a_website(client, offline_feed_documents):
    response = client.post(
        f"{SOURCES}/bulk",
        json={
            "sources": [
                source("/website.xml"),
                source("/website.xml", "site"),
                source("/website.xml"),
            ]
        },
    )
    assert [item["status"] for item in response.json()["items"]] == ["error", "created", "error"]
    assert offline_feed_documents == [BASE + "/website.xml"]


@pytest.mark.integration
def test_bulk_distinguishes_a_new_feed_from_a_reused_feed(client):
    response = client.post(f"{SOURCES}/bulk", json={"sources": [source("/news"), source("/news")]})
    items = response.json()["items"]
    assert [item["was_created"] for item in items] == [True, False]
    assert items[0]["id"] == items[1]["id"]


@pytest.mark.integration
def test_setup_can_detach_only_the_membership_it_created_for_a_reused_feed(client):
    original = client.post("/watchlists", json={"name": "Original"}).json()["id"]
    setup = client.post("/watchlists", json={"name": "Setup"}).json()["id"]
    feed = client.post(SOURCES, json={**source("/news"), "watchlist_id": original}).json()

    payload = {"sources": [{**source("/news"), "watchlist_id": setup}, source("/website.xml")]}
    first = client.post(f"{SOURCES}/bulk", json=payload).json()
    assert first["items"][0]["was_created"] is False
    assert first["items"][0]["was_attached"] is True
    assert first["items"][1]["status"] == "error"
    replay = client.post(f"{SOURCES}/bulk", json=payload).json()
    assert replay["items"][0]["was_attached"] is False

    url = f"/watchlists/{setup}/sources/{feed['id']}"
    assert client.delete(url).status_code == 204
    assert client.delete(url).status_code == 204
    assert client.delete(f"/watchlists/99999/sources/{feed['id']}").status_code == 404
    kept = client.get(f"{SOURCES}/{feed['id']}").json()
    assert kept["watchlist_ids"] == [original]
    assert kept["url"] == BASE + "/news"


@pytest.mark.integration
def test_single_create_reports_whether_a_reused_feed_joined_the_watchlist(client):
    first = client.post(SOURCES, json=source("/news")).json()
    watchlist = client.post("/watchlists", json={"name": "Setup"}).json()["id"]
    reused = client.post(SOURCES, json={**source("/news"), "watchlist_id": watchlist}).json()
    assert reused["id"] == first["id"]
    assert (reused["was_created"], reused["was_attached"]) == (False, True)


@pytest.mark.integration
def test_opml_rechecks_a_legacy_feed_before_adding_it_to_another_watchlist(client, offline_feed_documents):
    db = watchlists.WatchlistsDatabase.for_user(user_id=7)
    db.ensure_schema()
    legacy = db.create_source(name="Old RSS source", url=BASE + "/website.xml", source_type="rss")
    target = client.post("/watchlists", json={"name": "New watchlist"}).json()["id"]
    opml = ("feeds.opml", f'<opml><body><outline xmlUrl="{legacy.url}"/></body></opml>', "application/xml")
    replay = client.post(f"{SOURCES}/import", files={"file": opml}).json()
    assert replay["items"][0]["status"] == "skipped"
    assert offline_feed_documents == []
    added = client.post(f"{SOURCES}/import", data={"watchlist_id": target}, files={"file": opml}).json()
    assert added["items"][0]["status"] == "error"
    assert target not in client.get(f"{SOURCES}/{legacy.id}").json()["watchlist_ids"]


@pytest.mark.integration
def test_opml_does_not_attach_a_source_edited_during_validation(client, monkeypatch):
    saved = client.post(SOURCES, json=source("/news")).json()
    target = client.post("/watchlists", json={"name": "Other watchlist"}).json()["id"]
    validate = watchlists.feed_validation_errors

    async def validate_while_another_edit_finishes(urls, tenant_id):
        reasons = await validate(urls, tenant_id)
        db = watchlists.WatchlistsDatabase.for_user(user_id=7)
        db.update_source(saved["id"], {"url": BASE + "/website.xml", "source_type": "site"})
        return reasons

    monkeypatch.setattr(watchlists, "feed_validation_errors", validate_while_another_edit_finishes)
    opml = ("feeds.opml", f'<opml><body><outline xmlUrl="{saved["url"]}"/></body></opml>', "application/xml")
    result = client.post(f"{SOURCES}/import", data={"watchlist_id": target}, files={"file": opml}).json()
    assert result["items"][0]["status"] == "error"
    assert target not in client.get(f"{SOURCES}/{saved['id']}").json()["watchlist_ids"]


@pytest.mark.integration
def test_feed_with_transport_charset_can_be_added_and_read(client):
    assert client.post(SOURCES, json=source("/latin")).status_code == 200
    preview = client.post(f"{SOURCES}/test", json=source("/latin")).json()
    assert preview["items"][0]["title"] == "Café"


@pytest.mark.integration
def test_an_existing_rss_url_cannot_be_silently_added_as_a_website(client):
    saved = client.post(SOURCES, json=source("/news")).json()
    target = client.post("/watchlists", json={"name": "Second watchlist"}).json()["id"]
    response = client.post(SOURCES, json={**source("/news", "site"), "watchlist_id": target})
    assert response.status_code == 409
    assert "existing source" in response.json()["detail"]
    assert target not in client.get(f"{SOURCES}/{saved['id']}").json()["watchlist_ids"]


@pytest.mark.integration
def test_collections_cannot_create_an_invalid_watchlist_feed_or_job(client):
    response = client.post("/collections/feeds", json={"name": "Home", "url": BASE + "/website.xml"})
    assert response.status_code == 422
    assert client.get(SOURCES).json()["total"] == 0
    assert client.get("/watchlists/jobs").json()["total"] == 0


@pytest.mark.integration
def test_collections_cannot_replace_a_saved_feed_with_a_webpage(client, monkeypatch):
    monkeypatch.setattr(
        "tldw_Server_API.app.services.workflows_scheduler.register_watchlist_schedule", lambda *args, **kwargs: None
    )
    monkeypatch.setattr("tldw_Server_API.app.core.Personalization.record_watchlist_source_created", lambda **kwargs: None)
    created = client.post("/collections/feeds", json={"name": "News", "url": BASE + "/news", "active": False})
    assert created.status_code == 200, created.text
    path = f"/collections/feeds/{created.json()['id']}"
    response = client.patch(path, json={"url": BASE + "/website.xml"})
    assert response.status_code == 422
    assert client.get(path).json()["url"] == BASE + "/news"


@pytest.mark.integration
def test_draft_preview_explains_a_webpage_and_can_read_an_rdf_entry(client):
    bad = client.post(f"{SOURCES}/test", json=source("/website.xml")).json()
    assert bad["diagnostics"]["fetch_error"] == "This is a web page, not a feed"
    empty = client.post(f"{SOURCES}/test", json=source("/news")).json()
    assert empty["total"] == 0 and empty["diagnostics"]["fetch_error"] is None
    rdf = client.post(f"{SOURCES}/test", json=source("/rdf")).json()
    assert [(item["title"], item["url"]) for item in rdf["items"]] == [("One", "https://example.org/one")]
