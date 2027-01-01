"""Verify bounded PDF lookup through the viXra lookup and ingestion routes."""

from contextlib import contextmanager
from unittest.mock import AsyncMock

import httpx
import pytest

from tldw_Server_API.app.api.v1.endpoints import paper_search
from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.Third_Party import Vixra
from tldw_Server_API.app.core.Utils import egress

VID = "1901.0001"
LANDING = f"https://vixra.org/abs/{VID}"
DECLARED = "https://vixra.org/pdf/declared.pdf"


class ProbeBody(httpx.SyncByteStream):
    """A server ignores Range and offers more bytes if the caller keeps reading."""

    def __init__(self, prefix):
        self.prefix = prefix
        self.read_bytes = 0
        self.closed = False

    def __iter__(self):
        for piece in (self.prefix[:2], self.prefix[2:]):
            self.read_bytes += len(piece)
            yield piece
        raise AssertionError("the verification probe continued into the response body")

    def close(self):
        self.closed = True


def _static_fetch(status: int, text: str = ""):
    def _fetch(**kwargs):
        return httpx.Response(status, text=text)

    return _fetch


@pytest.mark.parametrize("route", ["by-id", "ingest"])
@pytest.mark.parametrize("has_pdf", [False, True])
@pytest.mark.asyncio
async def test_vixra_checks_declared_pdf_with_bounded_read(route, has_pdf, monkeypatch, paper_search_app):
    landing = []
    probes = []
    bodies = []
    html = "<html><a href='/pdf/declared.pdf'>Download</a></html>"

    def fetch(**kwargs):
        landing.append(kwargs["url"])
        return httpx.Response(200, text=html)

    @contextmanager
    def stream(**kwargs):
        url = kwargs["url"]
        probes.append(url)
        body = ProbeBody(b"%PDF-" if has_pdf and url == DECLARED else b"<html")
        bodies.append(body)
        with_body = httpx.Response(200, headers={"content-type": "application/pdf"}, stream=body)
        try:
            yield with_body
        finally:
            with_body.close()

    downloads = []

    # Keep both real egress checks and the atomic downloader. Stub only DNS
    # and the two transports (async range preflight, synchronous full GET).
    # The two lists are unioned. Do not inherit additional hosts from the developer shell.
    monkeypatch.setenv(egress.GLOBAL_ALLOWLIST_ENV, "")
    monkeypatch.setenv(egress.ALLOWLIST_ENV, "vixra.org")
    monkeypatch.setenv(egress.PROFILENAME, "strict")
    monkeypatch.setenv(egress.BLOCK_PRIVATE_ENV, "1")
    monkeypatch.setattr(egress, "_resolve_host_ips", lambda *_args, **_kwargs: ["93.184.216.34"])
    preflight = AsyncMock(return_value=httpx.Response(206, headers={"content-type": "application/pdf"}))

    def download(request):
        assert request.method == "GET" and request.url.host == "93.184.216.34"  # nosec B101 -- pytest DNS pin.
        downloads.append(str(request.url.copy_with(host=request.headers["host"])))
        return httpx.Response(200, content=b"%PDF-offline")

    class _FakeMediaWriter:
        def add_media_with_keywords(self, **kwargs):
            return 3, "paper-uuid", "stored"

    process = AsyncMock(return_value={"content": "paper"})
    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib

    monkeypatch.setattr(Vixra, "fetch", fetch)
    monkeypatch.setattr(Vixra, "stream_response", stream, raising=False)
    monkeypatch.setattr(http_client, "_aiohttp_request_io", preflight)
    monkeypatch.setattr(PDF_Processing_Lib, "process_pdf_task", process)
    paper_search_app.dependency_overrides[paper_search.get_media_db_for_user] = _FakeMediaWriter
    with httpx.Client(transport=httpx.MockTransport(download)) as transport:
        monkeypatch.setattr(http_client, "_get_httpx_client", lambda **_kwargs: transport)
        async with (
            http_client.create_aiohttp_session() as session,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=paper_search_app), base_url="http://test") as client,
        ):
            monkeypatch.setattr(http_client, "_get_aiohttp_session", lambda: session)
            method = client.post if route == "ingest" else client.get
            reply = await method(f"/api/v1/paper-search/vixra/{route}", params={"vid": VID, "perform_chunking": False})
    if route == "ingest" and has_pdf:
        preflight.assert_awaited_once()
        request = preflight.await_args.kwargs
        assert request["url"] == DECLARED and request["headers"]["Range"] == "bytes=0-0"  # nosec B101 -- pytest preflight.
        assert process.await_args.kwargs["file_bytes"] == b"%PDF-offline"  # nosec B101 -- pytest transfer.
    else:
        preflight.assert_not_awaited()
    assert landing == [LANDING]
    assert probes[0] == DECLARED
    assert all(body.closed and body.read_bytes == 5 for body in bodies)
    if has_pdf:
        assert probes == [DECLARED]
    if route == "ingest":
        assert reply.status_code == (200 if has_pdf else 404)
        assert len(downloads) == process.await_count == int(has_pdf)
        if has_pdf:
            assert downloads == [DECLARED]
            assert reply.json() == {"message": "stored", "media_id": 3, "media_uuid": "paper-uuid"}
        else:
            assert reply.json()["detail"] == "viXra PDF not found for ID"
    else:
        assert reply.status_code == 200
        assert reply.json()["title"]
        assert reply.json()["pdf_url"] == (DECLARED if has_pdf else None)


@pytest.mark.parametrize(
    "status,expected,expected_detail,expect_probes",
    [
        (404, 404, "viXra item not found", True),
        (410, 404, "viXra item not found", True),
        (503, 503, "Upstream provider request failed", False),
    ],
)
@pytest.mark.asyncio
async def test_vixra_reports_absent_or_unavailable_provider(
    status, expected, expected_detail, expect_probes, monkeypatch, paper_search_app
):
    probes = []
    monkeypatch.setattr(Vixra, "fetch", _static_fetch(status))

    @contextmanager
    def absent(**kwargs):
        probes.append(kwargs["url"])
        yield httpx.Response(404)

    monkeypatch.setattr(Vixra, "stream_response", absent, raising=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=paper_search_app), base_url="http://test") as client:
        reply = await client.get("/api/v1/paper-search/vixra/by-id", params={"vid": VID})
    assert reply.status_code == expected
    assert reply.json()["detail"] == expected_detail
    expected_probes = (
        [f"https://vixra.org/pdf/{VID}.pdf", *(f"https://vixra.org/pdf/{VID}v{n}.pdf" for n in range(1, 6))]
        if expect_probes
        else []
    )
    assert probes == expected_probes


def test_vixra_uses_citation_metadata_and_closes_redirects(monkeypatch):
    page = """<meta content="Paper &amp; methods" name="Citation_Title">
              <meta content="Ana" name="citation_author"><meta name="citation_date" content="2019">
              <meta content="https://vixra.org/pdf/declared.pdf" name="citation_pdf_url">
              <a href="/pdf/other.pdf">Mirror</a>"""
    monkeypatch.setattr(Vixra, "fetch", _static_fetch(200, page))
    hops = []
    body = ProbeBody(b"%PDF-")

    @contextmanager
    def stream(**kwargs):
        hops.append(kwargs["url"])
        assert kwargs["headers"]["Range"] == "bytes=0-4"
        response = (
            httpx.Response(302, headers={"location": "file.pdf"})
            if len(hops) == 1
            else httpx.Response(206, stream=body)
        )
        try:
            yield response
        finally:
            response.close()

    monkeypatch.setattr(Vixra, "stream_response", stream)
    item, err = Vixra.get_vixra_by_id(VID)
    assert err is None and hops == [DECLARED, "https://vixra.org/pdf/file.pdf"]
    assert (item["title"], item["authors"], item["pub_date"], item["pdf_url"]) == (
        "Paper & methods",
        "Ana",
        "2019",
        DECLARED,
    )
    assert body.closed and body.read_bytes == 5


def test_vixra_verifies_legacy_versioned_pdf_when_abstract_is_missing(monkeypatch):
    monkeypatch.setattr(Vixra, "fetch", _static_fetch(404))
    checked = []
    expected = f"https://vixra.org/pdf/{VID}v1.pdf"

    @contextmanager
    def stream(**kwargs):
        checked.append(kwargs["url"])
        response = httpx.Response(200, stream=ProbeBody(b"%PDF-")) if kwargs["url"] == expected else httpx.Response(404)
        try:
            yield response
        finally:
            response.close()

    monkeypatch.setattr(Vixra, "stream_response", stream)
    item, err = Vixra.get_vixra_by_id(VID)
    assert err is None and item["title"] and item["pdf_url"] == expected
    assert checked == [f"https://vixra.org/pdf/{VID}.pdf", expected]


def test_vixra_distinguishes_pdf_provider_outage_from_a_missing_pdf(monkeypatch):
    monkeypatch.setattr(Vixra, "fetch", _static_fetch(200, "<h1>Known</h1>"))

    @contextmanager
    def unavailable(**kwargs):
        yield httpx.Response(503)

    monkeypatch.setattr(Vixra, "stream_response", unavailable)
    assert Vixra.get_vixra_by_id(VID) == (None, "viXra HTTP error: 503")


@pytest.mark.parametrize("has_stale_meta", [False, True])
def test_vixra_does_not_ingest_a_cited_paper_before_the_requested_download(has_stale_meta, monkeypatch):
    other = "https://vixra.org/pdf/1812.0001.pdf"
    own = f"https://vixra.org/pdf/{VID}v3.pdf"
    stale = "https://vixra.org/pdf/outdated.pdf"
    meta = f'<meta name="citation_pdf_url" content="{stale}">' if has_stale_meta else ""
    page = f'{meta}<h1>Requested paper</h1><a href="{other}">Related paper</a><a href="{own}">PDF</a>'
    monkeypatch.setattr(Vixra, "fetch", _static_fetch(200, page))
    observed = []

    @contextmanager
    def stream(**kwargs):
        url = kwargs["url"]
        observed.append(url)
        response = httpx.Response(200, stream=ProbeBody(b"%PDF-")) if url in (own, other) else httpx.Response(404)
        try:
            yield response
        finally:
            response.close()

    monkeypatch.setattr(Vixra, "stream_response", stream)
    item, err = Vixra.get_vixra_by_id(VID)
    assert err is None and item["pdf_url"] == own
    assert observed == ([stale, own] if has_stale_meta else [own])


def test_vixra_probe_does_not_request_another_transport_chunk_after_the_signature(monkeypatch):
    class LargeChunks(httpx.SyncByteStream):
        def __init__(self):
            self.closed = False

        def __iter__(self):
            yield b"%PDF-" + b"x" * (65536 - 5)
            pytest.fail("the probe requested the rest of the ignored-range response")

        def close(self):
            self.closed = True

    body = LargeChunks()

    @contextmanager
    def stream(**kwargs):
        response = httpx.Response(200, stream=body)
        try:
            yield response
        finally:
            response.close()

    monkeypatch.setattr(Vixra, "stream_response", stream)
    assert Vixra._try_pdf(DECLARED, VID) == DECLARED
    assert body.closed


@pytest.mark.parametrize(
    "vid,redirect_target,matches",
    [
        (VID, "/pdf/1812.0001.pdf", False),
        (VID, "/pdf/1812%2E0001.pdf", False),
        (f"{VID}v3", f"/pdf/{VID}v2.pdf", False),
        (VID, f"/pdf/{VID}v4.pdf", True),
        (VID, "https://cdn.example.org/pdf/1812.0001.pdf", True),
    ],
    ids=["other-paper", "encoded-other-paper", "different-version", "own-version", "cdn-filename"],
)
def test_vixra_redirect_chain_checks_only_recognizable_provider_ids(vid, redirect_target, matches, monkeypatch):
    from urllib.parse import urljoin

    declared = "https://vixra.org/pdf/declared.pdf"
    hop = "https://vixra.org/pdf/next.pdf"
    target = urljoin(hop, redirect_target)
    own = f"https://vixra.org/pdf/{vid}.pdf"
    html = f'<meta name="citation_pdf_url" content="{declared}"><a href="{own}">PDF</a>'
    monkeypatch.setattr(Vixra, "fetch", _static_fetch(200, html))
    seen = []
    closed = []

    @contextmanager
    def stream(**kwargs):
        url = kwargs["url"]
        seen.append(url)
        if url == declared:
            response = httpx.Response(302, headers={"location": hop})
        elif url == hop:
            response = httpx.Response(302, headers={"location": redirect_target})
        else:
            response = httpx.Response(200, stream=ProbeBody(b"%PDF-"))
        try:
            yield response
        finally:
            response.close()
            closed.append(url)

    monkeypatch.setattr(Vixra, "stream_response", stream)
    paper, error = Vixra.get_vixra_by_id(vid)
    assert (error, paper["pdf_url"]) == (None, declared if matches else own)
    assert seen == [declared, hop, target if matches else own]
    assert closed == seen
