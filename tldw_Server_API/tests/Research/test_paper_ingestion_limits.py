"""Paper downloads and batch admission under the mounted HTTP contract."""

import asyncio
import tempfile
from unittest.mock import AsyncMock
from uuid import UUID

import httpx
import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints import paper_search as papers
from tldw_Server_API.app.api.v1.schemas.paper_search_schemas import IngestBatchResultItem
from tldw_Server_API.app.core import http_client

pytestmark = pytest.mark.asyncio
URL = "https://93.184.216.34/article.pdf"
BATCH = "/api/v1/paper-search/ingest/batch"


class Stream(httpx.AsyncByteStream):
    """A response that records consumption, cancellation and early cleanup."""

    def __init__(self, *parts: bytes, pause: bool = False):
        self.parts = parts
        self.pause = pause
        self.started = asyncio.Event()
        self.closed = False
        self.reads = 0

    async def __aiter__(self):
        self.started.set()
        if self.pause:
            await asyncio.Event().wait()
        for part in self.parts:
            await asyncio.sleep(0)
            self.reads += 1
            yield part

    async def aclose(self):
        self.closed = True


@pytest.fixture
async def transport(monkeypatch, tmp_path):
    """Exercise shared bounded HTTPX handling without external requests."""
    staging = tmp_path / "staging"
    staging.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(staging))
    requests = []
    responses = []
    original = http_client.afetch

    async def respond(request):
        requests.append(request)
        return responses.pop(0)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:

        async def request(**kwargs):
            kwargs.update(client=client, retry=http_client.RetryPolicy(attempts=1))
            return await original(**kwargs)

        monkeypatch.setattr(http_client, "afetch", request)
        monkeypatch.setattr(http_client, "adownload", AsyncMock(side_effect=AssertionError("second transfer")))
        monkeypatch.setattr(papers, "_paper_pdf_limit_bytes", lambda: 12, raising=False)
        yield responses, requests
    assert not list(staging.iterdir())


@pytest.mark.parametrize(
    ("status", "headers", "body", "strict", "expected"),
    [
        (200, {"Content-Length": "13"}, b"%PDF-small", False, 413),
        (200, {}, b"%PDF-12345678", False, 413),
        (200, {"Content-Length": "4"}, b"%PDF-12345678", False, 413),
        (404, {}, b"unknown", False, 502),
        (200, {}, b"", False, 502),
        (200, {"Content-Type": "application/pdf"}, b"<html>", False, 415),
        (200, {"Content-Type": "text/plain"}, b"%PDF-small", True, 415),
    ],
)
async def test_reject_invalid_download(transport, status, headers, body, strict, expected):
    replies, requests = transport
    stream = Stream(body[:6], body[6:], b"")
    replies.append(httpx.Response(status, headers=headers, stream=stream))
    with pytest.raises(HTTPException) as error:
        await papers._download_pdf_bytes(URL, enforce_pdf=strict)
    assert error.value.status_code == expected
    assert stream.closed and len(requests) == 1
    if len(body) > 12:
        assert stream.reads < 3


async def test_one_bounded_download_keeps_headers_and_permissive_mime(transport):
    replies, requests = transport
    stream = Stream(b"%PDF-", b"1234567")
    replies.append(httpx.Response(200, headers={"Content-Type": "application/octet-stream"}, stream=stream))
    data = await papers._download_pdf_bytes(URL, headers={"X-Provider": "test"})
    assert data == b"%PDF-1234567"
    assert stream.closed and len(requests) == 1
    assert requests[0].headers["X-Provider"] == "test"
    assert "range" not in requests[0].headers


async def test_cancel_closes_stream_while_loop_is_responsive(transport):
    replies, requests = transport
    stream = Stream(pause=True)
    replies.append(httpx.Response(200, stream=stream))
    task = asyncio.create_task(papers._download_pdf_bytes(URL))
    try:
        await asyncio.wait_for(stream.started.wait(), 3)
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert stream.closed and len(requests) == 1


@pytest.fixture
async def batch(paper_search_app, monkeypatch):
    paper_search_app.dependency_overrides[get_media_db_for_user] = object
    calls = []

    async def ingest(item, payload, *args):
        calls.append((item, payload))
        return IngestBatchResultItem(
            doi=item["doi"], success=True, media_id=len(calls), media_uuid=UUID(int=len(calls))
        )

    monkeypatch.setattr(papers, "_process_batch_ingest_item", ingest)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=paper_search_app), base_url="http://test") as client:
        yield client, calls


@pytest.mark.parametrize(
    "options",
    [
        {"items": []},
        {"items": [{"doi": "test"}] * 26},
        {"items": [{}]},
        {"items": [{"pmcid": "PMC123", "arxiv_id": "1234.5678"}]},
        {"items": [{"arXiv": "1234.5678", "doi": "10.1234/a"}]},
        {"items": [{"arxiv_id": "   "}]},
        {"items": [{"doi": "x"}, {"pmcid": "y", "pdf_url": URL}]},
        {"chunk_size": 49},
        {"chunk_size": 4001},
        {"chunk_overlap": -1},
        {"chunk_overlap": 1001},
        {"chunk_size": 500, "chunk_overlap": 500},
        {"ocr_dpi": 71},
        {"ocr_dpi": 601},
        {"ocr_min_page_text_chars": -1},
        {"ocr_min_page_text_chars": 2001},
    ],
)
async def test_invalid_batch_never_starts_provider_work(batch, options):
    client, calls = batch
    response = await client.post(BATCH, json={"items": [{"doi": "10.1000/test"}], **options})
    assert response.status_code == 422
    assert not calls


async def test_bounded_batch_preserves_order_and_processing_defaults(batch):
    client, calls = batch
    ids = [f"10.1000/{i}" for i in range(25)]
    response = await client.post(BATCH, json={"items": [{"doi": key} for key in ids]})
    assert response.status_code == 200
    assert [result["doi"] for result in response.json()["results"]] == ids
    settings = calls[0][1]
    assert (settings.chunk_size, settings.chunk_overlap, settings.ocr_dpi, settings.ocr_min_page_text_chars) == (
        500,
        200,
        300,
        40,
    )


@pytest.mark.parametrize(
    "options",
    [
        {"chunk_size": 50, "chunk_overlap": 0, "ocr_dpi": 72, "ocr_min_page_text_chars": 0},
        {"chunk_size": 4000, "chunk_overlap": 1000, "ocr_dpi": 600, "ocr_min_page_text_chars": 2000},
        {"perform_chunking": False, "chunk_size": 100, "parser": None, "ocr_lang": None},
    ],
)
async def test_allowed_batch_edges_and_direct_provenance(batch, options):
    client, calls = batch
    items = [{"doi": " 10.1000/x ", "pdf_url": URL}, {"PMCID": "PMC123"}, {"arXiv": "2301.00001"}]
    response = await client.post(BATCH, json={"items": items, **options})
    assert response.status_code == 200
    assert calls[0][0]["doi"] == "10.1000/x"
    assert calls[0][0]["pdf_url"] == URL
    assert calls[1][0]["pmcid"] == "PMC123"
    assert calls[2][0]["arxiv_id"] == "2301.00001"


@pytest.mark.parametrize("configured, mib", [("0.5", 0.5), ("100", 50), ("bad", 50), ("nan", 50), ("-1", 50)])
async def test_media_pdf_limit_is_capped(monkeypatch, configured, mib):
    from tldw_Server_API.app.core import config

    monkeypatch.setattr(config, "get_config_value", lambda *args, **kwargs: configured)
    assert papers._paper_pdf_limit_bytes() == int(mib * 1024 * 1024)
