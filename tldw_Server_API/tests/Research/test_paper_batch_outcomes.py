"""Mounted paper batch outcomes and their independently committed Media rows."""

import asyncio
import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.DB_Management.media_db.media_database import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.repositories import MediaRepository
from tldw_Server_API.app.core.exceptions import EgressPolicyError, RetryExhaustedError
from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf
from tldw_Server_API.app.core.Third_Party import Arxiv, PMC_OA, Unpaywall

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]

BATCH = "/api/v1/paper-search/ingest/batch"
PRIVATE_DETAIL = "https://upstream.invalid/fetch?token=private-query-value"
FIRST = {"pdf_url": "https://example.org/first.pdf", "title": "first"}
LAST = {"pdf_url": "https://example.org/last.pdf", "title": "last"}
SOURCES = [
    {"pdf_url": PRIVATE_DETAIL},
    {"pmcid": "12345"},
    {"arxiv_id": "2401.01234"},
    {"doi": "10.1234/example"},
]


def _session_with(get):
    return SimpleNamespace(headers={}, get=get)


@pytest.fixture
def media_store(tmp_path, request, paper_search_app, monkeypatch):
    path = tmp_path / f"{request.node.name}.db"
    db = MediaDatabase(db_path=str(path), client_id="paper-batch")
    paper_search_app.dependency_overrides[get_media_db_for_user] = lambda: db
    monkeypatch.setattr(Arxiv, "get_arxiv_by_id", lambda _: ({"pdf_url": PRIVATE_DETAIL}, None))
    monkeypatch.setattr(Unpaywall, "resolve_oa_pdf", lambda _: (PRIVATE_DETAIL, None))
    monkeypatch.setattr(PMC_OA, "download_pmc_pdf", lambda _: (b"middle", "middle.pdf", None))

    try:
        yield path
    finally:
        db.close_connection()


@pytest.fixture
def mounted_store(media_store, monkeypatch):
    def fetch(url, **kwargs):
        return SimpleNamespace(content=url.encode(), headers={})

    async def process(*, file_bytes, **kwargs):
        return {"status": "Warning", "text": file_bytes.decode()}

    monkeypatch.setattr(http_client, "create_client", lambda **kwargs: _session_with(fetch))
    monkeypatch.setattr(pdf, "process_pdf_task", process)
    return media_store


@pytest.fixture
def shared_transport_store(media_store, monkeypatch):
    async def process(*, file_bytes, **kwargs):
        return {"status": "Success", "text": file_bytes.decode()}

    monkeypatch.setattr(pdf, "process_pdf_task", process)
    monkeypatch.setattr(http_client, "create_client", lambda **kwargs: None)
    return media_store


def saved(path):
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute("SELECT id, uuid, title FROM Media ORDER BY id").fetchall()


async def post(app, items, **options):
    async with AsyncClient(transport=ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test") as client:
        return await client.post(BATCH, json={"items": items, "perform_chunking": False, **options})


def assert_mixed(response, path):
    assert response.status_code == 200, response.text  # nosec B101
    batch = response.json()
    assert (batch["succeeded"], batch["failed"]) == (2, 1)  # nosec B101
    first, failed, last = batch["results"]
    assert [first["success"], failed["success"], last["success"]] == [True, False, True]  # nosec B101
    assert failed["error"] and failed["media_id"] is None and failed["media_uuid"] is None  # nosec B101
    assert PRIVATE_DETAIL not in response.text  # nosec B101
    assert "private-query-value" not in response.text  # nosec B101
    assert saved(path) == [  # nosec B101
        (first["media_id"], first["media_uuid"], "first"),
        (last["media_id"], last["media_uuid"], "last"),
    ]
    return batch


@pytest.mark.parametrize("source", SOURCES, ids=["url", "pmcid", "arxiv", "doi"])
@pytest.mark.parametrize("failure", ["http", "parser-status"])
async def test_mixed_source_failures_keep_order_and_committed_ids(paper_search_app, mounted_store, monkeypatch, source, failure):
    original = pdf.process_pdf_task

    async def process(**kwargs):
        if kwargs["title_override"] == "middle":
            if failure == "http":
                raise HTTPException(422, PRIVATE_DETAIL)
            return {"status": "Error", "text": "partial text from failed parse", "error": PRIVATE_DETAIL}
        return await original(**kwargs)

    monkeypatch.setattr(pdf, "process_pdf_task", process)
    items = [FIRST, {**source, "title": "middle"}, LAST]
    before = assert_mixed(await post(paper_search_app, items), mounted_store)
    after = assert_mixed(await post(paper_search_app, items), mounted_store)
    assert before == after  # nosec B101
    with closing(sqlite3.connect(mounted_store)) as conn:
        assert conn.execute("SELECT count(*) FROM DocumentVersions").fetchone() == (2,)  # nosec B101


@pytest.mark.parametrize("source", [SOURCES[0], SOURCES[1], SOURCES[3]], ids=["url", "pmcid", "doi"])
async def test_download_and_resolution_errors_are_safe(paper_search_app, mounted_store, monkeypatch, source):
    def fetch(url, **kwargs):
        if url == PRIVATE_DETAIL:
            raise HTTPException(429, PRIVATE_DETAIL)
        return SimpleNamespace(content=url.encode(), headers={})

    monkeypatch.setattr(http_client, "create_client", lambda **kwargs: _session_with(fetch))
    monkeypatch.setattr(Unpaywall, "resolve_oa_pdf", lambda _: (None, PRIVATE_DETAIL))
    monkeypatch.setattr(PMC_OA, "download_pmc_pdf", lambda _: (None, None, PRIVATE_DETAIL))
    assert_mixed(await post(paper_search_app, [FIRST, source, LAST]), mounted_store)


async def test_native_storage_failure_then_retry_returns_the_original_success_ids(paper_search_app, mounted_store):
    with closing(sqlite3.connect(mounted_store)) as conn:
        conn.execute("""
            CREATE TRIGGER reject_middle BEFORE INSERT ON Media WHEN NEW.title = 'middle'
            BEGIN SELECT RAISE(ABORT, 'private-query-value'); END
        """)
    items = [FIRST, {"pdf_url": "https://example.org/middle.pdf", "title": "middle"}, LAST]
    mixed = assert_mixed(await post(paper_search_app, items), mounted_store)
    with closing(sqlite3.connect(mounted_store)) as conn:
        conn.execute("DROP TRIGGER reject_middle")

    response = await post(paper_search_app, items)
    assert response.status_code == 200, response.text  # nosec B101
    replay = response.json()
    assert (replay["succeeded"], replay["failed"]) == (3, 0)  # nosec B101
    assert [replay["results"][i] for i in (0, 2)] == [mixed["results"][i] for i in (0, 2)]  # nosec B101
    middle = replay["results"][1]
    assert saved(mounted_store)[-1] == (middle["media_id"], middle["media_uuid"], "middle")  # nosec B101
    assert len(saved(mounted_store)) == 3  # nosec B101


async def test_missing_storage_receipt_is_a_failed_item(paper_search_app, mounted_store, monkeypatch):
    store = MediaRepository.add_media_with_keywords

    def save(self, **kwargs):
        if kwargs["title"] == "middle":
            return None, None, PRIVATE_DETAIL
        return store(self, **kwargs)

    monkeypatch.setattr(MediaRepository, "add_media_with_keywords", save)
    items = [FIRST, {"pdf_url": PRIVATE_DETAIL, "title": "middle"}, LAST]
    assert_mixed(await post(paper_search_app, items), mounted_store)


async def test_native_pdf_parser_commits_only_readable_papers(paper_search_app, media_store, monkeypatch):
    import pymupdf

    def fetch(url, **kwargs):
        if url == PRIVATE_DETAIL:
            return SimpleNamespace(content=b"the upstream response was not a PDF", headers={})
        with pymupdf.open() as document:
            document.new_page().insert_text((50, 50), "PDF body for " + url.rsplit("/", 1)[-1])
            return SimpleNamespace(content=document.tobytes(), headers={})

    monkeypatch.setattr(http_client, "create_client", lambda **kwargs: _session_with(fetch))
    items = [FIRST, {"pdf_url": PRIVATE_DETAIL, "title": "middle"}, LAST]
    assert_mixed(await post(paper_search_app, items, parser="pymupdf"), media_store)
    with closing(sqlite3.connect(media_store)) as conn:
        bodies = [row[0] for row in conn.execute("SELECT content FROM Media ORDER BY id")]
    assert "PDF body for first.pdf" in bodies[0]  # nosec B101
    assert "PDF body for last.pdf" in bodies[1]  # nosec B101


@pytest.mark.parametrize("failure", ["preflight-timeout", "download-404", "retry-exhausted", "policy-denied"])
async def test_shared_transport_failures_are_local_to_the_paper(
    paper_search_app, shared_transport_store, monkeypatch, failure
):
    real_afetch = http_client.afetch

    def read_range(request):
        if request.url.path == "/middle.pdf" and failure == "preflight-timeout":
            raise httpx.ReadTimeout("Synthetic preflight timeout", request=request)
        return httpx.Response(200, headers={"Content-Type": "application/pdf"}, content=b"p")

    def read_body(request):
        if request.url.path == "/middle.pdf" and failure == "download-404":
            return httpx.Response(404)
        return httpx.Response(200, headers={"Content-Type": "application/pdf"}, content=request.url.path.encode())

    async with AsyncClient(transport=httpx.MockTransport(read_range)) as probes:
        async def preflight(**kwargs):
            if "/middle.pdf" in kwargs["url"]:
                if failure == "policy-denied":
                    raise EgressPolicyError(PRIVATE_DETAIL)
                if failure == "retry-exhausted":
                    raise RetryExhaustedError(PRIVATE_DETAIL)
            return await real_afetch(**kwargs, client=probes, retry=http_client.RetryPolicy(attempts=1))

        monkeypatch.setattr(http_client, "afetch", preflight)
        with httpx.Client(transport=httpx.MockTransport(read_body)) as downloads:
            monkeypatch.setattr(http_client, "_get_httpx_client", lambda **kwargs: downloads)
            # Both clients use local MockTransport. A numeric origin keeps DNS out of the test.
            items = [{"pdf_url": f"https://93.184.216.34/{title}.pdf", "title": title} for title in ("first", "middle", "last")]
            items[1]["pdf_url"] += "?token=private-query-value"
            assert_mixed(await post(paper_search_app, items), shared_transport_store)


async def test_empty_doi_extraction_omits_the_resolved_url(paper_search_app, mounted_store, monkeypatch):
    original = pdf.process_pdf_task

    async def process(**kwargs):
        if kwargs["title_override"] == "middle":
            return {"status": "Warning", "content": None, "chunks": []}
        return await original(**kwargs)

    monkeypatch.setattr(pdf, "process_pdf_task", process)
    items = [FIRST, {"doi": "10.1234/empty", "title": "middle"}, LAST]
    assert_mixed(await post(paper_search_app, items), mounted_store)


@pytest.mark.parametrize("signal", ["pdf-status", "http", "task"])
async def test_explicit_cancellation_stops_before_next_item(paper_search_app, mounted_store, monkeypatch, signal):
    interrupted = asyncio.Event()
    visited = []
    original = pdf.process_pdf_task

    async def process(**kwargs):
        title = kwargs["title_override"]
        visited.append(title)
        if title == "middle":
            if signal == "task":
                interrupted.set()
                await asyncio.Event().wait()
            if signal == "http":
                raise HTTPException(499, PRIVATE_DETAIL)
            return {"status": "Cancelled", "text": "partial cancelled text", "error": PRIVATE_DETAIL}
        return await original(**kwargs)

    monkeypatch.setattr(pdf, "process_pdf_task", process)
    items = [FIRST, {"pdf_url": PRIVATE_DETAIL, "title": "middle"}, LAST]
    task = asyncio.create_task(post(paper_search_app, items))
    if signal == "task":
        await asyncio.wait_for(interrupted.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        response = await task
        assert response.status_code == 499  # nosec B101
        assert PRIVATE_DETAIL not in response.text  # nosec B101
    assert visited == ["first", "middle"]  # nosec B101
    assert [row[2] for row in saved(mounted_store)] == ["first"]  # nosec B101


async def test_client_disconnect_during_parse_stops_before_storage(paper_search_app, mounted_store, monkeypatch):
    original = pdf.process_pdf_task
    disconnected = asyncio.Event()
    visited = []

    async def process(**kwargs):
        visited.append(kwargs["title_override"])
        if kwargs["title_override"] == "middle":
            disconnected.set()
        return await original(**kwargs)

    monkeypatch.setattr(pdf, "process_pdf_task", process)
    payload = {"items": [FIRST, {"pdf_url": PRIVATE_DETAIL, "title": "middle"}, LAST], "perform_chunking": False}
    body = json.dumps(payload).encode()
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "scheme": "http",
        "method": "POST", "path": BATCH, "raw_path": BATCH.encode(), "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }

    async def receive():
        nonlocal body
        if body:
            message = {"type": "http.request", "body": body}
            body = b""
            return message
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        pass  # The client has closed the connection.

    await paper_search_app(scope, receive, send)
    assert visited == ["first", "middle"]  # nosec B101
    assert [row[2] for row in saved(mounted_store)] == ["first"]  # nosec B101


@pytest.mark.parametrize("status", [403, 429, 503])
async def test_request_admission_stays_request_wide(paper_search_app, mounted_store, status):
    def deny():
        raise HTTPException(status, "Admission refused")

    paper_search_app.dependency_overrides[get_media_db_for_user] = deny
    response = await post(paper_search_app, [FIRST, LAST])
    assert response.status_code == status  # nosec B101
    assert response.json() == {"detail": "Admission refused"}  # nosec B101
    assert not saved(mounted_store)  # nosec B101


async def test_invalid_batch_shape_fails_request_validation(paper_search_app, mounted_store):
    response = await post(paper_search_app, [FIRST, "invalid item", LAST])
    assert response.status_code == 422  # nosec B101
    assert not saved(mounted_store)  # nosec B101
