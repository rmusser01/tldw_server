"""Offline regression coverage for academic SDK calls and guarded PDF retrieval."""

from __future__ import annotations

import asyncio
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import BoundedDaemonPool
from tldw_Server_API.app.core.Workflows.adapters.research import search

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

_URL = "https://8.8.8.8/private-name.pdf?key=private"
_PDF = b"%PDF-1.7\nbody\n%%EOF\n"
_ID = "2301.00001v2"
_FAILURE = {"error": "arXiv download failed", "downloaded": False}


@pytest.fixture
def workflow(monkeypatch, tmp_path):
    """Inject a transport below the HTTP client so its real egress checks run."""
    monkeypatch.setattr(search, "_is_test_mode", lambda: False)
    monkeypatch.setattr(search, "_resolve_artifacts_dir", lambda _: tmp_path)
    monkeypatch.setenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE", "1")
    monkeypatch.setenv("WORKFLOWS_EGRESS_ALLOWLIST", "8.8.8.8,127.0.0.1")
    requests = []
    artifacts = []
    responses = [httpx.Response(200, headers={"Content-Type": "application/pdf"}, content=_PDF)]

    def handle(request):
        requests.append(request)
        return responses.pop(0)

    def client(**kwargs):
        return http_client.create_async_client(transport=httpx.MockTransport(handle), **kwargs)

    monkeypatch.setattr(search, "create_async_client", client)
    return SimpleNamespace(
        requests=requests,
        responses=responses,
        artifacts=artifacts,
        context={"add_artifact": lambda **item: artifacts.append(item)},
        directory=tmp_path,
    )


@pytest_asyncio.fixture
async def sdk(monkeypatch):
    """Block first iteration until the asyncio caller releases it."""
    entered = asyncio.Event()
    loop = asyncio.get_running_loop()
    release = threading.Event()
    advanced = []
    pool = BoundedDaemonPool(1)
    monkeypatch.setattr(search, "_ACADEMIC_POOL", pool, raising=False)

    def results():
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(2):
            raise RuntimeError("event loop stalled")
        for index in range(4):
            advanced.append(index)
            yield SimpleNamespace(
                entry_id=f"https://arxiv.org/abs/{_ID}",
                pdf_url=_URL,
                title="Study",
                authors=[],
                summary="",
                published=None,
                updated=None,
                categories=[],
                doi=None,
            )

    def scholarly_results(query):
        for item in results():
            yield {"bib": {"title": item.title}}

    arxiv = SimpleNamespace(
        Search=lambda **kwargs: SimpleNamespace(results=results),
        SortCriterion=SimpleNamespace(Relevance=1, LastUpdatedDate=2, SubmittedDate=3),
        SortOrder=SimpleNamespace(Ascending=1, Descending=2),
    )
    monkeypatch.setitem(sys.modules, "arxiv", arxiv)
    monkeypatch.setitem(
        sys.modules, "scholarly", SimpleNamespace(scholarly=SimpleNamespace(search_pubs=scholarly_results))
    )
    return SimpleNamespace(entered=entered, release=release, advanced=advanced, pool=pool)


@pytest.mark.parametrize("provider", ["arxiv_search", "google_scholar_search", "arxiv_download"])
async def test_sdk_does_not_block_loop_or_overfetch(provider, sdk, workflow):
    """An independent task can release the provider before its watchdog fires."""
    adapter = getattr(search, f"run_{provider}_adapter")
    config = {"arxiv_id": _ID} if provider == "arxiv_download" else {"query": "stars", "max_results": 2}
    task = asyncio.create_task(adapter(config, workflow.context))
    try:
        await asyncio.wait_for(sdk.entered.wait(), timeout=1)
        assert not task.done()
    finally:
        sdk.release.set()
        result = await task

    if provider == "arxiv_download":
        assert result["arxiv_id"] == _ID
        assert Path(result["pdf_path"]).read_bytes() == _PDF
        assert len(workflow.artifacts) == 1
    else:
        assert result["total_results"] == 2
        assert sdk.advanced == [0, 1]
        if provider == "arxiv_search":
            assert result["papers"][0]["arxiv_id"] == _ID


@pytest.mark.parametrize("interruption", ["timeout", "cancel", "workflow"])
async def test_interrupted_lookup_retains_capacity_until_worker_exit(interruption, sdk, workflow):
    """Late SDK results cannot initiate downloads or free capacity prematurely."""
    cancelled = asyncio.Event()
    workflow.context["is_cancelled"] = cancelled.is_set
    config = {"arxiv_id": _ID, "timeout_seconds": 0.1 if interruption == "timeout" else 5}
    task = asyncio.create_task(search.run_arxiv_download_adapter(config, workflow.context))
    try:
        await asyncio.wait_for(sdk.entered.wait(), timeout=1)
        if interruption == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=1)
        elif interruption == "workflow":
            cancelled.set()
            assert await asyncio.wait_for(task, timeout=1) == {"__status__": "cancelled"}
        else:
            assert await asyncio.wait_for(task, timeout=1) == _FAILURE
        assert sdk.pool.active_count == 1
        second = await asyncio.wait_for(search.run_arxiv_search_adapter({"query": "retry"}, {}), timeout=1)
        assert second == {"papers": [], "error": "arXiv search failed"}
    finally:
        sdk.release.set()
        async with asyncio.timeout(2):
            while sdk.pool.active_count:
                await asyncio.sleep(0.001)
    assert not workflow.requests
    assert not workflow.artifacts
    assert not list(workflow.directory.iterdir())


async def test_pdf_artifact_round_trips_literal_names_to_owner(workflow, monkeypatch):
    """Artifact readers consume native paths, including literal percent sequences."""
    from tldw_Server_API.app.services import workflows_artifact_gc_service as gc

    base = workflow.directory / "paper #1 %20"
    step = "paper-step"
    directory = base / step
    monkeypatch.setattr(search, "_resolve_artifacts_dir", lambda _: directory)
    monkeypatch.setattr(gc, "artifacts_base_dir", lambda: base)
    result = await search.run_arxiv_download_adapter({"pdf_url": _URL}, dict(workflow.context, step_run_id=step))
    path = Path(result["pdf_path"])
    assert path.parent == directory  # nosec B101 -- pytest physical location.
    uri = workflow.artifacts[0]["uri"]
    assert uri == f"file://{path}"  # nosec B101 -- pytest exact persisted path.
    assert gc._owned_file({"gc_step": step}, uri) == path  # nosec B101 -- pytest owner round trip.
    assert gc._owned_file({"gc_step": "other"}, uri) is None  # nosec B101 -- pytest step boundary.


async def test_permitted_redirect_streams_predecessor_pdf_to_local_name(workflow):
    workflow.responses.insert(0, httpx.Response(302, headers={"Location": "/document"}))
    result = await search.run_arxiv_download_adapter({}, dict(workflow.context, prev={"pdf_url": _URL}))
    assert result["downloaded"] is True
    path = Path(result["pdf_path"])
    assert path.parent == workflow.directory and path.suffix == ".pdf"
    assert "private" not in path.name
    assert path.read_bytes() == _PDF
    assert workflow.artifacts == [{"type": "pdf", "uri": f"file://{path}", "mime_type": "application/pdf"}]
    assert [request.url.path for request in workflow.requests] == ["/private-name.pdf", "/document"]
    assert all(request.headers["accept-encoding"] == "identity" for request in workflow.requests)


async def test_redirect_to_private_address_is_not_sent(workflow):
    workflow.responses.insert(0, httpx.Response(307, headers={"Location": "http://127.0.0.1/document"}))
    result = await search.run_arxiv_download_adapter({"pdf_url": _URL}, workflow.context)
    assert result == _FAILURE
    assert [request.url.host for request in workflow.requests] == ["8.8.8.8"]
    assert not list(workflow.directory.iterdir())
    assert not workflow.artifacts


@pytest.mark.parametrize(
    ("content_type", "body"),
    [
        ("text/html", _PDF),
        ("application/pdf", b"<html>login</html>"),
        ("application/pdf", b""),
        ("application/pdf", b"%PDF-1.7\ntruncated"),
        ("application/pdf", b"%PDF-invalid\n%%EOF"),
    ],
)
async def test_bad_pdf_never_published(workflow, content_type, body):
    workflow.responses[:] = [httpx.Response(200, headers={"Content-Type": content_type}, content=body)]
    assert await search.run_arxiv_download_adapter({"pdf_url": _URL}, workflow.context) == _FAILURE
    assert not workflow.artifacts
    assert not list(workflow.directory.iterdir())


@pytest.mark.parametrize("declared", [True, False])
async def test_stream_stops_at_pdf_limit_before_reading_remainder(monkeypatch, workflow, declared):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Upload_Sink import DEFAULT_MEDIA_TYPE_CONFIG

    monkeypatch.setitem(DEFAULT_MEDIA_TYPE_CONFIG["pdf"], "max_size_mb", 1)
    reads = []
    closed = asyncio.Event()

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            for index in range(20):
                reads.append(index)
                yield _PDF.ljust(65536)

        async def aclose(self):
            closed.set()

    headers = {"Content-Type": "application/pdf"}
    if declared:
        headers["Content-Length"] = str(20 * 65536)
    workflow.responses[:] = [httpx.Response(200, headers=headers, stream=Body())]
    assert await search.run_arxiv_download_adapter({"pdf_url": _URL}, workflow.context) == _FAILURE
    assert len(reads) == (0 if declared else 17)
    assert closed.is_set()
    assert not workflow.artifacts
    assert not list(workflow.directory.iterdir())


async def test_cancellation_closes_stream_and_removes_partial_file(workflow):
    waiting = asyncio.Event()
    closed = asyncio.Event()

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            # Exceed the default buffered writer on Python 3.14 before pausing.
            for _ in range(4):
                yield _PDF.ljust(65536)
            waiting.set()
            await asyncio.Event().wait()

        async def aclose(self):
            closed.set()

    workflow.responses[:] = [httpx.Response(200, headers={"Content-Type": "application/pdf"}, stream=Body())]
    task = asyncio.create_task(search.run_arxiv_download_adapter({"pdf_url": _URL}, workflow.context))
    try:
        await asyncio.wait_for(waiting.wait(), timeout=2)
        assert not list(workflow.directory.glob("*.pdf"))
        assert any(p.stat().st_size for p in workflow.directory.rglob("*") if p.is_file())
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert closed.is_set()
    assert not workflow.artifacts
    assert not list(workflow.directory.iterdir())


@pytest.mark.parametrize("provider", ["arxiv_search", "google_scholar_search"])
async def test_cancelled_search_does_not_request_another_page(provider, sdk, workflow):
    adapter = getattr(search, f"run_{provider}_adapter")
    task = asyncio.create_task(adapter({"query": "stars", "max_results": 3}, workflow.context))
    try:
        await asyncio.wait_for(sdk.entered.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
    finally:
        sdk.release.set()
        async with asyncio.timeout(2):
            while sdk.pool.active_count:
                await asyncio.sleep(0.001)
    assert sdk.advanced == [0]


async def test_failed_artifact_registration_removes_unpublished_pdf(workflow):
    def reject(**kwargs):
        raise RuntimeError("registration failed")

    workflow.context["add_artifact"] = reject
    assert await search.run_arxiv_download_adapter({"pdf_url": _URL}, workflow.context) == _FAILURE
    assert not list(workflow.directory.iterdir())


@pytest.mark.parametrize("headers", [{"Content-Encoding": "gzip"}, {"Content-Length": "100"}])
async def test_rejects_encoded_or_truncated_pdf(workflow, headers):
    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield _PDF

    headers["Content-Type"] = "application/pdf"
    workflow.responses[:] = [httpx.Response(200, headers=headers, stream=Body())]
    assert await search.run_arxiv_download_adapter({"pdf_url": _URL}, workflow.context) == _FAILURE
    assert not workflow.artifacts
    assert not list(workflow.directory.iterdir())


async def test_denied_initial_paper_location_never_dispatches(workflow):
    result = await search.run_arxiv_download_adapter({"pdf_url": "http://127.0.0.1/document"}, workflow.context)
    assert result == _FAILURE
    assert not workflow.requests
    assert not workflow.artifacts
    assert not list(workflow.directory.iterdir())


async def test_paper_download_accepts_catalog_null_timeout(workflow):
    result = await search.run_arxiv_download_adapter({"pdf_url": _URL, "timeout_seconds": None}, workflow.context)
    assert result["downloaded"]
    assert Path(result["pdf_path"]).read_bytes() == _PDF
