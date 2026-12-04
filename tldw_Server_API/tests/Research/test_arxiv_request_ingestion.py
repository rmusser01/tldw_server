"""arXiv search and PDF ingestion use the provider's logical query and Atom response."""

import asyncio
import os
import threading
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from tldw_Server_API.app.core.Third_Party import Arxiv

_ARXIV_RETRY_EGRESS_KEYS = (
    "EGRESS_ALLOWLIST",
    "EGRESS_DENYLIST",
    "WORKFLOWS_EGRESS_ALLOWLIST",
    "WORKFLOWS_EGRESS_DENYLIST",
    "WORKFLOWS_EGRESS_PROFILE",
    "WORKFLOWS_EGRESS_ALLOWED_PORTS",
    "WORKFLOWS_EGRESS_BLOCK_PRIVATE",
)


def _configure_arxiv_retry_egress(monkeypatch):
    for name in _ARXIV_RETRY_EGRESS_KEYS[:4]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WORKFLOWS_EGRESS_ALLOWLIST", "export.arxiv.org")
    monkeypatch.setenv("WORKFLOWS_EGRESS_PROFILE", "strict")
    monkeypatch.setenv("WORKFLOWS_EGRESS_ALLOWED_PORTS", "443")
    monkeypatch.setenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE", "true")


@pytest.mark.parametrize(
    ("query", "author", "year", "expected"),
    [
        ("C++", "René Smith", "2025", 'all:C++ AND au:"René Smith" AND submittedDate:[202501010000 TO 202512312359]'),
        ('"ice cores"', None, None, 'all:"ice cores"'),
        (None, "Mary Jones", None, 'au:"Mary Jones"'),
        (None, None, None, "all:*"),
    ],
)
def test_decoded_search_terms(query, author, year, expected):
    params = parse_qs(urlsplit(Arxiv.build_query_url(query, author, year, 11, 19)).query)
    assert params["search_query"] == [expected]
    assert (params["start"], params["max_results"]) == (["11"], ["19"])


@pytest.mark.asyncio
@pytest.mark.parametrize(("batch", "fail_second"), [(False, False), (True, False), (True, True)])
async def test_paper_ingest_fetches_each_atom_entry_once_off_loop(monkeypatch, paper_search_app, batch, fail_second):
    from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
    from tldw_Server_API.app.api.v1.endpoints import paper_search
    from tldw_Server_API.app.core.DB_Management.media_db import api as media_api
    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib

    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    reads, downloads, saved, parse_threads = [], [], [], []
    ids = ["2401.00001", "2401.00002", "2401.00003"]
    advertised = "https://arxiv.org/pdf/2401.00001v2.pdf"
    parse = Arxiv.parse_arxiv_feed

    def parse_feed(data):
        parse_threads.append(threading.get_ident())
        return parse(data)

    def transport(**kwargs):
        paper = parse_qs(urlsplit(kwargs["url"]).query)["id_list"][0]
        reads.append((paper, threading.get_ident()))
        if threading.get_ident() != loop_thread:
            # An unblocked ASGI loop can acknowledge the request before the metadata response arrives.
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=3)
        link = (
            f'<link rel="related" title="pdf" type="application/pdf" href="{advertised}"/>' if paper == ids[0] else ""
        )
        if paper == ids[2]:
            return httpx.Response(503)
        return httpx.Response(
            200,
            text=f"<feed><entry><id>{paper}</id><title>Title {paper}</title>"
            f"<author><name>Case Author</name></author>{link}</entry></feed>",
        )

    async def download(url, **_kwargs):
        downloads.append(url)
        if fail_second and ids[1] in url:
            raise OSError("synthetic PDF transfer failure")
        return b"%PDF-test"

    async def process(**_kwargs):
        return {"status": "Success", "content": "extracted", "metadata": {}}

    def persist(**values):
        saved.append(values)
        return len(saved), "33333333-3333-4333-8333-333333333333", "stored"

    repo = SimpleNamespace(add_media_with_keywords=persist)
    paper_search_app.dependency_overrides[get_media_db_for_user] = lambda: repo
    monkeypatch.setattr(media_api, "get_media_repository", lambda _db: repo)
    monkeypatch.setattr(paper_search, "_download_pdf_bytes", download)
    monkeypatch.setattr(PDF_Processing_Lib, "process_pdf_task", process)
    monkeypatch.setattr(Arxiv, "fetch", transport)
    monkeypatch.setattr(Arxiv, "parse_arxiv_feed", parse_feed)
    # The fake transport has no network or throttle latency.
    monkeypatch.setattr(Arxiv, "time", SimpleNamespace(sleep=lambda _: None))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=paper_search_app), base_url="http://test") as client:
        if batch:
            response = await client.post(
                "/api/v1/paper-search/ingest/batch",
                json={
                    "items": [{"arxiv_id": paper} for paper in ids],
                    "perform_chunking": False,
                },
            )
            assert response.status_code == 200, response.text
            assert [item["success"] for item in response.json()["results"]] == [True, not fail_second, True]
        else:
            for paper in ids:
                response = await client.post(
                    "/api/v1/paper-search/arxiv/ingest",
                    params={
                        "arxiv_id": paper,
                        "perform_chunking": False,
                    },
                )
                assert response.status_code == 200, response.text
    assert [paper for paper, _ in reads] == ids
    assert all(thread != loop_thread for _, thread in reads)
    assert len(parse_threads) == 2 and loop_thread not in parse_threads
    assert downloads == [advertised, *(f"https://arxiv.org/pdf/{paper}.pdf" for paper in ids[1:])]
    expected_ids = [ids[0], ids[2]] if fail_second else ids
    assert [row["title"] for row in saved] == [paper if paper == ids[2] else f"Title {paper}" for paper in expected_ids]
    assert [row["url"] for row in saved] == [f"arxiv:{paper}" for paper in expected_ids]
    assert saved[0]["author"] == "Case Author"


def _pace_worker(root, interval, ready, release, output):
    import os
    import time

    os.environ["USER_DB_BASE_DIR"] = root
    Arxiv._ARXIV_REQUEST_INTERVAL = interval
    if ready is not None:
        ready.set()
    with Arxiv._arxiv_request_slot():
        output.send(time.monotonic())
        if release is not None and not release.wait(30):
            raise TimeoutError("unreleased test transport")
    output.close()


def test_provider_interval_and_single_connection_across_workers(tmp_path):
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    release = ctx.Event()
    second_ready = ctx.Event()
    first_read, first_write = ctx.Pipe(duplex=False)
    second_read, second_write = ctx.Pipe(duplex=False)
    first = ctx.Process(target=_pace_worker, args=(str(tmp_path), 0.45, None, release, first_write))
    second = ctx.Process(target=_pace_worker, args=(str(tmp_path), 0.45, second_ready, None, second_write))
    first.start()
    second_started = False
    try:
        assert first_read.poll(10)
        first_started = first_read.recv()
        second.start()
        second_started = True
        assert second_ready.wait(15)
        assert not second_read.poll(0.6)
        release.set()
        assert second_read.poll(10)
        assert second_read.recv() - first_started >= 0.45
    finally:
        release.set()
        first.join(10)
        if second_started:
            second.join(10)
    assert (first.exitcode, second.exitcode) == (0, 0)


def test_export_feed_retries_reenter_provider_slot(monkeypatch):
    import socket
    from contextlib import contextmanager

    from tldw_Server_API.app.core import http_client

    _configure_arxiv_retry_egress(monkeypatch)
    entered = []
    in_slot = False

    @contextmanager
    def slot():
        nonlocal in_slot
        assert not in_slot
        in_slot = True
        entered.append(True)
        try:
            yield
        finally:
            in_slot = False

    def respond(**kwargs):
        assert in_slot
        return httpx.Response(
            503 if len(entered) == 1 else 200, text="<feed/>", request=httpx.Request("GET", kwargs["url"])
        )

    monkeypatch.setattr(Arxiv, "_arxiv_request_slot", slot)
    monkeypatch.setattr(http_client, "_httpx_request_io", respond)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("93.184.216.34", 443))
        ],
    )
    assert Arxiv.fetch_arxiv_xml("2401.00001") == "<feed/>"
    assert len(entered) == 2


@pytest.mark.parametrize("conflicting", [False, True], ids=["ci-allowlist", "conflicting-ambient-policy"])
def test_retry_fixture_restores_exact_ambient_policy_after_success(monkeypatch, conflicting):
    import socket

    from tldw_Server_API.app.core import http_client

    ambient = {
        "EGRESS_ALLOWLIST": "other.invalid",
        "EGRESS_DENYLIST": "export.arxiv.org",
        "WORKFLOWS_EGRESS_ALLOWLIST": "93.184.216.34,does-not-resolve.invalid,example.com",
        "WORKFLOWS_EGRESS_DENYLIST": "arxiv.org",
        "WORKFLOWS_EGRESS_PROFILE": "permissive",
        "WORKFLOWS_EGRESS_ALLOWED_PORTS": "80",
        "WORKFLOWS_EGRESS_BLOCK_PRIVATE": "false",
    }
    for name, value in ambient.items():
        if conflicting or name == "WORKFLOWS_EGRESS_ALLOWLIST":
            monkeypatch.setenv(name, value)
        else:
            monkeypatch.delenv(name, raising=False)
    before = {name: (name in os.environ, os.getenv(name)) for name in _ARXIV_RETRY_EGRESS_KEYS}
    original_io, original_dns = http_client._httpx_request_io, socket.getaddrinfo

    with pytest.MonkeyPatch.context() as owned:
        test_export_feed_retries_reenter_provider_slot(owned)
        assert os.getenv("WORKFLOWS_EGRESS_ALLOWLIST") == "export.arxiv.org"
        assert os.getenv("WORKFLOWS_EGRESS_PROFILE") == "strict"
        assert os.getenv("WORKFLOWS_EGRESS_ALLOWED_PORTS") == "443"
        assert os.getenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE") == "true"
        assert not any(
            name in os.environ for name in ("EGRESS_ALLOWLIST", "EGRESS_DENYLIST", "WORKFLOWS_EGRESS_DENYLIST")
        )

    assert {name: (name in os.environ, os.getenv(name)) for name in _ARXIV_RETRY_EGRESS_KEYS} == before
    assert http_client._httpx_request_io is original_io
    assert socket.getaddrinfo is original_dns


def test_retry_fixture_restores_exact_ambient_policy_after_failure():
    before = {name: (name in os.environ, os.getenv(name)) for name in _ARXIV_RETRY_EGRESS_KEYS}

    with pytest.raises(RuntimeError, match="policy fixture probe"):
        with pytest.MonkeyPatch.context() as owned:
            _configure_arxiv_retry_egress(owned)
            raise RuntimeError("policy fixture probe")

    assert {name: (name in os.environ, os.getenv(name)) for name in _ARXIV_RETRY_EGRESS_KEYS} == before


@pytest.mark.parametrize(
    ("url", "address", "reason"),
    [
        ("https://foreign.invalid/api/query", "93.184.216.34", "host_denied"),
        ("https://export.arxiv.org/api/query", "127.0.0.1", "address_forbidden"),
        ("https://export.arxiv.org:8443/api/query", "93.184.216.34", "port_not_allowed"),
    ],
)
def test_retry_policy_denies_before_transport_or_provider_slot(monkeypatch, url, address, reason):
    import socket
    from contextlib import contextmanager

    from tldw_Server_API.app.core import http_client

    _configure_arxiv_retry_egress(monkeypatch)
    entered, io_calls = [], []

    @contextmanager
    def slot():
        entered.append(True)
        yield

    def forbidden_io(**_kwargs):
        io_calls.append(True)
        pytest.fail("Denied policy must not reach transport")

    monkeypatch.setattr(http_client, "_httpx_request_io", forbidden_io)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (address, 443))],
    )

    with pytest.raises(http_client.EgressPolicyError) as caught:
        http_client.fetch(method="GET", url=url, request_slot=slot)

    assert caught.value.reason_code == reason
    assert entered == []
    assert io_calls == []


def test_failed_attempt_still_paces_the_next_start(tmp_path, monkeypatch):
    import time

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(Arxiv, "_ARXIV_REQUEST_INTERVAL", 0.15)
    with pytest.raises(OSError):
        with Arxiv._arxiv_request_slot():
            started = time.monotonic()
            raise OSError("synthetic interruption")
    with Arxiv._arxiv_request_slot():
        assert time.monotonic() - started >= 0.14


@pytest.mark.asyncio
async def test_unusable_atom_entry_keeps_pdf_fallback(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import paper_search

    monkeypatch.setattr(Arxiv, "fetch_arxiv_xml", lambda _paper: "<feed/>")

    def malformed(_xml):
        raise KeyError("missing entry field")

    monkeypatch.setattr(Arxiv, "parse_arxiv_feed", malformed)
    assert await paper_search._arxiv_ingest_metadata("2401.00001") == ({}, "https://arxiv.org/pdf/2401.00001.pdf")
