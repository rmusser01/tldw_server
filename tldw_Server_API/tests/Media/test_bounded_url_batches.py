"""Bounded URL admission, result ordering and request-owned client cleanup."""

import asyncio
from pathlib import Path

import httpx
import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing import download_utils

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("endpoint,suffix", [("code", "py"), ("documents", "txt"), ("pdfs", "pdf"), ("ebooks", "epub")])
def test_process_routes_bound_downloads_in_order(client_with_single_user, monkeypatch, endpoint, suffix):
    client, _ = client_with_single_user
    urls = [f"https://example.org/{n}.{suffix}" for n in range(7)]
    active = peak = 0
    owners = []

    async def fetch(*, url, client, **kwargs):
        nonlocal active, peak
        owners.append(client)
        active += 1
        peak = max(active, peak)
        await asyncio.sleep(0)
        active -= 1
        raise ValueError("unavailable")

    monkeypatch.setenv("DOCUMENT_LIKE_CONCURRENCY", "2")
    monkeypatch.setattr(download_utils, "download_url_async", fetch)
    response = client.post(
        f"/api/v1/media/process-{endpoint}",
        data={"urls": urls, "perform_analysis": "false", "perform_chunking": "false"},
    )
    assert response.status_code == 207, response.text
    assert [row["input_ref"] for row in response.json()["results"]] == urls
    assert peak == 2
    assert len(owners) == 7 and len(set(owners)) == 1
    assert owners[0].is_closed


@pytest.mark.asyncio
async def test_order_mixed_outcomes_and_no_cookie_sharing(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.download_batch import download_urls

    urls = ["https://example.org/" + key for key in ("first", "failed", "first", "last")]
    seen = []
    clients = []

    def transport(request):
        seen.append(request.headers.get("cookie"))
        return httpx.Response(200, headers={"Set-Cookie": "state=private; Path=/"})

    def factory(**kwargs):
        clients.append(httpx.AsyncClient(transport=httpx.MockTransport(transport)))
        return clients[-1]

    async def fetch(*, url, client, **kwargs):
        await client.get(url)
        if url.endswith("failed"):
            raise ValueError("failed")
        return tmp_path / url.rsplit("/", 1)[1]

    monkeypatch.setattr(download_utils, "_create_async_client", factory)
    monkeypatch.setattr(download_utils, "download_url_async", fetch)
    results = await download_urls(urls, target_dir=tmp_path, allowed_extensions={".txt"})
    assert isinstance(results[1], ValueError)
    assert [path.name for path in results if isinstance(path, Path)] == ["first", "first", "last"]
    assert len(clients) == 1 and clients[0].is_closed
    assert seen == [None] * 4


@pytest.mark.asyncio
async def test_cancel_joins_admitted_downloads_before_closing(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.download_batch import download_urls

    ready = asyncio.Event()
    history = []

    class Client(httpx.AsyncClient):
        async def aclose(self):
            history.append("close")
            await super().aclose()

    async def fetch(*, url, client, **kwargs):
        path = tmp_path / url
        path.touch()
        history.append("start")
        if history.count("start") == 2:
            ready.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            path.unlink()
            history.append("stop")

    monkeypatch.setenv("DOCUMENT_LIKE_CONCURRENCY", "2")
    monkeypatch.setattr(download_utils, "_create_async_client", Client)
    monkeypatch.setattr(download_utils, "download_url_async", fetch)
    task = asyncio.create_task(download_urls(["one", "two", "three"], target_dir=tmp_path, allowed_extensions={".txt"}))
    await asyncio.wait_for(ready.wait(), timeout=10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert history == ["start", "start", "stop", "stop", "close"]
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_download_urls_isolates_network_and_retry_errors(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.exceptions import HTTPHopError, NetworkError, RetryExhaustedError
    from tldw_Server_API.app.core.Ingestion_Media_Processing.download_batch import download_urls

    async def fake_download(*, url, target_dir, **_kwargs):
        if url == "https://bad-net.example/a.txt":
            raise NetworkError("connection reset")
        if url == "https://bad-retry.example/b.txt":
            raise RetryExhaustedError("retries exhausted")
        if url == "https://bad-hop.example/c.txt":
            raise HTTPHopError("transport_error")
        path = target_dir / Path(url).name
        path.write_text("ok", encoding="utf-8")
        return path

    monkeypatch.setattr(download_utils, "download_url_async", fake_download)
    outcomes = await download_urls(
        [
            "https://ok.example/first.txt",
            "https://bad-net.example/a.txt",
            "https://bad-retry.example/b.txt",
            "https://bad-hop.example/c.txt",
            "https://ok.example/last.txt",
        ],
        target_dir=tmp_path,
        allowed_extensions={".txt"},
    )
    assert outcomes[0] == tmp_path / "first.txt"
    assert isinstance(outcomes[1], NetworkError)
    assert isinstance(outcomes[2], RetryExhaustedError)
    assert isinstance(outcomes[3], HTTPHopError)
    assert outcomes[4] == tmp_path / "last.txt"
