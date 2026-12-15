"""Regression tests for colliding media downloads within one request directory."""

import asyncio
import io
import threading
from contextlib import asynccontextmanager
from importlib import import_module
from pathlib import Path

import httpx
import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing import download_utils as downloads
from tldw_Server_API.app.core.Ingestion_Media_Processing.pipeline import run_batch_processor


@pytest.fixture
def offline_downloads(monkeypatch):
    """Use actual download logic with in-memory HTTP responses and no external requests."""
    monkeypatch.setattr(downloads, "_validate_egress_or_raise", lambda _url: None)

    def configure(urls, name, content_type, bodies):
        def response(url):
            body = bodies[urls.index(url)]

            class Chunks(httpx.AsyncByteStream):
                async def __aiter__(self):
                    yield body[:3]
                    yield body[3:]

            headers = {"content-type": content_type}
            if name is not None:
                headers["content-disposition"] = f'attachment; filename="{name}"'
            return httpx.Response(200, request=httpx.Request("GET", url), headers=headers, stream=Chunks())

        class StreamOnly:
            @asynccontextmanager
            async def stream(self, method, url, **kwargs):
                yield response(url)

        async def afetch(*, url, **kwargs):
            return response(url)

        monkeypatch.setattr(downloads, "_m_afetch", afetch)
        return StreamOnly()

    return configure


@pytest.fixture
def coordinated_writers(monkeypatch):
    """Both requests reach their write step before either can finish it."""
    barrier = asyncio.Barrier(2)
    original = downloads._write_response_to_path

    async def write(*args, **kwargs):
        await asyncio.wait_for(barrier.wait(), timeout=5)
        return await original(*args, **kwargs)

    monkeypatch.setattr(downloads, "_write_response_to_path", write)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["central", "stream_only"])
@pytest.mark.parametrize("fail_second", [False, True])
async def test_same_name_downloads_preserve_their_contents(
    tmp_path, monkeypatch, offline_downloads, coordinated_writers, transport, fail_second
):
    urls = ["https://media.example/first/shared.txt", "https://media.example/second/shared.txt"]
    stream_client = offline_downloads(
        urls, "shared.txt" if transport == "stream_only" else None, "text/plain", [b"first", b"second"]
    )
    (tmp_path / "shared.txt").write_bytes(b"pre-existing")
    if transport == "central":
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        monkeypatch.setattr(downloads, "is_test_mode", lambda: False)

    async with httpx.AsyncClient() as central_client:
        client = stream_client if transport == "stream_only" else central_client
        first, second = await asyncio.gather(
            downloads.download_url_async(client, urls[0], tmp_path),
            downloads.download_url_async(client, urls[1], tmp_path, max_bytes=5 if fail_second else None),
            return_exceptions=True,
        )
    assert (tmp_path / "shared.txt").read_bytes() == b"pre-existing"
    assert first.read_bytes() == b"first"
    if fail_second:
        assert isinstance(second, ValueError) and "exceeds maximum allowed size" in str(second)
        assert set(tmp_path.iterdir()) == {tmp_path / "shared.txt", first}
    else:
        assert second.read_bytes() == b"second"
        assert {first.name, second.name} == {"shared_1.txt", "shared_2.txt"}


@pytest.mark.asyncio
async def test_cancelled_download_releases_partial_destination(tmp_path, monkeypatch):
    writing = asyncio.Event()

    class PausedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"partial"
            writing.set()
            await asyncio.Event().wait()

    url = "https://media.example/paper.txt"

    async def afetch(**kwargs):
        return httpx.Response(200, request=httpx.Request("GET", url), stream=PausedStream())

    monkeypatch.setattr(downloads, "_validate_egress_or_raise", lambda _url: None)
    monkeypatch.setattr(downloads, "_m_afetch", afetch)
    (tmp_path / "paper.txt").write_bytes(b"earlier")
    async with httpx.AsyncClient() as client:
        task = asyncio.create_task(downloads.download_url_async(client, url, tmp_path))
        await asyncio.wait_for(writing.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert [p.name for p in tmp_path.iterdir()] == ["paper.txt"]
    assert (tmp_path / "paper.txt").read_bytes() == b"earlier"


@pytest.mark.asyncio
async def test_offline_fallback_downloads_reserve_distinct_filenames(tmp_path, monkeypatch):
    async def afetch(**kwargs):
        raise ConnectionError("offline fixture")

    monkeypatch.setattr(downloads, "_validate_egress_or_raise", lambda _url: None)
    monkeypatch.setattr(downloads, "_m_afetch", afetch)
    (tmp_path / "shared.txt").write_bytes(b"pre-existing")
    async with httpx.AsyncClient() as client:
        paths = await asyncio.gather(
            *(
                downloads.download_url_async(client, f"https://media.example/{i}/shared.txt", target, {".txt"})
                for i, target in enumerate((tmp_path, str(tmp_path)))
            )
        )
    assert {p.name for p in paths} == {"shared_1.txt", "shared_2.txt"}
    assert (tmp_path / "shared.txt").read_bytes() == b"pre-existing"


@pytest.mark.parametrize(
    ("route", "module", "filename", "content_type"),
    [
        ("process-pdfs", "process_pdfs", "shared.pdf", "application/pdf"),
        ("process-ebooks", "process_ebooks", "shared.epub", "application/epub+zip"),
        ("process-documents", "process_documents", "shared.txt", "text/plain"),
        ("process-code", "process_code", "shared.py", "text/plain"),
    ],
)
def test_same_name_media_batch_keeps_each_input_ref(
    client_with_single_user, offline_downloads, coordinated_writers, monkeypatch, route, module, filename, content_type
):
    urls = ["https://media.example/first", "https://media.example/second"]
    offline_downloads(urls, filename, content_type, [b"first body", b"second body"])

    async def read_downloads(items, processor, *, base_batch):
        async def read_items(selected):
            return [
                {"status": "Success", "input_ref": item.input_ref, "content": item.local_path.read_text()}
                for item in selected
            ]

        return await run_batch_processor(items, read_items, base_batch=base_batch)

    endpoint = import_module(f"tldw_Server_API.app.api.v1.endpoints.media.{module}")
    monkeypatch.setattr(endpoint, "run_batch_processor", read_downloads)
    client, _ = client_with_single_user
    response = client.post(
        f"/api/v1/media/{route}",
        data={"urls": urls, "perform_analysis": "false", "perform_chunking": "false"},
    )
    assert response.status_code == 200, response.text
    assert {item["input_ref"]: item["content"] for item in response.json()["results"]} == {
        urls[0]: "first body",
        urls[1]: "second body",
    }


@pytest.fixture
def reserve_with(tmp_path, monkeypatch):
    """Instrument only the exclusive writer while preserving the actual on-disk reservation."""
    open_path = Path.open

    def install(writer_type):
        def open_output(path, mode="r", *args, **kwargs):
            if path.parent == tmp_path and mode == "xb":
                return writer_type(open_path(path, mode, buffering=0))
            return open_path(path, mode, *args, **kwargs)

        monkeypatch.setattr(Path, "open", open_output)

    return install


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["write", "close"])
async def test_file_io_failures_propagate_and_remove_only_the_reservation(
    tmp_path, offline_downloads, monkeypatch, reserve_with, failure
):
    url = "https://media.example/report.txt"
    offline_downloads([url], None, "text/plain", [b"body"])
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(downloads, "is_test_mode", lambda: False)
    (tmp_path / "report.txt").write_bytes(b"earlier")
    close_threads = []

    class FailingFile(io.BufferedWriter):
        def write(self, payload):
            if failure == "write":
                raise OSError("fixture write failure")
            return super().write(payload)

        def close(self):
            if not self.closed:
                close_threads.append(threading.get_ident())
                super().close()
                if failure == "close":
                    raise OSError("fixture close failure")

    reserve_with(FailingFile)
    async with httpx.AsyncClient() as client:
        with pytest.raises(OSError, match=f"fixture {failure} failure"):
            await downloads.download_url_async(client, url, tmp_path)
    assert [file.name for file in tmp_path.iterdir()] == ["report.txt"]
    assert (tmp_path / "report.txt").read_bytes() == b"earlier"
    assert len(close_threads) == 1 and close_threads[0] != threading.get_ident()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [None, "write", "close"])
async def test_cancel_during_executor_write_waits_for_descriptor_before_cleanup(
    tmp_path, offline_downloads, reserve_with, failure
):
    url = "https://media.example/active.txt"
    offline_downloads([url], None, "text/plain", [b"body"])
    started = asyncio.Event()
    release = threading.Event()
    written = threading.Event()
    closed_after_write = []
    loop = asyncio.get_running_loop()

    class HeldWrite(io.BufferedWriter):
        def write(self, payload):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(timeout=5):
                raise TimeoutError("event loop could not release the fixture writer")
            count = super().write(payload)
            written.set()
            if failure == "write":
                raise OSError("cancelled write failed")
            return count

        def close(self):
            if not self.closed:
                closed_after_write.append(written.is_set())
                super().close()
                if failure == "close":
                    raise OSError("cancelled close failed")

    reserve_with(HeldWrite)
    async with httpx.AsyncClient() as client:
        task = asyncio.create_task(downloads.download_url_async(client, url, tmp_path))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel()
            loop.call_soon(release.set)
            with pytest.raises(asyncio.CancelledError) as cancelled:
                await task
            if failure:
                assert isinstance(cancelled.value.__cause__, OSError)
        finally:
            release.set()
    assert closed_after_write == [True]
    assert list(tmp_path.iterdir()) == []
