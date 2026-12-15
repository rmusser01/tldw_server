"""Serve one complete retained representation even while another upload replaces it."""

import asyncio
from contextlib import asynccontextmanager
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from starlette.requests import ClientDisconnect

from tldw_Server_API.app.api.v1.endpoints.media import file as media_file
from tldw_Server_API.app.core import Storage
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.Ingestion_Media_Processing.persistence import cleanup_superseded_original_files
from tldw_Server_API.app.core.Storage import filesystem_storage
from tldw_Server_API.app.core.Storage.filesystem_storage import FileSystemStorage
from tldw_Server_API.app.core.Storage.storage_interface import StorageBackend, StorageError

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
DATA = bytes(range(256)) * 1100
NEW = b"replacement"


@pytest.fixture
def stored(tmp_path, monkeypatch):
    db = MediaDatabase(str(tmp_path / "media.db"), client_id="1")
    storage = FileSystemStorage(tmp_path / "files")
    monkeypatch.setattr(Storage, "get_storage_backend", lambda: storage)
    mid, _, _ = db.add_media_with_keywords(title="Document", media_type="pdf", content="text")
    app = FastAPI()
    app.include_router(media_file.router, prefix="/media")
    app.dependency_overrides[media_file.get_media_db_for_user] = lambda: db
    app.dependency_overrides[media_file.get_request_user] = lambda: SimpleNamespace(id=1)

    async def publish(data, name):
        key = await storage.store("1", mid, name, data)
        db.insert_media_file(mid, "original", key, file_size=len(data), checksum=sha256(data).hexdigest())
        await cleanup_superseded_original_files(db, storage, mid)
        return key

    try:
        yield app, storage, f"/media/{mid}/file", publish
    finally:
        db.close_connection()


def observe_file(monkeypatch):
    original = filesystem_storage.aiofiles.open
    operations = []

    @asynccontextmanager
    async def traced(path, mode):
        async with original(path, mode) as handle:
            if mode != "rb":
                yield handle
                return

            class Reader:
                async def seek(self, offset):
                    operations.append(("seek", offset))
                    return await handle.seek(offset)

                async def read(self, size):
                    operations.append(("read", size))
                    return await handle.read(size)

            try:
                yield Reader()
            finally:
                operations.append(("close", None))

    monkeypatch.setattr(filesystem_storage.aiofiles, "open", traced)
    return operations


@pytest.mark.parametrize(
    "requested,start,end",
    [
        ("bytes=-113", len(DATA) - 113, len(DATA) - 1),
        ("bytes=74000-144000", 74000, 144000),
        ("bytes=260000-", 260000, len(DATA) - 1),
    ],
)
async def test_native_range_opens_once_and_reads_only_requested_bytes(stored, monkeypatch, requested, start, end):
    app, _, url, publish = stored
    await publish(DATA, "legacy.pdf")
    ops = observe_file(monkeypatch)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture") as client:
        response = await client.get(url, headers={"Range": requested})
    assert response.status_code == 206  # nosec B101
    assert response.content == DATA[start : end + 1]  # nosec B101
    assert response.headers["content-range"] == f"bytes {start}-{end}/{len(DATA)}"  # nosec B101
    assert response.headers["content-length"] == str(end - start + 1)  # nosec B101
    assert [value for op, value in ops if op == "seek"] == [start]  # nosec B101
    assert sum(value for op, value in ops if op == "read") == end - start + 1  # nosec B101
    assert ops.count(("close", None)) == 1  # nosec B101


@pytest.mark.parametrize("headers,expected", [({}, DATA), ({"Range": "bytes=60000-130000"}, DATA[60000:130001])])
async def test_replacement_after_headers_streams_the_advertised_version(stored, headers, expected):
    app, _, url, publish = stored
    await publish(DATA, "original.pdf")
    entered, release = asyncio.Event(), asyncio.Event()

    async def slow_response(scope, receive, send):
        async def delayed_send(message):
            await send(message)
            if message["type"] == "http.response.start":
                entered.set()
                await release.wait()

        await app(scope, receive, delayed_send)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=slow_response, raise_app_exceptions=False), base_url="http://fixture"
    ) as client:
        pending = asyncio.create_task(client.get(url, headers=headers))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            await publish(NEW, "replacement.pdf")
        finally:
            release.set()
        response = await pending
        current = await client.get(url)
    assert response.content == expected  # nosec B101
    assert int(response.headers["content-length"]) == len(expected)  # nosec B101
    assert response.headers["etag"] == f'"{sha256(DATA).hexdigest()}"'  # nosec B101
    assert current.content == NEW  # nosec B101


@pytest.mark.parametrize("protocol", ["2.3", "2.4"])
async def test_interrupted_send_closes_open_file(stored, monkeypatch, protocol):
    app, _, url, publish = stored
    await publish(DATA, "original.pdf")
    operations = observe_file(monkeypatch)
    scope = {
        "type": "http",
        "method": "GET",
        "path": url,
        "query_string": b"",
        "headers": [],
        "asgi": {"version": "3.0", "spec_version": protocol},
        "http_version": "1.1",
        "scheme": "http",
        "server": ("fixture", 80),
        "client": ("fixture", 1),
        "root_path": "",
    }
    started = asyncio.Event()

    async def receive():
        await started.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body":
            started.set()
            if protocol == "2.4":
                raise OSError("fixture closed")
            await asyncio.Event().wait()

    if protocol == "2.4":
        with pytest.raises(ClientDisconnect):
            await asyncio.wait_for(app(scope, receive, send), timeout=5)
    else:
        await asyncio.wait_for(app(scope, receive, send), timeout=5)
    assert operations.count(("close", None)) == 1  # nosec B101


@pytest.mark.parametrize("method", ["GET", "HEAD"])
async def test_open_rechecks_a_registration_retired_before_read(stored, monkeypatch, method):
    app, storage, url, publish = stored
    old = await publish(DATA, "original.pdf")
    exists = storage.exists

    async def replace_after_lookup(path):
        present = await exists(path)
        if path == old:
            await publish(NEW, "current.pdf")
        return present

    monkeypatch.setattr(storage, "exists", replace_after_lookup)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture") as client:
        response = await client.request(method, url)
    assert response.status_code == 200  # nosec B101
    assert response.headers["etag"] == f'"{sha256(NEW).hexdigest()}"'  # nosec B101
    assert response.headers["content-length"] == str(len(NEW))  # nosec B101
    assert response.content == (NEW if method == "GET" else b"")  # nosec B101


class LegacyBackend:
    """The original interface offers retrieve() and its sequential stream adapter."""

    retrieve_stream = StorageBackend.retrieve_stream

    def __init__(self, data, error=None):
        self.handle = BytesIO(data)
        self.error = error

    async def exists(self, path):
        return True

    async def retrieve(self, path):
        if self.error:
            raise self.error
        return self.handle


@pytest.mark.parametrize("headers,expected", [({}, DATA), ({"Range": "bytes=-19"}, DATA[-19:])])
async def test_existing_retrieve_only_backend_serves_and_closes(stored, monkeypatch, headers, expected):
    app, _, url, publish = stored
    await publish(DATA, "legacy.txt")
    backend = LegacyBackend(DATA)
    monkeypatch.setattr(Storage, "get_storage_backend", lambda: backend)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture") as client:
        response = await client.get(url, headers=headers)
    assert response.status_code == (206 if headers else 200)  # nosec B101
    assert response.content == expected  # nosec B101
    assert backend.handle.closed  # nosec B101


@pytest.mark.parametrize("error,status", [(FileNotFoundError("gone"), 404), (StorageError("unavailable"), 500)])
@pytest.mark.parametrize("headers", [{}, {"Range": "bytes=3-5"}])
async def test_opener_failure_precedes_content_headers(stored, monkeypatch, error, status, headers):
    app, _, url, publish = stored
    await publish(DATA, "legacy.txt")
    monkeypatch.setattr(Storage, "get_storage_backend", lambda: LegacyBackend(DATA, error))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture") as client:
        response = await client.get(url, headers=headers)
    assert response.status_code == status  # nosec B101
    assert "etag" not in response.headers  # nosec B101


async def test_empty_file_has_consistent_full_and_range_responses(stored):
    app, _, url, publish = stored
    await publish(b"", "empty.txt")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture") as client:
        for method in ("GET", "HEAD"):
            response = await client.request(method, url)
            assert response.status_code == 200  # nosec B101
            assert response.headers["content-length"] == "0"  # nosec B101
            assert response.content == b""  # nosec B101
        invalid = await client.get(url, headers={"Range": "bytes=0-0"})
    assert invalid.status_code == 416  # nosec B101
    assert invalid.headers["content-range"] == "bytes */0"  # nosec B101


async def test_failed_preflight_closes_backend_iterator(stored, monkeypatch):
    app, _, url, publish = stored
    await publish(DATA, "legacy.txt")

    class Unavailable(LegacyBackend):
        closed = False

        def retrieve_stream(self, path):
            return self

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StorageError("read failed after opening")

        async def aclose(self):
            self.closed = True

    backend = Unavailable(DATA)
    monkeypatch.setattr(Storage, "get_storage_backend", lambda: backend)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture") as client:
        response = await client.get(url)
    assert response.status_code == 500  # nosec B101
    assert backend.closed  # nosec B101
