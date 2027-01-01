"""Real MediaWiki revision histories and request-owned NDJSON streaming."""

import asyncio
import contextlib
import io
import json
import sqlite3
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from starlette.datastructures import Headers, UploadFile

from tldw_Server_API.app.api.v1.endpoints.media import process_mediawiki as routes
from tldw_Server_API.app.api.v1.schemas.media_request_models import MediaWikiDumpOptionsForm
from tldw_Server_API.app.core.Ingestion_Media_Processing.MediaWiki import Media_Wiki as wiki
from tldw_Server_API.tests.test_mediawiki_ephemeral_smoke import _build_mediawiki_client, _mini_mediawiki_xml

ROUTES = ("process-dump", "ingest-dump")


def dump(pages):
    header = _mini_mediawiki_xml().partition("<page>")[0]
    records = []
    for page, namespace, revisions, redirect in pages:
        heading = f"<page><title>P{page}</title><ns>{namespace}</ns><id>{page}</id>"
        if redirect:
            heading += '<redirect title="Other"/>'
        body = "".join(
            f"<revision><id>{revision}</id><timestamp>2024-10-08T12:34:56Z</timestamp>"
            f"<contributor><id>1</id><username>Writer</username></contributor>"
            f"<text>Revision {revision}</text></revision>"
            for revision in revisions
        )
        records.append(heading + body + "</page>")
    return (header + "".join(records) + "</mediawiki>").encode()


HISTORY = [(1, 0, (11, 12, 13), False), (2, 0, (21,), False)]


class LocalWriter:
    """Record storage calls through a real thread-affine SQLite handle."""

    def __init__(self, path):
        self.path = path
        self.conn = None
        self.writes = []
        self.closed = []

    def add_media_with_keywords(self, **kwargs):
        if self.conn is None:
            self.conn = sqlite3.connect(self.path)
            self.conn.execute("CREATE TABLE IF NOT EXISTS revisions (content TEXT)")
        with self.conn:
            self.conn.execute("INSERT INTO revisions VALUES (?)", (kwargs["content"],))
        self.writes.append(threading.get_ident())
        return len(self.writes), "uuid", "Added"

    def release_context_connection(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None
            self.closed.append(threading.get_ident())


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    # The public ingest route persists through LocalWriter. External vector work stays local.
    monkeypatch.setattr(wiki, "_store_mediawiki_chunks_in_vector_db", lambda **kwargs: (True, "ok"))
    return LocalWriter(tmp_path / "writer.sqlite")


def options():
    return MediaWikiDumpOptionsForm(wiki_name="History", namespaces_str="0")


async def endpoint(route, payload, writer):
    if route == "ingest-dump":
        return await routes.ingest_mediawiki_dump_endpoint(options(), payload, writer, SimpleNamespace(id_str="42"))
    return await routes.process_mediawiki_dump_ephemeral_endpoint(options(), payload)


def upload(data):
    return UploadFile(io.BytesIO(data), filename="history.xml", headers=Headers({"content-type": "application/xml"}))


def temps(directory):
    return list(directory.glob("mediawiki_*"))


@pytest.mark.parametrize("route", ROUTES)
def test_filtered_multi_revision_dump_keeps_wire_contract_and_completed_page_count(setup, tmp_path, monkeypatch, route):
    pages = [HISTORY[0], (6, 1, (61,), False), (7, 0, (71,), True), HISTORY[1]]
    client = _build_mediawiki_client(monkeypatch, tmp_path, media_db=setup)
    response = client.post(
        f"/api/v1/media/mediawiki/{route}",
        files={"dump_file": ("history.xml", dump(pages), "application/xml")},
        data={"wiki_name": "History", "namespaces_str": "0", "skip_redirects": "true"},
    )
    assert response.status_code == 200 and response.headers["content-type"].startswith("application/x-ndjson")  # nosec B101
    rows = [json.loads(line) for line in response.text.splitlines()]
    assert rows[0]["type"] == "progress_total" and rows[0]["total_pages"] is None  # nosec B101
    assert rows[-1]["type"] == "summary" and rows[-1]["total_pages"] == 2 and "Processed 2/2 pages" in rows[-1]["message"]  # nosec B101
    items = rows[1:-1]
    if route == "ingest-dump":
        assert [row["progress_percent"] for row in items] == [None, None, None, None]  # nosec B101
        items = [row["data"] for row in items]
        with contextlib.closing(sqlite3.connect(setup.path)) as conn:
            saved = [r[0] for r in conn.execute("SELECT content FROM revisions ORDER BY rowid")]
        assert saved == ["Revision 11", "Revision 12", "Revision 13", "Revision 21"]  # nosec B101
    assert [r["revision_id"] for r in items] == [11, 12, 13, 21]  # nosec B101
    assert not temps(tmp_path)  # nosec B101


def test_resume_after_partial_page_replays_its_unfinished_revisions(setup, tmp_path):
    path = tmp_path / "history.xml"
    path.write_bytes(dump([(1, 0, (10,), False), (2, 0, (20, 21, 22), False), (3, 0, (30,), False)]))
    callbacks = []

    def events():
        return wiki.import_mediawiki_dump(
            str(path),
            "History",
            store_to_db=True,
            store_to_vector_db=False,
            allowed_dir=tmp_path,
            media_writer=setup,
            checkpoint_identity_scope="history-owner",
            progress_callback=lambda p, m: callbacks.append(p),
        )

    try:
        with contextlib.closing(events()) as first:
            assert next(first)["total_pages"] is None  # nosec B101
            assert next(first)["data"]["revision_id"] == 10  # nosec B101
            assert next(first)["data"]["revision_id"] == 20  # nosec B101
        (checkpoint,) = (tmp_path / "checkpoints").glob("*.json")
        assert (
            wiki.load_checkpoint(str(checkpoint), position_field="completed_revisions") == 2
        )  # nosec B101 -- completed revisions are skipped; unfinished revisions resume strictly after them.
        callbacks.clear()
        resumed = list(events())
        assert [r["data"]["revision_id"] for r in resumed if r["type"] == "item_result"] == [21, 22, 30]  # nosec B101
        assert [r["page_id"] for r in resumed if r["type"] == "progress_item"] == [1, 2]  # nosec B101
        assert callbacks == [None, None, None, None, None]  # nosec B101
        assert resumed[-1]["total_pages"] == 3 and "Processed 3/3 pages" in resumed[-1]["message"] and not checkpoint.exists()  # nosec B101
    finally:
        setup.release_context_connection()


@pytest.mark.parametrize("pages,count", [([], 0), ([(1, 0, (), False)], 1), ([(1, 0, (10,), False)], 1)])
def test_empty_and_single_revision_pages_have_defined_totals(setup, tmp_path, pages, count):
    path = tmp_path / "mini.xml"
    path.write_bytes(dump(pages))
    events = list(
        wiki.import_mediawiki_dump(
            str(path), "History", store_to_db=False, store_to_vector_db=False, allowed_dir=tmp_path
        )
    )
    has_revisions = bool(pages and pages[0][2])
    assert events[0]["type"] == "progress_total"  # nosec B101
    assert events[0]["total_pages"] == (None if has_revisions else count)  # nosec B101
    assert events[-1]["total_pages"] == count  # nosec B101
    assert f"Processed {count}/{count} pages" in events[-1]["message"]  # nosec B101
    assert [r["progress_percent"] for r in events if r["type"] == "item_result"] == (
        [None] if has_revisions else []
    )  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("cancel_at", ["read", "close"])
async def test_cancelled_upload_releases_staged_copy_and_propagates(setup, tmp_path, route, cancel_at):
    reached = asyncio.Event()

    class BlockedUpload:
        filename = "history.xml"
        content_type = "application/xml"
        reads = 0
        closed = False

        async def read(self, _size):
            self.reads += 1
            if self.reads == 1:
                return dump(HISTORY)
            if cancel_at == "read":
                reached.set()
                await asyncio.Event().wait()
            return b""

        async def close(self):
            self.closed = True
            if cancel_at == "close":
                reached.set()
                await asyncio.Event().wait()

    file = BlockedUpload()
    task = asyncio.create_task(endpoint(route, file, setup))
    await asyncio.wait_for(reached.wait(), 2)
    (staged,) = temps(tmp_path)
    assert (staged / "history.xml").exists()  # nosec B101
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert file.closed and not temps(tmp_path)  # nosec B101 -- cancellation reaches the caller after cleanup.


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("failure", ["start", "first_body", "unstarted_close"])
async def test_response_handoff_and_early_close_release_staged_copy(setup, tmp_path, route, failure):
    response = await endpoint(route, upload(dump(HISTORY)), setup)
    assert len(temps(tmp_path)) == 1  # nosec B101 -- ownership transferred to the response.
    if failure == "unstarted_close":
        await response.body_iterator.aclose()
    else:

        async def send(message):
            if message["type"] == ("http.response.start" if failure == "start" else "http.response.body"):
                raise OSError("receiver closed")

        async def receive():
            await asyncio.Event().wait()

        from starlette.requests import ClientDisconnect

        with pytest.raises(ClientDisconnect):
            await response({"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}}, receive, send)
    assert not temps(tmp_path)  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
async def test_gated_count_and_item_allow_unrelated_http_and_no_item_delay(setup, monkeypatch, tmp_path, route):
    app = _build_mediawiki_client(monkeypatch, tmp_path, media_db=setup).app

    @app.get("/pulse")
    async def pulse():
        return {"alive": True}

    loop_thread = threading.get_ident()
    parse_entered, item_entered, parse_release, item_release = (threading.Event() for _ in range(4))
    observed = []

    def gate(original, entered, release):
        def run(*args, **kwargs):
            observed.append(threading.get_ident())
            entered.set()
            release.wait(timeout=0.75)
            return original(*args, **kwargs)

        return run

    monkeypatch.setattr(wiki.mwparserfromhell, "parse", gate(wiki.mwparserfromhell.parse, parse_entered, parse_release))
    monkeypatch.setattr(wiki, "process_single_item", gate(wiki.process_single_item, item_entered, item_release))
    delays = []
    sleep = asyncio.sleep

    async def observed_sleep(delay, *args, **kwargs):
        if delay > 0:
            delays.append(delay)
        return await sleep(delay, *args, **kwargs)

    monkeypatch.setattr(asyncio, "sleep", observed_sleep)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
            task = asyncio.create_task(
                client.post(
                    f"/api/v1/media/mediawiki/{route}",
                    files={"dump_file": ("history.xml", dump(HISTORY), "application/xml")},
                    data={"wiki_name": "History"},
                )
            )
            try:
                for entered, release in [(parse_entered, parse_release), (item_entered, item_release)]:
                    assert await asyncio.to_thread(entered.wait, 30)  # nosec B101
                    assert (await client.get("/pulse")).status_code == 200 and not task.done()  # nosec B101
                    assert observed[-1] != loop_thread  # nosec B101 -- parse and storage share an independent worker.
                    release.set()
            finally:
                parse_release.set()
                item_release.set()
                response = await task
        assert len(set(observed)) == 1 and delays == []  # nosec B101
        lines = [json.loads(line) for line in response.text.splitlines()]
        assert lines[0]["total_pages"] is None  # nosec B101
        assert lines[-1]["type"] == "summary" and lines[-1]["total_pages"] == 2  # nosec B101
        if route == "ingest-dump":
            assert set(setup.writes) == set(observed) and setup.closed == [observed[0]]  # nosec B101
    finally:
        if setup.writes and setup.writes[0] == loop_thread:
            setup.release_context_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("spec", ["2.3", "2.4"])
async def test_slow_network_stops_import_before_more_rows_and_closes_on_worker(
    setup, monkeypatch, tmp_path, route, spec
):
    threads, cleanup, produced = [], [], []
    released = threading.Event()
    stalled, disconnect = asyncio.Event(), asyncio.Event()

    def events(**kwargs):
        path = Path(kwargs["file_path"])
        try:
            for number in range(100):
                threads.append(threading.get_ident())
                assert path.exists()  # nosec B101
                produced.append(number)
                yield {"type": "progress_total", "total_pages": 100, "sequence": number}
        finally:
            cleanup.append((threading.get_ident(), path.exists()))
            released.set()

    monkeypatch.setattr(wiki, "import_mediawiki_dump", events)
    response = await endpoint(route, upload(dump(HISTORY)), setup)

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            stalled.set()
            await asyncio.Event().wait()

    async def receive():
        await disconnect.wait()
        return {"type": "http.disconnect"}

    task = asyncio.create_task(
        response({"type": "http", "asgi": {"version": "3.0", "spec_version": spec}}, receive, send)
    )
    try:
        await asyncio.wait_for(stalled.wait(), 2)
        assert 1 <= len(produced) <= 2 and len(temps(tmp_path)) == 1  # nosec B101 -- bounded at the network.
    finally:
        disconnect.set()
        await asyncio.wait_for(task, 2)
    assert released.is_set() and cleanup == [(threads[0], True)]  # nosec B101 -- generator closes before unlink.
    assert threads[0] != threading.get_ident() and not temps(tmp_path)  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("spec", ["2.3", "2.4"])
async def test_disconnect_during_count_stops_at_page_boundary_and_preserves_open_file(
    setup, monkeypatch, tmp_path, route, spec
):
    entered, release = threading.Event(), threading.Event()
    disconnect, notified = asyncio.Event(), asyncio.Event()
    visited, on_disk, calls = [], [], []
    original = wiki.mwxml.Dump.from_file

    def counting(handle):
        calls.append(threading.get_ident())
        parsed = original(handle)

        def pages():
            for page in parsed.pages:
                visited.append(page.id)
                if len(visited) == 1:
                    entered.set()
                    release.wait(timeout=1)
                    on_disk.append(Path(handle.name).exists() and not handle.closed)
                yield page

        return SimpleNamespace(pages=pages())

    monkeypatch.setattr(wiki.mwxml.Dump, "from_file", counting)
    response = await endpoint(route, upload(dump([(i, 0, (i * 10,), False) for i in range(1, 9)])), setup)

    async def send(message):
        pass

    async def receive():
        await disconnect.wait()
        notified.set()
        return {"type": "http.disconnect"}

    task = asyncio.create_task(
        response({"type": "http", "asgi": {"version": "3.0", "spec_version": spec}}, receive, send)
    )
    try:
        assert await asyncio.to_thread(entered.wait, 2)  # nosec B101
        assert calls == [calls[0]] and calls[0] != threading.get_ident()  # nosec B101
        disconnect.set()
        await asyncio.wait_for(notified.wait(), 1)
        await asyncio.sleep(0)
        assert len(temps(tmp_path)) == 1  # nosec B101 -- the running native read still owns its file.
    finally:
        release.set()
        disconnect.set()
        await asyncio.wait_for(task, 2)
    assert len(visited) <= 2 and len(calls) == 1  # nosec B101 -- no remaining count scan or parse pass.
    assert on_disk == [True] and not temps(tmp_path)  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "data,detail", [(b"", "Dump file is empty."), (b"invalid", "XML dump file has invalid header.")]
)
async def test_staged_validation_failure_releases_upload_and_temporary_path(setup, tmp_path, route, data, detail):
    from fastapi import HTTPException

    file = upload(data)
    with pytest.raises(HTTPException) as caught:
        await endpoint(route, file, setup)
    assert caught.value.status_code == 400 and caught.value.detail == detail  # nosec B101
    assert file.file.closed and not temps(tmp_path)  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
async def test_cancelled_staging_write_finishes_before_close_and_unlink(setup, monkeypatch, tmp_path, route):
    from aiofiles import threadpool

    original = threadpool.sync_open
    entered, release, finished = (threading.Event() for _ in range(3))
    closed = []

    class BlockingWriter(io.BufferedWriter):
        def write(self, data):
            entered.set()
            release.wait(timeout=2)
            try:
                return super().write(data)
            finally:
                finished.set()

        def close(self):
            closed.append(finished.is_set())
            return super().close()

    def local_file(path, *args, **kwargs):
        if Path(path).name == "history.xml":
            return BlockingWriter(io.FileIO(path, "w"))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(threadpool, "sync_open", local_file)
    task = asyncio.create_task(endpoint(route, upload(dump(HISTORY)), setup))
    try:
        assert await asyncio.to_thread(entered.wait, 2)  # nosec B101
        task.cancel()
        with contextlib.suppress(asyncio.TimeoutError, asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(task), timeout=0.08)
        assert len(temps(tmp_path)) == 1 and not closed  # nosec B101 -- native write still owns the file.
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert finished.is_set() and closed == [True] and not temps(tmp_path)  # nosec B101


@pytest.mark.parametrize("backend", ["sqlite", "postgresql"])
def test_packaged_request_writer_releases_native_worker_connections(setup, tmp_path, monkeypatch, request, backend):
    from collections import Counter

    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import MediaDbFactory
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    path = str(tmp_path / "media.sqlite")
    factory = (
        MediaDbFactory(
            path, "42", backend=DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        )
        if backend == "postgresql"
        else MediaDbFactory.for_sqlite_path(path, "42")
    )
    session = factory.for_request(org_id=7, team_id=9)
    pool = session.database.backend.get_pool()
    checked_out, returned = [], []
    check = pool.get_connection
    give_back = pool.return_connection

    if backend == "sqlite":
        # The packaged on-disk Media transactions open operation-local handles directly.
        connect = sqlite3.connect

        def traced_connect(database, *args, **kwargs):
            connection = connect(database, *args, **kwargs)
            if str(database) == path and threading.current_thread().name.startswith("mediawiki-import"):
                checked_out.append(connection)
            return connection

        monkeypatch.setattr(sqlite3, "connect", traced_connect)

    def acquire(*args, **kwargs):
        connection = check(*args, **kwargs)
        if threading.current_thread().name.startswith("mediawiki-import"):
            checked_out.append(connection)
        return connection

    def release(connection):
        if threading.current_thread().name.startswith("mediawiki-import"):
            returned.append(connection)
        return give_back(connection)

    monkeypatch.setattr(pool, "get_connection", acquire)
    monkeypatch.setattr(pool, "return_connection", release)
    try:
        client = _build_mediawiki_client(monkeypatch, tmp_path, media_db=session, user_id=42)
        with scoped_context(user_id="42", org_ids=[7], team_ids=[9], active_org_id=7, active_team_id=9, is_admin=True):
            request_connection = session.get_connection() if backend == "postgresql" else None
            response = client.post(
                "/api/v1/media/mediawiki/ingest-dump",
                files={"dump_file": ("history.xml", dump(HISTORY), "application/xml")},
                data={"wiki_name": "History"},
            )
            assert response.status_code == 200  # nosec B101
            rows = [json.loads(line) for line in response.text.splitlines()]
            assert rows[0]["total_pages"] is None and rows[-1]["total_pages"] == 2 and "Processed 2/2 pages" in rows[-1]["message"]  # nosec B101
            items = [r["data"] for r in rows if r["type"] == "item_result"]
            assert all(r["status"] == "Success" for r in items) and [r["revision_id"] for r in items] == [
                11,
                12,
                13,
                21,
            ]  # nosec B101
            # Check handles before another checkout could prune a thread that has just exited.
            assert checked_out  # nosec B101 -- the real writer used the import thread.
            if backend == "sqlite":
                for connection in set(checked_out):
                    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                        connection.execute("SELECT 1")
            else:
                assert all(conn is not request_connection for conn in returned)  # nosec B101 -- request owns this checkout.
                assert Counter(map(id, checked_out)) == Counter(map(id, returned))  # nosec B101
            assert session.get_media_by_id(items[-1]["media_id"])["title"] == "P2"  # nosec B101
    finally:
        session.release_context_connection()
        factory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["parse", "storage"])
async def test_disconnect_during_revision_starts_no_later_storage_or_vector_call(setup, tmp_path, monkeypatch, stage):
    entered, release = threading.Event(), threading.Event()
    disconnected, notified = asyncio.Event(), asyncio.Event()
    vector_calls = []
    owner, target = (wiki.mwparserfromhell, "parse") if stage == "parse" else (setup, "add_media_with_keywords")
    original = getattr(owner, target)

    def stalled(*args, **kwargs):
        entered.set()
        release.wait(timeout=1)
        return original(*args, **kwargs)

    def vector(**kwargs):
        vector_calls.append(kwargs["revision_id"])
        return True, "ok"

    monkeypatch.setattr(owner, target, stalled)
    monkeypatch.setattr(wiki, "_store_mediawiki_chunks_in_vector_db", vector)
    response = await endpoint("ingest-dump", upload(dump(HISTORY)), setup)

    async def receive():
        await disconnected.wait()
        notified.set()
        return {"type": "http.disconnect"}

    async def send(message):
        pass

    task = asyncio.create_task(
        response({"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}}, receive, send)
    )
    try:
        assert await asyncio.to_thread(entered.wait, 2)  # nosec B101
        disconnected.set()
        await asyncio.wait_for(notified.wait(), 1)
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(task), timeout=0.04)
        assert len(temps(tmp_path)) == 1  # nosec B101
    finally:
        release.set()
        disconnected.set()
        await asyncio.wait_for(task, 2)
    assert len(setup.writes) == (1 if stage == "storage" else 0)  # nosec B101
    assert not vector_calls and not temps(tmp_path)  # nosec B101 -- retain the in-flight call only.


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
async def test_worker_start_failure_releases_staged_file(setup, tmp_path, monkeypatch, route):
    response = await endpoint(route, upload(dump(HISTORY)), setup)

    def unavailable(*args, **kwargs):
        raise RuntimeError("worker unavailable")

    monkeypatch.setattr(response.body_iterator._worker, "submit", unavailable)

    async def receive():
        await asyncio.Event().wait()

    async def send(message):
        pass

    with pytest.raises(RuntimeError, match="worker unavailable"):
        await response({"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}}, receive, send)
    assert not temps(tmp_path)  # nosec B101 -- there is no worker to own the staged file.


@pytest.mark.parametrize("kind", ["in_memory", "wrapped_writer"])
def test_worker_preserves_in_memory_anchor_and_injected_session_writer(setup, tmp_path, monkeypatch, kind):
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import MediaDbFactory, MediaDbSession

    factory = MediaDbFactory.for_sqlite_path(":memory:", "42") if kind == "in_memory" else None
    session = factory.for_request() if factory else MediaDbSession(str(setup.path), "42", setup)
    try:
        anchor = session.get_connection() if factory else None
        client = _build_mediawiki_client(monkeypatch, tmp_path, media_db=session, user_id=42)
        reply = client.post(
            "/api/v1/media/mediawiki/ingest-dump",
            files={"dump_file": ("history.xml", dump(HISTORY), "application/xml")},
            data={"wiki_name": "History"},
        )
        assert reply.status_code == 200  # nosec B101
        rows = [json.loads(line) for line in reply.text.splitlines()]
        ids = [r["data"]["media_id"] for r in rows if r["type"] == "item_result"]
        assert len(ids) == 4 and all(ids)  # nosec B101
        if factory:
            assert session.get_connection() is anchor and session.get_media_by_id(ids[-1])["title"] == "P2"  # nosec B101
        else:
            assert setup.closed == [setup.writes[0]]  # nosec B101
    finally:
        session.release_context_connection()
        if factory:
            factory.close()
