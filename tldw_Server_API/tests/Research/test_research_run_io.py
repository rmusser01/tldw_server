"""Real Research routes and SSE readers under slow storage, Jobs and consumers."""

import asyncio
import json
import threading
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import research_runs
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user
from tldw_Server_API.app.core.Research.service import ResearchService
from tldw_Server_API.tests.Research.test_research_runs_api import DummyJobs


@pytest.fixture
def research_app(tmp_path, monkeypatch):
    service = ResearchService(
        research_db_path=tmp_path / "runs.sqlite", outputs_dir=tmp_path / "outputs", job_manager=DummyJobs()
    )
    app = FastAPI()
    app.include_router(research_runs.router, prefix="/api/v1")
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[research_runs.get_research_service] = lambda: service

    @app.get("/pulse")
    async def pulse():
        return {"alive": True}

    monkeypatch.setenv("RESEARCH_RUNS_SSE_POLL_INTERVAL", "0.015")
    monkeypatch.setenv("RESEARCH_RUNS_SSE_TEST_MAX_SECONDS", "8")
    monkeypatch.setenv("STREAM_QUEUE_MAXSIZE", "2")
    db = service._db_for_user("1")
    run = db.create_session(
        owner_user_id="1", query="sample", source_policy="balanced", autonomy_mode="checkpointed", limits_json={}
    )
    return app, service, db, run.id


def record(db, run_id, count, *, terminal=False):
    rows = []
    for i in range(count):
        ended = terminal and i == count - 1
        rows.append(
            db.record_run_event(
                owner_user_id="1",
                session_id=run_id,
                event_type="terminal" if ended else "status",
                event_payload={"status": "completed" if ended else "running", "n": i},
                phase="completed" if ended else "drafting_plan",
            ).id
        )
    if terminal:
        db.update_status(run_id, status="completed")
    return rows


def stream_events(data):
    records = []
    for block in data.split("\n\n"):
        use = [line[6:] for line in block.splitlines() if line.startswith("data: ")]
        if use and use[0] != "[DONE]":
            records.append(json.loads(use[0]))
    return [entry for entry in records if "replayed" in entry]


async def drive_stream(app, run_id, send_body, disconnect, after=0):
    """Exercise StreamingResponse with actual ASGI backpressure and disconnect messages."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "scheme": "http",
        "method": "GET",
        "path": f"/api/v1/research/runs/{run_id}/events/stream",
        "query_string": f"after_id={after}".encode(),
        "headers": [],
        "server": ("test", 80),
        "client": ("client", 1),
    }

    async def receive():
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body":
            await send_body(message["body"].decode())
        elif message["type"] == "http.response.start":
            assert message["status"] == 200  # nosec B101 -- the genuine SSE route opened.

    await app(scope, receive, send)


@pytest.mark.asyncio
async def test_reconnect_pages_through_terminal_with_ordered_cursor(research_app, monkeypatch):
    app, service, db, run_id = research_app
    ids = record(db, run_id, 197, terminal=True)
    base = service.list_run_events_after
    snapshot = service.get_stream_snapshot
    reads, snapshots = [], []

    def observed_snapshot(**kwargs):
        snapshots.append(kwargs["session_id"])
        return snapshot(**kwargs)

    monkeypatch.setattr(service, "get_stream_snapshot", observed_snapshot)

    def observed(**kwargs):
        rows = base(**kwargs)
        reads.append((kwargs.get("limit"), kwargs["after_id"], len(rows), threading.get_ident()))
        return rows

    monkeypatch.setattr(service, "list_run_events_after", observed)
    output = []

    async def receive(line):
        output.append(line)

    await asyncio.wait_for(drive_stream(app, run_id, receive, asyncio.Event(), after=ids[63]), 8)
    assert len(reads) >= 3 and all(0 < n <= 64 for n, *_ in reads)  # nosec B101 -- finite keyset pages.
    assert reads[0][1] == ids[63] and reads[1][1] == ids[127]  # nosec B101 -- boundary cursor.
    assert all(tid != threading.get_ident() for *_, tid in reads)  # nosec B101 -- SQLite does not block ASGI.
    persisted = stream_events("".join(output))
    assert [item["event_id"] for item in persisted] == ids[64:]  # nosec B101
    assert 1 <= len(snapshots) <= 2  # nosec B101 -- historical status pages reuse the authorized snapshot.
    assert all(item["replayed"] for item in persisted)  # nosec B101
    assert "".join(output).count("event: terminal") == 1 and "[DONE]" in "".join(output)  # nosec B101


@pytest.mark.asyncio
async def test_slow_consumer_bounds_reads_and_disconnect_stops_catchup(research_app, monkeypatch):
    app, service, db, run_id = research_app
    record(db, run_id, 180)
    first_page = threading.Event()
    disconnect, stalled = asyncio.Event(), asyncio.Event()
    observed = []
    base = service.list_run_events_after

    def observe(**kwargs):
        rows = base(**kwargs)
        observed.append((kwargs.get("limit"), len(rows)))
        first_page.set()
        return rows

    monkeypatch.setattr(service, "list_run_events_after", observe)
    pending = []

    async def send(line):
        pending.append(line)
        if "replayed" in line:
            stalled.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(drive_stream(app, run_id, send, disconnect))
    try:
        await asyncio.wait_for(stalled.wait(), 2)
        assert first_page.is_set() and len(observed) == 1  # nosec B101
        assert 0 < observed[0][1] <= 64  # nosec B101 -- the receiver has not drained the first page.
        await asyncio.to_thread(record, db, run_id, 4)
    finally:
        disconnect.set()
        await asyncio.wait_for(task, 2)
    before = list(observed)
    await asyncio.sleep(0.05)
    assert observed == before  # nosec B101 -- disconnect stops new reads.
    wire = "".join(pending)
    assert "[DONE]" not in wire and '"error"' not in wire  # nosec B101 -- disconnect is ordinary cancellation.


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint,method,path",
    [
        ("create_session", "POST", ""),
        ("list_sessions", "GET", ""),
        ("get_session", "GET", "/example"),
        ("delete_run", "DELETE", "/example"),
        ("get_bundle", "GET", "/example/bundle"),
        ("get_artifact", "GET", "/example/artifacts/report_v1.md"),
        ("pause_run", "POST", "/example/pause"),
        ("resume_run", "POST", "/example/resume"),
        ("cancel_run", "POST", "/example/cancel"),
        ("approve_checkpoint", "POST", "/example/checkpoints/c1/patch-and-approve"),
    ],
)
async def test_normal_routes_leave_event_loop_free(research_app, monkeypatch, endpoint, method, path):
    app, service, _, _ = research_app
    entered, release = threading.Event(), threading.Event()
    threads = []

    def slow(**kwargs):
        threads.append(threading.get_ident())
        entered.set()
        release.wait(timeout=1)
        if endpoint == "list_sessions":
            return []
        raise KeyError("example")

    monkeypatch.setattr(service, endpoint, slow)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
        task = asyncio.create_task(
            client.request(
                method,
                "/api/v1/research/runs" + path,
                json={"query": "sample"} if endpoint == "create_session" else None,
            )
        )
        try:
            assert await asyncio.to_thread(entered.wait, 2)  # nosec B101
            assert (await client.get("/pulse")).status_code == 200  # nosec B101
            assert threads == [threads[0]] and threads[0] != threading.get_ident()  # nosec B101
            assert not task.done()  # nosec B101 -- the other request completed before the stalled read.
        finally:
            release.set()
            reply = await task
    assert reply.status_code == (200 if endpoint == "list_sessions" else 404)  # nosec B101


@pytest.mark.asyncio
async def test_sse_heartbeats_during_slow_jobs_read_then_cancels(research_app, monkeypatch):
    app, service, db, run_id = research_app
    db.attach_active_job(run_id, "42")
    jobs = service.get_job_manager()
    entered, release = threading.Event(), threading.Event()
    calls = []

    def get_job(job_id):
        calls.append(threading.get_ident())
        if len(calls) >= 2:
            entered.set()
            release.wait(timeout=1)
        return {"id": job_id, "status": "running"}

    monkeypatch.setattr(jobs, "get_job", get_job, raising=False)
    disconnect, heartbeat = asyncio.Event(), asyncio.Event()

    async def receive(line):
        if entered.is_set() and not release.is_set() and "heartbeat" in line:
            heartbeat.set()

    task = asyncio.create_task(drive_stream(app, run_id, receive, disconnect))
    try:
        assert await asyncio.to_thread(entered.wait, 2)  # nosec B101
        await asyncio.wait_for(heartbeat.wait(), 0.5)
        assert all(tid != threading.get_ident() for tid in calls)  # nosec B101
        disconnect.set()
        await asyncio.wait_for(task, 0.5)
    finally:
        disconnect.set()
        release.set()
        await asyncio.wait_for(task, 2)


@pytest.mark.asyncio
async def test_discovery_cold_snapshot_store_leaves_asgi_responsive(tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import research_discovery
    from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB
    from tldw_Server_API.app.core.Research.discovery.service import ResearchDiscoveryService
    from tldw_Server_API.tests.Research.test_research_discovery_service import FakeRouter, NoopOAResolver, source_status

    entered, release = threading.Event(), threading.Event()
    threads = []

    def store(owner):
        threads.append(threading.get_ident())
        entered.set()
        release.wait(timeout=1)
        return ResearchSessionsDB(tmp_path / f"{owner}.sqlite")

    service = ResearchDiscoveryService(
        router=FakeRouter(statuses=[source_status("openalex", "ok")]), oa_resolver=NoopOAResolver(), db_factory=store
    )
    app = FastAPI()
    app.include_router(research_discovery.router, prefix="/api/v1/research")
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[research_discovery.get_research_discovery_service] = lambda: service

    @app.get("/pulse")
    async def pulse():
        return True

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
        # Warm the real rate-limit/auth dependencies, not the snapshot store.
        assert (await client.get("/api/v1/research/sources")).status_code == 200
        assert not entered.is_set()
        task = asyncio.create_task(
            client.post("/api/v1/research/discovery/search", json={"query": "papers", "source_ids": ["openalex"]})
        )
        try:
            assert await asyncio.to_thread(entered.wait, 2)  # nosec B101
            assert (await client.get("/pulse")).status_code == 200  # nosec B101
            assert threads[0] != threading.get_ident() and not task.done()  # nosec B101
        finally:
            release.set()
            reply = await task
        assert reply.status_code == 200 and reply.json()["discovery_id"]  # nosec B101


@pytest.mark.asyncio
async def test_character_attachment_cold_lookup_and_warm_settings_reads(tmp_path, monkeypatch):
    import sqlite3
    from pathlib import Path

    from tldw_Server_API.app.core.AuthNZ.settings import get_settings, reset_settings
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.main import app as main_app
    from tldw_Server_API.tests.Character_Chat.test_chat_settings_endpoints import (
        _create_chat,
        _create_research_run,
        _valid_attachment,
    )

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    reset_settings()
    path = DatabasePaths.get_research_sessions_db_path("1")
    real_connect = sqlite3.connect
    first, release = threading.Event(), threading.Event()
    threads, sql = [], []

    def connect(database, *args, **kwargs):
        if Path(database) == path:
            threads.append(threading.get_ident())
            if not first.is_set():
                first.set()
                release.wait(timeout=1)
            conn = real_connect(database, *args, **kwargs)
            conn.set_trace_callback(sql.append)
            return conn
        return real_connect(database, *args, **kwargs)

    app = FastAPI()

    @app.get("/pulse")
    async def pulse():
        return True

    app.mount("/", main_app)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
            headers = {"X-API-KEY": get_settings().SINGLE_USER_API_KEY}
            chat_id = await _create_chat(client, headers)
            url = f"/api/v1/chats/{chat_id}/settings"
            monkeypatch.setattr(sqlite3, "connect", connect)

            def send(run_id):
                return client.put(
                    url,
                    headers=headers,
                    json={"settings": {"schemaVersion": 2, "deepResearchAttachment": _valid_attachment(run_id=run_id)}},
                )

            task = asyncio.create_task(send("no-run"))
            try:
                assert await asyncio.to_thread(first.wait, 2)  # nosec B101
                assert (await client.get("/pulse")).status_code == 200  # nosec B101
                assert threads[0] != threading.get_ident() and not task.done()  # nosec B101
            finally:
                release.set()
                missing = await task
            assert missing.status_code == 422  # nosec B101
            run_id = await asyncio.to_thread(_create_research_run)
            sql.clear()
            assert (await send(run_id)).status_code == 200  # nosec B101
            for _ in range(2):
                received = await client.get(url, headers=headers)
                assert received.json()["settings"]["deepResearchAttachment"]["run_id"] == run_id  # nosec B101
            assert not any(s.lstrip().upper().startswith(("CREATE ", "ALTER ")) for s in sql)  # nosec B101
    finally:
        reset_settings()


@pytest.mark.asyncio
async def test_live_appends_cross_multiple_pages_after_slow_replay(research_app, monkeypatch):
    app, service, db, run_id = research_app
    # The 137 writes below count toward the stream lifetime; on a slow Windows runner they outlasted 8 s.
    monkeypatch.setenv("RESEARCH_RUNS_SSE_TEST_MAX_SECONDS", "120")
    initial = record(db, run_id, 75)
    first, resume = asyncio.Event(), asyncio.Event()
    fragments, reads = [], []
    original = service.list_run_events_after

    def read(**kwargs):
        rows = original(**kwargs)
        reads.append((kwargs.get("limit"), kwargs["after_id"], len(rows)))
        return rows

    monkeypatch.setattr(service, "list_run_events_after", read)

    async def send(line):
        fragments.append(line)
        if "replayed" in line and not first.is_set():
            first.set()
            await resume.wait()

    stream = asyncio.create_task(drive_stream(app, run_id, send, asyncio.Event()))
    try:
        await asyncio.wait_for(first.wait(), 2)
        assert len(reads) == 1 and reads[0][2] < len(initial)  # nosec B101 -- bounded before first emission.
        appended = await asyncio.to_thread(record, db, run_id, 137, terminal=True)
    finally:
        resume.set()
    await asyncio.wait_for(stream, 60)
    events = stream_events("".join(fragments))
    assert [entry["event_id"] for entry in events] == initial + appended  # nosec B101 -- no gaps or duplicates.
    assert [entry["replayed"] for entry in events] == [True] * len(initial) + [False] * len(appended)  # nosec B101
    assert len(reads) >= 4 and all(0 < limit <= 64 for limit, _, _ in reads)  # nosec B101


@pytest.mark.asyncio
async def test_disconnect_during_sqlite_read_starts_no_subsequent_jobs_poll(research_app, monkeypatch):
    app, service, db, run_id = research_app
    db.attach_active_job(run_id, "42")
    jobs_reads = []
    monkeypatch.setattr(service.get_job_manager(), "get_job", lambda _id: jobs_reads.append(_id), raising=False)
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    original = service.list_run_events_after

    def stalled(**kwargs):
        entered.set()
        release.wait(timeout=1)
        try:
            return original(**kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(service, "list_run_events_after", stalled)
    disconnect = asyncio.Event()

    async def send(line):
        return None

    task = asyncio.create_task(drive_stream(app, run_id, send, disconnect))
    try:
        assert await asyncio.to_thread(entered.wait, 2)  # nosec B101
        disconnect.set()
        await asyncio.wait_for(task, 0.5)
    finally:
        release.set()
        disconnect.set()
        await task
    assert await asyncio.to_thread(finished.wait, 2)  # nosec B101 -- leave the already-started read to close its handle.
    await asyncio.sleep(0.05)
    assert jobs_reads == [42]  # nosec B101 -- only the initial authorized snapshot fetched Jobs.


@pytest.mark.asyncio
async def test_actual_artifact_file_read_runs_off_loop_and_preserves_content(research_app, monkeypatch, tmp_path):
    from pathlib import Path

    app, service, db, run_id = research_app
    path = tmp_path / "report_v1.md"
    path.write_text("stored report", encoding="utf-8")
    db.record_artifact(
        session_id=run_id,
        artifact_name=path.name,
        artifact_version=1,
        storage_path=str(path),
        content_type="text/markdown",
        byte_size=path.stat().st_size,
        checksum="test",
        phase="completed",
    )
    entered, release = threading.Event(), threading.Event()
    threads = []
    original = Path.read_text

    def slow_read(self, *args, **kwargs):
        if self == path:
            threads.append(threading.get_ident())
            entered.set()
            release.wait(timeout=1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", slow_read)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client:
        url = f"/api/v1/research/runs/{run_id}/artifacts/{path.name}"
        pending = asyncio.create_task(client.get(url))
        try:
            assert await asyncio.to_thread(entered.wait, 2)  # nosec B101
            assert (await client.get("/pulse")).json() == {"alive": True}  # nosec B101
            assert threads[0] != threading.get_ident() and not pending.done()  # nosec B101
        finally:
            release.set()
            reply = await pending
        assert reply.status_code == 200 and reply.json()["content"] == "stored report"  # nosec B101
        app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=2)
        assert (await client.get(url)).status_code == 404 and len(threads) == 1  # nosec B101 -- no foreign file read.


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_poll", [1, 2], ids=["initial-replay", "later-catchup"])
async def test_failed_producer_returns_one_sanitized_error_and_observes_task(research_app, monkeypatch, failing_poll):
    import gc
    import sqlite3
    from contextlib import closing

    app, service, db, run_id = research_app
    # The producer must stop inside the outer one-second deadline on its own.
    monkeypatch.setenv("RESEARCH_RUNS_SSE_TEST_MAX_SECONDS", "30")
    monkeypatch.delenv("STREAM_MAX_DURATION_S", raising=False)
    original = service.list_run_events_after
    polls = []

    def drop_event_storage(**kwargs):
        polls.append(kwargs["after_id"])
        if len(polls) == failing_poll:
            with closing(sqlite3.connect(db.db_path)) as conn, conn:
                conn.execute("DROP TABLE research_run_events")
        return original(**kwargs)

    monkeypatch.setattr(service, "list_run_events_after", drop_event_storage)
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()
    failures, chunks = [], []
    loop.set_exception_handler(lambda _loop, ctx: failures.append(ctx))

    async def receive(line):
        chunks.append(line)

    try:
        await asyncio.wait_for(drive_stream(app, run_id, receive, asyncio.Event()), 1)
        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous)
    output = "".join(chunks)
    decoded = [
        json.loads(line[6:]) for line in output.splitlines() if line.startswith("data: ") and "[DONE]" not in line
    ]
    errors = [item["error"] for item in decoded if "error" in item]
    assert len(errors) == 1 and errors[0]["code"] == "research_stream_error"  # nosec B101
    assert "research_run_events" not in output and str(db.db_path) not in output  # nosec B101
    assert output.count("[DONE]") == 1 and output.rstrip().endswith("[DONE]")  # nosec B101
    assert len(polls) == failing_poll and not failures  # nosec B101 -- observe the failed producer.
