"""Media ingestion SSE lifecycle, batch isolation and bounded status polling."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from tldw_Server_API.app.api.v1.endpoints.media import ingest_jobs
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Jobs import queue_stats
from tldw_Server_API.app.core.Jobs.manager import JobManager

pytestmark = pytest.mark.integration


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> JobManager:
    """Use real durable events with no artificial stream deadlines."""
    monkeypatch.setenv("JOBS_SSE_TEST_MAX_SECONDS", "0")
    monkeypatch.setenv("JOBS_EVENTS_OUTBOX", "true")
    monkeypatch.setenv("JOBS_EVENTS_POLL_INTERVAL", "0.02")
    monkeypatch.delenv("STREAM_IDLE_TIMEOUT_S", raising=False)
    monkeypatch.delenv("STREAM_MAX_DURATION_S", raising=False)
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    return JobManager(db_path=tmp_path / "jobs.db")


def _create(jm: JobManager, batch: str, owner: str = "1") -> int:
    """Create an indexed media job and its canonical submitted event."""
    job = jm.create_job(
        domain="media_ingest",
        queue="default",
        job_type="media_ingest_item",
        owner_user_id=owner,
        batch_group=batch,
        payload={"batch_id": batch},
    )
    return int(job["id"])


async def _open(
    jm: JobManager, batch: str | None, *, admin: bool = False, after_id: int = 0,
) -> StreamingResponse:
    """Run the mounted handler with explicit, already authenticated claims."""
    principal = AuthPrincipal(kind="user", user_id=1, roles=["admin" if admin else "user"])
    return await ingest_jobs.stream_media_ingest_job_events(
        Request({"type": "http", "app": FastAPI()}),
        batch_id=batch,
        after_id=after_id,
        current_user=ingest_jobs.User(id=1, username="reader"),
        principal=principal,
        jm=jm,
    )


async def _drain(response: StreamingResponse) -> list[Any]:
    """Read through EOF. Only the test has a watchdog, never the stream."""
    async with asyncio.timeout(3):
        output = "".join([part async for part in response.body_iterator])
    lines = [line[6:] for line in output.splitlines() if line.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    return [item for item in map(json.loads, lines[:-1]) if item != {"heartbeat": True}]


@pytest.mark.asyncio
@pytest.mark.parametrize("admin", [False, True])
async def test_unknown_batch_closes_without_unrelated_events(manager: JobManager, admin: bool) -> None:
    """An explicit empty subscription must never turn into a wildcard."""
    _create(manager, "unrelated")
    _create(manager, "foreign", owner="2")
    assert manager.list_job_events_after(domain="media_ingest", owner_user_id="1")
    response = await _open(manager, "absent", admin=admin)
    assert await _drain(response) == [{"domain": "media_ingest", "batch_id": "absent", "jobs": []}]


@pytest.mark.asyncio
async def test_foreign_batch_still_requires_admin(manager: JobManager) -> None:
    """Authorize before starting SSE, including the explicit admin path."""
    job = _create(manager, "private", owner="2")
    assert manager.cancel_job(job)
    with pytest.raises(HTTPException) as denied:
        await _open(manager, "private")
    assert denied.value.status_code == 403
    snapshot, *events = await _drain(await _open(manager, "private", admin=True))
    assert [row["id"] for row in snapshot["jobs"]] == [job]
    assert events and all(event["job_id"] == job for event in events)


@pytest.mark.asyncio
async def test_terminal_resume_drains_final_event_before_done(
    manager: JobManager, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Backpressure and a cursor must not discard or replay the final event."""
    monkeypatch.setenv("STREAM_QUEUE_MAXSIZE", "1")
    job = _create(manager, "target")
    cursor = manager.list_job_events_after(job_id=job)[-1]["id"]
    _create(manager, "unrelated")
    assert manager.cancel_job(job)
    snapshot, *events = await _drain(await _open(manager, "target", after_id=cursor))
    assert [row["status"] for row in snapshot["jobs"]] == ["cancelled"]
    expected = manager.list_job_events_after(after_id=cursor, job_id=job)
    assert [event["event_id"] for event in events] == [row["id"] for row in expected]
    assert events[-1]["event_type"] == "job.cancelled"


@pytest.mark.asyncio
async def test_completion_after_empty_page_still_delivers_committed_event(
    manager: JobManager, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Commit a terminal transition just after the event read observes an empty page."""
    job = _create(manager, "target")
    cursor = manager.list_job_events_after(job_id=job)[-1]["id"]
    read = manager.list_job_events_after
    cursors: list[int] = []

    def cancel_after_read(**filters: Any) -> list[dict[str, Any]]:
        cursors.append(filters["after_id"])
        rows = read(**filters)
        if len(cursors) == 1:
            assert not rows
            assert manager.cancel_job(job)
        return rows

    monkeypatch.setattr(manager, "list_job_events_after", cancel_after_read)
    snapshot, final = await _drain(await _open(manager, "target", after_id=cursor))
    assert snapshot["jobs"][0]["status"] == "queued"
    assert final["event_type"] == "job.cancelled"
    assert cursors[:2] == [cursor, cursor]


@pytest.mark.asyncio
async def test_terminal_subscription_advances_through_a_full_page_of_other_jobs(
    manager: JobManager, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Advance the outbox cursor even when every event on the page is filtered."""
    job = _create(manager, "target")
    assert manager.cancel_job(job)
    cursors: list[int] = []

    def pages(**filters: Any) -> list[dict[str, Any]]:
        after = filters["after_id"]
        cursors.append(after)
        if after == 0:
            return [{"id": n + 1, "job_id": job + 1, "event_type": "job.created"} for n in range(filters["limit"])]
        if after == filters["limit"]:
            return [{"id": after + 1, "job_id": job, "event_type": "job.cancelled"}]
        return []

    monkeypatch.setattr(manager, "list_job_events_after", pages)
    monkeypatch.setenv("JOBS_EVENTS_POLL_INTERVAL", "10")
    _, final = await _drain(await _open(manager, "target"))
    assert final["event_id"] == 501
    assert cursors == [0, 500]


@pytest.mark.asyncio
async def test_poll_failure_reports_sanitized_error_then_done(
    manager: JobManager, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed read is not an empty outbox."""
    job = _create(manager, "target")
    assert manager.cancel_job(job)

    def fail(**_kwargs: Any) -> None:
        raise RuntimeError("private fixture value")

    monkeypatch.setattr(manager, "list_job_events_after", fail)
    snapshot, failure = await _drain(await _open(manager, "target"))
    assert snapshot["jobs"][0]["id"] == job
    assert failure == {"error": {"code": "media_ingest_stream_failed", "message": "Unable to stream ingestion events"}}


@pytest.mark.asyncio
async def test_disconnect_joins_producer_and_unfiltered_empty_stream_follows_new_events(
    manager: JobManager,
) -> None:
    """Only the unfiltered stream may follow future jobs from an empty snapshot."""
    response = await _open(manager, None)
    job = _create(manager, "later")
    tasks = asyncio.all_tasks()
    async with asyncio.timeout(3):
        async for part in response.body_iterator:
            if part.startswith("data: ") and json.loads(part[6:]).get("job_id") == job:
                break
        else:
            pytest.fail("missing new event on unfiltered stream")
        await response.body_iterator.aclose()
    assert not asyncio.all_tasks().difference(tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [20, 500])
async def test_each_poll_reads_one_scoped_aggregate_off_loop(
    manager: JobManager, monkeypatch: pytest.MonkeyPatch, size: int,
) -> None:
    """Projected snapshots isolate the SQL attributable to a real poll."""
    loop = asyncio.get_running_loop()
    events_read = asyncio.Event()
    loop_thread = threading.get_ident()
    statements: list[str] = []
    threads: set[int] = set()
    connect = manager._connect
    ids = list(range(1, size + 1))

    def snapshot(**filters: Any) -> list[dict[str, Any]]:
        threads.add(threading.get_ident())
        if filters.get("missing_batch_group"):
            return []
        assert filters["batch_group"] == "target"
        return [
            {"id": i, "owner_user_id": "1", "job_type": "media_ingest_item", "status": "queued", "batch_group": "target"}
            for i in ids
        ]

    def trace(stmt: str) -> None:
        if "from jobs " in stmt.lower():
            statements.append(stmt.lower())
        if "from job_events " in stmt.lower():
            loop.call_soon_threadsafe(events_read.set)

    def trace_connect():
        threads.add(threading.get_ident())
        conn = connect()
        conn.set_trace_callback(trace)
        return conn

    monkeypatch.setattr(manager, "list_jobs", snapshot)
    monkeypatch.setattr(manager, "_connect", trace_connect)
    monkeypatch.setenv("JOBS_EVENTS_POLL_INTERVAL", "10")
    response = await _open(manager, "target")
    async with asyncio.timeout(5):
        await response.body_iterator.__anext__()
        await events_read.wait()
        await response.body_iterator.aclose()
    assert len(statements) == 1
    query = statements[0]
    assert "status" in query and "domain" in query and "owner_user_id" in query
    assert not any(token in query for token in ("select *", "payload", "result"))
    assert loop_thread not in threads


@pytest.mark.parametrize("backend", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def test_missing_mixed_and_scoped_status_sets(
    manager: JobManager, request: pytest.FixtureRequest, backend: str,
) -> None:
    """Only a nonempty set of visible terminal rows can finish an active stream."""
    if backend == "postgres":
        manager = JobManager(backend="postgres", db_url=request.getfixturevalue("pg_temp_db")["dsn"])
    first = _create(manager, "target")
    second = _create(manager, "target")
    assert manager.cancel_job(first)

    def terminal(ids: set[int], owner: str | None = "1", domain: str = "media_ingest") -> bool:
        return queue_stats.all_jobs_in_statuses(
            manager,
            job_ids=ids,
            statuses=ingest_jobs._TERMINAL_MEDIA_INGEST_JOB_STATUSES,
            domain=domain,
            owner_user_id=owner,
        )

    assert not terminal(set())
    assert not terminal({first, second})
    assert not terminal({first, second + 1})
    assert not terminal({first}, owner="2")
    assert not terminal({first}, domain="unrelated")
    assert manager.cancel_job(second)
    assert terminal({first, second})
    assert terminal({first, second}, owner=None)
