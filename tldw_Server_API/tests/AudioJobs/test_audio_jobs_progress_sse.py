from __future__ import annotations

import asyncio
import json
import sqlite3

import pytest

from tldw_Server_API.app.api.v1.endpoints.audio import audio_jobs
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Streaming.streams import SSEStream


@pytest.mark.asyncio
async def test_audio_job_progress_stream_returns_public_attrs_shape(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBS_EVENTS_OUTBOX", "true")
    monkeypatch.setenv("JOBS_EVENTS_POLL_INTERVAL", "0.05")
    jm = JobManager(db_path=tmp_path / "jobs.db")
    job = jm.create_job(
        domain="audio",
        queue="default",
        job_type="audio_download",
        payload={"url": "https://example.com/audio.mp3"},
        owner_user_id="1",
    )

    response = await audio_jobs.stream_audio_job_progress(
        job_id=int(job["id"]),
        current_user=User(
            id=1,
            username="owner",
            email="owner@example.com",
            role="user",
            is_active=True,
        ),
        jm=jm,
        request=None,
        after_id=0,
    )
    observed_snapshot = None
    observed_created = None

    iterator = response.body_iterator
    try:
        for _ in range(10):
            line = await asyncio.wait_for(anext(iterator), timeout=3)
            line_text = line.decode("utf-8", errors="ignore") if isinstance(line, bytes) else str(line)
            if not line_text.startswith("data:"):
                continue
            payload = line_text.split(":", 1)[1].strip()
            if not payload or payload == "[DONE]":
                continue
            data = json.loads(payload)
            if not isinstance(data, dict):
                continue
            if data.get("event") == "job.snapshot":
                observed_snapshot = data
                continue
            if data.get("event") == "job.created":
                observed_created = data
                break
    finally:
        await iterator.aclose()

    assert observed_snapshot is not None
    assert isinstance(observed_snapshot.get("attrs"), dict)
    assert observed_created is not None
    assert isinstance(observed_created.get("attrs"), dict)
    assert observed_created["attrs"]["owner_user_id"] == "1"
    assert "attrs_json" not in observed_created


@pytest.fixture
def audio_job(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBS_EVENTS_OUTBOX", "true")
    monkeypatch.setenv("JOBS_EVENTS_POLL_INTERVAL", "0.01")
    monkeypatch.setenv("STREAM_QUEUE_MAXSIZE", "1")
    monkeypatch.delenv("STREAM_IDLE_TIMEOUT_S", raising=False)
    monkeypatch.delenv("STREAM_MAX_DURATION_S", raising=False)
    manager = JobManager(db_path=tmp_path / "jobs.db")
    job = manager.create_job(domain="audio", queue="default", job_type="audio_download", payload={}, owner_user_id="1")
    return manager, int(job["id"])


async def _open_progress(manager, job_id, *, after_id=0):
    response = await audio_jobs.stream_audio_job_progress(
        job_id=job_id,
        current_user=User(id=1, username="owner", email="owner@example.com", role="user", is_active=True),
        jm=manager,
        request=None,
        after_id=after_id,
    )
    return response.body_iterator


async def _read_to_eof(iterator):
    async with asyncio.timeout(1):
        lines = [line.strip() async for line in iterator]
    assert lines[-1] == "data: [DONE]"
    assert lines.count("data: [DONE]") == 1
    ids = [int(line.removeprefix("id: ")) for line in lines if line.startswith("id:")]
    payloads = [json.loads(line.removeprefix("data: ")) for line in lines[:-1] if line.startswith("data:")]
    return ids, [item for item in payloads if "heartbeat" not in item]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["completed", "failed", "cancelled"])
async def test_terminal_stream_drains_all_pages_then_closes(audio_job, monkeypatch, status):
    manager, job_id = audio_job
    if status == "cancelled":
        assert manager.cancel_job(job_id)
    else:
        lease = manager.acquire_next_job(domain="audio", queue="default", lease_seconds=30, worker_id="worker")
        assert lease["id"] == job_id
        if status == "completed":
            assert manager.complete_job(job_id, worker_id="worker", lease_id=lease["lease_id"])
        else:
            assert manager.fail_job(
                job_id, error="failed", retryable=False, worker_id="worker", lease_id=lease["lease_id"]
            )

    read = manager.list_job_events_after
    events = read(job_id=job_id)
    assert events[-1]["event_type"] == f"job.{status}"

    def one_row(**kwargs):
        return read(**kwargs)[:1]

    monkeypatch.setattr(manager, "list_job_events_after", one_row)
    ids, payloads = await _read_to_eof(await _open_progress(manager, job_id))
    assert ids == [row["id"] for row in events]
    assert payloads[0]["attrs"]["status"] == status
    assert [item["event"] for item in payloads] == ["job.snapshot", *(row["event_type"] for row in events)]


@pytest.mark.asyncio
async def test_terminal_transition_after_empty_poll_drains_final_event(audio_job, monkeypatch):
    manager, job_id = audio_job
    read = manager.list_job_events_after
    cursor = read(job_id=job_id)[-1]["id"]

    def cancel_after_poll(**kwargs):
        rows = read(**kwargs)
        if kwargs["after_id"] == cursor and not rows:
            assert manager.cancel_job(job_id)
        return rows

    monkeypatch.setattr(manager, "list_job_events_after", cancel_after_poll)
    ids, payloads = await _read_to_eof(await _open_progress(manager, job_id, after_id=cursor))
    assert ids == [row["id"] for row in read(job_id=job_id, after_id=cursor)]
    assert [item["event"] for item in payloads] == ["job.snapshot", "job.cancelled"]


@pytest.mark.asyncio
@pytest.mark.parametrize("reader", ["list_job_events_after", "get_job"])
async def test_reader_failure_ends_with_one_public_error(audio_job, monkeypatch, reader):
    manager, job_id = audio_job
    iterator = await _open_progress(manager, job_id)

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("private backend marker")

    monkeypatch.setattr(manager, reader, fail)
    _, payloads = await _read_to_eof(iterator)
    assert payloads[0]["event"] == "job.snapshot"
    assert "private backend marker" not in json.dumps(payloads)
    if reader == "get_job":
        assert payloads[1]["event"] == "job.created"
    errors = [item["error"] for item in payloads if "error" in item]
    assert errors == [{"code": "audio_job_progress_error", "message": "Audio job progress could not be read."}]


@pytest.mark.asyncio
async def test_client_close_awaits_blocked_producer(audio_job, monkeypatch):
    manager, job_id = audio_job
    send_event = SSEStream.send_event
    producer = None

    async def capture_sender(self, *args, **kwargs):
        nonlocal producer
        producer = asyncio.current_task()
        await send_event(self, *args, **kwargs)

    monkeypatch.setattr(SSEStream, "send_event", capture_sender)
    iterator = await _open_progress(manager, job_id)
    async with asyncio.timeout(1):
        await iterator.__anext__()
        assert producer is not None and not producer.done()
        await iterator.aclose()
    assert producer.cancelled()
