"""Real JSONL, ASGI and process-boundary controls for the system log sink."""

import asyncio
import json
import multiprocessing
import os
import threading
from datetime import datetime, timezone

import httpx
import pytest
from fastapi import FastAPI
from loguru import logger

from tldw_Server_API.tests.Logging.test_system_log_buffer import _message_for_log_sink, _reload_log_buffer


@pytest.fixture
def log_file(monkeypatch, tmp_path):
    path = tmp_path / "events.jsonl"
    for key, value in {
        "SYSTEM_LOG_FILE_PATH": str(path),
        "SYSTEM_LOG_FILE_ENABLED": "true",
        "SYSTEM_LOG_FILE_MAX_ENTRIES": "5000",
        "SYSTEM_LOG_FILE_COMPACT_EVERY_WRITES": "250",
    }.items():
        monkeypatch.setenv(key, value)
    buffer = _reload_log_buffer()
    buffer._init_log_file_settings()
    yield buffer, path
    buffer._LOG_FILE_QUEUE.join()


def test_small_page_retains_only_the_page_and_preserves_stable_filtered_order(log_file, monkeypatch):
    buffer, path = log_file
    monkeypatch.setattr(buffer, "ensure_system_log_buffer", lambda: None)
    rows = [
        {"timestamp": "unknown" if i % 11 == 0 else f"2026-01-01T00:00:{i % 6:02}Z",
         "level": "INFO" if i % 3 else "DEBUG", "logger": "ingest.events", "message": f"event {i}",
         "user_id": 4, "org_id": i % 2}
        for i in range(4000)
    ]
    repeated = rows[5]
    rows.append(repeated)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    unseen = {**repeated, "message": "event buffered"}
    with buffer._BUFFER_LOCK:
        buffer._BUFFER.clear()
        buffer._BUFFER.extend([repeated, unseen, unseen])
    expected = [row for row in [*rows, unseen] if row["level"] == "INFO" and row["org_id"] == 1]
    expected.sort(key=buffer._sort_timestamp_value, reverse=True)

    live = peak = 0
    class MeasuredRow(dict):
        def __init__(self, data):
            nonlocal live, peak
            super().__init__(data)
            live += 1
            peak = max(peak, live)

        def __del__(self):
            nonlocal live
            live -= 1

    keys_live = keys_peak = 0
    class MeasuredKey(tuple):
        def __new__(cls, key):
            nonlocal keys_live, keys_peak
            keys_live += 1
            keys_peak = max(keys_live, keys_peak)
            return super().__new__(cls, key)

        def __del__(self):
            nonlocal keys_live
            keys_live -= 1

    make_key = buffer._entry_dedupe_key
    monkeypatch.setattr(buffer, "_entry_dedupe_key", lambda row: MeasuredKey(make_key(row)))
    decode = json.loads
    monkeypatch.setattr(buffer.json, "loads", lambda data: MeasuredRow(decode(data)))
    filters = {"service": "INGEST", "level": "info", "org_ids": [1], "user_id": 4, "query": "EvEnT",
               "start": datetime(2026, 1, 1), "end": datetime(2026, 1, 2, tzinfo=timezone.utc)}
    items, total = buffer.query_system_logs(offset=3, limit=5, **filters)
    assert total == len(expected)
    assert [row["message"] for row in items] == [row["message"] for row in expected[3:8]]
    assert peak <= 12 and keys_peak <= 4
    tail, _ = buffer.query_system_logs(offset=total - 4, limit=4, **filters)
    assert [row["message"] for row in tail] == [row["message"] for row in expected[-4:]]


@pytest.mark.parametrize("copy_snapshot", [None, True], ids=["platform-default", "forced-copy"])
def test_read_snapshot_survives_append_and_compaction_during_json_parsing(log_file, monkeypatch, copy_snapshot):
    from concurrent.futures import ThreadPoolExecutor

    buffer, path = log_file
    monkeypatch.setattr(buffer, "ensure_system_log_buffer", lambda: None)
    # Windows cannot replace a file held open by the streaming reader.
    if copy_snapshot is None:
        assert buffer._COPY_LOG_SNAPSHOT is (os.name == "nt")
    else:
        monkeypatch.setattr(buffer, "_COPY_LOG_SNAPSHOT", copy_snapshot)
    monkeypatch.setattr(buffer, "_LOG_FILE_MAX_ENTRIES", 2)
    monkeypatch.setattr(buffer, "_LOG_FILE_COMPACT_EVERY_WRITES", 1)
    path.write_text("".join(json.dumps({"message": str(i)}) + "\n" for i in range(4)), encoding="utf-8")
    started, finish = threading.Event(), threading.Event()
    decode = json.loads

    def delayed(data):
        started.set()
        if not finish.wait(5):
            raise RuntimeError("Parser waited while holding the write lock")
        return decode(data)

    monkeypatch.setattr(buffer.json, "loads", delayed)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(buffer.query_system_logs, query="", limit=10)
        try:
            assert started.wait(2)
            buffer._append_log_file({"message": "after snapshot"})
        finally:
            finish.set()
        rows, total = pending.result(timeout=2)
    assert [row["message"] for row in rows] == ["0", "1", "2", "3"] and total == 4
    assert [decode(line)["message"] for line in path.read_text().splitlines()] == ["3", "after snapshot"]


def _worker_writes(prefix, explicit):
    import time

    from tldw_Server_API.app.core.Logging import system_log_buffer as buffer

    append = buffer._append_log_file
    def slow_append(row):
        time.sleep(0.005)
        append(row)

    buffer._append_log_file = slow_append
    for idx in range(18):
        buffer._log_sink(_message_for_log_sink(f"{prefix}:{idx}"))
    if explicit and not buffer.flush_system_log_file(timeout=10):
        raise RuntimeError("Writer did not finish within its shutdown budget")


def test_independent_workers_each_drain_their_fifo_to_one_file(log_file):
    _, path = log_file
    ctx = multiprocessing.get_context("spawn")
    workers = [ctx.Process(target=_worker_writes, args=(name, name == "first")) for name in ("first", "second")]
    for process in workers:
        process.start()
    try:
        for process in workers:
            process.join(30)
            assert process.exitcode == 0
    finally:
        for process in workers:
            if process.is_alive():
                process.terminate()
                process.join(5)
            process.close()
    messages = [json.loads(line)["message"] for line in path.read_text().splitlines()]
    for name in ("first", "second"):
        assert [m for m in messages if m.startswith(name + ":")] == [f"{name}:{i}" for i in range(18)]


@pytest.mark.asyncio
@pytest.mark.parametrize("stall", ["held_lock", "compaction"])
async def test_logging_endpoint_remains_responsive_and_overflow_is_accounted(log_file, monkeypatch, stall):
    buffer, path = log_file
    buffer.ensure_system_log_buffer()
    queue = buffer._LOG_FILE_QUEUE
    # The application's ordinary HTTPX request logs share this sink; measure only the fixture events.
    enqueue = buffer._enqueue_log_file
    monkeypatch.setattr(buffer, "_enqueue_log_file",
                        lambda row: enqueue(row) if row["message"].startswith("sample ") else None)
    queue.join()
    monkeypatch.setattr(queue, "maxsize", 4)
    entered, resume = threading.Event(), threading.Event()
    diagnostics = []
    monkeypatch.setattr(buffer, "_emit_internal_diagnostic", diagnostics.append)
    compact = buffer._compact_log_file_locked

    def busy_compaction():
        entered.set()
        if not resume.wait(5):
            raise RuntimeError("Delayed compaction timed out")
        compact()

    app = FastAPI()
    @app.get("/emit")
    async def emit():
        logger.info("sample 0")
        return True

    @app.get("/heartbeat")
    async def heartbeat():
        return True

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        loop = asyncio.get_running_loop()
        started = loop.time()
        if stall == "held_lock":
            lock = buffer._log_file_lock()
            lock.__enter__()
        else:
            monkeypatch.setattr(buffer, "_LOG_FILE_COMPACT_EVERY_WRITES", 1)
            monkeypatch.setattr(buffer, "_compact_log_file_locked", busy_compaction)
        try:
            assert (await client.get("/emit")).status_code == 200
            if stall == "compaction":
                assert await asyncio.to_thread(entered.wait, 2)
            else:
                for _ in range(100):
                    if queue.empty():
                        break
                    await asyncio.sleep(0.005)
                assert queue.empty()
            for i in range(1, 25):
                buffer._log_sink(_message_for_log_sink(f"sample {i}"))
            assert queue.qsize() == 4
            assert (await client.get("/heartbeat")).status_code == 200
            assert loop.time() - started < 3  # Held lock and compaction both outlast this bound.
            assert not await asyncio.to_thread(buffer.flush_system_log_file, 0.02)
            assert diagnostics == []
        finally:
            if stall == "held_lock":
                lock.__exit__(None, None, None)
            resume.set()
        assert await asyncio.to_thread(buffer.flush_system_log_file, 3)
    messages = [json.loads(line)["message"] for line in path.read_text().splitlines()]
    assert [m for m in messages if m.startswith("sample ")] == [f"sample {i}" for i in range(5)]
    assert sum("dropped 20" in message for message in diagnostics) == 1


@pytest.mark.asyncio
async def test_admin_log_request_yields_to_heartbeat_and_represents_malformed_timestamps(log_file, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints.admin import admin_system
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
    from tldw_Server_API.app.services import admin_scope_service

    buffer, path = log_file
    path.write_text('{"timestamp":"unavailable","message":"archived event","org_id":1}\n', encoding="utf-8")
    monkeypatch.setattr(buffer, "ensure_system_log_buffer", lambda: None)
    entered, resume = threading.Event(), threading.Event()
    decode = json.loads

    def delayed(data):
        if b"archived event" in (data.encode() if isinstance(data, str) else data):
            entered.set()
            if not resume.wait(2):
                raise RuntimeError("Admin log request blocked the event loop")
        return decode(data)

    monkeypatch.setattr(buffer.json, "loads", delayed)
    memberships = [{"org_id": 1}]
    async def read_memberships(_):
        return {row["org_id"]: "admin" for row in memberships}, {}

    monkeypatch.setattr(admin_scope_service, "active_admin_scope_roles", read_memberships)
    app = FastAPI()
    app.include_router(admin_system.router, prefix="/api/v1/admin")
    app.dependency_overrides[admin_system.get_auth_principal] = lambda: AuthPrincipal(kind="user", user_id=4, roles=["org_admin"])
    @app.get("/heartbeat")
    async def heartbeat():
        return True

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        request = asyncio.create_task(client.get("/api/v1/admin/system/logs"))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            assert (await client.get("/heartbeat")).status_code == 200
        finally:
            resume.set()
            response = await request
        assert response.status_code == 200
        assert response.json()["total"] == 1
        assert response.json()["items"][0]["timestamp"] is None
        memberships.clear()
        assert (await client.get("/api/v1/admin/system/logs")).json()["total"] == 0


def test_unreadable_file_partway_through_discards_partial_page_and_uses_memory(log_file, monkeypatch):
    buffer, path = log_file
    monkeypatch.setattr(buffer, "ensure_system_log_buffer", lambda: None)
    path.write_bytes(b'{"message":"file only"}\n' + bytes([0xff]))
    with buffer._BUFFER_LOCK:
        buffer._BUFFER.clear()
        buffer._BUFFER.append({"message": "recent"})
    rows, total = buffer.query_system_logs()
    assert [row["message"] for row in rows] == ["recent"] and total == 1


def _preloaded_worker_forks():
    from tldw_Server_API.app.core.Logging import system_log_buffer as buffer

    # The fork takes place in a freshly spawned process, separate from pytest's active threads.
    buffer._LOG_FILE_QUEUE.put_nowait({"message": "pending in parent"})
    child = multiprocessing.get_context("fork").Process(target=_worker_writes, args=("child", True))
    child.start()
    child.join(12)
    try:
        if child.exitcode != 0:
            raise RuntimeError("Forked worker did not finish")
    finally:
        if child.is_alive():
            child.terminate()
            child.join(3)
        child.close()
    buffer._ensure_log_file_worker()
    if not buffer.flush_system_log_file(5):
        raise RuntimeError("Preloaded parent did not finish")


@pytest.mark.skipif(not hasattr(os, "fork"), reason="fork is unavailable on this platform")
def test_preloaded_fork_preserves_parent_queue_without_replaying_it_in_child(log_file):
    _, path = log_file
    process = multiprocessing.get_context("spawn").Process(target=_preloaded_worker_forks)
    process.start()
    try:
        process.join(25)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(3)
        process.close()
    messages = [json.loads(line)["message"] for line in path.read_text().splitlines()]
    assert messages.count("pending in parent") == 1
    assert [msg for msg in messages if msg.startswith("child:")] == [f"child:{i}" for i in range(18)]
