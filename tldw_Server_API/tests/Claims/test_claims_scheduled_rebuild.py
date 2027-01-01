"""Scheduled Claims scans, queue admission, and health persistence."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Claims_Extraction import claims_rebuild_service as rebuild
from tldw_Server_API.app.core.Claims_Extraction import claims_service
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.services import startup_claims_rebuild as startup


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["all", "missing", "stale"])
async def test_scheduled_ticks_sweep_sixty_eligible_rows_before_wrapping(monkeypatch, tmp_path, policy):
    path = str(tmp_path / "media.db")
    db = MediaDatabase(db_path=path, client_id="1")
    try:
        with db.transaction():
            for i in range(62):
                db.add_media_with_keywords(title=f"Doc {i}", media_type="text", content=f"Text {i}", keywords=None)
        assert db.mark_as_trash(11)
        assert db.soft_delete_media(23)
    finally:
        db.close_connection()
    service = rebuild.ClaimsRebuildService()
    monkeypatch.setattr(startup, "_get_user_media_db_path", lambda _: path)
    monkeypatch.setattr(startup, "_get_claims_rebuild_service", lambda: service)
    monkeypatch.setattr(service, "_persist_health", lambda **kwargs: None)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    pages = []
    iteration = startup.run_claims_rebuild_iteration

    def observe_tick(*args, **kwargs):
        cursor = iteration(*args, **kwargs)
        # Simulate a drained queue between ticks and record actual admitted identities.
        service.start()
        service._queue.join()
        pages.append(processed.copy())
        processed.clear()
        if len(pages) == 4:
            loop.call_soon_threadsafe(stop.set)
        return cursor

    processed = []
    monkeypatch.setattr(service, "_process_task", lambda task: processed.append(task.media_id))
    monkeypatch.setattr(startup, "run_claims_rebuild_iteration", observe_tick)
    try:
        await asyncio.wait_for(startup._run_claims_rebuild_loop({}, stop_event=stop, interval_sec=0, policy=policy), 10)
    finally:
        service.stop()

    eligible = [i for i in range(1, 63) if i not in (11, 23)]
    assert pages == [eligible[:25], eligible[25:50], eligible[50:], eligible[:25]]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_slow_selection_allows_heartbeat_and_stops_before_submission(monkeypatch, cancel):
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    closed = threading.Event()
    release = threading.Event()
    stop = asyncio.Event()
    finished = threading.Event()
    iteration = startup.run_claims_rebuild_iteration

    def observe_iteration(*args, **kwargs):
        try:
            return iteration(*args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(startup, "run_claims_rebuild_iteration", observe_iteration)
    svc = rebuild.ClaimsRebuildService()
    monkeypatch.setattr(startup, "_get_claims_rebuild_service", lambda: svc)
    monkeypatch.setattr(svc, "_persist_health", lambda **kwargs: None)

    @contextmanager
    def slow_db(settings):
        loop.call_soon_threadsafe(started.set)
        release.wait(2)
        try:
            yield 1, "media.db", object()
        finally:
            closed.set()

    monkeypatch.setattr(startup, "_claims_rebuild_db_session", slow_db)
    monkeypatch.setattr(startup, "_list_claims_rebuild_media_ids", lambda *a, **kw: [3])
    worker = asyncio.create_task(startup._run_claims_rebuild_loop({}, stop_event=stop, interval_sec=60, policy="all"))
    try:
        await asyncio.wait_for(started.wait(), 5)
        heartbeat_during_selection = not closed.is_set()
        if cancel:
            worker.cancel()
            with pytest.raises(asyncio.CancelledError):
                await worker
        else:
            stop.set()
        release.set()
        if not cancel:
            await asyncio.wait_for(worker, 5)
        assert await asyncio.to_thread(finished.wait, 5)
        assert closed.is_set()
    finally:
        release.set()
        stop.set()
    assert heartbeat_during_selection
    assert svc.get_stats()["enqueued"] == 0


def test_overlapping_scheduled_ticks_coalesce_with_queued_and_active_work(monkeypatch):
    svc = rebuild.ClaimsRebuildService()
    active = threading.Event()
    release = threading.Event()
    seen = []

    def process(task):
        seen.append((Path(task.db_path).name, task.media_id, task.owner_user_id))
        active.set()
        if not release.wait(5):
            raise RuntimeError("test did not release worker")

    monkeypatch.setattr(svc, "_process_task", process)
    monkeypatch.setattr(svc, "_persist_health", lambda **kwargs: None)

    @contextmanager
    def selection(settings):
        yield 7, settings["path"], object()

    monkeypatch.setattr(startup, "_claims_rebuild_db_session", selection)
    monkeypatch.setattr(startup, "_list_claims_rebuild_media_ids", lambda *a, **kw: [1, 2])
    svc.submit(1, "a.db", "manual")
    svc.start()
    try:
        assert active.wait(5)

        def submit_page(path):
            startup.run_claims_rebuild_iteration({"path": path}, svc, policy="all")

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(submit_page, ["a.db", "./a.db", "b.db"]))
        assert svc.get_stats()["enqueued"] == 4
        # A manual edit may need a fresh pass after the active extraction.
        svc.submit(1, "a.db", "manual")
        release.set()
        svc._queue.join()
        submit_page("a.db")
        svc._queue.join()
    finally:
        release.set()
        svc.stop()
    assert seen.count(("a.db", 1, "manual")) == 2
    assert sorted((p, m) for p, m, _ in seen) == [
        ("a.db", 1),
        ("a.db", 1),
        ("a.db", 1),
        ("a.db", 2),
        ("a.db", 2),
        ("b.db", 1),
        ("b.db", 2),
    ]


def test_scheduled_batch_persists_queue_once_then_failure_and_drain(monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("CLAIMS_MONITORING_SYSTEM_USER_ID", "7")
    svc = rebuild.ClaimsRebuildService()
    snapshots = []
    contexts = []
    manager = rebuild.managed_media_database

    @contextmanager
    def count_health_contexts(**kwargs):
        contexts.append(kwargs["initialize"])
        with manager(**kwargs) as db:
            write = db.upsert_claims_monitoring_health

            def record(**row):
                write(**row)
                snapshots.append(row)

            db.upsert_claims_monitoring_health = record
            yield db

    @contextmanager
    def selection(settings):
        yield 7, "a.db", object()

    monkeypatch.setattr(startup, "_claims_rebuild_db_session", selection)
    monkeypatch.setattr(startup, "_list_claims_rebuild_media_ids", lambda *a, **kw: list(range(1, 26)))
    monkeypatch.setattr(rebuild, "managed_media_database", count_health_contexts)
    startup.run_claims_rebuild_iteration({}, svc, policy="all")
    assert len(contexts) == len(snapshots) == 1
    assert snapshots[0]["queue_size"] == svc.get_queue_length() == svc.get_stats()["enqueued"] == 25

    def fail_first(task):
        if task.media_id == 1:
            raise RuntimeError("first item failed")

    monkeypatch.setattr(svc, "_process_task", fail_first)
    svc.start()
    try:
        svc._queue.join()
        assert svc.get_stats() == {"enqueued": 25, "processed": 24, "failed": 1}
        assert any(row["queue_size"] == 24 and row["last_failure_reason"] == "first item failed" for row in snapshots)
        assert len(contexts) == len(snapshots) <= 4
        row = claims_service._load_persisted_rebuild_health()
        assert row["queue_size"] == 0
        assert row["last_processed_at"] == rebuild._format_timestamp(svc.get_health()["last_processed_ts"])
        assert row["last_failure_reason"] == "first item failed"
        # A failed attempt releases its identity for a later scheduled retry.
        svc.submit_scheduled_batch([1], db_path="a.db", owner_user_id=7)
        svc._queue.join()
        assert svc.get_stats()["failed"] == 2
    finally:
        svc.stop()
    assert snapshots[-1]["worker_count"] == 0


def test_restart_with_a_slow_worker_retains_pending_work_without_extra_workers(monkeypatch):
    svc = rebuild.ClaimsRebuildService()
    active = threading.Event()
    release = threading.Event()
    workers = []

    def process(task):
        workers.append(threading.current_thread())
        if task.media_id == 1:
            active.set()
            release.wait(5)

    monkeypatch.setattr(svc, "_process_task", process)
    monkeypatch.setattr(svc, "_persist_health", lambda **kwargs: None)
    svc.submit_scheduled_batch([1, 2], db_path="a.db", owner_user_id=1)
    svc.start()
    try:
        assert active.wait(5)
        svc.stop()
        assert svc.get_queue_length() == 1
        svc.start()
        svc.submit_scheduled_batch([1, 2, 3], db_path="a.db", owner_user_id=1)
        assert svc.get_queue_length() == 2
        original = workers[0]
        release.set()
        original.join(timeout=2)
        assert not original.is_alive()
        assert svc.get_queue_length() == 2
        svc.start()
        svc._queue.join()
        assert svc.get_stats() == {"enqueued": 3, "processed": 3, "failed": 0}
        assert workers[1] is workers[2] and workers[1] is not original
    finally:
        release.set()
        svc.stop()
