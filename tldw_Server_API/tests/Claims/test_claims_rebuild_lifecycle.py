"""Shutdown boundaries for the in-process claims rebuild queue."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from tldw_Server_API.app.core.Claims_Extraction.claims_rebuild_service import ClaimsRebuildService, ClaimsRebuildTask

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def no_health_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ClaimsRebuildService, "_persist_health", lambda self, **kwargs: None)


def test_slow_workers_keep_ownership_and_share_one_join_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    service = ClaimsRebuildService(worker_threads=2)
    active = threading.Barrier(3)
    release = threading.Event()
    resumed = threading.Event()
    later = []

    def process(task: ClaimsRebuildTask) -> None:
        if task.media_id in (1, 2):
            active.wait(timeout=5)
            release.wait(timeout=10)
        else:
            later.append((task.media_id, threading.current_thread()))
            if len(later) == 2:
                resumed.set()

    monkeypatch.setattr(service, "_process_task", process)
    service.start()
    original = tuple(service._threads)
    try:
        for media_id in (1, 2, 3):
            service.submit(media_id, ":memory:")
        active.wait(timeout=5)
        with ThreadPoolExecutor(max_workers=2) as pool:
            stopping = pool.submit(service.stop)
            assert service._stop.wait(timeout=2)
            pool.submit(service.submit, 4, ":memory:").result(timeout=0.5)
            stopping.result(timeout=1.6)
        assert service.get_health()["workers"] == 2
        assert service._stop.is_set()
        service.start()
        assert tuple(service._threads) == original
        assert service.get_queue_length() == 2
        release.set()
        for worker in original:
            worker.join(timeout=2)
            assert not worker.is_alive()
        assert not later
        assert service.get_worker_count() == 0
        assert service._queue.unfinished_tasks == 2
        service.start()
        assert resumed.wait(timeout=2)
    finally:
        release.set()
        service.stop()
    assert sorted(entry[0] for entry in later) == [3, 4]
    assert all(worker not in original for _, worker in later)
    assert service.get_stats() == {"enqueued": 4, "processed": 4, "failed": 0}
    assert service._queue.unfinished_tasks == 0


def test_stop_between_heartbeat_and_claim_preserves_fifo(monkeypatch: pytest.MonkeyPatch) -> None:
    service = ClaimsRebuildService()
    checking = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    seen = []

    def heartbeat() -> None:
        checking.set()
        release.wait(timeout=5)

    def process(task: ClaimsRebuildTask) -> None:
        seen.append(task.media_id)
        if task.media_id == 3:
            finished.set()

    monkeypatch.setattr(service, "_touch_heartbeat", heartbeat)
    monkeypatch.setattr(service, "_process_task", process)
    service.submit(1, ":memory:")
    service.start()
    try:
        assert checking.wait(timeout=2)
        with ThreadPoolExecutor(max_workers=1) as pool:
            stopping = pool.submit(service.stop)
            assert service._stop.wait(timeout=2)
            service.submit(2, ":memory:")
            service.start()
            release.set()
            stopping.result(timeout=2)
        assert not seen
        service.stop()
        service.submit(3, ":memory:")
        assert service.get_queue_length() == service._queue.unfinished_tasks == 3
        service.start()
        assert finished.wait(timeout=2)
    finally:
        release.set()
        service.stop()
    assert seen == [1, 2, 3]
    assert service.get_worker_count() == service.get_queue_length() == service._queue.unfinished_tasks == 0


def test_concurrent_starts_and_idle_stops_preserve_worker_limit() -> None:
    service = ClaimsRebuildService(worker_threads=2)
    ready = threading.Barrier(6)

    def start() -> None:
        ready.wait(timeout=3)
        service.start()

    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(start) for _ in range(6)]
            for future in futures:
                future.result(timeout=3)
        assert service.get_worker_count() == 2
    finally:
        service.stop()
    assert service.get_worker_count() == service.get_queue_length() == service._queue.unfinished_tasks == 0


def test_stop_finishing_after_restart_keeps_new_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    service = ClaimsRebuildService()
    joined = threading.Event()
    release = threading.Event()
    service.start()
    original = service._threads[0]
    join = original.join

    def delayed_join(timeout: float) -> None:
        join(timeout=timeout)
        joined.set()
        release.wait(timeout=5)

    monkeypatch.setattr(original, "join", delayed_join)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            stopping = pool.submit(service.stop)
            try:
                assert joined.wait(timeout=2)
                assert not original.is_alive()
                service.start()
            finally:
                release.set()
            stopping.result(timeout=2)
        assert service.get_worker_count() == 1
        assert not service._stop.is_set()
    finally:
        service.stop()
