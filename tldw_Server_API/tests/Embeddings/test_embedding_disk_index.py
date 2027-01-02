"""L2 cache behavior with independent worker lifetimes and bounded write costs."""

from __future__ import annotations

import json
import multiprocessing
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Embeddings import multi_tier_cache as cache

pytestmark = pytest.mark.unit


def _worker_write(directory: str, key: str) -> bool:
    """Write using a process with no inherited cache handles."""
    return cache.L2DiskCache(directory).set(key, [1.0])


def test_independent_writers_see_commits_across_processes_and_reopens(tmp_path: Path) -> None:
    first = cache.L2DiskCache(str(tmp_path))
    second = cache.L2DiskCache(str(tmp_path))
    assert first.set("one", [1.0])
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        assert pool.submit(_worker_write, str(tmp_path), "two").result(timeout=60)
    assert second.set("three", [1.0])
    size = first.index["one"]["size_bytes"]
    assert size > 0
    for reader in (first, second, cache.L2DiskCache(str(tmp_path))):
        assert reader.get_stats()["entries"] == 3
        assert reader._get_total_size() == size * 3
        assert [reader.get(k) for k in ("one", "two", "three")] == [[1.0]] * 3
    assert first.get_access_count("two") == 3
    second.clear()
    assert first.get("two") is None
    assert first._get_total_size() == 0


def test_metadata_work_scales_linearly_without_serializing_the_index(tmp_path: Path, monkeypatch) -> None:
    steps = 0
    serialized = 0
    connect = sqlite3.connect
    dump = json.dump

    def progress():
        nonlocal steps
        steps += 1
        return 0

    def instrument(*args, **kwargs):
        db = connect(*args, **kwargs)
        db.set_progress_handler(progress, 10)
        return db

    def count_records(obj, *args, **kwargs):
        nonlocal serialized
        if isinstance(obj, dict):
            serialized += len(obj)
        return dump(obj, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", instrument)
    monkeypatch.setattr(json, "dump", count_records)
    work = []
    for count in (32, 64):
        disk = cache.L2DiskCache(str(tmp_path / str(count)))
        steps = serialized = 0
        for n in range(count):
            assert disk.set(str(n), [1.0])
        work.append(steps)
        assert serialized == 0
    assert 0 < work[0] < work[1] <= 2.2 * work[0]


def test_eviction_uses_peer_access_and_exact_replacement_size(tmp_path: Path) -> None:
    first = cache.L2DiskCache(str(tmp_path))
    second = cache.L2DiskCache(str(tmp_path))
    assert first.set("one", [1.0])
    size = first._get_total_size()
    first.max_size_bytes = second.max_size_bytes = size * 2
    assert first.set("two", [2.0])
    assert second.get("one") == [1.0]
    assert first.set("three", [3.0])
    assert second.get("two") is None
    assert first.get_stats()["evictions"] == 1
    assert not second.set("one", [4.0] * 10)
    assert first.get("one") == [1.0]
    assert second.set("one", [5.0])
    assert first.get("one") == [5.0]
    assert first.get("three") == [3.0]
    assert first._get_total_size() == 2 * size


def test_failed_admission_rolls_back_eviction_and_overwrite(tmp_path: Path, monkeypatch) -> None:
    disk = cache.L2DiskCache(str(tmp_path))
    assert disk.set("one", [1.0]) and disk.set("two", [2.0])
    disk.max_size_bytes = disk._get_total_size()
    connect = sqlite3.connect

    def deny_insert(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.set_authorizer(
            lambda action, *_: sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_INSERT else sqlite3.SQLITE_OK
        )
        return connection

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", deny_insert)
        assert not disk.set("one", [2.0, 3.0])
    reopened = cache.L2DiskCache(str(tmp_path))
    assert reopened.get("one") == [1.0]
    assert reopened.get("two") == [2.0]


def test_expiration_and_entry_limit_survive_restart(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(cache, "time", type("Clock", (), {"time": lambda: 1.0}))
    first = cache.L2DiskCache(str(tmp_path), max_entries=1)
    assert first.set("old", [1.0])
    assert first.set("current", [2.0], expires_at=2.0)
    second = cache.L2DiskCache(str(tmp_path), max_entries=1)
    assert second.get("old") is None
    second.discard_before("current", 0.5)
    assert second.get_entry("current").expires_at == 2.0
    monkeypatch.setattr(cache, "time", type("Clock", (), {"time": lambda: 2.0}))
    assert first.get("current") is None
    assert second._get_total_size() == 0


def test_legacy_files_are_never_replayed_or_mutated(tmp_path: Path) -> None:
    legacy = tmp_path / "index.json"
    original = {"old": {"created_at": 0, "file": "old.cache", "size_bytes": 1, "ttl": None}}
    legacy.write_text(json.dumps(original))
    payload = tmp_path / "old.cache"
    payload.write_bytes(b"legacy payload")
    disk = cache.L2DiskCache(str(tmp_path))
    assert disk.get("old") is None
    assert disk.set("new", [1.0])
    disk.clear()
    assert json.loads(legacy.read_text()) == original
    assert payload.read_bytes() == b"legacy payload"


def test_corrupt_read_does_not_discard_a_concurrent_replacement(tmp_path: Path, monkeypatch) -> None:
    reader = cache.L2DiskCache(str(tmp_path))
    writer = cache.L2DiskCache(str(tmp_path))
    assert reader.set("key", [1.0])

    def failed_decode(data):
        assert writer.set("key", [2.0])
        raise EOFError

    with monkeypatch.context() as patch:
        patch.setattr(cache, "_safe_pickle_loads", failed_decode)
        assert reader.get("key") is None
    assert reader.get("key") == [2.0]


def test_concurrent_writers_keep_shared_budget(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    workers = [cache.L2DiskCache(str(tmp_path)) for _ in range(4)]
    assert workers[0].set("size", [1.0])
    size = workers[0]._get_total_size()
    workers[0].clear()
    barrier = Barrier(len(workers))

    def write_items(n):
        worker = workers[n]
        worker.max_size_bytes = size * 12
        barrier.wait(timeout=10)
        return all(worker.set(f"{n}-{i}", [float(i)]) for i in range(8))

    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        assert all(pool.map(write_items, range(len(workers))))
    reopened = cache.L2DiskCache(str(tmp_path))
    assert reopened.index.totals() == (12, size * 12)
    assert sum(worker.stats["evictions"] for worker in workers) == 20
    for key in reopened.index:
        assert reopened.get(key) == [float(key.split("-")[1])]


def test_l2_sqlite_errors_do_not_abort_l3_invalidation_clear_or_stats(tmp_path: Path, monkeypatch) -> None:
    import sqlite3

    from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemorySyncRedis

    redis = InMemorySyncRedis(decode_responses=False)
    redis._tldw_is_stub = True
    monkeypatch.setattr(cache, "create_sync_redis_client", lambda **_: redis)
    multi = cache.MultiTierCache({"l2_dir": str(tmp_path), "redis_enabled": True})
    assert multi.l3.enabled
    assert multi.set("k1", [1.0, 2.0])
    assert multi.set("k2", [3.0, 4.0])
    assert redis.get("emb:k1") is not None
    assert redis.get("emb:k2") is not None

    real_connect = sqlite3.connect

    def denied_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_authorizer(lambda *_a: sqlite3.SQLITE_DENY)
        return conn

    monkeypatch.setattr(sqlite3, "connect", denied_connect)

    multi.invalidate("k1")
    assert redis.get("emb:k1") is None
    assert redis.get("emb:k2") is not None

    multi.clear_all()
    assert redis.get("emb:k2") is None

    assert multi.l2.get_access_count("k1") == 0
    multi.l2.discard_before("k1", 10.0)
    stats = multi.get_statistics()
    assert stats["l2"]["entries"] == 0
    assert stats["l2"]["size_gb"] == 0.0


def test_l2_init_degrades_gracefully_on_corrupt_sqlite_file(tmp_path: Path) -> None:
    """A corrupt L2 SQLite file disables L2 cleanly without crashing MultiTierCache."""
    (tmp_path / "embeddings-v2.sqlite3").write_bytes(b"not a valid sqlite database")
    multi = cache.MultiTierCache({"l2_dir": str(tmp_path)})
    assert multi.l2.index is None
    assert multi.l2.set("k1", [1.0]) is False
    assert multi.l2.get("k1") is None
    assert multi.l2.get_access_count("k1") == 0
    assert multi.set("k1", [1.0]) is True
    assert multi.get("k1") == [1.0]
    stats = multi.get_statistics()
    assert stats["l2"]["entries"] == 0
    assert stats["l2"]["size_gb"] == 0.0
