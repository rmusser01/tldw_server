"""Check filesystem lease deadlines under real backend contention."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier, Event
from typing import Any, TypeAlias, TypedDict

import pytest
from mcp_unified.filesystem_locks import (
    FilesystemLockConflict,
    FilesystemLockLease,
    FilesystemLockMissing,
    InMemoryFilesystemLockManager,
    SQLiteFilesystemLockManager,
)
from sqlalchemy import create_engine, event

Manager: TypeAlias = InMemoryFilesystemLockManager | SQLiteFilesystemLockManager


class LeaseKey(TypedDict):
    workspace_key: str
    path: str


KEY: LeaseKey = {"workspace_key": "workspace", "path": "document.md"}


class Clock:
    """Advance only when the competing request reaches its backend."""

    now = 1000.0

    def time(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    """Keep the synthetic clock local to the backend modules."""
    source = Clock()
    monkeypatch.setattr("mcp_unified.filesystem_locks.memory.time", source)
    monkeypatch.setattr("mcp_unified.filesystem_locks.sqlite.time", source)
    return source


@pytest.fixture(params=["memory", "sqlite"])
def manager(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Manager]:
    if request.param == "memory":
        yield InMemoryFilesystemLockManager()
        return
    db = SQLiteFilesystemLockManager(tmp_path / "locks.db", timeout_seconds=5)
    try:
        yield db
    finally:
        db.close()


@contextmanager
def _hold_backend(manager: Manager, arrived: Event) -> Iterator[None]:
    """Wait for an attempted lock entry or database operation before advancing time."""
    if isinstance(manager, InMemoryFilesystemLockManager):
        lock = manager._lock

        @contextmanager
        def observed_lock() -> Iterator[None]:
            arrived.set()
            with lock:
                yield

        with lock, pytest.MonkeyPatch.context() as patch:
            patch.setattr(manager, "_lock", observed_lock())
            yield
        return

    def mark_attempt(*args: Any) -> None:
        arrived.set()

    # A separate, exclusive SQLite writer also blocks readers on this file.
    writer = create_engine(manager._engine.url, connect_args={"isolation_level": "EXCLUSIVE"})
    event.listen(manager._engine, "before_cursor_execute", mark_attempt)
    try:
        with writer.begin() as connection:
            connection.execute(
                manager._table.insert().values(
                    workspace_key="other",
                    path="other",
                    lease_id="other",
                    owner="other",
                    ttl_seconds=60,
                    updated_at_epoch_us=1_000_000_000,
                    expires_at_epoch_us=1_060_000_000,
                )
            )
            yield
    finally:
        event.remove(manager._engine, "before_cursor_execute", mark_attempt)
        writer.dispose()


@pytest.mark.parametrize("action", ["acquire", "replace", "renew", "expired_renew", "validate", "release"])
def test_wait_time_does_not_count_towards_lease(manager: Manager, action: str, clock: Clock) -> None:
    prior_id = ""
    if action != "acquire":
        prior, _ = manager.acquire(**KEY, owner="first", ttl_seconds=3 if action == "renew" else 2)
        prior_id = prior.lease_id

    def attempt() -> Any:
        if action == "validate":
            return manager.validate(**KEY, lease_id=prior_id)
        if action == "release":
            return manager.release(**KEY, lease_id=prior_id)
        token = prior_id if action in {"renew", "expired_renew"} else None
        return manager.acquire(**KEY, owner="next", ttl_seconds=1, lease_id=token)

    arrived = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with _hold_backend(manager, arrived):
            future = pool.submit(attempt)
            assert arrived.wait(timeout=5)
            clock.now += 2
        if action in {"expired_renew", "validate"}:
            with pytest.raises(FilesystemLockMissing):
                future.result(timeout=5)
        elif action == "release":
            assert future.result(timeout=5) is None
        else:
            lease, renewed = future.result(timeout=5)
            assert renewed is (action == "renew")
            assert (lease.lease_id == prior_id) is renewed
            assert lease.expires_at == clock.now + 1
            assert manager.validate(**KEY, lease_id=lease.lease_id) == lease


def test_only_one_holder_wins_at_exact_expiry(manager: Manager, clock: Clock) -> None:
    prior, _ = manager.acquire(**KEY, owner="prior", ttl_seconds=1)
    other = SQLiteFilesystemLockManager(manager.path) if isinstance(manager, SQLiteFilesystemLockManager) else manager
    barrier = Barrier(2, timeout=5)

    def compete(backend: Manager) -> FilesystemLockLease | None:
        barrier.wait()
        try:
            return backend.acquire(**KEY, owner="new", ttl_seconds=1)[0]
        except FilesystemLockConflict:
            return None

    clock.now = prior.expires_at
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(compete, [manager, other]))
        (winner,) = [lease for lease in results if lease is not None]
        with pytest.raises(FilesystemLockConflict):
            manager.release(**KEY, lease_id=prior.lease_id)
        assert other.validate(**KEY, lease_id=winner.lease_id) == winner
    finally:
        if isinstance(other, SQLiteFilesystemLockManager):
            other.close()


def test_sqlite_already_owns_writer_when_it_reads_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A competing SQLite writer cannot enter between the time sample and grant."""
    from sqlalchemy.exc import OperationalError

    manager = SQLiteFilesystemLockManager(tmp_path / "locks.db")
    competitor = create_engine(manager._engine.url, connect_args={"timeout": 0})
    samples = []

    def clock() -> int:
        with competitor.begin() as connection, pytest.raises(OperationalError, match="database is locked"):
            connection.execute(manager._table.delete().where(manager._table.c.path == "other"))
        samples.append(1000)
        return 1_000_000_000

    monkeypatch.setattr("mcp_unified.filesystem_locks.sqlite._now_us", clock)
    try:
        lease, _ = manager.acquire(**KEY, owner="first", ttl_seconds=1)
        assert lease.expires_at == 1001
        assert len(samples) == 1
    finally:
        manager.close()
        competitor.dispose()
