# test_distributed_lock.py
"""Tests for the distributed lock module."""

import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from threading import Condition, Event, get_ident
from unittest.mock import MagicMock, patch

import pytest

import tldw_Server_API.app.core.Infrastructure.distributed_lock as distributed_lock_module
from tldw_Server_API.app.core.Infrastructure.distributed_lock import (
    FileLock,
    LockAcquisitionError,
    RedisLock,
    acquire_migration_lock,
)


pytestmark = pytest.mark.unit


# ======================================================================
# FileLock tests
# ======================================================================


class TestFileLockAcquireRelease:
    """Basic acquire / release behaviour."""

    def test_acquire_and_release(self, tmp_path: Path) -> None:
        lock_path = tmp_path / "test.lock"
        lock = FileLock(lock_path, timeout=5)

        assert lock.acquire() is True
        assert lock_path.exists()
        assert lock._fd is not None

        lock.release()
        # Lock file is kept so release cannot unlink a new owner.
        assert lock_path.exists()

    def test_acquire_creates_parent_dirs(self, tmp_path: Path) -> None:
        lock_path = tmp_path / "sub" / "dir" / "test.lock"
        lock = FileLock(lock_path, timeout=2)
        assert lock.acquire() is True
        lock.release()

    def test_release_idempotent(self, tmp_path: Path) -> None:
        lock = FileLock(tmp_path / "test.lock", timeout=2)
        lock.acquire()
        lock.release()
        lock.release()  # Should not raise.

    def test_release_leaves_lock_file_to_avoid_reacquire_unlink_race(
        self,
        tmp_path: Path,
    ) -> None:
        """Release keeps the lock path so later owners cannot lose their inode."""
        lock_path = tmp_path / "release-keeps-file.lock"
        lock = FileLock(lock_path, timeout=2)

        assert lock.acquire() is True
        lock.release()

        assert lock_path.exists()

    @pytest.mark.parametrize("contended_first_attempt", [False, True])
    def test_release_does_not_unlink_same_process_reacquired_lock(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        contended_first_attempt: bool,
    ) -> None:
        """A prior owner cannot unlink a lock reacquired during its close path.

        The contended case makes the reacquire's first lock attempt fail, so acquire closes
        an fd that reuses the just-closed number. That re-entered the patched close and
        flaked in CI as [True, False].
        """
        lock_path = tmp_path / "same-process-reacquire.lock"
        first = FileLock(lock_path, timeout=2)
        second = FileLock(lock_path, timeout=2)
        assert first.acquire() is True
        first_fd = first._fd
        assert first_fd is not None
        if contended_first_attempt:
            real_lock = distributed_lock_module._acquire_platform_file_lock
            lock_calls = 0

            def _contended_once(fd: int) -> None:
                """Refuse the reacquire's first lock attempt, then lock for real."""
                nonlocal lock_calls
                # The log writer may also acquire a native lock in this process.
                if not os.path.samestat(os.fstat(fd), lock_path.stat()):
                    return real_lock(fd)
                lock_calls += 1
                if lock_calls == 1:
                    raise OSError("simulated EWOULDBLOCK")
                real_lock(fd)

            monkeypatch.setattr(
                distributed_lock_module, "_acquire_platform_file_lock", _contended_once
            )
        reacquired: list[bool] = []
        reacquire_started = False
        real_close = distributed_lock_module.os.close

        def _close_and_reacquire(fd: int) -> None:
            # Set the flag before acquiring: acquire may reopen the lock file under the
            # just-closed fd number and close it on a retry, re-entering this patch.
            nonlocal reacquire_started
            real_close(fd)
            if fd == first_fd and not reacquire_started:
                reacquire_started = True
                reacquired.append(second.acquire())

        monkeypatch.setattr(distributed_lock_module.os, "close", _close_and_reacquire)
        try:
            first.release()
            assert reacquired == [True]
            assert lock_path.exists()
            if contended_first_attempt:
                # The contended path ran: one refused attempt, then the successful one.
                assert lock_calls == 2
        finally:
            second.release()


class TestFileLockContextManager:
    """Context manager protocol."""

    def test_context_manager_acquires_and_releases(self, tmp_path: Path) -> None:
        lock_path = tmp_path / "ctx.lock"
        with FileLock(lock_path, timeout=5) as lock:
            assert lock_path.exists()
            assert isinstance(lock, FileLock)
        assert lock_path.exists()

    def test_context_manager_raises_on_timeout(self, tmp_path: Path) -> None:
        lock_path = tmp_path / "timeout.lock"
        holder = FileLock(lock_path, timeout=5, stale_timeout=9999)
        assert holder.acquire() is True

        try:
            with pytest.raises(LockAcquisitionError):
                # Very short timeout so the test is fast.
                with FileLock(lock_path, timeout=0.3, stale_timeout=9999):
                    pass  # Should never reach here.
        finally:
            holder.release()


class TestFileLockConcurrency:
    """Second lock holder should be blocked."""

    def test_second_lock_times_out(self, tmp_path: Path) -> None:
        lock_path = tmp_path / "concurrent.lock"
        lock1 = FileLock(lock_path, timeout=5)
        assert lock1.acquire() is True

        # A second lock with a short timeout should fail.
        lock2 = FileLock(lock_path, timeout=0.3, stale_timeout=9999)
        assert lock2.acquire() is False

        lock1.release()

        # Now lock2 should succeed.
        assert lock2.acquire() is True
        lock2.release()


class TestFileLockResidualFiles:
    """Residual lock files should not affect native lock ownership."""

    def test_acquires_when_previous_lock_file_has_dead_pid_record(
        self,
        tmp_path: Path,
    ) -> None:
        """Dead PID file contents do not prevent native lock acquisition."""
        lock_path = tmp_path / "stale.lock"
        # Write a PID that almost certainly doesn't exist.
        lock_path.write_text("999999999\n")

        lock = FileLock(lock_path, timeout=2, stale_timeout=9999)
        assert lock.acquire() is True
        lock.release()

    def test_acquires_when_previous_lock_file_is_old(self, tmp_path: Path) -> None:
        lock_path = tmp_path / "old.lock"
        lock_path.write_text(f"{os.getpid()}\n")
        # Set mtime far in the past.
        old_time = time.time() - 1000
        os.utime(str(lock_path), (old_time, old_time))

        lock = FileLock(lock_path, timeout=2, stale_timeout=60)
        assert lock.acquire() is True
        lock.release()

    def test_does_not_break_old_lock_when_owner_pid_is_alive(
        self,
        tmp_path: Path,
    ) -> None:
        lock_path = tmp_path / "live-old.lock"
        holder = FileLock(lock_path, timeout=2, stale_timeout=9999)
        assert holder.acquire() is True
        old_time = time.time() - 1000
        os.utime(str(lock_path), (old_time, old_time))

        try:
            contender = FileLock(lock_path, timeout=0.2, stale_timeout=0.01)
            assert contender.acquire() is False
            assert lock_path.exists()
        finally:
            holder.release()

    def test_does_not_unlink_locked_file_even_when_recorded_pid_is_dead(
        self,
        tmp_path: Path,
    ) -> None:
        """A locked file is preserved even if its legacy PID record is stale."""
        lock_path = tmp_path / "locked-dead-pid.lock"
        holder = FileLock(lock_path, timeout=2, stale_timeout=9999)
        assert holder.acquire() is True
        assert holder._fd is not None
        os.lseek(holder._fd, 0, os.SEEK_SET)
        os.ftruncate(holder._fd, 0)
        os.write(holder._fd, b"999999999\n")

        try:
            contender = FileLock(lock_path, timeout=0.2, stale_timeout=0.01)
            assert contender.acquire() is False
            assert lock_path.exists()
        finally:
            holder.release()


class _FakeMsvcrt:
    LK_NBLCK = 1
    LK_UNLCK = 2

    def __init__(self) -> None:
        self.calls: list[tuple[int, int, int, int]] = []

    def locking(self, fd: int, mode: int, length: int) -> None:
        position = os.lseek(fd, 0, os.SEEK_CUR)
        self.calls.append((fd, mode, length, position))


class TestFileLockPlatformSupport:
    """Platform adapter behaviour."""

    def test_windows_fallback_uses_msvcrt_for_acquire_and_release(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake_msvcrt = _FakeMsvcrt()
        lock_path = tmp_path / "msvcrt.lock"
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            monkeypatch.setattr(distributed_lock_module, "_fcntl_mod", None, raising=False)
            monkeypatch.setattr(distributed_lock_module, "_msvcrt_mod", fake_msvcrt, raising=False)

            distributed_lock_module._acquire_platform_file_lock(fd)
            os.lseek(fd, 3, os.SEEK_SET)
            distributed_lock_module._release_platform_file_lock(fd)
        finally:
            os.close(fd)

        assert fake_msvcrt.calls == [
            (fd, fake_msvcrt.LK_NBLCK, 1, 0),
            (fd, fake_msvcrt.LK_UNLCK, 1, 0),
        ]


# ======================================================================
# RedisLock tests (mocked)
# ======================================================================


class _MockRedis:
    """Minimal mock that simulates ``SET ... NX EX`` and ``EVAL``."""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}
        self.expire_calls: list[tuple[str, int]] = []
        self.close_calls = 0

    def set(self, key: str, value: str, ex: int = 0, nx: bool = False):
        if nx and key in self._store:
            return None
        self._store[key] = value
        return True

    def get(self, key: str):
        return self._store.get(key)

    def expire(self, key: str, ttl: int):
        self.expire_calls.append((key, ttl))
        return key in self._store

    def eval(self, script: str, num_keys: int, *args):
        key = args[0]
        token = args[1]
        if "expire" in script:
            if self._store.get(key) == token:
                self.expire(key, int(args[2]))
                return 1
            return 0
        if self._store.get(key) == token:
            del self._store[key]
            return 1
        return 0

    def ping(self):
        return True

    def close(self):
        self.close_calls += 1


class TestRedisLock:
    """RedisLock with a mock Redis client."""

    def test_acquire_and_release(self) -> None:
        client = _MockRedis()
        lock = RedisLock(client, key="test:lock", timeout=5)

        assert lock.acquire() is True
        assert "test:lock" in client._store

        lock.release()
        assert "test:lock" not in client._store

    def test_context_manager(self) -> None:
        client = _MockRedis()
        with RedisLock(client, key="test:ctx", timeout=5) as lock:
            assert "test:ctx" in client._store
        assert "test:ctx" not in client._store

    def test_second_lock_times_out(self) -> None:
        client = _MockRedis()
        lock1 = RedisLock(client, key="test:dup", timeout=5)
        assert lock1.acquire() is True

        lock2 = RedisLock(client, key="test:dup", timeout=0.2)
        assert lock2.acquire() is False

        lock1.release()

    def test_release_wrong_token_noop(self) -> None:
        client = _MockRedis()
        lock = RedisLock(client, key="test:tok", timeout=5)
        lock.acquire()
        # Simulate another owner.
        client._store["test:tok"] = "someone_else"
        lock.release()
        # Key should still be there (not deleted by our lock).
        assert client._store.get("test:tok") == "someone_else"

    def test_context_manager_raises_on_timeout(self) -> None:
        client = _MockRedis()
        # Pre-fill the key so NX always fails.
        client._store["test:fail"] = "other"

        with pytest.raises(LockAcquisitionError):
            with RedisLock(client, key="test:fail", timeout=0.2):
                pass

    def test_renew_extends_ttl_only_for_current_owner(self) -> None:
        client = _MockRedis()
        lock = RedisLock(client, key="test:renew", timeout=5, ttl=10)
        assert lock.acquire() is True

        assert lock.renew() is True
        assert client.expire_calls == [("test:renew", 10)]

        client._store["test:renew"] = "someone_else"
        assert lock.renew() is False
        assert client.expire_calls == [("test:renew", 10)]


# ======================================================================
# acquire_migration_lock factory tests
# ======================================================================


class TestAcquireMigrationLock:
    """Factory context manager selects the right backend."""

    def test_returns_file_lock_by_default(self, tmp_path: Path) -> None:
        with acquire_migration_lock(
            lock_dir=str(tmp_path), lock_name="test_migration", timeout=5
        ) as lock:
            assert isinstance(lock, FileLock)

    def test_file_lock_uses_default_dir_when_none(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(distributed_lock_module.Path, "home", lambda: tmp_path)
        with acquire_migration_lock(lock_name="default_dir_test", timeout=5) as lock:
            assert isinstance(lock, FileLock)
            assert ".tldw" in str(lock.path)
        # Clean up.
        try:
            lock.path.unlink(missing_ok=True)
        except OSError:
            pass

    def test_fails_closed_when_configured_redis_is_unavailable(self, tmp_path: Path) -> None:
        with patch(
            "tldw_Server_API.app.core.Infrastructure.distributed_lock._redis_mod"
        ) as mock_redis:
            mock_redis.from_url.side_effect = RuntimeError("redis down")

            with pytest.raises(LockAcquisitionError, match="Redis unavailable"):
                with acquire_migration_lock(
                    lock_dir=str(tmp_path),
                    lock_name="fallback",
                    redis_url="redis://127.0.0.1:1",
                    timeout=5,
                ):
                    pass

    def test_can_opt_in_to_file_fallback_when_redis_unavailable(self, tmp_path: Path) -> None:
        with patch(
            "tldw_Server_API.app.core.Infrastructure.distributed_lock._redis_mod"
        ) as mock_redis:
            mock_redis.from_url.side_effect = RuntimeError("redis down")

            with acquire_migration_lock(
                lock_dir=str(tmp_path),
                lock_name="fallback",
                redis_url="redis://127.0.0.1:1",
                timeout=5,
                allow_file_fallback_on_redis_error=True,
            ) as lock:
                assert isinstance(lock, FileLock)

    def test_uses_redis_when_available(self, tmp_path: Path) -> None:
        mock_client = _MockRedis()
        mock_from_url = MagicMock(return_value=mock_client)

        with patch(
            "tldw_Server_API.app.core.Infrastructure.distributed_lock._redis_mod"
        ) as mock_redis:
            mock_redis.from_url = mock_from_url

            with acquire_migration_lock(
                lock_dir=str(tmp_path),
                lock_name="redis_test",
                redis_url="redis://localhost:6379",
                timeout=5,
            ) as lock:
                assert isinstance(lock, RedisLock)

        assert mock_client.close_calls == 1

    def test_redis_lock_propagates_caller_exception(self, tmp_path: Path) -> None:
        mock_client = _MockRedis()
        sentinel = RuntimeError("migration failed")

        with patch(
            "tldw_Server_API.app.core.Infrastructure.distributed_lock._redis_mod"
        ) as mock_redis:
            mock_redis.from_url.return_value = mock_client

            with pytest.raises(RuntimeError, match="migration failed") as exc_info:
                with acquire_migration_lock(
                    lock_dir=str(tmp_path),
                    lock_name="redis_exception",
                    redis_url="redis://localhost:6379",
                    timeout=5,
                    allow_file_fallback_on_redis_error=True,
                ):
                    raise sentinel

        assert exc_info.value is sentinel
        assert mock_client.close_calls == 1
        assert not (tmp_path / "redis_exception.lock").exists()

    def test_redis_lock_does_not_rerun_caller_block_on_exception(
        self,
        tmp_path: Path,
    ) -> None:
        mock_client = _MockRedis()
        calls = 0

        with patch(
            "tldw_Server_API.app.core.Infrastructure.distributed_lock._redis_mod"
        ) as mock_redis:
            mock_redis.from_url.return_value = mock_client

            with pytest.raises(ValueError, match="stop"):
                with acquire_migration_lock(
                    lock_dir=str(tmp_path),
                    lock_name="redis_no_rerun",
                    redis_url="redis://localhost:6379",
                    timeout=5,
                    allow_file_fallback_on_redis_error=True,
                ):
                    calls += 1
                    raise ValueError("stop")

        assert calls == 1
        assert not (tmp_path / "redis_no_rerun.lock").exists()


class _ExpiringRedis(_MockRedis):
    """A token-checked test server with a virtual clock and observable renewals."""

    def __init__(self):
        super().__init__()
        self.clock = 0.0
        self.expires_at = 0.0
        self.changed = Condition()
        self.fail_renew = False
        self.renew_count = 0
        self.release_count = 0

    def advance(self, seconds):
        with self.changed:
            self.clock += seconds
            if self.clock >= self.expires_at:
                self._store.clear()

    def set(self, key, value, ex=0, nx=False):
        with self.changed:
            result = super().set(key, value, ex=ex, nx=nx)
            if result:
                self.expires_at = self.clock + ex
            return result

    def eval(self, script, num_keys, *args):
        with self.changed:
            if "expire" in script:
                self.renew_count += 1
                self.changed.notify_all()
                if self.fail_renew:
                    raise ConnectionError("simulated renewal interruption")
            else:
                self.release_count += 1
            result = super().eval(script, num_keys, *args)
            if result and "expire" in script:
                self.expires_at = self.clock + int(args[2])
            return result

    def wait_for_renewal_after(self, count):
        with self.changed:
            return self.changed.wait_for(lambda: self.renew_count > count, timeout=2)


@pytest.fixture
def migration_redis(monkeypatch):
    client = _ExpiringRedis()
    monkeypatch.setattr(distributed_lock_module, "_redis_mod", MagicMock(from_url=MagicMock(return_value=client)))
    monkeypatch.setattr(distributed_lock_module, "RedisLock", partial(RedisLock, ttl=1))
    return client


def test_migration_renews_across_several_lease_periods(tmp_path, migration_redis):
    client = migration_redis
    with acquire_migration_lock(lock_dir=tmp_path, lock_name="clock", redis_url="redis://fixture", timeout=0) as owner:
        for _ in range(4):
            with client.changed:
                count = client.renew_count
                client.advance(0.8)
            assert client.wait_for_renewal_after(count), "the running migration failed to renew its lease"
            assert not RedisLock(client, key=owner.key, timeout=0, ttl=1).acquire()
    assert client.clock > 3
    assert client.get(owner.key) is None
    assert client.close_calls == 1


def test_redis_contention_never_starts_body_or_local_fallback(tmp_path, migration_redis):
    migration_redis.set("tldw:held:lock", "other", ex=10, nx=True)
    with pytest.raises(LockAcquisitionError):
        with acquire_migration_lock(
            lock_dir=tmp_path, lock_name="held", redis_url="redis://fixture", timeout=0,
            allow_file_fallback_on_redis_error=True,
        ):
            pytest.fail("a Redis contender entered the protected operation")
    assert migration_redis.close_calls == 1
    assert not (tmp_path / "held.lock").exists()


@pytest.mark.parametrize("lost_to", ["another-owner", "connection-failure"])
def test_redis_lease_loss_is_reported_even_if_the_body_returns(tmp_path, migration_redis, lost_to):
    client = migration_redis
    with pytest.raises(LockAcquisitionError, match="ownership|lease"):
        with acquire_migration_lock(lock_dir=tmp_path, redis_url="redis://fixture") as owner:
            if lost_to == "another-owner":
                client.set(owner.key, "successor", ex=10)
            else:
                with client.changed:
                    count = client.renew_count
                    client.fail_renew = True
                assert client.wait_for_renewal_after(count)
                # A later successful connection cannot erase observed lease loss.
                client.fail_renew = False
    if lost_to == "another-owner":
        assert client.get(owner.key) == "successor"
    assert client.close_calls == 1
    assert not (tmp_path / "db_migration.lock").exists()


def test_protected_exception_keeps_its_identity_after_lease_loss(tmp_path, migration_redis):
    sentinel = ValueError("migration body failed")
    with pytest.raises(ValueError) as error:
        with acquire_migration_lock(lock_dir=tmp_path, redis_url="redis://fixture") as owner:
            migration_redis.set(owner.key, "successor", ex=10)
            raise sentinel
    assert error.value is sentinel
    assert migration_redis.get(owner.key) == "successor"
    assert migration_redis.release_count == 1
    assert migration_redis.close_calls == 1


@pytest.mark.parametrize("body_fails", [False, True])
def test_context_drains_an_inflight_renewal_before_closing(tmp_path, migration_redis, monkeypatch, body_fails):
    client = migration_redis
    real_eval = client.eval
    renewing, leaving, unblock = Event(), Event(), Event()
    caller_id = None

    def hold_renewal(script, *args):
        if "expire" in script and get_ident() != caller_id:
            renewing.set()
            if not unblock.wait(4):
                raise TimeoutError("test renewal was never released")
        return real_eval(script, *args)

    monkeypatch.setattr(client, "eval", hold_renewal)

    def migrate():
        nonlocal caller_id
        caller_id = get_ident()
        with acquire_migration_lock(lock_dir=tmp_path, redis_url="redis://fixture"):
            assert renewing.wait(2)
            leaving.set()
            if body_fails:
                raise ValueError("simulated migration error")

    with ThreadPoolExecutor(max_workers=1) as pool:
        done = pool.submit(migrate)
        try:
            assert leaving.wait(3)
            assert not done.done()
            assert client.release_count == client.close_calls == 0
        finally:
            unblock.set()
        if body_fails:
            with pytest.raises(ValueError, match="simulated migration error"):
                done.result(timeout=3)
        else:
            done.result(timeout=3)
    assert client.release_count == client.close_calls == 1


def test_checkpoint_waits_for_an_already_running_renewal(tmp_path, migration_redis, monkeypatch):
    client = migration_redis
    real_eval = client.eval
    renewing, checkpoint, allow_failure, passed = Event(), Event(), Event(), Event()
    caller_id = None

    def fail_background_renewal(script, *args):
        if "expire" in script and get_ident() != caller_id:
            renewing.set()
            if not allow_failure.wait(4):
                raise TimeoutError("test renewal was never released")
            raise ConnectionError("simulated lost renewal")
        return real_eval(script, *args)

    monkeypatch.setattr(client, "eval", fail_background_renewal)

    def migrate():
        nonlocal caller_id
        caller_id = get_ident()
        with acquire_migration_lock(lock_dir=tmp_path, redis_url="redis://fixture"):
            assert renewing.wait(2)
            checkpoint.set()
            distributed_lock_module.check_migration_lock_ownership()
            passed.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        done = pool.submit(migrate)
        try:
            assert checkpoint.wait(3)
            assert not passed.wait(0.2), "checkpoint authorized a commit while an earlier renewal was unconfirmed"
        finally:
            allow_failure.set()
        with pytest.raises(LockAcquisitionError):
            done.result(timeout=3)
        assert not passed.is_set()


def _hold_file_lock_until_exit(lock_path, pipe):
    lock = FileLock(lock_path, timeout=1)
    with pipe:
        pipe.send(lock.acquire())
        pipe.recv()
    # Returning ends the child process with its descriptor still open.


def test_file_lock_identity_survives_contention_and_owner_process_exit(tmp_path):
    path = tmp_path / "process.lock"
    ctx = get_context("spawn")
    parent, child = ctx.Pipe()
    holder = ctx.Process(target=_hold_file_lock_until_exit, args=(str(path), child))
    holder.start()
    child.close()
    try:
        assert parent.poll(10) and parent.recv()
        identity = path.stat()
        os.utime(path, (1, 1))
        contender = FileLock(path, timeout=0, stale_timeout=0)
        contender.release()
        assert not contender.acquire()
        parent.send("exit")
        holder.join(10)
        assert holder.exitcode == 0
        with contender:
            assert os.path.samestat(identity, path.stat())
        contender.release()
        assert os.path.samestat(identity, path.stat())
    finally:
        parent.close()
        if holder.is_alive():
            holder.terminate()
            holder.join(5)


@pytest.mark.parametrize("runner", ["media", "authnz"])
def test_public_migration_stops_before_committing_after_lease_takeover(tmp_path, migration_redis, monkeypatch, runner):
    from tldw_Server_API.app.core.AuthNZ import migrations as authnz
    from tldw_Server_API.app.core.DB_Management import db_migration
    from tldw_Server_API.app.core.DB_Management.migrations import Migration

    path = tmp_path / "store.db"
    if runner == "media":
        catalog = tmp_path / "catalog"
        catalog.mkdir()
        (catalog / "001_first.sql").write_text("CREATE TABLE first_step (id INTEGER);")
        (catalog / "002_second.sql").write_text("CREATE TABLE second_step (id INTEGER);")
        migrator = db_migration.DatabaseMigrator(str(path), migrations_dir=str(catalog))
        execute = migrator._execute_migration_statements
        key = "tldw:db_migration:lock"

        def lose_after_sql(*args, **kwargs):
            execute(*args, **kwargs)
            migration_redis.set(key, "successor", ex=10)

        monkeypatch.setattr(db_migration, "redis_url_env", lambda: "redis://fixture")
        monkeypatch.setattr(migrator, "_execute_migration_statements", lose_after_sql)
        start = partial(migrator.migrate_to_version, 2, create_backup=False)
    else:
        key = "tldw:authnz_migration:lock"

        def lose_after_sql(conn):
            conn.execute("CREATE TABLE first_step (id INTEGER)")
            migration_redis.set(key, "successor", ex=10)

        migrations = [
            Migration(1, "first", lose_after_sql),
            Migration(2, "second", lambda conn: conn.execute("CREATE TABLE second_step (id INTEGER)")),
        ]
        monkeypatch.setattr(authnz, "redis_url_env", lambda: "redis://fixture")
        monkeypatch.setattr(authnz, "get_authnz_migrations", lambda: migrations)
        start = partial(authnz.apply_authnz_migrations, path)

    with pytest.raises((LockAcquisitionError, db_migration.MigrationError), match="ownership|lease"):
        start()
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT version FROM schema_migrations").fetchall() == []
        assert conn.execute("SELECT name FROM sqlite_master WHERE name IN ('first_step', 'second_step')").fetchall() == []
    assert migration_redis.get(key) == "successor"
    assert migration_redis.close_calls == 1


@pytest.mark.parametrize("successor_committed", [False, True])
def test_failed_media_migration_cannot_replace_successor_history(
    tmp_path, migration_redis, monkeypatch, successor_committed,
):
    from tldw_Server_API.app.core.DB_Management import db_migration

    path = tmp_path / "media.db"
    catalog = tmp_path / "catalog"
    catalog.mkdir()
    (catalog / "001_first.sql").write_text("CREATE TABLE first_step (id INTEGER);")
    migrator = db_migration.DatabaseMigrator(str(path), migrations_dir=str(catalog))

    def fail_during_preparation(_sql):
        migration_redis.set("tldw:db_migration:lock", "successor", ex=10)
        if successor_committed:
            with sqlite3.connect(path) as successor:
                successor.execute(
                    "INSERT INTO schema_migrations VALUES (1, 'new owner', 'sum', CURRENT_TIMESTAMP, 1, 1, NULL)"
                )
        raise sqlite3.OperationalError("interrupted schema operation")

    monkeypatch.setattr(db_migration, "redis_url_env", lambda: "redis://fixture")
    monkeypatch.setattr(migrator, "_prepare_migration_statements", fail_during_preparation)
    with pytest.raises(db_migration.MigrationError, match="interrupted schema operation"):
        migrator.migrate_to_version(1, create_backup=False)

    with sqlite3.connect(path) as conn:
        history = conn.execute("SELECT name, success FROM schema_migrations").fetchall()
    assert history == ([("new owner", 1)] if successor_committed else [])
    assert migration_redis.get("tldw:db_migration:lock") == "successor"
