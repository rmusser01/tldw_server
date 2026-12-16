"""Tests for the schedulers' shared user enumeration (TASK-13517 S4).

Every scheduler rescans the user directories on each tick. The listing is
read through one shared TTL cache instead of once per scheduler per tick.
Unchanged schedules are not re-registered either: the Workflows scheduler
compares the live APScheduler job itself (see tests/Workflows).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.services import _scheduler_common as common

pytestmark = [pytest.mark.unit, pytest.mark.performance]


def test_user_enumeration_cached(tmp_path: Path) -> None:
    common.reset_enumeration_cache()
    for uid in (1, 2, 42):
        (tmp_path / str(uid)).mkdir(parents=True, exist_ok=True)
    (tmp_path / "not-a-user").mkdir(exist_ok=True)
    (tmp_path / "README.txt").write_text("x")

    first = common.enumerate_user_ids_cached(tmp_path)
    assert first == [1, 2, 42]

    # New dir appears within TTL: cached result returned unchanged.
    (tmp_path / "99").mkdir()
    again = common.enumerate_user_ids_cached(tmp_path)
    assert again == [1, 2, 42]

    # Expired cache picks it up (cache key is canonicalized via resolve()).
    key = str(tmp_path.resolve())
    stamped_at = common._enumeration_cache[key][0]
    common._enumeration_cache[key] = (stamped_at - 120.0, first)
    refreshed = common.enumerate_user_ids_cached(tmp_path)
    assert refreshed == [1, 2, 42, 99]
    common.reset_enumeration_cache()


def test_user_enumeration_does_not_cache_missing_dir_or_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    common.reset_enumeration_cache()
    try:
        missing = tmp_path / "not_yet_created"
        assert common.enumerate_user_ids_cached(missing) == []
        assert str(missing.resolve()) not in common._enumeration_cache

        # Once created, it is enumerated immediately (no negative cache poison).
        (missing / "11").mkdir(parents=True)
        assert common.enumerate_user_ids_cached(missing) == [11]

        # Transient OSError during iterdir() returns [] and is not cached.
        common.reset_enumeration_cache()
        real_iterdir = Path.iterdir
        should_fail = {"flag": True}

        def flaky_iterdir(self: Path):
            if self == missing and should_fail["flag"]:
                should_fail["flag"] = False
                raise OSError("transient I/O error")
            return real_iterdir(self)

        monkeypatch.setattr(Path, "iterdir", flaky_iterdir)
        assert common.enumerate_user_ids_cached(missing) == []
        assert str(missing.resolve()) not in common._enumeration_cache
        assert common.enumerate_user_ids_cached(missing) == [11]
    finally:
        common.reset_enumeration_cache()


def test_user_enumeration_returns_defensive_copy(tmp_path: Path) -> None:
    common.reset_enumeration_cache()
    try:
        (tmp_path / "3").mkdir()
        (tmp_path / "8").mkdir()
        first = common.enumerate_user_ids_cached(tmp_path)
        assert first == [3, 8]
        first.append(999)
        first.clear()

        second = common.enumerate_user_ids_cached(tmp_path)
        assert second == [3, 8]
        assert second is not first
    finally:
        common.reset_enumeration_cache()


@pytest.fixture
def workflows_scheduler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A Workflows scheduler whose single-user id and user directory are under tmp_path."""
    from tldw_Server_API.app.services import workflows_scheduler as ws

    scheduler = ws._WFRecurringScheduler.__new__(ws._WFRecurringScheduler)
    scheduler._db = SimpleNamespace(backend=SimpleNamespace(config=SimpleNamespace(backend_type=BackendType.SQLITE)))
    monkeypatch.setattr(ws.DatabasePaths, "get_single_user_id", lambda: 7)
    monkeypatch.setattr(ws.DatabasePaths, "resolve_user_db_base_dir", lambda: tmp_path)
    for uid in (5, 9):
        (tmp_path / str(uid)).mkdir()
    return scheduler


def test_workflows_scan_reads_the_user_directory_through_the_cache(
    workflows_scheduler: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Path] = []
    real = common.enumerate_user_ids_cached
    monkeypatch.setattr(common, "enumerate_user_ids_cached", lambda base: calls.append(base) or real(base))
    common.reset_enumeration_cache()
    try:
        user_ids = workflows_scheduler._schedule_scan_user_ids()
    finally:
        common.reset_enumeration_cache()

    # The cached user directories plus the single-user id, as one pass through the shared cache.
    assert user_ids == [5, 7, 9]
    assert calls, "the scan must not list the user directory itself on every tick"
    assert len(calls) == 1


def test_workflows_scan_of_a_shared_backend_names_only_the_single_user(
    workflows_scheduler: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On PostgreSQL every schedule lives in the one shared database; there are no user directories."""
    workflows_scheduler._db.backend.config.backend_type = BackendType.POSTGRESQL
    monkeypatch.setattr(
        common, "enumerate_user_ids_cached", lambda base: pytest.fail("no directory to enumerate on a shared backend")
    )

    assert workflows_scheduler._schedule_scan_user_ids() == [7]
