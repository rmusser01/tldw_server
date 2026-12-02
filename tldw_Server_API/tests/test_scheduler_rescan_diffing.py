"""Tests for scheduler rescan diffing and shared enumeration (TASK-13517 S4)."""

from __future__ import annotations

from pathlib import Path

import pytest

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

    # Expired cache picks it up.
    stale = (common._enumeration_cache[str(tmp_path)][0],)
    common._enumeration_cache[str(tmp_path)] = (stale[0] - 120.0, first)
    refreshed = common.enumerate_user_ids_cached(tmp_path)
    assert refreshed == [1, 2, 42, 99]
    common.reset_enumeration_cache()


def test_job_signature_stable_and_sensitive() -> None:
    a = common.job_signature("s-1", cron="* * * * *", uid=1)
    b = common.job_signature("s-1", cron="* * * * *", uid=1)
    c = common.job_signature("s-1", cron="5 * * * *", uid=1)
    d = common.job_signature("s-1", cron="* * * * *", uid=2)
    assert a == b
    assert a != c and a != d


def test_workflows_rescan_skips_unchanged_jobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Second rescan with unchanged schedules registers nothing new."""
    import asyncio
    from types import SimpleNamespace

    from tldw_Server_API.app.services import workflows_scheduler as ws

    scheduler = ws._WFRecurringScheduler.__new__(ws._WFRecurringScheduler)
    scheduler._job_signatures = {}
    adds: list[str] = []

    class _APS:
        def get_jobs(self):
            return []

        def remove_job(self, jid):
            adds.append(f"rm:{jid}")

        def add_job(self, fn, **kwargs):
            adds.append(f"add:{kwargs.get('id')}")

    scheduler._aps = _APS()

    class _DB:
        def update_schedule(self, *a, **k):
            adds.append("write:update")

        def set_history(self, *a, **k):
            adds.append("write:history")

    scheduler._get_db = lambda uid: _DB()

    schedule = SimpleNamespace(
        id="sched-1",
        user_id="1",
        cron="*/5 * * * *",
        timezone="UTC",
        concurrency_mode="skip",
        coalesce=None,
        misfire_grace_sec=None,
        inputs_json="{}",
        acp_config_json=None,
        enabled=True,
    )

    scheduler._add_job(schedule, 1)
    first = list(adds)
    assert any(a.startswith("add:") for a in first), first
    assert any(a.startswith("write:") for a in first), first

    adds.clear()
    scheduler._add_job(schedule, 1)
    assert adds == [], f"unchanged schedule must skip re-registration (got {adds})"

    schedule.cron = "*/7 * * * *"
    scheduler._add_job(schedule, 1)
    assert any(a.startswith("rm:") for a in adds), "changed cron must re-register"


def test_workflows_start_clears_stale_signatures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stop->start cycle rebuilds APScheduler; stale signatures must not skip
    re-registration of unchanged schedules (review finding)."""
    from tldw_Server_API.app.services import workflows_scheduler as ws

    scheduler = ws._WFRecurringScheduler.__new__(ws._WFRecurringScheduler)
    scheduler._job_signatures = {"stale-sched": "abc123"}

    import asyncio
    from types import SimpleNamespace

    async def fake_start_flow():
        scheduler._started = False
        scheduler._lock = asyncio.Lock()
        scheduler._db_cache = {}
        scheduler._job_signatures = {"stale-sched": "abc123"}
        # Patch the start() internals: real _db/_core_scheduler/_aps replaced.
        async def noop():
            return None

        monkeypatch.setattr(ws, "WorkflowsSchedulerDB", lambda: SimpleNamespace())
        monkeypatch.setattr(ws, "get_global_scheduler", lambda: _fake_global())
        monkeypatch.setattr(ws, "AsyncIOScheduler", _FakeAPS)
        scheduler._aps = None
        scheduler._rescan_task = None
        scheduler._started = False
        await scheduler.start()

    class _FakeAPS:
        def __init__(self, *a, **k):
            pass

        def start(self):
            return None

        def add_job(self, *a, **k):
            return None

        def get_jobs(self):
            return []

    async def _fake_global():
        return None

    asyncio.run(fake_start_flow())
    assert scheduler._job_signatures == {}, "start() must clear stale signatures"
