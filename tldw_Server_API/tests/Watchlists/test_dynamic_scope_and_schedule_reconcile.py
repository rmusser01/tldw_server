from __future__ import annotations

import asyncio
import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB
from tldw_Server_API.app.core.Watchlists import pipeline
from tldw_Server_API.app.core.Watchlists.starter_lists import (
    STARTER_LISTS_ENV_VAR,
    clear_starter_lists_cache,
)
from tldw_Server_API.app.services import workflows_scheduler
from tldw_Server_API.app.services.workflows_scheduler import _WFRecurringScheduler

pytestmark = pytest.mark.unit


@pytest.fixture()
def watchlist_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    user_holder: dict[str, User] = {
        "user": User(
            id=777,
            username="dynamic-scope-user",
            email=None,
            role="user",
            roles=["user"],
            permissions=[],
            is_active=True,
            tenant_id=None,
        )
    }

    async def override_user() -> User:
        return user_holder["user"]

    base_dir = tmp_path / "user_dbs"
    base_dir.mkdir(parents=True, exist_ok=True)
    sched_db = tmp_path / "workflows_scheduler.db"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", str(sched_db))
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_ENABLED", "false")
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "false")
    monkeypatch.setenv("TEST_MODE", "1")
    monkeypatch.delenv(STARTER_LISTS_ENV_VAR, raising=False)
    monkeypatch.setattr(workflows_scheduler, "_INSTANCE", None)
    clear_starter_lists_cache()

    mod = import_module("tldw_Server_API.app.main")
    app = mod.app
    app.dependency_overrides[get_request_user] = override_user
    with TestClient(app) as client:
        yield client, user_holder, base_dir, sched_db
    app.dependency_overrides.clear()
    clear_starter_lists_cache()


def _create_source(
    db: WatchlistsDatabase,
    *,
    name: str,
    url: str,
    watchlist_id: int | None = None,
    active: bool = True,
) -> int:
    return db.create_source(
        name=name,
        url=url,
        source_type="rss",
        active=active,
        watchlist_id=watchlist_id,
    ).id


def test_dynamic_all_watchlist_sources_picks_up_newly_added_feeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "watchlists_dynamic.db"
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(db_path))
    )
    try:
        db = WatchlistsDatabase("7", backend=backend)
        other_db = WatchlistsDatabase("8", backend=backend)

        wl_a = db.create_watchlist(name="Alpha")
        wl_b = db.create_watchlist(name="Beta")
        wl_empty = db.create_watchlist(name="Empty")
        wl_deleted = db.create_watchlist(name="Deleted")
        wl_foreign = other_db.create_watchlist(name="Foreign")

        feed1 = _create_source(db, name="A1", url="https://example.com/a1.xml", watchlist_id=wl_a.id)
        feed2 = _create_source(db, name="B1", url="https://example.com/b1.xml", watchlist_id=wl_b.id)
        _create_source(db, name="D1", url="https://example.com/d1.xml", watchlist_id=wl_deleted.id)
        _create_source(other_db, name="F1", url="https://example.com/f1.xml", watchlist_id=wl_foreign.id)
        feed_paused = _create_source(
            db,
            name="A-Paused",
            url="https://example.com/a-paused.xml",
            watchlist_id=wl_a.id,
            active=False,
        )
        db.update_source_scrape_meta(feed_paused, status="paused:404", active=0)
        _create_source(
            db,
            name="A-Disabled",
            url="https://example.com/a-disabled.xml",
            watchlist_id=wl_a.id,
            active=False,
        )
        db.delete_watchlist(wl_deleted.id)

        dynamic_scope = {"all_watchlist_sources": True}

        # Empty, deleted, null-watchlist, and disabled flag all resolve to empty.
        assert pipeline._select_sources_for_scope(db, dynamic_scope, watchlist_id=wl_empty.id) == []
        assert pipeline._select_sources_for_scope(db, dynamic_scope, watchlist_id=wl_deleted.id) == []
        assert pipeline._select_sources_for_scope(db, dynamic_scope, watchlist_id=None) == []
        assert pipeline._select_sources_for_scope(db, {"all_watchlist_sources": False}, watchlist_id=wl_a.id) == []
        assert db.sources_for_run([], [], [], watchlist_id=None) == []

        # Initial active selection excludes other watchlists, other owners, deleted, paused, and disabled feeds.
        assert [s.id for s in pipeline._select_sources_for_scope(db, dynamic_scope, watchlist_id=wl_a.id)] == [feed1]
        assert {
            s.id for s in pipeline._select_sources_for_scope(db, dynamic_scope, watchlist_id=wl_a.id, include_paused=True)
        } == {feed1, feed_paused}

        # Newly added feed is picked up immediately without changing scope JSON.
        feed_new = _create_source(db, name="A2", url="https://example.com/a2.xml", watchlist_id=wl_a.id)
        rows, override_ids = pipeline._resolve_job_sources(
            db, json.dumps(dynamic_scope), None, watchlist_id=wl_a.id
        )
        assert override_ids == []
        assert {s.id for s in rows} == {feed1, feed_paused, feed_new}

        # Explicit source IDs take priority (0) over dynamic watchlist sources (3) and deduplicate.
        combined = pipeline._select_sources_for_scope(
            db, {"sources": [feed2, feed1], "all_watchlist_sources": True}, watchlist_id=wl_a.id
        )
        assert [s.id for s in combined[:2]] == [feed2, feed1]
        assert {s.id for s in combined} == {feed2, feed1, feed_new}

        # run_watchlist_job threads job.watchlist_id into source resolution.
        job = db.create_job(
            name="Dynamic Run Job",
            description=None,
            scope_json=json.dumps(dynamic_scope),
            schedule_expr=None,
            schedule_timezone=None,
            active=True,
            max_concurrency=None,
            per_host_delay_ms=None,
            retry_policy_json="{}",
            output_prefs_json="{}",
            watchlist_id=wl_a.id,
        )
        fetched_urls: list[str] = []

        async def fake_fetch_rss(url: str, **_kwargs):
            fetched_urls.append(url)
            return {"items": [], "etag": None, "last_modified": None, "not_modified": False}

        monkeypatch.setattr(WatchlistsDatabase, "for_user", classmethod(lambda cls, _uid: db))
        monkeypatch.setattr(pipeline, "is_test_mode", lambda: False)
        monkeypatch.setattr(pipeline, "fetch_rss_feed_history", fake_fetch_rss)
        monkeypatch.setattr(pipeline, "fetch_rss_feed", fake_fetch_rss)
        result = asyncio.run(pipeline.run_watchlist_job(7, job.id))
        assert result["run_id"] is not None
        assert set(fetched_urls) == {"https://example.com/a1.xml", "https://example.com/a2.xml"}
    finally:
        backend.get_pool().close_all()


def test_create_job_rejects_all_watchlist_sources_without_watchlist_id(watchlist_client) -> None:
    client, _user_holder, _base_dir, _sched_db = watchlist_client

    wl = client.post("/api/v1/watchlists", json={"name": "Dynamic WL"}).json()
    wl_id = int(wl["id"])

    # Creating a dynamic job without watchlist_id fails with 422.
    bad_create = client.post(
        "/api/v1/watchlists/jobs",
        json={"name": "Missing WL", "scope": {"all_watchlist_sources": True}},
    )
    assert bad_create.status_code == 422, bad_create.text
    assert bad_create.json()["detail"] == "all_watchlist_sources_requires_watchlist_id"

    # Explicit False with no other selectors still fails scope_required.
    empty_false = client.post(
        "/api/v1/watchlists/jobs",
        json={"name": "False Flag", "scope": {"all_watchlist_sources": False}, "watchlist_id": wl_id},
    )
    assert empty_false.status_code == 422, empty_false.text

    # Add one feed, create dynamic job, verify preview sees it.
    s1 = client.post(
        "/api/v1/watchlists/sources",
        json={
            "name": "Feed 1",
            "url": "https://example.com/dyn1.xml",
            "source_type": "rss",
            "watchlist_id": wl_id,
        },
    )
    assert s1.status_code == 200, s1.text
    s1_id = int(s1.json()["id"])

    good_create = client.post(
        "/api/v1/watchlists/jobs",
        json={"name": "Dynamic Monitor", "scope": {"all_watchlist_sources": True}, "watchlist_id": wl_id},
    )
    assert good_create.status_code == 200, good_create.text
    created_job = good_create.json()
    assert created_job["scope"] == {"all_watchlist_sources": True}
    assert created_job["watchlist_id"] == wl_id

    # Preview reflects initial feed.
    prev1 = client.post(f"/api/v1/watchlists/jobs/{created_job['id']}/preview")
    assert prev1.status_code == 200, prev1.text
    assert {item["source_id"] for item in prev1.json()["items"]} == {s1_id}

    # Add a second feed later; preview picks it up without updating the job.
    s2 = client.post(
        "/api/v1/watchlists/sources",
        json={
            "name": "Feed 2",
            "url": "https://example.com/dyn2.xml",
            "source_type": "rss",
            "watchlist_id": wl_id,
        },
    )
    assert s2.status_code == 200, s2.text
    s2_id = int(s2.json()["id"])

    prev2 = client.post(f"/api/v1/watchlists/jobs/{created_job['id']}/preview")
    assert prev2.status_code == 200, prev2.text
    assert {item["source_id"] for item in prev2.json()["items"]} == {s1_id, s2_id}

    # Updating a dynamic job to clear watchlist_id fails with 422.
    bad_clear = client.patch(
        f"/api/v1/watchlists/jobs/{created_job['id']}",
        json={"watchlist_id": None},
    )
    assert bad_clear.status_code == 422, bad_clear.text
    assert bad_clear.json()["detail"] == "all_watchlist_sources_requires_watchlist_id"

    # Updating a legacy job with watchlist_id=NULL to all_watchlist_sources fails with 422.
    unscoped_job = client.post(
        "/api/v1/watchlists/jobs",
        json={"name": "Static Job", "scope": {"sources": [s1_id]}},
    )
    assert unscoped_job.status_code == 200, unscoped_job.text
    legacy_job_id = int(unscoped_job.json()["id"])
    wl_db = WatchlistsDatabase.for_user(777)
    wl_db.backend.execute(
        "UPDATE scrape_jobs SET watchlist_id = NULL WHERE id = ? AND user_id = ?",
        (legacy_job_id, wl_db.user_id),
    )
    assert wl_db.get_job(legacy_job_id).watchlist_id is None
    bad_update = client.patch(
        f"/api/v1/watchlists/jobs/{legacy_job_id}",
        json={"scope": {"all_watchlist_sources": True}},
    )
    assert bad_update.status_code == 422, bad_update.text
    assert bad_update.json()["detail"] == "all_watchlist_sources_requires_watchlist_id"


def test_apply_starter_list_creates_dynamic_scope_monitor(watchlist_client) -> None:
    client, _user_holder, _base_dir, _sched_db = watchlist_client

    response = client.post(
        "/api/v1/watchlists/starter-lists/world-news/apply",
        json={
            "watchlist_name": "Dynamic World News",
            "create_monitor": True,
            "schedule_preset": "daily",
            "timezone": "UTC",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["monitor_job"] is not None
    assert body["monitor_job"]["scope"] == {"all_watchlist_sources": True}
    assert body["monitor_job"]["watchlist_id"] == body["watchlist"]["id"]


def test_list_orphaned_scheduled_jobs_and_reconciler_attaches_schedule(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    base_dir = tmp_path / "orphan_user_dbs"
    base_dir.mkdir(parents=True, exist_ok=True)
    sched_path = tmp_path / "orphan_workflows_scheduler.db"
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", str(sched_path))
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "false")
    monkeypatch.setattr(workflows_scheduler, "_INSTANCE", None)

    owner_id = 777
    db = WatchlistsDatabase.for_user(owner_id)
    other_db = WatchlistsDatabase(user_id="888", backend=db.backend)

    orphan_none = db.create_job(
        name="Orphan None",
        description=None,
        scope_json=json.dumps({"tags": ["news"]}),
        schedule_expr="0 8 * * *",
        schedule_timezone="UTC",
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json="{}",
        output_prefs_json="{}",
    )
    orphan_blank = db.create_job(
        name="Orphan Blank",
        description=None,
        scope_json=json.dumps({"tags": ["news"]}),
        schedule_expr="0 9 * * *",
        schedule_timezone="America/New_York",
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json="{}",
        output_prefs_json="{}",
    )
    db.set_job_schedule_id(orphan_blank.id, "   ")

    linked = db.create_job(
        name="Already Linked",
        description=None,
        scope_json=json.dumps({"tags": ["news"]}),
        schedule_expr="0 10 * * *",
        schedule_timezone="UTC",
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json="{}",
        output_prefs_json="{}",
    )
    db.set_job_schedule_id(linked.id, "existing-sched-id")

    db.create_job(
        name="Inactive Orphan",
        description=None,
        scope_json=json.dumps({"tags": ["news"]}),
        schedule_expr="0 11 * * *",
        schedule_timezone="UTC",
        active=False,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json="{}",
        output_prefs_json="{}",
    )
    db.create_job(
        name="Manual Job",
        description=None,
        scope_json=json.dumps({"tags": ["news"]}),
        schedule_expr=None,
        schedule_timezone=None,
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json="{}",
        output_prefs_json="{}",
    )
    db.create_job(
        name="Blank Cron Job",
        description=None,
        scope_json=json.dumps({"tags": ["news"]}),
        schedule_expr="   ",
        schedule_timezone="UTC",
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json="{}",
        output_prefs_json="{}",
    )
    db.create_job(
        name="[System] Manual Source Refresh (Watchlist #1)",
        description=None,
        scope_json=json.dumps({"tags": ["news"]}),
        schedule_expr="0 12 * * *",
        schedule_timezone="UTC",
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json="{}",
        output_prefs_json="{}",
    )
    other_db.create_job(
        name="Foreign Orphan",
        description=None,
        scope_json=json.dumps({"tags": ["news"]}),
        schedule_expr="0 13 * * *",
        schedule_timezone="UTC",
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json="{}",
        output_prefs_json="{}",
    )

    assert [j.id for j in db.list_orphaned_scheduled_jobs()] == [orphan_none.id, orphan_blank.id]
    # Confirm user starts with NO workflows_scheduler.db before reconciliation.
    assert not sched_path.exists()

    scheduler = object.__new__(_WFRecurringScheduler)
    scheduler._db = WorkflowsSchedulerDB(user_id=owner_id)
    scheduler._db_cache = {}
    scheduler._sqlite_stores = {}
    scheduler._aps = SimpleNamespace(get_job=lambda _jid: None)
    scheduler._scan_lock = asyncio.Lock()
    scheduler._cron_heartbeat = 0.05

    observed_lock_state: list[bool] = []
    calls: list[tuple[int, str]] = []
    real_register = workflows_scheduler.register_watchlist_schedule

    def flaky_register(target_db, job, *, timezone, tenant_id=None, force=True, persist_only=False):
        observed_lock_state.append(scheduler._scan_lock.locked())
        assert persist_only is True
        calls.append((job.id, timezone))
        if job.id == orphan_none.id:
            raise ValueError("simulated bad cron")
        return real_register(
            target_db,
            job,
            timezone=timezone,
            tenant_id=tenant_id,
            force=force,
            persist_only=persist_only,
        )

    def _forbid_aps_mutation(*_args, **_kwargs):
        raise AssertionError("worker-thread orphan reconciliation must not touch APScheduler")

    monkeypatch.setattr(workflows_scheduler, "register_watchlist_schedule", flaky_register)
    monkeypatch.setattr(workflows_scheduler, "_INSTANCE", scheduler)
    scheduler._note_schedule_change = _forbid_aps_mutation
    scheduler._add_job = _forbid_aps_mutation
    scheduler._add_acp_job = _forbid_aps_mutation
    scheduler._may_submit_cron = AsyncMock(return_value=True)
    scheduler._recover_schedule_retirements = AsyncMock(return_value=True)
    scheduler._reconcile_schedules = AsyncMock()

    asyncio.run(scheduler._rescan_once())

    assert observed_lock_state == [False, False]
    assert calls == [
        (orphan_none.id, "UTC"),
        (orphan_blank.id, "America/New_York"),
    ]
    # First job failed with ValueError, second job still attached cleanly!
    assert db.get_job(orphan_none.id).wf_schedule_id is None
    reconciled = db.get_job(orphan_blank.id)
    assert reconciled.wf_schedule_id is not None
    assert reconciled.wf_schedule_id.strip() != ""
    assert reconciled.wf_schedule_id.strip() != "existing-sched-id"
    stored = scheduler._db.get_schedule(reconciled.wf_schedule_id)
    assert stored is not None
    assert stored.cron == "0 9 * * *"
    assert stored.timezone == "America/New_York"
    assert stored.tenant_id == "default"
    assert stored.managed_watchlist_job_id == orphan_blank.id
    # Reconciling again picks up the remaining orphan_none.
    monkeypatch.setattr(workflows_scheduler, "register_watchlist_schedule", real_register)
    asyncio.run(scheduler._recover_orphaned_watchlist_schedules())
    assert db.get_job(orphan_none.id).wf_schedule_id is not None

    # Non-leader skips orphan reconciliation completely.
    scheduler._may_submit_cron = AsyncMock(return_value=False)
    recover_orphan = AsyncMock()
    monkeypatch.setattr(scheduler, "_recover_orphaned_watchlist_schedules", recover_orphan)
    asyncio.run(scheduler._rescan_once())
    recover_orphan.assert_not_awaited()


def test_tenant_id_none_normalized_to_default(
    watchlist_client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, user_holder, _base_dir, _sched_db = watchlist_client
    captured_tenants: list[str | None] = []

    def capture_register(_db, _job, *, timezone, tenant_id=None, force=True):
        _ = (timezone, force)
        captured_tenants.append(tenant_id)

    monkeypatch.setattr(workflows_scheduler, "register_watchlist_schedule", capture_register)

    src = client.post(
        "/api/v1/watchlists/sources",
        json={"name": "Tenant Feed", "url": "https://example.com/tenant.xml", "source_type": "rss"},
    )
    assert src.status_code == 200, src.text
    src_id = int(src.json()["id"])

    # create_job -> _register_watchlist_job_schedule with tenant_id=None
    created = client.post(
        "/api/v1/watchlists/jobs",
        json={
            "name": "Tenant Monitor",
            "scope": {"sources": [src_id]},
            "schedule_expr": "0 8 * * *",
            "timezone": "UTC",
        },
    )
    assert created.status_code == 200, created.text
    job_id = int(created.json()["id"])

    # update_job with tenant_id=None
    updated = client.patch(
        f"/api/v1/watchlists/jobs/{job_id}",
        json={"schedule_expr": "0 9 * * *"},
    )
    assert updated.status_code == 200, updated.text

    # delete + restore_job with tenant_id=None
    deleted = client.delete(f"/api/v1/watchlists/jobs/{job_id}")
    assert deleted.status_code == 200, deleted.text
    restored = client.post(f"/api/v1/watchlists/jobs/{job_id}/restore")
    assert restored.status_code == 200, restored.text

    assert captured_tenants == ["default", "default", "default"]

    # Non-null tenant_id is preserved as-is.
    user_holder["user"] = user_holder["user"].model_copy(update={"tenant_id": "acme"})
    updated_acme = client.patch(
        f"/api/v1/watchlists/jobs/{job_id}",
        json={"schedule_expr": "0 10 * * *"},
    )
    assert updated_acme.status_code == 200, updated_acme.text
    assert captured_tenants[-1] == "acme"
