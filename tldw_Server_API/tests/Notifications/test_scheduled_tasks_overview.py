"""Owner-scoped scheduled-task overviews and nonblocking ASGI reads."""

import asyncio
import sqlite3
import threading
from unittest.mock import Mock

import pytest
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.endpoints.scheduled_tasks_control_plane import router
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.Scheduled_Tasks_DB import ScheduledTasksDatabase
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.services.scheduled_tasks_control_plane_service import ScheduledTasksControlPlaneService
from tldw_Server_API.tests.Notifications.test_reminders_api import reminders_app as reminders_app
from tldw_Server_API.tests.Notifications.test_scheduled_task_automation_db import _create_definition

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
OWNER = 880
ROOT = "/api/v1/scheduled-tasks"


@pytest.fixture
def stores(request, monkeypatch, tmp_path):
    """Exercise real constructors against shared content and SQLite automation storage."""
    if getattr(request, "param", "sqlite") == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    else:
        backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "tasks.db")))
    try:
        path = tmp_path / "automation.db"
        monkeypatch.setattr(
            CollectionsDatabase, "for_user", staticmethod(lambda user_id: CollectionsDatabase(user_id, backend))
        )
        monkeypatch.setattr(
            WatchlistsDatabase, "for_user", staticmethod(lambda user_id: WatchlistsDatabase(user_id, backend))
        )
        monkeypatch.setattr(
            ScheduledTasksDatabase, "for_user", staticmethod(lambda user_id: ScheduledTasksDatabase(path))
        )
        service = ScheduledTasksControlPlaneService()
        yield service._collections_db(OWNER), service._watchlists_db(OWNER), service._scheduled_tasks_db(OWNER)
    finally:
        backend.get_pool().close_all()


@pytest.fixture
async def client(reminders_app):
    reminders_app.include_router(router, prefix="/api/v1")

    @reminders_app.get("/ready")
    async def ready():
        return {"ready": True}

    async with AsyncClient(transport=ASGITransport(app=reminders_app), base_url="http://test") as http:
        yield http


def _populate(stores, count=1):
    reminders, watchlists, definitions = stores
    reminder = reminders.create_reminder_task(
        title="Review", body="Notes", schedule_kind="one_time", run_at="2099-01-01T00:00:00Z", cron=None, timezone="UTC"
    )
    with watchlists.transaction() as conn:
        watchlists.backend.execute_many(
            """INSERT INTO scrape_jobs (user_id, name, created_at, updated_at)
               VALUES (?, ?, '2026-01-01', '2026-01-01')""",
            [(str(OWNER), f"job-{i}") for i in range(count)] + [(str(OWNER + 1), "foreign")],
            connection=conn,
        )
    rows = definitions.write_transaction(
        lambda tx: [_create_definition(tx, owner_id=OWNER, name=f"automation-{i}") for i in range(count)]
    )
    return reminder, rows


@pytest.mark.parametrize("stores", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
async def test_overview_reaches_every_owner_task_with_bounded_reads(stores, client, monkeypatch):
    empty = await client.get(ROOT)
    assert empty.json() == {"items": [], "total": 0, "partial": False, "errors": []}  # nosec B101
    reminder, rows = _populate(stores, 501)
    foreign = _create_definition(stores[2], owner_id=OWNER + 1)
    pages = []
    for cls, method in ((WatchlistsDatabase, "list_jobs"), (ScheduledTasksDatabase, "list_definitions")):
        original = getattr(cls, method)

        def observed(self, *args, read=original, name=method, **kwargs):
            pages.append((name, kwargs["offset"], kwargs["limit"]))
            return read(self, *args, **kwargs)

        monkeypatch.setattr(cls, method, observed)
    result = await client.get(ROOT)
    assert result.status_code == 200  # nosec B101
    body = result.json()
    assert body["total"] == len(body["items"]) == 1003  # nosec B101
    assert body["partial"] is False and body["errors"] == []  # nosec B101
    assert body["items"][0]["id"] == f"reminder_task:{reminder}"  # nosec B101
    assert [task["title"] for task in body["items"][1:502]] == [f"job-{i}" for i in reversed(range(501))]  # nosec B101
    expected = sorted(rows, key=lambda row: (row.updated_at, row.id), reverse=True)
    assert [task["id"] for task in body["items"][502:]] == [f"automation_definition:{row.id}" for row in expected]  # nosec B101
    assert all(0 < limit <= 500 for _, _, limit in pages)  # nosec B101
    for method in ("list_jobs", "list_definitions"):
        assert [offset for name, offset, _ in pages if name == method] == [0, 500]  # nosec B101
    missing = await client.get(f"{ROOT}/automation_definition:{foreign.id}")
    assert missing.status_code == 404 and missing.json()["detail"] == "scheduled_task_not_found"  # nosec B101


@pytest.mark.parametrize("last_page", ["empty", "repeated", "changed_total", "increased_total"])
async def test_incomplete_provider_is_distinct_from_failed_provider(stores, client, monkeypatch, last_page):
    _, definitions = _populate(stores, 2)
    newest = max(definitions, key=lambda row: (row.updated_at, row.id))
    read_jobs = WatchlistsDatabase.list_jobs
    read_definitions = ScheduledTasksDatabase.list_definitions
    job_offsets = []
    definition_offsets = []

    # Return one real row per page, then inject only the second-page faults.
    def interrupted_jobs(self, *, q, limit, offset):
        job_offsets.append(offset)
        if offset and last_page == "increased_total":
            rows, total = read_jobs(self, q=q, limit=limit, offset=offset)
            assert len(rows) == 1
            return rows, total + 1
        if offset and last_page != "repeated":
            return [], 1 if last_page == "changed_total" else 2
        return read_jobs(self, q=q, limit=min(limit, 1), offset=0)

    def interrupted_definitions(self, *, owner_id, limit, offset):
        definition_offsets.append(offset)
        if offset:
            raise sqlite3.OperationalError("private database path")
        return read_definitions(self, owner_id=owner_id, limit=min(limit, 1), offset=offset)

    monkeypatch.setattr(WatchlistsDatabase, "list_jobs", interrupted_jobs)
    monkeypatch.setattr(ScheduledTasksDatabase, "list_definitions", interrupted_definitions)
    response = await client.get(ROOT)
    body = response.json()
    assert body["partial"] and body["errors"] == ["watchlist_jobs_truncated", "automation_definitions_unavailable"]  # nosec B101
    assert body["total"] == 3  # nosec B101
    assert [task["title"] for task in body["items"]] == ["Review", "job-1", newest.name]
    assert body["items"][2]["id"] == f"automation_definition:{newest.id}"
    assert job_offsets == definition_offsets == [0, 1]


async def test_backend_read_failure_preserves_other_sources(stores, client, monkeypatch):
    _populate(stores)
    monkeypatch.setattr(CollectionsDatabase, "list_reminder_tasks", Mock(side_effect=DatabaseError("offline")))
    body = (await client.get(ROOT)).json()
    assert body["errors"] == ["reminder_tasks_unavailable"] and body["partial"]  # nosec B101
    assert body["total"] == 2 and [task["title"] for task in body["items"]] == ["job-0", "automation-0"]  # nosec B101


@pytest.mark.parametrize("detail", [False, True])
@pytest.mark.parametrize(
    ("source", "factory", "normalizer", "list_method", "get_method"),
    [
        (CollectionsDatabase, "_collections_db", "_normalize_reminder", "list_reminder_tasks", "get_reminder_task"),
        (WatchlistsDatabase, "_watchlists_db", "_normalize_watchlist_job", "list_jobs", "get_job"),
        (
            ScheduledTasksDatabase,
            "_scheduled_tasks_db",
            "_normalize_automation_definition",
            "list_definitions",
            "get_definition",
        ),
    ],
)
async def test_delayed_sqlite_read_does_not_block_asgi(
    stores, client, monkeypatch, detail, source, factory, normalizer, list_method, get_method
):
    reminder, definitions = _populate(stores)
    job = stores[1].list_jobs(None, 1, 0)[0][0]
    identity = {
        CollectionsDatabase: f"reminder_task:{reminder}",
        WatchlistsDatabase: f"watchlist_job:{job.id}",
        ScheduledTasksDatabase: f"automation_definition:{definitions[0].id}",
    }[source]
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    released_by_request = []
    threads = []
    service = ScheduledTasksControlPlaneService
    for name in (factory, normalizer):
        target = getattr(service, name)

        def observed(*args, original=target, **kwargs):
            threads.append(threading.get_ident())
            return original(*args, **kwargs)

        monkeypatch.setattr(service, name, staticmethod(observed))
    method = get_method if detail else list_method
    read = getattr(source, method)

    def delayed(self, *args, **kwargs):
        threads.append(threading.get_ident())
        loop.call_soon_threadsafe(started.set)
        released_by_request.append(release.wait(timeout=3))
        return read(self, *args, **kwargs)

    monkeypatch.setattr(source, method, delayed)
    pending = asyncio.create_task(client.get(f"{ROOT}/{identity}" if detail else ROOT))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        ready = await client.get("/ready")
        progressed = ready.status_code == 200 and not pending.done()
    finally:
        release.set()
    response = await pending
    assert progressed and released_by_request == [True]  # nosec B101
    assert threading.get_ident() not in threads and len(set(threads)) == 1  # nosec B101
    assert response.status_code == 200  # nosec B101
    if detail:
        assert response.json()["id"] == identity  # nosec B101
    else:
        assert response.json()["total"] == 3  # nosec B101


async def test_short_pages_progress_and_incomplete_automation_is_reported(stores, client, monkeypatch):
    """A provider can return fewer rows than requested and still reach its total."""
    _populate(stores, 3)
    jobs = stores[1].list_jobs(None, 3, 0)[0]
    definitions = stores[2].list_definitions(OWNER)[0]
    read_jobs = WatchlistsDatabase.list_jobs
    job_pages = []

    def short_jobs(self, *, q, limit, offset):
        rows, total = read_jobs(self, q=q, limit=1 if offset == 0 else limit, offset=offset)
        job_pages.append((offset, len(rows)))
        return rows, total

    monkeypatch.setattr(WatchlistsDatabase, "list_jobs", short_jobs)
    monkeypatch.setattr(ScheduledTasksDatabase, "list_definitions", Mock(side_effect=[(definitions[:1], 3), ([], 3)]))
    body = (await client.get(ROOT)).json()
    assert body["partial"] and body["errors"] == ["automation_definitions_truncated"]  # nosec B101
    assert body["total"] == 5  # nosec B101
    assert job_pages == [(0, 1), (1, 2)]
    assert body["items"][-1]["id"] == f"automation_definition:{definitions[0].id}"
    assert [row["title"] for row in body["items"][1:4]] == [job.name for job in jobs]  # nosec B101
