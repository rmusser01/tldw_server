"""Watchlists schema initialization and source publication on both content backends."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import Depends, FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.API_Deps.Watchlists_DB_Deps import (
    get_request_user,
    get_watchlists_db_for_user,
    try_get_watchlists_db_for_user,
)
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseBackend, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import (
    DatabaseBackendFactory,
    reset_managed_sqlite_backends,
)
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase


@pytest.fixture(params=["sqlite", "postgres"])
def backend(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[DatabaseBackend]:
    config = (
        request.getfixturevalue("pg_database_config")
        if request.param == "postgres"
        else DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "watchlists.db"))
    )
    store = DatabaseBackendFactory.create_backend(config)
    try:
        yield store
    finally:
        if request.param == "sqlite":
            reset_managed_sqlite_backends(backends=[store])
        else:
            store.get_pool().close_all()


@pytest.mark.asyncio
async def test_http_cold_setup_off_loop_and_warm_requests_skip_schema(backend, monkeypatch):
    app = FastAPI()
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=1)

    @app.get("/")
    async def probe(db=Depends(get_watchlists_db_for_user)):
        assert db.list_tags(None, 1, 0) == ([], 0)
        return db.user_id

    monkeypatch.setattr(
        WatchlistsDatabase,
        "_resolve_backend",
        lambda self: (backend, self._backend_target_key(backend), backend.backend_type == BackendType.POSTGRESQL),
    )
    installs = []
    queries = []
    create_tables, execute, table_info = backend.create_tables, backend.execute, backend.get_table_info

    def trace_install(*args, **kwargs):
        installs.append(threading.get_ident())
        return create_tables(*args, **kwargs)

    def trace_query(query, *args, **kwargs):
        queries.append(query.strip().lower())
        return execute(query, *args, **kwargs)

    def trace_info(*args, **kwargs):
        queries.append("table_info")
        return table_info(*args, **kwargs)

    monkeypatch.setattr(backend, "create_tables", trace_install)
    monkeypatch.setattr(backend, "execute", trace_query)
    monkeypatch.setattr(backend, "get_table_info", trace_info)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/")).json() == "1"
        queries.clear()
        for _ in range(2):
            assert (await client.get("/")).json() == "1"
    assert len(installs) == 1
    assert threading.get_ident() not in installs
    for query in queries:
        assert not any(
            word in query
            for word in (
                "create ",
                "alter ",
                "pragma",
                "table_info",
                "sqlite_master",
                "pg_indexes",
                "information_schema",
            )
        )


def test_concurrent_first_use_migrates_only_once(backend, monkeypatch):
    barrier = threading.Barrier(3)
    installs = []
    create_tables = backend.create_tables

    def trace_install(*args, **kwargs):
        installs.append(threading.get_ident())
        return create_tables(*args, **kwargs)

    monkeypatch.setattr(backend, "create_tables", trace_install)

    def open_store(owner):
        barrier.wait(timeout=5)
        return WatchlistsDatabase(owner, backend).list_tags(None, 1, 0)

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(open_store, range(3))) == [([], 0)] * 3
    assert len(installs) == 1


@pytest.mark.parametrize(
    "missing",
    [
        "ALTER TABLE scrape_jobs DROP COLUMN collections_feed_binding_json",
        "ALTER TABLE scraped_items DROP COLUMN queued_for_briefing",
        "DROP TABLE watchlist_schedule_retirements",
    ],
)
def test_warm_sqlite_rechecks_schedule_storage_before_reuse(tmp_path, missing):
    config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "watchlists.db"))
    backend = DatabaseBackendFactory.create_backend(config)
    try:
        WatchlistsDatabase(1, backend)
        backend.execute(missing)
        WatchlistsDatabase(1, backend)
        backend.execute("SELECT collections_feed_binding_json FROM scrape_jobs LIMIT 0")
        backend.execute("SELECT queued_for_briefing FROM scraped_items LIMIT 0")
        assert backend.table_exists("watchlist_schedule_retirements")
    finally:
        reset_managed_sqlite_backends(backends=[backend])


def test_replaced_and_deleted_external_sqlite_store_is_installed_again(tmp_path):
    path = tmp_path / "external.db"
    config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path), sqlite_wal_mode=False)

    def provision():
        store = DatabaseBackendFactory.create_backend(config)
        db = WatchlistsDatabase(1, store)
        assert db.get_source_by_url("https://example.org/feed") is None
        db.create_source(name="first", url="https://example.org/feed", source_type="rss")

    provision()
    replacement = tmp_path / "replacement.db"
    replacement.touch()
    replacement.replace(path)
    provision()
    path.unlink()
    provision()
    reset_managed_sqlite_backends(sqlite_targets=[str(path)])


@pytest.mark.asyncio
async def test_legacy_upgrade_failure_is_reported_and_retried(backend, monkeypatch):
    WatchlistsDatabase(1, backend)
    backend.execute("ALTER TABLE sources DROP COLUMN last_success_at")
    from tldw_Server_API.app.core.DB_Management import schema_once

    schema_once.reset("watchlists")
    monkeypatch.setattr(WatchlistsDatabase, "_schema_init_keys", set())
    monkeypatch.setattr(WatchlistsDatabase, "_resolve_backend", lambda self: (backend, "legacy", False))
    execute = backend.execute

    def fail_upgrade(query, *args, **kwargs):
        if "ADD COLUMN" in query and "last_success_at" in query:
            raise RuntimeError("upgrade interrupted")
        return execute(query, *args, **kwargs)

    user = SimpleNamespace(id=1)
    with monkeypatch.context() as patch:
        patch.setattr(backend, "execute", fail_upgrade)
        with pytest.raises(HTTPException) as failure:
            await get_watchlists_db_for_user(user)
        assert failure.value.status_code == 500
        assert await try_get_watchlists_db_for_user(user) is None
    db = await get_watchlists_db_for_user(user)
    assert db.get_source_by_url("https://example.org/feed") is None


@pytest.mark.parametrize("table", ["source_tags", "source_groups", "watchlist_sources"])
def test_failed_source_creation_leaves_no_row_or_new_tag(backend, monkeypatch, table):
    db = WatchlistsDatabase(1, backend)
    scope = db.create_watchlist(name="scope")
    group = db.create_group("new", None, None)
    url = "https://example.org/feed"
    _fail_insert(monkeypatch, backend, table)
    with pytest.raises(RuntimeError, match="interrupted"):
        db.create_source(
            name="new", url=url, source_type="rss", tags=["new"], group_ids=[group.id], watchlist_id=scope.id
        )
    assert db.get_source_by_url(url) is None
    assert db.list_tags(None, 10, 0) == ([], 0)


def _fail_insert(monkeypatch, backend, table):
    execute = backend.execute

    def fail(query, *args, **kwargs):
        if query.strip().startswith(f"INSERT INTO {table}"):
            raise RuntimeError("association interrupted")
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(backend, "execute", fail)


def test_failed_edit_rolls_back_fields_tags_groups_and_replay_attachment(backend, monkeypatch):
    db = WatchlistsDatabase(1, backend)
    first, second = db.create_watchlist(name="first"), db.create_watchlist(name="second")
    old, new = db.create_group("old", None, None), db.create_group("new", None, None)
    original = db.create_source(
        name="old",
        url="https://example.org/feed",
        source_type="rss",
        tags=["old"],
        group_ids=[old.id],
        watchlist_id=first.id,
    )
    _fail_insert(monkeypatch, backend, "source_groups")
    patch = {"name": "new", "tags": ["new"], "group_ids": [new.id]}
    with pytest.raises(RuntimeError, match="interrupted"):
        db.update_source(original.id, patch)
    with pytest.raises(RuntimeError, match="interrupted"):
        db.create_source(**patch, url=original.url, source_type="rss", watchlist_id=second.id)
    with pytest.raises(RuntimeError, match="interrupted"):
        db.set_source_groups(original.id, [new.id])
    saved = db.get_source(original.id)
    assert (saved.name, saved.tags, db.get_source_group_ids(saved.id)) == ("old", ["old"], [old.id])
    assert db.list_source_watchlist_ids(saved.id) == [first.id]
    assert db.list_tags("new", 10, 0) == ([], 0)


def test_partial_patch_empty_sets_and_replay_keep_owner_scope(backend):
    db, other = WatchlistsDatabase(1, backend), WatchlistsDatabase(2, backend)
    first, second = db.create_watchlist(name="first"), db.create_watchlist(name="second")
    group, foreign = db.create_group("local", None, None), other.create_group("foreign", None, None)
    fields = {"name": "feed", "url": "https://example.org/feed", "source_type": "rss"}
    row = db.create_source(**fields, tags=["old"], group_ids=[group.id], watchlist_id=first.id)
    with pytest.raises(KeyError):
        db.create_source(**fields, watchlist_id=other.create_watchlist(name="private").id, tags=["bad"])
    with pytest.raises(ValueError, match="group_not_found"):
        db.update_source(row.id, {"name": "bad", "group_ids": [foreign.id]})
    replay = db.create_source(**fields, watchlist_id=second.id)
    assert replay.id == row.id and not replay.was_created and replay.was_attached
    assert (replay.name, replay.tags) == ("feed", ["old"])
    assert db.update_source(row.id, {"tags": []}).tags == []
    assert db.get_source_group_ids(row.id) == [group.id]
    edited = db.update_source(row.id, {"tags": ["news", "News"], "name": "edited", "group_ids": []})
    assert (edited.name, edited.tags) == ("edited", ["news"])
    assert db.get_source_group_ids(row.id) == []
    assert db.list_source_watchlist_ids(row.id) == [first.id, second.id]


@pytest.mark.asyncio
async def test_mcp_source_edit_and_replay_roll_back_when_attachment_fails(backend, monkeypatch):
    from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
    from tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module import WatchlistsModule
    from tldw_Server_API.app.core.Watchlists.source_validation import create_or_attach_source_non_clobbering

    db = WatchlistsDatabase(1, backend)
    first, second = db.create_watchlist(name="first"), db.create_watchlist(name="second")
    fields = {"name": "original", "url": "https://example.org/feed", "source_type": "rss"}
    row = db.create_source(**fields, watchlist_id=first.id, tags=["old"])
    module = WatchlistsModule(ModuleConfig(name="watchlists"))
    monkeypatch.setattr(module, "_open_db", lambda context: (db, False))
    _fail_insert(monkeypatch, backend, "watchlist_sources")
    with pytest.raises(RuntimeError, match="interrupted"):
        await module._update_source(
            {"source_id": row.id, "name": "bad", "tags": ["new"], "watchlist_id": second.id},
            SimpleNamespace(user_id=1),
        )
    with pytest.raises(RuntimeError, match="interrupted"):
        create_or_attach_source_non_clobbering(db, **fields, watchlist_id=second.id, tags=["new"])
    saved = db.get_source(row.id)
    assert (saved.name, saved.tags, db.list_source_watchlist_ids(row.id)) == ("original", ["old"], [first.id])


@pytest.mark.asyncio
async def test_http_source_replay_replaces_only_explicit_sets_and_patch_failure_surfaces(backend, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import watchlists

    db = WatchlistsDatabase(1, backend)
    user = SimpleNamespace(id=1)
    group = db.create_group("original", None, None)
    fields = {"name": "original", "url": "https://example.org/feed", "source_type": "site"}
    saved = db.create_source(**fields, tags=["old"], group_ids=[group.id])
    monkeypatch.setattr(watchlists, "record_watchlist_source_created", lambda **kwargs: None)
    monkeypatch.setattr(watchlists, "record_watchlist_source_updated", lambda **kwargs: None)
    replay = await watchlists.create_source(watchlists.SourceCreateRequest(**fields, tags=[]), user, db)
    assert replay.id == saved.id and replay.tags == [] and replay.group_ids == [group.id]
    _fail_insert(monkeypatch, backend, "source_tags")
    with pytest.raises(HTTPException) as failure:
        await watchlists.update_source(
            saved.id, watchlists.SourceUpdateRequest(name="bad", tags=["new"], group_ids=[]), user, db
        )
    assert failure.value.status_code >= 400
    assert db.get_source(saved.id).name == "original"
    assert db.get_source_group_ids(saved.id) == [group.id]


def test_failed_first_source_does_not_create_default_watchlist(backend, monkeypatch):
    db = WatchlistsDatabase(1, backend)
    _fail_insert(monkeypatch, backend, "source_tags")
    with pytest.raises(RuntimeError, match="interrupted"):
        db.create_source(name="new", url="https://example.org/feed", source_type="rss", tags=["new"])
    assert db.list_watchlists(status=None, limit=10, offset=0) == ([], 0)


@pytest.mark.asyncio
async def test_collections_feed_tag_failure_rolls_back_source_fields(backend, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import collections_feeds

    db = WatchlistsDatabase(1, backend)
    saved = db.create_source(
        name="old",
        url="https://example.org/feed",
        source_type="rss",
        settings_json='{"collections_origin":"feed"}',
        tags=["original"],
    )
    _fail_insert(monkeypatch, backend, "source_tags")
    with pytest.raises(HTTPException) as failure:
        await collections_feeds.update_feed_subscription(
            saved.id,
            collections_feeds.CollectionsFeedUpdateRequest(name="bad", tags=["new"]),
            SimpleNamespace(id=1),
            db,
        )
    assert failure.value.detail == "feed_update_failed"
    actual = db.get_source(saved.id)
    assert (actual.name, actual.tags, actual.settings_json) == ("old", ["original"], saved.settings_json)


def test_combined_feed_edit_rolls_back_job_and_source_on_tag_failure(backend, monkeypatch):
    db = WatchlistsDatabase(1, backend)
    source = db.create_source(name="original", url="https://example.org/feed", source_type="rss", tags=["old"])
    job = db.create_job(
        name="monitor",
        description=None,
        scope_json=None,
        schedule_expr="0 * * * *",
        schedule_timezone="UTC",
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json=None,
        output_prefs_json=None,
        collections_feed=source,
    )
    _fail_insert(monkeypatch, backend, "source_tags")
    with pytest.raises(RuntimeError, match="association interrupted"):
        db.update_feed_and_job(
            source.id,
            {"name": "changed"},
            tags=["new"],
            expected_job=job,
            job_patch={"schedule_expr": "0 9 * * *"},
            expected_source=source,
        )
    saved = db.get_source(source.id)
    assert (saved.name, saved.tags) == ("original", ["old"])
    assert db.get_job(job.id) == job


@pytest.mark.asyncio
@pytest.mark.parametrize("replay", [False, True], ids=["link-failure", "job-failure-on-replay"])
async def test_feed_creation_rolls_back_source_membership_and_job(backend, monkeypatch, replay):
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.api.v1.endpoints import collections_feeds

    db = WatchlistsDatabase(1, backend)
    url = "https://example.org/news.xml"
    monkeypatch.setattr(collections_feeds, "feed_validation_error", AsyncMock(return_value=None))
    monkeypatch.setattr(collections_feeds, "_register_schedule", lambda *args, **kwargs: None)
    monkeypatch.setattr(collections_feeds._Personalization, "record_watchlist_source_created", lambda **kwargs: None)
    if replay:
        scope = db.create_watchlist(name="original")
        original = db.create_source(name="existing", url=url, source_type="rss", tags=["keep"], watchlist_id=scope.id)
        _fail_insert(monkeypatch, backend, "scrape_jobs")
    else:

        def fail_link(*args, **kwargs):
            raise RuntimeError("link interrupted")

        monkeypatch.setattr(db, "update_source", fail_link)

    with pytest.raises(HTTPException) as failure:
        await collections_feeds.create_feed_subscription(
            collections_feeds.CollectionsFeedCreateRequest(url=url, active=False, tags=["new"]),
            current_user=SimpleNamespace(id=1),
            db=db,
        )
    assert failure.value.detail == "feed_create_failed"
    if replay:
        saved = db.get_source(original.id)
        assert (saved.name, saved.tags, db.list_source_watchlist_ids(saved.id)) == ("existing", ["keep"], [scope.id])
    else:
        assert db.get_source_by_url(url) is None
    assert db.list_jobs(None, 10, 0) == ([], 0)
    assert db.list_tags("new", 10, 0) == ([], 0)
    assert db.list_watchlists(status=None, limit=10, offset=0)[1] == int(replay)
