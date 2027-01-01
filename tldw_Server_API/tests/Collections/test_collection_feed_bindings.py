"""Collection feed writes and page reads on file SQLite and fixture PostgreSQL."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock

import pytest
from fastapi import BackgroundTasks, HTTPException

from tldw_Server_API.app.api.v1.endpoints import collections_feeds as feeds
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

pytestmark = pytest.mark.integration
USER = SimpleNamespace(id=7)


@pytest.fixture(params=["sqlite", "postgres"])
def db(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[WatchlistsDatabase]:
    """Give each case its own Watchlists backend."""
    if request.param == "sqlite":
        backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "feeds.db")))
    else:
        from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend

        backend = PostgreSQLBackend(request.getfixturevalue("pg_database_config"))
    try:
        yield WatchlistsDatabase(USER.id, backend=backend)
    finally:
        backend.get_pool().close_all()


@pytest.fixture
def register_schedule(monkeypatch):
    schedule = Mock()
    monkeypatch.setattr("tldw_Server_API.app.services.workflows_scheduler.register_watchlist_schedule", schedule)
    return schedule


@pytest.mark.asyncio
async def test_binding_failure_rolls_back_and_retry_commits_once(db, monkeypatch, register_schedule):
    """Even a failure after the binding write must undo the source, job and tags."""
    events = []

    def capture_activity(**event):
        events.append(event)

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Personalization.companion_activity.record_companion_activity", capture_activity
    )
    background = BackgroundTasks()
    request = feeds.CollectionsFeedCreateRequest(url="https://example.org/news.xml", tags=["News"])
    update = db.update_source

    def fail_after_write(*args, **kwargs):
        update(*args, **kwargs)
        raise RuntimeError("binding failed")

    with monkeypatch.context() as patch:
        patch.setattr(db, "update_source", fail_after_write)
        with pytest.raises(HTTPException) as failed:
            await feeds.create_feed_subscription(request, background, USER, db)
        assert failed.value.detail == "feed_create_failed"  # nosec B101
    fresh = WatchlistsDatabase(USER.id, backend=db.backend)
    assert fresh.list_sources(None, None, 10, 0)[1] == 0  # nosec B101
    assert fresh.list_jobs(None, 10, 0)[1] == 0  # nosec B101
    assert fresh.list_tags(None, 10, 0)[1] == 0  # nosec B101
    register_schedule.assert_not_called()
    assert events == []
    assert not background.tasks  # nosec B101

    created = await feeds.create_feed_subscription(request, background, USER, fresh)
    retry = await feeds.create_feed_subscription(request, background, USER, fresh)
    assert (retry.id, retry.job_id) == (created.id, created.job_id)  # nosec B101
    register_schedule.assert_called_once()
    assert [event["event_type"] for event in events] == ["watchlist_source_created"]
    assert events[0]["tags"] == ["News"]
    assert len(background.tasks) == 1  # nosec B101
    other = WatchlistsDatabase(USER.id, backend=db.backend)
    assert other.list_jobs(None, 10, 0)[1] == other.list_sources(None, None, 10, 0)[1] == 1  # nosec B101
    loaded = await feeds.get_feed_subscription(created.id, USER, other)
    assert loaded.tags == ["News"] and loaded.job_id == created.job_id  # nosec B101
    assert loaded.schedule_expr == "0 * * * *"  # nosec B101
    job = other.get_job(created.job_id)
    assert json.loads(job.scope_json) == {"sources": [created.id]}  # nosec B101
    assert json.loads(job.output_prefs_json)["collections_schedule"]["mode"] == "hourly_then_daily"  # nosec B101
    register_schedule.reset_mock()
    updated = await feeds.update_feed_subscription(
        created.id, feeds.CollectionsFeedUpdateRequest(active=False, settings={"custom": 1}), USER, other
    )
    assert updated.job_id == loaded.job_id and not updated.job_active  # nosec B101
    register_schedule.assert_called_once_with(other, ANY, tenant_id=ANY, timezone=ANY, force=True)
    assert [event["event_type"] for event in events] == ["watchlist_source_created", "watchlist_source_updated"]
    assert "active" in events[1]["metadata"]["changed_fields"]
    await feeds.delete_feed_subscription(created.id, USER, other)
    assert len(events) == 3 and events[-1]["event_type"] == "watchlist_source_deleted"
    assert events[-1]["metadata"]["hard_delete"] is True
    assert all(
        (event["source_id"], event["user_id"], event["surface"]) == (str(created.id), USER.id, "api.collections")
        for event in events
    )
    with pytest.raises(KeyError):
        db.get_job(created.job_id)
    with pytest.raises(KeyError):
        db.get_source(created.id)


@pytest.mark.asyncio
async def test_duplicate_url_leaves_regular_watchlist_source_untouched(db, register_schedule):
    """A regular RSS source has no subscription to return or replace."""
    original = db.create_source(
        name="Regular",
        url="https://example.org/shared.xml",
        source_type="rss",
        tags=["Original"],
        settings_json='{"custom": true}',
    )
    payload = feeds.CollectionsFeedCreateRequest(url=original.url, tags=["Replacement"])
    with pytest.raises(HTTPException) as failure:
        await feeds.create_feed_subscription(payload, BackgroundTasks(), USER, db)
    assert failure.value.status_code == 409  # nosec B101
    unchanged = db.get_source(original.id)
    assert unchanged.settings_json == original.settings_json and unchanged.tags == original.tags  # nosec B101
    assert db.list_jobs(None, 10, 0)[1] == 0  # nosec B101
    register_schedule.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("register_schedule")
async def test_disabled_subscription_does_not_start_a_first_run(db, monkeypatch):
    """Explicit schedules survive while inactive subscriptions stay idle."""
    monkeypatch.setattr("tldw_Server_API.app.core.Personalization.record_watchlist_source_created", Mock())
    background = BackgroundTasks()
    payload = feeds.CollectionsFeedCreateRequest(
        url="https://example.org/inactive.xml", active=False, schedule_expr="0 5 * * *"
    )
    result = await feeds.create_feed_subscription(payload, background, USER, db)
    assert result.schedule_expr == "0 5 * * *" and not result.job_active  # nosec B101
    assert not background.tasks  # nosec B101


@pytest.mark.asyncio
async def test_feed_filter_and_hydration_are_bounded_to_page(db, monkeypatch):
    """Check mixed historical settings, missing jobs, ordering and query count."""
    job_options = {
        "name": "Feed",
        "description": None,
        "schedule_expr": "0 1 * * *",
        "schedule_timezone": "UTC",
        "active": True,
        "max_concurrency": None,
        "per_host_delay_ms": None,
        "retry_policy_json": None,
        "output_prefs_json": json.dumps({"collections_schedule": {"promoted": True, "promoted_at": "2026"}}),
    }
    job = db.create_job(scope_json=None, **job_options)
    variants = [
        json.dumps({"collections_origin": "feed", "collections_feed_job_id": job.id}),
        json.dumps({"collections": {"origin": "feed", "job_id": str(job.id)}}),
        json.dumps({"collections_origin": "other", "collections": {"origin": "feed"}, "collections_job_id": job.id}),
        json.dumps({"collections_origin": "feed", "collections_feed_job_id": 999999}),
        '{"collections_origin":"feed"',
        '["feed"]',
        '{"collections_origin":"feed-extra"}',
        '{"other":{"collections_origin":"feed"}}',
        None,
    ]
    records = [
        ("7", f"item-{i}", f"https://example.org/{i}", "rss", variants[i % len(variants)], "2026", "2026")
        for i in range(10_000)
    ]
    records.append(("8", "foreign", "https://example.org/other", "rss", variants[0], "2027", "2027"))
    with db.transaction() as conn:
        db.backend.execute_many(
            "INSERT INTO sources (user_id,name,url,source_type,settings_json,created_at,updated_at) VALUES (?,?,?,?,?,?,?)",
            records,
            connection=conn,
        )
    expected = [i for i in reversed(range(10_000)) if i % len(variants) < 4]
    source = db.get_source_by_url(f"https://example.org/{expected[0]}")
    linked = db.create_job(collections_feed=source, scope_json=json.dumps({"sources": [source.id]}), **job_options)
    settings = {"collections_origin": "feed", "collections_feed_job_id": linked.id}
    db.update_source(source.id, {"settings_json": json.dumps(settings)})
    db.set_source_tags(source.id, ["Daily"])
    # A saved job ID alone cannot establish ownership of a different feed.
    for marker in (0, 3):
        index = next(i for i in expected[1:] if i % len(variants) == marker)
        stale = feeds.CollectionsFeedCreateRequest(url=f"https://example.org/{index}")
        with pytest.raises(HTTPException) as conflict:
            await feeds.create_feed_subscription(stale, BackgroundTasks(), USER, db)
        assert conflict.value.status_code == 409  # nosec B101
    execute = db.backend.execute
    queries = []
    parse = Mock(wraps=feeds._parse_settings)

    def observed(query, *args, **kwargs):
        result = execute(query, *args, **kwargs)
        queries.append((query, len(result.rows)))
        return result

    monkeypatch.setattr(db.backend, "execute", observed)
    monkeypatch.setattr(feeds, "_parse_settings", parse)
    for page, q in [(1, None), ((len(expected) + 19) // 20, None), (999, None), (1, "item-999")]:
        queries.clear()
        parse.reset_mock()
        result = await feeds.list_feed_subscriptions(q, page, 20, USER, db)
        selected = [i for i in expected if not q or q in f"item-{i}"]
        wanted = selected[(page - 1) * 20 : page * 20]
        assert result.total == len(selected)  # nosec B101
        assert [item.name for item in result.items] == [f"item-{i}" for i in wanted]  # nosec B101
        assert parse.call_count == len(wanted)  # nosec B101
        reads = [(query, n) for query, n in queries if query.lstrip().upper().startswith("SELECT")]
        # PostgreSQL before v16 may also prepare a session-local JSON helper.
        assert len(queries) <= 5 and len(reads) <= 4 and all(n <= 20 for _, n in queries)  # nosec B101
        for item, i in zip(result.items, wanted, strict=True):
            bound = i == expected[0]
            assert item.health_status == "healthy"  # nosec B101
            assert item.schedule_expr == ("0 1 * * *" if bound else None)  # nosec B101
            assert item.promoted_at == ("2026" if bound else None)  # nosec B101
            assert item.job_id == (linked.id if bound else None)  # nosec B101
        if page == 1 and not q:
            assert result.items[0].tags == ["Daily"]  # nosec B101


def test_legacy_postgres_feed_filter_ignores_malformed_text(pg_database_config, monkeypatch):
    """Run the pre-16 predicate against a real server even on newer PostgreSQL."""
    from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend

    backend = PostgreSQLBackend(pg_database_config)
    try:
        db = WatchlistsDatabase(USER.id, backend=backend)
        db.create_source(name="Bad", url="https://example.org/bad", source_type="rss", settings_json="{")
        feed = db.create_source(
            name="Good",
            url="https://example.org/good",
            source_type="rss",
            settings_json='{"collections": {"origin": "feed"}}',
        )
        with backend.get_pool().connection() as conn:
            info_type = type(conn.info)
        with monkeypatch.context() as patch:
            patch.setattr(info_type, "server_version", property(lambda _: 150000))
            rows, total = db.list_collection_feeds(q=None, limit=20, offset=0)
        assert total == 1 and rows[0].id == feed.id  # nosec B101
    finally:
        backend.get_pool().close_all()


def test_feed_creation_preserves_a_deleted_sources_history_and_undo(db):
    """A new collection subscription must leave an unrelated source recoverable."""
    first = db.create_watchlist(name="First")
    second = db.create_watchlist(name="Second")
    old = db.create_source(
        name="old", url="https://example.org/old", source_type="feed", tags=["old"], watchlist_id=first.id
    )
    db.mark_seen_item(old.id, "old article")
    db.delete_source_reversible(old.id, undo_window_seconds=60)
    with db.transaction() as conn:
        new = db.create_collection_feed_source(
            name="new",
            url="https://example.org/new",
            source_type="feed",
            active=True,
            tags=["new"],
            watchlist_id=second.id,
            connection=conn,
        )
    assert new.id != old.id  # nosec B101
    assert not db.has_seen_item(new.id, "old article")  # nosec B101
    assert db.restore_source(old.id).url == old.url  # nosec B101
    assert db.has_seen_item(old.id, "old article")  # nosec B101
    assert db.list_source_watchlist_ids(new.id) == [second.id]  # nosec B101
