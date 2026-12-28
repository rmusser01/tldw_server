"""Watchlist content rules are complete, run scoped and accepted at most once."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists import content_alerts, pipeline

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, tmp_path):
    if request.param == "sqlite":
        cfg = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "watch.db"))
    else:
        cfg = request.getfixturevalue("pg_database_config")
    backend = DatabaseBackendFactory.create_backend(cfg)
    try:
        yield WatchlistsDatabase("9072", backend=backend)
    finally:
        backend.get_pool().close_all()


def seed(db):
    watchlist = db.create_watchlist(name="Transit")
    source = db.create_source(
        name="Rail",
        url="https://example.test/feed",
        source_type="rss",
        tags=["regional"],
        settings_json=json.dumps({"rss": {"use_feed_content_if_available": True, "feed_content_min_chars": 0}}),
        watchlist_id=watchlist.id,
    )
    job = db.create_job(
        name="Rail service",
        description=None,
        scope_json=json.dumps({"sources": [source.id]}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=0,
        retry_policy_json=None,
        output_prefs_json=json.dumps({"ingest": {"persist_to_media_db": False}}),
        watchlist_id=watchlist.id,
    )
    rule = db.create_content_alert_rule(
        watchlist_id=watchlist.id,
        name="Express",
        rule_kind="keyword",
        pattern="express",
        source_constraints={"source_tags": ["regional"]},
    )
    return watchlist, source, job, rule


def recorded(db, source, job):
    run = db.create_run(job.id, status="succeeded")
    return db.record_scraped_item(
        run_id=run.id,
        job_id=job.id,
        source_id=source.id,
        media_id=None,
        media_uuid=None,
        url="https://example.test/express",
        title="Express now running",
        summary=None,
        published_at=None,
        tags=[],
        status="ingested",
    )


def test_oldest_rule_after_thousand_is_delivered_once(store):
    watchlist, source, job, rule = seed(store)
    item = recorded(store, source, job)
    with store.transaction() as conn:
        store.backend.execute_many(
            """INSERT INTO watchlist_content_alert_rules
               (user_id,watchlist_id,name,rule_kind,pattern,created_at,updated_at)
               VALUES (?, ?, ?, 'keyword', 'unrelated', ?, ?)""",
            [(store.user_id, watchlist.id, f"rule {i}", rule.created_at, rule.updated_at) for i in range(1000)],
            connection=conn,
        )
    notifier = Mock()
    for _ in range(2):
        content_alerts.evaluate_content_alert_rules_for_item(
            store, watchlist_id=watchlist.id, item=item, notifier=notifier
        )
    notifier.notify_or_batch.assert_called_once()
    assert notifier.notify_or_batch.call_args.args[0]["rule_id"] == rule.id
    assert store.list_content_alerts(watchlist.id)[1] == 1


def test_competing_evaluations_only_notify_the_insert_winner(store, monkeypatch):
    watchlist, source, job, _ = seed(store)
    item = recorded(store, source, job)
    barrier = Barrier(2)
    match = content_alerts._match_rule

    def simultaneous_match(*args):
        barrier.wait(timeout=10)
        return match(*args)

    monkeypatch.setattr(content_alerts, "_match_rule", simultaneous_match)
    notifier = Mock()

    def run():
        return content_alerts.evaluate_content_alert_rules_for_item(
            store, watchlist_id=watchlist.id, item=item, notifier=notifier
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(run) for _ in range(2)]
        assert sorted(len(future.result()) for future in results) == [0, 1]
    notifier.notify_or_batch.assert_called_once()


@pytest.fixture
def pipeline_db(monkeypatch, tmp_path):
    """A real per-user database behind the pipeline, with the feed fetch and embedding queue stubbed."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("JOBS_DB_URL", "sqlite:///" + str(tmp_path / "jobs.db"))
    monkeypatch.setenv("TEST_MODE", "0")
    monkeypatch.setenv("TLDW_TEST_MODE", "0")
    db = WatchlistsDatabase.for_user(9073)
    rounds = 0

    async def feed(*args, **kwargs):
        nonlocal rounds
        rounds += 1
        return {
            "status": 200,
            "items": [
                {
                    "guid": f"{rounds}-{i}",
                    "title": "Express",
                    "summary": "New express service",
                    "url": f"https://example.test/{rounds}/{i}",
                }
                for i in range(10)
            ],
        }

    monkeypatch.setattr(pipeline, "fetch_rss_feed_history", feed)
    monkeypatch.setattr(pipeline, "fetch_rss_feed", feed)
    monkeypatch.setattr(pipeline, "enqueue_embeddings_job_for_item", AsyncMock())
    monkeypatch.setattr(WatchlistsDatabase, "for_user", staticmethod(lambda _user: db))
    try:
        yield db
    finally:
        db.backend.get_pool().close_all()


@pytest.mark.asyncio
async def test_refresh_reuses_rules_and_source_until_next_run(monkeypatch, pipeline_db):
    db = pipeline_db
    watchlist, source, job, rule = seed(db)
    notifications = []
    created = []

    class Sink:
        def notify_or_batch(self, payload):
            notifications.append(payload["rule_id"])
            if len(notifications) == 1:
                db.update_content_alert_rule(rule.id, watchlist_id=watchlist.id, fields={"enabled": False})
                created.append(
                    db.create_content_alert_rule(
                        watchlist_id=watchlist.id, name="Next", rule_kind="keyword", pattern="express"
                    ).id
                )
            return "logged"

    monkeypatch.setattr(content_alerts, "get_notification_service", Sink)
    original_execute = db.backend.execute
    reads = {"rules": 0, "source": 0, "memberships": 0}

    def trace(sql, *args, **kwargs):
        text = " ".join(sql.split())
        if text.upper().startswith("SELECT"):
            if "FROM watchlist_content_alert_rules" in text:
                reads["rules"] += 1
            elif "FROM sources WHERE id = ? AND user_id = ?" in text:
                reads["source"] += 1
            elif "FROM watchlist_sources ws" in text:
                reads["memberships"] += 1
        return original_execute(sql, *args, **kwargs)

    monkeypatch.setattr(db.backend, "execute", trace)
    first = await pipeline.run_watchlist_job(9073, job.id, source_ids_override=[source.id])
    assert first["items_ingested"] == 10
    assert notifications == [rule.id]
    assert reads["memberships"] == 1
    assert reads["source"] <= 2
    reads.update(rules=0, source=0, memberships=0)
    second = await pipeline.run_watchlist_job(9073, job.id, source_ids_override=[source.id])
    assert second["items_ingested"] == 10
    assert notifications == [rule.id] + created * 10
    assert (reads["rules"], reads["memberships"]) == (1, 1)
    assert reads["source"] <= 2


@pytest.mark.parametrize(("action", "alerts"), [("disable", 0), ("edit", 1), ("delete", 0)])
def test_retired_rule_snapshot_cannot_publish_but_edited_one_can(store, action, alerts):
    watchlist, source, job, rule = seed(store)
    item = recorded(store, source, job)
    snapshot = store.snapshot_content_alert_rules(watchlist.id)
    assert snapshot == (rule,)
    if action == "delete":
        store.delete_content_alert_rule(rule.id, watchlist_id=watchlist.id)
    else:
        fields = {"enabled": False} if action == "disable" else {"pattern": "different"}
        store.update_content_alert_rule(rule.id, watchlist_id=watchlist.id, fields=fields)
    notifier = Mock()
    created = content_alerts.evaluate_content_alert_rules_for_item(
        store, watchlist_id=watchlist.id, item=item, source=source, rules=snapshot, notifier=notifier
    )
    assert len(created) == alerts
    assert store.list_content_alerts(watchlist.id)[1] == alerts
    assert notifier.notify_or_batch.call_count == alerts


def test_seen_item_owner_is_checked_without_full_source_reload(store):
    watchlist, source, _, _ = seed(store)
    other = WatchlistsDatabase("9074", backend=store.backend)
    assert other.snapshot_content_alert_rules(watchlist.id) == ()
    assert not store.has_seen_item(source.id, "metro")
    store.mark_seen_item(source.id, "metro", etag="a")
    assert store.has_seen_item(source.id, "metro")
    with pytest.raises(KeyError, match="source_not_found"):
        other.has_seen_item(source.id, "metro")
    with pytest.raises(KeyError, match="source_not_found"):
        other.mark_seen_item(source.id, "metro", etag="foreign")
    store.mark_seen_item(source.id, "metro", last_modified="updated")
    record = store.backend.execute(
        "SELECT etag, last_modified FROM source_seen_items WHERE source_id = ? AND item_key = ?",
        (source.id, "metro"),
    ).first
    assert (record["etag"], record["last_modified"]) == ("a", "updated")
