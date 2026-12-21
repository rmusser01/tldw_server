from __future__ import annotations

import json
import types
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistContentAlertRuleRow, WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists import pipeline as wl_pipeline
from tldw_Server_API.app.core.Watchlists.content_alerts import (
    _match_rule,
    _source_constraints_match,
    evaluate_content_alert_rules_for_item,
)

pytestmark = pytest.mark.unit


def _make_db(tmp_path, *, user_id: int = 123) -> WatchlistsDatabase:
    db_path = tmp_path / f"watchlists_content_alerts_pipeline_{user_id}.db"
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(db_path))
    )
    return WatchlistsDatabase(user_id=user_id, backend=backend)


def _seed_item(
    db: WatchlistsDatabase,
    *,
    watchlist_name: str = "Healthcare CTI",
    source_tags: list[str] | None = None,
    title: str = "CVE-2026-1234 exploitation observed in hospitals",
    summary: str = "Ransomware operators are exploiting CVE-2026-1234.",
    content: str = "The advisory describes active exploitation and emergency mitigation steps.",
):
    watchlist = db.create_watchlist(
        name=watchlist_name,
        objective="Track active exploitation against hospitals",
        domain="cti_osint",
        priority="critical",
        tags=["cti", "healthcare"],
    )
    source = db.create_source(
        name="Advisory feed",
        url="https://example.com/advisories.xml",
        source_type="rss",
        tags=source_tags or ["advisory", "cti"],
        watchlist_id=int(watchlist.id),
    )
    job = db.create_job(
        name="Daily advisory monitor",
        description=None,
        scope_json=json.dumps({"sources": [int(source.id)]}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=0,
        retry_policy_json=json.dumps({}),
        output_prefs_json=json.dumps({}),
        job_filters_json=None,
        watchlist_id=int(watchlist.id),
    )
    run = db.create_run(int(job.id), status="finished")
    item = db.record_scraped_item(
        run_id=int(run.id),
        job_id=int(job.id),
        source_id=int(source.id),
        media_id=None,
        media_uuid=None,
        url="https://example.com/advisory/cve-2026-1234",
        title=title,
        summary=summary,
        content=content,
        published_at="2026-05-15T10:00:00+00:00",
        tags=["cve", "ransomware"],
        status="ingested",
    )
    return watchlist, source, job, run, item


class _FailingNotifier:
    def notify_or_batch(self, payload: dict[str, Any]) -> str:
        raise RuntimeError("notification sink unavailable")


def test_match_rule_times_out_legacy_catastrophic_regex():
    rule = WatchlistContentAlertRuleRow(
        id=99,
        user_id="123",
        watchlist_id=42,
        name="Legacy unsafe regex",
        enabled=1,
        rule_kind="regex",
        match_mode="regex",
        pattern="(a+)+$",
        severity="high",
        source_constraints_json=None,
        metadata_json=None,
        created_at="2026-05-16T00:00:00+00:00",
        updated_at="2026-05-16T00:00:00+00:00",
    )

    assert _match_rule(rule, f"{'a' * 25_000}!") is None


def test_evaluate_content_alert_rules_creates_evidence_alert_and_notification(tmp_path):
    db = _make_db(tmp_path)
    watchlist, source, job, run, item = _seed_item(db)
    rule = db.create_content_alert_rule(
        watchlist_id=int(watchlist.id),
        name="Active exploitation",
        rule_kind="descriptor",
        match_mode="contains",
        pattern="active exploitation",
        severity="critical",
        source_constraints={"source_tags": ["advisory"]},
    )
    notifications: list[dict[str, Any]] = []

    class _CaptureNotifier:
        def notify_or_batch(self, payload: dict[str, Any]) -> str:
            notifications.append(payload)
            return "logged"

    created = evaluate_content_alert_rules_for_item(
        db,
        watchlist_id=int(watchlist.id),
        item=item,
        notifier=_CaptureNotifier(),
    )
    duplicate = evaluate_content_alert_rules_for_item(
        db,
        watchlist_id=int(watchlist.id),
        item=item,
        notifier=_CaptureNotifier(),
    )
    alerts, total = db.list_content_alerts(int(watchlist.id), limit=50, offset=0)

    assert len(created) == 1
    assert duplicate == []
    assert total == 1
    assert alerts[0].rule_id == rule.id
    assert alerts[0].item_id == item.id
    assert alerts[0].run_id == run.id
    assert alerts[0].job_id == job.id
    assert alerts[0].source_id == source.id
    assert "active exploitation" in alerts[0].snippet.lower()
    assert json.loads(alerts[0].evidence_json or "{}")["url"] == item.url
    assert notifications[0]["type"] == "watchlist_content_alert"
    assert notifications[0]["watchlist_id"] == int(watchlist.id)
    assert notifications[0]["rule_id"] == int(rule.id)
    assert notifications[0]["item_id"] == int(item.id)


def test_evaluate_content_alert_rules_respects_source_constraints_and_disabled_rules(tmp_path):
    db = _make_db(tmp_path)
    watchlist, source, *_rest, item = _seed_item(db, source_tags=["news"])
    matching_source_rule = db.create_content_alert_rule(
        watchlist_id=int(watchlist.id),
        name="Advisory only",
        rule_kind="keyword",
        pattern="ransomware",
        severity="high",
        source_constraints={"source_tags": ["advisory"]},
    )
    disabled_rule = db.create_content_alert_rule(
        watchlist_id=int(watchlist.id),
        name="Disabled ransomware",
        rule_kind="keyword",
        pattern="ransomware",
        severity="high",
    )
    db.update_content_alert_rule(
        int(disabled_rule.id),
        watchlist_id=int(watchlist.id),
        fields={"enabled": False},
    )

    created = evaluate_content_alert_rules_for_item(db, watchlist_id=int(watchlist.id), item=item)
    alerts, total = db.list_content_alerts(int(watchlist.id), limit=50, offset=0)

    assert matching_source_rule.source_constraints_json
    assert created == []
    assert alerts == []
    assert total == 0
    assert source.tags == ["news"]


def test_evaluate_content_alert_rules_ignores_notification_failures(tmp_path):
    db = _make_db(tmp_path)
    watchlist, *_rest, item = _seed_item(db)
    db.create_content_alert_rule(
        watchlist_id=int(watchlist.id),
        name="CVE keyword",
        rule_kind="keyword",
        pattern="CVE-2026-1234",
        severity="critical",
    )

    created = evaluate_content_alert_rules_for_item(
        db,
        watchlist_id=int(watchlist.id),
        item=item,
        notifier=_FailingNotifier(),
    )
    alerts, total = db.list_content_alerts(int(watchlist.id), limit=50, offset=0)

    assert len(created) == 1
    assert total == 1
    assert alerts[0].status == "unread"
    evidence = json.loads(alerts[0].evidence_json)
    assert evidence["notification"]["outcome"] == "error"
    assert "sink unavailable" not in alerts[0].evidence_json


@pytest.mark.asyncio
async def test_run_watchlist_job_triggers_content_alerts_for_recorded_items(monkeypatch, tmp_path):
    user_id = 321
    base_dir = tmp_path / "watchlist_pipeline_user_dbs"
    base_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.delenv("TEST_MODE", raising=False)
    monkeypatch.delenv("TLDW_TEST_MODE", raising=False)

    db = WatchlistsDatabase.for_user(user_id)
    watchlist = db.create_watchlist(
        name="Healthcare CTI",
        objective="Track active exploitation against hospitals",
        domain="cti_osint",
        priority="critical",
        tags=["cti", "healthcare"],
    )
    source = db.create_source(
        name="Advisory feed",
        url="https://example.com/advisories.xml",
        source_type="rss",
        active=True,
        settings_json=json.dumps({
            "limit": 1,
            "rss": {
                "use_feed_content_if_available": True,
                "feed_content_min_chars": 0,
            },
        }),
        tags=["advisory", "cti"],
        group_ids=[],
        watchlist_id=int(watchlist.id),
    )
    job = db.create_job(
        name="Daily advisory monitor",
        description=None,
        scope_json=json.dumps({"sources": [int(source.id)]}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=0,
        retry_policy_json=json.dumps({}),
        output_prefs_json=json.dumps({"persist_to_media_db": False}),
        job_filters_json=None,
        watchlist_id=int(watchlist.id),
    )
    rule = db.create_content_alert_rule(
        watchlist_id=int(watchlist.id),
        name="Active exploitation",
        rule_kind="descriptor",
        match_mode="contains",
        pattern="active exploitation",
        severity="critical",
        source_constraints={"source_tags": ["advisory"]},
    )

    async def _stub_fetch(url, **kwargs):
        return {
            "status": 200,
            "items": [
                {
                    "guid": "cve-2026-9999",
                    "title": "CVE-2026-9999 active exploitation observed",
                    "url": "https://example.com/advisory/cve-2026-9999",
                    "summary": "Active exploitation is affecting healthcare providers.",
                    "published": "2026-05-15T12:00:00+00:00",
                }
            ],
        }

    async def _noop_enqueue(**kwargs):
        return None

    monkeypatch.setattr(wl_pipeline, "fetch_rss_feed", _stub_fetch)
    monkeypatch.setattr(wl_pipeline, "fetch_rss_feed_history", _stub_fetch)
    monkeypatch.setattr(wl_pipeline, "enqueue_embeddings_job_for_item", _noop_enqueue)

    result = await wl_pipeline.run_watchlist_job(user_id, int(job.id))
    alerts, total = db.list_content_alerts(int(watchlist.id), limit=50, offset=0)

    assert result["items_ingested"] == 1
    assert total == 1
    assert alerts[0].rule_id == rule.id
    assert alerts[0].item_id is not None
    assert alerts[0].run_id == result["run_id"]
    assert alerts[0].job_id == job.id
    assert alerts[0].source_id == source.id
    assert "active exploitation" in alerts[0].snippet.lower()


@pytest.mark.asyncio
async def test_pipeline_content_alert_failure_is_noncritical(monkeypatch, tmp_path):
    user_id = 322
    base_dir = tmp_path / "watchlist_pipeline_failure_user_dbs"
    base_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.delenv("TEST_MODE", raising=False)
    monkeypatch.delenv("TLDW_TEST_MODE", raising=False)

    db = WatchlistsDatabase.for_user(user_id)
    watchlist = db.create_watchlist(
        name="News watchlist",
        objective="Track developing events",
        domain="news",
        priority="medium",
        tags=["news"],
    )
    source = db.create_source(
        name="News feed",
        url="https://example.com/news.xml",
        source_type="rss",
        active=True,
        settings_json=json.dumps({
            "limit": 1,
            "rss": {
                "use_feed_content_if_available": True,
                "feed_content_min_chars": 0,
            },
        }),
        tags=["news"],
        group_ids=[],
        watchlist_id=int(watchlist.id),
    )
    job = db.create_job(
        name="News monitor",
        description=None,
        scope_json=json.dumps({"sources": [int(source.id)]}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=0,
        retry_policy_json=json.dumps({}),
        output_prefs_json=json.dumps({"persist_to_media_db": False}),
        job_filters_json=None,
        watchlist_id=int(watchlist.id),
    )

    async def _stub_fetch(url, **kwargs):
        return {
            "status": 200,
            "items": [
                {
                    "guid": "news-1",
                    "title": "Developing story",
                    "url": "https://example.com/news/developing",
                    "summary": "A developing story is being updated.",
                    "published": "2026-05-15T12:00:00+00:00",
                }
            ],
        }

    async def _noop_enqueue(**kwargs):
        return None

    calls = {"count": 0}

    def _raise_matcher(*args, **kwargs):
        calls["count"] += 1
        raise RuntimeError("matcher failed")

    monkeypatch.setattr(wl_pipeline, "fetch_rss_feed", _stub_fetch)
    monkeypatch.setattr(wl_pipeline, "fetch_rss_feed_history", _stub_fetch)
    monkeypatch.setattr(wl_pipeline, "enqueue_embeddings_job_for_item", _noop_enqueue)
    monkeypatch.setattr(wl_pipeline, "evaluate_content_alert_rules_for_item", _raise_matcher, raising=False)

    result = await wl_pipeline.run_watchlist_job(user_id, int(job.id))
    items, total = db.list_items(job_id=int(job.id), limit=50, offset=0)

    assert calls["count"] == 1
    assert result["items_ingested"] == 1
    assert total == 1
    assert items[0].status == "ingested"


@pytest.mark.asyncio
@pytest.mark.parametrize("manual_refresh", [True, False])
async def test_source_refresh_alerts_use_source_memberships_and_monitor_keeps_its_scope(
    monkeypatch, tmp_path, manual_refresh
):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("JOBS_DB_URL", "sqlite:///" + str(tmp_path / "jobs.db"))
    monkeypatch.setenv("TEST_MODE", "0")
    monkeypatch.setenv("TLDW_TEST_MODE", "0")
    monkeypatch.setenv("MONITORING_NOTIFY_ENABLED", "false")
    db = WatchlistsDatabase.for_user(9703)
    owned = [db.create_watchlist(name=name) for name in ("Rowan", "Shared Rowan", "Unrelated")]
    source = db.create_source(
        name="Rowan feed",
        url="https://example.test/feed.xml",
        source_type="rss",
        watchlist_id=owned[0].id,
        settings_json=json.dumps({"rss": {"use_feed_content_if_available": True, "feed_content_min_chars": 0}}),
    )
    db.add_source_to_watchlist(owned[1].id, source.id)
    rules = [
        db.create_content_alert_rule(watchlist_id=w.id, name="Selene", rule_kind="keyword", pattern="Selene")
        for w in owned
    ]
    job = db.create_job(
        name="[System] Manual Source Refresh" if manual_refresh else "Rowan monitor",
        description=None,
        scope_json=json.dumps({"sources": [source.id]}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=False,
        max_concurrency=1,
        per_host_delay_ms=0,
        retry_policy_json=None,
        output_prefs_json=json.dumps({"ingest": {"persist_to_media_db": False}}),
        watchlist_id=None if manual_refresh else owned[0].id,
    )

    async def feed(_url, **kwargs):
        if kwargs.get("etag"):
            return {"status": 304, "items": []}
        return {
            "status": 200,
            "etag": '"rowan"',
            "items": [
                {
                    "guid": "rowan-1",
                    "url": "https://example.test/items/1",
                    "title": "Selene tours",
                    "summary": "Selene observatory tours start on Saturday.",
                }
            ],
        }

    async def no_embeddings(**kwargs):
        return None

    monkeypatch.setattr(wl_pipeline, "fetch_rss_feed_history", feed)
    monkeypatch.setattr(wl_pipeline, "enqueue_embeddings_job_for_item", no_embeddings)
    overrides = {"source_ids_override": [source.id]} if manual_refresh else {}
    first = await wl_pipeline.run_watchlist_job(9703, job.id, **overrides)
    expected = [1, int(manual_refresh), 0]
    counts = [db.list_content_alerts(w.id, limit=50, offset=0)[1] for w in owned]
    assert first["items_ingested"] == 1  # nosec B101 - Real pipeline ingestion regression.
    assert counts == expected  # nosec B101 - Source refresh must retain actual Watchlist rule scope.
    for watchlist, rule, count in zip(owned, rules, expected):
        alerts, _ = db.list_content_alerts(watchlist.id, limit=50, offset=0)
        if count:
            assert (alerts[0].rule_id, alerts[0].run_id, alerts[0].source_id) == (rule.id, first["run_id"], source.id)  # nosec B101 - Alert provenance contract.
    second = await wl_pipeline.run_watchlist_job(9703, job.id, **overrides)
    assert second["items_ingested"] == 0  # nosec B101 - Unchanged refresh does not ingest again.
    assert [db.list_content_alerts(w.id, limit=50, offset=0)[1] for w in owned] == expected  # nosec B101 - No duplicate alerts.
    other = WatchlistsDatabase.for_user(9704)
    with pytest.raises(KeyError, match="watchlist_not_found"):
        other.list_content_alerts(owned[0].id, limit=50, offset=0)


def test_source_tag_constraints_compare_tag_identities() -> None:
    rule: Any = types.SimpleNamespace(source_constraints_json=json.dumps({"source_tags": ["STRASSE"]}))
    tagged: Any = types.SimpleNamespace(id=1, source_type="rss", url="https://example.com/a.xml", tags=["Straße"])
    untagged: Any = types.SimpleNamespace(id=2, source_type="rss", url="https://example.com/b.xml", tags=["Other"])

    assert _source_constraints_match(rule, tagged)
    assert not _source_constraints_match(rule, untagged)


@pytest.mark.parametrize("until, expected", [("2099-01-01T00:00:00Z", 0), ("2000-01-01T00:00:00Z", 1)])
def test_notification_snooze_keeps_inbox_records(tmp_path, until, expected):
    """Snooze suppresses only outbound attempts and ends automatically."""
    db = _make_db(tmp_path)
    watchlist, _, _, _, item = _seed_item(db)
    db.create_content_alert_rule(
        watchlist_id=watchlist.id, name="Trial", rule_kind="keyword", pattern="hospital",
        metadata={"notification_snooze_until": until},
    )
    sent = []

    class Capture:
        def notify_or_batch(self, payload):
            sent.append(payload)
            return "logged"

    created = evaluate_content_alert_rules_for_item(db, watchlist_id=watchlist.id, item=item, notifier=Capture())
    assert len(created) == 1
    assert len(sent) == expected
    outcome = json.loads(created[0].evidence_json)["notification"]["outcome"]
    assert outcome == ("logged" if expected else "snoozed")



@pytest.mark.parametrize("outcome", ["logged", "skipped", "failed", "batched", "sensitive details"])
def test_notification_evidence_only_stores_known_outcomes(tmp_path, outcome: str) -> None:
    """Record the local notifier result once per alert and preserve original evidence."""
    db = _make_db(tmp_path)
    watchlist, _, _, _, item = _seed_item(db)
    db.create_content_alert_rule(
        watchlist_id=watchlist.id, name="Trial", rule_kind="keyword", pattern="hospital",
        metadata={"alert_expires_at": "2099-01-01T00:00:00+05:30"},
    )

    class Capture:
        def notify_or_batch(self, payload: dict[str, Any]) -> str:
            return outcome

    created = evaluate_content_alert_rules_for_item(db, watchlist_id=watchlist.id, item=item, notifier=Capture())
    alert = db.get_content_alert(created[0].id, watchlist_id=watchlist.id)
    evidence = json.loads(alert.evidence_json)
    assert evidence["url"] == item.url
    assert evidence["notification"]["outcome"] == ("unknown" if outcome == "sensitive details" else outcome)
    assert evidence["notification"]["recorded_at"].endswith("+00:00")
    assert "sensitive details" not in alert.evidence_json


def test_expired_rule_skips_matches_until_expiry_is_removed(tmp_path) -> None:
    """Expiry is independent of the enabled flag and can be cleared."""
    db = _make_db(tmp_path)
    watchlist, _, _, _, item = _seed_item(db)
    rule = db.create_content_alert_rule(
        watchlist_id=watchlist.id, name="Trial", rule_kind="keyword", pattern="hospital",
        metadata={"alert_expires_at": "2000-01-01T00:00:00-08:00"},
    )
    assert evaluate_content_alert_rules_for_item(db, watchlist_id=watchlist.id, item=item, notifier=_FailingNotifier()) == []
    assert db.list_content_alerts(watchlist.id)[1] == 0
    with pytest.raises(ValueError, match="alert_expires_at"):
        db.update_content_alert_rule(
            rule.id, watchlist_id=watchlist.id, fields={"metadata": {"alert_expires_at": "2099-12-31T15:00"}}
        )
    db.update_content_alert_rule(rule.id, watchlist_id=watchlist.id, fields={"metadata": {"alert_expires_at": None}})
    assert len(evaluate_content_alert_rules_for_item(
        db, watchlist_id=watchlist.id, item=item, notifier=_FailingNotifier()
    )) == 1


def test_notification_reloads_the_item_from_the_owning_store(tmp_path):
    """Different account databases can allocate the same item and source IDs."""
    db = _make_db(tmp_path)
    watchlist, _, _, _, local = _seed_item(db, content="local story")
    other = _make_db(tmp_path, user_id=456)
    *_, foreign = _seed_item(other, content="foreign phrase")
    assert local.id == foreign.id
    db.create_content_alert_rule(
        watchlist_id=watchlist.id,
        name="Scoped",
        rule_kind="descriptor",
        match_mode="contains",
        pattern="foreign phrase",
        severity="critical",
    )
    assert not evaluate_content_alert_rules_for_item(
        db, watchlist_id=watchlist.id, item=foreign, notifier=_FailingNotifier()
    )
    assert db.list_content_alerts(watchlist.id, limit=10, offset=0)[1] == 0


@pytest.mark.parametrize("mode", ["immediate", "hourly", "daily"])
def test_watchlist_notification_keeps_evidence_in_owner_inbox(tmp_path, monkeypatch, mode):
    """Run the matching pipeline through the real notification store with a local queue."""
    from tldw_Server_API.app.core.Monitoring.notification_service import NotificationService

    service = NotificationService()
    service.file_path = str(tmp_path / "events.jsonl")
    service.enabled = True
    service.webhook_url = "https://example.invalid/notify"
    service.digest_mode = mode
    monkeypatch.setattr(service, "_start_delivery_worker", lambda: None)
    for owner in (123, 456):
        db = _make_db(tmp_path, user_id=owner)
        watchlist, _, _, _, item = _seed_item(db)
        db.create_content_alert_rule(
            watchlist_id=watchlist.id,
            name="Match",
            rule_kind="descriptor",
            match_mode="contains",
            pattern="active exploitation",
            severity="critical",
        )
        alerts = evaluate_content_alert_rules_for_item(db, watchlist_id=watchlist.id, item=item, notifier=service)
        assert alerts[0].matched_text and alerts[0].snippet
        assert alerts[0].title == item.title

    if mode != "immediate":
        assert service.flush_digest() == 2
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert len(events) == 2
    for owner, event in zip(("123", "456"), events):
        assert service._delivery_queue.get_nowait()[1] == event
        if mode != "immediate":
            assert event["recipient"] == owner
            assert len(event["items"]) == 1
            event = event["items"][0]
        assert str(event["user_id"]) == owner
        assert event["watchlist_id"] and event["rule_id"] and event["item_id"]
        assert {"title", "snippet", "pattern", "matched_text", "evidence", "url"}.isdisjoint(event)


def test_alert_target_requires_job_scope_or_source_membership(tmp_path):
    """Allow a manual refresh in another member list, but never an unrelated target."""
    db = _make_db(tmp_path)
    _, source, _, _, item = _seed_item(db)
    other = db.create_watchlist(name="Second")
    db.create_content_alert_rule(
        watchlist_id=other.id,
        name="Match",
        rule_kind="descriptor",
        match_mode="contains",
        pattern="active exploitation",
        severity="critical",
    )
    assert not evaluate_content_alert_rules_for_item(db, watchlist_id=other.id, item=item, notifier=_FailingNotifier())
    db.add_source_to_watchlist(other.id, source.id)
    assert evaluate_content_alert_rules_for_item(db, watchlist_id=other.id, item=item, notifier=_FailingNotifier())


@pytest.mark.integration
def test_shared_postgres_retains_owner_only_alerts(pg_database_config):
    """Only the owning account can produce and read the recorded alert."""
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    try:
        first = WatchlistsDatabase(user_id=123, backend=backend)
        second = WatchlistsDatabase(user_id=456, backend=backend)
        watchlist, _, _, _, item = _seed_item(first)
        other, _, _, _, foreign = _seed_item(second, watchlist_name="Other")
        first.create_content_alert_rule(
            watchlist_id=watchlist.id,
            name="Match",
            rule_kind="descriptor",
            match_mode="contains",
            pattern="active exploitation",
            severity="critical",
        )
        assert not evaluate_content_alert_rules_for_item(
            first, watchlist_id=watchlist.id, item=foreign, notifier=_FailingNotifier()
        )
        alerts = evaluate_content_alert_rules_for_item(
            first, watchlist_id=watchlist.id, item=item, notifier=_FailingNotifier()
        )
        assert len(alerts) == 1
        with pytest.raises(KeyError):
            second.get_content_alert(alerts[0].id)
        assert second.list_content_alerts(other.id, limit=10, offset=0)[1] == 0
    finally:
        backend.get_pool().close_all()
