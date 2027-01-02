from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_full_fixtures"]


def _pg_backend(db_name: str):
    return DatabaseBackendFactory.create_backend(
        DatabaseConfig(
            backend_type=BackendType.POSTGRESQL,
            pg_host=os.getenv("TEST_DB_HOST", "localhost"),
            pg_port=int(os.getenv("TEST_DB_PORT", "5432")),
            pg_database=db_name,
            pg_user=os.getenv("TEST_DB_USER", "tldw_user"),
            pg_password=os.getenv("TEST_DB_PASSWORD", "TestPassword123!"),
            pg_sslmode=os.getenv("TEST_DB_SSLMODE", "prefer"),
        )
    )


def test_watchlists_postgres_round_trip(request: pytest.FixtureRequest):
    _client, db_name = request.getfixturevalue("isolated_test_environment")  # type: ignore[assignment]

    backend = _pg_backend(db_name)
    db = WatchlistsDatabase(user_id="1", backend=backend)

    source = db.create_source(
        name="Example Feed",
        url="https://example.com/rss",
        source_type="rss",
        active=True,
        settings_json=None,
        tags=["news"],
    )
    assert source.id > 0

    group = db.create_group(name="Default", description=None, parent_group_id=None)
    assert group.id > 0

    job = db.create_job(
        name="Daily Watch",
        description=None,
        scope_json=json.dumps({"source_ids": [source.id]}),
        schedule_expr="0 * * * *",
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=1000,
        retry_policy_json=None,
        output_prefs_json=None,
        job_filters_json=None,
    )
    assert job.id > 0

    run = db.create_run(job.id, status="queued")
    assert run.id > 0

    # Both production adapters use this Media target. Check both row locks and a
    # stale retry across separate facade instances against PostgreSQL.
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import mirror_audio_projection

    outputs = CollectionsDatabase.from_backend(user_id="1", backend=backend)
    output = outputs.create_output_artifact(
        run_id=run.id, type_="briefing_markdown", title="Daily", format_="md", storage_path="daily.md",
        metadata_json=json.dumps({"audio_request_id": "A", "delivery": "sent"}),
    )
    captured = db.update_run(run.id, stats_json=json.dumps({"audio_request_id": "A"}))
    graph = {"run_id": run.id, "audio_request_id": "A", "status": "running"}
    db.update_run(run.id, stats_json=json.dumps({"audio_request_id": "A", "count": 3}))
    assert mirror_audio_projection(db, outputs, captured, graph, user_id=1)
    assert json.loads(db.get_run(run.id).stats_json)["count"] == 3
    mirrored = outputs.get_output_artifact(output.id).metadata_json
    assert json.loads(mirrored)["audio"] == graph
    assert json.loads(mirrored)["delivery"] == "sent"
    db.update_run(run.id, stats_json=json.dumps({"audio_request_id": "B"}))
    assert not mirror_audio_projection(db, outputs, captured, graph, user_id=1)
    assert outputs.get_output_artifact(output.id).metadata_json == mirrored

    item = db.record_scraped_item(
        run_id=run.id,
        job_id=job.id,
        source_id=source.id,
        media_id=None,
        media_uuid=None,
        url="https://example.com/post",
        title="Example Post",
        summary="Summary",
        published_at=None,
        tags=["news"],
        status="new",
    )
    assert item.id > 0


def test_watchlists_postgres_output_preset_name_races(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    _client, db_name = request.getfixturevalue("isolated_test_environment")
    db = WatchlistsDatabase(user_id="1", backend=_pg_backend(db_name))
    existing = db.create_output_preset(name="Daily newsletter", is_default=True)
    other = db.create_output_preset(name="Other preset")
    check_name = db._check_output_preset_name_available
    skip_preflight = True

    def race_check(**kwargs):
        nonlocal skip_preflight
        if skip_preflight:
            skip_preflight = False
            return
        check_name(**kwargs)

    monkeypatch.setattr(db, "_check_output_preset_name_available", race_check)
    with pytest.raises(ValueError, match="^output_preset_name_exists$") as created:
        db.create_output_preset(name="daily newsletter", is_default=True)
    assert str(created.value.__cause__) == "PostgreSQL query execution failed"
    assert int(db.get_output_preset(preset_id=int(existing.id)).is_default) == 1

    skip_preflight = True
    with pytest.raises(ValueError, match="^output_preset_name_exists$") as updated:
        db.update_output_preset(
            preset_id=int(other.id), fields={"name": str(existing.name).upper(), "is_default": True}
        )
    assert str(updated.value.__cause__) == "PostgreSQL query execution failed"
    assert int(db.get_output_preset(preset_id=int(existing.id)).is_default) == 1


def test_watchlists_postgres_output_prefs_round_trip(request: pytest.FixtureRequest):
    _client, db_name = request.getfixturevalue("isolated_test_environment")  # type: ignore[assignment]

    backend = _pg_backend(db_name)
    db = WatchlistsDatabase(user_id="1", backend=backend)

    source = db.create_source(
        name="Prefs Feed",
        url="https://example.com/prefs-rss",
        source_type="rss",
        active=True,
        settings_json=None,
        tags=["prefs"],
    )

    output_prefs = {
        "template": {
            "default_name": "newsletter_html",
            "default_format": "html",
            "default_version": 2,
        },
        "retention": {
            "default_seconds": 3600,
            "temporary_seconds": 600,
        },
        "deliveries": {
            "email": {
                "enabled": True,
                "body_format": "html",
            }
        },
    }

    job = db.create_job(
        name="Prefs Job",
        description=None,
        scope_json=json.dumps({"source_ids": [source.id]}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=500,
        retry_policy_json=None,
        output_prefs_json=json.dumps(output_prefs),
        job_filters_json=None,
    )

    fetched = db.get_job(job.id)
    assert fetched.id == job.id
    parsed = json.loads(fetched.output_prefs_json or "{}")
    assert parsed.get("template", {}).get("default_name") == "newsletter_html"
    assert parsed.get("template", {}).get("default_format") == "html"
    assert parsed.get("template", {}).get("default_version") == 2
    assert parsed.get("retention", {}).get("default_seconds") == 3600
    assert parsed.get("retention", {}).get("temporary_seconds") == 600
    assert parsed.get("deliveries", {}).get("email", {}).get("enabled") is True


def test_watchlists_postgres_job_filters_round_trip(request: pytest.FixtureRequest):
    _client, db_name = request.getfixturevalue("isolated_test_environment")  # type: ignore[assignment]

    backend = _pg_backend(db_name)
    db = WatchlistsDatabase(user_id="1", backend=backend)

    source = db.create_source(
        name="Filters Feed",
        url="https://example.com/filters-rss",
        source_type="rss",
        active=True,
        settings_json=None,
        tags=["filters"],
    )

    job = db.create_job(
        name="Filters Job",
        description=None,
        scope_json=json.dumps({"source_ids": [source.id]}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=750,
        retry_policy_json=None,
        output_prefs_json=None,
        job_filters_json=None,
    )

    filters_payload = {
        "filters": [
            {
                "type": "keyword",
                "action": "include",
                "priority": 100,
                "is_active": True,
                "value": {"keywords": ["ai", "ml"], "match": "any", "field": "title"},
            },
            {
                "type": "regex",
                "action": "exclude",
                "priority": 90,
                "is_active": True,
                "value": {"pattern": "(?i)rumor", "field": "title", "flags": "i"},
            },
        ]
    }

    updated = db.set_job_filters(job.id, filters_payload)
    assert updated.id == job.id
    parsed = db.get_job_filters(job.id)
    assert len(parsed.get("filters", [])) == 2
    assert parsed["filters"][0]["type"] == "keyword"
    assert parsed["filters"][0]["priority"] == 100
    assert parsed["filters"][1]["type"] == "regex"
    assert parsed["filters"][1]["action"] == "exclude"


def test_watchlists_postgres_seen_state_round_trip(request: pytest.FixtureRequest):
    _client, db_name = request.getfixturevalue("isolated_test_environment")  # type: ignore[assignment]

    backend = _pg_backend(db_name)
    db = WatchlistsDatabase(user_id="1", backend=backend)

    source = db.create_source(
        name="Seen Feed",
        url="https://example.com/seen-rss",
        source_type="rss",
        active=True,
        settings_json=None,
        tags=["seen"],
    )

    key = "seen-key-1"
    assert db.has_seen_item(source.id, key) is False
    db.mark_seen_item(source.id, key, etag="etag-1")
    assert db.has_seen_item(source.id, key) is True

    # Upsert should keep row cardinality stable while refreshing latest_seen_at.
    db.mark_seen_item(source.id, key, last_modified="Mon, 01 Jan 2024 00:00:00 GMT")
    stats = db.get_seen_item_stats(source.id)
    assert int(stats.get("seen_count") or 0) == 1
    keys = db.list_seen_item_keys(source.id, limit=10)
    assert key in keys

    cleared = db.clear_seen_items(source.id)
    assert cleared == 1
    stats_after = db.get_seen_item_stats(source.id)
    assert int(stats_after.get("seen_count") or 0) == 0


def test_watchlists_postgres_briefing_occurrence_round_trip(request: pytest.FixtureRequest):
    _client, db_name = request.getfixturevalue("isolated_test_environment")  # type: ignore[assignment]

    backend = _pg_backend(db_name)
    owner = WatchlistsDatabase(user_id="1", backend=backend)
    outsider = WatchlistsDatabase(user_id="2", backend=backend)
    job = owner.create_job(
        name="Briefing occurrence job",
        description=None,
        scope_json=json.dumps({}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=0,
        retry_policy_json=None,
        output_prefs_json=None,
        job_filters_json=None,
    )
    run = owner.create_run(int(job.id), status="finished")
    occurrence = owner.create_or_get_briefing_occurrence(
        run_id=int(run.id),
        occurrence_key="postgres:briefing:round-trip",
        contract_json='{"version":1}',
    )

    assert owner.get_briefing_occurrence(int(occurrence.id)).id == occurrence.id
    updated = owner.update_briefing_occurrence(
        int(occurrence.id),
        artifact_status="ready",
        delivery_status="unknown",
        output_id=901,
        audio_task_id="audio-123",
        delivery_task_id="delivery-456",
        selected_count=2,
        omitted_count=1,
    )
    assert updated.artifact_status == "ready"
    assert updated.delivery_status == "unknown"
    cleared = owner.update_briefing_occurrence(
        int(occurrence.id),
        output_id=None,
        audio_task_id=None,
        delivery_task_id=None,
    )
    assert (cleared.output_id, cleared.audio_task_id, cleared.delivery_task_id) == (None, None, None)
    with pytest.raises(KeyError, match="briefing_occurrence_not_found"):
        outsider.get_briefing_occurrence(int(occurrence.id))
    with pytest.raises(KeyError, match="briefing_occurrence_not_found"):
        outsider.update_briefing_occurrence(int(occurrence.id), artifact_status="failed")

    race_run = owner.create_run(int(job.id), status="finished")
    barrier = Barrier(4)

    def create_same_occurrence() -> int:
        barrier.wait()
        row = owner.create_or_get_briefing_occurrence(
            run_id=int(race_run.id),
            occurrence_key="postgres:briefing:race",
            contract_json='{"version":1}',
        )
        return int(row.id)

    with ThreadPoolExecutor(max_workers=4) as pool:
        occurrence_ids = list(pool.map(lambda _: create_same_occurrence(), range(4)))

    assert len(set(occurrence_ids)) == 1

    attempt_barrier = Barrier(4)

    def claim_same_attempt() -> int:
        attempt_barrier.wait()
        return int(
            owner.claim_briefing_attempt(
                occurrence_id=occurrence_ids[0],
                artifact_version=1,
                adapter="email",
            ).id
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        attempt_ids = list(pool.map(lambda _: claim_same_attempt(), range(4)))

    assert len(set(attempt_ids)) == 1
    queued = owner.transition_briefing_attempt(
        attempt_ids[0],
        expected_states={"intent"},
        state="queued",
        scheduler_task_id="pg-task",
    )
    stale = owner.transition_briefing_attempt(
        attempt_ids[0],
        expected_states={"intent"},
        state="queued",
        scheduler_task_id="stale-task",
    )
    assert queued is not None and queued.scheduler_task_id == "pg-task"
    assert stale is None
    finalized = owner.finalize_briefing_attempt(
        attempt_ids[0],
        expected_states={"queued"},
        state="successful",
        stage_updates={
            "deliver:email": {
                "status": "ready",
                "outcome": "successful",
                "attempt_count": 1,
            }
        },
        delivery_status="delivered",
    )
    assert finalized is not None and finalized.delivery_status == "delivered"
    assert owner.get_briefing_attempt(attempt_ids[0]).state == "successful"


def test_watchlists_postgres_summaries(request: pytest.FixtureRequest):
    from tldw_Server_API.tests.Watchlists.test_watchlist_summaries import expected, seed

    _client, db_name = request.getfixturevalue("isolated_test_environment")
    db = WatchlistsDatabase(user_id="1", backend=_pg_backend(db_name))
    ids = seed(db)

    assert db.get_watchlist_summaries(list(ids)) == expected(*ids)


def test_watchlists_postgres_labels_paused_feeds(request: pytest.FixtureRequest):
    _client, db_name = request.getfixturevalue("isolated_test_environment")
    db = WatchlistsDatabase(user_id="1", backend=_pg_backend(db_name))
    source = db.create_source(
        name="Gone", url="https://example.com/gone", source_type="rss", active=True, settings_json=None, tags=[]
    )
    db.update_source_scrape_meta(source.id, status="error:404", consec_errors=10, active=0)

    db._label_auto_paused_sources()

    assert db.get_source(source.id).status == "paused:404"
    assert db.update_source(source.id, {"active": True}).consec_errors == 0


def test_watchlists_postgres_counts_articles_once(request: pytest.FixtureRequest):
    from tldw_Server_API.tests.Watchlists.test_watchlist_unread_counts import CHECKS, Feed, unread

    _client, db_name = request.getfixturevalue("isolated_test_environment")
    for user, check in enumerate(CHECKS, start=1):
        check(Feed(WatchlistsDatabase(user_id=str(user), backend=_pg_backend(db_name))))
    feed = Feed(WatchlistsDatabase(user_id="9", backend=_pg_backend(db_name)))
    feed.run(("x" * 3000 + "1", "error"), ("x" * 3000 + "2", "error"))
    assert unread(feed) == 2


def test_watchlists_postgres_leaves_out_manual_refresh_monitors(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
):
    _client, db_name = request.getfixturevalue("isolated_test_environment")
    backend = _pg_backend(db_name)
    owner = WatchlistsDatabase(user_id="1", backend=backend)
    watchlist = owner.create_watchlist(name="News").id

    def monitor(db: WatchlistsDatabase, name: str, watchlist_id: int | None = None) -> int:
        return db.create_job(
            name=name,
            description=None,
            scope_json="{}",
            schedule_expr="0 8 * * *",
            schedule_timezone="UTC",
            active=True,
            max_concurrency=None,
            per_host_delay_ms=None,
            retry_policy_json=None,
            output_prefs_json=None,
            watchlist_id=watchlist_id,
        ).id

    mine = monitor(owner, "Refresh daily", watchlist)
    system = monitor(owner, "[System] Manual Source Refresh (Watchlist #1)", watchlist)
    # This owner has nothing to recover: only a manual refresh monitor.
    monitor(WatchlistsDatabase(user_id="2", backend=backend), "[System] Manual Source Refresh")

    # Every other filter binds its own value, so the order of the bound pattern matters.
    for filters in ({}, {"q": "Refresh", "watchlist_id": watchlist, "active": True}):
        scope = {"q": None, "limit": 10, "offset": 0, **filters}
        rows, total = owner.list_jobs(**scope)
        assert ([row.id for row in rows], total) == ([mine], 1)
        rows, total = owner.list_jobs(**scope, include_system=True)
        assert ({row.id for row in rows}, total) == ({mine, system}, 2)

    assert [job.id for job in owner.list_orphaned_scheduled_jobs()] == [mine]
    assert WatchlistsDatabase.list_shared_orphaned_schedule_owners(backend) == ["1"]
    assert owner.get_watchlist_summaries([watchlist])[watchlist]["monitors"] == 1

    run = backend.execute

    def execute(sql, params=None, **kwargs):
        # The overview also sends literal status patterns, which open PRs 5969 (TASK-17032) and 6059 bind.
        # Escape only those here; this does nothing once either is merged and can then go.
        if "Manual Source Refresh" not in sql and ("'paused%'" in sql or "'%error%'" in sql):
            sql = sql.replace("%", "%%")
        return run(sql, params, **kwargs)

    monkeypatch.setattr(backend, "execute", execute)
    for scope_id in (None, watchlist):
        assert owner.get_overview_summary(watchlist_id=scope_id)["jobs"]["total"] == 1
