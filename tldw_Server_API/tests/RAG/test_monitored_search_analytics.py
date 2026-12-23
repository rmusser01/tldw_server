"""End-to-end contracts for the RAG search dashboard and event retention."""
from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.RAG.rag_service import analytics_db, analytics_system


@pytest.fixture(params=["sqlite", "postgres"])
def system(request, tmp_path, monkeypatch):
    """Use the normal asynchronous store over an isolated native database."""
    path = str(tmp_path / "analytics.sqlite")
    config = (DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=path)
              if request.param == "sqlite" else request.getfixturevalue("pg_database_config"))
    backend = DatabaseBackendFactory.create_backend(config)
    db = analytics_db.AnalyticsDatabase(path, backend=backend)
    monkeypatch.setattr(analytics_system, "get_analytics_db", lambda _: db)
    try:
        yield analytics_system.UnifiedFeedbackSystem(analytics_db_path=path)
    finally:
        backend.get_pool().close_all()


@pytest.mark.asyncio
async def test_existing_and_new_monitored_searches_reach_dashboard_once(system):
    store = system.analytics
    db = store.db
    db.record_search({"query": "same", "results_count": 6, "response_time_ms": 30, "cache_hit": False,
                      "error_occurred": True})
    db.record_event({"event_type": "search", "query_hash": "previous-version",
                     "metrics": {"results_count": 4, "latency_ms": 12.5, "cache_hit": True}})
    for hit, latency in [(True, 22.5), (False, 35)]:
        await system.record_search("same", results_count=3, cache_hit=hit, latency_ms=latency)
    expected = {"total_searches": 4, "avg_response_time": 25, "avg_results": 4,
                "cache_hit_rate": 50, "error_rate": 25}
    for _ in range(2):
        assert (await system.get_analytics_dashboard())["search_analytics"] == expected
    with db.transaction() as conn:
        events = db._fetchall(conn, "SELECT event_type FROM analytics_events ORDER BY id")
    assert [row["event_type"] for row in events] == ["search", "search", "performance", "search", "performance"]


@pytest.mark.asyncio
async def test_retention_handles_mixed_timestamps_and_preserves_the_cutoff(system, monkeypatch):
    now = datetime(2026, 6, 10, 15, 0, 0, 400000)
    cutoff = now - timedelta(days=7)

    class FixedClock(datetime):
        @classmethod
        def utcnow(cls):
            return now

        @classmethod
        def now(cls, tz=None):
            return now if tz is None else now.replace(tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(analytics_db, "datetime", FixedClock)
    store = system.analytics
    db = store.db
    for kind, sep in [("search", "T"), ("feedback", " ")]:
        for delta in [-timedelta(microseconds=1), timedelta(), timedelta(microseconds=1)]:
            db.record_event({"event_type": kind, "query_hash": str(delta.total_seconds()),
                             "timestamp": (cutoff + delta).isoformat(sep=sep), "metrics": {}})
    with db.transaction() as conn:
        db._execute(conn, "INSERT INTO feedback_analytics(timestamp, session_hash, query_hash) VALUES (?, ?, ?)",
                    ((cutoff - timedelta(days=1)).isoformat(), "s", "q"))
        db._execute(conn, "INSERT INTO feedback_analytics(timestamp, session_hash, query_hash) VALUES (?, ?, ?)",
                    ((cutoff + timedelta(hours=1)).isoformat(sep=" "), "new", "q"))
    assert await store.cleanup_old_data(days_to_keep=7) == 3
    assert await store.cleanup_old_data(days_to_keep=7) == 0
    with db.transaction() as conn:
        rows = db._fetchall(conn, "SELECT event_type, query_hash FROM analytics_events ORDER BY id")
    assert [(row["event_type"], row["query_hash"]) for row in rows] == [
        (kind, delta) for kind in ("search", "feedback") for delta in ("0.0", "1e-06")
    ]

@pytest.mark.asyncio
async def test_bad_historical_metrics_do_not_hide_other_searches(system):
    db = system.analytics.db
    for metrics in ("broken json", 'null', '{"latency_ms":"invalid","cache_hit":"true"}'):
        db.record_event({"event_type": "search", "metrics": metrics})
    await system.record_search("a real query", 6, True, 12.75)
    stats = (await system.get_analytics_dashboard())["search_analytics"]
    assert stats == {"total_searches": 4, "avg_response_time": 12.75, "avg_results": 6,
                     "cache_hit_rate": 25, "error_rate": 0}


def test_event_retention_uses_the_time_index(system):
    db = system.analytics.db
    expression, bound = db._timestamp_window(datetime(2026, 6, 3))
    with db.transaction() as conn:
        if db.backend_type == BackendType.SQLITE:
            prefix = "EXPLAIN QUERY PLAN"
        else:
            # A small fixture table otherwise costs less to scan than to look up.
            db._execute(conn, "SET LOCAL enable_seqscan TO OFF")
            prefix = "EXPLAIN"
        rows = db._fetchall(
            conn,
            f"{prefix} DELETE FROM analytics_events WHERE timestamp < ? AND {expression} < ?",  # nosec B608
            ("2026-06-05", bound),
        )
    assert "idx_events_time" in str(rows)


@pytest.mark.asyncio
async def test_offset_searches_and_out_of_range_samples_preserve_the_dashboard(system):
    db = system.analytics.db
    timestamp = datetime.now(timezone(timedelta(hours=9))).replace(microsecond=123456)
    db.record_event({"event_type": "search", "timestamp": timestamp.isoformat(),
                     "metrics": '{"latency_ms":1e400,"results_count":1e400,"cache_hit":true}'})
    await system.record_search("fresh", results_count=7, cache_hit=False, latency_ms=14)
    with db.transaction() as conn:
        stored = db._fetchone(conn, "SELECT timestamp FROM analytics_events ORDER BY id LIMIT 1")["timestamp"]
    if isinstance(stored, str):
        stored = datetime.fromisoformat(stored)
    assert stored == timestamp.astimezone(timezone.utc).replace(tzinfo=None)
    assert (await system.get_analytics_dashboard())["search_analytics"] == {
        "total_searches": 2, "avg_response_time": 14, "avg_results": 7,
        "cache_hit_rate": 50, "error_rate": 0,
    }

@pytest.mark.asyncio
@pytest.mark.parametrize("sample", [1e308, float.fromhex("0x1.fffffffffffffp+1023"), 1e-310])
async def test_dashboard_averages_finite_samples_even_if_their_sum_overflows(system, sample):
    for _ in range(5):
        system.analytics.db.record_event({"event_type": "search", "metrics": {
            "latency_ms": sample, "results_count": sample,
        }})
    stats = (await system.get_analytics_dashboard())["search_analytics"]
    assert stats["total_searches"] == 5
    for field in ("avg_response_time", "avg_results"):
        assert float(stats[field]) == pytest.approx(sample, rel=1e-14, abs=0)


def test_reopening_legacy_sqlite_with_a_noncalendar_timestamp(tmp_path):
    import sqlite3

    path = tmp_path / "legacy.sqlite"
    with sqlite3.connect(path) as legacy:
        legacy.execute("CREATE TABLE analytics_events (id INTEGER PRIMARY KEY, timestamp TIMESTAMP, "
                       "event_type TEXT NOT NULL, query_hash TEXT, metrics TEXT)")
        legacy.execute("INSERT INTO analytics_events VALUES (1, 'now', 'search', NULL, '{}')")
    config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path))
    backend = DatabaseBackendFactory.create_backend(config)
    try:
        db = analytics_db.AnalyticsDatabase(str(path), backend=backend)
        assert db.get_analytics_summary()["search_analytics"]["total_searches"] == 0
        assert db.cleanup_old_data() == 0
    finally:
        backend.get_pool().close_all()

def test_same_day_report_window_filters_both_legacy_timestamp_formats(system):
    cutoff = datetime(2026, 1, 2, 12)
    db = system.analytics.db
    with db.transaction() as conn:
        for offset in (-1, 0, 1):
            stamp = cutoff + timedelta(microseconds=offset)
            for sep in (" ", "T"):
                db._execute(conn, "INSERT INTO search_analytics(timestamp, query_hash, results_count) VALUES (?, ?, ?)",
                            (stamp.isoformat(sep=sep), "legacy", 1))
                db._execute(conn, "INSERT INTO analytics_events(timestamp, event_type, metrics) VALUES (?, ?, ?)",
                            (stamp.isoformat(sep=sep), "search", '{"results_count":3}'))
        summary = db._search_stats(conn, cutoff)
    assert summary["total_searches"] == 4
    assert summary["avg_results"] == 2
