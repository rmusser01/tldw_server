"""Cross-engine regressions for literal Watchlist counts and bounded item triage."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.tests.Watchlists.test_watchlist_items_triage_db import _seed_review_queue

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def db(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[WatchlistsDatabase]:
    config = (
        request.getfixturevalue("pg_database_config")
        if request.param == "postgres"
        else DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "items.db"))
    )
    backend = DatabaseBackendFactory.create_backend(config)
    try:
        yield WatchlistsDatabase(user_id="124", backend=backend)
    finally:
        backend.get_pool().close_all()


def test_literal_counts_and_batch_scope(db):
    seeded = _seed_review_queue(db)
    item = seeded["newer"]
    watchlist_id = seeded["watchlist"].id
    db.backend.execute(
        "UPDATE scraped_items SET title = ?, summary = ?, content = ?, queued_for_briefing = 1 WHERE id = ?",
        ("100% complete", "one_two", r"folder\entry", item.id),
    )
    rule = db.create_content_alert_rule(
        watchlist_id=watchlist_id, name="Progress", rule_kind="keyword", pattern="complete", severity="high"
    )
    db.create_content_alert(
        watchlist_id=watchlist_id,
        rule_id=rule.id,
        item_id=item.id,
        run_id=item.run_id,
        job_id=item.job_id,
        source_id=item.source_id,
        severity="high",
        title="Progress",
        snippet="100% complete",
        matched_text="complete",
        evidence={"field": "title"},
        dedupe_key="progress",
    )
    for term in ("%", "_", "\\", "complete", "% complete"):
        for scope in ({}, {"has_alert": True, "alert_severity": "high", "status": "ingested", "job_id": item.job_id}):
            rows, total = db.list_items(watchlist_id=watchlist_id, search=term, **scope)
            counts = db.get_item_smart_counts(watchlist_id=watchlist_id, search=term, queue_run_id=item.run_id, **scope)
            assert [r.id for r in rows] == [item.id]
            assert (counts["all"], counts["queued"], counts["reviewed"]) == (total, 1, 1)
    counts = db.get_item_smart_counts(watchlist_id=watchlist_id, queue_run_id=item.run_id + 1, search="%")
    assert (counts["all"], counts["queued"]) == (1, 0)
    for restrictions in ({"status": "failed"}, {"has_alert": False}, {"alert_severity": "low"}):
        assert db.get_item_smart_counts(watchlist_id=watchlist_id, search="_", **restrictions)["all"] == 0
    result = db.batch_update_items(
        watchlist_id=watchlist_id, scope={"q": "%", "alert_rule_id": rule.id}, reviewed=False
    )
    assert result["changed_ids"] == [item.id]


def _seed_batch(db: WatchlistsDatabase, count: int) -> tuple[int, list[int]]:
    """Make large bodies, all at one time so descending ID breaks filter ties."""
    seed = _seed_review_queue(db)
    first = seed["older"]
    db.backend.execute_many(
        "INSERT INTO scraped_items (run_id,job_id,source_id,url,title,content,status,created_at) VALUES (?,?,?,?,?,?,?,?)",
        [
            (
                first.run_id,
                first.job_id,
                first.source_id,
                f"https://example.test/{i}",
                "batch",
                "x" * 4096,
                "ingested",
                "2026-05-16T00:00:00Z",
            )
            for i in range(count)
        ],
    )
    ids = db.backend.execute(
        "SELECT id FROM scraped_items WHERE job_id = ? AND title = ? ORDER BY id", (first.job_id, "batch")
    ).rows
    assert len(ids) == count
    return seed["watchlist"].id, [r["id"] for r in ids]


def test_batch_reads_and_writes_are_bounded(db, monkeypatch):
    watchlist_id, ids = _seed_batch(db, 501)
    execute = db.backend.execute
    calls = []

    def measure(sql, *args, **kwargs):
        result = execute(sql, *args, **kwargs)
        calls.append(len(result.rows))
        assert len(calls) <= 6
        for row in result.rows:
            assert "content" not in row and "summary" not in row
        return result

    monkeypatch.setattr(db.backend, "execute", measure)
    one = db.batch_update_items(watchlist_id=watchlist_id, item_ids=[ids[0]], reviewed=True)
    assert one["changed_ids"] == ids[:1]
    assert calls == [1, 1, 0]
    calls.clear()
    many = db.batch_update_items(watchlist_id=watchlist_id, item_ids=ids[1:], reviewed=True)
    assert many["changed_ids"] == ids[1:]
    assert calls == [1, 500, 0]
    calls.clear()
    filtered = db.batch_update_items(watchlist_id=watchlist_id, scope={"search": "batch"}, reviewed=False)
    assert filtered["capped"] and filtered["changed_ids"] == ids[:0:-1]
    assert calls == [1, 501, 0]


def test_batch_failure_rolls_back_all_prior_changes(db, monkeypatch):
    watchlist_id, ids = _seed_batch(db, 501)
    execute = db.backend.execute

    writes = 0

    def fail_after_write(sql, *args, **kwargs):
        nonlocal writes
        if sql.strip().startswith("UPDATE scraped_items"):
            writes += 1
            if writes == 2:
                raise RuntimeError("interrupted")
        return execute(sql, *args, **kwargs)

    monkeypatch.setattr(db.backend, "execute", fail_after_write)
    with pytest.raises(RuntimeError, match="interrupted"):
        db.batch_update_items(watchlist_id=watchlist_id, item_ids=ids, reviewed=True, limit=501)
    assert execute("SELECT COUNT(*) FROM scraped_items WHERE title = ? AND reviewed = 1", ("batch",)).scalar == 0


def test_simultaneous_batch_reclassification_and_scope(db):
    seed = _seed_review_queue(db)
    other = _seed_review_queue(WatchlistsDatabase(user_id="125", backend=db.backend))
    watchlist_id = seed["watchlist"].id
    changed = seed["older"].id
    same = seed["newer"].id
    outsider = other["older"].id
    gate = Barrier(2)

    def update() -> dict[str, Any]:
        gate.wait(timeout=10)
        return db.batch_update_items(
            watchlist_id=watchlist_id,
            item_ids=[same, outsider, changed, changed, 999999, 999998],
            reviewed=True,
            limit=4,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = sorted(
            [future.result(timeout=20) for future in (pool.submit(update), pool.submit(update))],
            key=lambda r: -r["changed"],
        )
    for result in (first, second):
        assert result["failed_ids"] == [outsider, 999999]
        assert result["matched_ids"] == [same, changed]
        assert result["capped"]
    assert first["changed_ids"] == [changed] and first["unchanged_ids"] == [same]
    assert second["changed_ids"] == [] and second["unchanged_ids"] == [same, changed]
