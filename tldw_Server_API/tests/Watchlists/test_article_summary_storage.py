"""Persistence checks for generated summaries, separate from feed excerpts."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

pytestmark = pytest.mark.unit


@pytest.fixture
def db(tmp_path: Path) -> Iterator[WatchlistsDatabase]:
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "watchlists.db"))
    )
    try:
        yield WatchlistsDatabase(user_id=1, backend=backend)
    finally:
        backend.get_pool().close_all()


def _article(db: WatchlistsDatabase) -> int:
    job = db.create_job(
        name="Digest",
        description=None,
        scope_json="{}",
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=0,
        retry_policy_json=None,
        output_prefs_json=None,
    )
    run = db.create_run(job.id, status="queued")
    return db.record_scraped_item(
        run_id=run.id,
        job_id=job.id,
        source_id=10,
        media_id=None,
        media_uuid=None,
        url="https://example.org/post",
        title="Article",
        summary="Feed excerpt",
        content="Full text",
        published_at=None,
        tags=["science"],
        status="ingested",
    ).id


def test_summary_reads_and_writes_are_owner_scoped_and_fingerprint_specific(db: WatchlistsDatabase) -> None:
    other = WatchlistsDatabase(user_id=2, backend=db.backend)
    first, second = _article(db), _article(other)
    keys = {first: "v1", second: "v1"}
    db.save_article_summaries({first: ("v1", "mine"), second: ("v1", "wrong")})
    assert other.get_article_summaries(keys) == {}
    other.save_article_summaries({first: ("v1", "wrong"), second: ("v1", "theirs")})
    assert db.get_article_summaries(keys) == {first: "mine"}
    assert other.get_article_summaries(keys) == {second: "theirs"}
    db.save_article_summaries({first: ("v2", "new")})
    db.save_article_summaries({first: ("v3", "  ")})
    assert db.get_article_summaries(keys) == {}
    assert db.get_article_summaries({first: "v2"}) == {first: "new"}


def test_legacy_items_upgrade_and_id_reuse_does_not_recover_deleted_summary(db: WatchlistsDatabase) -> None:
    item_id = _article(db)
    original = db.get_item(item_id)
    db.ensure_schema_once()
    db.backend.execute("ALTER TABLE scraped_items DROP COLUMN article_summary_fingerprint")
    db.backend.execute("ALTER TABLE scraped_items DROP COLUMN article_summary_text")
    db.backend.execute("ALTER TABLE scraped_items DROP COLUMN article_summary_user_id")
    db.backend.execute("ALTER TABLE scraped_items DROP COLUMN article_summary_job_created_at")
    db.ensure_schema_once()
    assert db.get_item(item_id) == original
    assert db.get_article_summaries({item_id: "v1"}) == {}
    db.save_article_summaries({item_id: ("v1", "generated")})
    assert db.get_article_summaries({item_id: "v1"}) == {item_id: "generated"}
    db.backend.execute("DELETE FROM scraped_items WHERE id = ?", (item_id,))
    replacement = _article(db)
    assert replacement == item_id
    assert db.get_article_summaries({replacement: "v1"}) == {}


@pytest.mark.parametrize("new_owner", [1, 2])
def test_reused_job_id_does_not_revive_an_orphaned_summary(db: WatchlistsDatabase, new_owner: int) -> None:
    original = db.get_item(_article(db))
    original_created = db.get_job(original.job_id).created_at
    keys = {original.id: "v1"}
    db.save_article_summaries({original.id: ("v1", "old job")})
    assert db.delete_job(original.job_id)
    assert db.get_article_summaries(keys) == {}
    replacement = WatchlistsDatabase(user_id=new_owner, backend=db.backend)
    # Model an imported legacy row even if the allocator now prevents ID reuse.
    # Change only one part of the cache identity in each case.
    created = "2000-01-01T00:00:00Z" if new_owner == 1 else original_created
    db.backend.execute(
        "INSERT INTO scrape_jobs (id, user_id, name, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        (original.job_id, str(new_owner), "Replacement", created, created),
    )
    assert replacement.get_job(original.job_id).created_at == created
    assert replacement.get_article_summaries(keys) == {}


def test_simultaneous_writes_keep_complete_summary_and_independent_item_edits(db: WatchlistsDatabase) -> None:
    item_id = _article(db)
    original = db.get_item(item_id)
    barrier = Barrier(3, timeout=10)

    def write(version: str) -> None:
        worker = WatchlistsDatabase(user_id=1, backend=db.backend)
        barrier.wait()
        worker.save_article_summaries({item_id: (version, f"text-{version}")})

    with ThreadPoolExecutor(max_workers=2) as pool:
        writes = [pool.submit(write, version) for version in ("v1", "v2")]
        barrier.wait()
        db.update_item_flags(item_id, reviewed=True, queued_for_briefing=True, status="edited")
        for future in writes:
            future.result(timeout=15)
    assert db.get_item(item_id) == replace(original, reviewed=1, queued_for_briefing=1, status="edited")
    hits = [db.get_article_summaries({item_id: version}) for version in ("v1", "v2")]
    assert hits in ([{item_id: "text-v1"}, {}], [{}, {item_id: "text-v2"}])


def test_large_outputs_use_bounded_queries_and_batched_updates(db: WatchlistsDatabase) -> None:
    first = db.get_item(_article(db))
    backend = db.backend
    with backend.transaction() as connection:
        backend.execute_many(
            "INSERT INTO scraped_items (run_id, job_id, source_id, status, created_at) VALUES (?, ?, ?, ?, ?)",
            [(first.run_id, first.job_id, first.source_id, first.status, first.created_at)] * 1049,
            connection=connection,
        )
    keys = {i: f"v{i}" for i in range(1, 1051)}
    entries = {i: (key, f"text {i}") for i, key in keys.items()}
    with (
        patch.object(backend, "execute", wraps=backend.execute) as execute,
        patch.object(backend, "execute_many", wraps=backend.execute_many) as batches,
    ):
        db.save_article_summaries({})
        assert db.get_article_summaries({}) == {}
        assert not execute.called and not batches.called
        db.save_article_summaries(entries)
        assert 1 < batches.call_count <= 6
        assert max(len(call.args[1]) for call in batches.call_args_list) <= 500
        assert db.get_article_summaries(keys) == {i: text for i, (_, text) in entries.items()}
        assert 1 < execute.call_count <= 6
        assert max(len(call.args[1]) for call in execute.call_args_list) <= 999
