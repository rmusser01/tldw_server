"""Tests for batched watchlist source-tag enrichment and source fetches (TASK-13515).

``WatchlistsDatabase._fetch_tags_for_source_ids`` replaces the per-source
``SELECT t.name FROM source_tags st JOIN tags t ...`` loops in the three
source listing methods, and ``get_sources_by_ids`` replaces per-id
``get_source`` loops in the report / check-now endpoint paths, so a listing
of N sources issues one batched tags JOIN query instead of N.

Coverage:
- Statement counts: 100-source pages issue at most (COUNT + page + 1 tags
  batch) statements for ``list_sources`` / ``list_watchlist_sources``, and at
  most (page + 1 tags batch) for ``list_sources_by_group_ids``.
- Parity: batched tag lists are identical (values AND order) to the
  per-source ``get_source`` fetch, including sources without tags, missing
  IDs and duplicate IDs.
- Limits: ``list_sources_by_group_ids`` honors ``limit``/``offset`` and caps
  unbounded listings at a documented default (500).
- ``get_sources_by_ids`` returns the same rows as N x ``get_source`` and
  issues no query for empty input.
- ``check-now`` fetches sources with batched calls (no per-id ``get_source``).
"""

from __future__ import annotations

import asyncio
import inspect
from typing import Any

import pytest

from tldw_Server_API.app.api.v1.endpoints import watchlists as watchlists_endpoints
from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import SourcesCheckNowRequest
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.tests.perf.query_counting import count_statements

pytestmark = [pytest.mark.unit, pytest.mark.performance]

MISSING_SOURCE_ID = 999_999

# 1 statement per 900-id chunk stays below SQLite's 999 host-parameter limit.
_TAG_BATCH_CHUNK = 900


@pytest.fixture
def db(tmp_path) -> WatchlistsDatabase:
    """A real WatchlistsDatabase on a temp SQLite file, closed after the test."""
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "watchlists_123.db"))
    )
    database = WatchlistsDatabase(user_id=123, backend=backend)
    yield database
    try:
        backend.get_pool().close_all()
    except Exception:
        _ = None


def _make_sources(
    db: WatchlistsDatabase,
    count: int,
    tags_for=None,
    *,
    active: bool = True,
    url_prefix: str = "",
) -> list[int]:
    """Create ``count`` sources, returning their IDs.

    Tags are inserted in non-sorted order on purpose so ordering parity with
    the per-source fetch is actually exercised. ``url_prefix`` keeps batches
    distinct: create_source is idempotent on (user_id, url).
    """
    if tags_for is None:
        def tags_for(i: int) -> list[str]:
            return [f"zeta_{i}", f"alpha_{i}", f"mid_{i}"] if i % 2 == 0 else []

    ids: list[int] = []
    for i in range(count):
        row = db.create_source(
            name=f"Source {i:04d}",
            url=f"https://example.com/{url_prefix}{i:04d}/rss.xml",
            source_type="rss",
            active=active,
            settings_json=None,
            tags=tags_for(i),
            group_ids=[],
        )
        ids.append(int(row.id))
    return ids


class TestListPageStatementCounts:
    def test_list_sources_100_rows_at_most_3_statements(self, db) -> None:
        _make_sources(db, 100)

        conn = db.backend.get_pool().get_connection()
        with count_statements(conn) as counter:
            rows, total = db.list_sources(q=None, tag_names=None, limit=100, offset=0)

        assert total == 100
        assert len(rows) == 100
        # COUNT + page SELECT + one batched tags SELECT.
        assert counter.count <= 3

    def test_list_watchlist_sources_100_rows_at_most_4_statements(self, db) -> None:
        watchlist = db.ensure_default_watchlist()
        _make_sources(db, 100)

        conn = db.backend.get_pool().get_connection()
        with count_statements(conn) as counter:
            rows, total = db.list_watchlist_sources(int(watchlist.id), limit=100, offset=0)

        assert total == 100
        assert len(rows) == 100
        # existence check + COUNT + page SELECT + one batched tags SELECT.
        assert counter.count <= 4

    def test_list_sources_by_group_ids_100_rows_at_most_2_statements(self, db) -> None:
        group = db.create_group(name="g1", description=None, parent_group_id=None)
        for i in range(100):
            db.create_source(
                name=f"Group Source {i:04d}",
                url=f"https://example.com/group/{i:04d}/rss.xml",
                source_type="rss",
                active=True,
                settings_json=None,
                tags=["news", "research"] if i % 3 == 0 else None,
                group_ids=[int(group.id)],
            )

        conn = db.backend.get_pool().get_connection()
        with count_statements(conn) as counter:
            rows = db.list_sources_by_group_ids([int(group.id)], limit=100)

        assert len(rows) == 100
        # page SELECT + one batched tags SELECT.
        assert counter.count <= 2


class TestTagParity:
    def test_batched_tags_match_per_source_fetch(self, db) -> None:
        ids = _make_sources(db, 6)
        # Duplicates and a missing ID must behave exactly like the per-source path.
        lookup = [ids[0], ids[0], *ids[1:], MISSING_SOURCE_ID]

        batch = db._fetch_tags_for_source_ids(lookup)
        for sid in ids:
            expected = db.get_source(sid).tags
            assert batch.get(sid) == expected
            # Insertion-order parity with the per-source query (pinned by the
            # companion activity-event tests); NOT sorted.
        assert batch.get(MISSING_SOURCE_ID, []) == []

    def test_list_sources_enrichment_matches_get_source_tags(self, db) -> None:
        ids = _make_sources(db, 8)

        rows, _total = db.list_sources(q=None, tag_names=None, limit=8, offset=0)

        by_id = {int(r.id): r for r in rows}
        assert set(by_id) == set(ids)
        for sid in ids:
            assert by_id[sid].tags == db.get_source(sid).tags

    def test_empty_ids_return_empty_map_without_querying(self, db) -> None:
        conn = db.backend.get_pool().get_connection()
        with count_statements(conn) as counter:
            result = db._fetch_tags_for_source_ids([])
        assert result == {}
        assert counter.count == 0

    def test_batches_chunk_at_900_ids(self, db) -> None:
        ids = _make_sources(db, 1)
        conn = db.backend.get_pool().get_connection()
        tag_row = conn.execute(
            "SELECT id, name FROM tags WHERE user_id = ? LIMIT 1", ("123",)
        ).fetchone()
        assert tag_row is not None
        tag_id = int(tag_row["id"])
        expected_tag = str(tag_row["name"])
        # 900 extra fake source IDs -> 901 unique IDs -> 2 chunks.
        fake_ids = [500_000 + i for i in range(900)]
        conn.execute("BEGIN")
        conn.executemany(
            "INSERT INTO source_tags (source_id, tag_id) VALUES (?, ?)",
            [(fid, tag_id) for fid in fake_ids],
        )
        conn.execute("COMMIT")

        with count_statements(conn) as counter:
            batch = db._fetch_tags_for_source_ids([*ids, *fake_ids])

        assert counter.count_matching("SELECT st.source_id") == 2
        for fid in fake_ids:
            assert batch.get(fid) == [expected_tag]


class TestGroupListingLimit:
    def test_group_listing_respects_limit_and_offset(self, db) -> None:
        group = db.create_group(name="g1", description=None, parent_group_id=None)
        for i in range(7):
            db.create_source(
                name=f"Group Source {i:04d}",
                url=f"https://example.com/group/{i:04d}/rss.xml",
                source_type="rss",
                active=True,
                settings_json=None,
                tags=None,
                group_ids=[int(group.id)],
            )
        expected_default = db.list_sources_by_group_ids([int(group.id)], limit=100)

        page_one = db.list_sources_by_group_ids([int(group.id)], limit=3)
        page_two = db.list_sources_by_group_ids([int(group.id)], limit=3, offset=3)

        assert len(page_one) == 3
        assert len(page_two) == 3
        assert [int(r.id) for r in page_one] == [int(r.id) for r in expected_default[:3]]
        assert [int(r.id) for r in page_two] == [int(r.id) for r in expected_default[3:6]]

    def test_group_listing_default_limit_is_500(self) -> None:
        param = inspect.signature(WatchlistsDatabase.list_sources_by_group_ids).parameters
        assert param["limit"].default == 500
        assert param["offset"].default == 0


class TestGetSourcesByIds:
    def test_matches_per_source_fetch(self, db) -> None:
        ids = _make_sources(db, 5)
        # Set a non-null last_success_at to verify full column parity with get_source.
        db.backend.execute(
            "UPDATE sources SET last_success_at = ? WHERE id = ?",
            ("2026-04-01T12:34:56Z", ids[0]),
        )

        batch = db.get_sources_by_ids([ids[0], ids[0], *ids[1:], MISSING_SOURCE_ID])

        assert set(batch) == set(ids)
        assert batch[ids[0]].last_success_at == "2026-04-01T12:34:56Z"
        for sid in ids:
            per_source = db.get_source(sid)
            assert batch[sid] == per_source

    def test_empty_ids_return_empty_map_without_querying(self, db) -> None:
        conn = db.backend.get_pool().get_connection()
        with count_statements(conn) as counter:
            result = db.get_sources_by_ids([])
        assert result == {}
        assert counter.count == 0


class TestCheckNowBatchedFetch:
    def test_check_now_single_batched_fetch(self, db, monkeypatch) -> None:
        active_ids = _make_sources(db, 2, active=True)
        inactive_ids = _make_sources(db, 1, active=False, tags_for=lambda i: [], url_prefix="inactive/")

        async def _fake_run(*args: Any, **kwargs: Any) -> dict[str, int]:
            return {"run_id": 7}

        # The endpoint reaches the pipeline through its module, so the run is
        # stubbed where it lives rather than on the endpoint module.
        import tldw_Server_API.app.core.Watchlists.pipeline as watchlists_pipeline

        monkeypatch.setattr(watchlists_pipeline, "run_watchlist_job", _fake_run)

        calls = {"get_source": 0, "batch": 0}
        orig_get_source = db.get_source
        orig_batch = getattr(db, "get_sources_by_ids", None)

        def _counting_get_source(source_id: int):
            calls["get_source"] += 1
            return orig_get_source(source_id)

        def _counting_batch(source_ids):
            calls["batch"] += 1
            return orig_batch(source_ids)

        db.get_source = _counting_get_source  # type: ignore[method-assign]
        if orig_batch is not None:
            db.get_sources_by_ids = _counting_batch  # type: ignore[method-assign]

        request_ids = [*active_ids, *inactive_ids, MISSING_SOURCE_ID]
        response = asyncio.run(
            watchlists_endpoints.check_sources_now(
                SourcesCheckNowRequest(source_ids=request_ids),
                current_user=type("User", (), {"id": 123, "tenant_id": None})(),
                db=db,
            )
        )

        by_id = {int(item.source_id): item for item in response.items}
        for sid in active_ids:
            assert by_id[sid].status == "ok"
            assert by_id[sid].run_id == 7
        for sid in inactive_ids:
            assert by_id[sid].status == "inactive"
        assert by_id[MISSING_SOURCE_ID].status == "not_found"
        assert response.success == 2
        assert response.failed == 2
        # Pre-run existence check + post-run status refresh, both batched.
        assert calls["get_source"] == 0
        assert calls["batch"] == 2
