"""Real run scope selection over owner-scoped Watchlist stores."""

from __future__ import annotations

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists.pipeline import _select_sources_for_scope

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, tmp_path):
    if request.param == "sqlite":
        config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "scope.db"))
    else:
        config = request.getfixturevalue("pg_database_config")
    backend = DatabaseBackendFactory.create_backend(config)
    try:
        yield WatchlistsDatabase("7", backend=backend)
    finally:
        backend.get_pool().close_all()


def test_scope_union_preserves_precedence_and_ownership(store):
    def feed(n, tags=None, groups=None, active=True, db=store):
        return db.create_source(
            name=str(n), url=f"https://example.com/{n}", source_type="rss", tags=tags, group_ids=groups, active=active
        ).id

    other = WatchlistsDatabase("8", backend=store.backend)
    group = store.create_group("wanted", None, None).id
    group2 = store.create_group("second", None, None).id
    foreign_group = other.create_group("other", None, None).id
    explicit = feed(1)
    tagged = feed(2, ["Straße", "Two"])
    overlap = feed(3, ["Straße", "Two"], [group, group2])
    grouped = feed(4, ["Two"], [group2])
    feed(5, ["Straße"])
    feed(6, ["Straße", "Two"], [group], active=False)
    foreign = feed(7, ["Straße", "Two"], [foreign_group], db=other)
    unrelated = feed(8)
    # Even an old dangling link must not make another owner's group selectable.
    store.backend.execute("INSERT INTO source_groups (source_id, group_id) VALUES (?, ?)", (unrelated, foreign_group))
    scope = {
        "sources": [str(overlap), explicit, explicit, "bad", foreign, 2**100],
        "tags": ["STRASSE", "Two", "two"],
        "groups": [group2, group, foreign_group, 0, "bad"],
    }
    rows = _select_sources_for_scope(store, scope)
    assert [row.id for row in rows] == [overlap, explicit, tagged, grouped]
    assert sorted(rows[2].tags) == ["Straße", "Two"]
    assert _select_sources_for_scope(store, {"tags": ["unknown"], "sources": [explicit]}) == [rows[1]]
    assert _select_sources_for_scope(store, {"sources": ["invalid"]}) == []


def test_run_statistics_can_include_paused_but_not_disabled_sources(store):
    paused, disabled = [
        store.create_source(name=n, url=f"https://example.com/{n}", source_type="rss", active=False).id
        for n in ("paused", "disabled")
    ]
    store.update_source_scrape_meta(paused, status="paused:404", active=0)
    scope = {"sources": [disabled, paused]}
    assert _select_sources_for_scope(store, scope) == []
    assert [s.id for s in _select_sources_for_scope(store, scope, include_paused=True)] == [paused]


def test_deep_tied_scope_filters_inactive_and_batches_explicit_ids(tmp_path):
    import sqlite3
    from contextlib import closing

    path = tmp_path / "scope.db"
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path))
    )
    db = WatchlistsDatabase("7", backend=backend)
    try:
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.executemany(
                "INSERT INTO sources (user_id,name,url,source_type,active,created_at,updated_at) "
                "VALUES ('7', 'Feed', ?, 'rss', ?, '2026', '2026')",
                [(f"https://example.com/{i}", int(i < 10003)) for i in range(20005)],
            )
            conn.execute("INSERT INTO tags (user_id,name) VALUES ('7','one')")
            conn.execute("INSERT INTO groups (user_id,name) VALUES ('7','all')")
            conn.execute("INSERT INTO source_tags (source_id,tag_id) SELECT id,1 FROM sources")
            conn.execute("INSERT INTO source_groups (source_id,group_id) SELECT id,1 FROM sources")
        expected = list(range(10003, 0, -1))
        for scope in ({"tags": ["one"]}, {"groups": [1]}, {"sources": [10003], "tags": ["one"], "groups": [1]}):
            rows = _select_sources_for_scope(db, scope)
            assert [r.id for r in rows] == expected
            assert all(r.tags == ["one"] for r in rows)
        statements = []
        connection = backend.get_pool().get_connection()
        connection.set_trace_callback(statements.append)
        try:
            for count in (10, 2000):
                statements.clear()
                rows = _select_sources_for_scope(db, {"sources": list(range(count, 0, -1))})
                assert [r.id for r in rows] == list(range(count, 0, -1))
                reads = [s for s in statements if s.lstrip().upper().startswith(("SELECT", "WITH"))]
                assert 0 < len(reads) <= 2 + 2 * ((count + 899) // 900)
        finally:
            connection.set_trace_callback(None)
    finally:
        backend.get_pool().close_all()
