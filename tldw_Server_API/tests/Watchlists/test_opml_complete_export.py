"""Watchlist source hydration and OPML export against private on-disk SQLite."""

import sqlite3
import tempfile
from contextlib import closing

import pytest
from defusedxml import ElementTree
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import watchlists
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import (
    _SOURCE_TAG_BATCH_CHUNK,
    WatchlistsDatabase,
)


@pytest.fixture
def store(tmp_path):
    filename = tmp_path / "feeds.db"
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(filename)))
    try:
        yield WatchlistsDatabase("7", backend=backend), filename
    finally:
        backend.get_pool().close_all()


def seed_sources(path, records):
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executemany(
            "INSERT INTO sources (user_id, name, url, source_type, active, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            records,
        )


def test_full_export_through_http_includes_every_selected_feed(store):
    db, path = store
    seed_sources(path, (("7", "Site", f"https://example.com/s/{i}", "site", 1, "2026", "2026") for i in range(10_000)))
    # Same timestamps force an ID tie-break; names and query strings must survive XML escaping.
    source_count = 700
    feed_urls = [f"https://example.com/feed/{i}?a=1&b=2" for i in range(source_count)]
    seed_sources(
        path, (("7", 'Research & "Notes"', url, "rss", i % 2, "2025", "2025") for i, url in enumerate(feed_urls))
    )
    seed_sources(path, [("9", "Other", "https://example.com/other", "rss", 1, "2026", "2026")])
    app = FastAPI()
    app.include_router(watchlists.router, prefix="/api/v1")
    app.dependency_overrides[watchlists.get_watchlists_db_for_user] = lambda: db
    app.dependency_overrides[watchlists.get_request_user] = lambda: User(id=7, username="reader")
    with TestClient(app) as client:
        response = client.get("/api/v1/watchlists/sources/export")
    assert response.status_code == 200  # nosec B101
    outlines = ElementTree.fromstring(response.content).findall("body/outline")
    assert [item.attrib["xmlUrl"] for item in outlines] == feed_urls[::-1]  # nosec B101
    assert {item.attrib["text"] for item in outlines} == {'Research & "Notes"'}  # nosec B101


@pytest.mark.parametrize("reader", ["list", "watchlist", "group"])
@pytest.mark.parametrize("count", [1, 100, _SOURCE_TAG_BATCH_CHUNK + 1])
def test_source_tag_lookup_count_does_not_grow_per_row(store, reader, count):
    db, path = store
    watchlist_id = db.create_watchlist(name="Reading").id
    group_id = db.create_group("Reading", None, None).id
    seed_sources(path, (("7", "RSS", f"https://example.com/{i}", "rss", 1, "2026", "2026") for i in range(count)))
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("INSERT INTO source_groups (group_id,source_id) SELECT ?,id FROM sources", (group_id,))
        conn.execute(
            "INSERT INTO watchlist_sources (watchlist_id,source_id,created_at) SELECT ?,id,'2026' FROM sources",
            (watchlist_id,),
        )
    db.set_source_tags(1, ["Great", "Straße"])
    statements = []
    connection = db.backend.get_pool().get_connection()
    connection.set_trace_callback(statements.append)
    try:
        if reader == "list":
            rows, total = db.list_sources(q=None, tag_names=None, limit=count, offset=0)
        elif reader == "watchlist":
            rows, total = db.list_watchlist_sources(watchlist_id, limit=count, offset=0)
        else:
            rows = db.list_sources_by_group_ids([group_id], limit=count)
            total = len(rows)
    finally:
        connection.set_trace_callback(None)
    assert total == count  # nosec B101
    assert {row.id: sorted(row.tags) for row in rows} == {
        i: ["Great", "Straße"] if i == 1 else [] for i in range(1, count + 1)
    }  # nosec B101
    tag_reads = [query for query in statements if "JOIN tags" in query]
    batches = (count + _SOURCE_TAG_BATCH_CHUNK - 1) // _SOURCE_TAG_BATCH_CHUNK
    selects = [query for query in statements if query.lstrip().upper().startswith("SELECT")]
    assert len(tag_reads) == batches  # nosec B101
    assert len(selects) == {"list": 2, "watchlist": 3, "group": 1}[reader] + batches  # nosec B101


def test_export_reads_a_statement_snapshot_during_changes(store):
    db, path = store
    feed_urls = [f"https://example.com/{i}" for i in range(510)]
    seed_sources(path, (("7", "Feed", url, "rss", 1, "2025", "2025") for url in feed_urls))
    with closing(db.iter_opml_sources(None, None)) as export:
        first = next(export)
        with closing(sqlite3.connect(path)) as writer, writer:
            writer.execute("UPDATE sources SET source_type='site' WHERE url=?", (feed_urls[1],))
            writer.execute("UPDATE sources SET name='Updated' WHERE url=?", (feed_urls[0],))
        remaining = list(export)
    assert [row["url"] for row in [first, *remaining]] == feed_urls[::-1]  # nosec B101
    assert remaining[-1]["name"] == "Feed"  # nosec B101
    fresh = list(db.iter_opml_sources(None, None))
    assert len(fresh) == 509 and fresh[-1]["name"] == "Updated"  # nosec B101


async def test_large_export_bounds_memory_and_releases_spool_on_disconnect(store):
    import tracemalloc

    from starlette.requests import ClientDisconnect

    db, path = store
    title = "Books & Stories " * 20
    seed_sources(path, (("7", title, f"https://example.com/{i}", "rss", 1, "2025", "2025") for i in range(8000)))
    tracemalloc.start()
    try:
        response = await watchlists.export_sources_opml(
            tag=None,
            group=None,
            type=None,
            watchlist_id=None,
            target_user_id=None,
            current_user=User(id=7, username="reader"),
            db=db,
        )
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    length = int(response.headers["Content-Length"])
    assert length > 6_000_000 and peak < length // 2  # nosec B101
    assert response.document.fileno() >= 0  # nosec B101
    # A client holding the completed spool must not pin a SQLite read snapshot.
    with closing(sqlite3.connect(path, timeout=0)) as writer:
        writer.execute("UPDATE sources SET name='Changed' WHERE id=1")
        writer.commit()
        assert writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0  # nosec B101

    async def disconnect_after_headers(message):
        if message["type"] == "http.response.body":
            assert 0 < len(message["body"]) <= 64 * 1024  # nosec B101
            raise OSError("test client disconnected")

    with pytest.raises(ClientDisconnect):
        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, None, disconnect_after_headers)
    assert response.document.closed  # nosec B101


def test_admin_selected_owner_and_group_activity_are_preserved(store, monkeypatch):
    db, path = store
    other = WatchlistsDatabase("8", backend=db.backend)
    monkeypatch.setenv("WATCHLIST_SHARING_MODE", "admin_cross_user")
    monkeypatch.setattr(WatchlistsDatabase, "for_user", lambda owner: other if owner == 8 else db)
    source_group = other.create_group("Chosen", None, None).id
    seed_sources(
        path,
        [
            ("7", "Mine", "https://example.com/mine", "rss", 1, "2026", "2026"),
            ("8", "Yes", "https://example.com/yes", "rss", 1, "2026", "2026"),
            ("8", "Inactive", "https://example.com/inactive", "rss", 0, "2026", "2026"),
            ("8", "Missing tag", "https://example.com/missing", "rss", 1, "2026", "2026"),
        ],
    )
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "INSERT INTO source_groups (group_id,source_id) SELECT ?,id FROM sources WHERE user_id='8'", (source_group,)
        )
    other.set_source_tags(2, ["Straße", "Daily"])
    other.set_source_tags(3, ["Straße", "Daily"])
    other.set_source_tags(4, ["Daily"])
    app = FastAPI()
    app.include_router(watchlists.router, prefix="/api/v1")
    admin = User(id=7, username="reader", roles=["admin"])
    app.dependency_overrides[watchlists.get_watchlists_db_for_user] = lambda: db
    app.dependency_overrides[watchlists.get_request_user] = lambda: admin
    with TestClient(app) as client:

        def exported(**filters):
            r = client.get("/api/v1/watchlists/sources/export", params={"target_user_id": 8, **filters})
            assert r.status_code == 200  # nosec B101
            return [node.attrib["text"] for node in ElementTree.fromstring(r.content).findall("body/outline")]

        assert exported(tag=["STRASSE", "DAILY"]) == ["Inactive", "Yes"]  # nosec B101
        assert exported(tag=["STRASSE", "DAILY"], group=source_group, type="RSS") == ["Yes"]  # nosec B101
        assert exported(type="site") == []  # nosec B101
        assert exported(tag=["absent"]) == []  # nosec B101


@pytest.mark.integration
def test_postgres_export_cursor_and_tag_hydration(pg_database_config):
    from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend

    backend = PostgreSQLBackend(pg_database_config)
    try:
        db = WatchlistsDatabase("7", backend=backend)
        with backend.transaction() as conn:
            backend.execute(
                "INSERT INTO sources (user_id,name,url,source_type,created_at,updated_at) "
                "SELECT '7','PG', 'https://example.com/' || i, 'rss','2025','2025' FROM generate_series(1,300) AS g(i)",
                connection=conn,
            )
        db.set_source_tags(1, ["Daily"])
        assert len(list(db.iter_opml_sources(None, None))) == 300  # nosec B101
        assert list(db.iter_opml_sources(["daily"], None)) == [{"name": "PG", "url": "https://example.com/1"}]  # nosec B101
        assert db.list_sources(None, ["daily"], 10, 0)[0][0].tags == ["Daily"]  # nosec B101
    finally:
        backend.get_pool().close_all()


async def test_spool_write_failure_closes_cursor_and_tempfile_before_response(store, monkeypatch):
    db, _ = store
    closed = []
    output = tempfile.SpooledTemporaryFile(mode="w+b")

    def selected(*args, watchlist_id=None):
        try:
            yield {"name": "Feed", "url": "https://example.com/feed"}
        finally:
            closed.append(True)

    write = output.write

    def fail_on_outline(data):
        if b"<outline " in data:
            raise OSError("simulated temporary storage failure")
        return write(data)

    monkeypatch.setattr(db, "iter_opml_sources", selected)
    monkeypatch.setattr(output, "write", fail_on_outline)
    monkeypatch.setattr(tempfile, "SpooledTemporaryFile", lambda **kwargs: output)
    with pytest.raises(OSError, match="temporary storage"):
        await watchlists.export_sources_opml(
            tag=None,
            group=None,
            type=None,
            watchlist_id=None,
            target_user_id=None,
            current_user=User(id=7, username="reader"),
            db=db,
        )
    assert closed and output.closed  # nosec B101
