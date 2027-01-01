"""Saved-view and output-preset replacement against independently connected native stores."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import ExitStack
from dataclasses import dataclass
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import watchlists
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, UniqueConstraintError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

pytestmark = pytest.mark.integration
HISTORICAL = "2001-05-06T12:00:00+00:00"


@pytest.fixture(params=["sqlite", "postgres"])
def connect(request, tmp_path):
    if request.param == "postgres":
        config = request.getfixturevalue("pg_database_config")
    else:
        config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "watchlists.db"))
    with ExitStack() as stack:

        def new_backend():
            backend = DatabaseBackendFactory.create_backend(config)
            stack.callback(backend.get_pool().close_all)
            return backend

        yield new_backend


@dataclass
class Preferences:
    db: WatchlistsDatabase
    watchlist_id: int | None

    def create(self, name, *, default=False):
        if self.watchlist_id is None:
            return self.db.create_output_preset(name=name, is_default=default)
        return self.db.create_item_saved_view(watchlist_id=self.watchlist_id, name=name, filters={}, is_default=default)

    def update(self, row, **fields):
        if self.watchlist_id is None:
            return self.db.update_output_preset(preset_id=row.id, fields=fields)
        return self.db.update_item_saved_view(watchlist_id=self.watchlist_id, view_id=row.id, fields=fields)

    def delete(self, row):
        if self.watchlist_id is None:
            return self.db.delete_output_preset(preset_id=row.id)
        return self.db.delete_item_saved_view(watchlist_id=self.watchlist_id, view_id=row.id)

    def rows(self):
        if self.watchlist_id is None:
            return self.db.list_output_presets()
        return self.db.list_item_saved_views(watchlist_id=self.watchlist_id)

    def defaults(self):
        return [row.name for row in self.rows() if row.is_default]


@pytest.fixture(params=["view", "preset"])
def scope(request, connect):
    db = WatchlistsDatabase("owner", backend=connect())
    watchlist_id = db.create_watchlist(name="Main").id if request.param == "view" else None
    return Preferences(db, watchlist_id)


def other_scope(scope, connect):
    other = WatchlistsDatabase("other", backend=connect())
    other_id = other.create_watchlist(name="Other").id if scope.watchlist_id is not None else None
    return Preferences(other, other_id)


def test_mounted_create_patch_and_list_return_the_scoped_default(scope):
    app = FastAPI()
    app.include_router(watchlists.router, prefix="/api/v1")
    app.dependency_overrides[watchlists.get_request_user] = lambda: SimpleNamespace(id=scope.db.user_id)
    app.dependency_overrides[watchlists.get_watchlists_db_for_user] = lambda: scope.db
    base = "/api/v1/watchlists"
    if scope.watchlist_id is None:
        path = base + "/job-output-presets"
        fields = {"id", "name", "description", "output_prefs", "is_default", "created_at", "updated_at"}
    else:
        path = f"{base}/{scope.watchlist_id}/item-views"
        fields = {"id", "watchlist_id", "name", "filters", "sort", "is_default", "created_at", "updated_at"}
    with TestClient(app) as client:
        original = client.post(path, json={"name": "Original", "is_default": True})
        next_item = client.post(path, json={"name": "Replacement"})
        assert original.status_code == next_item.status_code == 201
        assert set(original.json()) == fields
        updated = client.patch(f"{path}/{next_item.json()['id']}", json={"is_default": True})
        assert updated.status_code == 200 and updated.json()["is_default"] is True
        assert set(updated.json()) == fields
        missing = client.patch(f"{path}/999999", json={"is_default": True})
        assert missing.status_code == 404
        if scope.watchlist_id is None:
            assert client.post(path, json={"name": "replacement", "is_default": True}).status_code == 409
        listed = client.get(path)
        assert listed.status_code == 200
        assert [(item["name"], item["is_default"]) for item in listed.json()["items"]] == [
            ("Replacement", True),
            ("Original", False),
        ]


@pytest.mark.parametrize("operation", ["create", "update"])
def test_failed_final_write_preserves_previous_default(scope, connect, operation):
    old = scope.create("Original", default=True)
    # A real constraint rejects only the replacement's final promotion. Demotion
    # remains legal, and the other owner's name passes the preset preflight.
    other_scope(scope, connect).create("Rejected", default=True)
    if scope.watchlist_id is None:
        conflict_index = "CREATE UNIQUE INDEX test_reject ON watchlist_output_presets(name) WHERE is_default <> 0"
    else:
        conflict_index = "CREATE UNIQUE INDEX test_reject ON watchlist_item_saved_views(name) WHERE is_default <> 0"
    scope.db.backend.execute(conflict_index)
    standby = scope.create("Rejected") if operation == "update" else None
    with pytest.raises(UniqueConstraintError):
        if standby is None:
            scope.create("Rejected", default=True)
        else:
            scope.update(standby, is_default=True)
    assert scope.defaults() == ["Original"]
    assert next(row for row in scope.rows() if row.id == old.id) == old


@pytest.mark.parametrize("operation", ["create", "update"])
def test_demotion_only_changes_the_previous_default(scope, connect, operation):
    scope.create("Previous", default=True)
    scope.create("Unchanged")
    other = other_scope(scope, connect)
    other.create("Elsewhere", default=True)
    if scope.watchlist_id is not None:
        second = Preferences(scope.db, scope.db.create_watchlist(name="Other list").id)
        second.create("Independent", default=True)
        stamp = "UPDATE watchlist_item_saved_views SET updated_at = ?"
    else:
        second = None
        stamp = "UPDATE watchlist_output_presets SET updated_at = ?"
    standby = scope.create("Replacement") if operation == "update" else None
    scope.db.backend.execute(stamp, (HISTORICAL,))
    new = scope.update(standby, is_default=True) if standby else scope.create("Replacement", default=True)
    actual = {row.name: row for row in scope.rows()}
    assert new.is_default and scope.defaults() == ["Replacement"]
    assert actual["Previous"].updated_at != HISTORICAL
    assert actual["Unchanged"].updated_at == HISTORICAL
    assert other.rows()[0].is_default and other.rows()[0].updated_at == HISTORICAL
    if second:
        assert second.rows()[0].is_default and second.rows()[0].updated_at == HISTORICAL
    scope.update(new, is_default=False)
    assert scope.defaults() == []


def test_stale_promotion_does_not_clear_the_default(scope, connect, monkeypatch):
    scope.create("Original", default=True)
    removed = scope.create("Removed")
    peer = Preferences(WatchlistsDatabase("owner", backend=connect()), scope.watchlist_id)
    getter = "get_output_preset" if scope.watchlist_id is None else "get_item_saved_view"
    read = getattr(scope.db, getter)

    def read_before_concurrent_delete(**params):
        row = read(**params)
        assert peer.delete(removed)
        return row

    monkeypatch.setattr(scope.db, getter, read_before_concurrent_delete)
    with pytest.raises(KeyError):
        scope.update(removed, is_default=True)
    assert scope.defaults() == ["Original"]


@pytest.mark.parametrize("existing_default", [False, True])
@pytest.mark.parametrize("operation", ["create", "update"])
def test_two_successful_contenders_leave_one_default(scope, connect, monkeypatch, operation, existing_default):
    if existing_default:
        scope.create("Old", default=True)
    peer = Preferences(WatchlistsDatabase("owner", backend=connect()), scope.watchlist_id)
    candidates = [scope.create(name) for name in ("First", "Second")] if operation == "update" else [None, None]
    first_at_write = Event()
    second_started = Event()
    release_first = Event()
    execute = scope.db.backend.execute

    def hold_final_write(query, *args, **kwargs):
        sql = " ".join(query.lower().split())
        if sql.startswith("insert into watchlist_") or (
            sql.startswith("update watchlist_") and "set is_default = ?," in sql and "where id =" in sql
        ):
            first_at_write.set()
            if not release_first.wait(10):
                raise TimeoutError("first writer timed out")
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(scope.db.backend, "execute", hold_final_write)

    def replace(owner, index):
        if index == 1:
            second_started.set()
        if candidates[index] is None:
            return owner.create(("First", "Second")[index], default=True)
        return owner.update(candidates[index], is_default=True)

    with ThreadPoolExecutor(2) as writers:
        first = writers.submit(replace, scope, 0)
        try:
            assert first_at_write.wait(10)
            second = writers.submit(replace, peer, 1)
            assert second_started.wait(10)
            # The original unguarded switch lets the second writer finish in
            # this window. A correctly serialized setter waits for the first.
            try:
                second.result(timeout=0.35)
            except TimeoutError:
                pass
        finally:
            release_first.set()
        completed = [first.result(timeout=10), second.result(timeout=10)]
        assert {row.name for row in completed} == {"First", "Second"}
        assert all(row.is_default for row in completed)
    assert len(scope.defaults()) == 1
    assert scope.defaults()[0] in {"First", "Second"}


def test_historical_duplicate_defaults_keep_the_first_listed_row_and_all_timestamps(connect):
    backend = connect()
    # These are the original tables, before either scoped default index existed.
    identity = "BIGSERIAL PRIMARY KEY" if backend.backend_type == BackendType.POSTGRESQL else "INTEGER PRIMARY KEY"
    backend.create_tables(
        f"""
        CREATE TABLE watchlist_item_saved_views (
            id {identity}, user_id TEXT NOT NULL, watchlist_id INTEGER NOT NULL, name TEXT NOT NULL,
            filters_json TEXT NOT NULL, sort TEXT NOT NULL, is_default INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE watchlist_output_presets (
            id {identity}, user_id TEXT NOT NULL, name TEXT NOT NULL, description TEXT, output_prefs_json TEXT NOT NULL,
            is_default INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        """
    )
    dates = [HISTORICAL, "2002-02-01", "2002-02-01", "2001-01-01", "2003-01-01"]
    flags = [1, 1, 1, 1, 0]
    owners = ["owner", "owner", "owner", "other", "no default"]
    for index, (owner, date, flag) in enumerate(zip(owners, dates, flags, strict=True), start=1):
        params = (index, owner, str(index), flag, date, date)
        backend.execute(
            "INSERT INTO watchlist_item_saved_views (id, user_id, watchlist_id, name, filters_json, sort, is_default, created_at, updated_at) "
            "VALUES (?, ?, 10, ?, '{}', 'created_desc', ?, ?, ?)",
            params,
        )
        backend.execute(
            "INSERT INTO watchlist_output_presets (id, user_id, name, output_prefs_json, is_default, created_at, updated_at) "
            "VALUES (?, ?, ?, '{}', ?, ?, ?)",
            params,
        )
    backend.execute(
        "INSERT INTO watchlist_item_saved_views (id, user_id, watchlist_id, name, filters_json, sort, is_default, created_at, updated_at) "
        "VALUES (6, 'owner', 20, 'Other watchlist', '{}', 'created_desc', ?, ?, ?)",
        (1, HISTORICAL, HISTORICAL),
    )
    reopened = WatchlistsDatabase("owner", backend=connect())
    expected = [(i, flag, date, date) for i, (flag, date) in enumerate(zip([0, 0, 1, 1, 0], dates, strict=True), 1)]

    def snapshot(query):
        return [
            tuple(row[key] for key in ("id", "is_default", "created_at", "updated_at"))
            for row in backend.execute(query).rows
        ]

    views = "SELECT id, is_default, created_at, updated_at FROM watchlist_item_saved_views ORDER BY id"
    presets = "SELECT id, is_default, created_at, updated_at FROM watchlist_output_presets ORDER BY id"
    for _ in range(2):
        assert snapshot(views) == [*expected, (6, 1, HISTORICAL, HISTORICAL)]
        assert snapshot(presets) == expected
        reopened.ensure_schema()
    for write in (
        "UPDATE watchlist_item_saved_views SET is_default = ? WHERE id = 1",
        "UPDATE watchlist_output_presets SET is_default = ? WHERE id = 1",
    ):
        with pytest.raises(UniqueConstraintError):
            backend.execute(write, (1,))
