"""Source, monitor, and imported-watchlist identities survive concurrent undo and migration."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.exceptions import WatchlistSourceConflictError
from tldw_Server_API.tests.Watchlists import test_first_class_watchlists_api
from tldw_Server_API.tests.Watchlists.test_first_class_watchlists_db import _create_job, _create_source

watchlists_client = test_first_class_watchlists_api.client_with_user


@pytest.fixture(params=["sqlite", "postgres"])
def db(request, tmp_path):
    config = (
        request.getfixturevalue("pg_database_config")
        if request.param == "postgres"
        else DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "watchlists.db"))
    )
    backend = DatabaseBackendFactory.create_backend(config)
    pool = backend.get_pool()
    try:
        yield WatchlistsDatabase(user_id=123, backend=backend)
    finally:
        pool.close_all()


def test_source_type_conflict_preserves_membership_and_tags(db: WatchlistsDatabase) -> None:
    """A URL owned by a feed cannot be reused as a site in another watchlist."""
    first = db.create_watchlist(name="First")
    second = db.create_watchlist(name="Second")
    saved = _create_source(db, label="original", watchlist_id=first.id)

    with pytest.raises(WatchlistSourceConflictError):
        db.create_source(
            name="Not a site", url=saved.url, source_type="site", tags=["other"], watchlist_id=second.id
        )

    assert db.list_source_watchlist_ids(saved.id) == [first.id]
    assert db.get_source(saved.id).tags == ["news"]


def test_reused_source_reports_only_new_memberships(db: WatchlistsDatabase) -> None:
    """Creating a source and attaching a saved source have distinct outcomes."""
    first = db.create_watchlist(name="First")
    second = db.create_watchlist(name="Second")
    saved = _create_source(db, label="shared", watchlist_id=first.id)
    attached = _create_source(db, label="shared", watchlist_id=second.id)
    repeated = _create_source(db, label="shared", watchlist_id=second.id)

    assert (saved.was_created, saved.was_attached) == (True, True)
    assert (attached.was_created, attached.was_attached) == (False, True)
    assert (repeated.was_created, repeated.was_attached) == (False, False)
    assert saved.id == attached.id == repeated.id
    assert set(db.list_source_watchlist_ids(saved.id)) == {first.id, second.id}


def test_deleted_source_never_gives_a_replacement_its_membership_or_seen_state(db):
    first = db.create_watchlist(name="First")
    second = db.create_watchlist(name="Second")
    old = _create_source(db, label="old", watchlist_id=first.id)
    db.mark_seen_item(old.id, "old article")
    db.delete_source_reversible(old.id, undo_window_seconds=60)
    new = _create_source(db, label="new", watchlist_id=second.id)
    assert new.id != old.id
    assert db.list_source_watchlist_ids(new.id) == [second.id]
    assert not db.has_seen_item(new.id, "old article")
    assert db.restore_source(old.id).url == old.url
    assert db.list_source_watchlist_ids(old.id) == [first.id]
    assert db.has_seen_item(old.id, "old article")
    assert db.get_source(new.id).url == new.url


def test_deleted_monitor_never_gives_a_replacement_its_run_or_alert(db):
    w = db.create_watchlist(name="First")
    source = _create_source(db, label="feed", watchlist_id=w.id)
    old = _create_job(db, label="old", source_id=source.id, watchlist_id=w.id)
    run = db.create_run(old.id, status="finished")
    db.backend.execute(
        "INSERT INTO watchlist_content_alerts (user_id,watchlist_id,rule_id,item_id,run_id,job_id,source_id,"
        "severity,matched_text,dedupe_key,status,created_at) "
        "VALUES ('123',?,1,1,?,?,?,'low','test','old-alert','unread','2025-01-01')",
        (w.id, run.id, old.id, source.id),
    )
    db.delete_job_reversible(old.id, undo_window_seconds=60)
    new = _create_job(db, label="new", source_id=source.id, watchlist_id=w.id)
    assert new.id != old.id
    assert db.backend.execute("SELECT COUNT(*) FROM scrape_runs WHERE job_id=?", (new.id,)).scalar == 0
    assert db.backend.execute("SELECT COUNT(*) FROM watchlist_content_alerts WHERE job_id=?", (new.id,)).scalar == 0
    assert db.restore_job(old.id).name == old.name
    assert db.get_job(new.id).name == new.name


@pytest.mark.asyncio
@pytest.mark.parametrize("resource", ["source", "job"])
async def test_preexisting_occupied_tombstones_cannot_overwrite_current_rows(db, resource):
    from tldw_Server_API.app.api.v1.endpoints import watchlists
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

    w = db.create_watchlist(name="First")
    if resource == "source":
        old = _create_source(db, label="old", watchlist_id=w.id)
        db.delete_source_reversible(old.id, undo_window_seconds=60)
        db.backend.execute(
            "INSERT INTO sources(id,user_id,name,url,source_type,active,created_at,updated_at) "
            "VALUES (?,'123','replacement','https://example.com/new','rss',1,'2025-01-01','2025-01-01')",
            (old.id,),
        )
        get, restore = db.get_source, db.restore_source
    else:
        old = _create_job(db, label="old", source_id=1, watchlist_id=w.id)
        db.delete_job_reversible(old.id, undo_window_seconds=60)
        db.backend.execute(
            "INSERT INTO scrape_jobs(id,user_id,name,active,created_at,updated_at) "
            "VALUES (?,'123','replacement',1,'2025-01-01','2025-01-01')",
            (old.id,),
        )
        get, restore = db.get_job, db.restore_job
    with pytest.raises(ValueError, match="conflict"):
        restore(old.id)
    assert get(old.id).name == "replacement"
    delete = db.delete_source_reversible if resource == "source" else db.delete_job_reversible
    with pytest.raises(ValueError, match="conflict"):
        delete(old.id, undo_window_seconds=60)
    assert get(old.id).name == "replacement"
    routes = (
        (watchlists.restore_source, watchlists.delete_source)
        if resource == "source"
        else (watchlists.restore_job, watchlists.delete_job)
    )
    for route in routes:
        with pytest.raises(HTTPException) as failure:
            await route(old.id, current_user=User(id=123, username="owner", is_active=True), db=db)
        assert failure.value.status_code == 409


def test_default_identity_survives_rename_and_only_migrates_newly_unscoped_content(db, monkeypatch, watchlists_client):
    from tldw_Server_API.app.api.v1.API_Deps.Watchlists_DB_Deps import get_watchlists_db_for_user

    default = db.ensure_default_watchlist()
    db.update_watchlist(default.id, {"name": "My import"})
    scoped_list = db.create_watchlist(name="Explicit")
    scoped = _create_source(db, label="scoped", watchlist_id=scoped_list.id)
    legacy = _create_source(db, label="legacy", watchlist_id=scoped_list.id)
    db.backend.execute("DELETE FROM watchlist_sources WHERE source_id=?", (legacy.id,))
    monitor = _create_job(db, label="monitor", source_id=legacy.id, watchlist_id=scoped_list.id)
    db.backend.execute("UPDATE scrape_jobs SET watchlist_id=NULL WHERE id=?", (monitor.id,))

    assert db.ensure_default_watchlist_for_unscoped_content().id == default.id
    assert db.ensure_default_watchlist().id == default.id
    assert db.get_job(monitor.id).watchlist_id == default.id
    assert db.list_source_watchlist_ids(legacy.id) == [default.id]
    assert db.list_source_watchlist_ids(scoped.id) == [scoped_list.id]
    statements = []
    original = db.backend.execute

    def capture(sql, *args, **kwargs):
        statements.append(sql.lstrip().split()[0].upper())
        return original(sql, *args, **kwargs)

    monkeypatch.setattr(db.backend, "execute", capture)
    monkeypatch.setitem(watchlists_client.app.dependency_overrides, get_watchlists_db_for_user, lambda: db)
    response = watchlists_client.get("/api/v1/watchlists")
    assert response.status_code == 200, response.text
    assert {row["id"] for row in response.json()["items"]} == {default.id, scoped_list.id}
    assert db.list_source_watchlist_ids(scoped.id) == [scoped_list.id]
    assert set(statements) == {"SELECT"}


def test_concurrent_default_and_source_restore_share_stable_identities(db):
    start = Barrier(2)

    def default():
        start.wait(timeout=10)
        return db.ensure_default_watchlist().id

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(default) for _ in range(2)]
        left, right = [future.result(timeout=20) for future in futures]
    assert left == right
    assert db.list_watchlists(status=None, limit=10, offset=0)[1] == 1

    old = _create_source(db, label="old", watchlist_id=left)
    db.delete_source_reversible(old.id, undo_window_seconds=60)

    def create_or_restore(restore):
        start.wait(timeout=10)
        if restore:
            return db.restore_source(old.id)
        return _create_source(db, label="new", watchlist_id=left)

    with ThreadPoolExecutor(max_workers=2) as pool:
        restored, created = list(pool.map(create_or_restore, [True, False]))
    assert restored.id == old.id and restored.url == old.url
    assert created.id != restored.id and db.get_source(created.id).url == created.url


def test_existing_file_reserves_expired_and_ambiguous_ids_at_upgrade(tmp_path):
    config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "legacy.sqlite"))
    backend = DatabaseBackendFactory.create_backend(config)
    try:
        backend.create_tables("""
            CREATE TABLE deleted_sources(user_id TEXT NOT NULL, source_id INTEGER NOT NULL, payload_json TEXT NOT NULL,
                deleted_at TEXT NOT NULL, expires_at TEXT NOT NULL, PRIMARY KEY(user_id, source_id));
            CREATE TABLE deleted_jobs(user_id TEXT NOT NULL, job_id INTEGER NOT NULL, payload_json TEXT NOT NULL,
                deleted_at TEXT NOT NULL, expires_at TEXT NOT NULL, PRIMARY KEY(user_id, job_id));
            CREATE TABLE watchlist_sources(watchlist_id INTEGER NOT NULL, source_id INTEGER NOT NULL,
                created_at TEXT NOT NULL, UNIQUE(watchlist_id,source_id));
        """)
        payload = '{"name":"history","url":"https://example.com/history","source_type":"rss"}'
        for owner, expiry in (("123", "2999-01-01T00:00:00+00:00"), ("456", "2000-01-01T00:00:00+00:00")):
            backend.execute("INSERT INTO deleted_sources VALUES (?, 98, ?, '1999-01-01', ?)", (owner, payload, expiry))
        backend.execute("INSERT INTO deleted_jobs VALUES ('123', 73, '{}', '1999-01-01', '2000-01-01T00:00:00+00:00')")
        backend.execute("INSERT INTO watchlist_sources VALUES (100, 104, '1999-01-01')")
        db = WatchlistsDatabase(user_id=123, backend=backend)
        with pytest.raises(KeyError, match="expired"):
            db.restore_job(73)
        # Purging the other owner's expired tombstone cannot disambiguate its historical references.
        other = WatchlistsDatabase(user_id=456, backend=backend)
        with pytest.raises(KeyError, match="expired"):
            other.restore_source(98)
        with pytest.raises(ValueError, match="conflict"):
            db.restore_source(98)
        w = db.create_watchlist(name="New")
        new = _create_source(db, label="new", watchlist_id=w.id)
        assert new.id > 104
        assert _create_job(db, label="new", source_id=new.id, watchlist_id=w.id).id > 73
        assert backend.execute("SELECT COUNT(*) FROM deleted_sources WHERE source_id=98 AND user_id='123'").scalar == 1
        assert (
            backend.execute("SELECT COUNT(*) FROM watchlist_sources WHERE source_id=104 AND watchlist_id=100").scalar
            == 1
        )
    finally:
        backend.get_pool().close_all()


def test_legacy_renamed_import_destination_is_adopted(db):
    default = db.ensure_default_watchlist()
    db.update_watchlist(default.id, {"name": "Legacy feeds"})
    # A pre-migration account had the generated description and objective but no ID mapping.
    db.backend.execute("DELETE FROM watchlist_defaults WHERE user_id=?", (db.user_id,))
    custom = db.create_watchlist(name="Imported Watchlist", description="custom collection")
    assert db.ensure_default_watchlist().id == default.id
    assert db.get_watchlist(custom.id).description == "custom collection"


def test_postgres_import_reseeds_serials_above_retained_history(pg_database_config):
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    try:
        db = WatchlistsDatabase(user_id=123, backend=backend)
        w = db.create_watchlist(name="Scope")
        first = _create_source(db, label="first", watchlist_id=w.id)
        _create_job(db, label="first", source_id=first.id, watchlist_id=w.id)
        old = _create_source(db, label="deleted", watchlist_id=w.id)
        old_job = _create_job(db, label="deleted", source_id=old.id, watchlist_id=w.id)
        db.delete_source_reversible(old.id, undo_window_seconds=60)
        db.delete_job_reversible(old_job.id, undo_window_seconds=60)
        # The content importer syncs serials from live parent rows alone.
        for table in ("sources", "scrape_jobs"):
            backend.execute(f"SELECT setval(pg_get_serial_sequence('{table}', 'id'), 2, false)")
        db.ensure_schema()
        replacement = _create_source(db, label="new", watchlist_id=w.id)
        assert replacement.id > old.id
        assert _create_job(db, label="new", source_id=replacement.id, watchlist_id=w.id).id > old_job.id
        backend.execute("SELECT setval(pg_get_serial_sequence('sources','id'), 127, true)")
        db.ensure_schema()
        assert _create_source(db, label="future", watchlist_id=w.id).id == 128
    finally:
        backend.get_pool().close_all()


def test_postgres_same_url_create_wins_during_source_restore(pg_database_config, monkeypatch):
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    try:
        db = WatchlistsDatabase(user_id=123, backend=backend)
        w = db.create_watchlist(name="Scope")
        old = _create_source(db, label="same-url", watchlist_id=w.id)
        db.delete_source_reversible(old.id, undo_window_seconds=60)
        execute = backend.execute
        with ThreadPoolExecutor(max_workers=1) as pool:

            def interleave(sql, *args, **kwargs):
                if sql.lstrip().startswith("INSERT INTO sources") and "last_scraped_at" in sql:
                    pool.submit(_create_source, db, label="same-url", watchlist_id=w.id).result(timeout=10)
                return execute(sql, *args, **kwargs)

            monkeypatch.setattr(backend, "execute", interleave)
            with pytest.raises(ValueError, match="source_restore_url_conflict"):
                db.restore_source(old.id)
        assert db.get_source_by_url(old.url).id != old.id
        assert backend.execute("SELECT COUNT(*) FROM deleted_sources WHERE source_id=?", (old.id,)).scalar == 1
    finally:
        backend.get_pool().close_all()


def test_legacy_scopes_reserve_sparse_source_ids_without_exhausting_allocator(db):
    w = db.create_watchlist(name="Existing")
    _create_job(db, label="live", source_id=2, watchlist_id=w.id)
    archived = _create_job(db, label="archived", source_id=4, watchlist_id=w.id)
    db.delete_job_reversible(archived.id, undo_window_seconds=60)
    other = _create_job(db, label="sparse", source_id=9223372036854775807, watchlist_id=w.id)
    db.backend.execute("UPDATE scrape_jobs SET scope_json='bad json' WHERE id=?", (other.id,))
    _create_job(db, label="max", source_id=9223372036854775807, watchlist_id=w.id)
    # Existing pre-upgrade databases have no record of the old selector reservations.
    db.backend.execute("DROP TABLE IF EXISTS watchlist_legacy_source_ids")
    db.ensure_schema()
    ids = [_create_source(db, label=str(index), watchlist_id=w.id).id for index in range(3)]
    assert ids == [1, 3, 5]


@pytest.mark.postgres
def test_postgres_watchlist_defaults_enforces_forced_owner_rls(pg_restricted_backend) -> None:
    """watchlist_defaults enforces ENABLE+FORCE owner RLS under a non-superuser role."""
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    backend = pg_restricted_backend
    first = WatchlistsDatabase(9301, backend=backend)
    second = WatchlistsDatabase(9302, backend=backend)

    flags = backend.execute(
        "SELECT relrowsecurity, relforcerowsecurity FROM pg_class "
        "WHERE oid = 'watchlist_defaults'::regclass"
    ).first
    assert flags == {"relrowsecurity": True, "relforcerowsecurity": True}

    with scoped_context(user_id=9301):
        first_default = first.ensure_default_watchlist()
        visible_first = backend.execute("SELECT user_id, watchlist_id FROM watchlist_defaults").rows
        assert visible_first == [{"user_id": "9301", "watchlist_id": first_default.id}]

    with scoped_context(user_id=9302):
        second_default = second.ensure_default_watchlist()
        visible_second = backend.execute("SELECT user_id, watchlist_id FROM watchlist_defaults").rows
        assert visible_second == [{"user_id": "9302", "watchlist_id": second_default.id}]
        with pytest.raises(DatabaseError):
            backend.execute(
                "INSERT INTO watchlist_defaults (user_id, watchlist_id) VALUES (?, ?)",
                ("9301", second_default.id),
            )

    with scoped_context(user_id=None):
        assert backend.execute("SELECT user_id FROM watchlist_defaults").rows == []
