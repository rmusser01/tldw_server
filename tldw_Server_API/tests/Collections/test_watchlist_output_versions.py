"""Native per-owner/run output version allocation and legacy upgrades."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.backends import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import reset_managed_sqlite_backends
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def stores(request, tmp_path: Path):
    config = (
        request.getfixturevalue("pg_database_config")
        if request.param == "postgres"
        else DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "shared.db"))
    )
    with ExitStack() as cleanup:

        def open_owner(owner):
            backend = DatabaseBackendFactory.create_backend(config)
            if backend.backend_type == BackendType.SQLITE:
                cleanup.callback(reset_managed_sqlite_backends, backends=[backend])
            else:
                cleanup.callback(backend.get_pool().close_all)
            return CollectionsDatabase.from_backend(owner, backend)

        yield open_owner


def seed(backend, owner, run_id, title, metadata, deleted=False, connection=None):
    backend.execute(
        "INSERT INTO outputs (user_id, run_id, title, type, format, storage_path, created_at, metadata_json, deleted) "
        "VALUES (?, ?, ?, 'briefing', 'md', ?, '2020-01-01', ?, ?)",
        (owner, run_id, title, title, metadata, deleted),
        connection=connection,
    )


def test_concurrent_reservations_are_scoped_and_never_repeat(stores):
    owners = [stores("a") for _ in range(4)]
    before = Barrier(len(owners))

    def reserve(db):
        before.wait(timeout=10)
        return [db.allocate_watchlist_output_version(18) for _ in range(4)]

    with ThreadPoolExecutor(max_workers=len(owners)) as pool:
        chunks = list(pool.map(reserve, owners))
    assert sorted(v for chunk in chunks for v in chunk) == list(range(1, 17))
    assert stores("b").allocate_watchlist_output_version(18) == owners[0].allocate_watchlist_output_version(19) == 1
    assert stores("a").allocate_watchlist_output_version(18) == 17


def test_legacy_upgrade_seeds_once_and_allocation_does_not_read_output_bodies(stores, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.watchlist_output_versions import ensure_output_versions

    db = stores("a")
    backend = db.backend
    with backend.transaction() as conn:
        if backend.backend_type == BackendType.POSTGRESQL:
            backend.execute("DROP TRIGGER record_watchlist_output_version ON outputs", connection=conn)
        else:
            backend.execute("DROP TRIGGER record_watchlist_output_version_insert", connection=conn)
            backend.execute("DROP TRIGGER record_watchlist_output_version_update", connection=conn)
        backend.execute("DROP TABLE watchlist_output_versions", connection=conn)
        for i in range(405):
            seed(backend, "a", 8, str(i), '{"large":"' + ("x" * 500) + '","version":' + str(i) + "}", connection=conn)
        for i, bad in enumerate(("not-json", "{}", "null", "[]", '{"version":"800oops"}', '{"version":-9}')):
            seed(backend, "a", 8, f"bad-{i}", bad, connection=conn)
        seed(backend, "a", 8, "archived", '{"version":" +520 "}', deleted=True, connection=conn)
        seed(backend, "b", 8, "foreign", '{"version":7000}', connection=conn)
        seed(backend, "a", 9, "other-run", '{"version":9000}', connection=conn)
    migration_queries = []
    raw_execute = backend.execute

    def record_migration(sql, *args, **kwargs):
        result = raw_execute(sql, *args, **kwargs)
        migration_queries.append((sql, result.rows))
        return result

    with monkeypatch.context() as monitor:
        monitor.setattr(backend, "execute", record_migration)
        ensure_output_versions(backend)
    assert len(migration_queries) < 20
    assert all(not any("metadata_json" in row for row in rows) for _, rows in migration_queries)
    backend.execute("DELETE FROM outputs WHERE user_id=? AND run_id=?", ("a", 8))
    trace = []
    original = backend.execute

    def tracked(sql, *args, **kwargs):
        trace.append(sql)
        return original(sql, *args, **kwargs)

    with monkeypatch.context() as monitor:
        monitor.setattr(backend, "execute", tracked)
        assert db.allocate_watchlist_output_version(8) == 521
        assert db.allocate_watchlist_output_version(8) == 522
    assert len(trace) == 2 and not any("metadata_json" in sql.lower() for sql in trace)
    assert stores("b").allocate_watchlist_output_version(8) == 7001
    assert db.allocate_watchlist_output_version(9) == 9001


def test_late_versioned_writes_and_removals_preserve_the_high_water(stores):
    db = stores("a")
    assert db.allocate_watchlist_output_version(1) == 1
    seed(db.backend, "a", 1, "imported", '{"version":20}')
    db.backend.execute(
        "UPDATE outputs SET metadata_json=? WHERE user_id=? AND title=?", ('{"version":"34"}', "a", "imported")
    )
    db.backend.execute("UPDATE outputs SET deleted=? WHERE user_id=? AND title=?", (True, "a", "imported"))
    assert db.allocate_watchlist_output_version(1) == 35
    db.backend.execute("DELETE FROM outputs WHERE user_id=? AND title=?", ("a", "imported"))
    assert db.allocate_watchlist_output_version(1) == 36


def test_exhausted_run_never_wraps_or_restarts_at_one(stores):
    db = stores("a")
    seed(db.backend, "a", 1, "last", '{"version":"9223372036854775807"}')
    with pytest.raises(DatabaseError, match="exhausted"):
        db.allocate_watchlist_output_version(1)
    assert db.allocate_watchlist_output_version(2) == 1


def test_legacy_number_formats_are_normalized_consistently(stores):
    db = stores("a")
    for run, (raw, expected) in enumerate(
        (
            ('" +1_234 "', 1235),
            ('"7__00"', 1),
            ("42.9", 43),
            ("true", 2),
            ("null", 1),
        ),
        start=1,
    ):
        seed(db.backend, "a", run, f"case-{run}", '{"version":' + raw + "}")
        assert db.allocate_watchlist_output_version(run) == expected
    seed(db.backend, "a", 100, "excessive", '{"version":"1' + "0" * 50 + '"}')
    with pytest.raises(DatabaseError, match="exhausted"):
        db.allocate_watchlist_output_version(100)


@pytest.mark.postgres
def test_pg_metadata_only_update_skips_version_ledger_under_serving_role(pg_restricted_backend):
    """Updating outputs.metadata_json without increasing version must not require ledger RLS."""
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    with scoped_context(user_id=77, is_admin=False):
        db = CollectionsDatabase.from_backend("77", pg_restricted_backend)
        seed(pg_restricted_backend, "77", 42, "initial", '{"version": 3, "delivery": "pending"}')

    # Unscoped / admin metadata-only update (same user_id, run_id, and version <= 3) must succeed.
    pg_restricted_backend.execute(
        "UPDATE outputs SET metadata_json = ? WHERE user_id = ? AND run_id = ?",
        ('{"version": 3, "delivery": "sent"}', "77", 42),
    )
    with scoped_context(user_id=77, is_admin=False):
        assert db.allocate_watchlist_output_version(42) == 4
