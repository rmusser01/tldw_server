"""Durability of actual AuthNZ SQLite upgrades and rollbacks, including old schemas."""

import json
import os
import sqlite3
import subprocess  # nosec B404 - isolated native SQLite worker/crash tests
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier, Event

import pytest

from tldw_Server_API.app.core.AuthNZ import migrations as auth
from tldw_Server_API.app.core.DB_Management.migrations import Migration, MigrationManager
from tldw_Server_API.app.core.Infrastructure.distributed_lock import (
    LockAcquisitionError,
    _active_lease_check,
    acquire_migration_lock,
)


def sql(path, statement, args=()):
    with closing(sqlite3.connect(path)) as conn, conn:
        return conn.execute(statement, args).fetchall()


def snapshot(path):
    with closing(sqlite3.connect(path)) as conn:
        return list(conn.iterdump())


def version(path):
    return sql(path, "SELECT COALESCE(MAX(version), 0) FROM schema_migrations")[0][0]


def reject_marker(path, target, *, delete=False):
    event, row = ("DELETE", "OLD") if delete else ("INSERT", "NEW")
    sql(
        path,
        f"CREATE TRIGGER reject_marker BEFORE {event} ON schema_migrations "  # nosec B608 - fixture constants
        f"WHEN {row}.version={int(target)} BEGIN SELECT RAISE(ABORT, 'rejected marker'); END",
    )


def archived_api_keys(path):
    MigrationManager(path)
    sql(path, "CREATE TABLE users(id INTEGER PRIMARY KEY)")
    sql(
        path,
        "CREATE TABLE api_keys(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), "
        "key_hash TEXT UNIQUE NOT NULL, scope TEXT DEFAULT 'read')",
    )
    sql(path, "CREATE TABLE audit_ref(id INTEGER PRIMARY KEY REFERENCES api_keys(id) ON DELETE CASCADE)")
    sql(path, "INSERT INTO users VALUES (1)")
    sql(path, "INSERT INTO api_keys(id, user_id, key_hash) VALUES (7, 1, 'existing')")
    sql(path, "INSERT INTO audit_ref VALUES (7)")
    sql(path, "INSERT INTO schema_migrations VALUES (84, 'archived', '2025-01-01')")


@pytest.fixture(autouse=True)
def native_sqlite_lock(monkeypatch):
    monkeypatch.setattr(auth, "redis_url_env", lambda: None)


@pytest.mark.parametrize("step", [1, 35, 85])
def test_failed_upgrade_marker_restores_ddl_data_and_rebuilt_table_then_retries(tmp_path, step):
    path = tmp_path / "auth.sqlite"
    if step == 85:
        archived_api_keys(path)
    else:
        auth.apply_authnz_migrations(path, step - 1)
    if step == 35:
        # Billing tables were retired on fresh installations. Historical ones still receive this backfill.
        sql(path, "CREATE TABLE subscription_plans(id INTEGER PRIMARY KEY, limits_json TEXT)")
        sql(path, "INSERT INTO subscription_plans VALUES (1, ?)", (json.dumps({"storage_gb": 3}),))
    reject_marker(path, step)
    before = snapshot(path)
    with pytest.raises(sqlite3.IntegrityError, match="rejected marker"):
        auth.apply_authnz_migrations(path, step)
    assert snapshot(path) == before  # nosec B101 - pytest assertion
    sql(path, "DROP TRIGGER reject_marker")
    auth.apply_authnz_migrations(path, step)
    auth.apply_authnz_migrations(path, step)
    assert version(path) == step  # nosec B101 - pytest assertion
    if step == 35:
        assert json.loads(sql(path, "SELECT limits_json FROM subscription_plans")[0][0]) == {"storage_mb": 3072}  # nosec B101 - pytest assertion
    if step == 85:
        assert next(row[4] for row in sql(path, "PRAGMA table_info(api_keys)") if row[1] == "scope") is None  # nosec B101 - pytest assertion
        assert sql(path, "SELECT id FROM audit_ref") == [(7,)]  # nosec B101 - pytest assertion


def test_failed_down_marker_keeps_reversible_schema_and_rows(tmp_path):
    path = tmp_path / "auth.sqlite"
    auth.apply_authnz_migrations(path, 3)
    sql(path, "INSERT INTO users (username,email,password_hash) VALUES ('local','local@example.test','unused')")
    sql(path, "INSERT INTO api_keys(user_id,key_hash) VALUES (1,'persist')")
    reject_marker(path, 3, delete=True)
    before = snapshot(path)
    with pytest.raises(sqlite3.IntegrityError, match="rejected marker"):
        auth.rollback_authnz_migrations(path, 2)
    assert snapshot(path) == before  # nosec B101 - pytest assertion
    sql(path, "DROP TRIGGER reject_marker")
    auth.rollback_authnz_migrations(path, 1)
    assert version(path) == 1  # nosec B101 - pytest assertion
    assert sql(path, "SELECT username FROM users") == [("local",)]  # nosec B101 - pytest assertion


def child_env():
    return {**os.environ, "REDIS_URL": "", "TEST_MODE": "1", "PYTHONPATH": str(Path(__file__).resolve().parents[4])}


def test_public_rollback_cli_reports_irreversibility_and_preserves_permission(tmp_path):
    path = tmp_path / "auth.sqlite"
    auth.apply_authnz_migrations(path, 88)
    sql(
        path,
        "DELETE FROM role_permissions WHERE permission_id IN (SELECT id FROM permissions WHERE name='prompts.read')",
    )
    sql(path, "DELETE FROM permissions WHERE name='prompts.read'")
    auth.apply_authnz_migrations(path, 89)
    before = snapshot(path)
    result = subprocess.run(  # nosec B603 - local CLI, fixed module, disposable database
        [
            sys.executable,
            "-m",
            "tldw_Server_API.app.core.AuthNZ.run_migrations",
            "--db-path",
            str(path),
            "--rollback",
            "88",
        ],
        env=child_env(),
        input="yes\n",
        capture_output=True,
        text=True,
        timeout=25,
        cwd=tmp_path,
    )
    assert result.returncode != 0 and "89" in result.stdout + result.stderr  # nosec B101 - pytest assertion
    assert snapshot(path) == before  # nosec B101 - pytest assertion


@pytest.mark.parametrize("unknown", [False, True])
def test_mixed_rollback_validates_all_recorded_versions_before_first_down(tmp_path, unknown):
    path = tmp_path / "auth.sqlite"
    auth.apply_authnz_migrations(path, 86)
    if unknown:
        sql(path, "INSERT INTO schema_migrations VALUES (999, 'future', '2025-01-01')")
    before = snapshot(path)
    with pytest.raises((ValueError, RuntimeError), match="999" if unknown else "85"):
        auth.rollback_authnz_migrations(path, 84)
    assert snapshot(path) == before  # nosec B101 - pytest assertion


def test_retired_billing_down_is_declared_noop_and_never_drops_historical_data(tmp_path):
    path = tmp_path / "auth.sqlite"
    auth.apply_authnz_migrations(path, 34)
    sql(path, "CREATE TABLE billing_audit_log(value TEXT)")
    sql(path, "INSERT INTO billing_audit_log VALUES ('old entry')")
    auth.rollback_authnz_migrations(path, 30)
    assert version(path) == 30  # nosec B101 - pytest assertion
    assert sql(path, "SELECT value FROM billing_audit_log") == [("old entry",)]  # nosec B101 - pytest assertion


def test_direct_callbacks_keep_their_standalone_commit_contract(tmp_path):
    path = tmp_path / "standalone.sqlite"
    with closing(sqlite3.connect(path)) as conn:
        auth.migration_001_create_users_table(conn)
        conn.execute("INSERT INTO users(username,email,password_hash) VALUES ('local','x@example.test','unused')")
        auth.migration_003_create_api_keys_table(conn)
        assert not conn.in_transaction  # nosec B101 - pytest assertion
        assert sql(path, "SELECT username FROM users") == [("local",)]  # nosec B101 - pytest assertion
        auth.rollback_003_drop_api_keys_table(conn)
        assert sql(path, "SELECT name FROM sqlite_master WHERE name='api_keys'") == []  # nosec B101 - pytest assertion


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("initial", [0, 1])
def test_standalone_rebuild_preserves_foreign_key_mode_on_success_and_failure(tmp_path, initial, failure):
    path = tmp_path / "standalone.sqlite"
    archived_api_keys(path)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA foreign_keys=ON" if initial else "PRAGMA foreign_keys=OFF")
        if failure:
            # A destination with a mismatched legacy shape makes the copy fail after CREATE.
            conn.execute("CREATE TABLE api_keys_new(other_column INTEGER)")
            before = snapshot(path)
            with pytest.raises(sqlite3.Error):
                auth.migration_085_remove_api_keys_scope_default(conn)
            assert snapshot(path) == before  # nosec B101 - pytest assertion
        else:
            auth.migration_085_remove_api_keys_scope_default(conn)
        assert not conn.in_transaction  # nosec B101 - pytest assertion
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == initial  # nosec B101 - pytest assertion
        assert sql(path, "SELECT id FROM audit_ref") == [(7,)]  # nosec B101 - pytest assertion


def test_callback_script_and_explicit_commit_stay_with_version_marker(tmp_path):
    path = tmp_path / "script.sqlite"
    manager = MigrationManager(path)

    def legacy_callback(conn):
        conn.executescript("CREATE TABLE writes(value); INSERT INTO writes VALUES(7);")
        conn.commit()
        conn.execute("END")

    manager.add_migration(Migration(1, "legacy script", legacy_callback))
    reject_marker(path, 1)
    with pytest.raises(sqlite3.IntegrityError, match="rejected marker"):
        manager.migrate()
    assert not sql(path, "SELECT name FROM sqlite_master WHERE name='writes'")  # nosec B101 - pytest assertion


def test_ignored_ledger_insert_cannot_publish_schema(tmp_path):
    path = tmp_path / "ignore.sqlite"
    MigrationManager(path)
    sql(path, "CREATE TRIGGER reject_marker BEFORE INSERT ON schema_migrations BEGIN SELECT RAISE(IGNORE); END")
    with pytest.raises(RuntimeError, match="1"):
        auth.apply_authnz_migrations(path, 1)
    assert not sql(path, "SELECT name FROM sqlite_master WHERE name='users'")  # nosec B101 - pytest assertion


@pytest.mark.parametrize("reverse", [False, True])
def test_changed_ledger_row_must_survive_its_database_triggers(tmp_path, reverse):
    path = tmp_path / "ledger.sqlite"
    auth.apply_authnz_migrations(path, 3 if reverse else 2)
    if reverse:
        sql(
            path,
            "CREATE TRIGGER restore_marker AFTER DELETE ON schema_migrations BEGIN "
            "INSERT INTO schema_migrations VALUES(OLD.version, OLD.name, OLD.applied_at); END",
        )
    else:
        sql(
            path,
            "CREATE TRIGGER erase_marker AFTER INSERT ON schema_migrations BEGIN "
            "DELETE FROM schema_migrations WHERE version=NEW.version; END",
        )
    before = snapshot(path)
    with pytest.raises(RuntimeError, match="3"):
        if reverse:
            auth.rollback_authnz_migrations(path, 2)
        else:
            auth.apply_authnz_migrations(path, 3)
    assert snapshot(path) == before  # nosec B101 - pytest assertion


@pytest.mark.parametrize("reverse", [False, True])
def test_lease_loss_while_the_ledger_is_updated_rolls_back_callback_and_marker(tmp_path, monkeypatch, reverse):
    path = tmp_path / "leased.sqlite"
    auth.apply_authnz_migrations(path, 3 if reverse else 2)
    owned = True

    def check_owner():
        if not owned:
            raise RuntimeError("lost lease")

    def replace_owner():
        nonlocal owned
        owned = False

    connect = sqlite3.connect

    def instrument(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.create_function("replace_owner", 0, replace_owner)
        return conn

    monkeypatch.setattr(sqlite3, "connect", instrument)
    event = "DELETE" if reverse else "INSERT"
    sql(path, f"CREATE TRIGGER takeover AFTER {event} ON schema_migrations BEGIN SELECT replace_owner(); END")  # nosec B608
    manager = MigrationManager(path)
    manager.add_migration(next(m for m in auth.get_authnz_migrations() if m.version == 3))
    before = snapshot(path)
    with pytest.raises(RuntimeError, match="lost lease"):
        if reverse:
            manager.rollback(2, check_ownership=check_owner)
        else:
            manager.migrate(3, check_ownership=check_owner)
    assert snapshot(path) == before  # nosec B101 - pytest assertion


@pytest.mark.parametrize("reverse", [False, True])
def test_default_lease_fencing_checks_twice_per_step_and_aborts_on_loss(tmp_path, reverse):
    path = tmp_path / "default_lease.sqlite"
    auth.apply_authnz_migrations(path, 3 if reverse else 2)
    calls = 0
    owned = True

    def lease_check() -> None:
        nonlocal calls
        calls += 1
        if not owned:
            raise LockAcquisitionError("lease lost")

    def lose_lease(conn: sqlite3.Connection) -> None:
        nonlocal owned
        if reverse:
            auth.rollback_003_drop_api_keys_table(conn)
        else:
            auth.migration_003_create_api_keys_table(conn)
        owned = False

    token = _active_lease_check.set(lease_check)
    try:
        # Normal single step checks exactly twice: pre-step and pre-commit.
        if reverse:
            auth.rollback_authnz_migrations(path, 2)
        else:
            auth.apply_authnz_migrations(path, 3)
        assert calls == 2  # nosec B101 - pytest assertion

        # Reset state and verify direct MigrationManager aborts and rolls back on lease loss without explicit kwarg.
        if reverse:
            auth.apply_authnz_migrations(path, 3)
        else:
            auth.rollback_authnz_migrations(path, 2)
        calls = 0
        before = snapshot(path)
        manager = MigrationManager(path)
        manager.add_migration(
            Migration(
                3,
                "api_keys",
                auth.migration_003_create_api_keys_table if reverse else lose_lease,
                lose_lease if reverse else auth.rollback_003_drop_api_keys_table,
            )
        )
        with pytest.raises(LockAcquisitionError, match="lease lost"):
            if reverse:
                manager.rollback(2)
            else:
                manager.migrate(3)
        assert calls == 2  # nosec B101 - pytest assertion
        assert snapshot(path) == before  # nosec B101 - pytest assertion
    finally:
        _active_lease_check.reset(token)


def test_same_version_concurrent_generic_managers_run_each_callback_once(tmp_path, monkeypatch):
    path = tmp_path / "shared.sqlite"
    first, second = MigrationManager(path), MigrationManager(path)
    sql(path, "CREATE TABLE changes(value INTEGER NOT NULL)")
    both_saw_zero = Barrier(2)
    read = MigrationManager.get_current_version

    def stale_read(manager):
        current = read(manager)
        both_saw_zero.wait(timeout=8)
        return current

    monkeypatch.setattr(MigrationManager, "get_current_version", stale_read)
    for manager in (first, second):
        manager.add_migration(Migration(1, "first", lambda c: c.execute("INSERT INTO changes VALUES(1)")))
        manager.add_migration(Migration(2, "second", lambda c: c.execute("INSERT INTO changes VALUES(2)")))
    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [workers.submit(manager.migrate) for manager in (first, second)]
        for future in futures:
            future.result(timeout=12)
    assert version(path) == 2  # nosec B101 - pytest assertion
    assert sql(path, "SELECT value FROM changes ORDER BY value") == [(1,), (2,)]  # nosec B101 - pytest assertion


def test_forward_reselects_prerequisites_after_concurrent_rollback(tmp_path, monkeypatch):
    path = tmp_path / "replanned.sqlite"
    auth.apply_authnz_migrations(path, 2)
    forward, reverse = MigrationManager(path), MigrationManager(path)
    for migration in auth.get_authnz_migrations()[:3]:
        forward.add_migration(migration)
        reverse.add_migration(migration)
    observed, rolled_back = Event(), Event()
    read = forward.get_current_version

    def stale_read():
        value = read()
        observed.set()
        assert rolled_back.wait(8)  # nosec B101 - pytest assertion
        return value

    monkeypatch.setattr(forward, "get_current_version", stale_read)
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(forward.migrate, 3)
        try:
            assert observed.wait(8)  # nosec B101 - pytest assertion
            reverse.rollback(0)
        finally:
            rolled_back.set()
        future.result(timeout=12)
    assert sql(path, "SELECT version FROM schema_migrations ORDER BY version") == [(1,), (2,), (3,)]  # nosec B101
    assert sql(path, "SELECT name FROM sqlite_schema WHERE name IN ('api_keys','sessions','users') ORDER BY name") == [  # nosec B101
        ("api_keys",),
        ("sessions",),
        ("users",),
    ]


@pytest.mark.parametrize("public", [False, True])
def test_satisfied_rollback_is_read_only_under_an_unrelated_native_writer(tmp_path, monkeypatch, public):
    path = tmp_path / "busy.sqlite"
    auth.apply_authnz_migrations(path, 3)
    manager = MigrationManager(path)
    connect = sqlite3.connect
    with closing(connect(path)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("INSERT INTO users(username,email,password_hash) VALUES ('busy','b@example.test','unused')")
        monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: connect(*a, **{**kw, "timeout": 0.1}))
        if public:

            def unexpected_lock(**kwargs):
                pytest.fail("a satisfied rollback must not wait for the migration worker")

            monkeypatch.setattr(auth, "acquire_migration_lock", unexpected_lock)
            auth.rollback_authnz_migrations(path, 3)
        else:
            manager.rollback(3)
        assert writer.in_transaction and version(path) == 3  # nosec B101 - pytest assertion


@pytest.mark.parametrize("initial", [0, 1])
def test_rebuild_preserves_enabled_or_disabled_foreign_keys_and_referencing_rows(tmp_path, monkeypatch, initial):
    path = tmp_path / "archived.sqlite"
    archived_api_keys(path)
    connect = sqlite3.connect

    def configured_connect(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.execute("PRAGMA foreign_keys=ON" if initial else "PRAGMA foreign_keys=OFF")
        return conn

    monkeypatch.setattr(sqlite3, "connect", configured_connect)
    manager = MigrationManager(path)
    manager.add_migration(next(m for m in auth.get_authnz_migrations() if m.version == 85))
    observed = []
    manager.add_migration(
        Migration(
            86, "check next connection state", lambda c: observed.append(c.execute("PRAGMA foreign_keys").fetchone()[0])
        )
    )
    manager.migrate()
    assert observed == [initial]  # nosec B101 - pytest assertion
    assert sql(path, "SELECT id FROM audit_ref") == [(7,)]  # nosec B101 - pytest assertion
    assert sql(path, "PRAGMA foreign_key_check") == []  # nosec B101 - pytest assertion


def test_process_exit_during_marker_preserves_prior_step_and_allows_full_catalog_retry(tmp_path):
    path = tmp_path / "crash.sqlite"
    MigrationManager(path)
    sql(
        path,
        "CREATE TRIGGER stop_at_two BEFORE INSERT ON schema_migrations WHEN NEW.version=2 BEGIN SELECT crash(); END",
    )
    script = """
import os, sqlite3, sys
from pathlib import Path
from tldw_Server_API.app.core.AuthNZ.migrations import apply_authnz_migrations
connect = sqlite3.connect
def crash(): os._exit(26)
def instrument(*args, **kwargs):
    c = connect(*args, **kwargs)
    c.create_function('crash', 0, crash)
    return c
sqlite3.connect = instrument
apply_authnz_migrations(Path(sys.argv[1]), 2)
"""
    result = subprocess.run(  # nosec B603 - native crash in isolated child
        [sys.executable, "-c", script, str(path)],
        env=child_env(),
        cwd=tmp_path,
        timeout=25,
        capture_output=True,
    )
    assert result.returncode == 26  # nosec B101 - pytest assertion
    assert version(path) == 1 and sql(path, "SELECT name FROM sqlite_master WHERE name='sessions'") == []  # nosec B101 - pytest assertion
    sql(path, "DROP TRIGGER stop_at_two")
    auth.apply_authnz_migrations(path)
    markers = sql(path, "SELECT version,name FROM schema_migrations ORDER BY version")
    assert markers == [(m.version, m.name) for m in auth.get_authnz_migrations()]  # nosec B101 - pytest assertion
    before = snapshot(path)
    auth.apply_authnz_migrations(path)
    assert snapshot(path) == before  # nosec B101 - pytest assertion


def test_rollback_uses_the_same_native_lock_as_a_forward_worker(tmp_path):
    path = tmp_path / "locked.sqlite"
    auth.apply_authnz_migrations(path, 3)
    script = """
import sys
from pathlib import Path
from tldw_Server_API.app.core.AuthNZ import migrations as m
lock = m.acquire_migration_lock
def observed(*args, **kwargs):
    print('acquiring', flush=True)
    return lock(*args, **kwargs)
m.acquire_migration_lock = observed
m.redis_url_env = lambda: None
m.rollback_authnz_migrations(Path(sys.argv[1]), 1)
print('done', flush=True)
"""
    with acquire_migration_lock(lock_dir=str(tmp_path), lock_name="authnz_migration", redis_url=None, timeout=5):
        proc = subprocess.Popen(  # nosec B603 - isolated local worker
            [sys.executable, "-c", script, str(path)],
            env=child_env(),
            cwd=tmp_path,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        try:
            assert next(line.strip() for line in proc.stdout if line.strip() in {"acquiring", "done"}) == "acquiring"  # nosec B101 - pytest assertion
            assert version(path) == 3  # nosec B101 - pytest assertion
        finally:
            if sys.exc_info()[0] and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
    with proc:
        output, _ = proc.communicate(timeout=12)
        assert proc.returncode == 0 and "done" in output and version(path) == 1  # nosec B101 - pytest assertion
