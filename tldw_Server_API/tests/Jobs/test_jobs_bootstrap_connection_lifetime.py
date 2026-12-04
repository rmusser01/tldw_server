"""Real SQLite ownership and transaction controls for Jobs bootstrap."""

import sqlite3
from contextlib import closing

import pytest

from tldw_Server_API.app.core.Jobs import migrations
from tldw_Server_API.app.core.Jobs.manager import JobManager

pytestmark = pytest.mark.unit


@pytest.fixture
def bootstrap_storage(tmp_path, monkeypatch):
    """Retain only the exact private bootstrap handles, without faking DB work."""
    path = tmp_path / "bootstrap.db"
    real_connect = sqlite3.connect
    owned = []
    unrelated = real_connect(tmp_path / "unrelated.db")

    def observe_connection(database, *args, **kwargs):
        connection = real_connect(database, *args, **kwargs)
        if database == path or database == str(path):
            owned.append(connection)
        return connection

    monkeypatch.setattr(migrations.sqlite3, "connect", observe_connection)
    try:
        yield path, owned, unrelated, real_connect
    finally:
        for connection in owned:
            connection.close()
        unrelated.close()


@pytest.mark.parametrize("entry_point", ["direct", "manager"])
@pytest.mark.parametrize("failure", [False, True])
def test_bootstrap_closes_only_its_connection_after_transaction(bootstrap_storage, monkeypatch, entry_point, failure):
    """Retained handles must close after real commit/rollback, not at cyclic GC."""
    path, owned, unrelated, real_connect = bootstrap_storage
    real_index = migrations.ensure_retry_admission_index
    injected_error = RuntimeError("private bootstrap transaction fault")

    def index_with_transaction_probe(connection, *, backend):
        real_index(connection, backend=backend)
        assert connection.in_transaction
        connection.execute("PRAGMA user_version = 151")
        if failure:
            raise injected_error

    monkeypatch.setattr(migrations, "ensure_retry_admission_index", index_with_transaction_probe)

    def bootstrap():
        if entry_point == "manager":
            return JobManager(path, backend="sqlite").db_path
        return migrations.ensure_jobs_tables(path)

    assert unrelated.execute("SELECT 7").fetchone() == (7,)
    if failure:
        with pytest.raises(RuntimeError) as caught:
            bootstrap()
        assert caught.value is injected_error
    else:
        assert bootstrap() == path

    with closing(real_connect(path)) as readback:
        assert readback.execute("PRAGMA user_version").fetchone() == ((0,) if failure else (151,))
        assert readback.execute("SELECT COUNT(*) FROM jobs").fetchone() == (0,)
    assert unrelated.execute("SELECT 7").fetchone() == (7,)
    assert len(owned) == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        owned[0].execute("SELECT 1")


def test_bootstrap_close_failure_escapes_legacy_archive_error_handler(bootstrap_storage, monkeypatch):
    """A failed owned close must propagate after real schema work has finished."""
    path, owned, unrelated, _real_connect = bootstrap_storage
    observed_connect = migrations.sqlite3.connect
    injected_error = sqlite3.OperationalError("private bootstrap close fault")
    close_attempts = []

    class CloseFaultConnection(sqlite3.Connection):
        def close(self):
            close_attempts.append("close")
            if len(close_attempts) == 1:
                raise injected_error
            return super().close()

    def connect_with_owned_close_fault(database, *args, **kwargs):
        if database == path or database == str(path):
            kwargs["factory"] = CloseFaultConnection
        return observed_connect(database, *args, **kwargs)

    monkeypatch.setattr(migrations.sqlite3, "connect", connect_with_owned_close_fault)
    try:
        with pytest.raises(sqlite3.OperationalError) as caught:
            migrations.ensure_jobs_tables(path)
        assert caught.value is injected_error
    finally:
        assert close_attempts == ["close"]
        assert len(owned) == 1
        assert unrelated.execute("SELECT 7").fetchone() == (7,)
