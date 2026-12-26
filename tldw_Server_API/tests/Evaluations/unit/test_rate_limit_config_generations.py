"""Real SQLite interleavings for evaluations entitlements."""

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace

import pytest

from tldw_Server_API.app.core.DB_Management import evaluation_rate_limit_config_repo as db
from tldw_Server_API.app.core.DB_Management import migration_tools
from tldw_Server_API.app.core.DB_Management.evaluation_rate_limit_config_schema import migrate_config_generations
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations.user_rate_limiter import UserRateLimiter

pytestmark = pytest.mark.unit
FREE = db.StoredRateLimitConfig("free", 3, 4, 5, 6, 7, None)
PAID = replace(FREE, tier="premium", evaluations_per_day=900)


@pytest.fixture
def repo(tmp_path):
    path = str(tmp_path / "limits.db")
    UserRateLimiter(path)
    return db.RateLimitConfigRepository(path)


def test_migration_copies_grants_but_not_sqlite_reservations(tmp_path):
    path = str(tmp_path / "evaluations.db")
    EvaluationsDatabase.initialize_sqlite_schema(path)
    store = db.RateLimitConfigRepository(path)
    store.apply("7", store.reserve("7"), PAID)
    with closing(sqlite3.connect(path)) as source:
        source.row_factory = sqlite3.Row
        tables = migration_tools._evaluation_source_tables(source, None)
        assert "user_rate_limits" in tables
        assert "user_rate_limit_config_generations" not in tables
        source.execute("CREATE TABLE unknown_config (id INTEGER PRIMARY KEY)")
        with pytest.raises(ValueError, match="unknown_config"):
            migration_tools._evaluation_source_tables(source, None)


def test_legacy_backfill_and_read_only_fast_path(repo):
    with closing(sqlite3.connect(repo.db_path)) as c:
        c.execute("DROP TABLE user_rate_limit_config_generations")
        c.execute("INSERT INTO user_rate_limits(user_id, notes, max_cost_per_day) VALUES ('7','keep',92)")
        c.commit()
        before = c.execute("SELECT * FROM user_rate_limits").fetchall()
        with pytest.raises(sqlite3.Error):
            repo.read("7")
        migrate_config_generations(repo.db_path)
        assert c.execute("SELECT * FROM user_rate_limits").fetchall() == before
        assert repo.read("7").applied_generation == 0
        token = repo.reserve("7")
        c.execute("BEGIN IMMEDIATE")
        migrate_config_generations(repo.db_path)
        assert repo.read("7").reserved_generation == token
        c.rollback()
        repo.apply("7", token, PAID)
        assert c.execute("SELECT notes,max_cost_per_day FROM user_rate_limits").fetchone() == ("keep", 92)


def test_absent_store(tmp_path):
    path = tmp_path / "missing" / "db"
    r = db.RateLimitConfigRepository(str(path))
    for f in (r.verify_ready, lambda: r.read("7"), lambda: migrate_config_generations(str(path))):
        with pytest.raises(sqlite3.Error):
            f()
    assert not path.parent.exists()


def test_order_and_replay(repo):
    first = repo.reserve("7")
    second = db.RateLimitConfigRepository(repo.db_path).reserve("7")
    assert (first, second) == (1, 2)
    assert repo.read("7").config is None
    assert repo.apply("7", second, PAID) == db.ConfigState(PAID, 2, 2)
    for n in (first, second):
        assert repo.apply("7", n, FREE) is None
    assert repo.read("7") == db.ConfigState(PAID, 2, 2)


def test_pending_renewal_and_abandonment(repo, monkeypatch):
    past = replace(PAID, expires_at="2000-01-01")
    repo.apply("7", repo.reserve("7"), past)
    n = repo.reserve("7")
    assert repo.ensure("7", FREE) is None
    assert repo.read("7") == db.ConfigState(past, n, 1)
    assert repo.apply("7", n, PAID).config == PAID
    assert repo.ensure("7", FREE).config == PAID
    abandoned = repo.reserve("8")
    now = db.time()
    monkeypatch.setattr(db, "time", lambda: now + 11)
    assert repo.apply("8", abandoned, PAID) is None
    assert repo.ensure("8", FREE).applied_generation == abandoned + 1
    assert repo.apply("8", abandoned, PAID) is None


def test_abort_and_exhaustion(repo):
    n = repo.reserve("7")
    with closing(sqlite3.connect(repo.db_path)) as c:
        c.execute(
            "CREATE TRIGGER abort_apply BEFORE UPDATE OF applied_generation ON user_rate_limit_config_generations BEGIN SELECT RAISE(ABORT,'fail'); END"
        )
        with pytest.raises(sqlite3.IntegrityError):
            repo.apply("7", n, PAID)
        assert repo.read("7") == db.ConfigState(None, n, 0)
        c.execute("UPDATE user_rate_limit_config_generations SET reserved_generation=9223372036854775807")
        c.commit()
        with pytest.raises(OverflowError):
            repo.reserve("7")


def test_renewal_under_sqlite_writer_lock(repo, monkeypatch):
    repo.apply("7", repo.reserve("7"), replace(PAID, expires_at="2000-01-01"))
    attempted = threading.Event()
    connect = sqlite3.connect

    def traced(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(lambda sql: attempted.set() if sql == "BEGIN IMMEDIATE" else None)
        return conn

    with closing(connect(repo.db_path)) as renewal, ThreadPoolExecutor(1) as pool:
        renewal.execute("UPDATE user_rate_limits SET expires_at=NULL WHERE user_id='7'")
        monkeypatch.setattr(sqlite3, "connect", traced)
        pending = pool.submit(repo.ensure, "7", FREE)
        assert attempted.wait(2)
        renewal.commit()
        assert pending.result().config == PAID
    assert repo.read("7").applied_generation == 1
