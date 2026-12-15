"""Normal authorized audit traffic, durability and lifetime of the active SQLite file."""

import gzip
import shutil
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest

from tldw_Server_API.app.core.RAG.rag_service import security_filters as sf

pytestmark = pytest.mark.unit


def view(auditor, key):
    auditor.log_access("reader", "view", key, sf.SensitivityLevel.PUBLIC, [], True, {"document_id": key})


def events(path):
    with closing(sqlite3.connect(path)) as con:
        return dict(con.execute("SELECT resource, created_at FROM audit_log"))


def seed(path):
    auditor = sf.SecurityAuditor(str(path), max_age_days=90, rotation_check_interval=86400)
    for name in ("recent", "past30", "expired"):
        view(auditor, name)
    with closing(sqlite3.connect(path)) as con, con:
        for name, age in [("recent", 3), ("past30", 45), ("expired", 125)]:
            con.execute(
                "UPDATE audit_log SET timestamp=?,created_at=? WHERE resource=?",
                ((datetime.now() - timedelta(days=age)).isoformat(), 123 + age, name),
            )


@pytest.mark.parametrize("count", [1, 50, 100])
def test_visible_page_uses_one_sqlite_transaction(tmp_path, count):
    path = tmp_path / "audit.db"
    filters = sf.SecurityFilters(audit_db_path=str(path))
    native = sqlite3.connect
    statements = []

    def record(*args, **kwargs):
        con = native(*args, **kwargs)
        con.set_trace_callback(lambda text: statements.append(text.split(None, 1)[0]))
        return con

    docs = [{"id": str(i), "content": "Public guide"} for i in range(count)]
    with patch.object(sqlite3, "connect", record):
        assert filters.filter_documents(docs, "reader", sf.SensitivityLevel.PUBLIC) == docs
    assert statements.count("COMMIT") == 1
    with closing(native(path)) as con:
        assert set(con.execute("SELECT user_id, action, resource FROM audit_log")) == {
            ("reader", "view", str(i)) for i in range(count)
        }


def test_write_only_fresh_filters_rotate_preserve_rows_and_open_readers(tmp_path):
    path = tmp_path / "audit.db"
    seed(path)
    original = events(path)
    with closing(sqlite3.connect(path)) as existing_reader:
        view(sf.SecurityAuditor(str(path), max_size_mb=0, rotation_check_interval=0), "current")
        assert {r[0] for r in existing_reader.execute("SELECT resource FROM audit_log")} == {"recent", "current"}
    archives = list(tmp_path.glob("audit.db.*.archive*"))
    assert len(archives) == 1
    archive = archives[0]
    if archive.suffix == ".gz":
        target = tmp_path / "read.db"
        with gzip.open(archive, "rb") as src, target.open("wb") as out:
            shutil.copyfileobj(src, out)
        archive = target
    assert events(archive) == {**original, "current": events(path)["current"]}
    assert events(path)["recent"] == original["recent"]
    view(sf.SecurityAuditor(str(path), max_size_mb=0, rotation_check_interval=0), "another")
    assert list(tmp_path.glob("audit.db.*.archive*")) == archives


def test_short_retention_oversized_db_archives_again_after_rows_age_out(tmp_path):
    path = tmp_path / "audit.db"
    now = datetime.now()

    auditor = sf.SecurityAuditor(str(path), max_size_mb=0, max_age_days=7, rotation_check_interval=86400)
    for name in ("recent", "past7"):
        view(auditor, name)
    with closing(sqlite3.connect(path)) as con, con:
        for name, age in [("recent", 3), ("past7", 10)]:
            con.execute(
                "UPDATE audit_log SET timestamp=?,created_at=? WHERE resource=?",
                ((now - timedelta(days=age)).isoformat(), 100 + age, name),
            )

    # First rotation archives before removing rows older than 7 days.
    view(sf.SecurityAuditor(str(path), max_size_mb=0, max_age_days=7, rotation_check_interval=0), "first")
    first_archives = set(tmp_path.glob("audit.db.*.archive*"))
    assert len(first_archives) == 1
    assert set(events(path)) == {"recent", "first"}

    # Immediate re-check with only rows under 7 days old does not rotate again.
    view(sf.SecurityAuditor(str(path), max_size_mb=0, max_age_days=7, rotation_check_interval=0), "still-fresh")
    assert set(tmp_path.glob("audit.db.*.archive*")) == first_archives

    # Age prior rows to 12 days (> 7 days, still < 30 days): maintenance must
    # archive them before deleting under max_age_days=7.
    with closing(sqlite3.connect(path)) as con, con:
        con.execute(
            "UPDATE audit_log SET timestamp=?",
            ((now - timedelta(days=12)).isoformat(),),
        )
    view(sf.SecurityAuditor(str(path), max_size_mb=0, max_age_days=7, rotation_check_interval=0), "second")
    all_archives = set(tmp_path.glob("audit.db.*.archive*"))
    assert len(all_archives) == 2
    (second_archive,) = all_archives - first_archives
    if second_archive.suffix == ".gz":
        extracted = tmp_path / "second_archive.db"
        with gzip.open(second_archive, "rb") as src, extracted.open("wb") as out:
            shutil.copyfileobj(src, out)
        second_archive = extracted
    assert set(events(second_archive)) == {"recent", "first", "still-fresh", "second"}
    assert set(events(path)) == {"second"}


def test_fresh_auditors_apply_the_interval_to_write_only_traffic(tmp_path, monkeypatch):
    path = tmp_path / "audit.db"
    seed(path)
    clock = [time.time()]
    monkeypatch.setattr(time, "time", lambda: clock[0])

    def write(key):
        view(sf.SecurityAuditor(str(path), rotation_check_interval=60), key)

    write("within")
    assert "expired" in events(path)
    clock[0] += 61
    write("due")
    assert set(events(path)) == {"recent", "past30", "within", "due"}


def test_concurrent_writers_and_rotators_preserve_each_authorized_view(tmp_path):
    path = tmp_path / "audit.db"
    seed(path)
    barrier = threading.Barrier(4)

    def write(i):
        auditor = sf.SecurityAuditor(str(path), max_size_mb=0, rotation_check_interval=0)
        barrier.wait(timeout=5)
        for j in range(8):
            view(auditor, f"{i}-{j}")

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(write, range(4)))
    assert set(events(path)) == {"recent"} | {f"{i}-{j}" for i in range(4) for j in range(8)}
    assert len(list(tmp_path.glob("audit.db.*.archive*"))) == 1


def test_failed_archive_publication_preserves_live_history(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import DB_Backups

    path = tmp_path / "audit.db"
    seed(path)
    original = events(path)

    def fail_publish(*_args):
        raise OSError("archive publication unavailable")

    monkeypatch.setattr(DB_Backups.os, "replace", fail_publish)
    view(sf.SecurityAuditor(str(path), max_size_mb=0, rotation_check_interval=0), "current")
    assert events(path) == {**original, "current": events(path)["current"]}
    assert not list(tmp_path.glob("*.archive*"))


def test_failed_optional_compaction_preserves_committed_deletion(tmp_path, monkeypatch):
    path = tmp_path / "audit.db"
    seed(path)
    auditor = sf.SecurityAuditor(str(path), rotation_check_interval=0)

    def fail_compaction(conn):
        assert not conn.in_transaction
        assert "expired" not in events(path)
        raise sqlite3.OperationalError("compaction busy")

    monkeypatch.setattr(auditor.store, "_compact", fail_compaction)
    view(auditor, "current")
    assert set(events(path)) == {"recent", "past30", "current"}


def test_page_storage_failure_rolls_back_entire_batch_and_preserves_visible_set(tmp_path):
    path = tmp_path / "audit.db"
    seed(path)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("""CREATE TRIGGER refuse_view BEFORE INSERT ON audit_log WHEN NEW.resource='two'
                        BEGIN SELECT RAISE(ABORT, 'cannot write view'); END""")
    filters = sf.SecurityFilters(audit_db_path=str(path))
    docs = [{"id": k, "content": "Public guide"} for k in ("one", "two", "three")]
    filters.access_controller.set_document_acl("staff", allowed_users=["staff-reader"], allowed_roles=[])
    incoming = [*docs, {"id": "staff", "content": "Staff guide"}]
    assert filters.filter_documents(incoming, "reader", sf.SensitivityLevel.PUBLIC) == docs
    assert set(events(path)) == {"recent", "past30", "expired"}


def test_rotation_counts_committed_pages_still_in_wal(tmp_path):
    path = tmp_path / "audit.db"
    seed(path)
    with closing(sqlite3.connect(path)) as keeper:
        assert keeper.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        keeper.execute("PRAGMA wal_autocheckpoint=0")
        with keeper:
            keeper.execute("UPDATE audit_log SET metadata=? WHERE resource='recent'", ("x" * (1250 * 1024),))
        assert path.stat().st_size < 1024 * 1024
        view(sf.SecurityAuditor(str(path), max_size_mb=1, rotation_check_interval=0), "current")
        assert len(list(tmp_path.glob("*.archive*"))) == 1
        assert set(events(path)) == {"recent", "current"}


def test_compression_failure_leaves_valid_archived_database(tmp_path, monkeypatch):
    path = tmp_path / "audit.db"
    seed(path)

    def unavailable(*_args, **_kwargs):
        raise OSError("compression unavailable")

    monkeypatch.setattr(shutil, "copyfileobj", unavailable)
    view(sf.SecurityAuditor(str(path), max_size_mb=0, rotation_check_interval=0), "current")
    (archive,) = list(tmp_path.glob("*.archive"))
    assert set(events(archive)) == {"recent", "past30", "expired", "current"}
    assert not list(tmp_path.glob("*.gz"))


def test_legacy_audit_file_preserves_exact_cutoff_and_original_created_at(tmp_path, monkeypatch):
    path = tmp_path / "legacy.db"
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    boundary = datetime.fromtimestamp(now) - timedelta(days=30)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("""CREATE TABLE audit_log (
            id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, user_id TEXT NOT NULL, action TEXT NOT NULL,
            resource TEXT NOT NULL, sensitivity TEXT NOT NULL, pii_detected TEXT, access_granted INTEGER,
            metadata TEXT, created_at REAL DEFAULT (unixepoch()))""")
        for key, instant in [("at", boundary), ("before", boundary - timedelta(microseconds=1))]:
            conn.execute(
                "INSERT INTO audit_log VALUES (?,?,'reader','view',?,'public','[]',1,'{}',41.5)",
                (key, instant.isoformat(), key),
            )
    audit = sf.SecurityAuditor(str(path), max_size_mb=0, rotation_check_interval=0)
    view(audit, "current")
    assert events(path) == {"at": 41.5, "current": events(path)["current"]}
    rows = audit.get_audit_trail(user_id="reader", start_time=boundary, end_time=boundary, limit=10)
    assert [(row["resource"], row["created_at"]) for row in rows] == [("at", 41.5)]


def _write_from_worker(path, name, barrier):
    auditor = sf.SecurityAuditor(str(path), max_size_mb=0, rotation_check_interval=0)
    barrier.wait(timeout=20)
    view(auditor, name)


def test_distinct_processes_share_rotation_ownership(tmp_path):
    import multiprocessing

    path = tmp_path / "audit.db"
    seed(path)
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    processes = [
        ctx.Process(target=_write_from_worker, args=(path, name, barrier)) for name in ("reader-a", "reader-b")
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
    assert set(events(path)) == {"recent", "reader-a", "reader-b"}
    assert len(list(tmp_path.glob("*.archive*"))) == 1


def test_audit_read_with_blank_user_id_returns_only_that_users_rows(tmp_path):
    auditor = sf.SecurityAuditor(str(tmp_path / "audit.db"), max_age_days=90, rotation_check_interval=86400)
    for user in ("alice", "bob"):
        auditor.log_access(user, "view", f"doc-{user}", sf.SensitivityLevel.PUBLIC, [], True, {})
    assert {row["user_id"] for row in auditor.get_audit_trail(None)} == {"alice", "bob"}
    assert auditor.get_audit_trail("") == []
