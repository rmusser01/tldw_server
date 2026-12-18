"""File-backed Media writes report their commit outcome and release the connection."""

import sqlite3
from contextlib import closing, nullcontext
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.media_db import legacy_reads
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import media_read_transaction

pytestmark = pytest.mark.unit


@pytest.fixture
def store(tmp_path):
    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="commit-test")
    with db.transaction() as conn:
        conn.execute("CREATE TABLE audit_parent (id INTEGER PRIMARY KEY)")
        conn.execute(
            "CREATE TABLE audit_child (id INTEGER PRIMARY KEY, parent_id INTEGER "
            "REFERENCES audit_parent(id) DEFERRABLE INITIALLY DEFERRED)"
        )
    try:
        yield db
    finally:
        db.close_connection()


def write_children(db, batch, parent_id):
    sql = "INSERT INTO audit_child (parent_id) VALUES (?)"
    if batch:
        return db.execute_many(sql, [(parent_id,), (parent_id,)], commit=True)
    return db.execute_query(sql + " RETURNING id", (parent_id,), commit=True)


@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
def test_failed_deferred_commit_raises_without_persisting(store, batch):
    with pytest.raises(DatabaseError) as caught:
        write_children(store, batch, 4)
    assert isinstance(caught.value.__cause__, sqlite3.IntegrityError)
    with closing(sqlite3.connect(store.db_path_str, timeout=0)) as observer:
        assert observer.execute("SELECT count(*) FROM audit_child").fetchone() == (0,)
        observer.execute("INSERT INTO audit_parent VALUES (4)")
        observer.commit()

    result = write_children(store, batch, 4)
    assert result.rowcount == (2 if batch else 1)
    if not batch:
        assert result.fetchone()["id"] == result.lastrowid
    with closing(sqlite3.connect(store.db_path_str)) as observer:
        assert observer.execute("SELECT count(*) FROM audit_child").fetchone() == (result.rowcount,)


@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
def test_commit_io_error_is_mapped_and_ephemeral_connection_is_closed(store, batch, monkeypatch):
    connect = sqlite3.connect
    closed = []

    class FailedCommit(sqlite3.Connection):
        def commit(self):
            raise sqlite3.OperationalError("simulated commit I/O failure")

        def close(self):
            super().close()
            closed.append(True)

    def open_failing(*args, **kwargs):
        return connect(*args, **kwargs, factory=FailedCommit)

    with monkeypatch.context() as scoped:
        scoped.setattr(sqlite3, "connect", open_failing)
        with pytest.raises(DatabaseError) as caught:
            write_children(store, batch, None)
    assert isinstance(caught.value.__cause__, sqlite3.OperationalError)
    assert closed == [True]
    with closing(connect(store.db_path_str, timeout=0)) as observer:
        assert observer.execute("SELECT count(*) FROM audit_child").fetchone() == (0,)
        observer.execute("BEGIN IMMEDIATE")


def test_reads_nested_in_write_share_its_uncommitted_snapshot_and_writer_reservation(store):
    with pytest.raises(ValueError, match="roll back"):
        with store.transaction() as writer:
            writer.execute("INSERT INTO audit_parent VALUES (1)")
            with store.read_transaction() as reader:
                assert reader is writer
                assert reader.execute("SELECT id FROM audit_parent").fetchone()[0] == 1
                with closing(sqlite3.connect(store.db_path_str, timeout=0)) as contender:
                    with pytest.raises(sqlite3.OperationalError, match="locked"):
                        contender.execute("BEGIN IMMEDIATE")
            raise ValueError("roll back")
    with closing(sqlite3.connect(store.db_path_str)) as observer:
        assert observer.execute("SELECT id FROM audit_parent").fetchall() == []


def test_transaction_owned_writes_can_satisfy_deferred_constraints_before_commit(store):
    with store.transaction() as conn:
        store.execute_query("INSERT INTO audit_child (parent_id) VALUES (?)", (8,), connection=conn)
        store.execute_many("INSERT INTO audit_child (parent_id) VALUES (?)", [(8,), (9,)], connection=conn)
        conn.executemany("INSERT INTO audit_parent VALUES (?)", [(8,), (9,)])
    assert store.execute_query("SELECT count(*) AS n FROM audit_child").fetchone()["n"] == 3


def test_legacy_media_readers_can_run_with_an_existing_writer(store):
    with closing(sqlite3.connect(store.db_path_str, timeout=0)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        assert legacy_reads.get_media_transcripts(store, 3) == []
        assert legacy_reads.get_latest_transcription(store, 3) is None
        assert legacy_reads.get_specific_transcript(store, "absent") is None
        assert legacy_reads.get_media_prompts(store, 3) == []
        assert legacy_reads.get_specific_prompt(store, "absent") is None


def test_read_adapter_with_only_the_legacy_transaction_protocol():
    connection = object()
    legacy = SimpleNamespace(transaction=lambda: nullcontext(connection))
    with media_read_transaction(legacy) as returned:
        assert returned is connection


@pytest.mark.parametrize("reader_fails", [False, True])
@pytest.mark.parametrize("memory", [True, False], ids=["memory", "file"])
def test_read_leaves_caller_owned_transaction_open(tmp_path, reader_fails, memory):
    db = MediaDatabase(db_path=":memory:" if memory else str(tmp_path / "borrowed.db"), client_id="borrowed-reader")
    conn = db.get_connection()
    try:
        conn.execute("CREATE TABLE borrowed_write (id INTEGER)")
        conn.execute("BEGIN")
        conn.execute("INSERT INTO borrowed_write VALUES (1)")
        if reader_fails:
            with pytest.raises(ValueError, match="failed read"):
                with db.read_transaction() as reader:
                    ids = [r[0] for r in reader.execute("SELECT id FROM borrowed_write")]
                    assert ids == ([1] if memory else [])
                    raise ValueError("failed read")
        else:
            assert legacy_reads.get_media_transcripts(db, 123) == []
        assert conn.in_transaction
        assert conn.execute("SELECT id FROM borrowed_write").fetchone()[0] == 1
        conn.rollback()
        assert conn.execute("SELECT id FROM borrowed_write").fetchall() == []
    finally:
        if not memory:
            db.backend.get_pool().return_connection(conn)
        db.close_connection()
