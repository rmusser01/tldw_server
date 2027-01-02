"""On PostgreSQL a plain read leaves the driver's transaction open. A later compound write must still be saved."""

import contextvars
import threading
import time
from contextlib import nullcontext

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

# owner_isolation puts the file in the chacha-owner-isolation job. That job skips pull requests into dev.
pytestmark = [pytest.mark.integration, pytest.mark.owner_isolation]

RENAME = "UPDATE notes SET title = ? WHERE id = ?"
HELPERS = {
    "savepoint": lambda db: db.savepoint_transaction(),
    "preserve existing": lambda db: db.transaction(preserve_existing=True),
}
SCOPES = pytest.mark.parametrize("scope", [chacha_operation, nullcontext], ids=["operation", "thread"])


@pytest.fixture(scope="module")
def database(pg_database_config_session, tmp_path_factory):
    """One database for the whole file, because creating one takes most of a test's time."""
    backend = DatabaseBackendFactory.create_backend(pg_database_config_session)
    try:
        yield CharactersRAGDB(tmp_path_factory.mktemp("notes") / "notes.db", client_id="1", backend=backend)
    finally:
        backend.get_pool().close_all()


@pytest.fixture
def pg(database):
    """A saved note, and a function that reads its title on another connection."""
    note = database.add_note(title="Before", content="Text")
    database.close_connection()
    try:
        yield database, note, lambda: database.backend.execute("SELECT title FROM notes WHERE id = %s", (note,)).scalar
    finally:
        database.close_connection()


def _status(db):
    return db._get_thread_connection().info.transaction_status.name


@pytest.mark.parametrize("helper", HELPERS)
@SCOPES
def test_a_write_after_a_plain_read_is_saved(pg, helper, scope):
    db, note, saved = pg
    with scope():
        db.execute_query("SELECT title FROM notes WHERE id = ?", (note,))
        assert _status(db) == "INTRANS"
        with HELPERS[helper](db) as conn:
            conn.execute(RENAME, ("After", note))
        assert saved() == "After" and _status(db) == "IDLE"


@pytest.mark.parametrize("helper", HELPERS)
def test_a_write_that_overlaps_another_threads_read_is_saved(pg, helper):
    """An operation's threads share one connection, so the helper can start while a read is still running."""
    db, note, saved = pg
    with chacha_operation():
        raw = db._get_thread_connection()
        read = threading.Thread(
            target=contextvars.copy_context().run, args=(db.execute_query, "SELECT pg_sleep(3)"), daemon=True
        )
        read.start()
        deadline = time.monotonic() + 30
        while raw.info.transaction_status.name != "ACTIVE" and time.monotonic() < deadline:
            time.sleep(0.005)
        assert raw.info.transaction_status.name == "ACTIVE"
        with HELPERS[helper](db) as conn:
            conn.execute(RENAME, ("After", note))
        read.join(30)
        assert saved() == "After" and _status(db) == "IDLE"


@pytest.mark.parametrize("helper", HELPERS)
@SCOPES
@pytest.mark.parametrize("commit", [False, True], ids=["rollback", "commit"])
@pytest.mark.parametrize(
    "pending", ["UPDATE notes SET content = 'Pending' WHERE id = ?", "SELECT id FROM notes WHERE id = ? FOR UPDATE"]
)
def test_a_caller_with_pending_work_still_decides(pg, helper, scope, commit, pending):
    """A pending write or a held row lock is the caller's work, with or without a transaction block."""
    db, note, saved = pg
    with scope():
        db.execute_query(pending, (note,))
        with HELPERS[helper](db) as conn:
            conn.execute(RENAME, ("After", note))
        assert saved() == "Before" and _status(db) == "INTRANS"
        connection = db.get_connection()
        (connection.commit if commit else connection.rollback)()
        assert saved() == ("After" if commit else "Before")


@pytest.mark.parametrize("helper", HELPERS)
@SCOPES
@pytest.mark.parametrize("owner", ["database", "backend", "driver"])
def test_an_explicit_transaction_that_only_read_so_far_still_decides(pg, helper, scope, owner):
    db, note, saved = pg
    block = {
        "database": db.transaction,
        "backend": lambda: db.backend.transaction(connection=db._get_thread_connection()),
        "driver": lambda: db._get_thread_connection().transaction(),
    }[owner]
    with scope(), pytest.raises(RuntimeError, match="undo"), block():
        db.execute_query("SELECT title FROM notes WHERE id = ?", (note,))
        with HELPERS[helper](db) as conn:
            conn.execute(RENAME, ("After", note))
        assert saved() == "Before"
        raise RuntimeError("undo")
    assert saved() == "Before"


@pytest.mark.parametrize("helper", HELPERS)
@SCOPES
@pytest.mark.parametrize("commit", [False, True], ids=["rollback", "commit"])
@pytest.mark.parametrize("begin", ["BEGIN", "-- mine\nstart transaction"])
def test_a_caller_who_sent_begin_decides_before_its_first_write(pg, helper, scope, commit, begin):
    db, note, saved = pg
    with scope():
        connection = db.get_connection()
        connection.execute(begin)
        with HELPERS[helper](db) as conn:
            conn.execute(RENAME, ("After", note))
        assert saved() == "Before" and _status(db) == "INTRANS"
        (connection.commit if commit else connection.rollback)()
        assert saved() == ("After" if commit else "Before")


@pytest.mark.parametrize("helper", HELPERS)
@pytest.mark.parametrize("end", ["commit", "rollback", "driver commit", "return to the pool", "in one string"])
def test_a_finished_begin_does_not_claim_a_later_read(pg, helper, end):
    """The read uses the driver's own cursor, so nothing in the backend sees that a new transaction started."""
    db, note, saved = pg
    connection = db.get_connection()
    connection.execute("BEGIN; SELECT 1; COMMIT" if end == "in one string" else "BEGIN")
    {
        "commit": connection.commit,
        "rollback": connection.rollback,
        "driver commit": lambda: db._get_thread_connection().commit(),
        "return to the pool": db.close_connection,
        "in one string": lambda: None,
    }[end]()
    db._get_thread_connection().cursor().execute("SELECT 1")
    assert _status(db) == "INTRANS"
    with HELPERS[helper](db) as conn:
        conn.execute(RENAME, ("After", note))
    assert saved() == "After" and _status(db) == "IDLE"


@pytest.mark.parametrize("pending", [False, True], ids=["after a read", "after a caller's write"])
def test_a_failed_compound_write_rolls_back_alone(pg, pending):
    db, note, saved = pg
    if pending:
        db.execute_query(RENAME, ("Caller", note))
    else:
        db.execute_query("SELECT title FROM notes WHERE id = ?", (note,))
    with pytest.raises(RuntimeError, match="failed"), db.savepoint_transaction() as conn:
        conn.execute(RENAME, ("Half done", note))
        raise RuntimeError("failed")
    assert _status(db) == ("INTRANS" if pending else "IDLE")
    db.get_connection().commit()
    assert saved() == ("Caller" if pending else "Before")
