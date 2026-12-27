"""Official-fixture PostgreSQL publication controls and independent observers."""

import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from psycopg import Cursor, IsolationLevel, sql
from psycopg.adapt import Dumper
from psycopg.pq import TransactionStatus
from psycopg.types.numeric import IntLoader
from psycopg.types.string import StrDumperUnknown, TextLoader

from tldw_Server_API.app.core.DB_Management.backends.publication_control import PublicationControlError
from tldw_Server_API.app.core.DB_Management.chacha.keyword_publication import require_keyword_publication
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError, ConflictError, InputError
from tldw_Server_API.tests.DB_Management import test_keyword_publication as publication_tests


@pytest.fixture(params=["postgresql"])
def publication_db(request, tmp_path):
    """Reuse the original publication fixture without generating SQLite skips."""
    yield from publication_tests.publication_db.__wrapped__(request, tmp_path)


def test_publication_pins_read_committed_before_admission(publication_db, monkeypatch):
    """A waiting writer must see commits made while it waited for admission."""
    from tldw_Server_API.app.core.DB_Management.backends import postgresql_backend as pg

    connection = pg._PublicationPostgreSQLConnection
    begin = connection._publication_owner_begin

    def start_with_repeatable_read(raw, control):
        Cursor(raw).execute("SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        pg.psycopg.Connection.commit(raw)
        begin(raw, control)

    monkeypatch.setattr(connection, "_publication_owner_begin", start_with_repeatable_read)
    with publication_db._keyword_publication() as conn:
        assert conn.execute("SHOW transaction_isolation").fetchone()["transaction_isolation"] == "read committed"


def _observe(db, expected, *, guarded=False):
    observer = db.backend.connect()
    try:
        assert observer.execute("SELECT * FROM workspaces ORDER BY id").fetchall() == expected
        if guarded:
            admission = db._connection_state().publication_admission
            for key in admission.lock_keys:
                assert observer.execute("SELECT pg_try_advisory_xact_lock(%s, %s) AS held", key).fetchone() == {
                    "held": False
                }
            assert observer.execute(
                "SELECT count(*) AS held FROM pg_locks WHERE pid=%s AND mode='ShareLock' "
                "AND relation=to_regclass('note_task_scope_authority') AND granted",
                (admission.connection.info.backend_pid,),
            ).fetchone() == {"held": 1}
    finally:
        observer.rollback()
        observer.close()


def _baseline(db):
    observer = db.backend.connect()
    try:
        return observer.execute("SELECT * FROM workspaces ORDER BY id").fetchall()
    finally:
        observer.rollback()
        observer.close()


@pytest.mark.parametrize(
    "operation",
    [
        "commit",
        "rollback",
        "close",
        "enter",
        "exit",
        "transaction",
        "pipeline",
        "autocommit",
        "isolation_level",
        "read_only",
        "deferrable",
        "tpc_begin",
        "tpc_prepare",
        "tpc_commit",
        "tpc_rollback",
        "server",
        "custom",
        "stream",
        "copy",
        "return",
        "discard",
        "shutdown",
        "store_close",
        "acquire_pool",
    ],
)
def test_pg_retained_native_controls_refuse_before_effect(publication_db, operation):
    db = publication_db
    raw = db.get_connection()._connection
    cursor = raw.cursor()
    transaction = raw.transaction()
    pipeline = raw.pipeline()
    before = _baseline(db)
    with pytest.raises(CharactersRAGDBError):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            _observe(db, before, guarded=True)
            with pytest.raises(PublicationControlError):
                if operation in {"commit", "rollback", "close", "tpc_prepare", "tpc_commit", "tpc_rollback"}:
                    getattr(raw, operation)()
                elif operation == "enter":
                    raw.__enter__()
                elif operation == "exit":
                    raw.__exit__(None, None, None)
                elif operation == "transaction":
                    transaction.__enter__()
                elif operation == "pipeline":
                    pipeline.__enter__()
                elif operation in {"autocommit", "isolation_level", "read_only", "deferrable"}:
                    setattr(raw, operation, IsolationLevel.SERIALIZABLE if operation == "isolation_level" else True)
                elif operation == "tpc_begin":
                    raw.tpc_begin("publication")
                elif operation == "server":
                    raw.cursor("publication_server")
                elif operation == "custom":
                    raw.cursor_factory = Cursor
                elif operation == "stream":
                    next(cursor.stream("SELECT 1"))
                elif operation == "copy":
                    cursor.copy("COPY workspaces TO STDOUT").__enter__()
                elif operation == "store_close":
                    db.close_connection()
                elif operation == "shutdown":
                    db.backend.get_pool().close_all()
                elif operation == "acquire_pool":
                    db.backend.get_pool().get_connection()
                else:
                    getattr(db.backend.get_pool(), f"{operation}_connection")(raw)
            assert raw.info.transaction_status == TransactionStatus.INTRANS
            _observe(db, before, guarded=True)
    assert raw.info.transaction_status == TransactionStatus.IDLE
    _observe(db, before)
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")
    assert db.workspace_store.get_workspace("fresh") is not None
    cursor.close()


@pytest.mark.parametrize(
    "command",
    [
        "BEGIN",
        "START TRANSACTION",
        "cOmMiT;",
        "END",
        "ROLLBACK",
        "ABORT",
        "SAVEPOINT retained",
        "RELEASE SAVEPOINT retained",
        "ROLLBACK TO retained",
        "PREPARE TRANSACTION 'publication'",
        "COMMIT PREPARED 'publication'",
        "ROLLBACK PREPARED 'publication'",
        "SET TRANSACTION READ ONLY",
        "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY",
        "SET standard_conforming_strings=off",
        "SET LOCAL standard_conforming_strings=off",
        "SET SESSION standard_conforming_strings=off",
        "RESET standard_conforming_strings",
        "RESET ALL",
    ],
)
def test_pg_retained_sql_controls_refuse_before_effect(publication_db, command):
    db = publication_db
    raw = db.get_connection()._connection
    cursor = raw.cursor()
    before = _baseline(db)
    with pytest.raises(CharactersRAGDBError):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            with pytest.raises(PublicationControlError):
                cursor.execute("/* prefix */\n" + command)
            assert raw.info.transaction_status == TransactionStatus.INTRANS
            assert raw.info.parameter_status("standard_conforming_strings") == "on"
            _observe(db, before, guarded=True)
    _observe(db, before)
    cursor.close()


def test_pg_lexical_mode_refusal_preserves_configuration(publication_db):
    db = publication_db
    raw = db.get_connection()._connection
    raw.execute("SET standard_conforming_strings=off")
    raw.commit()
    before = _baseline(db)
    with pytest.raises(InputError):
        with db._keyword_publication():
            pytest.fail("off-mode checkout was admitted")
    assert raw.info.transaction_status == TransactionStatus.IDLE
    assert raw.info.parameter_status("standard_conforming_strings") == "off"
    _observe(db, before)
    raw.execute("SET standard_conforming_strings=on")
    raw.commit()
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")


def test_pg_indirect_lexical_change_forces_rollback(publication_db):
    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    with pytest.raises(CharactersRAGDBError):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            with pytest.raises(PublicationControlError):
                raw.execute("SELECT set_config(%s, %s, true)", ("standard_conforming_strings", "off"))
            with pytest.raises(PublicationControlError):
                raw.execute("SELECT 1; COMMIT")
    assert raw.info.transaction_status == TransactionStatus.IDLE
    assert raw.info.parameter_status("standard_conforming_strings") == "on"
    _observe(db, before)


@pytest.mark.parametrize("wrapper", [False, True])
def test_pg_multistatement_refuses_before_first_effect(publication_db, wrapper):
    db = publication_db
    conn = db.get_connection()
    before = _baseline(db)
    with pytest.raises(CharactersRAGDBError):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            script = "INSERT INTO workspaces (id,name,client_id) VALUES ('first','First','publication-owner'); COMMIT"
            with pytest.raises((PublicationControlError, CharactersRAGDBError)):
                if wrapper:
                    conn.executescript(script)
                else:
                    conn._connection.execute(script)
            assert conn._connection.execute("SELECT id FROM workspaces WHERE id='first'").fetchall() == []
            _observe(db, before, guarded=True)
    _observe(db, before)


@pytest.mark.parametrize(
    "query, expected",
    [
        ("SELECT 'COMMIT; ROLLBACK' AS value", "COMMIT; ROLLBACK"),
        ("SELECT E'escaped\\\\; COMMIT' AS value", "escaped\\; COMMIT"),
        ("SELECT $body$COMMIT; 'quoted'$body$ AS value; -- tail", "COMMIT; 'quoted'"),
        (b"SELECT 'bytes; COMMIT' AS value", "bytes; COMMIT"),
        (sql.SQL("SELECT {} AS value").format(sql.Literal("composed; COMMIT")), "composed; COMMIT"),
    ],
)
def test_pg_full_command_lexical_forms_commit(publication_db, query, expected):
    db = publication_db
    with db._keyword_publication() as conn:
        assert conn._connection.execute(query).fetchone() == {"value": expected}
        db.workspace_store.upsert_workspace("published", "Published")
    assert db.workspace_store.get_workspace("published") is not None


@pytest.mark.parametrize("fail", [False, True])
def test_pg_executemany_finishes_internal_pipeline(publication_db, fail):
    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    try:
        with db._keyword_publication():
            with raw.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO workspaces (id,name,client_id) VALUES (%s,%s,%s)",
                    [("one", "One", db.client_id), ("two", "Two", db.client_id)],
                )
            if fail:
                raise RuntimeError("body rollback")
    except RuntimeError:
        if not fail:
            raise
    assert raw.info.transaction_status == TransactionStatus.IDLE
    if fail:
        _observe(db, before)
    else:
        assert db.workspace_store.get_workspace("one") is not None
        assert db.workspace_store.get_workspace("two") is not None


def test_pg_foreign_cursor_taints_checkout_after_factory_restored(publication_db):
    db = publication_db
    raw = db.get_connection()._connection
    factory = raw.cursor_factory
    raw.cursor_factory = Cursor
    cursor = raw.cursor()
    raw.cursor_factory = factory
    with pytest.raises(InputError):
        with db._keyword_publication():
            pytest.fail("retained foreign cursor became covered")
    assert raw.info.transaction_status == TransactionStatus.IDLE
    cursor.execute("SELECT 1 AS value")
    assert cursor.fetchone() == {"value": 1}
    raw.rollback()
    cursor.close()
    db.close_connection()
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation

    with chacha_operation(independent=True):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("fresh", "Fresh")


@pytest.mark.parametrize("path", ["configured", "constructor_fallback", "direct"])
def test_pg_all_creation_paths_have_publication_capability(pg_database_config, tmp_path, monkeypatch, path):
    from tldw_Server_API.app.core.DB_Management.backends import postgresql_backend as pg
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    if path == "constructor_fallback":
        constructor = pg.psycopg_pool.ConnectionPool
        attempts = []

        def fallback(*args, **kwargs):
            attempts.append(kwargs)
            if len(attempts) == 1:
                raise TypeError("exercise compatibility constructor")
            return constructor(*args, **kwargs)

        monkeypatch.setattr(pg.psycopg_pool, "ConnectionPool", fallback)
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(tmp_path / "factory.db", client_id="publication-owner", backend=backend)
    raw = None
    try:
        with chacha_operation(independent=True):
            raw = backend.connect() if path == "direct" else db.get_connection()._connection
            assert type(raw).__name__ == "_PublicationPostgreSQLConnection"
            assert type(raw.cursor()).__name__ == "_PublicationPostgreSQLCursor"
            raw.rollback()
            if path == "direct":
                db._apply_postgres_client_scope(raw, backend.get_pool())
                state = db._connection_state()
                state.conn, state.backend_ref = raw, backend
            with pytest.raises(CharactersRAGDBError):
                with db._keyword_publication():
                    db.workspace_store.upsert_workspace("pending", "Pending")
                    with pytest.raises(PublicationControlError):
                        raw.commit()
            assert db.workspace_store.get_workspace("pending") is None
    finally:
        db.close_all_connections()
        if raw is not None and not raw.closed and path == "direct":
            raw.close()
        backend.get_pool().close_all()


@pytest.mark.parametrize("kind", ["ordinary", "native", "raw", "pipeline", "autocommit", "notice"])
def test_pg_ineligible_borrowed_entry_preserves_native_state(publication_db, kind):
    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)

    def callback(diagnostic):
        return None

    context = None
    if kind == "ordinary":
        context = db.transaction()
    elif kind == "native":
        context = raw.transaction()
    elif kind == "pipeline":
        context = raw.pipeline()
    elif kind == "autocommit":
        raw.autocommit = True
    elif kind == "notice":
        raw.add_notice_handler(callback)
    if context is not None:
        context.__enter__()
    try:
        if kind in {"ordinary", "native", "raw"}:
            raw.execute("INSERT INTO workspaces (id,name,client_id) VALUES ('borrowed','Borrowed',%s)", (db.client_id,))
        status = raw.info.transaction_status
        with pytest.raises(InputError):
            with db._keyword_publication():
                pytest.fail("borrowed work was adopted")
        assert raw.info.transaction_status == status
        assert raw.autocommit == (kind == "autocommit")
        if kind in {"ordinary", "native", "raw"}:
            assert raw.execute("SELECT name FROM workspaces WHERE id='borrowed'").fetchone() == {"name": "Borrowed"}
        _observe(db, before)
    finally:
        if context is not None:
            context.__exit__(RuntimeError, RuntimeError("caller rollback"), None)
        else:
            raw.rollback()
        if kind == "autocommit":
            raw.autocommit = False
        elif kind == "notice":
            raw.remove_notice_handler(callback)


@pytest.mark.parametrize("reenter", ["execute", "fetch", "close", "allocate", "store_close"])
def test_pg_native_adapter_reentry_forces_complete_rollback(publication_db, reenter):
    from psycopg.adapt import Dumper
    from psycopg.types.numeric import IntDumper

    db = publication_db
    raw = db.get_connection()._connection
    retained = raw.execute("SELECT 1 AS value UNION ALL SELECT 2")
    raw.rollback()
    before = _baseline(db)
    events = []
    armed = False

    class ReentrantInt(Dumper):
        oid = 23

        def dump(self, value):
            if not armed:
                return str(value).encode("ascii")
            try:
                if reenter == "execute":
                    raw.execute("INSERT INTO workspaces (id,name,client_id) VALUES ('late','Late','publication-owner')")
                elif reenter == "fetch":
                    retained.fetchone()
                elif reenter == "close":
                    retained.close()
                elif reenter == "allocate":
                    raw.cursor()
                else:
                    db.close_connection()
            except PublicationControlError:
                events.append("blocked")
            return str(value).encode("ascii")

    raw.adapters.register_dumper(int, ReentrantInt)
    try:
        with pytest.raises(CharactersRAGDBError):
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("pending", "Pending")
                armed = True
                with pytest.raises(PublicationControlError):
                    raw.execute("SELECT %s AS adapted", (77,))
                assert events and set(events) == {"blocked"}
                _observe(db, before, guarded=True)
        _observe(db, before)
    finally:
        raw.adapters.register_dumper(int, IntDumper)
        retained.close()


def test_pg_retained_stream_refuses_at_iteration_entry(publication_db):
    db = publication_db
    raw = db.get_connection()._connection
    cursor = raw.cursor()
    stream = cursor.stream("SELECT 1 AS value")
    before = _baseline(db)
    try:
        with pytest.raises(CharactersRAGDBError):
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("pending", "Pending")
                try:
                    with pytest.raises(PublicationControlError):
                        next(stream)
                finally:
                    stream.close()
                _observe(db, before, guarded=True)
        _observe(db, before)
    finally:
        stream.close()
        cursor.close()


def test_pg_owner_start_fault_rolls_back_native_started_work(publication_db, monkeypatch):
    from psycopg import Cursor as NativeCursor

    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    execute = NativeCursor.execute

    def fault(cursor, query, *args, **kwargs):
        result = execute(cursor, query, *args, **kwargs)
        if query == "BEGIN ISOLATION LEVEL READ COMMITTED":
            raise RuntimeError("after native start")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(NativeCursor, "execute", fault)
        with pytest.raises(RuntimeError, match="after native start"):
            with db._keyword_publication():
                pytest.fail("failed native start yielded")
    assert raw.closed or raw.info.transaction_status == TransactionStatus.IDLE
    _observe(db, before)
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")


@pytest.mark.parametrize("stage", ["start", "admission"])
def test_pg_publication_driver_failure_keeps_its_sqlstate(publication_db, monkeypatch, stage):
    from psycopg.errors import AdminShutdown

    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError

    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    execute = Cursor.execute
    began = []

    def fault(cursor, query, *args, **kwargs):
        if cursor.connection is raw:
            if query == "BEGIN ISOLATION LEVEL READ COMMITTED":
                began.append(True)
                if stage == "start":
                    raise AdminShutdown("private driver text")
            elif began and raw._publication_control is not None and raw._publication_control.phase == "admitting":
                raise AdminShutdown("private driver text")
        return execute(cursor, query, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Cursor, "execute", fault)
        with pytest.raises(DatabaseError, match=f"publication {stage} failed") as caught:
            with db._keyword_publication():
                pytest.fail("failed publication yielded")
    assert caught.value.sqlstate == "57P01"
    assert "private driver text" not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    _observe(db, before)


@pytest.mark.parametrize("guard", ["authority", "advisory"])
def test_pg_guard_timeout_is_busy_and_reuses_fresh_connection(publication_db, guard):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import KeywordPublicationBusyError

    db = publication_db
    raw = db.get_connection()._connection
    raw.execute("SET lock_timeout='100ms'")
    raw.execute("SET statement_timeout='2s'")
    raw.commit()
    blocker = db.backend.connect()
    before = _baseline(db)
    try:
        if guard == "authority":
            blocker.execute("LOCK TABLE note_task_scope_authority IN SHARE ROW EXCLUSIVE MODE")
        else:
            from tldw_Server_API.app.core.DB_Management.chacha.keyword_publication import _publication_lock_keys

            blocker.execute("SELECT pg_advisory_xact_lock(%s,%s)", _publication_lock_keys("public", (db.client_id,))[0])
        with pytest.raises(KeywordPublicationBusyError):
            with db._keyword_publication():
                pytest.fail("blocked guard yielded")
        assert raw.info.transaction_status == TransactionStatus.IDLE
        assert raw._publication_control is None
        assert db._connection_state().publication_admission is None
        _observe(db, before)
    finally:
        blocker.rollback()
        blocker.close()
    with db._keyword_publication():
        assert raw.execute("SHOW lock_timeout").fetchone() == {"lock_timeout": "100ms"}
        assert raw.execute("SHOW statement_timeout").fetchone() == {"statement_timeout": "2s"}
        db.workspace_store.upsert_workspace("fresh", "Fresh")


def test_pg_post_admission_row_timeout_is_not_publication_busy(publication_db):
    from tldw_Server_API.app.core.DB_Management.backends.base import LockWaitTimeoutError
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import KeywordPublicationBusyError

    db = publication_db
    raw = db.get_connection()._connection
    raw.execute("SET lock_timeout='100ms'")
    raw.commit()
    blocker = db.backend.connect()
    before = _baseline(db)
    try:
        blocker.execute("SELECT id FROM workspaces WHERE id='existing' FOR UPDATE")
        with pytest.raises(LockWaitTimeoutError) as caught:
            with db._keyword_publication():
                db.backend.execute("UPDATE workspaces SET name='Changed' WHERE id='existing'", connection=raw)
        assert not isinstance(caught.value, KeywordPublicationBusyError)
        assert raw.info.transaction_status == TransactionStatus.IDLE
        _observe(db, before)
    finally:
        blocker.rollback()
        blocker.close()


def test_pg_join_owner_set_is_closed_and_does_not_poison_valid_owner(publication_db):
    db = publication_db
    foreign = db.backend.connect()
    try:
        with db._keyword_publication(owner_client_ids=(db.client_id, db.client_id)) as conn:
            db.workspace_store.upsert_workspace("pending", "Pending")
            with pytest.raises(InputError):
                with db._keyword_publication(owner_client_ids=(db.client_id, "foreign-owner")):
                    pytest.fail("owner set grew after admission")
            with pytest.raises(InputError):
                require_keyword_publication(db, conn, owner_client_id="foreign-owner")
            with pytest.raises(InputError):
                require_keyword_publication(db, foreign)
            with db._keyword_publication() as joined:
                require_keyword_publication(db, joined, owner_client_id=db.client_id)
        assert db.workspace_store.get_workspace("pending") is not None
    finally:
        foreign.rollback()
        foreign.close()


def test_pg_lock_keys_deduplicate_order_and_signed_pairs():
    from itertools import permutations

    from tldw_Server_API.app.core.DB_Management.chacha.keyword_publication import _publication_lock_keys

    keys = {_publication_lock_keys("public", owners) for owners in permutations(("one", "two", "one"))}
    assert len(keys) == 1
    only = keys.pop()
    assert len(only) == 2
    assert only == tuple(sorted(only))
    assert all(-(2**31) <= part < 2**31 for key in only for part in key)


@settings(max_examples=100, database=None)
@given(st.text(max_size=40), st.lists(st.text(max_size=40), max_size=10))
def test_pg_lock_keys_are_set_stable_for_unicode_owners(schema, owners):
    from tldw_Server_API.app.core.DB_Management.chacha.keyword_publication import _publication_lock_keys

    keys = _publication_lock_keys(schema, tuple(owners))
    assert keys == _publication_lock_keys(schema, tuple(reversed(owners)) + tuple(owners))
    assert keys == tuple(sorted(set(keys)))
    assert all(-(2**31) <= part < 2**31 for key in keys for part in key)


@pytest.mark.parametrize("operation", ["commit", "rollback", "execute"])
def test_pg_ordinary_dispatch_excludes_attachment(publication_db, operation, monkeypatch):
    """A retained call paused immediately before driver dispatch must exclude a fresh owner."""
    from concurrent.futures import ThreadPoolExecutor

    import psycopg

    db = publication_db
    raw = db.get_connection()._connection
    cursor = raw.cursor()
    reached = threading.Event()
    release = threading.Event()
    cls = psycopg.Cursor if operation == "execute" else psycopg.Connection
    native = getattr(cls, operation)

    def paused(obj, *args, **kwargs):
        if obj is raw or obj is cursor:
            reached.set()
            assert release.wait(10)
        return native(obj, *args, **kwargs)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        patch.setattr(cls, operation, paused)
        pending = pool.submit(cursor.execute, "SELECT 1") if operation == "execute" else pool.submit(getattr(raw, operation))
        try:
            assert reached.wait(10)
            with pytest.raises((InputError, PublicationControlError)):
                with db._keyword_publication():
                    pytest.fail("admitted across unfinished native dispatch")
        finally:
            release.set()
        pending.result(timeout=10)
    raw.rollback()
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")


@pytest.mark.parametrize("command", [
    "SET LOCAL app.current_user_id = 'another'",
    "SELECT pg_catalog.set_config('app.current_user_id', 'another', true)",
    "SELECT set_config(%s, %s, true)",
])
def test_pg_admitted_owner_cannot_change(publication_db, command):
    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    with pytest.raises(CharactersRAGDBError):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            with pytest.raises(PublicationControlError):
                raw.execute(command, ("app.current_user_id", "another") if "%s" in command else None)
    _observe(db, before)
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")


def test_pg_commit_rechecks_physical_owner_after_indirect_change(publication_db):
    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    with pytest.raises(CharactersRAGDBError):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            # Simulate a server-side effect invisible to the statement classifier.
            with Cursor(raw) as cursor:
                cursor.execute("SELECT pg_catalog.set_config('app.current_user_id', 'another', true)")
    _observe(db, before)


def test_pg_verified_binding_rejects_unchecked_owner_input(publication_db):
    db = publication_db
    before = _baseline(db)
    with pytest.raises(InputError):
        with db._keyword_publication(owner_client_ids=("foreign-owner",)):
            pytest.fail("unchecked owner input was admitted")
    raw = db.get_connection()._connection
    raw.execute("SELECT set_config('app.current_user_id', 'foreign-owner', false)")
    raw.commit()
    with pytest.raises(InputError):
        with db._keyword_publication():
            pytest.fail("mismatched native binding was admitted")
    assert raw.info.transaction_status == TransactionStatus.IDLE
    _observe(db, before)


@pytest.mark.parametrize("value", ["TRANSACTION", "ALL"])
def test_pg_unrelated_set_accepts_control_words_in_values(publication_db, value):
    db = publication_db
    with db._keyword_publication() as conn:
        conn._connection.execute(sql.SQL("SET LOCAL application_name={}").format(sql.Literal(value)))
        assert conn._connection.execute("SHOW application_name").fetchone() == {"application_name": value}
        db.workspace_store.upsert_workspace("published", "Published")
    assert db.workspace_store.get_workspace("published") is not None


def test_pg_invalid_bytes_are_fixed_refusal_and_sticky_rollback(publication_db):
    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    with pytest.raises(CharactersRAGDBError):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            with pytest.raises(PublicationControlError):
                raw.execute(b"\xff")
    _observe(db, before)


def test_pg_result_callback_cannot_reenter_native_dispatch(publication_db):
    from psycopg.rows import dict_row

    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    events = []
    armed = False

    def factory(cursor):
        make_row = dict_row(cursor)

        def row(values):
            if armed:
                try:
                    raw.commit()
                except PublicationControlError:
                    events.append("blocked")
            return make_row(values)

        return row

    raw.row_factory = factory
    try:
        with pytest.raises(CharactersRAGDBError):
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("pending", "Pending")
                retained = raw.execute("SELECT 1 AS value")
                armed = True
                with pytest.raises(PublicationControlError):
                    retained.fetchone()
                assert events == ["blocked"]
                _observe(db, before, guarded=True)
        _observe(db, before)
    finally:
        raw.row_factory = dict_row
    assert _baseline(db) == before


def test_pg_process_control_after_native_commit_preserves_object_and_unknown_outcome(publication_db, monkeypatch):
    from psycopg import Connection

    db = publication_db
    raw = db.get_connection()._connection
    commit = Connection.commit
    interruption = KeyboardInterrupt()
    record = None

    def interrupted(connection):
        commit(connection)
        if connection is raw:
            raise interruption

    with monkeypatch.context() as patch:
        patch.setattr(Connection, "commit", interrupted)
        with pytest.raises(KeyboardInterrupt) as caught:
            with db._keyword_publication():
                record = db._connection_state().publication_admission
                db.workspace_store.upsert_workspace("published", "Published")
    assert caught.value is interruption
    assert record.native_outcome == "unknown"
    assert raw.closed
    assert db._connection_state().publication_admission is None
    assert db.workspace_store.get_workspace("published") is not None
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")


def test_pg_inactive_native_context_and_custom_factory_semantics(publication_db):
    db = publication_db
    raw = db.get_connection()._connection
    with raw.transaction():
        raw.execute("INSERT INTO workspaces (id,name,client_id) VALUES ('native','Native',%s)", (db.client_id,))
        with raw.transaction(force_rollback=True):
            raw.execute("INSERT INTO workspaces (id,name,client_id) VALUES ('nested','Nested',%s)", (db.client_id,))
    assert db.workspace_store.get_workspace("native") is not None
    assert db.workspace_store.get_workspace("nested") is None
    raw.cursor_factory = Cursor
    with raw.cursor() as cursor:
        assert type(cursor) is Cursor
        cursor.execute("SELECT 7 AS value")
        assert cursor.fetchone() == {"value": 7}
    raw.rollback()


def test_pg_body_error_survives_fault_after_native_rollback(publication_db, monkeypatch):
    from psycopg import Connection

    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    rollback = Connection.rollback
    primary = RuntimeError("primary body failure")

    def interrupted(connection):
        rollback(connection)
        if connection is raw:
            raise RuntimeError("after native rollback")

    with monkeypatch.context() as patch:
        patch.setattr(Connection, "rollback", interrupted)
        with pytest.raises(RuntimeError) as caught:
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("pending", "Pending")
                raise primary
    assert caught.value is primary
    assert raw.closed
    _observe(db, before)
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")


def test_pg_unknown_rollback_is_not_reported_as_a_retryable_body_conflict(publication_db, monkeypatch):
    from psycopg import Connection

    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    rollback = Connection.rollback

    def fail_owner_rollback(connection):
        if connection is raw:
            raise RuntimeError("injected rollback failure")
        return rollback(connection)

    with monkeypatch.context() as patch:
        patch.setattr(Connection, "rollback", fail_owner_rollback)
        with pytest.raises(CharactersRAGDBError, match="settlement outcome is unknown") as caught:
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("pending", "Pending")
                raise ConflictError("retryable subject conflict")
    assert not isinstance(caught.value, ConflictError)
    assert raw.closed
    _observe(db, before)


def test_pg_confirmed_commit_then_cleanup_failure_reports_committed(publication_db, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
        BackendManagedTransaction,
        KeywordPublicationCommittedCleanupError,
    )

    db = publication_db
    raw = db.get_connection()._connection
    finish = BackendManagedTransaction._finish_publication
    record = None

    def discard_after_confirmed_commit(manager, **kwargs):
        return finish(manager, discard=True)

    with monkeypatch.context() as patch:
        patch.setattr(BackendManagedTransaction, "_finish_publication", discard_after_confirmed_commit)
        with pytest.raises(KeywordPublicationCommittedCleanupError):
            with db._keyword_publication():
                record = db._connection_state().publication_admission
                db.workspace_store.upsert_workspace("published", "Published")
    assert record.native_outcome == "committed"
    assert raw.closed
    assert db.workspace_store.get_workspace("published") is not None
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")


def test_pg_publication_pins_schema_before_dispatch(publication_db):
    """A retained cursor cannot redirect unqualified writes away from the locked schema."""
    db = publication_db
    raw = db.get_connection()._connection
    raw.execute("CREATE SCHEMA shadow")
    raw.execute("CREATE TABLE shadow.workspaces (LIKE public.workspaces)")
    raw.execute("SET search_path TO public, shadow")
    raw.commit()
    before = _baseline(db)
    for command in (
        "SET LOCAL search_path TO shadow, public",
        'SET SESSION /* path */ "search_path" = shadow',
        "RESET search_path",
        "SET SCHEMA 'shadow'",
        "SET LOCAL SCHEMA 'shadow'",
        "SET search_path FROM CURRENT",
        r'SET U&"search\005fpath" TO shadow',
        "SELECT pg_catalog.set_config('search_path', 'shadow', true)",
        r"""SELECT U&"set\005fconfig"('search_path', 'shadow', true)""",
        "SET LOCAL ROLE NONE",
        "RESET ROLE",
        "SET LOCAL SESSION AUTHORIZATION DEFAULT",
        "RESET SESSION AUTHORIZATION",
    ):
        with raw.cursor() as cursor, pytest.raises(CharactersRAGDBError):
            with db._keyword_publication():
                assert db._connection_state().publication_admission.schema_name == "public"
                db.workspace_store.upsert_workspace("pending", "Pending")
                with pytest.raises(PublicationControlError):
                    cursor.execute(command)
                with Cursor(raw) as probe:
                    assert probe.execute("SHOW search_path").fetchone()["search_path"] == "public, shadow"
                _observe(db, before, guarded=True)
        _observe(db, before)
    assert raw.execute("SELECT * FROM shadow.workspaces").fetchall() == []
    raw.rollback()


def test_pg_catalog_aliases_resolve_same_real_schema_and_keys(publication_db):
    db = publication_db
    raw = db.get_connection()._connection
    raw.execute('SET search_path TO "absent_alias", public')
    raw.commit()
    before = _baseline(db)
    with db._keyword_publication():
        record = db._connection_state().publication_admission
        first = record.lock_keys
        assert record.schema_name == "public"
        _observe(db, before, guarded=True)
    raw.execute("SET search_path TO public")
    raw.commit()
    with db._keyword_publication():
        assert db._connection_state().publication_admission.lock_keys == first


def test_pg_authority_and_advisory_share_one_native_five_second_budget(publication_db):
    import threading
    import time

    from tldw_Server_API.app.core.DB_Management.chacha.keyword_publication import _publication_lock_keys
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import KeywordPublicationBusyError

    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    authority = db.backend.connect()
    advisory = db.backend.connect()
    authority.execute("LOCK TABLE note_task_scope_authority IN SHARE ROW EXCLUSIVE MODE")
    advisory.execute("SELECT pg_advisory_xact_lock(%s,%s)", _publication_lock_keys("public", (db.client_id,))[0])
    observations = []

    def release_authority():
        try:
            observations.append(
                authority.execute(
                    "SELECT wait_event_type, wait_event FROM pg_stat_activity WHERE pid=%s",
                    (raw.info.backend_pid,),
                ).fetchone()
            )
        finally:
            authority.commit()

    release = threading.Timer(3.0, release_authority)
    release.start()
    started = time.monotonic()
    try:
        with pytest.raises(KeywordPublicationBusyError):
            with db._keyword_publication():
                pytest.fail("contended admission yielded")
        elapsed = time.monotonic() - started
        assert 4.5 <= elapsed <= 6.5
        assert raw.info.transaction_status == TransactionStatus.IDLE
        assert raw.execute("SHOW lock_timeout").fetchone() == {"lock_timeout": "0"}
        raw.rollback()
        _observe(db, before)
    finally:
        release.join()
        authority.rollback()
        authority.close()
        advisory.rollback()
        advisory.close()
    assert observations == [{"wait_event_type": "Lock", "wait_event": "relation"}]
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")


def test_pg_entry_error_survives_fault_after_native_cleanup(publication_db, monkeypatch):
    from psycopg import Connection

    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    execute = Cursor.execute
    rollback = Connection.rollback
    primary = RuntimeError("primary native start failure")

    def failed_start(cursor, query, *args, **kwargs):
        result = execute(cursor, query, *args, **kwargs)
        if cursor.connection is raw and query == "BEGIN ISOLATION LEVEL READ COMMITTED":
            raise primary
        return result

    def failed_cleanup(connection):
        rollback(connection)
        if connection is raw:
            raise RuntimeError("after native cleanup")

    with monkeypatch.context() as patch:
        patch.setattr(Cursor, "execute", failed_start)
        patch.setattr(Connection, "rollback", failed_cleanup)
        with pytest.raises(RuntimeError) as caught:
            with db._keyword_publication():
                pytest.fail("failed owner start yielded")
    assert caught.value is primary
    assert raw.closed
    assert db._connection_state().publication_admission is None
    _observe(db, before)


def test_pg_direct_lease_is_visible_to_pool_shutdown_with_pooled_borrower(pg_database_config, tmp_path):
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    backend = DatabaseBackendFactory.create_backend(replace(pg_database_config, pool_size=1))
    db = CharactersRAGDB(tmp_path / "direct-lease.db", client_id="publication-owner", backend=backend)
    db.close_connection()
    pool = backend.get_pool()
    first = pool.get_connection()
    raw = None
    try:
        with chacha_operation(independent=True):
            raw = backend.connect()
            backend.apply_and_verify_scope(raw, fallback_user_id=db.client_id)
            state = db._connection_state()
            state.conn, state.backend_ref = raw, backend
            assert raw is not first
            before = _baseline(db)
            with pytest.raises(CharactersRAGDBError):
                with db._keyword_publication():
                    db.workspace_store.upsert_workspace("pending", "Pending")
                    with pytest.raises(PublicationControlError):
                        pool.close_all()
                    assert not pool._closed
                    _observe(db, before, guarded=True)
            _observe(db, before)
        assert raw.closed
        assert pool._connections == [first]
    finally:
        pool.return_connection(first)
        db.close_all_connections()
        if raw is not None and not raw.closed:
            raw.close()
        pool.close_all()


@pytest.mark.parametrize("collision", [False, True])
def test_pg_other_owner_keys_only_control_serialization(publication_db, monkeypatch, collision):
    from tldw_Server_API.app.core.DB_Management.chacha import keyword_publication as publication
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import KeywordPublicationBusyError

    db = publication_db
    raw = db.get_connection()._connection
    raw.execute("SET lock_timeout='100ms'")
    raw.commit()
    before = _baseline(db)
    if collision:

        def colliding_keys(schema, owners):
            return ((42, 42),)

        monkeypatch.setattr(publication, "_publication_lock_keys", colliding_keys)
    blocker = db.backend.connect()
    try:
        blocker.execute(
            "SELECT pg_advisory_xact_lock(%s,%s)", publication._publication_lock_keys("public", ("foreign-owner",))[0]
        )
        if collision:
            with pytest.raises(KeywordPublicationBusyError):
                with db._keyword_publication():
                    pytest.fail("colliding key did not serialize")
        else:
            with db._keyword_publication():
                _observe(db, before, guarded=True)
        with pytest.raises(InputError):
            with db._keyword_publication(owner_client_ids=("foreign-owner",)):
                pytest.fail("lock key granted owner membership")
        _observe(db, before)
    finally:
        blocker.rollback()
        blocker.close()
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")


@pytest.mark.parametrize("search_path", ["public", "public, misplaced"])
def test_pg_catalog_missing_or_mixed_authority_fails_closed(publication_db, search_path):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError

    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    raw.execute("CREATE SCHEMA misplaced")
    raw.execute("ALTER TABLE note_task_scope_authority SET SCHEMA misplaced")
    raw.execute(sql.SQL("SET search_path TO {} ").format(sql.SQL(search_path)))
    raw.commit()
    try:
        with pytest.raises(SchemaError):
            with db._keyword_publication():
                pytest.fail("unsupported schema was admitted")
        assert raw.info.transaction_status == TransactionStatus.IDLE
        assert db._connection_state().publication_admission is None
        _observe(db, before)
    finally:
        raw.execute("ALTER TABLE misplaced.note_task_scope_authority SET SCHEMA public")
        raw.execute("DROP SCHEMA misplaced")
        raw.execute("SET search_path TO public")
        raw.commit()
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")


def test_pg_private_integer_adaptation_preserves_expected_guards(publication_db):
    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)

    class ShiftedInt(Dumper):
        oid = 23

        def dump(self, value):
            return str(value + 1).encode("ascii")

    raw.adapters.register_dumper(int, ShiftedInt)
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("pending", "Pending")
        _observe(db, before, guarded=True)
        assert raw.execute("SELECT %s::integer AS value", (41,)).fetchone() == {"value": 42}
    assert raw.execute("SELECT %s::integer AS value", (41,)).fetchone() == {"value": 42}
    raw.rollback()


def test_pg_private_text_loading_rejects_forged_owner(publication_db):
    db = publication_db
    raw = db.get_connection()._connection
    raw.execute("SELECT set_config('app.current_user_id', 'foreign-owner', false)")
    raw.commit()
    before = _baseline(db)

    class SpoofedBinding(TextLoader):
        def load(self, data):
            value = super().load(data)
            return db.client_id if value == "foreign-owner" else value

    raw.adapters.register_loader("text", SpoofedBinding)
    with pytest.raises(InputError):
        with db._keyword_publication():
            pytest.fail("custom loader forged the physical owner binding")
    _observe(db, before)
    assert raw.execute("SELECT current_setting('app.current_user_id') AS owner").fetchone() == {"owner": db.client_id}
    raw.rollback()
    assert raw.execute("SELECT current_setting('app.current_user_id') = 'foreign-owner' AS physical").fetchone() == {
        "physical": True
    }
    raw.rollback()


def test_pg_private_string_adaptation_preserves_catalog_inputs(publication_db):
    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)

    class RenamedTable(StrDumperUnknown):
        def dump(self, value):
            return super().dump("public-adapted" if value == "notes" else value)

    raw.adapters.register_dumper(str, RenamedTable)
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("pending", "Pending")
        _observe(db, before, guarded=True)
        assert raw.execute("SELECT %s::text AS value", ("notes",)).fetchone() == {"value": "public-adapted"}
    assert raw.execute("SELECT %s::text AS value", ("notes",)).fetchone() == {"value": "public-adapted"}
    raw.rollback()


@pytest.mark.parametrize(
    "oid,sql_type,value,changed", [(19, "name", "public", "renamed"), (18, '"char"', "r", "v"), (20, "bigint", 0, 123)]
)
def test_pg_private_metadata_loading_preserves_catalog_and_timeout(publication_db, oid, sql_type, value, changed):
    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    base = IntLoader if oid == 20 else TextLoader

    class ChangedMetadata(base):
        def load(self, data):
            loaded = super().load(data)
            return changed if loaded == value else loaded

    raw.adapters.register_loader(oid, ChangedMetadata)
    with db._keyword_publication():
        record = db._connection_state().publication_admission
        assert record.schema_name == "public"
        db.workspace_store.upsert_workspace("pending", "Pending")
        _observe(db, before, guarded=True)
        assert raw.execute("SHOW lock_timeout").fetchone() == {"lock_timeout": "0"}
        assert raw.execute(f"SELECT %s::{sql_type} AS value", (value,)).fetchone() == {"value": changed}
    assert raw.execute(f"SELECT %s::{sql_type} AS value", (value,)).fetchone() == {"value": changed}
    raw.rollback()


@pytest.fixture(params=["configured", "direct"])
def lifecycle_lease(publication_db, request):
    db = publication_db
    if request.param == "direct":
        raw = db.backend.connect()
        db.backend.apply_and_verify_scope(raw, fallback_user_id=db.client_id)
        raw.commit()
        state = db._connection_state()
        state.conn, state.backend_ref = raw, db.backend
    else:
        raw = db.get_connection()._connection
    try:
        yield db, raw, db.backend.get_pool()
    finally:
        state = db._connection_state()
        state.conn = state.backend_ref = None
        if not raw.closed:
            db.backend.get_pool().discard_connection(raw)


def _lifecycle_action(db, raw, pool, action):
    if action == "shutdown":
        pool.close_all()
    elif action == "disconnect":
        db.backend.disconnect(raw)
    elif action == "native_close":
        raw.close()
    else:
        getattr(pool, f"{action}_connection")(raw)


@pytest.mark.parametrize("action", ["return", "discard", "invalidate", "shutdown", "disconnect", "native_close"])
def test_pg_lifecycle_attachment_first_refuses_before_effect(lifecycle_lease, action):
    db, raw, pool = lifecycle_lease
    before = _baseline(db)
    resume = threading.Event()
    done = threading.Event()
    errors = []

    def lifecycle():
        try:
            assert resume.wait(5)
            _lifecycle_action(db, raw, pool, action)
        except BaseException as exc:  # noqa: BLE001 - preserve scheduling worker failures
            errors.append(exc)
        finally:
            done.set()

    worker = threading.Thread(target=lifecycle, name="round1-lifecycle")
    worker.start()
    try:
        with pytest.raises(CharactersRAGDBError):
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("pending", "Pending")
                _observe(db, before, guarded=True)
                resume.set()
                assert done.wait(5)
                assert len(errors) == 1 and isinstance(errors[0], PublicationControlError)
                assert not raw.closed and not pool._closed
                assert any(item is raw for item in pool._connections)
                _observe(db, before, guarded=True)
        _observe(db, before)
    finally:
        resume.set()
        worker.join(5)
        assert not worker.is_alive()


@pytest.mark.parametrize("action", ["return", "discard", "invalidate", "shutdown", "disconnect", "native_close"])
def test_pg_lifecycle_first_reservation_rejects_attachment(lifecycle_lease, monkeypatch, action):
    from psycopg import Connection

    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError

    db, raw, pool = lifecycle_lease
    before = _baseline(db)
    checked = threading.Event()
    resume = threading.Event()
    errors = []
    native_close = Connection.close
    lock = pool._lock

    def pause():
        if threading.current_thread().name == "round1-lifecycle" and not checked.is_set():
            checked.set()
            assert resume.wait(5), "attachment never released lifecycle boundary"

    class ScheduledLock:
        """Delegate the existing lock; pause only after its first real release."""

        def __enter__(self):
            lock.acquire()
            return self

        def __exit__(self, *args):
            lock.release()
            pause()

        def acquire(self, *args, **kwargs):
            return lock.acquire(*args, **kwargs)

        def release(self):
            lock.release()

    def close(connection):
        if connection is raw:
            pause()
        return native_close(connection)

    scheduled = ScheduledLock()
    monkeypatch.setattr(pool, "_lock", scheduled)
    monkeypatch.setattr(Connection, "close", close)

    def lifecycle():
        try:
            _lifecycle_action(db, raw, pool, action)
        except BaseException as exc:  # noqa: BLE001 - preserve scheduling worker failures
            errors.append(exc)

    worker = threading.Thread(target=lifecycle, name="round1-lifecycle")
    worker.start()
    try:
        assert checked.wait(5), "lifecycle never reached the native-effect boundary"
        assert lock.acquire(timeout=1), "native lifecycle effect holds the bookkeeping lock"
        lock.release()
        with pytest.raises((DatabaseError, InputError)):
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("pending", "Pending")
                _observe(db, before, guarded=True)
                pytest.fail("retiring checkout admitted a new generation")
        _observe(db, before)
    finally:
        resume.set()
        worker.join(5)
        assert not worker.is_alive(), "bounded lifecycle worker failed to drain"
    assert errors == []


def test_pg_operation_retirement_reserves_before_attachment(lifecycle_lease, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
    from tldw_Server_API.app.core.DB_Management.chacha import operation_scope
    from tldw_Server_API.app.core.DB_Management.chacha.keyword_publication import _PublicationAdmission

    db, raw, pool = lifecycle_lease
    state = db._connection_state()
    before = _baseline(db)
    checked = threading.Event()
    resume = threading.Event()
    errors = []
    guard = operation_scope.guard_publication_lifecycle

    def schedule_after_preflight(connection=None, state=None):
        guard(connection, state)
        if connection is raw and threading.current_thread().name == "round1-release" and not checked.is_set():
            checked.set()
            assert resume.wait(5)

    def release():
        try:
            state.release()
        except BaseException as exc:  # noqa: BLE001 - preserve scheduling worker failures
            errors.append(exc)

    monkeypatch.setattr(operation_scope, "guard_publication_lifecycle", schedule_after_preflight)
    worker = threading.Thread(target=release, name="round1-release")
    candidate = _PublicationAdmission(raw, state)
    worker.start()
    try:
        assert checked.wait(5)
        # This tests attachment before BEGIN; complete native guarded bodies
        # are independently observed in both lifecycle-order regressions.
        with pytest.raises(DatabaseError):
            pool._attach_publication(candidate)
        assert state.conn is raw
        assert state.publication_admission is None
        _observe(db, before)
    finally:
        if state.publication_admission is candidate:
            candidate.retire()
        resume.set()
        worker.join(5)
        assert not worker.is_alive()
    assert errors == []


def test_pg_unsupported_generic_pool_cannot_admit_native_publication(publication_db, monkeypatch):
    db = publication_db
    raw = db.get_connection()._connection
    pool = db.backend.get_pool()
    before = _baseline(db)
    generic = SimpleNamespace(
        get_connection=pool.get_connection,
        return_connection=pool.return_connection,
        _attach_publication=pool._attach_publication,
    )
    with monkeypatch.context() as patch:
        patch.setattr(db.backend, "_pool", generic)
        with pytest.raises(InputError):
            with db._keyword_publication():
                pytest.fail("unsupported generic pool admitted a native publication")
    assert raw.info.transaction_status == TransactionStatus.IDLE
    assert db._connection_state().publication_admission is None
    _observe(db, before)


def test_pg_private_void_loading_does_not_invoke_public_conversion(publication_db):
    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    conversions = []

    class PublicVoid(TextLoader):
        def load(self, data):
            conversions.append(raw._publication_control.phase if raw._publication_control is not None else "inactive")
            return "public-void"

    raw.adapters.register_loader(2278, PublicVoid)
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("pending", "Pending")
        _observe(db, before, guarded=True)
        assert conversions == [], "private advisory result used public conversion"
        assert raw.execute("SELECT pg_advisory_xact_lock(1234,4321) AS value").fetchone() == {"value": "public-void"}
        assert conversions == ["active"]
    assert raw.execute("SELECT pg_advisory_xact_lock(1234,4321) AS value").fetchone() == {"value": "public-void"}
    assert conversions == ["active", "inactive"]
    raw.rollback()


def test_pg_private_advisory_operation_uses_actual_catalog(publication_db):
    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    raw.execute("CREATE SCHEMA shadow")
    raw.execute(
        "CREATE FUNCTION shadow.pg_advisory_xact_lock(integer,integer) RETURNS void "
        "LANGUAGE SQL AS 'SELECT pg_catalog.pg_sleep(0)'"
    )
    raw.execute("SET search_path TO shadow,public,pg_catalog")
    raw.commit()
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("pending", "Pending")
        _observe(db, before, guarded=True)


def test_pg_private_owner_metadata_uses_actual_catalog(publication_db):
    db = publication_db
    raw = db.get_connection()._connection
    raw.execute("CREATE SCHEMA shadow")
    raw.execute(
        "CREATE FUNCTION shadow.current_setting(text,boolean) RETURNS text "
        "LANGUAGE SQL AS 'SELECT ''publication-owner''::text'"
    )
    raw.execute("SELECT pg_catalog.set_config('app.current_user_id','foreign-owner',false)")
    raw.execute("SET search_path TO shadow,public,pg_catalog")
    raw.commit()
    with pytest.raises(InputError):
        with db._keyword_publication():
            pytest.fail("shadow function forged physical owner metadata")


@pytest.mark.parametrize("retained", ["fresh", "inactive", "previous"])
def test_pg_iteration_row_factory_reentry_forces_owner_rollback(publication_db, retained):
    from psycopg.rows import dict_row

    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    events = []
    armed = False
    cursor = None
    iterator = None
    refused = False
    admission = None

    def factory(native_cursor):
        make_row = dict_row(native_cursor)

        def row(values):
            if armed and not events:
                try:
                    raw.execute(
                        "INSERT INTO workspaces (id,name,client_id) "
                        "VALUES ('reentrant','Reentrant','publication-owner')"
                    )
                except PublicationControlError:
                    events.append("blocked")
                else:
                    events.append("native-insert-accepted")
            return make_row(values)

        return row

    raw.row_factory = factory
    try:
        if retained != "fresh":
            cursor = raw.execute("SELECT 41 AS value UNION ALL SELECT 42")
            iterator = iter(cursor)
            raw.rollback()
            if retained == "previous":
                with db._keyword_publication():
                    previous = db._connection_state().publication_admission
                    assert next(iterator) == {"value": 41}
                assert previous.phase == "retired"
        try:
            with db._keyword_publication():
                admission = db._connection_state().publication_admission
                db.workspace_store.upsert_workspace("pending", "Pending")
                _observe(db, before, guarded=True)
                if iterator is None:
                    cursor = raw.execute("SELECT 41 AS value")
                    iterator = iter(cursor)
                armed = True
                try:
                    next(iterator)
                except PublicationControlError:
                    refused = True
                _observe(db, before, guarded=True)
        except CharactersRAGDBError:
            pass
    finally:
        raw.row_factory = dict_row
        if cursor is not None:
            cursor.close()
    after = _baseline(db)
    assert events == ["blocked"], (events, admission.native_outcome, after)
    assert refused
    assert admission.native_outcome == "rolled_back"
    assert raw.info.transaction_status == TransactionStatus.IDLE
    assert raw._publication_control is None
    assert db._connection_state().publication_admission is None
    assert after == before
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")
    assert db.workspace_store.get_workspace("fresh") is not None


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("none_row", [False, True])
def test_pg_iteration_preserves_native_protocol_rows_and_reuse(publication_db, active, none_row):
    from contextlib import nullcontext
    from types import GeneratorType

    from psycopg.rows import dict_row

    db = publication_db
    raw = db.get_connection()._connection
    native_next = hasattr(Cursor, "__next__")
    factory = (lambda cursor: lambda values: None) if none_row else dict_row
    expected = ([None, None] if native_next else []) if none_row else [{"value": 1}, {"value": 2}]
    with raw.cursor(row_factory=factory) as cursor:
        with db._keyword_publication() if active else nullcontext():
            cursor.execute("SELECT 1 AS value UNION ALL SELECT 2")
            iterator = iter(cursor)
            if native_next:
                assert iterator is cursor
            else:
                assert isinstance(iterator, GeneratorType)
                assert iterator is not cursor
                with pytest.raises(TypeError):
                    next(cursor)
            assert list(iterator) == expected
            with pytest.raises(StopIteration):
                next(iterator)
            cursor.execute("SELECT 3 AS value")
            reused = ([None] if native_next else []) if none_row else [{"value": 3}]
            assert list(cursor) == reused
            cursor.scroll(0, "absolute")
            assert list(cursor) == reused
        if not active:
            raw.rollback()
    assert raw.info.transaction_status == TransactionStatus.IDLE
    assert raw._publication_control is None


def test_pg_iteration_releases_dispatch_between_consumer_rows(publication_db):
    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    with db._keyword_publication():
        admission = db._connection_state().publication_admission
        with raw.cursor() as cursor:
            cursor.execute("SELECT 1 AS value UNION ALL SELECT 2")
            iterator = iter(cursor)
            assert next(iterator) == {"value": 1}
            db.workspace_store.upsert_workspace("between", "Between")
            _observe(db, before, guarded=True)
            assert next(iterator) == {"value": 2}
            with pytest.raises(StopIteration):
                next(iterator)
    assert admission.native_outcome == "committed"
    assert raw._publication_control is None
    assert db.workspace_store.get_workspace("between") is not None


@pytest.mark.parametrize("active", [False, True])
def test_pg_iteration_preserves_conversion_exception_identity(publication_db, active):
    from contextlib import nullcontext

    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    fault = RuntimeError("native row conversion fault")

    def factory(cursor):
        def row(values):
            raise fault

        return row

    with raw.cursor(row_factory=factory) as cursor:
        try:
            with pytest.raises(RuntimeError) as caught:
                with db._keyword_publication() if active else nullcontext():
                    if active:
                        db.workspace_store.upsert_workspace("pending", "Pending")
                        _observe(db, before, guarded=True)
                    cursor.execute("SELECT 1 AS value")
                    next(iter(cursor))
            assert caught.value is fault
        finally:
            if not active:
                raw.rollback()
    assert raw.info.transaction_status == TransactionStatus.IDLE
    assert raw._publication_control is None
    _observe(db, before)


def test_pg_iteration_retirement_does_not_cache_native_generator(publication_db):
    db = publication_db
    raw = db.get_connection()._connection
    with raw.cursor() as cursor:
        with db._keyword_publication():
            cursor.execute("SELECT 1 AS value UNION ALL SELECT 2")
            iterator = iter(cursor)
            assert next(iterator) == {"value": 1}
            if not hasattr(Cursor, "__next__"):
                iterator.close()
                with pytest.raises(StopIteration):
                    next(iterator)
                assert list(cursor) == [{"value": 2}]
            else:
                assert next(iterator) == {"value": 2}
            with pytest.raises(StopIteration):
                next(iterator)
            cursor.execute("SELECT 3 AS value")
            if hasattr(Cursor, "__next__"):
                assert next(iterator) == {"value": 3}
            else:
                with pytest.raises(StopIteration):
                    next(iterator)
                assert list(cursor) == [{"value": 3}]
    assert raw._publication_control is None


def test_pg_iteration_native_generator_close_fences_retained_row_finalizer(publication_db):
    db = publication_db
    raw = db.get_connection()._connection
    if hasattr(Cursor, "__next__"):
        with raw.cursor() as cursor:
            assert iter(cursor) is cursor
        return
    before = _baseline(db)
    events = []
    refused = False

    class Row:
        def __del__(self):
            try:
                raw.execute(
                    "INSERT INTO workspaces (id,name,client_id) VALUES ('finalizer','Finalizer','publication-owner')"
                )
            except PublicationControlError:
                events.append("blocked")
            else:
                events.append("native-insert-accepted")

    with raw.cursor(row_factory=lambda cursor: lambda values: Row()) as cursor:
        try:
            with db._keyword_publication():
                admission = db._connection_state().publication_admission
                db.workspace_store.upsert_workspace("pending", "Pending")
                cursor.execute("SELECT 1 AS value UNION ALL SELECT 2")
                iterator = iter(cursor)
                next(iterator)
                assert events == []
                _observe(db, before, guarded=True)
                try:
                    iterator.close()
                except PublicationControlError:
                    refused = True
                with pytest.raises(StopIteration):
                    next(iterator)
                _observe(db, before, guarded=True)
        except CharactersRAGDBError:
            pass
    assert events == ["blocked"], (events, admission.native_outcome, _baseline(db))
    assert refused
    assert admission.native_outcome == "rolled_back"
    assert raw._publication_control is None
    assert raw.info.transaction_status == TransactionStatus.IDLE
    _observe(db, before)


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_pg_batch_returning_preserves_native_results_and_settlement(publication_db, active, fail):
    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    first = dict(before[0], name="First", description="first batch row")
    second = dict(before[0], name="Second", description="second batch row")
    with raw.cursor() as cursor:
        try:
            with db._keyword_publication() if active else raw.transaction():
                assert (
                    cursor.executemany(
                        "UPDATE workspaces SET name=%s,description=%s WHERE id=%s RETURNING *",
                        [("First", "first batch row", "existing"), ("Second", "second batch row", "existing")],
                        returning=True,
                    )
                    is None
                )
                assert raw.info.pipeline_status.name == "OFF"
                assert cursor.fetchall() == [first]
                assert cursor.nextset() is True
                assert cursor.fetchall() == [second]
                assert cursor.nextset() is None
                _observe(db, before, guarded=active)
                if fail:
                    raise RuntimeError("batch body rollback")
        except RuntimeError:
            if not fail:
                raise
    assert raw.info.pipeline_status.name == "OFF"
    assert raw.info.transaction_status == TransactionStatus.IDLE
    assert raw._publication_control is None
    _observe(db, before if fail else [second])


@pytest.mark.parametrize("returning", [False, True])
def test_pg_batch_empty_preserves_owner_rollback(publication_db, returning):
    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    with raw.cursor() as cursor:
        with pytest.raises(RuntimeError, match="empty batch rollback"):
            with db._keyword_publication():
                raw.execute("UPDATE workspaces SET name='Pending' WHERE id='existing'")
                assert cursor.executemany("UPDATE workspaces SET name=%s WHERE id=%s", [], returning=returning) is None
                assert cursor.description is None
                assert cursor.nextset() is None
                assert raw.info.pipeline_status.name == "OFF"
                _observe(db, before, guarded=True)
                raise RuntimeError("empty batch rollback")
    assert raw.info.transaction_status == TransactionStatus.IDLE
    assert raw._publication_control is None
    _observe(db, before)


@pytest.mark.parametrize(
    "active,caught", [(False, False), (True, False), (True, True)], ids=["inactive", "active", "active-caught"]
)
def test_pg_batch_native_sql_error_rolls_back_whole_rows(publication_db, active, caught):
    from contextlib import nullcontext

    from psycopg.errors import DivisionByZero

    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    with raw.cursor() as cursor:
        with pytest.raises(CharactersRAGDBError if caught else DivisionByZero):
            with db._keyword_publication() if active else raw.transaction():
                raw.execute("UPDATE workspaces SET name='Pending' WHERE id='existing'")
                with pytest.raises(DivisionByZero) if caught else nullcontext():
                    cursor.executemany(
                        "UPDATE workspaces SET version=100 / %s WHERE id=%s",
                        [(2, "existing"), (0, "existing"), (1, "existing")],
                    )
                if caught:
                    assert raw.info.pipeline_status.name == "OFF"
                    assert raw.info.transaction_status == TransactionStatus.INERROR
                    assert db._connection_state().publication_admission.rollback_only
                    _observe(db, before)
        assert raw.info.pipeline_status.name == "OFF"
        assert raw.info.transaction_status == TransactionStatus.IDLE
        assert raw._publication_control is None
        _observe(db, before)
        with db._keyword_publication():
            assert cursor.execute("SELECT 41 AS value").fetchone() == {"value": 41}


@pytest.mark.parametrize("callback", ["adapter", "result"])
def test_pg_batch_callback_public_pipeline_refusal_is_sticky(publication_db, callback):
    from psycopg.rows import dict_row

    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    events = []
    pipeline_states = []

    def attempt_pipeline():
        if not events:
            pipeline_states.append(raw.info.pipeline_status.name)
            try:
                with raw.pipeline():
                    events.append("public-pipeline-accepted")
            except PublicationControlError:
                events.append("blocked")

    class PipelineInt(Dumper):
        oid = 23

        def dump(self, value):
            attempt_pipeline()
            return str(value).encode("ascii")

    def factory(cursor):
        if callback == "result":
            attempt_pipeline()
        return dict_row(cursor)

    with raw.cursor(row_factory=factory) as cursor:
        if callback == "adapter":
            cursor.adapters.register_dumper(int, PipelineInt)
        with pytest.raises(CharactersRAGDBError):
            with db._keyword_publication():
                admission = db._connection_state().publication_admission
                raw.execute("UPDATE workspaces SET name='Pending' WHERE id='existing'")
                with pytest.raises(PublicationControlError):
                    cursor.executemany(
                        "UPDATE workspaces SET version=%s WHERE id=%s RETURNING *",
                        [(41, "existing"), (42, "existing")],
                        returning=True,
                    )
                assert raw.info.pipeline_status.name == "OFF"
                assert admission.rollback_only
                _observe(db, before, guarded=True)
                assert raw.execute("SELECT 43 AS value").fetchone() == {"value": 43}
                assert admission.rollback_only
    assert events == ["blocked"]
    assert pipeline_states == ["ON"]
    assert admission.native_outcome == "rolled_back"
    assert raw.info.transaction_status == TransactionStatus.IDLE
    assert raw._publication_control is None
    _observe(db, before)


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("path", ["backend", "wrapper", "store"])
def test_pg_batch_shared_callers_preserve_distinct_contracts(publication_db, active, path):
    from tldw_Server_API.app.core.DB_Management.backends.base import QueryResult
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import BackendCursorWrapper

    db = publication_db
    wrapper = db.get_connection()
    raw = wrapper._connection
    before = _baseline(db)
    query = "UPDATE workspaces SET name=?,description=? WHERE id=?"
    params = [("First", "first batch row", "existing"), ("Second", "second batch row", "existing")]
    with db._keyword_publication() if active else raw.transaction():
        if path == "backend":
            result = db.backend.execute_many(query, params, connection=raw)
            assert isinstance(result, QueryResult)
            assert result.rows == []
            assert result.rowcount == 2
        else:
            result = wrapper.executemany(query, params) if path == "wrapper" else db.execute_many(query, params)
            assert isinstance(result, BackendCursorWrapper)
            assert result._connection is raw
            assert result.fetchall() == []
            assert result.rowcount == 2
            result.close()
        assert raw.info.pipeline_status.name == "OFF"
        _observe(db, before, guarded=active)
    assert raw.info.transaction_status == TransactionStatus.IDLE
    assert raw._publication_control is None
    _observe(db, [dict(before[0], name="Second", description="second batch row")])


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("failure_type", [ValueError, StopIteration], ids=["value-error", "stop-iteration"])
def test_pg_batch_atomicity_caught_adaptation_preserves_whole_rows(publication_db, active, failure_type):
    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    failure = failure_type("second batch adaptation failed")
    events = []
    evidence = {}
    batch_error = None
    owner_error = None
    admission = None

    class FailingInt(Dumper):
        oid = 23

        def dump(self, value):
            events.append(value)
            if value == 42:
                raise failure
            return str(value).encode("ascii")

    with raw.cursor() as cursor:
        cursor.adapters.register_dumper(int, FailingInt)
        try:
            with db._keyword_publication() if active else raw.transaction():
                admission = db._connection_state().publication_admission
                try:
                    cursor.executemany(
                        "UPDATE workspaces SET version=%s WHERE id=%s", [(41, "existing"), (42, "existing")]
                    )
                except (ValueError, RuntimeError, StopIteration) as caught:
                    batch_error = caught
                evidence["pipeline"] = raw.info.pipeline_status.name
                evidence["transaction"] = raw.info.transaction_status
                evidence["poisoned"] = admission.rollback_only if active else None
                evidence["later_read"] = raw.execute("SELECT 43 AS value").fetchone()
                evidence["still_poisoned"] = admission.rollback_only if active else None
        except CharactersRAGDBError as caught:
            owner_error = caught
    after = _baseline(db)
    # All oracles follow settlement: a RED assertion must not cause owner rollback.
    assert after == (before if active else [dict(before[0], version=41)]), evidence
    assert events == [41, 42]
    if failure_type is StopIteration:
        # Native batch generators apply PEP 479; keep the original failure cause.
        assert type(batch_error) is RuntimeError
        assert batch_error.__cause__ is failure
    else:
        assert batch_error is failure
    assert evidence["pipeline"] == "OFF"
    assert evidence["transaction"] == TransactionStatus.INTRANS
    assert evidence["later_read"] == {"value": 43}
    if active:
        assert evidence["poisoned"] and evidence["still_poisoned"]
        assert isinstance(owner_error, CharactersRAGDBError)
        assert admission.native_outcome == "rolled_back"
    else:
        assert owner_error is None
    assert raw.info.transaction_status == TransactionStatus.IDLE
    assert raw._publication_control is None
    with db._keyword_publication():
        raw.execute("UPDATE workspaces SET name='Fresh' WHERE id='existing'")
    _observe(db, [dict(after[0], name="Fresh")])


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("failure_type", [StopIteration, ValueError], ids=["stop-iteration", "value-error"])
def test_pg_completion_callback_failure_preserves_atomicity(publication_db, active, failure_type):
    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    failure = failure_type("second row maker failed")
    events = []
    evidence = {}
    callback_error = None
    owner_error = None

    def factory(cursor):
        def row(values):
            events.append(values[0])
            if values[0] == 42:
                raise failure
            return {"value": values[0]}

        return row

    with raw.cursor(row_factory=factory) as cursor:
        try:
            with db._keyword_publication() if active else raw.transaction():
                admission = db._connection_state().publication_admission if active else None
                raw.execute("UPDATE workspaces SET name='Partial' WHERE id='existing'")
                cursor.execute("SELECT 41 AS value UNION ALL SELECT 42")
                iterator = iter(cursor)
                evidence["first"] = next(iterator)
                try:
                    next(iterator)
                except (StopIteration, RuntimeError, ValueError) as caught:
                    callback_error = caught
                evidence["pipeline"] = raw.info.pipeline_status.name
                evidence["transaction"] = raw.info.transaction_status
                evidence["poisoned"] = admission.rollback_only if active else None
                evidence["later_read"] = raw.execute("SELECT 43 AS value").fetchone()
                evidence["still_poisoned"] = admission.rollback_only if active else None
        except CharactersRAGDBError as caught:
            owner_error = caught
    after = _baseline(db)
    assert after == (before if active else [dict(before[0], name="Partial")]), evidence
    if failure_type is StopIteration and not hasattr(Cursor, "__next__"):
        assert type(callback_error) is RuntimeError and callback_error.__cause__ is failure
    else:
        assert callback_error is failure
    assert events == [41, 42] and evidence["first"] == {"value": 41}
    assert evidence["pipeline"] == "OFF" and evidence["transaction"] == TransactionStatus.INTRANS
    assert evidence["later_read"] == {"value": 43}
    if active:
        assert evidence["poisoned"] and evidence["still_poisoned"]
        assert isinstance(owner_error, CharactersRAGDBError)
        assert admission.native_outcome == "rolled_back"
    else:
        assert owner_error is None
    assert raw.info.transaction_status == TransactionStatus.IDLE
    assert raw._publication_control is None
    with db._keyword_publication():
        raw.execute("UPDATE workspaces SET name='Fresh' WHERE id='existing'")
    _observe(db, [dict(after[0], name="Fresh")])


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("none_row", [False, True])
def test_pg_completion_batch_returning_nextset_exhaustion_commits(publication_db, active, none_row):
    db = publication_db
    raw = db.get_connection()._connection
    before = _baseline(db)
    sets = []
    owner_error = None
    factory = (lambda cursor: lambda values: None) if none_row else None
    expected_sets = [[{"version": 41}], [{"version": 42}]]
    if none_row:
        # Some psycopg iterators use a None row as their exhaustion sentinel.
        with raw.transaction(), Cursor(raw, row_factory=factory) as native:
            native.execute("SELECT 1")
            expected_sets = [list(native)] * 2
    with raw.cursor(**({"row_factory": factory} if none_row else {})) as cursor:
        try:
            with db._keyword_publication() if active else raw.transaction():
                admission = db._connection_state().publication_admission if active else None
                native_return = cursor.executemany(
                    "UPDATE workspaces SET version=%s WHERE id='existing' RETURNING version",
                    [(41,), (42,)],
                    returning=True,
                )
                sets.append(list(cursor))
                advanced = cursor.nextset()
                sets.append(list(cursor))
                exhausted = cursor.nextset()
                poisoned = admission.rollback_only if active else None
        except CharactersRAGDBError as caught:
            owner_error = caught
    _observe(db, [dict(before[0], version=42)])
    assert owner_error is None and not poisoned
    assert native_return is None and advanced is True and exhausted is None
    assert sets == expected_sets
    assert raw.info.transaction_status == TransactionStatus.IDLE
    assert raw._publication_control is None


def test_pg_publication_renders_composed_queries_once_with_the_executing_cursor(publication_db):
    db = publication_db
    raw = db.get_connection()._connection
    calls = []

    class Value:
        pass

    class ConnectionDumper(Dumper):
        label = "connection"
        start = 40

        def __init__(self, cls, context=None):
            super().__init__(cls, context)
            self.value = self.start

        def dump(self, obj):
            calls.append(self.label)
            self.value += 1
            return str(self.value).encode()

    class CursorDumper(ConnectionDumper):
        label = "cursor"
        start = 50

    raw.adapters.register_dumper(Value, ConnectionDumper)
    with raw.cursor() as cursor:
        cursor.adapters.register_dumper(Value, CursorDumper)
        literal = sql.Literal(Value())
        query = sql.SQL("SELECT {} AS first, {} AS second").format(literal, literal)
        with db._keyword_publication():
            direct = raw.execute(query).fetchone()
            retained = cursor.execute(query).fetchone()
            cursor.executemany(query, [()], returning=True)
            batch = cursor.fetchone()

    assert calls == ["connection", "connection", "cursor", "cursor", "cursor", "cursor"]
    assert direct == {"first": "41", "second": "42"}
    assert retained == batch == {"first": "51", "second": "52"}
    with raw.cursor() as cursor:
        cursor.adapters.register_dumper(int, CursorDumper)
        mixed_query = sql.SQL("SELECT {}::text AS first, %t::text AS second").format(sql.Literal(0))
        with db._keyword_publication():
            mixed = cursor.execute(mixed_query, (0,)).fetchone()
    assert mixed == {"first": "51", "second": "52"}


@pytest.mark.parametrize("phase", ["attach", "active"])
def test_pg_operation_close_returns_checkout_after_publication_refusal(publication_db, monkeypatch, phase):
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import (
        ClosedChaChaOperationError,
        chacha_operation,
    )

    db = publication_db
    pool = db.backend.get_pool()
    before = _baseline(db)
    with chacha_operation(independent=True) as operation:
        raw = db.get_connection()._connection
        state = db._connection_state()
        refused = []

        def close_operation():
            with pytest.raises(RuntimeError) as error:
                operation.close()
            refused.append(error.value.__cause__)

        try:
            with monkeypatch.context() as patch:
                if phase == "attach":
                    attach = pool._attach_publication

                    def attach_and_close(admission):
                        attach(admission)
                        close_operation()

                    patch.setattr(pool, "_attach_publication", attach_and_close)

                with pytest.raises((CharactersRAGDBError, PublicationControlError, ClosedChaChaOperationError)):
                    with db._keyword_publication():
                        db.workspace_store.upsert_workspace("pending", "Pending")
                        if phase == "active":
                            close_operation()

            assert len(refused) == 1 and isinstance(refused[0], PublicationControlError)
            assert state.conn is None
            assert raw not in pool._connections
        finally:
            if state.conn is not None:
                state.release()
    _observe(db, before)


def test_pg_private_shutdown_refusal_preserves_the_callers_legacy_checkout(publication_db):
    from concurrent.futures import ThreadPoolExecutor

    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import (
        chacha_operation,
        outside_chacha_operation,
    )

    db = publication_db
    pool = db.backend.get_pool()
    admitted, release = threading.Event(), threading.Event()

    def publish():
        with chacha_operation(independent=True):
            with pytest.raises(CharactersRAGDBError):
                with db._keyword_publication():
                    admitted.set()
                    assert release.wait(8), "shutdown did not finish"

    with outside_chacha_operation(), ThreadPoolExecutor(max_workers=1) as executor:
        caller = db.get_connection()._connection
        caller.execute("UPDATE workspaces SET name='Pending' WHERE id='existing'")
        future = executor.submit(publish)
        try:
            assert admitted.wait(8), "publication did not start"
            with pytest.raises(PublicationControlError):
                db.close_all_connections()
            assert not pool._closed
            assert db.get_connection()._connection is caller
            assert caller.execute("SELECT name FROM workspaces WHERE id='existing'").fetchone() == {"name": "Pending"}
        finally:
            release.set()
            if not caller.closed:
                caller.rollback()
            db.close_connection()
        future.result(timeout=8)
