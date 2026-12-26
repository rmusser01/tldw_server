"""Private keyword publication contracts and raw transaction API evidence."""

import asyncio
import json
import multiprocessing
import sqlite3
import threading
import time
from concurrent.futures import Future

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.keyword_publication import require_keyword_publication
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ConnectionState, chacha_operation
from tldw_Server_API.app.core.DB_Management.chacha.organization_sync_store import NotesOrganizationSyncStore
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    InputError,
    KeywordPublicationBusyError,
)


@pytest.fixture(params=["sqlite", "postgresql"])
def publication_db(request, tmp_path):
    """Use the official PostgreSQL fixture and retire every checkout and pool."""
    backend = None
    if request.param == "postgresql":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(tmp_path / "publication.db", client_id="publication-owner", backend=backend)
    db.workspace_store.upsert_workspace("existing", "Existing")
    db.close_connection()
    try:
        with chacha_operation(independent=True):
            yield db
    finally:
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


def _receive(channel, timeout=15):
    """Fail rather than waiting indefinitely for an out-of-process writer."""
    if not channel.poll(timeout):
        raise TimeoutError("Publication process did not reach its next checkpoint")
    return channel.recv()


def _process_publication(config, path, owner, channel):
    """Bootstrap before the parent takes its lock so schema setup cannot fake contention."""
    backend = DatabaseBackendFactory.create_backend(config) if config is not None else None
    db = CharactersRAGDB(path, client_id=owner, backend=backend)
    try:
        with chacha_operation(independent=True):
            if backend is None:
                db.get_connection().execute("PRAGMA busy_timeout = 150")
                pid = None
            else:
                with db.transaction() as conn:
                    pid = conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
            channel.send(("ready", pid))
            if _receive(channel) != "attempt":
                raise RuntimeError("Unexpected start command")
            if backend is None:
                with pytest.raises(KeywordPublicationBusyError):
                    with db._keyword_publication():
                        raise AssertionError("SQLite admitted a second writer")
                channel.send(("busy", pid))
                if _receive(channel) != "retry":
                    raise RuntimeError("Unexpected retry command")
            with db._keyword_publication():
                db.add_keyword("child")
                channel.send(("entered", pid))
                if _receive(channel) != "release":
                    raise RuntimeError("Unexpected release command")
            channel.send(("committed", pid))
    finally:
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()
        channel.close()


def _assert_advisory_wait(db, waiter, holder):
    """Require a real pending advisory lock blocked by this test's owner."""
    observer = db.backend.connect()
    try:
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            row = observer.execute(
                "SELECT EXISTS (SELECT 1 FROM pg_locks WHERE pid = %s AND NOT granted "
                "AND locktype = 'advisory' AND %s = ANY(pg_blocking_pids(pid))) AS blocked",
                (waiter, holder),
            ).fetchone()
            if row["blocked"]:
                return
            time.sleep(0.02)
        pytest.fail("No pending advisory lock against the parent checkout")
    finally:
        observer.rollback()
        observer.close()


@pytest.mark.integration
@pytest.mark.parametrize("commit", [True, False], ids=["commit", "rollback"])
def test_publication_serializes_spawned_writer(publication_db, request, commit):
    db = publication_db
    pg = db.backend_type == BackendType.POSTGRESQL
    config = request.getfixturevalue("pg_database_config") if pg else None
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(
        target=_process_publication,
        args=(config, db.db_path_str, db.client_id if pg else "another-device", child),
    )

    class Undo(Exception):
        pass

    worker.start()
    child.close()
    try:
        ready, pid = _receive(parent, 60)
        assert ready == "ready"
        try:
            with db._keyword_publication() as conn:
                db.add_keyword("parent")
                parent.send("attempt")
                if pg:
                    _assert_advisory_wait(db, pid, conn._connection.info.backend_pid)
                else:
                    assert _receive(parent, 3) == ("busy", None)
                assert not parent.poll()
                if not commit:
                    raise Undo
        except Undo:
            assert not commit
        if not pg:
            parent.send("retry")
        assert _receive(parent) == ("entered", pid)
        assert db.get_keyword_by_text("child") is None
        parent.send("release")
        assert _receive(parent) == ("committed", pid)
        worker.join(15)
        assert worker.exitcode == 0
        assert db.get_keyword_by_text("child") is not None
        assert bool(db.get_keyword_by_text("parent")) == commit
    finally:
        parent.close()
        worker.join(5)
        if worker.is_alive():
            worker.terminate()
            worker.join(5)
            if worker.is_alive():
                worker.kill()
                worker.join(5)
        worker.close()


def _workspace_snapshot(db):
    """Read whole rows without settling a preexisting caller transaction."""
    rows = db.execute_query("SELECT * FROM workspaces", read_only=True).fetchall()
    return sorted((dict(row) for row in rows), key=lambda row: json.dumps(row, sort_keys=True, default=str))


@pytest.mark.parametrize("change", ["rename", "tombstone", "restore"])
@pytest.mark.parametrize("rollback", [False, True], ids=["commit", "rollback"])
def test_sync_keyword_mirror_publication(publication_db, monkeypatch, change, rollback):
    """Publish ordered tags with the keyword or roll both back after a mirror fault."""
    db = publication_db
    cards = db.flashcard_store
    sync = NotesOrganizationSyncStore(db)
    card = cards.add_flashcard({"front": "Prompt", "back": "Answer", "tags": ["Zulu", "Old", "Bravo"]})
    key = db.get_keyword_by_text("Old")
    if change == "restore":
        assert db.soft_delete_keyword(key["id"], expected_version=key["version"])
    original = cards.get_flashcard(card)
    resource = sync.get_resource("notes.keyword", key["sync_id"])
    envelope = {
        "domain": "notes.keyword",
        "object_id": key["sync_id"],
        "operation": "tombstone" if change == "tombstone" else "upsert",
        "payload": {} if change == "tombstone" else {"keyword": "Old" if change == "restore" else "Alpha"},
    }
    if rollback:
        refresh = type(cards).refresh_flashcard_keyword_mirrors

        def fail_after_refresh(self, conn, prior):
            refresh(self, conn, prior)
            raise RuntimeError("mirror fault")

        monkeypatch.setattr(type(cards), "refresh_flashcard_keyword_mirrors", fail_after_refresh)
        with pytest.raises(RuntimeError, match="mirror fault"):
            sync.apply_resource(**envelope)
        assert sync.get_resource("notes.keyword", key["sync_id"]) == resource
        assert cards.get_flashcard(card) == original
        return

    sync.apply_resource(**envelope)
    saved = cards.get_flashcard(card)
    expected = {
        "rename": ["Zulu", "Alpha", "Bravo"],
        "tombstone": ["Zulu", "Bravo"],
        "restore": ["Zulu", "Bravo", "Old"],
    }
    assert json.loads(saved["tags_json"]) == expected[change]
    assert saved["version"] == original["version"] + 1


def test_fresh_publication_commits(publication_db):
    db = publication_db
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("published", "Published")
    assert db.workspace_store.get_workspace("published") is not None


def test_publication_workspace_create_race_preserves_winner(publication_db, monkeypatch):
    """A duplicate insert must not abort the publication or overwrite the winner."""
    db = publication_db
    store = db.workspace_store
    original = store.get_workspace
    before = original("existing")

    def miss_once(workspace_id, **kwargs):
        monkeypatch.setattr(store, "get_workspace", original)
        return None

    monkeypatch.setattr(store, "get_workspace", miss_once)
    with db._keyword_publication():
        assert store.upsert_workspace("existing", "Losing write") == before
        store.upsert_workspace("later", "Later", archived=True)
    assert original("existing") == before
    assert original("later")["archived"]


def test_publication_persists_explicit_workspace_assistant_opt_out(publication_db):
    db = publication_db
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("published", "Published", initial_assistant_opt_out=True)
    assert db.workspace_store.get_workspace("published")["assistant_defaults_explicit_none"] is True


def test_unadmitted_outer_transaction_is_not_upgraded(publication_db):
    db = publication_db
    before = _workspace_snapshot(db)
    with pytest.raises(RuntimeError, match="caller rollback"):
        with db.transaction():
            db.workspace_store.upsert_workspace("pending", "Pending")
            pending = _workspace_snapshot(db)
            with pytest.raises(InputError):
                with db._keyword_publication():
                    pytest.fail("late admission must reject before body")
            assert _workspace_snapshot(db) == pending
            assert db.workspace_store.get_workspace("pending") is not None
            raise RuntimeError("caller rollback")
    assert _workspace_snapshot(db) == before


def test_swallowed_admitted_body_fault_forces_owner_rollback(publication_db):
    db = publication_db
    before = _workspace_snapshot(db)
    with pytest.raises(CharactersRAGDBError):
        with db._keyword_publication():
            try:
                with db._keyword_publication():
                    db.workspace_store.upsert_workspace("partial", "Partial")
                    raise RuntimeError("strict publication fault")
            except RuntimeError:
                pass
    assert _workspace_snapshot(db) == before


def test_sqlite_raw_transaction_is_not_adopted(publication_db):
    db = publication_db
    if db.backend_type != BackendType.SQLITE:
        pytest.skip("SQLite checkpoint")
    raw = db.get_connection()
    raw.execute("BEGIN IMMEDIATE")
    db.workspace_store.upsert_workspace("pending", "Pending")
    pending = _workspace_snapshot(db)
    with pytest.raises(InputError):
        with db._keyword_publication():
            pytest.fail("raw transaction was adopted")
    assert raw.in_transaction
    assert _workspace_snapshot(db) == pending
    raw.rollback()


def test_sqlite_join_requires_current_connection_and_generation(publication_db):
    db = publication_db
    if db.backend_type != BackendType.SQLITE:
        pytest.skip("SQLite checkpoint")
    raw = db.get_connection()
    with pytest.raises(InputError):
        require_keyword_publication(db, raw)
    foreign = db.backend.connect()
    try:
        with db._keyword_publication(owner_client_ids=("different-device",)) as conn:
            require_keyword_publication(db, conn, owner_client_id="another-device")
            with pytest.raises(InputError):
                require_keyword_publication(db, foreign)
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("joined", "Joined")
        with pytest.raises(InputError):
            require_keyword_publication(db, raw)
    finally:
        foreign.close()
    assert db.workspace_store.get_workspace("joined") is not None


def _management_observation(db, conn):
    """Capture the live checkout, operation ownership and native status."""
    raw = conn if db.backend_type == BackendType.SQLITE else conn._connection
    state = db._connection_state()
    assert state.conn is raw
    driver_status = getattr(getattr(raw, "info", None), "transaction_status", None)
    return (
        id(raw),
        id(state),
        getattr(state, "tx_depth", 0),
        getattr(state, "tx_owner", None),
        conn.in_transaction,
        getattr(driver_status, "name", None),
    )


def test_raw_savepoint_keeps_managed_connection_identity(publication_db):
    """A raw savepoint changes neither checkout ownership nor driver state."""
    db = publication_db
    before_rows = _workspace_snapshot(db)
    with pytest.raises(RuntimeError, match="caller rollback"):
        with db.transaction() as conn:
            db.workspace_store.upsert_workspace("pending", "Pending")
            raw = conn if db.backend_type == BackendType.SQLITE else conn._connection
            before = _management_observation(db, conn)
            raw.execute("SAVEPOINT publication_raw_evidence")
            with pytest.raises(InputError):
                with db._keyword_publication():
                    pytest.fail("raw savepoint must not be adopted")
            assert _management_observation(db, conn) == before
            assert db.workspace_store.get_workspace("pending") is not None
            raw.execute("ROLLBACK TO SAVEPOINT publication_raw_evidence")
            assert _management_observation(db, conn) == before
            raw.execute("RELEASE SAVEPOINT publication_raw_evidence")
            raise RuntimeError("caller rollback")
    assert _workspace_snapshot(db) == before_rows


def test_raw_restart_keeps_managed_connection_identity(publication_db):
    """Driver rollback/BEGIN retains ChaCha metadata while losing pending work."""
    db = publication_db
    before_rows = _workspace_snapshot(db)
    with pytest.raises(RuntimeError, match="caller rollback"):
        with db.transaction() as conn:
            db.workspace_store.upsert_workspace("pending", "Pending")
            raw = conn if db.backend_type == BackendType.SQLITE else conn._connection
            before = _management_observation(db, conn)
            raw.rollback()
            raw.execute("BEGIN IMMEDIATE" if db.backend_type == BackendType.SQLITE else "BEGIN")
            with pytest.raises(InputError):
                with db._keyword_publication():
                    pytest.fail("raw restart must not be adopted")
            assert _management_observation(db, conn) == before
            assert db.workspace_store.get_workspace("pending") is None
            raise RuntimeError("caller rollback")
    assert _workspace_snapshot(db) == before_rows


def _observe_native_commit(raw, record, monkeypatch, observe):
    """Observe the real commit permit after authorization, before native settlement."""
    if isinstance(raw, sqlite3.Connection):
        authorize = record.authorize_owner

        def observe_authorization(connection, operation, decision=sqlite3.SQLITE_OK):
            allowed = authorize(connection, operation, decision)
            if connection is raw and operation == "commit" and allowed and decision == sqlite3.SQLITE_OK:
                observe()
            return allowed

        monkeypatch.setattr(record, "authorize_owner", observe_authorization)
    else:
        from psycopg import Connection

        commit = Connection.commit

        def observe_commit(connection):
            if connection is raw:
                observe()
            return commit(connection)

        monkeypatch.setattr(Connection, "commit", observe_commit)


def _assert_retired_admission(state, raw, record):
    assert record.phase == "retired"
    assert record._owner_operation is None
    assert state.publication_admission is None
    assert raw._publication_control is None


def test_owner_permit_cannot_cross_execution_on_admitted_join(publication_db):
    db = publication_db

    async def publish():
        with db._keyword_publication() as conn:
            state = db._connection_state()
            record = state.publication_admission
            db.workspace_store.upsert_workspace("owner-task", "Owner task")
            expected_rows = _workspace_snapshot(db)
            live = _management_observation(db, conn)

            async def foreign_join():
                thread, task = ConnectionState._execution_key()
                assert thread == record.execution[0] and task is not record.execution[1]
                assert db._connection_state() is state
                with pytest.raises(InputError, match="current admitted generation"):
                    with db._keyword_publication():
                        pytest.fail("a distinct task joined the owner's publication")

            await asyncio.create_task(foreign_join())
            assert _management_observation(db, conn) == live
        assert _workspace_snapshot(db) == expected_rows

    asyncio.run(publish())


def test_owner_permit_cannot_cross_execution(publication_db, monkeypatch):
    db = publication_db
    result = Future()
    boundary = []

    with monkeypatch.context() as patch, db._keyword_publication():
        state = db._connection_state()
        raw, record = state.conn, state.publication_admission

        def decide_on_foreign_thread():
            try:
                # Ask for a decision only; never issue SQL or accept a commit decision.
                allowed = record.authorize_owner(raw, "commit", sqlite3.SQLITE_DENY)
                result.set_result((ConnectionState._execution_key(), allowed))
            except Exception as exc:  # noqa: BLE001 - relay the worker traceback to the test
                result.set_exception(exc)

        def at_native_commit():
            worker = threading.Thread(target=decide_on_foreign_thread, daemon=True)
            worker.start()
            worker.join(timeout=5)
            boundary.append((record._owner_operation, record.commit_authorized, not worker.is_alive()))

        _observe_native_commit(raw, record, patch, at_native_commit)
        db.workspace_store.upsert_workspace("owner-thread", "Owner thread")
        expected_rows = _workspace_snapshot(db)

    assert boundary == [(("commit", record.generation, record.execution), True, True)]
    foreign_execution, allowed = result.result(timeout=0)
    assert foreign_execution[0] != record.execution[0]
    assert allowed is False
    assert record.native_outcome == "committed"
    assert _workspace_snapshot(db) == expected_rows


def test_settlement_failure_discards_uncertain_checkout(publication_db, monkeypatch):
    db = publication_db
    before = _workspace_snapshot(db)
    db.get_connection()
    state = db._connection_state()
    raw = state.conn
    attempts = []

    def record_attempt(operation):
        record = raw._publication_control
        attempts.append((operation, ConnectionState._execution_key(), getattr(record, "_owner_operation", None)))

    if isinstance(raw, sqlite3.Connection):
        def deny_settlement(action, operation, arg, database, trigger):
            if action == sqlite3.SQLITE_TRANSACTION and operation in {"COMMIT", "ROLLBACK"}:
                record_attempt(operation.lower())
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        raw.set_authorizer(deny_settlement)
    else:
        from psycopg import Connection, OperationalError

        def fail_native(operation, delegate):
            def settle(connection):
                if connection is raw:
                    record_attempt(operation)
                    raise OperationalError("injected publication settlement failure")
                return delegate(connection)
            return settle

    with monkeypatch.context() as patch:
        if not isinstance(raw, sqlite3.Connection):
            patch.setattr(Connection, "commit", fail_native("commit", Connection.commit))
            patch.setattr(Connection, "rollback", fail_native("rollback", Connection.rollback))
        with pytest.raises(CharactersRAGDBError, match="settlement outcome is unknown"):
            with db._keyword_publication() as conn:
                assert _management_observation(db, conn)[0] == id(raw)
                record = state.publication_admission
                db.workspace_store.upsert_workspace("existing", "Uncommitted change")
                db.workspace_store.upsert_workspace("settlement-pending", "Uncommitted insert")
                assert _workspace_snapshot(db) != before

    assert attempts == [
        (operation, record.execution, (operation, record.generation, record.execution))
        for operation in ("commit", "rollback")
    ]
    assert record.native_outcome == "unknown"
    _assert_retired_admission(state, raw, record)
    assert state.conn is None
    if isinstance(raw, sqlite3.Connection):
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            _ = raw.in_transaction
    else:
        assert raw.closed

    with chacha_operation(independent=True):
        assert _workspace_snapshot(db) == before
        replacement = db._connection_state().conn
        assert replacement is not raw
        with db._keyword_publication() as conn:
            assert _management_observation(db, conn)[0] == id(replacement)
            db.workspace_store.upsert_workspace("settlement-fresh", "Fresh")
            expected_rows = _workspace_snapshot(db)
        assert _workspace_snapshot(db) == expected_rows


def test_retirement_never_reuses_admission(publication_db, monkeypatch):
    db = publication_db
    permits = []
    with monkeypatch.context() as patch, db._keyword_publication():
        state = db._connection_state()
        raw, first = state.conn, state.publication_admission
        first_generation = first.generation
        _observe_native_commit(raw, first, patch, lambda: permits.append(first._owner_operation))
        db.workspace_store.upsert_workspace("first-generation", "First")
        first_rows = _workspace_snapshot(db)

    _assert_retired_admission(state, raw, first)
    assert first.native_outcome == "committed"

    old_decisions = []
    with monkeypatch.context() as patch, db._keyword_publication() as conn:
        assert _management_observation(db, conn)[0] == id(raw)
        second = state.publication_admission
        second_generation = second.generation
        assert second is not first and second_generation is not first_generation
        assert raw._publication_control is second
        assert first.phase == "retired" and first._owner_operation is None
        assert _workspace_snapshot(db) == first_rows

        def observe_second_commit():
            permits.append(second._owner_operation)
            old_decisions.append(first.authorize_owner(raw, "commit", sqlite3.SQLITE_DENY))

        _observe_native_commit(raw, second, patch, observe_second_commit)
        db.workspace_store.upsert_workspace("second-generation", "Second")
        second_rows = _workspace_snapshot(db)

    assert permits == [("commit", first_generation, first.execution), ("commit", second_generation, second.execution)]
    assert old_decisions == [False]
    assert second.native_outcome == "committed"
    _assert_retired_admission(state, raw, second)
    assert _workspace_snapshot(db) == second_rows
