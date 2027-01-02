"""Native final authorization and process-control settlement regressions."""

import ast
import asyncio
import inspect
import sqlite3
import sys
import textwrap
import threading
from contextlib import contextmanager

import pytest

from tldw_Server_API.app.core.DB_Management.backends.publication_control import PublicationControlError
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import _PublicationSQLiteConnection
from tldw_Server_API.app.core.DB_Management.chacha.keyword_publication import _PublicationAdmission
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDBError,
    TransactionContextManager,
)
from tldw_Server_API.tests.DB_Management import test_publication_connection_controls as controls

publication_db = controls.publication_db


def _statement_line(function, predicate):
    """Locate a semantic boundary, independent of hardcoded source line numbers."""
    source, first = inspect.getsourcelines(function)
    matches = [node for node in ast.walk(ast.parse(textwrap.dedent("".join(source)))) if predicate(node)]
    assert len(matches) == 1
    return first + matches[0].lineno - 1


@contextmanager
def _line_probe(function, line, action, *, on_return=None):
    previous = sys.gettrace()

    def trace(frame, event, arg):
        if frame.f_code is function.__code__ and (
            (line is None and event == "call") or (event == "line" and frame.f_lineno == line)
        ):
            action(frame)
        if frame.f_code is function.__code__ and event == "return" and on_return is not None:
            on_return()
        return trace

    sys.settrace(trace)
    try:
        yield
    finally:
        sys.settrace(previous)


@pytest.mark.parametrize("boundary", ["before_check", "after_check", "after_authorization"])
def test_sqlite_final_refusal_and_authorization_are_atomic(publication_db, boundary):
    db = publication_db
    raw = controls._sqlite(db)
    pool = db.backend.get_pool()
    before = controls._workspace_snapshot(db)
    errors = []
    observations = []
    started = threading.Event()
    thread = None

    def shutdown():
        started.set()
        try:
            pool.close_all()
        except PublicationControlError as exc:
            errors.append(exc)

    function = _PublicationAdmission.authorize_owner
    if boundary == "before_check":
        line = None
    elif boundary == "after_check":
        line = _statement_line(
            function,
            lambda node: (
                isinstance(node, ast.Return) and isinstance(node.value, ast.Name) and node.value.id == "allowed"
            ),
        )
    else:
        function = _PublicationSQLiteConnection._authorizer_dispatch
        line = _statement_line(
            function,
            lambda node: (
                isinstance(node, ast.Return) and isinstance(node.value, ast.Name) and node.value.id == "decision"
            ),
        )

    def probe(frame):
        nonlocal thread
        admission = raw._publication_control
        if (
            thread is not None
            or admission is None
            or admission._owner_operation is None
            or admission._owner_operation[0] != "commit"
        ):
            return
        thread = threading.Thread(target=shutdown)
        thread.start()
        assert started.wait(5)
        # The post-check probe can hold the existing pool lock. Never wait for
        # shutdown indefinitely there; let the real owner finish its transition.
        thread.join(0.1 if boundary == "after_check" else 5)
        observations.append((admission.commit_authorized, admission.rollback_only, raw.in_transaction))

    admission = None
    error = None

    def finish_shutdown():
        if thread is not None:
            thread.join(5)
            assert not thread.is_alive()

    try:
        with _line_probe(function, line, probe, on_return=finish_shutdown):
            try:
                with db._keyword_publication():
                    admission = raw._publication_control
                    db.workspace_store.upsert_workspace("published", "Published")
                    intended = controls._workspace_snapshot(db)
            except CharactersRAGDBError as exc:
                error = exc
    finally:
        if thread is not None:
            thread.join(5)
            assert not thread.is_alive()
    assert len(observations) == 1
    assert len(errors) == 1 and isinstance(errors[0], PublicationControlError)
    assert not pool._closed
    assert raw in pool._connections.values()
    if boundary == "before_check":
        assert error is not None
        assert admission.native_outcome == "rolled_back"
        controls._assert_native_rollback_released_writer(db, before)
    else:
        assert error is None
        assert admission.commit_authorized and not admission.rollback_only
        assert admission.native_outcome == "committed"
        observer = db.backend.connect()
        try:
            assert [dict(row) for row in observer.execute("SELECT * FROM workspaces WHERE id='existing'")] == before
            assert [dict(row) for row in observer.execute("SELECT * FROM workspaces ORDER BY id")] == sorted(
                intended, key=lambda row: row["id"]
            )
            assert [row["id"] for row in observer.execute("SELECT * FROM workspaces ORDER BY id")] == [
                "existing",
                "published",
            ]
        finally:
            observer.close()
    assert db.get_connection() is raw
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")
    assert controls._sqlite_observer_ids(db) == (
        ["existing", "fresh"] if boundary == "before_check" else ["existing", "fresh", "published"]
    )


@pytest.mark.parametrize("decision", [sqlite3.SQLITE_DENY, sqlite3.SQLITE_IGNORE])
def test_sqlite_final_authorization_respects_prior_policy(publication_db, decision):
    db = publication_db
    raw = controls._sqlite(db)
    before = controls._workspace_snapshot(db)
    admissions = []

    def policy(action, arg1, *args):
        if action == sqlite3.SQLITE_TRANSACTION and arg1 == "COMMIT":
            admissions.append(raw._publication_control)
            return decision
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    try:
        with pytest.raises(CharactersRAGDBError):
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("published", "Published")
        assert len(admissions) == 1
        assert not admissions[0].commit_authorized
        assert admissions[0].native_outcome == "rolled_back"
        controls._assert_native_rollback_released_writer(db, before)
    finally:
        raw.set_authorizer(None)


@pytest.mark.parametrize("exception_type", [KeyboardInterrupt, asyncio.CancelledError])
def test_sqlite_process_control_after_native_commit_discards_unknown(publication_db, exception_type):
    db = publication_db
    raw = controls._sqlite(db)
    before = controls._workspace_snapshot(db)
    function = _PublicationSQLiteConnection._publication_owner_commit
    line = _statement_line(
        function,
        lambda node: (
            isinstance(node, ast.If) and isinstance(node.test, ast.Attribute) and node.test.attr == "in_transaction"
        ),
    )
    fault = exception_type("native return interrupted")
    events = []

    def probe(frame):
        assert not raw.in_transaction
        events.append("native commit returned")
        raise fault

    with pytest.raises(exception_type) as failure:
        with _line_probe(function, line, probe):
            with db._keyword_publication():
                admission = raw._publication_control
                db.workspace_store.upsert_workspace("published", "Published")
                intended = controls._workspace_snapshot(db)
    assert failure.value is fault
    assert events == ["native commit returned"]
    assert admission.native_outcome == "unknown"
    assert admission.phase == "retired"
    assert raw._publication_control is None
    assert db._connection_state().publication_admission is None
    assert db.get_connection() is not raw
    with pytest.raises(sqlite3.ProgrammingError):
        raw.execute("SELECT 1")
    observer = db.backend.connect()
    try:
        assert [dict(row) for row in observer.execute("SELECT * FROM workspaces WHERE id='existing'")] == before
        assert [dict(row) for row in observer.execute("SELECT * FROM workspaces ORDER BY id")] == sorted(
            intended, key=lambda row: row["id"]
        )
        assert [row["id"] for row in observer.execute("SELECT * FROM workspaces ORDER BY id")] == [
            "existing",
            "published",
        ]
    finally:
        observer.close()
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")
    assert controls._sqlite_observer_ids(db) == ["existing", "fresh", "published"]


@pytest.mark.parametrize("exception_type", [KeyboardInterrupt, asyncio.CancelledError])
def test_sqlite_process_control_cleanup_discards_verified_checkout(publication_db, exception_type):
    db = publication_db
    raw = controls._sqlite(db)
    function = TransactionContextManager._finish_publication
    line = _statement_line(
        function,
        lambda node: (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "_refresh_publication_authorizer"
        ),
    )
    fault = exception_type("cleanup interrupted")
    events = []

    def probe(frame):
        if not events:
            events.append("cleanup interrupted")
            raise fault

    with pytest.raises(exception_type) as failure:
        with _line_probe(function, line, probe):
            with db._keyword_publication():
                admission = raw._publication_control
                db.workspace_store.upsert_workspace("published", "Published")
    assert failure.value is fault
    assert admission.native_outcome == "committed"
    assert admission.phase == "retired"
    assert db.get_connection() is not raw
    assert controls._sqlite_observer_ids(db) == ["existing", "published"]
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")
    assert controls._sqlite_observer_ids(db) == ["existing", "fresh", "published"]
