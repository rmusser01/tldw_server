"""Actual SQLite publication controls, including retained driver handles."""

import sqlite3
import sys
import threading

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.publication_control import PublicationControlError
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    InputError,
    KeywordPublicationBusyError,
)
from tldw_Server_API.tests.DB_Management import test_keyword_publication as publication_tests

_workspace_snapshot = publication_tests._workspace_snapshot


@pytest.fixture(params=["sqlite"])
def publication_db(request, tmp_path):
    """Run the SQLite controls without provisioning skipped PostgreSQL cases."""
    yield from publication_tests.publication_db.__wrapped__(request, tmp_path)


def _sqlite(db):
    if db.backend_type != BackendType.SQLITE:
        pytest.skip("SQLite-only checkpoint")
    return db.get_connection()


def _assert_pending_is_fenced(db, before):
    observer = db.backend.connect()
    try:
        observer.execute("PRAGMA busy_timeout=1")
        rows = [dict(row) for row in observer.execute("SELECT * FROM workspaces")]
        assert rows == before
        with pytest.raises(sqlite3.OperationalError) as refusal:
            observer.execute("BEGIN IMMEDIATE")
        assert refusal.value.sqlite_errorcode & 0xFF == sqlite3.SQLITE_BUSY
    finally:
        observer.close()


def _assert_native_rollback_released_writer(db, before):
    observer = db.backend.connect()
    try:
        observer.execute("PRAGMA busy_timeout=1")
        assert [dict(row) for row in observer.execute("SELECT * FROM workspaces")] == before
        observer.execute("BEGIN IMMEDIATE")
        assert observer.in_transaction
        observer.rollback()
    finally:
        observer.close()


def test_sqlite_same_file_serializes_distinct_device_labels(tmp_path):
    path = tmp_path / "shared-publication.db"
    config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path))
    first = CharactersRAGDB(path, client_id="device-one", backend=SQLiteBackend(config))
    second = CharactersRAGDB(path, client_id="device-two", backend=SQLiteBackend(config))
    try:
        first_raw, second_raw = first.get_connection(), second.get_connection()
        assert second_raw is not first_raw
        second_raw.execute("PRAGMA busy_timeout=1")
        with first._keyword_publication():
            first.workspace_store.upsert_workspace("first", "First")
            with pytest.raises(KeywordPublicationBusyError):
                with second._keyword_publication():
                    pytest.fail("a second device admitted while the file writer was active")
            assert second.get_connection() is second_raw
            assert second_raw._publication_control is None
            assert not second_raw.in_transaction
            assert _sqlite_observer_ids(second) == []

        with second._keyword_publication():
            second.workspace_store.upsert_workspace("second", "Second")
        assert _sqlite_observer_ids(first) == ["first", "second"]
    finally:
        second.close_all_connections()
        first.close_all_connections()


@pytest.mark.parametrize("operation", ["BEGIN", "COMMIT", "ROLLBACK"])
def test_sqlite_public_sql_refused_during_owner_transition(publication_db, operation):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    events = []

    def policy(action, arg1, arg2, database, trigger):
        if action == sqlite3.SQLITE_TRANSACTION and arg1 == operation:
            try:
                raw.execute("INSERT INTO workspaces (id, name, client_id) VALUES ('late', 'Late', 'device')")
            except PublicationControlError:
                events.append("blocked")
            else:
                events.append("wrote")
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    try:
        with pytest.raises((RuntimeError, CharactersRAGDBError)):
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("pending", "Pending")
                if operation == "ROLLBACK":
                    raise RuntimeError("owner body fault")
        assert events == ["blocked"]
        _assert_native_rollback_released_writer(db, before)
    finally:
        raw.set_authorizer(None)
    assert _workspace_snapshot(db) == before


def test_sqlite_owner_start_uses_pinned_connection_without_probe(publication_db):
    db = publication_db
    raw = _sqlite(db)
    starting_selects = []

    def policy(action, arg1, arg2, database, trigger):
        control = raw._publication_control
        if control is not None and control.phase == "starting" and action == sqlite3.SQLITE_SELECT:
            starting_selects.append(action)
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    try:
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("published", "Published")
        assert starting_selects == []
        assert db.workspace_store.get_workspace("published") is not None
    finally:
        raw.set_authorizer(None)


@pytest.mark.parametrize("keyword", ["KeywordNeedle", "!--"])
def test_sqlite_publication_commits_keyword_and_flashcard_search_indexes(publication_db, keyword):
    db = publication_db
    with db._keyword_publication() as conn:
        conn.execute("INSERT INTO keywords (sync_id, keyword) VALUES (?, ?)", ("fixture-keyword", keyword))
        conn.execute(
            "INSERT INTO flashcards (uuid, front, back, front_search, back_search) VALUES (?, ?, ?, ?, ?)",
            ("fixture-card", "CardNeedle", "Answer", "CardNeedle", "Answer"),
        )
    observer = db.backend.connect()
    try:
        assert observer.execute(
            "SELECT keyword FROM keywords WHERE sync_id = ?", ("fixture-keyword",)
        ).fetchone()[0] == keyword
        if keyword == "KeywordNeedle":
            assert observer.execute(
                "SELECT keyword FROM keywords_fts WHERE keywords_fts MATCH ?", (keyword,)
            ).fetchone()[0] == keyword
        assert observer.execute(
            "SELECT rowid FROM flashcards_fts WHERE flashcards_fts MATCH ?", ("CardNeedle",)
        ).fetchone() is not None
        assert observer.execute(
            "SELECT front FROM flashcards WHERE uuid = ?", ("fixture-card",)
        ).fetchone()[0] == "CardNeedle"
    finally:
        observer.close()


def test_sqlite_fts_checkpoint_preserves_outer_commit_and_skips_read_only_work(publication_db):
    db = publication_db
    raw = _sqlite(db)
    observer = db.backend.connect()
    seen = []

    def policy(action, arg1, arg2, database, trigger):
        if action == sqlite3.SQLITE_SAVEPOINT:
            base = observer.execute("SELECT COUNT(*) FROM keywords WHERE keyword = 'CheckpointNeedle'").fetchone()[0]
            index = observer.execute("SELECT COUNT(*) FROM keywords_fts WHERE keywords_fts MATCH 'CheckpointNeedle'").fetchone()[0]
            seen.append((arg1, base, index))
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    try:
        with db._keyword_publication() as conn:
            conn.execute("INSERT INTO keywords (sync_id, keyword) VALUES (?, ?)", ("checkpoint-marker", "CheckpointNeedle"))
        with db._keyword_publication() as conn:
            assert conn.execute("SELECT COUNT(*) FROM keywords").fetchone()[0] == 1
        assert seen == [("BEGIN", 0, 0), ("RELEASE", 0, 0)]
        assert observer.execute("SELECT COUNT(*) FROM keywords_fts WHERE keywords_fts MATCH 'CheckpointNeedle'").fetchone()[0] == 1
    finally:
        db.get_connection().set_authorizer(None)
        observer.close()


@pytest.mark.parametrize("statement", ["explain", "duplicate", "explain-returning", "duplicate-returning"])
def test_sqlite_fts_checkpoint_ignores_statements_that_only_prepare_fts_writes(publication_db, statement):
    db = publication_db
    raw = _sqlite(db)
    raw.execute("INSERT INTO keywords (sync_id, keyword) VALUES (?, ?)", ("existing", "Existing"))
    checkpoints = []

    def policy(action, arg1, arg2, database, trigger):
        if action == sqlite3.SQLITE_SAVEPOINT:
            checkpoints.append(arg1)
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    try:
        with db._keyword_publication() as conn:
            prefix = "EXPLAIN INSERT" if statement.startswith("explain") else "INSERT OR IGNORE"
            suffix = " RETURNING id" if statement.endswith("returning") else ""
            conn.execute(
                f"{prefix} INTO keywords (sync_id, keyword) VALUES (?, ?){suffix}",  # nosec B608 -- Fixed probe statements.
                ("existing", "Never indexed"),
            ).fetchall()
            db.workspace_store.upsert_workspace("ordinary-write", "Ordinary write")
        assert checkpoints == []
        assert db.workspace_store.get_workspace("ordinary-write") is not None
        assert db.get_keyword_by_text("Never indexed") is None
    finally:
        db.get_connection().set_authorizer(None)


@pytest.mark.parametrize("with_cte", [False, True], ids=["values", "cte"])
def test_sqlite_fts_checkpoint_tracks_returning_before_the_native_count(publication_db, with_cte):
    db = publication_db
    raw = _sqlite(db)
    keyword_id = raw.execute(
        "INSERT INTO keywords (sync_id, keyword, deleted) VALUES (?, ?, 1) RETURNING id",
        ("unindexed-returning", "BufferedNeedle"),
    ).fetchone()[0]
    checkpoints = []

    def policy(action, arg1, arg2, database, trigger):
        if action == sqlite3.SQLITE_SAVEPOINT:
            checkpoints.append(arg1)
        if action == sqlite3.SQLITE_INSERT and arg1 == "keywords_fts_docsize":
            return sqlite3.SQLITE_IGNORE
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    try:
        with db._keyword_publication() as conn:
            before = conn.total_changes
            query = (
                "WITH entry(id, tag) AS (VALUES (?, ?)) "
                "INSERT INTO keywords_fts (rowid, keyword) SELECT id, tag FROM entry RETURNING rowid"
                if with_cte else "INSERT INTO keywords_fts (rowid, keyword) VALUES (?, ?) RETURNING rowid"
            )
            cursor = conn.execute(query, (keyword_id, "BufferedNeedle"))
            assert conn.total_changes == before
            assert cursor.fetchall()[0][0] == keyword_id
            assert conn.total_changes > before
        assert checkpoints == ["BEGIN", "RELEASE"]
        assert raw.execute("SELECT rowid FROM keywords_fts WHERE keywords_fts MATCH 'BufferedNeedle'").fetchone()[0] == keyword_id
    finally:
        db.get_connection().set_authorizer(None)


@pytest.mark.parametrize("operation", ["delete", "update"])
def test_sqlite_fts_checkpoint_detects_virtual_writes_under_ignore(publication_db, operation):
    db = publication_db
    raw = _sqlite(db)
    keyword_id = raw.execute(
        "INSERT INTO keywords (sync_id, keyword) VALUES (?, ?) RETURNING id",
        ("indexed-before-checkpoint", "IndexedNeedle"),
    ).fetchone()[0]
    checkpoints = []
    ignored = []
    expected_action = sqlite3.SQLITE_DELETE if operation == "delete" else sqlite3.SQLITE_UPDATE

    def policy(action, arg1, arg2, database, trigger):
        if action == sqlite3.SQLITE_SAVEPOINT:
            checkpoints.append(arg1)
        if action == expected_action and arg1 == "keywords_fts":
            ignored.append(action)
            return sqlite3.SQLITE_IGNORE
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    try:
        with db._keyword_publication() as conn:
            if operation == "delete":
                conn.execute("DELETE FROM keywords_fts WHERE rowid = ?", (keyword_id,))
            else:
                conn.execute("UPDATE keywords_fts SET keyword = ? WHERE rowid = ?", ("IgnoredNeedle", keyword_id))
        assert ignored == [expected_action]
        assert checkpoints == ["BEGIN", "RELEASE"]
        assert raw.execute("SELECT COUNT(*) FROM keywords_fts WHERE keywords_fts MATCH 'IgnoredNeedle'").fetchone()[0] == 0
        assert raw.execute("SELECT COUNT(*) FROM keywords_fts WHERE keywords_fts MATCH 'IndexedNeedle'").fetchone()[0] == (
            0 if operation == "delete" else 1
        )
    finally:
        db.get_connection().set_authorizer(None)


@pytest.mark.parametrize("stage", ["begin", "release", "shadow"])
@pytest.mark.parametrize("decision", [sqlite3.SQLITE_DENY, sqlite3.SQLITE_IGNORE], ids=["denied", "ignored"])
def test_sqlite_fts_checkpoint_requires_prior_policy_and_rolls_back(publication_db, stage, decision):
    db = publication_db
    raw = _sqlite(db)
    observer = db.backend.connect()
    checkpoints = []
    warmed = []
    denied = []
    commit = []

    def policy(action, arg1, arg2, database, trigger):
        if action == sqlite3.SQLITE_SAVEPOINT:
            checkpoints.append(arg1)
            if arg1.lower() == stage:
                denied.append(stage)
                return decision
        elif action == sqlite3.SQLITE_INSERT and arg1 == "keywords_fts_data" and stage == "shadow":
            if checkpoints:
                denied.append(stage)
                return decision
            warmed.append(arg1)
        elif action == sqlite3.SQLITE_TRANSACTION and arg1 == "COMMIT":
            commit.append(arg1)
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    try:
        with pytest.raises(CharactersRAGDBError, match="checkpoint"):
            with db._keyword_publication() as conn:
                if stage == "shadow":
                    conn.execute("INSERT INTO keywords (sync_id, keyword) VALUES (?, ?)", ("warm-index", "WarmNeedle"))
                    conn.execute("INSERT INTO keywords_fts (keywords_fts) VALUES ('optimize')")
                conn.execute("INSERT INTO keywords (sync_id, keyword) VALUES (?, ?)", ("blocked-checkpoint", "CheckpointNeedle"))
        if stage == "shadow":
            assert warmed
        assert denied == [stage]
        assert commit == []
        assert observer.execute("SELECT COUNT(*) FROM keywords WHERE sync_id = 'blocked-checkpoint'").fetchone()[0] == 0
        assert observer.execute("SELECT COUNT(*) FROM keywords_fts WHERE keywords_fts MATCH 'CheckpointNeedle'").fetchone()[0] == 0
    finally:
        db.get_connection().set_authorizer(None)
        observer.close()


def test_sqlite_public_sql_cannot_issue_the_reserved_fts_checkpoint(publication_db):
    db = publication_db
    with pytest.raises(CharactersRAGDBError, match="rolled back"):
        with db._keyword_publication() as conn:
            conn.execute("INSERT INTO keywords (sync_id, keyword) VALUES (?, ?)", ("public-checkpoint", "CheckpointNeedle"))
            with pytest.raises(PublicationControlError):
                conn.execute("SAVEPOINT tldw_fts_checkpoint")
    assert db.get_keyword_by_text("CheckpointNeedle") is None


@pytest.mark.parametrize("stage", ["BEGIN", "RELEASE"])
def test_sqlite_fts_checkpoint_fences_public_sql_from_prior_policy(publication_db, stage):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    results = []

    def policy(action, arg1, arg2, database, trigger):
        if action == sqlite3.SQLITE_SAVEPOINT and arg1 == stage:
            try:
                raw.execute("SELECT 1")
            except PublicationControlError:
                results.append("refused")
            else:
                results.append("executed")
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    try:
        with pytest.raises(CharactersRAGDBError, match="checkpoint"):
            with db._keyword_publication() as conn:
                conn.execute("INSERT INTO keywords (sync_id, keyword) VALUES (?, ?)", ("policy-checkpoint", "CheckpointNeedle"))
        assert results == ["refused"]
        assert db.get_keyword_by_text("CheckpointNeedle") is None
        _assert_native_rollback_released_writer(db, before)
    finally:
        db.get_connection().set_authorizer(None)


@pytest.mark.parametrize("deny_rollback", [False, True], ids=["normal-rollback", "denied-rollback"])
def test_sqlite_fts_checkpoint_interruption_releases_outer_writer(publication_db, deny_rollback):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    interrupt = KeyboardInterrupt("SQLite checkpoint interrupted")
    checkpoint = type(raw)._publication_owner_fts_checkpoint.__code__
    steps = []

    if deny_rollback:
        def policy(action, arg1, arg2, database, trigger):
            if action == sqlite3.SQLITE_TRANSACTION and arg1 == "ROLLBACK":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        raw.set_authorizer(policy)

    def interrupt_after_release(frame, event, method):
        if (
            event == "c_return"
            and frame.f_code is checkpoint
            and getattr(method, "__self__", None) is raw
            and method.__name__ == "execute"
        ):
            steps.append(raw.in_transaction)
            if len(steps) == 2:
                raise interrupt

    previous = sys.getprofile()
    sys.setprofile(interrupt_after_release)
    try:
        with pytest.raises(KeyboardInterrupt) as failure:
            with db._keyword_publication() as conn:
                conn.execute("INSERT INTO keywords (sync_id, keyword) VALUES (?, ?)", ("interrupted-checkpoint", "CheckpointNeedle"))
    finally:
        sys.setprofile(previous)
    assert failure.value is interrupt
    assert steps == [True, True]
    assert raw._publication_control is None
    if deny_rollback:
        assert db.get_connection() is not raw
    else:
        assert not raw.in_transaction
    assert db.get_keyword_by_text("CheckpointNeedle") is None
    _assert_native_rollback_released_writer(db, before)


def test_sqlite_interrupted_native_start_releases_writer(publication_db):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    interrupt = KeyboardInterrupt("SQLite owner start interrupted")
    owner_begin = type(raw)._publication_owner_begin.__code__

    def interrupt_after_begin(frame, event, method):
        if (
            event == "c_return"
            and frame.f_code is owner_begin
            and getattr(method, "__self__", None) is raw
            and method.__name__ == "execute"
        ):
            assert raw.in_transaction
            raise interrupt

    previous = sys.getprofile()
    sys.setprofile(interrupt_after_begin)
    try:
        with pytest.raises(KeyboardInterrupt) as failure:
            with db._keyword_publication():
                pytest.fail("an interrupted start entered the publication body")
    finally:
        sys.setprofile(previous)
    assert failure.value is interrupt
    assert raw._publication_control is None
    assert db._connection_state().publication_admission is None
    _assert_native_rollback_released_writer(db, before)
    assert db.get_connection() is not raw


def test_sqlite_prestart_borrower_keeps_pending_work(publication_db, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha.keyword_publication import _PublicationAdmission

    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    initialize = _PublicationAdmission.__init__

    def borrower_before_attachment(self, connection, state):
        initialize(self, connection, state)
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("INSERT INTO workspaces (id, name, client_id) VALUES ('borrowed', 'Borrowed', 'device')")

    monkeypatch.setattr(_PublicationAdmission, "__init__", borrower_before_attachment)
    with pytest.raises(InputError):
        with db._keyword_publication():
            pytest.fail("pre-start borrower was adopted")
    assert raw.in_transaction
    assert raw._publication_control is None
    assert db._connection_state().publication_admission is None
    assert db._connection_state().conn is raw
    assert raw.execute("SELECT name FROM workspaces WHERE id='borrowed'").fetchone()[0] == "Borrowed"
    _assert_pending_is_fenced(db, before)
    raw.rollback()
    _assert_native_rollback_released_writer(db, before)


@pytest.mark.parametrize(
    "operation", ["allocate", "close", "reset", "fetchone", "fetchmany", "fetchall", "next", "iter"]
)
def test_sqlite_nested_cursor_entry_refuses_before_native_effect(publication_db, operation):
    db = publication_db
    raw = _sqlite(db)
    cursor = raw.execute("SELECT 1 UNION ALL SELECT 2 UNION ALL SELECT 3")
    before = _workspace_snapshot(db)
    events = []
    armed = False

    def policy(action, arg1, arg2, database, trigger):
        nonlocal armed
        if armed and action == sqlite3.SQLITE_SELECT:
            armed = False
            try:
                if operation == "allocate":
                    raw.cursor()
                elif operation == "reset":
                    cursor.execute("SELECT 42")
                elif operation == "next":
                    next(cursor)
                elif operation == "iter":
                    iter(cursor)
                else:
                    getattr(cursor, operation)()
            except PublicationControlError:
                events.append("blocked")
            else:
                events.append("effect")
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    try:
        with pytest.raises(CharactersRAGDBError):
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("pending", "Pending")
                armed = True
                with pytest.raises(PublicationControlError):
                    raw.execute("SELECT 77")
                assert events == ["blocked"]
                assert cursor.fetchone()[0] == 1
                _assert_pending_is_fenced(db, before)
        _assert_native_rollback_released_writer(db, before)
    finally:
        cursor.close()
        raw.set_authorizer(None)


def test_sqlite_shortcuts_return_covered_cursors_and_native_keywords(publication_db):
    db = publication_db
    raw = _sqlite(db)
    # Execute is positional-only; fetchmany accepts the native size keyword.
    cursor = raw.cursor()
    assert cursor.execute("SELECT ?", (7,)).fetchone()[0] == 7
    assert cursor.fetchmany(size=1) == []
    with pytest.raises(TypeError):
        cursor.execute(sql="SELECT 1")
    with pytest.raises(TypeError):
        raw.execute(sql="SELECT 1")
    with db._keyword_publication():
        retained = raw.execute("SELECT 1 UNION ALL SELECT 2")
        assert retained.fetchone()[0] == 1
        retained.close()
        raw.executemany(
            "INSERT INTO workspaces (id, name, client_id) VALUES (?, ?, ?)",
            [("one", "One", "device"), ("two", "Two", "device")],
        )
    assert db.workspace_store.get_workspace("one") is not None
    assert db.workspace_store.get_workspace("two") is not None


@pytest.mark.parametrize("cause", ["conflict", "trigger"])
@pytest.mark.parametrize("later_dispatch", ["owner_exit", "execute", "executemany"])
def test_sqlite_native_transaction_loss_poisoned_before_later_write(publication_db, cause, later_dispatch):
    db = publication_db
    raw = _sqlite(db)
    cursor = raw.cursor()
    if cause == "trigger":
        raw.execute("""
            CREATE TEMP TRIGGER publication_rollback BEFORE INSERT ON workspaces
            WHEN NEW.id = 'rollback-trigger'
            BEGIN SELECT RAISE(ROLLBACK, 'publication rollback'); END
        """)
    before = _workspace_snapshot(db)
    with pytest.raises(CharactersRAGDBError, match="rolled back") as owner_error:
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            _assert_pending_is_fenced(db, before)
            with pytest.raises(sqlite3.IntegrityError):
                if cause == "conflict":
                    cursor.execute("""
                        INSERT OR ROLLBACK INTO workspaces (id, name, client_id)
                        VALUES ('existing', 'Duplicate', 'device')
                    """)
                else:
                    cursor.execute("""
                        INSERT INTO workspaces (id, name, client_id)
                        VALUES ('rollback-trigger', 'Trigger', 'device')
                    """)
            assert not raw.in_transaction
            rollback_only_after_error = db._connection_state().publication_admission.rollback_only
            _assert_native_rollback_released_writer(db, before)
            if later_dispatch != "owner_exit":
                with pytest.raises(PublicationControlError):
                    if later_dispatch == "execute":
                        raw.execute("""
                            INSERT INTO workspaces (id, name, client_id)
                            VALUES ('late', 'Late', 'device')
                        """)
                    else:
                        cursor.executemany(
                            "INSERT INTO workspaces (id, name, client_id) VALUES (?, ?, ?)",
                            [("late", "Late", "device"), ("later", "Later", "device")],
                        )
            _assert_native_rollback_released_writer(db, before)
    assert rollback_only_after_error
    assert not isinstance(owner_error.value, KeywordPublicationBusyError)
    assert raw._publication_control is None
    assert db._connection_state().publication_admission is None
    _assert_native_rollback_released_writer(db, before)
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")
    assert db.get_connection() is raw
    assert db.workspace_store.get_workspace("fresh") is not None


@pytest.mark.parametrize("fetch", ["fetchone", "fetchmany", "fetchall", "next"])
def test_sqlite_retained_fetch_refuses_lost_generation(publication_db, fetch):
    db = publication_db
    raw = _sqlite(db)
    retained = raw.cursor()
    with pytest.raises(CharactersRAGDBError, match="rolled back"):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            retained.execute("SELECT 1 UNION ALL SELECT 2")
            with pytest.raises(sqlite3.IntegrityError):
                raw.execute("""
                    INSERT OR ROLLBACK INTO workspaces (id, name, client_id)
                    VALUES ('existing', 'Duplicate', 'device')
                """)
            with pytest.raises(PublicationControlError):
                if fetch == "next":
                    next(retained)
                else:
                    getattr(retained, fetch)()
    assert db.workspace_store.get_workspace("pending") is None


def test_sqlite_authorizer_native_rollback_refuses_preparing_write(publication_db):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    armed = False
    native_errors = []
    refusals = []

    def policy(action, table, column, database, trigger):
        nonlocal armed
        if armed and action == sqlite3.SQLITE_INSERT and table == "workspaces":
            armed = False
            try:
                raw.execute("""
                    INSERT OR ROLLBACK INTO workspaces (id, name, client_id)
                    VALUES ('existing', 'Duplicate', 'device')
                """)
            except sqlite3.IntegrityError as exc:
                native_errors.append(exc.sqlite_errorcode)
            except PublicationControlError:
                refusals.append("blocked")
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    with pytest.raises(CharactersRAGDBError, match="rolled back"):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            armed = True
            with pytest.raises(PublicationControlError):
                raw.execute("""
                    INSERT INTO workspaces (id, name, client_id)
                    VALUES ('late', 'Late', 'device')
                """)
            assert native_errors == []
            assert refusals == ["blocked"]
            assert raw.in_transaction
            assert db.workspace_store.get_workspace("pending") is not None
            _assert_pending_is_fenced(db, before)
    _assert_native_rollback_released_writer(db, before)
    raw.set_authorizer(None)
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")
    assert db.workspace_store.get_workspace("fresh") is not None


def test_sqlite_lazy_batch_refuses_row_after_native_rollback(publication_db):
    db = publication_db
    raw = _sqlite(db)
    cursor = raw.cursor()
    before = _workspace_snapshot(db)
    events = []

    def parameters():
        events.append("iterated")
        yield ("batch-pending", "Batch pending", "device")
        with pytest.raises(sqlite3.IntegrityError):
            raw.execute("""
                INSERT OR ROLLBACK INTO workspaces (id, name, client_id)
                VALUES ('existing', 'Duplicate', 'device')
            """)
        yield ("late", "Late", "device")

    with pytest.raises(CharactersRAGDBError, match="rolled back"):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            with pytest.raises(PublicationControlError):
                cursor.executemany("INSERT INTO workspaces (id, name, client_id) VALUES (?, ?, ?)", parameters())
            assert events == []
            assert raw.in_transaction
            assert db.workspace_store.get_workspace("pending") is not None
            _assert_pending_is_fenced(db, before)
    _assert_native_rollback_released_writer(db, before)
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")
    assert db.workspace_store.get_workspace("fresh") is not None


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize(
    "operation",
    [
        "setconfig",
        "setlimit",
        "function",
        "aggregate",
        "window",
        "collation",
        "cursor",
        "progress",
        "isolation",
        "autocommit",
    ],
)
def test_sqlite_stage3_active_configuration_refuses_before_conversion(publication_db, monkeypatch, direct, operation):
    db = publication_db
    if direct:
        monkeypatch.setattr(db.backend.get_pool(), "_create_connection", db.backend.connect)
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    events = []
    trigger_flag = raw.getconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_TRIGGER)
    limit = raw.getlimit(sqlite3.SQLITE_LIMIT_LENGTH)
    capable = raw._publication_capable

    class Argument:
        def __index__(self):
            events.append("index")
            return 0

        def __bool__(self):
            events.append("bool")
            return False

        def __call__(self, *args):
            events.append("call")
            return sqlite3.Cursor(*args)

    argument = Argument()
    with pytest.raises(CharactersRAGDBError):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            with pytest.raises(PublicationControlError):
                if operation == "setconfig":
                    raw.setconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_TRIGGER, argument)
                elif operation == "setlimit":
                    raw.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, argument)
                elif operation in {"function", "aggregate", "window"}:
                    method = {
                        "function": "create_function",
                        "aggregate": "create_aggregate",
                        "window": "create_window_function",
                    }[operation]
                    getattr(raw, method)("stage3_callback", argument, argument)
                elif operation == "collation":
                    raw.create_collation("stage3_sort", argument)
                elif operation == "cursor":
                    raw.cursor(factory=argument)
                elif operation == "progress":
                    raw.set_progress_handler(argument, argument)
                elif operation == "isolation":
                    raw.isolation_level = argument
                else:
                    raw.autocommit = argument
            assert events == []
            assert raw.getconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_TRIGGER) == trigger_flag
            assert raw.getlimit(sqlite3.SQLITE_LIMIT_LENGTH) == limit
            assert raw._publication_capable is capable
            _assert_pending_is_fenced(db, before)
    _assert_native_rollback_released_writer(db, before)
    if operation in {"function", "aggregate", "window"}:
        with pytest.raises(sqlite3.OperationalError, match="no such function"):
            raw.execute("SELECT stage3_callback()")
    if operation == "collation":
        with pytest.raises(sqlite3.OperationalError, match="no such collation"):
            raw.execute("SELECT name FROM workspaces ORDER BY name COLLATE stage3_sort")


@pytest.mark.parametrize("operation", ["function", "aggregate", "window", "collation", "cursor"])
@pytest.mark.parametrize("fails", [False, True])
def test_sqlite_stage3_capability_is_sticky_before_native_effect(publication_db, operation, fails):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    events = []

    def try_entry():
        events.append(raw._publication_capable)
        with pytest.raises(InputError):
            with db._keyword_publication():
                pytest.fail("uncertain native capability admitted owner SQL")

    class Arity:
        def __index__(self):
            try_entry()
            if fails:
                raise ValueError("native argument failure")
            return 0

    class CursorFactory:
        def __call__(self, connection):
            try_entry()
            if fails:
                raise ValueError("native factory failure")
            return sqlite3.Cursor(connection)

    class Name(str):
        pass

    class Aggregate:
        def step(self):
            pass

        def inverse(self):
            pass

        def value(self):
            return 1

        def finalize(self):
            return 1

    def register():
        if operation == "cursor":
            raw.cursor(factory=CursorFactory()).close()
        elif operation == "collation":
            raw.create_collation(Name("stage3_sort"), 7 if fails else lambda a, b: (a > b) - (a < b))
        else:
            method = {
                "function": "create_function",
                "aggregate": "create_aggregate",
                "window": "create_window_function",
            }[operation]
            callback = (lambda: 1) if operation == "function" else Aggregate
            getattr(raw, method)("stage3_callback", Arity(), callback)

    if fails:
        with pytest.raises((TypeError, ValueError)):
            register()
    else:
        register()
    assert events == ([] if operation == "collation" else [False])
    assert not raw._publication_capable
    if not fails and operation != "cursor":
        if operation == "collation":
            raw.create_collation("stage3_sort", None)
        else:
            getattr(
                raw,
                {"function": "create_function", "aggregate": "create_aggregate", "window": "create_window_function"}[
                    operation
                ],
            )("stage3_callback", 0, None)
    raw.execute("BEGIN IMMEDIATE")
    db.workspace_store.upsert_workspace("borrowed", "Borrowed")
    pending = _workspace_snapshot(db)
    with pytest.raises(InputError):
        with db._keyword_publication():
            pytest.fail("incompatible native capability was re-enabled")
    assert raw.in_transaction
    assert _workspace_snapshot(db) == pending
    _assert_pending_is_fenced(db, before)
    raw.rollback()
    _assert_native_rollback_released_writer(db, before)


@pytest.mark.parametrize("active", [False, True])
def test_sqlite_abort_keeps_native_transaction_available(publication_db, active):
    db = publication_db
    raw = _sqlite(db)
    before = _sqlite_observer_rows(db)
    owner_error = None
    try:
        with db._keyword_publication() if active else db.transaction():
            db.workspace_store.upsert_workspace("pending", "Pending")
            with pytest.raises(sqlite3.IntegrityError):
                raw.execute("""
                    INSERT OR ABORT INTO workspaces (id, name, client_id)
                    VALUES ('existing', 'Duplicate', 'device')
                """)
            live_transaction = raw.in_transaction
            raw.execute("INSERT INTO workspaces (id, name, client_id) VALUES ('late', 'Late', 'device')")
            later_row = db.workspace_store.get_workspace("late")
    except CharactersRAGDBError as caught:
        owner_error = caught
    assert live_transaction
    assert later_row is not None
    if active:
        assert isinstance(owner_error, CharactersRAGDBError)
        assert _sqlite_observer_rows(db) == before
    else:
        assert owner_error is None
        assert db.workspace_store.get_workspace("pending") is not None
        assert db.workspace_store.get_workspace("late") is not None


def test_sqlite_inactive_native_rollback_keeps_native_autocommit(publication_db):
    db = publication_db
    raw = _sqlite(db)
    raw.execute("BEGIN IMMEDIATE")
    db.workspace_store.upsert_workspace("pending", "Pending")
    with pytest.raises(sqlite3.IntegrityError):
        raw.execute("""
            INSERT OR ROLLBACK INTO workspaces (id, name, client_id)
            VALUES ('existing', 'Duplicate', 'device')
        """)
    assert not raw.in_transaction
    raw.execute("INSERT INTO workspaces (id, name, client_id) VALUES ('late', 'Late', 'device')")
    assert db.workspace_store.get_workspace("pending") is None
    assert db.workspace_store.get_workspace("late") is not None


@pytest.mark.parametrize(
    "operation",
    [
        "commit",
        "rollback",
        "BEGIN",
        "COMMIT",
        "END",
        "ROLLBACK",
        "SAVEPOINT p",
        "ROLLBACK TO p",
        "RELEASE p",
        "context",
        "close",
        "isolation",
        "authorizer",
    ],
)
def test_retained_raw_controls_do_not_settle_publication(publication_db, operation):
    db = publication_db
    raw = _sqlite(db)
    cursor = raw.cursor()
    before = _workspace_snapshot(db)
    with pytest.raises(CharactersRAGDBError):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            with pytest.raises(Exception, match="Keyword publication control is not allowed"):
                if operation in {"commit", "rollback", "close"}:
                    getattr(raw, operation)()
                elif operation == "context":
                    raw.__exit__(None, None, None)
                elif operation == "isolation":
                    raw.isolation_level = "DEFERRED"
                elif operation == "authorizer":
                    raw.set_authorizer(None)
                else:
                    cursor.execute(operation)
            _assert_pending_is_fenced(db, before)
    assert _workspace_snapshot(db) == before
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")
    assert db.workspace_store.get_workspace("fresh") is not None


@pytest.mark.parametrize("cursor_script", [False, True])
def test_sqlite_script_is_refused_before_first_effect(publication_db, cursor_script):
    db = publication_db
    raw = _sqlite(db)
    target = raw.cursor() if cursor_script else raw
    before = _workspace_snapshot(db)
    with pytest.raises(CharactersRAGDBError):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            with pytest.raises(Exception, match="Keyword publication control is not allowed"):
                target.executescript("DELETE FROM workspaces; COMMIT;")
            assert db.workspace_store.get_workspace("existing") is not None
            _assert_pending_is_fenced(db, before)
    assert _workspace_snapshot(db) == before


def test_cached_control_is_reauthorized_on_entry(publication_db):
    db = publication_db
    raw = _sqlite(db)
    cursor = raw.cursor()
    for _ in range(2):
        cursor.execute("BEGIN IMMEDIATE")
        cursor.execute("COMMIT")
        with pytest.raises(CharactersRAGDBError):
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("pending", "Pending")
                with pytest.raises(Exception, match="Keyword publication control is not allowed"):
                    cursor.execute("COMMIT")
                assert raw.in_transaction
        assert db.workspace_store.get_workspace("pending") is None


def test_prior_authorizer_survives_publication_and_cleanup(publication_db):
    db = publication_db
    raw = _sqlite(db)
    before = _sqlite_observer_rows(db)

    def policy(action, table, column, database, trigger):
        if action == sqlite3.SQLITE_DELETE:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ and column == "name":
            return sqlite3.SQLITE_IGNORE
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    for fail in (False, True):
        with pytest.raises(CharactersRAGDBError):
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("allowed", "Allowed")
                if fail:
                    with pytest.raises(Exception, match="Keyword publication control is not allowed"):
                        raw.commit()
                with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
                    raw.execute("DELETE FROM workspaces")
                denial_control = db._connection_state().publication_admission.control_violation
                ignored_name = raw.execute("SELECT name FROM workspaces").fetchone()[0]
        assert _sqlite_observer_rows(db) == before
        assert ignored_name is None and not denial_control
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            raw.execute("DELETE FROM workspaces")
        assert raw.execute("SELECT name FROM workspaces").fetchone()[0] is None


def test_authorizer_cannot_reuse_owner_settlement_permit(publication_db):
    db = publication_db
    raw = _sqlite(db)
    refusals = []

    def policy(action, operation, arg, database, trigger):
        if action == sqlite3.SQLITE_TRANSACTION and operation == "COMMIT":
            try:
                raw.rollback()
            except Exception as exc:  # noqa: BLE001 - observe the actual sanitized refusal type
                refusals.append(str(exc))
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    with pytest.raises(CharactersRAGDBError):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
    assert refusals == ["Keyword publication control is not allowed"]
    assert db.workspace_store.get_workspace("pending") is None
    raw.set_authorizer(None)
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")


@pytest.mark.parametrize("mode", ["DEFERRED", "IMMEDIATE", "EXCLUSIVE", True, False])
def test_incompatible_sqlite_modes_are_rejected_unchanged(publication_db, mode):
    db = publication_db
    raw = _sqlite(db)
    if isinstance(mode, bool):
        if not hasattr(raw, "autocommit"):
            pytest.skip("Requires actual Python 3.12+ autocommit")
        raw.autocommit = mode
    else:
        raw.isolation_level = mode
    configuration = (raw.isolation_level, getattr(raw, "autocommit", None))
    raw.execute("INSERT INTO workspaces (id, name, client_id) VALUES ('pending', 'Pending', 'device')")
    pending = _workspace_snapshot(db)
    with pytest.raises(InputError):
        with db._keyword_publication():
            pytest.fail("incompatible mode reached body")
    assert _workspace_snapshot(db) == pending
    assert (raw.isolation_level, getattr(raw, "autocommit", None)) == configuration
    raw.rollback()


def test_sqlite_inactive_controls_remain_available(publication_db):
    db = publication_db
    raw = _sqlite(db)
    raw.executescript("BEGIN; SAVEPOINT p; ROLLBACK TO p; RELEASE p; COMMIT;")
    with raw:
        raw.execute("BEGIN IMMEDIATE")
        db.workspace_store.upsert_workspace("ordinary", "Ordinary")
    assert db.workspace_store.get_workspace("ordinary") is not None
    raw.execute("BEGIN IMMEDIATE")
    db.workspace_store.upsert_workspace("pending", "Pending")
    raw.rollback()
    assert db.workspace_store.get_workspace("pending") is None
    raw.set_authorizer(lambda *args: sqlite3.SQLITE_OK)
    raw.set_authorizer(None)
    raw.isolation_level = "DEFERRED"
    raw.isolation_level = None


@pytest.mark.parametrize("phase", ["BEGIN", "COMMIT", "ROLLBACK"])
def test_sqlite_owner_callback_failure_retires_generation(publication_db, phase):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)

    def policy(action, operation, arg, database, trigger):
        if action == sqlite3.SQLITE_TRANSACTION and operation == phase:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    with pytest.raises(CharactersRAGDBError):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            if phase == "ROLLBACK":
                raise RuntimeError("body fault")
    assert getattr(db._connection_state(), "publication_admission", None) is None
    assert raw._publication_control is None
    if phase == "ROLLBACK":
        assert db.get_connection() is not raw
        with pytest.raises(sqlite3.ProgrammingError):
            raw.execute("SELECT 1")
    else:
        assert db.get_connection() is raw
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            if phase == "BEGIN":
                raw.execute("BEGIN IMMEDIATE")
            else:
                raw.execute("BEGIN IMMEDIATE")
                raw.commit()
        raw.rollback()
        raw.set_authorizer(None)
    assert _workspace_snapshot(db) == before
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")


def test_sqlite_unknown_cursor_provenance_rejects_entry_unchanged(publication_db):
    db = publication_db
    raw = _sqlite(db)
    retained = raw.cursor(factory=sqlite3.Cursor)
    before = _workspace_snapshot(db)
    with pytest.raises(InputError):
        with db._keyword_publication():
            pytest.fail("foreign retained cursor was admitted")
    assert not raw.in_transaction
    assert _workspace_snapshot(db) == before
    retained.execute("BEGIN IMMEDIATE")
    retained.execute("ROLLBACK")


def test_sqlite_cleanup_failure_discards_checkout(publication_db, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import KeywordPublicationCommittedCleanupError

    db = publication_db
    raw = _sqlite(db)
    outcome = None
    intended = None

    def fail_cleanup():
        raise RuntimeError("callback diagnostics must not escape")

    with pytest.raises(KeywordPublicationCommittedCleanupError, match="committed but cleanup failed") as failure:
        with db._keyword_publication():
            outcome = raw._publication_control
            monkeypatch.setattr(raw, "_refresh_publication_authorizer", fail_cleanup)
            db.workspace_store.upsert_workspace("published", "Published")
            intended = _workspace_snapshot(db)
    assert failure.value.__cause__ is None
    assert outcome.native_outcome == "committed"
    assert raw._publication_control is None
    assert db.get_connection() is not raw
    assert _sqlite_observer_ids(db) == ["existing", "published"]
    assert _sqlite_observer_rows(db) == intended


def _sqlite_observer_ids(db):
    return [row["id"] for row in _sqlite_observer_rows(db)]


def _sqlite_observer_rows(db):
    observer = db.backend.connect()
    try:
        return [dict(row) for row in observer.execute("SELECT * FROM workspaces ORDER BY id")]
    finally:
        observer.close()


@pytest.mark.parametrize(
    "operation",
    [
        "db_close",
        "db_close_all",
        "shared_release",
        "state_release",
        "state_return",
        "pool_clear",
        "pool_invalidate",
        "pool_return",
        "pool_prune",
        "pool_shutdown",
        "factory_hard",
        "factory_graceful",
        "target_hard",
        "target_graceful",
        "managed_release",
    ],
)
def test_sqlite_stage2_settling_lifecycle_preserves_checkout(publication_db, operation):
    from tldw_Server_API.app.core.DB_Management.backends import factory
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ConnectionState
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    db = publication_db
    if operation.startswith(("factory_", "target_", "managed_")):
        managed_backend = factory.get_backend("stage2-" + operation, db.backend.config)
        db = CharactersRAGDB(db.db_path_str, client_id="publication-owner", backend=managed_backend)
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    backend = db.backend
    pool = backend.get_pool()
    other_backend = None
    other_pool = None
    if operation.startswith("factory_"):
        other_backend = factory.DatabaseBackendFactory.create_backend(
            DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=db.db_path_str + ".other")
        )
        other_pool = other_backend.get_pool()
        other_pool.get_connection()
    events = []
    observations = []
    local = db._local
    connections = dict(pool._connections)
    refs = dict(pool._thread_refs)
    named = dict(factory._backend_instances)
    managed = dict(factory._sqlite_backend_registry)
    captured = ConnectionState(conn=raw, backend_ref=backend)

    def policy(action, arg1, arg2, database, trigger):
        if action != sqlite3.SQLITE_TRANSACTION or arg1 != "ROLLBACK":
            return sqlite3.SQLITE_OK
        captured.publication_admission = raw._publication_control
        operations = {
            "db_close": db.close_connection,
            "db_close_all": db.close_all_connections,
            "shared_release": lambda: db._release_connection(raw, backend),
            "state_release": captured.release,
            "state_return": captured._return_checkout,
            "pool_clear": pool.clear_thread_local_connection,
            "pool_invalidate": lambda: pool.invalidate_connection(raw),
            "pool_return": lambda: pool.return_connection(raw),
            "pool_shutdown": pool.close_all,
            "factory_hard": factory.reset_backend_registry,
            "factory_graceful": lambda: factory.reset_backend_registry("graceful"),
            "target_hard": lambda: factory.reset_managed_sqlite_backends(backends=[backend]),
            "target_graceful": lambda: factory.reset_managed_sqlite_backends(
                "graceful", sqlite_targets=[db.db_path_str]
            ),
            "managed_release": lambda: factory.release_managed_backend(backend),
        }
        if operation == "pool_prune":
            # Exercise the stale-thread branch without abandoning the owner.
            tid = threading.get_ident()
            pool._thread_refs[tid] = lambda: None
            try:
                pool._prune_dead_threads()
            except PublicationControlError:
                events.append("refused")
            finally:
                pool._thread_refs[tid] = refs[tid]
        else:
            try:
                operations[operation]()
            except PublicationControlError:
                events.append("refused")
            else:
                events.append("allowed")
        observations.append(
            (
                db._local is local,
                db._connection_state().conn is raw,
                pool._connections == connections,
                pool._thread_refs == refs,
                not pool._closed,
                not backend._retired,
                factory._backend_instances == named,
                factory._sqlite_backend_registry == managed,
                captured.conn is raw,
                not captured.retiring,
                other_backend is None or not other_backend._retired,
                other_pool is None or not other_pool._closed,
            )
        )
        if not all(observations[-1]):
            # Do not configure a replacement inside a native callback holding
            # the writer lock. The detached state already proves the escape.
            events.append("detached")
            return sqlite3.SQLITE_OK
        for acquire in (db.get_connection, pool.get_connection):
            try:
                connection = acquire()
                connection.execute("INSERT INTO workspaces (id, name, client_id) VALUES ('late', 'Late', 'device')")
            except PublicationControlError:
                events.append("acquire refused")
            except (CharactersRAGDBError, DatabaseError, sqlite3.Error) as exc:
                events.append(type(exc).__name__)
            else:
                events.append("late write")
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    with pytest.raises((RuntimeError, CharactersRAGDBError)):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            raise RuntimeError("owner body fault")
    assert events == ["refused", "acquire refused", "acquire refused"]
    assert observations == [(True,) * 12]
    assert _sqlite_observer_ids(db) == ["existing"]
    _assert_native_rollback_released_writer(db, before)
    raw.set_authorizer(None)
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")
    assert _sqlite_observer_ids(db) == ["existing", "fresh"]


def test_sqlite_stage2_active_acquisition_has_no_probe(publication_db):
    db = publication_db
    raw = _sqlite(db)
    probes = []

    def policy(action, *args):
        if action == sqlite3.SQLITE_SELECT:
            probes.append(action)
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    try:
        with db._keyword_publication():
            probes.clear()  # Entry has already refreshed the schema under the write lock.
            assert db.get_connection() is raw
            assert db.backend.get_pool().get_connection() is raw
        assert probes == []
    finally:
        raw.set_authorizer(None)


@pytest.mark.parametrize("ended", [False, True])
def test_sqlite_stage2_commit_fault_does_not_invent_rollback(publication_db, monkeypatch, ended):
    db = publication_db
    raw = _sqlite(db)
    admissions = []

    def commit_fault(control):
        admissions.append(control)
        if ended:
            with control.owner_control(raw, "commit"):
                sqlite3.Connection.commit(raw)
        raise RuntimeError("private driver details")

    monkeypatch.setattr(raw, "_publication_owner_commit", commit_fault)
    with pytest.raises(CharactersRAGDBError, match="unknown" if ended else "rolled back") as failure:
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("published", "Published")
    assert failure.value.__cause__ is None
    assert admissions[0].native_outcome == ("unknown" if ended else "rolled_back")
    assert _sqlite_observer_ids(db) == (["existing", "published"] if ended else ["existing"])
    assert (db.get_connection() is not raw) == ended


@pytest.mark.parametrize("body_fault", [False, True])
def test_sqlite_stage2_dispose_fault_keeps_admission_until_detachment(publication_db, monkeypatch, body_fault):
    db = publication_db
    raw = _sqlite(db)
    pool = db.backend.get_pool()
    events = []
    admissions = []

    def cleanup_fault():
        raise RuntimeError("private cleanup text")

    def dispose_fault(control):
        admissions.append(control)
        with control.owner_control(raw, "dispose"):
            for action in (db.close_all_connections, db.get_connection, pool.clear_thread_local_connection):
                try:
                    action()
                except PublicationControlError:
                    events.append("refused")
            events.append(db._connection_state().publication_admission is control)
            raise RuntimeError("private close text")

    expected = RuntimeError if body_fault else CharactersRAGDBError
    with pytest.raises(expected, match="primary body" if body_fault else "committed but cleanup failed") as failure:
        with db._keyword_publication():
            monkeypatch.setattr(raw, "_refresh_publication_authorizer", cleanup_fault)
            monkeypatch.setattr(raw, "_publication_owner_dispose", dispose_fault)
            db.workspace_store.upsert_workspace("published", "Published")
            if body_fault:
                raise RuntimeError("primary body")
    assert failure.value.__cause__ is None
    assert events == ["refused", "refused", "refused", True]
    assert admissions[0].native_outcome == ("rolled_back" if body_fault else "committed")
    assert raw._publication_control is None
    assert db._connection_state().publication_admission is None
    assert db.get_connection() is not raw
    assert _sqlite_observer_ids(db) == (["existing"] if body_fault else ["existing", "published"])
    sqlite3.Connection.close(raw)


def test_sqlite_stage2_cross_thread_shutdown_refuses_before_flags(publication_db):
    db = publication_db
    raw = _sqlite(db)
    pool = db.backend.get_pool()
    errors = []

    def shutdown():
        try:
            pool.close_all()
        except PublicationControlError as exc:
            errors.append(exc)

    with pytest.raises(CharactersRAGDBError, match="rolled back"):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("published", "Published")
            thread = threading.Thread(target=shutdown)
            thread.start()
            thread.join(5)
            assert not thread.is_alive()
            assert len(errors) == 1 and isinstance(errors[0], PublicationControlError)
            assert not pool._closed
            assert raw in pool._connections.values()
            assert db._connection_state().conn is raw
            assert raw.in_transaction
    # Refusal before authorization is sticky even on the shutdown thread.
    assert _sqlite_observer_ids(db) == ["existing"]


@pytest.mark.parametrize("direct", [False, True])
def test_sqlite_native_close_reserves_checkout_before_admission(publication_db, monkeypatch, direct):
    db = publication_db
    if direct:
        monkeypatch.setattr(db.backend.get_pool(), "_create_connection", db.backend.connect)
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    closing = threading.Event()
    resume = threading.Event()
    closed = threading.Event()

    def pause_native_close(_frame, event, method):
        if event == "c_call" and getattr(method, "__self__", None) is raw and method.__name__ == "close":
            closing.set()
            assert resume.wait(5), "the publication check did not finish during native close"

    def close():
        sys.setprofile(pause_native_close)
        try:
            raw.close()
        finally:
            sys.setprofile(None)
        closed.set()

    thread = threading.Thread(target=close)
    thread.start()
    try:
        assert closing.wait(5), "the closer did not reach the native close boundary"
        with pytest.raises(PublicationControlError):
            with db._keyword_publication():
                pytest.fail("a closing checkout admitted publication")
        assert raw._publication_control is None
        assert getattr(db._connection_state(), "publication_admission", None) is None
    finally:
        resume.set()
        thread.join(5)
    assert not thread.is_alive()
    assert closed.is_set(), "native close did not complete successfully"
    _assert_native_rollback_released_writer(db, before)
    assert db.get_connection() is not raw
    with db._keyword_publication() as fresh:
        assert fresh is not raw


def test_sqlite_stage2_attachment_serializes_with_shutdown(publication_db, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha.keyword_publication import _PublicationAdmission

    db = publication_db
    _sqlite(db)
    pool = db.backend.get_pool()
    ready = threading.Event()
    start = threading.Event()
    initialized = threading.Event()
    entered = threading.Event()
    done = threading.Event()
    results = []
    initialize = _PublicationAdmission.__init__

    def signal_initialization(self, connection, state):
        initialize(self, connection, state)
        initialized.set()

    monkeypatch.setattr(_PublicationAdmission, "__init__", signal_initialization)

    def owner():
        raw = db.get_connection()
        ready.set()
        start.wait(5)
        try:
            with db._keyword_publication():
                entered.set()
        except (CharactersRAGDBError, DatabaseError, sqlite3.Error) as exc:
            results.append(exc)
        finally:
            results.append(raw._publication_control)
            results.append(getattr(db._connection_state(), "publication_admission", None))
            done.set()

    thread = threading.Thread(target=owner)
    thread.start()
    assert ready.wait(5)
    with pool._lock:
        start.set()
        assert initialized.wait(5)
        ran_before_shutdown = entered.wait(0.1)
        pool.close_all()
    assert done.wait(5)
    thread.join(5)
    assert not ran_before_shutdown
    assert not entered.is_set()
    assert len(results) == 3 and isinstance(results[0], Exception)
    assert results[1:] == [None, None]


@pytest.mark.parametrize("operation_scope", [False, True])
def test_sqlite_stage2_managed_close_all_preserves_pre_attachment_state(tmp_path, monkeypatch, operation_scope):
    from contextlib import nullcontext

    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.factory import (
        DatabaseBackendFactory,
        reset_managed_sqlite_backends,
    )
    from tldw_Server_API.app.core.DB_Management.chacha.keyword_publication import _PublicationAdmission
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    path = tmp_path / "managed-attachment.db"
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path))
    )
    db = CharactersRAGDB(path, client_id="attachment-owner", backend=backend)
    pool = backend.get_pool()
    captured = threading.Event()
    resume = threading.Event()
    observations = {}
    initialize = _PublicationAdmission.__init__

    def pause_after_capture(self, connection, state):
        initialize(self, connection, state)
        observations["admission"] = self
        captured.set()
        assert resume.wait(5), "cleanup did not release the attachment barrier"

    monkeypatch.setattr(_PublicationAdmission, "__init__", pause_after_capture)

    def owner():
        try:
            with chacha_operation(independent=True) if operation_scope else nullcontext():
                with db._keyword_publication() as conn:
                    observations["body_state"] = db._connection_state() is observations["admission"].state
                    observations["body_connection"] = getattr(db._connection_state(), "conn", None) is conn
                    conn.execute("INSERT INTO workspaces (id, name, client_id) VALUES ('owner', 'Owner', 'device')")
                observations["settled"] = True
        except (AssertionError, CharactersRAGDBError, DatabaseError, sqlite3.Error) as exc:
            observations["error"] = exc

    thread = threading.Thread(target=owner)
    thread.start()
    try:
        assert captured.wait(5), "owner did not reach the attachment barrier"
        db.close_all_connections()
        assert not pool._closed
        assert observations["admission"].connection in pool._connections.values()
    finally:
        resume.set()
        thread.join(8)
    try:
        assert not thread.is_alive(), "owner failed to finish after the finite attachment barrier"
        assert observations.get("body_state") is True, observations
        assert observations.get("body_connection") is True, observations
        assert "error" not in observations, observations
        assert observations.get("settled") is True
        assert observations["admission"].native_outcome == "committed"
        observer = backend.connect()
        try:
            assert [row[0] for row in observer.execute("SELECT id FROM workspaces")] == ["owner"]
        finally:
            observer.close()
    finally:
        db.close_all_connections()
        reset_managed_sqlite_backends(backends=[backend])


@pytest.mark.parametrize("transition", ["BEGIN", "COMMIT", "ROLLBACK", "command"])
def test_sqlite_stage2_acquisition_refuses_before_probe(publication_db, transition):
    db = publication_db
    raw = _sqlite(db)
    pool = db.backend.get_pool()
    events = []
    probes = []
    command_started = False

    def policy(action, arg1, arg2, database, trigger):
        control = raw._publication_control
        if control is None:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_SELECT:
            probes.append(action)
        if (
            action == sqlite3.SQLITE_TRANSACTION
            and arg1 == transition
            or transition == "command"
            and command_started
            and action == sqlite3.SQLITE_SELECT
        ):
            for acquire in (db.get_connection, pool.get_connection):
                try:
                    acquire()
                except PublicationControlError:
                    events.append("refused")
                else:
                    events.append("allowed")
            events.append(db._connection_state().conn is raw)
            events.append(pool._local.connection is raw)
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    try:
        with pytest.raises((CharactersRAGDBError, RuntimeError)):
            with db._keyword_publication():
                probes.clear()
                raw.execute("INSERT INTO workspaces (id, name, client_id) VALUES ('pending', 'Pending', 'device')")
                if transition == "ROLLBACK":
                    raise RuntimeError("body fault")
                if transition == "command":
                    command_started = True
                    raw.execute("SELECT 99")
        assert events == ["refused", "refused", True, True]
        assert probes == ([sqlite3.SQLITE_SELECT] if transition == "command" else [])
        assert _sqlite_observer_ids(db) == ["existing"]
    finally:
        raw.set_authorizer(None)


def test_sqlite_stage2_lost_acquisition_does_not_replace_checkout(publication_db):
    db = publication_db
    raw = _sqlite(db)
    pool = db.backend.get_pool()
    outcome = None
    with pytest.raises(CharactersRAGDBError, match="rolled back"):
        with db._keyword_publication():
            outcome = raw._publication_control
            with pytest.raises(sqlite3.IntegrityError):
                raw.execute(
                    "INSERT OR ROLLBACK INTO workspaces (id, name, client_id) VALUES ('existing', 'Duplicate', 'device')"
                )
            assert not raw.in_transaction
            for acquire in (db.get_connection, pool.get_connection):
                with pytest.raises(PublicationControlError):
                    acquire()
            assert db._connection_state().conn is raw
            assert pool._local.connection is raw
    assert outcome.native_outcome == "rolled_back"
    assert _sqlite_observer_ids(db) == ["existing"]
    assert db.get_connection() is raw


def test_sqlite_stage2_rollback_cleanup_diagnostic_is_not_committed(publication_db, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import KeywordPublicationCommittedCleanupError

    db = publication_db
    raw = _sqlite(db)
    outcome = None

    def cleanup_fault():
        raise RuntimeError("private cleanup details")

    with pytest.raises(CharactersRAGDBError, match="rolled back but cleanup failed") as failure:
        with db._keyword_publication():
            outcome = raw._publication_control
            db.workspace_store.upsert_workspace("pending", "Pending")
            monkeypatch.setattr(raw, "_refresh_publication_authorizer", cleanup_fault)
            with pytest.raises(PublicationControlError):
                raw.rollback()
    assert not isinstance(failure.value, KeywordPublicationCommittedCleanupError)
    assert failure.value.__cause__ is None
    assert outcome.native_outcome == "rolled_back"
    assert _sqlite_observer_ids(db) == ["existing"]
    assert db.get_connection() is not raw


def test_sqlite_stage2_rollback_fault_is_unknown_and_sanitized(publication_db):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import KeywordPublicationCommittedCleanupError

    db = publication_db
    raw = _sqlite(db)
    outcome = None

    def policy(action, arg1, *args):
        if action == sqlite3.SQLITE_TRANSACTION and arg1 == "ROLLBACK":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    with pytest.raises(CharactersRAGDBError, match="settlement outcome is unknown") as failure:
        with db._keyword_publication():
            outcome = raw._publication_control
            db.workspace_store.upsert_workspace("pending", "Pending")
            raise RuntimeError("private body detail")
    assert not isinstance(failure.value, KeywordPublicationCommittedCleanupError)
    assert failure.value.__cause__ is None
    assert outcome.native_outcome == "unknown"
    assert _sqlite_observer_ids(db) == ["existing"]
    assert db.get_connection() is not raw


def test_sqlite_trace_callback_rejects_fresh_entry_unchanged(publication_db):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    configuration = (raw.isolation_level, getattr(raw, "autocommit", None))
    statements = []

    raw.set_trace_callback(statements.append)
    with pytest.raises(InputError):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
    assert not raw.in_transaction
    assert statements == []
    assert (raw.isolation_level, getattr(raw, "autocommit", None)) == configuration
    assert _workspace_snapshot(db) == before
    assert db.workspace_store.get_workspace("pending") is None
    assert raw._publication_control is None
    assert getattr(db._connection_state(), "publication_admission", None) is None
    observer = db.backend.connect()
    try:
        observer.execute("PRAGMA busy_timeout=1")
        assert [dict(row) for row in observer.execute("SELECT * FROM workspaces")] == before
        observer.execute("BEGIN IMMEDIATE")
        observer.rollback()
    finally:
        observer.close()
    raw.execute("SELECT 'trace preserved'")
    assert "SELECT 'trace preserved'" in statements
    raw.set_trace_callback(None)
    callback_count = len(statements)
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")
    assert db.workspace_store.get_workspace("fresh") is not None
    assert len(statements) == callback_count
    assert db.get_connection() is raw


@pytest.mark.parametrize("return_code", [0, 1])
def test_sqlite_progress_handler_rejects_fresh_entry_unchanged(publication_db, return_code):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    configuration = (raw.isolation_level, getattr(raw, "autocommit", None))
    calls = []
    transaction_actions = []

    def progress():
        calls.append(True)
        return return_code

    def policy(action, operation, arg, database, trigger):
        if action == sqlite3.SQLITE_TRANSACTION:
            transaction_actions.append(operation)
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    raw.set_progress_handler(progress, 1)
    with pytest.raises(InputError):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
    assert calls == []
    assert transaction_actions == []
    assert not raw.in_transaction
    assert (raw.isolation_level, getattr(raw, "autocommit", None)) == configuration
    assert raw._publication_control is None
    assert getattr(db._connection_state(), "publication_admission", None) is None
    assert db._connection_state().conn is raw
    observer = db.backend.connect()
    try:
        observer.execute("PRAGMA busy_timeout=1")
        assert [dict(row) for row in observer.execute("SELECT * FROM workspaces")] == before
        observer.execute("BEGIN IMMEDIATE")
        observer.rollback()
    finally:
        observer.close()
    count = len(calls)
    if return_code:
        with pytest.raises(sqlite3.OperationalError) as interruption:
            raw.execute("SELECT 42").fetchone()
        assert interruption.value.sqlite_errorcode == sqlite3.SQLITE_INTERRUPT
    else:
        raw.execute("SELECT 42").fetchone()
    assert len(calls) > count
    raw.set_progress_handler(None, 0)
    count = len(calls)
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")
    assert db.workspace_store.get_workspace("fresh") is not None
    assert len(calls) == count
    assert db.get_connection() is raw


@pytest.mark.parametrize("kind", ["trace", "progress"])
def test_sqlite_callbacks_preserve_borrowed_pending_work(publication_db, kind):
    db = publication_db
    raw = _sqlite(db)
    calls = []

    def progress():
        calls.append(True)
        return 0

    if kind == "trace":
        raw.set_trace_callback(calls.append)
    else:
        raw.set_progress_handler(progress, 1)
    raw.execute("BEGIN IMMEDIATE")
    db.workspace_store.upsert_workspace("pending", "Pending")
    before = _workspace_snapshot(db)
    configuration = (raw.isolation_level, getattr(raw, "autocommit", None))
    with pytest.raises(InputError):
        with db._keyword_publication():
            pytest.fail("borrowed work was admitted")
    assert raw.in_transaction
    assert (raw.isolation_level, getattr(raw, "autocommit", None)) == configuration
    assert _workspace_snapshot(db) == before
    count = len(calls)
    raw.execute("SELECT 42").fetchone()
    assert len(calls) > count
    raw.rollback()
    assert db.workspace_store.get_workspace("pending") is None


def test_sqlite_interrupting_progress_handler_preserves_borrowed_pending_work(publication_db):
    db = publication_db
    raw = _sqlite(db)
    raw.execute("BEGIN IMMEDIATE")
    db.workspace_store.upsert_workspace("pending", "Pending")
    pending = _workspace_snapshot(db)
    configuration = (raw.isolation_level, getattr(raw, "autocommit", None))
    calls = []

    def progress():
        calls.append(True)
        return 1

    raw.set_progress_handler(progress, 1)
    with pytest.raises(InputError):
        with db._keyword_publication():
            pytest.fail("borrowed work was admitted")
    assert calls == []
    assert raw.in_transaction
    assert db._connection_state().conn is raw
    assert (raw.isolation_level, getattr(raw, "autocommit", None)) == configuration
    raw.set_progress_handler(None, 0)
    assert _workspace_snapshot(db) == pending
    raw.rollback()
    assert db.workspace_store.get_workspace("pending") is None


@pytest.mark.parametrize("kind", ["trace", "progress"])
@pytest.mark.parametrize("replacement", ["register", "remove", "replace"])
def test_sqlite_active_callback_changes_are_refused_before_driver_effect(publication_db, kind, replacement):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    calls = []

    def progress():
        calls.append(True)
        return 0

    # An explicitly disabled prior callback leaves an eligible idle connection.
    if replacement == "replace":
        if kind == "trace":
            raw.set_trace_callback(calls.append)
            raw.set_trace_callback(None)
        else:
            raw.set_progress_handler(progress, 0)
    with pytest.raises(CharactersRAGDBError):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            with pytest.raises(PublicationControlError, match="Keyword publication control is not allowed"):
                if kind == "trace":
                    raw.set_trace_callback(None if replacement == "remove" else calls.append)
                else:
                    raw.set_progress_handler(None if replacement == "remove" else progress, 1)
            raw.execute("SELECT 42").fetchone()
            _assert_pending_is_fenced(db, before)
    assert calls == []
    assert _workspace_snapshot(db) == before
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")
    assert db.workspace_store.get_workspace("fresh") is not None
    assert calls == []


@pytest.mark.parametrize("steps", [0, -1])
def test_sqlite_disabled_progress_handler_preserves_native_idle_behavior(publication_db, steps):
    db = publication_db
    raw = _sqlite(db)
    calls = []

    def progress():
        calls.append(True)
        return 0

    raw.set_progress_handler(progress, steps)
    raw.execute("SELECT 42").fetchone()
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("published", "Published")
    assert db.workspace_store.get_workspace("published") is not None
    assert calls == []


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("failure_type", [ValueError, StopIteration], ids=["value-error", "stop-iteration"])
def test_sqlite_batch_atomicity_caught_adaptation_preserves_whole_rows(
    publication_db, monkeypatch, active, failure_type
):
    db = publication_db
    raw = _sqlite(db)
    before = _sqlite_observer_rows(db)
    failure = failure_type("second SQLite batch adaptation failed")
    events = []
    evidence = {}
    batch_error = None
    owner_error = None
    admission = None

    def adapt(value):
        events.append(value)
        if value == 42:
            raise failure
        return value

    with monkeypatch.context() as patch:
        patch.setitem(sqlite3.adapters, (int, sqlite3.PrepareProtocol), adapt)
        sqlite3.register_adapter(int, adapt)
        cursor = raw.cursor()
        try:
            try:
                with db._keyword_publication() if active else db.transaction():
                    admission = db._connection_state().publication_admission if active else None
                    try:
                        cursor.executemany(
                            "UPDATE workspaces SET version=? WHERE id=?", [(41, "existing"), (42, "existing")]
                        )
                    except (ValueError, StopIteration) as caught:
                        batch_error = caught
                    evidence["in_transaction"] = raw.in_transaction
                    evidence["poisoned"] = admission.rollback_only if active else None
                    evidence["later_read"] = raw.execute("SELECT 43").fetchone()[0]
                    evidence["still_poisoned"] = admission.rollback_only if active else None
            except CharactersRAGDBError as caught:
                owner_error = caught
        finally:
            cursor.close()
    after = _sqlite_observer_rows(db)
    assert after == (before if active else [dict(before[0], version=41)]), evidence
    assert events == [41, 42]
    assert batch_error is failure
    assert evidence["in_transaction"]
    assert evidence["later_read"] == 43
    if active:
        assert evidence["poisoned"] and evidence["still_poisoned"]
        assert isinstance(owner_error, CharactersRAGDBError)
        assert admission.native_outcome == "rolled_back"
    else:
        assert owner_error is None
    assert not raw.in_transaction
    assert raw._publication_control is None
    with db._keyword_publication():
        raw.execute("UPDATE workspaces SET name='Fresh' WHERE id='existing'")
    assert _sqlite_observer_rows(db) == [dict(after[0], name="Fresh")]


@pytest.mark.parametrize("none_row", [False, True])
def test_sqlite_batch_atomicity_normal_iterator_exhaustion_commits(publication_db, none_row):
    db = publication_db
    raw = _sqlite(db)
    before = _sqlite_observer_rows(db)
    rows = None
    exhausted = False
    owner_error = None
    cursor = raw.cursor()
    cursor.row_factory = (lambda cursor, values: None) if none_row else sqlite3.Row
    try:
        try:
            with db._keyword_publication():
                admission = db._connection_state().publication_admission
                raw.execute("UPDATE workspaces SET name='Published' WHERE id='existing'")
                cursor.execute("SELECT 41 AS value UNION ALL SELECT 42")
                rows = list(cursor)
                try:
                    next(cursor)
                except StopIteration:
                    exhausted = True
                poisoned = admission.rollback_only
        except CharactersRAGDBError as caught:
            owner_error = caught
    finally:
        cursor.close()
    assert _sqlite_observer_rows(db) == [dict(before[0], name="Published")]
    assert (rows if none_row else [dict(row) for row in rows]) == (
        [None, None] if none_row else [{"value": 41}, {"value": 42}]
    )
    assert exhausted and not poisoned
    assert owner_error is None
    assert admission.native_outcome == "committed"
    assert raw._publication_control is None


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("failure_type", [StopIteration, ValueError], ids=["stop-iteration", "value-error"])
@pytest.mark.parametrize("replace_factory", [False, True])
def test_sqlite_completion_callback_failure_preserves_atomicity(publication_db, active, failure_type, replace_factory):
    db = publication_db
    raw = _sqlite(db)
    before = _sqlite_observer_rows(db)
    failure = failure_type("second row factory failed")
    events = []
    identities = []
    evidence = {}
    callback_error = None
    owner_error = None
    replacement = sqlite3.Row

    def factory(cursor, values):
        events.append(values[0])
        identities.append(cursor.row_factory is factory)
        if values[0] == 42:
            if replace_factory:
                cursor.row_factory = replacement
            raise failure
        return values

    cursor = raw.cursor()
    cursor.row_factory = factory
    try:
        try:
            with db._keyword_publication() if active else db.transaction():
                admission = db._connection_state().publication_admission if active else None
                raw.execute("UPDATE workspaces SET name='Partial' WHERE id='existing'")
                cursor.execute("SELECT 41 UNION ALL SELECT 42")
                evidence["first"] = next(cursor)
                try:
                    next(cursor)
                except (StopIteration, ValueError) as caught:
                    callback_error = caught
                evidence["live"] = raw.in_transaction
                evidence["poisoned"] = admission.rollback_only if active else None
                evidence["factory"] = cursor.row_factory
                evidence["later_read"] = raw.execute("SELECT 43").fetchone()[0]
                evidence["still_poisoned"] = admission.rollback_only if active else None
        except CharactersRAGDBError as caught:
            owner_error = caught
    finally:
        cursor.close()
    after = _sqlite_observer_rows(db)
    assert after == (before if active else [dict(before[0], name="Partial")]), evidence
    assert callback_error is failure
    assert events == [41, 42]
    assert identities == [True, True]
    assert evidence["first"] == (41,)
    assert evidence["factory"] is (replacement if replace_factory else factory)
    assert evidence["live"] and evidence["later_read"] == 43
    if active:
        assert evidence["poisoned"] and evidence["still_poisoned"]
        assert isinstance(owner_error, CharactersRAGDBError)
        assert admission.native_outcome == "rolled_back"
    else:
        assert owner_error is None
    assert not raw.in_transaction
    assert raw._publication_control is None
    with db._keyword_publication():
        raw.execute("UPDATE workspaces SET name='Fresh' WHERE id='existing'")
    assert _sqlite_observer_rows(db) == [dict(after[0], name="Fresh")]


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("kind", ["tuple", "row", "custom", "none", "replace"])
def test_sqlite_completion_preserves_rows_factory_changes_and_eof(publication_db, active, kind):
    db = publication_db
    raw = _sqlite(db)
    before = _sqlite_observer_rows(db)
    objects = [object(), object()]
    identities = []
    exhausted = None
    owner_error = None

    def replacement(cursor, values):
        identities.append(cursor.row_factory is replacement)
        return sqlite3.Row(cursor, values)

    def factory(cursor, values):
        identities.append(cursor.row_factory is factory)
        if kind == "replace":
            cursor.row_factory = replacement
        return None if kind == "none" else objects[values[0] - 41]

    initial = None if kind == "tuple" else sqlite3.Row if kind == "row" else factory
    cursor = raw.cursor()
    cursor.row_factory = initial
    try:
        try:
            with db._keyword_publication() if active else db.transaction():
                admission = db._connection_state().publication_admission if active else None
                raw.execute("UPDATE workspaces SET name='Published' WHERE id='existing'")
                cursor.execute("SELECT 41 AS value UNION ALL SELECT 42")
                rows = list(cursor)
                try:
                    next(cursor)
                except StopIteration as caught:
                    exhausted = caught
                final_factory = cursor.row_factory
                poisoned = admission.rollback_only if active else None
        except CharactersRAGDBError as caught:
            owner_error = caught
    finally:
        cursor.close()
    assert _sqlite_observer_rows(db) == [dict(before[0], name="Published")]
    assert owner_error is None
    assert type(exhausted) is StopIteration and exhausted.args == ()
    assert not poisoned
    assert final_factory is (replacement if kind == "replace" else initial)
    if kind == "tuple":
        assert rows == [(41,), (42,)]
    elif kind == "row":
        assert all(type(row) is sqlite3.Row for row in rows)
        assert [dict(row) for row in rows] == [{"value": 41}, {"value": 42}]
    elif kind == "none":
        assert rows == [None, None]
    elif kind == "replace":
        assert rows[0] is objects[0]
        assert type(rows[1]) is sqlite3.Row and dict(rows[1]) == {"value": 42}
    else:
        assert rows[0] is objects[0] and rows[1] is objects[1]
    assert identities == ([] if kind in {"tuple", "row"} else [True, True])
    assert raw._publication_control is None


def test_sqlite_completion_native_fetch_error_restores_factory(publication_db):
    db = publication_db
    raw = _sqlite(db)
    before = _sqlite_observer_rows(db)
    calls = []

    def factory(cursor, values):
        calls.append(values)
        return values

    cursor = raw.cursor()
    cursor.row_factory = factory
    cursor.close()
    owner_error = None
    native_error = None
    try:
        with db._keyword_publication():
            admission = db._connection_state().publication_admission
            raw.execute("UPDATE workspaces SET name='Partial' WHERE id='existing'")
            try:
                next(cursor)
            except sqlite3.ProgrammingError as caught:
                native_error = caught
            restored = cursor.row_factory is factory
            poisoned = admission.rollback_only
            later = raw.execute("SELECT 43").fetchone()[0]
    except CharactersRAGDBError as caught:
        owner_error = caught
    assert _sqlite_observer_rows(db) == before
    assert type(native_error) is sqlite3.ProgrammingError
    assert isinstance(owner_error, CharactersRAGDBError)
    assert calls == [] and restored and poisoned and later == 43
