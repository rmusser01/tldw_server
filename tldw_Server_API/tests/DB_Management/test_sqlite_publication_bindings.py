"""SQLite keyword-publication binding and callback-ordering regressions."""

import gc
import json
import sqlite3
import subprocess  # nosec B404 - isolate process-wide SQLite state in a test interpreter.
import sys
import textwrap

import pytest
from sqlglot.dialects import Dialect

from tldw_Server_API.app.core.DB_Management.backends.publication_control import PublicationControlError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError, InputError
from tldw_Server_API.tests.DB_Management import test_keyword_publication as publication_tests
from tldw_Server_API.tests.DB_Management.test_publication_connection_controls import (
    _assert_native_rollback_released_writer,
    _assert_pending_is_fenced,
    _sqlite,
)
from tldw_Server_API.tests.DB_Management.test_publication_connection_controls import (
    publication_db as publication_db,
)

_workspace_snapshot = publication_tests._workspace_snapshot


@pytest.mark.parametrize("replace_aliases", [False, True])
def test_sqlite_native_int_adapter_nested_sql_has_no_effect(publication_db, replace_aliases):
    db = publication_db
    _sqlite(db)
    before = _workspace_snapshot(db)
    result = _sqlite_adapter_probe(db, "nested", replace_aliases)
    assert result == {"events": ["adapted", "blocked", "blocked"], "values": []}
    _assert_native_rollback_released_writer(db, before)


@pytest.mark.parametrize("leaf", ["int", "float", "str", "bytes", "NoneType"])
def test_sqlite_harmless_native_int_adapter_preserves_native_value(publication_db, leaf):
    db = publication_db
    _sqlite(db)
    result = _sqlite_adapter_probe(db, "harmless", False, leaf)
    assert result == {"events": ["adapted"], "values": [["transformed"]]}
    assert db.workspace_store.get_workspace("published") is not None


@pytest.mark.parametrize("replace_aliases", [False, True])
def test_sqlite_stage3_malformed_adapter_key_reentry_is_fenced(publication_db, replace_aliases):
    db = publication_db
    _sqlite(db)
    before = _workspace_snapshot(db)
    result = _sqlite_adapter_probe(db, "malformed", replace_aliases)
    assert result["events"]
    assert set(result["events"]) == {"compared", "blocked"}
    assert result["events"].count("blocked") == result["events"].count("compared") * 2
    assert result["values"] == []
    _assert_native_rollback_released_writer(db, before)


def _sqlite_adapter_probe(db, scenario, replace_aliases, leaf="int"):
    return _sqlite_probe(
        """
        import json
        import sqlite3
        import sqlite3.dbapi2 as api
        import sys
        import pytest
        from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
        from tldw_Server_API.app.core.DB_Management.backends.publication_control import PublicationControlError
        from tldw_Server_API.tests.DB_Management.test_publication_connection_controls import (
            _assert_pending_is_fenced, _assert_native_rollback_released_writer,
        )
        from tldw_Server_API.tests.DB_Management.test_keyword_publication import _workspace_snapshot

        path, scenario, replace_aliases, leaf = sys.argv[1:]
        registry = sqlite3.adapters
        if replace_aliases == "True":
            sqlite3.adapters = {}
            api.adapters = {}
        db = CharactersRAGDB(path, client_id="publication-owner")
        raw = db.get_connection()
        raw.execute("CREATE TABLE IF NOT EXISTS stage3_values(value)")
        raw.execute("SELECT ?", (7,)).fetchall()  # Actual cached native statement.
        before = _workspace_snapshot(db)
        events = []

        def nested():
            for sql in (
                "INSERT OR ROLLBACK INTO workspaces(id,name,client_id) VALUES('existing','Duplicate','device')",
                "INSERT INTO workspaces(id,name,client_id) VALUES('late','Late','device')",
            ):
                try:
                    raw.execute(sql)
                except PublicationControlError:
                    events.append("blocked")
                else:
                    raise AssertionError("nested native effect")

        def adapt(value):
            events.append("adapted")
            if scenario == "nested":
                nested()
                return value
            return "transformed"

        class Key:
            def __hash__(self):
                return hash((int, sqlite3.PrepareProtocol))
            def __eq__(self, other):
                events.append("compared")
                nested()
                return False

        value = {"int": 7, "float": 1.5, "str": "text", "bytes": b"blob", "NoneType": None}[leaf]
        if scenario == "harmless":
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("published", "Published")
                intended = _workspace_snapshot(db)
                sqlite3.register_adapter(type(value), adapt)
                raw.execute("INSERT INTO stage3_values VALUES (?)", (value,))
            _assert_native_rollback_released_writer(db, intended)
        else:
            with pytest.raises(CharactersRAGDBError):
                with db._keyword_publication():
                    db.workspace_store.upsert_workspace("pending", "Pending")
                    if scenario == "malformed":
                        sqlite3.register_adapter(int, lambda value: value)
                        del registry[(int, sqlite3.PrepareProtocol)]
                        registry[Key()] = lambda value: value
                    else:
                        sqlite3.register_adapter(int, adapt)
                    with pytest.raises(PublicationControlError):
                        raw.execute("SELECT ?", (7,))
                    assert raw.in_transaction
                    assert db.workspace_store.get_workspace("pending") is not None
                    _assert_pending_is_fenced(db, before)
            _assert_native_rollback_released_writer(db, before)
        observer = db.backend.connect()
        values = [list(row) for row in observer.execute("SELECT * FROM stage3_values")]
        observer.close()
        print(json.dumps({"events": events, "values": values}))
        db.close_all_connections()
        """,
        db.db_path_str,
        scenario,
        str(replace_aliases),
        leaf,
    )


def test_sqlite_postcommit_authorization_finalizer_cannot_rewrite_outcome(publication_db, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha.keyword_publication import _PublicationAdmission

    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    retained = []
    events = []
    windows = []
    intended = []
    finalize = True

    class Decision(int):
        def __del__(self):
            if not finalize:
                return
            control = raw._publication_control
            windows.append((control.commit_authorized, control.native_outcome, raw.in_transaction, control._callbacks))
            events.append("finalized")
            try:
                raw.execute("INSERT INTO workspaces (id, name, client_id) VALUES ('late', 'Late', 'device')")
            except PublicationControlError:
                events.append("blocked")
            else:
                events.append("wrote")

    def policy(action, arg1, arg2, database, trigger):
        if action == sqlite3.SQLITE_TRANSACTION and arg1 == "COMMIT":
            retained.append(Decision(sqlite3.SQLITE_OK))
        return sqlite3.SQLITE_OK

    def record_authorization(control, value):
        control.__dict__["commit_authorized"] = value
        if value:
            # Real GC at the Python decision boundary, before SQLite can COMMIT.
            gc.collect()

    monkeypatch.setattr(
        _PublicationAdmission,
        "commit_authorized",
        property(lambda control: control.__dict__["commit_authorized"], record_authorization),
        raising=False,
    )

    def release_after_authorization(phase, info):
        control = raw._publication_control
        if (
            phase == "start"
            and retained
            and control is not None
            and getattr(control, "commit_authorized", False)
            and control.phase == "settling"
            and not control._callbacks
        ):
            retained.clear()

    raw.set_authorizer(policy)
    gc.callbacks.append(release_after_authorization)
    try:
        with db._keyword_publication():
            control = raw._publication_control
            db.workspace_store.upsert_workspace("published", "Published")
            intended = _workspace_snapshot(db)
        assert events == ["finalized", "blocked"]
        assert windows == [(True, "pending", True, 0)]
        assert control.native_outcome == "committed"
        assert intended != before
        _assert_native_rollback_released_writer(db, intended)
    finally:
        finalize = False
        gc.callbacks.remove(release_after_authorization)
        retained.clear()
        raw.set_authorizer(None)


def _sqlite_probe(source, *arguments):
    """Isolate process-global adapters and warning hooks from other tests."""
    result = subprocess.run(  # nosec B603 - fixed Python probe, test-only argv, no shell.
        [sys.executable, "-c", textwrap.dedent(source), *arguments],
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    return json.loads(result.stdout)


def test_sqlite_conform_rollback_cannot_publish_late_row(publication_db):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    calls = []

    class BoundID:
        def __conform__(self, protocol):
            calls.append("adapted")
            try:
                raw.execute(
                    "INSERT OR ROLLBACK INTO workspaces (id, name, client_id) "
                    "VALUES ('existing', 'Duplicate', 'device')"
                )
            except sqlite3.IntegrityError:
                pass
            return "late"

    with pytest.raises(CharactersRAGDBError):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            with pytest.raises(PublicationControlError):
                raw.execute(
                    "INSERT INTO workspaces (id, name, client_id) VALUES (?, ?, ?)",
                    (BoundID(), "Late", "device"),
                )
            _assert_pending_is_fenced(db, before)
    _assert_native_rollback_released_writer(db, before)
    assert calls == []
    with db._keyword_publication():
        db.workspace_store.upsert_workspace("fresh", "Fresh")
    assert db.workspace_store.get_workspace("fresh") is not None


def test_sqlite_authorizer_result_finalizer_cannot_publish_late_row(publication_db):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    events = []
    armed = False

    class Decision(int):
        def __del__(self):
            events.append("finalized")
            try:
                raw.execute(
                    "INSERT OR ROLLBACK INTO workspaces (id, name, client_id) "
                    "VALUES ('existing', 'Duplicate', 'device')"
                )
            except sqlite3.IntegrityError:
                events.append("native-rollback")
            except PublicationControlError:
                events.append("blocked")

    def policy(action, table, column, database, trigger):
        nonlocal armed
        if armed and action == sqlite3.SQLITE_INSERT and table == "workspaces":
            armed = False
            return Decision(sqlite3.SQLITE_OK)
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    try:
        with pytest.raises(CharactersRAGDBError):
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("pending", "Pending")
                armed = True
                with pytest.raises(PublicationControlError):
                    raw.execute("INSERT INTO workspaces (id, name, client_id) VALUES ('late', 'Late', 'device')")
        _assert_native_rollback_released_writer(db, before)
        assert events == ["finalized", "blocked"]
    finally:
        raw.set_authorizer(None)
    assert _workspace_snapshot(db) == before


def test_sqlite_authorizer_commit_result_finalizer_cannot_settle_owner(publication_db):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    events = []
    armed = False

    class Decision(int):
        def __del__(self):
            events.append("finalized")
            try:
                raw.execute("COMMIT")
            except PublicationControlError:
                events.append("blocked")
            except sqlite3.Error:
                events.append("driver-error")

    def policy(action, arg1, arg2, database, trigger):
        nonlocal armed
        if armed and action == sqlite3.SQLITE_TRANSACTION and arg1 == "COMMIT":
            armed = False
            return Decision(sqlite3.SQLITE_OK)
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    try:
        with pytest.raises(CharactersRAGDBError):
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("pending", "Pending")
                armed = True
        _assert_native_rollback_released_writer(db, before)
        assert events == ["finalized", "blocked"]
    finally:
        raw.set_authorizer(None)
    assert _workspace_snapshot(db) == before


def test_sqlite_deferred_authorizer_finalizer_cannot_borrow_rollback_permit(publication_db):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    retained = []
    events = []
    armed = False
    finalize = True
    thresholds = gc.get_threshold()
    enabled = gc.isenabled()

    class Decision(int):
        def __del__(self):
            if not finalize:
                return
            events.append("finalized")
            try:
                raw.execute(
                    "INSERT OR ROLLBACK INTO workspaces (id, name, client_id) "
                    "VALUES ('existing', 'Duplicate', 'device')"
                )
            except sqlite3.IntegrityError:
                events.append("native-rollback")
            except PublicationControlError:
                events.append("blocked")
            try:
                raw.execute("INSERT INTO workspaces (id, name, client_id) VALUES ('late', 'Late', 'device')")
            except (PublicationControlError, sqlite3.Error):
                events.append("write-refused")

    def policy(action, table, column, database, trigger):
        nonlocal armed
        if armed and action == sqlite3.SQLITE_INSERT and table == "workspaces":
            armed = False
            # Model strict result consumption: the wrapper denies, but a caller
            # still owns the non-exact result and controls its eventual lifetime.
            retained.append(Decision(sqlite3.SQLITE_OK))
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def release_during_cleanup(phase, info):
        control = raw._publication_control
        if (
            phase == "start"
            and retained
            and control is not None
            and control._owner_operation is not None
            and control._owner_operation[0] == "rollback"
            and not control._callbacks
        ):
            retained.clear()

    raw.set_authorizer(policy)
    gc.callbacks.append(release_during_cleanup)
    try:
        with pytest.raises((RuntimeError, CharactersRAGDBError)):
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("pending", "Pending")
                armed = True
                with pytest.raises(sqlite3.DatabaseError):
                    raw.execute("INSERT INTO workspaces (id, name, client_id) VALUES ('refused', 'Refused', 'device')")
                gc.enable()
                gc.set_threshold(1, thresholds[1], thresholds[2])
                raise RuntimeError("force owner rollback")
        assert "finalized" in events
        _assert_native_rollback_released_writer(db, before)
    finally:
        finalize = False
        gc.callbacks.remove(release_during_cleanup)
        gc.set_threshold(*thresholds)
        if not enabled:
            gc.disable()
        retained.clear()
        raw.set_authorizer(None)


def test_sqlite_pending_window_reset_cannot_publish_late_row(publication_db):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    events = []
    armed = False

    class Window:
        def step(self):
            pass

        def inverse(self):
            pass

        def value(self):
            return 1

        def finalize(self):
            events.append("finalized")
            if armed:
                try:
                    raw.execute(
                        "INSERT OR ROLLBACK INTO workspaces (id, name, client_id) "
                        "VALUES ('existing', 'Duplicate', 'device')"
                    )
                except sqlite3.IntegrityError:
                    events.append("native-rollback")
            return 1

    raw.create_window_function("publication_window", 0, Window)
    retained = raw.cursor()
    insert = "INSERT INTO workspaces (id, name, client_id) VALUES (?, ?, ?)"
    entered = False
    try:
        with pytest.raises((InputError, CharactersRAGDBError)):
            with db._keyword_publication():
                entered = True
                db.workspace_store.upsert_workspace("pending", "Pending")
                retained.execute(insert, ("cached", "Cached", "device"))
                retained.execute(
                    "SELECT publication_window() OVER () FROM (SELECT 1 UNION ALL SELECT 2 UNION ALL SELECT 3)"
                )
                assert retained.fetchone() is not None
                assert events == []
                armed = True
                with pytest.raises(PublicationControlError):
                    retained.execute(insert, ("late", "Late", "device"))
        _assert_native_rollback_released_writer(db, before)
    finally:
        armed = False
        retained.close()
        raw.create_window_function("publication_window", 0, None)
    assert not entered
    assert events == []


def test_sqlite_retained_cursor_without_callback_reuses_parameterized_write(publication_db):
    db = publication_db
    raw = _sqlite(db)
    retained = raw.cursor()
    try:
        with db._keyword_publication():
            retained.execute("SELECT 1 UNION ALL SELECT 2")
            assert retained.fetchone()[0] == 1
            retained.execute(
                "INSERT INTO workspaces (id, name, client_id) VALUES (?, ?, ?)",
                ("ordinary", "Ordinary", "device"),
            )
    finally:
        retained.close()
    assert db.workspace_store.get_workspace("ordinary") is not None


@pytest.mark.parametrize("target", ["connection", "cursor", "batch"])
@pytest.mark.parametrize(
    "kind",
    [
        "object",
        "sequence",
        "mapping",
        "tuple",
        "list",
        "dict",
        "key",
        "bool",
        "int",
        "float",
        "str",
        "bytes",
        "bytearray",
        "memoryview",
        "sql",
        "lazy-row",
    ],
)
def test_sqlite_stage3_unsafe_inputs_refuse_without_custom_access(publication_db, target, kind):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    events = []

    class Hooks:
        def __conform__(self, protocol):
            events.append("conform")
            return 7

        def __len__(self):
            events.append("length")
            return 1

        def __getitem__(self, key):
            events.append("item")
            return 7

        def __iter__(self):
            events.append("iter")
            return iter((7,))

        def __str__(self):
            events.append("str")
            return "SELECT ?"

        def __hash__(self):
            events.append("hash")
            return hash("name")

        def __eq__(self, other):
            events.append("eq")
            return False

    def lazy():
        events.append("lazy")
        yield 7

    raw.execute("CREATE TABLE stage3_values(value)")
    sql = "INSERT INTO stage3_values VALUES (?)"
    if kind == "sequence":
        parameters = Hooks()
    elif kind == "mapping":
        parameters = type("Mapping", (Hooks, dict), {})({"name": 7})
        sql = "INSERT INTO stage3_values VALUES (:name)"
    elif kind in {"tuple", "list", "dict"}:
        base = {"tuple": tuple, "list": list, "dict": dict}[kind]
        parameters = type("Container", (Hooks, base), {})({"name": 7} if kind == "dict" else (7,))
        if kind == "dict":
            sql = "INSERT INTO stage3_values VALUES (:name)"
    elif kind == "key":
        sql, parameters = "INSERT INTO stage3_values VALUES (:name)", {Hooks(): 7}
    elif kind in {"int", "float", "str", "bytes"}:
        base, value = {"int": (int, 7), "float": (float, 1.5), "str": (str, "text"), "bytes": (bytes, b"blob")}[kind]
        parameters = (type("Leaf", (Hooks, base), {})(value),)
    elif kind == "sql":
        sql, parameters = type("SQL", (Hooks, str), {})("INSERT INTO stage3_values VALUES (?)"), (7,)
    elif kind == "lazy-row":
        parameters = lazy()
    else:
        parameters = (
            {"object": Hooks(), "bool": True, "bytearray": bytearray(b"blob"), "memoryview": memoryview(b"blob")}[kind],
        )
    events.clear()
    cursor = raw.cursor()
    with pytest.raises(CharactersRAGDBError):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            with pytest.raises(PublicationControlError):
                if target == "batch":
                    raw.executemany(sql, [parameters])
                else:
                    (raw if target == "connection" else cursor).execute(sql, parameters)
            assert events == []
            assert raw.execute("SELECT * FROM stage3_values").fetchall() == []
            assert raw.in_transaction
            assert db.workspace_store.get_workspace("pending") is not None
            _assert_pending_is_fenced(db, before)
    _assert_native_rollback_released_writer(db, before)
    cursor.close()


@pytest.mark.parametrize("target", ["connection", "cursor"])
@pytest.mark.parametrize("kind", ["bad-last", "lazy", "subclass", "custom"])
def test_sqlite_stage3_whole_batch_validation_precedes_first_row(publication_db, target, kind):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    events = []

    def lazy():
        events.append("iterated")
        yield ("one", "One", "device")

    class Batch(list):
        def __iter__(self):
            events.append("iterated")
            return super().__iter__()

    batches = {
        "bad-last": [("one", "One", "device"), ("two", True, "device")],
        "lazy": lazy(),
        "subclass": Batch([("one", "One", "device")]),
        "custom": object(),
    }
    cursor = raw.cursor()
    prepared = []

    def policy(action, table, *args):
        if action == sqlite3.SQLITE_INSERT and table == "workspaces":
            prepared.append(table)
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    with pytest.raises(CharactersRAGDBError):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            # Preserve a real preparation observer; registration is inactive-only.
            prepared.clear()
            with pytest.raises(PublicationControlError):
                (raw if target == "connection" else cursor).executemany(
                    "INSERT INTO workspaces (id, name, client_id) VALUES (?, ?, ?)", batches[kind]
                )
            assert events == []
            assert prepared == []
            assert [tuple(row) for row in raw.execute("SELECT id FROM workspaces ORDER BY id")] == [
                ("existing",),
                ("pending",),
            ]
            _assert_pending_is_fenced(db, before)
    _assert_native_rollback_released_writer(db, before)
    cursor.close()
    raw.set_authorizer(None)


@pytest.mark.parametrize("container", ["list", "dict", "batch-list", "batch-dict"])
def test_sqlite_stage3_owned_snapshots_survive_caller_mutation(publication_db, container):
    db = publication_db
    raw = _sqlite(db)
    parameters = (
        ["snapshot", "Original", "device"]
        if "dict" not in container
        else {"id": "snapshot", "name": "Original", "client": "device"}
    )
    batch = [
        parameters,
        ["second", "Second", "device"]
        if "dict" not in container
        else {"id": "second", "name": "Second", "client": "device"},
    ]
    events = []

    def policy(action, table, *args):
        if action == sqlite3.SQLITE_INSERT and table == "workspaces" and not events:
            events.append("mutated")
            if "dict" in container:
                parameters["name"] = "Changed"
                batch[1]["name"] = "Changed second"
            else:
                parameters[1] = "Changed"
                batch[1][1] = "Changed second"
            batch.clear()
        return sqlite3.SQLITE_OK

    raw.set_authorizer(policy)
    try:
        with db._keyword_publication():
            sql = (
                "INSERT INTO workspaces(id,name,client_id) VALUES(:id,:name,:client)"
                if "dict" in container
                else "INSERT INTO workspaces(id,name,client_id) VALUES(?,?,?)"
            )
            if container.startswith("batch"):
                raw.executemany(sql, batch)
                assert db.workspace_store.get_workspace("second")["name"] == "Second"
            else:
                raw.execute(sql, parameters)
            assert db.workspace_store.get_workspace("snapshot")["name"] == "Original"
            intended = _workspace_snapshot(db)
        assert events == ["mutated"]
        observer = db.backend.connect()
        try:
            assert [dict(row) for row in observer.execute("SELECT * FROM workspaces ORDER BY id")] == sorted(
                intended, key=lambda row: row["id"]
            )
            observer.execute("BEGIN IMMEDIATE")
            assert observer.in_transaction
            observer.rollback()
        finally:
            observer.close()
    finally:
        raw.set_authorizer(None)


@pytest.mark.parametrize("target", ["connection", "cursor", "batch-connection", "batch-cursor"])
@pytest.mark.parametrize("raising_equality", [False, True])
def test_sqlite_stage3_sparse_mapping_refuses_without_key_equality(publication_db, target, raising_equality):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    events = []
    armed = False

    class Key:
        def __hash__(self):
            return 0

        def __eq__(self, other):
            events.append("compared")
            if armed and raising_equality:
                raise RuntimeError("unsafe key equality")
            return False

    # Deletions force CPython dict.copy() to reinsert the colliding unsafe keys.
    parameters = dict.fromkeys(range(64), 7)
    parameters[Key()] = 7
    parameters[Key()] = 8
    for key in range(64):
        del parameters[key]
    assert len(parameters) == 2
    events.clear()
    armed = True
    prepared = []
    observing = False

    def policy(action, *args):
        if observing:
            prepared.append(action)
        return sqlite3.SQLITE_OK

    cursor = raw.cursor()
    raw.set_authorizer(policy)
    try:
        with pytest.raises(CharactersRAGDBError):
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("pending", "Pending")
                observing = True
                try:
                    with pytest.raises(PublicationControlError):
                        handle = cursor if target.endswith("cursor") else raw
                        sql = "INSERT INTO workspaces(id,name,client_id) VALUES(:name,'Late','device')"
                        if target.startswith("batch"):
                            handle.executemany(sql, [{"name": "first"}, parameters])
                        else:
                            handle.execute(sql, parameters)
                finally:
                    observing = False
                assert events == []
                assert prepared == []
                assert raw.in_transaction
                assert db.workspace_store.get_workspace("pending") is not None
                assert db.workspace_store.get_workspace("first") is None
                db.workspace_store.upsert_workspace("after-refusal", "Still rollback-only")
                _assert_pending_is_fenced(db, before)
        _assert_native_rollback_released_writer(db, before)
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("fresh", "Fresh")
            intended = _workspace_snapshot(db)
        _assert_native_rollback_released_writer(db, intended)
    finally:
        raw.set_authorizer(None)
        cursor.close()


@pytest.mark.parametrize(
    "command,target",
    [
        (command, target)
        for command in ["REPLACE", "EXPLAIN REPLACE", "EXPLAIN SELECT", "EXPLAIN QUERY PLAN SELECT"]
        for target in ["connection", "cursor"]
    ]
    + [("REPLACE", "batch-connection"), ("REPLACE", "batch-cursor")],
)
@pytest.mark.parametrize("style", ["colon", "at", "dollar", "ambiguous-sequence", "ambiguous-mapping"])
def test_sqlite_stage3_command_bindings_refuse_before_preparation(publication_db, command, target, style):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    marker = {"colon": ":name", "at": "@name", "dollar": "$name"}.get(style, "$a::b(c)")
    parameters = {"a::b(c)": "late"} if style == "ambiguous-mapping" else ("late",)
    sql = (
        f"{command} INTO workspaces(id,name,client_id) VALUES({marker},'Late','device')"
        if command.endswith("REPLACE")
        else f"{command} {marker}"
    )
    prepared = []
    observing = False

    def policy(action, *args):
        if observing:
            prepared.append(action)
        return sqlite3.SQLITE_OK

    cursor = raw.cursor()
    raw.set_authorizer(policy)
    try:
        with pytest.raises(CharactersRAGDBError):
            with db._keyword_publication():
                db.workspace_store.upsert_workspace("pending", "Pending")
                observing = True
                try:
                    with pytest.raises(PublicationControlError):
                        handle = cursor if target.endswith("cursor") else raw
                        if target.startswith("batch"):
                            handle.executemany(sql, [parameters, parameters])
                        else:
                            handle.execute(sql, parameters)
                finally:
                    observing = False
                assert prepared == []
                assert raw.in_transaction
                assert db.workspace_store.get_workspace("pending") is not None
                assert db.workspace_store.get_workspace("late") is None
                db.workspace_store.upsert_workspace("after-refusal", "Still rollback-only")
                _assert_pending_is_fenced(db, before)
        _assert_native_rollback_released_writer(db, before)
    finally:
        raw.set_authorizer(None)
        cursor.close()


@pytest.mark.parametrize("command", ["REPLACE", "EXPLAIN REPLACE", "EXPLAIN SELECT", "EXPLAIN QUERY PLAN SELECT"])
@pytest.mark.parametrize("style", ["qmark", "indexed", "colon", "at", "dollar", "quoted"])
def test_sqlite_stage3_valid_command_bindings_keep_native_behavior(publication_db, command, style):
    db = publication_db
    raw = _sqlite(db)
    table = '"stage3_commands ? :p @p $p"'
    raw.execute(f"CREATE TABLE {table}(value)")
    expression, parameters, value = {
        "qmark": ("?", (7,), 7),
        "indexed": ("?1", (7,), 7),
        "colon": (":name", {"name": 7}, 7),
        "at": ("@name", {"name": 7}, 7),
        "dollar": ("$name", {"name": 7}, 7),
        "quoted": ("'it''s :p @p $p' || ?", (" value",), "it's :p @p $p value"),
    }[style]
    sql = (
        f"{command} INTO {table} VALUES({expression})"
        if command.endswith("REPLACE")
        else f'{command} {expression} AS "? :p @p $p"'
    ) + " /* ? :p @p $p */ -- ? :p @p $p\n"
    native = sqlite3.connect(db.db_path_str)
    try:
        expected = native.execute(sql, parameters).fetchall()
        native.rollback()
        assert native.execute('SELECT * FROM "stage3_commands ? :p @p $p"').fetchall() == []
        with db._keyword_publication():
            assert [tuple(row) for row in raw.execute(sql, parameters)] == expected
        assert native.execute('SELECT * FROM "stage3_commands ? :p @p $p"').fetchall() == (
            [(value,)] if command == "REPLACE" else []
        )
        native.execute("BEGIN IMMEDIATE")
        native.rollback()
    finally:
        native.close()


@pytest.mark.parametrize("target", ["connection", "cursor"])
@pytest.mark.parametrize("command", ["", "EXPLAIN ", "EXPLAIN QUERY PLAN "])
@pytest.mark.parametrize(
    "query",
    [
        "SELECT replace ':name' FROM (SELECT 7 AS replace)",
        "SELECT replace '@name' FROM (SELECT 7 AS replace)",
        "SELECT replace '$name' FROM (SELECT 7 AS replace)",
        "SELECT replace '$a::b(c)' FROM (SELECT 7 AS replace)",
        "SELECT replace '?1' FROM (SELECT 7 AS replace)",
        "SELECT replace '? :name @name $name' FROM (SELECT 7 AS replace)",
        "SELECT replace 'it''s :name @name $name' FROM (SELECT 7 AS replace)",
    ],
)
def test_sqlite_stage3_round2_replace_literal_alias_keeps_native_rows(publication_db, target, command, query):
    db = publication_db
    raw = _sqlite(db)
    sql = command + query
    native = sqlite3.connect(db.db_path_str)
    cursor = raw.cursor()
    try:
        expected = native.execute(sql).fetchall()
        if not command:
            assert expected == [(7,)]
        with db._keyword_publication():
            handle = raw if target == "connection" else cursor
            assert [tuple(row) for row in handle.execute(sql)] == expected
            db.workspace_store.upsert_workspace("published", "Published")
            intended = _workspace_snapshot(db)
        _assert_native_rollback_released_writer(db, intended)
    finally:
        cursor.close()
        native.close()


@pytest.mark.parametrize("target", ["connection", "cursor"])
@pytest.mark.parametrize("command", ["REPLACE", "EXPLAIN REPLACE", "EXPLAIN VACUUM"])
@pytest.mark.parametrize(
    "marker,parameters,supported",
    [
        ("?", (7,), True),
        ("?1", (7,), True),
        (":name", {"name": 7}, True),
        (":name", (7,), False),
        ("$a::b(c)", (7,), False),
        ("$a::b(c)", {"a::b(c)": 7}, False),
    ],
)
def test_sqlite_stage3_round2_quoted_commands_preserve_binding_contract(
    publication_db, target, command, marker, parameters, supported
):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    raw.execute('CREATE TABLE "round2 quoted table :p @p $p"(value)')
    # EXPLAIN compiles the quote-leading VACUUM tail without executing VACUUM.
    sql = (
        f"EXPLAIN VACUUM 'main' INTO {marker}"
        if command == "EXPLAIN VACUUM"
        else f"{command} INTO 'round2 quoted table :p @p $p' VALUES({marker})"
    ) + " /* ? :p @p $p */ -- ? :p @p $p\n"
    prepared = []
    observing = False

    def policy(action, *args):
        if observing:
            prepared.append(action)
        return sqlite3.SQLITE_OK

    native = sqlite3.connect(db.db_path_str)
    cursor = raw.cursor()
    raw.set_authorizer(policy)
    try:
        handle = raw if target == "connection" else cursor
        if supported:
            expected = native.execute(sql, parameters).fetchall()
            native.rollback()
            with db._keyword_publication():
                assert [tuple(row) for row in handle.execute(sql, parameters)] == expected
                db.workspace_store.upsert_workspace("published", "Published")
                intended = _workspace_snapshot(db)
            _assert_native_rollback_released_writer(db, intended)
        else:
            with pytest.raises(CharactersRAGDBError):
                with db._keyword_publication():
                    db.workspace_store.upsert_workspace("pending", "Pending")
                    observing = True
                    try:
                        with pytest.raises(PublicationControlError):
                            handle.execute(sql, parameters)
                    finally:
                        observing = False
                    assert prepared == []
                    assert raw.in_transaction
                    assert db.workspace_store.get_workspace("pending") is not None
                    db.workspace_store.upsert_workspace("after-refusal", "Still rollback-only")
                    _assert_pending_is_fenced(db, before)
            _assert_native_rollback_released_writer(db, before)
        assert native.execute('SELECT * FROM "round2 quoted table :p @p $p"').fetchall() == (
            [(7,)] if supported and command == "REPLACE" else []
        )
    finally:
        raw.set_authorizer(None)
        cursor.close()
        native.close()


@pytest.mark.parametrize("target", ["connection", "cursor"])
@pytest.mark.parametrize(
    "sql,parameters,rows",
    [
        ("SELECT 7 -- comment\r :name", None, [(7,)]),
        ("SELECT 'cr\r:name @name $a::b(c)'", None, [("cr\r:name @name $a::b(c)",)]),
        ("SELECT replace 'cr\r:name' FROM (SELECT 7 AS replace)", None, [(7,)]),
        ('SELECT "cr\r:name" FROM (SELECT 7 AS "cr\r:name")', None, [(7,)]),
        ("SELECT `cr\r:name` FROM (SELECT 7 AS `cr\r:name`)", None, [(7,)]),
        ("SELECT\r7", None, [(7,)]),
        ("SELECT\r?", (7,), [(7,)]),
    ],
)
def test_sqlite_stage3_round3_cr_text_keeps_native_rows(publication_db, target, sql, parameters, rows):
    import warnings

    db = publication_db
    raw = _sqlite(db)
    native = sqlite3.connect(db.db_path_str)
    cursor = raw.cursor()
    try:
        with warnings.catch_warnings(record=True) as native_warnings:
            result = native.execute(sql) if parameters is None else native.execute(sql, parameters)
            expected = result.fetchall()
            description = result.description
        assert native_warnings == []
        assert expected == rows
        with db._keyword_publication():
            handle = raw if target == "connection" else cursor
            with warnings.catch_warnings(record=True) as covered_warnings:
                result = handle.execute(sql) if parameters is None else handle.execute(sql, parameters)
                assert [tuple(row) for row in result.fetchall()] == expected
            assert covered_warnings == []
            assert result.description == description
            db.workspace_store.upsert_workspace("published", "Published")
            intended = _workspace_snapshot(db)
        _assert_native_rollback_released_writer(db, intended)
    finally:
        cursor.close()
        native.close()


@pytest.mark.parametrize("target", ["connection", "cursor"])
@pytest.mark.parametrize(
    "sql,writes",
    [
        ("SELECT 7 -- comment\r :name @name $a::b(c)", False),
        ("EXPLAIN SELECT 7 -- comment\r :name @name $a::b(c)", False),
        ("REPLACE INTO round3_comments(value) VALUES(7) -- comment\r :name @name $a::b(c)", True),
        ("EXPLAIN REPLACE INTO round3_comments(value) VALUES(7) -- comment\r :name @name $a::b(c)", False),
    ],
)
def test_sqlite_stage3_round3_cr_command_comment_keeps_native_behavior(publication_db, target, sql, writes):
    import warnings

    db = publication_db
    raw = _sqlite(db)
    raw.execute("CREATE TABLE round3_comments(value)")
    native = sqlite3.connect(db.db_path_str)
    cursor = raw.cursor()
    try:
        with warnings.catch_warnings(record=True) as native_warnings:
            expected = native.execute(sql).fetchall()
        assert native_warnings == []
        native.rollback()
        assert native.execute("SELECT * FROM round3_comments").fetchall() == []
        with db._keyword_publication():
            handle = raw if target == "connection" else cursor
            with warnings.catch_warnings(record=True) as covered_warnings:
                assert [tuple(row) for row in handle.execute(sql)] == expected
            assert covered_warnings == []
            db.workspace_store.upsert_workspace("published", "Published")
            intended = _workspace_snapshot(db)
        _assert_native_rollback_released_writer(db, intended)
        assert native.execute("SELECT * FROM round3_comments").fetchall() == ([(7,)] if writes else [])
    finally:
        cursor.close()
        native.close()


@pytest.mark.parametrize("target", ["connection", "cursor"])
@pytest.mark.parametrize("boundary", ["\n", "\r\n"], ids=["LF", "CRLF"])
@pytest.mark.parametrize("supported", [True, False], ids=["mapping", "sequence"])
@pytest.mark.parametrize(
    "head,tail,writes",
    [
        ("SELECT -- comment", " :name", False),
        ("EXPLAIN SELECT -- comment", " :name", False),
        ("REPLACE INTO round3_comments(value) VALUES(-- comment", " :name)", True),
        ("EXPLAIN REPLACE INTO round3_comments(value) VALUES(-- comment", " :name)", False),
    ],
)
def test_sqlite_stage3_round3_lf_comment_preserves_named_contract(
    publication_db, target, boundary, supported, head, tail, writes
):
    import warnings

    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    raw.execute("CREATE TABLE round3_comments(value)")
    sql = head + boundary + tail
    parameters = {"name": 7} if supported else (7,)
    prepared = []
    observing = False

    def policy(action, *args):
        if observing:
            prepared.append(action)
        return sqlite3.SQLITE_OK

    native = sqlite3.connect(db.db_path_str)
    cursor = raw.cursor()
    raw.set_authorizer(policy)
    try:
        handle = raw if target == "connection" else cursor
        if supported:
            with warnings.catch_warnings(record=True) as native_warnings:
                expected = native.execute(sql, parameters).fetchall()
            assert native_warnings == []
            native.rollback()
            with db._keyword_publication():
                with warnings.catch_warnings(record=True) as covered_warnings:
                    assert [tuple(row) for row in handle.execute(sql, parameters)] == expected
                assert covered_warnings == []
                db.workspace_store.upsert_workspace("published", "Published")
                intended = _workspace_snapshot(db)
            _assert_native_rollback_released_writer(db, intended)
        else:
            with pytest.raises(CharactersRAGDBError):
                with db._keyword_publication():
                    db.workspace_store.upsert_workspace("pending", "Pending")
                    observing = True
                    try:
                        with warnings.catch_warnings(record=True) as covered_warnings:
                            with pytest.raises(PublicationControlError):
                                handle.execute(sql, parameters)
                    finally:
                        observing = False
                    assert covered_warnings == []
                    assert prepared == []
                    assert raw.in_transaction
                    assert db.workspace_store.get_workspace("pending") is not None
                    db.workspace_store.upsert_workspace("after-refusal", "Still rollback-only")
                    _assert_pending_is_fenced(db, before)
            _assert_native_rollback_released_writer(db, before)
        assert native.execute("SELECT * FROM round3_comments").fetchall() == ([(7,)] if supported and writes else [])
    finally:
        raw.set_authorizer(None)
        cursor.close()
        native.close()


@pytest.mark.parametrize("sql", ["SELECT :name", "SELECT @name", "SELECT $name", "SELECT $a::b(c)"])
def test_sqlite_stage3_named_sequence_refuses_before_warning(publication_db, monkeypatch, sql):
    import warnings

    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    events = []
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", lambda *args, **kwargs: events.append("warning"))
        with pytest.raises(CharactersRAGDBError):
            with db._keyword_publication():
                with pytest.raises(PublicationControlError):
                    raw.execute(sql, (7,))
                assert events == []
        _assert_native_rollback_released_writer(db, before)
    assert _workspace_snapshot(db) == before


@pytest.mark.parametrize(
    "sql,parameters,expected",
    [
        ("SELECT ?1, ?", (7, 8), (7, 8)),
        ("SELECT :name", {"name": 7}, (7,)),
        ("SELECT @name", {"name": 7}, (7,)),
        ("SELECT $name", {"name": 7}, (7,)),
        ("SELECT '? :p @p $p', ? /* ? :p @p $p */ -- ? :p @p $p\n", (7,), ("? :p @p $p", 7)),
        ('SELECT 1 AS "? :p @p $p"', (), (1,)),
        ("SELECT 1 AS [? :p @p $p]", (), (1,)),
        ("SELECT 1 AS `? :p @p $p`", (), (1,)),
        ("SELECT 'it''s ? :p @p $p'", (), ("it's ? :p @p $p",)),
        ("SELECT ?, ?, ?, ?, ?", [None, 7, 1.5, "text", b"blob"], (None, 7, 1.5, "text", b"blob")),
    ],
)
def test_sqlite_stage3_safe_binding_styles_keep_native_values(publication_db, sql, parameters, expected):
    raw = _sqlite(publication_db)
    with publication_db._keyword_publication():
        assert tuple(raw.execute(sql, parameters).fetchone()) == expected


def test_sqlite_stage3_ambiguous_named_mapping_refuses_before_preparation(publication_db):
    raw = _sqlite(publication_db)
    before = _workspace_snapshot(publication_db)
    with pytest.raises(CharactersRAGDBError):
        with publication_db._keyword_publication():
            with pytest.raises(PublicationControlError):
                raw.execute("SELECT $a::b(c)", {"a::b(c)": 7})
    _assert_native_rollback_released_writer(publication_db, before)


def test_sqlite_stage3_native_overflow_is_not_publication_refusal(publication_db):
    db = publication_db
    raw = _sqlite(db)
    before = _workspace_snapshot(db)
    with pytest.raises(CharactersRAGDBError):
        with db._keyword_publication():
            db.workspace_store.upsert_workspace("pending", "Pending")
            with pytest.raises(OverflowError) as caught:
                raw.execute("SELECT ?", (1 << 100,))
            refusal = db._connection_state().publication_admission.control_violation
            db.workspace_store.upsert_workspace("published", "Published")
            intended = _workspace_snapshot(db)
    _assert_native_rollback_released_writer(db, before)
    assert type(caught.value) is OverflowError and not refusal
    assert any(row["id"] == "published" for row in intended)


def test_sqlite_native_values_use_the_original_adapter_registry():
    result = _sqlite_probe("""
        import _sqlite3
        import json
        import sqlite3
        import sqlite3.dbapi2 as api

        registry = sqlite3.adapters
        aliases_match = registry is api.adapters is _sqlite3.adapters
        values = (None, 1, 1.5, "text", b"blob")
        calls = []
        for value in values:
            def adapt(item, name=type(value).__name__):
                calls.append(name)
                return name
            sqlite3.register_adapter(type(value), adapt)
        conn = sqlite3.connect(":memory:")
        sql = "SELECT ?, ?, ?, ?, ?"
        first = conn.execute(sql, values).fetchone()
        sqlite3.adapters = {}
        api.adapters = {}
        calls.clear()
        second = conn.execute(sql, values).fetchone()
        print(json.dumps({
            "aliases_match": aliases_match,
            "native_alias_retained": _sqlite3.adapters is registry,
            "public_aliases_replaced": sqlite3.adapters is not registry and api.adapters is not registry,
            "first": first, "second": second, "calls": calls,
        }))
        conn.close()
    """)
    names = ["NoneType", "int", "float", "str", "bytes"]
    assert result == {
        "aliases_match": True,
        "native_alias_retained": True,
        "public_aliases_replaced": True,
        "first": names,
        "second": names,
        "calls": names,
    }


def test_sqlite_adapter_lookup_can_call_noncanonical_registry_keys():
    result = _sqlite_probe("""
        import json
        import sqlite3

        calls = []
        class Key:
            def __hash__(self):
                return hash((int, sqlite3.PrepareProtocol))
            def __eq__(self, other):
                calls.append("compared")
                return False

        sqlite3.register_adapter(int, lambda value: value)
        del sqlite3.adapters[(int, sqlite3.PrepareProtocol)]
        sqlite3.adapters[Key()] = lambda value: value
        calls.clear()
        conn = sqlite3.connect(":memory:")
        value = conn.execute("SELECT ?", (1,)).fetchone()[0]
        print(json.dumps({"value": value, "calls": calls}))
        conn.close()
    """)
    assert result["value"] == 1
    assert result["calls"] and set(result["calls"]) == {"compared"}


def test_sqlite_custom_parameter_access_follows_native_preparation():
    result = _sqlite_probe("""
        import json
        import sqlite3

        events = []
        class Sequence:
            def __len__(self):
                events.append("length")
                return 1
            def __getitem__(self, index):
                events.append("item")
                return 1

        class Mapping(dict):
            def __getitem__(self, key):
                events.append("key")
                return super().__getitem__(key)

        def authorize(action, *args):
            if action == sqlite3.SQLITE_SELECT:
                events.append("prepared")
            return sqlite3.SQLITE_OK

        conn = sqlite3.connect(":memory:")
        conn.set_authorizer(authorize)
        conn.execute("SELECT ?", Sequence()).fetchone()
        positional = events[:]
        events.clear()
        conn.execute("SELECT :name", Mapping(name=1)).fetchone()
        print(json.dumps({"positional": positional, "named": events}))
        conn.close()
    """)
    assert result == {
        "positional": ["prepared", "length", "item"],
        "named": ["prepared", "key"],
    }


def test_sqlite_named_sequence_native_warning_contract():
    result = _sqlite_probe("""
        import json
        import sqlite3
        import warnings

        calls = []
        warnings.simplefilter("always")
        warnings.showwarning = lambda *args, **kwargs: calls.append(args[1].__name__)
        conn = sqlite3.connect(":memory:")
        for sql in ("SELECT :name", "SELECT @name", "SELECT $name"):
            assert conn.execute(sql, (1,)).fetchone() == (1,)
        print(json.dumps(calls))
        conn.close()
    """)
    assert result == (["DeprecationWarning"] * 3 if sys.version_info >= (3, 12) else [])


@pytest.mark.parametrize(
    ("sql", "parameters", "markers"),
    [
        ("SELECT ?", (7,), [("PLACEHOLDER", "?")]),
        ("SELECT ?1, ?", (7, 8), [("PLACEHOLDER", "?"), ("PLACEHOLDER", "?")]),
        ("SELECT :name", {"name": 7}, [("COLON", ":")]),
        ("SELECT @name", {"name": 7}, [("PARAMETER", "@")]),
        ("SELECT $name", {"name": 7}, [("VAR", "$name")]),
        ("SELECT $a::b(c)", {"a::b(c)": 7}, [("VAR", "$a")]),
        ("SELECT '? :p @p $p', ? /* ? :p @p $p */ -- ? :p @p $p\n", (7,), [("PLACEHOLDER", "?")]),
        ('SELECT 1 AS "? :p @p $p"', (), []),
        ("SELECT 1 AS [? :p @p $p]", (), []),
        ("SELECT 1 AS `? :p @p $p`", (), []),
        ("SELECT 'it''s ? :p @p $p'", (), []),
    ],
)
def test_sqlite_tokenizer_exposes_native_placeholder_boundaries(sql, parameters, markers):
    tokens = Dialect.get_or_raise("sqlite").tokenize(sql)
    actual = [
        (token.token_type.name, token.text)
        for token in tokens
        if token.token_type.name not in {"STRING", "IDENTIFIER"}
        and (token.text in {"?", ":", "@"} or token.text.startswith("$"))
    ]
    conn = sqlite3.connect(":memory:")
    try:
        assert conn.execute(sql, parameters).fetchone() is not None
        assert actual == markers
    finally:
        conn.close()


def test_sqlite_authorizer_result_release_does_not_own_external_lifetime():
    result = _sqlite_probe("""
        import json
        import sqlite3

        protected = False
        retained = []
        events = []
        keep = False
        class Decision(int):
            def __del__(self):
                events.append(protected)

        def prior(*args):
            value = Decision(sqlite3.SQLITE_OK)
            if keep:
                retained.append(value)
            return value

        def wrapper(*args):
            global protected
            protected = True
            try:
                value = prior(*args)
                decision = value if type(value) is int else sqlite3.SQLITE_DENY
                del value
                return decision
            finally:
                protected = False

        conn = sqlite3.connect(":memory:")
        conn.set_authorizer(wrapper)
        for keep in (False, True):
            try:
                conn.execute("SELECT 1")
            except sqlite3.DatabaseError:
                pass
        retained.clear()
        print(json.dumps(events))
        conn.close()
    """)
    assert result == [True, False]


def test_sqlite_callback_registration_can_be_marked_before_native_arguments():
    result = _sqlite_probe("""
        import json
        import sqlite3

        class Marked(sqlite3.Connection):
            callback_capable = False

        seen = []
        for name in ("create_function", "create_aggregate", "create_window_function", "create_collation"):
            def register(self, *args, method=name, **kwargs):
                self.callback_capable = True
                seen.append(method)
                return getattr(sqlite3.Connection, method)(self, *args, **kwargs)
            setattr(Marked, name, register)

        class Arity:
            def __index__(self):
                assert conn.callback_capable
                return 0

        class Window:
            def step(self): pass
            def inverse(self): pass
            def value(self): return 1
            def finalize(self): return 1

        conn = sqlite3.connect(":memory:", factory=Marked)
        conn.create_function("scalar", Arity(), lambda: 1, deterministic=True)
        conn.create_aggregate("aggregate_value", 0, Window)
        conn.create_window_function("window_value", 0, Window)
        conn.create_collation("publication_sort", lambda a, b: (b > a) - (b < a))
        values = conn.execute("SELECT scalar(), aggregate_value(), window_value() OVER ()").fetchone()
        ordered = conn.execute("SELECT value FROM (SELECT 'b' AS value UNION ALL SELECT 'a') ORDER BY value COLLATE publication_sort").fetchall()
        conn.create_function("scalar", 0, None)
        conn.create_aggregate("aggregate_value", 0, None)
        conn.create_window_function("window_value", 0, None)
        conn.create_collation("publication_sort", None)
        print(json.dumps({"seen": seen, "values": values, "ordered": ordered, "sticky": conn.callback_capable}))
        conn.close()
    """)
    names = ["create_function", "create_aggregate", "create_window_function", "create_collation"]
    assert result == {
        "seen": names * 2,
        "values": [1, 1, 1],
        "ordered": [["b"], ["a"]],
        "sticky": True,
    }


def test_sqlite_stage3_inactive_adapter_converter_lazy_and_native_keywords():
    result = _sqlite_probe("""
        import json
        import sqlite3
        from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import _PublicationSQLiteConnection

        events = []
        class Value:
            def __conform__(self, protocol):
                events.append("conform")
                return "native"
        class Sequence:
            def __len__(self):
                events.append("length")
                return 1
            def __getitem__(self, index):
                events.append("item")
                return Value()
        class Mapping(dict):
            def __getitem__(self, key):
                events.append("key")
                return super().__getitem__(key)
        def convert(value):
            events.append("convert")
            return value.decode().upper()
        sqlite3.register_converter("stage3", convert)
        outcomes = []
        for factory in (sqlite3.Connection, _PublicationSQLiteConnection):
            conn = sqlite3.connect(":memory:", factory=factory, detect_types=sqlite3.PARSE_DECLTYPES)
            conn.execute("CREATE TABLE values_table(value stage3)")
            events.clear()
            conn.execute("INSERT INTO values_table VALUES (?)", Sequence())
            conn.execute("INSERT INTO values_table VALUES (:name)", Mapping(name=Value()))
            def batch():
                events.append("lazy")
                yield (Value(),)
            conn.executemany("INSERT INTO values_table VALUES (?)", batch())
            rows = conn.execute("SELECT * FROM values_table").fetchall()
            errors = []
            for target in (conn, conn.cursor()):
                for method, kwargs in (("execute", {"sql": "SELECT 1"}), ("executemany", {"sql": "SELECT ?", "parameters": [(1,)]})):
                    try:
                        getattr(target, method)(**kwargs)
                    except TypeError:
                        errors.append("TypeError")
            outcomes.append({"events": events[:], "rows": rows, "errors": errors})
            conn.close()
        print(json.dumps(outcomes))
    """)
    expected = {
        "events": ["length", "item", "conform", "key", "conform", "lazy", "conform", "convert", "convert", "convert"],
        "rows": [["NATIVE"], ["NATIVE"], ["NATIVE"]],
        "errors": ["TypeError"] * 4,
    }
    assert result == [expected, expected]


def test_sqlite_stage3_inactive_callbacks_configuration_and_factory_parity():
    result = _sqlite_probe("""
        import json
        import sqlite3
        from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import _PublicationSQLiteConnection

        outcomes = []
        class Aggregate:
            def step(self): pass
            def inverse(self): pass
            def value(self): return 2
            def finalize(self): return 2
        for factory in (sqlite3.Connection, _PublicationSQLiteConnection):
            conn = sqlite3.connect(":memory:", factory=factory)
            conn.create_function(name="scalar", narg=0, func=lambda: 1, deterministic=True)
            conn.create_aggregate(name="aggregate_value", n_arg=0, aggregate_class=Aggregate)
            conn.create_window_function("window_value", 0, Aggregate)
            conn.create_collation("stage3_sort", lambda a, b: (b > a) - (b < a))
            values = conn.execute("SELECT scalar(), aggregate_value(), window_value() OVER ()").fetchone()
            rows = conn.execute("SELECT value FROM (SELECT 'b' AS value UNION ALL SELECT 'a') ORDER BY value COLLATE stage3_sort").fetchall()
            class Cursor(sqlite3.Cursor): pass
            custom = conn.cursor(factory=Cursor)
            assert type(custom) is Cursor
            assert custom.execute("SELECT 7").fetchone() == (7,)
            custom.close()
            original = conn.getconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_TRIGGER)
            conn.setconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_TRIGGER, False)
            disabled = conn.getconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_TRIGGER)
            conn.setconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_TRIGGER, original)
            previous = conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 10000)
            limited = conn.getlimit(sqlite3.SQLITE_LIMIT_LENGTH)
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, previous)
            outcomes.append({"values": values, "rows": rows, "disabled": disabled, "restored": conn.getconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_TRIGGER) == original, "limited": limited})
            conn.close()
        print(json.dumps(outcomes))
    """)
    expected = {"values": [1, 2, 2], "rows": [["b"], ["a"]], "disabled": False, "restored": True, "limited": 10000}
    assert result == [expected, expected]
