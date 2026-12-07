"""Prompt Studio exports and imports through the mounted routes and native stores."""

import csv
import json
from io import StringIO

import pytest

from tldw_Server_API.app.core.DB_Management.prompt_studio_db.repositories import test_cases as repository

pytestmark = pytest.mark.integration
_ROUTE = "/api/v1/prompt-studio/test-cases"


def _project(client, name):
    response = client.post("/api/v1/prompt-studio/projects/", json={"name": name})
    assert response.is_success, response.text  # nosec B101
    return response.json()["data"]["id"]


def _export(client, project, fmt, **filters):
    response = client.post(f"{_ROUTE}/export/{project}", json={"format": fmt, **filters})
    assert response.status_code == 200, response.text  # nosec B101
    return response.json()["data"]["data"]


def _import(client, project, data):
    response = client.post(f"{_ROUTE}/import", json={"project_id": project, "format": "csv", "data": data})
    assert response.status_code == 200, response.text  # nosec B101
    return response.json()["data"]


@pytest.mark.parametrize("fmt", ["json", "csv"])
def test_filtered_export_reads_every_native_page(prompt_studio_dual_backend_client, monkeypatch, fmt):
    _, client, db = prompt_studio_dual_backend_client
    project = _project(client, "Ordered export")
    for name, golden, tags in [
        ("oldest", True, ["keep"]), ("off-tag", True, ["other"]), ("middle", True, ["keep"]),
        ("not golden", False, ["keep"]), ("newest", True, ["keep"]),
    ]:
        db.create_test_case(project, name, inputs={name: "value"}, tags=tags, is_golden=golden)

    with db.transaction() as conn:
        conn.execute("UPDATE prompt_studio_test_cases SET created_at = ? WHERE project_id = ?",
                     ("2024-05-01 00:00:00", project))
    monkeypatch.setattr(repository, "_EXPORT_PAGE_SIZE", 2)
    result = _export(client, project, fmt, include_golden_only=True, tag_filter=["keep"])
    rows = json.loads(result)["test_cases"] if fmt == "json" else list(csv.DictReader(StringIO(result)))
    assert [row["name"] for row in rows] == ["newest", "middle", "oldest"]  # nosec B101
    if fmt == "csv":
        assert "input.oldest" in rows[0]  # nosec B101


def test_csv_reimport_preserves_stored_values_and_tags(prompt_studio_dual_backend_client):
    _, client, db = prompt_studio_dual_backend_client
    source = _project(client, "Original project")
    target = _project(client, "Restored project")
    cases = {
        "alpha": (
            {"text": "123", "blank": "", "actual-null": None, "bool": True, "nested": {"x": [1, False]}},
            {"literal": "null", "array": [None, "true"]},
            ["qa,review", "café"],
        ),
        "beta": ({"text": "true", "actual-null": "null"}, {"literal": "", "number": 7}, ["other"]),
        "no inputs": ({}, None, []),
    }
    for name, (inputs, outputs, tags) in cases.items():
        db.create_test_case(source, name, inputs=inputs, expected_outputs=outputs, tags=tags)
    result = _import(client, target, _export(client, source, "csv"))
    assert (result["imported"], result["errors"]) == (3, [])  # nosec B101
    restored = {row["name"]: (row["inputs"], row["expected_outputs"], row["tags"])
                for row in db.list_test_cases(target)}
    assert restored == cases  # nosec B101


def test_manual_csv_keeps_legacy_plain_cells_and_tags(prompt_studio_dual_backend_client):
    _, client, db = prompt_studio_dual_backend_client
    project = _project(client, "Legacy CSV")
    data = 'name,input.text,expected.number,input.blank,tags,is_golden,tldw_csv_version\nManual,hello,123,,"a,b",yes,worksheet\n'
    result = _import(client, project, data)
    assert (result["imported"], result["errors"]) == (1, [])  # nosec B101
    row, = db.list_test_cases(project)
    assert (row["inputs"], row["expected_outputs"], row["tags"], row["is_golden"]) == (  # nosec B101
        {"text": "hello", "blank": None}, {"number": 123}, ["a", "b"], True,
    )


def test_complex_tags_remain_searchable_with_legacy_rows(prompt_studio_dual_backend_db):
    _, db = prompt_studio_dual_backend_db
    project = db.create_project("Tag search", user_id="test")["id"]
    literal = 'qa,"ready"'
    db.create_test_case(project, "literal", inputs={}, tags=[literal, "café"])
    legacy = db.create_test_case(project, "legacy", inputs={}, tags=[])
    with db.transaction() as conn:
        conn.execute("UPDATE prompt_studio_test_cases SET tags = ? WHERE id = ?",
                     ('["literal"],legacy', legacy["id"]))

    assert db.get_test_case(legacy["id"])["tags"] == ['["literal"]', "legacy"]  # nosec B101
    assert [row["name"] for row in db.list_test_cases(project, tags=[literal])] == ["literal"]  # nosec B101
    assert [row["name"] for row in db.list_test_cases(project, tags=['["literal"]'])] == ["legacy"]  # nosec B101


def test_typed_upload_reports_bad_row_and_keeps_valid_row(prompt_studio_dual_backend_client):
    _, client, db = prompt_studio_dual_backend_client
    project = _project(client, "Mixed upload")
    buffer = StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["name", "input.question", "tags", "tldw_csv_version"])
    writer.writerow(["malformed value", "not JSON", "[]", "tldw:2"])
    writer.writerow(["malformed tags", '""', '{"bad":true}', "tldw:2"])
    writer.writerow(["unknown version", "true", "[]", "tldw:99"])
    writer.writerow(["good", json.dumps("line one\nline two"), '["qa,ok"]', "tldw:2"])
    response = client.post(
        f"{_ROUTE}/import/csv-upload",
        data={"project_id": str(project)},
        files={"file": ("cases.csv", buffer.getvalue().encode(), "text/csv")},
    )
    assert response.status_code == 200, response.text  # nosec B101
    results = response.json()["data"]
    assert results["imported"] == 1  # nosec B101
    assert [error.split(":", 1)[0] for error in results["errors"]] == ["Row 2", "Row 3", "Row 4"]  # nosec B101
    case, = db.list_test_cases(project)
    assert (case["name"], case["inputs"], case["tags"]) == ("good", {"question": "line one\nline two"}, ["qa,ok"])  # nosec B101


def test_export_keeps_its_selection_when_another_connection_saves(prompt_studio_dual_backend_db, monkeypatch, request):
    from concurrent.futures import ThreadPoolExecutor

    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_case_io import TestCaseIO
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_case_manager import TestCaseManager

    backend, db = prompt_studio_dual_backend_db
    if backend == "sqlite":
        # Use a per-test file: WAL permits the writer to commit while the reader is active.
        db = request.getfixturevalue("isolated_db")
        db.get_connection().execute("PRAGMA journal_mode = WAL").fetchone()
    project = db.create_project("Concurrent export", user_id="test")["id"]
    old = db.create_test_case(project, "older", inputs={"value": "first"})
    db.create_test_case(project, "newer", inputs={"value": "second"})
    monkeypatch.setattr(repository, "_EXPORT_PAGE_SIZE", 1)
    real_format = repository.TestCasesRepository._format
    saved = False

    def save_changes():
        try:
            db.update_test_case(old["id"], {"inputs": {"value": "changed"}})
            db.create_test_case(project, "later insertion", inputs={})
        finally:
            db.close_connection()

    def format_with_writer(self, cursor, row):
        nonlocal saved
        record = real_format(self, cursor, row)
        if not saved:
            saved = True
            with ThreadPoolExecutor(max_workers=1) as executor:
                executor.submit(save_changes).result(timeout=5)
        return record

    monkeypatch.setattr(repository.TestCasesRepository, "_format", format_with_writer)
    cases = json.loads(TestCaseIO(TestCaseManager(db)).export_to_json(project))["test_cases"]
    assert saved  # nosec B101
    assert [(case["name"], case["inputs"]) for case in cases] == [  # nosec B101
        ("newer", {"value": "second"}), ("older", {"value": "first"}),
    ]
    assert db.get_test_case(old["id"])["inputs"] == {"value": "changed"}  # nosec B101


def test_historical_raw_tags_cannot_be_confused_with_array_metadata(prompt_studio_dual_backend_db):
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_case_io import TestCaseIO
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_case_manager import TestCaseManager

    _, db = prompt_studio_dual_backend_db
    project = db.create_project("Imported legacy scalar tags", user_id="test")["id"]
    historical = {"malformed": "\ttldw-tags-v1:ordinary,old", "array-like": '\ttldw-tags-v1:["a,b"]'}
    importer = TestCaseIO(TestCaseManager(db))
    rows = [{"name": name, "inputs": {}, "tags": tags} for name, tags in historical.items()]
    assert importer.import_from_json(project, json.dumps(rows)) == (2, [])  # nosec B101
    db.create_test_case(project, "current", inputs={}, tags=["alpha", "one,two"])
    actual = {case["name"]: case["tags"] for case in db.list_test_cases(project)}
    assert actual == {  # nosec B101
        "malformed": ["tldw-tags-v1:ordinary", "old"], "array-like": ['tldw-tags-v1:["a', 'b"]'],
        "current": ["alpha", "one,two"],
    }
    assert [case["name"] for case in db.list_test_cases(project, tags=["alpha"])] == ["current"]  # nosec B101


def test_tag_column_upgrade_and_legacy_writers(prompt_studio_dual_backend_db):
    from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase

    backend_label, db = prompt_studio_dual_backend_db
    project = db.create_project("Old schema", user_id="test")["id"]
    case = db.create_test_case(project, "Pre-upgrade", inputs={}, tags=["old", "tags"])
    db.close_connection()
    with db.transaction() as conn:
        conn.execute("ALTER TABLE prompt_studio_test_cases DROP COLUMN tag_list_json")

    backend = db.backend if backend_label == "postgres" else None
    reopened = PromptStudioDatabase(db.db_path, db.client_id, backend=backend)
    try:
        assert reopened.get_test_case(case["id"]) == case  # nosec B101
        changed = reopened.update_test_case(case["id"], {"tags": ["one,two", "three"]})
        assert changed["tags"] == ["one,two", "three"]  # nosec B101
        assert "tag_list_json" not in changed  # nosec B101
        with reopened.transaction() as conn:
            conn.execute("UPDATE prompt_studio_test_cases SET tags = ? WHERE id = ?", ("changed,older", case["id"]))
        assert reopened.get_test_case(case["id"])["tags"] == ["changed", "older"]  # nosec B101

        with reopened.transaction() as conn:
            conn.execute("UPDATE prompt_studio_test_cases SET tag_list_json = ? WHERE id = ?", ("bad", case["id"]))
        assert reopened.list_test_cases(project, tags=["older"])[0]["tags"] == ["changed", "older"]  # nosec B101
        assert reopened.update_test_case(case["id"], {"tags": []})["tags"] == []  # nosec B101
        with reopened.transaction() as conn:
            stored = conn.execute("SELECT tag_list_json FROM prompt_studio_test_cases WHERE id = ?", (case["id"],))
            assert stored.fetchone()[0] is None  # nosec B101
    finally:
        reopened.close()


def test_for_export_retries_contention_without_duplicating_rows_and_wraps_db_errors(monkeypatch):
    import sqlite3

    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.Prompts_DB import DatabaseError

    row_a = {"name": "a", "description": None, "inputs": '{"k": 1}', "expected_outputs": None, "tags": "t1", "tag_list_json": None, "is_golden": 1}
    row_b = {"name": "b", "description": None, "inputs": '{"k": 2}', "expected_outputs": None, "tags": "t2", "tag_list_json": None, "is_golden": 0}

    class _FakeCursor:
        def __init__(self, pages, *, fail_after_first=False):
            self._pages = list(pages)
            self._fail_after_first = fail_after_first
            self.closed = False

        def fetchmany(self, _size):
            if self._pages:
                return self._pages.pop(0)
            if self._fail_after_first:
                raise sqlite3.OperationalError("database is locked")
            return []

        def close(self):
            self.closed = True

    class _FakeSession:
        backend_type = BackendType.SQLITE

        def __init__(self):
            self.attempts = 0
            self.cursors = []
            self.fatal_error = None

        def _execute(self, _query, _params):
            self.attempts += 1
            if self.fatal_error is not None:
                raise self.fatal_error
            if self.attempts == 1:
                cur = _FakeCursor([[row_a]], fail_after_first=True)
            else:
                cur = _FakeCursor([[row_a], [row_b]])
            self.cursors.append(cur)
            return cur

        def _row_to_dict(self, _cursor, row):
            return dict(row)

    monkeypatch.setattr(repository, "_EXPORT_PAGE_SIZE", 1)
    session = _FakeSession()
    repo = repository.TestCasesRepository(session)

    records = repo.for_export(7)
    assert session.attempts == 2  # nosec B101
    assert [r["name"] for r in records] == ["a", "b"]  # nosec B101
    assert all(cur.closed for cur in session.cursors)  # nosec B101

    session.fatal_error = sqlite3.OperationalError("disk I/O error")
    with pytest.raises(DatabaseError, match="Failed to export test cases for project 7") as exc_info:
        repo.for_export(7)
    assert isinstance(exc_info.value.__cause__, sqlite3.OperationalError)  # nosec B101


def test_for_export_postgres_closes_cursor_and_allows_nested_exports(monkeypatch):
    from contextlib import contextmanager

    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseError as BackendDatabaseError
    from tldw_Server_API.app.core.DB_Management.Prompts_DB import DatabaseError

    all_rows = [
        {"name": f"case-{i}", "description": None, "inputs": "{}", "expected_outputs": None, "tags": None, "tag_list_json": None, "is_golden": False}
        for i in range(3)
    ]

    class _FetchCursor:
        def __init__(self, rows):
            self._rows = rows

        def fetchall(self):
            return list(self._rows)

    class _PgConn:
        def __init__(self, open_cursors, executed, *, fail_on_fetch=False):
            self._open_cursors = open_cursors
            self._executed = executed
            self._fail_on_fetch = fail_on_fetch
            self._remaining = []

        def execute(self, sql, _params=None):
            self._executed.append(sql)
            if sql.startswith("DECLARE ps_case_export "):
                if "ps_case_export" in self._open_cursors:
                    raise BackendDatabaseError('cursor "ps_case_export" already exists')
                self._open_cursors.add("ps_case_export")
                self._remaining = list(all_rows)
                return _FetchCursor([])
            if sql.startswith("FETCH FORWARD "):
                if self._fail_on_fetch:
                    raise BackendDatabaseError("connection lost during fetch")
                batch = self._remaining[:2]
                self._remaining = self._remaining[2:]
                return _FetchCursor(batch)
            if sql == "CLOSE ps_case_export":
                self._open_cursors.remove("ps_case_export")
                return _FetchCursor([])
            raise AssertionError(f"Unexpected SQL: {sql}")

    class _FakePgSession:
        backend_type = BackendType.POSTGRESQL

        def __init__(self):
            self.open_cursors: set[str] = set()
            self.executed: list[str] = []
            self.fail_on_fetch = False

        @contextmanager
        def transaction(self):
            conn = _PgConn(self.open_cursors, self.executed, fail_on_fetch=self.fail_on_fetch)
            try:
                yield conn
            except Exception:
                # PostgreSQL rollback / ROLLBACK TO SAVEPOINT closes transaction-local cursors.
                self.open_cursors.discard("ps_case_export")
                raise

        def _row_to_dict(self, _cursor, row):
            return dict(row)

    monkeypatch.setattr(repository, "_EXPORT_PAGE_SIZE", 2)
    session = _FakePgSession()
    repo = repository.TestCasesRepository(session)

    first = repo.for_export(9)
    second = repo.for_export(9)
    assert [r["name"] for r in first] == ["case-0", "case-1", "case-2"]  # nosec B101
    assert [r["name"] for r in second] == ["case-0", "case-1", "case-2"]  # nosec B101
    assert session.open_cursors == set()  # nosec B101
    assert session.executed.count("CLOSE ps_case_export") == 2  # nosec B101
    assert session.executed[-1] == "CLOSE ps_case_export"  # nosec B101

    session.executed.clear()
    session.fail_on_fetch = True
    with pytest.raises(DatabaseError, match="Failed to export test cases for project 9") as exc_info:
        repo.for_export(9)
    assert isinstance(exc_info.value.__cause__, BackendDatabaseError)  # nosec B101
    assert "CLOSE ps_case_export" not in session.executed  # nosec B101
    assert session.open_cursors == set()  # nosec B101
