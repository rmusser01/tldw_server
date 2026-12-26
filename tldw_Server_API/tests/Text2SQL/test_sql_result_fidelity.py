"""Exercise native SQLite result projection through the service, REST and RAG."""

# B101 annotations mark pytest assertions in this regression suite.

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.api.v1.endpoints import text2sql
from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import RetrievalConfig, SQLRetriever
from tldw_Server_API.app.core.Text2SQL.executor import SqliteReadOnlyExecutor
from tldw_Server_API.app.core.Text2SQL.service import Text2SQLCoreService
from tldw_Server_API.app.core.Text2SQL.sql_guard import SqlGuard

EVENT_YEARS = "SELECT strftime('%Y', [created on]) AS [year made] FROM [event log] ORDER BY [created on]"
ALL_ROWS = "SELECT id FROM samples ORDER BY id"
JOINED = "SELECT a.id, b.id, 33 AS id_2 FROM samples a JOIN samples b ON b.id = 22 WHERE a.id = 11"


@pytest.fixture(scope="module")
def sample_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("text2sql") / "examples.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE samples(id INTEGER PRIMARY KEY)")
        db.executemany("INSERT INTO samples VALUES (?)", ((n,) for n in range(1, 503)))
        db.execute("CREATE TABLE [event log]([created on] TEXT)")
        db.execute("INSERT INTO [event log] VALUES ('2020-01-01'), ('2021-01-01'), ('2022-01-01')")
    return path


@pytest.mark.parametrize(
    ("sql", "columns", "values"),
    [
        (JOINED, ["id", "id_3", "id_2"], [11, 22, 33]),
        ("SELECT 11 AS id, 22 AS id, 33 AS id", ["id", "id_2", "id_3"], [11, 22, 33]),
        ("SELECT 11 AS id, 22 AS ID, 33 AS id_2", ["id", "ID", "id_2"], [11, 22, 33]),
        ("SELECT 11 AS author, 22 AS book", ["author", "book"], [11, 22]),
    ],
)
@pytest.mark.asyncio
async def test_selected_columns_retain_positional_values(sample_db, sql, columns, values):
    result = await SqliteReadOnlyExecutor(str(sample_db)).execute(sql, timeout_ms=5000, max_rows=3)
    assert result["columns"] == columns  # nosec B101
    assert list(result["rows"][0].items()) == list(zip(columns, values, strict=True))  # nosec B101

    docs = await SQLRetriever(str(sample_db)).retrieve(sql)
    assert docs[0].metadata["columns"] == columns  # nosec B101
    assert json.loads(docs[0].content) == result["rows"][0]  # nosec B101


@pytest.mark.asyncio
@given(labels=st.lists(st.sampled_from(["id", "ID", "id_2", "id_3", "id_2_2"]), min_size=1, max_size=12))
async def test_duplicate_suffixes_never_replace_a_selected_label(sample_db, labels):
    expressions = ", ".join(f'{index} AS "{label}"' for index, label in enumerate(labels))
    result = await SqliteReadOnlyExecutor(str(sample_db)).execute("SELECT " + expressions, timeout_ms=5000, max_rows=1)
    row = result["rows"][0]
    assert list(row) == result["columns"]  # nosec B101
    assert list(row.values()) == list(range(len(labels)))  # nosec B101
    for label in set(labels):
        assert row[label] == labels.index(label)  # nosec B101


@pytest.mark.parametrize(
    ("sql", "max_rows", "count", "applied", "truncated"),
    [
        ("SELECT id FROM samples WHERE id <= 100", 100, 100, 100, False),
        ("SELECT id FROM samples WHERE id <= 101", 100, 100, 100, True),
        (ALL_ROWS, 7, 7, 7, True),
        ("SELECT id FROM samples WHERE id <= 151", 200, 151, 200, False),
        (ALL_ROWS + " LIMIT 3 OFFSET 2", 7, 3, 7, False),
        (ALL_ROWS + " LIMIT 7", 7, 7, 7, False),
        (ALL_ROWS + " LIMIT 8", 7, 7, 7, True),
        (ALL_ROWS, 1000, 500, 500, True),
        ("SELECT id FROM samples WHERE id <= 500 LIMIT 900", 1000, 500, 500, False),
        (ALL_ROWS + " LIMIT 900", 1000, 500, 500, True),
    ],
)
@pytest.mark.asyncio
async def test_row_budget_reports_only_observed_completeness(sample_db, sql, max_rows, count, applied, truncated):
    service = Text2SQLCoreService(
        generator=text2sql._PassThroughSqlGenerator(), executor=SqliteReadOnlyExecutor(str(sample_db))
    )
    result = await service.generate_and_execute(query=sql, target_id="media_db", max_rows=max_rows)
    assert result["row_count"] == len(result["rows"]) == count  # nosec B101
    assert result["truncated"] is truncated  # nosec B101
    assert result["guardrail"]["result_budget"]["rows_truncated"] is truncated  # nosec B101
    assert result["guardrail"]["result_budget"]["applied_max_rows"] == applied  # nosec B101
    assert result["row_count_total"] == (None if truncated else count)  # nosec B101
    if "OFFSET" in sql:
        assert [row["id"] for row in result["rows"]] == [3, 4, 5]  # nosec B101


@pytest.mark.asyncio
async def test_configured_operator_limit_applies_to_returned_rows_and_budget(sample_db):
    service = Text2SQLCoreService(
        generator=text2sql._PassThroughSqlGenerator(),
        executor=SqliteReadOnlyExecutor(str(sample_db)),
        guard=SqlGuard(default_limit=3, max_limit=5),
    )
    for kwargs, count in [({}, 3), ({"max_rows": 20}, 5)]:
        result = await service.generate_and_execute(query=ALL_ROWS, target_id="media_db", **kwargs)
        assert len(result["rows"]) == count  # nosec B101
        assert result["truncated"] is True  # nosec B101
        assert result["guardrail"]["result_budget"]["applied_max_rows"] == count  # nosec B101


@pytest.mark.asyncio
async def test_rag_document_cap_is_included_in_truncation_metadata(sample_db):
    retriever = SQLRetriever(str(sample_db), config=RetrievalConfig(max_results=3))
    docs = await retriever.retrieve(ALL_ROWS + " LIMIT 7", max_rows=10)
    assert len(docs) == 3  # nosec B101
    for doc in docs:
        assert doc.metadata["row_count"] == 3  # nosec B101
        assert doc.metadata["truncated"] is True  # nosec B101
        assert doc.metadata["guardrail"]["result_budget"]["rows_truncated"] is True  # nosec B101
        assert doc.metadata["guardrail"]["result_budget"]["applied_max_rows"] == 3  # nosec B101


def test_mounted_text2sql_returns_all_join_values_and_measured_budget(client_user_only, monkeypatch, sample_db):
    user = text2sql.User(id=1, username="example", permissions=["sql.read", "sql.target:media_db"])
    overrides = client_user_only.app.dependency_overrides
    monkeypatch.setitem(overrides, text2sql.get_request_user, lambda: user)
    monkeypatch.setitem(overrides, text2sql.get_media_db_for_user, lambda: SimpleNamespace(db_path=sample_db))

    def query(sql):
        response = client_user_only.post("/api/v1/text2sql/query", json={"query": sql, "target_id": "media_db"})
        assert response.status_code == 200, response.text  # nosec B101
        return response.json()

    joined = query(JOINED)
    assert joined["columns"] == ["id", "id_3", "id_2"]  # nosec B101
    assert joined["rows"] == [{"id": 11, "id_3": 22, "id_2": 33}]  # nosec B101
    limited = query("SELECT id FROM samples WHERE id <= 101")
    assert limited["row_count"] == 100  # nosec B101
    assert limited["truncated"] is True  # nosec B101
    assert limited["guardrail"]["result_budget"] == {  # nosec B101
        "applied_max_rows": 100,
        "max_cell_chars": 512,
        "rows_truncated": True,
        "cells_truncated": 0,
    }
    cell = query("SELECT hex(zeroblob(300)) AS description")
    assert len(cell["rows"][0]["description"]) == 512  # nosec B101
    assert cell["truncated"] is True  # nosec B101
    assert cell["guardrail"]["result_budget"]["rows_truncated"] is False  # nosec B101
    assert cell["guardrail"]["result_budget"]["cells_truncated"] == 1  # nosec B101


@pytest.mark.parametrize(
    ("suffix", "years", "injected", "clamped"),
    [
        ("", ["2020", "2021"], True, False),
        (" LIMIT 1 OFFSET 1", ["2021"], False, False),
        (" LIMIT 800", ["2020", "2021"], False, True),
    ],
)
@pytest.mark.asyncio
async def test_sqlite_dialect_survives_guard_and_execution(sample_db, suffix, years, injected, clamped):
    # Generic SQL emission rewrites SQLite strftime into a non-native function.
    sql = EVENT_YEARS + suffix
    service = Text2SQLCoreService(
        generator=text2sql._PassThroughSqlGenerator(),
        executor=SqliteReadOnlyExecutor(str(sample_db)),
        guard=SqlGuard(default_limit=2, max_limit=5),
    )
    result = await service.generate_and_execute(query=sql, target_id="media_db")
    expected = [{"year made": year} for year in years]
    assert result["rows"] == expected
    assert result["guardrail"]["limit_injected"] is injected
    assert result["guardrail"]["limit_clamped"] is clamped
    docs = await SQLRetriever(str(sample_db)).retrieve(sql, max_rows=2)
    assert [json.loads(doc.content) for doc in docs] == expected


def test_mounted_text2sql_sqlite_dialect_and_policy_errors(client_user_only, monkeypatch, sample_db):
    user = text2sql.User(id=1, username="example", permissions=["sql.read", "sql.target:media_db"])
    overrides = client_user_only.app.dependency_overrides
    monkeypatch.setitem(overrides, text2sql.get_request_user, lambda: user)
    monkeypatch.setitem(overrides, text2sql.get_media_db_for_user, lambda: SimpleNamespace(db_path=sample_db))

    def post(sql):
        return client_user_only.post("/api/v1/text2sql/query", json={"query": sql, "target_id": "media_db"})

    response = post("SELECT [created on] FROM [event log] ORDER BY [created on] LIMIT 1")
    assert response.status_code == 200, response.text
    assert response.json()["rows"] == [{"created on": "2020-01-01"}]
    for sql, code in (
        ("SELECT [unfinished", "sql_policy_violation"),
        ("SELECT (", "sql_policy_violation"),
        ("SELECT 1; SELECT 2", "sql_policy_violation"),
        ("DELETE FROM [event log]", "sql_generation_failed"),
    ):
        error = post(sql)
        assert error.status_code == 422, error.text
        assert error.json()["detail"]["code"] == code, sql
