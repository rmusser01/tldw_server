"""Exercise the SQL-only contract through the mounted API and RAG retriever."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import text2sql
from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import SQLRetriever
from tldw_Server_API.app.core.Text2SQL.executor import SqliteReadOnlyExecutor
from tldw_Server_API.app.core.Text2SQL.service import Text2SQLCoreService

URL = "/api/v1/text2sql/query"


@pytest.fixture
def sql_client(client_user_only: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    """Give the mounted endpoint an authorized user and an empty SQLite target."""
    database = tmp_path / "examples.db"
    database.touch()
    user = text2sql.User(id=1, username="example", permissions=["sql.read", "sql.target:media_db"])
    overrides = client_user_only.app.dependency_overrides
    monkeypatch.setitem(overrides, text2sql.get_request_user, lambda: user)
    monkeypatch.setitem(overrides, text2sql.get_media_db_for_user, lambda: SimpleNamespace(db_path=database))
    return client_user_only


def test_text2sql_openapi_describes_explicit_sql(client_user_only: TestClient) -> None:
    spec = client_user_only.app.openapi()
    query = spec["components"]["schemas"]["Text2SQLRequest"]["properties"]["query"]
    tag = next(tag for tag in spec["tags"] if tag["name"] == "text2sql")
    operation = spec["paths"][URL]["post"]
    for description in (query["description"], tag["description"], operation["description"]):
        assert "SQL" in description and "SELECT" in description and "WITH" in description
    assert "sql_input_required" in operation["description"]


@pytest.mark.parametrize("question", ["count media", "selection of books", "within this week"])
def test_text2sql_reports_unsupported_input(sql_client: TestClient, question: str) -> None:
    response = sql_client.post(URL, json={"query": question, "target_id": "media_db"})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "sql_input_required"
    assert "SELECT" in detail["message"] and "WITH" in detail["message"]


@pytest.mark.parametrize("query", [" select 1 AS n ", "WiTh results AS (SELECT 1 AS n) SELECT n FROM results"])
def test_text2sql_accepts_explicit_sql_with_budget(sql_client: TestClient, query: str) -> None:
    response = sql_client.post(URL, json={"query": query, "target_id": "media_db", "max_rows": 1})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["rows"] == [{"n": 1}]
    assert result["target_id"] == "media_db"
    assert result["guardrail"]["result_budget"]["applied_max_rows"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("inject_sql_only", [True, False])
async def test_sql_only_retriever_cannot_enable_translation_with_a_flag(tmp_path: Path, inject_sql_only: bool) -> None:
    database = tmp_path / "examples.db"
    database.touch()
    service = None
    if inject_sql_only:
        service = Text2SQLCoreService(
            generator=text2sql._PassThroughSqlGenerator(), executor=SqliteReadOnlyExecutor(str(database))
        )
    retriever = SQLRetriever(str(database), service=service, allow_nl_generation=True)
    assert retriever.allow_nl_generation is False
    assert await retriever.retrieve("count media") == []
    docs = await retriever.retrieve("SELECT 1 AS n")
    assert len(docs) == 1


@pytest.mark.asyncio
async def test_retriever_respects_explicitly_configured_translation(tmp_path: Path) -> None:

    class Generator:
        async def generate(self, *, query: str, target_id: str) -> dict[str, str]:
            assert query == "count media"
            assert target_id == "media_db"
            return {"sql": "SELECT 1 AS n UNION ALL SELECT 2 AS n"}

    database = tmp_path / "examples.db"
    database.touch()
    service = Text2SQLCoreService(generator=Generator(), executor=SqliteReadOnlyExecutor(str(database)))
    retriever = SQLRetriever(str(database), service=service, allow_nl_generation=True)
    docs = await retriever.retrieve("count media", max_rows=1)
    assert len(docs) == 1
    assert docs[0].metadata["guardrail"]["result_budget"]["applied_max_rows"] == 1
