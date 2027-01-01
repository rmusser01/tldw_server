"""Native storage contracts for upgrading and using Prompt Studio databases."""

from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_optimization as endpoint
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase, SchemaError


@pytest.mark.parametrize("partial", [False, True], ids=["legacy", "partially-upgraded"])
def test_existing_postgres_upgrades_structured_prompt_columns(
    pg_database_config: DatabaseConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, partial: bool
) -> None:
    """An interrupted migration rolls back; a retry preserves existing rows and metadata."""
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    path = tmp_path / "pg-placeholder"
    db = PromptStudioDatabase(path, "upgrade", backend=backend)
    try:
        project = db.create_project("history")["id"]
        original = db.create_prompt(project, "existing", user_prompt="Historical text")["id"]
        db.close_connection()
        with backend.transaction() as conn:
            backend.execute(
                "ALTER TABLE prompt_studio_prompts DROP COLUMN prompt_format, DROP COLUMN prompt_definition",
                connection=conn,
            )
            if partial:
                backend.execute("UPDATE prompt_studio_prompts SET prompt_schema_version = 7", connection=conn)
            else:
                backend.execute("ALTER TABLE prompt_studio_prompts DROP COLUMN prompt_schema_version", connection=conn)

        original_execute = backend.execute

        def interrupt_last_column(statement: str, *args: Any, **kwargs: Any):
            if "ALTER TABLE" in statement and "ADD COLUMN" in statement and "prompt_definition" in statement:
                return original_execute("SELECT CAST('injected failure' AS INTEGER)", *args, **kwargs)
            return original_execute(statement, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(backend, "execute", interrupt_last_column)
            with pytest.raises(SchemaError, match="006_prompt_studio_structured_prompts"):
                PromptStudioDatabase(path, "interrupted", backend=backend)

        fields = backend.execute(
            "SELECT attname FROM pg_attribute WHERE attrelid = 'prompt_studio_prompts'::regclass "
            "AND attname IN ('prompt_format', 'prompt_definition', 'prompt_schema_version') AND NOT attisdropped"
        )
        assert [row["attname"] for row in fields.rows] == (["prompt_schema_version"] if partial else [])
        db = PromptStudioDatabase(path, "retry", backend=backend)
        historical = db.get_prompt(original)
        assert historical["user_prompt"] == "Historical text"
        assert historical["prompt_format"] == "legacy"
        assert historical["prompt_schema_version"] == (7 if partial else None)
        legacy = db.create_prompt(project, "new legacy", user_prompt="New text")
        definition = {
            "schema_version": 1,
            "blocks": [
                {
                    "id": "b1",
                    "name": "system",
                    "kind": "instructions",
                    "role": "system",
                    "content": "Be brief",
                    "enabled": True,
                    "order": 0,
                }
            ],
            "variables": [],
        }
        structured = db.create_prompt(
            project, "new structured", prompt_format="structured", prompt_schema_version=1, prompt_definition=definition
        )
        db.close_connection()
        db = PromptStudioDatabase(path, "reopen", backend=backend)
        assert db.get_prompt(legacy["id"])["user_prompt"] == "New text"
        reopened = db.get_prompt(structured["id"])
        assert reopened["prompt_format"] == "structured"
        assert reopened["prompt_schema_version"] == 1
        assert reopened["prompt_definition"] == structured["prompt_definition"]
        assert reopened["prompt_definition"]["blocks"][0]["content"] == "Be brief"
    finally:
        db.close_connection()
        backend.get_pool().close_all()


@pytest.mark.asyncio
async def test_optimization_http_pages_match_native_backends(
    prompt_studio_dual_backend_db: tuple[str, PromptStudioDatabase],
) -> None:
    """Both stores apply the same project, status and soft-delete filters before paging."""
    _, db = prompt_studio_dual_backend_db
    app = FastAPI()
    app.include_router(endpoint.router)
    app.dependency_overrides[endpoint.get_prompt_studio_db] = lambda: db
    app.dependency_overrides[endpoint.get_prompt_studio_user] = lambda: {"user_id": "owner", "is_admin": False}
    project = db.create_project("list", user_id="owner")["id"]
    other = db.create_project("other", user_id="owner")["id"]
    prompt = db.create_prompt(project, "source")["id"]
    other_prompt = db.create_prompt(other, "source")["id"]
    url = f"/api/v1/prompt-studio/optimizations/list/{project}"
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        empty = await client.get(url)
        assert empty.status_code == 200
        assert empty.json()["data"] == []
        assert empty.json()["pagination"]["total"] == 0
        ids = []
        for owner, source, status in (
            (project, prompt, "pending"),
            (other, other_prompt, "pending"),
            (project, prompt, "running"),
            (project, prompt, "pending"),
            (project, prompt, "pending"),
        ):
            record = db.create_optimization(
                project_id=owner,
                name=status,
                initial_prompt_id=source,
                optimizer_type="iterative",
                status=status,
                optimization_config={},
                max_iterations=1,
            )
            ids.append(record["id"])
        with db.transaction() as conn:
            db._cursor_exec(conn, "UPDATE prompt_studio_optimizations SET deleted = TRUE WHERE id = ?", (ids[4],))
        for page, expected_id in enumerate((ids[3], ids[0]), start=1):
            result = await client.get(url, params={"page": page, "per_page": 1, "status": "pending"})
            assert result.status_code == 200
            payload = result.json()
            assert payload["success"]
            assert [row["id"] for row in payload["data"]] == [expected_id]
            assert payload["pagination"] == {
                "mode": "page",
                "page": page,
                "per_page": 1,
                "total": 2,
                "total_pages": 2,
                "has_more": page == 1,
            }


def test_update_test_case_flags_on_native_backends(
    prompt_studio_dual_backend_db: tuple[str, PromptStudioDatabase],
) -> None:
    """Historical SQLite integer flags and native PostgreSQL flags accept explicit false."""
    label, db = prompt_studio_dual_backend_db
    project = db.create_project("flags")["id"]
    case = db.create_test_case(project, "sample", inputs={}, is_generated=True)["id"]
    if label == "sqlite":
        with db.transaction() as conn:
            conn.execute("UPDATE prompt_studio_test_cases SET is_golden = 0, is_generated = 1 WHERE id = ?", (case,))
    for updates, golden, generated in (
        ({"is_golden": True}, True, True),
        ({"is_generated": False}, True, False),
        ({"is_golden": False, "is_generated": True}, False, True),
    ):
        row = db.update_test_case(case, updates)
        assert (row["is_golden"], row["is_generated"]) == (golden, generated)
        assert [r["id"] for r in db.list_test_cases(project, is_golden=True)] == ([case] if golden else [])
        assert [r["id"] for r in db.list_test_cases(project, is_golden=False)] == ([] if golden else [case])
        assert db.get_test_case_stats(project)["generated"] == int(generated)
