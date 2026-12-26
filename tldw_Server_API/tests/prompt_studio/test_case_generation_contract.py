"""HTTP and persistence contracts for generated Prompt Studio test cases."""

from collections.abc import Iterator

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_test_cases as cases
from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_case_generator import (
    TestCaseGenerator as CaseGenerator,
)
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_case_manager import (
    TestCaseManager as CaseManager,
)

PATH = "/api/v1/prompt-studio/test-cases/generate"


@pytest.fixture
def generation(prompt_studio_dual_backend_db) -> Iterator[tuple[TestClient, PromptStudioDatabase, int]]:
    """Mount the real generation route with a project owned by the caller."""
    _, db = prompt_studio_dual_backend_db
    project = db.create_project(name="Generated cases", user_id="1")
    app = FastAPI()
    app.include_router(cases.router)
    app.dependency_overrides[cases.get_prompt_studio_user] = lambda: {"user_id": "1", "is_admin": False}
    app.dependency_overrides[cases.get_prompt_studio_db] = lambda: db
    with TestClient(app) as client:
        yield client, db, project["id"]


def test_generate_has_typed_request_body() -> None:
    app = FastAPI()
    app.include_router(cases.router)
    operation = app.openapi()["paths"][PATH]["post"]
    schema = operation["requestBody"]["content"]["application/json"]["schema"]
    assert schema["$ref"] == "#/components/schemas/TestCaseGenerateRequest"


@pytest.mark.parametrize("strategy", ["description", "diverse"])
def test_generate_returns_the_persisted_generated_cases(generation, strategy: str) -> None:
    client, db, project_id = generation
    body = {"project_id": project_id, "num_cases": 3}
    if strategy == "diverse":
        signature = db.create_signature(
            project_id, "Summary", input_schema=[{"name": "text", "type": "string"}], output_schema=[]
        )
        body["signature_id"] = signature["id"]
    else:
        body["base_on_description"] = "Summarize a meeting."
    response = client.post(PATH, json=body)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["success"] is True
    rows = db.list_test_cases(project_id)
    assert len(rows) == len(payload["data"]) == 3
    assert {row["id"] for row in rows} == {case["id"] for case in payload["data"]}
    for case in payload["data"]:
        saved = db.get_test_case(case["id"])
        assert saved["is_generated"] is case["is_generated"] is True
        assert saved["uuid"] == case["uuid"]


def test_generate_denied_before_writing_cases(generation) -> None:
    client, db, project_id = generation

    def deny() -> None:
        raise HTTPException(status_code=429, detail="Generation quota exhausted")

    client.app.dependency_overrides[cases._rl_generate] = deny
    response = client.post(PATH, json={"project_id": project_id, "base_on_description": "Summarize a meeting."})
    assert response.status_code == 429
    assert db.list_test_cases(project_id) == []


def test_cases_from_existing_data_return_generated_status(prompt_studio_dual_backend_db) -> None:
    _, db = prompt_studio_dual_backend_db
    project = db.create_project(name="Examples", user_id="1")
    generator = CaseGenerator(CaseManager(db))
    (case,) = generator.generate_from_existing_data(project["id"], [{"inputs": {"x": "sample"}}])
    assert db.get_test_case(case["id"])["is_generated"] is case["is_generated"] is True
