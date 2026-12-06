"""Contract & regression tests for ADR-147 (/prompts & Prompt Studio backend fixes)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.Prompts_DB_Deps import get_prompts_db_for_user
from tldw_Server_API.app.api.v1.endpoints import prompts as prompts_endpoint
from tldw_Server_API.app.api.v1.endpoints.prompt_studio import (
    prompt_studio_projects,
    prompt_studio_prompts,
    prompt_studio_test_cases,
)
from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase
from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase


@pytest.fixture()
def prompts_db(tmp_path: Path) -> PromptsDatabase:
    db = PromptsDatabase(db_path=tmp_path / "prompts.db", client_id="adr147_test")
    try:
        yield db
    finally:
        db.close_connection()


@pytest.fixture()
def studio_db(tmp_path: Path) -> PromptStudioDatabase:
    db = PromptStudioDatabase(db_path=tmp_path / "studio.db", client_id="adr147_test")
    try:
        yield db
    finally:
        db.close()


def _make_prompts_client(db: PromptsDatabase) -> TestClient:
    app = FastAPI()
    app.include_router(prompts_endpoint.router, prefix="/api/v1/prompts")
    app.dependency_overrides[get_prompts_db_for_user] = lambda: db
    app.dependency_overrides[prompts_endpoint.verify_prompts_user] = lambda: {"id": 1, "username": "tester"}
    return TestClient(app)


def _make_studio_client(
    db: PromptStudioDatabase,
    *,
    user_ctx: dict[str, Any] | None = None,
) -> TestClient:
    app = FastAPI()
    app.include_router(prompt_studio_projects.router)
    app.include_router(prompt_studio_prompts.router)
    app.include_router(prompt_studio_test_cases.router)

    resolved_user = user_ctx or {"user_id": "1", "client_id": "adr147_test", "is_admin": True}
    app.dependency_overrides[prompt_studio_projects.get_prompt_studio_db] = lambda: db
    app.dependency_overrides[prompt_studio_projects.get_prompt_studio_user] = lambda: resolved_user
    app.dependency_overrides[prompt_studio_projects.require_project_access] = lambda: True
    app.dependency_overrides[prompt_studio_projects.require_project_write_access] = lambda: True

    app.dependency_overrides[prompt_studio_prompts.get_prompt_studio_db] = lambda: db
    app.dependency_overrides[prompt_studio_prompts.get_prompt_studio_user] = lambda: resolved_user

    app.dependency_overrides[prompt_studio_test_cases.get_prompt_studio_db] = lambda: db
    app.dependency_overrides[prompt_studio_test_cases.get_prompt_studio_user] = lambda: resolved_user
    return TestClient(app)


def test_delete_prompt_collection_removes_collection_and_returns_404_when_missing(
    prompts_db: PromptsDatabase,
) -> None:
    prompt_id, _, _ = prompts_db.add_prompt(
        name="Collection Member",
        author="Tester",
        details="Notes",
        system_prompt="Be concise.",
        user_prompt="Summarize {{text}}",
        keywords=["research"],
    )
    client = _make_prompts_client(prompts_db)

    create_resp = client.post(
        "/api/v1/prompts/collections/create",
        json={"name": "Research Set", "description": "Docs", "prompt_ids": [prompt_id]},
    )
    assert create_resp.status_code == 200
    collection_id = create_resp.json()["collection_id"]

    delete_resp = client.delete(f"/api/v1/prompts/collections/{collection_id}")
    assert delete_resp.status_code == 200
    assert delete_resp.json()["deleted"] is True

    get_resp = client.get(f"/api/v1/prompts/collections/{collection_id}")
    assert get_resp.status_code == 404

    delete_again = client.delete(f"/api/v1/prompts/collections/{collection_id}")
    assert delete_again.status_code == 404


def test_prompt_studio_update_project_accepts_both_canonical_and_compat_paths(
    studio_db: PromptStudioDatabase,
) -> None:
    project = studio_db.create_project(name="Initial Project", description="v1", user_id="1")
    project_id = project["id"]
    client = _make_studio_client(studio_db)

    resp_canonical = client.put(
        f"/api/v1/prompt-studio/projects/update/{project_id}",
        json={"name": "Renamed Canonical"},
    )
    assert resp_canonical.status_code == 200
    assert resp_canonical.json()["data"]["name"] == "Renamed Canonical"

    resp_compat = client.put(
        f"/api/v1/prompt-studio/projects/{project_id}",
        json={"name": "Renamed Compat"},
    )
    assert resp_compat.status_code == 200
    assert resp_compat.json()["data"]["name"] == "Renamed Compat"


def test_prompt_studio_test_cases_generate_route_binds_handler_not_rate_limiter() -> None:
    matching = [
        route
        for route in prompt_studio_test_cases.router.routes
        if getattr(route, "path", "").endswith("/generate") and "POST" in getattr(route, "methods", set())
    ]
    assert len(matching) == 1
    assert matching[0].endpoint is prompt_studio_test_cases.generate_test_cases


def test_prompt_studio_delete_prompt_soft_deletes_prompt_with_access_check(
    studio_db: PromptStudioDatabase,
) -> None:
    project = studio_db.create_project(name="Prompt Deletion Project", user_id="1")
    prompt = studio_db.create_prompt(
        project_id=project["id"],
        name="Disposable Prompt",
        system_prompt="System",
        user_prompt="User",
    )
    prompt_id = prompt["id"]
    client = _make_studio_client(studio_db)

    delete_resp = client.delete(f"/api/v1/prompt-studio/prompts/delete/{prompt_id}")
    assert delete_resp.status_code == 200
    assert delete_resp.json()["success"] is True
    assert studio_db.get_prompt(prompt_id) is None

    sync_rows = studio_db._execute(
        "SELECT operation FROM sync_log WHERE entity = ? AND entity_uuid = ?",
        ("prompt_studio_prompt", prompt["uuid"]),
    ).fetchall()
    operations = [row[0] if not isinstance(row, dict) else row["operation"] for row in sync_rows]
    assert "delete" in operations

    delete_missing = client.delete(f"/api/v1/prompt-studio/prompts/delete/{prompt_id}")
    assert delete_missing.status_code == 404


def test_prompt_studio_delete_prompt_returns_403_for_other_non_admin_user(
    studio_db: PromptStudioDatabase,
) -> None:
    project = studio_db.create_project(name="Private Prompt Project", user_id="owner-1")
    prompt = studio_db.create_prompt(
        project_id=project["id"],
        name="Owner Prompt",
        system_prompt="System",
        user_prompt="User",
    )
    other_client = _make_studio_client(
        studio_db,
        user_ctx={"user_id": "other-2", "client_id": "other_client", "is_admin": False},
    )

    resp = other_client.delete(f"/api/v1/prompt-studio/prompts/delete/{prompt['id']}")
    assert resp.status_code == 403
    assert studio_db.get_prompt(prompt["id"]) is not None


def test_prompt_studio_delete_prompt_permanent_detaches_child_versions_and_optimizations(
    studio_db: PromptStudioDatabase,
) -> None:
    project = studio_db.create_project(name="Permanent Delete FK Project", user_id="1")
    v1 = studio_db.create_prompt(
        project_id=project["id"],
        name="Versioned Prompt",
        system_prompt="System v1",
        user_prompt="User v1",
    )
    v2 = studio_db.create_prompt(
        project_id=project["id"],
        name="Versioned Prompt Child",
        system_prompt="System v2",
        user_prompt="User v2",
        parent_version_id=v1["id"],
    )
    opt = studio_db.create_optimization(
        project_id=project["id"],
        initial_prompt_id=v2["id"],
        optimizer_type="iterative",
        name="Opt referencing v1",
    )
    studio_db.update_optimization(opt["id"], {"optimized_prompt_id": v1["id"]})

    client = _make_studio_client(studio_db)
    resp = client.delete(f"/api/v1/prompt-studio/prompts/delete/{v1['id']}?permanent=true")
    assert resp.status_code == 200, resp.text
    assert resp.json()["data"]["permanent"] is True
    assert studio_db.get_prompt(v1["id"], include_deleted=True) is None

    remaining_v2 = studio_db.get_prompt(v2["id"])
    assert remaining_v2 is not None
    assert remaining_v2["parent_version_id"] is None


def test_prompt_studio_generate_test_cases_derives_description_from_prompt_id(
    studio_db: PromptStudioDatabase,
) -> None:
    project = studio_db.create_project(name="Generate Cases Project", user_id="1")
    prompt = studio_db.create_prompt(
        project_id=project["id"],
        name="Meeting Summarizer",
        system_prompt="Summarize action items concisely.",
        user_prompt="Transcript: {{transcript}}",
    )
    client = _make_studio_client(studio_db)

    resp = client.post(
        "/api/v1/prompt-studio/test-cases/generate",
        json={
            "project_id": project["id"],
            "prompt_id": prompt["id"],
            "num_cases": 3,
        },
    )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["success"] is True
    assert len(payload["data"]) == 3
