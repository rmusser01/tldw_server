"""The Prompt Studio compatibility routes share creation controls and preserve their envelopes."""

from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_projects

pytestmark = pytest.mark.integration
BASE = "/api/v1/prompt-studio"


@pytest.mark.parametrize("suffix", ["", "/"])
def test_project_quota_denial_precedes_creation(prompt_studio_dual_backend_client, monkeypatch, suffix: str) -> None:
    """A denied request must not create a project on either route."""
    _, client, db = prompt_studio_dual_backend_client
    name = f"Denied-{uuid4().hex}"

    async def deny(action: str, **kwargs: object) -> bool:
        assert action == "create_project"
        raise HTTPException(status_code=429, detail="Project quota exceeded")

    monkeypatch.setattr(prompt_studio_projects, "check_rate_limit", deny)
    response = client.post(f"{BASE}/projects{suffix}", json={"name": name}, follow_redirects=False)
    assert response.status_code == 429, response.text
    assert "Project quota exceeded" in response.text
    assert db.list_projects(user_id="test-user-123", search=name)["projects"] == []


@pytest.mark.parametrize("bare_first", [True, False])
def test_project_key_across_aliases(prompt_studio_dual_backend_client, monkeypatch, bare_first: bool) -> None:
    """A replay returns one project, wrapped only on the slash route."""
    _, client, db = prompt_studio_dual_backend_client
    create = Mock(wraps=db.create_project)
    monkeypatch.setattr(db, "create_project", create)
    name = f"Project-{uuid4().hex}"
    headers = {"Idempotency-Key": uuid4().hex}
    ids = []
    for suffix in ("", "/") if bare_first else ("/", ""):
        response = client.post(f"{BASE}/projects{suffix}", json={"name": name}, headers=headers, follow_redirects=False)
        assert response.status_code == 201, response.text
        body = response.json()
        assert ("data" in body) == bool(suffix)
        ids.append((body["data"] if suffix else body)["id"])
    create.assert_called_once()
    assert db.lookup_idempotency("project", headers["Idempotency-Key"], "test-user-123") == ids[0]
    projects = db.list_projects(user_id="test-user-123", search=name)["projects"]
    assert [project["id"] for project in projects] == [ids[0]]
    assert ids[0] == ids[1]


@pytest.mark.parametrize("bare_first", [True, False])
def test_prompt_key_across_aliases(prompt_studio_dual_backend_client, bare_first: bool) -> None:
    """The same authorized prompt is returned in the requested envelope."""
    _, client, db = prompt_studio_dual_backend_client
    project = client.post(f"{BASE}/projects/", json={"name": f"Project-{uuid4().hex}"})
    assert project.status_code == 201, project.text
    project_id = project.json()["data"]["id"]
    prompt = {"project_id": project_id, "name": "Summary", "system_prompt": "Summarize", "user_prompt": "{{text}}"}
    headers = {"Idempotency-Key": uuid4().hex}
    ids = []
    for suffix in ("", "/create") if bare_first else ("/create", ""):
        response = client.post(f"{BASE}/prompts{suffix}", json=prompt, headers=headers, follow_redirects=False)
        assert response.status_code == 201, response.text
        body = response.json()
        assert ("data" in body) == bool(suffix)
        ids.append((body["data"] if suffix else body)["id"])
    prompts = db.list_prompts(project_id, page=1, per_page=50)["prompts"]
    assert [item["id"] for item in prompts] == [ids[0]]
    assert ids[0] == ids[1]
