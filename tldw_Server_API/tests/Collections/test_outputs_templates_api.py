import importlib
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.config import settings


pytestmark = pytest.mark.unit


@pytest.fixture()
def client_with_user(monkeypatch):
    async def override_user():
        return User(id=123, username="tester", email=None, is_active=True)

    # Use full app profile for Collections/outputs endpoints
    monkeypatch.setenv("MINIMAL_TEST_APP", "0")
    monkeypatch.setenv("ULTRA_MINIMAL_APP", "0")
    monkeypatch.setenv("ROUTES_ENABLE", "outputs-templates")

    base_dir = Path.cwd() / "Databases" / "test_outputs_templates_api"
    shutil.rmtree(base_dir, ignore_errors=True)
    base_dir.mkdir(parents=True, exist_ok=True)
    prev_base_dir = settings.get("USER_DB_BASE_DIR")
    settings.USER_DB_BASE_DIR = str(base_dir)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))

    from tldw_Server_API.app import main as app_main

    importlib.reload(app_main)
    fastapi_app = app_main.app

    fastapi_app.dependency_overrides[get_request_user] = override_user
    try:
        with TestClient(fastapi_app) as client:
            yield client
    finally:
        fastapi_app.dependency_overrides.clear()
        if prev_base_dir is not None:
            settings.USER_DB_BASE_DIR = prev_base_dir
        else:
            try:
                del settings.USER_DB_BASE_DIR
            except AttributeError:
                pass


def test_templates_crud_and_preview(client_with_user):

    client = client_with_user

    # Create
    payload = {
        "name": "daily-brief",
        "type": "newsletter_markdown",
        "format": "md",
        "body": "# Hello {{ date }}\n",
        "description": "Daily brief template",
        "is_default": True,
    }
    r = client.post("/api/v1/outputs/templates", json=payload)
    assert r.status_code == 200, r.text
    created = r.json()
    assert created["name"] == "daily-brief"
    tid = created["id"]

    # List
    r = client.get("/api/v1/outputs/templates")
    assert r.status_code == 200, r.text
    lst = r.json()
    assert lst["total"] >= 1
    assert lst["pagination"]["total"] >= 1
    assert lst["pagination"]["limit"] == 50
    assert lst["pagination"]["offset"] == 0
    assert lst["has_more"] == lst["pagination"]["has_more"]
    assert lst["next_offset"] == lst["pagination"]["next_offset"]
    assert any(t["name"] == "daily-brief" for t in lst["items"])

    # Get
    r = client.get(f"/api/v1/outputs/templates/{tid}")
    assert r.status_code == 200
    got = r.json()
    assert got["id"] == tid
    assert got["format"] == "md"

    # Update
    r = client.patch(f"/api/v1/outputs/templates/{tid}", json={"description": "Updated"})
    assert r.status_code == 200
    upd = r.json()
    assert upd["description"] == "Updated"

    # Preview (returns body as-is for now)
    r = client.post(f"/api/v1/outputs/templates/{tid}/preview", json={"template_id": tid, "item_ids": [1]})
    assert r.status_code == 200
    prev = r.json()
    assert prev["rendered"].startswith("# Hello ")

    # Delete
    r = client.delete(f"/api/v1/outputs/templates/{tid}")
    assert r.status_code == 200
    assert r.json().get("success") is True

    # Get after delete -> 404
    r = client.get(f"/api/v1/outputs/templates/{tid}")
    assert r.status_code == 404


def test_inline_preview_rejects_unrenderable_template(client_with_user):
    created = client_with_user.post("/api/v1/outputs/templates", json={
        "name": "preview-error", "type": "newsletter_markdown", "format": "md", "body": "{{ items() }}",
    })
    assert created.status_code == 200, created.text
    template_id = created.json()["id"]
    response = client_with_user.post(
        f"/api/v1/outputs/templates/{template_id}/preview", json={"template_id": template_id, "data": {"items": []}},
    )
    assert response.status_code == 422
    assert response.json()["detail"] == "render_failed"


def test_outputs_templates_api_rejects_reserved_watchlist_metadata_in_multi_user(tmp_path, monkeypatch):
    from fastapi import FastAPI

    from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
    from tldw_Server_API.app.api.v1.endpoints import outputs_templates as outputs_templates_ep
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase

    monkeypatch.setattr(get_settings(), "AUTH_MODE", "multi_user")
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "false")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))

    db = CollectionsDatabase.for_user(user_id=123)
    app = FastAPI()
    app.include_router(outputs_templates_ep.router, prefix="/api/v1")

    async def override_user():
        return User(id=123, username="tester", email="tester@example.com", is_active=True)

    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[get_collections_db_for_user] = lambda: db

    with TestClient(app) as client:
        create_resp = client.post(
            "/api/v1/outputs/templates",
            json={
                "name": "reserved-meta-create",
                "type": "newsletter_markdown",
                "format": "md",
                "body": "# Body",
                "metadata": {"seeded_from": "watchlists_templates"},
            },
        )
        assert create_resp.status_code == 400
        assert create_resp.json()["detail"] == "reserved_template_metadata"

        ok_resp = client.post(
            "/api/v1/outputs/templates",
            json={
                "name": "editable-meta-template",
                "type": "newsletter_markdown",
                "format": "md",
                "body": "# Original",
            },
        )
        assert ok_resp.status_code == 200, ok_resp.text
        tid = ok_resp.json()["id"]

        patch_resp = client.patch(
            f"/api/v1/outputs/templates/{tid}",
            json={"body": "# Mutated", "metadata": {"seeded_from": "watchlists_templates"}},
        )
        assert patch_resp.status_code == 400
        assert patch_resp.json()["detail"] == "reserved_template_metadata"

        fetched = client.get(f"/api/v1/outputs/templates/{tid}")
        assert fetched.status_code == 200
        assert fetched.json()["body"] == "# Original"
