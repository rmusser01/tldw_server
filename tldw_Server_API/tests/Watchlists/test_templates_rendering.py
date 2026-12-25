import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user


pytestmark = pytest.mark.integration


@pytest.fixture()
def client_with_user(monkeypatch, tmp_path):
    async def override_user():
        return User(id=944, username="wluser", email="wl@example.com", is_active=True)

    base_dir = tmp_path / "test_user_dbs_template_rendering"
    base_dir.mkdir(parents=True, exist_ok=True)
    template_dir = tmp_path / "watchlist_templates"
    template_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(template_dir))
    # Keep version-selection assertions independent from auto-seeding behavior.
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "false")
    monkeypatch.setenv("TEST_MODE", "1")

    from fastapi import FastAPI
    from tldw_Server_API.app.core.config import API_V1_PREFIX
    from tldw_Server_API.app.api.v1.endpoints.watchlists import router as watchlists_router

    app = FastAPI()
    app.include_router(watchlists_router, prefix=f"{API_V1_PREFIX}")
    app.dependency_overrides[get_request_user] = override_user
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def _create_run(c: TestClient) -> int:
    source = c.post(
        "/api/v1/watchlists/sources",
        json={"name": "Feed", "url": "https://example.com/rss.xml", "source_type": "rss"},
    )
    assert source.status_code == 200, source.text
    source_id = source.json()["id"]

    job = c.post(
        "/api/v1/watchlists/jobs",
        json={"name": "Digest", "scope": {"sources": [source_id]}, "active": True},
    )
    assert job.status_code == 200, job.text
    job_id = job.json()["id"]

    run = c.post(f"/api/v1/watchlists/jobs/{job_id}/run")
    assert run.status_code == 200, run.text
    return run.json()["id"]


def test_watchlists_template_versions_and_render_selection(client_with_user: TestClient):
    c = client_with_user
    run_id = _create_run(c)

    first_payload = {
        "name": "daily_md",
        "format": "md",
        "content": "V1 {{ title }}",
        "description": "First draft",
    }
    r = c.post("/api/v1/watchlists/templates", json=first_payload)
    assert r.status_code == 200, r.text
    created = r.json()
    assert created["version"] == 1
    assert created["history_count"] == 0

    second_payload = {
        "name": "daily_md",
        "format": "md",
        "content": "V2 {{ title }}",
        "description": "Second draft",
        "overwrite": True,
    }
    r = c.post("/api/v1/watchlists/templates", json=second_payload)
    assert r.status_code == 200, r.text
    updated = r.json()
    assert updated["version"] == 2
    assert updated["history_count"] == 1
    assert updated["available_versions"] == [1, 2]

    r = c.get("/api/v1/watchlists/templates/daily_md")
    assert r.status_code == 200, r.text
    latest = r.json()
    assert latest["version"] == 2
    assert latest["content"].startswith("V2")

    r = c.get("/api/v1/watchlists/templates/daily_md", params={"version": 1})
    assert r.status_code == 200, r.text
    v1 = r.json()
    assert v1["version"] == 1
    assert v1["content"].startswith("V1")

    r = c.get("/api/v1/watchlists/templates/daily_md/versions")
    assert r.status_code == 200, r.text
    versions = r.json()["items"]
    assert [item["version"] for item in versions] == [1, 2]
    assert versions[-1]["is_current"] is True

    r = c.post(
        "/api/v1/watchlists/outputs",
        json={"run_id": run_id, "template_name": "daily_md", "template_version": 1, "temporary": True},
    )
    assert r.status_code == 200, r.text
    output = r.json()
    assert output["metadata"]["template_name"] == "daily_md"
    assert output["metadata"]["template_source"] == "watchlists_templates"
    assert output["metadata"]["template_version"] == 1
    assert output["content"].startswith("V1")


@pytest.mark.parametrize("content", ["{{ 1 / 0 }}", "{% for item in items %}", "{{ title() }}"])
def test_failed_template_warns_in_preview_and_never_creates_an_output(client_with_user, content):
    run_id = _create_run(client_with_user)
    preview = client_with_user.post(
        "/api/v1/watchlists/templates/preview", json={"run_id": run_id, "format": "md", "content": content},
    )
    assert preview.status_code == 200, preview.text
    assert preview.json()["warnings"] == ["Template rendering failed"]
    assert preview.json()["rendered"] == ""

    saved = client_with_user.post(
        "/api/v1/watchlists/templates", json={"name": "broken", "format": "md", "content": content},
    )
    assert saved.status_code == 200, saved.text
    output = client_with_user.post(
        "/api/v1/watchlists/outputs", json={"run_id": run_id, "template_name": "broken"},
    )
    assert output.status_code == 400, output.text
    assert output.json()["detail"] == "template_render_failed"
    listing = client_with_user.get("/api/v1/watchlists/outputs")
    assert listing.status_code == 200, listing.text
    assert listing.json()["items"] == []


def test_generated_summaries_reach_grouped_items(client_with_user, monkeypatch):
    async def summarize(items, **kwargs):
        return [dict(item, llm_summary="Generated digest") for item in items]

    async def allow_quota(*args, **kwargs):
        return None

    from tldw_Server_API.app.api.v1.endpoints import watchlists

    monkeypatch.setattr(watchlists, "enforce_llm_quota_on_own_key", allow_quota)
    monkeypatch.setattr(watchlists._outputs_service, "summarize_items_for_output", summarize)
    run_id = _create_run(client_with_user)
    content = '{% for group in groups %}{% for item in group["items"] %}{{ item.llm_summary }}{% endfor %}{% endfor %}'
    saved = client_with_user.post(
        "/api/v1/watchlists/templates", json={"name": "grouped", "format": "md", "content": content},
    )
    assert saved.status_code == 200, saved.text
    output = client_with_user.post(
        "/api/v1/watchlists/outputs",
        json={
            "run_id": run_id, "template_name": "grouped", "grouping": {"group_by": "source"},
            "summarize": True, "llm_provider": "openai",
        },
    )
    assert output.status_code == 200, output.text
    assert "Generated digest" in output.json()["content"]


def test_accounts_have_independent_templates_and_output_history(client_with_user, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ import settings as auth_settings

    monkeypatch.setattr(auth_settings.get_settings(), "AUTH_MODE", "multi_user")
    client = client_with_user
    path = "/api/v1/watchlists/templates"
    payload = {"name": "digest", "content": "first", "composer_ast": {"title": "private"}}
    assert client.post(path, json=payload).status_code == 200
    assert client.post(path, json={**payload, "content": "second", "overwrite": True}).status_code == 200
    alice = client.app.dependency_overrides[get_request_user]

    async def bob():
        return User(id=945, username="second", email="second@example.com", is_active=True)

    client.app.dependency_overrides[get_request_user] = bob
    assert "digest" not in {item["name"] for item in client.get(path).json()["items"]}
    for suffix in ("", "?version=1", "/versions"):
        assert client.get(f"{path}/digest{suffix}").status_code == 404
    assert client.delete(f"{path}/digest").status_code == 404
    render = {"run_id": _create_run(client), "template_name": "digest", "temporary": True}
    outputs = "/api/v1/watchlists/outputs"
    assert client.post(outputs, json=render).json()["detail"] == "template_not_found"
    mine = client.post(path, json={"name": "digest", "content": "Bob"})
    assert mine.json()["version"] == 1
    assert mine.json().get("composer_ast") is None
    assert client.post(outputs, json=render).json()["content"] == "Bob"
    assert client.delete(f"{path}/digest").status_code == 200
    client.app.dependency_overrides[get_request_user] = alice
    assert client.get(f"{path}/digest?version=1").json()["content"] == "first"
    latest = client.get(f"{path}/digest").json()
    assert latest["content"] == "second"
    assert latest["composer_ast"] == payload["composer_ast"]


def test_ownerless_templates_are_reversible_and_cannot_replace_published_defaults(
    client_with_user, monkeypatch, tmp_path
):
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings

    mode = get_settings()
    root = tmp_path / "watchlist_templates"
    (root / "old.md").write_text("owner unknown", encoding="utf-8")
    (root / "briefing_markdown.md").write_text("untrusted", encoding="utf-8")
    client = client_with_user
    path = "/api/v1/watchlists/templates"
    monkeypatch.setattr(mode, "AUTH_MODE", "multi_user")
    assert client.get(f"{path}/old").status_code == 404
    assert "{{ title }}" in client.get(f"{path}/briefing_markdown").json()["content"]
    assert client.get(f"{path}/briefing_markdown/versions").json()["items"][0]["version"] == 1
    assert client.get(f"{path}/briefing_markdown?version=2").status_code == 404
    for name in ("briefing_markdown", "grouped_briefing_markdown"):
        assert client.get(f"{path}/{name}").status_code == 200
        assert client.delete(f"{path}/{name}").status_code == 403
        assert client.post(path, json={"name": name, "content": "x", "overwrite": True}).status_code == 403
    assert client.post(path, json={"name": "old", "content": "private"}).status_code == 200
    monkeypatch.setattr(mode, "AUTH_MODE", "single_user")
    assert client.get(f"{path}/old").json()["content"] == "owner unknown"
    assert client.post(path, json={"name": "old", "content": "local", "overwrite": True}).status_code == 200
    assert client.get(f"{path}/old?version=1").json()["content"] == "owner unknown"
    assert client.delete(f"{path}/old").status_code == 200
    monkeypatch.setattr(mode, "AUTH_MODE", "multi_user")
    assert client.get(f"{path}/old").json()["content"] == "private"


def test_load_owned_template_preserves_invalid_name_400_and_does_not_mask_path_errors(
    client_with_user, monkeypatch, tmp_path
):
    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.endpoints import watchlists as watchlists_ep
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.exceptions import InvalidTemplatePathError

    monkeypatch.setattr(get_settings(), "AUTH_MODE", "multi_user")
    user = User(id=945, username="owner", email="owner@example.com", is_active=True)

    # >64-char name passes endpoint regex but raises InvalidTemplateNameError in template_store -> HTTP 400.
    long_name = "a" * 65
    with pytest.raises(HTTPException) as exc_info:
        watchlists_ep._load_owned_template(user, long_name, None)
    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "invalid_template_name"

    # Symlinked .owners raises InvalidTemplatePathError and must not be masked as invalid_template_name.
    root = tmp_path / "watchlist_templates"
    escaped = tmp_path / "outside_owners"
    escaped.mkdir()
    (root / ".owners").symlink_to(escaped)
    with pytest.raises(InvalidTemplatePathError):
        watchlists_ep._load_owned_template(user, "custom_tpl", None)
