"""Exercise owner and device binding through real Prompt Studio request leases."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from tldw_Server_API.app.api.v1.API_Deps import prompt_studio_deps as deps
from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_prompts as endpoint
from tldw_Server_API.app.core.DB_Management.backends.pg_rls_policies import ensure_prompt_studio_rls
from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import DatabaseError, PromptStudioDatabase
from tldw_Server_API.app.core.Prompt_Management.prompt_studio import quota_config
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.prompt_executor import PromptExecutor

pytestmark = pytest.mark.integration


@pytest.fixture
def shared_store(pg_restricted_backend, monkeypatch, tmp_path):
    """Use one PostgreSQL database and path so the path cannot stand in for identity."""
    deps.shutdown_prompt_studio_deps()
    monkeypatch.setattr(deps, "_get_prompt_studio_db_path_for_user", lambda _: tmp_path / "shared.db")
    monkeypatch.setattr(deps, "get_content_backend_instance", lambda: pg_restricted_backend)
    try:
        yield pg_restricted_backend
    finally:
        deps.shutdown_prompt_studio_deps()


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_managed_requests_keep_the_authenticated_tenant_across_devices(shared_store, monkeypatch):
    assert ensure_prompt_studio_rls(shared_store)  # nosec B101 - Require actual policy installation.
    monkeypatch.setattr(deps, "is_test_mode", lambda: False)
    monkeypatch.setattr(quota_config, "apply_prompt_studio_quota_policy", AsyncMock())
    projects = {"41": set(), "42": set()}
    for owner, label in (("41", None), ("42", None), ("41", "42"), ("42", "tablet"), ("41", None)):
        user = SimpleNamespace(id=int(owner), is_active=True, roles=[], permissions=[])
        monkeypatch.setattr(deps, "get_request_user", AsyncMock(return_value=user))
        request = Request({"type": "http", "method": "POST", "path": "/", "headers": []})
        context = await deps.get_prompt_studio_user(request, x_client_id=label)
        with deps.managed_prompt_studio_db(context) as db:
            tenant = db.get_connection().execute("SELECT current_setting('app.current_user_id')").fetchone()[0]
            assert tenant == owner  # nosec B101 - Exercise the committed PostgreSQL guard.
            project = db.create_project(f"Project {len(projects[owner])}", user_id=owner)
            projects[owner].add(project["id"])
            assert project["client_id"] == (label or "web")  # nosec B101 - Check attribution on the stored row.
            visible = db.list_projects()["projects"]
            assert {p["id"] for p in visible} == projects[owner]  # nosec B101 - No application owner filter.


@pytest.mark.parametrize("backend", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def test_new_versions_use_the_writing_device(request, backend, tmp_path):
    pg = request.getfixturevalue("pg_restricted_backend") if backend == "postgres" else None
    if pg:
        assert ensure_prompt_studio_rls(pg)  # nosec B101 - Check writes under real policies.
    path = tmp_path / "versions.db"
    web = PromptStudioDatabase(path, "web", tenant_user_id="41", backend=pg)
    try:
        project = web.create_project("Versions", user_id="41")
        first = web.create_prompt(project["id"], "Example", user_prompt="Original")
    finally:
        web.close()
    tablet = PromptStudioDatabase(path, "tablet", tenant_user_id="41", backend=pg)
    try:
        second = tablet.create_prompt_version(first["id"], change_description="Edit", user_prompt="Revision")
        third = tablet.create_prompt_version(second["id"], change_description="Import", client_id="importer")
        restored = tablet.revert_prompt_to_version(third["id"], 1)
        labels = [tablet.get_prompt(row["id"])["client_id"] for row in (first, second, third, restored)]
        assert labels == ["web", "tablet", "importer", "tablet"]  # nosec B101 - Keep explicit attribution too.
    finally:
        tablet.close()


@pytest.mark.postgres
def test_failed_tenant_setup_stops_before_project_read_and_resets_session(shared_store, monkeypatch):
    with deps.managed_prompt_studio_db({"user_id": "41", "client_id": "web"}) as db:
        db.close_connection()
        apply = db._impl._apply_tenant_session
        returned = []

        def fail_after_commit(raw):
            apply(raw)
            returned.append(raw)
            raise DatabaseError("setup failed")

        with monkeypatch.context() as patch:
            patch.setattr(db._impl, "_apply_tenant_session", fail_after_commit)
            execute = Mock(wraps=shared_store.execute)
            patch.setattr(shared_store, "execute", execute)
            with pytest.raises(DatabaseError, match="setup failed"):
                db.list_projects()
            execute.assert_not_called()

        pool = shared_store.get_pool()
        borrowed = []
        try:
            for _ in range(shared_store.config.pool_size):
                conn = pool.get_connection()
                borrowed.append(conn)
                if conn is returned[0]:
                    break
            assert borrowed[-1] is returned[0]  # nosec B101 - Check the same physical session.
            assert not conn.execute("SELECT current_setting('app.current_user_id', true) AS owner").fetchone()["owner"]  # nosec B101 - No stale owner.
        finally:
            for conn in borrowed:
                pool.return_connection(conn)


@pytest.mark.postgres
def test_simple_execution_checks_live_stored_project_without_rls(shared_store, monkeypatch):
    actors = [
        {"user_id": owner, "client_id": "web", "is_authenticated": True, "is_admin": False}
        for owner in ("41", "42")
    ]
    prompts = []
    for actor in actors:
        with deps.managed_prompt_studio_db(actor) as db:
            project = db.create_project("Sample", user_id=actor["user_id"])
            prompts.append(db.create_prompt(project["id"], "Question", user_prompt="Owner " + actor["user_id"]))
    with deps.managed_prompt_studio_db(actors[1]) as db:
        assert db.get_prompt(prompts[0]["id"])  # nosec B101 - Confirm that storage alone would allow the lookup.

    runtime = SimpleNamespace(
        resolve=AsyncMock(return_value=SimpleNamespace(api_key=None, app_config={}, credentials_resolved=True)),
        close=AsyncMock(),
    )
    provider = AsyncMock(return_value={"content": "answer", "tokens": 3})
    monkeypatch.setattr(endpoint, "ProviderCredentialRuntime", Mock(return_value=runtime))
    monkeypatch.setattr(PromptExecutor, "_call_llm", provider)
    app = FastAPI()
    app.include_router(endpoint.router)
    payload = {"prompt_id": prompts[0]["id"], "provider": "ollama", "model": "synthetic"}
    with TestClient(app) as client:
        def execute_as(actor):
            app.dependency_overrides[deps.get_prompt_studio_user] = lambda: actor
            return client.post("/api/v1/prompt-studio/prompts/execute", json=payload)

        assert execute_as(actors[1]).status_code == 403  # nosec B101 - A second owner cannot execute this prompt.
        runtime.resolve.assert_not_awaited()
        provider.assert_not_awaited()
        for actor in (actors[0], {**actors[1], "is_admin": True}):
            response = execute_as(actor)
            assert response.status_code == 200  # nosec B101 - Keep the authorized response.
            assert response.json()["output"] == "answer"  # nosec B101 - Ensure real executor output is returned.
            assert provider.await_args.kwargs["prompt"] == "Owner 41"  # nosec B101 - Check the rendered stored prompt.
        assert provider.await_count == 2  # nosec B101 - Exactly one call per authorized request.

        # Model the second lookup returning a row outside the authorized project.
        with monkeypatch.context() as patch:
            moved = {**prompts[0], "project_id": prompts[1]["project_id"]}
            patch.setattr(PromptStudioDatabase, "get_prompt", lambda self, prompt_id: moved)
            provider.reset_mock()
            assert execute_as(actors[0]).status_code == 404  # nosec B101 - The executor must enforce the checked project.
            provider.assert_not_awaited()

        async def delete_during_resolution(*args, **kwargs):
            with deps.managed_prompt_studio_db(actors[0]) as db:
                db.delete_prompt(prompts[0]["id"])
            return runtime.resolve.return_value

        runtime.resolve.side_effect = delete_during_resolution
        provider.reset_mock()
        assert execute_as(actors[0]).status_code == 404  # nosec B101 - Deletion during resolution is a missing prompt.
        runtime.resolve.reset_mock()
        assert execute_as(actors[0]).status_code == 404  # nosec B101 - Deleted before request.
        payload["prompt_id"] = max(p["id"] for p in prompts) + 1
        assert execute_as(actors[0]).status_code == 404  # nosec B101 - Never existed.
        provider.assert_not_awaited()
        runtime.resolve.assert_not_awaited()
