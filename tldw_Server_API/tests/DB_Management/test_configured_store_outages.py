"""Content-store routing observed from the owning API dependencies and service factories."""

import configparser
import socket
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.Watchlists_DB_Deps import get_watchlists_db_for_user
from tldw_Server_API.app.core.DB_Management import (
    Collections_DB,
    DB_Manager,
    Evaluations_DB,
    Watchlists_DB,
    content_backend,
)
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.media_db.runtime import defaults
from tldw_Server_API.app.core.Evaluations.recipe_runs_service import get_recipe_runs_service_for_user
from tldw_Server_API.app.core.Evaluations.synthetic_eval_service import get_synthetic_eval_service_for_user
from tldw_Server_API.app.core.Workflows import research_wait_bridge as bridge

pytestmark = pytest.mark.unit


@pytest.fixture
def routing(monkeypatch, tmp_path):
    """Supply the same configuration to per-request DALs and the process's workflow runtime."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("EVALUATIONS_TEST_DB_PATH", str(tmp_path / "evaluations.db"))
    monkeypatch.setenv("EVALS_ABTEST_PERSISTENCE", "disabled")
    monkeypatch.setattr(DB_Manager, "single_user_workflows_path", tmp_path / "workflow.db")
    monkeypatch.setattr(content_backend, "_cached_backend", None)
    monkeypatch.setattr(content_backend, "_cached_backend_signature", None)
    monkeypatch.setattr(defaults, "content_db_backend", None)
    monkeypatch.setattr(DB_Manager, "_CONTENT_DB_BACKEND", None)
    config = configparser.ConfigParser()
    config.add_section("Database")
    config["Database"]["pg_pool_timeout"] = "1"
    for module in (Collections_DB, Watchlists_DB, Evaluations_DB):
        monkeypatch.setattr(module, "load_comprehensive_config", lambda: config)
    monkeypatch.setattr(defaults, "single_user_config", config)
    monkeypatch.setattr(defaults, "postgres_content_mode", False)
    # DB_Manager mirrors the runtime after resolving it. Restore mirrors even on failure.
    for name in ("single_user_config", "content_db_settings", "_POSTGRES_CONTENT_MODE", "single_user_db_path"):
        if hasattr(DB_Manager, name):
            monkeypatch.setattr(DB_Manager, name, getattr(DB_Manager, name))

    def select(mode, source="ini"):
        monkeypatch.delenv("TLDW_CONTENT_DB_BACKEND", raising=False)
        config["Database"]["type"] = mode if source == "ini" else "sqlite"
        if source == "env":
            monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", mode)
        defaults.postgres_content_mode = (
            content_backend.load_content_db_settings(config).backend_type == BackendType.POSTGRESQL
        )

    yield select
    content_backend.clear_cached_backend()


@pytest.mark.parametrize("source", ["ini", "env"])
@pytest.mark.parametrize("failure", ["exception", "missing"])
async def test_configured_outage_rejects_new_handles_and_preserves_local_absence(
    routing, monkeypatch, tmp_path, source, failure
):
    routing("postgresql", source)
    local_opens = []
    original = DatabaseBackendFactory.create_backend

    def unavailable(config):
        if config.backend_type == BackendType.SQLITE:
            local_opens.append(config.sqlite_path)
            return original(config)
        if failure == "missing":
            return None
        raise RuntimeError("simulated PostgreSQL outage")

    monkeypatch.setattr(DatabaseBackendFactory, "create_backend", staticmethod(unavailable))
    owner = SimpleNamespace(id=41)
    for dependency in (get_collections_db_for_user, get_watchlists_db_for_user):
        with pytest.raises(HTTPException) as error:
            await dependency(owner)
        assert error.value.status_code >= 500
    for factory in (get_recipe_runs_service_for_user, get_synthetic_eval_service_for_user):
        with pytest.raises(DatabaseError, match="PostgreSQL"):
            factory(41)
    with pytest.raises(RuntimeError, match="PostgreSQL"):
        DB_Manager.create_workflows_database()
    assert local_opens == []
    assert list(tmp_path.rglob("*.db")) == []


async def test_research_resume_bridge_reports_store_failure_without_opening_local_history(
    routing, monkeypatch, tmp_path
):
    from unittest.mock import Mock

    routing("postgresql")
    monkeypatch.setattr(defaults, "get_content_backend", lambda config: None)
    failure_log = Mock()
    monkeypatch.setattr(bridge.logger, "exception", failure_log)
    assert (
        await bridge.resume_workflows_waiting_on_research_checkpoint(
            research_run_id="research", checkpoint_id="checkpoint", owner_user_id="41"
        )
        == 0
    )
    assert failure_log.call_count == 1
    assert "Failed to deliver research checkpoint" in failure_log.call_args.args[0]
    assert not (tmp_path / "workflow.db").exists()


@pytest.mark.postgres
@pytest.mark.parametrize("source", ["ini", "env"])
async def test_recovery_reopens_the_original_postgres_state(routing, monkeypatch, tmp_path, pg_temp_db, source):
    routing("postgresql", source)
    monkeypatch.setenv("TLDW_CONTENT_PG_DSN", pg_temp_db["dsn"])
    owner = SimpleNamespace(id=41)
    collections = await get_collections_db_for_user(owner)
    watchlists = await get_watchlists_db_for_user(owner)
    recipe = get_recipe_runs_service_for_user(41).db
    synthetic = get_synthetic_eval_service_for_user(41).db
    workflows = bridge._build_workflows_db()
    assert {
        collections.backend_type,
        watchlists.backend.backend_type,
        recipe.backend_type,
        synthetic.backend_type,
        workflows.backend_type,
    } == {BackendType.POSTGRESQL}
    output = collections.create_output_artifact(
        type_="briefing", title="Original", format_="md", storage_path="original.md"
    )
    feed = watchlists.create_source(name="Original", url="https://example.test/strict", source_type="rss")
    dataset_id = recipe.create_dataset("Original", [], created_by="41")
    workflows.create_run("original", "default", "41", {})
    workflows.upsert_research_wait_link(
        wait_id="original-wait",
        tenant_id="default",
        workflow_run_id="original",
        step_id="wait",
        research_run_id="research",
        checkpoint_id="checkpoint",
        checkpoint_type="sources_review",
        wait_status="waiting",
        wait_payload={},
        active_poll_seconds=1,
    )
    # Lose the current factory generation, as on a worker restart. Existing higher-level handles must
    # also fail the refresh instead of committing elsewhere or forgetting their shared backend.
    active = collections.backend
    with monkeypatch.context() as down:
        down.setattr(content_backend, "_cached_backend", None)
        down.setattr(content_backend, "_cached_backend_signature", None)
        down.setattr(defaults, "content_db_backend", None)

        def refuse(config):
            raise RuntimeError("simulated PostgreSQL outage")

        down.setattr(DatabaseBackendFactory, "create_backend", staticmethod(refuse))
        for read in (
            lambda: collections.get_output_artifact(output.id),
            lambda: watchlists.get_source(feed.id),
            lambda: recipe.get_dataset(dataset_id),
            lambda: synthetic.get_dataset(dataset_id),
        ):
            with pytest.raises(DatabaseError, match="PostgreSQL"):
                read()
        with pytest.raises(RuntimeError, match="PostgreSQL"):
            bridge._build_workflows_db()
        # An explicit backend still identifies the original store during a default resolver outage.
        assert (
            Collections_DB.CollectionsDatabase.from_backend(41, active).get_output_artifact(output.id).title
            == "Original"
        )
        assert Watchlists_DB.WatchlistsDatabase(41, backend=active).get_source(feed.id).name == "Original"
        assert Evaluations_DB.EvaluationsDatabase(None, backend=active).get_dataset(dataset_id)["name"] == "Original"
        assert DB_Manager.create_workflows_database(backend=active).get_run("original").user_id == "41"
    content_backend.clear_cached_backend()
    monkeypatch.setattr(defaults, "content_db_backend", None)
    assert collections.backend is not active
    assert collections.get_output_artifact(output.id).title == "Original"
    assert watchlists.get_source(feed.id).name == "Original"
    assert synthetic.get_dataset(dataset_id)["name"] == "Original"
    assert get_recipe_runs_service_for_user(41).db.get_dataset(dataset_id)["name"] == "Original"
    workflow_reopened = DB_Manager.create_workflows_database()
    assert (
        workflow_reopened.get_research_wait_link(workflow_run_id="original", step_id="wait")["wait_id"]
        == "original-wait"
    )
    assert list(tmp_path.rglob("*.db")) == []


@pytest.mark.parametrize("read_only", [True, False])
def test_audio_purge_requires_existing_catalog(routing, read_only: bool) -> None:
    """Opening the Audio Studio purge catalog must not create missing storage."""
    routing("sqlite")
    with pytest.raises(KeyError, match="audio_studio_project_not_found"):
        with Collections_DB.CollectionsDatabase.existing_for_audio_studio_purge(41, read_only=read_only):
            pytest.fail("Opened an absent catalog")
    assert not Collections_DB.DatabasePaths.get_media_db_path(41).exists()


async def test_sqlite_routes_and_explicit_handles_survive_unavailable_shared_configuration(
    routing, monkeypatch, tmp_path
):
    routing("sqlite")
    owner = SimpleNamespace(id=41)
    cdb = await get_collections_db_for_user(owner)
    wdb = await get_watchlists_db_for_user(owner)
    output = cdb.create_output_artifact(type_="briefing", title="Local", format_="md", storage_path="local.md")
    feed = wdb.create_source(name="Local", url="https://example.test/local", source_type="rss")
    eval_db = get_synthetic_eval_service_for_user(41).db
    dataset = eval_db.create_dataset("Local", [])
    workflow_path = tmp_path / "explicit-workflow.db"
    flow = DB_Manager.create_workflows_database(db_path=workflow_path)
    flow.create_run("local", "default", "41", {})
    flow.close()

    local = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(workflow_path))
    )
    routing("postgresql")

    def refuse(config):
        pytest.fail("An explicitly supplied handle should not resolve configured PostgreSQL")

    monkeypatch.setattr(content_backend.DatabaseBackendFactory, "create_backend", staticmethod(refuse))
    assert (
        Collections_DB.CollectionsDatabase.from_backend(41, cdb.backend).get_output_artifact(output.id).title == "Local"
    )
    assert Watchlists_DB.WatchlistsDatabase(41, backend=wdb.backend).get_source(feed.id).name == "Local"
    assert (
        Evaluations_DB.EvaluationsDatabase(str(tmp_path / "evaluations.db"), backend=local).get_dataset(dataset)["name"]
        == "Local"
    )
    assert DB_Manager.create_workflows_database(db_path=workflow_path, backend=local).get_run("local").user_id == "41"


@pytest.mark.postgres
@pytest.mark.parametrize("source", ["ini", "env"])
def test_http_watchlist_and_file_writes_fail_during_connection_loss(routing, monkeypatch, tmp_path, pg_temp_db, source):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.endpoints import files, watchlists
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
    from tldw_Server_API.app.core.Watchlists import feed_validation

    async def read_feed(url: str, tenant_id: str) -> tuple[bytes, str]:
        """Keep RSS validation real without contacting a publisher during the outage."""
        return b'<rss version="2.0"><channel><title>Original</title></channel></rss>', "application/rss+xml"

    monkeypatch.setattr(feed_validation, "_read_feed_document", read_feed)
    routing("postgresql", source)
    monkeypatch.setenv("TLDW_CONTENT_PG_DSN", pg_temp_db["dsn"])
    app = FastAPI()
    app.include_router(files.router)
    app.include_router(watchlists.router)
    app.dependency_overrides[get_request_user] = lambda: User(id=41, username="user", is_active=True)
    source_input = {"name": "Original", "url": "https://example.test/original", "source_type": "rss"}
    artifact_input = {
        "file_type": "markdown_table",
        "title": "Original",
        "options": {"persist": True},
        "payload": {"columns": ["x"], "rows": [["y"]]},
    }
    with TestClient(app) as client:
        original_source = client.post("/watchlists/sources", json=source_input)
        assert original_source.is_success, original_source.text
        original_file = client.post("/files/create", json=artifact_input)
        assert original_file.is_success, original_file.text
        file_id = original_file.json()["artifact"]["file_id"]
        source_id = original_source.json()["id"]
        # File creation also initializes the independent per-user personalization database.
        before_outage = set(tmp_path.rglob("*.db"))
        assert not Collections_DB.DatabasePaths.get_media_db_path(41).exists()

        # A bound, non-listening socket reserves a deterministic local port where PostgreSQL cannot accept connections.
        with socket.socket() as closed_port, monkeypatch.context() as down:
            closed_port.bind(("127.0.0.1", 0))
            port = closed_port.getsockname()[1]
            down.setenv("TLDW_CONTENT_PG_DSN", f"postgresql://unavailable@127.0.0.1:{port}/missing?connect_timeout=1")
            outage_answers = [
                client.post("/watchlists/sources", json={**source_input, "url": "https://example.test/outage"}),
                client.post("/files/create", json={**artifact_input, "title": "Outage"}),
                client.get(f"/watchlists/sources/{source_id}"),
                client.get(f"/files/{file_id}"),
            ]
            assert [(answer.status_code, answer.json()) for answer in outage_answers] == [
                (503, {"detail": "database_unavailable"})
            ] * 4

        assert client.get(f"/files/{file_id}").json()["artifact"]["title"] == "Original"
        assert client.get(f"/watchlists/sources/{source_id}").json()["name"] == "Original"
        assert client.get("/watchlists/sources").json()["total"] == 1
    assert set(tmp_path.rglob("*.db")) == before_outage
