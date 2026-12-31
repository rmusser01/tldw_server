"""A request that finds no PostgreSQL connection answers 503, through the handlers the real app registers."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient

from tldw_Server_API.app import main as app_main
from tldw_Server_API.app.api.v1.endpoints import (
    acp_schedules,
    chat_dictionaries,
    collections_feeds,
    scheduler_workflows,
)
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, ConnectionUnavailableError, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.media_db.errors import MediaConnectionUnavailableError
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB
from tldw_Server_API.app.services import workflows_scheduler

WORKFLOWS = "/api/v1/scheduler/workflows"
ACP = "/api/v1/acp/schedules"
DRIVER_TEXT = "couldn't get a connection after 2.00 sec host=db.internal"
SCHEDULE_REQUESTS = [
    ("GET", WORKFLOWS, None),
    ("POST", WORKFLOWS, {"cron": "0 9 * * *", "timezone": "UTC"}),
    ("GET", f"{WORKFLOWS}/s1", None),
    ("PATCH", f"{WORKFLOWS}/s1", {"name": "Renamed"}),
    ("DELETE", f"{WORKFLOWS}/s1", None),
    ("POST", f"{WORKFLOWS}/s1/run-now", None),
    ("POST", f"{WORKFLOWS}/admin/rescan", None),
    ("GET", ACP, None),
    ("POST", ACP, {"name": "Daily", "cron": "0 9 * * *", "prompt": "Summarize"}),
    ("PUT", f"{ACP}/s1", {"name": "Renamed"}),
    ("DELETE", f"{ACP}/s1", None),
]


@pytest.fixture
def app():
    app = FastAPI(exception_handlers=dict(app_main.app.exception_handlers))
    app.include_router(scheduler_workflows.router)
    app.include_router(acp_schedules.router, prefix="/api/v1")
    app.include_router(collections_feeds.router, prefix="/api/v1")
    app.include_router(chat_dictionaries.router, prefix="/api/v1/chat")
    app.dependency_overrides[acp_schedules.get_request_user] = lambda: User(id=1, username="owner", is_active=True)
    app.dependency_overrides[scheduler_workflows.get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=1, roles=["admin"], is_admin=True
    )
    return app


@pytest.fixture
def client(app):
    return TestClient(app, raise_server_exceptions=False)


def _use_failing_scheduler(monkeypatch, error):
    def fail(*_args, **_kwargs):
        raise error

    svc = SimpleNamespace(create=fail, get=fail, list=fail, _rescan_once=fail)
    monkeypatch.setattr(workflows_scheduler, "get_workflows_scheduler", lambda: svc)


@pytest.mark.unit
@pytest.mark.parametrize(("method", "url", "body"), SCHEDULE_REQUESTS)
def test_schedule_request_without_a_connection_answers_503(client, monkeypatch, method, url, body):
    _use_failing_scheduler(monkeypatch, ConnectionUnavailableError(DRIVER_TEXT))

    response = client.request(method, url, json=body)

    assert (response.status_code, response.json()) == (503, {"detail": "database_unavailable"})


@pytest.mark.unit
def test_losing_the_connection_between_lookup_and_update_answers_503(client, monkeypatch):
    def fail(*_args, **_kwargs):
        raise ConnectionUnavailableError(DRIVER_TEXT)

    row = SimpleNamespace(user_id="1", tenant_id="default", acp_config_json="{}")
    svc = SimpleNamespace(get=lambda _sid: row, update=fail)
    monkeypatch.setattr(workflows_scheduler, "get_workflows_scheduler", lambda: svc)

    response = client.put(f"{ACP}/s1", json={"name": "Renamed"})

    assert (response.status_code, response.json()) == (503, {"detail": "database_unavailable"})


@pytest.mark.unit
@pytest.mark.parametrize("url", [WORKFLOWS, ACP])
@pytest.mark.parametrize("error", [ConnectionUnavailableError, DatabaseError])
def test_a_saved_schedule_is_reported_as_created_when_it_cannot_be_read_back(
    client, monkeypatch, tmp_path, url, error
):
    """An error here would invite a retry that saves another schedule; a connection lost mid-query is a DatabaseError."""

    def fail(*_args, **_kwargs):
        raise error(DRIVER_TEXT)

    monkeypatch.setenv("WORKFLOWS_SCHEDULER_DATABASE_URL", f"sqlite:///{tmp_path / 'schedules.db'}")
    svc = workflows_scheduler._WFRecurringScheduler()
    monkeypatch.setattr(workflows_scheduler, "get_workflows_scheduler", lambda: svc)
    body = {"name": "Daily", "cron": "0 9 * * *", "timezone": "UTC", "coalesce": False}
    if url == ACP:
        body["prompt"] = "Summarize"

    with monkeypatch.context() as outage:
        outage.setattr(svc._get_db(1), "get_schedule", fail)
        response = client.post(url, json=body)

    assert response.status_code == 201, response.text
    created, saved = response.json(), client.get(url).json()
    assert [row["id"] for row in saved] == [created["id"]]
    if url == ACP:
        assert created == {**saved[0], "created_at": None}


@pytest.mark.unit
def test_the_media_db_form_of_the_error_answers_503_too(client, monkeypatch):
    _use_failing_scheduler(monkeypatch, MediaConnectionUnavailableError(DRIVER_TEXT))

    response = client.get(ACP)

    assert (response.status_code, response.json()) == (503, {"detail": "database_unavailable"})


@pytest.mark.unit
def test_a_dependency_that_cannot_open_its_database_answers_503(client, monkeypatch):
    def fail(*_args, **_kwargs):
        raise ConnectionUnavailableError(DRIVER_TEXT)

    monkeypatch.setattr(WatchlistsDatabase, "for_user", fail)

    response = client.get("/api/v1/collections/feeds")

    assert (response.status_code, response.json()) == (503, {"detail": "database_unavailable"})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("cause", "status", "body"),
    [
        (ConnectionUnavailableError(DRIVER_TEXT), 503, {"detail": "database_unavailable"}),
        (DatabaseError(DRIVER_TEXT), 500, None),
    ],
)
def test_a_store_error_no_endpoint_handles_answers_503_only_without_a_connection(app, client, cause, status, body):
    """The dictionary service opens its tables before the endpoint's own error handling starts."""

    def fail(*_args, **_kwargs):
        raise CharactersRAGDBError(DRIVER_TEXT) from cause

    db = SimpleNamespace(backend_type=BackendType.POSTGRESQL, transaction=fail)
    app.dependency_overrides[chat_dictionaries.get_chacha_db_for_user] = lambda: db

    response = client.post("/api/v1/chat/dictionaries", json={"name": "Terms"})

    assert response.status_code == status, response.text
    assert DRIVER_TEXT not in response.text
    if body is not None:
        assert response.json() == body


@pytest.mark.unit
def test_other_database_errors_still_answer_500(client, monkeypatch):
    _use_failing_scheduler(monkeypatch, DatabaseError(DRIVER_TEXT))

    response = client.get(ACP)

    assert (response.status_code, response.json()["error"]["code"]) == (500, "internal_server_error")
    assert DRIVER_TEXT not in response.text


@pytest.mark.unit
def test_a_websocket_still_fails_with_the_error(app):
    """An accepted WebSocket has no HTTP response to send, so its error propagates as before."""

    @app.websocket("/ws")
    async def _ws(websocket: WebSocket) -> None:
        await websocket.accept()
        raise ConnectionUnavailableError(DRIVER_TEXT)

    with pytest.raises(ConnectionUnavailableError), TestClient(app).websocket_connect("/ws") as socket:
        socket.receive_text()


@pytest.mark.integration
@pytest.mark.postgres
def test_schedule_requests_on_an_exhausted_pool_answer_503_and_then_recover(
    client, monkeypatch, tmp_path, pg_database_config
):
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_DATABASE_URL", f"sqlite:///{tmp_path / 'unused.db'}")
    backend = DatabaseBackendFactory.create_backend(replace(pg_database_config, pool_size=1, pool_timeout=2.0))
    svc = workflows_scheduler._WFRecurringScheduler()
    svc._db = WorkflowsSchedulerDB(backend=backend)
    svc._aps = AsyncIOScheduler()  # a rescan does nothing without one
    monkeypatch.setattr(workflows_scheduler, "get_workflows_scheduler", lambda: svc)
    try:
        with backend.get_pool().connection(timeout=30):
            for method, url in (
                ("GET", WORKFLOWS), ("GET", f"{WORKFLOWS}/s1"), ("GET", ACP), ("POST", f"{WORKFLOWS}/admin/rescan"),
            ):
                response = client.request(method, url)
                assert (response.status_code, response.json()) == (503, {"detail": "database_unavailable"}), url
        assert client.post(f"{WORKFLOWS}/admin/rescan").json() == {"ok": True, "jobs": 0}
        assert (client.get(ACP).status_code, client.get(f"{WORKFLOWS}/s1").status_code) == (200, 404)
    finally:
        backend.get_pool().close_all()


@pytest.mark.integration
@pytest.mark.postgres
def test_a_pooled_connection_that_died_while_idle_does_not_change_the_answer(
    client, monkeypatch, tmp_path, pg_database_config
):
    """A restarted PostgreSQL leaves such connections: they read as "no schedules", "not found" or "not saved"."""
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_DATABASE_URL", f"sqlite:///{tmp_path / 'unused.db'}")
    backend = DatabaseBackendFactory.create_backend(replace(pg_database_config, pool_size=1, pool_timeout=30.0))
    admin = DatabaseBackendFactory.create_backend(replace(pg_database_config, pool_size=1, pool_timeout=30.0))
    svc = workflows_scheduler._WFRecurringScheduler()
    svc._db = WorkflowsSchedulerDB(backend=backend)
    monkeypatch.setattr(workflows_scheduler, "get_workflows_scheduler", lambda: svc)
    save = svc._db.create_schedule

    def drop_idle_connection():
        with backend.get_pool().connection() as connection:
            pid = int(connection.info.backend_pid)
        # The timeout makes PostgreSQL wait until the session is gone.
        assert admin.execute(f"SELECT pg_terminate_backend({pid}, 30000) AS gone").rows[0]["gone"]

    def save_then_drop(**kwargs):
        save(**kwargs)
        drop_idle_connection()

    try:
        with monkeypatch.context() as outage:
            outage.setattr(svc._db, "create_schedule", save_then_drop)
            created = client.post(WORKFLOWS, json={"cron": "0 9 * * *", "timezone": "UTC"})
        assert created.status_code == 201, created.text
        sid = created.json()["id"]
        for url in (WORKFLOWS, f"{WORKFLOWS}/{sid}"):
            drop_idle_connection()
            response = client.get(url)
            assert response.status_code == 200, url
            rows = response.json() if url == WORKFLOWS else [response.json()]
            assert [row["id"] for row in rows] == [sid]
        drop_idle_connection()
        assert client.delete(f"{WORKFLOWS}/{sid}").status_code == 200
        assert client.get(WORKFLOWS).json() == []
    finally:
        backend.get_pool().close_all()
        admin.get_pool().close_all()
