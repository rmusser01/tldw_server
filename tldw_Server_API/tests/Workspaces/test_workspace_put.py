"""Workspace PUT must report only the fields accepted for this request."""

from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import Response

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import workspaces
from tldw_Server_API.app.api.v1.utils.workspaces_rate_limit_policy import WORKSPACES_WRITE_RATE_LIMIT
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError

pytestmark = pytest.mark.integration
_URL = "/api/v1/workspaces/shared-id"


@pytest.fixture(params=["sqlite", "postgresql"])
def database(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[CharactersRAGDB]:
    """Exercise file-backed SQLite and the ordinary PostgreSQL content role."""
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgresql" else None
    db = CharactersRAGDB(tmp_path / "put.db", client_id="1", backend=backend)
    try:
        yield db
    finally:
        db.close_all_connections()


@pytest.fixture
def app(database: CharactersRAGDB) -> FastAPI:
    """Give each request its own thread-local checkout of the same store."""
    api = FastAPI()
    api.include_router(workspaces.router, prefix="/api/v1/workspaces")

    async def request_database() -> AsyncIterator[CharactersRAGDB]:
        try:
            yield database
        finally:
            database.close_connection()

    api.dependency_overrides[get_chacha_db_for_user] = request_database
    api.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=1)
    api.dependency_overrides[WORKSPACES_WRITE_RATE_LIMIT] = lambda: None
    return api


@pytest.mark.parametrize("initial", [{}, {"archived": True}], ids=["omitted", "archived"])
def test_workspace_put_archives_only_on_explicit_change(
    app: FastAPI, database: CharactersRAGDB, initial: dict[str, bool]
) -> None:
    """Only explicit archive transitions bump the version on an otherwise identical PUT."""
    with TestClient(app) as client:
        first = initial.get("archived", False)
        for fields, state, version in [
            (initial, first, 1),
            ({}, first, 1),
            ({"archived": not first}, not first, 2),
            ({"archived": not first}, not first, 2),
            ({}, not first, 2),
            (initial or {"archived": False}, first, 3),
        ]:
            response = client.put(_URL, json={"name": "Research", **fields})
            assert response.status_code == 200, response.text
            row = database.workspace_store.get_workspace("shared-id")
            assert row is not None
            assert (response.json()["archived"], response.json()["version"]) == (state, version)
            assert (bool(row["archived"]), row["version"]) == (state, version)


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"name": "Other"},
        {"archived": True},
        {"study_materials_policy": "workspace"},
        {"workspace_profile": "project"},
        {"description": "Other"},
    ],
    ids=["identical", "name", "archive", "policy", "profile", "description"],
)
def test_competing_workspace_puts(
    app: FastAPI, database: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, change: dict[str, Any]
) -> None:
    """Both callers observe an absent row before either connection can insert."""
    store = database.workspace_store
    read = store.get_workspace
    ready = Barrier(2, timeout=15)

    def synchronized_read(key: str, **kwargs: Any) -> dict[str, Any] | None:
        result = read(key, **kwargs)
        if result is None:
            ready.wait()
        return result

    monkeypatch.setattr(store, "get_workspace", synchronized_read)
    original = {
        "name": "Research",
        "description": "First",
        "archived": False,
        "workspace_profile": "research",
        "study_materials_policy": "general",
    }
    requests = [original, {**original, **change}]

    def put(payload: dict[str, Any]) -> Response:
        with TestClient(app) as client:
            return client.put(_URL, json=payload)

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(put, requests))

    assert sorted(r.status_code for r in responses) == ([200, 409] if change else [200, 200])
    (row,) = store.list_workspaces()
    assert row["version"] == 1
    for payload, response in zip(requests, responses, strict=True):
        if response.status_code == 200:
            accepted = response.json()
            assert accepted["version"] == 1
            assert {key: accepted[key] for key in payload} == payload
            assert {key: row[key] for key in payload} == payload


def test_workspace_put_cannot_reuse_deleted_id(app: FastAPI, database: CharactersRAGDB) -> None:
    """A workspace tombstone reserves its ID on either backend."""
    store = database.workspace_store
    created = store.upsert_workspace("shared-id", "Original")
    store.delete_workspace("shared-id", expected_version=created["version"])
    with TestClient(app) as client:
        response = client.put(_URL, json={"name": "Replacement"})
    assert response.status_code == 409, response.text
    assert store.get_workspace("shared-id") is None


@pytest.mark.parametrize("already_exists", [False, True], ids=["create", "update"])
def test_workspace_put_reports_its_own_committed_version(
    app: FastAPI, database: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, already_exists: bool
) -> None:
    """A later edit committed before the response must not replace this writer's result."""
    store = database.workspace_store
    if already_exists:
        store.upsert_workspace("shared-id", "Original")
    version = 2 if already_exists else 1
    transaction = database.transaction

    @contextmanager
    def edit_after_commit() -> Iterator[Any]:
        with transaction() as connection:
            yield connection
        monkeypatch.setattr(database, "transaction", transaction)
        store.update_workspace("shared-id", {"name": "Later"}, expected_version=version)

    monkeypatch.setattr(database, "transaction", edit_after_commit)
    with TestClient(app) as client:
        response = client.put(_URL, json={"name": "Accepted"})
    assert response.status_code == 200, response.text
    assert (response.json()["name"], response.json()["version"]) == ("Accepted", version)
    current = store.get_workspace("shared-id")
    assert current is not None and (current["name"], current["version"]) == ("Later", version + 1)


def test_create_only_collision_keeps_caller_transaction(
    database: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An import must refuse a matching identity even if the first read missed it."""
    store = database.workspace_store
    before = store.upsert_workspace("shared-id", "Existing")
    read = store.get_workspace
    first = iter([True])

    def miss_once(key: str, **kwargs: Any) -> dict[str, Any] | None:
        return None if next(first, False) else read(key, **kwargs)

    monkeypatch.setattr(store, "get_workspace", miss_once)
    with database.transaction():
        with pytest.raises(ConflictError):
            store.upsert_workspace("shared-id", "Existing", create_only=True)
        store.upsert_workspace("independent", "Independent")
    assert read("shared-id") == before
    assert read("independent") is not None
