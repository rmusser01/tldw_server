"""Exercise competing append requests against real Watchlists databases."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def db(request, tmp_path):
    """Use a separate store per test, including the project's isolated PostgreSQL database."""
    if request.param == "postgres":
        config = request.getfixturevalue("pg_database_config")
    else:
        config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "watchlists.db"))
    backend = DatabaseBackendFactory.create_backend(config)
    try:
        yield WatchlistsDatabase(user_id=71, backend=backend)
    finally:
        backend.get_pool().close_all()


def _job(db: WatchlistsDatabase, stored: object) -> int:
    return db.create_job(
        name="Feed rules",
        description=None,
        scope_json="{}",
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=750,
        retry_policy_json=None,
        output_prefs_json=None,
        job_filters_json=json.dumps(stored) if stored is not None else None,
    ).id


def _rule(label: str) -> dict:
    return {"type": "keyword", "action": "flag", "value": {"keywords": [label]}}


def _client(db: WatchlistsDatabase) -> TestClient:
    from tldw_Server_API.app.api.v1.endpoints import watchlists

    app = FastAPI()
    app.include_router(watchlists.router)
    app.dependency_overrides[watchlists.get_request_user] = lambda: watchlists.User(
        id=int(db.user_id), username="filters", is_active=True
    )
    app.dependency_overrides[watchlists.get_watchlists_db_for_user] = lambda: db
    return TestClient(app)


def _labels(payload: dict) -> list[str]:
    return [item["value"]["keywords"][0] for item in payload["filters"]]


def test_concurrent_http_appends_return_their_own_snapshots(db, monkeypatch):
    job_id = _job(db, [_rule("initial")])
    other = WatchlistsDatabase(user_id=71, backend=db.backend)
    start = Barrier(2, timeout=10)
    readers = Barrier(2, timeout=10)
    read = WatchlistsDatabase.get_job_filters

    def synchronized_read(self, job_id):
        # If handlers read before writing, force both to see the same old list.
        payload = read(self, job_id)
        readers.wait()
        return payload

    def append(client, name):
        start.wait()
        response = client.post(
            f"/watchlists/jobs/{job_id}/filters:add",
            json={"filters": [_rule(name), _rule(name + "-last")]},
        )
        assert response.status_code == 200, response.text
        labels = _labels(response.json())
        assert labels[-2:] == [name, name + "-last"]
        return labels

    with monkeypatch.context() as patch, _client(db) as first, _client(other) as second:
        patch.setattr(WatchlistsDatabase, "get_job_filters", synchronized_read)
        with ThreadPoolExecutor(max_workers=2) as pool:
            snapshots = list(pool.map(append, [first, second], ["alpha", "beta"]))

    short, long = sorted(snapshots, key=len)
    assert short == long[:3]
    assert len(long) == 5
    assert long == _labels(json.loads(db.get_job(job_id).job_filters_json))


@pytest.mark.parametrize("shape", ["object", "list", "null"])
def test_append_keeps_settings_and_empty_append_does_not_rewrite(db, shape):
    stored = {"filters": [_rule("original")], "require_include": True, "extra": "retained"}
    if shape == "list":
        stored = stored["filters"]
    elif shape == "null":
        stored = None
    job_id = _job(db, stored)
    path = f"/watchlists/jobs/{job_id}/filters"
    before = db.get_job(job_id)
    expected = [] if shape == "null" else ["original"]
    with _client(db) as client:
        empty = client.post(path + ":add", json={"filters": []})
        assert empty.status_code == 200, empty.text
        assert _labels(empty.json()) == expected
        assert db.get_job(job_id) == before

        appended = client.post(path + ":add", json={"filters": [_rule("next"), _rule("next")]})
        assert appended.status_code == 200, appended.text
        assert _labels(appended.json()) == expected + ["next", "next"]
        persisted = json.loads(db.get_job(job_id).job_filters_json)
        assert _labels(persisted) == _labels(appended.json())
        if shape == "object":
            assert appended.json()["require_include"] is True
            assert persisted["require_include"] is True
            assert persisted["extra"] == "retained"

        replaced = client.patch(path, json={"filters": [_rule("only")], "require_include": False})
        assert replaced.status_code == 200, replaced.text
        assert _labels(replaced.json()) == ["only"]
        assert json.loads(db.get_job(job_id).job_filters_json) == replaced.json()


def test_append_refuses_another_owners_job_even_when_empty(db):
    job_id = _job(db, [_rule("original")])
    before = db.get_job(job_id)
    other = WatchlistsDatabase(user_id=72, backend=db.backend)
    with _client(other) as client:
        for additions in ([], [_rule("foreign")]):
            result = client.post(f"/watchlists/jobs/{job_id}/filters:add", json={"filters": additions})
            assert result.status_code == 404
            assert result.json() == {"detail": "job_not_found"}
    assert db.get_job(job_id) == before


def test_readback_failure_rolls_back_the_locked_append(db, monkeypatch):
    """The caller cannot see an error after a detached write has already committed."""
    job_id = _job(db, [_rule("existing")])
    before = db.get_job(job_id)
    execute = db.backend.execute
    connections = []

    def fail_readback(query, params=None, connection=None, **kwargs):
        result = execute(query, params, connection=connection, **kwargs)
        if "job_filters_json" not in query:
            return result
        assert connection is not None
        connections.append(connection)
        if len(connections) == 1:
            if db.backend.backend_type == BackendType.POSTGRESQL:
                assert "FOR UPDATE" in query
            else:
                assert connection.in_transaction
        if len(connections) == 3:
            assert _labels(json.loads(result.first["job_filters_json"])) == ["existing", "new"]
            raise RuntimeError("readback unavailable")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(db.backend, "execute", fail_readback)
        with pytest.raises(RuntimeError, match="readback unavailable"):
            db.append_job_filters(job_id, [_rule("new")])
    assert all(connection is connections[0] for connection in connections)
    assert db.get_job(job_id) == before
