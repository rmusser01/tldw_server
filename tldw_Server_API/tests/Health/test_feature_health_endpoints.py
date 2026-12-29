import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import chatbooks, llm_providers, notes, prompts


@pytest.fixture()
def client():
    test_app = FastAPI()
    test_app.include_router(notes.router, prefix="/api/v1/notes")
    test_app.include_router(prompts.router, prefix="/api/v1/prompts")
    test_app.include_router(chatbooks.router, prefix="/api/v1")
    test_app.include_router(llm_providers.router, prefix="/api/v1")

    with TestClient(test_app) as c:
        yield c


def test_notes_health_endpoint(client):
    resp = client.get("/api/v1/notes/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("service") == "notes"
    assert "status" in data


def test_prompts_health_endpoint(client):
    resp = client.get("/api/v1/prompts/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("service") == "prompts"
    assert "status" in data


def test_chatbooks_health_endpoint(client):
    resp = client.get("/api/v1/chatbooks/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("service") == "chatbooks"
    assert "status" in data


def test_llm_health_endpoint(client):
    resp = client.get("/api/v1/llm/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("service") == "llm_inference"
    assert "status" in data


@pytest.mark.parametrize("service,component", [("prompts", "storage"), ("chatbooks", "storage_base")])
def test_overlapping_storage_health_probes_keep_existing_files(client, tmp_path, monkeypatch, service, component):
    """Force the probes to coexist and verify each removes only its own file."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager

    from tldw_Server_API.app.core.DB_Management import db_path_utils

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setitem(db_path_utils.settings, "USER_DB_BASE_DIR", str(tmp_path))
    sentinel = tmp_path / f".{service}_health_check"
    sentinel.write_text("keep")
    created = []
    barrier = threading.Barrier(2, timeout=10)
    temporary = db_path_utils.tempfile.NamedTemporaryFile

    @contextmanager
    def overlap(*args, **kwargs):
        with temporary(*args, **kwargs) as handle:
            if kwargs.get("dir") == tmp_path:
                created.append(handle.name)
                barrier.wait()
            yield handle

    monkeypatch.setattr(db_path_utils.tempfile, "NamedTemporaryFile", overlap)
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(client.get, [f"/api/v1/{service}/health"] * 2))
    assert sentinel.read_text() == "keep"
    assert len(set(created)) == 2
    assert all(r.json()["components"][component]["writable"] for r in responses)
    assert list(tmp_path.iterdir()) == [sentinel]


@pytest.mark.parametrize("configured", [True, False])
def test_prompts_health_uses_active_db_directory(client, tmp_path, monkeypatch, configured):
    """Resolution must match the database dependency even when settings omit the path."""
    from tldw_Server_API.app.core.DB_Management import db_path_utils

    monkeypatch.delitem(db_path_utils.settings, "USER_DB_BASE_DIR", raising=False)
    if configured:
        monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    else:
        monkeypatch.delenv("USER_DB_BASE_DIR", raising=False)
    base = db_path_utils.DatabasePaths.get_user_db_base_dir()
    response = client.get("/api/v1/prompts/health")
    assert response.json()["components"]["storage"] == {"base_dir": str(base), "exists": True, "writable": True}


@pytest.mark.parametrize("service,component", [("prompts", "storage"), ("chatbooks", "storage_base")])
def test_storage_probe_cleans_up_after_write_error(client, tmp_path, monkeypatch, service, component):
    """A failed write should report degraded health without leaving the probe behind."""
    from contextlib import contextmanager
    from unittest.mock import Mock

    from tldw_Server_API.app.core.DB_Management import db_path_utils

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    temporary = db_path_utils.tempfile.NamedTemporaryFile

    @contextmanager
    def failing_write(*args, **kwargs):
        with temporary(*args, **kwargs) as handle:
            handle.write = Mock(side_effect=OSError("disk full"))
            yield handle

    monkeypatch.setattr(db_path_utils.tempfile, "NamedTemporaryFile", failing_write)
    data = client.get(f"/api/v1/{service}/health").json()
    assert data["status"] == "degraded"
    assert not data["components"][component]["writable"]
    assert not list(tmp_path.iterdir())
