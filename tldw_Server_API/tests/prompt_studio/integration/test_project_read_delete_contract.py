"""Exercise the Prompt Studio project routes with a persisted project and ownership checks."""

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.prompt_studio_deps import (
    get_prompt_studio_db,
    get_prompt_studio_user,
)

pytestmark = pytest.mark.integration
PROJECTS = "/api/v1/prompt-studio/projects"


@pytest.fixture
def project_client(app, isolated_db_dependency, monkeypatch):
    monkeypatch.setitem(app.dependency_overrides, get_prompt_studio_db, isolated_db_dependency)
    monkeypatch.setitem(
        app.dependency_overrides, get_prompt_studio_user, lambda: {"user_id": "owner", "is_admin": False}
    )
    with TestClient(app) as client:
        yield client


def test_project_route_closes_request_thread_connection(project_client, isolated_db, monkeypatch):
    import sqlite3

    # Teardown on the test thread cannot release the TestClient thread's connection.
    opened = []
    get_project = isolated_db.get_project

    def observe(*args, **kwargs):
        opened.append(isolated_db.get_connection())
        return get_project(*args, **kwargs)

    project = isolated_db.create_project("Thread ownership", user_id="owner")
    monkeypatch.setattr(isolated_db, "get_project", observe)
    response = project_client.get(f"{PROJECTS}/{project['id']}")
    assert response.status_code == 200  # nosec B101 -- pytest project read.
    assert opened  # nosec B101 -- pytest request actually accessed storage.
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            conn.execute("SELECT 1")


def test_project_read_aliases(project_client, isolated_db):
    project = isolated_db.create_project("Field notes", user_id="owner")
    project_id = project["id"]
    plain = project_client.get(f"{PROJECTS}/{project_id}")
    wrapped = project_client.get(f"{PROJECTS}/get/{project_id}")
    assert plain.status_code == wrapped.status_code == 200
    assert plain.json() == wrapped.json()["data"]
    assert (plain.json()["id"], plain.json()["name"]) == (project_id, "Field notes")


@pytest.mark.parametrize(("owner", "status"), [("other", 403), (None, 404)])
def test_project_read_alias_errors(project_client, isolated_db, owner, status):
    project_id = isolated_db.create_project("Private", user_id=owner)["id"] if owner else 1
    plain = project_client.get(f"{PROJECTS}/{project_id}")
    wrapped = project_client.get(f"{PROJECTS}/get/{project_id}")
    assert plain.status_code == wrapped.status_code == status
    assert plain.json() == wrapped.json()


@pytest.mark.parametrize("permanent", [False, True])
def test_failed_delete_preserves_project(project_client, isolated_db, permanent):
    project_id = isolated_db.create_project("Keep me", user_id="owner")["id"]
    before = isolated_db.get_project(project_id, include_deleted=True)
    conn = isolated_db.get_connection()
    conn.execute(
        """CREATE TRIGGER refuse_soft_delete BEFORE UPDATE OF deleted ON prompt_studio_projects
           BEGIN SELECT RAISE(ABORT, 'injected deletion failure'); END;"""
    )
    conn.execute(
        """CREATE TRIGGER refuse_hard_delete BEFORE DELETE ON prompt_studio_projects
           BEGIN SELECT RAISE(ABORT, 'injected deletion failure'); END;"""
    )
    conn.commit()
    response = project_client.delete(f"{PROJECTS}/delete/{project_id}", params={"permanent": permanent})
    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to delete project"
    assert isolated_db.get_project(project_id, include_deleted=True) == before


@pytest.mark.parametrize("permanent", [False, True])
def test_successful_delete_persists_requested_mode(project_client, isolated_db, permanent):
    project_id = isolated_db.create_project("Remove me", user_id="owner")["id"]
    response = project_client.delete(f"{PROJECTS}/delete/{project_id}", params={"permanent": permanent})
    assert response.status_code == 200
    assert isolated_db.get_project(project_id) is None
    stored = isolated_db.get_project(project_id, include_deleted=True)
    if permanent:
        assert stored is None
    else:
        assert stored["deleted"]
