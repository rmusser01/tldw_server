"""Mutation permissions on the assembled media router with real item and version writes."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints import media
from tldw_Server_API.app.core.AuthNZ.permissions import MEDIA_DELETE, MEDIA_READ, MEDIA_UPDATE
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_single_user_instance
from tldw_Server_API.app.core.DB_Management.media_db import api
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_repository import MediaRepository

pytestmark = pytest.mark.integration

_VERSION = {"content": "Revised", "prompt": "Prompt", "analysis_content": "Analysis"}
_METADATA = {"safe_metadata": {"source": "verified"}}


@pytest.fixture(scope="module")
def media_app():
    """Exercise the same router registrations as production."""
    app = FastAPI()
    app.include_router(media.router, prefix="/api/v1/media")
    return app


@pytest.fixture
def media_owner(tmp_path, request, media_app):
    """Keep real permission and rate checks, substituting only a user and DB handles."""
    app = media_app
    if getattr(request, "param", None) == "single_user":
        user = get_single_user_instance()
    else:
        user = User(id=401, username="reader", permissions=[MEDIA_READ])
    pool = SimpleNamespace(pool=True, fetchall=AsyncMock(return_value=[]))
    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id=str(user.id))
    opened = []

    async def database():
        opened.append(user.id)
        return db

    app.dependency_overrides[auth_deps.get_request_user] = lambda: user
    app.dependency_overrides[auth_deps.get_db_pool] = lambda: pool
    app.dependency_overrides[get_media_db_for_user] = database
    try:
        media_id, _, _ = MediaRepository(db).add_text_media(
            title="Original",
            media_type="document",
            content="First",
            prompt="Summarize",
            analysis_content="Original analysis",
            owner_user_id=user.id,
        )
        db.create_document_version(media_id=media_id, content="Second", prompt="Summarize", analysis_content="Summary")
        with TestClient(app) as client:
            yield client, user, db, media_id, opened, pool
    finally:
        app.dependency_overrides.clear()
        db.close_connection()


@pytest.mark.parametrize(
    ("method", "suffix", "payload", "permission", "status"),
    [
        ("PUT", "", {"title": "Renamed"}, MEDIA_UPDATE, 200),
        ("PUT", "", {"content": "Revised"}, MEDIA_UPDATE, 200),
        ("PUT", "", {}, MEDIA_UPDATE, 200),
        ("PATCH", "/keywords", {"keywords": ["policy"]}, MEDIA_UPDATE, 200),
        ("POST", "/versions", _VERSION, MEDIA_UPDATE, 201),
        ("DELETE", "/versions/1", None, MEDIA_DELETE, 204),
        ("POST", "/versions/rollback", {"version_number": 1}, MEDIA_UPDATE, 200),
        ("PATCH", "/metadata", _METADATA, MEDIA_UPDATE, 200),
        ("PUT", "/versions/1/metadata", _METADATA, MEDIA_UPDATE, 200),
        ("POST", "/versions/advanced", {**_VERSION, **_METADATA}, MEDIA_UPDATE, 200),
    ],
)
def test_media_writes_require_the_matching_permission_before_db_access(
    media_owner,
    method,
    suffix,
    payload,
    permission,
    status,
):
    client, user, db, media_id, opened, pool = media_owner
    url = f"/api/v1/media/{media_id}{suffix}"
    before = api.list_document_versions(db, media_id, include_content=True)
    denied = client.request(method, url, json=payload)
    assert denied.status_code == 403, denied.text
    assert permission in denied.json()["detail"]
    assert not opened
    assert pool.fetchall.await_count == 0
    assert api.list_document_versions(db, media_id, include_content=True) == before

    user.permissions.append(permission)
    allowed = client.request(method, url, json=payload)
    assert allowed.status_code == status, allowed.text
    assert opened == [user.id]
    assert pool.fetchall.await_args is not None
    assert pool.fetchall.await_args.args[1:] == (user.id, permission, user.id, permission)
    if method == "PUT" and not suffix:
        assert allowed.json()["media_id"] == media_id
        versions = api.list_document_versions(db, media_id, include_content=True)
        if "content" in payload:
            assert len(versions) == len(before) + 1
            assert max(versions, key=lambda row: row["version_number"])["content"] == payload["content"]
        else:
            assert versions == before
            assert allowed.json()["source"]["title"] == payload.get("title", "Original")


@pytest.mark.parametrize("suffix", ["", "/versions", "/versions/1"])
def test_media_and_version_reads_remain_available_to_readers(media_owner, suffix):
    client, _, _, media_id, _, _ = media_owner
    response = client.get(f"/api/v1/media/{media_id}{suffix}")
    assert response.status_code == 200, response.text
    data = response.json()
    if suffix == "/versions":
        assert {row["version_number"] for row in data} == {1, 2}
    elif suffix:
        assert data["version_number"] == 1
    else:
        assert data["media_id"] == media_id


@pytest.mark.parametrize("media_owner", ["single_user"], indirect=True)
def test_single_user_retains_media_writes(media_owner):
    client, _, _, media_id, _, _ = media_owner
    response = client.put(f"/api/v1/media/{media_id}", json={"title": "Updated"})
    assert response.status_code == 200, response.text
    assert response.json()["source"]["title"] == "Updated"
