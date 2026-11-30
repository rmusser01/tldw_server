"""Exercise the optional media type facet through the normal listing route."""

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import DB_Deps
from tldw_Server_API.app.api.v1.endpoints.media import listing
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase

pytestmark = pytest.mark.integration


@pytest.fixture
def library(tmp_path: Path):
    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="1")
    app = FastAPI()
    app.include_router(listing.router, prefix="/api/v1/media")
    app.dependency_overrides[listing.get_media_db_for_user] = lambda: db
    app.dependency_overrides[listing.get_request_user] = lambda: listing.User(id=1, username="reader")
    try:
        for kind in ("audio", "video", "pdf", "html"):
            media_id, _, _ = db.add_media_with_keywords(
                title=kind, content=f"Content for {kind}", media_type=kind
            )
            if kind == "pdf":
                db.mark_as_trash(media_id)
            if kind == "html":
                db.soft_delete_media(media_id)
        with TestClient(app) as client:
            yield db, client
    finally:
        db.close_connection()


def test_first_page_lists_active_types_without_returning_additional_rows(library):
    db, client = library
    plain = client.get("/api/v1/media/", params={"results_per_page": 1})
    response = client.get("/api/v1/media/", params={"results_per_page": 1, "include_media_types": True})
    assert response.status_code == 200
    assert response.json()["items"] == plain.json()["items"]
    assert len(response.json()["items"]) == 1
    assert "media_types" not in plain.json()
    assert response.json()["media_types"] == ["audio", "video"]
    assert db.get_distinct_media_types(limit=1) == ["audio"]


@pytest.mark.parametrize("error", [DatabaseError("Metadata unavailable"), TypeError("Unsupported reader")])
def test_optional_type_lookup_failure_preserves_the_listing(library, monkeypatch, error):
    _, client = library

    def unavailable(*args, **kwargs):
        raise error

    monkeypatch.setattr("tldw_Server_API.app.core.DB_Management.media_db.api.get_distinct_media_types", unavailable)
    response = client.get("/api/v1/media/", params={"results_per_page": 1, "include_media_types": True})
    assert response.status_code == 200
    assert len(response.json()["items"]) == 1
    assert "media_types" not in response.json()


@pytest.fixture
def per_reader_databases(tmp_path, monkeypatch):
    """Each signed-in reader gets their own SQLite media database under tmp_path."""
    monkeypatch.setenv("CONTENT_DB_MODE", "sqlite")
    monkeypatch.setattr(DB_Deps, "get_content_backend_instance", lambda: None)
    monkeypatch.setattr(DB_Deps, "_get_db_path_for_user", lambda owner: tmp_path / f"{owner}.db")
    monkeypatch.setattr(DB_Deps, "_media_db_factories", {})


@pytest.mark.usefixtures("per_reader_databases")
def test_each_signed_in_reader_receives_their_own_library_types():
    app = FastAPI()
    app.include_router(listing.router, prefix="/api/v1/media")
    readers = [
        (listing.User(id=41, username="reader-a"), "pdf"),
        (listing.User(id=42, username="reader-b"), "audio"),
    ]

    def signed_in(user):
        return lambda: user

    for reader, kind in readers:
        with DB_Deps.managed_media_db_for_owner(reader.id_int) as database:
            database.add_media_with_keywords(title=kind, content=f"Content in {kind}", media_type=kind)
    with TestClient(app) as client:
        for reader, kind in readers:
            app.dependency_overrides[listing.get_request_user] = signed_in(reader)
            response = client.get("/api/v1/media/", params={"include_media_types": True})
            assert response.status_code == 200
            assert response.json()["media_types"] == [kind]
