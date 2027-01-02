"""Shared dual-backend fixtures for character completion endpoints."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


@pytest.fixture(params=["sqlite", "postgres"])
def character_db(request: pytest.FixtureRequest, test_db_path: Path) -> Iterator[CharactersRAGDB]:
    """Exercise the real endpoint with SQLite and the official Postgres fixture."""
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(db_path=str(test_db_path), client_id="1", backend=backend)
    try:
        yield db
    finally:
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


def create_character_chat(test_client: TestClient, auth_headers: dict[str, str]) -> str:
    """Use the public API to create an owned Character and its conversation."""
    character = test_client.post("/api/v1/characters/", json={"name": "Vision Character"}, headers=auth_headers)
    assert character.status_code == 201, character.text
    chat = test_client.post("/api/v1/chats/", json={"character_id": character.json()["id"]}, headers=auth_headers)
    assert chat.status_code == 201, chat.text
    return chat.json()["id"]
