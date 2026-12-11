"""Pytest fixtures for Kanban database tests."""
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.Kanban_DB import KanbanDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths


@pytest.fixture
def temp_db_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Create a temporary base directory for Kanban database tests."""
    base_dir = tmp_path / "user_dbs"
    base_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    return base_dir


@pytest.fixture
def temp_db_path(temp_db_dir: Path) -> Path:
    """Create a temporary database file path."""
    # Ensure USER_DB_BASE_DIR is configured via temp_db_dir fixture.
    _ = temp_db_dir
    return DatabasePaths.get_kanban_db_path("1")


@pytest.fixture
def kanban_db(temp_db_path: Path) -> KanbanDB:
    """Create a KanbanDB instance with a temporary database."""
    return KanbanDB(db_path=str(temp_db_path), user_id="1")


@pytest.fixture
def kanban_db_user2(temp_db_dir: Path) -> KanbanDB:
    """Create a second KanbanDB instance for testing user isolation."""
    # temp_db_dir fixture sets USER_DB_BASE_DIR for this test.
    _ = temp_db_dir
    db_path = DatabasePaths.get_kanban_db_path("2")
    return KanbanDB(db_path=str(db_path), user_id="2")


@pytest.fixture
def sample_board(kanban_db: KanbanDB) -> dict[str, Any]:
    """Create a sample board for testing."""
    return kanban_db.create_board(
        name="Test Board",
        client_id="board-client-1",
        description="A test board"
    )


@pytest.fixture
def sample_list(kanban_db: KanbanDB, sample_board: dict[str, Any]) -> dict[str, Any]:
    """Create a sample list for testing."""
    return kanban_db.create_list(
        board_id=sample_board["id"],
        name="Test List",
        client_id="list-client-1"
    )


@pytest.fixture
def sample_card(kanban_db: KanbanDB, sample_list: dict[str, Any]) -> dict[str, Any]:
    """Create a sample card for testing."""
    return kanban_db.create_card(
        list_id=sample_list["id"],
        title="Test Card",
        client_id="card-client-1",
        description="A test card"
    )


@pytest.fixture
def draft():
    return {
        "format": "tldw_kanban_draft_v1",
        "client_id": "s03-controlled-generated-draft",
        "board": {"name": "Rowan Tasks", "description": "Controlled source"},
        "lists": [
            {
                "name": "To Do",
                "cards": [
                    {"title": "Calibrate Selene", "description": "Telescope named Selene"},
                    {"title": "Prepare Friday tours", "description": "Tours begin at 18:00"},
                ],
            },
            {"name": "Done", "cards": [{"title": "Record 2019 opening", "description": "Rowan Observatory"}]},
        ],
    }


@pytest.fixture
def kanban_search_client(temp_db_path, tmp_path):
    """The Kanban search routes on a card DB whose vector index is a real ChromaDBManager (stub client, HF model).

    The embedding seam (``ChromaDB_Library.create_embedding``) is the only thing a test needs to stub.
    """
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.API_Deps.kanban_deps import get_kanban_db_for_user
    from tldw_Server_API.app.api.v1.endpoints.kanban import kanban_search
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
    from tldw_Server_API.app.core.Kanban.vector_search import KanbanVectorSearch

    path = str(temp_db_path)
    seed = KanbanDB(db_path=path, user_id="1")
    board = seed.create_board(name="Board", client_id="board-1")
    card_list = seed.create_list(board_id=board["id"], name="List", client_id="list-1")
    seed.create_card(list_id=card_list["id"], title="Calm card", client_id="card-1", description="stay calm")
    model = "sentence-transformers/all-MiniLM-L6-v2"
    vectors = {
        "USER_DB_BASE_DIR": str(tmp_path / "vectors"),
        "embedding_config": {
            "default_model_id": f"huggingface:{model}",
            "models": {f"huggingface:{model}": {"provider": "huggingface", "model_name_or_path": model}},
        },
        "chroma_client_settings": {"backend": "stub"},
    }
    db = KanbanDB(db_path=path, user_id="1", vector_search_factory=lambda user_id, _cfg: KanbanVectorSearch(user_id, vectors))
    app = FastAPI()
    app.include_router(kanban_search.router, prefix="/api/v1/kanban")
    app.dependency_overrides[get_kanban_db_for_user] = lambda: db
    app.dependency_overrides[get_request_user] = lambda: User(
        id=1, username="tester", email="t@e.com", is_active=True, is_admin=True
    )
    with TestClient(app) as client:
        yield client
