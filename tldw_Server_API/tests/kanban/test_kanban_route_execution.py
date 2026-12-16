"""Verify Kanban board projections and progress while handlers are blocked."""

import asyncio
import threading
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps.kanban_deps import get_kanban_db_for_user
from tldw_Server_API.app.api.v1.endpoints.kanban import kanban_boards, kanban_search
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.Kanban_DB import KanbanDB

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
def app(kanban_db: KanbanDB) -> FastAPI:
    """Register the production routes with a temporary per-user database."""
    api = FastAPI()
    api.include_router(kanban_boards.router)
    api.include_router(kanban_search.router)
    api.dependency_overrides[get_kanban_db_for_user] = lambda: kanban_db
    api.dependency_overrides[get_request_user] = lambda: User(id=1, username="tester", is_active=True, is_admin=True)
    return api


@pytest.mark.parametrize("archived", [False, True])
async def test_board_projection_flags(app: FastAPI, kanban_db: KanbanDB, archived: bool) -> None:
    board = kanban_db.create_board(name="Board", client_id="board")["id"]
    label = kanban_db.create_label(board, "Review", "blue")
    ids = []
    for index in range(2):
        lid = kanban_db.create_list(board_id=board, name=f"List {index}", client_id=f"list-{index}")["id"]
        ids.append(lid)
        kanban_db.create_card(list_id=lid, title="Keep", client_id=f"keep-{index}")
        card = kanban_db.create_card(list_id=lid, title="Archive", client_id=f"archive-{index}")
        kanban_db.archive_card(card["id"])
    kanban_db.archive_list(ids[-1])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for lists, cards in [(True, True), (True, False), (False, True), (False, False)]:
            response = await client.get(
                f"/boards/{board}",
                params={"include_lists": lists, "include_cards": cards, "include_archived": archived},
            )
            assert response.status_code == 200, response.text
            data = response.json()
            expected = (ids if archived else ids[:1]) if lists else []
            assert [row["id"] for row in data["labels"]] == [label["id"]]
            assert [row["id"] for row in data["lists"]] == expected
            count = 2 if archived else 1
            assert data["total_cards"] == count * len(expected)
            for row in data["lists"]:
                assert row["card_count"] == count
                assert len(row["cards"]) == (count if cards else 0)


@pytest.mark.parametrize("action", ["export", "vector", "status"])
async def test_blocked_kanban_work_allows_concurrent_http_request(
    app: FastAPI, kanban_db: KanbanDB, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    """The same ASGI loop must serve another request during blocking work."""
    board = kanban_db.create_board(name="Board", client_id="board")["id"]
    entered, release = threading.Event(), threading.Event()
    observed = []

    @app.get("/heartbeat")
    async def heartbeat() -> bool:
        release.set()
        return True

    def gate() -> None:
        entered.set()
        observed.append(release.wait(3))

    if action == "export":
        export = kanban_db.export_board

        def delayed_export(*args, **kwargs):
            gate()
            return export(*args, **kwargs)

        monkeypatch.setattr(kanban_db, "export_board", delayed_export)
        path = f"/boards/{board}/export"
    elif action == "vector":

        def delayed_embedding(query: str) -> list[float]:
            assert query == "sample"
            gate()
            return [1.0]

        vector = SimpleNamespace(available=True, embed_query=delayed_embedding)
        monkeypatch.setattr(kanban_db, "get_vector_search", lambda: vector)
        path = "/search?search_mode=vector&q=sample"
    else:
        monkeypatch.setattr(kanban_db, "get_vector_search", gate)
        path = "/search/status"

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        request = asyncio.create_task(client.get(path))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert (await client.get("/heartbeat")).json() is True
        finally:
            release.set()
            result = await request
        assert result.status_code == 200, result.text
    assert observed == [True]
