"""Exercise character message error mapping through the real storage boundary."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import character_messages
from tldw_Server_API.app.core.Character_Chat import Character_Chat_Lib_facade as facade
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.tests.DB_Management.test_history_selection_transactions import history_db as history_db

pytestmark = pytest.mark.integration

MessageAPI = tuple[TestClient, CharactersRAGDB, str, str]


@pytest.fixture
def message_api(history_db: tuple[CharactersRAGDB, str]) -> Iterator[MessageAPI]:
    """Serve an owned conversation and a real version-one message on both backends."""
    db, chat_id = history_db
    message_id = db.add_message({"conversation_id": chat_id, "sender": "user", "content": "original"})
    assert message_id is not None
    app = FastAPI()
    app.include_router(character_messages.router)
    app.dependency_overrides[character_messages.get_request_user] = lambda: SimpleNamespace(id=db.client_id)
    app.dependency_overrides[character_messages.get_chacha_db_for_user] = lambda: db
    with TestClient(app) as client:
        yield client, db, chat_id, message_id


@pytest.mark.parametrize("method", ["PUT", "DELETE"])
def test_competing_write_after_preflight_preserves_winner(
    message_api: MessageAPI, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """A stale operation must fail even if its initial access and version checks passed."""
    client, db, _, message_id = message_api
    winner: dict[str, Any] = {}

    def commit_before_local_write(*_args: Any) -> None:
        # Both routes select the local write path after reading the target and before taking locks.
        db.update_message(message_id, {"content": "winner"}, expected_version=1)
        row = db.get_message_by_id(message_id)
        assert row is not None
        winner.update(row)

    monkeypatch.setattr(character_messages, "_active_message_sync_service", commit_before_local_write)
    response = client.request(
        method,
        f"/messages/{message_id}",
        params={"expected_version": 1},
        json={"content": "loser"} if method == "PUT" else None,
    )

    assert response.status_code == 409, response.text
    assert (winner["content"], winner["version"]) == ("winner", 2)
    assert db.get_message_by_id(message_id) == winner


def test_search_failure_is_a_server_error_and_legacy_search_stays_empty(
    message_api: MessageAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed search must not return a successful empty page or disclose DB details."""
    client, db, chat_id, _ = message_api

    def unavailable(**_kwargs: Any) -> list[dict[str, Any]]:
        raise CharactersRAGDBError("private storage detail")

    monkeypatch.setattr(db, "search_messages_by_content", unavailable)
    assert facade.find_messages_in_conversation(db, chat_id, "original", "Assistant", "User") == []
    response = client.get(f"/chats/{chat_id}/messages/search", params={"query": "original"})
    assert response.status_code == 500, response.text
    assert "private storage detail" not in response.text


def test_search_without_matches_returns_empty_page(message_api: MessageAPI) -> None:
    """A successful query with no matches retains the normal pagination contract."""
    client, _, chat_id, _ = message_api
    response = client.get(f"/chats/{chat_id}/messages/search", params={"query": "unmatched"})
    assert response.status_code == 200, response.text
    page = response.json()
    assert page["messages"] == []
    assert page["total"] == 0
    assert page["pagination"]["has_more"] is False
