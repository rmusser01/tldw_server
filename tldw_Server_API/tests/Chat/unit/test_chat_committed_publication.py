"""Regression tests for chat publication boundaries."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions as sessions
from tldw_Server_API.app.api.v1.endpoints import character_messages as messages
from tldw_Server_API.app.core.Character_Chat import character_rate_limiter
from tldw_Server_API.app.core.Chat import conversation_enrichment
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    KeywordPublicationCommittedCleanupError,
)


@pytest.fixture
def committed_chat(tmp_path, monkeypatch):
    """A stored workspace chat whose database checkout is discarded after each commit."""
    db = CharactersRAGDB(tmp_path / "chat.db", client_id="1")
    db.workspace_store.upsert_workspace("ws", "Workspace")
    chat_id = db.add_conversation({"title": "old", "scope_type": "workspace", "workspace_id": "ws"})
    publish = db._keyword_publication
    depth = 0
    discarded = []

    @contextmanager
    def publication():
        nonlocal depth
        depth += 1
        try:
            with publish() as conn:
                yield conn
        finally:
            depth -= 1
        if depth == 0:
            discarded.append(True)
            raise KeywordPublicationCommittedCleanupError("checkout discarded")

    monkeypatch.setattr(db, "_keyword_publication", publication)
    yield db, chat_id, discarded
    db.close_all_connections()


@pytest.mark.asyncio
async def test_committed_workspace_send_returns_response_and_enriches_once(committed_chat, monkeypatch):
    db, chat_id, discarded = committed_chat
    limiter = character_rate_limiter.CharacterRateLimiter(enabled=False)
    limiter._is_test_mode = True  # Keep get_character_rate_limiter() from replacing it.
    monkeypatch.setattr(character_rate_limiter, "_rate_limiter", limiter)
    schedule = Mock()
    monkeypatch.setattr(conversation_enrichment, "schedule_auto_tagging", schedule)

    result = await messages.send_message(
        messages.MessageCreate(role="user", content="hello"), Mock(), chat_id, "workspace", "ws", db,
        SimpleNamespace(user=SimpleNamespace(id=1), document=None), None,
    )
    assert discarded == [True]
    (stored,) = db.get_messages_for_conversation(chat_id)
    assert (result.id, result.content) == (stored["id"], "hello")
    schedule.assert_called_once_with(db, chat_id, owner_user_id=1)


@pytest.mark.asyncio
async def test_committed_session_update_returns_prepared_response(committed_chat):
    db, chat_id, discarded = committed_chat

    result = await sessions.update_chat_session(
        sessions.ChatSessionUpdate(title="new"), chat_id, 1, "workspace", "ws", db, SimpleNamespace(id=1),
    )
    assert discarded == [True]
    stored = db.get_conversation_by_id(chat_id)
    assert (stored["title"], stored["version"]) == ("new", 2)
    assert (result.id, result.title, result.version) == (chat_id, "new", 2)
