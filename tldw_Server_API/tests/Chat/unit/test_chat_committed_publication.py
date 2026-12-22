"""Regression tests for chat publication boundaries."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions as sessions
from tldw_Server_API.app.api.v1.endpoints import character_messages as messages
from tldw_Server_API.app.core.Chat import conversation_enrichment
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import KeywordPublicationCommittedCleanupError


@pytest.fixture
def committed_db():
    """Simulate a discarded checkout after the write committed."""
    @contextmanager
    def publication():
        yield object()
        raise KeywordPublicationCommittedCleanupError("checkout discarded")

    db = Mock(backend_type=BackendType.SQLITE)
    db.get_connection.return_value.in_transaction = False
    db._keyword_publication = publication
    conversation = dict(id="chat", client_id="1", scope_type="workspace", workspace_id="ws", version=1)
    db.get_conversation_by_id.return_value = conversation
    db.conversation_resume_store.get_roleplay_resume_state.return_value = {
        "conversation": conversation, "message_count": 0,
    }
    return db


@pytest.mark.asyncio
async def test_committed_workspace_send_returns_response_and_enriches_once(committed_db, monkeypatch):
    db = committed_db
    db.get_message_by_id.return_value = {"content": "hello"}
    post = Mock(return_value="message")
    schedule = Mock()
    response = object()
    monkeypatch.setattr(messages, "_verify_message_send_access", AsyncMock(return_value={}))
    monkeypatch.setattr(messages, "_active_message_sync_service", Mock(return_value=None))
    monkeypatch.setattr(messages, "get_character_rate_limiter", Mock())
    monkeypatch.setattr(messages._Character_Chat_Lib_facade, "post_message_to_conversation", post)
    monkeypatch.setattr(messages, "_convert_db_message_to_response", Mock(return_value=response))
    monkeypatch.setattr(conversation_enrichment, "schedule_auto_tagging", schedule)

    result = await messages.send_message(
        messages.MessageCreate(role="user", content="hello"), Mock(), "chat", "workspace", "ws", db,
        SimpleNamespace(user=SimpleNamespace(id=1), document=None), None,
    )
    assert result is response
    post.assert_called_once()
    schedule.assert_called_once_with(db, "chat", owner_user_id=1)


@pytest.mark.asyncio
async def test_committed_session_update_returns_prepared_response(committed_db, monkeypatch):
    db = committed_db
    db.get_messages_for_conversation.return_value = []
    response = object()
    monkeypatch.setattr(sessions, "_active_chat_sync_service", Mock(return_value=None))
    monkeypatch.setattr(sessions, "_attach_conversation_assistant_names", Mock())
    monkeypatch.setattr(sessions, "_convert_db_conversation_to_response", Mock(return_value=response))

    result = await sessions.update_chat_session(
        sessions.ChatSessionUpdate(title="new"), "chat", 1, "workspace", "ws", db, SimpleNamespace(id=1),
    )
    assert result is response
    db.update_conversation.assert_called_once_with("chat", {"title": "new"}, 1)
