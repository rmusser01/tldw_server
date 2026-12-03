"""Character-chat turn window and alias-inference cache contracts (perf Batch 2 Stage 6)."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Any

import pytest

from tldw_Server_API.app.core.Character_Chat.modules import character_chat as character_chat_module
from tldw_Server_API.app.core.Character_Chat.modules.character_chat import load_chat_and_character
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration

TOTAL_MESSAGES = 2000


@pytest.fixture
def chat_db(tmp_path):
    db = CharactersRAGDB(tmp_path / "alias-window.db", client_id="alias-window-client")
    try:
        yield db
    finally:
        db.close_all_connections()


def _bulk_insert_messages(db: CharactersRAGDB, conversation_id: str, count: int) -> None:
    """Insert ``count`` alternating user/character messages in one transaction."""
    base = datetime(2026, 1, 1)
    rows = []
    for idx in range(count):
        sender = "User" if idx % 2 == 0 else "Botty"
        rows.append(
            (
                str(uuid.uuid4()),
                conversation_id,
                sender,
                f"msg {idx}",
                (base + timedelta(seconds=idx)).strftime("%Y-%m-%d %H:%M:%S"),
                str(db.client_id),
            )
        )
    with db.transaction() as conn:
        for row in rows:
            conn.execute(
                "INSERT INTO messages (id, conversation_id, sender, content, timestamp, client_id) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                row,
            )


class _MessageFetchSpy:
    """Record get_messages_for_conversation calls."""

    def __init__(self, db: CharactersRAGDB) -> None:
        self.db = db
        self.calls: list[dict[str, Any]] = []
        self._original = db.get_messages_for_conversation
        db.get_messages_for_conversation = self._fetch  # type: ignore[method-assign]

    def _fetch(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append(kwargs if kwargs else {"args": args})
        return self._original(*args, **kwargs)

    def uninstall(self) -> None:
        try:
            del self.db.get_messages_for_conversation  # type: ignore[attr-defined]
        except AttributeError:
            pass


def test_turn_loads_bounded_window(chat_db) -> None:
    assert character_chat_module.CONTEXT_WINDOW_MESSAGES == 400

    char_id = chat_db.add_character_card({"name": "Botty", "first_message": "Hi {{user}}"})
    conv_id = chat_db.add_conversation({"character_id": char_id, "title": "Long"})
    _bulk_insert_messages(chat_db, conv_id, TOTAL_MESSAGES)

    spy = _MessageFetchSpy(chat_db)
    try:
        char_data, history, _ = load_chat_and_character(chat_db, conv_id, "Friend")
    finally:
        spy.uninstall()

    assert char_data and char_data["name"] == "Botty"
    assert len(spy.calls) == 1
    limit = spy.calls[0]["limit"]
    assert limit <= character_chat_module.CONTEXT_WINDOW_MESSAGES

    contents = [content for user_msg, char_msg in history for content in (user_msg, char_msg) if content]
    assert "msg 1999" in contents  # tail preserved
    assert "msg 1600" in contents  # window head
    assert "msg 1599" not in contents  # pre-window rows not loaded
    assert len(contents) <= character_chat_module.CONTEXT_WINDOW_MESSAGES


def test_alias_cache_hit_on_same_count(chat_db, monkeypatch) -> None:
    char_id = chat_db.add_character_card({"name": "Botty", "first_message": "Hi {{user}}"})
    conv_id = chat_db.add_conversation({"character_id": char_id, "title": "Aliases"})
    senders = ["OldName", "User", "OldName", "User", "Botty"]
    for sender in senders:
        chat_db.add_message({"conversation_id": conv_id, "sender": sender, "content": f"hi {sender}"})

    calls = {"count": 0}
    real = character_chat_module._compute_additional_char_aliases

    def counting_aliases(*args: Any, **kwargs: Any):
        calls["count"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(character_chat_module, "_compute_additional_char_aliases", counting_aliases)

    _char_data_1, history_1, _ = load_chat_and_character(chat_db, conv_id, "Friend")
    _char_data_2, history_2, _ = load_chat_and_character(chat_db, conv_id, "Friend")

    assert calls["count"] == 1  # second turn with no new messages hits the cache
    assert history_1 == history_2
    character_messages = [char_msg for _user_msg, char_msg in history_1 if char_msg]
    assert any("hi OldName" in message for message in character_messages)

    # A new message changes the count and forces recomputation.
    chat_db.add_message({"conversation_id": conv_id, "sender": "User", "content": "again"})
    load_chat_and_character(chat_db, conv_id, "Friend")
    assert calls["count"] == 2


def test_explicit_messages_limit_above_default_window_is_honored(chat_db) -> None:
    """Explicit messages_limit > CONTEXT_WINDOW_MESSAGES must not be silently clamped down to 400."""
    char_id = chat_db.add_character_card({"name": "Botty", "first_message": "Hi {{user}}"})
    conv_id = chat_db.add_conversation({"character_id": char_id, "title": "LongExplicit"})
    _bulk_insert_messages(chat_db, conv_id, 700)

    spy = _MessageFetchSpy(chat_db)
    try:
        char_data, history, _ = load_chat_and_character(
            chat_db, conv_id, "Friend", messages_limit=600
        )
    finally:
        spy.uninstall()

    assert char_data and char_data["name"] == "Botty"
    assert len(spy.calls) == 1
    assert spy.calls[0]["limit"] == 600
    contents = [content for user_msg, char_msg in history for content in (user_msg, char_msg) if content]
    assert "msg 699" in contents
    assert "msg 100" in contents
    assert "msg 99" not in contents


def test_alias_cache_returns_copies_and_handles_non_weakrefable_db() -> None:
    """Mutating returned alias lists must not poison the cache, and non-weakrefable DBs must not raise."""
    class _WeakrefDB:
        pass

    class _SlottedDB:
        __slots__ = ()

    window = [
        {"id": "1", "sender": "OldName", "content": "hi"},
        {"id": "2", "sender": "User", "content": "hello"},
        {"id": "3", "sender": "OldName", "content": "again"},
    ]

    db = _WeakrefDB()
    char_aliases_1, user_aliases_1 = character_chat_module._cached_additional_char_aliases(
        db, "conv-copy", 1, "Botty", "Friend", window
    )
    assert "OldName" in char_aliases_1
    char_aliases_1.append("MutatedAlias")
    user_aliases_1.append("MutatedUser")

    char_aliases_2, user_aliases_2 = character_chat_module._cached_additional_char_aliases(
        db, "conv-copy", 1, "Botty", "Friend", window
    )
    assert "MutatedAlias" not in char_aliases_2
    assert "MutatedUser" not in user_aliases_2
    assert "OldName" in char_aliases_2

    # Non-weakrefable DB double falls back without TypeError.
    slotted_char_aliases, _slotted_user_aliases = character_chat_module._cached_additional_char_aliases(
        _SlottedDB(), "conv-slotted", 1, "Botty", "Friend", window
    )
    assert "OldName" in slotted_char_aliases
