"""Regression coverage for work proportional to the displayed character history."""

import base64
from unittest.mock import Mock, patch

import pytest

from tldw_Server_API.app.core.Character_Chat.modules import character_chat as chat


def test_alias_discovery_reads_the_page_once():
    class MessagePage(list):
        visits = 0

        def __iter__(self):
            for message in super().__iter__():
                self.visits += 1
                yield message

    names = [f"Festival guest {i}" for i in range(1000)]
    page = MessagePage({"sender": name} for name in names * 2)
    assert chat._compute_additional_char_aliases(page, "Bot", "Reader", "User") == (names, [])
    assert page.visits == 2000


def test_aliases_preserve_first_position_and_last_qualifying_spelling():
    names = ["First", "Echo", "ECHO", "Echo", "ECHO", "One-off", "reader", "Bot", "system", "[aside]"]
    page = [{"sender": name} for name in names]
    assert chat._compute_additional_char_aliases(page, "Bot", "Reader", "User") == (["First", "ECHO"], [])


@pytest.mark.parametrize("order", ["ASC", "DESC"])
def test_text_and_rich_history_only_encode_returned_attachments(order):
    page = [
        {
            "id": "one",
            "sender": "User",
            "content": "hello",
            "image_data": b"old",
            "image_mime_type": "image/gif",
            "images": [
                {"position": 1, "image_data": b"alternate", "image_mime_type": "image/png"},
                {"position": 0, "image_data": b"primary", "image_mime_type": "image/jpeg"},
                {"position": 1, "image_data": None},
            ],
        },
        {"id": "two", "sender": "Bot", "content": "hi"},
        {"id": "three", "sender": "User", "content": "again", "image_data": b"legacy", "image_mime_type": "image/gif"},
    ]
    db = Mock()
    db.get_messages_for_conversation.return_value = page if order == "ASC" else page[::-1]
    pairs = [("hello", "hi"), ("again", None)]
    with patch.object(chat.base64, "b64encode", wraps=base64.b64encode) as encode:
        assert chat.process_db_messages_to_ui_history(page, "Bot", "Reader") == pairs
        text = chat.retrieve_conversation_messages_for_ui(
            db, "c", "Bot", "Reader", order=order, char_first_message_hint="hi"
        )
        assert text == (pairs if order == "ASC" else pairs[::-1])
        assert encode.call_count == 0

        turns = chat.retrieve_conversation_messages_for_ui(
            db, "c", "Bot", "Reader", order=order, rich_output=True, char_first_message_hint="hi"
        )
        assert encode.call_count == 3
    first, last = turns if order == "ASC" else turns[::-1]
    attachments = first["user"]["attachments"] + last["user"]["attachments"]
    assert [(a["position"], a["mime_type"], base64.b64decode(a["data"])) for a in attachments] == [
        (0, "image/jpeg", b"primary"),
        (1, "image/png", b"alternate"),
        (0, "image/gif", b"legacy"),
    ]
