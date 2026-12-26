"""Character completion transaction edge cases without a provider."""

import sqlite3
from unittest.mock import MagicMock

import pytest

from tldw_Server_API.app.core.Character_Chat.modules.character_chat import post_character_completion
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("driver_error", [sqlite3.OperationalError, BackendDatabaseError])
def test_completion_translates_driver_failure(driver_error: type[Exception]) -> None:
    """A raw driver error must follow the endpoint's ordinary DB error mapping."""
    db = MagicMock()
    db.message_store.count_messages_for_conversation.return_value = 1
    db.message_store.add_message.return_value = "reply"
    db.message_store.add_message_metadata.side_effect = driver_error("driver detail")

    with pytest.raises(CharactersRAGDBError) as failure:
        post_character_completion(
            db,
            "chat",
            character_name="Iris",
            user_message=None,
            assistant_message="Done",
            tool_calls=None,
            metadata_extra={"speaker_character_name": "Iris"},
            owner_user_id=1,
        )
    assert "driver detail" not in str(failure.value)
    db.update_conversation.assert_not_called()


def test_completion_without_append_only_posts_the_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    """No generated user post or parent ID is needed when replying to existing history."""
    db = MagicMock()
    db.message_store.count_messages_for_conversation.return_value = 1
    db.message_store.add_message.return_value = "reply"
    db.message_store.add_message_metadata.return_value = True
    monkeypatch.setattr("tldw_Server_API.app.core.Chat.conversation_enrichment.schedule_auto_tagging", MagicMock())
    ids = post_character_completion(
        db,
        "chat",
        character_name="Iris",
        user_message=None,
        assistant_message="Done",
        tool_calls=None,
        metadata_extra={"speaker_character_name": "Iris"},
        owner_user_id=1,
    )
    assert ids == (None, "reply")
    db.message_store.add_message.assert_called_once()
    posted = db.message_store.add_message.call_args.args[0]
    assert (posted["sender"], posted["content"], posted["parent_message_id"]) == ("Iris", "Done", None)
