"""Coverage of bounded character-chat summaries with gaps in the history."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.api.v1.endpoints.character_chat_sessions import (
    _apply_auto_summary_to_prompt_messages,
)

pytestmark = pytest.mark.unit


def _summarize(messages, *, offset=0):
    db = SimpleNamespace(
        get_message_metadata=lambda mid: {"extra": {"pinned": mid == "m2"}},
        upsert_conversation_settings=Mock(),
    )
    retained, summary = _apply_auto_summary_to_prompt_messages(
        db=db,
        chat_id="chat",
        settings_row={
            "settings": {
                "autoSummaryEnabled": True,
                "autoSummaryThresholdMessages": 12,
                "autoSummaryWindowMessages": 10,
                "pinnedMessageIds": ["m1"],
            }
        },
        prompt_messages=messages,
        persist_summary=True,
        offset=offset,
        primary_character_name="Ari",
        participant_aliases=set(),
        char_name="Ari",
        user_name="User",
    )
    return retained, summary, db.upsert_conversation_settings


def test_only_rendered_turns_contribute_to_summary_coverage():
    messages = [{"id": f"m{n}", "sender": "user", "content": f"turn-{n}"} for n in range(50)]
    messages[0]["content"] = None
    messages[4]["content"] = " \t "
    messages[28]["content"] = "first-overflow-marker"

    retained, summary, write = _summarize(messages)

    assert summary.splitlines() == [f"- user: turn-{n}" for n in [3, *range(5, 28)]]
    assert retained == messages[:3] + [messages[4]] + messages[28:]
    write.assert_called_once()
    saved = write.call_args.args[1]["summary"]
    assert saved["sourceRange"] == {"fromMessageId": "m3", "toMessageId": "m27"}
    assert saved["compressedCount"] == 24


def test_unrepresented_turns_survive_without_stable_ids():
    messages = [{"sender": "user", "content": "x" * 250}] * 40

    retained, summary, write = _summarize(messages)

    assert summary.splitlines() == ["- user: " + "x" * 217 + "..."] * 24
    assert retained == messages[24:]
    write.assert_not_called()


@pytest.mark.parametrize(
    ("count", "offset", "content"),
    [(11, 0, "short"), (12, 0, "threshold"), (50, 1, "page"), (50, 0, "  ")],
)
def test_uncompressed_histories_remain_intact(count, offset, content):
    messages = [{"id": f"m{n}", "sender": "user", "content": content} for n in range(count)]

    retained, summary, write = _summarize(messages, offset=offset)

    assert retained == messages
    assert summary == ""
    write.assert_not_called()
