import pytest

from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint
from tldw_Server_API.app.api.v1.schemas.chat_request_schemas import (
    ChatCompletionRequestMessageContentPartText,
)
from tldw_Server_API.app.core.Chat.persistence_service import prepare_native_history_message


@pytest.mark.asyncio
async def test_process_content_handles_pydantic_parts():
    part = ChatCompletionRequestMessageContentPartText(type="text", text="hello")

    text_parts, images = await chat_endpoint._process_content_for_db_sync([part], "conv-1")

    assert text_parts == ["hello"]
    assert images == []


@pytest.mark.asyncio
async def test_prepare_native_reply_keeps_answer_when_thinking_exceeds_limit():
    reply = {"role": "assistant", "content": "<think>" + "Thinking " * 10 + "</think>Short answer."}

    prepared = await prepare_native_history_message(
        reply,
        "conv-1",
        chat_endpoint._process_content_for_db_sync,
        max_assistant_text_length=64,
    )

    assert prepared["content"] == "Short answer."


@pytest.mark.parametrize("extra", [None, {}, {"image_details": ["auto", "auto"]}])
def test_saved_image_details_default_legacy_rows_to_auto(extra):
    from tldw_Server_API.app.core.Chat.chat_service import _saved_image_details

    assert _saved_image_details(extra, 2) == ["auto", "auto"]


@pytest.mark.parametrize("details", [[], ["high"], ["high", "invalid"], "high", [{}, "low"]])
def test_saved_image_details_reject_partial_or_unsupported_options(details):
    from fastapi import HTTPException

    from tldw_Server_API.app.core.Chat.chat_service import _saved_image_details

    with pytest.raises(HTTPException) as error:
        _saved_image_details({"image_details": details}, 2)
    assert error.value.status_code == 409


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["assistant", "user", "tool"])
async def test_only_settled_character_answers_resolve_emotes(role: str) -> None:
    """Emotes belong to the visible answer and cannot be forged through thinking or inputs."""
    thought = "<think>Draft.\nEmote: hidden\n</think>"
    raw = thought + "Emote: warm\nHello\n" + "<think>More.</think>Emote: calm\nThere"
    prepared = await prepare_native_history_message(
        {"role": role, "content": raw}, "conv-1", chat_endpoint._process_content_for_db_sync,
        character_emotes=True,
    )
    if role == "assistant":
        assert prepared["content"] == thought + "Hello\n<think>More.</think>There"  # nosec B101
        assert prepared["extra_metadata"]["emote_events"] == [  # nosec B101
            {"state": "warm", "at_char": 0}, {"state": "calm", "at_char": 6},
        ]
        assert prepared["extra_metadata"]["mood_label"] == "calm"  # nosec B101
    else:
        assert prepared["content"] == raw  # nosec B101
        assert prepared["extra_metadata"] == {"sender_role": role}  # nosec B101


@pytest.mark.asyncio
async def test_emote_only_character_answer_preserves_empty_reply_policy() -> None:
    """A directive alone cannot create a blank assistant row."""
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as error:
        await prepare_native_history_message(
            {"role": "assistant", "content": "Emote: happy"}, "conv-1",
            chat_endpoint._process_content_for_db_sync, character_emotes=True,
        )
    assert error.value.status_code == 422  # nosec B101


@pytest.mark.asyncio
async def test_character_continue_resolves_only_the_new_reply_and_offsets_visible_prefix() -> None:
    """A leading directive must not merge into text or change a historical prefix."""
    prefix = "Emote: old\n😀  "
    prepared = await prepare_native_history_message(
        {"role": "assistant", "content": "Emote: warm\n hello"},
        "conv-1", chat_endpoint._process_content_for_db_sync, character_emotes=True, continue_prefix=prefix,
    )
    assert prepared["content"] == "Emote: old\n😀 hello"  # nosec B101
    assert prepared["extra_metadata"]["emote_events"] == [{"state": "warm", "at_char": 13}]  # nosec B101
