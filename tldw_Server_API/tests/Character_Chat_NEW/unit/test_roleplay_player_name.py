"""A reviewed player name is part of the saved behavior of one conversation."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Character_Chat.character_conversation_factory import create_character_conversation
from tldw_Server_API.app.core.Character_Chat.chat_settings_validation import validate_chat_settings_storage
from tldw_Server_API.app.core.Character_Chat.modules.character_prompt_presets import build_custom_system_prompt
from tldw_Server_API.app.core.Character_Chat.roleplay_resume_contract import RoleplayResumeConflictError
from tldw_Server_API.app.core.Character_Chat.roleplay_resume_prompt import build_roleplay_resume_messages
from tldw_Server_API.app.core.Chat.history_context import _apply_versioned_history_to_request, project_history_context
from tldw_Server_API.app.core.Chat.history_selection import HistorySelectionError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, InputError


@pytest.mark.parametrize("value", ["", "   ", "x" * 129, None, 7, "\nKit", "a\u202eb", "a\u2028b", "\ud800"])
def test_storage_rejects_invalid_player_names(value):
    with pytest.raises(InputError, match="player name"):
        validate_chat_settings_storage({"roleplayPlayerName": value})


def test_settings_normalize_a_bounded_plain_name():
    name = "星" * 128
    assert validate_chat_settings_storage({"roleplayPlayerName": f" {name} "}) == {"roleplayPlayerName": name}


@pytest.mark.parametrize("saved_name", [None, "Captain <CHAR> {{description}}"])
@pytest.mark.parametrize("selected_durable", [False, True])
def test_both_prompt_contracts_render_the_saved_player_after_reopening(tmp_path, saved_name, selected_durable):
    db_path = tmp_path / "player.db"
    db = CharactersRAGDB(db_path, client_id="player-test")
    card = db.add_character_card({"name": "Rowan", "description": "Looking for {{user}}."})
    cid = create_character_conversation(
        db, conversation_data={"title": "Harbor", "character_id": card}, provider="local-llm", model="local-test",
        conversation_settings={"roleplayPlayerName": saved_name} if saved_name else {},
    )
    db.close_all_connections()

    db = CharactersRAGDB(db_path, client_id="player-test")
    try:
        state = db.conversation_resume_store.get_roleplay_resume_state(cid, owner_client_id="player-test")
        context, _ = build_roleplay_resume_messages(state, [])
        selected_card, _, selected_context = project_history_context(state)
        expected = saved_name or "User"
        assert context["user_name"] == expected
        assert f"Looking for {expected}." in context["card"]["system_prompt"]
        assert f"Looking for {expected}." in selected_card["system_prompt"]
        messages = []
        _apply_versioned_history_to_request(
            request_data=SimpleNamespace(), request_messages=[], runtime_state={},
            history_snapshot=SimpleNamespace(nodes=[{"id": "turn", "role": "assistant"}]),
            selected_content=[{"id": "turn", "message": "Follow me, {{user}}.", "images": [],
                               "_message_version": 1, "extra_metadata": {}}],
            character_card=selected_card, continue_prefix=None, assistant_context=selected_context,
            historical_msgs=messages, server_existing_input=None, admission={"input_message_id": "new"},
            history_selection=None, selected_durable=selected_durable,
            regenerate_reply_id=None, continue_reply_id=None, overlap_cut=0,
        )
        expected_text = "Follow me, {{user}}." if selected_durable else f"Follow me, {expected}."
        assert messages[0]["content"] == expected_text
        overrides = state["materialized_settings"]["values"]["behavior_controls"]["applied_overrides"]
        if saved_name is None:
            assert "roleplayPlayerName" not in overrides
        else:
            assert overrides["roleplayPlayerName"] == saved_name
            changed = deepcopy(state)
            changed["settings"]["roleplayPlayerName"] = "Someone else"
            with pytest.raises(RoleplayResumeConflictError):
                build_roleplay_resume_messages(changed, [])
            with pytest.raises(HistorySelectionError):
                project_history_context(changed)
    finally:
        db.close_all_connections()


def test_custom_template_preserves_tokens_inside_the_player_name():
    rendered = build_custom_system_prompt(
        {"description": "address {{user}}"}, "Rowan", "Kit {{description}} <CHAR>",
        ["scene"], {"scene": "{{user}}: {{description}}"},
    )
    assert rendered == "Kit {{description}} <CHAR>: address Kit {{description}} <CHAR>"


def test_unnamed_custom_presets_keep_their_existing_field_expansion():
    rendered = build_custom_system_prompt(
        {"description": "{{scenario}}", "scenario": "The harbor"}, "Rowan", None,
        ["scene"], {"scene": "{{description}}"},
    )
    assert rendered == "The harbor"
