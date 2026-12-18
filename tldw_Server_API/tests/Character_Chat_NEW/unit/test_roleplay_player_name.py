"""A reviewed player name is part of the saved behavior of one conversation."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.schemas.chat_session_schemas import ChatSessionCreate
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


PLAYER = {"id": "86fb0134-2ce8-46d3-96b2-fd77c25af230", "name": "Kit <CHAR>", "description": "Scout {{user}}."}


def test_player_persona_creation_requires_a_personal_character_chat():
    """The player belongs to the tracked character session, separate from assistant identity."""
    request = ChatSessionCreate(character_id=1, player_persona=PLAYER)
    assert request.model_dump(mode="json", exclude_unset=True)["player_persona"] == PLAYER
    assert request.assistant_kind == "character"
    for options in (
        {},
        {"assistant_kind": "persona", "assistant_id": "abc"},
        {"scope_type": "workspace", "workspace_id": "w", "character_id": 1},
    ):
        with pytest.raises(ValidationError):
            ChatSessionCreate(**options, player_persona=PLAYER)


@pytest.mark.parametrize(
    "invalid",
    [
        {"id": ""},
        {"id": "no"},
        {"id": 1},
        {"name": "  "},
        {"name": "Hi\nKit"},
        {"description": "a" * 2001},
        {"description": None},
        {"description": "\x00"},
        {"portrait": "face.png"},
    ],
)
def test_player_persona_rejects_invalid_creation_values(invalid):
    with pytest.raises(ValidationError):
        ChatSessionCreate(character_id=1, player_persona={**PLAYER, **invalid})


@pytest.mark.parametrize(
    "invalid",
    [
        {"roleplayPlayerId": "bad"},
        {"roleplayPlayerId": 2},
        {"roleplayPlayerDescription": "a" * 2001},
        {"roleplayPlayerDescription": "a\u202eb"},
        {"roleplayPlayerDescription": None},
        {"roleplayPlayerDescription": "\x01"},
        {"roleplayPlayerId": ""},
    ],
)
def test_settings_validate_profile_fields_together(invalid):
    with pytest.raises(InputError):
        validate_chat_settings_storage(
            {
                "roleplayPlayerId": PLAYER["id"],
                "roleplayPlayerName": PLAYER["name"],
                "roleplayPlayerDescription": PLAYER["description"],
                **invalid,
            }
        )


def test_saved_player_description_is_literal_and_bound_to_both_prompt_contracts(tmp_path):
    """Both protected dispatch paths use frozen values after reopening the store."""
    path = tmp_path / "persona.db"
    settings = {
        "roleplayPlayerId": PLAYER["id"],
        "roleplayPlayerName": PLAYER["name"],
        "roleplayPlayerDescription": "  {{user}} <CHAR>\r\n\t{{description}} " + "💡" * 1965,
    }
    db = CharactersRAGDB(path, client_id="owner")
    try:
        card = db.add_character_card({"name": "Ari", "description": "A librarian."})
        cid = create_character_conversation(
            db,
            conversation_data={"character_id": card, "title": "Library"},
            provider="local-llm",
            model="local-test",
            conversation_settings=settings,
        )
    finally:
        db.close_all_connections()

    db = CharactersRAGDB(path, client_id="owner")
    try:
        state = db.conversation_resume_store.get_roleplay_resume_state(cid)
        description = settings["roleplayPlayerDescription"].replace("\r\n", "\n")
        assert state["settings"]["roleplayPlayerDescription"] == description
        context, _ = build_roleplay_resume_messages(state, [])
        selected, _, _ = project_history_context(state)
        for prompt in (context["card"]["system_prompt"], selected["system_prompt"]):
            assert PLAYER["name"] in prompt
            assert description in prompt
            assert PLAYER["id"] not in prompt
        for key in ("roleplayPlayerId", "roleplayPlayerDescription"):
            changed = deepcopy(state)
            del changed["settings"][key]
            with pytest.raises(RoleplayResumeConflictError):
                build_roleplay_resume_messages(changed, [])
            with pytest.raises(HistorySelectionError):
                project_history_context(changed)
    finally:
        db.close_all_connections()


def test_invalid_legacy_player_label_cannot_become_message_metadata():
    """Older persisted settings may contain a non-text player value."""
    from tldw_Server_API.app.core.DB_Management.chacha.message_store import original_player_name

    settings = {"roleplayResumeV1": {}, "roleplayPlayerName": {"name": "Kit"}}
    assert original_player_name(settings) is None
