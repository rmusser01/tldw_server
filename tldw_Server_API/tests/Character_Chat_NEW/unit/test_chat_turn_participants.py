"""Turn resolution keeps configured speaker order while reading cards in batches."""

from unittest.mock import Mock

import pytest

from tldw_Server_API.app.api.v1.endpoints.character_chat_sessions import _resolve_chat_turn_context

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("count", [1, 50])
def test_turn_reads_participants_once_and_preserves_saved_order(character_db, monkeypatch, count):
    with character_db.transaction():
        ids = [
            character_db.add_character_card({"name": f"Speaker {i}", "description": f"Profile {i}"})
            for i in range(count)
        ]
        deleted = character_db.add_character_card({"name": "Removed"})
        assert character_db.soft_delete_character_card(deleted, expected_version=1)

    expected = list(reversed(ids))
    primary = expected[0]
    settings = {
        "settings": {
            "participantCharacterIds": [deleted, 999_999, str(primary), *expected, *ids, True, None],
            "turnTakingMode": "round-robin",
        }
    }
    query = Mock(wraps=character_db.execute_query)
    monkeypatch.setattr(character_db, "execute_query", query)
    context = _resolve_chat_turn_context(
        character_db,
        {"character_id": primary},
        settings,
        [{"sender": "Speaker_1"}, {"sender": "user"}],
        directed_character_id=deleted,
    )
    assert [p["id"] for p in context["participants"]] == expected
    assert context["active_character_id"] == ids[0]
    assert context["active_character"]["description"] == "Profile 0"
    assert context["turn_taking_mode"] == ("single" if count == 1 else "round_robin")
    assert not context["directed_character_applied"]
    assert context["participant_aliases"] == {f"speaker{sep}{i}" for i in range(count) for sep in (" ", "_")}
    assert query.call_count == 1

    query.reset_mock()
    directed = _resolve_chat_turn_context(
        character_db, {"character_id": primary}, settings, [{"sender": "Speaker 1"}], directed_character_id=str(primary)
    )
    assert directed["directed_character_applied"]
    assert directed["active_character_id"] == primary
    assert query.call_count == 1


@pytest.mark.parametrize(
    "conversation",
    [{}, {"character_id": None, "assistant_kind": "persona", "assistant_id": "p"}, {"character_id": 42}],
)
def test_unavailable_participants_use_assistant_without_a_second_lookup(conversation):
    db = Mock()
    db.get_character_card_by_id.return_value = None
    db.get_character_cards_by_ids.return_value = {}
    context = _resolve_chat_turn_context(db, conversation, None, [])
    assert context["active_character_id"] == (conversation.get("character_id") or 0)
    assert context["active_character"] == {}
    assert context["active_character_name"] == "Assistant"
    assert context["participant_aliases"] == {"assistant"}
    assert context["turn_taking_mode"] == "single"
    db.get_character_card_by_id.assert_not_called()
    if conversation.get("character_id"):
        db.get_character_cards_by_ids.assert_called_once_with([42])
    else:
        db.get_character_cards_by_ids.assert_not_called()


def test_large_turn_uses_bounded_batches_and_preserves_order_across_them():
    ids = list(range(1_001, 0, -1))
    db = Mock()
    db.get_character_cards_by_ids.side_effect = lambda batch: {
        i: {"id": i, "name": f"Speaker {i}"} for i in reversed(batch)
    }
    db.get_character_card_by_id.return_value = None
    context = _resolve_chat_turn_context(
        db,
        {"character_id": ids[0]},
        {"settings": {"participant_character_ids": ids, "turnTakingMode": "round_robin"}},
        [{"sender": "Speaker_502"}],
    )
    assert [p["id"] for p in context["participants"]] == ids
    assert context["active_character_id"] == 501
    assert [len(call.args[0]) for call in db.get_character_cards_by_ids.call_args_list] == [500, 500, 1]
    db.get_character_card_by_id.assert_not_called()
