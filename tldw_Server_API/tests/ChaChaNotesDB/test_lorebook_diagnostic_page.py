"""Projection invariants for lorebook diagnostics."""

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.unit


@pytest.fixture
def library(tmp_path):
    db = CharactersRAGDB(str(tmp_path / "library.db"), client_id="owner")
    try:
        yield db
    finally:
        db.close_all_connections()


def test_participant_names_omit_deleted_and_unrequested_cards(library):
    first = library.add_character_card({"name": "Mira"})
    second = library.add_character_card({"name": "Finn"})
    library.add_character_card({"name": "Other"})
    library.soft_delete_character_card(second, expected_version=1)
    assert library.character_store.get_character_names_by_ids([second, first, first]) == {first: "Mira"}


def test_diagnostics_recheck_owner_and_scope_and_count_only_live_turns(library):
    chat = library.add_conversation({"title": "Journal"})
    library.add_message({"conversation_id": chat, "sender": "assistant", "content": "no diagnostics"})
    mid = library.add_message(
        {"conversation_id": chat, "sender": "assistant", "image_data": b"img", "image_mime_type": "image/png"}
    )
    library.add_message_metadata(mid, extra={"lorebook_diagnostics": [{"entry_id": 12}]})

    def page(owner="owner", scope="global", workspace=None):
        return library.message_store.get_lorebook_diagnostics_page(
            chat,
            client_id=owner,
            scope_type=scope,
            workspace_id=workspace,
            is_assistant=lambda sender: sender == "assistant",
            limit=20,
            offset=0,
            newest_first=False,
        )

    total, rows = page()
    assert total == 1
    assert rows[0]["turn_number"] == 2
    assert rows[0]["diagnostics"] == [{"entry_id": 12}]
    assert page(owner="other") == (0, [])
    assert page(scope="workspace", workspace="elsewhere") == (0, [])
    library.soft_delete_conversation(chat, expected_version=library.get_conversation_by_id(chat)["version"])
    assert page() == (0, [])
