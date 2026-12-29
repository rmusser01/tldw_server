"""Exercise Kanban board boundaries before applying a batch."""

import pytest

from tldw_Server_API.app.core.DB_Management.Kanban_DB import InputError, NotFoundError


def test_label_batch_rejects_cards_on_different_boards(kanban_db, sample_card, sample_board):
    other = kanban_db.create_board(name="Second", client_id="other-board")
    target = kanban_db.create_list(board_id=other["id"], name="Other", client_id="other-list")
    second = kanban_db.create_card(list_id=target["id"], title="Another", client_id="second")
    label = kanban_db.create_label(board_id=sample_board["id"], name="Bug", color="red")

    with pytest.raises(InputError):
        kanban_db.bulk_label_cards([sample_card["id"], second["id"]], add_label_ids=[label["id"]])
    for card in (sample_card, second):
        assert kanban_db.get_card(card["id"])["version"] == card["version"]


@pytest.mark.parametrize("action", ["add", "remove", "archive", "delete"])
def test_bulk_write_rechecks_board_owner(kanban_db, sample_card, sample_board, monkeypatch, action):
    label = kanban_db.create_label(board_id=sample_board["id"], name="Bug", color="red")
    ids = [sample_card["id"]]
    if action == "remove":
        kanban_db.bulk_label_cards(ids, add_label_ids=[label["id"]])
    before = kanban_db.get_card(ids[0])
    # Exercise a shared connection with a different current principal.
    with monkeypatch.context() as context:
        context.setattr(kanban_db, "user_id", "2")
        with pytest.raises(NotFoundError):
            if action == "archive":
                kanban_db.bulk_archive_cards(ids)
            elif action == "delete":
                kanban_db.bulk_delete_cards(ids)
            elif action == "add":
                kanban_db.bulk_label_cards(ids, add_label_ids=[label["id"]])
            else:
                kanban_db.bulk_label_cards(ids, remove_label_ids=[label["id"]])
    assert kanban_db.get_card(ids[0]) == before
