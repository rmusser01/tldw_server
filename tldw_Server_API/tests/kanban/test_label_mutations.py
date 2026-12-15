"""Owner and activity invariants for Kanban label changes."""

import sqlite3
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management.Kanban_DB import (
    KanbanDB,
    NotFoundError,
)


def _snapshot(db: KanbanDB, card_id: int) -> tuple[Any, ...]:
    """Read associations, version and history through the normal facade."""
    return db.get_card_labels(card_id), db.get_card(card_id), db.get_card_activities(card_id)


@pytest.mark.integration
def test_mixed_board_labels_rejected_without_partial_edits(kanban_db: KanbanDB, sample_card: dict[str, Any]) -> None:
    """Reject incompatible assignments and batches while retaining an idempotent single DELETE."""
    from tldw_Server_API.app.api.v1.API_Deps.kanban_deps import get_kanban_db_for_user
    from tldw_Server_API.app.api.v1.endpoints.kanban import kanban_cards, kanban_labels
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user

    db = kanban_db
    board = db.create_board(name="Second", client_id="second")
    column = db.create_list(board_id=board["id"], name="Inbox", client_id="inbox")
    other = db.create_card(list_id=column["id"], title="Other", client_id="other")
    cards = [sample_card["id"], other["id"]]
    label = db.create_label(sample_card["board_id"], "Ready", "green")["id"]
    db.assign_label_to_card(cards[0], label)
    before = [_snapshot(db, card) for card in cards]

    app = FastAPI()
    app.include_router(kanban_cards.router)
    app.include_router(kanban_labels.router)
    app.dependency_overrides[get_kanban_db_for_user] = lambda: db
    app.dependency_overrides[get_request_user] = lambda: User(
        id=1, username="tester", email="test@example.com", is_active=True, is_admin=True
    )
    with TestClient(app) as client:
        path = f"/cards/{other['id']}/labels/{label}"
        assert client.post(path).status_code == 400
        for field in ("add_label_ids", "remove_label_ids"):
            response = client.post("/cards/bulk-label", json={"card_ids": cards, field: [label]})
            assert response.status_code == 400, response.text
            assert [_snapshot(db, card) for card in cards] == before
        assert client.delete(path).status_code == 204
        # Simulate an existing bad association left by older bulk operations.
        with db._transaction() as conn:
            conn.execute(
                "INSERT INTO kanban_card_labels(card_id, label_id) VALUES (?, ?)",
                (cards[1], label),
            )
        assert client.delete(path).status_code == 204
        assert client.delete(path).status_code == 204
        assert db.get_card_labels(cards[1]) == []
        assert db.get_card_activities(cards[1], action_type="label_removed")[1] == 1
        assert client.delete(f"/cards/{other['id']}/labels/9999").status_code == 204


def test_bulk_labels_respect_board_owner(
    kanban_db: KanbanDB, sample_card: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even a misplaced board record cannot be mutated or used as a label source."""
    db = kanban_db
    label = db.create_label(sample_card["board_id"], "Ready", "green")["id"]
    card = sample_card["id"]
    before = _snapshot(db, card)
    with monkeypatch.context() as patch:
        patch.setattr(db, "user_id", "other")
        with pytest.raises(NotFoundError):
            db.assign_label_to_card(card, label)
        with pytest.raises(NotFoundError):
            db.bulk_label_cards([card], [label])
    assert _snapshot(db, card) == before


def test_bulk_labels_count_and_log_only_net_changes(
    kanban_db: KanbanDB, sample_card: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A duplicate or overlapping request has the final state of remove then add."""
    db = kanban_db
    first = sample_card["id"]
    second = db.create_card(sample_card["list_id"], title="Another", client_id="second")["id"]
    ready, absent, old = [
        db.create_label(sample_card["board_id"], name, "green")["id"] for name in ("Ready", "Absent", "Old")
    ]
    db.assign_label_to_card(first, old)
    db.assign_label_to_card(second, ready)
    before = _snapshot(db, second)
    indexed = []
    monkeypatch.setattr(db, "_sync_vector_index_for_card_ids", indexed.extend)
    request = {
        "card_ids": [first, second, first],
        "add_label_ids": [ready, ready],
        "remove_label_ids": [old, old, absent, ready],
    }
    assert db.bulk_label_cards(**request) == {"success": True, "updated_count": 1}
    assert [row["id"] for row in db.get_card_labels(first)] == [ready]
    assert db.get_card(first)["version"] == sample_card["version"] + 1
    removed, count = db.get_card_activities(first, action_type="label_removed")
    assert count == 1
    assert removed[0]["details"]["label_name"] == "Old"
    assert removed[0]["details"]["card_title"] == sample_card["title"]
    assert db.get_card_activities(first, action_type="label_assigned")[1] == 2
    after = _snapshot(db, first)
    assert db.bulk_label_cards(**request)["updated_count"] == 0
    assert _snapshot(db, first) == after
    assert _snapshot(db, second) == before
    assert indexed == [first]


def test_bulk_labels_validate_every_target_before_writing(kanban_db: KanbanDB, sample_card: dict[str, Any]) -> None:
    """Missing targets cannot cause partial edits."""
    db = kanban_db
    card = sample_card["id"]
    label = db.create_label(sample_card["board_id"], "Ready", "green")["id"]
    before = _snapshot(db, card)
    with pytest.raises(NotFoundError):
        db.bulk_label_cards([card], [label], [9999])
    with pytest.raises(NotFoundError):
        db.bulk_label_cards([card, 9999], [label])
    assert _snapshot(db, card) == before


def test_activity_failure_rolls_back_whole_batch(
    kanban_db: KanbanDB, sample_card: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure on the second card must also undo the first."""
    db = kanban_db
    other = db.create_card(sample_card["list_id"], title="Another", client_id="second")
    cards = [sample_card["id"], other["id"]]
    label = db.create_label(sample_card["board_id"], "Ready", "green")["id"]
    before = [_snapshot(db, card) for card in cards]
    log = db._log_activity_internal
    calls = 0

    def fail_second(*args: Any, **kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise sqlite3.IntegrityError("activity rejected")
        log(*args, **kwargs)

    monkeypatch.setattr(db, "_log_activity_internal", fail_second)
    with pytest.raises(sqlite3.IntegrityError, match="activity rejected"):
        db.bulk_label_cards(cards, [label])
    assert [_snapshot(db, card) for card in cards] == before
