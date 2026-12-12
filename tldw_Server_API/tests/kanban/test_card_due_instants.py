"""Chronological due-date filters over existing per-user Kanban databases."""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pytest

from tldw_Server_API.app.core.DB_Management import Kanban_DB


@pytest.fixture
def dated_board(kanban_db, sample_board, sample_list, monkeypatch):
    class FixedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2025, 1, 15, 12, 0, 0, 500000, tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(Kanban_DB, "datetime", FixedClock)
    # Seed values directly to represent databases written by older releases.
    rows = [
        ("yesterday", "2025-01-14", False),
        ("morning", "2025-01-15T10:00:00Z", False),
        ("micro-before", "2025-01-15T16:00:00.499999+04:00", False),
        ("equal", "2025-01-15 06:30:00.500000-05:30", False),
        ("micro-after", "2025-01-15 12:00:00.500001", False),
        ("tomorrow", "2025-01-16 00:00:00", False),
        ("finished", "2025-01-14T11:00:00Z", True),
        ("undated", None, False),
        ("unreadable", "unknown", False),
    ]
    for title, raw_date, completed in rows:
        card = kanban_db.create_card(list_id=sample_list["id"], title=title, client_id=title, due_complete=completed)
        with closing(sqlite3.connect(kanban_db.db_path)) as conn, conn:
            conn.execute("UPDATE kanban_cards SET due_date=? WHERE id=?", (raw_date, card["id"]))
    return sample_board["id"]


@pytest.mark.parametrize(
    ("filters", "titles"),
    [
        ({"overdue": True}, ["yesterday", "morning", "micro-before"]),
        ({"due_before": "2025-01-15T13:00:00.500000+01:00"}, ["yesterday", "morning", "micro-before", "finished"]),
        ({"due_after": "2025-01-15T07:00:00.500000-05:00"}, ["micro-after", "tomorrow"]),
        ({"has_due_date": False}, ["undated", "unreadable"]),
    ],
)
def test_historical_due_filters_compare_instants(kanban_db, dated_board, filters, titles):
    cards, total = kanban_db.get_board_cards_filtered(board_id=dated_board, **filters)
    assert total == len(titles)
    assert [card["title"] for card in cards] == titles
    if filters == {"has_due_date": False}:
        assert all(card["due_date"] is None for card in cards)


def test_due_date_storage_and_readback(kanban_db, sample_list):
    card = kanban_db.create_card(
        list_id=sample_list["id"],
        title="Due",
        client_id="due",
        due_date="2025-01-16T00:30:00.000008+08:00",
    )
    with closing(sqlite3.connect(kanban_db.db_path)) as conn:
        assert conn.execute("SELECT due_date FROM kanban_cards WHERE id=?", (card["id"],)).fetchone()[0] == (
            "2025-01-15T16:30:00.000008+00:00"
        )
    assert kanban_db.get_card(card["id"])["due_date"] == "2025-01-15T16:30:00.000008+00:00"
    updated = kanban_db.update_card(card["id"], due_date="2025-01-15 19:00:00")
    assert updated["due_date"] == "2025-01-15T19:00:00.000000+00:00"
    assert kanban_db.update_card(card["id"], due_date="")["due_date"] is None


def test_native_snapshot_preserves_a_legacy_card_with_an_unreadable_due_date(kanban_db, kanban_db_user2, dated_board):
    exported = kanban_db.export_board(dated_board)
    restored = kanban_db_user2.import_board(exported)
    assert restored["import_stats"]["cards_imported"] == 9
    copied = kanban_db_user2.export_board(restored["board"]["id"])
    card = next(row for row in copied["lists"][0]["cards"] if row["title"] == "unreadable")
    assert card["due_date"] == "unknown"


@pytest.mark.integration
def test_card_routes_share_utc_due_dates(kanban_db, sample_board, sample_list):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.API_Deps.kanban_deps import get_kanban_db_for_user
    from tldw_Server_API.app.api.v1.endpoints.kanban.kanban_cards import router
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user

    app = FastAPI()
    app.include_router(router, prefix="/api/v1/kanban")
    app.dependency_overrides[get_kanban_db_for_user] = lambda: kanban_db
    app.dependency_overrides[get_request_user] = lambda: User(id=1, username="tester", is_active=True)
    with TestClient(app) as client:
        created = client.post(
            f"/api/v1/kanban/lists/{sample_list['id']}/cards",
            json={"title": "Due", "client_id": "due", "due_date": "2025-01-16T01:00:00+09:00"},
        )
        assert created.status_code == 201
        assert created.json()["due_date"] == "2025-01-15T16:00:00Z"
        card_id = created.json()["id"]
        updated = client.patch(f"/api/v1/kanban/cards/{card_id}", json={"due_date": "2025-01-16T00:00:00"})
        assert updated.status_code == 200
        filters_url = f"/api/v1/kanban/boards/{sample_board['id']}/cards"
        filtered = client.get(filters_url, params={"due_before": "2025-01-15T20:00:01-04:00"})
        assert filtered.status_code == 200
        assert [(item["id"], item["due_date"]) for item in filtered.json()["cards"]] == [
            (card_id, "2025-01-16T00:00:00Z")
        ]
        assert client.get(filters_url, params={"due_after": "not-a-date"}).status_code == 400
