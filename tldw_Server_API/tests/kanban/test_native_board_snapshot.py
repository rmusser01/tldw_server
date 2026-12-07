"""Native Kanban board snapshots and state round trips."""

import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.DB_Management.Kanban_DB import NotFoundError


@pytest.mark.parametrize("count", [51, 500])
def test_export_all_comments_once(kanban_db, sample_board, sample_card, count):
    with closing(kanban_db._connect()) as conn:
        conn.executemany(
            "INSERT INTO kanban_comments (uuid, card_id, user_id, content) VALUES (?, ?, ?, ?)",
            [(f"uuid-{i}", sample_card["id"], "1", f"comment-{i}") for i in range(count)],
        )
    export = kanban_db.export_board(sample_board["id"])
    comments = export["lists"][0]["cards"][0]["comments"]
    assert len(comments) == count  # nosec B101
    assert {row["uuid"] for row in comments} == {f"uuid-{i}" for i in range(count)}  # nosec B101
    assert all("deleted" not in row for row in comments)  # nosec B101


@pytest.mark.parametrize("deleted", ["comment", "card", "list", "board"])
def test_opt_in_tombstones_include_children_and_round_trip(kanban_db, sample_board, sample_list, sample_card, deleted):
    comment = kanban_db.create_comment(sample_card["id"], "archival comment")
    label = kanban_db.create_label(sample_board["id"], "planned", "red")
    kanban_db.assign_label_to_card(sample_card["id"], label["id"])
    checklist = kanban_db.create_checklist(sample_card["id"], "steps")
    kanban_db.create_checklist_item(checklist["id"], "task", checked=True)
    ids = {"comment": comment["id"], "card": sample_card["id"], "list": sample_list["id"], "board": sample_board["id"]}
    getattr(kanban_db, f"delete_{deleted}")(ids[deleted])
    if deleted == "board":
        with pytest.raises(NotFoundError):
            kanban_db.export_board(sample_board["id"])
    else:
        active = kanban_db.export_board(sample_board["id"])
        if deleted == "list":
            assert active["lists"] == []  # nosec B101
        elif deleted == "card":
            assert active["lists"][0]["cards"] == []  # nosec B101
        else:
            assert active["lists"][0]["cards"][0]["comments"] == []  # nosec B101
    export = kanban_db.export_board(sample_board["id"], include_deleted=True)

    def state(data):
        board, item = data["board"], data["lists"][0]
        card = item["cards"][0]
        assert card["label_uuids"] == [data["labels"][0]["uuid"]]  # nosec B101
        assert card["checklists"][0]["items"][0]["checked"] is True  # nosec B101
        assert [row["content"] for row in card["comments"]] == ["archival comment"]  # nosec B101
        return board["deleted"], item["deleted"], card["deleted"], card["comments"][0]["deleted"]

    expected = (deleted == "board", deleted in ("board", "list"), deleted != "comment", deleted == "comment")
    assert state(export) == expected  # nosec B101
    restored = kanban_db.import_board(export)["board"]
    assert state(kanban_db.export_board(restored["id"], include_deleted=True)) == expected  # nosec B101


def test_native_export_requires_an_existing_owned_board(kanban_db):
    with closing(kanban_db._connect()) as conn:
        foreign_id = conn.execute(
            "INSERT INTO kanban_boards (uuid, user_id, client_id, name) VALUES (?, ?, ?, ?)",
            ("other-board", "other-user", "client", "Other"),
        ).lastrowid
    for board_id in (foreign_id, foreign_id + 1):
        with pytest.raises(NotFoundError):
            kanban_db.export_board(board_id, include_deleted=True, include_archived=True)


def test_ordinary_creates_and_v1_export_retain_their_shape(kanban_db, sample_board, sample_list, sample_card):
    for entity, getter in (
        (sample_board, kanban_db.get_board),
        (sample_list, kanban_db.get_list),
        (sample_card, kanban_db.get_card),
    ):
        assert entity == getter(entity["id"])  # nosec B101
        assert entity["archived"] is False and entity["deleted"] is False  # nosec B101
    data = kanban_db.export_board(sample_board["id"])
    assert set(data) == {"format", "exported_at", "board", "labels", "lists"}  # nosec B101
    assert set(data["board"]) == {"uuid", "name", "description", "metadata", "archived", "created_at"}  # nosec B101
    assert set(data["lists"][0]) == {"uuid", "client_id", "name", "position", "archived", "created_at", "cards"}  # nosec B101
    assert set(data["lists"][0]["cards"][0]) == {
        "uuid",
        "client_id",
        "title",
        "description",
        "position",
        "due_date",
        "due_complete",
        "start_date",
        "priority",
        "archived",
        "metadata",
        "created_at",
        "label_uuids",
        "checklists",
        "comments",
    }  # nosec B101


def test_coherent_export_uses_constant_reads_and_one_connection(
    kanban_db, sample_board, sample_list, sample_card, monkeypatch
):
    board_id = sample_board["id"]
    kanban_db.create_comment(sample_card["id"], "before")
    connect = kanban_db._connect
    connections = []
    statements = []
    update_enabled = False
    updated = False

    def trace(statement):
        nonlocal updated
        if statement.lstrip().upper().startswith(("SELECT", "WITH")):
            statements.append(statement)
            if update_enabled and len(statements) == 2:
                with closing(sqlite3.connect(kanban_db.db_path)) as writer, writer:
                    writer.execute("UPDATE kanban_boards SET name='After' WHERE id=?", (board_id,))
                    writer.execute("UPDATE kanban_comments SET content='after' WHERE card_id=?", (sample_card["id"],))
                updated = True

    def open_connection():
        conn = connect()
        connections.append(conn)
        conn.set_trace_callback(trace)
        return conn

    monkeypatch.setattr(kanban_db, "_connect", open_connection)

    def snapshot():
        connections.clear()
        statements.clear()
        data = kanban_db.export_board(board_id)
        assert len(connections) == 1  # nosec B101
        return data, len(statements)

    _, small = snapshot()
    for i in range(5):
        card = kanban_db.create_card(sample_list["id"], f"Extra {i}", f"extra-{i}")
        checklist = kanban_db.create_checklist(card["id"], "check")
        kanban_db.create_checklist_item(checklist["id"], "item")
    update_enabled = True
    data, large = snapshot()
    assert updated and small == large <= 8  # nosec B101
    assert data["board"]["name"] == sample_board["name"]  # nosec B101
    assert data["lists"][0]["cards"][0]["comments"][0]["content"] == "before"  # nosec B101
    assert kanban_db.get_board(board_id)["name"] == "After"  # nosec B101


@pytest.mark.parametrize("archive_level", ["none", "card", "list", "board"])
def test_native_archive_and_due_completion_round_trip(
    kanban_db, sample_board, sample_list, sample_card, archive_level, monkeypatch
):
    kanban_db.update_card(sample_card["id"], due_complete=True)
    kanban_db.create_card(sample_list["id"], "Second", "second")
    targets = {"card": sample_card, "list": sample_list, "board": sample_board}
    if archive_level != "none":
        getattr(kanban_db, f"archive_{archive_level}")(targets[archive_level]["id"])
    original = kanban_db.export_board(sample_board["id"], include_archived=True)
    vectors = Mock()
    monkeypatch.setattr(kanban_db, "_get_vector_search", lambda: vectors)
    board = kanban_db.import_board(original)["board"]
    result = kanban_db.export_board(board["id"], include_archived=True)
    assert result["board"]["archived"] == original["board"]["archived"]  # nosec B101
    assert result["lists"][0]["archived"] == original["lists"][0]["archived"]  # nosec B101
    cards = result["lists"][0]["cards"]
    assert [(c["archived"], c["due_complete"]) for c in cards] == [
        (c["archived"], c["due_complete"]) for c in original["lists"][0]["cards"]
    ]  # nosec B101
    indexed_titles = {call.args[0]["title"] for call in vectors.index_card.call_args_list}
    assert indexed_titles == {row["title"] for row in cards if not row["archived"]}  # nosec B101
    for row in cards:
        _, count = kanban_db.search_cards(query=row["title"], board_id=board["id"])
        assert bool(count) == (not row["archived"])  # nosec B101
    activities, _ = kanban_db.get_board_activities(board["id"])
    assert any(a["action_type"] == "board_imported" for a in activities)  # nosec B101


@pytest.mark.parametrize("parent", ["board", "list"])
@pytest.mark.parametrize("flag", ["archived", "deleted"])
def test_independently_active_imported_card_respects_parent_visibility(kanban_db, monkeypatch, flag, parent):
    data = {
        "format": "tldw_kanban_v1",
        "board": {"name": "Board"},
        "lists": [{"name": "List", "cards": [{"title": "Needle", "archived": False}]}],
    }
    (data["board"] if parent == "board" else data["lists"][0])[flag] = True
    vectors = Mock()
    monkeypatch.setattr(kanban_db, "_get_vector_search", lambda: vectors)
    imported = kanban_db.import_board(data)["board"]
    snapshot = kanban_db.export_board(imported["id"], include_archived=True, include_deleted=True)
    assert snapshot["lists"][0]["cards"][0]["archived"] is False  # nosec B101
    assert snapshot["lists"][0]["cards"][0]["deleted"] is False  # nosec B101
    assert kanban_db.search_cards("Needle", board_id=imported["id"])[1] == 0  # nosec B101
    assert kanban_db.search_cards("Needle", board_id=imported["id"], include_archived=True)[1] == int(
        flag == "archived"
    )  # nosec B101
    vectors.index_card.assert_not_called()


def test_native_v1_without_state_uses_active_incomplete_defaults(kanban_db):
    result = kanban_db.import_board(
        {
            "format": "tldw_kanban_v1",
            "board": {"name": "Legacy"},
            "lists": [{"name": "Pending", "cards": [{"title": "Unfinished"}]}],
        }
    )
    saved = kanban_db.export_board(result["board"]["id"])
    assert not saved["board"]["archived"]  # nosec B101
    assert not saved["lists"][0]["archived"]  # nosec B101
    card = saved["lists"][0]["cards"][0]
    assert not card["archived"] and not card["due_complete"] and "deleted" not in card  # nosec B101


def test_tombstones_do_not_consume_active_import_capacity(kanban_db, monkeypatch):
    monkeypatch.setattr(kanban_db, "MAX_CARDS_PER_LIST", 1)
    monkeypatch.setattr(kanban_db, "MAX_COMMENTS_PER_CARD", 1)
    data = {
        "format": "tldw_kanban_v1",
        "board": {"name": "Capacity"},
        "lists": [
            {
                "name": "List",
                "cards": [
                    {"title": "Active", "comments": [{"content": "visible"}, {"content": "removed", "deleted": True}]},
                    {"title": "Removed", "deleted": True},
                ],
            }
        ],
    }
    saved = kanban_db.import_board(data)
    assert saved["import_stats"]["cards_imported"] == 2  # nosec B101
    assert saved["import_stats"]["comments_imported"] == 2  # nosec B101


@pytest.mark.integration
def test_native_board_api_round_trips_a_full_card_of_comments(kanban_db, sample_board, sample_card):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.API_Deps.kanban_deps import get_kanban_db_for_user
    from tldw_Server_API.app.api.v1.endpoints.kanban.kanban_boards import router
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user

    app = FastAPI()
    app.include_router(router, prefix="/api/v1/kanban")
    app.dependency_overrides[get_request_user] = lambda: User(id=1, username="tester", is_active=True)
    app.dependency_overrides[get_kanban_db_for_user] = lambda: kanban_db
    card_id = sample_card["id"]
    with closing(sqlite3.connect(kanban_db.db_path)) as conn, conn:
        conn.executemany(
            "INSERT INTO kanban_comments(uuid, card_id, user_id, content) VALUES (?, ?, ?, ?)",
            [(f"seed-{i}", card_id, kanban_db.user_id, f"Comment {i}") for i in range(500)],
        )
    kanban_db.update_card(card_id, due_complete=True)
    kanban_db.archive_card(card_id)
    with TestClient(app) as client:
        path = f"/api/v1/kanban/boards/{sample_board['id']}/export"
        assert client.get(path).json()["lists"][0]["cards"] == []  # nosec B101
        snapshot = client.get(path, params={"include_archived": True}).json()
        assert "deleted" not in snapshot["board"]  # nosec B101
        response = client.post("/api/v1/kanban/boards/import", json={"data": snapshot})
        assert response.status_code == 201, response.text  # nosec B101
        saved = response.json()
        assert saved["import_stats"]["comments_imported"] == 500  # nosec B101
        copied = client.post(
            f"/api/v1/kanban/boards/{saved['board']['id']}/export",
            json={"include_archived": True, "include_deleted": True},
        ).json()["lists"][0]["cards"][0]
        assert copied["archived"] and copied["due_complete"] and not copied["deleted"]  # nosec B101
        assert {comment["content"] for comment in copied["comments"]} == {f"Comment {i}" for i in range(500)}  # nosec B101
