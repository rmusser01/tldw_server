"""SQLite read and connection budgets for card projections."""

import sqlite3
from contextlib import closing

import pytest


@pytest.fixture
def reads(kanban_db, monkeypatch):
    connect = kanban_db._connect
    statements = []
    opened = []

    def trace(sql):
        # FTS5 initializes its virtual table with an internal config SELECT on a fresh handle.
        if "kanban_cards_fts_config" in sql:
            return
        if sql.lstrip().upper().startswith(("SELECT", "WITH")):
            statements.append(sql)

    def traced_connect():
        conn = connect()
        conn.set_trace_callback(trace)
        opened.append(1)
        return conn

    def measure(operation):
        with monkeypatch.context() as patch:
            patch.setattr(kanban_db, "_connect", traced_connect)
            opened.clear()
            statements.clear()
            result = operation()
        return result, len(opened), statements.copy()

    return measure


@pytest.mark.parametrize("size", [1, 9])
def test_search_card_labels_use_parent_connection(kanban_db, sample_board, sample_list, size, reads):
    db = kanban_db
    beta = db.create_label(sample_board["id"], "Beta", "blue")["id"]
    alpha = db.create_label(sample_board["id"], "Alpha", "red")["id"]
    ids = [db.create_card(sample_list["id"], "marker", str(i))["id"] for i in range(size)]
    db.assign_label_to_card(ids[0], beta)
    db.assign_label_to_card(ids[0], alpha)
    for query, budget in (
        (lambda: db.search_cards("marker", limit=size)[0], 3),
        (lambda: db.get_cards_by_ids(ids), 2),
    ):
        cards, connections, selects = reads(query)
        assert (connections, len(selects)) == (1, budget), selects
        assert [r["id"] for r in cards] == ids
        assert [[label["id"] for label in c["labels"]] for c in cards] == [[alpha, beta]] + [[]] * (size - 1)


@pytest.mark.parametrize("size", [1, 9])
def test_detail_groups_ordered_items_and_empty_lists(kanban_db, sample_card, sample_list, size, reads):
    db = kanban_db
    cid = sample_card["id"]
    others = db.create_card(sample_list["id"], "unrelated", "other")
    unrelated = db.create_checklist(others["id"], "outside")
    db.create_checklist_item(unrelated["id"], "secret")
    lists = [db.create_checklist(cid, f"list {i}")["id"] for i in range(size)]
    db.create_checklist_item(lists[0], "first", checked=True)
    db.create_checklist_item(lists[0], "second")
    card, connections, selects = reads(lambda: db.get_card_with_details(cid))
    assert (connections, len(selects)) == (1, 5), selects
    assert [cl["id"] for cl in card["checklists"]] == lists
    first, *rest = card["checklists"]
    assert (
        [i["name"] for i in first["items"]],
        first["total_items"],
        first["checked_items"],
        first["progress_percent"],
    ) == (["first", "second"], 2, 1, 50)
    assert all(
        (cl["items"], cl["total_items"], cl["checked_items"], cl["progress_percent"]) == ([], 0, 0, 0) for cl in rest
    )


def test_selected_ids_honor_owner_archived_and_deleted_visibility(kanban_db, sample_board, sample_list):
    db = kanban_db
    ids = [db.create_card(sample_list["id"], "visibility", f"visibility-{i}")["id"] for i in range(3)]
    live, archived, deleted = ids
    label = db.create_label(sample_board["id"], "local", "green")["id"]
    for cid in ids:
        db.assign_label_to_card(cid, label)
    db.archive_card(archived)
    db.delete_card(deleted)
    board = db.create_board("private", "other")
    lst = db.create_list(board["id"], "private", "other")
    foreign = db.create_card(lst["id"], "visibility", "foreign")["id"]
    # A legacy mixed-owner database still filters by owner, even for explicitly selected IDs.
    with closing(db._connect()) as conn:
        conn.execute("UPDATE kanban_boards SET user_id = ? WHERE id = ?", ("other", board["id"]))
        conn.commit()
    selected = [*ids, foreign, 99999]
    assert {r["id"] for r in db.get_cards_by_ids(selected, include_archived=False)} == {live}
    assert {r["id"] for r in db.get_cards_by_ids(selected)} == {live, archived}
    cards = db.get_cards_by_ids(selected, include_deleted=True)
    assert {r["id"]: [tag["id"] for tag in r["labels"]] for r in cards} == {cid: [label] for cid in ids}
    assert db.get_card_with_details(deleted) is None
    assert db.get_card_with_details(deleted, include_deleted=True)["checklists"] == []
    assert db.get_card_with_details(foreign, include_deleted=True) is None


def test_detail_needs_fixed_number_of_bind_parameters(kanban_db, sample_card, monkeypatch):
    db = kanban_db
    cid = sample_card["id"]
    checklist_ids = [db.create_checklist(cid, str(i))["id"] for i in range(9)]
    db.create_checklist_item(checklist_ids[-1], "last")
    connect = db._connect

    def limited_connect():
        conn = connect()
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 4)
        return conn

    monkeypatch.setattr(db, "_connect", limited_connect)
    checklists = db.get_card_with_details(cid)["checklists"]
    assert [cl["id"] for cl in checklists] == checklist_ids
    assert [item["name"] for item in checklists[-1]["items"]] == ["last"]


def test_detail_ignores_checklist_created_after_reading_its_parents(kanban_db, sample_card, monkeypatch):
    db = kanban_db
    cid = sample_card["id"]
    existing = db.create_checklist(cid, "original")["id"]
    db.create_checklist_item(existing, "kept")
    convert = db._row_to_checklist_dict

    def insert_after_parents_read(row):
        monkeypatch.setattr(db, "_row_to_checklist_dict", convert)
        late = db.create_checklist(cid, "concurrent")["id"]
        db.create_checklist_item(late, "new")
        return convert(row)

    monkeypatch.setattr(db, "_row_to_checklist_dict", insert_after_parents_read)
    checklists = db.get_card_with_details(cid)["checklists"]
    assert [(cl["name"], [item["name"] for item in cl["items"]]) for cl in checklists] == [("original", ["kept"])]
