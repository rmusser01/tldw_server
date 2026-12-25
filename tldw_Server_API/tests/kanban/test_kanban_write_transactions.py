"""Native SQLite publication, rollback and retry through the Kanban facade."""

import json
import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from functools import partial
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.Kanban_DB import (
    ConflictError,
    InputError,
    KanbanDB,
    NotFoundError,
)


@pytest.fixture(params=["file", "memory"])
def store(request, temp_db_path) -> Iterator[KanbanDB]:
    """The same command must work with a fresh checkout or a retained memory connection."""
    path = ":memory:" if request.param == "memory" else str(temp_db_path)
    with KanbanDB(path, user_id="1") as db:
        yield db


def _board(db):
    return db.create_board(name="Research", client_id="board")["id"]


def _cards(db):
    board_id = _board(db)
    source = db.create_list(board_id, "Queue", client_id="source")["id"]
    target = db.create_list(board_id, "Done", client_id="target")["id"]
    card_id = db.create_card(source, "Draft", client_id="card")["id"]
    return board_id, source, target, card_id


def _snapshot(db):
    """Read persisted domain rows, including inactive policy members and approval receipts."""
    tables = (
        "kanban_boards",
        "kanban_lists",
        "kanban_cards",
        "kanban_activities",
        "board_workflow_policies",
        "board_workflow_statuses",
        "board_workflow_transitions",
        "kanban_card_workflow_state",
        "kanban_card_workflow_approvals",
        "kanban_card_workflow_events",
    )
    with closing(db._connect()) as conn:
        assert not conn.in_transaction
        return {
            table: [tuple(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY rowid")]  # nosec B608 - fixed test tables above
            for table in tables
        }


@contextmanager
def _reject_write(db, operation, *, ignore=False):
    """Install a real SQLite failure at the selected publication step."""
    # operation is one of the fixed trigger clauses below, never API input.
    action = "RAISE(IGNORE)" if ignore else "RAISE(ABORT, 'injected write failure')"
    with closing(db._connect()) as conn:
        conn.execute(f"CREATE TRIGGER reject_write BEFORE {operation} BEGIN SELECT {action}; END")  # nosec B608
    try:
        yield
    finally:
        with closing(db._connect()) as conn:
            conn.execute("DROP TRIGGER reject_write")


def _policy(db, board_id, target, approval=False, strict=True):
    return db.upsert_workflow_policy(
        strict_projection=strict,
        board_id=board_id,
        statuses=[
            {"status_key": "todo", "display_name": "Queue"},
            {"status_key": "done", "display_name": "Done", "sort_order": 1},
        ],
        transitions=[
            {
                "from_status_key": "todo",
                "to_status_key": "done",
                "auto_move_list_id": target,
                "requires_claim": False,
                "requires_approval": approval,
            }
        ],
    )


@pytest.mark.parametrize(
    ("command", "failure"),
    [
        ("patch", "INSERT ON kanban_card_workflow_events"),
        ("claim", "INSERT ON kanban_card_workflow_events"),
        ("release", "INSERT ON kanban_card_workflow_events"),
        ("reassign", "INSERT ON kanban_card_workflow_events"),
        ("transition", "UPDATE OF list_id ON kanban_cards"),
        ("transition", "INSERT ON kanban_card_workflow_events"),
        ("request", "INSERT ON kanban_card_workflow_approvals"),
        ("request", "INSERT ON kanban_card_workflow_events"),
        ("approved", "UPDATE OF workflow_status_key ON kanban_card_workflow_state"),
        ("approved", "UPDATE OF list_id ON kanban_cards"),
        ("approved", "INSERT ON kanban_card_workflow_events"),
        ("rejected", "INSERT ON kanban_card_workflow_events"),
    ],
)
def test_failed_workflow_command_preserves_state_and_retries(store, command, failure):
    board_id, source, target, card_id = _cards(store)
    _policy(store, board_id, target, approval=command in {"request", "approved", "rejected"})
    initial = store.get_card_workflow_state(card_id)
    if command == "release":
        initial = store.claim_card_workflow(card_id=card_id, owner="editor", idempotency_key="original-claim")
    if command in {"approved", "rejected"}:
        initial = store.transition_card_workflow(
            card_id=card_id,
            actor="editor",
            to_status_key="done",
            expected_version=initial["version"],
            idempotency_key="original-request",
        )

    receipt = {"card_id": card_id, "idempotency_key": "retry-key", "correlation_id": "work-42"}
    version = {"expected_version": initial["version"]}
    if command == "patch":
        write = partial(
            store.patch_card_workflow_state, **receipt, **version, workflow_status_key="done", lease_owner=None
        )
    elif command == "claim":
        write = partial(store.claim_card_workflow, **receipt, owner="editor")
    elif command == "release":
        write = partial(store.release_card_workflow, **receipt, owner="editor")
    elif command == "reassign":
        write = partial(store.force_reassign_workflow_claim, **receipt, new_owner="reviewer")
    elif command in {"request", "transition"}:
        write = partial(store.transition_card_workflow, **receipt, **version, actor="editor", to_status_key="done")
    else:
        write = partial(
            store.decide_card_workflow_approval, **receipt, **version, reviewer="reviewer", decision=command
        )

    before = _snapshot(store)
    with _reject_write(store, failure), pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
        write()
    assert _snapshot(store) == before
    result = write()
    assert result["version"] == initial["version"] + 1
    assert write() == result
    events = [e for e in store.list_card_workflow_events(card_id=card_id) if e["idempotency_key"] == "retry-key"]
    assert len(events) == 1
    assert (events[0]["before_snapshot"], events[0]["after_snapshot"]) == (initial, result)
    assert store.get_card(card_id)["list_id"] == (target if command in {"transition", "approved"} else source)


@pytest.mark.parametrize("read", ["policy", "statuses", "transitions", "state", "pause"])
def test_cold_workflow_initialization_rolls_back_as_one_command(store, read):
    board_id, _, _, card_id = _cards(store)
    operations = {
        "policy": lambda: store.get_workflow_policy(board_id),
        "statuses": lambda: store.list_workflow_statuses(board_id),
        "transitions": lambda: store.list_workflow_transitions(board_id),
        "state": lambda: store.get_card_workflow_state(card_id),
        "pause": lambda: store.update_workflow_policy_flags(board_id=board_id, is_paused=True),
    }
    before = _snapshot(store)
    with _reject_write(store, "INSERT ON board_workflow_transitions"), pytest.raises(sqlite3.IntegrityError):
        operations[read]()
    assert _snapshot(store) == before
    assert operations[read]()
    assert len(store.get_workflow_policy(board_id)["statuses"]) == 3


def test_policy_replacement_keeps_previous_version_and_members_on_failure(store):
    board_id, _, target, _ = _cards(store)
    original = store.get_workflow_policy(board_id)
    before = _snapshot(store)
    with _reject_write(store, "INSERT ON board_workflow_transitions"), pytest.raises(sqlite3.IntegrityError):
        _policy(store, board_id, target)
    assert _snapshot(store) == before
    updated = _policy(store, board_id, target)
    assert updated["version"] == original["version"] + 1
    assert [row["to_status_key"] for row in updated["transitions"]] == ["done"]


@pytest.mark.parametrize("entity", ["board", "list", "card"])
@pytest.mark.parametrize("refusal", ["activity", "unchanged"])
def test_entity_and_activity_publish_only_after_success(store, entity, refusal):
    board_id, source, _, card_id = _cards(store)
    entity_id = {"board": board_id, "list": source, "card": card_id}[entity]
    get = getattr(store, f"get_{entity}")
    update = getattr(store, f"update_{entity}")
    patch = {"board": {"name": "Edited"}, "list": {"name": "Edited", "position": 1}, "card": {"title": "Edited"}}[
        entity
    ]
    version = get(entity_id)["version"]
    before = _snapshot(store)
    if refusal == "activity":
        trigger = "INSERT ON kanban_activities"
        expected = sqlite3.IntegrityError
    else:
        trigger = f"UPDATE ON kanban_{entity}s WHEN OLD.id = {entity_id}"
        expected = ConflictError
    with _reject_write(store, trigger, ignore=refusal == "unchanged"), pytest.raises(expected):
        update(entity_id, expected_version=version, **patch)
    assert _snapshot(store) == before
    assert update(entity_id, expected_version=version, **patch)["version"] == version + 1


@pytest.mark.parametrize("resource", ["policy", "state"])
def test_other_workflow_reader_sees_committed_state_while_command_is_publishing(kanban_db, monkeypatch, resource):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    board_id, _, target, card_id = _cards(kanban_db)
    old_policy = kanban_db.get_workflow_policy(board_id)
    old_state = kanban_db.get_card_workflow_state(card_id)
    with KanbanDB(kanban_db.db_path, user_id="1") as observer:
        if resource == "policy":
            before = old_policy
            read = partial(observer.get_workflow_policy, board_id)
            write = partial(_policy, kanban_db, board_id, target)
            marker = "INSERT INTO BOARD_WORKFLOW_TRANSITIONS"
        else:
            before = old_state
            read = partial(observer.get_card_workflow_state, card_id)
            write = partial(kanban_db.claim_card_workflow, card_id=card_id, owner="editor", idempotency_key="held")
            marker = "INSERT INTO KANBAN_CARD_WORKFLOW_EVENTS"

        pending = Event()
        finish = Event()
        connect = kanban_db._connect

        def observe(sql):
            if " ".join(sql.upper().split()).startswith(marker) and not pending.is_set():
                pending.set()
                finish.wait(10)

        def traced_connection():
            conn = connect()
            conn.set_trace_callback(observe)
            return conn

        monkeypatch.setattr(kanban_db, "_connect", traced_connection)
        with ThreadPoolExecutor(max_workers=2) as pool:
            publishing = pool.submit(write)
            try:
                assert pending.wait(10)
                assert pool.submit(read).result(timeout=5) == before
                assert observer.list_card_workflow_events(card_id=card_id) == []
            finally:
                finish.set()
            after = publishing.result(timeout=10)
        assert read() == after


def test_committed_transition_retry_survives_policy_pause(store):
    board_id, _, target, card_id = _cards(store)
    _policy(store, board_id, target)
    before = store.get_card_workflow_state(card_id)
    transition = partial(store.transition_card_workflow, card_id=card_id, actor="editor", to_status_key="done")
    receipt = transition(expected_version=before["version"], idempotency_key="published")
    store.update_workflow_policy_flags(board_id=board_id, is_paused=True)
    assert transition(expected_version=before["version"], idempotency_key="published") == receipt
    with pytest.raises(ConflictError, match="policy_paused"):
        transition(expected_version=receipt["version"], idempotency_key="new")
    assert len(store.list_card_workflow_events(card_id=card_id)) == 1


def test_deferred_commit_failure_rolls_back_workflow_receipt_and_allows_retry(store):
    _, _, _, card_id = _cards(store)
    initial = store.get_card_workflow_state(card_id)
    before = _snapshot(store)
    # The failure is reported by COMMIT, after both state and event statements return successfully.
    with closing(store._connect()) as conn:
        conn.executescript("""
            CREATE TABLE expected_target (id INTEGER PRIMARY KEY);
            CREATE TABLE deferred_check (
                target INTEGER REFERENCES expected_target(id) DEFERRABLE INITIALLY DEFERRED
            );
            CREATE TRIGGER defer_receipt AFTER INSERT ON kanban_card_workflow_events
            BEGIN INSERT INTO deferred_check VALUES (12); END;
        """)
    claim = partial(store.claim_card_workflow, card_id=card_id, owner="editor", idempotency_key="deferred")
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        claim()
    assert _snapshot(store) == before
    with closing(store._connect()) as conn:
        assert conn.execute("SELECT COUNT(*) FROM deferred_check").fetchone()[0] == 0
        conn.execute("INSERT INTO expected_target VALUES (12)")
    assert claim()["version"] == initial["version"] + 1
    assert len(store.list_card_workflow_events(card_id=card_id)) == 1


def test_policy_row_and_children_come_from_one_read_snapshot(kanban_db, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    board_id, _, target, _ = _cards(kanban_db)
    original = kanban_db.get_workflow_policy(board_id)
    reading_members = Event()
    finish = Event()
    with KanbanDB(kanban_db.db_path, user_id="1") as writer:
        connect = kanban_db._connect

        def observe(sql):
            if "FROM BOARD_WORKFLOW_STATUSES" in sql.upper() and not reading_members.is_set():
                reading_members.set()
                finish.wait(10)

        def traced_connection():
            conn = connect()
            conn.set_trace_callback(observe)
            return conn

        monkeypatch.setattr(kanban_db, "_connect", traced_connection)
        with ThreadPoolExecutor(max_workers=2) as pool:
            reading = pool.submit(kanban_db.get_workflow_policy, board_id)
            try:
                assert reading_members.wait(10)
                updated = pool.submit(_policy, writer, board_id, target).result(timeout=5)
            finally:
                finish.set()
            assert reading.result(timeout=10) == original
        assert kanban_db.get_workflow_policy(board_id) == updated


@pytest.mark.parametrize("historical_row", ["missing", "already_decided"])
@pytest.mark.parametrize("decision", ["approved", "rejected"])
def test_decision_requires_the_pending_approval_row(store, historical_row, decision):
    board_id, source, target, card_id = _cards(store)
    _policy(store, board_id, target, approval=True)
    request = partial(store.transition_card_workflow, card_id=card_id, actor="editor", to_status_key="done")
    original = store.get_card_workflow_state(card_id)
    waiting = request(expected_version=original["version"], idempotency_key="old-request")

    # Before transactional publication, a failure could persist the pending state on its own.
    # A failed decision could likewise persist only its approval-row update.
    with closing(store._connect()) as conn:
        if historical_row == "missing":
            conn.execute("DELETE FROM kanban_card_workflow_approvals WHERE card_id = ?", (card_id,))
            conn.execute("DELETE FROM kanban_card_workflow_events WHERE card_id = ?", (card_id,))
        else:
            conn.execute(
                "UPDATE kanban_card_workflow_approvals SET state = 'rejected', reviewer = 'previous' WHERE card_id = ?",
                (card_id,),
            )

    before = _snapshot(store)
    decide = partial(store.decide_card_workflow_approval, card_id=card_id, reviewer="reviewer", decision=decision)
    with pytest.raises(ConflictError, match="approval_required"):
        decide(expected_version=waiting["version"], idempotency_key="new-decision")
    assert _snapshot(store) == before
    assert store.get_card(card_id)["list_id"] == source

    # A new request establishes a real pending approval and can be decided normally.
    renewed = request(expected_version=waiting["version"], idempotency_key="renewed-request")
    result = decide(expected_version=renewed["version"], idempotency_key="new-decision")
    assert result["approval_state"] == decision
    assert store.get_card(card_id)["list_id"] == (target if decision == "approved" else source)


def test_move_capacity_counts_only_incoming_cards(store):
    _, source, target, card = _cards(store)
    second = store.create_card(source, "Second", client_id="second")["id"]
    resident = store.create_card(target, "Resident", client_id="resident")["id"]
    store.MAX_CARDS_PER_LIST = 1
    store.MAX_CARDS_PER_BOARD = 3
    before = _snapshot(store)
    with pytest.raises(InputError, match="per list"):
        store.move_card(card, target)
    with pytest.raises(InputError, match="per list"):
        store.bulk_move_cards([resident, card], target)
    assert _snapshot(store) == before

    assert store.move_card(resident, target, position=5)["position"] == 5
    assert store.bulk_move_cards([resident], target, start_position=3)["cards"][0]["position"] == 3
    store.MAX_CARDS_PER_LIST = 2
    before = _snapshot(store)
    with pytest.raises(InputError, match="per list"):
        store.bulk_move_cards([card, second], target)
    assert _snapshot(store) == before
    assert store.bulk_move_cards([resident, card], target)["moved_count"] == 2


@pytest.mark.parametrize("approval", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_projection_capacity_at_transition_or_approval(store, approval, strict):
    board, source, target, card = _cards(store)
    _policy(store, board, target, approval=approval, strict=strict)
    initial = store.get_card_workflow_state(card)
    command = partial(
        store.transition_card_workflow,
        card_id=card,
        actor="editor",
        to_status_key="done",
        expected_version=initial["version"],
        idempotency_key="advance",
    )
    if approval:
        pending = command()
        command = partial(
            store.decide_card_workflow_approval,
            card_id=card,
            decision="approved",
            reviewer="reviewer",
            expected_version=pending["version"],
            idempotency_key="approve",
        )
    store.create_card(target, "Resident", client_id="resident")
    store.MAX_CARDS_PER_LIST = 1
    if strict:
        before = _snapshot(store)
        with pytest.raises(ConflictError, match="projection_failed"):
            command()
        assert _snapshot(store) == before
        store.MAX_CARDS_PER_LIST = 2
    result = command()
    assert result["workflow_status_key"] == "done"
    assert store.get_card(card)["list_id"] == (target if strict else source)
    assert command() == result


@pytest.mark.parametrize("method", ["create_card", "copy_card", "copy_card_with_checklists"])
@pytest.mark.parametrize("scope", ["board", "list"])
def test_last_slot_admission_is_serialized(kanban_db, temp_db_path, monkeypatch, method, scope):
    _, _, target, card = _cards(kanban_db)
    ready = Barrier(2, timeout=5)

    def instrument(db):
        # Meet before reserving the writer, or just before the insert for an autocommit connection.
        connect = db._connect
        waiting = True

        def trace(sql):
            nonlocal waiting
            if waiting and sql.lstrip().upper().startswith(("BEGIN IMMEDIATE", "INSERT INTO KANBAN_CARDS")):
                waiting = False
                ready.wait()

        def traced_connect():
            conn = connect()
            conn.set_trace_callback(trace)
            return conn

        monkeypatch.setattr(db, "_connect", traced_connect)
        if scope == "board":
            db.MAX_CARDS_PER_BOARD = 2
        else:
            db.MAX_CARDS_PER_LIST = 1

    def worker(db, uid):
        try:
            if method == "create_card":
                db.create_card(target, uid, client_id=uid)
            else:
                getattr(db, method)(card, target, uid)
        except InputError as exc:
            return str(exc)
        return "ok"

    with KanbanDB(str(temp_db_path), user_id="1") as peer, ThreadPoolExecutor(max_workers=2) as pool:
        instrument(peer)
        instrument(kanban_db)
        attempts = [pool.submit(worker, db, uid) for db, uid in ((peer, "a"), (kanban_db, "b"))]
        results = [attempt.result() for attempt in attempts]
    assert not ready.broken and ready.n_waiting == 0
    assert results.count("ok") == 1
    assert any(f"per {scope}" in message for message in results)
    assert len(_snapshot(kanban_db)["kanban_cards"]) == 2


@pytest.mark.parametrize("size", [2, 17])
def test_batch_move_readback_and_activity_follow_request_order(kanban_db, monkeypatch, size):
    db = kanban_db
    _, source, target, first = _cards(db)
    titles = {first: "Draft"}
    for i in range(1, size):
        titles[db.create_card(source, str(i), client_id=str(i))["id"]] = str(i)
    ids = list(titles)
    order = ids[1::2] + ids[::2]
    reads = []
    id_lookups = 0

    class CountingRow(sqlite3.Row):
        def __getitem__(self, key):
            nonlocal id_lookups
            if key == "id":
                id_lookups += 1
            return super().__getitem__(key)

    connect = db._connect

    def traced_connect():
        conn = connect()
        conn.row_factory = CountingRow
        conn.set_trace_callback(reads.append)
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(db, "_connect", traced_connect)
        result = db.bulk_move_cards(order, target, start_position=4)
    card_reads = [sql for sql in reads if sql.lstrip().upper().startswith("SELECT") and "FROM kanban_cards" in sql]
    assert len(card_reads) == 3  # source rows, capacity, grouped readback
    assert id_lookups <= 5 * size + 2
    assert result["cards"] == [db.get_card(card) for card in order]
    assert [row["position"] for row in result["cards"]] == list(range(4, 4 + size))
    with closing(db._connect()) as conn:
        events = conn.execute(
            "SELECT card_id, details FROM kanban_activities WHERE action_type='card_moved' ORDER BY id"
        )
        assert [(row["card_id"], json.loads(row["details"])) for row in events] == [
            (card, {"from_list_id": source, "to_list_id": target, "title": titles[card]}) for card in order
        ]


def test_batch_move_validation_preserves_rows(store):
    _, _, target, card = _cards(store)
    board = store.create_board(name="Other", client_id="other")["id"]
    source = store.create_list(board, "Inbox", client_id="inbox")["id"]
    other = store.create_card(source, "Other", client_id="other-card")["id"]
    before = _snapshot(store)
    for invalid, error in [(card, NotFoundError), (other + 1, NotFoundError), (other, InputError)]:
        with pytest.raises(error):
            store.bulk_move_cards([card, invalid], target)
        assert _snapshot(store) == before


@pytest.mark.parametrize("bulk", [False, True])
def test_move_activity_failure_rolls_back_batch(store, bulk):
    _, source, target, card = _cards(store)
    second = store.create_card(source, "Second", client_id="second")["id"]
    before = _snapshot(store)
    failure = f"INSERT ON kanban_activities WHEN NEW.card_id = {second}"
    with _reject_write(store, failure), pytest.raises(sqlite3.IntegrityError, match="injected write failure"):
        if bulk:
            store.bulk_move_cards([card, second], target)
        else:
            store.move_card(second, target)
    assert _snapshot(store) == before
