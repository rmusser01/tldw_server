"""The Sync v2 outbox store (#3182, Wave 12 lane 12A).

``db.sync_outbox`` records, in the caller's own transaction, that a saved row
still has to be published to Sync v2. The drain (lane 12B) lists an owner's
pending rows in sequence order, records failed attempts and deletes what it
published. The object is the identity: enqueueing it again does nothing, and a
tombstone replaces a queued create or update.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from queue import Queue
from time import monotonic, sleep
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseBackend
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.sync_outbox_store import SYNC_OUTBOX_DOMAINS
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    BackendType,
    CharactersRAGDB,
    CharactersRAGDBError,
    InputError,
)

pytestmark = pytest.mark.integration

OWNER = "940201"
OTHER = "940202"


@pytest.fixture(params=["sqlite", "postgres"])
def db_factory(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Callable[..., CharactersRAGDB]]:
    """Open handles that share one database (one SQLite file, or one PostgreSQL database)."""
    config = request.getfixturevalue("pg_database_config") if request.param == "postgres" else None
    opened: list[CharactersRAGDB] = []
    backends: list[DatabaseBackend] = []

    def create(client_id: str = OWNER) -> CharactersRAGDB:
        backend = DatabaseBackendFactory.create_backend(config) if config else None
        if backend is not None:
            backends.append(backend)
        database = CharactersRAGDB(tmp_path / "outbox.db", client_id=client_id, backend=backend)
        opened.append(database)
        return database

    try:
        yield create
    finally:
        for database in opened:
            database.close_all_connections()
        for backend in backends:
            backend.get_pool().close_all()


def _enqueue(db: CharactersRAGDB, **kwargs: object) -> bool:
    """Enqueue in a transaction of its own and return the store's result."""
    kwargs.setdefault("owner_id", OWNER)
    with db.transaction() as conn:
        return db.sync_outbox.enqueue(conn, **kwargs)


def _ids(db: CharactersRAGDB, owner_id: str = OWNER, limit: int = 50) -> list[str]:
    return [row["object_id"] for row in db.sync_outbox.list_pending(owner_id, limit)]


def _row(db: CharactersRAGDB, object_id: str) -> dict:
    """Read one row whatever its state (``list_pending`` skips failed rows)."""
    row = db.execute_query(
        "SELECT seq, kind, tombstone_payload_json, state, attempts, last_attempt_at, last_error_code, "
        "error_since, conversation_id FROM sync_outbox WHERE owner_id = ? AND object_id = ?",
        (OWNER, object_id),
    ).fetchone()
    return dict(row)


def test_the_store_accepts_exactly_the_published_domains() -> None:
    assert SYNC_OUTBOX_DOMAINS == ("chat.conversation", "chat.message", "notes.note")


def test_an_enqueue_commits_and_rolls_back_with_its_message(db_factory: Callable[..., CharactersRAGDB]) -> None:
    db = db_factory()
    conversation_id = db.add_conversation({"title": "Outbox chat"})

    with pytest.raises(RuntimeError, match="provider failed"):
        with db.transaction() as conn:
            lost = db.add_message({"conversation_id": conversation_id, "sender": "user", "content": "hi"}, conn=conn)
            db.sync_outbox.enqueue(
                conn, owner_id=OWNER, domain="chat.message", object_id=lost, conversation_id=conversation_id
            )
            raise RuntimeError("provider failed")
    assert db.get_message_by_id(lost) is None
    assert db.sync_outbox.list_pending(OWNER, 10) == []
    assert db.sync_outbox.has_pending(OWNER) is False

    with db.transaction() as conn:
        kept = db.add_message({"conversation_id": conversation_id, "sender": "user", "content": "hi"}, conn=conn)
        assert db.sync_outbox.enqueue(
            conn, owner_id=OWNER, domain="chat.message", object_id=kept, conversation_id=conversation_id
        ) is True
    assert db.get_message_by_id(kept) is not None
    [row] = db.sync_outbox.list_pending(OWNER, 10)
    assert isinstance(row["seq"], int)
    assert isinstance(row["created_at"], str) and row["created_at"]
    assert {key: value for key, value in row.items() if key not in ("seq", "created_at")} == {
        "owner_id": OWNER,
        "domain": "chat.message",
        "object_id": kept,
        "conversation_id": conversation_id,
        "kind": "create",
        "update_generation": 0,
        "tombstone_payload": None,
        "state": "pending",
        "attempts": 0,
        "last_attempt_at": None,
        "last_error_code": None,
        "error_since": None,
    }
    assert db.sync_outbox.has_pending(OWNER) is True


def test_a_duplicate_enqueue_does_nothing(db_factory: Callable[..., CharactersRAGDB]) -> None:
    db = db_factory()
    assert _enqueue(db, domain="chat.conversation", object_id="chat-1") is True
    [first] = db.sync_outbox.list_pending(OWNER, 10)

    assert _enqueue(db, domain="chat.conversation", object_id="chat-1") is False
    assert db.sync_outbox.list_pending(OWNER, 10) == [first]


def test_updates_keep_the_existing_create_update_or_tombstone_and_its_attempts(
    db_factory: Callable[..., CharactersRAGDB],
) -> None:
    db = db_factory()
    _enqueue(db, domain="chat.conversation", object_id="new")
    assert _enqueue(db, domain="notes.note", object_id="edited", kind="update") is True
    _enqueue(db, domain="chat.conversation", object_id="gone", tombstone_payload={"id": "gone"})
    rows = db.sync_outbox.list_pending(OWNER, 10)
    assert [row["kind"] for row in rows] == ["create", "update", "tombstone"]
    assert [row["update_generation"] for row in rows] == [0, 1, 0]
    for row in rows:
        assert db.sync_outbox.record_attempt(
            OWNER, row["seq"], error_code="dataset_blocked", failed=False, kind=row["kind"]
        )
    before = db.sync_outbox.list_pending(OWNER, 10)
    for row in before:
        assert _enqueue(db, domain=row["domain"], object_id=row["object_id"], kind="update") is False
    create, update, tombstone = before
    assert db.sync_outbox.list_pending(OWNER, 10) == [
        {**create, "update_generation": 1},
        {**update, "update_generation": 2},
        tombstone,
    ]


def test_update_generation_guards_attempt_and_batch_delete(db_factory: Callable[..., CharactersRAGDB]) -> None:
    db = db_factory()
    store = db.sync_outbox
    _enqueue(db, domain="notes.note", object_id="one", kind="update")
    _enqueue(db, domain="notes.note", object_id="two", kind="update")
    [one, two] = store.list_pending(OWNER, 10)
    assert not _enqueue(db, domain="notes.note", object_id="one", kind="update")
    assert not store.record_attempt(OWNER, one["seq"], error_code="x", failed=True, kind="update", update_generation=1)
    assert store.delete(OWNER, [one["seq"], two["seq"]], kind="update", update_generation=1) == 1
    assert store.list_pending(OWNER, 10) == [{**one, "update_generation": 2}]
    assert store.record_attempt(OWNER, one["seq"], error_code="x", failed=False, update_generation=2)
    assert store.delete(OWNER, [one["seq"]], update_generation=2) == 1


def test_create_promotes_pending_update_and_keeps_generation(db_factory: Callable[..., CharactersRAGDB]) -> None:
    db = db_factory()
    _enqueue(db, domain="chat.conversation", object_id="chat", kind="update")
    _enqueue(db, domain="chat.conversation", object_id="chat", kind="update")
    [update] = db.sync_outbox.list_pending(OWNER, 1)
    assert _enqueue(db, domain="chat.conversation", object_id="chat")
    assert db.sync_outbox.delete(OWNER, [update["seq"]], kind="update", update_generation=2) == 0
    assert db.sync_outbox.list_pending(OWNER, 10) == [{**update, "kind": "create", "update_generation": 2}]


def test_create_and_update_replace_failed_updates(db_factory: Callable[..., CharactersRAGDB]) -> None:
    db = db_factory()
    for kind, generation in (("create", 0), ("update", 1)):
        _enqueue(db, domain="notes.note", object_id=kind, kind="update")
        seq = _row(db, kind)["seq"]
        assert db.sync_outbox.record_attempt(OWNER, seq, kind="update", failed=True, error_code="permanent")
        assert _enqueue(db, domain="notes.note", object_id=kind, kind=kind)
        [row] = db.sync_outbox.list_pending(OWNER, 10)
        assert row["seq"] > seq
        assert (row["kind"], row["update_generation"], row["attempts"]) == (kind, generation, 0)
        assert all(row[key] is None for key in ("last_error_code", "last_attempt_at", "error_since"))
        assert db.sync_outbox.delete(OWNER, [row["seq"]]) == 1


def test_fresh_writes_replace_failed_creates_without_enrolling_on_update(
    db_factory: Callable[..., CharactersRAGDB],
) -> None:
    db = db_factory()
    for promoted, fresh_kind in ((True, "update"), (True, "create"), (False, "update")):
        chat = f"chat-{promoted}-{fresh_kind}"
        if promoted:
            _enqueue(db, domain="chat.conversation", object_id=chat, kind="update")
        _enqueue(db, domain="chat.conversation", object_id=chat)
        [create] = db.sync_outbox.list_pending(OWNER, 1)
        assert (create["kind"], create["update_generation"]) == ("create", int(promoted))
        seq = create["seq"]
        assert db.sync_outbox.record_attempt(OWNER, seq, kind="create", failed=True, error_code="permanent")
        if not promoted:
            assert not _enqueue(db, domain="chat.conversation", object_id=chat)
        assert _enqueue(db, domain="chat.conversation", object_id=chat, kind=fresh_kind)
        [fresh] = db.sync_outbox.list_pending(OWNER, 1)
        assert fresh["seq"] > seq
        assert (fresh["kind"], fresh["update_generation"], fresh["attempts"]) == (
            fresh_kind,
            int(fresh_kind == "update"),
            0,
        )
        assert db.sync_outbox.delete(OWNER, [fresh["seq"]]) == 1

    _enqueue(db, domain="chat.conversation", object_id="gone", tombstone_payload={"id": "gone"})
    [tombstone] = db.sync_outbox.list_pending(OWNER, 1)
    assert db.sync_outbox.record_attempt(OWNER, tombstone["seq"], failed=True, error_code="permanent")
    failed = _row(db, "gone")
    for kind in ("create", "update"):
        assert not _enqueue(db, domain="chat.conversation", object_id="gone", kind=kind)
    assert _row(db, "gone") == failed


def test_update_product_filters_precede_limit_and_settlement_checks_kind(
    db_factory: Callable[..., CharactersRAGDB],
) -> None:
    db = db_factory()
    for domain in ("chat.conversation", "notes.note"):
        assert _enqueue(db, domain=domain, object_id="same-id", kind="update")
    [chat, note] = db.sync_outbox.list_pending(OWNER, 10)
    assert [row["domain"] for row in (chat, note)] == ["chat.conversation", "notes.note"]
    assert all(row["kind"] == "update" and row["tombstone_payload"] is None for row in (chat, note))
    assert db.sync_outbox.list_pending(OWNER, 1, include_chat=False) == [note]
    assert db.sync_outbox.list_pending(OWNER, 1, include_notes=False) == [chat]
    assert db.sync_outbox.list_pending(OWNER, 1, include_chat=False, include_notes=False) == []
    assert not db.sync_outbox.record_attempt(OWNER, chat["seq"], error_code="x", failed=True, kind="create")
    assert db.sync_outbox.delete(OWNER, [chat["seq"]], kind="create") == 0
    assert db.sync_outbox.delete(OWNER, [chat["seq"]], kind="update") == 1
    assert db.sync_outbox.list_pending(OWNER, 10) == [note]


@pytest.mark.parametrize("failed", [False, True])
def test_tombstone_replaces_update_with_fresh_sequence_and_retry_state(
    db_factory: Callable[..., CharactersRAGDB],
    failed: bool,
) -> None:
    db = db_factory()
    _enqueue(db, domain="chat.conversation", object_id="chat-1", kind="update")
    [update] = db.sync_outbox.list_pending(OWNER, 10)
    seq = update["seq"]
    assert db.sync_outbox.record_attempt(OWNER, seq, error_code="x", failed=failed, kind="update")
    _enqueue(db, domain="notes.note", object_id="note-1")
    assert _enqueue(db, domain="chat.conversation", object_id="chat-1", tombstone_payload={"id": "chat-1"})

    assert not db.sync_outbox.record_attempt(OWNER, seq, error_code="x", failed=True, kind="update")
    assert db.sync_outbox.delete(OWNER, [seq]) == 0
    [note, tombstone] = db.sync_outbox.list_pending(OWNER, 10)
    assert tombstone["seq"] > note["seq"] > seq
    assert tombstone["update_generation"] == 0
    assert (tombstone["kind"], tombstone["tombstone_payload"]) == ("tombstone", {"id": "chat-1"})
    assert tombstone["attempts"] == 0
    assert all(tombstone[key] is None for key in ("last_error_code", "last_attempt_at", "error_since"))


def _assert_waits_for_commit(
    writer: CharactersRAGDB,
    contender: CharactersRAGDB,
    write: Callable[[Any], None],
    compete: Callable[[Any], int],
) -> int:
    """Confirm the competing statement waits for the writer using PostgreSQL's lock graph."""
    worker_pid: Queue[int] = Queue()

    def run() -> int:
        with contender.transaction() as conn:
            conn.execute("SET LOCAL statement_timeout = '15s'")
            worker_pid.put(conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"])
            return compete(conn)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with writer.transaction() as conn:
            write(conn)
            future = pool.submit(run)
            pid = worker_pid.get(timeout=10)
            deadline = monotonic() + 10
            while monotonic() < deadline and not future.done():
                row = conn.execute("SELECT pg_backend_pid() = ANY(pg_blocking_pids(?)) AS waiting", (pid,)).fetchone()
                if row["waiting"]:
                    break
                sleep(0.02)
            else:
                if future.done():
                    future.result()
                pytest.fail("Competing statement did not wait for the uncommitted update")
        return future.result(timeout=20)


@pytest.mark.postgres
@pytest.mark.parametrize("db_factory", ["postgres"], indirect=True)
def test_postgres_tombstone_wins_against_uncommitted_update_insert(
    db_factory: Callable[..., CharactersRAGDB],
) -> None:
    """The update is invisible to a DELETE but conflicts with the tombstone INSERT."""
    writer, deleter = db_factory(), db_factory()
    seqs: list[int] = []

    def insert_update(conn: Any) -> None:
        assert writer.sync_outbox.enqueue(
            conn, owner_id=OWNER, domain="chat.conversation", object_id="chat", kind="update"
        )
        [update] = writer.sync_outbox.list_pending(OWNER, 1)
        seqs.append(update["seq"])

    def enqueue_tombstone(conn: Any) -> bool:
        return deleter.sync_outbox.enqueue(
            conn, owner_id=OWNER, domain="chat.conversation", object_id="chat", tombstone_payload={"id": "chat"}
        )

    assert _assert_waits_for_commit(writer, deleter, insert_update, enqueue_tombstone) is True
    [row] = writer.sync_outbox.list_pending(OWNER, 10)
    assert (row["kind"], row["tombstone_payload"]) == ("tombstone", {"id": "chat"})
    assert row["seq"] > seqs[0]


@pytest.mark.postgres
@pytest.mark.parametrize("db_factory", ["postgres"], indirect=True)
@pytest.mark.parametrize("pending_kind", ["create", "update"])
def test_postgres_coalesced_update_holds_row_until_commit(
    db_factory: Callable[..., CharactersRAGDB], pending_kind: str
) -> None:
    """Settlement must see the committed edit before deciding whether to requeue."""
    writer, drain = db_factory(), db_factory()
    _enqueue(writer, domain="notes.note", object_id="note", kind=pending_kind)
    [pending] = writer.sync_outbox.list_pending(OWNER, 1)
    generation = pending["update_generation"]

    def coalesce(conn: Any) -> None:
        added = writer.sync_outbox.enqueue(conn, owner_id=OWNER, domain="notes.note", object_id="note", kind="update")
        assert added is False
        assert writer.sync_outbox.list_pending(OWNER, 1) == [{**pending, "update_generation": generation + 1}]

    def settle(conn: Any) -> int:
        return drain.sync_outbox.delete(OWNER, [pending["seq"]], kind=pending_kind, update_generation=generation)

    assert _assert_waits_for_commit(writer, drain, coalesce, settle) == 0
    assert writer.sync_outbox.list_pending(OWNER, 1) == [{**pending, "update_generation": generation + 1}]


def test_pending_rows_list_in_sequence_order_and_skip_failed_rows(db_factory: Callable[..., CharactersRAGDB]) -> None:
    db = db_factory()
    _enqueue(db, domain="chat.conversation", object_id="chat-1")
    _enqueue(db, domain="chat.message", object_id="message-1", conversation_id="chat-1")
    _enqueue(db, domain="chat.message", object_id="message-2", conversation_id="chat-1")
    _enqueue(db, domain="notes.note", object_id="note-1")
    rows = db.sync_outbox.list_pending(OWNER, 10)
    assert [row["seq"] for row in rows] == sorted(row["seq"] for row in rows)
    assert _ids(db) == ["chat-1", "message-1", "message-2", "note-1"]

    assert db.sync_outbox.record_attempt(OWNER, rows[1]["seq"], error_code="client_private", failed=True) is True
    assert _ids(db) == ["chat-1", "message-2", "note-1"]
    assert _ids(db, limit=2) == ["chat-1", "message-2"]
    assert _row(db, "message-1")["state"] == "failed"

    db.sync_outbox.delete(OWNER, [row["seq"] for row in rows if row["object_id"] != "message-1"])
    assert db.sync_outbox.list_pending(OWNER, 10) == []
    assert db.sync_outbox.has_pending(OWNER) is False  # a failed row is not pending


def test_a_tombstone_replaces_a_create_and_goes_to_the_back_of_the_queue(
    db_factory: Callable[..., CharactersRAGDB],
) -> None:
    """A tombstone orders after everything enqueued before it, its own children's tombstones included.

    It used to upgrade the create in place and keep its sequence, so a chat
    tombstone recorded after its messages' tombstones was published before
    them, and a device that held the chat dropped those messages as orphans.
    It still orders after its parent's create, which came earlier still.
    """
    db = db_factory()
    _enqueue(db, domain="chat.conversation", object_id="chat-1")
    _enqueue(db, domain="chat.message", object_id="message-1", conversation_id="chat-1")
    _enqueue(db, domain="notes.note", object_id="note-1")
    create = _row(db, "message-1")
    db.sync_outbox.record_attempt(OWNER, create["seq"], error_code="dataset_blocked", failed=False)

    tombstone = {"conversation_id": "chat-1", "tombstone_payload": {"id": "message-1"}}
    assert _enqueue(db, domain="chat.message", object_id="message-1", **tombstone) is True
    [conversation, note, message] = db.sync_outbox.list_pending(OWNER, 10)
    assert [conversation["object_id"], note["object_id"]] == ["chat-1", "note-1"]
    assert message["seq"] > note["seq"] > create["seq"]
    assert (message["kind"], message["tombstone_payload"]) == ("tombstone", {"id": "message-1"})
    assert message["conversation_id"] == "chat-1"
    assert (message["state"], message["attempts"], message["last_error_code"], message["last_attempt_at"]) == (
        "pending",
        0,
        None,
        None,
    )

    # A tombstone never goes back to a create, and the first tombstone payload stays where it is.
    assert _enqueue(db, domain="chat.message", object_id="message-1", conversation_id="chat-1") is False
    assert _enqueue(
        db, domain="chat.message", object_id="message-1", conversation_id="chat-1", tombstone_payload={"id": "other"}
    ) is False
    assert db.sync_outbox.list_pending(OWNER, 10) == [conversation, note, message]


def test_a_chat_tombstone_orders_after_its_messages_tombstones_whatever_was_pending(
    db_factory: Callable[..., CharactersRAGDB],
) -> None:
    """The direct chat delete records its messages' tombstones, then the chat's, in two transactions."""
    db = db_factory()
    _enqueue(db, domain="chat.conversation", object_id="chat-1")
    for message_id in ("message-1", "message-2"):
        _enqueue(db, domain="chat.message", object_id=message_id, conversation_id="chat-1")

    for message_id in ("message-1", "message-2"):
        _enqueue(
            db,
            domain="chat.message",
            object_id=message_id,
            conversation_id="chat-1",
            tombstone_payload={"id": message_id},
        )
    _enqueue(db, domain="chat.conversation", object_id="chat-1", tombstone_payload={"id": "chat-1"})

    assert [(row["object_id"], row["kind"]) for row in db.sync_outbox.list_pending(OWNER, 10)] == [
        ("message-1", "tombstone"),
        ("message-2", "tombstone"),
        ("chat-1", "tombstone"),
    ]


def test_a_tombstone_reopens_a_failed_create(db_factory: Callable[..., CharactersRAGDB]) -> None:
    db = db_factory()
    _enqueue(db, domain="notes.note", object_id="note-1")
    seq = _row(db, "note-1")["seq"]
    db.sync_outbox.record_attempt(OWNER, seq, error_code="adapter_rejected", failed=True)
    assert db.sync_outbox.has_pending(OWNER) is False

    assert _enqueue(db, domain="notes.note", object_id="note-1", tombstone_payload={"id": "note-1"}) is True
    [row] = db.sync_outbox.list_pending(OWNER, 10)
    assert (row["kind"], row["state"], row["attempts"]) == ("tombstone", "pending", 0)
    assert row["seq"] > seq


def test_a_new_tombstone_row_needs_no_create_first(db_factory: Callable[..., CharactersRAGDB]) -> None:
    db = db_factory()
    payload = {"id": "message-9", "conversation_id": "chat-1", "deleted": True}
    assert _enqueue(
        db, domain="chat.message", object_id="message-9", conversation_id="chat-1", tombstone_payload=payload
    ) is True
    [row] = db.sync_outbox.list_pending(OWNER, 10)
    assert (row["kind"], row["tombstone_payload"]) == ("tombstone", payload)


def test_record_attempt_keeps_when_a_run_of_the_same_error_began(
    db_factory: Callable[..., CharactersRAGDB],
) -> None:
    """``error_since`` is the first attempt of the current run: the drain bounds how long an error may hold a row."""
    db = db_factory()
    _enqueue(db, domain="chat.conversation", object_id="chat-1")
    seq = _row(db, "chat-1")["seq"]

    db.sync_outbox.record_attempt(OWNER, seq, error_code="transient", failed=False)
    began = _row(db, "chat-1")["error_since"]
    assert began == _row(db, "chat-1")["last_attempt_at"]
    db.sync_outbox.record_attempt(OWNER, seq, error_code="transient", failed=False)
    assert (_row(db, "chat-1")["attempts"], _row(db, "chat-1")["error_since"]) == (2, began)

    db.sync_outbox.record_attempt(OWNER, seq, error_code="fence_busy", failed=False)
    row = _row(db, "chat-1")
    assert (row["attempts"], row["error_since"]) == (1, row["last_attempt_at"])
    [listed] = db.sync_outbox.list_pending(OWNER, 1)
    assert listed["error_since"] == row["error_since"]


def test_record_attempt_counts_the_attempts_in_a_row_that_failed_the_same_way(
    db_factory: Callable[..., CharactersRAGDB],
) -> None:
    """``attempts`` is how many attempts in a row failed with ``last_error_code``: a new error starts again at 1.

    The drain fails a row only after many attempts in a row with one error,
    so retries spent waiting on a blocked dataset never count toward it.
    """
    db = db_factory()
    _enqueue(db, domain="chat.conversation", object_id="chat-1")
    seq = _row(db, "chat-1")["seq"]

    assert db.sync_outbox.record_attempt(OWNER, seq, error_code="dataset_blocked", failed=False) is True
    assert db.sync_outbox.record_attempt(OWNER, seq, error_code="dataset_blocked", failed=False) is True
    row = _row(db, "chat-1")
    assert (row["state"], row["attempts"], row["last_error_code"]) == ("pending", 2, "dataset_blocked")
    assert isinstance(row["last_attempt_at"], str) and row["last_attempt_at"]
    assert db.sync_outbox.record_attempt(OWNER, seq, error_code="fence_busy", failed=False) is True
    row = _row(db, "chat-1")
    assert (row["state"], row["attempts"], row["last_error_code"]) == ("pending", 1, "fence_busy")
    assert db.sync_outbox.record_attempt(OWNER, seq, error_code="fence_busy", failed=False) is True

    assert db.sync_outbox.record_attempt(OWNER, seq, error_code="fence_busy", failed=True) is True
    row = _row(db, "chat-1")
    assert (row["state"], row["attempts"], row["last_error_code"]) == ("failed", 3, "fence_busy")
    # A retryable attempt does not reopen a failed row.
    db.sync_outbox.record_attempt(OWNER, seq, error_code="fence_busy", failed=False)
    assert _row(db, "chat-1")["state"] == "failed"

    assert db.sync_outbox.record_attempt(OWNER, seq + 1000, error_code="fence_busy", failed=False) is False


def test_delete_removes_only_the_given_rows(db_factory: Callable[..., CharactersRAGDB]) -> None:
    db = db_factory()
    for index in range(3):
        _enqueue(db, domain="notes.note", object_id=f"note-{index}")
    seqs = [row["seq"] for row in db.sync_outbox.list_pending(OWNER, 10)]

    assert db.sync_outbox.delete(OWNER, []) == 0
    assert db.sync_outbox.delete(OWNER, [seqs[0], seqs[2], seqs[2] + 1000]) == 2
    assert _ids(db) == ["note-1"]
    assert db.sync_outbox.delete(OWNER, [seqs[0]]) == 0  # deleting twice is harmless


def test_a_drain_settling_a_create_cannot_touch_the_tombstone_that_replaced_it(
    db_factory: Callable[..., CharactersRAGDB],
) -> None:
    """The drain publishes a create, then deletes its row in a later commit.

    A tombstone enqueued in between replaces that row under a new sequence,
    and neither engine ever reuses a sequence, so the drain's settle by the
    create's sequence finds nothing, with or without the kind it listed. The
    next drain still publishes the tombstone.
    """
    db = db_factory()
    _enqueue(db, domain="chat.message", object_id="message-1", conversation_id="chat-1")
    [seen] = db.sync_outbox.list_pending(OWNER, 10)
    _enqueue(
        db, domain="chat.message", object_id="message-1", conversation_id="chat-1", tombstone_payload={"id": "message-1"}
    )

    assert db.sync_outbox.record_attempt(OWNER, seen["seq"], error_code="x", failed=True, kind="create") is False
    assert db.sync_outbox.record_attempt(OWNER, seen["seq"], error_code="x", failed=True) is False
    assert db.sync_outbox.delete(OWNER, [seen["seq"]], kind="create") == 0
    assert db.sync_outbox.delete(OWNER, [seen["seq"]]) == 0
    [row] = db.sync_outbox.list_pending(OWNER, 10)
    assert (row["kind"], row["state"]) == ("tombstone", "pending")
    assert row["seq"] > seen["seq"]

    assert db.sync_outbox.delete(OWNER, [row["seq"]], kind="tombstone") == 1
    assert db.sync_outbox.list_pending(OWNER, 10) == []


def test_failed_rows_last_attempted_before_a_cutoff_are_deleted_and_counted(
    db_factory: Callable[..., CharactersRAGDB],
) -> None:
    db = db_factory(OWNER)
    other = db_factory(OTHER)
    for note_id in ("old", "recent", "pending"):
        _enqueue(db, domain="notes.note", object_id=note_id)
    with other.transaction() as conn:
        other.sync_outbox.enqueue(conn, owner_id=OTHER, domain="notes.note", object_id="theirs")
    [theirs] = other.sync_outbox.list_pending(OTHER, 10)
    other.sync_outbox.record_attempt(OTHER, theirs["seq"], error_code="adapter_rejected", failed=True)
    for note_id in ("old", "recent"):
        db.sync_outbox.record_attempt(OWNER, _row(db, note_id)["seq"], error_code="adapter_rejected", failed=True)
    with db.transaction() as conn:
        conn.execute(
            "UPDATE sync_outbox SET last_attempt_at = ? WHERE object_id IN (?, ?)",
            ("2026-01-01T00:00:00.000Z", "old", "theirs"),
        )

    assert db.sync_outbox.delete_failed_before(OWNER, datetime(2026, 6, 1, tzinfo=timezone.utc)) == {
        "adapter_rejected": 1
    }
    assert db.sync_outbox.delete_failed_before(OWNER, datetime(2026, 6, 1, tzinfo=timezone.utc)) == {}

    remaining = db.execute_query(
        "SELECT object_id, state FROM sync_outbox WHERE owner_id = ? ORDER BY seq", (OWNER,)
    ).fetchall()
    assert [(row["object_id"], row["state"]) for row in remaining] == [("recent", "failed"), ("pending", "pending")]
    assert other.execute_query("SELECT object_id FROM sync_outbox WHERE owner_id = ?", (OTHER,)).fetchall()
    with pytest.raises(InputError, match="timezone"):
        db.sync_outbox.delete_failed_before(OWNER, datetime(2026, 6, 1))


def test_a_chats_pending_message_creates_are_failed_with_it_and_nothing_else(
    db_factory: Callable[..., CharactersRAGDB],
) -> None:
    """For a chat whose own create failed; its message tombstones, other chats and other owners are untouched."""
    db = db_factory()
    _enqueue(db, domain="chat.conversation", object_id="chat-a")
    _enqueue(db, domain="chat.message", object_id="a-1", conversation_id="chat-a")
    _enqueue(db, domain="chat.message", object_id="a-2", conversation_id="chat-a", tombstone_payload={"id": "a-2"})
    _enqueue(db, domain="chat.message", object_id="a-3", conversation_id="chat-a")
    _enqueue(db, domain="chat.message", object_id="a-4", conversation_id="chat-a")
    db.sync_outbox.record_attempt(OWNER, _row(db, "a-4")["seq"], error_code="chat_payload_invalid", failed=True)
    _enqueue(db, domain="chat.message", object_id="b-1", conversation_id="chat-b")
    _enqueue(db, owner_id=OTHER, domain="chat.message", object_id="x-1", conversation_id="chat-a")

    failed = db.sync_outbox.fail_pending_messages(OWNER, "chat-a", error_code="sync_parent_not_published")

    assert failed == [_row(db, "a-1")["seq"], _row(db, "a-3")["seq"]]
    for object_id in ("a-1", "a-3"):
        row = _row(db, object_id)
        assert (row["state"], row["attempts"], row["last_error_code"]) == ("failed", 1, "sync_parent_not_published")
        assert row["last_attempt_at"]
    assert (_row(db, "a-4")["state"], _row(db, "a-4")["last_error_code"]) == ("failed", "chat_payload_invalid")
    assert _ids(db) == ["chat-a", "a-2", "b-1"]
    assert _ids(db, OTHER) == ["x-1"]
    assert db.sync_outbox.fail_pending_messages(OWNER, "chat-a", error_code="sync_parent_not_published") == []


def test_a_chats_messages_failed_for_want_of_it_are_reopened_and_nothing_else(
    db_factory: Callable[..., CharactersRAGDB],
) -> None:
    """Once the chat publishes: its message creates failed with that code only, as if just enqueued, sequence kept."""
    db = db_factory()
    _enqueue(db, domain="chat.message", object_id="a-1", conversation_id="chat-a")
    _enqueue(db, domain="chat.message", object_id="a-2", conversation_id="chat-a", tombstone_payload={"id": "a-2"})
    _enqueue(db, domain="chat.message", object_id="a-3", conversation_id="chat-a")
    _enqueue(db, domain="chat.message", object_id="b-1", conversation_id="chat-b")
    _enqueue(db, owner_id=OTHER, domain="chat.message", object_id="x-1", conversation_id="chat-a")
    for object_id in ("a-1", "a-2", "b-1"):
        db.sync_outbox.record_attempt(OWNER, _row(db, object_id)["seq"], error_code="sync_parent_not_published", failed=True)
    [theirs] = db.sync_outbox.list_pending(OTHER, 10)
    db.sync_outbox.record_attempt(OTHER, theirs["seq"], error_code="sync_parent_not_published", failed=True)
    db.sync_outbox.record_attempt(OWNER, _row(db, "a-3")["seq"], error_code="chat_payload_invalid", failed=True)
    seq = _row(db, "a-1")["seq"]

    assert db.sync_outbox.reopen_failed_messages(OWNER, "chat-a", error_code="sync_parent_not_published") == 1

    row = _row(db, "a-1")
    assert (row["seq"], row["state"], row["attempts"], row["last_error_code"], row["error_since"]) == (
        seq,
        "pending",
        0,
        None,
        None,
    )
    for object_id in ("a-2", "a-3", "b-1"):
        assert _row(db, object_id)["state"] == "failed", object_id
    assert db.sync_outbox.list_pending(OTHER, 10) == []
    assert db.sync_outbox.reopen_failed_messages(OWNER, "chat-a", error_code="sync_parent_not_published") == 0


def test_owners_are_isolated(db_factory: Callable[..., CharactersRAGDB]) -> None:
    db = db_factory(OWNER)
    other = db_factory(OTHER)
    _enqueue(db, domain="chat.conversation", object_id="chat-1")
    with other.transaction() as conn:
        assert other.sync_outbox.enqueue(conn, owner_id=OTHER, domain="chat.conversation", object_id="chat-1") is True
        other.sync_outbox.enqueue(conn, owner_id=OTHER, domain="notes.note", object_id="note-9")

    assert _ids(db, OWNER) == ["chat-1"]
    assert _ids(other, OTHER) == ["chat-1", "note-9"]
    assert {row["owner_id"] for row in other.sync_outbox.list_pending(OTHER, 10)} == {OTHER}

    other.sync_outbox.delete(OTHER, [row["seq"] for row in other.sync_outbox.list_pending(OTHER, 10)])
    assert db.sync_outbox.has_pending(OWNER) is True
    assert other.sync_outbox.has_pending(OTHER) is False


def test_one_owners_seq_cannot_settle_another_owners_row(db_factory: Callable[..., CharactersRAGDB]) -> None:
    """``delete`` and ``record_attempt`` filter on the owner too, not only on the sequence.

    On PostgreSQL row-level security also stops this, but not for a role that
    bypasses it, and SQLite has no such policy.
    """
    db = db_factory(OWNER)
    other = db_factory(OTHER)
    _enqueue(db, domain="chat.conversation", object_id="chat-1")
    with other.transaction() as conn:
        other.sync_outbox.enqueue(conn, owner_id=OTHER, domain="notes.note", object_id="note-9")
    [theirs] = other.sync_outbox.list_pending(OTHER, 10)

    assert db.sync_outbox.record_attempt(OWNER, theirs["seq"], error_code="fence_busy", failed=True) is False
    assert db.sync_outbox.delete(OWNER, [theirs["seq"]]) == 0
    assert db.sync_outbox.delete(OWNER, [theirs["seq"]], kind="create") == 0

    assert other.sync_outbox.list_pending(OTHER, 10) == [theirs]


def _refuse_every_outbox_write(db: CharactersRAGDB) -> None:
    """Make the database itself refuse each write to the outbox, so the driver raises its own error."""
    if db.backend_type == BackendType.POSTGRESQL:
        statements = [
            "CREATE FUNCTION sync_outbox_fault() RETURNS trigger LANGUAGE plpgsql AS "
            "$$ BEGIN RAISE EXCEPTION 'injected driver fault'; END $$",
            "CREATE TRIGGER sync_outbox_fault BEFORE INSERT OR UPDATE OR DELETE ON sync_outbox "
            "FOR EACH ROW EXECUTE FUNCTION sync_outbox_fault()",
        ]
    else:
        statements = [
            f"CREATE TRIGGER sync_outbox_fault_{event.lower()} BEFORE {event} ON sync_outbox "
            "BEGIN SELECT RAISE(ABORT, 'injected driver fault'); END"
            for event in ("INSERT", "UPDATE", "DELETE")
        ]
    with db.transaction() as conn:
        for statement in statements:
            conn.execute(statement)


def test_a_driver_error_reaches_the_caller_as_a_chachanotes_error(db_factory: Callable[..., CharactersRAGDB]) -> None:
    """Callers handle ``CharactersRAGDBError``; a raw ``sqlite3`` or backend error used to escape them.

    The completion save, for one, answers 200 without the row for a
    ``CharactersRAGDBError``, but a raw driver error became a 500 after the
    provider had already run.
    """
    db = db_factory()
    _enqueue(db, domain="notes.note", object_id="note-1", tombstone_payload={"deleted_at": "then"})
    [row] = db.sync_outbox.list_pending(OWNER, 10)
    _refuse_every_outbox_write(db)

    with pytest.raises(CharactersRAGDBError, match="Sync outbox"):
        _enqueue(db, domain="notes.note", object_id="note-2", tombstone_payload={"deleted_at": "now"})
    with pytest.raises(CharactersRAGDBError, match="Sync outbox"):
        db.sync_outbox.delete(OWNER, [row["seq"]])
    with pytest.raises(CharactersRAGDBError, match="Sync outbox"):
        db.sync_outbox.record_attempt(OWNER, row["seq"], error_code="fence_busy", failed=False)

    assert db.sync_outbox.list_pending(OWNER, 10) == [row]


def test_a_row_whose_payload_cannot_be_read_is_failed_and_does_not_hold_up_the_rest(
    db_factory: Callable[..., CharactersRAGDB],
) -> None:
    """A corrupt row is marked failed, with a warning, and the rows after it still list.

    Skipping it instead would leave it pending forever: every listing would
    warn again, and ``has_pending`` would keep sending drains to an owner
    with nothing they can publish.
    """
    db = db_factory()
    _enqueue(db, domain="chat.conversation", object_id="chat-1")
    _enqueue(db, domain="notes.note", object_id="note-1", tombstone_payload={"deleted_at": "then"})
    _enqueue(db, domain="notes.note", object_id="note-2", tombstone_payload={"deleted_at": "then"})
    _enqueue(db, domain="notes.note", object_id="note-3", tombstone_payload={"deleted_at": "then"})
    with db.transaction() as conn:
        for object_id, stored in (("note-1", "{not json"), ("note-2", "[1, 2]")):
            conn.execute(
                "UPDATE sync_outbox SET tombstone_payload_json = ? WHERE owner_id = ? AND object_id = ?",
                (stored, OWNER, object_id),
            )

    assert _ids(db) == ["chat-1", "note-3"]

    for object_id in ("note-1", "note-2"):
        row = _row(db, object_id)
        assert (row["state"], row["attempts"], row["last_error_code"]) == (
            "failed",
            1,
            "sync_outbox_payload_unreadable",
        )
    assert _ids(db) == ["chat-1", "note-3"]


def test_peek_head_reads_the_next_pending_row_without_its_payload_and_writes_nothing(
    db_factory: Callable[..., CharactersRAGDB],
) -> None:
    """The exchange's check before a drain: a head whose payload cannot be read is still the head, and stays pending."""
    db = db_factory()
    assert db.sync_outbox.peek_head(OWNER) is None
    _enqueue(db, domain="notes.note", object_id="note-1", tombstone_payload={"deleted_at": "then"})
    _enqueue(db, domain="chat.conversation", object_id="chat-1")
    with db.transaction() as conn:
        conn.execute(
            "UPDATE sync_outbox SET tombstone_payload_json = '{not json' WHERE owner_id = ? AND object_id = 'note-1'",
            (OWNER,),
        )
    seq = _row(db, "note-1")["seq"]
    db.sync_outbox.record_attempt(OWNER, seq, error_code="sync_projection_predecessor_unresolved", failed=False)
    attempted_at = _row(db, "note-1")["last_attempt_at"]

    head = db.sync_outbox.peek_head(OWNER)

    assert head == {
        "seq": seq,
        "last_error_code": "sync_projection_predecessor_unresolved",
        "last_attempt_at": attempted_at,
    }
    assert (_row(db, "note-1")["state"], _row(db, "note-1")["attempts"]) == ("pending", 1)
    assert db.sync_outbox.peek_head(OTHER) is None


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"domain": "chat.pin", "object_id": "x"}, "domain"),
        ({"domain": "notes.note", "object_id": ""}, "object_id"),
        ({"domain": "notes.note", "object_id": "x", "owner_id": ""}, "owner_id"),
        ({"domain": "chat.message", "object_id": "x"}, "conversation_id"),
        ({"domain": "chat.message", "object_id": "x", "conversation_id": "c", "kind": "update"}, "chat.message"),
        ({"domain": "notes.note", "object_id": "x", "kind": "unknown"}, "kind"),
        ({"domain": "notes.note", "object_id": "x", "kind": "tombstone"}, "tombstone_payload"),
        ({"domain": "notes.note", "object_id": "x", "kind": "update", "tombstone_payload": {}}, "tombstone_payload"),
        ({"domain": "notes.note", "object_id": "x", "kind": "create", "tombstone_payload": {}}, "tombstone_payload"),
        ({"domain": "notes.note", "object_id": "x", "tombstone_payload": ["x"]}, "tombstone_payload"),
    ],
)
def test_enqueue_refuses_a_row_the_drain_could_not_publish(
    db_factory: Callable[..., CharactersRAGDB], kwargs: dict, message: str
) -> None:
    db = db_factory()
    with db.transaction() as conn:
        with pytest.raises(InputError, match=message):
            db.sync_outbox.enqueue(conn, **{"owner_id": OWNER, **kwargs})
        # Validation runs before any SQL, so the caller's transaction is still usable.
        db.sync_outbox.enqueue(conn, owner_id=OWNER, domain="notes.note", object_id="note-ok")
    assert _ids(db) == ["note-ok"]


def test_enqueue_needs_the_callers_transaction(db_factory: Callable[..., CharactersRAGDB]) -> None:
    db = db_factory()
    with pytest.raises(InputError, match="transaction"):
        db.sync_outbox.enqueue(None, owner_id=OWNER, domain="notes.note", object_id="note-1")


def test_list_pending_needs_a_positive_limit(db_factory: Callable[..., CharactersRAGDB]) -> None:
    db = db_factory()
    with pytest.raises(InputError, match="limit"):
        db.sync_outbox.list_pending(OWNER, 0)


@pytest.mark.postgres
@pytest.mark.owner_isolation
def test_postgres_store_cannot_reach_another_owners_rows_under_rls(pg_restricted_backend: DatabaseBackend) -> None:
    """Under a role without BYPASSRLS, the forced policy hides and protects another owner's rows."""
    db = CharactersRAGDB(":memory:", client_id=OWNER, owner_user_id=OWNER, backend=pg_restricted_backend)
    other = CharactersRAGDB(":memory:", client_id=OTHER, owner_user_id=OTHER, backend=pg_restricted_backend)
    try:
        _enqueue(db, domain="chat.conversation", object_id="chat-1")
        [row] = db.sync_outbox.list_pending(OWNER, 10)

        assert other.sync_outbox.list_pending(OWNER, 10) == []
        assert other.sync_outbox.has_pending(OWNER) is False
        assert other.sync_outbox.delete(OWNER, [row["seq"]]) == 0
        assert other.sync_outbox.record_attempt(OWNER, row["seq"], error_code="fence_busy", failed=True) is False
        with pytest.raises(Exception, match="row-level security"):
            with other.transaction() as conn:
                other.sync_outbox.enqueue(conn, owner_id=OWNER, domain="notes.note", object_id="note-1")

        assert db.sync_outbox.list_pending(OWNER, 10) == [row]
    finally:
        db.close_all_connections()
        other.close_all_connections()
