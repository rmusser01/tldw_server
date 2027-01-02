"""The Sync v2 outbox drain with PostgreSQL on either side (#3182, Wave 12 lane 12B).

``test_sync_v2_outbox_drain.py`` covers the drain on SQLite. Here it runs once
with the owner's database on PostgreSQL and once with the Sync store on
PostgreSQL: the drain reads the owner's rows inside the dataset projection
fence, settles conflicts inside a savepoint, records tombstones on top of an
applied state, and deletes outbox rows guarded by their kind. Owner isolation
runs under a role that cannot bypass row-level security. The tests skip when no
PostgreSQL server is reachable.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseBackend, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.adapters import AdapterRejected
from tldw_Server_API.app.core.Sync.v2.chat_payloads import message_tombstone_payload
from tldw_Server_API.app.core.Sync.v2.models import SyncEnvelopeCreate
from tldw_Server_API.app.core.Sync.v2.outbox import drain_sync_outbox
from tldw_Server_API.app.core.Sync.v2.server_origin import canonical_payload_hash
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service
from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store
from tldw_Server_API.tests.Sync.test_sync_v2_fence_lock_timeout_postgres import backends as backends
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import USER, _active_profile, _block_dataset
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import chacha_db as chacha_db
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import projection_db as projection_db
from tldw_Server_API.tests.Sync.test_sync_v2_outbox_drain import (
    ANSWER,
    CHAT,
    QUESTION,
    TURN,
    _blocker,
    _check_update_revisions,
    _drain,
    _envelopes,
    _log,
    _outbox,
    _outbox_ids,
    _patched,
    _published_turn,
    _queue_edit,
    _resolve_blocker,
    _result,
    _save_chat,
    _save_message,
    _save_turn,
    _state,
)

pytestmark = [pytest.mark.integration, pytest.mark.postgres]

OTHER = "user-2"


@pytest.fixture(params=["chat_database_on_postgres", "sync_store_on_postgres"])
def stack(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    pg_database_config: DatabaseConfig,
) -> Iterator[tuple[CharactersRAGDB, SyncV2Service]]:
    """The owner's database and an active profile, one of the two on PostgreSQL."""
    backends: list[DatabaseBackend] = []

    def postgres_backend() -> DatabaseBackend:
        backend = DatabaseBackendFactory.create_backend(pg_database_config)
        backends.append(backend)
        return backend

    if request.param == "chat_database_on_postgres":
        chacha_db = CharactersRAGDB(db_path=":memory:", client_id=USER, backend=postgres_backend())
        projection_db = CharactersRAGDB(db_path=":memory:", client_id=USER, backend=postgres_backend())
        sync_database = SyncDatabase(sqlite_path=tmp_path / "Sync_v2.db")
    else:
        chacha_db = CharactersRAGDB(db_path=str(tmp_path / "ChaChaNotes.db"), client_id=USER)
        projection_db = CharactersRAGDB(db_path=chacha_db.db_path_str, client_id=USER)
        sync_database = SyncDatabase(backend=postgres_backend())
    try:
        yield chacha_db, _active_profile(sync_database, projection_db)
    finally:
        for database in (projection_db, chacha_db):
            database.close_all_connections()
        for backend in backends:
            backend.get_pool().close_all()


def test_postgres_update_revisions(stack: tuple[CharactersRAGDB, SyncV2Service]) -> None:
    _check_update_revisions(*stack)


def test_postgres_update_excludes_peer_projection_during_read(
    backends: tuple[DatabaseBackend, DatabaseBackend],
    chacha_db: CharactersRAGDB,
    projection_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A peer commits through a second session while the default dataset is fenced."""
    service = _active_profile(SyncDatabase(backend=backends[0]), projection_db)
    peer = SyncV2Service(
        store=SyncV2Store(SyncDatabase(backend=backends[1])),
        adapters=service.adapters,
        materializers=service.materializers,
        settings=service.settings,
    )
    _save_chat(chacha_db)
    assert _drain(chacha_db, service) == _result(published=1)
    original, = _envelopes(service)
    _queue_edit(chacha_db, "Local edit")
    payload = {**original.payload, "title": "Peer edit"}
    read = chacha_db.conversation_store.get_conversation_by_id

    def read_after_peer_push(*args: Any, **kwargs: Any) -> Any:
        peer.enroll_dataset(user_id=USER, dataset_id="peer", domains=["chat.conversation", "chat.message"])
        pushed = peer.push(
            user_id=USER, dataset_id="peer", device_id="offline-device",
            envelopes=[SyncEnvelopeCreate(
                dataset_id="peer", client_envelope_id="peer-chat", device_id="offline-device",
                domain="chat.conversation", operation="upsert", object_id=CHAT,
                client_sequence=1, object_revision=1, payload=payload, payload_hash=canonical_payload_hash(payload)[0],
                encryption_metadata={"policy": "server_trusted_v1"},
            )],
        )
        assert [e.apply_status for e in pushed.accepted] == ["applied"]
        return read(*args, **kwargs)

    monkeypatch.setattr(chacha_db.conversation_store, "get_conversation_by_id", read_after_peer_push)
    assert _drain(chacha_db, service) == _result(dropped=1)
    assert read(CHAT)["title"] == "Peer edit"
    assert _envelopes(service) == [original]
    assert _outbox(chacha_db) == []


def test_postgres_a_saved_turn_drains_once_in_outbox_order(stack: tuple[CharactersRAGDB, SyncV2Service]) -> None:
    chacha_db, sync_service = stack
    _save_turn(chacha_db)

    assert _drain(chacha_db, sync_service, limit=3) == _result(published=3)
    assert _drain(chacha_db, sync_service, limit=3) == _result(published=1)
    assert _drain(chacha_db, sync_service) == _result()

    assert _log(sync_service) == _published_turn()
    assert [_state(sync_service, item.domain, item.object_id).deleted for item in _envelopes(sync_service)] == [
        False
    ] * 4
    assert _outbox(chacha_db) == []


def test_postgres_a_blocked_dataset_keeps_the_rows_until_the_conflict_is_resolved(
    stack: tuple[CharactersRAGDB, SyncV2Service],
) -> None:
    chacha_db, sync_service = stack
    _save_turn(chacha_db)
    _block_dataset(sync_service)
    before = _log(sync_service)

    assert _drain(chacha_db, sync_service) == _result(pending=4)
    assert _log(sync_service) == before
    assert [(row["attempts"], row["last_error_code"]) for row in _outbox(chacha_db)][0] == (
        1,
        "sync_projection_predecessor_unresolved",
    )

    _resolve_blocker(sync_service)
    assert _drain(chacha_db, sync_service) == _result(published=4)
    assert _log(sync_service)[len(before) :] == _published_turn()
    assert _outbox(chacha_db) == []


def test_postgres_a_tombstone_that_upgrades_a_create_before_the_outbox_delete_is_published_next(
    stack: tuple[CharactersRAGDB, SyncV2Service],
) -> None:
    chacha_db, sync_service = stack
    _save_turn(chacha_db)
    real_delete = chacha_db.sync_outbox.delete
    tombstone = message_tombstone_payload(ANSWER, CHAT, USER)

    def delete_after_a_direct_delete(owner_id: str, seqs: Any, **guards: Any) -> int:
        if chacha_db.get_message_by_id(ANSWER) is not None:
            with chacha_db.transaction() as conn:
                chacha_db.soft_delete_message(ANSWER, 1, conn=conn)
                chacha_db.sync_outbox.enqueue(
                    conn,
                    owner_id=USER,
                    domain="chat.message",
                    object_id=ANSWER,
                    conversation_id=CHAT,
                    tombstone_payload=tombstone,
                )
        return real_delete(owner_id, seqs, **guards)

    with _patched(chacha_db.sync_outbox, "delete", delete_after_a_direct_delete):
        assert _drain(chacha_db, sync_service) == _result(published=4)
    assert _outbox_ids(chacha_db) == [ANSWER]

    assert _drain(chacha_db, sync_service) == _result(published=1)
    assert _log(sync_service) == [*_published_turn(), ("chat.message", "tombstone", ANSWER, "applied")]
    state = _state(sync_service, "chat.message", ANSWER)
    assert (state.object_revision, state.deleted) == (2, True)
    assert _outbox(chacha_db) == []
    assert _blocker(sync_service) is None


def test_postgres_a_row_deleted_before_its_drain_is_published_by_id(
    stack: tuple[CharactersRAGDB, SyncV2Service],
) -> None:
    chacha_db, sync_service = stack
    _save_turn(chacha_db)
    assert chacha_db.soft_delete_message(ANSWER, 1) is True

    assert _drain(chacha_db, sync_service) == _result(published=4)

    assert _log(sync_service) == [*_published_turn()[:3], ("chat.message", "tombstone", ANSWER, "applied")]
    assert _envelopes(sync_service)[-1].payload == message_tombstone_payload(ANSWER, CHAT, USER)


@pytest.mark.owner_isolation
def test_postgres_a_drain_cannot_reach_another_owners_rows_under_rls(
    tmp_path: Path, pg_restricted_backend: DatabaseBackend
) -> None:
    """Under a role without BYPASSRLS, the owner's session neither sees nor settles another owner's rows."""
    mine = CharactersRAGDB(":memory:", client_id=USER, owner_user_id=USER, backend=pg_restricted_backend)
    projection = CharactersRAGDB(":memory:", client_id=USER, owner_user_id=USER, backend=pg_restricted_backend)
    theirs = CharactersRAGDB(":memory:", client_id=OTHER, owner_user_id=OTHER, backend=pg_restricted_backend)
    try:
        sync_service = _active_profile(SyncDatabase(sqlite_path=tmp_path / "Sync_v2.db"), projection)
        with theirs.transaction() as conn:
            theirs.add_conversation({"id": "their-chat", "title": "Theirs", "client_id": OTHER}, conn=conn)
            theirs.sync_outbox.enqueue(conn, owner_id=OTHER, domain="chat.conversation", object_id="their-chat")
        _save_turn(mine)
        _save_message(mine, "outbox-late", parent=ANSWER, enqueue=True)

        # Asked for the other owner's rows, the owner's session sees none to publish, drop or fail.
        assert drain_sync_outbox(mine, user_id=OTHER, sync_service=sync_service, limit=50) == _result()
        assert _drain(mine, sync_service) == _result(published=5)

        assert [entry[2] for entry in _log(sync_service)] == [*TURN, "outbox-late"]
        [row] = theirs.sync_outbox.list_pending(OTHER, 10)
        assert (row["object_id"], row["attempts"], row["state"]) == ("their-chat", 0, "pending")
        assert mine.sync_outbox.has_pending(USER) is False
    finally:
        for database in (mine, projection, theirs):
            database.close_all_connections()


# ---------------------------------------------------------------------------
# What another session sees after a drain
# ---------------------------------------------------------------------------
#
# The drain reads the owner's rows (inside the Sync fence) before it settles
# the outbox. On PostgreSQL such a read opens a transaction on the owner's
# connection that nothing closes. The settle writes must not join it: joined,
# they never commit, so an operation's checkout throws them away when it is
# returned, and a thread's own connection keeps their row locks. The tests
# above read back through that same connection, which hides both; these read
# through a handle with a pool of its own.

KEPT = "outbox-kept"


@pytest.fixture
def owner_on_postgres(
    tmp_path: Path, pg_database_config: DatabaseConfig
) -> Iterator[tuple[CharactersRAGDB, CharactersRAGDB, SyncV2Service]]:
    """The owner's database on PostgreSQL, an observer with its own connection pool, and an active profile."""
    backends: list[DatabaseBackend] = []

    def handle() -> CharactersRAGDB:
        backend = DatabaseBackendFactory.create_backend(pg_database_config)
        backends.append(backend)
        return CharactersRAGDB(db_path=":memory:", client_id=USER, backend=backend)

    chacha_db, observer, projection_db = handle(), handle(), handle()
    try:
        yield chacha_db, observer, _active_profile(SyncDatabase(sqlite_path=tmp_path / "Sync_v2.db"), projection_db)
    finally:
        for database in (projection_db, observer, chacha_db):
            database.close_all_connections()
        for backend in backends:
            backend.get_pool().close_all()


def _outbox_to_publish_drop_and_fail(monkeypatch: pytest.MonkeyPatch, db: CharactersRAGDB, service: SyncV2Service) -> None:
    """A turn whose question the adapter refuses, plus a stale tombstone row of a message that is still live.

    Every outcome is settled after the drain has read rows: three published,
    one failed and one dropped.
    """
    _save_turn(db)
    _save_message(db, KEPT, parent=ANSWER, enqueue=False)
    with db.transaction() as conn:
        db.sync_outbox.enqueue(
            conn,
            owner_id=USER,
            domain="chat.message",
            object_id=KEPT,
            conversation_id=CHAT,
            tombstone_payload=message_tombstone_payload(KEPT, CHAT, USER),
        )
    evaluate = service._evaluate_envelope

    def refuse_the_question(dataset: Any, envelope: Any, **kwargs: Any) -> Any:
        if envelope.object_id == QUESTION:
            return AdapterRejected(
                client_envelope_id=envelope.client_envelope_id, error_code="chat_payload_invalid", message="no"
            )
        return evaluate(dataset, envelope, **kwargs)

    monkeypatch.setattr(service, "_evaluate_envelope", refuse_the_question)


def _settled_outbox() -> list[dict[str, Any]]:
    return [
        {
            "object_domain": "chat.message",
            "object_id": QUESTION,
            "kind": "create",
            "state": "failed",
            "attempts": 1,
            "last_error_code": "chat_payload_invalid",
        }
    ]


def _outbox_rows_are_locked(observer: CharactersRAGDB) -> bool:
    """Whether another session still holds a row lock on one of the owner's outbox rows."""
    try:
        with observer.transaction() as conn:
            conn.execute("SELECT seq FROM sync_outbox WHERE owner_id = ? FOR UPDATE NOWAIT", (USER,)).fetchall()
    except Exception as exc:  # noqa: BLE001 - the driver's LockNotAvailable, wrapped or not
        if "lock" in str(exc).lower():
            return True
        raise
    return False


@pytest.mark.parametrize("checkout", ["thread_connection", "operation_checkout"])
def test_postgres_a_drain_commits_what_it_settles(
    monkeypatch: pytest.MonkeyPatch,
    owner_on_postgres: tuple[CharactersRAGDB, CharactersRAGDB, SyncV2Service],
    checkout: str,
) -> None:
    """Published and dropped rows are gone for every session, the failed row's attempt is kept, and no lock stays."""
    chacha_db, observer, sync_service = owner_on_postgres
    _outbox_to_publish_drop_and_fail(monkeypatch, chacha_db, sync_service)

    if checkout == "operation_checkout":
        # As in a request: the operation owns the checkout and returns it when it ends.
        with chacha_operation(independent=True):
            result = _drain(chacha_db, sync_service)
    else:
        result = _drain(chacha_db, sync_service)

    assert result == _result(published=3, dropped=1, failed=1)
    assert _outbox(observer) == _settled_outbox()
    assert _outbox_rows_are_locked(observer) is False
    # A caller that commits again afterwards (the sweep does) changes nothing.
    chacha_db.get_connection().commit()
    assert _outbox(observer) == _settled_outbox()


@pytest.mark.parametrize("outcome", ["commits", "rolls_back"])
def test_postgres_a_drain_inside_a_callers_transaction_leaves_the_decision_to_the_caller(
    monkeypatch: pytest.MonkeyPatch,
    owner_on_postgres: tuple[CharactersRAGDB, CharactersRAGDB, SyncV2Service],
    outcome: str,
) -> None:
    chacha_db, observer, sync_service = owner_on_postgres
    _outbox_to_publish_drop_and_fail(monkeypatch, chacha_db, sync_service)
    before = _outbox(observer)

    class _CallerRollsBack(Exception):
        pass

    try:
        with chacha_db.transaction():
            assert _drain(chacha_db, sync_service) == _result(published=3, dropped=1, failed=1)
            assert _outbox(observer) == before  # nothing is committed under the caller
            if outcome == "rolls_back":
                raise _CallerRollsBack
    except _CallerRollsBack:
        pass

    assert _outbox(observer) == (_settled_outbox() if outcome == "commits" else before)
    assert _outbox_rows_are_locked(observer) is False
