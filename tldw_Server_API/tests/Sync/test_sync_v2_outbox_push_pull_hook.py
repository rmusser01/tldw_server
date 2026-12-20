"""A device's push or pull first drains the owner's Sync v2 outbox (#3182, Wave 12 lane 12D; sync doc §4.2).

Rows a completion saved outside the log wait in the owner's outbox. Besides
the inline drain after the save and the periodic sweep, the drain runs at the
start of the owner's next device push or pull of the default personal dataset,
so the device receives the rows in that same exchange. That drain is best
effort and bounded (Q8): a drain that fails, finds the projection fence busy or
runs long never fails or holds up the push or the pull. The Sync service
factory gives every service a drainer bound to the owner's ChaChaNotes; a
service built without one behaves as before.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2 import factory, outbox_drainer
from tldw_Server_API.app.core.Sync.v2.errors import SyncMaterializationBusyError
from tldw_Server_API.app.core.Sync.v2.models import SyncDataset
from tldw_Server_API.app.core.Sync.v2.outbox_drainer import (
    WAITING_ROW_BACKOFF_SEC,
    SyncOutboxRequestDrainer,
    release_owner_drain,
    try_claim_owner_drain,
)
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service, is_default_personal_dataset
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import (
    CHAT_DOMAINS,
    USER,
    _block_dataset,
    _dataset_id,
    _pull,
)
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import chacha_db as chacha_db
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import projection_db as projection_db
from tldw_Server_API.tests.Sync.test_sync_v2_native_history_capture import sync_service as sync_service
from tldw_Server_API.tests.Sync.test_sync_v2_outbox_drain import (
    TURN,
    _enqueue_tombstone,
    _log,
    _outbox,
    _outbox_ids,
    _patched,
    _published_turn,
    _save_turn,
)
from tldw_Server_API.tests.Sync.test_sync_v2_outbox_drain_postgres_contract import stack as stack
from tldw_Server_API.tests.Sync.test_sync_v2_satisfied_tombstone import _strand_device_tombstone
from tldw_Server_API.tests.Sync.test_sync_v2_storage_targets import isolated as isolated_sync_storage
from tldw_Server_API.tests.Sync.test_sync_v2_unenrolled_delete import _blocker

pytestmark = pytest.mark.integration


def _received(envelopes: list[Any]) -> list[tuple[str, str, str]]:
    return [(item.domain, item.operation, item.object_id) for item in envelopes if item.domain in CHAT_DOMAINS]


def _turn_as_received() -> list[tuple[str, str, str]]:
    return [(domain, operation, object_id) for domain, operation, object_id, _status in _published_turn()]


def _push_nothing(service: SyncV2Service) -> Any:
    return service.push(user_id=USER, dataset_id=_dataset_id(service), device_id="offline-device", envelopes=[])


def _fresh(db: CharactersRAGDB) -> CharactersRAGDB:
    """Another handle on the same database, so a read sees only what was committed."""
    if db.backend_type.value == "sqlite":
        return CharactersRAGDB(db_path=db.db_path_str, client_id=USER)
    return CharactersRAGDB(":memory:", client_id=USER, backend=db.backend)


def _wait_until(condition: Any, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return condition()


def _refused_ago(db: CharactersRAGDB, seconds: float, error_code: str) -> None:
    """Record that the owner's next row was refused ``seconds`` ago with ``error_code``."""
    at = (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat(timespec="milliseconds")
    with db.transaction() as conn:
        conn.execute(
            "UPDATE sync_outbox SET attempts = 1, last_attempt_at = ?, last_error_code = ? "
            "WHERE seq = (SELECT MIN(seq) FROM sync_outbox WHERE owner_id = ?)",
            (at.replace("+00:00", "Z"), error_code, USER),
        )


@pytest.fixture()
def drained(sync_service: SyncV2Service, projection_db: CharactersRAGDB) -> Iterator[SyncV2Service]:
    """The active profile with the drainer the factory gives every service, on the materializers' handle."""
    sync_service.outbox_drainer = SyncOutboxRequestDrainer(projection_db, limit=200, wait_sec=30.0)
    yield sync_service


# ---------------------------------------------------------------------------
# The drain comes first
# ---------------------------------------------------------------------------


def test_a_pull_first_drains_pending_rows_and_the_device_receives_them_in_the_same_pull(
    chacha_db: CharactersRAGDB, drained: SyncV2Service
) -> None:
    _save_turn(chacha_db)

    assert _received(_pull(drained)) == _turn_as_received()
    assert _log(drained) == _published_turn()
    assert _outbox(chacha_db) == []


def test_a_push_first_drains_pending_rows(chacha_db: CharactersRAGDB, drained: SyncV2Service) -> None:
    _save_turn(chacha_db)

    _push_nothing(drained)

    assert _log(drained) == _published_turn()
    assert _outbox(chacha_db) == []


def test_a_push_settles_a_stranded_tombstone_before_its_drain_so_the_rows_publish(
    chacha_db: CharactersRAGDB, drained: SyncV2Service
) -> None:
    """A dataset blocked only by a stranded device tombstone is unblocked first; the drain then publishes."""
    _save_turn(chacha_db)
    _strand_device_tombstone(drained)

    _push_nothing(drained)

    assert _blocker(drained) is None
    assert [entry for entry in _log(drained) if entry[2] in TURN] == _published_turn()
    assert _outbox(chacha_db) == []


def test_a_push_settles_a_stranded_tombstone_before_it_starts_its_drain(sync_service: SyncV2Service) -> None:
    """Recovery runs first, in the push, so a drain still running after the push's wait cannot hold it up.

    That drain keeps the projection fence; recovery after it would have to
    wait for the fence, and the push's own envelopes would meet the blocked
    dataset.
    """
    _strand_device_tombstone(sync_service)
    assert _blocker(sync_service) is not None
    seen: list[Any] = []

    def drainer(service: SyncV2Service, *, user_id: str) -> None:
        seen.append(_blocker(service))

    sync_service.outbox_drainer = drainer

    _push_nothing(sync_service)

    assert seen == [None]
    assert _blocker(sync_service) is None


def test_a_drain_publishes_at_most_a_batch_and_later_pulls_take_the_rest(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service, projection_db: CharactersRAGDB
) -> None:
    _save_turn(chacha_db)
    sync_service.outbox_drainer = SyncOutboxRequestDrainer(projection_db, limit=3, wait_sec=30.0)

    assert _received(_pull(sync_service)) == _turn_as_received()[:3]
    assert _outbox_ids(chacha_db) == [TURN[-1]]
    assert _received(_pull(sync_service)) == _turn_as_received()
    assert _outbox(chacha_db) == []


def test_a_service_built_without_a_drainer_behaves_as_before(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    _save_turn(chacha_db)

    assert _received(_pull(sync_service)) == []
    _push_nothing(sync_service)

    assert _log(sync_service) == []
    assert _outbox_ids(chacha_db) == TURN


@pytest.mark.parametrize(
    ("scope_type", "metadata", "expected"),
    [
        ("personal", {"default_personal": True, "client_family": "chatbook"}, True),
        ("personal", {"default_personal": "true", "client_family": "chatbook"}, False),
        ("personal", {"default_personal": True, "client_family": "other"}, False),
        ("personal", {"client_family": "chatbook"}, False),
        ("workspace", {"default_personal": True, "client_family": "chatbook"}, False),
    ],
)
def test_the_default_personal_dataset_is_the_chatbook_default_personal_one(
    scope_type: str, metadata: dict[str, Any], expected: bool
) -> None:
    """The one check the exchange's drain, the server-origin writes and the outbox lookups share."""
    dataset = SyncDataset(
        dataset_id="ds",
        owner_user_id=USER,
        scope_type=scope_type,
        encryption_policy="server_trusted_v1",
        domains=list(CHAT_DOMAINS),
        workspace_id=None,
        metadata=metadata,
        created_at="2026-12-11T00:00:00Z",
        updated_at="2026-12-11T00:00:00Z",
    )

    assert is_default_personal_dataset(dataset) is expected


def test_only_a_pull_of_the_default_personal_dataset_drains(chacha_db: CharactersRAGDB, drained: SyncV2Service) -> None:
    """The outbox publishes into the default personal dataset; an exchange on another dataset leaves it."""
    other = drained.enroll_dataset(user_id=USER, dataset_id="ds-other", domains=CHAT_DOMAINS).dataset
    _save_turn(chacha_db)

    drained.pull(user_id=USER, dataset_id=other.dataset_id, device_id="offline-device", cursor="0")

    assert _outbox_ids(chacha_db) == TURN
    assert _log(drained) == []


# ---------------------------------------------------------------------------
# Backing off a blocked dataset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("error_code", ["sync_projection_predecessor_unresolved", "sync_object_history_not_applied"])
def test_an_exchange_skips_its_drain_while_the_next_row_just_waited_on_history_that_has_not_applied(
    chacha_db: CharactersRAGDB, drained: SyncV2Service, error_code: str
) -> None:
    """A conflict blocking the dataset, or the row's own object whose history has not applied: both wait on Sync.

    A drain now would take the fence and count an attempt only to wait
    again. The exchange used to back off only for the first.
    """
    _save_turn(chacha_db)
    _refused_ago(chacha_db, 1, error_code)

    assert _received(_pull(drained)) == []
    assert _push_nothing(drained).rejected == []

    assert [(row["attempts"], row["last_error_code"]) for row in _outbox(chacha_db)][0] == (1, error_code)
    assert _outbox_ids(chacha_db) == TURN


def test_an_exchange_skips_its_drain_while_a_blocked_dataset_just_refused_the_next_row(
    chacha_db: CharactersRAGDB, drained: SyncV2Service
) -> None:
    """A device pulling every few seconds would retry a refused drain each time, under the fence, for nothing."""
    _save_turn(chacha_db)
    _block_dataset(drained)

    _pull(drained)
    refused = _outbox(chacha_db)[0]
    assert (refused["attempts"], refused["last_error_code"]) == (1, "sync_projection_predecessor_unresolved")
    _pull(drained)
    _push_nothing(drained)

    assert _outbox(chacha_db)[0]["attempts"] == 1
    assert _outbox_ids(chacha_db) == TURN


@pytest.mark.parametrize(
    ("seconds_ago", "error_code"),
    [
        (WAITING_ROW_BACKOFF_SEC + 1, "sync_projection_predecessor_unresolved"),
        (WAITING_ROW_BACKOFF_SEC + 1, "sync_object_history_not_applied"),
        (1, "sync_projection_busy"),
        (1, "sync_dataset_blocked"),
    ],
    ids=["an-older-refusal", "an-older-wait-on-its-own-history", "a-busy-fence", "another-refusal"],
)
def test_an_exchange_drains_after_the_backoff_or_after_any_other_refusal(
    chacha_db: CharactersRAGDB, drained: SyncV2Service, seconds_ago: float, error_code: str
) -> None:
    _save_turn(chacha_db)
    _refused_ago(chacha_db, seconds_ago, error_code)

    assert _received(_pull(drained)) == _turn_as_received()
    assert _outbox(chacha_db) == []


def test_an_exchange_drains_past_a_next_row_whose_payload_cannot_be_read(
    chacha_db: CharactersRAGDB, drained: SyncV2Service
) -> None:
    """The exchange's check of the next row reads it without decoding it, and without writing on its thread.

    It used to list the next row, which marked an unreadable one failed on
    the exchange's thread and returned nothing, so the exchange skipped its
    drain while the rows after it waited for the sweep.
    """
    _enqueue_tombstone(chacha_db, "notes.note", "unreadable-note", {"deleted_at": "2026-12-11T10:00:00+00:00"})
    with chacha_db.transaction() as conn:
        conn.execute(
            "UPDATE sync_outbox SET tombstone_payload_json = '{not json' WHERE owner_id = ? AND object_id = ?",
            (USER, "unreadable-note"),
        )
    _save_turn(chacha_db)

    assert _received(_pull(drained)) == _turn_as_received()
    assert [(row["object_id"], row["state"]) for row in _outbox(chacha_db)] == [("unreadable-note", "failed")]


# ---------------------------------------------------------------------------
# Never fails, never holds up the exchange (Q8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("read", ["peek_head", "list_pending"], ids=["the-exchanges-read", "the-drains-read"])
def test_a_drain_that_cannot_read_the_outbox_never_fails_a_pull_or_a_push(
    chacha_db: CharactersRAGDB, drained: SyncV2Service, projection_db: CharactersRAGDB, read: str
) -> None:
    _save_turn(chacha_db)

    def unreadable(*_args: Any, **_kwargs: Any) -> Any:
        raise CharactersRAGDBError("outbox unreadable")

    with _patched(projection_db.sync_outbox, read, unreadable):
        assert _received(_pull(drained)) == []
        assert _push_nothing(drained).rejected == []

    assert _outbox_ids(chacha_db) == TURN
    assert _received(_pull(drained)) == _turn_as_received()


def test_a_drainer_that_raises_never_fails_a_pull_or_a_push(
    chacha_db: CharactersRAGDB, sync_service: SyncV2Service
) -> None:
    _save_turn(chacha_db)

    def broken(_service: SyncV2Service, *, user_id: str) -> None:
        raise RuntimeError(f"drainer broken for {user_id}")

    sync_service.outbox_drainer = broken

    assert _received(_pull(sync_service)) == []
    assert _push_nothing(sync_service).rejected == []
    assert _outbox_ids(chacha_db) == TURN


def test_a_busy_fence_leaves_the_rows_pending_and_the_pull_goes_on(
    chacha_db: CharactersRAGDB, drained: SyncV2Service
) -> None:
    _save_turn(chacha_db)

    def busy(self: SyncDatabase, keys: Any, **kwargs: Any) -> Any:
        raise SyncMaterializationBusyError()

    with _patched(SyncDatabase, "materialization_transaction", busy):
        assert _received(_pull(drained)) == []

    assert _outbox_ids(chacha_db) == TURN
    assert (_outbox(chacha_db)[0]["attempts"], _outbox(chacha_db)[0]["last_error_code"]) == (1, "sync_projection_busy")
    assert _received(_pull(drained)) == _turn_as_received()


def test_a_slow_drain_never_holds_up_the_pull_and_its_rows_follow_on_a_later_pull(
    chacha_db: CharactersRAGDB,
    sync_service: SyncV2Service,
    projection_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _save_turn(chacha_db)
    sync_service.outbox_drainer = SyncOutboxRequestDrainer(projection_db, limit=200, wait_sec=0.05)
    gate = threading.Event()
    started = threading.Event()
    real_drain = outbox_drainer.drain_owner_outbox

    def slow_drain(*args: Any, **kwargs: Any) -> Any:
        started.set()
        gate.wait(timeout=60)
        return real_drain(*args, **kwargs)

    monkeypatch.setattr(outbox_drainer, "drain_owner_outbox", slow_drain)
    try:
        began = time.monotonic()
        assert _received(_pull(sync_service)) == []
        elapsed = time.monotonic() - began
        assert started.is_set()
        # The drain is still held at the gate, so the pull cannot have waited for it.
        assert not gate.is_set() and elapsed < 30
        # While that drain runs, another exchange of the owner does not start a second one.
        assert _received(_pull(sync_service)) == []
    finally:
        gate.set()

    assert _wait_until(lambda: not chacha_db.sync_outbox.has_pending(USER))
    assert _received(_pull(sync_service)) == _turn_as_received()


def test_a_drain_of_the_owner_already_running_in_this_process_is_left_to_it(
    chacha_db: CharactersRAGDB, drained: SyncV2Service
) -> None:
    _save_turn(chacha_db)
    assert try_claim_owner_drain(USER) is True
    try:
        assert _received(_pull(drained)) == []
        assert _outbox_ids(chacha_db) == TURN
    finally:
        release_owner_drain(USER)

    assert _received(_pull(drained)) == _turn_as_received()


# ---------------------------------------------------------------------------
# The factory
# ---------------------------------------------------------------------------


def test_the_factory_gives_every_service_a_drainer_bound_to_the_owners_chacha_notes(
    monkeypatch: pytest.MonkeyPatch,
    isolated_sync_storage: Path,
) -> None:
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("SYNC_V2_OUTBOX_DRAIN_BATCH", "50")
    monkeypatch.setenv("SYNC_V2_OUTBOX_DRAIN_REQUEST_WAIT_SEC", "0.5")

    service = factory.sync_v2_service_for_user("411")
    note_db = factory._chacha_notes_db_for_user("411")
    try:
        assert note_db.backend_type.value == "sqlite"
        drainer = service.outbox_drainer
        assert isinstance(drainer, SyncOutboxRequestDrainer)
        assert drainer.db is note_db
        assert (drainer.limit, drainer.wait_sec) == (50, 0.5)
        assert service.materializers["chat.message"].note_db is note_db
        assert Path(note_db.db_path_str).is_relative_to(isolated_sync_storage / "users" / "411")
    finally:
        note_db.close_all_connections()


# ---------------------------------------------------------------------------
# The app's shutdown
# ---------------------------------------------------------------------------


def test_the_drain_pool_is_registered_for_the_apps_shutdown_which_never_waits_for_a_drain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The lifespan shuts the registered executors down; a drain stuck behind the fence must not hold it up.

    A drain still queued is cancelled and its owner released, and a drain
    started after the shutdown runs on a new pool.
    """
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Utils import executor_registry

    gate = threading.Event()
    running: list[str] = []

    def stuck(_db: Any, *, owner_id: str, **_kwargs: Any) -> None:
        running.append(owner_id)
        gate.wait(timeout=60)

    monkeypatch.setattr(outbox_drainer, "drain_owner_outbox", stuck)
    drainer = SyncOutboxRequestDrainer(
        SimpleNamespace(sync_outbox=SimpleNamespace(has_pending=lambda _owner: True)), limit=1, wait_sec=0.0
    )
    owners = [f"shutdown-owner-{number}" for number in range(5)]
    try:
        assert all(drainer.start(object(), user_id=owner) for owner in owners)
        assert _wait_until(lambda: len(running) == 4)
        assert "sync_outbox_request_drains" in dict(executor_registry.snapshot_registered_executors())

        began = time.monotonic()
        executor_registry.shutdown_executor_sync("sync_outbox_request_drains", wait=True, cancel_futures=True)

        assert time.monotonic() - began < 5
        (queued,) = set(owners) - set(running)
        assert try_claim_owner_drain(queued) is True
        release_owner_drain(queued)
    finally:
        gate.set()
    assert _wait_until(lambda: all(try_claim_owner_drain(owner) and release_owner_drain(owner) is None for owner in running))

    assert drainer.start(object(), user_id="after-the-shutdown") is True
    assert _wait_until(lambda: "after-the-shutdown" in running)
    assert "sync_outbox_request_drains" in dict(executor_registry.snapshot_registered_executors())


# ---------------------------------------------------------------------------
# PostgreSQL
# ---------------------------------------------------------------------------


@pytest.mark.postgres
def test_postgres_a_pull_first_drains_and_the_outbox_rows_are_committed(
    stack: tuple[CharactersRAGDB, SyncV2Service],
) -> None:
    """The drain runs on its own thread and ChaChaNotes operation; its outbox deletes must commit."""
    chacha_db, sync_service = stack
    _save_turn(chacha_db)
    sync_service.outbox_drainer = SyncOutboxRequestDrainer(chacha_db, limit=200, wait_sec=30.0)

    assert _received(_pull(sync_service)) == _turn_as_received()

    fresh = _fresh(chacha_db)
    try:
        assert fresh.sync_outbox.has_pending(USER) is False
    finally:
        fresh.close_all_connections()
    assert _received(_pull(sync_service)) == _turn_as_received()
    assert _log(sync_service) == _published_turn()
