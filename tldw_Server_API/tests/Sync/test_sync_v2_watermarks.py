"""Delivery, acknowledgment and compaction use independent database connections."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase, decode_json
from tldw_Server_API.app.core.Sync.v2.models import (
    SyncDatasetCreate,
    SyncDeviceCursor,
    SyncDeviceDomainAckCreate,
    SyncDeviceUpsert,
)
from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def stores(request, tmp_path):
    """Use two pools over the same per-test database."""

    def create():
        if request.param == "postgres":
            backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
            return SyncV2Store(SyncDatabase(backend=backend))
        return SyncV2Store(SyncDatabase(sqlite_path=tmp_path / "sync.db"))

    left, right = create(), create()
    try:
        left.enroll_dataset(
            SyncDatasetCreate(dataset_id="ds", owner_user_id="owner", domains=["notes.note", "chat.message"])
        )
        for device in ("one", "two"):
            left.upsert_device(
                SyncDeviceUpsert(
                    device_id=device,
                    user_id="owner",
                    display_name=device,
                    client_type="chatbook",
                    client_version="0.1.0",
                    capabilities={"domains": ["notes.note", "chat.message"]},
                )
            )
        yield left, right
    finally:
        left.db.backend.get_pool().close_all()
        right.db.backend.get_pool().close_all()


def _concurrent(stores, write):
    """Race first writes and keep both return values, including a stale caller's."""
    gate = Barrier(2, timeout=10)

    def run(store, sequence):
        gate.wait()
        return write(store, sequence)

    with ThreadPoolExecutor(max_workers=2) as executor:
        low, high = [executor.submit(run, store, seq) for store, seq in zip(stores, (3, 15), strict=True)]
        return low.result(timeout=20), high.result(timeout=20)


def _deliver(store, sequence, *, device="one", domain="notes.note"):
    return store.update_device_cursor(
        SyncDeviceCursor(
            dataset_id="ds",
            device_id=device,
            domain=domain,
            last_pulled_sequence=sequence,
            max_delivered_sequence=sequence,
        )
    )


def _confirm(store, sequence, *, device="one", domain="notes.note"):
    return store.upsert_device_domain_ack(
        SyncDeviceDomainAckCreate(
            dataset_id="ds",
            device_id=device,
            domain=domain,
            through_server_sequence=sequence,
            applied_at=f"2026-05-23T18:29:{sequence:02}+00:00",
            idempotency_key=f"ack-{sequence}",
        )
    )


def test_delivery_and_confirmations_preserve_the_winning_progress(stores):
    left, right = stores
    low, high = _concurrent(stores, _deliver)
    assert low.last_pulled_sequence in {3, 15}
    assert high.last_pulled_sequence == 15
    stale = _deliver(right, 3)
    assert (stale.last_pulled_sequence, stale.max_delivered_sequence) == (15, 15)
    earlier, later = _concurrent(stores, _confirm)
    assert earlier.through_server_sequence in {3, 15}
    assert later.through_server_sequence == 15
    replay = _confirm(left, 3)
    assert (replay.through_server_sequence, replay.applied_at, replay.idempotency_key) == (
        15,
        later.applied_at,
        "ack-15",
    )
    for scope in ({"device": "two"}, {"domain": "chat.message"}):
        assert _deliver(left, 2, **scope).max_delivered_sequence == 2
        assert _confirm(right, 2, **scope).through_server_sequence == 2
    assert right.get_device_cursor("ds", "one", "notes.note").last_pulled_sequence == 15
    assert left.get_device_domain_ack("ds", "one", "notes.note").through_server_sequence == 15


def _compact(store, sequence, *, adapter=1):
    return store.db.record_domain_compaction(
        "ds",
        "notes.note",
        through_server_sequence=sequence,
        state={"through_server_sequence": sequence, "candidate_count": sequence + 1},
        adapter_version=adapter,
    )


def _checkpoint(store):
    row = store.db.execute(
        "SELECT * FROM sync_domain_state WHERE dataset_id = ? AND domain = ?", ("ds", "notes.note")
    ).rows[0]
    return (
        row["last_compacted_sequence"],
        row["adapter_version"],
        decode_json(row["state_json"], default={}),
        row["updated_at"],
    )


def test_delayed_compaction_cannot_relabel_newer_state(stores):
    early, late = stores
    assert _compact(early, 3) == 3
    assert _compact(late, 15, adapter=2) == 15
    winner = _checkpoint(late)
    assert winner[:3] == (15, 2, {"through_server_sequence": 15, "candidate_count": 16})
    assert _compact(early, 3) == 15
    assert _checkpoint(early) == winner
    assert _compact(early, 15, adapter=2) == 15
    assert _checkpoint(early) == winner


def test_concurrent_compactions_publish_one_coherent_checkpoint(stores):
    low, high = _concurrent(stores, _compact)
    assert low in {3, 15}
    assert high == 15
    assert _checkpoint(stores[0])[:3] == (15, 1, {"through_server_sequence": 15, "candidate_count": 16})
    assert stores[1].get_domain_compaction_sequence("ds", "chat.message") == 0
