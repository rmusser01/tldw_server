"""Check advisory Sync background leases across independent native database connections."""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.adapters import SyncAdapterRegistry
from tldw_Server_API.app.core.Sync.v2.models import SyncBackgroundLeaseCreate
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service
from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store
from tldw_Server_API.tests.Sync.test_sync_v2_endpoints import _client_for_service
from tldw_Server_API.tests.Sync.test_sync_v2_store import _dataset, _device

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, tmp_path: Path):
    if request.param == "postgres":
        config = request.getfixturevalue("pg_database_config")
        db = SyncDatabase(backend=DatabaseBackendFactory.create_backend(config))
    else:
        db = SyncDatabase(sqlite_path=tmp_path / "sync.db")
    try:
        sync = SyncV2Store(db)
        sync.upsert_device(_device())
        sync.enroll_dataset(_dataset(domains=["notes.note"]))
        yield sync
    finally:
        db.backend.get_pool().close_all()


def test_status_uses_the_service_clock_at_the_exact_lease_expiry(store: SyncV2Store) -> None:
    now = "2001-03-05T11:00:00.111111+02:00"
    service = SyncV2Service(store=store, adapters=SyncAdapterRegistry(), clock=lambda: now)
    scope = {"user_id": "user-1", "dataset_id": "dataset-1", "device_id": "device-1"}
    acquired = service.acquire_background_lease(**scope, lease_id="worker", ttl_seconds=1)
    assert acquired.status == "acquired"
    # Historical SQLite text can carry a non-UTC offset. PostgreSQL stores the same instant as TIMESTAMPTZ.
    with store.db.backend.transaction() as conn:
        store.db.execute(
            "UPDATE sync_background_leases SET expires_at = ? WHERE dataset_id = ? AND device_id = ?",
            ("2001-03-05T04:00:01.111111-05:00", scope["dataset_id"], scope["device_id"]),
            connection=conn,
        )
    params = {"dataset_id": scope["dataset_id"], "device_id": scope["device_id"]}
    with _client_for_service(service) as client:
        now = "2001-03-05T09:00:01.111110Z"
        before = client.get("/api/v1/sync/background-status", params=params)
        assert before.status_code == 200
        assert before.json()["server_time"] == now
        assert before.json()["lease"]["acquired"] is True
        assert before.json()["lease"]["lease_id"] == "worker"
        for now in ("2001-03-05T09:00:01.111111Z", "2001-03-05T09:00:01.111112Z"):
            expired = client.get("/api/v1/sync/background-status", params=params)
            assert expired.status_code == 200
            assert expired.json()["server_time"] == now
            assert expired.json()["lease"] is None


@pytest.mark.parametrize("expired", [False, True], ids=["cold", "expired"])
def test_one_concurrent_claim_wins_and_its_holder_can_refresh(store: SyncV2Store, expired: bool) -> None:
    db = store.db
    lease = SyncBackgroundLeaseCreate(
        dataset_id="dataset-1",
        device_id="device-1",
        lease_id="first",
        ttl_seconds=10,
        requested_at="2026-05-01T00:00:10Z",
    )
    if expired:
        store.acquire_background_lease(replace(lease, lease_id="previous", requested_at="2026-05-01T00:00:00Z"))

    start = Barrier(3)

    def claim(lease_id: str):
        start.wait(timeout=10)
        return store.acquire_background_lease(replace(lease, lease_id=lease_id))

    with ThreadPoolExecutor(max_workers=2) as workers:
        with db.backend.transaction() as gate:
            postgres = db.backend_type == BackendType.POSTGRESQL
            if postgres:
                # Readers can both see the same pre-claim state while their competing writes queue.
                db.execute("LOCK TABLE sync_background_leases IN SHARE MODE", connection=gate)
            claims = [workers.submit(claim, lease_id) for lease_id in ("first", "second")]
            start.wait(timeout=10)
            if postgres:
                deadline = time.monotonic() + 10
                while True:
                    db.execute("SELECT pg_stat_clear_snapshot()", connection=gate)
                    blocked = db.execute(
                        """SELECT count(*) AS n FROM pg_stat_activity
                           WHERE datname = current_database() AND cardinality(pg_blocking_pids(pid)) > 0""",
                        connection=gate,
                    ).rows[0]["n"]
                    if blocked == 2:
                        break
                    if time.monotonic() >= deadline:
                        pytest.fail("The two competing PostgreSQL connections did not reach the write fence")
                    time.sleep(0.01)
        results = [future.result(timeout=10) for future in claims]

    assert sorted((result.acquired, result.status) for result in results) == [
        (False, "held_by_other"),
        (True, "acquired"),
    ]
    winner = next(result for result in results if result.acquired)
    assert winner.lease_id == ("first" if results[0].acquired else "second")
    assert store.get_background_lease(lease.dataset_id, lease.device_id, now=lease.requested_at) == winner
    assert all(result.lease_id == winner.lease_id and result.expires_at == winner.expires_at for result in results)
    refreshed = store.acquire_background_lease(
        replace(lease, lease_id=winner.lease_id, requested_at="2026-05-01T00:00:19Z")
    )
    assert refreshed.acquired and refreshed.status == "refreshed"
    assert refreshed.expires_at == "2026-05-01T00:00:29+00:00"
