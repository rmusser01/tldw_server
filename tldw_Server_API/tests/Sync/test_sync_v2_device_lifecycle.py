"""Native SQLite and PostgreSQL regressions for Sync device lifecycle transitions."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseBackend, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
from tldw_Server_API.app.core.Sync.v2.models import (
    SyncDatasetCreate,
    SyncDeviceAuthorization,
    SyncDeviceAuthorizationCreate,
    SyncDeviceUpsert,
)
from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store

pytestmark = pytest.mark.integration
Backends = tuple[DatabaseBackend, DatabaseBackend]


@pytest.fixture(params=["sqlite", "postgres"])
def backends(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Backends]:
    """Use two independent connection pools against the same isolated database."""
    if request.param == "postgres":
        config = request.getfixturevalue("pg_database_config")
        pair = DatabaseBackendFactory.create_backend(config), DatabaseBackendFactory.create_backend(config)
    else:
        config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "sync.db"))
        pair = SQLiteBackend(config), SQLiteBackend(config)
    try:
        yield pair
    finally:
        for backend in pair:
            backend.get_pool().close_all()


def test_legacy_devices_survive_concurrent_upgrade_and_reopen(backends: Backends) -> None:
    """Migrate the previous table with a revocation timestamp but no status column."""
    backend, other = backends
    postgres = backend.config.backend_type == BackendType.POSTGRESQL
    timestamp = "TIMESTAMPTZ" if postgres else "TEXT"
    registered = "2026-01-01T12:00:00+00:00"
    seen = "2026-01-02T12:00:00+00:00"
    revoked = "2026-01-03T12:00:00+00:00"
    with backend.transaction() as conn:
        backend.execute(
            f"""
            CREATE TABLE sync_devices (
                device_id TEXT PRIMARY KEY, user_id TEXT NOT NULL,
                display_name TEXT NOT NULL, client_type TEXT NOT NULL, client_version TEXT,
                capabilities_json TEXT NOT NULL DEFAULT '{{}}',
                registered_at {timestamp} NOT NULL, last_seen_at {timestamp} NOT NULL,
                revoked_at {timestamp}
            )
            """,
            connection=conn,
        )
        for device, revoked_at in (("laptop", None), ("phone", revoked)):
            backend.execute(
                """
                INSERT INTO sync_devices VALUES (
                    ?, 'owner', ?, 'chatbook', '1.0', '{"offline":true}', ?, ?, ?
                )
                """,
                (device, device.title(), registered, seen, revoked_at),
                connection=conn,
            )

    start = Barrier(2, timeout=10)

    def initialize(target: DatabaseBackend) -> SyncDatabase:
        start.wait()
        return SyncDatabase(user_id="owner", backend=target)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(initialize, backends, timeout=20)

    for db in (first, second):
        devices = db.list_devices_for_user("owner", include_revoked=True)
        assert [(d.device_id, d.status, d.revoked_at) for d in devices] == [  # nosec B101
            ("laptop", "active", None),
            ("phone", "revoked", revoked),
        ]
        assert db.list_devices_for_user("owner") == devices[:1]  # nosec B101
        for device in devices:
            assert device.display_name == device.device_id.title()  # nosec B101
            assert device.capabilities == {"offline": True}  # nosec B101
            assert (device.registered_at, device.last_seen_at) == (registered, seen)  # nosec B101
        index = db.execute(
            "SELECT indexdef AS ddl FROM pg_indexes WHERE schemaname = current_schema() "
            "AND tablename = 'sync_devices' AND indexname = 'idx_sync_devices_user_status'"
            if postgres
            else "SELECT sql AS ddl FROM sqlite_master WHERE type = 'index' AND name = 'idx_sync_devices_user_status'"
        )
        assert "(user_id, status, last_seen_at)" in index.rows[0]["ddl"]  # nosec B101

    reopened = SyncDatabase(user_id="owner", backend=other)
    assert reopened.list_devices_for_user("owner", include_revoked=True) == devices  # nosec B101


def _request(authorization_id: str) -> SyncDeviceAuthorizationCreate:
    """Return a distinct authorization request for the same device."""
    return SyncDeviceAuthorizationCreate(
        authorization_id=authorization_id,
        user_id="owner",
        dataset_id="personal",
        device_id="phone",
        authorization_method="existing_device",
        idempotency_key=f"request-{authorization_id}",
    )


@pytest.fixture
def store(backends: Backends) -> SyncV2Store:
    """Enroll a pending device with one undecided request."""
    sync = SyncV2Store(SyncDatabase(user_id="owner", backend=backends[0]))
    sync.enroll_dataset(SyncDatasetCreate(dataset_id="personal", owner_user_id="owner"))
    sync.upsert_device(
        SyncDeviceUpsert(
            device_id="phone",
            user_id="owner",
            display_name="Phone",
            client_type="chatbook",
            status="pending_authorization",
        )
    )
    sync.create_device_authorization(_request("original"))
    return sync


def _approve(sync: SyncV2Store, authorization_id: str, approver: str) -> SyncDeviceAuthorization:
    """Decide an authorization with a stable retry key per approver."""
    return sync.approve_device_authorization(
        authorization_id,
        user_id="owner",
        dataset_id="personal",
        approving_device_id=approver,
        idempotency_key=f"approve-{authorization_id}-{approver}",
    )


def test_approval_replay_preserves_revocation_until_fresh_authorization(store: SyncV2Store) -> None:
    """A prior successful decision stays readable without authorizing the device twice."""
    approved = _approve(store, "original", "laptop")
    revoked = store.revoke_device(user_id="owner", device_id="phone", reason="lost")
    assert revoked.status == "revoked" and revoked.revoked_at and revoked.revoked_reason == "lost"  # nosec B101
    for approver in ("laptop", "desktop"):
        assert _approve(store, "original", approver) == approved  # nosec B101
        assert store.get_device("owner", "phone") == revoked  # nosec B101

    store.create_device_authorization(_request("fresh"))
    assert store.get_device("owner", "phone") == revoked  # nosec B101
    assert _approve(store, "fresh", "desktop").status == "approved"  # nosec B101
    active = store.get_device("owner", "phone")
    assert active and active.status == "active" and active.revoked_at is None and active.revoked_reason is None  # nosec B101
    assert _approve(store, "original", "laptop") == approved  # nosec B101
    assert store.get_device("owner", "phone") == active  # nosec B101


def test_concurrent_approvals_activate_only_once(store: SyncV2Store, backends: Backends) -> None:
    """Both callers see the winner, and only its transition touches the device."""
    other = SyncV2Store(SyncDatabase(user_id="owner", backend=backends[1]))
    start = Barrier(2, timeout=10)

    def decide(sync: SyncV2Store, approver: str) -> SyncDeviceAuthorization:
        start.wait()
        return _approve(sync, "original", approver)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(decide, (store, other), ("desktop", "laptop"), timeout=20)

    assert first == second and first.status == "approved"  # nosec B101
    device = store.get_device("owner", "phone")
    assert device and device.authorized_at == device.last_seen_at == first.approved_at  # nosec B101


def test_revocation_rejects_preexisting_pending_request(store: SyncV2Store) -> None:
    """An outstanding request cannot turn a later revocation into reauthorization."""
    revoked = store.revoke_device(user_id="owner", device_id="phone", reason="lost")
    with pytest.raises(SyncStoreError, match="rejected"):
        _approve(store, "original", "laptop")
    assert store.get_device("owner", "phone") == revoked  # nosec B101


def test_revocation_wins_race_with_pending_approval(store: SyncV2Store, backends: Backends) -> None:
    """Either commit order leaves a revoked device and an immutable decision."""
    other = SyncV2Store(SyncDatabase(user_id="owner", backend=backends[1]))
    start = Barrier(2, timeout=10)

    def decide() -> SyncDeviceAuthorization:
        start.wait()
        return _approve(other, "original", "laptop")

    with ThreadPoolExecutor(max_workers=1) as pool:
        decision = pool.submit(decide)
        start.wait()
        revoked = store.revoke_device(user_id="owner", device_id="phone", reason="lost")
        saved = store.create_device_authorization(_request("original"))
        if saved.status == "approved":
            assert decision.result(timeout=10) == saved  # nosec B101
            assert _approve(store, "original", "laptop") == saved  # nosec B101
        else:
            assert saved.status == "rejected"  # nosec B101
            with pytest.raises(SyncStoreError, match="rejected"):
                decision.result(timeout=10)
    assert store.get_device("owner", "phone") == revoked  # nosec B101
