"""Sync retries compare the instant supplied by the client with the database's native value."""

from datetime import datetime

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.errors import SyncIdempotencyConflictError
from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store
from tldw_Server_API.tests.Sync.test_sync_v2_store import _dataset, _envelope

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, tmp_path):
    if request.param == "postgres":
        config = request.getfixturevalue("pg_database_config")
        db = SyncDatabase(user_id="user-1", backend=DatabaseBackendFactory.create_backend(config))
    else:
        db = SyncDatabase(sqlite_path=tmp_path / "sync.db")
    sync = SyncV2Store(db)
    try:
        sync.enroll_dataset(_dataset())
        yield sync, request.param
    finally:
        db.backend.get_pool().close_all()


@pytest.mark.parametrize(
    ("created", "retry"),
    [
        ("2026-05-10T02:15:00.123456+02:00", "2026-05-09T19:15:00.123456-05:00"),
        (None, None),
    ],
    ids=["same-instant", "untimed"],
)
def test_native_replay_preserves_cursor_and_rejects_drift(store, created, retry):
    sync, backend = store
    original = _envelope(client_sequence=7, created_at_client=created)
    saved = sync.insert_envelope(original)
    # Older SQLite writers persisted the equivalent UTC timestamp with a Z suffix.
    if backend == "sqlite" and created:
        with sync.db.backend.transaction() as conn:
            sync.db.execute(
                "UPDATE sync_envelopes SET created_at_client = ?, client_timestamp = ? WHERE client_envelope_id = ?",
                ("2026-05-10T00:15:00.123456Z", "2026-05-10T00:15:00.123456Z", original.client_envelope_id),
                connection=conn,
            )
    raw = sync.db.execute("SELECT created_at_client FROM sync_envelopes").rows[0]["created_at_client"]
    if created is None:
        assert raw is None  # nosec B101
    else:
        assert isinstance(raw, datetime if backend == "postgres" else str)  # nosec B101

    for envelope_id in (original.client_envelope_id, "same-device-sequence"):
        replay = sync.insert_envelope(
            _envelope(client_envelope_id=envelope_id, client_sequence=7, created_at_client=retry)
        )
        assert replay.server_cursor == saved.server_cursor  # nosec B101
        assert replay.client_envelope_id == original.client_envelope_id  # nosec B101

    for changes in (
        {"created_at_client": "2026-05-10T00:15:00.123457Z"},
        {"created_at_client": retry, "payload": {"status": "different"}},
    ):
        with pytest.raises(SyncIdempotencyConflictError):
            sync.insert_envelope(_envelope(client_sequence=7, **changes))
    rows = sync.list_envelopes_after(original.dataset_id, 0, limit=10)
    assert [row.server_cursor for row in rows] == [saved.server_cursor]  # nosec B101
