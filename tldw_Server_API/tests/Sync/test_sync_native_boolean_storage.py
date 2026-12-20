"""Exercise Sync policy and deletion flags through both native database drivers."""

from dataclasses import replace

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.tests.Sync.notes_organization_test_support import build_ready_notes_sync_stack
from tldw_Server_API.tests.Sync.test_sync_v2_notes_materializer import _note_envelope

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
def native_sync(request, tmp_path):
    if request.param == "postgres":
        config = request.getfixturevalue("pg_database_config")
        db = SyncDatabase(user_id="user-1", backend=DatabaseBackendFactory.create_backend(config))
    else:
        db = SyncDatabase(sqlite_path=tmp_path / "sync.db")
    try:
        notes, _, service = build_ready_notes_sync_stack(tmp_path, sync_db=db)
        try:
            device_id = "frontend-device"
            dataset_id = service.profile(user_id="user-1", device_id=device_id).active_dataset_id
            assert dataset_id is not None
            yield service, {"user_id": "user-1", "dataset_id": dataset_id, "device_id": device_id}
        finally:
            notes.close_connection()
    finally:
        db.backend.get_pool().close_all()


def test_background_policy_flags_survive_insert_and_update(native_sync):
    service, scope = native_sync
    db = service.store.db
    if db.backend_type == BackendType.SQLITE:
        # Seed the integer representation written by older SQLite clients.
        with db.backend.transaction() as connection:
            db.execute(
                """INSERT INTO sync_background_policies
                   (dataset_id, device_id, enabled, respect_metered_networks, pending_local_changes, updated_at)
                   VALUES (?, ?, 0, 1, 0, ?)""",
                (scope["dataset_id"], scope["device_id"], "2026-05-01T00:00:00Z"),
                connection=connection,
            )
        legacy = service.get_background_policy(**scope)
        assert legacy.enabled is False
        assert legacy.respect_metered_networks is True
        assert legacy.pending_local_changes is False

    for enabled, metered, pending in [(True, False, True), (False, True, False), (False, False, True)]:
        updated = service.update_background_policy(
            **scope,
            enabled=enabled,
            respect_metered_networks=metered,
            pending_local_changes=pending,
        )
        assert updated.enabled is enabled
        assert updated.respect_metered_networks is metered
        assert updated.pending_local_changes is pending
        assert service.get_background_policy(**scope) == updated


def test_push_materializes_live_and_deleted_boolean_flags(native_sync):
    service, scope = native_sync
    create = replace(_note_envelope(), dataset_id=scope["dataset_id"], device_id=scope["device_id"])
    result = service.push(**scope, envelopes=[create])
    assert [item.client_envelope_id for item in result.accepted] == [create.client_envelope_id]
    store = service.store
    state = store.get_object_state(create.dataset_id, create.domain, create.object_id)
    assert state is not None and state.deleted is False
    tombstone = replace(
        create,
        client_envelope_id="env-delete",
        client_sequence=2,
        operation="tombstone",
        base_server_cursor=state.latest_server_cursor,
        base_object_revision=state.object_revision,
        base_object_hash=state.object_hash,
        object_revision=2,
        payload={"deleted_at": "2026-05-23T18:35:00+00:00"},
        payload_hash="sha256:note-delete",
        deleted=True,
    )
    result = service.push(**scope, envelopes=[tombstone])
    assert [item.client_envelope_id for item in result.accepted] == [tombstone.client_envelope_id]
    state = store.get_object_state(create.dataset_id, create.domain, create.object_id)
    assert state is not None and state.deleted is True
    live = store.get_envelope_by_client_id(create.dataset_id, create.client_envelope_id)
    deleted = store.get_envelope_by_client_id(create.dataset_id, tombstone.client_envelope_id)
    assert live is not None and live.deleted is False
    assert deleted is not None and deleted.deleted is True
