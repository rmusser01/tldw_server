"""Insert-only server captures preserve journal and product ownership boundaries."""

from dataclasses import replace

import pytest

from tldw_Server_API.app.core.DB_Management import Sync_DB
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Sync.v2.errors import SyncMaterializationContractError, SyncNoteAlreadyExistsError
from tldw_Server_API.app.core.Sync.v2.materializers.notes import NotesMaterializer
from tldw_Server_API.app.core.Sync.v2.models import is_server_note_create
from tldw_Server_API.app.core.Sync.v2.mutation_group_validation import mutation_group_plan_hash
from tldw_Server_API.tests.Sync import test_sync_v2_store as stores

sync_store = stores.sync_store


def _create(**kwargs):
    return stores._envelope(
        device_id="server-origin",
        routing_metadata={
            "origin": "server",
            "source": "server_api",
            "server_device_id": "server-origin",
            "server_owner_user_id": "user-1",
            "notes_create_only": True,
        },
        payload={"title": "Initial", "content": "First version"},
        object_revision=1,
        **kwargs,
    )


@pytest.mark.parametrize("operation", ["upsert", "tombstone"])
def test_new_create_is_refused_even_when_it_has_the_exact_accepted_head(sync_store, operation):
    sync_store.enroll_dataset(stores._dataset())
    original = _create(operation=operation, deleted=operation == "tombstone")
    stored = sync_store.insert_envelope(original)
    assert sync_store.insert_envelope(original) == stored
    competing = replace(
        _create(), client_envelope_id="env-2", base_server_cursor=stored.server_cursor,
        base_object_revision=1, base_object_hash=stored.payload_hash, object_revision=2,
    )
    with pytest.raises(SyncNoteAlreadyExistsError):
        sync_store.insert_envelope(competing)
    assert sync_store.get_current_head("dataset-1", "notes.note", "note-1") == stored


@pytest.mark.parametrize("existing_group", [False, True])
def test_group_refuses_existing_or_earlier_planned_note_and_rolls_back_siblings(sync_store, existing_group):
    sync_store.enroll_dataset(stores._dataset())
    original = _create()
    if existing_group:
        original = replace(original, mutation_group_id="original", mutation_step=0, mutation_step_count=1,
                           mutation_plan_hash="0" * 64)
        original = replace(original, mutation_plan_hash=mutation_group_plan_hash([original]))
        committed = sync_store.insert_envelopes_atomic([original])
        assert sync_store.insert_envelopes_atomic([original]) == committed
    else:
        committed = []
    first = replace(_create(), client_envelope_id="sibling", object_id="sibling" if existing_group else "note-1")
    second = replace(_create(), client_envelope_id="duplicate")
    plan = [
        replace(item, mutation_group_id="competing", mutation_step=index, mutation_step_count=2,
                mutation_plan_hash="0" * 64)
        for index, item in enumerate([first, second])
    ]
    plan_hash = mutation_group_plan_hash(plan)
    with pytest.raises(SyncNoteAlreadyExistsError):
        sync_store.insert_envelopes_atomic([replace(item, mutation_plan_hash=plan_hash) for item in plan])
    assert sync_store.list_envelopes_after("dataset-1", 0) == committed


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=[pytest.mark.postgres, pytest.mark.integration])])
def product_db(request, tmp_path):
    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if request.param == "postgres" else None
    )
    try:
        db = CharactersRAGDB(
            ":memory:" if backend else tmp_path / "product.db", client_id="device-label",
            owner_user_id="user-1", backend=backend,
        )
        try:
            yield db
        finally:
            db.close_all_connections()
    finally:
        if backend is not None:
            backend.get_pool().close_all()


def test_projection_checks_canonical_product_owner_and_recovers_its_own_product_commit(sync_store, product_db):
    sync_store.enroll_dataset(stores._dataset())
    stored = sync_store.insert_envelope(_create())
    materializer = NotesMaterializer(product_db)
    materializer.project_product(stored, object_revision=1, conn=None)
    saved = product_db.get_note_by_id("note-1")
    # Product committed immediately before the independent Sync checkpoint was lost.
    assert materializer.apply(stored, store=sync_store).status == "applied"
    assert product_db.get_note_by_id("note-1") == saved

    late = sync_store.insert_envelope(_create(client_envelope_id="env-late", object_id="late"))
    product_db.add_note(note_id="late", title="Local", content="Local wins")
    result = materializer.apply(late, store=sync_store)
    assert (result.status, result.error_code) == ("conflict", "notes_note_already_exists")
    assert product_db.get_note_by_id("late")["content"] == "Local wins"


def test_projection_refuses_a_create_for_another_owner_without_changing_ordinary_updates(sync_store, product_db):
    sync_store.enroll_dataset(stores._dataset(owner_user_id="another-owner"))
    envelope = _create()
    stored = sync_store.insert_envelope(replace(
        envelope, routing_metadata={**envelope.routing_metadata, "server_owner_user_id": "another-owner"},
    ))
    product_db.add_note(note_id=stored.object_id, title="Keep", content="Original")
    original = product_db.get_note_by_id(stored.object_id)
    materializer = NotesMaterializer(product_db)
    with pytest.raises(SyncMaterializationContractError):
        materializer.project_product(stored, object_revision=1, conn=None)
    assert product_db.get_note_by_id(stored.object_id) == original

    own_dataset = sync_store.enroll_dataset(stores._dataset(dataset_id="product-dataset"))
    device_event = sync_store.insert_envelope(replace(envelope, dataset_id=own_dataset.dataset_id, device_id="registered-device"))
    legacy_event = replace(device_event, device_id="server-origin", routing_metadata={})
    for revision, event in enumerate((device_event, legacy_event), start=2):
        materializer.project_product(event, object_revision=revision, conn=None)
        note = product_db.get_note_by_id(event.object_id)
        assert (note["version"], note["content"]) == (revision, event.payload["content"])


def test_identical_local_insert_at_same_instant_has_no_projection_receipt(sync_store, product_db, monkeypatch):
    monkeypatch.setattr(Sync_DB, "utcnow_iso", lambda: "2026-12-10T18:00:01.123000+00:00")
    sync_store.enroll_dataset(stores._dataset())
    stored = sync_store.insert_envelope(_create())
    monkeypatch.setattr(product_db.ctx, "utc_now_iso", lambda: "2026-12-10T18:00:01.123Z")
    product_db.add_note(note_id=stored.object_id, **stored.payload)
    materializer = NotesMaterializer(product_db)
    assert materializer.apply(stored, store=sync_store).error_code == "notes_note_already_exists"
    # The competing insert rolls back the claim; another repair cannot adopt the row.
    assert materializer.apply(stored, store=sync_store).error_code == "notes_note_already_exists"


@pytest.mark.parametrize(
    "override",
    [
        {"device_id": "registered-device"}, {"operation": "tombstone"}, {"domain": "chat.message"},
        {"origin": "device"}, {"server_device_id": "other"}, {"server_owner_user_id": "other"},
        {"notes_create_only": 1}, {"notes_create_only": False}, {"source": "notes-ingestion"},
    ],
)
def test_only_owner_bound_server_note_upserts_select_insert_only(override):
    envelope = _create()
    assert is_server_note_create(envelope, "user-1")
    if next(iter(override)) in {"device_id", "domain", "operation"}:
        envelope = replace(envelope, **override)
    else:
        envelope = replace(envelope, routing_metadata={**envelope.routing_metadata, **override})
    assert not is_server_note_create(envelope, "user-1")
