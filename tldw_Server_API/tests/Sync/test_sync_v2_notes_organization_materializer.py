from __future__ import annotations

import json
from contextlib import closing
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import cast

import pytest

from tldw_Server_API.app.core.DB_Management.chacha.keyword_publication import require_keyword_publication
from tldw_Server_API.app.core.DB_Management.chacha.organization_sync_store import (
    NotesOrganizationSyncStore,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.adapters import StaticSyncAdapter, SyncAdapterRegistry
from tldw_Server_API.app.core.Sync.v2.errors import SyncHeadConflictError, SyncStoreError
from tldw_Server_API.app.core.Sync.v2.materializers.guarded_product_mutation import (
    GuardedProductMutation,
)
from tldw_Server_API.app.core.Sync.v2.materializers.notes_organization import (
    NotesOrganizationMaterializer,
)
from tldw_Server_API.app.core.Sync.v2.models import (
    NOTES_ORGANIZATION_DOMAINS,
    SyncDatasetCreate,
    SyncDeviceUpsert,
    SyncDomain,
    SyncEnvelope,
    SyncEnvelopeCreate,
)
from tldw_Server_API.app.core.Sync.v2.notes_organization import organization_link_id
from tldw_Server_API.app.core.Sync.v2.security import (
    server_trusted_encryption_status_from_config,
)
from tldw_Server_API.app.core.Sync.v2.server_origin import canonical_payload_hash
from tldw_Server_API.app.core.Sync.v2.server_origin_batch import (
    ServerOriginMutationStep,
    SyncServerOriginBatchMaterializationError,
    capture_server_origin_mutation_batch,
)
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service, SyncV2Settings
from tldw_Server_API.app.core.Sync.v2.store import SyncV2Store
from tldw_Server_API.tests.Sync.notes_organization_test_support import build_ready_notes_sync_stack

pytestmark = pytest.mark.unit

KEYWORD_ID = "11111111-1111-4111-8111-111111111111"
COLLECTION_ID = "22222222-2222-4222-8222-222222222222"
PARENT_COLLECTION_ID = "33333333-3333-4333-8333-333333333333"
FOLDER_ID = "44444444-4444-4444-8444-444444444444"
PARENT_FOLDER_ID = "55555555-5555-4555-8555-555555555555"
NOTE_ID = "66666666-6666-4666-8666-666666666666"


def _ready_encryption():
    return server_trusted_encryption_status_from_config(
        mode="managed_storage",
        server_trusted_enabled=True,
        auth_mode="multi_user",
    )


@pytest.fixture()
def note_db(tmp_path: Path) -> CharactersRAGDB:
    db = CharactersRAGDB(str(tmp_path / "notes.sqlite"), client_id="owner-1")
    yield db
    db.close_connection()


@pytest.fixture()
def sync_store(tmp_path: Path) -> SyncV2Store:
    store = SyncV2Store(SyncDatabase(sqlite_path=tmp_path / "sync.sqlite"))
    store.enroll_dataset(
        SyncDatasetCreate(
            dataset_id="dataset-1",
            owner_user_id="owner-1",
            domains=["notes.note", "chat.conversation"],
        )
    )
    # Task 7 owns public organization enrollment. Task 6 exercises already-enrolled
    # materializers by installing the accepted dataset contract directly.
    store.db.execute(
        "UPDATE sync_datasets SET domain_set_json = ?, metadata_json = ? "
        "WHERE dataset_id = ?",
        (
            json.dumps(["notes.note", "chat.conversation", *NOTES_ORGANIZATION_DOMAINS]),
            json.dumps({"notes_organization_v1": {"state": "ready"}}),
            "dataset-1",
        ),
    )
    return store


def _folder_link_service(
    sync_store: SyncV2Store,
    note_db: CharactersRAGDB,
) -> SyncV2Service:
    return SyncV2Service(
        store=sync_store,
        adapters=SyncAdapterRegistry(
            [
                StaticSyncAdapter(
                    domain="notes.folder_link",
                    supported_adapter_versions={1},
                )
            ]
        ),
        materializers={
            "notes.folder_link": NotesOrganizationMaterializer(
                note_db,
                "notes.folder_link",
            )
        },
        settings=SyncV2Settings(
            supported_domains=["notes.folder_link"],
            operations={"notes.folder_link": ["upsert", "tombstone"]},
            server_trusted_encryption=_ready_encryption(),
        ),
    )


def test_server_origin_group_materializes_same_object_steps_against_real_cursors(
    sync_store: SyncV2Store,
    note_db: CharactersRAGDB,
) -> None:
    sync_store.db.execute(
        "UPDATE sync_datasets SET metadata_json = ? WHERE dataset_id = ?",
        (
            json.dumps(
                {
                    "default_personal": True,
                    "client_family": "chatbook",
                    "notes_organization_v1": {"state": "ready"},
                }
            ),
            "dataset-1",
        ),
    )
    service = SyncV2Service(
        store=sync_store,
        adapters=SyncAdapterRegistry(
            [StaticSyncAdapter(domain="notes.keyword", supported_adapter_versions={1})]
        ),
        materializers={
            "notes.keyword": NotesOrganizationMaterializer(note_db, "notes.keyword")
        },
        settings=SyncV2Settings(server_trusted_encryption=_ready_encryption()),
    )

    result = capture_server_origin_mutation_batch(
        service=service,
        user_id="owner-1",
        source="notes_api",
        idempotency_key="same-keyword-twice",
        steps=[
            ServerOriginMutationStep(
                domain="notes.keyword",
                operation="upsert",
                object_id=KEYWORD_ID,
                payload={"keyword": "First"},
            ),
            ServerOriginMutationStep(
                domain="notes.keyword",
                operation="upsert",
                object_id=KEYWORD_ID,
                payload={"keyword": "Renamed"},
            ),
        ],
    )

    assert result.fully_applied is True
    assert [envelope.apply_status for envelope in result.envelopes] == [
        "applied",
        "applied",
    ]
    assert result.envelopes[1].base_server_cursor == 0
    state = sync_store.get_object_state("dataset-1", "notes.keyword", KEYWORD_ID)
    assert state is not None
    assert state.latest_server_cursor == result.envelopes[1].server_cursor


def _payload(domain: SyncDomain) -> dict[str, object]:
    return {
        "notes.keyword": {"keyword": "Research"},
        "notes.keyword_link": {
            "subject_type": "note",
            "subject_id": NOTE_ID,
            "keyword_sync_id": KEYWORD_ID,
        },
        "notes.keyword_collection": {
            "name": "Projects",
            "parent_sync_id": PARENT_COLLECTION_ID,
        },
        "notes.keyword_collection_link": {
            "collection_sync_id": COLLECTION_ID,
            "keyword_sync_id": KEYWORD_ID,
        },
        "notes.folder": {"name": "Work", "parent_sync_id": PARENT_FOLDER_ID},
        "notes.folder_link": {"note_id": NOTE_ID, "folder_sync_id": FOLDER_ID},
    }[domain]


def _object_id(domain: SyncDomain, payload: dict[str, object]) -> str:
    if domain == "notes.keyword":
        return KEYWORD_ID
    if domain == "notes.keyword_collection":
        return COLLECTION_ID
    if domain == "notes.folder":
        return FOLDER_ID
    if domain == "notes.keyword_link":
        members = [payload["subject_type"], payload["subject_id"], payload["keyword_sync_id"]]
    elif domain == "notes.keyword_collection_link":
        members = [payload["collection_sync_id"], payload["keyword_sync_id"]]
    else:
        members = [payload["note_id"], payload["folder_sync_id"]]
    return organization_link_id(domain, [cast(str, member) for member in members])


def _stored_envelope(
    store: SyncV2Store,
    domain: SyncDomain,
    *,
    operation: str = "upsert",
    payload: dict[str, object] | None = None,
    object_id: str | None = None,
    revision: int = 1,
    base: SyncEnvelope | None = None,
    restore: bool = False,
    suffix: str | None = None,
    routing_metadata: dict[str, object] | None = None,
) -> SyncEnvelope:
    normalized = _payload(domain) if payload is None else payload
    identity = object_id or _object_id(domain, normalized)
    tag = suffix or f"{operation}-{revision}"
    payload_hash, payload_size = canonical_payload_hash(normalized)
    return store.insert_envelope(
        SyncEnvelopeCreate(
            dataset_id="dataset-1",
            client_envelope_id=f"env-{domain}-{tag}",
            domain=domain,
            operation=operation,
            object_id=identity,
            object_revision=revision,
            base_server_cursor=base.server_cursor if base else None,
            base_object_revision=base.object_revision if base else None,
            base_object_hash=base.payload_hash if base else None,
            payload=normalized,
            payload_hash=payload_hash,
            payload_size_bytes=payload_size,
            routing_metadata={"restore_intent": True} if restore else (routing_metadata or {}),
            status="accepted",
        )
    )


def _folder_link_push_envelope(
    *,
    device_id: str,
    client_envelope_id: str,
) -> SyncEnvelopeCreate:
    return SyncEnvelopeCreate(
        dataset_id="dataset-1",
        client_envelope_id=client_envelope_id,
        domain="notes.folder_link",
        operation="upsert",
        object_id=organization_link_id(
            "notes.folder_link",
            [NOTE_ID, FOLDER_ID],
        ),
        device_id=device_id,
        object_revision=1,
        payload={"note_id": NOTE_ID, "folder_sync_id": FOLDER_ID},
        payload_hash=f"sha256:{client_envelope_id}",
        routing_metadata={
            "origin": "server",
            "server_device_id": "server-origin",
            "server_owner_user_id": "owner-1",
            "notes_folder_origin_provenance": {
                "operation": "source_upsert",
                "source_id": 71,
            },
        },
    )


def _seed_dependencies(note_db: CharactersRAGDB, domain: SyncDomain) -> None:
    projection = NotesOrganizationSyncStore(note_db)
    if domain in {"notes.keyword_link", "notes.folder_link"}:
        note_db.add_note("Linked note", "Body", note_id=NOTE_ID)
    if domain in {"notes.keyword_link", "notes.keyword_collection_link"}:
        projection.apply_resource(
            domain="notes.keyword",
            object_id=KEYWORD_ID,
            operation="upsert",
            payload={"keyword": "Dependency"},
        )
    if domain in {"notes.keyword_collection", "notes.keyword_collection_link"}:
        projection.apply_resource(
            domain="notes.keyword_collection",
            object_id=PARENT_COLLECTION_ID,
            operation="upsert",
            payload={"name": "Root", "parent_sync_id": None},
        )
    if domain == "notes.keyword_collection_link":
        projection.apply_resource(
            domain="notes.keyword_collection",
            object_id=COLLECTION_ID,
            operation="upsert",
            payload={"name": "Projects", "parent_sync_id": PARENT_COLLECTION_ID},
        )
    if domain in {"notes.folder", "notes.folder_link"}:
        projection.apply_resource(
            domain="notes.folder",
            object_id=PARENT_FOLDER_ID,
            operation="upsert",
            payload={"name": "Root", "parent_sync_id": None},
        )
    if domain == "notes.folder_link":
        projection.apply_resource(
            domain="notes.folder",
            object_id=FOLDER_ID,
            operation="upsert",
            payload={"name": "Work", "parent_sync_id": PARENT_FOLDER_ID},
        )


def _projection_count(note_db: CharactersRAGDB, domain: SyncDomain) -> int:
    sql = {
        "notes.keyword": "SELECT COUNT(*) AS count FROM keywords WHERE sync_id = ?",
        "notes.keyword_link": (
            "SELECT COUNT(*) AS count FROM note_keywords l "
            "JOIN keywords k ON k.id = l.keyword_id WHERE l.note_id = ? AND k.sync_id = ?"
        ),
        "notes.keyword_collection": (
            "SELECT COUNT(*) AS count FROM keyword_collections WHERE sync_id = ?"
        ),
        "notes.keyword_collection_link": (
            "SELECT COUNT(*) AS count FROM collection_keywords l "
            "JOIN keyword_collections c ON c.id = l.collection_id "
            "JOIN keywords k ON k.id = l.keyword_id "
            "WHERE c.sync_id = ? AND k.sync_id = ?"
        ),
        "notes.folder": "SELECT COUNT(*) AS count FROM note_folders WHERE sync_id = ?",
        "notes.folder_link": (
            "SELECT COUNT(*) AS count FROM note_folder_memberships l "
            "JOIN note_folders f ON f.id = l.folder_id WHERE l.note_id = ? AND f.sync_id = ?"
        ),
    }[domain]
    params = {
        "notes.keyword": (KEYWORD_ID,),
        "notes.keyword_link": (NOTE_ID, KEYWORD_ID),
        "notes.keyword_collection": (COLLECTION_ID,),
        "notes.keyword_collection_link": (COLLECTION_ID, KEYWORD_ID),
        "notes.folder": (FOLDER_ID,),
        "notes.folder_link": (NOTE_ID, FOLDER_ID),
    }[domain]
    with note_db.transaction() as conn:
        return int(conn.execute(sql, params).fetchone()["count"])


def _keyword_product_rows(note_db: CharactersRAGDB) -> tuple:
    with note_db.transaction() as conn:
        return tuple(
            [dict(row) for row in conn.execute(query).fetchall()]
            for query in (
                "SELECT * FROM keywords ORDER BY id",
                "SELECT * FROM note_keywords ORDER BY note_id, keyword_id",
                "SELECT * FROM collection_keywords ORDER BY collection_id, keyword_id",
            )
        )


def _merge_dependency(note_db: CharactersRAGDB, name: str) -> dict:
    source = note_db.get_keyword_by_text(name)
    assert source is not None and source["sync_id"] == KEYWORD_ID
    survivor_id = note_db.add_keyword("Survivor")
    survivor = note_db.get_keyword_by_id(survivor_id)
    assert survivor is not None
    note_db.merge_keywords(
        source_keyword_id=source["id"],
        target_keyword_id=survivor_id,
        expected_source_version=source["version"],
    )
    return survivor


@pytest.fixture(params=["notes.keyword", "notes.keyword_link"])
def applied_guarded_keyword(request, tmp_path):
    note_db, sync_store, service = build_ready_notes_sync_stack(tmp_path)
    try:
        domain = request.param
        if domain == "notes.keyword_link":
            dependencies = capture_server_origin_mutation_batch(
                service=service,
                user_id=note_db.client_id,
                source="notes_api",
                idempotency_key="replay-dependencies",
                steps=[
                    ServerOriginMutationStep(
                        domain="notes.note", operation="upsert", object_id=NOTE_ID,
                        payload={"title": "Linked note", "content": "Body"},
                    ),
                    ServerOriginMutationStep(
                        domain="notes.keyword", operation="upsert", object_id=KEYWORD_ID,
                        payload={"keyword": "Dependency"},
                    ),
                ],
            )
            assert dependencies.fully_applied
        payload = _payload(domain)
        object_id = _object_id(domain, payload)
        step = ServerOriginMutationStep(domain=domain, operation="upsert", object_id=object_id, payload=payload)
        callbacks = []

        def before(conn):
            require_keyword_publication(note_db, conn)
            callbacks.append("before")

        def after(conn, identity):
            require_keyword_publication(note_db, conn)
            assert identity == object_id
            callbacks.append("after")

        guard = GuardedProductMutation(domain, object_id, before, after if domain == "notes.keyword_link" else None)

        def capture():
            return capture_server_origin_mutation_batch(
                service=service,
                user_id=note_db.client_id,
                source="notes_graph_suggestion",
                idempotency_key="applied-guard-replay",
                steps=[step],
                guarded_mutation=guard,
            )

        first = capture()
        assert first.fully_applied
        assert first.envelopes[0].apply_status == "applied"
        callbacks.clear()
        yield note_db, sync_store, capture, first.envelopes[0], callbacks
    finally:
        note_db.close_connection()


def test_guarded_applied_replay_reports_merge_without_durable_conflict(applied_guarded_keyword) -> None:
    note_db, store, replay, original, callbacks = applied_guarded_keyword
    _merge_dependency(note_db, "Research" if original.domain == "notes.keyword" else "Dependency")
    before_product = _keyword_product_rows(note_db)
    before_state = store.get_object_state(original.dataset_id, original.domain, original.object_id)

    with pytest.raises(SyncServerOriginBatchMaterializationError) as refused:
        replay()

    assert refused.value.retryable is False
    assert (
        store.get_envelope_by_server_cursor(original.server_cursor),
        store.get_object_state(original.dataset_id, original.domain, original.object_id),
        store.list_conflicts(original.dataset_id, status="unresolved"),
    ) == (original, before_state, [])
    assert refused.value.result.envelopes == (original,)
    assert _keyword_product_rows(note_db) == before_product
    assert callbacks == []


def test_guarded_applied_replay_busy_is_retryable_without_unapplying(applied_guarded_keyword) -> None:
    note_db, store, replay, original, callbacks = applied_guarded_keyword
    before_product = _keyword_product_rows(note_db)
    before_state = store.get_object_state(original.dataset_id, original.domain, original.object_id)
    note_db.get_connection().execute("PRAGMA busy_timeout = 20")

    with closing(note_db.backend.connect()) as blocker:
        blocker.execute("BEGIN IMMEDIATE")
        with pytest.raises(SyncServerOriginBatchMaterializationError) as refused:
            replay()
        assert refused.value.retryable is True
        assert store.get_envelope_by_server_cursor(original.server_cursor) == original
        assert store.get_object_state(original.dataset_id, original.domain, original.object_id) == before_state
        assert store.list_conflicts(original.dataset_id, status="unresolved") == []
        assert refused.value.result.envelopes == (original,)
        assert callbacks == []

    completed = replay()
    assert completed.fully_applied
    assert completed.envelopes == (original,)
    assert store.get_object_state(original.dataset_id, original.domain, original.object_id) == before_state
    assert _keyword_product_rows(note_db) == before_product
    assert callbacks == (["before", "after"] if original.domain == "notes.keyword_link" else ["before"])


def test_guarded_applied_replay_does_not_rewrite_local_product_changes(applied_guarded_keyword) -> None:
    note_db, store, replay, original, callbacks = applied_guarded_keyword
    if original.domain == "notes.keyword":
        keyword = note_db.get_keyword_by_text("Research")
        note_db.keyword_store.rename_keyword(keyword["id"], "Locally renamed", keyword["version"])
    else:
        keyword = note_db.get_keyword_by_text("Dependency")
        assert note_db.unlink_note_from_keyword(NOTE_ID, keyword["id"])
    before_product = _keyword_product_rows(note_db)
    before_state = store.get_object_state(original.dataset_id, original.domain, original.object_id)

    with pytest.raises(SyncServerOriginBatchMaterializationError):
        replay()

    assert callbacks == ["before"]
    assert _keyword_product_rows(note_db) == before_product
    assert store.get_envelope_by_server_cursor(original.server_cursor) == original
    assert store.get_object_state(original.dataset_id, original.domain, original.object_id) == before_state
    assert store.list_conflicts(original.dataset_id, status="unresolved") == []


def _assert_merged_conflict(sync_store, materializer, envelope) -> None:
    before_state = sync_store.get_object_state(envelope.dataset_id, envelope.domain, envelope.object_id)
    assert before_state is not None
    assert before_state.latest_server_cursor == envelope.base_server_cursor
    before_rows = _keyword_product_rows(materializer.note_db)
    assert sync_store.get_envelope_by_server_cursor(envelope.server_cursor) == envelope

    with sync_store.materialization_guard([envelope]) as guarded_store:
        result = materializer.apply(envelope, store=guarded_store)

    assert result.status == "conflict"
    assert result.conflict_type == "whole_object_conflict"
    assert result.metadata == {"reason": "keyword_merged"}
    assert result.message == "Keyword identity was merged"
    assert sync_store.get_envelope_by_server_cursor(envelope.server_cursor) == replace(
        envelope,
        apply_status="conflict",
        apply_error_code="whole_object_conflict",
        apply_error_message="Keyword identity was merged",
    )
    assert sync_store.get_object_state(envelope.dataset_id, envelope.domain, envelope.object_id) == before_state
    assert _keyword_product_rows(materializer.note_db) == before_rows


@pytest.mark.parametrize("restore", [False, True], ids=["upsert", "restore"])
def test_accepted_keyword_upsert_cannot_revive_merged_source(note_db, sync_store, restore) -> None:
    materializer = NotesOrganizationMaterializer(note_db, "notes.keyword")
    created = _stored_envelope(sync_store, "notes.keyword")
    assert materializer.apply(created, store=sync_store).status == "applied"
    if restore:
        survivor = _merge_dependency(note_db, "Research")
        base = _stored_envelope(
            sync_store, "notes.keyword", operation="tombstone", payload={}, revision=2, base=created,
        )
        assert materializer.apply(base, store=sync_store).status == "applied"
    else:
        base = created
    accepted = _stored_envelope(
        sync_store, "notes.keyword", payload={"keyword": "Updated"},
        revision=base.object_revision + 1, base=base, restore=restore,
    )
    if not restore:
        survivor = _merge_dependency(note_db, "Research")
    source = next(row for row in _keyword_product_rows(note_db)[0] if row["sync_id"] == KEYWORD_ID)
    assert source["deleted"] and source["merged_into_sync_id"] == survivor["sync_id"]

    _assert_merged_conflict(sync_store, materializer, accepted)


@pytest.mark.parametrize("domain", ["notes.keyword_link", "notes.keyword_collection_link"])
def test_accepted_merged_keyword_upsert_conflicts_without_retargeting(note_db, sync_store, domain) -> None:
    _seed_dependencies(note_db, domain)
    materializer = NotesOrganizationMaterializer(note_db, domain)
    created = _stored_envelope(sync_store, domain)
    assert materializer.apply(created, store=sync_store).status == "applied"
    accepted = _stored_envelope(sync_store, domain, revision=2, base=created)
    _merge_dependency(note_db, "Dependency")

    _assert_merged_conflict(sync_store, materializer, accepted)
    assert _projection_count(note_db, domain) == 0


@pytest.mark.parametrize("domain", ["notes.keyword_link", "notes.keyword_collection_link"])
def test_accepted_source_link_removal_does_not_remove_survivor_link(note_db, sync_store, domain) -> None:
    _seed_dependencies(note_db, domain)
    materializer = NotesOrganizationMaterializer(note_db, domain)
    created = _stored_envelope(sync_store, domain)
    assert materializer.apply(created, store=sync_store).status == "applied"
    accepted = _stored_envelope(sync_store, domain, operation="tombstone", revision=2, base=created)
    survivor = _merge_dependency(note_db, "Dependency")
    before_rows = _keyword_product_rows(note_db)
    links = before_rows[1] if domain == "notes.keyword_link" else before_rows[2]
    assert [row["keyword_id"] for row in links] == [survivor["id"]]

    with sync_store.materialization_guard([accepted]) as guarded_store:
        assert materializer.apply(accepted, store=guarded_store).status == "applied"

    assert _keyword_product_rows(note_db) == before_rows
    stored = sync_store.get_envelope_by_server_cursor(accepted.server_cursor)
    assert replace(stored, apply_status="pending", applied_at=None) == accepted
    assert stored.apply_status == "applied"
    state = sync_store.get_object_state(accepted.dataset_id, domain, accepted.object_id)
    assert (state.object_revision, state.object_hash, state.latest_server_cursor, state.deleted) == (
        accepted.object_revision, accepted.payload_hash, accepted.server_cursor, True,
    )


def test_exact_applied_keyword_replay_after_merge_does_not_enter_product(note_db, sync_store) -> None:
    materializer = NotesOrganizationMaterializer(note_db, "notes.keyword")
    created = _stored_envelope(sync_store, "notes.keyword")
    assert materializer.apply(created, store=sync_store).status == "applied"
    _merge_dependency(note_db, "Research")
    before_rows = _keyword_product_rows(note_db)
    before_state = sync_store.get_object_state(created.dataset_id, created.domain, created.object_id)

    with sync_store.materialization_guard([created]) as guarded_store:
        assert materializer.apply(created, store=guarded_store).status == "applied"

    assert _keyword_product_rows(note_db) == before_rows
    assert sync_store.get_object_state(created.dataset_id, created.domain, created.object_id) == before_state
    assert sync_store.get_envelope_by_server_cursor(created.server_cursor).apply_status == "applied"


@pytest.mark.parametrize("stale_read", [False, True], ids=["fresh", "pre-lock-snapshot"])
def test_unguarded_repair_preserves_applied_keyword_after_newer_checkpoint(
    note_db, sync_store, monkeypatch, stale_read,
) -> None:
    domain = "notes.keyword"
    materializer = NotesOrganizationMaterializer(note_db, domain)
    service = SyncV2Service(
        store=sync_store,
        adapters=SyncAdapterRegistry([StaticSyncAdapter(domain=domain, supported_adapter_versions={1})]),
        materializers={domain: materializer},
        settings=SyncV2Settings(server_trusted_encryption=_ready_encryption()),
    )
    original = _stored_envelope(sync_store, domain)
    assert service._materialize_envelope(original).status == "applied"
    latest = _stored_envelope(sync_store, domain, revision=2, base=original, payload={"keyword": "Renamed"})
    assert service._materialize_envelope(latest).status == "applied"
    applied = sync_store.list_envelopes_after(original.dataset_id, 0, domains=[domain])
    before_product = _keyword_product_rows(note_db)
    before_state = sync_store.get_object_state(original.dataset_id, domain, original.object_id)
    assert before_state.latest_server_cursor == latest.server_cursor

    if stale_read:
        read_envelopes = sync_store.list_accepted_envelopes_for_replay

        def read_before_other_projection(*args, **kwargs):
            page = read_envelopes(*args, **kwargs)
            return [original if item.server_cursor == original.server_cursor else item for item in page]

        monkeypatch.setattr(sync_store, "list_accepted_envelopes_for_replay", read_before_other_projection)

    result = service.repair(user_id=note_db.client_id, dataset_id=original.dataset_id, domains=[domain], failed_only=False)

    assert (result.attempted_count, result.applied_count, result.conflict_count, result.failed_count) == (2, 2, 0, 0)
    assert sync_store.list_envelopes_after(original.dataset_id, 0, domains=[domain]) == applied
    assert sync_store.get_object_state(original.dataset_id, domain, original.object_id) == before_state
    assert sync_store.list_conflicts(original.dataset_id, status="unresolved") == []
    assert _keyword_product_rows(note_db) == before_product


def test_guarded_normalized_keyword_collision_still_supersedes_alias(note_db, sync_store) -> None:
    materializer = NotesOrganizationMaterializer(note_db, "notes.keyword")
    canonical = _stored_envelope(sync_store, "notes.keyword")
    assert materializer.apply(canonical, store=sync_store).status == "applied"
    alias = _stored_envelope(
        sync_store, "notes.keyword", object_id="77777777-7777-4777-8777-777777777777",
        payload={"keyword": "research"}, suffix="alias",
    )
    before_rows = _keyword_product_rows(note_db)
    guard = GuardedProductMutation(alias.domain, alias.object_id, partial(require_keyword_publication, note_db), None)

    with sync_store.materialization_guard([alias]) as guarded_store:
        result = materializer.apply(alias, store=guarded_store, guarded_mutation=guard)

    assert result.status == "applied"
    assert sync_store.get_envelope_by_server_cursor(alias.server_cursor) == replace(alias, apply_status="superseded")
    assert sync_store.get_object_state(alias.dataset_id, alias.domain, alias.object_id) is None
    assert _keyword_product_rows(note_db) == before_rows


@pytest.mark.parametrize("domain", ["notes.keyword", "notes.keyword_link", "notes.folder_link"])
def test_confirmed_product_commit_with_cleanup_failure_is_checkpointed(note_db, sync_store, monkeypatch, domain) -> None:
    _seed_dependencies(note_db, domain)
    if domain == "notes.folder_link":
        source_envelope = _folder_link_push_envelope(device_id="server-origin", client_envelope_id="env-source")
        payload_hash, payload_size = canonical_payload_hash(source_envelope.payload)
        accepted = sync_store.insert_envelope(
            replace(source_envelope, payload_hash=payload_hash, payload_size_bytes=payload_size)
        )
    else:
        accepted = _stored_envelope(sync_store, domain)
    raw = note_db.get_connection()
    refresh = raw._refresh_publication_authorizer
    checkpoint = sync_store.upsert_object_state
    observed_cleanup = []
    query, params, expected = {
        "notes.keyword": ("SELECT keyword FROM keywords WHERE sync_id = ?", (KEYWORD_ID,), "Research"),
        "notes.keyword_link": ("SELECT note_id FROM note_keywords WHERE note_id = ?", (NOTE_ID,), NOTE_ID),
        "notes.folder_link": (
            "SELECT source_id FROM note_folder_source_memberships WHERE note_id = ?", (NOTE_ID,), 71,
        ),
    }[domain]

    def fail_committed_cleanup():
        admission = raw._publication_control
        if admission is not None and admission.native_outcome == "committed":
            observed_cleanup.append(admission.native_outcome)
            raise RuntimeError("Private cleanup diagnostic")
        return refresh()

    def observe_product_before_checkpoint(state):
        observer = note_db.backend.connect()
        try:
            row = observer.execute(query, params).fetchone()
        finally:
            observer.close()
        assert row is not None and row[0] == expected
        return checkpoint(state)

    monkeypatch.setattr(raw, "_refresh_publication_authorizer", fail_committed_cleanup)
    guard = (
        GuardedProductMutation(
            domain, accepted.object_id, partial(require_keyword_publication, note_db), lambda _conn, _identity: None,
        )
        if domain == "notes.keyword_link"
        else None
    )
    materializer = NotesOrganizationMaterializer(note_db, domain)
    with sync_store.materialization_guard([accepted]) as guarded_store:
        monkeypatch.setattr(guarded_store, "upsert_object_state", observe_product_before_checkpoint)
        result = materializer.apply(accepted, store=guarded_store, guarded_mutation=guard)

    assert result.status == "applied"
    assert observed_cleanup == ["committed"]
    assert note_db.get_connection() is not raw
    assert sync_store.get_object_state(accepted.dataset_id, domain, accepted.object_id).latest_server_cursor == accepted.server_cursor
    assert sync_store.get_envelope_by_server_cursor(accepted.server_cursor).apply_status == "applied"


@pytest.mark.parametrize("domain", NOTES_ORGANIZATION_DOMAINS)
def test_each_domain_upserts_tombstones_restores_and_reapplies_idempotently(
    domain: SyncDomain,
    note_db: CharactersRAGDB,
    sync_store: SyncV2Store,
) -> None:
    _seed_dependencies(note_db, domain)
    materializer = NotesOrganizationMaterializer(note_db, domain)

    created = _stored_envelope(sync_store, domain)
    assert materializer.apply(created, store=sync_store).status == "applied"
    assert _projection_count(note_db, domain) == 1
    local_id_before: int | None = None
    if domain in {"notes.keyword", "notes.keyword_collection", "notes.folder"}:
        from tldw_Server_API.app.core.DB_Management.chacha.organization_sync_store import (
            NotesOrganizationSyncStore,
        )

        resource = NotesOrganizationSyncStore(note_db).get_resource(
            domain, created.object_id
        )
        assert resource is not None
        local_id_before = resource.local_id

    tombstone_payload = {} if domain in {
        "notes.keyword",
        "notes.keyword_collection",
        "notes.folder",
    } else _payload(domain)
    tombstone = _stored_envelope(
        sync_store,
        domain,
        operation="tombstone",
        payload=tombstone_payload,
        revision=2,
        base=created,
    )
    assert materializer.apply(tombstone, store=sync_store).status == "applied"
    assert _projection_count(note_db, domain) == (
        1 if domain in {"notes.keyword", "notes.keyword_collection", "notes.folder"} else 0
    )

    restored = _stored_envelope(
        sync_store,
        domain,
        revision=3,
        base=tombstone,
        restore=True,
    )
    assert materializer.apply(restored, store=sync_store).status == "applied"
    assert materializer.apply(restored, store=sync_store).status == "applied"
    assert _projection_count(note_db, domain) == 1
    if local_id_before is not None:
        from tldw_Server_API.app.core.DB_Management.chacha.organization_sync_store import (
            NotesOrganizationSyncStore,
        )

        restored_resource = NotesOrganizationSyncStore(note_db).get_resource(
            domain, restored.object_id
        )
        assert restored_resource is not None
        assert restored_resource.local_id == local_id_before
    state = sync_store.get_object_state("dataset-1", domain, restored.object_id)
    assert state is not None
    assert (state.latest_server_cursor, state.deleted) == (restored.server_cursor, False)

    if domain in {"notes.keyword_collection", "notes.folder"}:
        table = "keyword_collections" if domain == "notes.keyword_collection" else "note_folders"
        parent_sync_id = PARENT_COLLECTION_ID if domain == "notes.keyword_collection" else PARENT_FOLDER_ID
        with note_db.transaction() as conn:
            row = conn.execute(
                f"SELECT child.parent_id, parent.id AS expected_parent_id "  # nosec B608 - fixed test table matrix
                f"FROM {table} child JOIN {table} parent ON parent.sync_id = ? "
                "WHERE child.sync_id = ?",
                (parent_sync_id, _object_id(domain, _payload(domain))),
            ).fetchone()
            assert row["parent_id"] == row["expected_parent_id"]
            if domain == "notes.folder":
                path = conn.execute(
                    "SELECT path FROM note_folders WHERE sync_id = ?", (FOLDER_ID,)
                ).fetchone()["path"]
                assert path == "Root/Work"


def test_keyword_exact_replay_executes_guard_without_finalizing_acceptance(
    note_db: CharactersRAGDB,
    sync_store: SyncV2Store,
) -> None:
    materializer = NotesOrganizationMaterializer(note_db, "notes.keyword")
    created = _stored_envelope(sync_store, "notes.keyword")
    assert materializer.apply(created, store=sync_store).status == "applied"
    events: list[tuple[str, str | None]] = []
    guard = GuardedProductMutation(
        expected_domain="notes.keyword",
        expected_object_id=KEYWORD_ID,
        before=lambda _conn: events.append(("before", None)),
        after=None,
    )

    result = materializer.apply(
        created,
        store=sync_store,
        guarded_mutation=guard,
    )

    assert result.status == "applied"
    assert events == [("before", None)]


@pytest.mark.parametrize("domain", NOTES_ORGANIZATION_DOMAINS)
def test_each_domain_preserves_applied_replay_and_rejects_unprojected_base(
    domain: SyncDomain,
    note_db: CharactersRAGDB,
    sync_store: SyncV2Store,
) -> None:
    _seed_dependencies(note_db, domain)
    materializer = NotesOrganizationMaterializer(note_db, domain)
    created = _stored_envelope(sync_store, domain)
    assert materializer.apply(created, store=sync_store).status == "applied"
    historical = _stored_envelope(
        sync_store,
        domain,
        payload=_payload(domain),
        revision=2,
        base=created,
        suffix="historical",
    )
    assert materializer.apply(historical, store=sync_store).status == "applied"
    current = _stored_envelope(
        sync_store,
        domain,
        payload=_payload(domain),
        revision=3,
        base=historical,
        suffix="current",
    )
    assert materializer.apply(current, store=sync_store).status == "applied"

    assert materializer.apply(historical, store=sync_store).status == "applied"
    assert sync_store.get_envelope_by_server_cursor(historical.server_cursor).apply_status == "applied"
    with pytest.raises(SyncHeadConflictError):
        _stored_envelope(sync_store, domain, revision=4, base=created, suffix="stale")
    pending_base = _stored_envelope(sync_store, domain, revision=4, base=current)
    out_of_order = _stored_envelope(sync_store, domain, revision=5, base=pending_base)
    result = materializer.apply(out_of_order, store=sync_store)

    assert result.status == "conflict"
    assert sync_store.get_envelope_by_server_cursor(out_of_order.server_cursor).apply_status == "conflict"
    assert _projection_count(note_db, domain) == 1
    state = sync_store.get_object_state("dataset-1", domain, out_of_order.object_id)
    assert state is not None
    assert state.latest_server_cursor == current.server_cursor


@pytest.mark.parametrize(
    ("domain", "table"),
    [
        ("notes.keyword", "keywords"),
        ("notes.keyword_link", "note_keywords"),
        ("notes.keyword_collection", "keyword_collections"),
        ("notes.keyword_collection_link", "collection_keywords"),
        ("notes.folder", "note_folders"),
        ("notes.folder_link", "note_folder_memberships"),
    ],
)
def test_each_domain_rolls_back_product_failure_and_records_retryable_apply_error(
    domain: SyncDomain,
    table: str,
    note_db: CharactersRAGDB,
    sync_store: SyncV2Store,
) -> None:
    _seed_dependencies(note_db, domain)
    trigger = f"fail_{table}_insert"
    with note_db.transaction() as conn:
        conn.execute(
            f"CREATE TRIGGER {trigger} BEFORE INSERT ON {table} "  # nosec B608 - fixed test table matrix
            "BEGIN SELECT RAISE(ABORT, 'injected product failure'); END"
        )
    envelope = _stored_envelope(sync_store, domain)

    result = NotesOrganizationMaterializer(note_db, domain).apply(
        envelope, store=sync_store
    )

    assert result.status == "failed"
    assert result.error_code == "notes_organization_projection_failed"
    assert _projection_count(note_db, domain) == 0
    stored = sync_store.list_envelopes_for_entity(
        "dataset-1", domain, entity_id=envelope.object_id, limit=10
    )
    assert stored[0].apply_status == "failed"
    assert stored[0].apply_error_code == "notes_organization_projection_failed"
    assert sync_store.get_object_state("dataset-1", domain, envelope.object_id) is None


def test_resource_tombstones_preserve_relationships_source_rows_and_child_parent_pointers(
    note_db: CharactersRAGDB,
    sync_store: SyncV2Store,
) -> None:
    from tldw_Server_API.app.core.DB_Management.chacha.organization_sync_store import (
        NotesOrganizationSyncStore,
    )

    projection = NotesOrganizationSyncStore(note_db)
    note_db.add_note("Linked note", "Body", note_id=NOTE_ID)
    projection.apply_resource(
        domain="notes.folder",
        object_id=PARENT_FOLDER_ID,
        operation="upsert",
        payload={"name": "Root", "parent_sync_id": None},
    )
    projection.apply_resource(
        domain="notes.folder",
        object_id=FOLDER_ID,
        operation="upsert",
        payload={"name": "Child", "parent_sync_id": PARENT_FOLDER_ID},
    )
    link_payload = {"note_id": NOTE_ID, "folder_sync_id": PARENT_FOLDER_ID}
    projection.apply_relationship(
        domain="notes.folder_link",
        object_id=_object_id("notes.folder_link", link_payload),
        operation="upsert",
        payload=link_payload,
        routing_metadata={},
    )
    parent = _stored_envelope(
        sync_store,
        "notes.folder",
        payload={"name": "Root", "parent_sync_id": None},
        object_id=PARENT_FOLDER_ID,
    )
    materializer = NotesOrganizationMaterializer(note_db, "notes.folder")
    assert materializer.apply(parent, store=sync_store).status == "applied"
    tombstone = _stored_envelope(
        sync_store,
        "notes.folder",
        operation="tombstone",
        payload={},
        object_id=PARENT_FOLDER_ID,
        revision=2,
        base=parent,
    )

    assert materializer.apply(tombstone, store=sync_store).status == "applied"
    with note_db.transaction() as conn:
        child = conn.execute(
            "SELECT parent_id FROM note_folders WHERE sync_id = ?", (FOLDER_ID,)
        ).fetchone()
        parent_row = conn.execute(
            "SELECT id FROM note_folders WHERE sync_id = ?", (PARENT_FOLDER_ID,)
        ).fetchone()
        membership_count = conn.execute(
            "SELECT COUNT(*) AS count FROM note_folder_memberships "
            "WHERE note_id = ? AND folder_id = ?",
            (NOTE_ID, parent_row["id"]),
        ).fetchone()["count"]
    assert child["parent_id"] == parent_row["id"]
    assert membership_count == 1


def test_reserved_server_origin_device_id_is_rejected_at_client_registration(
    note_db: CharactersRAGDB,
    sync_store: SyncV2Store,
) -> None:
    service = _folder_link_service(sync_store, note_db)

    with pytest.raises(SyncStoreError, match="reserved device identifier"):
        service.register_device(
            user_id="owner-1",
            display_name="Client",
            client_type="chatbook",
            device_id="server-origin",
        )


def test_legacy_reserved_server_origin_device_id_is_rejected_at_client_push(
    note_db: CharactersRAGDB,
    sync_store: SyncV2Store,
) -> None:
    _seed_dependencies(note_db, "notes.folder_link")
    service = _folder_link_service(sync_store, note_db)
    sync_store.upsert_device(
        SyncDeviceUpsert(
            device_id="server-origin",
            user_id="owner-1",
            display_name="Legacy client",
            client_type="chatbook",
        )
    )

    result = service.push(
        user_id="owner-1",
        dataset_id="dataset-1",
        device_id="server-origin",
        envelopes=[
            _folder_link_push_envelope(
                device_id="server-origin",
                client_envelope_id="env-reserved-device",
            )
        ],
    )

    assert result.accepted == []
    assert [item.error_code for item in result.rejected] == ["reserved_device_id"]
    rows = note_db.execute_query(
        "SELECT source_id FROM note_folder_source_memberships WHERE note_id = ?",
        (NOTE_ID,),
    ).fetchall()
    assert rows == []


def test_reserved_server_origin_envelope_is_rejected_under_normal_client_device(
    note_db: CharactersRAGDB,
    sync_store: SyncV2Store,
) -> None:
    _seed_dependencies(note_db, "notes.folder_link")
    service = _folder_link_service(sync_store, note_db)
    service.register_device(
        user_id="owner-1",
        display_name="Client",
        client_type="chatbook",
        device_id="device-1",
    )

    result = service.push(
        user_id="owner-1",
        dataset_id="dataset-1",
        device_id="device-1",
        envelopes=[
            _folder_link_push_envelope(
                device_id="server-origin",
                client_envelope_id="env-reserved-envelope",
            )
        ],
    )

    assert result.accepted == []
    assert [item.error_code for item in result.rejected] == ["device_mismatch"]
    rows = note_db.execute_query(
        "SELECT source_id FROM note_folder_source_memberships WHERE note_id = ?",
        (NOTE_ID,),
    ).fetchall()
    assert rows == []


def test_client_push_routing_cannot_activate_local_folder_origin_provenance(
    note_db: CharactersRAGDB,
    sync_store: SyncV2Store,
) -> None:
    _seed_dependencies(note_db, "notes.folder_link")
    service = _folder_link_service(sync_store, note_db)
    service.register_device(
        user_id="owner-1",
        display_name="Client",
        client_type="chatbook",
        device_id="device-1",
    )

    result = service.push(
        user_id="owner-1",
        dataset_id="dataset-1",
        device_id="device-1",
        envelopes=[
            _folder_link_push_envelope(
                device_id="device-1",
                client_envelope_id="env-client-routing",
            )
        ],
    )

    assert [item.client_envelope_id for item in result.accepted] == [
        "env-client-routing"
    ]
    rows = note_db.execute_query(
        "SELECT source_id FROM note_folder_source_memberships WHERE note_id = ?",
        (NOTE_ID,),
    ).fetchall()
    assert rows == []


def test_trusted_folder_origin_product_commit_retry_completes_bookkeeping(
    note_db: CharactersRAGDB,
    sync_store: SyncV2Store,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.DB_Management.chacha.organization_sync_store import (
        NotesOrganizationSyncStore,
    )

    _seed_dependencies(note_db, "notes.folder_link")
    projection = NotesOrganizationSyncStore(note_db)
    group_id = "source-folder-visible-retry-group"
    transition = projection.source_folder_transition_plan(
        note_id=NOTE_ID,
        source_id=71,
        folder_sync_id=FOLDER_ID,
        present=True,
        transition_identity=group_id,
    )
    assert transition.operation == "upsert"
    stored = _stored_envelope(
        sync_store,
        "notes.folder_link",
        routing_metadata={
            "origin": "server",
            "server_device_id": "server-origin",
            "server_owner_user_id": "owner-1",
            "notes_folder_origin_provenance": {
                "operation": "source_upsert",
                "source_id": 71,
                "pre_state_hash": transition.pre_state_hash,
                "post_state_hash": transition.post_state_hash,
            },
        },
    )
    envelope = replace(
        stored,
        device_id="server-origin",
        mutation_group_id=group_id,
        mutation_step=0,
        mutation_step_count=1,
        mutation_plan_hash="a" * 64,
    )
    original_apply = NotesOrganizationSyncStore.apply_relationship
    product_writes: list[bool] = []

    def _record_guard_result(self, **kwargs):
        result = original_apply(self, **kwargs)
        product_writes.append(result)
        return result

    monkeypatch.setattr(
        NotesOrganizationSyncStore,
        "apply_relationship",
        _record_guard_result,
    )
    original_upsert_state = sync_store.upsert_object_state
    failed_once = False

    def _fail_bookkeeping_once(state):
        nonlocal failed_once
        if state.object_id == envelope.object_id and not failed_once:
            failed_once = True
            raise RuntimeError("sync bookkeeping unavailable")
        return original_upsert_state(state)

    monkeypatch.setattr(sync_store, "upsert_object_state", _fail_bookkeeping_once)
    materializer = NotesOrganizationMaterializer(note_db, "notes.folder_link")

    assert materializer.apply(envelope, store=sync_store).status == "failed"
    product_after_commit = projection.snapshot()
    assert product_writes == [True]
    assert materializer.apply(envelope, store=sync_store).status == "applied"

    assert product_writes == [True, False]
    assert projection.snapshot() == product_after_commit
    stored_after_retry = sync_store.list_envelopes_for_entity(
        "dataset-1",
        "notes.folder_link",
        entity_id=envelope.object_id,
        limit=10,
    )
    assert [(item.client_envelope_id, item.apply_status) for item in stored_after_retry] == [
        (stored.client_envelope_id, "applied")
    ]
    state = sync_store.get_object_state(
        "dataset-1",
        "notes.folder_link",
        envelope.object_id,
    )
    assert state is not None
    assert state.latest_server_cursor == envelope.server_cursor


def test_folder_link_tombstone_suppresses_source_membership_and_restore_ignores_remote_provenance(
    note_db: CharactersRAGDB,
    sync_store: SyncV2Store,
) -> None:
    from tldw_Server_API.app.core.DB_Management.chacha.organization_sync_store import (
        NotesOrganizationSyncStore,
    )

    _seed_dependencies(note_db, "notes.folder_link")
    projection = NotesOrganizationSyncStore(note_db)
    folder = projection.get_resource("notes.folder", FOLDER_ID)
    assert folder is not None
    with note_db.transaction() as conn:
        conn.execute(
            "INSERT INTO note_folder_source_memberships(note_id, folder_id, source_id, created_at) "
            "VALUES (?, ?, ?, ?)",
            (NOTE_ID, folder.local_id, 77, "2026-08-08T00:00:00+00:00"),
        )
    materializer = NotesOrganizationMaterializer(note_db, "notes.folder_link")
    upsert = _stored_envelope(
        sync_store,
        "notes.folder_link",
        routing_metadata={
            "origin": "remote",
            "source_id": 999,
            "source_key": "must-not-be-applied",
        },
    )
    assert materializer.apply(upsert, store=sync_store).status == "applied"
    tombstone = _stored_envelope(
        sync_store,
        "notes.folder_link",
        operation="tombstone",
        payload=_payload("notes.folder_link"),
        revision=2,
        base=upsert,
    )
    assert materializer.apply(tombstone, store=sync_store).status == "applied"
    assert projection.snapshot().relationships == ()
    with note_db.transaction() as conn:
        assert conn.execute(
            "SELECT COUNT(*) AS count FROM note_folder_source_memberships "
            "WHERE note_id = ? AND folder_id = ?",
            (NOTE_ID, folder.local_id),
        ).fetchone()["count"] == 1
        assert conn.execute(
            "SELECT COUNT(*) AS count FROM note_folder_source_memberships WHERE source_id = 999"
        ).fetchone()["count"] == 0
        assert conn.execute(
            "SELECT COUNT(*) AS count FROM note_folder_sync_suppressions "
            "WHERE note_id = ? AND folder_id = ?",
            (NOTE_ID, folder.local_id),
        ).fetchone()["count"] == 1


def test_materializer_rejects_stored_payload_and_identity_drift_before_product_write(
    note_db: CharactersRAGDB,
    sync_store: SyncV2Store,
) -> None:
    envelope = _stored_envelope(sync_store, "notes.keyword")
    malformed = replace(envelope, payload={"keyword": "Research", "unexpected": True})

    result = NotesOrganizationMaterializer(note_db, "notes.keyword").apply(
        malformed, store=sync_store
    )

    assert result.status == "failed"
    assert result.error_code == "notes_organization_projection_failed"
    assert _projection_count(note_db, "notes.keyword") == 0


def test_materializer_rejects_valid_relationship_payload_with_mismatched_object_id(
    note_db: CharactersRAGDB,
    sync_store: SyncV2Store,
) -> None:
    _seed_dependencies(note_db, "notes.keyword_link")
    envelope = _stored_envelope(
        sync_store,
        "notes.keyword_link",
        object_id="notes.keyword_link:sha256:" + "0" * 64,
    )

    result = NotesOrganizationMaterializer(note_db, "notes.keyword_link").apply(
        envelope, store=sync_store
    )

    assert result.status == "failed"
    assert result.error_code == "notes_organization_projection_failed"
    assert result.message == "Notes organization envelope validation failed"
    assert _projection_count(note_db, "notes.keyword_link") == 0


@pytest.mark.parametrize(
    "domain",
    ("notes.keyword_link", "notes.keyword_collection_link", "notes.folder_link"),
)
def test_relationship_materialization_fails_retryably_for_missing_owner_bound_dependencies(
    domain: SyncDomain,
    note_db: CharactersRAGDB,
    sync_store: SyncV2Store,
) -> None:
    envelope = _stored_envelope(sync_store, domain)

    result = NotesOrganizationMaterializer(note_db, domain).apply(
        envelope, store=sync_store
    )

    assert result.status == "failed"
    assert result.error_code == "notes_organization_projection_failed"
    assert _projection_count(note_db, domain) == 0
    stored = sync_store.list_envelopes_for_entity(
        "dataset-1", domain, entity_id=envelope.object_id, limit=10
    )[0]
    assert stored.apply_status == "failed"


def test_relationship_materialization_fails_retryably_for_soft_deleted_dependency(
    note_db: CharactersRAGDB,
    sync_store: SyncV2Store,
) -> None:
    from tldw_Server_API.app.core.DB_Management.chacha.organization_sync_store import (
        NotesOrganizationSyncStore,
    )

    _seed_dependencies(note_db, "notes.keyword_link")
    NotesOrganizationSyncStore(note_db).apply_resource(
        domain="notes.keyword",
        object_id=KEYWORD_ID,
        operation="tombstone",
        payload={},
    )
    envelope = _stored_envelope(sync_store, "notes.keyword_link")

    result = NotesOrganizationMaterializer(note_db, "notes.keyword_link").apply(
        envelope, store=sync_store
    )

    assert result.status == "failed"
    assert result.error_code == "notes_organization_projection_failed"
    assert result.message == "Notes organization dependency or hierarchy validation failed"
    assert _projection_count(note_db, "notes.keyword_link") == 0


def test_projection_failure_message_never_persists_user_labels_paths_or_backend_text(
    note_db: CharactersRAGDB,
    sync_store: SyncV2Store,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel_label = "LEAK-SENTINEL-PRIVATE-LABEL"
    sentinel_path = "/private/owner/secret-folder"
    sentinel_backend = "DETAIL: duplicate key value contains user data"
    envelope = _stored_envelope(
        sync_store,
        "notes.keyword",
        payload={"keyword": sentinel_label},
    )

    def _fail_with_sensitive_backend_text(*args, **kwargs):
        raise RuntimeError(f"{sentinel_backend}: {sentinel_label} at {sentinel_path}")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Sync.v2.materializers.notes_organization."
        "NotesOrganizationSyncStore.apply_resource",
        _fail_with_sensitive_backend_text,
    )

    result = NotesOrganizationMaterializer(note_db, "notes.keyword").apply(
        envelope, store=sync_store
    )

    stored = sync_store.list_envelopes_for_entity(
        "dataset-1", "notes.keyword", entity_id=KEYWORD_ID, limit=10
    )[0]
    assert result.status == "failed"
    assert result.error_code == "notes_organization_projection_failed"
    assert result.message == "Notes organization projection failed"
    assert stored.apply_error_message == "Notes organization projection failed"
    for secret in (sentinel_label, sentinel_path, sentinel_backend):
        assert secret not in result.message
        assert secret not in stored.apply_error_message
