"""Only attachments attributable to the permanently deleted native Note may be removed."""

import hashlib
from dataclasses import replace
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.DB_Management.legacy_attachment_source import (
    legacy_attachment_base_directory,
    legacy_attachment_note_directory,
)
from tldw_Server_API.app.core.Sync.v2.models import SyncAttachmentCreate
from tldw_Server_API.app.core.Sync_Contracts.errors import SyncNotePurgedError
from tldw_Server_API.tests.e2e import test_notes_purge_authority as authority

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]
harness = authority.transport.m2_harness
journal = authority.journal
home = authority.home


def inline(home):
    journal, scope, _, item, _, _ = home
    payload = "private attachment bytes"
    row = SyncAttachmentCreate(
        dataset_id=scope["dataset_id"],
        domain="notes.note",
        entity_id=item["note_id"],
        attachment_id=str(uuid4()),
        content_type="text/plain",
        size_bytes=len(payload),
        payload_hash="sha256:" + hashlib.sha256(payload.encode()).hexdigest(),
        payload_ciphertext=payload,
    )
    db = journal.service.store.db
    db.store_attachment(row)
    return db, row


def rows(db, dataset, note):
    return db.execute("SELECT * FROM sync_attachments WHERE dataset_id=? AND entity_id=?", (dataset, note)).rows


def test_enrolled_home_scrubs_inline_bytes_and_recovers_independently_restored_rows(home):
    journal, scope, proofs, item, _, _ = home
    db, row = inline(home)
    other = str(uuid4())
    journal.chacha_db.add_note("Unrelated", "unchanged", note_id=other)
    db.store_attachment(replace(row, object_id=other, entity_id=other, attachment_id=str(uuid4())))
    original = rows(db, scope["dataset_id"], item["note_id"])[0]
    plan = authority.preview(home)
    assert plan.status_code == 200, plan.text
    assert plan.json()["dependent_counts"]["attachment_refs"] == 1
    accepted = authority.submit(home, plan.json())
    assert accepted.status_code == 202, accepted.text
    assert not rows(db, row.dataset_id, row.entity_id)
    assert rows(db, row.dataset_id, other)[0]["payload_ciphertext"] == row.payload_ciphertext
    with pytest.raises(SyncNotePurgedError):
        db.store_attachment(row)
    # A partial DB restore can reintroduce a payload after both Note deletion receipts survived.
    with db.backend.transaction() as conn:
        db.execute(
            "INSERT INTO sync_attachments(attachment_id,dataset_id,domain,entity_id,content_type,size_bytes,"
            "payload_ciphertext,payload_hash,encryption_policy,metadata_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            tuple(
                original[k]
                for k in (
                    "attachment_id",
                    "dataset_id",
                    "domain",
                    "entity_id",
                    "content_type",
                    "size_bytes",
                    "payload_ciphertext",
                    "payload_hash",
                    "encryption_policy",
                    "metadata_json",
                    "created_at",
                )
            ),
            connection=conn,
        )
    journal.service.notes_deletion_home.require_ready(authority.OWNER, row.dataset_id)
    assert not rows(db, row.dataset_id, row.entity_id)
    assert rows(db, row.dataset_id, other)
    status = journal.client.get(
        authority.PATH + "/" + accepted.json()["purge_id"],
        params={"dataset_id": row.dataset_id, "device_id": "device-a"},
        headers=authority.proof_header(proofs["device-a"]),
    )
    assert status.json()["managed_bytes"] == "retained_shared"


def test_equal_count_attachment_replacement_requires_new_consent(home):
    _, _, _, _, ledger, genesis = home
    db, row = inline(home)
    plan = authority.preview(home).json()
    with db.backend.transaction() as conn:
        db.execute(
            "DELETE FROM sync_attachments WHERE dataset_id=? AND attachment_id=?",
            (row.dataset_id, row.attachment_id),
            connection=conn,
        )
    db.store_attachment(replace(row, attachment_id=str(uuid4())))
    result = authority.submit(home, plan)
    assert result.status_code == 409, result.text
    assert ledger.recover(genesis).head == genesis


def test_legacy_files_without_a_registry_grant_remain_and_refuse_selection(home):
    _, _, _, item, ledger, genesis = home
    folder = legacy_attachment_note_directory(authority.OWNER, item["note_id"])
    folder.mkdir(parents=True)
    original = folder / "research.txt"
    original.write_bytes(b"source original")
    response = authority.preview(home)
    assert response.status_code == 409, response.text
    assert "notes_purge_scope_unverified" in response.text
    assert original.read_bytes() == b"source original"
    assert ledger.recover(genesis).head == genesis


def test_historical_legacy_files_for_non_uuid_note_remain_and_refuse_selection(home):
    journal, scope, _, _, ledger, genesis = home
    note = journal.chacha_db.add_note("Custom title", "custom body", note_id="field_note")
    cap = journal.client.post(
        authority.BASE + "/notes/first-link-capture",
        json={"dataset_id": scope["dataset_id"], "device_id": "device-a"},
    )
    assert cap.status_code == 200, cap.text
    head = journal.service.store.get_current_head(scope["dataset_id"], "notes.note", note)
    assert head is not None
    historical_folder = legacy_attachment_base_directory(authority.OWNER) / "field_note"
    historical_folder.mkdir(parents=True)
    original = historical_folder / "research.txt"
    original.write_bytes(b"pre-upgrade attachment")
    custom_item = {
        "note_id": note,
        "incarnation_id": head.client_envelope_id,
        "expected_head": {
            "server_cursor": head.server_cursor,
            "object_revision": head.object_revision,
            "object_hash": head.payload_hash,
        },
        "include_active_copies": True,
    }
    response = authority.preview(home, items=[custom_item])
    assert response.status_code == 409, response.text
    assert "notes_purge_scope_unverified" in response.text
    assert original.read_bytes() == b"pre-upgrade attachment"
    assert ledger.recover(genesis).head == genesis


def canonical(home):
    import json

    from tldw_Server_API.app.core.Sync.v2.adapters import SyncAdapterRegistry
    from tldw_Server_API.app.core.Sync.v2.domain_adapters.attachment_refs import AttachmentRefDomainAdapter
    from tldw_Server_API.app.core.Sync.v2.materializers import AttachmentRefMaterializer
    from tldw_Server_API.app.core.Sync.v2.notes_attachment_coordinator import (
        NotesAttachmentCoordinator,
        NotesAttachmentMutationPlan,
    )

    journal, scope, _, _, _, _ = home
    service = journal.service
    db = service.store.db
    dataset = service.store.get_dataset(scope["dataset_id"])
    assert dataset is not None
    with db.backend.transaction() as conn:
        db.execute(
            "UPDATE sync_datasets SET metadata_json=? WHERE dataset_id=?",
            (json.dumps({**dataset.metadata, "notes_attachment_v2": {"state": "ready"}}), dataset.dataset_id),
            connection=conn,
        )
    service.adapters = SyncAdapterRegistry([AttachmentRefDomainAdapter(v2_writes_enabled=True)])
    service.materializers["attachment.ref"] = AttachmentRefMaterializer(journal.chacha_db)
    coordinator = NotesAttachmentCoordinator(service=service, note_db=journal.chacha_db)

    def capture(note, ref, payload):
        timestamp = "2026-08-11T20:30:00+00:00"
        plan = NotesAttachmentMutationPlan(
            owner_id=authority.OWNER,
            dataset_id=scope["dataset_id"],
            operation="upsert",
            attachment_id=ref,
            payload={
                "attachment_id": ref,
                "parent_domain": "notes.note",
                "parent_object_id": note,
                "file_name": "detail.txt",
                "original_file_name": "details-private.txt",
                "content_type": "text/plain",
                "size_bytes": len(payload),
                "blob_hash": "sha256:" + hashlib.sha256(payload.encode()).hexdigest(),
                "created_at": timestamp,
                "last_modified": timestamp,
                "created_by": "server-origin",
            },
            idempotency_key=ref,
            source="notes-attachment-test",
        )
        return coordinator.capture(plan)

    return capture


@pytest.mark.parametrize("shared", [False, True], ids=["metadata-only", "shared-managed-file"])
def test_native_registry_and_wire_history_erased_with_precise_blob_disposition(home, shared):
    journal, scope, proofs, item, _, _ = home
    service = journal.service
    db = service.store.db
    dataset = scope["dataset_id"]
    selected_id = str(uuid4())
    other_ref = str(uuid4())
    payload = "actual attachment file"
    if shared:
        other = journal.chacha_db.add_note("Independent", "another note")
        service.store_attachment(
            user_id=authority.OWNER,
            dataset_id=dataset,
            domain="notes.note",
            entity_id=other,
            attachment_id=other_ref,
            size_bytes=len(payload),
            content_type="text/plain",
            payload_ciphertext=payload,
            payload_hash="sha256:" + hashlib.sha256(payload.encode()).hexdigest(),
        )
    capture = canonical(home)
    if shared:
        capture(other, other_ref, payload)
    captured = capture(item["note_id"], selected_id, payload)
    assert service.store.get_current_head(dataset, "attachment.ref", selected_id)
    binding = db.get_attachment_revision_binding(dataset, selected_id, 1, owner_user_id=authority.OWNER)
    assert bool(binding.resolved_blob_id) is shared
    plan = authority.preview(home)
    assert plan.status_code == 200, plan.text
    assert plan.json()["dependent_counts"]["attachment_refs"] == 1
    response = authority.submit(home, plan.json())
    assert response.status_code == 202, response.text
    assert service.store.get_current_head(dataset, "attachment.ref", selected_id) is None
    assert db.get_attachment_revision_binding(dataset, selected_id, 1, owner_user_id=authority.OWNER) is None
    assert not db.execute(
        "SELECT 1 FROM sync_envelopes WHERE dataset_id=? AND client_envelope_id=?",
        (dataset, captured.envelope.client_envelope_id),
    ).rows
    assert (
        not journal.chacha_db.get_connection()
        .execute("SELECT 1 FROM note_attachments WHERE attachment_id=?", (selected_id,))
        .fetchone()
    )
    if shared:
        assert service.store.get_current_head(dataset, "attachment.ref", other_ref)
        assert (
            b"".join(service.iter_blob_bytes(user_id=authority.OWNER, dataset_id=dataset, attachment_id=other_ref))
            == payload.encode()
        )
        assert db.get_blob_object(dataset, attachment_id=selected_id, owner_user_id=authority.OWNER) is None
    status = journal.client.get(
        authority.PATH + "/" + response.json()["purge_id"],
        params={"dataset_id": dataset, "device_id": "device-a"},
        headers=authority.proof_header(proofs["device-a"]),
    )
    assert status.json()["managed_bytes"] == ("retained_shared" if shared else "erased")


def test_legacy_global_blob_grant_retires_but_independent_physical_file_survives(home):
    journal, scope, _, item, ledger, genesis = home
    attachment = str(uuid4())
    payload = "managed source bytes"
    service = journal.service
    service.store_attachment(
        user_id=authority.OWNER,
        dataset_id=scope["dataset_id"],
        domain="notes.note",
        entity_id=item["note_id"],
        attachment_id=attachment,
        size_bytes=len(payload),
        content_type="text/plain",
        payload_ciphertext=payload,
        payload_hash="sha256:" + hashlib.sha256(payload.encode()).hexdigest(),
    )
    blob = service.store.get_blob_object(scope["dataset_id"], attachment_id=attachment)
    assert blob is not None
    plan = authority.preview(home)
    assert plan.status_code == 200, plan.text
    accepted = authority.submit(home, plan.json())
    assert accepted.status_code == 202, accepted.text
    assert ledger.recover(genesis).head.sequence == 1
    assert service.store.get_blob_object(scope["dataset_id"], blob_id=blob.blob_id) is None
    assert service.blob_store.read_blob(blob.storage_key) == payload.encode()
    assert byte_status(home, accepted.json()) == "retained_policy"


def test_rejected_late_upload_never_publishes_staging_or_blob_bytes(home):
    journal, scope, _, item, _, _ = home
    service = journal.service
    assert authority.submit(home, authority.preview(home).json()).status_code == 202
    data = b"stale independent upload"
    new_id = str(uuid4())
    kwargs = {
        "user_id": authority.OWNER,
        "dataset_id": scope["dataset_id"],
        "domain": "notes.note",
        "entity_id": item["note_id"],
        "attachment_id": new_id,
        "content_type": "text/plain",
        "size_bytes": len(data),
        "payload_hash": "sha256:" + hashlib.sha256(data).hexdigest(),
    }
    with pytest.raises(SyncNotePurgedError):
        service.store_attachment(**kwargs, payload_ciphertext=data.decode())
    with pytest.raises(SyncNotePurgedError):
        service.create_blob_upload_session(**kwargs, device_id="device-a", chunk_count=1, chunk_size=len(data))
    assert service.store.get_blob_object(scope["dataset_id"], attachment_id=new_id) is None
    assert not service.store.db.execute("SELECT 1 FROM sync_blob_upload_sessions WHERE attachment_id=?", (new_id,)).rows


def test_legacy_symlinked_folder_refuses_before_accessing_originals(home, tmp_path):
    _, _, _, item, ledger, genesis = home
    directory = legacy_attachment_note_directory(authority.OWNER, item["note_id"])
    directory.parent.mkdir(parents=True)
    external = tmp_path / "other-owner"
    external.mkdir()
    path = external / "original.txt"
    path.write_text("Independent original")
    directory.symlink_to(external, target_is_directory=True)
    assert authority.preview(home).status_code == 409
    assert path.read_text() == "Independent original"
    assert ledger.recover(genesis).head == genesis


@pytest.mark.integration
def test_postgres_row_filtered_product_cannot_prove_custody_for_purge(pg_database_config):
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.notes_purge_cleanup import native_dependency_inventory_visible

    product = CharactersRAGDB(
        ":memory:", client_id=authority.OWNER, backend=DatabaseBackendFactory.create_backend(pg_database_config)
    )
    try:
        with product.transaction() as conn:
            assert native_dependency_inventory_visible(product, conn)
            conn.execute("SET LOCAL ROLE pg_read_all_data")
            assert not native_dependency_inventory_visible(product, conn)
    finally:
        product.close_all_connections()


def byte_status(home, receipt):
    journal, scope, proofs, _, _, _ = home
    return journal.client.get(
        authority.PATH + "/" + receipt["purge_id"],
        params={"dataset_id": scope["dataset_id"], "device_id": "device-a"},
        headers=authority.proof_header(proofs["device-a"]),
    ).json()["managed_bytes"]


def test_ordinary_exclusive_canonical_upload_revokes_immediately_and_retention_reclaims_after_peer_acks(home):
    journal, scope, proofs, item, _, _ = home
    service = journal.service
    capture = canonical(home)
    dataset = scope["dataset_id"]
    ref = str(uuid4())
    note = item["note_id"]
    payload = b"sole managed upload"
    digest = "sha256:" + hashlib.sha256(payload).hexdigest()
    session = service.create_blob_upload_session(
        user_id=authority.OWNER,
        dataset_id=dataset,
        device_id="device-a",
        domain="attachment.ref",
        entity_id=ref,
        attachment_id=ref,
        content_type="text/plain",
        size_bytes=len(payload),
        payload_hash=digest,
        chunk_size=len(payload),
        chunk_count=1,
        metadata={
            "notes_attachment_intent": {
                "intent": "create",
                "note_id": note,
                "attachment_id": ref,
                "file_name": "detail.txt",
            }
        },
    )
    assert authority.preview(home).status_code == 409
    assert service.store.db.get_blob_upload_session(session.upload_id, dataset_id=dataset) is not None
    service.upload_blob_chunk(
        user_id=authority.OWNER,
        dataset_id=dataset,
        upload_id=session.upload_id,
        chunk_index=0,
        offset_bytes=0,
        chunk_payload=payload,
        chunk_hash=digest,
    )
    blob = service.complete_blob_upload(user_id=authority.OWNER, dataset_id=dataset, upload_id=session.upload_id)
    capture(note, ref, payload.decode())
    assert service.blob_store.read_blob(blob.storage_key) == payload
    plan = authority.preview(home)
    assert plan.status_code == 200, plan.text
    result = authority.submit(home, plan.json())
    assert result.status_code == 202, result.text
    receipt = result.json()
    assert byte_status(home, receipt) == "pending"
    assert service.store.get_blob_object(dataset, blob_id=blob.blob_id) is None
    assert service.store.db.get_blob_upload_session(session.upload_id, dataset_id=dataset) is None

    def cleanup(**kwargs):
        return service.retention_compact(
            user_id=authority.OWNER, dataset_id=dataset, confirm=True, domains=["attachment.ref"], **kwargs
        )

    cleanup()
    assert service.blob_store.read_blob(blob.storage_key) == payload
    for device, proof in proofs.items():
        response = journal.client.post(
            authority.PATH + "/" + receipt["purge_id"] + "/ack",
            headers=authority.proof_header(proof),
            json={
                "scope": scope,
                "purge_id": receipt["purge_id"],
                "barrier_sequence": receipt["barrier_sequence"],
                "device_id": device,
                "device_incarnation": authority.digest(proof),
                "result": "owner_applied",
            },
        )
        assert response.status_code == 200, response.text
    db = service.store.db
    saved_seal = db.execute(
        "SELECT seal FROM sync_notes_purge_blob_receipts WHERE dataset_id=? AND blob_id=?", (dataset, blob.blob_id)
    ).rows[0]["seal"]
    with db.backend.transaction() as conn:
        db.execute(
            "UPDATE sync_notes_purge_blob_receipts SET seal=? WHERE dataset_id=? AND blob_id=?",
            ("0" * 64, dataset, blob.blob_id),
            connection=conn,
        )
    cleanup()
    assert service.blob_store.read_blob(blob.storage_key) == payload
    assert byte_status(home, receipt) == "unknown"
    with db.backend.transaction() as conn:
        db.execute(
            "UPDATE sync_notes_purge_blob_receipts SET seal=? WHERE dataset_id=? AND blob_id=?",
            (saved_seal, dataset, blob.blob_id),
            connection=conn,
        )
    cleanup(minimum_tombstone_age_seconds=3600)
    assert service.blob_store.read_blob(blob.storage_key) == payload
    cleanup()
    assert not service.blob_store.resolve_storage_key(blob.storage_key).exists()
    assert byte_status(home, receipt) == "erased"

    # The blob volume can be restored without rewinding either database.
    path = service.blob_store.resolve_storage_key(blob.storage_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    assert byte_status(home, receipt) == "pending"
    assert service.store.get_blob_object(dataset, blob_id=blob.blob_id) is None
    cleanup()
    assert not path.exists()
    assert byte_status(home, receipt) == "erased"
