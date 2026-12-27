"""A qualified external decision removes live native Notes across ordinary home restores."""

import secrets
import sqlite3
from contextlib import closing

import pytest

from tldw_Server_API.app.core.DB_Management import sync_owner_storage
from tldw_Server_API.app.core.DB_Management.notes_deletion_home import require_owner_notes_reads
from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import NotePurgeSelection
from tldw_Server_API.tests.e2e import test_notes_deletion_sync_admission as recovery
from tldw_Server_API.tests.e2e import test_notes_first_link_capture as first

enrolled = recovery.enrolled
recovery_transport = recovery.recovery_transport
pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]


@pytest.mark.parametrize("engine", ["sqlite", "postgres"])
def test_populated_historical_owner_migrates_and_reopens_with_private_receipt(engine, request, tmp_path):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.tests.helpers.chacha_sync_history import historical_sqlite_file, load_postgres_history

    backend = None
    if engine == "postgres":
        backend = request.getfixturevalue("pg_restricted_backend")
        load_postgres_history(backend, "checkpoint", 93)
        path = ":memory:"
    else:
        path = historical_sqlite_file(tmp_path, "checkpoint", 87)
    for _ in range(2):
        db = CharactersRAGDB(path, client_id="300001", backend=backend)
        try:
            assert db.get_note_by_id("old-note")["content"] == "Iridium bookmark"
            with db.transaction() as conn:
                receipt = conn.execute(
                    "SELECT receipt FROM notes_sync_first_create_receipts WHERE note_id='old-note'"
                ).fetchone()
                assert receipt["receipt"] == "old-receipt"
                assert not conn.execute("SELECT 1 FROM notes_purged_identities").fetchone()
        finally:
            db.close_connection()


def _captured(enrolled, monkeypatch):
    h, dataset, ledger, genesis, _ = enrolled
    db = h.chacha_db
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SINGLE_USER_TEST_API_KEY", secrets.token_urlsafe(32))
    monkeypatch.setattr(sync_owner_storage, "chacha_notes_db_for_user", lambda owner: db)
    monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(h.service.store.db.backend.config.sqlite_path))
    note = db.add_note("Private original", "unpublished sample")
    survivor = db.add_note("Other", "keep this")
    assert require_owner_notes_reads(recovery.OWNER)
    result = first.capture(h.client, {"device_id": "device-a", "dataset_id": dataset})
    assert result.status_code == 200, result.text
    head = h.service.store.get_current_head(dataset, "notes.note", note)
    assert head and head.apply_status == "applied"
    selection = NotePurgeSelection(
        recovery.OWNER, dataset, "original", "notes-purge-v1:case", ((note, head.client_envelope_id),)
    )
    return h, dataset, ledger, genesis, selection, note, survivor


def test_terminal_ledger_erases_the_bound_note_and_history_but_keeps_the_other_note(enrolled, monkeypatch, tmp_path):
    h, dataset, ledger, genesis, selection, note, survivor = _captured(enrolled, monkeypatch)
    db = h.chacha_db
    with closing(sqlite3.connect(tmp_path / "older-product.db")) as before:
        db.get_connection().backup(before)
        ledger.append(genesis, "private-consent", selection)
        home = h.service.notes_deletion_home
        home.require_ready(recovery.OWNER, dataset)
        assert db.get_note_by_id(note, include_deleted=True) is None
        assert db.get_note_by_id(survivor)["content"] == "keep this"
        assert not h.service.store.db.execute("SELECT 1 FROM sync_envelopes WHERE entity_id=?", (note,)).rows
        assert (
            not db.get_connection()
            .execute("SELECT 1 FROM sync_log WHERE entity='notes' AND entity_id=?", (note,))
            .fetchone()
        )
        with pytest.raises(Exception, match="note_purged"):
            db.add_note("Stale", "replayed offline edit", note_id=note)

        before.backup(db.get_connection())
        assert require_owner_notes_reads(recovery.OWNER)
        assert db.get_note_by_id(note, include_deleted=True) is None
        assert db.get_note_by_id(survivor)["content"] == "keep this"


def test_offline_create_and_attached_reference_cannot_publish_after_acceptance(enrolled, monkeypatch):
    h, dataset, ledger, genesis, selection, note, _ = _captured(enrolled, monkeypatch)
    ledger.append(genesis, "one-consent", selection)
    h.service.notes_deletion_home.require_ready(recovery.OWNER, dataset)
    envelope = recovery._note_envelope(dataset_id=dataset, object_id=note, stable_key="note:" + note)
    result = h.client.post(
        recovery.BASE + "/push", json={"dataset_id": dataset, "device_id": "device-a", "envelopes": [envelope]}
    )
    assert result.status_code == 200, result.text
    assert [(row["error_code"], row["retryable"]) for row in result.json()["rejected"]] == [("note_purged", False)]
    assert not result.json()["accepted"]
    assert not h.service.store.db.execute("SELECT 1 FROM sync_envelopes WHERE entity_id=?", (note,)).rows


@pytest.mark.asyncio
async def test_old_product_and_sync_backup_recover_before_first_rag_read(enrolled, monkeypatch, tmp_path):
    from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import NotesDBRetriever, RetrievalConfig

    h, dataset, ledger, genesis, selection, note, survivor = _captured(enrolled, monkeypatch)
    db = h.chacha_db
    sync = h.service.store.db
    retired = h.service.store.get_current_head(dataset, "notes.note", note).server_cursor
    retriever = NotesDBRetriever(db.db_path_str, RetrievalConfig(max_results=5), chacha_db=db)

    async def hits(query):
        return await retriever.retrieve_slides_source_candidates_v1(query=query, owner_user_id=recovery.OWNER, top_k=5)

    assert await hits("unpublished")
    with (
        closing(sqlite3.connect(sync.backend.config.sqlite_path)) as live,
        closing(sqlite3.connect(tmp_path / "sync.db")) as old_sync,
        closing(sqlite3.connect(tmp_path / "notes.db")) as old_notes,
    ):
        live.backup(old_sync)
        db.get_connection().backup(old_notes)
        ledger.append(genesis, "confirmed", selection)
        assert not await hits("unpublished")
        old_sync.backup(live)
        old_notes.backup(db.get_connection())
    assert sync.execute("SELECT sequence FROM sync_notes_deletion_home").rows[0]["sequence"] == 0
    assert db.get_connection().execute("SELECT id FROM notes WHERE id=?", (note,)).fetchone()
    assert not await hits("unpublished")
    assert await hits("keep")
    assert sync.execute("SELECT sequence FROM sync_notes_deletion_home").rows[0]["sequence"] == 1
    assert db.get_note_by_id(survivor)
    assert h.service.notes_deletion_home.retired_notes_cursor(recovery.OWNER, dataset) == retired


def test_same_version_unpublished_server_edit_invalidates_preview(enrolled, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.notes_purge_cleanup import fence_selection
    from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError

    h, dataset, _, _, selection, note, _ = _captured(enrolled, monkeypatch)
    head = h.service.store.get_current_head(dataset, "notes.note", note)
    with h.chacha_db.transaction() as pc:
        pc.execute("UPDATE notes SET content=? WHERE id=?", ("unpublished edit", note))
    scope = {"owner_id": recovery.OWNER, "dataset_id": dataset, "dataset_generation": "original"}
    item = {
        "note_id": note,
        "incarnation_id": selection.items[0][1],
        "include_active_copies": True,
        "expected_head": {
            "object_revision": head.object_revision,
            "server_cursor": head.server_cursor,
            "object_hash": head.payload_hash,
        },
    }
    with h.service.store.db.conflict_resolution_transaction(dataset) as conn:
        with (
            pytest.raises(SyncStoreError, match="plan_changed"),
            fence_selection(h.service, scope, [item], connection=conn),
        ):
            pytest.fail("The server row no longer matches the frozen plan")


def test_restored_product_missing_its_write_guard_stays_paused(enrolled, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import LedgerUnavailable

    h, dataset, ledger, genesis, selection, _, _ = _captured(enrolled, monkeypatch)
    ledger.append(genesis, "confirmed", selection)
    h.service.notes_deletion_home.require_ready(recovery.OWNER, dataset)
    with h.chacha_db.transaction() as conn:
        conn.execute("DROP TRIGGER notes_purged_insert")
    with pytest.raises(LedgerUnavailable):
        require_owner_notes_reads(recovery.OWNER)


def test_native_http_edit_restore_and_saved_idempotency_response_cannot_resurrect_note(enrolled, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError
    from tldw_Server_API.tests.e2e import test_notes_rest_deletion_admission as rest

    h, dataset, ledger, genesis, selection, note, survivor = _captured(enrolled, monkeypatch)
    db = h.chacha_db
    receipts = db.note_provenance_store
    with db.transaction() as conn:
        for key, item in (("one", note), ("two", survivor)):
            receipts.claim_receipt(key, "request-hash", conn)
            receipts.complete_receipt(key, "request-hash", {"id": item, "content": "prior " + key}, conn)
    ledger.append(genesis, "consent", selection)
    client = rest.client_for(rest.restore._test_user(), db, [])
    url = "/notes/" + note
    for response in (
        client.patch(url, json={"content": "stale"}),
        client.put(url, json={"content": "stale"}, headers={"expected-version": "1"}),
        client.post(url + "/restore", params={"expected_version": 1}),
    ):
        assert response.status_code == 409, response.text
        assert response.json()["detail"]["error_code"] == "note_purged"
    assert db.get_note_by_id(note, include_deleted=True) is None
    with pytest.raises(ConflictError, match="note_purged"):
        receipts.read_receipt("one", "request-hash")
    assert receipts.read_receipt("two", "request-hash")["content"] == "prior two"
    assert (
        not db.get_connection()
        .execute("SELECT 1 FROM notes_provenance_receipts WHERE response_json LIKE ?", ("%prior one%",))
        .fetchone()
    )


@pytest.mark.parametrize("kind", ["studio", "clipper"])
def test_independently_owned_derived_note_is_held_before_consent(enrolled, monkeypatch, kind):
    from tldw_Server_API.app.core.DB_Management.notes_purge_cleanup import fence_selection
    from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError

    h, dataset, ledger, genesis, selection, note, survivor = _captured(enrolled, monkeypatch)
    db = h.chacha_db
    with db.transaction() as conn:
        if kind == "studio":
            digest = "sha256:" + "a" * 64
            conn.execute(
                "INSERT INTO note_studio_documents(owner_user_id,dataset_id,note_id,payload_json,template_type,"
                "handwriting_mode,source_note_id,excerpt_snapshot,note_hash,accepted_provenance_json,created_at,"
                "last_modified,canonical_hash) VALUES(?,?,?,'{}','lined','off',?,'quoted source',?,'{}',"
                "CURRENT_TIMESTAMP,CURRENT_TIMESTAMP,?)",
                (recovery.OWNER, "another-dataset", survivor, note, digest, digest),
            )
        else:
            conn.execute(
                "INSERT INTO note_clipper_documents(clip_id,note_id,clip_type) VALUES('clip',?,'web')", (note,)
            )
    scope = {"owner_id": recovery.OWNER, "dataset_id": dataset, "dataset_generation": "original"}
    item = {
        "note_id": note,
        "incarnation_id": selection.items[0][1],
        "include_active_copies": True,
        "expected_head": {"object_revision": 1},
    }
    with h.service.store.db.conflict_resolution_transaction(dataset) as sc:
        with (
            pytest.raises(SyncStoreError, match="scope_unverified"),
            fence_selection(h.service, scope, [item], connection=sc),
        ):
            pytest.fail("An independent derived record was about to be destroyed")
    assert ledger.recover(genesis).head == genesis
    assert db.get_note_by_id(note) and db.get_note_by_id(survivor)


def test_another_dataset_retaining_a_legacy_note_reference_prevents_acceptance(enrolled, monkeypatch):
    import json

    from tldw_Server_API.app.core.DB_Management.notes_purge_cleanup import fence_selection
    from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError

    h, dataset, ledger, genesis, selection, note, _ = _captured(enrolled, monkeypatch)
    other = "dataset-1"
    assert other != dataset
    envelope = recovery.restore._conversation_envelope(dataset_id=other)
    response = h.client.post(
        recovery.BASE + "/push", json={"dataset_id": other, "device_id": "device-a", "envelopes": [envelope]}
    )
    assert response.json()["accepted"], response.text
    sync = h.service.store.db
    with sync.backend.transaction() as conn:
        sync.execute(
            "UPDATE sync_envelopes SET payload_json='{}',payload_clear_json=? WHERE dataset_id=? AND domain='chat.conversation'",
            (json.dumps({"source_note_id": note, "excerpt": "retained copy"}), other),
            connection=conn,
        )
    item = {
        "note_id": note,
        "incarnation_id": selection.items[0][1],
        "include_active_copies": True,
        "expected_head": {"object_revision": 1},
    }
    with sync.conflict_resolution_transaction(dataset) as conn:
        with (
            pytest.raises(SyncStoreError, match="scope_unverified"),
            fence_selection(h.service, {"owner_id": recovery.OWNER, "dataset_id": dataset}, [item], connection=conn),
        ):
            pytest.fail("The independent dataset still has a published copy")
    assert ledger.recover(genesis).head == genesis


def test_indexed_local_note_loses_manifests_and_queues_only_its_opaque_vectors(enrolled, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.notes_purge_cleanup import semantic_disposal_pending
    from tldw_Server_API.tests.Notes_Graph.unit import test_semantic_store as semantic

    h, dataset, ledger, genesis, selection, note, survivor = _captured(enrolled, monkeypatch)
    db = h.chacha_db
    monkeypatch.setattr(semantic, "DATASET_ID", dataset)
    _, generation = semantic._create_resolved_generation(db)
    with db.transaction() as conn:
        for bound in (note, survivor):
            dirty = db.note_semantic_store.mark_note_dirty(
                tx=conn,
                dataset_id=dataset,
                note_id=bound,
                content_version=1,
                content_fingerprint=semantic.CONTENT_V1,
                now=semantic.NOW,
            )
            conn.execute(
                "INSERT INTO note_semantic_chunks(chunk_id,owner_user_id,dataset_id,generation_id,note_id,"
                "content_version,ordinal,field,start_offset,end_offset,chunk_fingerprint,normalization_version,chunker_version) "
                "VALUES(?,?,?,?,?,1,0,'content',0,4,?,'v1','v1')",
                ("vector-" + bound, recovery.OWNER, dataset, generation.id, bound, semantic.CONTENT_V1),
            )
            assert db.note_semantic_store.publish_note_manifest(
                owner_user_id=recovery.OWNER,
                dataset_id=dataset,
                generation_id=generation.id,
                note_id=bound,
                claimed_dirty_generation=dirty.dirty_generation,
                content_version=1,
                manifest={"chunk_count": 1, "manifest_hash": "synthetic"},
                now=semantic.NOW,
            )
    ledger.append(genesis, "consent", selection)
    h.service.notes_deletion_home.require_ready(recovery.OWNER, dataset)
    conn = db.get_connection()
    assert db.get_note_by_id(note, include_deleted=True) is None
    assert [r["note_id"] for r in conn.execute("SELECT note_id FROM note_semantic_chunks")] == [survivor]
    assert tuple(
        conn.execute("SELECT published_note_count,published_chunk_count FROM note_semantic_generations").fetchone()
    ) == (1, 1)
    assert [r["vector_id"] for r in conn.execute("SELECT vector_id FROM note_semantic_obsolete_vectors")] == [
        "vector-" + note
    ]
    assert semantic_disposal_pending(h.service, dataset, [note])
    assert not semantic_disposal_pending(h.service, dataset, [survivor])


def test_unacknowledged_replica_cannot_pull_until_its_reservation_is_installed(enrolled, monkeypatch):
    h, dataset, ledger, genesis, selection, _, _ = _captured(enrolled, monkeypatch)
    ledger.append(genesis, "one-consent", selection)
    result = recovery.read(h.client, dataset)
    assert result.status_code == 409
    assert result.json()["detail"]["error_code"] in {"notes_purge_peer_unsupported", "notes_purge_barriers_required"}


def test_product_recreation_before_consent_cannot_erase_the_replacement(enrolled, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.notes_purge_cleanup import fence_selection
    from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError

    h, dataset, _, _, selection, note, _ = _captured(enrolled, monkeypatch)
    assert h.chacha_db.delete_note(note, hard_delete=True)
    h.chacha_db.add_note("Private original", "unpublished sample", note_id=note)
    scope = {"owner_id": recovery.OWNER, "dataset_id": dataset, "dataset_generation": "original"}
    item = {
        "note_id": note,
        "incarnation_id": selection.items[0][1],
        "include_active_copies": True,
        "expected_head": {"object_revision": 1},
    }
    with h.service.store.db.conflict_resolution_transaction(dataset) as conn:
        with (
            pytest.raises(SyncStoreError, match="scope_unverified"),
            fence_selection(h.service, scope, [item], connection=conn),
        ):
            pytest.fail("Unowned replacement reached irreversible commit")
    assert h.chacha_db.get_note_by_id(note)["content"] == "unpublished sample"


def test_unrelated_successor_receipt_cannot_claim_a_recreated_first_link_product(enrolled, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.notes_purge_cleanup import fence_selection
    from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError

    h, dataset, _, _, selection, note, _ = _captured(enrolled, monkeypatch)
    db = h.chacha_db
    assert db.delete_note(note, hard_delete=True)
    db.add_note("Private original", "unpublished sample", note_id=note)
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO notes_sync_first_create_receipts(owner_user_id,note_id,receipt) VALUES(?,?,?)",
            (recovery.OWNER, note, "captured-successor-v1:" + "a" * 64),
        )
    item = {
        "note_id": note,
        "incarnation_id": selection.items[0][1],
        "include_active_copies": True,
        "expected_head": {"object_revision": 1},
    }
    with h.service.store.db.conflict_resolution_transaction(dataset) as conn:
        with (
            pytest.raises(SyncStoreError, match="scope_unverified"),
            fence_selection(h.service, {"owner_id": recovery.OWNER, "dataset_id": dataset}, [item], connection=conn),
        ):
            pytest.fail("A successor marker without its original publication was trusted")


def test_pull_loaded_before_acceptance_cannot_serve_a_selected_body(enrolled, monkeypatch):
    h, dataset, ledger, genesis, selection, note, _ = _captured(enrolled, monkeypatch)
    original = h.service.pull

    def accept_before_response(**kwargs):
        result = original(**kwargs)
        assert note in {row.object_id for row in result.envelopes}
        ledger.append(genesis, "one-consent", selection)
        return result

    monkeypatch.setattr(h.service, "pull", accept_before_response)
    response = recovery.read(h.client, dataset)
    assert response.status_code == 503
    assert "unpublished sample" not in response.text


def test_in_flight_edit_cannot_append_after_the_external_purge_wins(enrolled, monkeypatch):
    h, dataset, ledger, genesis, selection, note, survivor = _captured(enrolled, monkeypatch)
    store = h.service.store
    head = store.get_current_head(dataset, "notes.note", note)
    assert head
    envelope = recovery._note_envelope(
        dataset_id=dataset,
        object_id=note,
        stable_key="note:" + note,
        object_revision=2,
        base_server_cursor=head.server_cursor,
        base_object_revision=head.object_revision,
        base_object_hash=head.payload_hash,
    )
    original = store.insert_envelope
    accepted = []

    def decision_between_preflight_and_append(item, *args, **kwargs):
        accepted.append(ledger.append(genesis, "consent", selection))
        h.service.notes_deletion_home.require_ready(recovery.OWNER, dataset)
        return original(item, *args, **kwargs)

    body = {"dataset_id": dataset, "device_id": "device-a", "envelopes": [envelope]}
    with monkeypatch.context() as mp:
        mp.setattr(store, "insert_envelope", decision_between_preflight_and_append)
        first_response = h.client.post(recovery.BASE + "/push", json=body)
    assert len(accepted) == 1
    assert first_response.status_code == 503 or first_response.json()["rejected"][0]["error_code"] == "note_purged"
    retry = h.client.post(recovery.BASE + "/push", json=body)
    assert retry.status_code == 200, retry.text
    assert retry.json()["rejected"][0]["error_code"] == "note_purged"
    assert not store.db.execute("SELECT 1 FROM sync_envelopes WHERE dataset_id=? AND entity_id=?", (dataset, note)).rows
    assert h.chacha_db.get_note_by_id(note, include_deleted=True) is None
    assert h.chacha_db.get_note_by_id(survivor)


@pytest.mark.integration
def test_postgres_owner_trigger_and_cleanup_hold_the_product_lock(
    enrolled, pg_database_config, pg_temp_db, monkeypatch
):
    import psycopg

    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.notes_purge_cleanup import fence_selection

    h = enrolled[0]
    product = CharactersRAGDB(
        ":memory:", client_id=recovery.OWNER, backend=DatabaseBackendFactory.create_backend(pg_database_config)
    )
    monkeypatch.setattr(h, "chacha_db", product)
    monkeypatch.setattr(h.service.materializers["notes.note"], "note_db", product)
    try:
        h, dataset, ledger, genesis, selection, note, survivor = _captured(enrolled, monkeypatch)
        scan = {"owner_user_id": recovery.OWNER, "dataset_id": "local-unbound"}
        for note_id in (note, survivor):
            product.set_reconciliation_state(
                **scan, note_id=note_id, note_version=1, status="clean", item_count=0, warning_count=0
            )
        scope = {"owner_id": recovery.OWNER, "dataset_id": dataset, "dataset_generation": "original"}
        item = {
            "note_id": note,
            "incarnation_id": selection.items[0][1],
            "include_active_copies": True,
            "expected_head": {"object_revision": 1},
        }
        with (
            h.service.store.db.conflict_resolution_transaction(dataset) as sc,
            fence_selection(h.service, scope, [item], connection=sc),
        ):
            with psycopg.connect(pg_temp_db["dsn"]) as independent:
                with pytest.raises(psycopg.errors.LockNotAvailable):
                    independent.execute("LOCK TABLE notes IN ROW EXCLUSIVE MODE NOWAIT")
                independent.rollback()
            ledger.append(genesis, "private-consent", selection)
        h.service.notes_deletion_home.require_ready(recovery.OWNER, dataset)
        assert product.get_note_by_id(note, include_deleted=True) is None
        assert product.get_note_by_id(survivor)["content"] == "keep this"
        assert product.get_reconciliation_state(**scan, note_id=note) is None
        assert product.get_reconciliation_state(**scan, note_id=survivor)["status"] == "clean"
        with pytest.raises(Exception, match="note_purged"):
            product.add_note("stale", "stale", note_id=note)
    finally:
        product.close_connection()


def test_managed_chatbook_restore_never_mints_a_new_identity_for_a_purged_note(enrolled, monkeypatch, tmp_path):
    from tldw_Server_API.app.core.Chatbooks.chatbook_models import (
        ChatbookManifest,
        ChatbookVersion,
        ConflictResolution,
        ImportJob,
        ImportStatus,
    )
    from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService

    h, dataset, ledger, genesis, selection, note, survivor = _captured(enrolled, monkeypatch)
    archive = tmp_path / "package"
    source = archive / "content" / "notes" / f"note_{note}.md"
    source.parent.mkdir(parents=True)
    source.write_text("---\ntitle: Restored private\n---\n\nunpublished sample")
    job = ImportJob(job_id="restore", user_id=recovery.OWNER, status=ImportStatus.IN_PROGRESS, chatbook_path="local")
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    service = ChatbookService(user_id=recovery.OWNER, db=h.chacha_db)
    ledger.append(genesis, "one-consent", selection)
    service._import_notes(
        archive,
        ChatbookManifest(version=ChatbookVersion.V1, name="test", description=""),
        [note],
        ConflictResolution.RENAME,
        False,
        job,
    )
    assert job.successful_items == 0
    assert [row["id"] for row in h.chacha_db.list_notes()] == [survivor]


def test_reading_source_reconciles_even_when_it_is_the_first_request_after_restore(enrolled, monkeypatch):
    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.endpoints.reading import _ensure_note_exists_or_404

    h, _, ledger, genesis, selection, note, survivor = _captured(enrolled, monkeypatch)
    ledger.append(genesis, "one-consent", selection)
    with pytest.raises(HTTPException) as denied:
        _ensure_note_exists_or_404(h.chacha_db, note)
    assert denied.value.status_code == 404
    _ensure_note_exists_or_404(h.chacha_db, survivor)


def test_managed_archives_from_old_backup_are_withheld_while_new_exports_can_be_served(enrolled, monkeypatch, tmp_path):
    from tldw_Server_API.app.core.DB_Management import notes_purge_exports

    h, dataset, ledger, genesis, selection, _, _ = _captured(enrolled, monkeypatch)
    package = tmp_path / "historical.zip"
    package.write_bytes(b"example old archive with private text")
    initial = notes_purge_exports.epoch(h.chacha_db)
    notes_purge_exports.finish_export(h.chacha_db, package, initial)
    ledger.append(genesis, "one-consent", selection)
    with package.open("rb") as archive:
        with pytest.raises(Exception, match="Archive predates"):
            notes_purge_exports.verify_download(h.chacha_db, archive)
    epoch = notes_purge_exports.epoch(h.chacha_db)
    fresh = tmp_path / "current.zip"
    fresh.write_bytes(b"example current archive")
    notes_purge_exports.finish_export(h.chacha_db, fresh, epoch)
    with fresh.open("rb") as archive:
        notes_purge_exports.verify_download(h.chacha_db, archive)
        assert archive.read() == b"example current archive"
    fresh.write_bytes(package.read_bytes())
    with fresh.open("rb") as archive:
        with pytest.raises(Exception, match="Archive predates"):
            notes_purge_exports.verify_download(h.chacha_db, archive)


def test_private_native_tasks_and_memberships_are_removed_without_deleting_other_objects(enrolled, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.notes_purge_cleanup import fence_selection

    h, dataset, ledger, genesis, selection, note, survivor = _captured(enrolled, monkeypatch)
    db = h.chacha_db
    db.sync_note_folders(note, ["Common"])
    db.sync_note_folders(survivor, ["Common"])
    with db.transaction() as conn:
        for number, bound in enumerate((note, survivor)):
            conn.execute(
                """INSERT INTO note_tasks(owner_user_id,dataset_id,id,note_id,text,status,
                         created_at,updated_at,client_id,canonical_hash)
                         VALUES(?,?,?,?,?,'open',CURRENT_TIMESTAMP,CURRENT_TIMESTAMP,?,?)""",
                (
                    recovery.OWNER,
                    dataset,
                    f"task-{number}",
                    bound,
                    "Private task",
                    recovery.OWNER,
                    "sha256:" + "a" * 64,
                ),
            )
    scope = {"owner_id": recovery.OWNER, "dataset_id": dataset, "dataset_generation": "original"}
    item = {
        "note_id": note,
        "incarnation_id": selection.items[0][1],
        "include_active_copies": True,
        "expected_head": {"object_revision": 1},
    }
    with (
        h.service.store.db.conflict_resolution_transaction(dataset) as sc,
        fence_selection(h.service, scope, [item], connection=sc) as counts,
    ):
        assert counts["task_records"] == 1
        ledger.append(genesis, "decision", selection)
    h.service.notes_deletion_home.require_ready(recovery.OWNER, dataset)
    assert [(r["id"], r["note_id"]) for r in db.get_connection().execute("SELECT id,note_id FROM note_tasks")] == [
        ("task-1", survivor)
    ]
    assert db.get_note_folders_for_note(survivor)
    assert not db.get_note_folders_for_note(note)


def test_native_server_origin_create_has_a_proven_incarnation_for_purge(enrolled, monkeypatch):
    from tldw_Server_API.app.core.Sync.v2.server_origin import capture_server_origin_mutation

    h, dataset, ledger, genesis, _, _, survivor = _captured(enrolled, monkeypatch)
    result = capture_server_origin_mutation(
        h.service,
        user_id=recovery.OWNER,
        domain="notes.note",
        operation="upsert",
        object_id="native",
        payload={"title": "Server", "content": "server private text"},
        source="server_api",
    )
    root = result.envelope.client_envelope_id
    ledger.append(
        genesis,
        "consent",
        NotePurgeSelection(recovery.OWNER, dataset, "original", "notes-purge-v1:native", (("native", root),)),
    )
    h.service.notes_deletion_home.require_ready(recovery.OWNER, dataset)
    assert h.chacha_db.get_note_by_id("native", include_deleted=True) is None
    assert h.chacha_db.get_note_by_id(survivor)
