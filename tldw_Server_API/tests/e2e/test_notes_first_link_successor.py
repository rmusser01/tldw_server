"""First-successor product races following real source-verified Notes capture."""

import pytest

from tldw_Server_API.app.core.Sync.v2.materializers.notes import NotesMaterializer
from tldw_Server_API.tests.e2e import test_chatbook_sync_v2_restore as transport
from tldw_Server_API.tests.e2e import test_notes_first_link_inventory as inventory

pytest_plugins = ["tldw_Server_API.tests._plugins.postgres"]

harness = transport.harness
registered = inventory.registered


def _successor(h, scope, action):
    db = h.chacha_db
    note_id = db.add_note("Source title", "Source body", note_id="note-1")
    if action == "restore":
        db.soft_delete_note(note_id, expected_version=1)
    else:
        db.update_note(note_id, {"content": "Retained version two"}, expected_version=1)
    res = h.client.post("/api/v1/sync/notes/first-link-capture", json=scope)
    assert res.status_code == 200 and res.json()["counts"]["captured"] == 1
    state = h.service.store.get_object_state(scope["dataset_id"], "notes.note", note_id)
    assert state.object_revision == 2
    args = {"routing_metadata": {"restore_intent": True}} if action == "restore" else {}
    if action == "delete":
        args.update(operation="tombstone", deleted=True, payload={"deleted": True})
    return transport._note_envelope(
        **scope,
        **args,
        client_envelope_id=f"next-{action}",
        object_revision=3,
        base_object_revision=2,
        base_server_cursor=state.latest_server_cursor,
        base_object_hash=state.object_hash,
    )


@pytest.mark.parametrize("action", ["upsert", "delete", "restore"])
def test_native_change_after_append_survives_first_projection(harness, registered, action, monkeypatch):
    wire = _successor(harness, registered, action)
    db = harness.chacha_db
    project = NotesMaterializer.project_product
    changed = {}

    def native_write_before_projection(materializer, envelope, **kwargs):
        # A committed native write after append, including source edits that kept the same version.
        assert (
            harness.service.store.get_current_head(registered["dataset_id"], "notes.note", "note-1").server_cursor
            == envelope.server_cursor
        )
        with db.transaction() as conn:
            conn.execute(
                "UPDATE notes SET content=?, version=? WHERE id=?",
                ("Native preserved body", 3 if action == "upsert" else 2, "note-1"),
            )
        changed.update(db.get_note_by_id("note-1", include_deleted=True))
        return project(materializer, envelope, **kwargs)

    monkeypatch.setattr(NotesMaterializer, "project_product", native_write_before_projection)
    result = transport._push_dataset(harness.client, **registered, envelopes=[wire])
    assert changed and db.get_note_by_id("note-1", include_deleted=True) == changed
    assert result["conflicts"] and not result["accepted"]
    state = harness.service.store.get_object_state(registered["dataset_id"], "notes.note", "note-1")
    assert state.object_revision == 2


@pytest.mark.parametrize("action", ["upsert", "delete", "restore"])
def test_first_successor_retry_checks_its_committed_physical_postimage(harness, registered, action, monkeypatch):
    wire = _successor(harness, registered, action)
    db = harness.chacha_db
    project = NotesMaterializer.project_product
    with monkeypatch.context() as patch:

        def lose_state_commit(materializer, envelope, **kwargs):
            project(materializer, envelope, **kwargs)
            raise RuntimeError("lost Sync checkpoint after product commit")

        patch.setattr(NotesMaterializer, "project_product", lose_state_commit)
        transport._push_dataset(harness.client, **registered, envelopes=[wire])
    projected = db.get_note_by_id("note-1", include_deleted=True)
    assert projected["version"] == 3
    assert bool(projected["deleted"]) == (action == "delete")
    assert harness.service.store.get_object_state(registered["dataset_id"], "notes.note", "note-1").object_revision == 2
    retry = transport._push_dataset(harness.client, **registered, envelopes=[wire])
    assert not retry["rejected"], str(retry["rejected"])
    assert retry["accepted"] and retry["accepted"][0]["apply_status"] == "applied", retry
    assert db.get_note_by_id("note-1", include_deleted=True) == projected


@pytest.mark.parametrize("substitution", ["different-receipt", "same-version-new-bytes", "same-id-replacement"])
def test_first_successor_cannot_reuse_a_different_physical_witness(harness, registered, substitution, monkeypatch):
    wire = _successor(harness, registered, "upsert")
    db = harness.chacha_db
    if substitution == "different-receipt":
        with db.transaction() as conn:
            conn.execute(
                "UPDATE notes_sync_first_create_receipts SET receipt=? WHERE note_id=? AND owner_user_id=?",
                ("first-create-of-another-envelope", "note-1", db.client_id),
            )
    else:
        with monkeypatch.context() as patch:

            def lose_checkpoint(*args, **kwargs):
                raise RuntimeError("lost Sync checkpoint after product commit")

            patch.setattr(harness.service.store, "upsert_object_state", lose_checkpoint)
            transport._push_dataset(harness.client, **registered, envelopes=[wire])
        assert db.get_note_by_id("note-1")["version"] == 3
        if substitution == "same-version-new-bytes":
            with db.transaction() as conn:
                conn.execute("UPDATE notes SET content=? WHERE id=?", ("Replacement content version three", "note-1"))
        else:
            assert db.note_store.delete_note("note-1", expected_version=3, hard_delete=True)
            db.add_note(wire["payload"]["title"], wire["payload"]["content"], note_id="note-1")
            with db.transaction() as conn:
                conn.execute("UPDATE notes SET version=3 WHERE id=?", ("note-1",))
    retained = db.get_note_by_id("note-1")
    retry = transport._push_dataset(harness.client, **registered, envelopes=[wire])
    assert retry["conflicts"] and not retry["accepted"], retry
    assert db.get_note_by_id("note-1") == retained
    if substitution == "different-receipt":
        with db.transaction() as conn:
            assert (
                conn.execute(
                    "SELECT receipt FROM notes_sync_first_create_receipts WHERE note_id=?", ("note-1",)
                ).fetchone()["receipt"]
                == "first-create-of-another-envelope"
            )


@pytest.mark.integration
def test_postgres_first_successor_holds_the_source_row_through_projection(
    harness, registered, pg_database_config, pg_temp_db, monkeypatch
):
    import psycopg

    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(":memory:", client_id="user-1", backend=backend)
    monkeypatch.setattr(harness, "chacha_db", db)
    monkeypatch.setattr(harness.service.materializers["notes.note"], "note_db", db)
    try:
        wire = _successor(harness, registered, "upsert")
        ordinary_write = db.upsert_note_from_sync
        lock_checked = []

        def check_lock_then_write(**kwargs):
            with psycopg.connect(pg_temp_db["dsn"]) as independent:
                with pytest.raises(psycopg.errors.LockNotAvailable):
                    independent.execute("SELECT id FROM notes WHERE id=%s FOR UPDATE NOWAIT", ("note-1",))
                independent.rollback()
            lock_checked.append(True)
            return ordinary_write(**kwargs)

        monkeypatch.setattr(db, "upsert_note_from_sync", check_lock_then_write)
        with monkeypatch.context() as interrupted:

            def lose_checkpoint(*args, **kwargs):
                raise RuntimeError("lost Sync checkpoint after PostgreSQL commit")

            interrupted.setattr(harness.service.store, "upsert_object_state", lose_checkpoint)
            transport._push_dataset(harness.client, **registered, envelopes=[wire])
        committed = db.get_note_by_id("note-1")
        assert committed["version"] == 3
        assert (
            harness.service.store.get_object_state(registered["dataset_id"], "notes.note", "note-1").object_revision
            == 2
        )
        result = transport._push_dataset(harness.client, **registered, envelopes=[wire])
        assert result["accepted"] and result["accepted"][0]["apply_status"] == "applied", result
        assert lock_checked == [True]
        assert db.get_note_by_id("note-1") == committed
    finally:
        db.close_connection()
        backend.get_pool().close_all()


def test_retry_after_a_newer_applied_edit_returns_only_the_historical_ack(harness, registered):
    wire = _successor(harness, registered, "restore")
    first = transport._push_dataset(harness.client, **registered, envelopes=[wire])
    historical = first["accepted"][0]
    before = harness.service.store.get_object_state(registered["dataset_id"], "notes.note", "note-1")
    newer = transport._note_envelope(
        **registered,
        client_envelope_id="newer-edit",
        client_sequence=2,
        object_revision=4,
        base_object_revision=3,
        base_server_cursor=before.latest_server_cursor,
        base_object_hash=before.object_hash,
        payload={"title": "Newest title", "content": "Newer valid edit"},
        payload_hash="sha256:newer",
    )
    applied = transport._push_dataset(harness.client, **registered, envelopes=[newer])
    assert applied["accepted"][0]["apply_status"] == "applied"
    latest = harness.chacha_db.get_note_by_id("note-1", include_deleted=True)
    assert latest["content"] == "Newer valid edit" and latest["version"] == 4
    retry = transport._push_dataset(harness.client, **registered, envelopes=[wire])
    assert retry["accepted"] == [historical]
    assert harness.chacha_db.get_note_by_id("note-1", include_deleted=True) == latest
    state = harness.service.store.get_object_state(registered["dataset_id"], "notes.note", "note-1")
    assert state.latest_server_cursor == applied["accepted"][0]["server_cursor"]


def test_first_successor_refuses_identical_recreated_source(harness, registered):
    wire = _successor(harness, registered, "upsert")
    db = harness.chacha_db
    old = db.get_note_by_id("note-1")
    # Replacement has the exact prior bytes and timestamps, under the same portable ID.
    with db.transaction() as conn:
        conn.execute("DELETE FROM notes WHERE id=?", ("note-1",))
        conn.execute(
            "INSERT INTO notes(id,title,content,created_at,last_modified,deleted,client_id,version,conversation_id,message_id) VALUES(?,?,?,?,?,?,?,?,?,?)",
            tuple(
                old[k]
                for k in (
                    "id",
                    "title",
                    "content",
                    "created_at",
                    "last_modified",
                    "deleted",
                    "client_id",
                    "version",
                    "conversation_id",
                    "message_id",
                )
            ),
        )
    assert db.get_note_by_id("note-1") == old
    result = transport._push_dataset(harness.client, **registered, envelopes=[wire])
    assert result["conflicts"] and not result["accepted"]
    assert db.get_note_by_id("note-1") == old


def test_claim_survives_failed_append_and_an_unjournaled_edit_on_same_physical_row(harness, registered):
    from tldw_Server_API.app.core.Sync.v2.notes_provenance import source_note_payload

    db = harness.chacha_db
    note_id = db.add_note("Unjournaled", "Before")

    def verify(dataset, claim):
        row = db.get_note_by_id(note_id)
        return db.note_store.verify_first_link_source(
            dataset_id=dataset,
            note_id=note_id,
            version=row["version"],
            deleted=False,
            payload=source_note_payload(row),
            claim=claim,
        )

    dataset = registered["dataset_id"]
    assert not verify(dataset, False)
    row = db.get_note_by_id(note_id)
    expected = {"version": row["version"], "deleted": False, "payload": source_note_payload(row)}
    for mismatch in (
        {"version": 25},
        {"deleted": True},
        {"payload": {**expected["payload"], "conversation_id": "absent-parent"}},
        {"payload": {**expected["payload"], "extra": "not-captured"}},
    ):
        assert not db.note_store.verify_first_link_source(
            dataset_id=dataset, note_id=note_id, claim=True, **(expected | mismatch)
        )
        assert not verify(dataset, False)
    assert verify(dataset, True)
    assert not verify("another-dataset", True)
    # Source claim committed, then journal append failed. Native edits remain possible.
    db.update_note(note_id, {"content": "After"}, expected_version=1)
    changed = db.get_note_by_id(note_id)
    assert verify(dataset, True)
    res = harness.client.post("/api/v1/sync/notes/first-link-capture", json=registered)
    assert res.status_code == 200 and res.json()["counts"]["captured"] == 1, res.text
    assert harness.service.store.get_current_head(dataset, "notes.note", note_id).object_revision == 2
    assert db.get_note_by_id(note_id) == changed
