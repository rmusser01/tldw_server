"""Recovery of pre-transactional Sync conflict-resolution attempts on both stores."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.Sync.v2.models import PERSONAL_CONTEXT_SYNC_DOMAINS
from tldw_Server_API.tests.Sync import test_sync_v2_service as cases
from tldw_Server_API.tests.Sync.test_sync_v2_endpoints import _client_for_service


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def database(request, tmp_path):
    """Give each case its own native Sync database across simulated service restarts."""
    if request.param == "sqlite":
        return SyncDatabase(sqlite_path=tmp_path / "sync.db")
    backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    request.addfinalizer(backend.get_pool().close_all)
    return SyncDatabase(backend=backend)


def service(database, materializer):
    registry = cases.SyncAdapterRegistry(
        [
            cases.StaticSyncAdapter(
                domain="notes.note",
                supported_adapter_versions={1},
                outcomes={
                    "blocked": cases.AdapterConflict(
                        client_envelope_id="blocked",
                        domain="notes.note",
                        entity_id="note-1",
                        conflict_type="version_divergence",
                    ),
                },
            )
        ]
    )
    return cases.SyncV2Service(
        store=cases.SyncV2Store(database),
        adapters=registry,
        materializers={"notes.note": materializer},
        clock=cases._clock,
        id_factory=lambda prefix: f"{prefix}-generated",
        settings=cases.SyncV2Settings(server_trusted_encryption=cases._ready_encryption()),
    )


def legacy_claim(database, action, *, device="device-1", notes=None):
    materializer = cases._CountingMaterializer()
    srv = service(database, materializer)
    cases._register_devices(srv, "user-1", "device-1", "device-2")
    srv.enroll_dataset(user_id="user-1", dataset_id="dataset-1", domains=["notes.note"])
    source = cases._m1_note_envelope(client_envelope_id="blocked", object_revision=1)
    pushed = srv.push(user_id="user-1", dataset_id="dataset-1", device_id="device-1", envelopes=[source])
    cid = pushed.conflicts[0].conflict_id
    srv.store.claim_conflict_resolution(
        cid, dataset_id="dataset-1", resolved_by_device_id=device, resolution_action=action, resolution_notes=notes
    )
    envelope = (
        None
        if action == "skip"
        else cases._m1_note_envelope(
            client_envelope_id="chosen",
            client_sequence=2,
            object_revision=1,
            object_id="copy" if action == "duplicate_rename" else "note-1",
            payload={"title": "Decision", "content": "Recovered note"},
            payload_hash="sha256:chosen",
        )
    )
    return (
        srv,
        materializer,
        {
            "user_id": "user-1",
            "dataset_id": "dataset-1",
            "conflict_id": cid,
            "action": action,
            "resolved_by_device_id": device,
            "notes": notes,
            "resolution_envelope": envelope,
        },
    )


def test_batch_preparation_rejects_an_envelopeless_skip_before_reservation(database):
    """A skip can be finalized, but has no journal entry for the reservation step."""
    srv, _, args = legacy_claim(database, "skip")
    with pytest.raises(cases.SyncStoreError, match="reservation requires a resolution envelope"):
        srv.resolve_conflict(**args, _prepare_only=True)
    assert srv.resolve_conflict(**args).status == "dismissed"


@pytest.mark.parametrize("phase", ["claim", "append", "projection"])
@pytest.mark.parametrize("action", ["overwrite", "duplicate_rename"])
def test_retry_recovers_exact_legacy_decision_once(database, action, phase):
    srv, materializer, args = legacy_claim(database, action)
    if phase != "claim":
        appended = srv.store.insert_envelope(args["resolution_envelope"])
        if phase == "projection":
            assert srv._materialize_envelope(appended).status == "applied"
    restarted = service(database, materializer)
    result = restarted.resolve_conflict(**args)
    events = restarted.store.list_envelopes_after("dataset-1", 0, status=None)
    assert [e.client_envelope_id for e in events] == ["blocked", "chosen"]
    assert events[1].apply_status == "applied" and events[1].envelope_id == result.resolved_by_envelope_id
    assert restarted.resolve_conflict(**args) == result
    assert result.status == "resolved" and materializer.calls == 1
    for changed in (
        replace(args["resolution_envelope"], payload={"title": "different"}),
        replace(args["resolution_envelope"], client_envelope_id="different"),
        replace(args["resolution_envelope"], client_envelope_id="different", client_sequence=3),
    ):
        with pytest.raises(cases.SyncStoreError):
            restarted.resolve_conflict(
                **{**args, "resolution_envelope": changed, "resolved_by_envelope_id": result.resolved_by_envelope_id}
            )
    assert materializer.calls == 1


@pytest.mark.parametrize("device", ["device-1", None])
def test_private_owner_recovers_skip_and_mismatches_cannot_change_it(database, device):
    _, materializer, args = legacy_claim(database, "skip", device=device, notes="mine")
    restarted = service(database, materializer)
    for other in ({"resolved_by_device_id": "device-2"}, {"notes": "another"}, {"user_id": "other"}):
        with pytest.raises(cases.SyncStoreError):
            restarted.resolve_conflict(**{**args, **other})
    result = restarted.resolve_conflict(**args)
    assert result.status == "dismissed" and restarted.resolve_conflict(**args) == result
    assert materializer.calls == 0


def test_matching_restart_never_adopts_another_envelope(database):
    srv, materializer, args = legacy_claim(database, "duplicate_rename")
    target = args["resolution_envelope"]
    other = replace(target, object_id="other", client_envelope_id="other", client_sequence=3)
    srv.store.insert_envelope(other)
    with pytest.raises(cases.SyncStoreError):
        service(database, materializer).resolve_conflict(**args)
    assert srv.store.get_conflict(args["conflict_id"]).status == "unresolved"
    assert materializer.calls == 0


def test_concurrent_retries_share_one_resolution(database):
    srv, materializer, args = legacy_claim(database, "overwrite")
    barrier = Barrier(2)

    def retry():
        restarted = service(database, materializer)
        barrier.wait(timeout=10)
        return restarted.resolve_conflict(**args)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = [future.result(timeout=20) for future in (pool.submit(retry), pool.submit(retry))]
    assert first == second and first.status == "resolved"
    assert len(srv.store.list_envelopes_after("dataset-1", 0, status=None)) == 2
    assert materializer.calls == 1


@pytest.mark.parametrize("entrypoint", ["single", "batch"])
def test_interrupted_recovery_keeps_its_digest_and_rolls_back_sync_writes(database, entrypoint, monkeypatch):
    srv, materializer, args = legacy_claim(database, "overwrite")
    target = args["resolution_envelope"]
    cid = args["conflict_id"]

    def resolve(server, decision):
        if entrypoint == "single":
            return server.resolve_conflict(**{**args, "resolution_envelope": decision})
        resolved, rejected, _ = server.resolve_conflicts_batch(
            user_id="user-1",
            dataset_id="dataset-1",
            device_id="device-1",
            resolutions=[(cid, "overwrite", decision, None, None, None)],
        )
        if rejected:
            raise cases.SyncStoreError("batch rejected")
        return resolved[0][1]

    with monkeypatch.context() as fail:

        def interrupted(*args, **kwargs):
            raise KeyboardInterrupt("simulated process exit before product projection")

        fail.setattr(srv, "_materialize_envelope", interrupted)
        with pytest.raises(KeyboardInterrupt):
            resolve(srv, target)
    assert [e.client_envelope_id for e in srv.store.list_envelopes_after("dataset-1", 0, status=None)] == ["blocked"]
    claim = database.execute("SELECT resolution_attempt_digest FROM sync_conflicts WHERE conflict_id=?", (cid,)).rows[0]
    assert len(claim["resolution_attempt_digest"]) == 64
    restarted = service(database, materializer)
    with pytest.raises(cases.SyncStoreError):
        restarted.store.release_conflict_resolution_claim(
            cid,
            dataset_id="dataset-1",
            resolved_by_device_id="device-1",
            resolution_action="overwrite",
        )
    with pytest.raises(cases.SyncStoreError):
        resolve(restarted, replace(target, payload={"title": "new decision"}))
    assert resolve(restarted, target).status == "resolved"
    assert materializer.calls == 1


def test_one_historical_append_cannot_satisfy_two_open_claims(database):
    srv, materializer, args = legacy_claim(database, "duplicate_rename")
    other = srv.store.insert_envelope(
        cases._m1_note_envelope(
            client_envelope_id="blocked-also",
            object_id="another-source",
            client_sequence=9,
            status="conflict",
        )
    )
    second = srv.store.insert_conflict(
        cases.SyncConflictCreate(
            conflict_id="second",
            dataset_id="dataset-1",
            domain="notes.note",
            entity_id=other.object_id,
            conflict_type="version_divergence",
            local_envelope_id=other.client_envelope_id,
            server_sequence=other.server_cursor,
        )
    )
    srv.store.claim_conflict_resolution(
        second.conflict_id,
        dataset_id="dataset-1",
        resolved_by_device_id="device-1",
        resolution_action="duplicate_rename",
    )
    srv.store.insert_envelope(args["resolution_envelope"])
    with pytest.raises(cases.SyncStoreError, match="ambiguous"):
        srv.resolve_conflict(**args)
    assert materializer.calls == 0 and srv.store.get_conflict(args["conflict_id"]).status == "unresolved"


def test_shared_device_less_legacy_decision_cannot_be_attributed(database):
    srv, materializer, args = legacy_claim(database, "skip", device=None)
    database.execute(
        "UPDATE sync_datasets SET scope_type='workspace', workspace_id='team' WHERE dataset_id='dataset-1'"
    )
    srv.workspace_access_checker = lambda *args: True
    for actor in ("user-1", "collaborator"):
        with pytest.raises(cases.SyncStoreError, match="legacy device"):
            srv.resolve_conflict(**{**args, "user_id": actor})
    assert materializer.calls == 0 and srv.store.get_conflict(args["conflict_id"]).status == "unresolved"


def test_mounted_batch_resumes_persisted_claim_after_schema_upgrade(database):
    srv, materializer, args = legacy_claim(database, "overwrite")
    # Reopen the pre-change schema with the historical partial claim and its accepted envelope.
    srv.store.insert_envelope(args["resolution_envelope"])
    database.execute("ALTER TABLE sync_conflicts DROP COLUMN resolution_attempt_digest")
    restarted = service(SyncDatabase(backend=database.backend), materializer)
    target = asdict(args["resolution_envelope"])
    with _client_for_service(restarted) as client:
        request = {
            "dataset_id": "dataset-1",
            "device_id": "device-1",
            "resolutions": [
                {
                    "conflict_id": args["conflict_id"],
                    "action": "overwrite",
                    "resolution_envelope": target,
                }
            ],
        }
        first = client.post("/api/v1/sync/conflicts/resolve", json=request)
        again = client.post("/api/v1/sync/conflicts/resolve", json=request)
    assert first.status_code == 200, first.text
    assert first.json()["rejected"] == [] and len(first.json()["resolved"]) == 1
    assert again.json() == first.json()
    assert materializer.calls == 1


def test_bad_server_link_does_not_pin_a_claim_without_an_append(database):
    srv, materializer, args = legacy_claim(database, "overwrite")
    with pytest.raises(cases.SyncStoreError, match="identity does not match"):
        srv.resolve_conflict(**args, resolved_by_envelope_id="srv_env_stale")
    row = database.execute(
        "SELECT resolution_attempt_digest FROM sync_conflicts WHERE conflict_id=?", (args["conflict_id"],)
    ).rows[0]
    assert row["resolution_attempt_digest"] is None and materializer.calls == 0
    assert srv.resolve_conflict(**args).status == "resolved"


@pytest.mark.parametrize("entrypoint", ["single", "batch"])
@pytest.mark.parametrize("previous", ["fresh", "legacy"])
def test_notes_product_commit_before_sync_checkpoint_requires_the_original_decision(
    database, tmp_path, monkeypatch, previous, entrypoint
):
    srv, _, args = legacy_claim(database, "duplicate_rename")
    cid = args["conflict_id"]
    if previous == "fresh":
        srv.store.release_conflict_resolution_claim(
            cid, dataset_id="dataset-1", resolved_by_device_id="device-1", resolution_action="duplicate_rename"
        )
    notes_db = cases.CharactersRAGDB(db_path=str(tmp_path / "product.db"), client_id="user-1")
    materializer = cases.NotesMaterializer(notes_db)
    original = args["resolution_envelope"]

    def resolve(target):
        restarted = service(database, materializer)
        if entrypoint == "single":
            return restarted.resolve_conflict(**{**args, "resolution_envelope": target})
        resolved, rejected, _ = restarted.resolve_conflicts_batch(
            user_id="user-1",
            dataset_id="dataset-1",
            device_id="device-1",
            resolutions=[(cid, "duplicate_rename", target, None, None, None)],
        )
        if rejected:
            raise cases.SyncStoreError("batch rejected")
        return resolved[0][1]

    def crash(*_args, **_kwargs):
        raise KeyboardInterrupt("process exit after the product transaction")

    with monkeypatch.context() as fail:
        fail.setattr(cases.SyncV2Store, "upsert_object_state", crash)
        with pytest.raises(KeyboardInterrupt):
            resolve(original)
    assert notes_db.get_note_by_id("copy")["version"] == 1
    assert [e.client_envelope_id for e in srv.store.list_envelopes_after("dataset-1", 0, status=None)] == ["blocked"]
    other = replace(original, client_envelope_id="other-attempt", client_sequence=3, object_id="other-copy")
    with pytest.raises(cases.SyncStoreError):
        resolve(other)
    assert notes_db.get_note_by_id("other-copy") is None
    resolved = resolve(original)
    assert resolve(original) == resolved and resolved.status == "resolved"
    assert notes_db.get_note_by_id("copy")["version"] == 1
    assert [e.client_envelope_id for e in srv.store.list_envelopes_after("dataset-1", 0, status=None)] == [
        "blocked",
        "chosen",
    ]


def test_resolution_envelope_is_reserved_by_one_conflict_before_product_writes(database, monkeypatch):
    srv, materializer, args = legacy_claim(database, "duplicate_rename")
    other = srv.store.insert_envelope(
        cases._m1_note_envelope(
            client_envelope_id="blocked-also",
            object_id="another-source",
            client_sequence=9,
            status="conflict",
        )
    )
    second = srv.store.insert_conflict(
        cases.SyncConflictCreate(
            conflict_id="second",
            dataset_id="dataset-1",
            domain="notes.note",
            entity_id=other.object_id,
            conflict_type="version_divergence",
            local_envelope_id=other.client_envelope_id,
            server_sequence=other.server_cursor,
        )
    )
    srv.store.claim_conflict_resolution(
        second.conflict_id,
        dataset_id="dataset-1",
        resolved_by_device_id="device-1",
        resolution_action="duplicate_rename",
    )

    def crash(*_args, **_kwargs):
        raise KeyboardInterrupt("product boundary")

    with monkeypatch.context() as fail:
        fail.setattr(srv, "_materialize_envelope", crash)
        with pytest.raises(KeyboardInterrupt):
            srv.resolve_conflict(**args)
        with pytest.raises(cases.SyncStoreError):
            srv.resolve_conflict(**{**args, "conflict_id": second.conflict_id})
    first = srv.resolve_conflict(**args)
    with pytest.raises(cases.SyncStoreError):
        srv.resolve_conflict(**{**args, "conflict_id": second.conflict_id})
    assert first.status == "resolved" and materializer.calls == 1


def test_shared_device_less_terminal_replay_checks_the_authenticated_actor(database):
    srv, _, args = legacy_claim(database, "skip", device=None)
    srv.store.release_conflict_resolution_claim(args["conflict_id"], dataset_id="dataset-1", resolution_action="skip")
    database.execute(
        "UPDATE sync_datasets SET scope_type='workspace', workspace_id='team' WHERE dataset_id='dataset-1'"
    )
    srv.workspace_access_checker = lambda *args: True
    resolved = srv.resolve_conflict(**args)
    assert srv.resolve_conflict(**args) == resolved
    with pytest.raises(cases.SyncStoreError):
        srv.resolve_conflict(**{**args, "user_id": "collaborator"})


@pytest.mark.parametrize("through", ["resolution", "push"])
@pytest.mark.parametrize("key", ["client_id", "device_sequence", "object_head"])
def test_competing_writes_cannot_consume_either_reserved_journal_identity(database, monkeypatch, through, key):
    srv, materializer, args = legacy_claim(database, "duplicate_rename")
    cid = args["conflict_id"]
    srv.store.release_conflict_resolution_claim(
        cid, dataset_id="dataset-1", resolved_by_device_id="device-1", resolution_action="duplicate_rename"
    )
    other_source = srv.store.insert_envelope(
        cases._m1_note_envelope(
            client_envelope_id="other-source",
            object_id="second-source",
            client_sequence=9,
            status="conflict",
        )
    )
    other = srv.store.insert_conflict(
        cases.SyncConflictCreate(
            conflict_id="second",
            dataset_id="dataset-1",
            domain="notes.note",
            entity_id=other_source.object_id,
            conflict_type="version_divergence",
            local_envelope_id=other_source.client_envelope_id,
            server_sequence=other_source.server_cursor,
        )
    )

    def crash(*_args, **_kwargs):
        raise KeyboardInterrupt("product boundary")

    with monkeypatch.context() as fail:
        fail.setattr(srv, "_materialize_envelope", crash)
        with pytest.raises(KeyboardInterrupt):
            srv.resolve_conflict(**args)
    target = args["resolution_envelope"]
    competing = replace(
        target,
        client_envelope_id=target.client_envelope_id if key == "client_id" else "new-client-id",
        client_sequence=target.client_sequence if key == "device_sequence" else 3,
        object_id=target.object_id if key == "object_head" else "other-copy",
        payload={"title": "Other", "content": "content"},
        payload_hash="sha256:other",
    )
    if through == "resolution":
        with pytest.raises(cases.SyncStoreError):
            srv.resolve_conflict(**{**args, "conflict_id": other.conflict_id, "resolution_envelope": competing})
        assert srv.store.resolution_attempt_digest(other.conflict_id) is None
    else:
        outcome = srv.push(user_id="user-1", dataset_id="dataset-1", device_id="device-1", envelopes=[competing])
        assert not outcome.accepted and len(outcome.rejected) == 1
    assert srv.resolve_conflict(**args).status == "resolved"
    assert materializer.calls == 1


def test_missing_materializer_preserves_the_option_to_skip(database):
    srv, _, args = legacy_claim(database, "duplicate_rename")
    srv.store.release_conflict_resolution_claim(
        args["conflict_id"],
        dataset_id="dataset-1",
        resolved_by_device_id="device-1",
        resolution_action="duplicate_rename",
    )
    srv.materializers.clear()
    with pytest.raises(cases.SyncStoreError, match="not applied"):
        srv.resolve_conflict(**args)
    assert srv.resolve_conflict(**{**args, "action": "skip", "resolution_envelope": None}).status == "dismissed"


def test_mixed_batch_requires_personal_context_authorization_before_reserving_notes(database):
    srv, _, args = legacy_claim(database, "duplicate_rename")
    database.execute(
        "INSERT INTO sync_conflicts(conflict_id,dataset_id,domain,entity_id,conflict_type,status,created_at) VALUES(?,?,?,?,?,?,?)",
        (
            "private",
            "dataset-1",
            next(iter(PERSONAL_CONTEXT_SYNC_DOMAINS)),
            "x",
            "divergence",
            "unresolved",
            "2026-01-01",
        ),
    )

    def deny(**kwargs):
        raise cases.SyncStoreError("personal_context_activation_required")

    srv.require_active_exchange = deny
    with pytest.raises(cases.SyncStoreError, match="personal_context_activation_required"):
        srv.resolve_conflicts_batch(
            user_id="user-1",
            dataset_id="dataset-1",
            device_id="device-1",
            resolutions=[
                (args["conflict_id"], "duplicate_rename", args["resolution_envelope"], None, None, None),
                ("private", "skip", None, None, None, None),
            ],
        )
    assert srv.store.resolution_attempt_digest(args["conflict_id"]) is None


@pytest.mark.parametrize("entrypoint", ["single", "batch"])
def test_confirmed_unapplied_first_attempt_releases_both_keys(database, entrypoint):
    srv, _, args = legacy_claim(database, "duplicate_rename")
    cid = args["conflict_id"]
    srv.store.release_conflict_resolution_claim(
        cid, dataset_id="dataset-1", resolved_by_device_id="device-1", resolution_action="duplicate_rename"
    )

    class ProductRollback:
        def apply(self, *_args, **_kwargs):
            return cases.MaterializationResult(status="failed", product_unchanged=True)

    srv.materializers["notes.note"] = ProductRollback()
    if entrypoint == "single":
        with pytest.raises(cases.SyncStoreError, match="not applied"):
            srv.resolve_conflict(**args)
    else:
        _, rejected, _ = srv.resolve_conflicts_batch(
            user_id="user-1",
            dataset_id="dataset-1",
            device_id="device-1",
            resolutions=[(cid, "duplicate_rename", args["resolution_envelope"], None, None, None)],
        )
        assert rejected == [0]
    assert srv.store.resolution_attempt_digest(cid) is None
    assert not database.execute(
        "SELECT client_envelope_id FROM sync_conflict_resolution_keys WHERE conflict_id=?", (cid,)
    ).rows
    assert srv.resolve_conflict(**{**args, "action": "skip", "resolution_envelope": None}).status == "dismissed"


def test_batch_resolves_a_predecessor_before_applying_the_next_write(database):
    srv, materializer, args = legacy_claim(database, "skip")
    first = args["conflict_id"]
    later = srv.store.insert_envelope(
        cases._m1_note_envelope(
            client_envelope_id="blocked-next", object_id="next", client_sequence=9, status="conflict"
        )
    )
    second = srv.store.insert_conflict(
        cases.SyncConflictCreate(
            conflict_id="second",
            dataset_id="dataset-1",
            domain="notes.note",
            entity_id=later.object_id,
            conflict_type="version_divergence",
            local_envelope_id=later.client_envelope_id,
            server_sequence=later.server_cursor,
        )
    )
    database.execute(
        "UPDATE sync_envelopes SET status='accepted',apply_status='conflict' WHERE client_envelope_id='blocked'"
    )
    target = cases._m1_note_envelope(
        client_envelope_id="choose-next", client_sequence=10, object_id="next", object_revision=1
    )
    resolved, rejected, _ = srv.resolve_conflicts_batch(
        user_id="user-1",
        dataset_id="dataset-1",
        device_id="device-1",
        resolutions=[
            (first, "skip", None, None, None, None),
            (second.conflict_id, "overwrite", target, None, None, None),
        ],
    )
    assert rejected == [] and [item.status for _, item in resolved] == ["dismissed", "resolved"]
    assert materializer.calls == 1


def test_batch_skip_preceding_retry_preserves_existing_reservation_on_unprojected_failure(
    database, tmp_path, monkeypatch
):
    srv, _, args = legacy_claim(database, "duplicate_rename")
    cid = args["conflict_id"]
    srv.store.release_conflict_resolution_claim(
        cid, dataset_id="dataset-1", resolved_by_device_id="device-1", resolution_action="duplicate_rename"
    )
    notes_db = cases.CharactersRAGDB(db_path=str(tmp_path / "product.db"), client_id="user-1")
    materializer = cases.NotesMaterializer(notes_db)
    original = args["resolution_envelope"]

    def crash(*_args, **_kwargs):
        raise KeyboardInterrupt("process exit after product commit")

    with monkeypatch.context() as fail:
        fail.setattr(cases.SyncV2Store, "upsert_object_state", crash)
        with pytest.raises(KeyboardInterrupt):
            service(database, materializer).resolve_conflict(**{**args, "resolution_envelope": original})
    digest = srv.store.resolution_attempt_digest(cid)
    assert digest is not None

    class ProductRollback:
        def apply(self, *_args, **_kwargs):
            return cases.MaterializationResult(status="failed", product_unchanged=True)

    restarted = service(database, ProductRollback())
    resolved, rejected, _ = restarted.resolve_conflicts_batch(
        user_id="user-1",
        dataset_id="dataset-1",
        device_id="device-1",
        resolutions=[
            (cid, "skip", None, None, None, None),
            (cid, "duplicate_rename", original, None, None, None),
        ],
    )
    assert resolved == [] and rejected == [0, 1]
    assert srv.store.resolution_attempt_digest(cid) == digest
    assert database.execute(
        "SELECT client_envelope_id FROM sync_conflict_resolution_keys WHERE conflict_id=?", (cid,)
    ).rows


def test_batch_duplicate_fresh_entry_releases_reservation_on_product_rollback(database):
    """Duplicate identical entries in one batch must not strand a fresh unapplied reservation."""
    srv, _, args = legacy_claim(database, "duplicate_rename")
    cid = args["conflict_id"]
    srv.store.release_conflict_resolution_claim(
        cid, dataset_id="dataset-1", resolved_by_device_id="device-1", resolution_action="duplicate_rename"
    )

    class ProductRollback:
        def apply(self, *_args, **_kwargs):
            return cases.MaterializationResult(status="failed", product_unchanged=True)

    srv.materializers["notes.note"] = ProductRollback()
    resolved, rejected, _ = srv.resolve_conflicts_batch(
        user_id="user-1",
        dataset_id="dataset-1",
        device_id="device-1",
        resolutions=[
            (cid, "duplicate_rename", args["resolution_envelope"], None, None, None),
            (cid, "duplicate_rename", args["resolution_envelope"], None, None, None),
        ],
    )
    assert resolved == [] and rejected == [0, 1]
    assert srv.store.resolution_attempt_digest(cid) is None
    assert not database.execute(
        "SELECT client_envelope_id FROM sync_conflict_resolution_keys WHERE conflict_id=?", (cid,)
    ).rows
    assert srv.resolve_conflict(**{**args, "action": "skip", "resolution_envelope": None}).status == "dismissed"


def test_batch_same_entity_sequential_writes_both_resolve(database):
    """Two sequential overwrite resolutions targeting the same entity both commit in order."""
    srv, materializer, args = legacy_claim(database, "overwrite")
    first_id = args["conflict_id"]
    srv.store.release_conflict_resolution_claim(
        first_id, dataset_id="dataset-1", resolved_by_device_id="device-1", resolution_action="overwrite"
    )
    first_conflict = srv.store.get_conflict(first_id)
    assert first_conflict is not None
    later = srv.store.insert_envelope(
        cases._m1_note_envelope(
            client_envelope_id="blocked-second",
            object_id=first_conflict.entity_id,
            client_sequence=9,
            status="conflict",
        )
    )
    second = srv.store.insert_conflict(
        cases.SyncConflictCreate(
            conflict_id="second-same-entity",
            dataset_id="dataset-1",
            domain=first_conflict.domain,
            entity_id=first_conflict.entity_id,
            conflict_type="version_divergence",
            local_envelope_id=later.client_envelope_id,
            server_sequence=later.server_cursor,
        )
    )
    first_env = cases._m1_note_envelope(
        client_envelope_id="choose-first",
        client_sequence=10,
        object_id=first_conflict.entity_id,
        object_revision=1,
    )
    second_env = cases._m1_note_envelope(
        client_envelope_id="choose-second",
        client_sequence=11,
        object_id=first_conflict.entity_id,
        object_revision=2,
        base_server_cursor=later.server_cursor + 1,
        base_object_revision=1,
        base_object_hash=first_env.payload_hash,
    )
    resolved, rejected, _ = srv.resolve_conflicts_batch(
        user_id="user-1",
        dataset_id="dataset-1",
        device_id="device-1",
        resolutions=[
            (first_id, "overwrite", first_env, None, None, None),
            (second.conflict_id, "overwrite", second_env, None, None, None),
        ],
    )
    assert rejected == []
    assert [item.status for _, item in resolved] == ["resolved", "resolved"]
    assert materializer.calls == 2


def _insert_personal_context_conflict(database, conflict_id: str = "private") -> None:
    database.execute(
        "INSERT INTO sync_conflicts(conflict_id,dataset_id,domain,entity_id,conflict_type,status,created_at) VALUES(?,?,?,?,?,?,?)",
        (
            conflict_id,
            "dataset-1",
            next(iter(PERSONAL_CONTEXT_SYNC_DOMAINS)),
            "x",
            "divergence",
            "unresolved",
            "2026-01-01",
        ),
    )


def test_mixed_batch_duplicate_fresh_entry_releases_reservation_on_product_rollback(database):
    """Mixed Personal Context + ordinary batch must not strand a duplicate fresh reservation."""
    srv, _, args = legacy_claim(database, "duplicate_rename")
    cid = args["conflict_id"]
    srv.store.release_conflict_resolution_claim(
        cid, dataset_id="dataset-1", resolved_by_device_id="device-1", resolution_action="duplicate_rename"
    )
    _insert_personal_context_conflict(database)
    srv.require_active_exchange = lambda **_: None

    class ProductRollback:
        def apply(self, *_args, **_kwargs):
            return cases.MaterializationResult(status="failed", product_unchanged=True)

    srv.materializers["notes.note"] = ProductRollback()
    resolved, rejected, _ = srv.resolve_conflicts_batch(
        user_id="user-1",
        dataset_id="dataset-1",
        device_id="device-1",
        resolutions=[
            (cid, "duplicate_rename", args["resolution_envelope"], None, None, None),
            (cid, "duplicate_rename", args["resolution_envelope"], None, None, None),
            ("private", "skip", None, None, None, None),
        ],
    )
    assert resolved == [] and rejected == [0, 1, 2]
    assert srv.store.resolution_attempt_digest(cid) is None
    assert not database.execute(
        "SELECT client_envelope_id FROM sync_conflict_resolution_keys WHERE conflict_id=?", (cid,)
    ).rows
    assert srv.resolve_conflict(**{**args, "action": "skip", "resolution_envelope": None}).status == "dismissed"


def test_mixed_batch_same_entity_sequential_writes_both_resolve(database):
    """Sequential same-entity ordinary writes resolve cleanly alongside a Personal Context item."""
    srv, materializer, args = legacy_claim(database, "overwrite")
    first_id = args["conflict_id"]
    srv.store.release_conflict_resolution_claim(
        first_id, dataset_id="dataset-1", resolved_by_device_id="device-1", resolution_action="overwrite"
    )
    first_conflict = srv.store.get_conflict(first_id)
    assert first_conflict is not None
    later = srv.store.insert_envelope(
        cases._m1_note_envelope(
            client_envelope_id="blocked-second-mixed",
            object_id=first_conflict.entity_id,
            client_sequence=9,
            status="conflict",
        )
    )
    second = srv.store.insert_conflict(
        cases.SyncConflictCreate(
            conflict_id="second-same-entity-mixed",
            dataset_id="dataset-1",
            domain=first_conflict.domain,
            entity_id=first_conflict.entity_id,
            conflict_type="version_divergence",
            local_envelope_id=later.client_envelope_id,
            server_sequence=later.server_cursor,
        )
    )
    _insert_personal_context_conflict(database)
    srv.require_active_exchange = lambda **_: None
    first_env = cases._m1_note_envelope(
        client_envelope_id="choose-first-mixed",
        client_sequence=10,
        object_id=first_conflict.entity_id,
        object_revision=1,
    )
    second_env = cases._m1_note_envelope(
        client_envelope_id="choose-second-mixed",
        client_sequence=11,
        object_id=first_conflict.entity_id,
        object_revision=2,
        base_server_cursor=later.server_cursor + 1,
        base_object_revision=1,
        base_object_hash=first_env.payload_hash,
    )
    resolved, rejected, _ = srv.resolve_conflicts_batch(
        user_id="user-1",
        dataset_id="dataset-1",
        device_id="device-1",
        resolutions=[
            (first_id, "overwrite", first_env, None, None, None),
            (second.conflict_id, "overwrite", second_env, None, None, None),
            ("private", "skip", None, None, None, None),
        ],
    )
    assert [idx for idx, _ in resolved] == [0, 1]
    assert [item.status for _, item in resolved] == ["resolved", "resolved"]
    assert rejected == [2]
    assert materializer.calls == 2


def test_mixed_batch_earlier_resolution_rebases_later_unprojected_conflict(database):
    """Mixed batch must not pre-reserve a later conflict before an earlier resolution rebases it."""
    srv, materializer, args = legacy_claim(database, "overwrite")
    first_id = args["conflict_id"]
    srv.store.release_conflict_resolution_claim(
        first_id, dataset_id="dataset-1", resolved_by_device_id="device-1", resolution_action="overwrite"
    )
    later = srv.store.insert_envelope(
        cases._m1_note_envelope(
            client_envelope_id="queued-later",
            object_id="note-later",
            client_sequence=9,
            status="accepted",
        )
    )
    database.execute(
        "UPDATE sync_envelopes SET apply_status='conflict' WHERE client_envelope_id='queued-later'"
    )
    second = srv.store.insert_conflict(
        cases.SyncConflictCreate(
            conflict_id="second-unprojected",
            dataset_id="dataset-1",
            domain="notes.note",
            entity_id=later.object_id,
            conflict_type="version_divergence",
            local_envelope_id=later.client_envelope_id,
            server_sequence=later.server_cursor,
        )
    )
    _insert_personal_context_conflict(database)
    srv.require_active_exchange = lambda **_: None
    first_env = cases._m1_note_envelope(
        client_envelope_id="choose-first-rebase",
        client_sequence=10,
        object_id="note-1",
        object_revision=1,
    )
    second_env = cases._m1_note_envelope(
        client_envelope_id="choose-second-rebase",
        client_sequence=11,
        object_id="note-later",
        object_revision=1,
    )
    resolved, rejected, _ = srv.resolve_conflicts_batch(
        user_id="user-1",
        dataset_id="dataset-1",
        device_id="device-1",
        resolutions=[
            (first_id, "overwrite", first_env, None, None, None),
            (second.conflict_id, "overwrite", second_env, None, None, None),
            ("private", "skip", None, None, None, None),
        ],
    )
    assert [idx for idx, _ in resolved] == [0, 1]
    assert [item.status for _, item in resolved] == ["resolved", "resolved"]
    assert rejected == [2]
    assert materializer.calls == 2


def test_rebase_refuses_reserved_conflict_with_attempt_digest(database):
    """A persisted conflict holding a durable resolution_attempt_digest cannot be rewritten by rebase."""
    srv, _, args = legacy_claim(database, "overwrite")
    first_id = args["conflict_id"]
    srv.store.release_conflict_resolution_claim(
        first_id, dataset_id="dataset-1", resolved_by_device_id="device-1", resolution_action="overwrite"
    )
    later = srv.store.insert_envelope(
        cases._m1_note_envelope(
            client_envelope_id="queued-reserved",
            object_id="note-reserved",
            client_sequence=9,
            status="accepted",
        )
    )
    database.execute(
        "UPDATE sync_envelopes SET apply_status='conflict' WHERE client_envelope_id='queued-reserved'"
    )
    second = srv.store.insert_conflict(
        cases.SyncConflictCreate(
            conflict_id="second-reserved",
            dataset_id="dataset-1",
            domain="notes.note",
            entity_id=later.object_id,
            conflict_type="version_divergence",
            local_envelope_id=later.client_envelope_id,
            server_sequence=later.server_cursor,
        )
    )
    second_env = cases._m1_note_envelope(
        client_envelope_id="choose-reserved",
        client_sequence=10,
        object_id="note-reserved",
        object_revision=1,
    )
    srv.resolve_conflict(
        user_id="user-1",
        dataset_id="dataset-1",
        conflict_id=second.conflict_id,
        action="overwrite",
        resolution_envelope=second_env,
        resolved_by_device_id="device-1",
        _prepare_only=True,
    )
    digest = srv.store.resolution_attempt_digest(second.conflict_id)
    assert digest is not None

    with pytest.raises(cases.SyncStoreError, match="sync_conflict_resolution_rebase_record_incompatible"):
        srv.resolve_conflict(**args)
    assert srv.store.resolution_attempt_digest(second.conflict_id) == digest
    refreshed = srv.store.get_conflict(second.conflict_id)
    assert refreshed is not None and refreshed.conflict_type == "version_divergence"
