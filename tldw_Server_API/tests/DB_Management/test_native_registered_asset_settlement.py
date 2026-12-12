"""Detached ChaCha settlement authority for a registered, discarded transfer."""

from dataclasses import replace
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import DsrExecutionReceipt
from tldw_Server_API.app.core.DB_Management.chacha.native_erasure_types import ErasedAssetIdentity, ErasedAssetReceipt
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import bind, qualify
from tldw_Server_API.tests.DB_Management.test_native_registered_prepared import native_fork_db as native_fork_db
from tldw_Server_API.tests.DB_Management.test_native_registered_prepared import registered as registered
from tldw_Server_API.tests.DB_Management.test_native_registered_prepared import sealed as sealed
from tldw_Server_API.tests.DB_Management.test_native_registered_reclamation import _expire, _removal_proof
from tldw_Server_API.tests.DB_Management.test_native_settled_asset_redaction import _advance_to_redaction

pytestmark = pytest.mark.integration


@pytest.fixture
def discarded(registered, sealed, monkeypatch):
    db, binding, reservation, stamp = registered
    _expire(db)
    with db.transaction() as conn:
        assets = db.native_assets
        assets.claim_registered_retention_reclamation(*binding, now=datetime.now(timezone.utc), conn=conn)
        proof = _removal_proof(sealed)
        assets.record_registered_retention_removal(*binding, proof=proof, conn=conn)
        assets.finish_registered_retention_reclamation(
            *binding, reservation=replace(reservation, state="released"), stamp=stamp, conn=conn,
        )
    owner, _, generation, candidate_id, storage = binding
    request = DsrExecutionReceipt(
        1, uuid4().hex, storage.subject, ("chat_messages",), 0, "executing", {"chat_messages": {"state": "running"}},
    )
    qualify(db, monkeypatch)
    epoch = bind(db, request)
    args = {
        "owner": owner,
        "closed_epoch": epoch.closed_epoch,
        "candidate_id": candidate_id,
        "attempt_generation": generation,
    }
    return db, epoch, storage, proof, stamp, args


def test_registered_discarded_source_returns_original_scoped_evidence(discarded):
    db, epoch, storage, proof, stamp, args = discarded
    with db.transaction() as conn:
        _advance_to_redaction(db, epoch, conn=conn)
        source = db.native_erasure.read_registered_asset_settlement(**args, conn=conn)
    subject, authority = storage.subject, storage.authority
    assert source.identity == ErasedAssetIdentity(
        subject.client_id, subject.owner_namespace_id, "candidate-one", 1, "candidate-one",
        subject.user_pool_id, (subject.user_pool_id,), authority.authority_id, authority.root_generation,
        authority.host_id, "a" * 32, "upload-one",
    )
    assert source.receipt is None
    assert source.authority == authority
    assert source.quota_owner == storage.quota_owner
    assert source.transfer["removal_proof_json"] == proof
    assert source.transfer["original_quota_json"] == stamp
    assert source.transfer["expected_size_bytes"] == 17


def test_initial_registered_settlement_requires_the_active_redaction_phase(discarded):
    db, _, _, _, _, args = discarded
    with db.transaction() as conn:
        with pytest.raises(ValueError, match="native_erasure_phase_stale"):
            db.native_erasure.read_registered_asset_settlement(**args, conn=conn)


def test_registered_settlement_cannot_retarget_another_epoch_or_candidate_generation(discarded):
    db, epoch, _, _, _, args = discarded
    with db.transaction() as conn:
        _advance_to_redaction(db, epoch, conn=conn)
        with pytest.raises(ValueError, match="native_erasure_epoch_missing"):
            db.native_erasure.read_registered_asset_settlement(
                **(args | {"closed_epoch": epoch.closed_epoch + 1}), conn=conn,
            )
        with pytest.raises(ValueError, match="stale_reclamation"):
            db.native_erasure.read_registered_asset_settlement(
                **(args | {"attempt_generation": args["attempt_generation"] + 1}), conn=conn,
            )
        other_owner = replace(args["owner"], owner_key="different-owner")
        with pytest.raises(ValueError, match="operation_owner_mismatch"):
            db.native_erasure.read_registered_asset_settlement(**(args | {"owner": other_owner}), conn=conn)


def test_registered_settlement_rechecks_confirmed_release_intent(discarded):
    db, epoch, _, _, _, args = discarded
    with db.transaction() as conn:
        _advance_to_redaction(db, epoch, conn=conn)
        conn.execute(
            "UPDATE native_chat_quota_intents SET state='pending' WHERE client_id=? AND candidate_id=? AND intent_kind='release'",
            (args["owner"].client_id, args["candidate_id"]),
        )
        with pytest.raises(ValueError, match="quota_intent_mismatch"):
            db.native_erasure.read_registered_asset_settlement(**args, conn=conn)


def test_exact_completed_registered_settlement_replays_after_graph_and_epoch_retire(discarded):
    db, epoch, _, _, _, args = discarded
    store = db.native_erasure
    with db.transaction() as conn:
        epoch = _advance_to_redaction(db, epoch, conn=conn)
        source = store.read_registered_asset_settlement(**args, conn=conn)
        partial = ErasedAssetReceipt(source.identity, physical_erased=True, quota_erased=False)
        store.record_settlement(partial, closed_epoch=epoch.closed_epoch, conn=conn)
        assert store.redact_settled_operations(epoch.closed_epoch, limit=1, conn=conn) == 0
        assert store.read_registered_asset_settlement(**args, conn=conn).receipt == partial
        final = replace(partial, quota_erased=True)
        store.record_settlement(final, closed_epoch=epoch.closed_epoch, conn=conn)
        assert store.redact_settled_operations(epoch.closed_epoch, limit=1, conn=conn) == 1
        epoch = store.advance_phase(
            epoch.closed_epoch, expected_revision=epoch.revision, expected_phase=epoch.phase,
            next_phase="verify", conn=conn,
        )
        epoch = store.mark_verified(epoch.closed_epoch, expected_revision=epoch.revision, conn=conn)
        store.reopen_verified(epoch.closed_epoch, completion_id=epoch.completion_id, conn=conn)
    reopened = db.capture_chat_write_admission()
    with db.transaction() as conn:
        result = store.read_registered_asset_settlement(**args, conn=conn)
        assert result.receipt == final
        assert result.identity == final.identity
        assert (result.transfer, result.authority, result.quota_owner) == (None, None, None)
        assert conn.execute("SELECT COUNT(*) AS n FROM native_chat_asset_candidates").fetchone()["n"] == 0
        assert conn.execute("SELECT COUNT(*) AS n FROM native_chat_erased_keys").fetchone()["n"] == 1
    assert db.capture_chat_write_admission() == reopened


@pytest.mark.parametrize("late", [False, True], ids=["already-blocked", "after-selection"])
def test_redaction_keeps_registered_evidence_after_physical_drift(discarded, monkeypatch, late):
    db, epoch, _, _, _, args = discarded
    store = db.native_erasure
    with db.transaction() as conn:
        epoch = _advance_to_redaction(db, epoch, conn=conn)
        source = store.read_registered_asset_settlement(**args, conn=conn)
        receipt = ErasedAssetReceipt(source.identity, physical_erased=True, quota_erased=True)
        store.record_settlement(receipt, closed_epoch=epoch.closed_epoch, conn=conn)
    transfer = source.transfer

    def block(conn):
        db.native_assets.block_registered_retention_storage(
            source.identity.client_id, source.identity.candidate_id, source.identity.attempt_generation,
            transfer["transfer_digest"], "native_storage_identity_mismatch",
            observed_physical_digest=transfer["physical_registration_digest"], conn=conn,
        )

    with db.transaction() as conn:
        if late:
            settlement_epoch = store._settlement_epoch

            def settle_then_observe_drift(*args, **kwargs):
                result = settlement_epoch(*args, **kwargs)
                block(kwargs["conn"])
                return result

            monkeypatch.setattr(store, "_settlement_epoch", settle_then_observe_drift)
            with pytest.raises(ValueError, match="native_asset_settlement_mismatch"):
                store.redact_settled_operations(epoch.closed_epoch, limit=1, conn=conn)
        else:
            block(conn)
            assert store.redact_settled_operations(epoch.closed_epoch, limit=1, conn=conn) == 0
        assert conn.execute("SELECT blocker_code FROM native_chat_transfers").fetchone()["blocker_code"] == (
            "native_storage_identity_mismatch"
        )
        assert conn.execute("SELECT COUNT(*) AS n FROM native_chat_erased_keys").fetchone()["n"] == 0
