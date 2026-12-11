"""Registered reclamation settles one original physical and quota binding."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json
from tldw_Server_API.app.core.DB_Management.chacha.native_chat_asset_store import NativeQuotaReleasePendingError
from tldw_Server_API.tests.DB_Management.test_native_registered_prepared import (
    CANDIDATE_ID,
    evidence,
)
from tldw_Server_API.tests.DB_Management.test_native_registered_prepared import (
    native_fork_db as native_fork_db,
)
from tldw_Server_API.tests.DB_Management.test_native_registered_prepared import (
    registered as registered,
)
from tldw_Server_API.tests.DB_Management.test_native_registered_prepared import (
    sealed as sealed,
)

pytestmark = pytest.mark.integration


def _expire(db):
    expired = datetime.now(timezone.utc) - timedelta(seconds=1)
    with db.transaction() as conn:
        conn.execute(
            "UPDATE native_chat_operations SET lease_expires_at=? WHERE operation_kind='native_asset_retention_v1'",
            (expired.isoformat(),),
        )


def _removal_proof(transfer, publication=None, **changes):
    return execution_json({
        "version": 1,
        "transfer_digest": transfer["transfer_digest"],
        "physical_registration_digest": transfer["physical_registration_digest"],
        "publication_proof": publication,
    } | changes)


def _claim(db, binding, conn):
    return db.native_assets.claim_registered_retention_reclamation(
        *binding, now=datetime.now(timezone.utc), conn=conn,
    )


@pytest.mark.parametrize("prepared", [False, True])
def test_registered_reclamation_recovers_exact_removal_and_release(registered, sealed, prepared):
    db, binding, quota, stamp = registered
    assets = db.native_assets
    published = evidence(sealed)
    with db.transaction() as conn:
        if prepared:
            assets.mark_registered_retention_prepared(*binding, **published, conn=conn)
        assert _claim(db, binding, conn) is None
    _expire(db)
    with db.transaction() as conn:
        claim = _claim(db, binding, conn)
        assert claim["state"] == "reclaiming"
        assert claim["original_quota_json"] == stamp
        assert claim["prepared_proof_json"] == (published["proof"] if prepared else None)
        assert _claim(db, binding, conn) == claim
        authorized, request, generation, _, _ = binding
        next_attempt = db.native_forks.claim_attempt(
            authorized, request.operation_kind, request.operation_id, request.request_digest,
            now=datetime.now(timezone.utc), conn=conn,
        )
        assert next_attempt.state == "reconciliation_required"
    released = replace(quota, state="released")
    with db.transaction() as conn:
        assert assets.read_registered_retention_reclamation(*binding, conn=conn) == claim
        with pytest.raises(NativeQuotaReleasePendingError, match="quota_release_unconfirmed"):
            assets.finish_registered_retention_reclamation(*binding, reservation=released, stamp=stamp, conn=conn)
        publication = json.loads(published["proof"]) if prepared else None
        proof = _removal_proof(claim, publication)
        recorded = assets.record_registered_retention_removal(*binding, proof=proof, conn=conn)
        assert recorded["removal_proof_json"] == proof
        assert assets.record_registered_retention_removal(*binding, proof=proof, conn=conn) == recorded
        assert assets.read_registered_retention_reclamation(*binding, conn=conn) == recorded
        assert [tuple(row[field] for field in ("intent_kind", "state")) for row in conn.execute(
            "SELECT intent_kind,state FROM native_chat_quota_intents ORDER BY intent_kind",
        ).fetchall()] == [("release", "pending"), ("reserve", "confirmed")]
    with db.transaction() as conn:
        assert assets.finish_registered_retention_reclamation(*binding, reservation=released, stamp=stamp, conn=conn)
        assert not assets.finish_registered_retention_reclamation(*binding, reservation=released, stamp=stamp, conn=conn)
        assert _claim(db, binding, conn) is None
        finished = assets.read_registered_retention_reclamation(*binding, conn=conn)
        assert assets.record_registered_retention_removal(*binding, proof=proof, conn=conn) == finished
        transfer = conn.execute("SELECT removal_proof_json,release_ack_json FROM native_chat_transfers").fetchone()
        assert transfer["removal_proof_json"] == proof
        acknowledgment = json.loads(transfer["release_ack_json"])
        assert acknowledgment["state"] == "released"
        assert acknowledgment["pool_ids"] == [binding[-1].subject.user_pool_id]
        assert acknowledgment["candidate_key"] == CANDIDATE_ID
        assert conn.execute(
            "SELECT state FROM native_chat_quota_intents WHERE intent_kind='release'",
        ).fetchone()["state"] == "confirmed"
        next_attempt = db.native_forks.claim_attempt(
            authorized, request.operation_kind, request.operation_id, request.request_digest,
            now=datetime.now(timezone.utc), conn=conn,
        )
        assert next_attempt.generation == generation + 1
        assert assets.read_registered_retention_reclamation(*binding, conn=conn) == finished


@pytest.mark.parametrize("condition,code", [
    ("wrong_generation", "stale_reclamation"),
    ("wrong_root", "native_transfer_conflict"),
    ("unsealed", "native_physical_registration_unsealed"),
    ("blocked", "native_storage_identity_mismatch"),
])
def test_registered_reclamation_refuses_unproven_original(registered, request, condition, code):
    db, binding, quota, stamp = registered
    assets = db.native_assets
    sealed = None
    if condition != "unsealed":
        sealed = request.getfixturevalue("sealed")
    else:
        with db.transaction() as conn:
            assets.confirm_registered_retention_quota(*binding, quota, stamp, conn=conn)
    _expire(db)
    with db.transaction() as conn:
        refused = binding
        if condition == "wrong_generation":
            refused = (*binding[:2], binding[2] + 1, *binding[3:])
        elif condition == "wrong_root":
            storage = binding[-1]
            changed = replace(storage, authority=replace(storage.authority, root_inode=999))
            refused = (*binding[:-1], changed)
        elif condition == "blocked":
            assets.block_registered_retention_storage(
                "1", CANDIDATE_ID, binding[2], sealed["transfer_digest"], code,
                observed_physical_digest=sealed["physical_registration_digest"], conn=conn,
            )
        with pytest.raises(ValueError, match=code):
            _claim(db, refused, conn)
        assert conn.execute("SELECT state FROM native_chat_asset_candidates").fetchone()["state"] == "reserved"
        assert conn.execute("SELECT removal_proof_json FROM native_chat_transfers").fetchone()["removal_proof_json"] is None


@pytest.mark.parametrize("condition", ["absent", "foreign_inode", "foreign_seal", "noncanonical"])
def test_registered_removal_preserves_exact_prepared_evidence(registered, sealed, condition):
    db, binding, _quota, _stamp = registered
    assets = db.native_assets
    with db.transaction() as conn:
        assets.mark_registered_retention_prepared(*binding, **evidence(sealed), conn=conn)
    _expire(db)
    with db.transaction() as conn:
        claim = _claim(db, binding, conn)
        publication = json.loads(claim["prepared_proof_json"])
        if condition == "absent":
            proof = _removal_proof(claim)
        elif condition == "foreign_inode":
            proof = _removal_proof(claim, publication | {"inode": 9})
        elif condition == "foreign_seal":
            proof = _removal_proof(claim, publication, physical_registration_digest="e" * 64)
        else:
            proof = _removal_proof(claim, publication) + " "
        with pytest.raises(ValueError, match="native_transfer_conflict"):
            assets.record_registered_retention_removal(*binding, proof=proof, conn=conn)
        assert assets.read_registered_retention_reclamation(*binding, conn=conn) == claim


@pytest.mark.parametrize("condition", ["active", "foreign_size", "foreign_stamp", "foreign_identity"])
def test_registered_reclamation_rejects_different_release(registered, sealed, condition):
    db, binding, quota, stamp = registered
    assets = db.native_assets
    _expire(db)
    with db.transaction() as conn:
        claim = _claim(db, binding, conn)
        recorded = assets.record_registered_retention_removal(*binding, proof=_removal_proof(claim), conn=conn)
        released = replace(quota, state="released")
        if condition == "active":
            released = quota
        elif condition == "foreign_size":
            released = replace(released, size_bytes=18)
        elif condition == "foreign_stamp":
            stamp = stamp.replace("original-pool", "other-pool")
        else:
            released = replace(released, owner=replace(released.owner, user_uuid="foreign-account"))
        with pytest.raises(NativeQuotaReleasePendingError, match="quota_release_unconfirmed"):
            assets.finish_registered_retention_reclamation(*binding, reservation=released, stamp=stamp, conn=conn)
        assert assets.read_registered_retention_reclamation(*binding, conn=conn) == recorded


@pytest.mark.parametrize("native_fork_db", ["sqlite"], indirect=True)
def test_registered_reclamation_rejects_temp_relation_hiding_a_live_claim(registered, sealed):
    db, binding, _quota, _stamp = registered
    _expire(db)
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO native_chat_asset_claims "
            "(client_id,claim_id,owner_key,conversation_id,candidate_id,asset_id,asset_revision,"
            "content_hash,size_bytes,mime_type,representation,state,created_at,updated_at) "
            "VALUES ('1','fixture-claim',?,'fixture-chat',?,'fixture-asset',1,?,?,?,?,'live',?,?)",
            (binding[0].owner_key, CANDIDATE_ID, sealed["expected_hash"], sealed["expected_size_bytes"],
             sealed["mime_type"], sealed["representation"], sealed["updated_at"], sealed["updated_at"]),
        )
        with pytest.raises(ValueError, match="candidate_still_claimed"):
            _claim(db, binding, conn)
        conn.execute("CREATE TEMP TABLE NaTiVe_ChAt_AsSeT_ClAiMs AS SELECT * FROM main.native_chat_asset_claims WHERE 0")
        with pytest.raises(ValueError, match="native_erasure_catalog_unqualified"):
            _claim(db, binding, conn)
        assert conn.execute("SELECT state FROM native_chat_asset_candidates").fetchone()["state"] == "reserved"


@pytest.mark.parametrize("native_fork_db", ["sqlite"], indirect=True)
@pytest.mark.parametrize("boundary", ["record", "finish"])
def test_registered_reclamation_rolls_back_caught_write_failure(registered, sealed, boundary):
    db, binding, quota, stamp = registered
    assets = db.native_assets
    _expire(db)
    with db.transaction() as conn:
        before = _claim(db, binding, conn)
        proof = _removal_proof(before)
        if boundary == "finish":
            before = assets.record_registered_retention_removal(*binding, proof=proof, conn=conn)

        def deny_final_write(action, table, *_):
            if (action, table) == (
                (sqlite3.SQLITE_INSERT, "native_chat_quota_intents") if boundary == "record"
                else (sqlite3.SQLITE_UPDATE, "native_chat_asset_candidates")
            ):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        conn.set_authorizer(deny_final_write)
        try:
            with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
                if boundary == "record":
                    assets.record_registered_retention_removal(*binding, proof=proof, conn=conn)
                else:
                    assets.finish_registered_retention_reclamation(
                        *binding, reservation=replace(quota, state="released"), stamp=stamp, conn=conn,
                    )
        finally:
            conn.set_authorizer(None)
        # Catch the failure without rolling back the caller's enclosing transaction.
        assert assets.read_registered_retention_reclamation(*binding, conn=conn) == before
    with db.transaction() as conn:
        assert assets.read_registered_retention_reclamation(*binding, conn=conn) == before
