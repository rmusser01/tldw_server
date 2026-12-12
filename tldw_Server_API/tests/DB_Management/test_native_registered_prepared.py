"""The registered byte publisher commits one immutable prepared descriptor."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject, execution_json
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import original_quota_json
from tldw_Server_API.app.core.Chat.native_storage_candidate import candidate_guard_name
from tldw_Server_API.app.core.DB_Management.chacha import native_chat_asset_store
from tldw_Server_API.app.core.DB_Management.chacha.native_chat_asset_store import NativeRetentionStorage
from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import (
    NativeQuotaOwner,
    NativeQuotaReservation,
)
from tldw_Server_API.app.core.Storage.native_storage_authority import NativeStorageAuthority
from tldw_Server_API.tests.DB_Management.test_native_chat_asset_io import native_fork_db as native_fork_db
from tldw_Server_API.tests.DB_Management.test_native_chat_asset_io import owner
from tldw_Server_API.tests.DB_Management.test_native_retention_candidates import reserve
from tldw_Server_API.tests.DB_Management.test_native_retention_receipts import payload, request

pytestmark = pytest.mark.integration
CANDIDATE_ID = "candidate-one"
NAMESPACE = "a" * 32
FINAL_KEY = f"blobs/v2/{NAMESPACE}/{'0' * 64}.blob"


@pytest.fixture
def registered(native_fork_db, tmp_path):
    db = native_fork_db
    authorized = owner()
    source = db.add_conversation({"character_id": None, "title": "Reviewed source"})
    admission = db.capture_chat_write_admission()
    with db.transaction() as conn:
        revision = db.native_forks.read_retention_source_revision(authorized, source, conn=conn)
        value = request(payload(source) | {
            "owner_key": authorized.owner_key, "expected_asset_manifest_revision": revision,
        })
        attempt = db.native_forks.claim_retention_attempt(authorized, value, admission=admission, conn=conn)
    subject = FrozenChatSubject(1, "original-pool", "1", admission.owner_namespace_id)
    storage = NativeRetentionStorage(
        subject,
        NativeStorageAuthority(
            authority_id="a" * 32, root_generation="b" * 32, host_id="fixture-host", user_id=1,
            user_pool_id=subject.user_pool_id, root=tmp_path / "chat_assets", filesystem_type="apfs",
            root_device=1, root_inode=2, permanent_identities=(("_locks", 1, 3),), inventory_digest="c" * 64,
        ),
        NativeQuotaOwner(1, authorized.owner_key, "test-original-account"),
    )
    reserve(db, value, attempt.generation, authorized=authorized, storage=storage)
    binding = authorized, value, attempt.generation, CANDIDATE_ID, storage
    quota = NativeQuotaReservation(storage.quota_owner, CANDIDATE_ID, 17, "active")
    stamp = original_quota_json(subject.owner_namespace_id, subject.user_pool_id, (subject.user_pool_id,))
    return db, binding, quota, stamp


@pytest.fixture
def sealed(registered):
    db, binding, quota, stamp = registered
    with db.transaction() as conn:
        confirmed = db.native_assets.confirm_registered_retention_quota(*binding, quota, stamp, conn=conn)
        proof = execution_json({
            "version": 1,
            "authority_snapshot_digest": confirmed["authority_snapshot_digest"],
            "transfer_digest": confirmed["transfer_digest"],
            "entries": {
                f"_locks/native-candidates/{candidate_guard_name('1', CANDIDATE_ID)}": [1, 4],
                "_uploads/upload-one": [1, 5],
                f"blobs/v2/{NAMESPACE}": [1, 6],
                "_uploads/upload-one/.native-registration.json": [1, 7],
            },
        })
        db.native_assets.seal_registered_retention_storage(
            *binding, transfer_digest=confirmed["transfer_digest"], proof=proof, conn=conn,
        )
        return db.native_assets.read_registered_retention_transfer(*binding, conn=conn)


def evidence(transfer, **changes):
    digests = {key: transfer[key] for key in ("transfer_digest", "physical_registration_digest")}
    return {
        **digests,
        "proof": execution_json({"version": 1, **digests, "storage_key": FINAL_KEY, "device": 1, "inode": 8} | changes),
    }


def test_prepared_replay_retains_original_proof(registered, sealed):
    db, binding, quota, stamp = registered
    args = evidence(sealed)
    with db.transaction() as conn:
        prepared = db.native_assets.mark_registered_retention_prepared(*binding, **args, conn=conn)
    assert prepared.state == "prepared"
    with db.transaction() as conn:
        with pytest.raises(ValueError, match="stale_candidate"):
            db.native_assets.read_registered_retention_transfer(*binding, conn=conn)
        with pytest.raises(ValueError, match="stale_candidate"):
            db.native_assets.confirm_registered_retention_quota(*binding, quota, stamp, conn=conn)
        before = db.native_assets.read_registered_retention_transfer(*binding, allow_prepared=True, conn=conn)
    assert {key: before[key] for key in (
        "state", "candidate_storage_key", "expected_hash", "expected_size_bytes", "mime_type", "representation",
        "prepared_proof_json",
    )} == {
        "state": "prepared", "candidate_storage_key": FINAL_KEY, "expected_hash": "0" * 64,
        "expected_size_bytes": 17, "mime_type": "image/png", "representation": "embedded_image_v1",
        "prepared_proof_json": args["proof"],
    }
    with db.transaction() as conn:
        assert db.native_assets.confirm_registered_retention_quota(
            *binding, quota, stamp, allow_prepared=True, conn=conn,
        ) == before
        assert db.native_assets.mark_registered_retention_prepared(*binding, **args, conn=conn) == prepared
        with pytest.raises(ValueError, match="native_transfer_conflict"):
            db.native_assets.mark_registered_retention_prepared(*binding, **evidence(sealed, inode=9), conn=conn)
        assert db.native_assets.read_registered_retention_transfer(*binding, allow_prepared=True, conn=conn) == before


@pytest.mark.parametrize("field,value", [
    ("version", True), ("device", True), ("device", 2), ("inode", 0), ("inode", 2**64),
    ("storage_key", "foreign"), ("transfer_digest", "f" * 64), ("physical_registration_digest", "f" * 64),
    ("extra", "evidence"),
])
def test_prepared_proof_requires_exact_original_identity(registered, sealed, field, value):
    db, binding, _quota, _stamp = registered
    with db.transaction() as conn:
        with pytest.raises(ValueError, match="native_transfer_conflict"):
            db.native_assets.mark_registered_retention_prepared(*binding, **evidence(sealed, **{field: value}), conn=conn)
        assert db.native_assets.read_registered_retention_transfer(*binding, conn=conn) == sealed


@pytest.mark.parametrize("condition,code", [
    ("expired", "stale_attempt"), ("owner", "operation_owner_mismatch"),
    ("blocker", "native_storage_identity_mismatch"), ("retired", "native_transfer_conflict"),
])
def test_prepared_requires_active_unblocked_original_attempt(registered, sealed, condition, code):
    db, binding, _quota, _stamp = registered
    with db.transaction() as conn:
        if condition == "expired":
            conn.execute(
                "UPDATE native_chat_operations SET lease_expires_at=?",
                ((datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(),),
            )
        elif condition == "owner":
            binding = (replace(binding[0], owner_key="different-owner"), *binding[1:])
        elif condition == "blocker":
            db.native_assets.block_registered_retention_storage(
                "1", CANDIDATE_ID, binding[2], sealed["transfer_digest"], "native_storage_identity_mismatch",
                observed_physical_digest=sealed["physical_registration_digest"], conn=conn,
            )
        elif condition == "retired":
            conn.execute("UPDATE native_chat_transfers SET removal_proof_json=?", ('{"retired":true}',))
        with pytest.raises(ValueError, match=code):
            db.native_assets.mark_registered_retention_prepared(*binding, **evidence(sealed), conn=conn)
        assert conn.execute("SELECT state FROM native_chat_asset_candidates").fetchone()["state"] == "reserved"
        assert conn.execute("SELECT prepared_proof_json FROM native_chat_transfers").fetchone()["prepared_proof_json"] is None


@pytest.mark.parametrize("acknowledged,code", [
    (False, "quota_reservation_unconfirmed"), (True, "native_physical_registration_unsealed"),
])
def test_prepared_requires_original_acknowledgement_and_seal(registered, acknowledged, code):
    db, binding, quota, stamp = registered
    with db.transaction() as conn:
        transfer = db.native_assets.read_registered_retention_transfer(*binding, conn=conn)
        if acknowledged:
            db.native_assets.confirm_registered_retention_quota(*binding, quota, stamp, conn=conn)
        with pytest.raises(ValueError, match=code):
            db.native_assets.mark_registered_retention_prepared(*binding, **evidence(transfer), conn=conn)


def test_prepared_writes_roll_back_when_lease_expires_before_commit(registered, sealed, monkeypatch):
    db, binding, _quota, _stamp = registered
    before_expiry = datetime.now(timezone.utc)
    expiry = before_expiry + timedelta(minutes=1)
    with db.transaction() as conn:
        conn.execute("UPDATE native_chat_operations SET lease_expires_at=?", (expiry.isoformat(),))

        class ControlledClock(datetime):
            @classmethod
            def now(cls, tz=None):
                candidate = conn.execute("SELECT state FROM native_chat_asset_candidates").fetchone()
                return expiry + timedelta(seconds=1) if candidate["state"] == "prepared" else before_expiry

        with monkeypatch.context() as patch:
            patch.setattr(native_chat_asset_store, "datetime", ControlledClock)
            with pytest.raises(ValueError, match="stale_attempt"):
                db.native_assets.mark_registered_retention_prepared(*binding, **evidence(sealed), conn=conn)
        caller = db.add_conversation({"character_id": None, "title": "Caller work"}, conn=conn)
    with db.transaction() as conn:
        assert db.native_assets.read_registered_retention_transfer(*binding, conn=conn) == sealed
    assert db.get_conversation_by_id(caller)["title"] == "Caller work"
