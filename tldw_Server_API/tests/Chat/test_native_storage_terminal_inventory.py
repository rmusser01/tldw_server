"""Qualify only original, completed terminal evidence during drained enrollment."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from io import BytesIO

import pytest

from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import AuthnzNativeStorageRepo, NativeStorageUnavailable
from tldw_Server_API.app.core.DB_Management.chacha.native_erasure_types import ErasedAssetReceipt
from tldw_Server_API.app.core.Storage.native_storage_authority import managed_native_root
from tldw_Server_API.tests.Chat.test_native_storage_configured_inventory import (
    HOST,
    _enroll,
    _other_catalog,
    _publish_inventory_candidate,
    _subject,
)
from tldw_Server_API.tests.DB_Management.test_native_catalog_inventory import inspect_sqlite
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import bind, persisted_receipt, qualify
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import sqlite_receipt_setup as sqlite_receipt_setup
from tldw_Server_API.tests.DB_Management.test_native_registered_asset_settlement import (
    discarded as discarded,
)
from tldw_Server_API.tests.DB_Management.test_native_registered_asset_settlement import (
    native_fork_db as native_fork_db,
)
from tldw_Server_API.tests.DB_Management.test_native_registered_asset_settlement import (
    registered as registered,
)
from tldw_Server_API.tests.DB_Management.test_native_registered_asset_settlement import (
    sealed as sealed,
)
from tldw_Server_API.tests.DB_Management.test_native_settled_asset_redaction import _advance_to_redaction

pytestmark = pytest.mark.integration


def _finish_redaction(db, epoch, conn):
    return db.native_erasure.advance_phase(
        epoch.closed_epoch, expected_revision=epoch.revision, expected_phase="redact_settled",
        next_phase="verify", conn=conn,
    )


@pytest.mark.parametrize("native_fork_db", ["sqlite"], indirect=True)
@pytest.mark.parametrize("phase", ["partial", "before_redaction", "before_phase_receipt", "verify", "reopened_pending", "reopened"])
def test_catalog_qualifies_only_completed_terminal_candidate(discarded, phase):
    db, epoch, _storage, _proof, _stamp, args = discarded
    with db.transaction() as conn:
        epoch = _advance_to_redaction(db, epoch, conn=conn)
        source = db.native_erasure.read_registered_asset_settlement(**args, conn=conn)
        db.native_erasure.record_settlement(
            ErasedAssetReceipt(source.identity, physical_erased=True, quota_erased=phase != "partial"),
            closed_epoch=epoch.closed_epoch, conn=conn,
        )
        if phase not in {"partial", "before_redaction"}:
            assert db.native_erasure.redact_settled_operations(epoch.closed_epoch, limit=1, conn=conn) == 1
        if phase in {"verify", "reopened_pending", "reopened"}:
            epoch = _finish_redaction(db, epoch, conn)
        if phase in {"reopened_pending", "reopened"}:
            epoch = db.native_erasure.mark_verified(epoch.closed_epoch, expected_revision=epoch.revision, conn=conn)
            db.native_erasure.reopen_verified(epoch.closed_epoch, completion_id=epoch.completion_id, conn=conn)
        if phase == "reopened":
            execution = conn.execute("SELECT execution_id FROM native_chat_erasure_requests").fetchone()["execution_id"]
            db.native_erasure.acknowledge_request(execution, completion_id=epoch.completion_id, conn=conn)
    db.close_connection()
    catalog = inspect_sqlite(db.db_path)
    if phase in {"verify", "reopened"}:
        assert catalog["unqualified_file_count"] == 0
        (terminal,) = catalog["terminal_chains"]
        assert terminal.identity == source.identity and terminal.closed_epoch == epoch.closed_epoch
    else:
        assert catalog["unqualified_file_count"] > 0
        assert catalog.get("terminal_chains", []) == []


@pytest.mark.parametrize("native_fork_db", ["sqlite"], indirect=True)
@pytest.mark.parametrize(("state", "matches"), [("verified", True), ("pending", True), ("verified", False)])
def test_catalog_accounts_only_exact_verified_terminal_candidate_work(discarded, state, matches):
    db, epoch, _storage, _proof, _stamp, args = discarded
    with db.transaction() as conn:
        epoch = _advance_to_redaction(db, epoch, conn=conn)
        identity = db.native_erasure.read_registered_asset_settlement(**args, conn=conn).identity
        db.native_erasure.record_settlement(ErasedAssetReceipt(identity, True, True), closed_epoch=epoch.closed_epoch, conn=conn)
        assert db.native_erasure.redact_settled_operations(epoch.closed_epoch, limit=1, conn=conn) == 1
        _finish_redaction(db, epoch, conn)
        # Exercise retained work with the existing schema without a delivery worker.
        conn.execute(
            "INSERT INTO native_chat_cleanup_work "
            "(work_id,client_id,owner_namespace_id,kind,phase,delivery_generation,candidate_id,attempt_generation,"
            "state,attempts,created_at,updated_at) VALUES (?,?,?,'candidate_generation','settle_assets',1,?,?,?,0,?,?)",
            (
                "a" * 32, identity.client_id, identity.owner_namespace_id,
                identity.candidate_id if matches else "unknown-candidate", identity.attempt_generation,
                state, "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00",
            ),
        )
    db.close_connection()
    catalog = inspect_sqlite(db.db_path)
    (terminal,) = catalog["terminal_chains"]
    assert terminal.identity == identity
    assert catalog["unqualified_file_count"] == (0 if state == "verified" and matches else 1)


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "darwin", reason="native root physical qualification covers local Darwin APFS")
@pytest.mark.parametrize("extra_anchor", [False, True])
async def test_enroll_second_root_after_actual_registered_terminal_redaction(sqlite_receipt_setup, monkeypatch, extra_anchor):
    from PIL import Image

    from tldw_Server_API.app.core.Chat.native_chat_assets import NativeChatAssetIO
    from tldw_Server_API.app.core.Chat.native_fork_projection import AuthorizedNativeOwner
    from tldw_Server_API.app.core.Chat.native_fork_schemas import NativeScopeV1
    from tldw_Server_API.app.core.Chat.native_storage_candidate import candidate_guard_name
    from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService

    db = sqlite_receipt_setup["db"]
    pool = sqlite_receipt_setup["pool"]
    native = AuthnzNativeStorageRepo(pool)
    quota = StorageQuotaService(pool)
    original = await _subject(native, db)
    old = await _enroll(native, db)
    with BytesIO() as image:
        Image.new("RGB", (1, 1), "blue").save(image, format="PNG")
        content = image.getvalue()
    transfer, quota_owner, reclaim = await _publish_inventory_candidate(db, native, original, quota, content)
    assert await reclaim()
    accepted = await persisted_receipt(sqlite_receipt_setup, db, "inventory-terminal-owner")
    qualify(db, monkeypatch)
    epoch = bind(db, accepted)
    with db.transaction() as conn:
        epoch = _advance_to_redaction(db, epoch, conn=conn)
    owner = AuthorizedNativeOwner(original.client_id, quota_owner.owner_key, NativeScopeV1(kind="global"))
    adapter = NativeChatAssetIO(db, user_id=original.user_id)
    ack = await adapter.erase_settled_metadata(
        owner, closed_epoch=epoch.closed_epoch, candidate_id=transfer["candidate_id"],
        attempt_generation=transfer["attempt_generation"], quota_service=quota, host_id=HOST,
    )
    assert (ack.physical_erased, ack.quota_erased) == (True, True)
    with db.transaction() as conn:
        assert db.native_erasure.redact_settled_operations(epoch.closed_epoch, limit=1, conn=conn) == 1
        assert _finish_redaction(db, epoch, conn).phase == "verify"
        assert conn.execute("SELECT 1 FROM native_chat_asset_candidates").fetchone() is None
        assert conn.execute("SELECT 1 FROM native_chat_transfers").fetchone() is None
    identity = ack.identity
    assert await native.resolve_erased_reservation(identity) == ack
    assert not (old.root / "_uploads" / identity.upload_id).exists()
    assert not (old.root / "blobs" / "v2" / identity.namespace_id).exists()
    anchor = old.root / ".native" / "erased" / f"{identity.namespace_id}.json"
    guard = old.root / "_locks" / "native-candidates" / candidate_guard_name(identity.client_id, identity.candidate_id)
    anchor_bytes, original_guard_inode = anchor.read_bytes(), guard.stat().st_ino
    assert json.loads(anchor_bytes)["version"] == "native-erased-v2"
    if extra_anchor:
        unexpected = anchor.with_name("unregistered.json")
        unexpected.write_bytes(anchor_bytes)

    second_db = await _other_catalog(native, name="terminal-inventory-target")
    try:
        second = await _subject(native, second_db)
        db.close_connection()
        second_db.close_connection()
        if extra_anchor:
            with pytest.raises(NativeStorageUnavailable, match="native_authority_inventory_unproven"):
                await _enroll(native, second_db)
            assert not managed_native_root(second.user_id).exists()
            routing = await native.read_native_catalog_owner_inventory()
            assert [row["authority_id"] for row in routing["authority_locations"]] == [old.authority_id]
            assert unexpected.read_bytes() == anchor_bytes
        else:
            ready = await _enroll(native, second_db)
            inventory = await pool.fetchval(
                "SELECT inventory_json FROM native_storage_authorities WHERE authority_id=?", ready.authority_id,
            )
            catalog = next(
                item for item in json.loads(inventory)["catalogs"] if item["descriptor"]["catalog_identity"] == str(db.db_path)
            )
            assert (catalog["target_count"], catalog["unknown_count"]) == (0, 0)
            (proof,) = catalog["proven_other"]
            assert proof["authority_id"] == old.authority_id and proof["proof_kind"] == "terminal_v2"
            assert re.fullmatch(r"[0-9a-f]{64}", proof["terminal_digest"])
            assert hashlib.sha256(content).hexdigest() not in inventory and "transfer_digest" not in proof
        assert anchor.read_bytes() == anchor_bytes and guard.stat().st_ino == original_guard_inode
        assert await native.resolve_erased_reservation(identity) == ack
        assert await quota.native_usage(original.user_id) == {"bytes": 0, "count": 0}
    finally:
        second_db.close_all_connections()
