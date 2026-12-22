"""Tests for Task 4 linked ACP capacity reservations, shared quotas, maintenance, and safe GC."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.endpoints.admin import admin_acp_agents
from tldw_Server_API.app.core.Agent_Client_Protocol import config as acp_config
from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
    BranchRef,
    LinkedACPError,
    LinkedCapacityLimits,
    StopEvidence,
    can_release_runtime_slot,
)
from tldw_Server_API.app.core.DB_Management.acp_linked_store import ACPLinkedStore
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB, SessionQuotaExceeded
from tldw_Server_API.app.services.admin_acp_sessions_service import ACPSessionStore

pytestmark = pytest.mark.unit

_INT64_MAX = (1 << 63) - 1
_LIMIT_FIELDS = (
    "owner_history_bytes",
    "global_history_bytes",
    "owner_copies",
    "global_copies",
    "owner_receipts",
    "global_receipts",
    "owner_runtime_slots",
    "global_runtime_slots",
    "receipt_replay_seconds",
)


def _valid_limits(**overrides: object) -> LinkedCapacityLimits:
    defaults: dict[str, object] = {
        "owner_history_bytes": 4096,
        "global_history_bytes": 8192,
        "owner_copies": 2,
        "global_copies": 4,
        "owner_receipts": 8,
        "global_receipts": 16,
        "owner_runtime_slots": 2,
        "global_runtime_slots": 4,
        "receipt_replay_seconds": 60,
    }
    defaults.update(overrides)
    return LinkedCapacityLimits(**defaults)  # type: ignore[arg-type]


def _set_all_env_limits(monkeypatch: pytest.MonkeyPatch, **overrides: str | None) -> None:
    defaults = {
        "ACP_LINKED_OWNER_HISTORY_BYTES": "4096",
        "ACP_LINKED_GLOBAL_HISTORY_BYTES": "8192",
        "ACP_LINKED_OWNER_COPIES": "2",
        "ACP_LINKED_GLOBAL_COPIES": "4",
        "ACP_LINKED_OWNER_RECEIPTS": "8",
        "ACP_LINKED_GLOBAL_RECEIPTS": "16",
        "ACP_LINKED_OWNER_RUNTIME_SLOTS": "2",
        "ACP_LINKED_GLOBAL_RUNTIME_SLOTS": "4",
        "ACP_LINKED_RECEIPT_REPLAY_SECONDS": "60",
    }
    defaults.update(overrides)
    for key, value in defaults.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)


def _seed_active_linked(
    store: ACPLinkedStore,
    *,
    user_id: int = 7,
    run_id: str = "run-1",
    branch_id: str = "branch-1",
    key: str = "create-1",
    session_id: str = "linked-1",
    owner_id: str = "owner-1",
    epoch: int = 1,
    history_bytes: int = 512,
    copies: int = 1,
    receipts: int = 1,
    runtime_slots: int = 1,
    limits: LinkedCapacityLimits | None = None,
    root_session_id: str | None = None,
    conversation_activity_at: str | None = None,
    history_status: str | None = "saved",
) -> tuple[str, BranchRef]:
    branch = BranchRef(user_id=user_id, run_id=run_id, branch_id=branch_id)
    receipt = store.claim_operation(branch, 0, 0, key, "create", f"fp-{key}")
    if limits is not None:
        store.reserve_capacity(receipt.receipt_id, history_bytes, copies, receipts, runtime_slots, limits)
    store.record_runtime(receipt.receipt_id, session_id, owner_id, epoch)
    store.seed_linked_session(
        session_id=session_id,
        user_id=user_id,
        run_id=run_id,
        branch_id=branch_id,
        generation=receipt.generation,
        root_session_id=root_session_id or session_id,
        conversation_activity_at=conversation_activity_at,
        history_status=history_status,
        history_bytes=history_bytes,
    )
    return receipt.receipt_id, branch


# ---------------------------------------------------------------------------
# 1. Strict LinkedCapacityLimits and fail-closed config loading
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("invalid", [0, -1, None])
def test_invalid_history_cap_denies_admission(invalid: object) -> None:
    with pytest.raises(ValueError):
        LinkedCapacityLimits(
            owner_history_bytes=invalid,  # type: ignore[arg-type]
            global_history_bytes=4096,
            owner_copies=2,
            global_copies=4,
            owner_receipts=8,
            global_receipts=16,
            owner_runtime_slots=1,
            global_runtime_slots=2,
            receipt_replay_seconds=60,
        )


@pytest.mark.parametrize("field_name", _LIMIT_FIELDS)
@pytest.mark.parametrize("invalid", [0, -1, None, True, False, 1.5, "10", _INT64_MAX + 1])
def test_all_capacity_limit_fields_reject_invalid_values(field_name: str, invalid: object) -> None:
    with pytest.raises(ValidationError):
        _valid_limits(**{field_name: invalid})


def test_capacity_limits_allow_owner_above_global_and_forbid_mutation_or_extras() -> None:
    limits = _valid_limits(owner_history_bytes=8192, global_history_bytes=4096)
    assert limits.owner_history_bytes == 8192
    assert limits.global_history_bytes == 4096
    with pytest.raises(ValidationError):
        limits.owner_history_bytes = 1024  # type: ignore[misc]
    with pytest.raises(ValidationError):
        _valid_limits(unexpected=1)


def test_load_and_require_capacity_limits_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(acp_config, "get_config_section", lambda _name: {})
    for field_name in _LIMIT_FIELDS:
        monkeypatch.delenv(f"ACP_LINKED_{field_name.upper()}", raising=False)

    assert acp_config.load_acp_linked_capacity_limits() is None
    with pytest.raises(LinkedACPError) as exc_info:
        acp_config.require_acp_linked_capacity_limits()
    assert exc_info.value.code == "runtime_unavailable"

    _set_all_env_limits(monkeypatch)
    loaded = acp_config.require_acp_linked_capacity_limits()
    assert loaded.owner_history_bytes == 4096
    assert loaded.receipt_replay_seconds == 60

    for bad_value in ("", "   ", "0", "-5", "1.5", "true", "1_000", str(_INT64_MAX + 1)):
        _set_all_env_limits(monkeypatch, ACP_LINKED_OWNER_COPIES=bad_value)
        assert acp_config.load_acp_linked_capacity_limits() is None

    # Config section fallback works when env vars are unset, and blank env overrides config.
    monkeypatch.setattr(
        acp_config,
        "get_config_section",
        lambda name: {f"linked_{field}": "12" for field in _LIMIT_FIELDS} if name == "ACP-SANDBOX" else {},
    )
    for field_name in _LIMIT_FIELDS:
        monkeypatch.delenv(f"ACP_LINKED_{field_name.upper()}", raising=False)
    from_cfg = acp_config.load_acp_linked_capacity_limits()
    assert from_cfg is not None
    assert from_cfg.owner_runtime_slots == 12

    monkeypatch.setenv("ACP_LINKED_OWNER_RUNTIME_SLOTS", "")
    assert acp_config.load_acp_linked_capacity_limits() is None

    # Invalid value in [ACP] must not silently fall through to [ACP-SANDBOX].
    monkeypatch.delenv("ACP_LINKED_OWNER_RUNTIME_SLOTS", raising=False)
    monkeypatch.setattr(
        acp_config,
        "get_config_section",
        lambda name: (
            {"linked_owner_runtime_slots": "0"}
            if name == "ACP"
            else {f"linked_{field}": "12" for field in _LIMIT_FIELDS}
        ),
    )
    assert acp_config.load_acp_linked_capacity_limits() is None


def test_can_release_runtime_slot_rejects_partial_and_non_evidence() -> None:
    assert can_release_runtime_slot(None) is False  # type: ignore[arg-type]
    assert (
        can_release_runtime_slot(
            StopEvidence(operation_id="op-1", runtime_stopped=True, resources_destroyed=False, not_created=False)
        )
        is False
    )
    assert (
        can_release_runtime_slot(
            StopEvidence(operation_id="op-1", runtime_stopped=False, resources_destroyed=True, not_created=False)
        )
        is False
    )
    assert (
        can_release_runtime_slot(
            StopEvidence(operation_id="op-1", runtime_stopped=True, resources_destroyed=True, not_created=False)
        )
        is True
    )
    assert (
        can_release_runtime_slot(
            StopEvidence(operation_id="op-1", runtime_stopped=False, resources_destroyed=False, not_created=True)
        )
        is True
    )


# ---------------------------------------------------------------------------
# 2. Concurrent competition across independent SQLite connections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cap_overrides", "amounts", "second_user_id", "expected_code"),
    [
        ({"owner_runtime_slots": 1, "global_runtime_slots": 4}, (128, 1, 1, 1), 7, "runtime_capacity_exceeded"),
        ({"owner_runtime_slots": 2, "global_runtime_slots": 1}, (128, 1, 1, 1), 8, "runtime_capacity_exceeded"),
        ({"owner_history_bytes": 256, "global_history_bytes": 2048}, (200, 1, 1, 0), 7, "retention_capacity_exceeded"),
        ({"owner_history_bytes": 2048, "global_history_bytes": 256}, (200, 1, 1, 0), 8, "retention_capacity_exceeded"),
        ({"owner_copies": 1, "global_copies": 4}, (64, 1, 1, 0), 7, "retention_capacity_exceeded"),
        ({"owner_copies": 4, "global_copies": 1}, (64, 1, 1, 0), 8, "retention_capacity_exceeded"),
        ({"owner_receipts": 1, "global_receipts": 4}, (64, 0, 1, 0), 7, "retention_capacity_exceeded"),
        ({"owner_receipts": 4, "global_receipts": 1}, (64, 0, 1, 0), 8, "retention_capacity_exceeded"),
    ],
)
def test_concurrent_connections_competing_for_last_capacity_unit(
    tmp_path: Path,
    cap_overrides: dict[str, int],
    amounts: tuple[int, int, int, int],
    second_user_id: int,
    expected_code: str,
) -> None:
    db_path = str(tmp_path / "concurrent_capacity.db")
    limits = _valid_limits(**cap_overrides)
    setup_db = ACPSessionsDB(db_path=db_path)
    try:
        setup_store = ACPLinkedStore(setup_db)
        r1 = setup_store.claim_operation(BranchRef(user_id=7, run_id="r1", branch_id="b1"), 0, 0, "c1", "create", "fp1")
        r2 = setup_store.claim_operation(
            BranchRef(user_id=second_user_id, run_id="r2", branch_id="b2"), 0, 0, "c2", "create", "fp2"
        )
    finally:
        setup_db.close()

    # For receipt competition, both r1 and r2 already exist as unreserved receipts:
    # with cap=3 and each requesting receipts=2, the winner sees 1 (peer unreserved) + 2 == 3,
    # while the loser sees 2 (winner reserved) + 2 == 4 > 3.
    if "owner_receipts" in cap_overrides and cap_overrides["owner_receipts"] == 1:
        limits = _valid_limits(owner_receipts=3, global_receipts=4)
        amounts = (64, 0, 2, 0)
    elif "global_receipts" in cap_overrides and cap_overrides["global_receipts"] == 1:
        limits = _valid_limits(owner_receipts=4, global_receipts=3)
        amounts = (64, 0, 2, 0)

    barrier = Barrier(2)

    def attempt(receipt_id: str) -> str:
        conn_db = ACPSessionsDB(db_path=db_path)
        try:
            store = ACPLinkedStore(conn_db)
            barrier.wait(timeout=5)
            store.reserve_capacity(receipt_id, *amounts, limits)
            return "ok"
        except LinkedACPError as exc:
            return exc.code
        finally:
            conn_db.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(attempt, [r1.receipt_id, r2.receipt_id]))

    assert sorted(outcomes) == sorted(["ok", expected_code])


# ---------------------------------------------------------------------------
# 3. Idempotent reservation replay & conflict detection
# ---------------------------------------------------------------------------


def test_reservation_replay_is_idempotent_and_conflict_rejected(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "replay.db"))
    try:
        store = ACPLinkedStore(db)
        limits = _valid_limits(owner_history_bytes=512, owner_copies=1, owner_receipts=1, owner_runtime_slots=1)
        branch = BranchRef(user_id=7, run_id="run-1", branch_id="branch-1")
        rcpt = store.claim_operation(branch, 0, 0, "c1", "create", "fp-1")

        store.reserve_capacity(rcpt.receipt_id, 512, 1, 1, 1, limits)
        store.reserve_capacity(rcpt.receipt_id, 512, 1, 1, 1, limits)

        usage = store.capacity_usage(7)
        assert usage["owner_history_bytes"] == 512
        assert usage["owner_copies"] == 1
        assert usage["owner_receipts"] == 1
        assert usage["owner_runtime_slots"] == 1

        with pytest.raises(LinkedACPError) as exc_info:
            store.reserve_capacity(rcpt.receipt_id, 256, 1, 1, 1, limits)
        assert exc_info.value.code == "idempotency_input_conflict"
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 4. Shared ACP quota accounting without double-counting
# ---------------------------------------------------------------------------


def test_shared_acp_quota_counts_ordinary_and_linked_once_each(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "shared_quota.db"))
    try:
        db.configure_quotas(max_concurrent_per_user=2)
        store = ACPLinkedStore(db)
        limits = _valid_limits(owner_runtime_slots=2, global_runtime_slots=4)

        # Ordinary active session occupies 1 slot.
        db.register_session("ord-1", user_id=7, enforce_quota=True)
        assert store.capacity_usage(7)["owner_runtime_slots"] == 1
        assert db.check_session_quota(7) is None

        # Linked session with unreleased reservation occupies 1 slot (NOT 2!).
        _seed_active_linked(store, user_id=7, session_id="linked-1", limits=limits)
        usage = store.capacity_usage(7)
        assert usage["owner_runtime_slots"] == 2
        assert usage["global_runtime_slots"] == 2

        quota_err = db.check_session_quota(7)
        assert quota_err is not None
        assert quota_err["current"] == 2
        assert quota_err["limit"] == 2
        assert db.get_quota_status(7)["concurrent_sessions"]["current"] == 2

        with pytest.raises(SessionQuotaExceeded):
            db.register_session("ord-2", user_id=7, enforce_quota=True)

        # Raising quota to 3 lets exactly one more ordinary session in.
        db.configure_quotas(max_concurrent_per_user=3)
        db.register_session("ord-2", user_id=7, enforce_quota=True)
        assert store.capacity_usage(7)["owner_runtime_slots"] == 3
        assert db.check_session_quota(7) is not None

        # Another linked reservation cannot fit when owner_runtime_slots=2.
        r2 = store.claim_operation(BranchRef(user_id=7, run_id="run-2", branch_id="b2"), 0, 0, "c2", "create", "fp-2")
        with pytest.raises(LinkedACPError) as exc_info:
            store.reserve_capacity(r2.receipt_id, 64, 1, 1, 1, limits)
        assert exc_info.value.code == "runtime_capacity_exceeded"
    finally:
        db.close()


def test_unreserved_active_linked_session_counts_once_toward_quota(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "unreserved.db"))
    try:
        db.configure_quotas(max_concurrent_per_user=1)
        store = ACPLinkedStore(db)
        _seed_active_linked(store, user_id=7, session_id="linked-unreserved", limits=None)
        assert store.capacity_usage(7)["owner_runtime_slots"] == 1
        assert db.check_session_quota(7) is not None
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 5 & 6. Slot occupancy survives metadata events; only verified StopEvidence releases
# ---------------------------------------------------------------------------


def test_unstopped_slot_survives_reopen_expiry_close_purge_and_projection(tmp_path: Path) -> None:
    db_path = str(tmp_path / "survival.db")
    limits = _valid_limits(owner_runtime_slots=1, global_runtime_slots=2)
    old_ts = (datetime.now(timezone.utc) - timedelta(days=90)).isoformat()

    db = ACPSessionsDB(db_path=db_path)
    store = ACPLinkedStore(db)
    rcpt_id, _branch = _seed_active_linked(
        store,
        user_id=7,
        session_id="linked-1",
        history_bytes=512,
        limits=limits,
        conversation_activity_at=old_ts,
    )
    store.mark_completed(rcpt_id)
    db.configure_quotas(session_ttl_seconds=0, max_session_duration_seconds=0)
    db.evict_expired_sessions()
    db.close_session("linked-1")
    db.purge_retained_sessions(retention_days=0)
    store.reclaim_history(datetime.now(timezone.utc), set(), retention_days=0)
    db.close()

    reopened = ACPSessionsDB(db_path=db_path)
    try:
        reopened_store = ACPLinkedStore(reopened)
        summary = reopened_store.reconcile_accounting()
        assert summary["active_runtime_slots"] == 1
        assert summary["unreleased_runtime_reservations"] == 1
        usage = reopened_store.capacity_usage(7)
        assert usage["owner_runtime_slots"] == 1
        assert usage["owner_history_bytes"] == 512
        assert usage["owner_copies"] == 1

        # Partial or mismatched evidence cannot release the slot.
        with pytest.raises(LinkedACPError) as exc_info:
            reopened_store.mark_stop(
                rcpt_id,
                StopEvidence(
                    operation_id="other-op", runtime_stopped=True, resources_destroyed=True, not_created=False
                ),
            )
        assert exc_info.value.code == "stop_evidence_mismatch"

        with pytest.raises(LinkedACPError) as exc_info:
            reopened_store.mark_stop(
                rcpt_id,
                StopEvidence(operation_id=rcpt_id, runtime_stopped=True, resources_destroyed=True, not_created=False),
                owner_id="wrong-owner",
            )
        assert exc_info.value.code == "stop_evidence_mismatch"

        with pytest.raises(LinkedACPError) as exc_info:
            reopened_store.mark_stop(
                rcpt_id,
                StopEvidence(operation_id=rcpt_id, runtime_stopped=True, resources_destroyed=True, not_created=False),
                epoch=2,
            )
        assert exc_info.value.code == "stop_evidence_mismatch"

        assert (
            reopened_store.mark_stop(
                rcpt_id,
                StopEvidence(operation_id=rcpt_id, runtime_stopped=True, resources_destroyed=False, not_created=False),
            )
            is False
        )
        assert reopened_store.capacity_usage(7)["owner_runtime_slots"] == 1

        # Full verified stop releases runtime slot while retaining persisted storage accounting.
        assert (
            reopened_store.mark_stop(
                rcpt_id,
                StopEvidence(operation_id=rcpt_id, runtime_stopped=True, resources_destroyed=True, not_created=False),
                owner_id="owner-1",
                epoch=1,
            )
            is True
        )
        after_stop = reopened_store.capacity_usage(7)
        assert after_stop["owner_runtime_slots"] == 0
        assert after_stop["owner_history_bytes"] == 512
        assert after_stop["owner_copies"] == 1
    finally:
        reopened.close()


def test_stale_epoch_on_mark_stop_and_not_created_releases_runtime_and_storage(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "not_created.db"))
    try:
        store = ACPLinkedStore(db)
        limits = _valid_limits()
        b1 = BranchRef(user_id=7, run_id="run-1", branch_id="b1")
        r1 = store.claim_operation(b1, 0, 0, "c1", "create", "fp-1")
        store.reserve_capacity(r1.receipt_id, 512, 1, 1, 1, limits)
        assert (
            store.mark_stop(
                r1.receipt_id,
                StopEvidence(
                    operation_id=r1.receipt_id, runtime_stopped=False, resources_destroyed=False, not_created=True
                ),
            )
            is True
        )
        usage = store.capacity_usage(7)
        assert usage["owner_runtime_slots"] == 0
        assert usage["owner_history_bytes"] == 0
        assert usage["owner_copies"] == 0
        assert usage["owner_receipts"] == 1

        b2 = BranchRef(user_id=7, run_id="run-2", branch_id="b2")
        r2 = store.claim_operation(b2, 0, 0, "c2", "create", "fp-2")
        store.reserve_capacity(r2.receipt_id, 128, 1, 1, 1, limits)
        store.record_runtime(r2.receipt_id, "s2", "owner-2", 3)
        with pytest.raises(LinkedACPError) as exc_info:
            store.mark_stop(
                r2.receipt_id,
                StopEvidence(
                    operation_id=r2.receipt_id, runtime_stopped=True, resources_destroyed=True, not_created=False
                ),
                owner_id="owner-2",
                epoch=2,
            )
        assert exc_info.value.code == "stale_owner_epoch"
        assert store.capacity_usage(7)["owner_runtime_slots"] == 1
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 7, 8, 9. Lowered caps, capture overflow, and negative retention window
# ---------------------------------------------------------------------------


def test_lowered_caps_and_negative_retention_preserve_reconciled_heads_and_cleanup_evidence(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "lowered.db"))
    try:
        store = ACPLinkedStore(db)
        high_limits = _valid_limits(
            owner_history_bytes=2048, global_history_bytes=4096, owner_copies=2, global_copies=4
        )
        rcpt_id, _branch = _seed_active_linked(
            store,
            user_id=7,
            session_id="head-1",
            history_bytes=1024,
            limits=high_limits,
            conversation_activity_at=(datetime.now(timezone.utc) - timedelta(days=365)).isoformat(),
        )
        store.set_cleanup_handle(rcpt_id, "cleanup-evidence-1")
        assert (
            store.mark_stop(
                rcpt_id,
                StopEvidence(operation_id=rcpt_id, runtime_stopped=True, resources_destroyed=True, not_created=False),
            )
            is True
        )

        # Negative retention disables age-based purge of promised reconciled heads only.
        assert store.reclaim_history(datetime.now(timezone.utc), {"head-1"}, retention_days=-1) == 0
        assert db.get_session("head-1") is not None
        assert store.get_operation_by_id(rcpt_id).cleanup_handle == "cleanup-evidence-1"  # type: ignore[union-attr]

        # Lowered caps still deny new growth even when retention_days < 0.
        low_limits = _valid_limits(owner_history_bytes=512, global_history_bytes=256, owner_copies=1, global_copies=1)
        r2 = store.claim_operation(BranchRef(user_id=7, run_id="run-2", branch_id="b2"), 0, 0, "c2", "create", "fp-2")
        with pytest.raises(LinkedACPError) as exc_info:
            store.reserve_capacity(r2.receipt_id, 128, 1, 1, 1, low_limits)
        assert exc_info.value.code == "retention_capacity_exceeded"
        assert db.get_session("head-1") is not None
        assert store.get_operation_by_id(rcpt_id).cleanup_handle == "cleanup-evidence-1"  # type: ignore[union-attr]
    finally:
        db.close()


def test_mark_capture_overflow_marks_unavailable_and_holds_slot(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "overflow.db"))
    try:
        store = ACPLinkedStore(db)
        anchor = "2026-09-27T10:00:00+00:00"
        rcpt_id, _branch = _seed_active_linked(
            store,
            user_id=7,
            session_id="overflow-1",
            limits=_valid_limits(),
            conversation_activity_at=anchor,
            history_status="none",
        )
        store.mark_capture_overflow(rcpt_id, "overflow-1")

        sess = db.get_session("overflow-1")
        assert sess is not None
        assert sess["linked_history_status"] == "unavailable"
        assert sess["linked_stop_intent_at"] is not None
        assert sess["linked_stop_reason"] == "capture_overflow"
        assert sess["linked_conversation_activity_at"] == anchor
        assert sess["status"] == "active"
        assert store.get_operation_by_id(rcpt_id).runtime_state == "stopping"  # type: ignore[union-attr]
        assert store.capacity_usage(7)["owner_runtime_slots"] == 1
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 10. Safe history & receipt garbage collection
# ---------------------------------------------------------------------------


def test_reclaim_history_ignores_lineage_pins_protects_live_and_respects_batch_limit(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "gc_history.db"))
    try:
        store = ACPLinkedStore(db)
        limits = _valid_limits(
            owner_history_bytes=16384,
            global_history_bytes=32768,
            owner_copies=10,
            global_copies=20,
            owner_runtime_slots=10,
            global_runtime_slots=20,
        )
        now = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)
        old_ts = (now - timedelta(days=45)).isoformat()
        fresh_ts = (now - timedelta(days=2)).isoformat()

        # Superseded ancestor (referenced by linked_root_session_id and fence.root_session_id).
        r1, branch = _seed_active_linked(
            store,
            session_id="gen-1",
            key="c1",
            conversation_activity_at=fresh_ts,
            limits=limits,
        )
        db.record_prompt("gen-1", [{"role": "user", "content": "hi"}], {"content": "hello"})
        # Completed prompt receipt keeps historical runtime_state='active' and must NOT block reclamation.
        p1 = store.claim_operation(branch, 1, 0, "p1", "prompt", "pfp-1")
        store.mark_completed(p1.receipt_id, refs_reconciled=True)
        store.set_cleanup_handle(r1, "handle-gen-1")
        assert (
            store.mark_stop(
                r1,
                StopEvidence(operation_id=r1, runtime_stopped=True, resources_destroyed=True, not_created=False),
            )
            is True
        )
        store.mark_refs_reconciled(r1)

        # Gen 2 is active and points its lineage root to gen-1.
        r2 = store.claim_operation(branch, 1, 0, "c2", "reopen", "fp-c2")
        store.reserve_capacity(r2.receipt_id, 512, 1, 1, 1, limits)
        store.record_runtime(r2.receipt_id, "gen-2", "owner-1", 2)
        store.seed_linked_session(
            session_id="gen-2",
            user_id=7,
            run_id=branch.run_id,
            branch_id=branch.branch_id,
            generation=r2.generation,
            root_session_id="gen-1",
            conversation_activity_at=old_ts,
            history_status="saved",
            history_bytes=512,
        )

        # Branch 2: stopped + reconciled + age-expired reconciled head.
        r3, _b2 = _seed_active_linked(
            store,
            run_id="run-2",
            branch_id="b2",
            session_id="expired-head",
            key="c3",
            conversation_activity_at=old_ts,
            limits=limits,
        )
        assert (
            store.mark_stop(
                r3,
                StopEvidence(operation_id=r3, runtime_stopped=True, resources_destroyed=True, not_created=False),
            )
            is True
        )
        store.mark_refs_reconciled(r3)

        # Branch 3: stopped + reconciled, unreferenced, but has a pending prompt receipt -> must NOT be reclaimed!
        r4, b3 = _seed_active_linked(
            store,
            run_id="run-3",
            branch_id="b3",
            session_id="pending-prompt-gen",
            key="c4",
            conversation_activity_at=old_ts,
            limits=limits,
        )
        store.claim_operation(b3, 1, 0, "p-pending", "prompt", "pfp-pending")
        assert (
            store.mark_stop(
                r4,
                StopEvidence(operation_id=r4, runtime_stopped=True, resources_destroyed=True, not_created=False),
            )
            is True
        )
        store.mark_refs_reconciled(r4)

        reclaimed_first = store.reclaim_history(now, {"gen-2", "expired-head"}, retention_days=30, batch_limit=1)
        assert reclaimed_first == 1
        reclaimed_second = store.reclaim_history(now, {"gen-2", "expired-head"}, retention_days=30, batch_limit=10)
        assert reclaimed_second == 1

        assert db.get_session("gen-1") is None
        assert db.get_messages("gen-1") == []
        assert store.get_operation_by_id(r1).cleanup_handle == "handle-gen-1"  # type: ignore[union-attr]
        assert db.get_session("expired-head") is None
        assert db.get_session("gen-2") is not None
        assert db.get_session("pending-prompt-gen") is not None
        assert store.capacity_usage(7)["owner_runtime_slots"] == 1
    finally:
        db.close()


def test_reclaim_history_rejects_unreconciled_receipts_and_unverified_empty_receipts(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "gc_unreconciled.db"))
    try:
        store = ACPLinkedStore(db)
        limits = _valid_limits(owner_copies=4, global_copies=8, owner_runtime_slots=4, global_runtime_slots=8)
        now = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)
        old_ts = (now - timedelta(days=45)).isoformat()

        # Finding 5: verified-stopped, unreferenced superseded generation with refs_reconciled=0 must NOT be reclaimed.
        r1, _b1 = _seed_active_linked(
            store,
            run_id="run-unrec",
            branch_id="b1",
            session_id="unrec-1",
            key="c1",
            conversation_activity_at=old_ts,
            limits=limits,
        )
        assert (
            store.mark_stop(
                r1,
                StopEvidence(operation_id=r1, runtime_stopped=True, resources_destroyed=True, not_created=False),
            )
            is True
        )
        assert store.reclaim_history(now, set(), retention_days=0) == 0
        assert db.get_session("unrec-1") is not None

        # Once reconciled, it can be reclaimed.
        store.mark_refs_reconciled(r1)
        assert store.reclaim_history(now, set(), retention_days=0) == 1
        assert db.get_session("unrec-1") is None

        # Closed linked session with no receipts and linked_teardown_verified=0 must fail closed.
        store.seed_linked_session(
            session_id="unverified-orphan",
            user_id=7,
            run_id="run-orphan",
            branch_id="b-orphan",
            generation=1,
            conversation_activity_at=old_ts,
            history_status="saved",
            history_bytes=128,
        )
        db.close_session("unverified-orphan")
        assert db.get_session("unverified-orphan")["linked_teardown_verified"] is False  # type: ignore[index]
        assert store.reclaim_history(now, set(), retention_days=0) == 0
        assert db.get_session("unverified-orphan") is not None
    finally:
        db.close()


def test_reclaim_completed_receipts_then_reclaim_history_for_previously_closed_session(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "gc_order_two_phase.db"))
    try:
        store = ACPLinkedStore(db)
        limits = _valid_limits(
            owner_history_bytes=4096,
            global_history_bytes=8192,
            owner_copies=4,
            global_copies=8,
            owner_runtime_slots=4,
            global_runtime_slots=8,
            receipt_replay_seconds=60,
        )
        now = datetime.now(timezone.utc)
        old_ts = (now - timedelta(days=45)).isoformat()

        # Previously close_session()'d session must still receive linked_teardown_verified=1 on verified mark_stop.
        r1, _b1 = _seed_active_linked(
            store,
            run_id="run-sup",
            branch_id="b1",
            session_id="sup-1",
            key="c1",
            history_bytes=512,
            conversation_activity_at=now.isoformat(),
            limits=limits,
        )
        db.close_session("sup-1")
        assert db.get_session("sup-1")["linked_teardown_verified"] is False  # type: ignore[index]
        assert (
            store.mark_stop(
                r1,
                StopEvidence(operation_id=r1, runtime_stopped=True, resources_destroyed=True, not_created=False),
            )
            is True
        )
        assert db.get_session("sup-1")["linked_teardown_verified"] is True  # type: ignore[index]
        store.mark_refs_reconciled(r1)

        r2, _b2 = _seed_active_linked(
            store,
            run_id="run-exp",
            branch_id="b2",
            session_id="exp-1",
            key="c2",
            history_bytes=256,
            conversation_activity_at=old_ts,
            limits=limits,
        )
        assert (
            store.mark_stop(
                r2,
                StopEvidence(operation_id=r2, runtime_stopped=True, resources_destroyed=True, not_created=False),
            )
            is True
        )
        assert db.get_session("exp-1")["linked_teardown_verified"] is True  # type: ignore[index]
        store.mark_refs_reconciled(r2)

        # Receipt GC runs BEFORE history GC (replay window 60s < retention 30d).
        assert store.reclaim_completed_receipts(now + timedelta(seconds=120)) == 2
        assert store.get_operation_by_id(r1) is None
        assert store.get_operation_by_id(r2) is None

        # Bytes & copies remain accurately accounted until reclaim_history runs.
        mid_usage = store.capacity_usage(7)
        assert mid_usage["owner_history_bytes"] == 768
        assert mid_usage["owner_copies"] == 2
        assert mid_usage["owner_runtime_slots"] == 0

        # Superseded head is reclaimed immediately even with retention_days=-1; age-expired head stays.
        assert store.reclaim_history(now + timedelta(seconds=120), {"exp-1"}, retention_days=-1) == 1
        assert db.get_session("sup-1") is None
        assert db.get_session("exp-1") is not None
        assert store.capacity_usage(7)["owner_history_bytes"] == 256
        assert store.capacity_usage(7)["owner_copies"] == 1

        # Age-expired head is reclaimed when retention_days >= 0, dropping bytes & copies to 0.
        assert store.reclaim_history(now + timedelta(seconds=120), {"exp-1"}, retention_days=30) == 1
        assert db.get_session("exp-1") is None
        final_usage = store.capacity_usage(7)
        assert final_usage["owner_history_bytes"] == 0
        assert final_usage["owner_copies"] == 0
        assert final_usage["owner_runtime_slots"] == 0
    finally:
        db.close()


def test_reclaim_completed_receipts_orders_prompts_before_lifecycle_and_preserves_incremental_bytes(
    tmp_path: Path,
) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "gc_prompt_order.db"))
    try:
        store = ACPLinkedStore(db)
        limits = _valid_limits(
            owner_history_bytes=4096,
            global_history_bytes=8192,
            owner_copies=4,
            global_copies=8,
            owner_receipts=10,
            global_receipts=20,
            owner_runtime_slots=4,
            global_runtime_slots=8,
            receipt_replay_seconds=60,
        )
        t0 = datetime(2026, 12, 22, 12, 0, 0, tzinfo=timezone.utc)

        # Finding 2 + Finding 6: create finishes at t0 (512 bytes, 1 copy), prompt finishes at t0+50s (256 bytes, 0 copies).
        r_create, branch = _seed_active_linked(
            store,
            run_id="run-inc",
            branch_id="b1",
            session_id="s-inc",
            key="c1",
            history_bytes=512,
            history_status="unavailable",
            limits=limits,
        )
        p_rcpt = store.claim_operation(branch, 1, 0, "p1", "prompt", "pfp-1")
        store.reserve_capacity(p_rcpt.receipt_id, 256, 0, 1, 0, limits)
        store.mark_completed(p_rcpt.receipt_id, refs_reconciled=True)
        assert (
            store.mark_stop(
                r_create,
                StopEvidence(operation_id=r_create, runtime_stopped=True, resources_destroyed=True, not_created=False),
            )
            is True
        )
        store.mark_refs_reconciled(r_create)

        # Set deterministic completed_at timestamps: create at t0, prompt at t0 + 50s.
        conn = db._get_conn()
        with conn:
            conn.execute(
                "UPDATE acp_linked_operation_receipts SET completed_at = ? WHERE receipt_id = ?",
                (t0.isoformat(), r_create),
            )
            conn.execute(
                "UPDATE acp_linked_operation_receipts SET completed_at = ? WHERE receipt_id = ?",
                ((t0 + timedelta(seconds=50)).isoformat(), p_rcpt.receipt_id),
            )

        assert store.capacity_usage(7)["owner_history_bytes"] == 768
        assert store.capacity_usage(7)["owner_copies"] == 1

        # At t0 + 70s, create is past replay window (60s) but prompt is NOT (expires at t0 + 110s).
        # create must NOT be deleted while prompt still exists!
        assert store.reclaim_completed_receipts(t0 + timedelta(seconds=70)) == 0
        assert store.get_operation_by_id(r_create) is not None
        assert store.get_operation_by_id(p_rcpt.receipt_id) is not None

        # At t0 + 120s, prompt is deleted BEFORE create in the same sweep, preserving 768 bytes and 1 copy
        # even though s-inc has linked_history_status='unavailable'.
        assert store.reclaim_completed_receipts(t0 + timedelta(seconds=120)) == 2
        assert store.get_operation_by_id(p_rcpt.receipt_id) is None
        assert store.get_operation_by_id(r_create) is None
        usage_after_gc = store.capacity_usage(7)
        assert usage_after_gc["owner_history_bytes"] == 768
        assert usage_after_gc["owner_copies"] == 1

        # Also test that an unbound (session_id=NULL, storage_released=0) receipt with history_bytes > 0 is NOT dropped.
        b_unbound = BranchRef(user_id=7, run_id="run-unbound", branch_id="b-unbound")
        r_unbound = store.claim_operation(b_unbound, 0, 0, "cu", "create", "fp-u")
        store.reserve_capacity(r_unbound.receipt_id, 128, 1, 1, 1, limits)
        store.mark_stop(
            r_unbound.receipt_id,
            StopEvidence(
                operation_id=r_unbound.receipt_id,
                runtime_stopped=True,
                resources_destroyed=True,
                not_created=False,
            ),
        )
        store.mark_refs_reconciled(r_unbound.receipt_id)
        assert store.reclaim_completed_receipts(t0 + timedelta(days=2)) == 0
        assert store.get_operation_by_id(r_unbound.receipt_id) is not None
        assert store.capacity_usage(7)["owner_history_bytes"] == 768 + 128

        # Contrast: proven not_created=True (storage_released=1, no session row) IS reclaimed cleanly.
        b_nc = BranchRef(user_id=7, run_id="run-nc", branch_id="b-nc")
        r_nc = store.claim_operation(b_nc, 0, 0, "cnc", "create", "fp-nc")
        store.reserve_capacity(r_nc.receipt_id, 128, 1, 1, 1, limits)
        store.mark_stop(
            r_nc.receipt_id,
            StopEvidence(
                operation_id=r_nc.receipt_id,
                runtime_stopped=False,
                resources_destroyed=False,
                not_created=True,
            ),
        )
        store.mark_refs_reconciled(r_nc.receipt_id)
        assert store.reclaim_completed_receipts(t0 + timedelta(days=2)) == 1
        assert store.get_operation_by_id(r_nc.receipt_id) is None
    finally:
        db.close()


def test_reclaim_completed_receipts_waits_for_unreconciled_sibling_and_batch_order(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "gc_sibling_unrec.db"))
    try:
        store = ACPLinkedStore(db)
        limits = _valid_limits(
            owner_history_bytes=4096,
            global_history_bytes=8192,
            owner_copies=4,
            global_copies=8,
            owner_receipts=10,
            global_receipts=20,
            owner_runtime_slots=4,
            global_runtime_slots=8,
            receipt_replay_seconds=60,
        )
        now = datetime.now(timezone.utc)
        r_create, branch = _seed_active_linked(store, session_id="s-sib", limits=limits)
        p_unrec = store.claim_operation(branch, 1, 0, "p-unrec", "prompt", "pfp-u")
        store.reserve_capacity(p_unrec.receipt_id, 0, 0, 1, 0, limits)
        store.mark_completed(p_unrec.receipt_id, refs_reconciled=False)
        store.mark_stop(
            r_create,
            StopEvidence(operation_id=r_create, runtime_stopped=True, resources_destroyed=True, not_created=False),
        )
        store.mark_refs_reconciled(r_create)

        # Sibling prompt is unreconciled -> create cannot be reclaimed.
        assert store.reclaim_completed_receipts(now + timedelta(days=2)) == 0
        assert store.get_operation_by_id(r_create) is not None

        # Once reconciled, batch_limit=1 deletes prompt first while keeping create.
        store.mark_refs_reconciled(p_unrec.receipt_id)
        assert store.reclaim_completed_receipts(now + timedelta(days=2), batch_limit=1) == 1
        assert store.get_operation_by_id(p_unrec.receipt_id) is None
        assert store.get_operation_by_id(r_create) is not None

        assert store.reclaim_completed_receipts(now + timedelta(days=2), batch_limit=1) == 1
        assert store.get_operation_by_id(r_create) is None
    finally:
        db.close()


def test_capacity_usage_executes_single_select_and_counts_active_session_with_released_reservation(
    tmp_path: Path,
) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "single_select_quota.db"))
    try:
        db.configure_quotas(max_concurrent_per_user=1)
        store = ACPLinkedStore(db)
        limits = _valid_limits(owner_runtime_slots=2, global_runtime_slots=4)
        rcpt_id, _ = _seed_active_linked(store, session_id="s-active-rel", limits=limits)

        # Finding 3: capacity_usage must run in ONE single SELECT statement.
        conn = db._get_conn()
        statements: list[str] = []
        conn.set_trace_callback(statements.append)
        try:
            usage = store.capacity_usage(7)
        finally:
            conn.set_trace_callback(None)
        selects = [sql for sql in statements if sql.lstrip().upper().startswith("SELECT")]
        assert len(selects) == 1
        assert usage["owner_runtime_slots"] == 1

        # Finding 4: if an active linked session somehow pairs with runtime_released=1, fail closed and count it as 1.
        with conn:
            conn.execute(
                "UPDATE acp_linked_capacity_reservations SET runtime_released = 1 WHERE receipt_id = ?",
                (rcpt_id,),
            )
        assert store.capacity_usage(7)["owner_runtime_slots"] == 1
        quota_err = db.check_session_quota(7)
        assert quota_err is not None
        assert quota_err["current"] == 1
    finally:
        db.close()


def test_reclaim_completed_receipts_enforces_gates_fk_order_and_keeps_fences(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "gc_receipts.db"))
    try:
        store = ACPLinkedStore(db)
        limits = _valid_limits(
            owner_copies=10,
            global_copies=20,
            owner_runtime_slots=10,
            global_runtime_slots=20,
            receipt_replay_seconds=60,
        )
        now = datetime.now(timezone.utc)

        # Eligible stopped + reconciled receipt whose replay window expired.
        b1 = BranchRef(user_id=7, run_id="run-1", branch_id="b1")
        r1 = store.claim_operation(b1, 0, 0, "c1", "create", "fp-1")
        store.reserve_capacity(r1.receipt_id, 512, 1, 1, 1, limits)
        store.record_runtime(r1.receipt_id, "s1", "owner-1", 1)
        store.seed_linked_session(
            session_id="s1",
            user_id=7,
            run_id=b1.run_id,
            branch_id=b1.branch_id,
            generation=r1.generation,
            history_status="saved",
            history_bytes=512,
        )
        store.mark_stop(
            r1.receipt_id,
            StopEvidence(operation_id=r1.receipt_id, runtime_stopped=True, resources_destroyed=True, not_created=False),
        )
        store.mark_refs_reconciled(r1.receipt_id)

        # Direct receipt delete fails with ON DELETE RESTRICT while reservation exists.
        conn = db._get_conn()
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("DELETE FROM acp_linked_operation_receipts WHERE receipt_id = ?", (r1.receipt_id,))
        conn.rollback()

        # Not yet eligible before replay window expires.
        assert store.reclaim_completed_receipts(now + timedelta(seconds=30)) == 0

        # Pending and recovery_required receipts never age out.
        b2 = BranchRef(user_id=7, run_id="run-2", branch_id="b2")
        r_pending = store.claim_operation(b2, 0, 0, "c2", "create", "fp-2")
        store.reserve_capacity(r_pending.receipt_id, 64, 1, 1, 1, limits)

        b3 = BranchRef(user_id=7, run_id="run-3", branch_id="b3")
        r_rec = store.claim_operation(b3, 0, 0, "c3", "create", "fp-3")
        store.reserve_capacity(r_rec.receipt_id, 64, 1, 1, 1, limits)
        store.mark_recovery_required(r_rec.receipt_id)

        # Completed + reconciled but unstopped -> must NOT be reclaimed!
        b4 = BranchRef(user_id=7, run_id="run-4", branch_id="b4")
        r_unstopped = store.claim_operation(b4, 0, 0, "c4", "create", "fp-4")
        store.reserve_capacity(r_unstopped.receipt_id, 64, 1, 1, 1, limits)
        store.mark_completed(r_unstopped.receipt_id, refs_reconciled=True)

        # Completed + stopped but refs_reconciled=0 -> must NOT be reclaimed!
        b5 = BranchRef(user_id=7, run_id="run-5", branch_id="b5")
        r_unreconciled = store.claim_operation(b5, 0, 0, "c5", "create", "fp-5")
        store.reserve_capacity(r_unreconciled.receipt_id, 64, 1, 1, 1, limits)
        store.mark_stop(
            r_unreconciled.receipt_id,
            StopEvidence(
                operation_id=r_unreconciled.receipt_id,
                runtime_stopped=False,
                resources_destroyed=False,
                not_created=True,
            ),
        )

        # Only r1 is reclaimed far in the future.
        assert store.reclaim_completed_receipts(now + timedelta(days=365)) == 1
        assert store.get_operation_by_id(r1.receipt_id) is None
        assert store.get_operation_by_id(r_pending.receipt_id) is not None
        assert store.get_operation_by_id(r_rec.receipt_id) is not None
        assert store.get_operation_by_id(r_unstopped.receipt_id) is not None
        assert store.get_operation_by_id(r_unreconciled.receipt_id) is not None

        # Branch fence survives receipt GC and still rejects stale generation claims.
        fence = store.get_branch_fence(b1)
        assert fence is not None
        assert fence["current_generation"] == 1
        with pytest.raises(LinkedACPError) as exc_info:
            store.claim_operation(b1, 0, 0, "stale-reopen", "reopen", "fp-stale")
        assert exc_info.value.code == "stale_branch_generation"
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 11. Linked maintenance and admin close isolation
# ---------------------------------------------------------------------------


def test_evict_budget_and_purge_isolate_linked_sessions(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "maintenance.db"))
    try:
        store = ACPLinkedStore(db)
        anchor = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
        fresh_anchor = datetime.now(timezone.utc).isoformat()
        limits = _valid_limits(
            owner_copies=10,
            global_copies=20,
            owner_runtime_slots=4,
            global_runtime_slots=8,
        )

        # Ordinary expired session is closed and purged.
        db.register_session("ord-expired", user_id=7)
        # Linked session expired by TTL via linked_conversation_activity_at.
        rcpt_ttl, _ = _seed_active_linked(
            store,
            run_id="r-ttl",
            branch_id="b-ttl",
            key="c-ttl",
            session_id="linked-ttl",
            conversation_activity_at=anchor,
            limits=limits,
        )
        # Linked session with fresh conversation activity but old created_at -> max_duration_exceeded.
        rcpt_dur, _ = _seed_active_linked(
            store,
            run_id="r-dur",
            branch_id="b-dur",
            key="c-dur",
            session_id="linked-dur",
            conversation_activity_at=fresh_anchor,
            limits=limits,
        )
        conn = db._get_conn()
        conn.execute("UPDATE sessions SET created_at = ? WHERE session_id = ?", (anchor, "linked-dur"))
        conn.execute(
            "UPDATE sessions SET created_at = ?, last_activity_at = ? WHERE session_id = ?",
            (anchor, anchor, "ord-expired"),
        )
        conn.commit()

        db.configure_quotas(session_ttl_seconds=3600, max_session_duration_seconds=3600)
        assert db.evict_expired_sessions() == 3

        assert db.get_session("ord-expired")["status"] == "closed"  # type: ignore[index]

        ttl_sess = db.get_session("linked-ttl")
        assert ttl_sess is not None
        assert ttl_sess["status"] == "active"
        assert ttl_sess["linked_stop_intent_at"] is not None
        assert ttl_sess["linked_stop_reason"] == "ttl_expired"
        assert ttl_sess["linked_conversation_activity_at"] == anchor
        assert store.get_operation_by_id(rcpt_ttl).runtime_state == "stopping"  # type: ignore[union-attr]

        dur_sess = db.get_session("linked-dur")
        assert dur_sess is not None
        assert dur_sess["status"] == "active"
        assert dur_sess["linked_stop_intent_at"] is not None
        assert dur_sess["linked_stop_reason"] == "max_duration_exceeded"
        assert dur_sess["linked_conversation_activity_at"] == fresh_anchor
        assert store.get_operation_by_id(rcpt_dur).runtime_state == "stopping"  # type: ignore[union-attr]

        assert store.capacity_usage(7)["owner_runtime_slots"] == 2

        # Budget enforcement closes ordinary session, records stop intent on linked session.
        db.register_session("ord-budget", user_id=7, token_budget=10, auto_terminate_at_budget=True)
        db.update_token_usage("ord-budget", 10, 0)
        assert db.check_budget_and_terminate("ord-budget") is True
        assert db.get_session("ord-budget")["status"] == "closed"  # type: ignore[index]
        assert db.get_session("ord-budget")["budget_exhausted"] is True  # type: ignore[index]

        rcpt_budget, _ = _seed_active_linked(
            store,
            run_id="r-budget",
            branch_id="b-budget",
            key="c-budget",
            session_id="linked-budget",
            conversation_activity_at=fresh_anchor,
            limits=limits,
        )
        db.update_session_budget("linked-budget", 10, True)
        db.update_token_usage("linked-budget", 10, 0)
        assert db.check_budget_and_terminate("linked-budget") is True
        budget_sess = db.get_session("linked-budget")
        assert budget_sess is not None
        assert budget_sess["status"] == "active"
        assert budget_sess["budget_exhausted"] is True
        assert budget_sess["linked_stop_intent_at"] is not None
        assert budget_sess["linked_stop_reason"] == "budget_exhausted"
        assert budget_sess["linked_conversation_activity_at"] == fresh_anchor
        assert store.get_operation_by_id(rcpt_budget).runtime_state == "stopping"  # type: ignore[union-attr]

        # purge_retained_sessions deletes only ordinary unlinked sessions.
        db.close_session("linked-ttl")
        conn.execute("UPDATE sessions SET last_activity_at = ? WHERE session_id = ?", (anchor, "linked-ttl"))
        conn.commit()
        assert db.purge_retained_sessions(retention_days=0) == 2
        assert db.get_session("ord-expired") is None
        assert db.get_session("ord-budget") is None
        assert db.get_session("linked-ttl") is not None
    finally:
        db.close()


@pytest.mark.asyncio
async def test_admin_close_and_store_stop_delegate_fail_closed_for_linked_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "admin_close.db"))
    try:
        store = ACPSessionStore(db=db)
        linked_store = ACPLinkedStore(db)
        anchor = "2026-09-27T10:00:00+00:00"
        rcpt_id, _ = _seed_active_linked(
            linked_store,
            user_id=7,
            session_id="linked-admin-1",
            conversation_activity_at=anchor,
            limits=_valid_limits(),
        )
        await store.register_session("ordinary-1", user_id=7)

        rec = await store.get_session("linked-admin-1")
        assert rec is not None
        assert rec.linked_run_id == "run-1"
        assert rec.linked_branch_id == "branch-1"
        assert rec.linked_generation == 1
        assert "linked_run_id" not in rec.to_info_dict()

        monkeypatch.setattr(
            admin_acp_agents._admin_acp_sessions_service,
            "get_acp_session_store",
            AsyncMock(return_value=store),
        )

        # 1. Unwired handler fails closed with HTTP 503 and leaves status='active'.
        with pytest.raises(HTTPException) as exc_info:
            await admin_acp_agents.admin_close_acp_session("linked-admin-1")
        assert exc_info.value.status_code == 503
        sess = db.get_session("linked-admin-1")
        assert sess is not None
        assert sess["status"] == "active"
        assert sess["linked_stop_intent_at"] is not None
        assert sess["linked_stop_reason"] == "admin_close"
        assert sess["linked_conversation_activity_at"] == anchor
        assert linked_store.get_operation_by_id(rcpt_id).runtime_state == "stopping"  # type: ignore[union-attr]
        # Both ordinary-1 and linked-admin-1 hold 1 slot each.
        assert linked_store.capacity_usage(7)["owner_runtime_slots"] == 2

        # 2. Raising handler propagates from store and returns 503 from admin endpoint.
        async def failing_handler(_sid: str, _reason: str) -> bool:
            raise RuntimeError("boom")

        store.set_linked_stop_handler(failing_handler)
        with pytest.raises(RuntimeError, match="boom"):
            await store.request_linked_session_stop("linked-admin-1", reason="admin_close")
        with pytest.raises(HTTPException) as exc_info:
            await admin_acp_agents.admin_close_acp_session("linked-admin-1")
        assert exc_info.value.status_code == 503
        assert db.get_session("linked-admin-1")["status"] == "active"  # type: ignore[index]

        # 3. Unverified StopEvidence / False return fails closed with HTTP 503.
        async def partial_handler(sid: str, _reason: str) -> StopEvidence:
            return StopEvidence(operation_id=sid, runtime_stopped=True, resources_destroyed=False, not_created=False)

        store.set_linked_stop_handler(partial_handler)
        with pytest.raises(HTTPException) as exc_info:
            await admin_acp_agents.admin_close_acp_session("linked-admin-1")
        assert exc_info.value.status_code == 503
        assert db.get_session("linked-admin-1")["status"] == "active"  # type: ignore[index]

        # 4. Verified stop succeeds.
        seen: list[tuple[str, str]] = []

        async def verified_handler(sid: str, reason: str) -> bool:
            seen.append((sid, reason))
            return linked_store.mark_stop(
                rcpt_id,
                StopEvidence(operation_id=rcpt_id, runtime_stopped=True, resources_destroyed=True, not_created=False),
            )

        store.set_linked_stop_handler(verified_handler)
        resp = await admin_acp_agents.admin_close_acp_session("linked-admin-1")
        assert resp == {"status": "ok", "session_id": "linked-admin-1"}
        assert seen == [("linked-admin-1", "admin_close")]
        assert linked_store.capacity_usage(7)["owner_runtime_slots"] == 1

        # 5. Ordinary unlinked session close path stays unchanged.
        ord_resp = await admin_acp_agents.admin_close_acp_session("ordinary-1")
        assert ord_resp == {"status": "ok", "session_id": "ordinary-1"}
        assert db.get_session("ordinary-1")["status"] == "closed"  # type: ignore[index]
    finally:
        db.close()
