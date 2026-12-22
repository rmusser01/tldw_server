"""Hypothesis property tests for linked ACP capacity and teardown invariants."""

from __future__ import annotations

import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
    BranchRef,
    LinkedACPError,
    LinkedCapacityLimits,
    StopEvidence,
    can_release_runtime_slot,
)
from tldw_Server_API.app.core.DB_Management.acp_linked_store import ACPLinkedStore
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB

pytestmark = pytest.mark.unit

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


@given(st.lists(st.sampled_from(["lease_expired", "db_closed", "history_purged"])))
def test_metadata_events_never_prove_teardown(events: list[str]) -> None:
    evidence = StopEvidence(
        operation_id="op-1",
        runtime_stopped=False,
        resources_destroyed=False,
        not_created=False,
    )
    for event in events:
        assert event in {"lease_expired", "db_closed", "history_purged"}
        assert can_release_runtime_slot(evidence) is False


@given(
    runtime_stopped=st.booleans(),
    resources_destroyed=st.booleans(),
    not_created=st.booleans(),
)
def test_can_release_runtime_slot_truth_table(
    runtime_stopped: bool,
    resources_destroyed: bool,
    not_created: bool,
) -> None:
    evidence = StopEvidence(
        operation_id="op-1",
        runtime_stopped=runtime_stopped,
        resources_destroyed=resources_destroyed,
        not_created=not_created,
    )
    expected = not_created or (runtime_stopped and resources_destroyed)
    assert can_release_runtime_slot(evidence) is expected


@given(
    field_name=st.sampled_from(_LIMIT_FIELDS),
    bad_value=st.one_of(
        st.integers(max_value=0),
        st.none(),
        st.booleans(),
    ),
)
def test_linked_capacity_limits_reject_any_non_positive_field(
    field_name: str,
    bad_value: object,
) -> None:
    kwargs: dict[str, object] = dict.fromkeys(_LIMIT_FIELDS, 1)
    kwargs[field_name] = bad_value
    with pytest.raises(ValidationError):
        LinkedCapacityLimits(**kwargs)  # type: ignore[arg-type]  # Hypothesis generates invalid field types


@settings(max_examples=25, deadline=None)
@given(
    owner_slot_cap=st.integers(min_value=1, max_value=3),
    global_slot_cap=st.integers(min_value=1, max_value=4),
    owner_byte_cap=st.integers(min_value=100, max_value=400),
    steps=st.lists(
        st.sampled_from(
            [
                "admit",
                "replay",
                "close_session",
                "evict_expired",
                "purge_retained",
                "reclaim_history",
                "reopen",
                "partial_stop",
                "verified_stop",
            ]
        ),
        min_size=1,
        max_size=15,
    ),
)
def test_metadata_events_never_release_slots_and_caps_always_hold(
    owner_slot_cap: int,
    global_slot_cap: int,
    owner_byte_cap: int,
    steps: list[str],
) -> None:
    limits = LinkedCapacityLimits(
        owner_history_bytes=owner_byte_cap,
        global_history_bytes=owner_byte_cap * 2,
        owner_copies=8,
        global_copies=16,
        owner_receipts=20,
        global_receipts=40,
        owner_runtime_slots=owner_slot_cap,
        global_runtime_slots=global_slot_cap,
        receipt_replay_seconds=60,
    )
    effective_slot_cap = min(owner_slot_cap, global_slot_cap)
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = str(Path(tmpdir) / "prop.db")
        db = ACPSessionsDB(db_path=db_path)
        store = ACPLinkedStore(db)
        seq = 0
        reserved: list[tuple[str, str]] = []  # (receipt_id, session_id)
        try:
            for step in steps:
                before_slots = store.capacity_usage(7)["owner_runtime_slots"]
                if step == "admit":
                    seq += 1
                    branch = BranchRef(user_id=7, run_id=f"run-{seq}", branch_id=f"b-{seq}")
                    rcpt = store.claim_operation(branch, 0, 0, f"k-{seq}", "create", f"fp-{seq}")
                    try:
                        store.reserve_capacity(rcpt.receipt_id, 100, 1, 1, 1, limits)
                    except LinkedACPError as exc:
                        assert exc.code in {"runtime_capacity_exceeded", "retention_capacity_exceeded"}
                    else:
                        sid = f"sess-{seq}"
                        store.record_runtime(rcpt.receipt_id, sid, "owner-1", 1)
                        store.seed_linked_session(
                            session_id=sid,
                            user_id=7,
                            run_id=branch.run_id,
                            branch_id=branch.branch_id,
                            generation=1,
                            history_bytes=100,
                            history_status="saved",
                        )
                        reserved.append((rcpt.receipt_id, sid))
                elif step == "replay" and reserved:
                    rid, _sid = reserved[0]
                    try:
                        store.reserve_capacity(rid, 100, 1, 1, 1, limits)
                    except LinkedACPError as exc:
                        assert exc.code == "recovery_required"
                    assert store.capacity_usage(7)["owner_runtime_slots"] == before_slots
                elif step == "close_session" and reserved:
                    db.close_session(reserved[0][1])
                    assert store.capacity_usage(7)["owner_runtime_slots"] == before_slots
                elif step == "evict_expired":
                    db.configure_quotas(session_ttl_seconds=0, max_session_duration_seconds=0)
                    db.evict_expired_sessions()
                    assert store.capacity_usage(7)["owner_runtime_slots"] == before_slots
                elif step == "purge_retained":
                    db.purge_retained_sessions(retention_days=0)
                    assert store.capacity_usage(7)["owner_runtime_slots"] == before_slots
                elif step == "reclaim_history":
                    store.reclaim_history(datetime.now(timezone.utc), set(), retention_days=0)
                    assert store.capacity_usage(7)["owner_runtime_slots"] == before_slots
                elif step == "reopen":
                    db.close()
                    db = ACPSessionsDB(db_path=db_path)
                    store = ACPLinkedStore(db)
                    store.reconcile_accounting()
                    assert store.capacity_usage(7)["owner_runtime_slots"] == before_slots
                elif step == "partial_stop" and reserved:
                    rid, _sid = reserved[0]
                    assert (
                        store.mark_stop(
                            rid,
                            StopEvidence(
                                operation_id=rid,
                                runtime_stopped=True,
                                resources_destroyed=False,
                                not_created=False,
                            ),
                        )
                        is False
                    )
                    assert store.capacity_usage(7)["owner_runtime_slots"] == before_slots
                elif step == "verified_stop" and reserved:
                    rid, _sid = reserved.pop(0)
                    assert (
                        store.mark_stop(
                            rid,
                            StopEvidence(
                                operation_id=rid,
                                runtime_stopped=True,
                                resources_destroyed=True,
                                not_created=False,
                            ),
                        )
                        is True
                    )
                    assert store.capacity_usage(7)["owner_runtime_slots"] == before_slots - 1

                usage = store.capacity_usage(7)
                assert usage["owner_runtime_slots"] <= effective_slot_cap
                assert usage["owner_history_bytes"] <= owner_byte_cap
        finally:
            db.close()
