"""Unit tests for ACPLinkedSessionService idempotency, capture, bootstrap, and verified stop."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
    BranchRef,
    LinkedACPError,
    LinkedCapacityLimits,
    StopEvidence,
)
from tldw_Server_API.app.core.DB_Management.acp_linked_store import ACPLinkedStore
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.services.admin_acp_sessions_service import ACPSessionStore

pytestmark = pytest.mark.unit


def _make_source_session(
    db: ACPSessionsDB,
    *,
    session_id: str = "source-1",
    user_id: int = 7,
    messages: list[dict[str, str]] | None = None,
    activity_at: datetime | None = None,
    raw_override: dict[str, Any] | None = None,
) -> tuple[str, int, str]:
    """Seed a source session with ordered text messages and return (session_id, last_idx, fingerprint)."""
    from tldw_Server_API.app.services.acp_linked_session_service import compute_source_cut_fingerprint

    msgs = messages if messages is not None else [
        {"role": "user", "content": "Hello source"},
        {"role": "assistant", "content": "Source reply"},
    ]
    stamp = (activity_at or datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc)).isoformat()
    db.register_session(session_id, user_id=user_id, agent_type="custom", name="source")
    conn = db._get_conn()
    conn.execute(
        "UPDATE sessions SET status = 'closed', created_at = ?, last_activity_at = ?, "
        "linked_conversation_activity_at = ?, message_count = ? "
        "WHERE session_id = ?",
        (stamp, stamp, stamp, len(msgs), session_id),
    )
    for idx, msg in enumerate(msgs):
        import json

        raw_data = json.dumps(raw_override if (raw_override is not None and idx == len(msgs) - 1) else msg)
        conn.execute(
            "INSERT INTO session_messages (session_id, message_index, role, content, timestamp, raw_data) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, idx, msg["role"], msg["content"], stamp, raw_data),
        )
    conn.commit()
    return session_id, len(msgs) - 1, compute_source_cut_fingerprint(msgs)


def _eligible_profile() -> tuple[Any, str]:
    from tldw_Server_API.app.core.Agent_Client_Protocol.macro_runtime_eligibility import (
        REQUIRED_CHECKS,
        MacroRuntimeProfile,
        build_launch_fingerprint,
    )

    fp = build_launch_fingerprint(
        profile_key="reviewed-local",
        agent_version="1.2.3",
        runner_version="4.5.6",
        backend="acp_downstream",
        config_fingerprint="cfg-sha256-01",
    )
    profile = MacroRuntimeProfile(
        profile_key="reviewed-local",
        agent_version="1.2.3",
        runner_version="4.5.6",
        backend="acp_downstream",
        launch_fingerprint=fp,
        proof_ref="proof-2026-09-27",
        verified_checks=REQUIRED_CHECKS,
    )
    return profile, fp


def _make_service(
    store: ACPLinkedStore,
    runtime: Any,
    limits: LinkedCapacityLimits,
    *,
    now_ref: list[datetime] | None = None,
    revoked_users: set[int] | None = None,
    profile_provider: Any = _eligible_profile,
    policy_builder: Any = None,
    retention_days: int = 30,
    max_turn_bytes: int = 4096,
    max_context_bytes: int | None = None,
    delegation_issuer: Any = None,
) -> Any:
    from tldw_Server_API.app.services.acp_linked_session_service import ACPLinkedSessionService

    clock_box = now_ref if now_ref is not None else [datetime(2026, 9, 27, 12, 5, tzinfo=timezone.utc)]
    revoked = revoked_users if revoked_users is not None else set()

    async def _authorizer(user_id: int, branch: BranchRef, session_id: str | None, action: str) -> None:
        del branch, session_id, action
        if user_id in revoked:
            raise PermissionError("access_revoked")

    return ACPLinkedSessionService(
        store,
        runtime,
        _authorizer,
        lambda: clock_box[0],
        limits,
        profile_provider=profile_provider,
        policy_builder=policy_builder,
        delegation_issuer=delegation_issuer,
        retention_days=retention_days,
        max_turn_bytes=max_turn_bytes,
        max_context_bytes=max_context_bytes,
    )


@pytest.mark.asyncio
async def test_completed_prompt_retry_never_dispatches_again(
    linked_service: Any,
    active_linked_session: dict[str, Any],
    fake_runtime: Any,
) -> None:
    """Exact plan test: retrying a completed prompt key returns the receipt without re-dispatch."""
    prompt = [{"role": "user", "content": "Say hello once"}]
    first = await linked_service.prompt(
        active_linked_session["branch"].user_id,
        active_linked_session["session_id"],
        active_linked_session["generation"],
        "prompt-key-1",
        prompt,
    )
    second = await linked_service.prompt(
        active_linked_session["branch"].user_id,
        active_linked_session["session_id"],
        active_linked_session["generation"],
        "prompt-key-1",
        prompt,
    )

    assert first.state == "completed"
    assert second.receipt_id == first.receipt_id
    assert second.turn_id == first.turn_id
    assert second.state == "completed"
    assert fake_runtime.dispatch_count == 1
    msgs = active_linked_session["db"].get_messages(active_linked_session["session_id"])
    assert [(m["role"], m["content"]) for m in msgs] == [
        ("user", "Say hello once"),
        ("assistant", "ok"),
    ]


@pytest.mark.asyncio
async def test_different_keys_allow_intentional_identical_turns(
    linked_service: Any,
    active_linked_session: dict[str, Any],
    fake_runtime: Any,
) -> None:
    prompt = [{"role": "user", "content": "Ping"}]
    first = await linked_service.prompt(7, active_linked_session["session_id"], 1, "k-1", prompt)
    second = await linked_service.prompt(7, active_linked_session["session_id"], 1, "k-2", prompt)

    assert first.state == "completed"
    assert second.state == "completed"
    assert first.turn_id != second.turn_id
    assert fake_runtime.dispatch_count == 2
    msgs = active_linked_session["db"].get_messages(active_linked_session["session_id"])
    assert len(msgs) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_key",
    ["", "   ", "k" * 257, "k-1\n", " leading"],
)
async def test_missing_or_malformed_keys_rejected_before_recording_or_dispatch(
    linked_service: Any,
    active_linked_session: dict[str, Any],
    fake_runtime: Any,
    bad_key: str,
) -> None:
    with pytest.raises(LinkedACPError, match="^invalid_operation_claim$"):
        await linked_service.prompt(
            7,
            active_linked_session["session_id"],
            1,
            bad_key,
            [{"role": "user", "content": "hello"}],
        )
    assert fake_runtime.dispatch_count == 0
    assert active_linked_session["db"].get_messages(active_linked_session["session_id"]) == []


@pytest.mark.asyncio
async def test_conflicting_input_on_same_key_and_invalid_blocks_fail_closed(
    linked_service: Any,
    active_linked_session: dict[str, Any],
    fake_runtime: Any,
) -> None:
    await linked_service.prompt(7, active_linked_session["session_id"], 1, "dup-key", [{"role": "user", "content": "A"}])
    with pytest.raises(LinkedACPError, match="^idempotency_input_conflict$"):
        await linked_service.prompt(
            7,
            active_linked_session["session_id"],
            1,
            "dup-key",
            [{"role": "user", "content": "B"}],
        )
    for invalid_prompt in [
        [],
        [{"role": "tool", "content": "nope"}],
        [{"type": "image", "data": "abc", "mimeType": "image/png"}],
        [{"role": "user", "content": [{"type": "text", "text": "rich"}]}],
    ]:
        with pytest.raises(LinkedACPError, match="^invalid_operation_claim$"):
            await linked_service.prompt(7, active_linked_session["session_id"], 1, "bad-prompt", invalid_prompt)
    assert fake_runtime.dispatch_count == 1


@pytest.mark.asyncio
async def test_concurrent_prompt_tabs_converge_same_key_and_reject_different_key(
    linked_service: Any,
    active_linked_session: dict[str, Any],
    fake_runtime: Any,
) -> None:
    fake_runtime.started = asyncio.Event()
    fake_runtime.gate = asyncio.Event()
    prompt = [{"role": "user", "content": "Run once"}]

    first_task = asyncio.create_task(
        linked_service.prompt(7, active_linked_session["session_id"], 1, "shared-key", prompt)
    )
    await fake_runtime.started.wait()

    same_key_reply, diff_key_result = await asyncio.gather(
        linked_service.prompt(7, active_linked_session["session_id"], 1, "shared-key", prompt),
        linked_service.prompt(7, active_linked_session["session_id"], 1, "other-key", prompt),
        return_exceptions=True,
    )
    assert same_key_reply.state == "pending"
    assert isinstance(diff_key_result, LinkedACPError)
    assert diff_key_result.code == "prompt_in_progress"

    fake_runtime.gate.set()
    first = await first_task
    assert first.state == "completed"
    assert same_key_reply.receipt_id == first.receipt_id
    assert fake_runtime.dispatch_count == 1


@pytest.mark.asyncio
async def test_first_prompt_bootstrap_claims_once_and_handles_expiry_and_unknown_outcome(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_capacity_limits: LinkedCapacityLimits,
    fake_runtime: Any,
) -> None:
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import SourceCut

    now_box = [datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc)]
    service = _make_service(
        linked_store,
        fake_runtime,
        linked_capacity_limits,
        now_ref=now_box,
        retention_days=7,
        max_turn_bytes=1024,
    )
    src_id, src_idx, src_fp = _make_source_session(linked_db, activity_at=now_box[0])
    branch = BranchRef(user_id=7, run_id="run-bs", branch_id="branch-bs")
    create_rcpt = linked_store.claim_operation(branch, 0, 0, "create-bs-1", "create", "fp-bs-1")
    created = await service.create_child(
        7,
        create_rcpt.receipt_id,
        SourceCut(session_id=src_id, message_index=src_idx, fingerprint=src_fp),
        mode="background",
    )
    assert created.session_id is not None
    child_sid = created.session_id
    assert linked_store.get_linked_session(child_sid)["needs_bootstrap"] is True

    # First prompt succeeds -> sends bootstrap once and clears needs_bootstrap.
    first = await service.prompt(7, child_sid, created.generation, "p-bs-1", [{"role": "user", "content": "continue"}])
    assert first.state == "completed"
    assert linked_store.get_linked_session(child_sid)["needs_bootstrap"] is False
    assert len(fake_runtime.commands) == 2
    assert len(fake_runtime.commands[1].params["bootstrap_messages"]) == 2

    # Second prompt does NOT resend bootstrap_messages.
    second = await service.prompt(7, child_sid, created.generation, "p-bs-2", [{"role": "user", "content": "next"}])
    assert second.state == "completed"
    assert "bootstrap_messages" not in fake_runtime.commands[2].params

    # New child with expired bootstrap refuses and stops unused runtime.
    await service.stop(7, child_sid, created.generation, "stop-bs-1", "done")
    branch_exp = BranchRef(user_id=7, run_id="run-exp", branch_id="branch-exp")
    src2_id, src2_idx, src2_fp = _make_source_session(linked_db, session_id="src-2", activity_at=now_box[0])
    create_exp = linked_store.claim_operation(branch_exp, 0, 0, "create-exp", "create", "fp-exp")
    created_exp = await service.create_child(
        7,
        create_exp.receipt_id,
        SourceCut(session_id=src2_id, message_index=src2_idx, fingerprint=src2_fp),
        mode="background",
    )
    now_box[0] = now_box[0] + timedelta(days=8)
    with pytest.raises(LinkedACPError, match="^history_expired$"):
        await service.prompt(
            7,
            created_exp.session_id,
            created_exp.generation,
            "p-exp-1",
            [{"role": "user", "content": "late"}],
        )
    assert created_exp.session_id in fake_runtime.closed_session_ids
    assert linked_store.is_session_teardown_verified(created_exp.session_id) is True

    # Unknown outcome on first-bootstrap turn enters recovery_required and never retries in place.
    branch_unk = BranchRef(user_id=7, run_id="run-unk", branch_id="branch-unk")
    src3_id, src3_idx, src3_fp = _make_source_session(linked_db, session_id="src-3", activity_at=now_box[0])
    create_unk = linked_store.claim_operation(branch_unk, 0, 0, "create-unk", "create", "fp-unk")
    created_unk = await service.create_child(
        7,
        create_unk.receipt_id,
        SourceCut(session_id=src3_id, message_index=src3_idx, fingerprint=src3_fp),
        mode="background",
    )
    fake_runtime.fail_methods.add("prompt")
    unk_rcpt = await service.prompt(
        7,
        created_unk.session_id,
        created_unk.generation,
        "p-unk-1",
        [{"role": "user", "content": "uncertain"}],
    )
    assert unk_rcpt.state == "recovery_required"
    assert linked_store.get_linked_session(created_unk.session_id)["needs_bootstrap"] is True
    dispatches_before = fake_runtime.dispatch_count
    replayed = await service.prompt(
        7,
        created_unk.session_id,
        created_unk.generation,
        "p-unk-1",
        [{"role": "user", "content": "uncertain"}],
    )
    assert replayed.state == "recovery_required"
    assert fake_runtime.dispatch_count == dispatches_before
    with pytest.raises(LinkedACPError, match="^recovery_required$"):
        await service.prompt(
            7,
            created_unk.session_id,
            created_unk.generation,
            "p-unk-2",
            [{"role": "user", "content": "retry"}],
        )


@pytest.mark.asyncio
async def test_capture_preserves_repeated_deltas_dedups_and_handles_integrity_and_overflow(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    fake_runtime: Any,
) -> None:
    capture_limits = LinkedCapacityLimits(
        owner_history_bytes=16384,
        global_history_bytes=65536,
        owner_copies=16,
        global_copies=32,
        owner_receipts=64,
        global_receipts=128,
        owner_runtime_slots=16,
        global_runtime_slots=32,
        receipt_replay_seconds=60,
    )
    service = _make_service(linked_store, fake_runtime, capture_limits, max_turn_bytes=16)

    def _seed(suffix: str) -> str:
        branch = BranchRef(user_id=7, run_id=f"run-cap-{suffix}", branch_id=f"b-{suffix}")
        sid = f"linked-cap-{suffix}"
        rcpt = linked_store.claim_operation(branch, 0, 0, f"c-{suffix}", "create", f"fp-{suffix}")
        linked_store.record_runtime(rcpt.receipt_id, sid, "owner-1", 1)
        linked_store.seed_linked_session(
            session_id=sid, user_id=7, run_id=branch.run_id, branch_id=branch.branch_id, generation=rcpt.generation
        )
        return sid

    # 1. Repeated identical text deltas + identical duplicate (epoch, seq) dedup.
    sid_ok = _seed("ok")
    fake_runtime.next_prompt_response = {
        "session_id": sid_ok,
        "status": "completed",
        "events": [
            {"epoch": 1, "sequence": 1, "type": "text", "text": "ha"},
            {"epoch": 1, "sequence": 1, "type": "text", "text": "ha"},
            {"epoch": 1, "sequence": 2, "type": "text", "text": "ha"},
        ],
        "barrier_sequence": 2,
    }
    rcpt_ok = await service.prompt(7, sid_ok, 1, "cap-ok", [{"role": "user", "content": "laugh"}])
    assert rcpt_ok.state == "completed"
    assert linked_store.get_linked_session(sid_ok)["linked_history_status"] == "saved"
    assert [(m["role"], m["content"]) for m in linked_db.get_messages(sid_ok)] == [
        ("user", "laugh"),
        ("assistant", "haha"),
    ]

    # 2. Interruption with partial text preserves partial text and marks unavailable.
    sid_part = _seed("part")
    fake_runtime.next_prompt_response = {
        "session_id": sid_part,
        "status": "interrupted",
        "events": [{"epoch": 1, "sequence": 1, "type": "text", "text": "half"}],
        "barrier_sequence": 2,
    }
    rcpt_part = await service.prompt(7, sid_part, 1, "cap-part", [{"role": "user", "content": "cut"}])
    assert rcpt_part.state == "recovery_required"
    assert linked_store.get_linked_session(sid_part)["linked_history_status"] == "unavailable"
    assert [(m["role"], m["content"]) for m in linked_db.get_messages(sid_part)] == [
        ("user", "cut"),
        ("assistant", "half"),
    ]

    # 3. Sequence gap / rich block / missing barrier / conflicting dup never fabricate empty assistant message.
    for label, bad_resp in [
        (
            "gap",
            {
                "status": "completed",
                "events": [
                    {"epoch": 1, "sequence": 1, "type": "text", "text": "a"},
                    {"epoch": 1, "sequence": 3, "type": "text", "text": "c"},
                ],
                "barrier_sequence": 3,
            },
        ),
        (
            "rich",
            {
                "status": "completed",
                "events": [{"epoch": 1, "sequence": 1, "type": "tool_use", "text": "x"}],
                "barrier_sequence": 1,
            },
        ),
        (
            "nobarrier",
            {
                "status": "completed",
                "events": [{"epoch": 1, "sequence": 1, "type": "text", "text": "x"}],
            },
        ),
        (
            "conflict",
            {
                "status": "completed",
                "events": [
                    {"epoch": 1, "sequence": 1, "type": "text", "text": "x"},
                    {"epoch": 1, "sequence": 1, "type": "text", "text": "y"},
                ],
                "barrier_sequence": 1,
            },
        ),
        (
            "emptyinter",
            {
                "status": "interrupted",
                "events": [],
                "barrier_sequence": 1,
            },
        ),
    ]:
        sid_bad = _seed(label)
        fake_runtime.next_prompt_response = {"session_id": sid_bad, **bad_resp}
        rcpt_bad = await service.prompt(7, sid_bad, 1, f"cap-{label}", [{"role": "user", "content": "q"}])
        assert rcpt_bad.state == "recovery_required"
        assert linked_store.get_linked_session(sid_bad)["linked_history_status"] == "unavailable"
        msgs_bad = linked_db.get_messages(sid_bad)
        assert all(m["content"] != "" for m in msgs_bad if m["role"] == "assistant")

    # 4. Byte overflow marks capture overflow, records bounded partial text, triggers stop, holds slot if close fails.
    sid_ovf = _seed("ovf")
    fake_runtime.fail_close = True
    fake_runtime.next_prompt_response = {
        "session_id": sid_ovf,
        "status": "completed",
        "events": [
            {"epoch": 1, "sequence": 1, "type": "text", "text": "1234567890"},
            {"epoch": 1, "sequence": 2, "type": "text", "text": "overflow!!"},
        ],
        "barrier_sequence": 2,
    }
    rcpt_ovf = await service.prompt(7, sid_ovf, 1, "cap-ovf", [{"role": "user", "content": "big"}])
    assert rcpt_ovf.state == "recovery_required"
    sess_ovf = linked_store.get_linked_session(sid_ovf)
    assert sess_ovf["linked_history_status"] == "unavailable"
    assert sess_ovf["linked_stop_reason"] == "capture_overflow"
    assert [(m["role"], m["content"]) for m in linked_db.get_messages(sid_ovf)] == [
        ("user", "big"),
        ("assistant", "1234567890"),
    ]
    assert linked_store.is_session_teardown_verified(sid_ovf) is False


@pytest.mark.asyncio
async def test_create_child_gates_profile_source_cut_replay_not_created_and_unknown(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_capacity_limits: LinkedCapacityLimits,
    fake_runtime: Any,
) -> None:
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import SourceCut

    anchor = datetime(2026, 9, 25, 8, 0, tzinfo=timezone.utc)
    now_box = [datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc)]
    src_id, src_idx, src_fp = _make_source_session(linked_db, activity_at=anchor)
    cut = SourceCut(session_id=src_id, message_index=src_idx, fingerprint=src_fp)

    # Ineligible profile fails closed.
    bad_service = _make_service(
        linked_store, fake_runtime, linked_capacity_limits, now_ref=now_box, profile_provider=lambda: None
    )
    b0 = BranchRef(user_id=7, run_id="r0", branch_id="b0")
    r0 = linked_store.claim_operation(b0, 0, 0, "c0", "create", "f0")
    with pytest.raises(LinkedACPError, match="^runtime_unavailable$"):
        await bad_service.create_child(7, r0.receipt_id, cut, mode="background")

    service = _make_service(linked_store, fake_runtime, linked_capacity_limits, now_ref=now_box, retention_days=30)

    # Wrong fingerprint rejected before allocation.
    with pytest.raises(LinkedACPError, match="^idempotency_input_conflict$"):
        await service.create_child(
            7, r0.receipt_id, SourceCut(session_id=src_id, message_index=src_idx, fingerprint="wrong-fp"), mode="background"
        )

    # Rich source message rejected with history_not_restorable.
    rich_id, rich_idx, rich_fp = _make_source_session(
        linked_db,
        session_id="src-rich",
        activity_at=anchor,
        raw_override={"role": "assistant", "tool_calls": [{"id": "t1"}]},
    )
    with pytest.raises(LinkedACPError, match="^history_not_restorable$"):
        await service.create_child(
            7, r0.receipt_id, SourceCut(session_id=rich_id, message_index=rich_idx, fingerprint=rich_fp), mode="background"
        )

    # Successful create preserves inherited linked_conversation_activity_at and replays without double reservation.
    created = await service.create_child(7, r0.receipt_id, cut, mode="background")
    assert created.session_id is not None
    child_meta = linked_store.get_linked_session(created.session_id)
    assert child_meta["linked_conversation_activity_at"] == anchor.isoformat()
    slots_after_create = linked_store.capacity_usage(7)["owner_runtime_slots"]
    replayed = await service.create_child(7, r0.receipt_id, cut, mode="background")
    assert replayed.session_id == created.session_id
    assert linked_store.capacity_usage(7)["owner_runtime_slots"] == slots_after_create
    assert len(fake_runtime.created_session_ids) == 1

    # Definite prelaunch not_created=True releases slot and deletes scratch copy.
    b1 = BranchRef(user_id=7, run_id="r1", branch_id="b1")
    r1 = linked_store.claim_operation(b1, 0, 0, "c1", "create", "f1")
    fake_runtime.next_create_response = {"created": False, "not_created": True}
    nc_rcpt = await service.create_child(7, r1.receipt_id, cut, mode="background")
    assert nc_rcpt.not_created is True
    assert nc_rcpt.runtime_state == "stopped"
    assert linked_store.capacity_usage(7)["owner_runtime_slots"] == slots_after_create

    # Unknown create failure holds slot in recovery_required.
    b2 = BranchRef(user_id=7, run_id="r2", branch_id="b2")
    r2 = linked_store.claim_operation(b2, 0, 0, "c2", "create", "f2")
    fake_runtime.fail_methods.add("create")
    with pytest.raises(LinkedACPError, match="^owner_command_failed$"):
        await service.create_child(7, r2.receipt_id, cut, mode="background")
    assert linked_store.get_operation_by_id(r2.receipt_id).state == "recovery_required"
    assert linked_store.capacity_usage(7)["owner_runtime_slots"] == slots_after_create + 1


@pytest.mark.asyncio
async def test_stop_reconcile_stop_only_authority_and_positive_evidence(
    linked_store: ACPLinkedStore,
    linked_capacity_limits: LinkedCapacityLimits,
    active_linked_session: dict[str, Any],
    fake_runtime: Any,
) -> None:
    revoked: set[int] = set()
    service = _make_service(linked_store, fake_runtime, linked_capacity_limits, revoked_users=revoked)
    sid = active_linked_session["session_id"]
    gen = active_linked_session["generation"]

    # Missing/non-boolean close evidence keeps recovery_required and holds slot.
    fake_runtime.next_close_response = {"session_id": sid, "closed": True}
    ev_partial = await service.stop(7, sid, gen, "stop-partial-1", "user_close")
    assert ev_partial.runtime_stopped is False
    assert ev_partial.resources_destroyed is False
    assert linked_store.is_session_teardown_verified(sid) is False

    # Stop intent denies new prompts immediately.
    with pytest.raises(LinkedACPError, match="^cleanup_pending$"):
        await service.prompt(7, sid, gen, "after-stop-intent", [{"role": "user", "content": "blocked"}])

    # Revoked user cannot create/prompt/read history, while stop-only service authority (user_id=None) succeeds.
    revoked.add(7)
    with pytest.raises(PermissionError):
        await service.read_linked_history(7, sid)
    with pytest.raises(PermissionError):
        await service.prompt(7, sid, gen, "revoked-p", [{"role": "user", "content": "nope"}])

    fake_runtime.next_close_response = None
    ev_full = await service.stop(None, sid, gen, ev_partial.operation_id, "revoked_cleanup")
    assert ev_full.runtime_stopped is True
    assert ev_full.resources_destroyed is True
    assert linked_store.is_session_teardown_verified(sid) is True
    close_cmd = [c for c in fake_runtime.commands if c.method == "close"][-1]
    assert close_cmd.delegation.startswith("stop-only:")
    assert close_cmd.owner_id == active_linked_session["owner_id"]
    assert close_cmd.epoch == active_linked_session["epoch"]

    # Reconcile converges uncertain create -> not_created, and unknown stays recovery_required.
    b_nc = BranchRef(user_id=7, run_id="r-rec-nc", branch_id="b-rec-nc")
    r_nc = linked_store.claim_operation(b_nc, 0, 0, "c-rec-nc", "create", "f-rec-nc")
    linked_store.mark_recovery_required(r_nc.receipt_id)
    fake_runtime.next_lookup_response = {"exists": False, "not_created": True}
    reconciled_nc = await service.reconcile(r_nc.receipt_id)
    assert reconciled_nc.not_created is True
    assert reconciled_nc.runtime_state == "stopped"

    b_unk = BranchRef(user_id=7, run_id="r-rec-unk", branch_id="b-rec-unk")
    r_unk = linked_store.claim_operation(b_unk, 0, 0, "c-rec-unk", "create", "f-rec-unk")
    linked_store.mark_recovery_required(r_unk.receipt_id)
    fake_runtime.next_lookup_response = {"exists": False}
    reconciled_unk = await service.reconcile(r_unk.receipt_id)
    assert reconciled_unk.state == "recovery_required"


@pytest.mark.asyncio
async def test_restart_durability_and_maintenance_bind_to_session_store(
    tmp_path: Path,
    linked_capacity_limits: LinkedCapacityLimits,
    fake_runtime: Any,
) -> None:
    db_path = str(tmp_path / "restart_linked.db")
    db1 = ACPSessionsDB(db_path=db_path)
    store1 = ACPLinkedStore(db1)
    svc1 = _make_service(store1, fake_runtime, linked_capacity_limits)
    branch = BranchRef(user_id=7, run_id="run-rst", branch_id="b-rst")
    rcpt = store1.claim_operation(branch, 0, 0, "c-rst", "create", "fp-rst")
    sid = "linked-rst-1"
    store1.record_runtime(rcpt.receipt_id, sid, "owner-1", 1)
    store1.seed_linked_session(session_id=sid, user_id=7, run_id=branch.run_id, branch_id=branch.branch_id, generation=1)
    first = await svc1.prompt(7, sid, 1, "turn-key-rst", [{"role": "user", "content": "survive restart"}])
    db1.close()

    # Reopen DB and verify completed receipt replay & maintenance verified stop handler.
    db2 = ACPSessionsDB(db_path=db_path)
    try:
        store2 = ACPLinkedStore(db2)
        svc2 = _make_service(store2, fake_runtime, linked_capacity_limits)
        replayed = await svc2.get_prompt_receipt(7, sid, 1, "turn-key-rst")
        assert replayed is not None
        assert replayed.turn_id == first.turn_id
        assert replayed.state == "completed"
        assert fake_runtime.dispatch_count == 1

        session_store = ACPSessionStore(db=db2)
        svc2.bind_to_session_store(session_store)
        stopped = await session_store.request_linked_session_stop(sid, reason="ttl_expired")
        assert stopped is True
        assert store2.is_session_teardown_verified(sid) is True
        assert sid in fake_runtime.closed_session_ids
    finally:
        db2.close()


@pytest.mark.asyncio
async def test_respond_to_permission_denied_on_background_linked_session(
    linked_service: Any,
    active_linked_session: dict[str, Any],
    fake_runtime: Any,
) -> None:
    with pytest.raises(LinkedACPError, match="^unsupported_owner_command$"):
        await linked_service.respond_to_permission(
            7,
            active_linked_session["session_id"],
            active_linked_session["generation"],
            "perm-req-1",
            approved=True,
        )
    assert fake_runtime.dispatch_count == 0


@pytest.mark.asyncio
async def test_owner_actions_reject_stop_only_delegation_and_reconcile_drives_running_stop(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_capacity_limits: LinkedCapacityLimits,
    fake_runtime: Any,
) -> None:
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import SourceCut

    # Stop-only delegation token can never authorize create_child or prompt.
    stop_only_svc = _make_service(
        linked_store,
        fake_runtime,
        linked_capacity_limits,
        delegation_issuer=lambda **kwargs: f"stop-only:{kwargs['session_id']}:{kwargs['method']}",
    )
    src_id, src_idx, src_fp = _make_source_session(linked_db, session_id="src-deleg")
    cut = SourceCut(session_id=src_id, message_index=src_idx, fingerprint=src_fp)
    branch = BranchRef(user_id=7, run_id="r-deleg", branch_id="b-deleg")
    rcpt = linked_store.claim_operation(branch, 0, 0, "c-deleg", "create", "fp-deleg")
    with pytest.raises(LinkedACPError, match="^invalid_owner_command$"):
        await stop_only_svc.create_child(7, rcpt.receipt_id, cut, mode="background")
    assert fake_runtime.dispatch_count == 0

    # Normal service: reconcile drives teardown when runtime is still running with stop intent.
    normal_svc = _make_service(linked_store, fake_runtime, linked_capacity_limits)
    b_run = BranchRef(user_id=7, run_id="r-run-stop", branch_id="b-run-stop")
    r_run = linked_store.claim_operation(b_run, 0, 0, "c-run-stop", "create", "fp-run-stop")
    sid = "linked-run-stop-1"
    linked_store.record_runtime(r_run.receipt_id, sid, "owner-1", 1)
    linked_store.seed_linked_session(session_id=sid, user_id=7, run_id=b_run.run_id, branch_id=b_run.branch_id, generation=1)
    linked_store.record_stop_intent(sid, "ttl_expired")
    fake_runtime.sessions[sid] = {"owner_id": "owner-1", "generation": 1, "epoch": 1}
    fake_runtime.next_lookup_response = {"session_id": sid, "exists": True, "closed": False}

    reconciled = await normal_svc.reconcile(r_run.receipt_id)
    assert reconciled.runtime_state == "stopped"
    assert reconciled.runtime_stopped is True
    assert reconciled.resources_destroyed is True
    assert linked_store.is_session_teardown_verified(sid) is True


@pytest.mark.asyncio
async def test_completed_receipt_gc_waits_for_terminal_teardown_and_replay_window(
    linked_store: ACPLinkedStore,
    linked_capacity_limits: LinkedCapacityLimits,
    active_linked_session: dict[str, Any],
    fake_runtime: Any,
) -> None:
    now_box = [datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc)]
    svc = _make_service(linked_store, fake_runtime, linked_capacity_limits, now_ref=now_box)
    sid = active_linked_session["session_id"]
    prompt_rcpt = await svc.prompt(7, sid, 1, "gc-prompt-1", [{"role": "user", "content": "hi"}])
    linked_store.mark_refs_reconciled(prompt_rcpt.receipt_id)
    linked_store.mark_refs_reconciled(active_linked_session["receipt_id"])

    # Active (non-stopped) generation must never GC even past replay window.
    far_future = datetime.now(timezone.utc) + timedelta(seconds=linked_capacity_limits.receipt_replay_seconds + 120)
    assert linked_store.reclaim_completed_receipts(far_future) == 0

    # After verified stop + reconciliation + replay window, completed prompt receipt is reclaimed.
    ev = await svc.stop(None, sid, 1, "stop-gc-1", "done")
    linked_store.mark_refs_reconciled(ev.operation_id)
    assert linked_store.reclaim_completed_receipts(datetime.now(timezone.utc)) == 0
    assert linked_store.reclaim_completed_receipts(far_future) >= 1
    assert linked_store.get_operation_by_id(prompt_rcpt.receipt_id) is None


# ---------------------------------------------------------------------------
# Fix Round 1 regression tests (Gemini Carbon Task 5 review findings)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prompt_enforces_token_quota_and_budget_auto_stop(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_capacity_limits: LinkedCapacityLimits,
    fake_runtime: Any,
) -> None:
    svc = _make_service(linked_store, fake_runtime, linked_capacity_limits)
    branch = BranchRef(user_id=7, run_id="run-budget", branch_id="b-budget")
    rcpt = linked_store.claim_operation(branch, 0, 0, "c-budget", "create", "fp-budget")
    sid = "linked-budget-1"
    linked_store.record_runtime(rcpt.receipt_id, sid, "owner-1", 1)
    linked_store.seed_linked_session(
        session_id=sid, user_id=7, run_id=branch.run_id, branch_id=branch.branch_id, generation=1
    )
    linked_db.update_session_budget(sid, token_budget=10, auto_terminate_at_budget=True)

    fake_runtime.next_prompt_response = {
        "session_id": sid,
        "status": "completed",
        "events": [{"epoch": 1, "sequence": 1, "type": "text", "text": "done"}],
        "barrier_sequence": 1,
        "usage": {"prompt_tokens": 6, "completion_tokens": 6, "total_tokens": 12},
    }
    first = await svc.prompt(7, sid, 1, "budget-k1", [{"role": "user", "content": "spend"}])
    assert first.state == "completed"
    # Budget hit after turn 1 must mark budget_exhausted and drive verified stop (never blind close).
    sess = linked_store.get_linked_session(sid)
    assert sess["budget_exhausted"] is True
    assert sid in fake_runtime.closed_session_ids
    assert linked_store.is_session_teardown_verified(sid) is True

    # Replay of completed turn 1 STILL succeeds even after budget exhaustion.
    replayed = await svc.prompt(7, sid, 1, "budget-k1", [{"role": "user", "content": "spend"}])
    assert replayed.receipt_id == first.receipt_id

    # New prompt after budget exhaustion fails closed with cleanup_pending.
    with pytest.raises(LinkedACPError, match="^cleanup_pending$"):
        await svc.prompt(7, sid, 1, "budget-k2", [{"role": "user", "content": "more"}])

    # Token quota (without auto_terminate_at_budget) blocks new prompt with runtime_capacity_exceeded.
    branch_q = BranchRef(user_id=7, run_id="run-quota", branch_id="b-quota")
    rcpt_q = linked_store.claim_operation(branch_q, 0, 0, "c-quota", "create", "fp-quota")
    sid_q = "linked-quota-1"
    linked_store.record_runtime(rcpt_q.receipt_id, sid_q, "owner-1", 1)
    linked_store.seed_linked_session(
        session_id=sid_q, user_id=7, run_id=branch_q.run_id, branch_id=branch_q.branch_id, generation=1
    )
    linked_db.configure_quotas(max_tokens_per_session=5)
    linked_db.update_token_usage(sid_q, 5, 0)
    with pytest.raises(LinkedACPError, match="^runtime_capacity_exceeded$"):
        await svc.prompt(7, sid_q, 1, "quota-k1", [{"role": "user", "content": "blocked"}])


@pytest.mark.asyncio
async def test_same_caller_prompt_key_does_not_collide_across_generations(
    linked_store: ACPLinkedStore,
    linked_capacity_limits: LinkedCapacityLimits,
    fake_runtime: Any,
) -> None:
    svc = _make_service(linked_store, fake_runtime, linked_capacity_limits, max_turn_bytes=1024)
    branch = BranchRef(user_id=7, run_id="run-genkey", branch_id="b-genkey")
    c1 = linked_store.claim_operation(branch, 0, 0, "c-gen1", "create", "fp-gen1")
    s1 = "linked-genkey-1"
    linked_store.record_runtime(c1.receipt_id, s1, "owner-1", 1)
    linked_store.seed_linked_session(session_id=s1, user_id=7, run_id=branch.run_id, branch_id=branch.branch_id, generation=1)
    p1 = await svc.prompt(7, s1, 1, "turn-1", [{"role": "user", "content": "first gen"}])
    await svc.stop(7, s1, 1, "stop-gen1", "done")

    fence = linked_store.get_branch_fence(branch)
    c2 = linked_store.claim_operation(branch, fence["current_generation"], fence["history_revision"], "c-gen2", "reopen", "fp-gen2")
    s2 = "linked-genkey-2"
    linked_store.record_runtime(c2.receipt_id, s2, "owner-1", 1)
    linked_store.seed_linked_session(session_id=s2, user_id=7, run_id=branch.run_id, branch_id=branch.branch_id, generation=c2.generation)

    p2 = await svc.prompt(7, s2, c2.generation, "turn-1", [{"role": "user", "content": "second gen"}])
    assert p2.receipt_id != p1.receipt_id
    assert p2.turn_id != p1.turn_id
    assert (await svc.get_prompt_receipt(7, s1, 1, "turn-1")).receipt_id == p1.receipt_id
    assert (await svc.get_prompt_receipt(7, s2, c2.generation, "turn-1")).receipt_id == p2.receipt_id


@pytest.mark.asyncio
async def test_oversized_user_prompt_and_expansion_respect_reserved_storage(
    linked_store: ACPLinkedStore,
    fake_runtime: Any,
) -> None:
    tight_limits = LinkedCapacityLimits(
        owner_history_bytes=200,
        global_history_bytes=400,
        owner_copies=4,
        global_copies=8,
        owner_receipts=16,
        global_receipts=32,
        owner_runtime_slots=2,
        global_runtime_slots=4,
        receipt_replay_seconds=60,
    )
    svc = _make_service(linked_store, fake_runtime, tight_limits, max_turn_bytes=64)
    branch = BranchRef(user_id=7, run_id="run-pbytes", branch_id="b-pbytes")
    rcpt = linked_store.claim_operation(branch, 0, 0, "c-pbytes", "create", "fp-pbytes")
    sid = "linked-pbytes-1"
    linked_store.record_runtime(rcpt.receipt_id, sid, "owner-1", 1)
    linked_store.seed_linked_session(session_id=sid, user_id=7, run_id=branch.run_id, branch_id=branch.branch_id, generation=1)

    with pytest.raises(LinkedACPError, match="^retention_capacity_exceeded$"):
        await svc.prompt(7, sid, 1, "huge-prompt", [{"role": "user", "content": "x" * 200}])
    assert fake_runtime.dispatch_count == 0


@pytest.mark.asyncio
async def test_stop_retry_after_history_revision_advances_and_long_session_id(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_capacity_limits: LinkedCapacityLimits,
    fake_runtime: Any,
) -> None:
    svc = _make_service(linked_store, fake_runtime, linked_capacity_limits, max_turn_bytes=512)
    branch = BranchRef(user_id=7, run_id="run-longstop", branch_id="b-longstop")
    rcpt = linked_store.claim_operation(branch, 0, 0, "c-longstop", "create", "fp-longstop")
    long_sid = "s" * 250
    linked_store.record_runtime(rcpt.receipt_id, long_sid, "owner-1", 1)
    linked_store.seed_linked_session(session_id=long_sid, user_id=7, run_id=branch.run_id, branch_id=branch.branch_id, generation=1)

    # First stop fails close; synthetic stop key derived from long_sid must stay <= 256 chars.
    fake_runtime.fail_close = True
    ev1 = await svc.stop(7, long_sid, 1, f"stop:{long_sid}:g1", "first_try")
    assert ev1.runtime_stopped is False

    # Advance history_revision to simulate an in-flight turn committing before stop retry.
    conn = linked_db._get_conn()
    conn.execute(
        "UPDATE acp_linked_branch_fences SET history_revision = history_revision + 1 "
        "WHERE user_id = ? AND run_id = ? AND branch_id = ?",
        (branch.user_id, branch.run_id, branch.branch_id),
    )
    conn.commit()

    fake_runtime.fail_close = False
    ev2 = await svc.stop(None, long_sid, 1, f"stop:{long_sid}:g1", "retry")
    assert ev2.operation_id == ev1.operation_id
    assert ev2.runtime_stopped is True
    assert ev2.resources_destroyed is True


@pytest.mark.asyncio
async def test_run_retention_maintenance_drives_verified_stop_for_expired_linked_session(
    tmp_path: Path,
    linked_capacity_limits: LinkedCapacityLimits,
    fake_runtime: Any,
) -> None:
    from tldw_Server_API.app.core.DB_Management.ACP_Audit_DB import ACPAuditDB

    db = ACPSessionsDB(db_path=str(tmp_path / "maint_linked.db"))
    try:
        linked_store = ACPLinkedStore(db)
        svc = _make_service(linked_store, fake_runtime, linked_capacity_limits, max_turn_bytes=512)
        session_store = ACPSessionStore(db=db)
        session_store.configure_quotas(session_ttl_seconds=60, max_session_duration_seconds=120)
        svc.bind_to_session_store(session_store)

        old_iso = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
        for idx, should_fail in [(1, True), (2, False)]:
            branch = BranchRef(user_id=7, run_id=f"run-m-{idx}", branch_id=f"b-m-{idx}")
            rcpt = linked_store.claim_operation(branch, 0, 0, f"c-m-{idx}", "create", f"fp-m-{idx}")
            sid = f"linked-maint-{idx}"
            linked_store.record_runtime(rcpt.receipt_id, sid, "owner-1", 1)
            linked_store.seed_linked_session(
                session_id=sid,
                user_id=7,
                run_id=branch.run_id,
                branch_id=branch.branch_id,
                generation=1,
                conversation_activity_at=old_iso,
            )
            conn = db._get_conn()
            conn.execute("UPDATE sessions SET created_at = ?, last_activity_at = ? WHERE session_id = ?", (old_iso, old_iso, sid))
            conn.commit()
            if should_fail:
                fake_runtime.next_close_response = {"session_id": sid, "closed": True}

        audit_db = ACPAuditDB(db_path=str(tmp_path / "audit.db"))
        result = await session_store.run_retention_maintenance(audit_db=audit_db)
        assert result["sessions_evicted"] == 2
        # Unverified stop on session 1 must not abort stopping session 2.
        assert linked_store.is_session_teardown_verified("linked-maint-1") is False
        assert linked_store.is_session_teardown_verified("linked-maint-2") is True
        assert "linked-maint-2" in fake_runtime.closed_session_ids
    finally:
        db.close()


@pytest.mark.asyncio
async def test_predispatch_delegation_failure_create_receipts_empty_completed_and_bad_start_seq(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_capacity_limits: LinkedCapacityLimits,
    fake_runtime: Any,
) -> None:
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import SourceCut

    # 1. Pre-dispatch delegation error deletes undispatched prompt claim instead of wedging session.
    fail_once = {"flag": True}

    def _flaky_issuer(**kwargs):
        if kwargs["method"] == "prompt" and fail_once["flag"]:
            fail_once["flag"] = False
            raise RuntimeError("transient issuer error")
        prefix = "stop-only:" if kwargs["scope"] == "stop_only" else f"owner:{kwargs['user_id']}:"
        return f"{prefix}{kwargs['session_id']}:{kwargs['method']}"

    svc_flaky = _make_service(
        linked_store, fake_runtime, linked_capacity_limits, max_turn_bytes=512, delegation_issuer=_flaky_issuer
    )
    b1 = BranchRef(user_id=7, run_id="run-flaky", branch_id="b-flaky")
    c1 = linked_store.claim_operation(b1, 0, 0, "c-flaky", "create", "fp-flaky")
    s1 = "linked-flaky-1"
    linked_store.record_runtime(c1.receipt_id, s1, "owner-1", 1)
    linked_store.seed_linked_session(session_id=s1, user_id=7, run_id=b1.run_id, branch_id=b1.branch_id, generation=1)
    with pytest.raises(RuntimeError, match="transient issuer error"):
        await svc_flaky.prompt(7, s1, 1, "flaky-k1", [{"role": "user", "content": "hi"}])
    ok = await svc_flaky.prompt(7, s1, 1, "flaky-k2", [{"role": "user", "content": "hi again"}])
    assert ok.state == "completed"

    # 2. create_child reserves receipts=2 (create + teardown stop).
    src_id, src_idx, src_fp = _make_source_session(linked_db, session_id="src-r2")
    svc = _make_service(linked_store, fake_runtime, linked_capacity_limits, max_turn_bytes=512)
    b2 = BranchRef(user_id=7, run_id="run-r2", branch_id="b-r2")
    c2 = linked_store.claim_operation(b2, 0, 0, "c-r2", "create", "fp-r2")
    created = await svc.create_child(7, c2.receipt_id, SourceCut(session_id=src_id, message_index=src_idx, fingerprint=src_fp))
    res_row = linked_db._get_conn().execute(
        "SELECT receipts FROM acp_linked_capacity_reservations WHERE receipt_id = ?", (c2.receipt_id,)
    ).fetchone()
    assert int(res_row["receipts"]) == 2

    # 3. Completed turn with empty assistant text fails capture integrity and preserves needs_bootstrap.
    fake_runtime.next_prompt_response = {
        "session_id": created.session_id,
        "status": "completed",
        "events": [],
        "barrier_sequence": 0,
    }
    empty_rcpt = await svc.prompt(7, created.session_id, created.generation, "empty-k1", [{"role": "user", "content": "silent"}])
    assert empty_rcpt.state == "recovery_required"
    assert linked_store.get_linked_session(created.session_id)["linked_history_status"] == "unavailable"
    assert linked_store.get_linked_session(created.session_id)["needs_bootstrap"] is True

    # 4. Invalid start_sequence (0, bool, str) raises capture_integrity_error instead of coercing to 1.
    await svc.stop(7, s1, 1, "stop-flaky-before-seq", "done")
    b3 = BranchRef(user_id=7, run_id="run-seq", branch_id="b-seq")
    c3 = linked_store.claim_operation(b3, 0, 0, "c-seq", "create", "fp-seq")
    s3 = "linked-seq-1"
    linked_store.record_runtime(c3.receipt_id, s3, "owner-1", 1)
    linked_store.seed_linked_session(session_id=s3, user_id=7, run_id=b3.run_id, branch_id=b3.branch_id, generation=1)
    fake_runtime.next_prompt_response = {
        "session_id": s3,
        "status": "completed",
        "events": [{"epoch": 1, "sequence": 1, "type": "text", "text": "x"}],
        "barrier_sequence": 1,
        "start_sequence": 0,
    }
    bad_seq_rcpt = await svc.prompt(7, s3, 1, "badseq-k1", [{"role": "user", "content": "badseq"}])
    assert bad_seq_rcpt.state == "recovery_required"
    assert linked_store.get_linked_session(s3)["linked_history_status"] == "unavailable"


@pytest.mark.asyncio
async def test_reconcile_unbound_create_timeout_not_created_and_live_orphan(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_capacity_limits: LinkedCapacityLimits,
    fake_runtime: Any,
) -> None:
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import SourceCut

    src_id, src_idx, src_fp = _make_source_session(linked_db, session_id="src-unbound-rec")
    cut = SourceCut(session_id=src_id, message_index=src_idx, fingerprint=src_fp)
    svc = _make_service(linked_store, fake_runtime, linked_capacity_limits)
    baseline = linked_store.capacity_usage(7)
    orig_request = fake_runtime.request
    create_error: list[BaseException | None] = [None]

    async def _wrapped_request(command: Any) -> dict[str, object]:
        if command.method == "create" and create_error[0] is not None:
            err = create_error[0]
            create_error[0] = None
            raise err
        return await orig_request(command)

    fake_runtime.request = _wrapped_request

    # Path A: create times out -> reconcile gets not_created=True -> purges scratch copy & releases capacity.
    b_nc = BranchRef(user_id=7, run_id="r-ub-nc", branch_id="b-ub-nc")
    r_nc = linked_store.claim_operation(b_nc, 0, 0, "c-ub-nc", "create", "fp-ub-nc")
    create_error[0] = TimeoutError("lost ack")
    with pytest.raises(LinkedACPError, match="^owner_command_failed$"):
        await svc.create_child(7, r_nc.receipt_id, cut, mode="background")
    seeded_nc = linked_store.get_seeded_linked_session_id(7, b_nc.run_id, b_nc.branch_id, 1)
    assert seeded_nc is not None

    fake_runtime.next_lookup_response = {"exists": False, "not_created": True}
    rec_nc = await svc.reconcile(r_nc.receipt_id)
    assert rec_nc.state == "completed"
    assert rec_nc.not_created is True
    assert rec_nc.runtime_state == "stopped"
    assert linked_store.get_linked_session(seeded_nc) is None
    assert linked_store.capacity_usage(7)["owner_copies"] == baseline["owner_copies"]
    assert linked_store.capacity_usage(7)["owner_history_bytes"] == baseline["owner_history_bytes"]
    assert linked_store.capacity_usage(7)["owner_runtime_slots"] == baseline["owner_runtime_slots"]
    lookup_nc = [c for c in fake_runtime.commands if c.method == "lookup"][-1]
    assert lookup_nc.session_id == seeded_nc

    # Path B: create times out while runtime actually launched -> reconcile binds (preserving recovery_required) and stops.
    b_live = BranchRef(user_id=7, run_id="r-ub-live", branch_id="b-ub-live")
    r_live = linked_store.claim_operation(b_live, 0, 0, "c-ub-live", "create", "fp-ub-live")
    create_error[0] = TimeoutError("lost ack after launch")
    with pytest.raises(LinkedACPError, match="^owner_command_failed$"):
        await svc.create_child(7, r_live.receipt_id, cut, mode="background")
    seeded_live = linked_store.get_seeded_linked_session_id(7, b_live.run_id, b_live.branch_id, 1)
    assert seeded_live is not None
    fake_runtime.sessions[seeded_live] = {"owner_id": "owner-1", "generation": 1, "epoch": 1}
    fake_runtime.next_lookup_response = {
        "session_id": seeded_live,
        "exists": True,
        "closed": False,
        "owner_id": "owner-1",
        "epoch": 1,
    }

    rec_live = await svc.reconcile(r_live.receipt_id)
    assert rec_live.session_id == seeded_live
    assert rec_live.runtime_state == "stopped"
    assert rec_live.runtime_stopped is True
    assert rec_live.resources_destroyed is True
    assert linked_store.is_session_teardown_verified(seeded_live) is True
    assert seeded_live in fake_runtime.closed_session_ids

    # Path C: stop receipt lookup includes binding cleanup_handle.
    linked_store.set_cleanup_handle(r_live.receipt_id, "ch-binding-1")
    b_ch = BranchRef(user_id=7, run_id="r-ch", branch_id="b-ch")
    r_ch = linked_store.claim_operation(b_ch, 0, 0, "c-ch", "create", "fp-ch")
    sid_ch = "linked-ch-1"
    linked_store.record_runtime(r_ch.receipt_id, sid_ch, "owner-1", 1)
    linked_store.seed_linked_session(session_id=sid_ch, user_id=7, run_id=b_ch.run_id, branch_id=b_ch.branch_id, generation=1)
    linked_store.set_cleanup_handle(r_ch.receipt_id, "ch-from-create")
    s_ch = linked_store.claim_operation(b_ch, 1, 0, "s-ch", "stop", "fp-s-ch")
    linked_store.mark_recovery_required(s_ch.receipt_id)
    fake_runtime.next_lookup_response = {"runtime_stopped": True, "resources_destroyed": True}
    await svc.reconcile(s_ch.receipt_id)
    lookup_ch = [c for c in fake_runtime.commands if c.method == "lookup"][-1]
    assert lookup_ch.params.get("cleanup_handle") == "ch-from-create"


@pytest.mark.asyncio
async def test_linked_history_status_background_init_and_unavailable_on_failed_dispatch(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_capacity_limits: LinkedCapacityLimits,
    fake_runtime: Any,
) -> None:
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import SourceCut

    now_box = [datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc)]
    src_id, src_idx, src_fp = _make_source_session(linked_db, session_id="src-hstat")
    cut = SourceCut(session_id=src_id, message_index=src_idx, fingerprint=src_fp)
    svc = _make_service(linked_store, fake_runtime, linked_capacity_limits, now_ref=now_box, max_turn_bytes=512)

    # Interactive child starts as 'saved'.
    bi = BranchRef(user_id=7, run_id="r-hi", branch_id="b-hi")
    ci = linked_store.claim_operation(bi, 0, 0, "c-hi", "create", "fp-hi")
    rcpt_i = await svc.create_child(7, ci.receipt_id, cut, mode="interactive")
    assert linked_store.get_linked_session(rcpt_i.session_id)["linked_history_status"] == "saved"
    assert await svc.read_linked_history(7, rcpt_i.session_id)

    # Unprompted background child starts as 'none' and blocks external history read / fork until verified turn.
    bb = BranchRef(user_id=7, run_id="r-hb", branch_id="b-hb")
    cb = linked_store.claim_operation(bb, 0, 0, "c-hb", "create", "fp-hb")
    rcpt_b = await svc.create_child(7, cb.receipt_id, cut, mode="background")
    sid_b = rcpt_b.session_id
    assert linked_store.get_linked_session(sid_b)["linked_history_status"] == "none"
    with pytest.raises(LinkedACPError, match="^history_not_restorable$"):
        await svc.read_linked_history(7, sid_b)
    with pytest.raises(LinkedACPError, match="^history_not_restorable$"):
        linked_store.capture_source_cut(7, sid_b, now=now_box[0], retention_days=30)

    # Prompt bootstrap read still succeeds on unprompted background child and upgrades status to 'saved'.
    p_ok = await svc.prompt(7, sid_b, 1, "pb-ok", [{"role": "user", "content": "first turn"}])
    assert p_ok.state == "completed"
    assert linked_store.get_linked_session(sid_b)["linked_history_status"] == "saved"
    assert await svc.read_linked_history(7, sid_b)

    # Free runtime slots before launching the third child (owner_runtime_slots=2).
    await svc.stop(7, rcpt_i.session_id, 1, "stop-hi", "done")
    await svc.stop(7, sid_b, 1, "stop-hb", "done")

    # Timed-out / cancelled prompt dispatch atomically flips linked_history_status -> 'unavailable' and blocks read/cut/fork.
    bf = BranchRef(user_id=7, run_id="r-hf", branch_id="b-hf")
    cf = linked_store.claim_operation(bf, 0, 0, "c-hf", "create", "fp-hf")
    rcpt_f = await svc.create_child(7, cf.receipt_id, cut, mode="interactive")
    sid_f = rcpt_f.session_id
    orig_request = fake_runtime.request

    async def _timeout_prompt_request(command: Any) -> dict[str, object]:
        if command.method == "prompt":
            raise TimeoutError("dispatch timed out")
        return await orig_request(command)

    fake_runtime.request = _timeout_prompt_request
    failed_p = await svc.prompt(7, sid_f, 1, "pf-timeout", [{"role": "user", "content": "boom"}])
    assert failed_p.state == "recovery_required"
    assert linked_store.get_linked_session(sid_f)["linked_history_status"] == "unavailable"
    with pytest.raises(LinkedACPError, match="^history_not_restorable$"):
        await svc.read_linked_history(7, sid_f)
    with pytest.raises(LinkedACPError, match="^history_not_restorable$"):
        linked_store.capture_source_cut(7, sid_f, now=now_box[0], retention_days=30)
    bf2 = BranchRef(user_id=7, run_id="r-hf2", branch_id="b-hf2")
    cf2 = linked_store.claim_operation(bf2, 0, 0, "c-hf2", "create", "fp-hf2")
    fake_runtime.request = orig_request
    with pytest.raises(LinkedACPError, match="^history_not_restorable$"):
        linked_store.copy_linked_prefix_session(
            source_cut=SourceCut(session_id=sid_f, message_index=0, fingerprint=src_fp),
            new_session_id="child-should-fail",
            branch=bf2,
            generation=1,
            mode="background",
            now=now_box[0],
            retention_days=30,
        )
    assert linked_store.get_operation_by_id(cf2.receipt_id) is not None


def test_normalize_linked_prompt_accepts_acp_v1_text_blocks_and_ensure_ascii_fingerprint() -> None:
    import hashlib
    import json

    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
        canonical_prompt_fingerprint,
        normalize_linked_prompt,
    )

    msg_form = [{"role": "user", "content": "hello café"}]
    v1_default = [{"type": "text", "text": "hello café"}]
    v1_role = [{"role": "user", "type": "text", "text": "hello café"}]

    assert normalize_linked_prompt(v1_default) == msg_form
    assert normalize_linked_prompt(v1_role) == msg_form
    expected_fp = hashlib.sha256(
        json.dumps(msg_form, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    assert canonical_prompt_fingerprint(msg_form) == expected_fp
    assert canonical_prompt_fingerprint(v1_default) == expected_fp
    assert canonical_prompt_fingerprint(v1_role) == expected_fp

    for bad in (
        [{"type": "image", "text": "nope"}],
        [{"type": "text", "text": "hi", "extra": "forbidden"}],
        [{"role": "user", "content": [{"type": "text", "text": "nested"}]}],
        [{"role": "tool", "type": "text", "text": "tool role"}],
    ):
        with pytest.raises(LinkedACPError, match="^invalid_operation_claim$"):
            normalize_linked_prompt(bad)


@pytest.mark.asyncio
async def test_reconcile_session_unbound_create_and_pending_crash_recovery(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_capacity_limits: LinkedCapacityLimits,
    fake_runtime: Any,
) -> None:
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import SourceCut

    src_id, src_idx, src_fp = _make_source_session(linked_db, session_id="src-r2-rec")
    cut = SourceCut(session_id=src_id, message_index=src_idx, fingerprint=src_fp)
    svc = _make_service(linked_store, fake_runtime, linked_capacity_limits, max_turn_bytes=512)
    orig_request = fake_runtime.request
    create_error: list[BaseException | None] = [None]

    async def _wrapped_request(command: Any) -> dict[str, object]:
        if command.method == "create" and create_error[0] is not None:
            err = create_error[0]
            create_error[0] = None
            raise err
        return await orig_request(command)

    fake_runtime.request = _wrapped_request

    # 1. reconcile_session finds unbound timed-out create via seeded session_id (not_created=True).
    b_nc = BranchRef(user_id=7, run_id="r-rs-nc", branch_id="b-rs-nc")
    r_nc = linked_store.claim_operation(b_nc, 0, 0, "c-rs-nc", "create", "fp-rs-nc")
    create_error[0] = TimeoutError("lost ack nc")
    with pytest.raises(LinkedACPError, match="^owner_command_failed$"):
        await svc.create_child(7, r_nc.receipt_id, cut, mode="background")
    seeded_nc = linked_store.get_seeded_linked_session_id(7, b_nc.run_id, b_nc.branch_id, 1)
    assert seeded_nc is not None
    fake_runtime.next_lookup_response = {"exists": False, "not_created": True}
    rec_nc = await svc.reconcile_session(7, seeded_nc, 1)
    assert rec_nc.receipt_id == r_nc.receipt_id
    assert rec_nc.not_created is True
    assert rec_nc.runtime_state == "stopped"
    assert linked_store.get_linked_session(seeded_nc) is None

    # 2. reconcile_session finds unbound timed-out create via seeded session_id (exists=True, closed=False).
    b_live = BranchRef(user_id=7, run_id="r-rs-live", branch_id="b-rs-live")
    r_live = linked_store.claim_operation(b_live, 0, 0, "c-rs-live", "create", "fp-rs-live")
    create_error[0] = TimeoutError("lost ack live")
    with pytest.raises(LinkedACPError, match="^owner_command_failed$"):
        await svc.create_child(7, r_live.receipt_id, cut, mode="background")
    seeded_live = linked_store.get_seeded_linked_session_id(7, b_live.run_id, b_live.branch_id, 1)
    assert seeded_live is not None
    fake_runtime.sessions[seeded_live] = {"owner_id": "owner-1", "generation": 1, "epoch": 1}
    fake_runtime.next_lookup_response = {
        "session_id": seeded_live,
        "exists": True,
        "closed": False,
        "owner_id": "owner-1",
        "epoch": 1,
    }
    rec_live = await svc.reconcile_session(7, seeded_live, 1)
    assert rec_live.receipt_id == r_live.receipt_id
    assert rec_live.session_id == seeded_live
    assert rec_live.runtime_stopped is True
    assert linked_store.is_session_teardown_verified(seeded_live) is True

    # 3. Hard-crashed state='pending' unbound create recovers cleanly on reconcile(exists=True, closed=False).
    b_pend = BranchRef(user_id=7, run_id="r-pend-crash", branch_id="b-pend-crash")
    r_pend = linked_store.claim_operation(b_pend, 0, 0, "c-pend-crash", "create", "fp-pend-crash")
    sid_pend = "seeded-pend-crash-1"
    linked_store.seed_linked_session(
        session_id=sid_pend,
        user_id=7,
        run_id=b_pend.run_id,
        branch_id=b_pend.branch_id,
        generation=1,
        history_status="none",
        needs_bootstrap=True,
    )
    assert linked_store.get_operation_by_id(r_pend.receipt_id).state == "pending"
    fake_runtime.sessions[sid_pend] = {"owner_id": "owner-1", "generation": 1, "epoch": 1}
    fake_runtime.next_lookup_response = {
        "session_id": sid_pend,
        "exists": True,
        "closed": False,
        "owner_id": "owner-1",
        "epoch": 1,
    }
    rec_pend = await svc.reconcile(r_pend.receipt_id)
    assert rec_pend.session_id == sid_pend
    assert rec_pend.runtime_state == "stopped"
    assert rec_pend.runtime_stopped is True
    assert rec_pend.resources_destroyed is True
    assert linked_store.is_session_teardown_verified(sid_pend) is True
    assert sid_pend in fake_runtime.closed_session_ids


@pytest.mark.asyncio
async def test_reconcile_healthy_completed_active_reopen_and_post_bind_crash_slots(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_capacity_limits: LinkedCapacityLimits,
    fake_runtime: Any,
) -> None:
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import SourceCut

    src_id, src_idx, src_fp = _make_source_session(linked_db, session_id="src-c1-reopen")
    cut = SourceCut(session_id=src_id, message_index=src_idx, fingerprint=src_fp)
    svc = _make_service(linked_store, fake_runtime, linked_capacity_limits, max_turn_bytes=512)
    baseline_slots = linked_store.capacity_usage(7)["owner_runtime_slots"]

    # 1. Healthy completed active reopen is untouched by reconcile() and excluded from reconcile_session().
    b_healthy = BranchRef(user_id=7, run_id="r-c1-healthy", branch_id="b-c1-healthy")
    r_healthy = linked_store.claim_operation(b_healthy, 0, 0, "k-c1-healthy", "reopen", "fp-c1-healthy")
    created = await svc.create_child(7, r_healthy.receipt_id, cut, mode="interactive")
    linked_store.mark_completed(r_healthy.receipt_id, refs_reconciled=False)
    assert created.session_id is not None
    assert linked_store.capacity_usage(7)["owner_runtime_slots"] == baseline_slots + 1

    lookup_calls_before = [c for c in fake_runtime.commands if c.method == "lookup"]
    reconciled_healthy = await svc.reconcile(r_healthy.receipt_id)
    assert reconciled_healthy.state == "completed"
    assert reconciled_healthy.runtime_state == "active"
    assert [c for c in fake_runtime.commands if c.method == "lookup"] == lookup_calls_before
    assert created.session_id not in fake_runtime.closed_session_ids

    with pytest.raises(LinkedACPError, match="^operation_not_found$"):
        await svc.reconcile_session(7, created.session_id, created.generation)
    after_session_rec = linked_store.get_operation_by_id(r_healthy.receipt_id)
    assert after_session_rec is not None
    assert after_session_rec.state == "completed"
    assert after_session_rec.runtime_state == "active"

    # 2. Crash after record_runtime (state=pending and state=recovery_required) stops live runtime & releases slot.
    for idx, crash_state in enumerate(("pending", "recovery_required"), start=1):
        b_crash = BranchRef(user_id=7, run_id=f"r-c1-crash-{idx}", branch_id=f"b-c1-crash-{idx}")
        r_crash = linked_store.claim_operation(b_crash, 0, 0, f"k-c1-crash-{idx}", "reopen", f"fp-c1-crash-{idx}")
        bound = await svc.create_child(7, r_crash.receipt_id, cut, mode="interactive")
        assert bound.session_id is not None
        if crash_state == "recovery_required":
            linked_store.mark_recovery_required(r_crash.receipt_id)
        before_crash = linked_store.get_operation_by_id(r_crash.receipt_id)
        assert before_crash is not None and before_crash.state == crash_state
        sess_meta = linked_store.get_linked_session(bound.session_id)
        assert sess_meta is not None and sess_meta["linked_stop_intent_at"] is None

        slots_before = linked_store.capacity_usage(7)["owner_runtime_slots"]
        fake_runtime.next_lookup_response = {
            "session_id": bound.session_id,
            "exists": True,
            "closed": False,
            "owner_id": "owner-1",
            "epoch": 1,
        }
        stopped = await svc.reconcile(r_crash.receipt_id)
        assert stopped.runtime_state == "stopped"
        assert stopped.runtime_stopped is True
        assert stopped.resources_destroyed is True
        assert bound.session_id in fake_runtime.closed_session_ids
        assert linked_store.capacity_usage(7)["owner_runtime_slots"] == slots_before - 1


@pytest.mark.asyncio
async def test_get_prompt_receipt_runs_store_reads_off_event_loop(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_capacity_limits: LinkedCapacityLimits,
    fake_runtime: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import SourceCut

    src_id, src_idx, src_fp = _make_source_session(linked_db, session_id="src-m2-offloop")
    cut = SourceCut(session_id=src_id, message_index=src_idx, fingerprint=src_fp)
    svc = _make_service(linked_store, fake_runtime, linked_capacity_limits, max_turn_bytes=512)
    b = BranchRef(user_id=7, run_id="r-m2-offloop", branch_id="b-m2-offloop")
    rcpt = linked_store.claim_operation(b, 0, 0, "k-m2-create", "create", "fp-m2-create")
    created = await svc.create_child(7, rcpt.receipt_id, cut, mode="background")
    assert created.session_id is not None

    loop_thread_id = threading.get_ident()
    observed_threads: dict[str, int] = {}
    orig_get_session = linked_store.get_linked_session
    orig_get_op = linked_store.get_operation_for_session

    def _spied_get_session(session_id: str) -> dict[str, Any] | None:
        observed_threads["get_linked_session"] = threading.get_ident()
        return orig_get_session(session_id)

    def _spied_get_op(*args: Any, **kwargs: Any) -> Any:
        observed_threads["get_operation_for_session"] = threading.get_ident()
        return orig_get_op(*args, **kwargs)

    monkeypatch.setattr(linked_store, "get_linked_session", _spied_get_session)
    monkeypatch.setattr(linked_store, "get_operation_for_session", _spied_get_op)

    res = await svc.get_prompt_receipt(7, created.session_id, created.generation, "missing-key")
    assert res is None
    assert observed_threads["get_linked_session"] != loop_thread_id
    assert observed_threads["get_operation_for_session"] != loop_thread_id
