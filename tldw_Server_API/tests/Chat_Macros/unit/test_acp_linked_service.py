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
