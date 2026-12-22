"""Unit and real-store integration tests for ChatMacroACPBranchRunner."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import Any

import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
    BranchRef,
    LinkedACPError,
    LinkedCapacityLimits,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.macro_runtime_eligibility import (
    REQUIRED_CHECKS,
    MacroRuntimeProfile,
    build_launch_fingerprint,
)
from tldw_Server_API.app.core.Chat_Macros.acp_branch_runner import ChatMacroACPBranchRunner
from tldw_Server_API.app.core.Chat_Macros.branch_runner import BranchExecutionContext
from tldw_Server_API.app.core.Chat_Macros.context_snapshot import MacroContextSnapshot
from tldw_Server_API.app.core.DB_Management.acp_linked_store import ACPLinkedStore
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.services.acp_linked_session_service import (
    ACPLinkedSessionService,
    compute_source_cut_fingerprint,
)

pytestmark = pytest.mark.unit


def _seed_parent_session(
    db: ACPSessionsDB,
    store: ACPLinkedStore,
    *,
    session_id: str = "parent-1",
    user_id: int = 7,
    messages: list[dict[str, str]] | None = None,
    now: datetime | None = None,
) -> Any:
    msgs = messages or [
        {"role": "user", "content": "Initial question"},
        {"role": "assistant", "content": "Initial answer"},
    ]
    stamp = (now or datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc)).isoformat()
    db.register_session(session_id, user_id=user_id, agent_type="custom", name="parent")
    conn = db._get_conn()
    conn.execute(
        "UPDATE sessions SET status = 'active', created_at = ?, last_activity_at = ?, "
        "linked_conversation_activity_at = ?, message_count = ? WHERE session_id = ?",
        (stamp, stamp, stamp, len(msgs), session_id),
    )
    for idx, msg in enumerate(msgs):
        conn.execute(
            "INSERT INTO session_messages (session_id, message_index, role, content, timestamp, raw_data) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, idx, msg["role"], msg["content"], stamp, json.dumps(msg)),
        )
    conn.commit()
    return store.capture_source_cut(
        user_id,
        session_id,
        now=now or datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc),
        retention_days=30,
    )


def _make_context(
    branch: BranchRef,
    source_cut: Any,
    *,
    attempt: int = 1,
    retain_history: bool = True,
    retention_source: str = "explicit",
) -> BranchExecutionContext:
    return BranchExecutionContext(
        branch=branch,
        attempt=attempt,
        create_key=f"macro:{branch.run_id}:{branch.branch_id}:a{attempt}:create",
        prompt_key=f"macro:{branch.run_id}:{branch.branch_id}:a{attempt}:prompt",
        source_cut=source_cut,
        strategy="acp_fork",
        retain_history=retain_history,
        retention_source=retention_source,  # type: ignore[arg-type]  # test passes valid literal values
    )


@pytest.mark.asyncio
async def test_retained_acp_branch_copies_prefix_captures_turn_and_stops_child(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_service: ACPLinkedSessionService,
    fake_runtime: Any,
    branch_ref: BranchRef,
) -> None:
    cut = _seed_parent_session(linked_db, linked_store)
    # Append a later parent turn that must NOT enter the forked child.
    conn = linked_db._get_conn()
    conn.execute(
        "INSERT INTO session_messages (session_id, message_index, role, content, timestamp, raw_data) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (
            "parent-1",
            2,
            "user",
            "Post-cut message",
            "2026-09-27T12:01:00+00:00",
            json.dumps({"role": "user", "content": "Post-cut message"}),
        ),
    )
    conn.commit()
    fake_runtime.next_prompt_response = {
        "status": "completed",
        "events": [
            {"epoch": 1, "sequence": 1, "type": "text", "text": "Branch "},
            {"epoch": 1, "sequence": 2, "type": "text", "text": "summary."},
        ],
        "barrier_sequence": 2,
    }

    runner = ChatMacroACPBranchRunner(linked_service)
    ctx = _make_context(branch_ref, cut, retain_history=True, retention_source="explicit")
    result = await runner.run_branch(
        prompt="Summarize prefix",
        snapshot=MacroContextSnapshot(acp_session_id="parent-1"),
        model_selection={},
        execution_context=ctx,
    )

    assert result.status == "completed"
    assert result.text == "Branch summary."
    assert result.acp_history_status == "saved"
    assert result.acp_runtime_status == "stopped"
    assert result.acp_generation == 1
    assert result.acp_history_revision == 1
    assert result.acp_latest_session_id is not None
    assert result.acp_root_session_id == "parent-1"
    assert result.acp_active_receipt_id is not None
    assert result.acp_cleanup_receipt_id is not None
    assert result.cleanup_error_code is None
    assert result.acp_latest_session_id in fake_runtime.closed_session_ids

    # Parent stays active with all 3 original messages untouched.
    parent = linked_db.get_session("parent-1")
    assert parent is not None and parent["status"] == "active"
    assert len(linked_db.get_messages("parent-1")) == 3

    # Child copied exact prefix (2 messages) plus the new user/assistant turn (4 total).
    child_msgs = linked_db.get_messages(result.acp_latest_session_id)
    assert [(m["role"], m["content"]) for m in child_msgs] == [
        ("user", "Initial question"),
        ("assistant", "Initial answer"),
        ("user", "Summarize prefix"),
        ("assistant", "Branch summary."),
    ]
    assert linked_store.is_session_teardown_verified(result.acp_latest_session_id) is True


@pytest.mark.asyncio
async def test_temporary_acp_branch_purges_scratch_copy_and_preserves_other_retained_heads(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_service: ACPLinkedSessionService,
    fake_runtime: Any,
) -> None:
    cut = _seed_parent_session(linked_db, linked_store)
    runner = ChatMacroACPBranchRunner(linked_service)

    retained_res = await runner.run_branch(
        prompt="Keep me",
        snapshot=MacroContextSnapshot(acp_session_id="parent-1"),
        model_selection={},
        execution_context=_make_context(
            BranchRef(user_id=7, run_id="r-keep", branch_id="b-keep"),
            cut,
            retain_history=True,
            retention_source="explicit",
        ),
    )
    assert retained_res.status == "completed"
    assert retained_res.acp_latest_session_id is not None

    temp_res = await runner.run_branch(
        prompt="Discard scratch",
        snapshot=MacroContextSnapshot(acp_session_id="parent-1"),
        model_selection={},
        execution_context=_make_context(
            BranchRef(user_id=7, run_id="r-temp", branch_id="b-temp"),
            cut,
            retain_history=False,
            retention_source="temporary",
        ),
    )
    assert temp_res.status == "completed"
    assert temp_res.text == "ok"
    assert temp_res.acp_history_status == "none"
    assert temp_res.acp_runtime_status == "stopped"
    assert temp_res.acp_latest_session_id is None
    assert temp_res.cleanup_error_code is None
    assert len(fake_runtime.created_session_ids) == 2
    temp_sid = fake_runtime.created_session_ids[1]
    assert temp_sid in fake_runtime.closed_session_ids
    assert linked_db.get_session(temp_sid) is None
    assert linked_db.get_messages(temp_sid) == []

    # Parent and retained branch remain intact.
    assert linked_db.get_session("parent-1") is not None
    assert linked_db.get_session(retained_res.acp_latest_session_id) is not None


@pytest.mark.asyncio
async def test_cleanup_failure_after_successful_output_preserves_completed_text(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_service: ACPLinkedSessionService,
    fake_runtime: Any,
    branch_ref: BranchRef,
) -> None:
    cut = _seed_parent_session(linked_db, linked_store)
    fake_runtime.fail_close = True
    fake_runtime.next_prompt_response = {
        "status": "completed",
        "events": [{"epoch": 1, "sequence": 1, "type": "text", "text": "Useful answer."}],
        "barrier_sequence": 1,
    }

    runner = ChatMacroACPBranchRunner(linked_service)
    result = await runner.run_branch(
        prompt="Analyze",
        snapshot=MacroContextSnapshot(acp_session_id="parent-1"),
        model_selection={},
        execution_context=_make_context(branch_ref, cut, retain_history=True),
    )

    assert result.status == "completed"
    assert result.text == "Useful answer."
    assert result.acp_history_status == "saved"
    assert result.acp_runtime_status == "unknown"
    assert result.acp_cleanup_receipt_id is not None
    assert result.cleanup_error_code in {"recovery_required", "cleanup_pending"}


@pytest.mark.asyncio
async def test_capture_error_stops_child_and_never_marks_saved(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_service: ACPLinkedSessionService,
    fake_runtime: Any,
) -> None:
    cut = _seed_parent_session(linked_db, linked_store)
    runner = ChatMacroACPBranchRunner(linked_service)

    # Capture error leaves partial history unavailable, never saved, and stops child.
    fake_runtime.next_prompt_response = {
        "status": "completed",
        "events": [{"epoch": 1, "sequence": 1, "type": "text", "text": "partial"}],
        "barrier_sequence": 2,
    }
    cap_res = await runner.run_branch(
        prompt="Bad capture",
        snapshot=MacroContextSnapshot(acp_session_id="parent-1"),
        model_selection={},
        execution_context=_make_context(BranchRef(user_id=7, run_id="r-cap", branch_id="b-cap"), cut),
    )
    assert cap_res.status == "failed"
    assert cap_res.acp_history_status == "unavailable"
    assert cap_res.acp_runtime_status == "stopped"
    assert cap_res.retry_disposition == "recovery_required"
    assert fake_runtime.created_session_ids[0] in fake_runtime.closed_session_ids


@pytest.mark.asyncio
async def test_cancellation_during_prompt_stops_child_in_finally(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_service: ACPLinkedSessionService,
    fake_runtime: Any,
) -> None:
    cut = _seed_parent_session(linked_db, linked_store)
    runner = ChatMacroACPBranchRunner(linked_service)

    # Cancellation during prompt stops the child in finally.
    started = asyncio.Event()
    gate = asyncio.Event()
    fake_runtime.started = started
    fake_runtime.gate = gate
    task = asyncio.create_task(
        runner.run_branch(
            prompt="Will cancel",
            snapshot=MacroContextSnapshot(acp_session_id="parent-1"),
            model_selection={},
            execution_context=_make_context(BranchRef(user_id=7, run_id="r-can", branch_id="b-can"), cut),
        )
    )
    started_task = asyncio.create_task(started.wait())
    done, _ = await asyncio.wait({started_task, task}, return_when=asyncio.FIRST_COMPLETED)
    if task in done and not started.is_set():
        started_task.cancel()
        raise AssertionError(f"task exited before prompt started: {task.result()!r}")
    await started_task
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    cancelled_sid = fake_runtime.created_session_ids[0]
    assert cancelled_sid in fake_runtime.closed_session_ids
    cancelled_sess = linked_store.get_linked_session(cancelled_sid)
    assert cancelled_sess is not None
    assert cancelled_sess["status"] == "closed"
    assert bool(cancelled_sess["linked_teardown_verified"]) is True
    # Only the active parent session occupies a slot; the cancelled child slot was released.
    assert linked_store.capacity_usage(7)["owner_runtime_slots"] == 1
    # A prompt receipt in recovery_required marks history untrusted, not a live runtime.
    assert linked_store.is_session_teardown_verified(cancelled_sid) is True


@pytest.mark.asyncio
async def test_unknown_create_and_not_created_and_capacity_denial_dispositions(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    fake_runtime: Any,
) -> None:
    cut = _seed_parent_session(linked_db, linked_store)
    fp = build_launch_fingerprint(
        profile_key="reviewed",
        agent_version="1.0.0",
        runner_version="1.0.0",
        backend="acp_downstream",
        config_fingerprint="cfg-1",
    )
    profile = MacroRuntimeProfile(
        profile_key="reviewed",
        agent_version="1.0.0",
        runner_version="1.0.0",
        backend="acp_downstream",
        launch_fingerprint=fp,
        proof_ref="proof-1",
        verified_checks=REQUIRED_CHECKS,
    )

    async def allow_owner(user_id: int, branch: BranchRef, session_id: str | None, action: str) -> None:
        del session_id, action
        if user_id != branch.user_id:
            raise PermissionError("forbidden")

    normal_limits = LinkedCapacityLimits(
        owner_history_bytes=16384,
        global_history_bytes=65536,
        owner_copies=4,
        global_copies=8,
        owner_receipts=16,
        global_receipts=32,
        owner_runtime_slots=2,
        global_runtime_slots=4,
        receipt_replay_seconds=60,
    )
    service = ACPLinkedSessionService(
        linked_store,
        fake_runtime,
        allow_owner,
        lambda: datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc),
        normal_limits,
        profile_provider=lambda: (profile, fp),
        max_turn_bytes=4096,
    )
    runner = ChatMacroACPBranchRunner(service)

    # Known not_created=True is retryable_prelaunch.
    fake_runtime.next_create_response = {"created": False, "not_created": True}
    nc_res = await runner.run_branch(
        prompt="Retryable",
        snapshot=MacroContextSnapshot(acp_session_id="parent-1"),
        model_selection={},
        execution_context=_make_context(BranchRef(user_id=7, run_id="r-nc", branch_id="b-nc"), cut),
    )
    assert nc_res.status == "failed"
    assert nc_res.retry_disposition == "retryable_prelaunch"
    assert nc_res.acp_runtime_status == "stopped"

    # Unknown create error is recovery_required.
    fake_runtime.fail_methods.add("create")
    unk_res = await runner.run_branch(
        prompt="Unknown create",
        snapshot=MacroContextSnapshot(acp_session_id="parent-1"),
        model_selection={},
        execution_context=_make_context(BranchRef(user_id=7, run_id="r-unk", branch_id="b-unk"), cut),
    )
    assert unk_res.status == "failed"
    assert unk_res.retry_disposition == "recovery_required"
    assert unk_res.acp_runtime_status == "unknown"
    fake_runtime.fail_methods.discard("create")

    # Capacity exceeded before launch is non_retryable and marks receipt not_created.
    tiny_limits = LinkedCapacityLimits(
        owner_history_bytes=10,
        global_history_bytes=10,
        owner_copies=1,
        global_copies=1,
        owner_receipts=4,
        global_receipts=4,
        owner_runtime_slots=1,
        global_runtime_slots=1,
        receipt_replay_seconds=60,
    )
    tiny_service = ACPLinkedSessionService(
        linked_store,
        fake_runtime,
        allow_owner,
        lambda: datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc),
        tiny_limits,
        profile_provider=lambda: (profile, fp),
        max_turn_bytes=4096,
    )
    cap_branch = BranchRef(user_id=7, run_id="r-cap-err", branch_id="b-cap-err")
    cap_res = await ChatMacroACPBranchRunner(tiny_service).run_branch(
        prompt="Too big",
        snapshot=MacroContextSnapshot(acp_session_id="parent-1"),
        model_selection={},
        execution_context=_make_context(cap_branch, cut),
    )
    assert cap_res.status == "failed"
    assert cap_res.error_code == "retention_capacity_exceeded"
    assert cap_res.retry_disposition == "non_retryable"
    assert cap_res.acp_runtime_status == "stopped"
    cap_rcpt = linked_store.get_operation(cap_branch, "macro:r-cap-err:b-cap-err:a1:create", "create")
    assert cap_rcpt is not None and cap_rcpt.not_created is True


def test_capture_source_cut_rejects_expired_missing_and_rich_content(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
) -> None:
    now = datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc)
    cut = _seed_parent_session(linked_db, linked_store, now=now)
    assert cut.session_id == "parent-1"
    assert cut.message_index == 1
    assert cut.fingerprint == compute_source_cut_fingerprint(
        [
            {"role": "user", "content": "Initial question"},
            {"role": "assistant", "content": "Initial answer"},
        ]
    )

    # Wrong owner gets operation_not_found.
    with pytest.raises(LinkedACPError, match="^operation_not_found$"):
        linked_store.capture_source_cut(999, "parent-1", now=now, retention_days=30)

    # Expired session gets history_expired.
    old = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    _seed_parent_session(linked_db, linked_store, session_id="old-1", now=old)
    with pytest.raises(LinkedACPError, match="^history_expired$"):
        linked_store.capture_source_cut(7, "old-1", now=now, retention_days=30)

    # Rich content gets history_not_restorable.
    linked_db.register_session("rich-1", user_id=7, agent_type="custom", name="rich")
    conn = linked_db._get_conn()
    conn.execute(
        "UPDATE sessions SET linked_conversation_activity_at = ? WHERE session_id = 'rich-1'",
        (now.isoformat(),),
    )
    conn.execute(
        "INSERT INTO session_messages (session_id, message_index, role, content, timestamp, raw_data) "
        "VALUES ('rich-1', 0, 'assistant', 'hi', ?, ?)",
        (now.isoformat(), json.dumps({"role": "assistant", "tool_calls": [{"id": "t1"}]})),
    )
    conn.commit()
    with pytest.raises(LinkedACPError, match="^history_not_restorable$"):
        linked_store.capture_source_cut(7, "rich-1", now=now, retention_days=30)


@pytest.mark.asyncio
async def test_temporary_run_forwards_token_usage_before_purge(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_service: ACPLinkedSessionService,
    fake_runtime: Any,
    branch_ref: BranchRef,
) -> None:
    cut = _seed_parent_session(linked_db, linked_store)
    fake_runtime.next_prompt_response = {
        "status": "completed",
        "events": [{"epoch": 1, "sequence": 1, "type": "text", "text": "Counted reply"}],
        "barrier_sequence": 1,
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }
    res = await ChatMacroACPBranchRunner(linked_service).run_branch(
        prompt="Count tokens",
        snapshot=MacroContextSnapshot(acp_session_id="parent-1"),
        model_selection={},
        execution_context=_make_context(branch_ref, cut, retain_history=False, retention_source="temporary"),
    )
    assert res.status == "completed"
    assert res.acp_history_status == "none"
    assert res.usage == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}


@pytest.mark.asyncio
async def test_close_failure_uses_real_stop_receipt_id_and_is_runtime_eligible(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_service: ACPLinkedSessionService,
    fake_runtime: Any,
    branch_ref: BranchRef,
) -> None:
    cut = _seed_parent_session(linked_db, linked_store)
    runner = ChatMacroACPBranchRunner(linked_service)
    assert runner.is_runtime_eligible() is True

    ineligible_service = ACPLinkedSessionService(
        linked_store,
        fake_runtime,
        linked_service._authorizer,
        linked_service._clock,
        None,
        profile_provider=lambda: None,
    )
    assert ChatMacroACPBranchRunner(ineligible_service).is_runtime_eligible() is False

    fake_runtime.fail_close = True
    res = await runner.run_branch(
        prompt="Fail close",
        snapshot=MacroContextSnapshot(acp_session_id="parent-1"),
        model_selection={},
        execution_context=_make_context(branch_ref, cut, retain_history=True),
    )
    assert res.status == "completed"
    assert res.acp_runtime_status == "unknown"
    assert res.acp_cleanup_receipt_id is not None
    # Real stop receipt ID, not the create receipt ID.
    stop_rcpt = linked_store.get_operation_by_id(res.acp_cleanup_receipt_id)
    assert stop_rcpt is not None and stop_rcpt.kind == "stop"


async def _run_integrated_timeout_case(
    *,
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_service: ACPLinkedSessionService,
    fake_runtime: Any,
    tmp_path: Any,
    fail_close: bool,
) -> tuple[Any, Any]:
    from tldw_Server_API.app.core.Chat_Macros.executor import ChatMacroExecutor
    from tldw_Server_API.app.core.Chat_Macros.parser import load_macro_definition
    from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    cut = _seed_parent_session(linked_db, linked_store)
    macro = load_macro_definition(
        """
schema_version: 1
name: acp_timeout
command: acp_timeout
execution:
  branch_strategy: acp_fork
  timeout_seconds: 1
  retries_per_branch: 0
steps:
  - id: summary
    type: branch_prompt
    label: Summary
    output: summary
    prompt: Slow prompt.
  - id: merge
    type: merge
    consumes: [summary]
    output: final
"""
    )

    class _NoopNative:
        async def run_branch(self, **_kwargs: Any) -> Any:
            raise AssertionError("native runner must never run")

    db = CharactersRAGDB(str(tmp_path / "timeout_macros.db"), client_id="acp_timeout_test")
    try:
        repo = ChatMacroRepository(db)
        executor = ChatMacroExecutor(
            repository=repo,
            macro_loader=lambda _r: macro,
            branch_runner=_NoopNative(),
            acp_branch_runner=ChatMacroACPBranchRunner(linked_service),
        )
        fake_runtime.started = asyncio.Event()
        fake_runtime.gate = asyncio.Event()
        fake_runtime.fail_close = fail_close
        run = repo.create_run(
            user_id="7",
            macro_name=macro.name,
            macro_command=macro.command,
            normalized_args={},
            acp_session_id="parent-1",
            context_snapshot={
                "acp_session_id": "parent-1",
                "source_cut": cut.model_dump(mode="json"),
                "retention_intent": True,
                "retention_source": "explicit",
            },
        )
        saved = await executor.execute_run(run.run_id)
        branch = repo.list_branches(run.run_id)[0]
        return saved, branch
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_integrated_executor_timeout_clean_stop(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_service: ACPLinkedSessionService,
    fake_runtime: Any,
    tmp_path: Any,
) -> None:
    saved, branch = await _run_integrated_timeout_case(
        linked_db=linked_db,
        linked_store=linked_store,
        linked_service=linked_service,
        fake_runtime=fake_runtime,
        tmp_path=tmp_path,
        fail_close=False,
    )
    assert saved.status == "failed"
    assert branch.error_code == "timeout"
    assert branch.acp_generation == 1
    assert branch.acp_runtime_status == "stopped"
    assert branch.acp_cleanup_receipt_id is not None
    stop_rcpt = linked_store.get_operation_by_id(branch.acp_cleanup_receipt_id)
    assert stop_rcpt is not None and stop_rcpt.kind == "stop"


@pytest.mark.asyncio
async def test_integrated_executor_timeout_failed_stop(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_service: ACPLinkedSessionService,
    fake_runtime: Any,
    tmp_path: Any,
) -> None:
    saved, branch = await _run_integrated_timeout_case(
        linked_db=linked_db,
        linked_store=linked_store,
        linked_service=linked_service,
        fake_runtime=fake_runtime,
        tmp_path=tmp_path,
        fail_close=True,
    )
    assert saved.status == "failed"
    assert branch.error_code == "timeout"
    assert branch.acp_generation == 1
    assert branch.acp_runtime_status == "unknown"
    assert branch.acp_cleanup_receipt_id is not None
    stop_rcpt = linked_store.get_operation_by_id(branch.acp_cleanup_receipt_id)
    assert stop_rcpt is not None and stop_rcpt.kind == "stop"


@pytest.mark.asyncio
async def test_integrated_retained_retry_preserves_origin_reconciles_and_reclaims_superseded(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_capacity_limits: LinkedCapacityLimits,
    fake_runtime: Any,
    tmp_path: Any,
) -> None:
    from datetime import timedelta

    from tldw_Server_API.app.core.Chat_Macros.executor import ChatMacroExecutor
    from tldw_Server_API.app.core.Chat_Macros.parser import load_macro_definition
    from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    base_now = datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc)
    cut = _seed_parent_session(linked_db, linked_store, now=base_now)
    fp = build_launch_fingerprint(
        profile_key="reviewed-gc",
        agent_version="1.0.0",
        runner_version="1.0.0",
        backend="acp_downstream",
        config_fingerprint="cfg-gc",
    )
    profile = MacroRuntimeProfile(
        profile_key="reviewed-gc",
        agent_version="1.0.0",
        runner_version="1.0.0",
        backend="acp_downstream",
        launch_fingerprint=fp,
        proof_ref="proof-gc",
        verified_checks=REQUIRED_CHECKS,
    )

    async def allow_owner(user_id: int, branch: BranchRef, session_id: str | None, action: str) -> None:
        del session_id, action
        if user_id != branch.user_id:
            raise PermissionError("forbidden")

    service = ACPLinkedSessionService(
        linked_store,
        fake_runtime,
        allow_owner,
        lambda: base_now,
        linked_capacity_limits,
        profile_provider=lambda: (profile, fp),
        max_turn_bytes=1024,
    )
    real_runner = ChatMacroACPBranchRunner(service)

    class _RetryingWrapper:
        def __init__(self) -> None:
            self.calls = 0

        def is_runtime_eligible(self) -> bool:
            return real_runner.is_runtime_eligible()

        def reconcile_branch_receipts(self, branch: BranchRef, generation: int) -> int:
            return real_runner.reconcile_branch_receipts(branch, generation)

        async def run_branch(self, **kwargs: Any) -> Any:
            self.calls += 1
            if self.calls == 1:
                fake_runtime.next_create_response = {"created": False, "not_created": True}
                return await real_runner.run_branch(**kwargs)
            res1 = await real_runner.run_branch(**kwargs)
            assert res1.status == "completed"
            return res1

    macro = load_macro_definition(
        """
schema_version: 1
name: acp_retry_gc
command: acp_retry_gc
execution:
  branch_strategy: acp_fork
  retries_per_branch: 1
steps:
  - id: summary
    type: branch_prompt
    label: Summary
    output: summary
    prompt: Retry then succeed.
  - id: merge
    type: merge
    consumes: [summary]
    output: final
"""
    )

    class _NoopNative:
        async def run_branch(self, **_kwargs: Any) -> Any:
            raise AssertionError("native runner must never run")

    db = CharactersRAGDB(str(tmp_path / "retry_gc_macros.db"), client_id="acp_retry_gc_test")
    try:
        repo = ChatMacroRepository(db)
        run = repo.create_run(
            user_id="7",
            macro_name=macro.name,
            macro_command=macro.command,
            normalized_args={},
            acp_session_id="parent-1",
            context_snapshot={
                "acp_session_id": "parent-1",
                "source_cut": cut.model_dump(mode="json"),
                "retention_intent": True,
                "retention_source": "explicit",
            },
        )
        executor = ChatMacroExecutor(
            repository=repo,
            macro_loader=lambda _r: macro,
            branch_runner=_NoopNative(),
            acp_branch_runner=_RetryingWrapper(),
        )
        saved = await executor.execute_run(run.run_id)
        branch = repo.list_branches(run.run_id)[0]
        assert saved.status == "completed"
        assert branch.acp_generation == 2
        assert branch.acp_history_status == "saved"
        assert branch.acp_latest_session_id is not None
        assert branch.acp_child_session_id == branch.acp_latest_session_id
        assert branch.acp_root_session_id == "parent-1"

        # Both gen 1 (not_created) and gen 2 (retained saved) receipts are reconciled!
        future = datetime.now(timezone.utc) + timedelta(seconds=120)
        reclaimed_rcpts = linked_store.reclaim_completed_receipts(future, receipt_replay_seconds=60)
        assert reclaimed_rcpts >= 1
        bref = BranchRef(user_id=7, run_id=run.run_id, branch_id=branch.branch_id)
        gen1_rcpt = linked_store.get_operation(bref, f"macro:{run.run_id}:{branch.branch_id}:a1:create", "create")
        assert gen1_rcpt is None

        # Verify superseded gen-1 history copy is also reclaimed when gen 2 is active head.
        bref2 = BranchRef(user_id=7, run_id="r-sup", branch_id="b-sup")
        res_a = await real_runner.run_branch(
            prompt="Old head",
            snapshot=MacroContextSnapshot(acp_session_id="parent-1"),
            model_selection={},
            execution_context=_make_context(bref2, cut, attempt=1, retain_history=True),
        )
        res_b = await real_runner.run_branch(
            prompt="New head",
            snapshot=MacroContextSnapshot(acp_session_id="parent-1"),
            model_selection={},
            execution_context=_make_context(bref2, cut, attempt=2, retain_history=True),
        )
        assert res_a.acp_latest_session_id is not None and res_b.acp_latest_session_id is not None
        # Origin root session preserved across generations (parent-1 lineage).
        assert res_b.acp_root_session_id == "parent-1"
        assert res_a.acp_root_session_id == "parent-1"
        assert res_b.acp_latest_session_id != res_a.acp_latest_session_id
        assert real_runner.reconcile_branch_receipts(bref2, 1) >= 1
        assert real_runner.reconcile_branch_receipts(bref2, 2) >= 1
        # Keep both live heads protected; only superseded res_a is reclaimed.
        reclaimed_hist = linked_store.reclaim_history(
            base_now + timedelta(minutes=1),
            {branch.acp_latest_session_id, res_b.acp_latest_session_id},
            retention_days=30,
        )
        assert reclaimed_hist == 1
        assert linked_db.get_session(res_a.acp_latest_session_id) is None
        assert linked_db.get_session(res_b.acp_latest_session_id) is not None
        assert linked_db.get_session(branch.acp_latest_session_id) is not None
        # Once the executor's retained head is superseded, it is also reclaimable (refs_reconciled=1).
        reclaimed_executor_head = linked_store.reclaim_history(
            base_now + timedelta(minutes=1),
            {res_b.acp_latest_session_id},
            retention_days=30,
        )
        assert reclaimed_executor_head == 1
        assert linked_db.get_session(branch.acp_latest_session_id) is None
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_prompt_recovery_required_vs_pending_teardown_temp_purge_and_reclaim(
    linked_db: ACPSessionsDB,
    linked_store: ACPLinkedStore,
    linked_service: ACPLinkedSessionService,
    fake_runtime: Any,
) -> None:
    from datetime import timedelta

    cut = _seed_parent_session(linked_db, linked_store)
    baseline = linked_store.capacity_usage(7)
    runner = ChatMacroACPBranchRunner(linked_service)

    # (a) In-flight pending prompt must still keep is_session_teardown_verified False.
    b_pend = BranchRef(user_id=7, run_id="r-pend", branch_id="b-pend")
    c_pend = linked_store.claim_operation(b_pend, 0, 0, "c-pend", "create", "fp-pend")
    sid_pend = "linked-pend-1"
    linked_store.record_runtime(c_pend.receipt_id, sid_pend, "owner-1", 1)
    linked_store.seed_linked_session(
        session_id=sid_pend,
        user_id=7,
        run_id=b_pend.run_id,
        branch_id=b_pend.branch_id,
        generation=1,
        history_status="saved",
    )
    linked_store.claim_operation(b_pend, 1, 0, "p-pend", "prompt", "fp-p-pend")
    stop_pend = await linked_service.stop(None, sid_pend, 1, "stop-pend-1", "done")
    assert stop_pend.runtime_stopped is True
    assert linked_store.is_session_teardown_verified(sid_pend) is False

    # (b) Temporary branch with failed/timed-out prompt purges scratch copy and releases copies + history_bytes.
    baseline = linked_store.capacity_usage(7)
    orig_request = fake_runtime.request

    async def _timeout_prompt_request(command: Any) -> dict[str, object]:
        if command.method == "prompt":
            raise TimeoutError("temp prompt timeout")
        return await orig_request(command)

    fake_runtime.request = _timeout_prompt_request
    b_tmp = BranchRef(user_id=7, run_id="r-tmp-fail", branch_id="b-tmp-fail")
    tmp_res = await runner.run_branch(
        prompt="Temp failing turn",
        snapshot=MacroContextSnapshot(acp_session_id="parent-1"),
        model_selection={},
        execution_context=_make_context(b_tmp, cut, retain_history=False, retention_source="temporary"),
    )
    assert tmp_res.status == "failed"
    assert tmp_res.acp_runtime_status == "stopped"
    assert tmp_res.acp_history_status == "none"
    assert len(fake_runtime.created_session_ids) == 1
    tmp_sid = fake_runtime.created_session_ids[0]
    assert linked_db.get_session(tmp_sid) is None
    after_tmp = linked_store.capacity_usage(7)
    assert after_tmp["owner_copies"] == baseline["owner_copies"]
    assert after_tmp["owner_history_bytes"] == baseline["owner_history_bytes"]
    assert after_tmp["owner_runtime_slots"] == baseline["owner_runtime_slots"]

    # (c) Retained branch with failed prompt is reclaimable by reclaim_history once superseded/expired,
    # releasing storage while keeping recovery_required prompt receipt intact (never deleted by GC).
    b_ret = BranchRef(user_id=7, run_id="r-ret-fail", branch_id="b-ret-fail")
    ret_res = await runner.run_branch(
        prompt="Retained failing turn",
        snapshot=MacroContextSnapshot(acp_session_id="parent-1"),
        model_selection={},
        execution_context=_make_context(b_ret, cut, retain_history=True, retention_source="explicit"),
    )
    assert ret_res.status == "failed"
    assert ret_res.acp_latest_session_id is not None
    ret_sid = ret_res.acp_latest_session_id
    assert linked_store.is_session_teardown_verified(ret_sid) is True
    assert runner.reconcile_branch_receipts(b_ret, 1) >= 1
    reclaimed = linked_store.reclaim_history(datetime(2026, 9, 27, 13, 0, tzinfo=timezone.utc), set(), retention_days=30)
    assert reclaimed == 1
    assert linked_db.get_session(ret_sid) is None
    after_ret = linked_store.capacity_usage(7)
    assert after_ret["owner_copies"] == baseline["owner_copies"]
    assert after_ret["owner_history_bytes"] == baseline["owner_history_bytes"]
    far_future = datetime.now(timezone.utc) + timedelta(days=2)
    linked_store.reclaim_completed_receipts(far_future, receipt_replay_seconds=60)
    assert ret_res.acp_active_receipt_id is not None
    kept_prompt = linked_store.get_operation_by_id(ret_res.acp_active_receipt_id)
    assert kept_prompt is not None
    assert kept_prompt.state == "recovery_required"
