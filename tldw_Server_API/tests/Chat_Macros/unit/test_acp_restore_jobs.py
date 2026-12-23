"""Unit tests for governed Jobs-backed ACP restore and reconciliation."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
    BranchRef,
    LinkedACPError,
    LinkedCapacityLimits,
    OperationReceipt,
    StopEvidence,
    compute_source_cut_fingerprint,
)
from tldw_Server_API.app.core.Chat_Macros.acp_restore import (
    CHAT_MACRO_ACP_OPEN_JOB_TYPE,
    CHAT_MACRO_ACP_RECONCILE_JOB_TYPE,
    handle_chat_macro_acp_open_job,
    handle_chat_macro_acp_reconcile_job,
    open_acp_branch,
    project_branch_lifecycle,
    restore_job_key,
    sync_branch_projection_from_acp,
    validate_restore_job,
)
from tldw_Server_API.app.core.Chat_Macros.jobs import (
    CHAT_MACROS_DOMAIN,
    chat_macro_jobs_queue,
    should_cancel_chat_macro_job,
)
from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository
from tldw_Server_API.app.core.DB_Management.acp_linked_store import ACPLinkedStore
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services.acp_linked_session_service import ACPLinkedSessionService

pytestmark = pytest.mark.unit


class _FakeOwnerRuntime:
    """In-memory owner runtime double supporting create, prompt, lookup, and verified close."""

    def __init__(self, *, owner_id: str = "owner-a") -> None:
        self.owner_id = owner_id
        self.sessions: dict[str, dict[str, Any]] = {}
        self.commands: list[Any] = []
        self.next_epoch = 1
        self.fail_create_with: Exception | None = None
        self.close_verified = True
        self.lookup_override: dict[str, Any] | None = None
        self.lookup_exc: Exception | None = None
        self.assistant_reply = "Continued answer."

    async def request(self, command: Any) -> dict[str, Any]:
        self.commands.append(command)
        method = command.method
        if method == "create":
            if self.fail_create_with is not None:
                raise self.fail_create_with
            epoch = self.next_epoch
            self.next_epoch += 1
            self.sessions[command.session_id] = {
                "owner_id": self.owner_id,
                "epoch": epoch,
                "generation": command.generation,
                "receipt_id": command.operation_id,
                "closed": False,
                "runtime_stopped": False,
                "resources_destroyed": False,
                "cleanup_handle": f"handle-{command.session_id}",
            }
            return {
                "created": True,
                "session_id": command.session_id,
                "owner_id": self.owner_id,
                "epoch": epoch,
                "cleanup_handle": f"handle-{command.session_id}",
            }
        if method == "prompt":
            state = self.sessions.get(command.session_id)
            if state is None or state["closed"]:
                raise RuntimeError("runtime closed")
            return {
                "status": "completed",
                "start_sequence": 1,
                "barrier_sequence": 1,
                "events": [{"epoch": state["epoch"], "sequence": 1, "text": self.assistant_reply}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
            }
        if method == "cancel":
            return {"cancelled": True}
        if method == "close":
            state = self.sessions.get(command.session_id)
            if state is None:
                return {"runtime_stopped": False, "resources_destroyed": False}
            if self.close_verified:
                state["closed"] = True
                state["runtime_stopped"] = True
                state["resources_destroyed"] = True
                return {"runtime_stopped": True, "resources_destroyed": True}
            return {"runtime_stopped": False, "resources_destroyed": False}
        if method == "lookup":
            if self.lookup_exc is not None:
                raise self.lookup_exc
            if self.lookup_override is not None:
                return dict(self.lookup_override)
            state = self.sessions.get(command.session_id)
            if state is None:
                for sid, info in self.sessions.items():
                    if info["receipt_id"] == command.params.get("receipt_id"):
                        state = info
                        break
            if state is None:
                return {"exists": False, "not_created": True}
            return {
                "exists": True,
                "owner_id": state["owner_id"],
                "epoch": state["epoch"],
                "closed": state["closed"],
                "runtime_stopped": state["runtime_stopped"],
                "resources_destroyed": state["resources_destroyed"],
            }
        raise AssertionError(f"Unexpected owner command method: {method}")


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


def _limits() -> LinkedCapacityLimits:
    return LinkedCapacityLimits(
        owner_history_bytes=1_000_000,
        global_history_bytes=5_000_000,
        owner_copies=20,
        global_copies=100,
        owner_receipts=200,
        global_receipts=1000,
        owner_runtime_slots=10,
        global_runtime_slots=50,
        receipt_replay_seconds=60,
    )


def _seed_source_and_retained_branch(
    *,
    acp_db: ACPSessionsDB,
    store: ACPLinkedStore,
    repo: ChatMacroRepository,
    user_id: int = 11,
    run_id: str = "run-1",
    branch_id: str = "branch-1",
    step_id: str = "s1",
    run_status: str = "completed",
    branch_status: str = "completed",
    activity_at: datetime | None = None,
    session_id: str = "acp-child-1",
) -> tuple[BranchRef, str]:
    ts = (activity_at or datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc)).isoformat()
    msgs = [
        {"role": "user", "content": "Original question"},
        {"role": "assistant", "content": "Immutable macro output"},
    ]
    acp_db.register_session(session_id, user_id=user_id, agent_type="custom", name="macro-child")
    conn = acp_db._get_conn()
    conn.execute(
        "UPDATE sessions SET status='closed', created_at=?, last_activity_at=?, message_count=?, "
        "linked_run_id=?, linked_branch_id=?, linked_generation=1, linked_root_session_id=?, "
        "linked_conversation_activity_at=?, linked_history_status='saved', linked_history_bytes=?, "
        "linked_teardown_verified=1 WHERE session_id=?",
        (ts, ts, len(msgs), run_id, branch_id, session_id, ts, 256, session_id),
    )
    for idx, msg in enumerate(msgs):
        conn.execute(
            "INSERT INTO session_messages (session_id, message_index, role, content, timestamp, raw_data) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, idx, msg["role"], msg["content"], ts, json.dumps(msg)),
        )
    conn.execute(
        "INSERT INTO acp_linked_branch_fences ("
        "user_id, run_id, branch_id, current_generation, stopped_generation, history_revision, "
        "latest_session_id, root_session_id, active_receipt_id, updated_at"
        ") VALUES (?, ?, ?, 1, 1, 1, ?, ?, 'orig-rcpt', ?)",
        (user_id, run_id, branch_id, session_id, session_id, ts),
    )
    conn.commit()
    repo.create_run(
        user_id=str(user_id),
        run_id=run_id,
        macro_name="digest",
        macro_command="digest",
        normalized_args={},
        status=run_status,
    )
    repo.upsert_branch(
        run_id,
        branch_id=branch_id,
        step_id=step_id,
        status=branch_status,
        output_text="Immutable macro output",
        retained=True,
        execution_strategy="acp_fork",
        retention_intent=True,
        retention_source="macro",
        acp_child_session_id=session_id,
        acp_root_session_id=session_id,
        acp_latest_session_id=session_id,
        acp_generation=1,
        acp_history_revision=1,
        acp_history_status="saved",
        acp_runtime_status="stopped",
        acp_active_receipt_id="orig-rcpt",
    )
    return BranchRef(user_id=user_id, run_id=run_id, branch_id=branch_id), session_id


def _make_env(tmp_path: Path, *, now_box: list[datetime] | None = None) -> dict[str, Any]:
    acp_db = ACPSessionsDB(db_path=tmp_path / "acp_sessions.db")
    store = ACPLinkedStore(acp_db)
    chat_db = CharactersRAGDB(db_path=tmp_path / "ChaChaNotes.db", client_id="restore-test")
    repo = ChatMacroRepository(chat_db)
    repo.ensure_ready()
    jm = JobManager(db_path=tmp_path / "jobs.db")
    runtime = _FakeOwnerRuntime()
    clock_box = now_box or [datetime(2026, 9, 27, 12, 10, tzinfo=timezone.utc)]
    revoked: set[int] = set()

    async def _authorizer(user_id: int, branch: BranchRef, session_id: str | None, action: str) -> None:
        del branch, session_id, action
        if user_id in revoked:
            raise PermissionError("access_revoked")

    linked_svc = ACPLinkedSessionService(
        store,
        runtime,
        _authorizer,
        lambda: clock_box[0],
        _limits(),
        profile_provider=_eligible_profile,
        retention_days=30,
        max_turn_bytes=4096,
    )
    return {
        "acp_db": acp_db,
        "store": store,
        "chat_db": chat_db,
        "repo": repo,
        "jm": jm,
        "runtime": runtime,
        "clock_box": clock_box,
        "revoked": revoked,
        "authorizer": _authorizer,
        "linked_svc": linked_svc,
    }


def _close_env(env: dict[str, Any]) -> None:
    env["chat_db"].close_connection()
    env["acp_db"].close()


def _make_receipt(
    *,
    receipt_id: str = "rcpt-1",
    user_id: int = 11,
    run_id: str = "run-1",
    branch_id: str = "branch-1",
    generation: int = 2,
    job_key: str | None = None,
) -> OperationReceipt:
    return OperationReceipt(
        receipt_id=receipt_id,
        branch=BranchRef(user_id=user_id, run_id=run_id, branch_id=branch_id),
        generation=generation,
        kind="reopen",
        state="pending",
        input_fingerprint="a" * 64,
        job_key=job_key or restore_job_key(receipt_id),
        expected_generation=generation - 1,
        expected_history_revision=1,
        history_revision=1,
        runtime_state="creating",
    )


def _valid_job(receipt: OperationReceipt, *, queue: str | None = None) -> dict[str, Any]:
    return {
        "id": 1,
        "domain": CHAT_MACROS_DOMAIN,
        "queue": queue or chat_macro_jobs_queue(),
        "job_type": CHAT_MACRO_ACP_OPEN_JOB_TYPE,
        "owner_user_id": str(receipt.branch.user_id),
        "idempotency_key": receipt.job_key or restore_job_key(receipt.receipt_id),
        "status": "queued",
        "payload": {
            "receipt_id": receipt.receipt_id,
            "run_id": receipt.branch.run_id,
            "branch_id": receipt.branch.branch_id,
            "generation": receipt.generation,
            "user_id": receipt.branch.user_id,
        },
    }


def test_job_key_is_receipt_derived_not_raw_client_key() -> None:
    assert restore_job_key("receipt-1") != restore_job_key("receipt-2")
    assert restore_job_key("receipt-1") == "chat-macro-acp:receipt:receipt-1"
    with pytest.raises(ValueError):
        restore_job_key("   ")


def test_two_owners_sharing_raw_client_key_get_distinct_job_keys(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    try:
        b1, _ = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
            user_id=11,
            run_id="run-owner-11",
            branch_id="b-11",
            session_id="child-11",
        )
        b2, _ = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
            user_id=22,
            run_id="run-owner-22",
            branch_id="b-22",
            session_id="child-22",
        )

        async def _run() -> None:
            r1 = await open_acp_branch(
                b1.user_id,
                b1.run_id,
                b1.branch_id,
                1,
                1,
                "same-client-key",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=env["jm"],
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            r2 = await open_acp_branch(
                b2.user_id,
                b2.run_id,
                b2.branch_id,
                1,
                1,
                "same-client-key",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=env["jm"],
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            assert r1.job_key is not None and r2.job_key is not None
            assert r1.job_key != r2.job_key
            assert "same-client-key" not in r1.job_key
            assert "same-client-key" not in r2.job_key

        asyncio.run(_run())
    finally:
        _close_env(env)


@pytest.mark.parametrize(
    ("mutator"),
    [
        lambda j: j.__setitem__("domain", "other"),
        lambda j: j.__setitem__("queue", "other-queue"),
        lambda j: j.__setitem__("job_type", "chat_macro_run"),
        lambda j: j.__setitem__("owner_user_id", "999"),
        lambda j: j.__setitem__("idempotency_key", "wrong-key"),
        lambda j: j["payload"].__setitem__("receipt_id", "other-receipt"),
        lambda j: j["payload"].__setitem__("run_id", "other-run"),
        lambda j: j["payload"].__setitem__("branch_id", "other-branch"),
        lambda j: j["payload"].__setitem__("generation", 99),
        lambda j: j["payload"].__setitem__("user_id", 999),
        lambda j: j["payload"].pop("user_id"),
    ],
)
def test_validate_restore_job_rejects_every_field_mismatch(mutator: Any) -> None:
    rcpt = _make_receipt()
    job = _valid_job(rcpt)
    validate_restore_job(job, rcpt)
    mutator(job)
    with pytest.raises(LinkedACPError) as exc_info:
        validate_restore_job(job, rcpt)
    assert exc_info.value.code == "job_correlation_mismatch"


def test_active_and_archived_job_lookup_reconciles_existing_receipt(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    try:
        branch, _ = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
        )
        jm: JobManager = env["jm"]

        async def _run() -> None:
            rcpt = await open_acp_branch(
                branch.user_id,
                branch.run_id,
                branch.branch_id,
                1,
                1,
                "k-archive",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=jm,
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            assert rcpt.job_key is not None
            job = jm.get_job_or_archived_by_idempotency_key(
                idempotency_key=rcpt.job_key,
                domain=CHAT_MACROS_DOMAIN,
                queue=chat_macro_jobs_queue(),
                job_type=CHAT_MACRO_ACP_OPEN_JOB_TYPE,
                owner_user_id=str(branch.user_id),
            )
            assert job is not None and not job.get("archived")
            validate_restore_job(job, rcpt)

            # Move the job row to jobs_archive and verify lookup still finds & validates it.
            conn = jm._connect()
            try:
                jm.fail_job(int(job["id"]), error="boom", retryable=False)
                conn.execute("UPDATE jobs SET status = 'failed' WHERE id = ?", (int(job["id"]),))
                row = conn.execute("SELECT * FROM jobs WHERE id = ?", (int(job["id"]),)).fetchone()
                assert row is not None
                cols = [d[0] for d in conn.execute("SELECT * FROM jobs LIMIT 0").description]
                arch_cols = {
                    r[1] for r in conn.execute("PRAGMA table_info(jobs_archive)").fetchall()
                }
                shared = [c for c in cols if c in arch_cols]
                placeholders = ", ".join("?" for _ in shared)
                conn.execute(
                    f"INSERT INTO jobs_archive ({', '.join(shared)}) VALUES ({placeholders})",  # nosec B608
                    tuple(row[c] for c in shared),
                )
                conn.execute("DELETE FROM jobs WHERE id = ?", (int(job["id"]),))
                conn.commit()
            finally:
                conn.close()

            archived = jm.get_job_or_archived_by_idempotency_key(
                idempotency_key=rcpt.job_key,
                domain=CHAT_MACROS_DOMAIN,
                queue=chat_macro_jobs_queue(),
                job_type=CHAT_MACRO_ACP_OPEN_JOB_TYPE,
                owner_user_id=str(branch.user_id),
            )
            assert archived is not None and archived.get("archived") is True
            validate_restore_job(archived, rcpt)

            # Replaying the key now hits the terminal archived job and requires recovery (never creates a 2nd job).
            with pytest.raises(LinkedACPError) as exc_info:
                await open_acp_branch(
                    branch.user_id,
                    branch.run_id,
                    branch.branch_id,
                    1,
                    1,
                    "k-archive",
                    repository=env["repo"],
                    linked_service=env["linked_svc"],
                    job_manager=jm,
                    authorizer=env["authorizer"],
                    clock=lambda: env["clock_box"][0],
                )
            assert exc_info.value.code in {"recovery_required", "operation_closed_refresh_required"}

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_lost_enqueue_ack_and_temporarily_absent_lookup_preserve_identity(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    try:
        branch, _ = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
        )
        real_jm: JobManager = env["jm"]

        class _LostAckJM:
            def __init__(self, *, commit_before_raise: bool) -> None:
                self.commit_before_raise = commit_before_raise
                self.calls = 0

            def create_job(self, **kwargs: Any) -> dict[str, Any]:
                self.calls += 1
                if self.commit_before_raise:
                    real_jm.create_job(**kwargs)
                raise RuntimeError("connection dropped after submit")

            def get_job_or_archived_by_idempotency_key(self, **kwargs: Any) -> dict[str, Any] | None:
                return real_jm.get_job_or_archived_by_idempotency_key(**kwargs)

        async def _run() -> None:
            # Case 1: commit succeeded, ack lost -> lookup recovers the single pending receipt.
            lost_ack = _LostAckJM(commit_before_raise=True)
            rcpt = await open_acp_branch(
                branch.user_id,
                branch.run_id,
                branch.branch_id,
                1,
                1,
                "k-lost-ack",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=lost_ack,
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            assert rcpt.state == "pending"
            assert rcpt.job_key == restore_job_key(rcpt.receipt_id)
            assert not rcpt.not_created
            assert lost_ack.calls == 1

            # Replay with same key sees the committed job and does NOT enqueue a second job.
            replayed = await open_acp_branch(
                branch.user_id,
                branch.run_id,
                branch.branch_id,
                1,
                1,
                "k-lost-ack",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=lost_ack,
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            assert replayed.receipt_id == rcpt.receipt_id
            assert lost_ack.calls == 1

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_unknown_admission_with_absent_lookup_keeps_receipt_pending_not_created_false(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    try:
        branch, _ = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
        )

        class _TimeoutJM:
            def __init__(self) -> None:
                self.calls = 0

            def create_job(self, **kwargs: Any) -> dict[str, Any]:
                self.calls += 1
                raise TimeoutError("timed out waiting for enqueue response")

            def get_job_or_archived_by_idempotency_key(self, **kwargs: Any) -> dict[str, Any] | None:
                return None

        timeout_jm = _TimeoutJM()

        async def _run() -> None:
            rcpt = await open_acp_branch(
                branch.user_id,
                branch.run_id,
                branch.branch_id,
                1,
                1,
                "k-timeout",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=timeout_jm,
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            assert rcpt.state in {"pending", "recovery_required"}
            assert not rcpt.not_created
            assert rcpt.job_key == restore_job_key(rcpt.receipt_id)
            assert timeout_jm.calls == 1
            persisted = env["store"].get_operation_by_id(rcpt.receipt_id)
            assert persisted is not None and not persisted.not_created

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_proven_admission_rejection_marks_not_created_and_consumes_generation(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    try:
        branch, _ = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
        )

        class _RejectJM:
            def create_job(self, **kwargs: Any) -> dict[str, Any]:
                raise ValueError("Quota exceeded")

            def get_job_or_archived_by_idempotency_key(self, **kwargs: Any) -> dict[str, Any] | None:
                return None

        async def _run() -> None:
            with pytest.raises(LinkedACPError) as exc_info:
                await open_acp_branch(
                    branch.user_id,
                    branch.run_id,
                    branch.branch_id,
                    1,
                    1,
                    "k-reject",
                    repository=env["repo"],
                    linked_service=env["linked_svc"],
                    job_manager=_RejectJM(),
                    authorizer=env["authorizer"],
                    clock=lambda: env["clock_box"][0],
                )
            assert exc_info.value.code == "runtime_capacity_exceeded"
            rcpt = env["store"].get_operation(branch, "k-reject", "reopen")
            assert rcpt is not None
            assert rcpt.not_created is True
            assert rcpt.generation == 2
            fence = env["store"].get_branch_fence(branch)
            assert fence is not None and int(fence["current_generation"]) == 2

            # Replaying the rejected key returns 409 operation_closed_refresh_required.
            with pytest.raises(LinkedACPError) as replay_exc:
                await open_acp_branch(
                    branch.user_id,
                    branch.run_id,
                    branch.branch_id,
                    1,
                    1,
                    "k-reject",
                    repository=env["repo"],
                    linked_service=env["linked_svc"],
                    job_manager=env["jm"],
                    authorizer=env["authorizer"],
                    clock=lambda: env["clock_box"][0],
                )
            assert replay_exc.value.code == "operation_closed_refresh_required"

            # Stale precondition (gen 1) is rejected; refreshed gen 2 succeeds.
            with pytest.raises(LinkedACPError) as stale_exc:
                await open_acp_branch(
                    branch.user_id,
                    branch.run_id,
                    branch.branch_id,
                    1,
                    1,
                    "k-after-reject-stale",
                    repository=env["repo"],
                    linked_service=env["linked_svc"],
                    job_manager=env["jm"],
                    authorizer=env["authorizer"],
                    clock=lambda: env["clock_box"][0],
                )
            assert stale_exc.value.code == "stale_branch_precondition"

            next_rcpt = await open_acp_branch(
                branch.user_id,
                branch.run_id,
                branch.branch_id,
                2,
                1,
                "k-after-reject-fresh",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=env["jm"],
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            assert next_rcpt.generation == 3

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_active_generation_convergence_closed_replay_and_post_gc_stale_rejection(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    try:
        branch, orig_sid = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
        )
        jm: JobManager = env["jm"]

        async def _run() -> None:
            rcpt = await open_acp_branch(
                branch.user_id,
                branch.run_id,
                branch.branch_id,
                1,
                1,
                "k-open-1",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=jm,
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            job = jm.get_job_or_archived_by_idempotency_key(
                idempotency_key=rcpt.job_key or "",
                domain=CHAT_MACROS_DOMAIN,
                queue=chat_macro_jobs_queue(),
                job_type=CHAT_MACRO_ACP_OPEN_JOB_TYPE,
                owner_user_id=str(branch.user_id),
            )
            assert job is not None
            await handle_chat_macro_acp_open_job(
                job,
                repository=env["repo"],
                linked_service=env["linked_svc"],
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            ready = env["store"].get_operation_by_id(rcpt.receipt_id)
            assert ready is not None
            assert ready.state == "completed" and ready.runtime_state == "active"
            assert ready.session_id is not None and ready.session_id != orig_sid

            # Same key with wrong preconditions -> idempotency_input_conflict.
            with pytest.raises(LinkedACPError) as conflict_exc:
                await open_acp_branch(
                    branch.user_id,
                    branch.run_id,
                    branch.branch_id,
                    2,
                    1,
                    "k-open-1",
                    repository=env["repo"],
                    linked_service=env["linked_svc"],
                    job_manager=jm,
                    authorizer=env["authorizer"],
                    clock=lambda: env["clock_box"][0],
                )
            assert conflict_exc.value.code == "idempotency_input_conflict"

            # Different key during active gen 2 converges to same active session (no new job/gen).
            converged = await open_acp_branch(
                branch.user_id,
                branch.run_id,
                branch.branch_id,
                2,
                1,
                "k-open-other",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=jm,
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            assert converged.session_id == ready.session_id
            assert converged.generation == 2

            # Close the active session, then replay k-open-1 -> 409 operation_closed_refresh_required.
            await env["linked_svc"].stop(branch.user_id, ready.session_id, 2, "stop-g2", "user_close")
            with pytest.raises(LinkedACPError) as closed_exc:
                await open_acp_branch(
                    branch.user_id,
                    branch.run_id,
                    branch.branch_id,
                    1,
                    1,
                    "k-open-1",
                    repository=env["repo"],
                    linked_service=env["linked_svc"],
                    job_manager=jm,
                    authorizer=env["authorizer"],
                    clock=lambda: env["clock_box"][0],
                )
            assert closed_exc.value.code == "operation_closed_refresh_required"

            # Simulate completed receipt GC past replay window; stale gen 1 must fail with stale_branch_precondition.
            env["store"].mark_generation_refs_reconciled(branch, 2)
            env["store"].reclaim_completed_receipts(
                datetime.now(timezone.utc) + timedelta(seconds=120),
                receipt_replay_seconds=60,
            )
            assert env["store"].get_operation(branch, "k-open-1", "reopen") is None
            with pytest.raises(LinkedACPError) as post_gc_exc:
                await open_acp_branch(
                    branch.user_id,
                    branch.run_id,
                    branch.branch_id,
                    1,
                    1,
                    "k-open-1",
                    repository=env["repo"],
                    linked_service=env["linked_svc"],
                    job_manager=jm,
                    authorizer=env["authorizer"],
                    clock=lambda: env["clock_box"][0],
                )
            assert post_gc_exc.value.code == "stale_branch_precondition"

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_multicycle_continue_close_reopen_preserves_history_root_and_immutable_output(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    try:
        branch, root_sid = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
        )
        jm: JobManager = env["jm"]

        async def _run() -> None:
            latest_gen = 1
            latest_rev = 1
            for cycle in (1, 2):
                env["runtime"].assistant_reply = f"Cycle {cycle} reply."
                rcpt = await open_acp_branch(
                    branch.user_id,
                    branch.run_id,
                    branch.branch_id,
                    latest_gen,
                    latest_rev,
                    f"k-cycle-{cycle}",
                    repository=env["repo"],
                    linked_service=env["linked_svc"],
                    job_manager=jm,
                    authorizer=env["authorizer"],
                    clock=lambda: env["clock_box"][0],
                )
                job = jm.get_job_or_archived_by_idempotency_key(
                    idempotency_key=rcpt.job_key or "",
                    domain=CHAT_MACROS_DOMAIN,
                    queue=chat_macro_jobs_queue(),
                    job_type=CHAT_MACRO_ACP_OPEN_JOB_TYPE,
                    owner_user_id=str(branch.user_id),
                )
                assert job is not None
                await handle_chat_macro_acp_open_job(
                    job,
                    repository=env["repo"],
                    linked_service=env["linked_svc"],
                    authorizer=env["authorizer"],
                    clock=lambda: env["clock_box"][0],
                )
                opened = env["store"].get_operation_by_id(rcpt.receipt_id)
                assert opened is not None and opened.session_id is not None
                sess_meta = env["store"].get_linked_session(opened.session_id)
                assert sess_meta is not None
                assert sess_meta["linked_root_session_id"] == root_sid
                # Open is NOT a turn: needs_bootstrap stays True and history_revision stays unchanged.
                assert bool(sess_meta["needs_bootstrap"]) is True
                b_after_open = env["repo"].get_branch(branch.run_id, branch.branch_id)
                assert b_after_open is not None
                assert b_after_open.acp_history_revision == latest_rev

                prompt_rcpt = await env["linked_svc"].prompt(
                    branch.user_id,
                    opened.session_id,
                    opened.generation,
                    f"p-cycle-{cycle}",
                    [{"role": "user", "content": f"Follow-up {cycle}"}],
                )
                assert prompt_rcpt.state == "completed"
                await env["linked_svc"].stop(
                    branch.user_id,
                    opened.session_id,
                    opened.generation,
                    f"stop-cycle-{cycle}",
                    "user_close",
                )
                latest_gen = opened.generation
                latest_rev = prompt_rcpt.history_revision

            final_branch = env["repo"].get_branch(branch.run_id, branch.branch_id)
            assert final_branch is not None
            assert final_branch.output_text == "Immutable macro output"
            assert final_branch.acp_root_session_id == root_sid
            fence = env["store"].get_branch_fence(branch)
            assert fence is not None and fence["latest_session_id"] is not None
            msgs = env["store"].read_linked_messages(
                branch.user_id,
                str(fence["latest_session_id"]),
                now=env["clock_box"][0],
                retention_days=30,
            )
            contents = [m["content"] for m in msgs]
            assert "Follow-up 1" in contents and "Cycle 1 reply." in contents
            assert "Follow-up 2" in contents and "Cycle 2 reply." in contents

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_reconcile_job_stops_orphan_after_run_deletion_without_reading_history(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    try:
        branch, _ = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
        )
        # Simulate uncertain create where runtime exists on owner side, then macro run is deleted.
        claimed = env["store"].claim_operation(branch, 1, 1, "k-orphan", "reopen", "b" * 64)
        new_sid = "acp-orphan-2"
        cut_fp = compute_source_cut_fingerprint(
            [
                {"role": "user", "content": "Original question"},
                {"role": "assistant", "content": "Immutable macro output"},
            ]
        )
        from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import SourceCut

        env["store"].copy_linked_prefix_session(
            source_cut=SourceCut(session_id="acp-child-1", message_index=1, fingerprint=cut_fp),
            new_session_id=new_sid,
            branch=branch,
            generation=claimed.generation,
            mode="interactive",
            now=env["clock_box"][0],
            retention_days=30,
        )
        env["runtime"].sessions[new_sid] = {
            "owner_id": "owner-a",
            "epoch": 1,
            "generation": claimed.generation,
            "receipt_id": claimed.receipt_id,
            "closed": False,
            "runtime_stopped": False,
            "resources_destroyed": False,
            "cleanup_handle": "h-orphan",
        }
        env["store"].mark_recovery_required(claimed.receipt_id)

        # Delete the macro run and branch from ChaChaNotes.
        with env["chat_db"].transaction() as conn:
            conn.execute("DELETE FROM chat_macro_run_branches WHERE run_id = ?", (branch.run_id,))
            conn.execute("DELETE FROM chat_macro_runs WHERE run_id = ?", (branch.run_id,))

        async def _run() -> None:
            result = await handle_chat_macro_acp_reconcile_job(
                {
                    "id": 99,
                    "domain": CHAT_MACROS_DOMAIN,
                    "queue": chat_macro_jobs_queue(),
                    "job_type": CHAT_MACRO_ACP_RECONCILE_JOB_TYPE,
                    "owner_user_id": str(branch.user_id),
                    "payload": {"receipt_id": claimed.receipt_id},
                },
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=env["jm"],
                clock=lambda: env["clock_box"][0],
            )
            assert result["reconciled"] == 1
            after = env["store"].get_operation_by_id(claimed.receipt_id)
            assert after is not None and after.runtime_state == "stopped" and after.runtime_stopped
            assert not any(cmd.method in {"create", "prompt"} for cmd in env["runtime"].commands)

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_should_cancel_restore_and_reconcile_job_never_cancels_macro_run(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    try:
        branch, _ = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
            run_status="running",
        )
        jm: JobManager = env["jm"]
        open_job = jm.create_job(
            domain=CHAT_MACROS_DOMAIN,
            queue=chat_macro_jobs_queue(),
            job_type=CHAT_MACRO_ACP_OPEN_JOB_TYPE,
            owner_user_id=str(branch.user_id),
            payload={"macro_run_id": branch.run_id, "run_id": branch.run_id, "user_id": branch.user_id},
            idempotency_key="open-cancel-test",
        )
        reconcile_job = jm.create_job(
            domain=CHAT_MACROS_DOMAIN,
            queue=chat_macro_jobs_queue(),
            job_type=CHAT_MACRO_ACP_RECONCILE_JOB_TYPE,
            owner_user_id=str(branch.user_id),
            payload={"macro_run_id": branch.run_id, "receipt_id": "rcpt-x"},
            idempotency_key="reconcile-cancel-test",
        )
        jm.cancel_job(int(open_job["id"]), reason="user_cancelled_restore")
        jm.cancel_job(int(reconcile_job["id"]), reason="user_cancelled_reconcile")

        async def _run() -> None:
            assert (
                await should_cancel_chat_macro_job(
                    open_job,
                    job_manager=jm,
                    repository=env["repo"],
                )
                is True
            )
            assert (
                await should_cancel_chat_macro_job(
                    reconcile_job,
                    job_manager=jm,
                    repository=env["repo"],
                )
                is True
            )
            run_after = env["repo"].get_run(branch.run_id)
            assert run_after is not None and run_after.status == "running"

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_terminal_job_replay_races_worker_active_and_not_created(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    try:
        branch, _ = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
        )
        jm: JobManager = env["jm"]

        async def _run() -> None:
            rcpt = await open_acp_branch(
                branch.user_id,
                branch.run_id,
                branch.branch_id,
                1,
                1,
                "k-race-active",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=jm,
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            job = jm.get_job_or_archived_by_idempotency_key(
                idempotency_key=rcpt.job_key or "",
                domain=CHAT_MACROS_DOMAIN,
                queue=chat_macro_jobs_queue(),
                job_type=CHAT_MACRO_ACP_OPEN_JOB_TYPE,
                owner_user_id=str(branch.user_id),
            )
            assert job is not None

            # Wrap lookup so the worker completes between get_operation and _lookup_restore_job.
            class _RacingJM:
                def __init__(self) -> None:
                    self._raced = False

                def get_job_or_archived_by_idempotency_key(self, **kwargs: Any) -> dict[str, Any] | None:
                    if not self._raced:
                        self._raced = True
                        env["store"].record_runtime(rcpt.receipt_id, "acp-child-1", "owner-a", 2)
                        conn = env["acp_db"]._get_conn()
                        conn.execute(
                            "UPDATE sessions SET status='active', linked_teardown_verified=0, "
                            "linked_generation=2 WHERE session_id='acp-child-1'"
                        )
                        conn.commit()
                        env["store"].mark_completed(rcpt.receipt_id, refs_reconciled=False)
                        conn_j = jm._connect()
                        try:
                            conn_j.execute("UPDATE jobs SET status='completed' WHERE id=?", (int(job["id"]),))
                            conn_j.commit()
                        finally:
                            conn_j.close()
                    return jm.get_job_or_archived_by_idempotency_key(**kwargs)

            replayed = await open_acp_branch(
                branch.user_id,
                branch.run_id,
                branch.branch_id,
                1,
                1,
                "k-race-active",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=_RacingJM(),
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            assert replayed.state == "completed" and replayed.runtime_state == "active"

            # Companion case: worker settles not_created=True before lookup sees terminal failed job.
            env["store"].mark_stop(
                rcpt.receipt_id,
                StopEvidence(
                    operation_id=rcpt.receipt_id,
                    runtime_stopped=True,
                    resources_destroyed=True,
                    not_created=False,
                ),
                owner_id="owner-a",
                epoch=2,
            )
            env["store"].mark_generation_refs_reconciled(branch, 2)
            rcpt2 = await open_acp_branch(
                branch.user_id,
                branch.run_id,
                branch.branch_id,
                2,
                1,
                "k-race-not-created",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=jm,
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            job2 = jm.get_job_or_archived_by_idempotency_key(
                idempotency_key=rcpt2.job_key or "",
                domain=CHAT_MACROS_DOMAIN,
                queue=chat_macro_jobs_queue(),
                job_type=CHAT_MACRO_ACP_OPEN_JOB_TYPE,
                owner_user_id=str(branch.user_id),
            )
            assert job2 is not None

            class _RacingNotCreatedJM:
                def __init__(self) -> None:
                    self._raced = False

                def get_job_or_archived_by_idempotency_key(self, **kwargs: Any) -> dict[str, Any] | None:
                    if not self._raced:
                        self._raced = True
                        env["store"].mark_stop(
                            rcpt2.receipt_id,
                            StopEvidence(
                                operation_id=rcpt2.receipt_id,
                                runtime_stopped=False,
                                resources_destroyed=False,
                                not_created=True,
                            ),
                        )
                        conn_j = jm._connect()
                        try:
                            conn_j.execute("UPDATE jobs SET status='failed' WHERE id=?", (int(job2["id"]),))
                            conn_j.commit()
                        finally:
                            conn_j.close()
                    return jm.get_job_or_archived_by_idempotency_key(**kwargs)

            with pytest.raises(LinkedACPError) as exc_info:
                await open_acp_branch(
                    branch.user_id,
                    branch.run_id,
                    branch.branch_id,
                    2,
                    1,
                    "k-race-not-created",
                    repository=env["repo"],
                    linked_service=env["linked_svc"],
                    job_manager=_RacingNotCreatedJM(),
                    authorizer=env["authorizer"],
                    clock=lambda: env["clock_box"][0],
                )
            assert exc_info.value.code == "operation_closed_refresh_required"

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_refs_reconciled_lifecycle_and_reclaim_without_manual_marking(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    try:
        branch, _ = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
        )
        jm: JobManager = env["jm"]

        async def _run() -> None:
            # Open cycle 1; while active, refs_reconciled MUST remain False.
            rcpt1 = await open_acp_branch(
                branch.user_id,
                branch.run_id,
                branch.branch_id,
                1,
                1,
                "k-rec-1",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=jm,
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            job1 = jm.get_job_or_archived_by_idempotency_key(
                idempotency_key=rcpt1.job_key or "",
                domain=CHAT_MACROS_DOMAIN,
                queue=chat_macro_jobs_queue(),
                job_type=CHAT_MACRO_ACP_OPEN_JOB_TYPE,
                owner_user_id=str(branch.user_id),
            )
            assert job1 is not None
            await handle_chat_macro_acp_open_job(
                job1,
                repository=env["repo"],
                linked_service=env["linked_svc"],
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            active_rcpt = env["store"].get_operation_by_id(rcpt1.receipt_id)
            assert active_rcpt is not None and active_rcpt.session_id is not None
            assert active_rcpt.refs_reconciled is False

            # Continue one turn, close, and run reconcile sweep without manual mark_generation_refs_reconciled.
            await env["linked_svc"].prompt(
                branch.user_id,
                active_rcpt.session_id,
                active_rcpt.generation,
                "p-rec-1",
                [{"role": "user", "content": "turn 1"}],
            )
            await env["linked_svc"].stop(
                branch.user_id,
                active_rcpt.session_id,
                active_rcpt.generation,
                "stop-rec-1",
                "user_close",
            )
            await handle_chat_macro_acp_reconcile_job(
                {
                    "id": 200,
                    "domain": CHAT_MACROS_DOMAIN,
                    "queue": chat_macro_jobs_queue(),
                    "job_type": CHAT_MACRO_ACP_RECONCILE_JOB_TYPE,
                    "payload": {"batch_limit": 20, "stale_after_seconds": 0},
                },
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=jm,
                clock=lambda: env["clock_box"][0] + timedelta(seconds=10),
            )
            stopped_rcpt = env["store"].get_operation_by_id(rcpt1.receipt_id)
            assert stopped_rcpt is not None and stopped_rcpt.refs_reconciled is True
            reclaimed = env["store"].reclaim_completed_receipts(
                datetime.now(timezone.utc) + timedelta(seconds=120),
                receipt_replay_seconds=60,
            )
            assert reclaimed >= 1

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_quarantined_job_and_stale_cleanup_receipt_clear_and_fair_share_429(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    try:
        branch, _ = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
        )
        # Seed a stale cleanup receipt ID on the prior stopped generation.
        env["repo"].sync_acp_branch_projection(
            branch.run_id,
            branch.branch_id,
            acp_generation=1,
            acp_history_revision=1,
            acp_cleanup_receipt_id="old-stop-rcpt",
            acp_runtime_status="stopped",
            user_id=str(branch.user_id),
        )
        jm: JobManager = env["jm"]

        async def _run() -> None:
            # Fair-share rejection maps to runtime_capacity_exceeded (429).
            class _FairShareJM:
                def create_job(self, **kwargs: Any) -> dict[str, Any]:
                    raise ValueError("Concurrent job limit exceeded (fair-share)")

                def get_job_or_archived_by_idempotency_key(self, **kwargs: Any) -> dict[str, Any] | None:
                    return None

            with pytest.raises(LinkedACPError) as fs_exc:
                await open_acp_branch(
                    branch.user_id,
                    branch.run_id,
                    branch.branch_id,
                    1,
                    1,
                    "k-fair-share",
                    repository=env["repo"],
                    linked_service=env["linked_svc"],
                    job_manager=_FairShareJM(),
                    authorizer=env["authorizer"],
                    clock=lambda: env["clock_box"][0],
                )
            assert fs_exc.value.code == "runtime_capacity_exceeded"

            # Quarantined restore job transitions cleanly to recovery_required.
            rcpt_q = await open_acp_branch(
                branch.user_id,
                branch.run_id,
                branch.branch_id,
                2,
                1,
                "k-quarantined",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=jm,
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            job_q = jm.get_job_or_archived_by_idempotency_key(
                idempotency_key=rcpt_q.job_key or "",
                domain=CHAT_MACROS_DOMAIN,
                queue=chat_macro_jobs_queue(),
                job_type=CHAT_MACRO_ACP_OPEN_JOB_TYPE,
                owner_user_id=str(branch.user_id),
            )
            assert job_q is not None
            conn_j = jm._connect()
            try:
                conn_j.execute("UPDATE jobs SET status='quarantined' WHERE id=?", (int(job_q["id"]),))
                conn_j.commit()
            finally:
                conn_j.close()
            with pytest.raises(LinkedACPError) as q_exc:
                await open_acp_branch(
                    branch.user_id,
                    branch.run_id,
                    branch.branch_id,
                    2,
                    1,
                    "k-quarantined",
                    repository=env["repo"],
                    linked_service=env["linked_svc"],
                    job_manager=jm,
                    authorizer=env["authorizer"],
                    clock=lambda: env["clock_box"][0],
                )
            assert q_exc.value.code == "recovery_required"

            # Clear recovery via stop-only reconcile, reopen on gen 4, confirm old cleanup_receipt_id is cleared.
            await handle_chat_macro_acp_reconcile_job(
                {
                    "id": 201,
                    "domain": CHAT_MACROS_DOMAIN,
                    "queue": chat_macro_jobs_queue(),
                    "job_type": CHAT_MACRO_ACP_RECONCILE_JOB_TYPE,
                    "payload": {"receipt_id": rcpt_q.receipt_id, "stale_after_seconds": 0},
                },
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=jm,
                clock=lambda: env["clock_box"][0] + timedelta(seconds=120),
            )
            rcpt_ok = await open_acp_branch(
                branch.user_id,
                branch.run_id,
                branch.branch_id,
                3,
                1,
                "k-fresh-after-q",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=jm,
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0] + timedelta(seconds=120),
            )
            job_ok = jm.get_job_or_archived_by_idempotency_key(
                idempotency_key=rcpt_ok.job_key or "",
                domain=CHAT_MACROS_DOMAIN,
                queue=chat_macro_jobs_queue(),
                job_type=CHAT_MACRO_ACP_OPEN_JOB_TYPE,
                owner_user_id=str(branch.user_id),
            )
            assert job_ok is not None
            await handle_chat_macro_acp_open_job(
                job_ok,
                repository=env["repo"],
                linked_service=env["linked_svc"],
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0] + timedelta(seconds=120),
            )
            updated_branch = env["repo"].get_branch(branch.run_id, branch.branch_id)
            assert updated_branch is not None
            assert updated_branch.acp_runtime_status == "active"
            assert updated_branch.acp_cleanup_receipt_id is None

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_reconcile_anti_starvation_retry_bounds_and_fresh_unbound_guard(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    try:
        branch, _ = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
        )
        old_ts = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
        conn = env["acp_db"]._get_conn()
        # Seed 55 prompt recovery_required receipts older than the target reopen receipt.
        for idx in range(55):
            conn.execute(
                "INSERT INTO acp_linked_operation_receipts ("
                "receipt_id, user_id, run_id, branch_id, generation, expected_generation, "
                "expected_history_revision, kind, idempotency_key, input_fingerprint, state, "
                "runtime_state, created_at, updated_at"
                ") VALUES (?, ?, ?, ?, 1, 1, 1, 'prompt', ?, ?, 'recovery_required', 'active', ?, ?)",
                (f"p-starve-{idx}", branch.user_id, branch.run_id, branch.branch_id, f"pk-{idx}", "e" * 64, old_ts, old_ts),
            )
        conn.commit()

        # Create a fresh unbound pending reopen (updated just now) -> single-receipt reconcile must NOT mark not_created.
        fresh = env["store"].claim_operation(branch, 1, 1, "k-fresh-unbound", "reopen", "f" * 64)
        env["store"].bind_job_key(fresh.receipt_id, restore_job_key(fresh.receipt_id))

        async def _run() -> None:
            fresh_res = await handle_chat_macro_acp_reconcile_job(
                {
                    "id": 300,
                    "domain": CHAT_MACROS_DOMAIN,
                    "queue": chat_macro_jobs_queue(),
                    "job_type": CHAT_MACRO_ACP_RECONCILE_JOB_TYPE,
                    "payload": {"receipt_id": fresh.receipt_id, "stale_after_seconds": 60, "max_attempts": 3},
                },
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=env["jm"],
                clock=lambda: datetime.now(timezone.utc),
            )
            assert fresh_res["in_progress"] == 1
            after_fresh = env["store"].get_operation_by_id(fresh.receipt_id)
            assert after_fresh is not None and after_fresh.not_created is False

            # Age it past stale_after_seconds and make lookup fail -> retries raise until attempt 3 exhausts cleanly.
            conn.execute(
                "UPDATE acp_linked_operation_receipts SET updated_at = ? WHERE receipt_id = ?",
                (old_ts, fresh.receipt_id),
            )
            conn.commit()
            env["runtime"].lookup_exc = RuntimeError("owner unreachable")
            for _attempt in range(2):
                with pytest.raises(LinkedACPError):
                    await handle_chat_macro_acp_reconcile_job(
                        {
                            "id": 301,
                            "domain": CHAT_MACROS_DOMAIN,
                            "queue": chat_macro_jobs_queue(),
                            "job_type": CHAT_MACRO_ACP_RECONCILE_JOB_TYPE,
                            "payload": {"receipt_id": fresh.receipt_id, "stale_after_seconds": 60, "max_attempts": 3},
                        },
                        repository=env["repo"],
                        linked_service=env["linked_svc"],
                        job_manager=env["jm"],
                        clock=lambda: datetime.now(timezone.utc),
                    )
            exhausted_res = await handle_chat_macro_acp_reconcile_job(
                {
                    "id": 302,
                    "domain": CHAT_MACROS_DOMAIN,
                    "queue": chat_macro_jobs_queue(),
                    "job_type": CHAT_MACRO_ACP_RECONCILE_JOB_TYPE,
                    "payload": {"receipt_id": fresh.receipt_id, "stale_after_seconds": 60, "max_attempts": 3},
                },
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=env["jm"],
                clock=lambda: datetime.now(timezone.utc),
            )
            assert exhausted_res["exhausted"] == 1
            final_fresh = env["store"].get_operation_by_id(fresh.receipt_id)
            assert final_fresh is not None
            assert final_fresh.state == "recovery_required"
            assert final_fresh.reconcile_attempts == 3
            assert final_fresh.reconcile_error_code is not None

            # Anti-starvation: reset fresh attempts to 0 (aged past stale_after_seconds); batch sweep still reaches fresh despite 55 older prompts!
            conn.execute(
                "UPDATE acp_linked_operation_receipts SET reconcile_attempts = 0, updated_at = ? WHERE receipt_id = ?",
                (old_ts, fresh.receipt_id),
            )
            conn.commit()
            env["runtime"].lookup_exc = None
            env["runtime"].lookup_override = {"exists": False, "not_created": True}
            sweep = await handle_chat_macro_acp_reconcile_job(
                {
                    "id": 303,
                    "domain": CHAT_MACROS_DOMAIN,
                    "queue": chat_macro_jobs_queue(),
                    "job_type": CHAT_MACRO_ACP_RECONCILE_JOB_TYPE,
                    "payload": {"batch_limit": 50, "stale_after_seconds": 60, "max_attempts": 3},
                },
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=env["jm"],
                clock=lambda: datetime.now(timezone.utc),
            )
            assert sweep["reconciled"] == 1
            resolved = env["store"].get_operation_by_id(fresh.receipt_id)
            assert resolved is not None and resolved.not_created is True

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_25_prompts_convergence_and_inflight_prompt_conflict(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    try:
        branch, _ = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
        )
        jm: JobManager = env["jm"]

        async def _run() -> None:
            rcpt = await open_acp_branch(
                branch.user_id,
                branch.run_id,
                branch.branch_id,
                1,
                1,
                "k-25-open",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=jm,
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            job = jm.get_job_or_archived_by_idempotency_key(
                idempotency_key=rcpt.job_key or "",
                domain=CHAT_MACROS_DOMAIN,
                queue=chat_macro_jobs_queue(),
                job_type=CHAT_MACRO_ACP_OPEN_JOB_TYPE,
                owner_user_id=str(branch.user_id),
            )
            assert job is not None
            await handle_chat_macro_acp_open_job(
                job,
                repository=env["repo"],
                linked_service=env["linked_svc"],
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            opened = env["store"].get_operation_by_id(rcpt.receipt_id)
            assert opened is not None and opened.session_id is not None

            last_rev = 1
            for i in range(25):
                p_rcpt = await env["linked_svc"].prompt(
                    branch.user_id,
                    opened.session_id,
                    opened.generation,
                    f"p-turn-{i}",
                    [{"role": "user", "content": f"Turn {i}"}],
                )
                last_rev = p_rcpt.history_revision

            # Different-key convergence still finds the active reopen receipt after 25 prompts.
            converged = await open_acp_branch(
                branch.user_id,
                branch.run_id,
                branch.branch_id,
                opened.generation,
                last_rev,
                "k-25-converge",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=jm,
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            assert converged.receipt_id == opened.receipt_id
            assert converged.session_id == opened.session_id

            # In-flight pending prompt yields prompt_in_progress (not history_not_restorable).
            env["store"].claim_operation(branch, opened.generation, last_rev, "p-inflight", "prompt", "a" * 64)
            with pytest.raises(LinkedACPError) as inflight_exc:
                await open_acp_branch(
                    branch.user_id,
                    branch.run_id,
                    branch.branch_id,
                    opened.generation,
                    last_rev,
                    "k-25-inflight",
                    repository=env["repo"],
                    linked_service=env["linked_svc"],
                    job_manager=jm,
                    authorizer=env["authorizer"],
                    clock=lambda: env["clock_box"][0],
                )
            assert inflight_exc.value.code == "prompt_in_progress"

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_open_job_retry_refuses_to_publish_stopped_or_recovery_session(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    try:
        branch, _ = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
        )
        jm: JobManager = env["jm"]

        async def _run() -> None:
            rcpt = await open_acp_branch(
                branch.user_id,
                branch.run_id,
                branch.branch_id,
                1,
                1,
                "k-stop-after-create",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=jm,
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            job = jm.get_job_or_archived_by_idempotency_key(
                idempotency_key=rcpt.job_key or "",
                domain=CHAT_MACROS_DOMAIN,
                queue=chat_macro_jobs_queue(),
                job_type=CHAT_MACRO_ACP_OPEN_JOB_TYPE,
                owner_user_id=str(branch.user_id),
            )
            assert job is not None
            # Worker 1 created the runtime, then TTL/admin stop recorded stop intent + stop receipt in recovery_required.
            env["store"].record_runtime(rcpt.receipt_id, "acp-child-1", "owner-a", 2)
            conn = env["acp_db"]._get_conn()
            conn.execute(
                "UPDATE sessions SET status='active', linked_generation=2, linked_teardown_verified=0, "
                "linked_stop_intent_at=? WHERE session_id='acp-child-1'",
                (datetime.now(timezone.utc).isoformat(),),
            )
            conn.commit()
            stop_rcpt = env["store"].claim_operation(branch, 2, 1, "stop-g2-admin", "stop", "c" * 64)
            env["store"].mark_recovery_required(stop_rcpt.receipt_id)

            with pytest.raises(LinkedACPError) as exc_info:
                await handle_chat_macro_acp_open_job(
                    job,
                    repository=env["repo"],
                    linked_service=env["linked_svc"],
                    authorizer=env["authorizer"],
                    clock=lambda: env["clock_box"][0],
                )
            assert exc_info.value.code in {"recovery_required", "cleanup_pending"}
            b_after = env["repo"].get_branch(branch.run_id, branch.branch_id)
            assert b_after is not None and b_after.acp_runtime_status != "active"

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_sync_acp_branch_projection_monotonic_runtime_and_auth_before_sync(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    try:
        branch, _ = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
        )
        # Equal (gen=1, rev=1): stopped must NOT regress to active; active must NOT regress to creating.
        assert env["repo"].sync_acp_branch_projection(
            branch.run_id,
            branch.branch_id,
            acp_generation=1,
            acp_history_revision=1,
            acp_runtime_status="active",
            user_id=str(branch.user_id),
        ) is False
        b_still_stopped = env["repo"].get_branch(branch.run_id, branch.branch_id)
        assert b_still_stopped is not None and b_still_stopped.acp_runtime_status == "stopped"

        # Advance to gen=2 active, then verify active -> creating is rejected.
        assert env["repo"].sync_acp_branch_projection(
            branch.run_id,
            branch.branch_id,
            acp_generation=2,
            acp_history_revision=1,
            acp_runtime_status="active",
            user_id=str(branch.user_id),
        ) is True
        assert env["repo"].sync_acp_branch_projection(
            branch.run_id,
            branch.branch_id,
            acp_generation=2,
            acp_history_revision=1,
            acp_runtime_status="creating",
            user_id=str(branch.user_id),
        ) is False

        # Revoked auth in open_acp_branch performs zero ChaChaNotes writes.
        write_calls: list[Any] = []
        orig_sync = env["repo"].sync_acp_branch_projection

        def _spy_sync(*args: Any, **kwargs: Any) -> bool:
            write_calls.append((args, kwargs))
            return orig_sync(*args, **kwargs)

        setattr(env["repo"], "sync_acp_branch_projection", _spy_sync)
        env["revoked"].add(branch.user_id)

        async def _run() -> None:
            with pytest.raises(PermissionError):
                await open_acp_branch(
                    branch.user_id,
                    branch.run_id,
                    branch.branch_id,
                    1,
                    1,
                    "k-revoked-no-write",
                    repository=env["repo"],
                    linked_service=env["linked_svc"],
                    job_manager=env["jm"],
                    authorizer=env["authorizer"],
                    clock=lambda: env["clock_box"][0],
                )
            assert write_calls == []

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_open_acp_branch_optional_dependencies_default_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _run() -> None:
        with pytest.raises(LinkedACPError) as exc_info:
            await open_acp_branch(11, "run-x", "branch-x", 0, 0, "k-defaults", linked_service=None)
        assert exc_info.value.code == "runtime_unavailable"

        # 6-arg call resolves get_acp_linked_session_service() when omitted via _UNSET sentinel.
        called = False

        def _fake_get_svc() -> None:
            nonlocal called
            called = True
            return None

        monkeypatch.setattr(
            "tldw_Server_API.app.api.v1.endpoints.agent_client_protocol.get_acp_linked_session_service",
            _fake_get_svc,
        )
        with pytest.raises(LinkedACPError) as exc_info2:
            await open_acp_branch(11, "run-x", "branch-x", 0, 0, "k-defaults-unset")
        assert called is True
        assert exc_info2.value.code == "runtime_unavailable"

    asyncio.run(_run())


def test_deleted_sqlite_db_not_recreated_and_transient_sync_error_keeps_unreconciled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tldw_Server_API.app.core.Chat_Macros.acp_restore as acp_restore_mod

    env = _make_env(tmp_path)
    try:
        branch_ref, source_sid = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
            user_id=11,
            run_id="run-del",
            branch_id="b-del",
            session_id="child-del",
        )
        del source_sid
        # Seed a completed, stopped, unreconciled receipt for generation 1.
        conn_del = env["acp_db"]._get_conn()
        ts_del = env["clock_box"][0].isoformat()
        conn_del.execute(
            "INSERT INTO acp_linked_operation_receipts ("
            "receipt_id, user_id, run_id, branch_id, generation, expected_generation, "
            "expected_history_revision, kind, idempotency_key, input_fingerprint, state, "
            "runtime_state, session_id, owner_id, runtime_stopped, resources_destroyed, "
            "not_created, refs_reconciled, created_at, updated_at"
            ") VALUES ('orig-rcpt-del', 11, 'run-del', 'b-del', 1, 0, 0, 'create', "
            "'k-orig-del', ?, 'completed', 'stopped', 'child-del', 'owner-a', 1, 1, 0, 0, ?, ?)",
            ("a" * 64, ts_del, ts_del),
        )
        conn_del.commit()

        async def _run() -> None:
            # 1) Transient ChaChaNotes failure in _reconcile_stopped_generation must keep refs_reconciled=0.
            def _boom_sync(*args: Any, **kwargs: Any) -> Any:
                del args, kwargs
                raise RuntimeError("transient sqlite busy")

            orig_sync = acp_restore_mod.sync_branch_projection_from_acp
            monkeypatch.setattr(acp_restore_mod, "sync_branch_projection_from_acp", _boom_sync)
            await acp_restore_mod._reconcile_stopped_generation(
                branch_ref,
                1,
                repository=env["repo"],
                linked_service=env["linked_svc"],
                now_dt=env["clock_box"][0],
            )
            unreconciled = env["store"].list_unreconciled_stopped_generations(limit=10)
            assert (branch_ref, 1) in unreconciled

            # Retry succeeds and clears refs_reconciled.
            monkeypatch.setattr(acp_restore_mod, "sync_branch_projection_from_acp", orig_sync)
            await acp_restore_mod._reconcile_stopped_generation(
                branch_ref,
                1,
                repository=env["repo"],
                linked_service=env["linked_svc"],
                now_dt=env["clock_box"][0],
            )
            assert (branch_ref, 1) not in env["store"].list_unreconciled_stopped_generations(limit=10)

            # 2) Missing SQLite DB must NEVER invoke get_chacha_db_for_user_id in open/reconcile helpers.
            # Seed a fresh stopped generation (gen 2) so list_unreconciled_stopped_generations sees it again.
            reopen_rcpt = await open_acp_branch(
                branch_ref.user_id,
                branch_ref.run_id,
                branch_ref.branch_id,
                1,
                1,
                "k-del-open",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=env["jm"],
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            job_row = env["jm"].get_job_or_archived_by_idempotency_key(
                idempotency_key=reopen_rcpt.job_key,
                domain=CHAT_MACROS_DOMAIN,
                queue=chat_macro_jobs_queue(),
                job_type=CHAT_MACRO_ACP_OPEN_JOB_TYPE,
                owner_user_id=str(branch_ref.user_id),
            )
            assert job_row is not None

            provider_calls: list[int] = []

            async def _forbid_get_db(user_id: int, **kwargs: Any) -> Any:
                del kwargs
                provider_calls.append(user_id)
                raise AssertionError("get_chacha_db_for_user_id must not be called for deleted SQLite DB")

            monkeypatch.setattr(acp_restore_mod, "get_chacha_db_for_user_id", _forbid_get_db)
            monkeypatch.setattr(
                acp_restore_mod,
                "sqlite_chacha_database_missing",
                lambda owner: True,
            )
            # open job marks unlaunched not_created and raises branch_not_found without recreating DB.
            with pytest.raises(LinkedACPError) as exc_info:
                await handle_chat_macro_acp_open_job(
                    job_row,
                    repository=None,
                    linked_service=env["linked_svc"],
                    authorizer=env["authorizer"],
                    clock=lambda: env["clock_box"][0],
                )
            assert exc_info.value.code == "branch_not_found"
            reloaded = env["store"].get_operation_by_id(reopen_rcpt.receipt_id)
            assert reloaded is not None and reloaded.not_created is True
            assert provider_calls == []

            # _try_sync_after_reconcile skips get_chacha_db_for_user_id cleanly.
            await acp_restore_mod._try_sync_after_reconcile(
                reloaded,
                repository=None,
                linked_service=env["linked_svc"],
                now_dt=env["clock_box"][0],
            )
            assert provider_calls == []

            # _reconcile_stopped_generation skips get_chacha_db_for_user_id AND marks refs_reconciled=1.
            await acp_restore_mod._reconcile_stopped_generation(
                branch_ref,
                reloaded.generation,
                repository=None,
                linked_service=env["linked_svc"],
                now_dt=env["clock_box"][0],
            )
            assert provider_calls == []
            assert (branch_ref, reloaded.generation) not in env["store"].list_unreconciled_stopped_generations(
                limit=10
            )

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_open_acp_branch_syncs_projection_off_event_loop_in_chacha_operation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    import tldw_Server_API.app.core.Chat_Macros.acp_restore as acp_restore_mod
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import current_operation_is_open

    env = _make_env(tmp_path)
    try:
        branch_ref, _ = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
            user_id=11,
            run_id="run-thread",
            branch_id="b-thread",
            session_id="child-thread",
        )
        orig_sync = acp_restore_mod.sync_branch_projection_from_acp
        observed: list[tuple[int, bool]] = []

        def _spy_sync(*args: Any, **kwargs: Any) -> Any:
            observed.append((threading.get_ident(), current_operation_is_open()))
            return orig_sync(*args, **kwargs)

        monkeypatch.setattr(acp_restore_mod, "sync_branch_projection_from_acp", _spy_sync)

        async def _run() -> None:
            loop_thread = threading.get_ident()
            rcpt = await open_acp_branch(
                branch_ref.user_id,
                branch_ref.run_id,
                branch_ref.branch_id,
                1,
                1,
                "k-thread-check",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=env["jm"],
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            assert rcpt.state == "pending"
            assert len(observed) == 1
            sync_thread, op_open = observed[0]
            assert sync_thread != loop_thread
            assert op_open is True

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_single_target_reconcile_guards_fresh_unbound_reopen_without_job_key(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    try:
        branch_ref, source_sid = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
            user_id=11,
            run_id="run-unbound",
            branch_id="b-unbound",
            session_id="child-unbound",
        )
        del source_sid
        fresh, _ = env["store"].claim_operation_with_status(
            branch_ref,
            1,
            1,
            "k-fresh-no-job-key",
            "reopen",
            "f" * 64,
        )
        assert fresh.job_key is None

        async def _run() -> None:
            res = await handle_chat_macro_acp_reconcile_job(
                {
                    "id": 401,
                    "domain": CHAT_MACROS_DOMAIN,
                    "queue": chat_macro_jobs_queue(),
                    "job_type": CHAT_MACRO_ACP_RECONCILE_JOB_TYPE,
                    "payload": {"receipt_id": fresh.receipt_id, "stale_after_seconds": 60, "max_attempts": 3},
                },
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=env["jm"],
                clock=lambda: datetime.now(timezone.utc),
            )
            assert res["in_progress"] == 1
            assert res["reconciled"] == 0
            after = env["store"].get_operation_by_id(fresh.receipt_id)
            assert after is not None
            assert after.state == "pending"
            assert after.not_created is False

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_admit_terminal_created_job_and_after_reject_return_ready_without_leaking_rg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tldw_Server_API.app.core.Chat_Macros.acp_restore as acp_restore_mod

    env = _make_env(tmp_path)
    try:
        branch_ref, _ = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
            user_id=11,
            run_id="run-term-admit",
            branch_id="b-term-admit",
            session_id="child-term-admit",
        )

        class _FakeGov:
            def __init__(self) -> None:
                self.committed: list[str] = []

            async def commit(self, handle_id: str, actuals: dict[str, Any]) -> None:
                del actuals
                self.committed.append(handle_id)

        def _complete_receipt_for_job(
            bound_receipt: OperationReceipt,
            job_row: dict[str, Any],
            *,
            session_id: str,
        ) -> dict[str, Any]:
            # Simulate worker finishing before create_job / lookup returns the deduplicated Job row.
            env["store"].record_runtime(bound_receipt.receipt_id, session_id, "owner-a", 2)
            conn_a = env["acp_db"]._get_conn()
            conn_a.execute(
                "UPDATE sessions SET status='active', linked_teardown_verified=0, linked_generation=2 "
                "WHERE session_id=?",
                (session_id,),
            )
            conn_a.commit()
            env["store"].mark_completed(bound_receipt.receipt_id, refs_reconciled=False)
            done = dict(job_row)
            done["status"] = "completed"
            return done

        async def _run() -> None:
            # Case A: create_job returns an already-completed deduplicated Job.
            gov_a = _FakeGov()
            orig_enqueue = acp_restore_mod._enqueue_restore_job

            def _enqueue_already_completed(jm: Any, *, receipt: OperationReceipt, queue: str) -> dict[str, Any]:
                job_row = orig_enqueue(jm, receipt=receipt, queue=queue)
                return _complete_receipt_for_job(receipt, job_row, session_id="child-term-admit")

            monkeypatch.setattr(acp_restore_mod, "_enqueue_restore_job", _enqueue_already_completed)
            res_a = await open_acp_branch(
                branch_ref.user_id,
                branch_ref.run_id,
                branch_ref.branch_id,
                1,
                1,
                "k-term-created",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=env["jm"],
                authorizer=env["authorizer"],
                rg_checker=lambda uid, ref: (gov_a, "handle-a"),
                clock=lambda: env["clock_box"][0],
            )
            assert res_a.state == "completed"
            assert res_a.runtime_state == "active"
            assert gov_a.committed == ["handle-a"]
            assert res_a.job_key not in acp_restore_mod._ACTIVE_RG_LEASES

            # Case B: create_job raises ValueError, and after_reject lookup returns an already-completed Job.
            branch_ref_b, _ = _seed_source_and_retained_branch(
                acp_db=env["acp_db"],
                store=env["store"],
                repo=env["repo"],
                user_id=11,
                run_id="run-term-reject",
                branch_id="b-term-reject",
                session_id="child-term-reject",
            )
            gov_b = _FakeGov()

            def _enqueue_raise_after_commit(jm: Any, *, receipt: OperationReceipt, queue: str) -> dict[str, Any]:
                job_row = orig_enqueue(jm, receipt=receipt, queue=queue)
                done = _complete_receipt_for_job(receipt, job_row, session_id="child-term-reject")
                conn_j = jm._connect()
                try:
                    conn_j.execute("UPDATE jobs SET status='completed' WHERE id=?", (int(done["id"]),))
                    conn_j.commit()
                finally:
                    conn_j.close()
                raise ValueError("duplicate key lost ack")

            monkeypatch.setattr(acp_restore_mod, "_enqueue_restore_job", _enqueue_raise_after_commit)
            res_b = await open_acp_branch(
                branch_ref_b.user_id,
                branch_ref_b.run_id,
                branch_ref_b.branch_id,
                1,
                1,
                "k-term-reject",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=env["jm"],
                authorizer=env["authorizer"],
                rg_checker=lambda uid, ref: (gov_b, "handle-b"),
                clock=lambda: env["clock_box"][0],
            )
            assert res_b.state == "completed"
            assert res_b.runtime_state == "active"
            assert gov_b.committed == ["handle-b"]
            assert res_b.job_key not in acp_restore_mod._ACTIVE_RG_LEASES

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_reconcile_job_skips_completed_active_and_guards_bound_inflight_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_env(tmp_path)
    try:
        branch_ref, _ = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
            user_id=11,
            run_id="run-c1-jobs",
            branch_id="b-c1-jobs",
            session_id="child-c1-jobs",
        )
        reconcile_calls: list[str] = []
        orig_reconcile = env["linked_svc"].reconcile

        async def _spied_reconcile(op_id: str) -> OperationReceipt:
            reconcile_calls.append(op_id)
            return await orig_reconcile(op_id)

        monkeypatch.setattr(env["linked_svc"], "reconcile", _spied_reconcile)

        async def _run() -> None:
            # 1. Completed active reopen receipt: single-target reconcile must NOT call linked_service.reconcile.
            rcpt_active = await open_acp_branch(
                branch_ref.user_id,
                branch_ref.run_id,
                branch_ref.branch_id,
                1,
                1,
                "k-c1-completed-active",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=env["jm"],
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            job_row = env["jm"].get_job_or_archived_by_idempotency_key(
                domain=CHAT_MACROS_DOMAIN,
                queue=chat_macro_jobs_queue(),
                job_type=CHAT_MACRO_ACP_OPEN_JOB_TYPE,
                idempotency_key=rcpt_active.job_key,
                owner_user_id=str(branch_ref.user_id),
            )
            assert job_row is not None
            await handle_chat_macro_acp_open_job(
                job_row,
                repository=env["repo"],
                linked_service=env["linked_svc"],
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            done = env["store"].get_operation_by_id(rcpt_active.receipt_id)
            assert done is not None and done.state == "completed" and done.runtime_state == "active"

            res_done = await handle_chat_macro_acp_reconcile_job(
                {
                    "id": 501,
                    "domain": CHAT_MACROS_DOMAIN,
                    "queue": chat_macro_jobs_queue(),
                    "job_type": CHAT_MACRO_ACP_RECONCILE_JOB_TYPE,
                    "payload": {"receipt_id": done.receipt_id, "stale_after_seconds": 0, "max_attempts": 3},
                },
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=env["jm"],
                clock=lambda: env["clock_box"][0],
            )
            assert res_done["reconciled"] == 0
            assert reconcile_calls == []
            after_done = env["store"].get_operation_by_id(done.receipt_id)
            assert after_done is not None
            assert after_done.state == "completed"
            assert after_done.runtime_state == "active"

            # 2. Bound pending reopen whose Job is still running must stay in_progress and NOT be killed.
            branch_ref_2, _ = _seed_source_and_retained_branch(
                acp_db=env["acp_db"],
                store=env["store"],
                repo=env["repo"],
                user_id=11,
                run_id="run-c1-inflight",
                branch_id="b-c1-inflight",
                session_id="child-c1-inflight",
            )
            rcpt_inflight = await open_acp_branch(
                branch_ref_2.user_id,
                branch_ref_2.run_id,
                branch_ref_2.branch_id,
                1,
                1,
                "k-c1-inflight-bound",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=env["jm"],
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            job_row_2 = env["jm"].get_job_or_archived_by_idempotency_key(
                domain=CHAT_MACROS_DOMAIN,
                queue=chat_macro_jobs_queue(),
                job_type=CHAT_MACRO_ACP_OPEN_JOB_TYPE,
                idempotency_key=rcpt_inflight.job_key,
                owner_user_id=str(branch_ref_2.user_id),
            )
            assert job_row_2 is not None
            conn_j = env["jm"]._connect()
            try:
                conn_j.execute("UPDATE jobs SET status='processing' WHERE id=?", (int(job_row_2["id"]),))
                conn_j.commit()
            finally:
                conn_j.close()
            env["store"].seed_linked_session(
                session_id="child-c1-inflight-g2",
                user_id=11,
                run_id=branch_ref_2.run_id,
                branch_id=branch_ref_2.branch_id,
                generation=rcpt_inflight.generation,
                history_status="saved",
                needs_bootstrap=False,
            )
            env["store"].record_runtime(rcpt_inflight.receipt_id, "child-c1-inflight-g2", "owner-1", 1)
            bound = env["store"].get_operation_by_id(rcpt_inflight.receipt_id)
            assert bound is not None and bound.state == "pending" and bound.session_id == "child-c1-inflight-g2"

            res_inflight = await handle_chat_macro_acp_reconcile_job(
                {
                    "id": 502,
                    "domain": CHAT_MACROS_DOMAIN,
                    "queue": chat_macro_jobs_queue(),
                    "job_type": CHAT_MACRO_ACP_RECONCILE_JOB_TYPE,
                    "payload": {"receipt_id": bound.receipt_id, "stale_after_seconds": 0, "max_attempts": 3},
                },
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=env["jm"],
                clock=lambda: env["clock_box"][0],
            )
            assert res_inflight["in_progress"] == 1
            assert res_inflight["reconciled"] == 0
            assert reconcile_calls == []
            assert not any(
                c.method == "close" and c.session_id == "child-c1-inflight-g2" for c in env["runtime"].commands
            )

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_projection_guards_pending_reopen_clears_stale_cleanup_and_handles_retry_after_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_env(tmp_path)
    try:
        branch_ref, _ = _seed_source_and_retained_branch(
            acp_db=env["acp_db"],
            store=env["store"],
            repo=env["repo"],
            user_id=11,
            run_id="run-i1",
            branch_id="b-i1",
            session_id="child-i1-g1",
        )
        # Seed a prior-generation cleanup_receipt_id on ChaChaNotes head (gen 1).
        env["repo"].sync_acp_branch_projection(
            branch_ref.run_id,
            branch_ref.branch_id,
            acp_generation=1,
            acp_history_revision=1,
            acp_cleanup_receipt_id="stale-cleanup-g1",
            user_id="11",
        )
        branch_before = env["repo"].get_branch(branch_ref.run_id, branch_ref.branch_id)
        assert branch_before is not None and branch_before.acp_cleanup_receipt_id == "stale-cleanup-g1"

        async def _run() -> None:
            # 1 & 2. Pending reopen post-record_runtime must NOT project into ChaChaNotes or leak new_session_id.
            rcpt = await open_acp_branch(
                branch_ref.user_id,
                branch_ref.run_id,
                branch_ref.branch_id,
                1,
                1,
                "k-i1-reopen",
                repository=env["repo"],
                linked_service=env["linked_svc"],
                job_manager=env["jm"],
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            source_cut = env["store"].capture_source_cut(
                11,
                "child-i1-g1",
                now=env["clock_box"][0],
                retention_days=30,
            )
            bound = await env["linked_svc"].create_child(11, rcpt.receipt_id, source_cut, mode="interactive")
            assert bound.session_id is not None
            new_sid = bound.session_id

            synced_pending = sync_branch_projection_from_acp(
                branch_before,
                user_id=11,
                repository=env["repo"],
                linked_store=env["store"],
                retention_days=30,
                now=env["clock_box"][0],
            )
            assert synced_pending.acp_generation == 1
            assert synced_pending.acp_latest_session_id == "child-i1-g1"
            reloaded_pending = env["repo"].get_branch(branch_ref.run_id, branch_ref.branch_id)
            assert reloaded_pending is not None
            assert reloaded_pending.acp_generation == 1
            assert reloaded_pending.acp_latest_session_id == "child-i1-g1"

            lifecycle_pending = project_branch_lifecycle(
                branch_before,
                user_id=11,
                run_status="completed",
                linked_store=env["store"],
                retention_days=30,
                now=env["clock_box"][0],
            )
            assert lifecycle_pending["acp_latest_session_id"] == "child-i1-g1"
            assert lifecycle_pending["acp_cleanup_receipt_id"] is None

            # 3. Once gen 2 reopen completes with no gen-2 stop_ops, sync clears stale acp_cleanup_receipt_id.
            env["store"].mark_completed(rcpt.receipt_id, refs_reconciled=False)
            synced_done = sync_branch_projection_from_acp(
                branch_before,
                user_id=11,
                repository=env["repo"],
                linked_store=env["store"],
                retention_days=30,
                now=env["clock_box"][0],
            )
            assert synced_done.acp_generation == 2
            assert synced_done.acp_latest_session_id == new_sid
            assert synced_done.acp_cleanup_receipt_id is None

            # 4. Retry open job after advance_acp_head when acp_active_receipt_id already moved to a prompt receipt.
            env["repo"].sync_acp_branch_projection(
                branch_ref.run_id,
                branch_ref.branch_id,
                acp_generation=2,
                acp_history_revision=1,
                acp_active_receipt_id="prompt-rcpt-after-open",
                user_id="11",
            )
            env["acp_db"]._get_conn().execute(
                "UPDATE acp_linked_operation_receipts SET state='pending' WHERE receipt_id=?",
                (rcpt.receipt_id,),
            )
            env["acp_db"]._get_conn().commit()
            job_row = env["jm"].get_job_or_archived_by_idempotency_key(
                domain=CHAT_MACROS_DOMAIN,
                queue=chat_macro_jobs_queue(),
                job_type=CHAT_MACRO_ACP_OPEN_JOB_TYPE,
                idempotency_key=rcpt.job_key,
                owner_user_id=str(branch_ref.user_id),
            )
            assert job_row is not None
            stop_calls: list[str] = []
            orig_stop = env["linked_svc"].stop

            async def _spied_stop(*args: Any, **kwargs: Any) -> Any:
                stop_calls.append(str(args[-1] if args else kwargs.get("reason")))
                return await orig_stop(*args, **kwargs)

            monkeypatch.setattr(env["linked_svc"], "stop", _spied_stop)
            out = await handle_chat_macro_acp_open_job(
                job_row,
                repository=env["repo"],
                linked_service=env["linked_svc"],
                authorizer=env["authorizer"],
                clock=lambda: env["clock_box"][0],
            )
            assert out["status"] == "ready"
            assert stop_calls == []
            assert not any(
                c.method == "close" and c.session_id == new_sid for c in env["runtime"].commands
            )

        asyncio.run(_run())
    finally:
        _close_env(env)


def test_open_acp_branch_does_not_recreate_missing_or_zero_user_sqlite_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tldw_Server_API.app.core.Chat_Macros.acp_restore as acp_restore_mod

    env = _make_env(tmp_path)
    try:
        db_calls: list[int] = []

        async def _forbid_get_chacha_db(uid: int, **kwargs: Any) -> Any:
            del kwargs
            db_calls.append(uid)
            raise AssertionError("get_chacha_db_for_user_id must not be called")

        monkeypatch.setattr(acp_restore_mod, "get_chacha_db_for_user_id", _forbid_get_chacha_db)
        monkeypatch.setattr(acp_restore_mod, "sqlite_chacha_database_missing", lambda uid: True)

        async def _run() -> None:
            for uid in (0, 999):
                with pytest.raises(LinkedACPError, match="^branch_not_found$"):
                    await open_acp_branch(
                        uid,
                        "run-missing",
                        "branch-missing",
                        0,
                        0,
                        f"k-missing-{uid}",
                        repository=None,
                        linked_service=env["linked_svc"],
                        job_manager=env["jm"],
                        authorizer=env["authorizer"],
                        clock=lambda: env["clock_box"][0],
                    )
            assert db_calls == []

        asyncio.run(_run())
    finally:
        _close_env(env)
