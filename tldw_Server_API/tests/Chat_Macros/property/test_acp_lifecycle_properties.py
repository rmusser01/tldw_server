"""Hypothesis property tests for linked ACP capacity and teardown invariants."""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule
from pydantic import ValidationError

from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
    BranchRef,
    LinkedACPError,
    LinkedCapacityLimits,
    StopEvidence,
    can_release_runtime_slot,
    compute_source_cut_fingerprint,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.macro_runtime_eligibility import (
    REQUIRED_CHECKS,
    MacroRuntimeProfile,
    build_launch_fingerprint,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.owner_transport import OwnerCommand
from tldw_Server_API.app.core.Chat_Macros.acp_restore import (
    handle_chat_macro_acp_open_job,
    handle_chat_macro_acp_reconcile_job,
    open_acp_branch,
)
from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository
from tldw_Server_API.app.core.DB_Management.acp_linked_store import ACPLinkedStore
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services.acp_linked_session_service import (
    ACPLinkedSessionService,
    _bounded_key,
)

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


import atexit

_SM_USER_ID = 7
_SM_RETENTION_DAYS = 1
_SM_RETENTION_SECONDS = _SM_RETENTION_DAYS * 86400
_SM_REPLAY_SECONDS = 60
_SM_BRANCHES = (("run-sm-1", "branch-sm-1"), ("run-sm-2", "branch-sm-2"))
_SM_TEMPLATE_DIR: Path | None = None


def _get_sm_template_dir() -> Path:
    """Build clean schema-migrated SQLite templates once per process so examples copy in milliseconds."""
    global _SM_TEMPLATE_DIR
    if _SM_TEMPLATE_DIR is not None and _SM_TEMPLATE_DIR.exists():
        return _SM_TEMPLATE_DIR
    tpl_dir = Path(tempfile.mkdtemp(prefix="acp_sm_tpl_"))
    atexit.register(lambda p=tpl_dir: shutil.rmtree(p, ignore_errors=True))
    chacha = CharactersRAGDB(db_path=tpl_dir / "ChaChaNotes.db", client_id="acp_sm_tpl")
    ChatMacroRepository(chacha).ensure_ready()
    chacha.close_connection()
    JobManager(db_path=str(tpl_dir / "jobs.db"))
    _SM_TEMPLATE_DIR = tpl_dir
    return tpl_dir


def _sm_eligible_profile() -> tuple[MacroRuntimeProfile, str]:
    fp = build_launch_fingerprint(
        profile_key="sm-reviewed",
        agent_version="1.0.0",
        runner_version="1.0.0",
        backend="acp_downstream",
        config_fingerprint="sm-cfg-sha256",
    )
    return (
        MacroRuntimeProfile(
            profile_key="sm-reviewed",
            agent_version="1.0.0",
            runner_version="1.0.0",
            backend="acp_downstream",
            launch_fingerprint=fp,
            proof_ref="sm-proof",
            verified_checks=REQUIRED_CHECKS,
        ),
        fp,
    )


class _StatefulFakeRuntime:
    """In-memory owner runtime recording every dispatched command and enforcing per-receipt state."""

    def __init__(self, *, on_create_hook: Any | None = None) -> None:
        self.sessions: dict[str, dict[str, Any]] = {}
        self.commands: list[OwnerCommand] = []
        self.prompt_dispatches: dict[str, int] = {}
        self.next_epoch = 1
        self.fail_close = False
        self.next_create_mode = "ok"
        self.next_prompt_mode = "ok"
        self.lookup_fail = False
        self.on_create_hook = on_create_hook

    async def request(self, command: OwnerCommand) -> dict[str, object]:
        self.commands.append(command)
        method = command.method
        if method == "create":
            mode = self.next_create_mode
            self.next_create_mode = "ok"
            if mode == "not_created":
                return {"not_created": True, "created": False}
            epoch = self.next_epoch
            self.next_epoch += 1
            self.sessions[command.session_id] = {
                "run_id": str(command.params.get("run_id") or ""),
                "branch_id": str(command.params.get("branch_id") or ""),
                "generation": command.generation,
                "receipt_id": command.operation_id,
                "owner_id": command.owner_id,
                "epoch": epoch,
                "closed": False,
                "runtime_stopped": False,
                "resources_destroyed": False,
                "cleanup_handle": f"handle-{command.session_id}",
            }
            if self.on_create_hook is not None:
                self.on_create_hook(command.session_id)
            return {
                "created": True,
                "session_id": command.session_id,
                "owner_id": command.owner_id,
                "epoch": epoch,
                "cleanup_handle": f"handle-{command.session_id}",
            }
        if method == "prompt":
            self.prompt_dispatches[command.operation_id] = self.prompt_dispatches.get(command.operation_id, 0) + 1
            mode = self.next_prompt_mode
            self.next_prompt_mode = "ok"
            if mode == "error":
                raise LinkedACPError("owner_command_failed")
            if mode == "cancelled":
                return {
                    "session_id": command.session_id,
                    "status": "cancelled",
                    "start_sequence": 1,
                    "events": [{"epoch": command.epoch, "sequence": 1, "type": "text", "text": "partial"}],
                    "barrier_sequence": 1,
                }
            if mode == "bad_barrier":
                return {
                    "session_id": command.session_id,
                    "status": "completed",
                    "start_sequence": 1,
                    "events": [{"epoch": command.epoch, "sequence": 1, "type": "text", "text": "partial"}],
                    "late_events": True,
                    "barrier_sequence": 1,
                }
            return {
                "session_id": command.session_id,
                "status": "completed",
                "start_sequence": 1,
                "events": [
                    {
                        "epoch": command.epoch,
                        "sequence": 1,
                        "type": "text",
                        "text": f"reply-{command.operation_id}",
                    }
                ],
                "barrier_sequence": 1,
                "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            }
        if method == "cancel":
            return {"session_id": command.session_id, "cancelled": True}
        if method == "close":
            if self.fail_close:
                raise LinkedACPError("owner_command_failed")
            info = self.sessions.get(command.session_id)
            if info is not None:
                info["closed"] = True
                info["runtime_stopped"] = True
                info["resources_destroyed"] = True
            return {
                "session_id": command.session_id,
                "closed": True,
                "runtime_stopped": True,
                "resources_destroyed": True,
            }
        if method == "lookup":
            if self.lookup_fail:
                raise LinkedACPError("owner_timeout")
            info = self.sessions.get(command.session_id)
            if info is None:
                target_rid = command.params.get("receipt_id")
                for candidate in self.sessions.values():
                    if candidate["receipt_id"] == target_rid:
                        info = candidate
                        break
            if info is None:
                return {"exists": False, "not_created": True}
            return {
                "exists": True,
                "closed": info["closed"],
                "owner_id": info["owner_id"],
                "epoch": info["epoch"],
                "runtime_stopped": info["runtime_stopped"],
                "resources_destroyed": info["resources_destroyed"],
            }
        raise LinkedACPError("unsupported_owner_command")


class ACPLinkedLifecycleStateMachine(RuleBasedStateMachine):
    """Stateful model-checking harness over real ChaChaNotes, ACP SQLite, Jobs, and lifecycle services."""

    def __init__(self) -> None:
        super().__init__()
        self._tmpdir = Path(tempfile.mkdtemp(prefix="acp_sm_"))
        tpl_dir = _get_sm_template_dir()
        for name in ("ChaChaNotes.db", "jobs.db"):
            shutil.copy2(tpl_dir / name, self._tmpdir / name)
        self._loop = asyncio.new_event_loop()
        self.now_box = [datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc)]
        self.revoked = False
        self._expire_on_create = False
        self.seq = 0

        self.limits = LinkedCapacityLimits(
            owner_history_bytes=1_000_000,
            global_history_bytes=5_000_000,
            owner_copies=50,
            global_copies=100,
            owner_receipts=200,
            global_receipts=400,
            owner_runtime_slots=2,
            global_runtime_slots=4,
            receipt_replay_seconds=_SM_REPLAY_SECONDS,
        )
        self.chat_db = CharactersRAGDB(db_path=self._tmpdir / "ChaChaNotes.db", client_id="acp_sm")
        self.repo = ChatMacroRepository(self.chat_db)
        self.repo.ensure_ready()
        self.acp_db = ACPSessionsDB(db_path=str(self._tmpdir / "acp_sessions.db"))
        self.store = ACPLinkedStore(self.acp_db)
        self.jm = JobManager(db_path=str(self._tmpdir / "jobs.db"))

        def _on_create(_sid: str) -> None:
            if self._expire_on_create:
                self._expire_on_create = False
                self.now_box[0] = self.now_box[0] + timedelta(seconds=_SM_RETENTION_SECONDS + 10)

        self.runtime = _StatefulFakeRuntime(on_create_hook=_on_create)

        async def _authorizer(user_id: int, branch: BranchRef, session_id: str | None, action: str) -> None:
            del branch, session_id, action
            if self.revoked or user_id != _SM_USER_ID:
                raise PermissionError("access_revoked")

        self.linked_svc = ACPLinkedSessionService(
            self.store,
            self.runtime,
            _authorizer,
            lambda: self.now_box[0],
            self.limits,
            profile_provider=_sm_eligible_profile,
            retention_days=_SM_RETENTION_DAYS,
            max_turn_bytes=4096,
        )

        # Reference model tracking
        self.original_outputs: dict[str, str] = {}
        self.max_seen_gen: dict[str, int] = {}
        self.max_seen_rev: dict[str, int] = {}
        self.known_sessions: set[str] = set()
        self.open_keys: dict[str, list[tuple[str, int, int]]] = {bid: [] for _, bid in _SM_BRANCHES}
        self.pending_jobs: list[dict[str, Any]] = []
        self.prompt_keys: dict[tuple[str, int], list[tuple[str, list[dict[str, str]]]]] = {}
        self.prompt_receipt_map: dict[tuple[str, int, str], set[str]] = {}

        base_iso = (self.now_box[0] - timedelta(minutes=5)).isoformat()
        for idx, (run_id, branch_id) in enumerate(_SM_BRANCHES, start=1):
            orig_sid = f"orig-sm-{idx}"
            orig_output = f"Immutable macro output for {branch_id}"
            msgs = [
                {"role": "user", "content": f"Seed prompt {idx}"},
                {"role": "assistant", "content": orig_output},
            ]
            fp = compute_source_cut_fingerprint(msgs)
            self.acp_db.register_session(orig_sid, user_id=_SM_USER_ID, agent_type="custom", name=f"seed-{idx}")
            conn = self.acp_db._get_conn()
            conn.execute(
                "UPDATE sessions SET status='closed', created_at=?, last_activity_at=?, message_count=?, "
                "linked_run_id=?, linked_branch_id=?, linked_generation=1, linked_root_session_id=?, "
                "linked_conversation_activity_at=?, linked_history_status='saved', linked_history_bytes=256, "
                "linked_teardown_verified=1 WHERE session_id=?",
                (base_iso, base_iso, len(msgs), run_id, branch_id, orig_sid, base_iso, orig_sid),
            )
            for midx, msg in enumerate(msgs):
                conn.execute(
                    "INSERT INTO session_messages (session_id, message_index, role, content, timestamp, raw_data) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (orig_sid, midx, msg["role"], msg["content"], base_iso, json.dumps({**msg, "fp": fp})),
                )
            conn.execute(
                "INSERT INTO acp_linked_branch_fences ("
                "user_id, run_id, branch_id, current_generation, stopped_generation, history_revision, "
                "latest_session_id, root_session_id, active_receipt_id, updated_at"
                ") VALUES (?, ?, ?, 1, 1, 1, ?, ?, ?, ?)",
                (_SM_USER_ID, run_id, branch_id, orig_sid, orig_sid, f"orig-rcpt-{idx}", base_iso),
            )
            conn.commit()
            self.repo.create_run(
                user_id=str(_SM_USER_ID),
                run_id=run_id,
                macro_name="digest",
                macro_command="digest",
                normalized_args={},
                status="completed",
            )
            self.repo.upsert_branch(
                run_id,
                branch_id=branch_id,
                step_id="s1",
                status="completed",
                output_text=orig_output,
                retained=True,
                execution_strategy="acp_fork",
                retention_intent=True,
                retention_source="macro",
                acp_child_session_id=orig_sid,
                acp_root_session_id=orig_sid,
                acp_latest_session_id=orig_sid,
                acp_generation=1,
                acp_history_revision=1,
                acp_history_status="saved",
                acp_runtime_status="stopped",
                acp_active_receipt_id=f"orig-rcpt-{idx}",
                acp_history_expires_at=(self.now_box[0] - timedelta(minutes=5) + timedelta(days=_SM_RETENTION_DAYS)).isoformat(),
            )
            self.original_outputs[branch_id] = orig_output
            self.max_seen_gen[branch_id] = 1
            self.max_seen_rev[branch_id] = 1
            self.known_sessions.add(orig_sid)

    def _run(self, coro: Any) -> Any:
        return self._loop.run_until_complete(coro)

    def _next_id(self, prefix: str) -> str:
        self.seq += 1
        return f"{prefix}-{self.seq}"

    def _track_job(self, job_key: str | None) -> None:
        if not job_key:
            return
        job = self.jm.get_job_or_archived_by_idempotency_key(
            idempotency_key=job_key,
            domain="chat_macros",
            queue="default",
            job_type="chat_macro_acp_open",
            owner_user_id=str(_SM_USER_ID),
        )
        if job is not None and not any(j["idempotency_key"] == job_key for j in self.pending_jobs):
            self.pending_jobs.append(job)

    def teardown(self) -> None:
        try:
            self.chat_db.close_connection()
        finally:
            try:
                self.acp_db.close()
            finally:
                try:
                    self._loop.close()
                finally:
                    shutil.rmtree(self._tmpdir, ignore_errors=True)

    @rule(
        branch_idx=st.integers(min_value=0, max_value=len(_SM_BRANCHES) - 1),
        mode=st.sampled_from(["new", "replay_same_key", "converge_different_key", "stale_precondition"]),
    )
    def open_branch(self, branch_idx: int, mode: str) -> None:
        run_id, branch_id = _SM_BRANCHES[branch_idx]
        bref = BranchRef(user_id=_SM_USER_ID, run_id=run_id, branch_id=branch_id)
        fence = self.store.get_branch_fence(bref)
        cur_gen = int(fence["current_generation"]) if fence is not None else 0
        cur_rev = int(fence["history_revision"]) if fence is not None else 0

        if mode == "replay_same_key" and self.open_keys[branch_id]:
            key, exp_gen, exp_rev = self.open_keys[branch_id][-1]
        elif mode == "stale_precondition":
            key = self._next_id("open-stale")
            exp_gen = max(0, cur_gen - 1)
            exp_rev = cur_rev
        else:
            key = self._next_id("open")
            exp_gen = cur_gen
            exp_rev = cur_rev

        try:
            rcpt = self._run(
                open_acp_branch(
                    _SM_USER_ID,
                    run_id,
                    branch_id,
                    exp_gen,
                    exp_rev,
                    key,
                    repository=self.repo,
                    linked_service=self.linked_svc,
                    job_manager=self.jm,
                    clock=lambda: self.now_box[0],
                )
            )
        except PermissionError:
            assert self.revoked
        except LinkedACPError as exc:
            assert exc.code in {
                "stale_branch_precondition",
                "history_expired",
                "history_not_restorable",
                "recovery_required",
                "cleanup_pending",
                "operation_in_progress",
                "operation_closed_refresh_required",
                "idempotency_input_conflict",
                "runtime_capacity_exceeded",
                "retention_capacity_exceeded",
                "runtime_unavailable",
                "prompt_in_progress",
            }
        else:
            assert not self.revoked
            assert mode != "stale_precondition"
            if (key, exp_gen, exp_rev) not in self.open_keys[branch_id]:
                self.open_keys[branch_id].append((key, exp_gen, exp_rev))
            if rcpt.session_id is not None:
                self.known_sessions.add(rcpt.session_id)
            self._track_job(rcpt.job_key)

    @rule(
        job_offset=st.integers(min_value=0, max_value=4),
        outcome=st.sampled_from(["succeed", "prelaunch_fail", "crash_after_record_runtime", "expire_before_publish"]),
        cancel_job_on_crash=st.booleans(),
    )
    def execute_open_job(self, job_offset: int, outcome: str, cancel_job_on_crash: bool) -> None:
        if not self.pending_jobs:
            return
        idx = job_offset % len(self.pending_jobs)
        job = self.pending_jobs[idx]
        orig_advance = self.repo.advance_acp_head

        if outcome == "prelaunch_fail":
            self.runtime.next_create_mode = "not_created"
        elif outcome == "expire_before_publish":
            self._expire_on_create = True
        elif outcome == "crash_after_record_runtime":

            def _crash_head(*args: Any, **kwargs: Any) -> bool:
                del args, kwargs
                raise RuntimeError("injected crash before head CAS")

            self.repo.advance_acp_head = _crash_head  # type: ignore[method-assign]  # fault injection in property test

        try:
            res = self._run(
                handle_chat_macro_acp_open_job(
                    job,
                    repository=self.repo,
                    linked_service=self.linked_svc,
                    clock=lambda: self.now_box[0],
                )
            )
            if isinstance(res, dict) and res.get("session_id"):
                self.known_sessions.add(str(res["session_id"]))
            if res.get("status") in {"ready", "stopped", "not_created"}:
                self.pending_jobs.pop(idx)
        except PermissionError:
            assert self.revoked
        except (LinkedACPError, RuntimeError):
            if outcome == "crash_after_record_runtime" and cancel_job_on_crash:
                self.jm.cancel_job(
                    int(job["id"]),
                    reason="sm_worker_crash_terminal",
                    expected_uuid=str(job["uuid"]),
                    expected_domain="chat_macros",
                    expected_job_type="chat_macro_acp_open",
                )
            payload = json.loads(job["payload"]) if isinstance(job.get("payload"), str) else job.get("payload", {})
            rid = payload.get("receipt_id")
            if isinstance(rid, str):
                rcpt = self.store.get_operation_by_id(rid)
                if rcpt is not None and rcpt.session_id is not None:
                    self.known_sessions.add(rcpt.session_id)
                if rcpt is not None and (rcpt.not_created or (rcpt.runtime_stopped and rcpt.resources_destroyed)):
                    self.pending_jobs.pop(idx)
        finally:
            self.repo.advance_acp_head = orig_advance  # type: ignore[method-assign]  # restore after fault injection
            self.runtime.next_create_mode = "ok"
            self._expire_on_create = False

    @rule(
        branch_idx=st.integers(min_value=0, max_value=len(_SM_BRANCHES) - 1),
        mode=st.sampled_from(["new", "replay", "conflict", "cancelled", "bad_barrier", "error"]),
    )
    def send_prompt(self, branch_idx: int, mode: str) -> None:
        run_id, branch_id = _SM_BRANCHES[branch_idx]
        bref = BranchRef(user_id=_SM_USER_ID, run_id=run_id, branch_id=branch_id)
        fence = self.store.get_branch_fence(bref)
        if fence is None or not fence.get("latest_session_id"):
            return
        sid = str(fence["latest_session_id"])
        sess = self.store.get_linked_session(sid)
        if sess is None or sess.get("linked_generation") is None:
            return
        gen = int(sess["linked_generation"])
        self.known_sessions.add(sid)

        history_keys = self.prompt_keys.setdefault((sid, gen), [])
        used_conflict = mode == "conflict" and bool(history_keys)
        is_fresh_turn = not (mode in {"replay", "conflict"} and bool(history_keys))
        if mode in {"replay", "conflict"} and history_keys:
            caller_key, orig_prompt = history_keys[-1]
            prompt = orig_prompt if mode == "replay" else [{"role": "user", "content": "conflicting input text"}]
        else:
            caller_key = self._next_id("pk")
            prompt = [{"role": "user", "content": f"Turn prompt for {caller_key}"}]

        if mode in {"cancelled", "bad_barrier", "error"}:
            self.runtime.next_prompt_mode = mode

        try:
            rcpt = self._run(self.linked_svc.prompt(_SM_USER_ID, sid, gen, caller_key, prompt))
        except PermissionError:
            assert self.revoked
        except LinkedACPError as exc:
            expected_prompt_errors = {
                "recovery_required",
                "cleanup_pending",
                "stale_branch_generation",
                "history_expired",
                "history_not_restorable",
                "operation_in_progress",
                "prompt_in_progress",
                "runtime_capacity_exceeded",
                "retention_capacity_exceeded",
                "runtime_unavailable",
                "operation_not_found",
                "invalid_operation_claim",
            }
            if used_conflict:
                expected_prompt_errors.add("idempotency_input_conflict")
            assert exc.code in expected_prompt_errors, (
                f"Unexpected prompt error {exc.code!r} for mode={mode!r}"
            )
        else:
            assert not self.revoked
            assert not used_conflict
            if is_fresh_turn and mode in {"bad_barrier", "error"}:
                assert rcpt.state == "recovery_required"
            self.prompt_receipt_map.setdefault((sid, gen, caller_key), set()).add(rcpt.receipt_id)
            if not any(k == caller_key for k, _ in history_keys):
                history_keys.append((caller_key, prompt))
        finally:
            self.runtime.next_prompt_mode = "ok"

    @rule(
        branch_idx=st.integers(min_value=0, max_value=len(_SM_BRANCHES) - 1),
        fail_close=st.booleans(),
    )
    def close_session(self, branch_idx: int, fail_close: bool) -> None:
        run_id, branch_id = _SM_BRANCHES[branch_idx]
        bref = BranchRef(user_id=_SM_USER_ID, run_id=run_id, branch_id=branch_id)
        fence = self.store.get_branch_fence(bref)
        if fence is None or not fence.get("latest_session_id"):
            return
        sid = str(fence["latest_session_id"])
        sess = self.store.get_linked_session(sid)
        if sess is None or sess.get("linked_generation") is None:
            return
        gen = int(sess["linked_generation"])
        self.runtime.fail_close = fail_close
        try:
            evidence = self._run(
                self.linked_svc.stop(
                    _SM_USER_ID,
                    sid,
                    gen,
                    _bounded_key("stop", sid, f"g{gen}"),
                    "property_close",
                )
            )
            assert not self.revoked
            if fail_close and sid in self.runtime.sessions and not self.runtime.sessions[sid]["closed"]:
                assert not can_release_runtime_slot(evidence)
        except PermissionError:
            assert self.revoked
        except LinkedACPError as exc:
            assert exc.code in {
                "operation_not_found",
                "stale_branch_generation",
                "cleanup_pending",
                "recovery_required",
                "invalid_operation_claim",
            }
        finally:
            self.runtime.fail_close = False

    @rule(delta_seconds=st.sampled_from([30, 120, _SM_RETENTION_SECONDS + 3600]))
    def advance_clock(self, delta_seconds: int) -> None:
        self.now_box[0] = self.now_box[0] + timedelta(seconds=delta_seconds)

    @rule(revoked=st.booleans())
    def toggle_authorization(self, revoked: bool) -> None:
        self.revoked = revoked

    @rule(lookup_fail=st.booleans())
    def reconcile_operations(self, lookup_fail: bool) -> None:
        self.runtime.lookup_fail = lookup_fail
        self.runtime.fail_close = False
        try:
            self._run(
                handle_chat_macro_acp_reconcile_job(
                    {"payload": {"stale_after_seconds": 60, "max_attempts": 5, "batch_limit": 20}},
                    repository=self.repo,
                    linked_service=self.linked_svc,
                    job_manager=self.jm,
                    clock=lambda: self.now_box[0],
                )
            )
        finally:
            self.runtime.lookup_fail = False

    @rule()
    def run_gc(self) -> None:
        reconciled_heads: set[str] = set()
        for run_id, branch_id in _SM_BRANCHES:
            branch = self.repo.get_branch(run_id, branch_id)
            if branch is not None and branch.acp_latest_session_id:
                reconciled_heads.add(branch.acp_latest_session_id)
        self.store.reclaim_history(self.now_box[0], reconciled_heads, retention_days=_SM_RETENTION_DAYS)
        self.store.reclaim_completed_receipts(self.now_box[0], receipt_replay_seconds=_SM_REPLAY_SECONDS)

    @invariant()
    def inv_one_dispatch_per_prompt_key(self) -> None:
        for count in self.runtime.prompt_dispatches.values():
            assert count <= 1
        for receipt_ids in self.prompt_receipt_map.values():
            total = sum(self.runtime.prompt_dispatches.get(rid, 0) for rid in receipt_ids)
            assert total <= 1

    @invariant()
    def inv_at_most_one_live_runtime_per_branch(self) -> None:
        live_by_branch: dict[str, int] = {}
        for info in self.runtime.sessions.values():
            if not info["closed"]:
                bid = info["branch_id"]
                live_by_branch[bid] = live_by_branch.get(bid, 0) + 1
        for bid, count in live_by_branch.items():
            assert count <= 1, f"branch {bid} has {count} concurrent live runtimes"

    @invariant()
    def inv_uncertain_teardown_occupies_capacity(self) -> None:
        usage = self.store.capacity_usage(_SM_USER_ID)
        assert usage["owner_runtime_slots"] >= 0
        assert usage["global_runtime_slots"] >= usage["owner_runtime_slots"]
        assert usage["owner_runtime_slots"] <= self.limits.owner_runtime_slots

        unverified_gens: set[tuple[str, int]] = set()
        for info in self.runtime.sessions.values():
            if not (info["runtime_stopped"] and info["resources_destroyed"]):
                unverified_gens.add((info["branch_id"], int(info["generation"])))
        for run_id, branch_id in _SM_BRANCHES:
            bref = BranchRef(user_id=_SM_USER_ID, run_id=run_id, branch_id=branch_id)
            for op in self.store.list_branch_operations(bref, limit=50):
                if (
                    op.kind in {"create", "reopen"}
                    and op.state in {"pending", "recovery_required"}
                    and op.session_id is not None
                    and not op.not_created
                    and not (op.runtime_stopped and op.resources_destroyed)
                ):
                    unverified_gens.add((branch_id, op.generation))
        assert usage["owner_runtime_slots"] >= len(unverified_gens), (
            f"owner_runtime_slots={usage['owner_runtime_slots']} < unverified={unverified_gens}"
        )

    @invariant()
    def inv_no_expired_raw_reads(self) -> None:
        from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc

        now = self.now_box[0]
        for sid in self.known_sessions:
            sess = self.store.get_linked_session(sid)
            if sess is None:
                with pytest.raises(LinkedACPError) as exc_info:
                    self.store.read_authorized_history(_SM_USER_ID, sid, now, _SM_RETENTION_SECONDS)
                assert exc_info.value.code == "session_not_found"
                continue
            anchor_raw = sess.get("linked_conversation_activity_at") or sess.get("created_at")
            anchor = parse_iso_utc(anchor_raw) if isinstance(anchor_raw, str) else None
            if anchor is not None and anchor <= now - timedelta(seconds=_SM_RETENTION_SECONDS):
                with pytest.raises(LinkedACPError) as exc_info:
                    self.store.read_authorized_history(_SM_USER_ID, sid, now, _SM_RETENTION_SECONDS)
                assert exc_info.value.code == "history_expired"
                expected_exc: type[Exception] = PermissionError if self.revoked else LinkedACPError
                with pytest.raises(expected_exc) as access_exc:
                    self._run(self.linked_svc.assert_linked_content_access(_SM_USER_ID, sid))
                if isinstance(access_exc.value, LinkedACPError):
                    assert access_exc.value.code == "history_expired"

    @invariant()
    def inv_monotonic_generation_revision_and_immutable_output(self) -> None:
        for run_id, branch_id in _SM_BRANCHES:
            branch = self.repo.get_branch(run_id, branch_id)
            assert branch is not None
            assert branch.acp_generation >= self.max_seen_gen[branch_id]
            assert branch.acp_history_revision >= self.max_seen_rev[branch_id]
            self.max_seen_gen[branch_id] = branch.acp_generation
            self.max_seen_rev[branch_id] = branch.acp_history_revision
            assert branch.output_text == self.original_outputs[branch_id]


TestACPLinkedLifecycleStateMachine = ACPLinkedLifecycleStateMachine.TestCase
TestACPLinkedLifecycleStateMachine.settings = settings(
    max_examples=25,
    stateful_step_count=18,
    deadline=None,
)
