"""End-to-end crash-window recovery and multi-cycle retention lifecycle tests (TASK-13379)."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

os.environ.setdefault("MINIMAL_TEST_APP", "1")
os.environ.setdefault("TEST_MODE", "1")

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.Chat_Macros_Deps import (
    try_get_acp_linked_session_service,
    try_get_acp_linked_store,
)
from tldw_Server_API.app.api.v1.API_Deps.jobs_deps import try_get_job_manager
from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as acp_endpoints
from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
    BranchRef,
    LinkedACPError,
    LinkedCapacityLimits,
    compute_source_cut_fingerprint,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.macro_runtime_eligibility import (
    REQUIRED_CHECKS,
    MacroRuntimeProfile,
    build_launch_fingerprint,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.owner_transport import OwnerCommand
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
from tldw_Server_API.app.core.Chat_Macros import acp_restore as acp_restore_mod
from tldw_Server_API.app.core.Chat_Macros.acp_branch_runner import ChatMacroACPBranchRunner
from tldw_Server_API.app.core.Chat_Macros.acp_restore import (
    CHAT_MACRO_ACP_OPEN_JOB_TYPE,
    CHAT_MACROS_DOMAIN,
    compute_reopen_input_fingerprint,
    handle_chat_macro_acp_open_job,
    handle_chat_macro_acp_reconcile_job,
    open_acp_branch,
)
from tldw_Server_API.app.core.Chat_Macros.branch_runner import BranchPromptResult
from tldw_Server_API.app.core.Chat_Macros.context_snapshot import build_macro_context_snapshot
from tldw_Server_API.app.core.Chat_Macros.executor import ChatMacroExecutor
from tldw_Server_API.app.core.Chat_Macros.parser import load_macro_definition
from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository
from tldw_Server_API.app.core.DB_Management.acp_linked_store import ACPLinkedStore
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services.acp_linked_session_service import ACPLinkedSessionService, _bounded_key
from tldw_Server_API.app.services.admin_acp_sessions_service import ACPSessionStore

pytestmark = pytest.mark.integration

MACROS_PREFIX = "/api/v1/chat/macros"
ACP_PREFIX = "/api/v1/acp"
TEST_USER_ID = 4242


def _eligible_profile() -> tuple[MacroRuntimeProfile, str]:
    fp = build_launch_fingerprint(
        profile_key="lifecycle-reviewed",
        agent_version="1.2.3",
        runner_version="4.5.6",
        backend="acp_downstream",
        config_fingerprint="lifecycle-cfg-sha256",
    )
    return (
        MacroRuntimeProfile(
            profile_key="lifecycle-reviewed",
            agent_version="1.2.3",
            runner_version="4.5.6",
            backend="acp_downstream",
            launch_fingerprint=fp,
            proof_ref="proof-lifecycle-2026-09-27",
            verified_checks=REQUIRED_CHECKS,
        ),
        fp,
    )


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


class _LifecycleFakeRuntime:
    """Stateful owner runtime recording delegations, bootstrap messages, dispatches, and close proof."""

    def __init__(self) -> None:
        self.commands: list[OwnerCommand] = []
        self.sessions: dict[str, dict[str, Any]] = {}
        self.created_session_ids: list[str] = []
        self.closed_session_ids: list[str] = []
        self.prompt_dispatch_count = 0
        self.prompt_commands: list[OwnerCommand] = []
        self.next_epoch = 1
        self.fail_close = False
        self.next_prompt_response: dict[str, Any] | None = None
        self.reply_by_session: dict[str, str] = {}
        self.default_reply = "Macro branch immutable result"

    async def request(self, command: OwnerCommand) -> dict[str, object]:
        self.commands.append(command)
        method = command.method
        if method == "create":
            epoch = self.next_epoch
            self.next_epoch += 1
            self.created_session_ids.append(command.session_id)
            self.sessions[command.session_id] = {
                "owner_id": "owner-api",
                "epoch": epoch,
                "generation": command.generation,
                "receipt_id": command.operation_id,
                "closed": False,
                "runtime_stopped": False,
                "resources_destroyed": False,
                "cleanup_handle": f"secret-handle-{command.session_id}",
            }
            return {
                "created": True,
                "session_id": command.session_id,
                "owner_id": "owner-api",
                "epoch": epoch,
                "cleanup_handle": f"secret-handle-{command.session_id}",
            }
        if method == "prompt":
            self.prompt_dispatch_count += 1
            self.prompt_commands.append(command)
            if self.next_prompt_response is not None:
                resp = dict(self.next_prompt_response)
                self.next_prompt_response = None
                return resp
            text = self.reply_by_session.get(command.session_id, self.default_reply)
            return {
                "session_id": command.session_id,
                "status": "completed",
                "start_sequence": 1,
                "barrier_sequence": 1,
                "events": [{"epoch": command.epoch, "sequence": 1, "type": "text", "text": text}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10},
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
            if command.session_id not in self.closed_session_ids:
                self.closed_session_ids.append(command.session_id)
            return {
                "session_id": command.session_id,
                "closed": True,
                "runtime_stopped": True,
                "resources_destroyed": True,
            }
        if method == "lookup":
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


class _UnusedRunnerClient:
    """Runner double verifying generic fork never allocates a runtime for linked sessions."""

    def __init__(self, allowed_user_id: int) -> None:
        self.allowed_user_id = allowed_user_id
        self.create_session_calls: list[dict[str, Any]] = []
        self.closed: list[str] = []

    async def verify_session_access(self, session_id: str, user_id: int) -> bool:
        del session_id
        return int(user_id) == self.allowed_user_id

    async def create_session(self, cwd: str, mcp_servers: list[Any] | None = None, **kwargs: Any) -> str:
        sid = f"unexpected-fork-{len(self.create_session_calls) + 1}"
        self.create_session_calls.append({"cwd": cwd, "mcp_servers": mcp_servers, **kwargs})
        return sid

    async def close_session(self, session_id: str) -> None:
        self.closed.append(session_id)

    def has_websocket_connections(self, session_id: str) -> bool:
        del session_id
        return False


class _UnusedNativeRunner:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def run_branch(self, *, prompt: str, **kwargs: Any) -> BranchPromptResult:
        del kwargs
        self.calls.append(prompt)
        raise AssertionError("chat-native runner must not execute for acp_fork strategy")


@dataclass
class LifecycleEnv:
    client: TestClient
    app: Any
    user_base: Path
    chat_db_path: Path
    chat_db: CharactersRAGDB
    repo: ChatMacroRepository
    acp_db: ACPSessionsDB
    store: ACPLinkedStore
    session_store: ACPSessionStore
    jm: JobManager
    runtime: _LifecycleFakeRuntime
    runner_client: _UnusedRunnerClient
    linked_svc: ACPLinkedSessionService
    clock_box: list[datetime]
    revoked: set[int]
    auth_actions: list[tuple[int, str | None, str]]


@pytest.fixture()
def lifecycle_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[LifecycleEnv]:
    from tldw_Server_API.app.main import app as fastapi_app

    user_databases = tmp_path / "user_databases"
    user_base = user_databases / str(TEST_USER_ID)
    user_base.mkdir(parents=True)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(user_databases))

    chat_db_path = user_base / "ChaChaNotes.db"
    chat_db = CharactersRAGDB(db_path=chat_db_path, client_id="lifecycle_test")
    repo = ChatMacroRepository(chat_db)
    repo.ensure_ready()
    acp_db = ACPSessionsDB(db_path=str(tmp_path / "acp_sessions.db"))
    store = ACPLinkedStore(acp_db)
    session_store = ACPSessionStore(db=acp_db)
    session_store.configure_retention(session_retention_days=30)
    jm = JobManager(db_path=str(tmp_path / "jobs.db"))
    runtime = _LifecycleFakeRuntime()
    runner_client = _UnusedRunnerClient(allowed_user_id=TEST_USER_ID)
    clock_box = [datetime.now(timezone.utc)]
    session_store._clock = lambda: clock_box[0]
    revoked: set[int] = set()
    auth_actions: list[tuple[int, str | None, str]] = []

    async def _authorizer(user_id: int, branch: BranchRef, session_id: str | None, action: str) -> None:
        del branch
        auth_actions.append((user_id, session_id, action))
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
    linked_svc.bind_to_session_store(session_store)

    principal = AuthPrincipal(
        kind="user",
        user_id=TEST_USER_ID,
        username="lifecycle-user",
        roles=["user"],
        permissions=["chat.macros.read", "chat.macros.write", "acp.sessions.read", "acp.sessions.manage"],
        subject=f"user:{TEST_USER_ID}",
        token_type="access",  # nosec B106
    )

    async def override_principal(request: Request) -> AuthPrincipal:
        request.state.auth = AuthContext(principal=principal)
        request.state.user_id = TEST_USER_ID
        return principal

    async def override_user() -> auth_deps.User:
        return auth_deps.User(id=TEST_USER_ID, username="lifecycle-user", is_active=True)

    async def _get_session_store() -> ACPSessionStore:
        return session_store

    async def _get_runner_client() -> _UnusedRunnerClient:
        return runner_client

    monkeypatch.setattr(
        DatabasePaths,
        "get_user_base_directory",
        staticmethod(lambda uid: user_databases / str(uid)),
    )
    monkeypatch.setattr(acp_endpoints, "get_acp_linked_session_service", lambda: linked_svc)
    monkeypatch.setattr(acp_endpoints, "get_acp_session_store", _get_session_store)
    monkeypatch.setattr(acp_endpoints, "get_runner_client", _get_runner_client)
    monkeypatch.setattr(acp_restore_mod, "_utcnow", lambda: clock_box[0])

    prev_loader = getattr(fastapi_app.state, "rg_policy_loader", None)
    prev_gov = getattr(fastapi_app.state, "rg_governor", None)

    class _PolicyLoader:
        def __init__(self, policies: dict[str, Any]) -> None:
            self._policies = policies

        def get_policy(self, policy_id: str) -> dict[str, Any] | None:
            return self._policies.get(policy_id)

        def get_snapshot(self) -> Any:
            return SimpleNamespace(
                policies=self._policies,
                route_map={"by_path": {"/api/v1/chat/macros/runs/*/branches/*/open-acp": "chat_macros.open_acp"}},
            )

    fastapi_app.state.rg_policy_loader = _PolicyLoader(
        {
            "chat_macros.open_acp": {
                "requests": {"rpm": 60, "burst": 4.0},
                "jobs": {"max_concurrent": 4, "ttl_sec": 120},
                "scopes": ["user", "api_key"],
                "fail_mode": "fail_closed",
            }
        }
    )
    fastapi_app.state.rg_governor = None

    fastapi_app.dependency_overrides[auth_deps.get_auth_principal] = override_principal
    fastapi_app.dependency_overrides[acp_endpoints.get_request_user] = override_user
    fastapi_app.dependency_overrides[get_chacha_db_for_user] = lambda: chat_db
    fastapi_app.dependency_overrides[try_get_job_manager] = lambda: jm
    fastapi_app.dependency_overrides[try_get_acp_linked_store] = lambda: store
    fastapi_app.dependency_overrides[try_get_acp_linked_session_service] = lambda: linked_svc

    try:
        with TestClient(fastapi_app) as client:
            yield LifecycleEnv(
                client=client,
                app=fastapi_app,
                user_base=user_base,
                chat_db_path=chat_db_path,
                chat_db=chat_db,
                repo=repo,
                acp_db=acp_db,
                store=store,
                session_store=session_store,
                jm=jm,
                runtime=runtime,
                runner_client=runner_client,
                linked_svc=linked_svc,
                clock_box=clock_box,
                revoked=revoked,
                auth_actions=auth_actions,
            )
    finally:
        fastapi_app.state.rg_policy_loader = prev_loader
        fastapi_app.state.rg_governor = prev_gov
        fastapi_app.dependency_overrides.pop(auth_deps.get_auth_principal, None)
        fastapi_app.dependency_overrides.pop(acp_endpoints.get_request_user, None)
        fastapi_app.dependency_overrides.pop(get_chacha_db_for_user, None)
        fastapi_app.dependency_overrides.pop(try_get_job_manager, None)
        fastapi_app.dependency_overrides.pop(try_get_acp_linked_store, None)
        fastapi_app.dependency_overrides.pop(try_get_acp_linked_session_service, None)
        chat_db.close_connection()
        acp_db.close()


def _seed_stopped_branch(
    env: LifecycleEnv,
    *,
    run_id: str = "run-lc-1",
    branch_id: str = "branch-lc-1",
    session_id: str = "child-lc-1",
    output_text: str = "Immutable macro output",
) -> BranchRef:
    ts = (env.clock_box[0] - timedelta(minutes=5)).isoformat()
    msgs = [
        {"role": "user", "content": "Original question"},
        {"role": "assistant", "content": output_text},
    ]
    env.acp_db.register_session(session_id, user_id=TEST_USER_ID, agent_type="custom", name="child", cwd=str(env.user_base))
    conn = env.acp_db._get_conn()
    conn.execute(
        "UPDATE sessions SET status='closed', created_at=?, last_activity_at=?, message_count=?, "
        "linked_run_id=?, linked_branch_id=?, linked_generation=1, linked_root_session_id=?, "
        "linked_conversation_activity_at=?, linked_history_status='saved', linked_history_bytes=256, "
        "linked_teardown_verified=1 WHERE session_id=?",
        (ts, ts, len(msgs), run_id, branch_id, session_id, ts, session_id),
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
        ") VALUES (?, ?, ?, 1, 1, 1, ?, ?, 'orig-lc-rcpt', ?)",
        (TEST_USER_ID, run_id, branch_id, session_id, session_id, ts),
    )
    conn.commit()
    env.repo.create_run(
        user_id=str(TEST_USER_ID),
        run_id=run_id,
        macro_name="digest",
        macro_command="digest",
        normalized_args={},
        status="completed",
    )
    env.repo.upsert_branch(
        run_id,
        branch_id=branch_id,
        step_id="s1",
        status="completed",
        output_text=output_text,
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
        acp_active_receipt_id="orig-lc-rcpt",
    )
    return BranchRef(user_id=TEST_USER_ID, run_id=run_id, branch_id=branch_id)


def _seed_parent_source(env: LifecycleEnv, session_id: str = "parent-lc-1") -> dict[str, Any]:
    ts = (env.clock_box[0] - timedelta(minutes=10)).isoformat()
    msgs = [
        {"role": "user", "content": "Parent context question"},
        {"role": "assistant", "content": "Parent context answer"},
    ]
    env.acp_db.register_session(session_id, user_id=TEST_USER_ID, agent_type="custom", name="parent", cwd=str(env.user_base))
    conn = env.acp_db._get_conn()
    conn.execute(
        "UPDATE sessions SET status='active', created_at=?, last_activity_at=?, "
        "linked_conversation_activity_at=?, message_count=? WHERE session_id=?",
        (ts, ts, ts, len(msgs), session_id),
    )
    for idx, msg in enumerate(msgs):
        conn.execute(
            "INSERT INTO session_messages (session_id, message_index, role, content, timestamp, raw_data) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, idx, msg["role"], msg["content"], ts, json.dumps(msg)),
        )
    conn.commit()
    return {
        "session_id": session_id,
        "message_index": len(msgs) - 1,
        "fingerprint": compute_source_cut_fingerprint(msgs),
    }


def _get_open_job(env: LifecycleEnv, job_key: str) -> dict[str, Any]:
    job = env.jm.get_job_or_archived_by_idempotency_key(
        idempotency_key=job_key,
        domain=CHAT_MACROS_DOMAIN,
        queue="default",
        job_type=CHAT_MACRO_ACP_OPEN_JOB_TYPE,
        owner_user_id=str(TEST_USER_ID),
    )
    assert job is not None
    return job


@pytest.mark.asyncio
async def test_unknown_stop_keeps_capacity(
    linked_service: ACPLinkedSessionService,
    active_linked_session: dict[str, Any],
    linked_store: ACPLinkedStore,
    linked_capacity_limits: LinkedCapacityLimits,
    fake_runtime: Any,
) -> None:
    """Failed close keeps owner_runtime_slots == 1, preserves handle, blocks unsafe reopen, and frees on verify."""
    sid = active_linked_session["session_id"]
    gen = active_linked_session["generation"]
    rid = active_linked_session["receipt_id"]
    bref = active_linked_session["branch"]
    linked_store.reserve_capacity(rid, 256, 1, 2, 1, linked_capacity_limits)
    linked_store.set_cleanup_handle(rid, "cleanup-handle-stop-1")
    fake_runtime.sessions[sid] = {"owner_id": "owner-1", "generation": gen, "epoch": 1}

    fake_runtime.fail_close = True
    evidence = await linked_service.stop(
        user_id=7,
        session_id=sid,
        generation=gen,
        operation_id="stop-1",
        reason="user_close",
    )
    assert evidence.runtime_stopped is False
    assert evidence.resources_destroyed is False
    # DB-only metadata closure must not release durable slot reservations.
    active_linked_session["db"].close_session(sid)
    assert linked_store.capacity_usage(7)["owner_runtime_slots"] == 1
    assert linked_store.capacity_usage(7)["global_runtime_slots"] == 1

    persisted = linked_store.get_operation_by_id(rid)
    assert persisted is not None
    assert persisted.cleanup_handle == "cleanup-handle-stop-1"
    stop_rcpt = linked_store.get_operation(bref, "stop-1", "stop")
    assert stop_rcpt is not None
    assert stop_rcpt.state == "recovery_required"

    # Unsafe reopen is blocked while recovery_required holds capacity.
    with pytest.raises(LinkedACPError) as reopen_exc:
        linked_store.claim_operation(bref, gen, 0, "unsafe-reopen", "reopen", "a" * 64)
    assert reopen_exc.value.code == "recovery_required"

    # Once owner teardown succeeds via reconcile, capacity drops cleanly to 0.
    fake_runtime.fail_close = False
    fake_runtime.next_lookup_response = {
        "exists": True,
        "closed": False,
        "owner_id": "owner-1",
        "epoch": 1,
        "runtime_stopped": False,
        "resources_destroyed": False,
    }
    reconciled = await linked_service.reconcile(stop_rcpt.receipt_id)
    assert reconciled.runtime_stopped is True
    assert reconciled.resources_destroyed is True
    assert linked_store.capacity_usage(7)["owner_runtime_slots"] == 0


def test_crash_after_claim_before_bind_job_key(lifecycle_env: LifecycleEnv) -> None:
    """Fresh unbound claim is protected until stale cutoff, then marked not_created keeping consumed gen."""
    bref = _seed_stopped_branch(lifecycle_env)
    fp = compute_reopen_input_fingerprint(TEST_USER_ID, bref.run_id, bref.branch_id, 1, 1)
    claimed, is_new = lifecycle_env.store.claim_operation_with_status(
        bref, 1, 1, "k-claim-crash", "reopen", fp
    )
    assert is_new is True
    assert claimed.generation == 2
    assert claimed.job_key is None

    # Inside stale window: reconcile must protect the in-flight claim.
    early = asyncio.run(
        handle_chat_macro_acp_reconcile_job(
            {"payload": {"receipt_id": claimed.receipt_id, "stale_after_seconds": 60}},
            repository=lifecycle_env.repo,
            linked_service=lifecycle_env.linked_svc,
            job_manager=lifecycle_env.jm,
            clock=lambda: lifecycle_env.clock_box[0],
        )
    )
    assert early["in_progress"] == 1
    assert early["reconciled"] == 0
    still_pending = lifecycle_env.store.get_operation_by_id(claimed.receipt_id)
    assert still_pending is not None and still_pending.state == "pending"

    # Backdate receipt past stale cutoff by advancing clock.
    lifecycle_env.clock_box[0] = datetime.now(timezone.utc) + timedelta(seconds=120)
    settled = asyncio.run(
        handle_chat_macro_acp_reconcile_job(
            {"payload": {"receipt_id": claimed.receipt_id, "stale_after_seconds": 60}},
            repository=lifecycle_env.repo,
            linked_service=lifecycle_env.linked_svc,
            job_manager=lifecycle_env.jm,
            clock=lambda: lifecycle_env.clock_box[0],
        )
    )
    assert settled["reconciled"] == 1
    after = lifecycle_env.store.get_operation_by_id(claimed.receipt_id)
    assert after is not None
    assert after.not_created is True
    assert after.state == "completed"
    assert after.runtime_state == "stopped"
    assert lifecycle_env.store.capacity_usage(TEST_USER_ID)["owner_runtime_slots"] == 0
    fence = lifecycle_env.store.get_branch_fence(bref)
    assert fence is not None and int(fence["current_generation"]) == 2
    assert [c.method for c in lifecycle_env.runtime.commands if c.method == "create"] == []


def test_crash_after_enqueue_lost_ack_converges_without_duplicate_job(
    lifecycle_env: LifecycleEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lost ack after durable Job commit converges on retry without inserting a second Job row."""
    bref = _seed_stopped_branch(lifecycle_env)
    real_create_job = lifecycle_env.jm.create_job
    injected = {"raised": False}

    def _commit_then_lose_ack(**kwargs: Any) -> dict[str, Any]:
        row = real_create_job(**kwargs)
        if not injected["raised"]:
            injected["raised"] = True
            raise RuntimeError("lost enqueue acknowledgement")
        return row

    monkeypatch.setattr(lifecycle_env.jm, "create_job", _commit_then_lose_ack)

    first = asyncio.run(
        open_acp_branch(
            TEST_USER_ID,
            bref.run_id,
            bref.branch_id,
            1,
            1,
            "k-lost-ack",
            repository=lifecycle_env.repo,
            linked_service=lifecycle_env.linked_svc,
            job_manager=lifecycle_env.jm,
            clock=lambda: lifecycle_env.clock_box[0],
        )
    )
    assert injected["raised"] is True
    assert first.job_key is not None

    retry = asyncio.run(
        open_acp_branch(
            TEST_USER_ID,
            bref.run_id,
            bref.branch_id,
            1,
            1,
            "k-lost-ack",
            repository=lifecycle_env.repo,
            linked_service=lifecycle_env.linked_svc,
            job_manager=lifecycle_env.jm,
            clock=lambda: lifecycle_env.clock_box[0],
        )
    )
    assert retry.receipt_id == first.receipt_id
    assert retry.job_key == first.job_key

    job_rows = lifecycle_env.jm.list_jobs(domain=CHAT_MACROS_DOMAIN, queue="default", owner_user_id=str(TEST_USER_ID))
    assert len(job_rows) == 1

    res = asyncio.run(
        handle_chat_macro_acp_open_job(
            job_rows[0],
            repository=lifecycle_env.repo,
            linked_service=lifecycle_env.linked_svc,
            clock=lambda: lifecycle_env.clock_box[0],
        )
    )
    assert res["status"] == "ready"
    assert len(lifecycle_env.runtime.created_session_ids) == 1


def test_crash_after_record_runtime_before_head_cas_reconcile_stops_orphan(
    lifecycle_env: LifecycleEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Crash after create/record_runtime before head CAS lets reconcile stop the orphan and free capacity."""
    bref = _seed_stopped_branch(lifecycle_env)
    rcpt = asyncio.run(
        open_acp_branch(
            TEST_USER_ID,
            bref.run_id,
            bref.branch_id,
            1,
            1,
            "k-orphan",
            repository=lifecycle_env.repo,
            linked_service=lifecycle_env.linked_svc,
            job_manager=lifecycle_env.jm,
            clock=lambda: lifecycle_env.clock_box[0],
        )
    )
    assert rcpt.job_key is not None
    job = _get_open_job(lifecycle_env, rcpt.job_key)

    def _crash_head(*args: Any, **kwargs: Any) -> bool:
        del args, kwargs
        raise RuntimeError("crash before advance_acp_head")

    monkeypatch.setattr(lifecycle_env.repo, "advance_acp_head", _crash_head)
    with pytest.raises(RuntimeError, match="advance_acp_head"):
        asyncio.run(
            handle_chat_macro_acp_open_job(
                job,
                repository=lifecycle_env.repo,
                linked_service=lifecycle_env.linked_svc,
                clock=lambda: lifecycle_env.clock_box[0],
            )
        )

    assert len(lifecycle_env.runtime.created_session_ids) == 1
    orphan_sid = lifecycle_env.runtime.created_session_ids[0]
    assert lifecycle_env.store.capacity_usage(TEST_USER_ID)["owner_runtime_slots"] == 1
    branch_before = lifecycle_env.repo.get_branch(bref.run_id, bref.branch_id)
    assert branch_before is not None and branch_before.acp_generation == 1

    # While the Job is still queued/non-terminal, reconcile must not kill a retryable worker's session.
    while_queued = asyncio.run(
        handle_chat_macro_acp_reconcile_job(
            {"payload": {"receipt_id": rcpt.receipt_id, "stale_after_seconds": 0}},
            repository=lifecycle_env.repo,
            linked_service=lifecycle_env.linked_svc,
            job_manager=lifecycle_env.jm,
            clock=lambda: lifecycle_env.clock_box[0] + timedelta(seconds=120),
        )
    )
    assert while_queued["in_progress"] == 1
    assert while_queued["reconciled"] == 0
    assert orphan_sid not in lifecycle_env.runtime.closed_session_ids

    # Once the Job reaches a terminal status without publishing head, reconcile stops the orphan.
    assert lifecycle_env.jm.cancel_job(
        int(job["id"]),
        reason="worker_crashed_before_head_cas",
        expected_uuid=str(job["uuid"]),
        expected_domain=CHAT_MACROS_DOMAIN,
        expected_job_type=CHAT_MACRO_ACP_OPEN_JOB_TYPE,
    )
    reconcile_res = asyncio.run(
        handle_chat_macro_acp_reconcile_job(
            {"payload": {"receipt_id": rcpt.receipt_id, "stale_after_seconds": 0}},
            repository=lifecycle_env.repo,
            linked_service=lifecycle_env.linked_svc,
            job_manager=lifecycle_env.jm,
            clock=lambda: lifecycle_env.clock_box[0] + timedelta(seconds=120),
        )
    )
    assert reconcile_res["reconciled"] == 1
    assert orphan_sid in lifecycle_env.runtime.closed_session_ids
    assert lifecycle_env.store.capacity_usage(TEST_USER_ID)["owner_runtime_slots"] == 0
    assert len(lifecycle_env.runtime.created_session_ids) == 1


def test_crash_after_record_runtime_before_head_cas_worker_retry_publishes(
    lifecycle_env: LifecycleEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retrying open worker after crash before head CAS publishes the existing child without recreating."""
    bref = _seed_stopped_branch(lifecycle_env)
    rcpt = asyncio.run(
        open_acp_branch(
            TEST_USER_ID,
            bref.run_id,
            bref.branch_id,
            1,
            1,
            "k-retry-publish",
            repository=lifecycle_env.repo,
            linked_service=lifecycle_env.linked_svc,
            job_manager=lifecycle_env.jm,
            clock=lambda: lifecycle_env.clock_box[0],
        )
    )
    assert rcpt.job_key is not None
    job = _get_open_job(lifecycle_env, rcpt.job_key)
    real_advance = lifecycle_env.repo.advance_acp_head

    def _crash_once(*args: Any, **kwargs: Any) -> bool:
        del args, kwargs
        raise RuntimeError("crash before advance_acp_head")

    monkeypatch.setattr(lifecycle_env.repo, "advance_acp_head", _crash_once)
    with pytest.raises(RuntimeError, match="advance_acp_head"):
        asyncio.run(
            handle_chat_macro_acp_open_job(
                job,
                repository=lifecycle_env.repo,
                linked_service=lifecycle_env.linked_svc,
                clock=lambda: lifecycle_env.clock_box[0],
            )
        )

    assert len(lifecycle_env.runtime.created_session_ids) == 1
    monkeypatch.setattr(lifecycle_env.repo, "advance_acp_head", real_advance)

    res = asyncio.run(
        handle_chat_macro_acp_open_job(
            job,
            repository=lifecycle_env.repo,
            linked_service=lifecycle_env.linked_svc,
            clock=lambda: lifecycle_env.clock_box[0],
        )
    )
    assert res["status"] == "ready"
    assert res["session_id"] == lifecycle_env.runtime.created_session_ids[0]
    assert len(lifecycle_env.runtime.created_session_ids) == 1
    branch = lifecycle_env.repo.get_branch(bref.run_id, bref.branch_id)
    assert branch is not None
    assert branch.acp_generation == 2
    assert branch.acp_latest_session_id == res["session_id"]


def test_crash_after_barrier_interrupted_capture_blocks_replay_and_cleans_up(
    lifecycle_env: LifecycleEnv,
) -> None:
    """Interrupted capture marks recovery_required + unavailable, blocks replay, and allows clean teardown."""
    bref = _seed_stopped_branch(lifecycle_env)
    rcpt = asyncio.run(
        open_acp_branch(
            TEST_USER_ID,
            bref.run_id,
            bref.branch_id,
            1,
            1,
            "k-capture-crash",
            repository=lifecycle_env.repo,
            linked_service=lifecycle_env.linked_svc,
            job_manager=lifecycle_env.jm,
            clock=lambda: lifecycle_env.clock_box[0],
        )
    )
    assert rcpt.job_key is not None
    res = asyncio.run(
        handle_chat_macro_acp_open_job(
            _get_open_job(lifecycle_env, rcpt.job_key),
            repository=lifecycle_env.repo,
            linked_service=lifecycle_env.linked_svc,
            clock=lambda: lifecycle_env.clock_box[0],
        )
    )
    sid = str(res["session_id"])
    gen = int(res["generation"])

    lifecycle_env.runtime.next_prompt_response = {
        "session_id": sid,
        "status": "completed",
        "start_sequence": 1,
        "events": [{"epoch": 1, "sequence": 1, "type": "text", "text": "partial before crash"}],
        "late_events": True,
        "barrier_sequence": 1,
    }
    prompt_rcpt = asyncio.run(
        lifecycle_env.linked_svc.prompt(
            TEST_USER_ID, sid, gen, "turn-interrupted", [{"role": "user", "content": "Hello"}]
        )
    )
    assert prompt_rcpt.state == "recovery_required"
    assert lifecycle_env.runtime.prompt_dispatch_count == 1
    meta = lifecycle_env.store.get_linked_session(sid)
    assert meta is not None and meta["linked_history_status"] == "unavailable"

    # Retrying the same key must return recovery_required without dispatching again.
    replay = asyncio.run(
        lifecycle_env.linked_svc.prompt(
            TEST_USER_ID, sid, gen, "turn-interrupted", [{"role": "user", "content": "Hello"}]
        )
    )
    assert replay.state == "recovery_required"
    assert lifecycle_env.runtime.prompt_dispatch_count == 1

    # Verified stop + temporary scratch purge releases capacity cleanly.
    evidence = asyncio.run(
        lifecycle_env.linked_svc.stop(
            TEST_USER_ID, sid, gen, _bounded_key("stop", sid, f"g{gen}"), "cleanup_after_capture_fault"
        )
    )
    assert evidence.runtime_stopped is True
    assert evidence.resources_destroyed is True
    assert lifecycle_env.store.capacity_usage(TEST_USER_ID)["owner_runtime_slots"] == 0
    lifecycle_env.store.mark_generation_refs_reconciled(bref, gen)
    assert lifecycle_env.store.purge_temporary_branch_session(sid, now=lifecycle_env.clock_box[0]) is True


def test_crash_after_head_cas_before_mark_completed_preserves_live_session(
    lifecycle_env: LifecycleEnv,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry after head CAS crash detects already_published even after a later prompt updates active receipt."""
    bref = _seed_stopped_branch(lifecycle_env)
    rcpt = asyncio.run(
        open_acp_branch(
            TEST_USER_ID,
            bref.run_id,
            bref.branch_id,
            1,
            1,
            "k-head-cas-crash",
            repository=lifecycle_env.repo,
            linked_service=lifecycle_env.linked_svc,
            job_manager=lifecycle_env.jm,
            clock=lambda: lifecycle_env.clock_box[0],
        )
    )
    assert rcpt.job_key is not None
    job = _get_open_job(lifecycle_env, rcpt.job_key)
    real_mark_completed = lifecycle_env.store.mark_completed

    def _crash_after_cas(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise RuntimeError("crash before mark_completed")

    monkeypatch.setattr(lifecycle_env.store, "mark_completed", _crash_after_cas)
    with pytest.raises(RuntimeError, match="mark_completed"):
        asyncio.run(
            handle_chat_macro_acp_open_job(
                job,
                repository=lifecycle_env.repo,
                linked_service=lifecycle_env.linked_svc,
                clock=lambda: lifecycle_env.clock_box[0],
            )
        )

    assert len(lifecycle_env.runtime.created_session_ids) == 1
    sid = lifecycle_env.runtime.created_session_ids[0]
    branch_after_cas = lifecycle_env.repo.get_branch(bref.run_id, bref.branch_id)
    assert branch_after_cas is not None
    assert branch_after_cas.acp_generation == 2
    assert branch_after_cas.acp_latest_session_id == sid

    # Simulate a subsequent prompt updating acp_active_receipt_id on ChaChaNotes before retry.
    lifecycle_env.repo.upsert_branch(
        bref.run_id,
        branch_id=bref.branch_id,
        step_id="s1",
        status="completed",
        output_text="Immutable macro output",
        retained=True,
        execution_strategy="acp_fork",
        retention_intent=True,
        retention_source="macro",
        acp_child_session_id=branch_after_cas.acp_child_session_id,
        acp_root_session_id=branch_after_cas.acp_root_session_id,
        acp_latest_session_id=sid,
        acp_generation=2,
        acp_history_revision=1,
        acp_history_status="saved",
        acp_runtime_status="active",
        acp_active_receipt_id="later-prompt-receipt",
    )
    monkeypatch.setattr(lifecycle_env.store, "mark_completed", real_mark_completed)

    res = asyncio.run(
        handle_chat_macro_acp_open_job(
            job,
            repository=lifecycle_env.repo,
            linked_service=lifecycle_env.linked_svc,
            clock=lambda: lifecycle_env.clock_box[0],
        )
    )
    assert res["status"] == "ready"
    assert res["session_id"] == sid
    assert len(lifecycle_env.runtime.created_session_ids) == 1
    assert sid not in lifecycle_env.runtime.closed_session_ids
    final_rcpt = lifecycle_env.store.get_operation_by_id(rcpt.receipt_id)
    assert final_rcpt is not None and final_rcpt.state == "completed"


def test_crash_failed_stop_retains_capacity_until_reconcile_verifies(
    lifecycle_env: LifecycleEnv,
) -> None:
    """Failed stop keeps slot occupied and handle durable across reconcile failure until verified."""
    bref = _seed_stopped_branch(lifecycle_env)
    rcpt = asyncio.run(
        open_acp_branch(
            TEST_USER_ID,
            bref.run_id,
            bref.branch_id,
            1,
            1,
            "k-stop-crash",
            repository=lifecycle_env.repo,
            linked_service=lifecycle_env.linked_svc,
            job_manager=lifecycle_env.jm,
            clock=lambda: lifecycle_env.clock_box[0],
        )
    )
    assert rcpt.job_key is not None
    res = asyncio.run(
        handle_chat_macro_acp_open_job(
            _get_open_job(lifecycle_env, rcpt.job_key),
            repository=lifecycle_env.repo,
            linked_service=lifecycle_env.linked_svc,
            clock=lambda: lifecycle_env.clock_box[0],
        )
    )
    sid = str(res["session_id"])
    gen = int(res["generation"])
    stop_op_id = _bounded_key("stop", sid, f"g{gen}")

    lifecycle_env.runtime.fail_close = True
    ev = asyncio.run(
        lifecycle_env.linked_svc.stop(TEST_USER_ID, sid, gen, stop_op_id, "user_close")
    )
    assert ev.runtime_stopped is False
    assert lifecycle_env.store.capacity_usage(TEST_USER_ID)["owner_runtime_slots"] == 1
    stop_rcpt = lifecycle_env.store.get_operation(bref, stop_op_id, "stop")
    assert stop_rcpt is not None and stop_rcpt.state == "recovery_required"

    # Reconcile while close still fails keeps slot reserved and increments reconcile_attempts.
    with pytest.raises(LinkedACPError, match="recovery_required"):
        asyncio.run(
            handle_chat_macro_acp_reconcile_job(
                {"payload": {"receipt_id": stop_rcpt.receipt_id, "stale_after_seconds": 0, "max_attempts": 3}},
                repository=lifecycle_env.repo,
                linked_service=lifecycle_env.linked_svc,
                job_manager=lifecycle_env.jm,
                clock=lambda: lifecycle_env.clock_box[0],
            )
        )
    assert lifecycle_env.store.capacity_usage(TEST_USER_ID)["owner_runtime_slots"] == 1
    attempted = lifecycle_env.store.get_operation_by_id(stop_rcpt.receipt_id)
    assert attempted is not None and attempted.reconcile_attempts == 1

    # Reconcile succeeds once close confirms teardown.
    lifecycle_env.runtime.fail_close = False
    ok = asyncio.run(
        handle_chat_macro_acp_reconcile_job(
            {"payload": {"receipt_id": stop_rcpt.receipt_id, "stale_after_seconds": 0, "max_attempts": 3}},
            repository=lifecycle_env.repo,
            linked_service=lifecycle_env.linked_svc,
            job_manager=lifecycle_env.jm,
            clock=lambda: lifecycle_env.clock_box[0],
        )
    )
    assert ok["reconciled"] == 1
    assert lifecycle_env.store.capacity_usage(TEST_USER_ID)["owner_runtime_slots"] == 0


def test_full_public_route_multicycle_retention_and_cleanup(lifecycle_env: LifecycleEnv) -> None:
    """End-to-end macro execute -> open-acp -> prompt/replay/poll -> fork 409 -> teardown -> reopen -> expire -> delete."""
    env = lifecycle_env
    # 1. Execute a real macro run with ChatMacroExecutor + ChatMacroACPBranchRunner (retain_history=True).
    source_cut = _seed_parent_source(env, session_id="parent-e2e-1")
    definition = load_macro_definition(
        """
schema_version: 1
name: lifecycle_digest
command: lifecycle_digest
execution:
  branch_strategy: acp_fork
  retries_per_branch: 0
  retain_scratch_branches: true
steps:
  - id: summary
    type: branch_prompt
    label: Summary
    output: summary
    prompt: Summarize parent context.
  - id: merge
    type: merge
    consumes: [summary]
    output: final
"""
    )
    snapshot = build_macro_context_snapshot(
        chat_db=env.chat_db,
        conversation_id=None,
        workspace_id=None,
        acp_session_id="parent-e2e-1",
        request_messages=[],
        model_selection={},
        output_profile="default",
        source_cut=source_cut,
        retention_intent=True,
        retention_source="explicit",
    )
    run_rec = env.repo.create_run(
        user_id=str(TEST_USER_ID),
        run_id="run-e2e-1",
        macro_name="lifecycle_digest",
        macro_command="lifecycle_digest",
        normalized_args={},
        context_snapshot=snapshot.model_dump(mode="json"),
        status="pending",
    )
    env.runtime.default_reply = "Original immutable macro branch output"
    acp_runner = ChatMacroACPBranchRunner(env.linked_svc)
    executor = ChatMacroExecutor(
        repository=env.repo,
        macro_loader=lambda _run: definition,
        branch_runner=_UnusedNativeRunner(),  # type: ignore[arg-type]  # acp_fork must never invoke native runner
        acp_branch_runner=acp_runner,
    )
    completed_run = asyncio.run(executor.execute_run(run_rec.run_id))
    assert completed_run.status == "completed"
    branches = env.repo.list_branches(run_rec.run_id)
    assert len(branches) == 1
    branch_id = branches[0].branch_id
    original_output = branches[0].output_text
    assert original_output == "Original immutable macro branch output"
    sid0 = branches[0].acp_latest_session_id
    assert sid0 is not None and sid0 in env.runtime.closed_session_ids
    # Owner runtime slots include the active parent session (1) and zero leaked linked child slots.
    baseline_slots = env.store.capacity_usage(TEST_USER_ID)["owner_runtime_slots"]
    assert baseline_slots == 1
    parent_row = env.acp_db.get_session("parent-e2e-1")
    assert parent_row is not None and parent_row["status"] == "active"

    # 2. GET /runs/{run_id} returns sanitized lifecycle without cleanup_handle or transcript.
    detail0 = env.client.get(f"{MACROS_PREFIX}/runs/{run_rec.run_id}")
    assert detail0.status_code == 200, detail0.text
    b0 = detail0.json()["branches"][0]
    assert b0["lifecycle_state"] == "saved"
    assert b0["permitted_actions"] == ["open_acp"]
    assert b0["acp_generation"] == 1
    rev_initial = b0["acp_history_revision"]
    serialized0 = json.dumps(detail0.json())
    assert "cleanup_handle" not in serialized0
    assert "secret-handle-" not in serialized0
    assert "Parent context question" not in serialized0

    # 3. Cycle 1: POST open-acp (202 pending) -> run open worker -> GET /runs/{run_id} (active, gen 2).
    open1 = env.client.post(
        f"{MACROS_PREFIX}/runs/{run_rec.run_id}/branches/{branch_id}/open-acp",
        json={
            "idempotency_key": "cycle-1-open",
            "expected_generation": 1,
            "expected_history_revision": rev_initial,
        },
    )
    assert open1.status_code == 202, open1.text
    assert open1.json()["status"] == "pending"
    rcpt1 = env.store.get_operation(
        BranchRef(user_id=TEST_USER_ID, run_id=run_rec.run_id, branch_id=branch_id),
        "cycle-1-open",
        "reopen",
    )
    assert rcpt1 is not None and rcpt1.job_key is not None
    open1_res = asyncio.run(
        handle_chat_macro_acp_open_job(
            _get_open_job(env, rcpt1.job_key),
            repository=env.repo,
            linked_service=env.linked_svc,
            clock=lambda: env.clock_box[0],
        )
    )
    assert open1_res["status"] == "ready"
    sid1 = str(open1_res["session_id"])
    assert open1_res["generation"] == 2

    detail1 = env.client.get(f"{MACROS_PREFIX}/runs/{run_rec.run_id}")
    assert detail1.status_code == 200
    b1 = detail1.json()["branches"][0]
    assert b1["lifecycle_state"] == "active"
    assert b1["acp_generation"] == 2

    # 4. Prompt turn-1 -> replay turn-1 -> dispatch count stays 1 -> poll prompt-operations/turn-1.
    env.runtime.reply_by_session[sid1] = "Turn 1 continued answer"
    dispatches_before_turn1 = env.runtime.prompt_dispatch_count
    p1 = env.client.post(
        f"{ACP_PREFIX}/sessions/prompt",
        json={
            "session_id": sid1,
            "generation": 2,
            "idempotency_key": "turn-1",
            "prompt": [{"role": "user", "content": "Turn 1 follow-up question"}],
        },
    )
    assert p1.status_code == 200, p1.text
    assert p1.json()["receipt_state"] == "completed"
    assert env.runtime.prompt_dispatch_count == dispatches_before_turn1 + 1

    p1_replay = env.client.post(
        f"{ACP_PREFIX}/sessions/prompt",
        json={
            "session_id": sid1,
            "generation": 2,
            "idempotency_key": "turn-1",
            "prompt": [{"role": "user", "content": "Turn 1 follow-up question"}],
        },
    )
    assert p1_replay.status_code == 200, p1_replay.text
    assert p1_replay.json()["receipt_id"] == p1.json()["receipt_id"]
    assert env.runtime.prompt_dispatch_count == dispatches_before_turn1 + 1

    poll1 = env.client.get(f"{ACP_PREFIX}/sessions/{sid1}/prompt-operations/turn-1?generation=2")
    assert poll1.status_code == 200, poll1.text
    assert poll1.json()["state"] == "completed"
    assert env.runtime.prompt_dispatch_count == dispatches_before_turn1 + 1

    # 5. Generic fork denied before any runtime allocation.
    created_count_before_fork = len(env.runtime.created_session_ids)
    fork_resp = env.client.post(f"{ACP_PREFIX}/sessions/{sid1}/fork", json={"message_index": 0})
    assert fork_resp.status_code == 409, fork_resp.text
    assert fork_resp.json()["detail"]["code"] == "linked_session_fork_unsupported"
    assert env.runner_client.create_session_calls == []
    assert len(env.runtime.created_session_ids) == created_count_before_fork

    # 6. Verified teardown releases capacity and increments acp_history_revision on run detail.
    teardown1 = env.client.post(f"{ACP_PREFIX}/sessions/{sid1}/teardown")
    assert teardown1.status_code == 200, teardown1.text
    assert sid1 in env.runtime.closed_session_ids
    assert env.store.capacity_usage(TEST_USER_ID)["owner_runtime_slots"] == baseline_slots

    detail_after_td = env.client.get(f"{MACROS_PREFIX}/runs/{run_rec.run_id}")
    assert detail_after_td.status_code == 200
    b_td = detail_after_td.json()["branches"][0]
    assert b_td["lifecycle_state"] == "saved"
    assert b_td["acp_history_revision"] > rev_initial
    rev_after_turn1 = b_td["acp_history_revision"]

    # 7. Cycle 2: reopen fresh runtime sid2 (gen 3); bootstrap contains original prefix + Turn 1.
    open2 = env.client.post(
        f"{MACROS_PREFIX}/runs/{run_rec.run_id}/branches/{branch_id}/open-acp",
        json={
            "idempotency_key": "cycle-2-open",
            "expected_generation": 2,
            "expected_history_revision": rev_after_turn1,
        },
    )
    assert open2.status_code == 202, open2.text
    rcpt2 = env.store.get_operation(
        BranchRef(user_id=TEST_USER_ID, run_id=run_rec.run_id, branch_id=branch_id),
        "cycle-2-open",
        "reopen",
    )
    assert rcpt2 is not None and rcpt2.job_key is not None
    open2_res = asyncio.run(
        handle_chat_macro_acp_open_job(
            _get_open_job(env, rcpt2.job_key),
            repository=env.repo,
            linked_service=env.linked_svc,
            clock=lambda: env.clock_box[0],
        )
    )
    assert open2_res["status"] == "ready"
    sid2 = str(open2_res["session_id"])
    assert open2_res["generation"] == 3
    assert sid2 != sid1

    # Advance clock slightly (within retention) to prove Turn 2 advances conversation anchor.
    env.clock_box[0] = env.clock_box[0] + timedelta(days=2)
    env.runtime.reply_by_session[sid2] = "Turn 2 continued answer"
    p2 = env.client.post(
        f"{ACP_PREFIX}/sessions/prompt",
        json={
            "session_id": sid2,
            "generation": 3,
            "idempotency_key": "turn-2",
            "prompt": [{"role": "user", "content": "Turn 2 follow-up question"}],
        },
    )
    assert p2.status_code == 200, p2.text
    sid2_prompt_cmd = next(c for c in env.runtime.prompt_commands if c.session_id == sid2)
    bootstrap = sid2_prompt_cmd.params.get("bootstrap_messages")
    assert isinstance(bootstrap, list)
    bootstrap_texts = [m["content"] for m in bootstrap]
    assert "Parent context question" in bootstrap_texts
    assert "Original immutable macro branch output" in bootstrap_texts
    assert "Turn 1 follow-up question" in bootstrap_texts
    assert "Turn 1 continued answer" in bootstrap_texts

    branch_after_cycle2 = env.repo.get_branch(run_rec.run_id, branch_id)
    assert branch_after_cycle2 is not None
    assert branch_after_cycle2.output_text == original_output

    # 8. Advance clock past retention: detail strips messages & stops runtime; events & open-acp return 409.
    env.clock_box[0] = env.clock_box[0] + timedelta(days=31)
    expired_detail = env.client.get(f"{ACP_PREFIX}/sessions/{sid2}/detail")
    assert expired_detail.status_code == 200, expired_detail.text
    assert expired_detail.json()["messages"] == []
    assert expired_detail.json()["linked_history_status"] == "expired"
    assert sid2 in env.runtime.closed_session_ids
    assert env.store.capacity_usage(TEST_USER_ID)["owner_runtime_slots"] == baseline_slots

    expired_events = env.client.get(f"{ACP_PREFIX}/sessions/{sid2}/events")
    assert expired_events.status_code == 409, expired_events.text
    assert expired_events.json()["detail"]["code"] == "history_expired"

    expired_open = env.client.post(
        f"{MACROS_PREFIX}/runs/{run_rec.run_id}/branches/{branch_id}/open-acp",
        json={
            "idempotency_key": "after-expiry-open",
            "expected_generation": 3,
            "expected_history_revision": rev_after_turn1 + 1,
        },
    )
    assert expired_open.status_code == 409, expired_open.text
    assert expired_open.json()["detail"]["code"] == "history_expired"

    # 9. Owner/run deletion cleanup: stop remaining live runtime under stop-only authority without recreating DB.
    env.clock_box[0] = datetime.now(timezone.utc)
    bref_del = _seed_stopped_branch(env, run_id="run-del-1", branch_id="branch-del-1", session_id="child-del-1")
    del_open = asyncio.run(
        open_acp_branch(
            TEST_USER_ID,
            bref_del.run_id,
            bref_del.branch_id,
            1,
            1,
            "k-del-open",
            repository=env.repo,
            linked_service=env.linked_svc,
            job_manager=env.jm,
            clock=lambda: env.clock_box[0],
        )
    )
    assert del_open.job_key is not None
    del_res = asyncio.run(
        handle_chat_macro_acp_open_job(
            _get_open_job(env, del_open.job_key),
            repository=env.repo,
            linked_service=env.linked_svc,
            clock=lambda: env.clock_box[0],
        )
    )
    sid_del = str(del_res["session_id"])
    # Mark stop pending (or simulate unresolved teardown) before deleting user's ChaChaNotes DB.
    env.runtime.fail_close = True
    asyncio.run(
        env.linked_svc.stop(TEST_USER_ID, sid_del, 2, _bounded_key("stop", sid_del, "g2"), "owner_deleted")
    )
    env.chat_db.close_connection()
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{env.chat_db_path}{suffix}")
        if p.exists():
            p.unlink()
    assert not env.chat_db_path.exists()

    env.runtime.fail_close = False
    cmds_before = len(env.runtime.commands)
    created_before = len(env.runtime.created_session_ids)
    auth_before = len(env.auth_actions)
    reconcile_del = asyncio.run(
        handle_chat_macro_acp_reconcile_job(
            {"payload": {"stale_after_seconds": 0, "batch_limit": 20}},
            repository=None,
            linked_service=env.linked_svc,
            job_manager=env.jm,
            clock=lambda: env.clock_box[0] + timedelta(seconds=120),
        )
    )
    assert reconcile_del["reconciled"] >= 1
    assert sid_del in env.runtime.closed_session_ids
    assert env.store.capacity_usage(TEST_USER_ID)["owner_runtime_slots"] == baseline_slots
    assert not env.chat_db_path.exists()
    assert len(env.runtime.created_session_ids) == created_before
    # Reconcile must use stop-only delegation and never call history-reading owner authorization.
    reconcile_cmds = env.runtime.commands[cmds_before:]
    assert reconcile_cmds
    assert all(cmd.delegation.startswith("stop-only:") for cmd in reconcile_cmds)
    assert len(env.auth_actions) == auth_before


def test_purged_saved_session_without_expires_at_reports_unavailable_409_not_404(
    lifecycle_env: LifecycleEnv,
) -> None:
    """Purging a stopped saved session row (e.g. lowered retention) yields 409 history_not_restorable, not 404."""
    bref = _seed_stopped_branch(lifecycle_env, run_id="run-purged-1", branch_id="branch-purged-1", session_id="child-purged-1")
    reclaimed = lifecycle_env.store.reclaim_history(
        lifecycle_env.clock_box[0] + timedelta(days=2),
        set(),
        retention_days=1,
    )
    assert reclaimed == 1
    assert lifecycle_env.store.get_linked_session("child-purged-1") is None

    detail = lifecycle_env.client.get(f"{MACROS_PREFIX}/runs/{bref.run_id}")
    assert detail.status_code == 200, detail.text
    b0 = detail.json()["branches"][0]
    assert b0["lifecycle_state"] != "saved"
    assert b0["acp_history_status"] == "unavailable"
    assert b0["permitted_actions"] == []

    reopen = lifecycle_env.client.post(
        f"{MACROS_PREFIX}/runs/{bref.run_id}/branches/{bref.branch_id}/open-acp",
        json={
            "idempotency_key": "k-after-purge",
            "expected_generation": 1,
            "expected_history_revision": 1,
        },
    )
    assert reopen.status_code == 409, reopen.text
    assert reopen.json()["detail"]["code"] == "history_not_restorable"
