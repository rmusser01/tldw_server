"""Integration tests for governed ACP branch restore, run detail projection, and prompt receipt polling."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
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
    LinkedCapacityLimits,
)
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository
from tldw_Server_API.app.core.DB_Management.acp_linked_store import ACPLinkedStore
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services.acp_linked_session_service import ACPLinkedSessionService

pytestmark = pytest.mark.integration

PREFIX = "/api/v1/chat/macros"
TEST_USER_ID = 4242


class _FakeRuntime:
    def __init__(self) -> None:
        self.calls: list[Any] = []

    async def request(self, command: Any) -> dict[str, Any]:
        self.calls.append(command)
        if command.method == "create":
            return {
                "created": True,
                "session_id": command.session_id,
                "owner_id": "owner-api",
                "epoch": 1,
                "cleanup_handle": "secret-cleanup-handle",
            }
        if command.method == "close":
            return {"runtime_stopped": True, "resources_destroyed": True}
        return {"exists": False, "not_created": True}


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
    return (
        MacroRuntimeProfile(
            profile_key="reviewed-local",
            agent_version="1.2.3",
            runner_version="4.5.6",
            backend="acp_downstream",
            launch_fingerprint=fp,
            proof_ref="proof-2026-09-27",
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


@dataclass
class RestoreEnv:
    client: TestClient
    app: Any
    chat_db: CharactersRAGDB
    repo: ChatMacroRepository
    acp_db: ACPSessionsDB
    store: ACPLinkedStore
    jm: JobManager
    runtime: _FakeRuntime
    linked_svc: ACPLinkedSessionService
    revoked: set[int]
    clock_box: list[datetime]


@pytest.fixture()
def restore_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[RestoreEnv]:
    from tldw_Server_API.app.main import app as fastapi_app

    user_base = tmp_path / "user_databases" / str(TEST_USER_ID)
    user_base.mkdir(parents=True)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_databases"))

    chat_db = CharactersRAGDB(db_path=user_base / "ChaChaNotes.db", client_id="restore_api_test")
    repo = ChatMacroRepository(chat_db)
    repo.ensure_ready()
    acp_db = ACPSessionsDB(db_path=tmp_path / "acp_sessions.db")
    store = ACPLinkedStore(acp_db)
    jm = JobManager(db_path=tmp_path / "jobs.db")
    runtime = _FakeRuntime()
    revoked: set[int] = set()
    clock_box = [datetime.now(timezone.utc)]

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

    principal = AuthPrincipal(
        kind="user",
        user_id=TEST_USER_ID,
        username="restore-user",
        roles=["user"],
        permissions=["chat.macros.read", "chat.macros.write", "acp.sessions.read"],
        subject=f"user:{TEST_USER_ID}",
        token_type="access",  # nosec B106
    )

    async def override_principal(request: Request) -> AuthPrincipal:
        request.state.auth = AuthContext(principal=principal)
        request.state.user_id = TEST_USER_ID
        return principal

    async def override_user() -> auth_deps.User:
        return auth_deps.User(id=TEST_USER_ID, username="restore-user", is_active=True)

    monkeypatch.setattr(DatabasePaths, "get_user_base_directory", staticmethod(lambda uid: user_base))
    monkeypatch.setattr(acp_endpoints, "get_acp_linked_session_service", lambda: linked_svc)

    prev_loader = getattr(fastapi_app.state, "rg_policy_loader", None)
    prev_gov = getattr(fastapi_app.state, "rg_governor", None)

    class _PolicyLoader:
        def __init__(self, policies: dict[str, Any]) -> None:
            self._policies = policies

        def get_policy(self, policy_id: str) -> dict[str, Any] | None:
            return self._policies.get(policy_id)

        def get_snapshot(self) -> Any:
            from types import SimpleNamespace

            return SimpleNamespace(
                policies=self._policies,
                route_map={"by_path": {"/api/v1/chat/macros/runs/*/branches/*/open-acp": "chat_macros.open_acp"}},
            )

    fastapi_app.state.rg_policy_loader = _PolicyLoader(
        {
            "chat_macros.open_acp": {
                "requests": {"rpm": 30, "burst": 2.0},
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
            yield RestoreEnv(
                client=client,
                app=fastapi_app,
                chat_db=chat_db,
                repo=repo,
                acp_db=acp_db,
                store=store,
                jm=jm,
                runtime=runtime,
                linked_svc=linked_svc,
                revoked=revoked,
                clock_box=clock_box,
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


def _seed_branch(
    env: RestoreEnv,
    *,
    run_id: str = "run-api-1",
    branch_id: str = "branch-api-1",
    owner_id: int = TEST_USER_ID,
    run_status: str = "completed",
    branch_status: str = "completed",
    strategy: str = "acp_fork",
    retained: bool = True,
    history_status: str = "saved",
    runtime_status: str = "stopped",
    session_id: str | None = "child-api-1",
    activity_at: datetime | None = None,
    raw_override: dict[str, Any] | None = None,
    with_fence: bool = True,
) -> None:
    ts = (activity_at or (datetime.now(timezone.utc) - timedelta(minutes=5))).isoformat()
    if session_id is not None:
        msgs = [
            {"role": "user", "content": "Hello raw transcript secret"},
            {"role": "assistant", "content": "Assistant raw transcript secret"},
        ]
        env.acp_db.register_session(session_id, user_id=owner_id, agent_type="custom", name="child")
        conn = env.acp_db._get_conn()
        db_status = "active" if runtime_status == "active" else "closed"
        teardown = 0 if runtime_status in {"active", "stopping", "unknown"} else 1
        stop_intent_at = ts if runtime_status == "stopping" else None
        conn.execute(
            "UPDATE sessions SET status=?, created_at=?, last_activity_at=?, message_count=?, "
            "linked_run_id=?, linked_branch_id=?, linked_generation=1, linked_root_session_id=?, "
            "linked_conversation_activity_at=?, linked_history_status=?, linked_history_bytes=?, "
            "linked_teardown_verified=?, linked_stop_intent_at=? WHERE session_id=?",
            (
                db_status,
                ts,
                ts,
                len(msgs),
                run_id,
                branch_id,
                session_id,
                ts,
                history_status,
                256,
                teardown,
                stop_intent_at,
                session_id,
            ),
        )
        for idx, msg in enumerate(msgs):
            raw = raw_override if (raw_override is not None and idx == len(msgs) - 1) else msg
            conn.execute(
                "INSERT INTO session_messages (session_id, message_index, role, content, timestamp, raw_data) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, idx, msg["role"], msg["content"], ts, json.dumps(raw)),
            )
        if with_fence:
            stopped_gen = 1 if runtime_status == "stopped" else 0
            conn.execute(
                "INSERT INTO acp_linked_branch_fences ("
                "user_id, run_id, branch_id, current_generation, stopped_generation, history_revision, "
                "latest_session_id, root_session_id, active_receipt_id, updated_at"
                ") VALUES (?, ?, ?, 1, ?, 1, ?, ?, 'orig-api-rcpt', ?)",
                (owner_id, run_id, branch_id, stopped_gen, session_id, session_id, ts),
            )
        conn.commit()
    env.repo.create_run(
        user_id=str(owner_id),
        run_id=run_id,
        macro_name="digest",
        macro_command="digest",
        normalized_args={},
        status=run_status,
    )
    env.repo.upsert_branch(
        run_id,
        branch_id=branch_id,
        step_id="s1",
        status=branch_status,
        output_text="Macro result",
        retained=retained,
        execution_strategy=strategy,
        retention_intent=retained,
        retention_source="macro",
        acp_child_session_id=session_id,
        acp_root_session_id=session_id,
        acp_latest_session_id=session_id,
        acp_generation=1 if session_id else 0,
        acp_history_revision=1 if session_id else 0,
        acp_history_status=history_status,
        acp_runtime_status=runtime_status,
        acp_active_receipt_id="orig-api-rcpt" if session_id else None,
    )


def test_open_acp_returns_202_pending_and_sanitized_run_detail(restore_env: RestoreEnv) -> None:
    _seed_branch(restore_env)
    detail_before = restore_env.client.get(f"{PREFIX}/runs/run-api-1")
    assert detail_before.status_code == 200, detail_before.text
    b0 = detail_before.json()["branches"][0]
    assert b0["lifecycle_state"] == "saved"
    assert b0["replay_eligible"] is True
    assert b0["permitted_actions"] == ["open_acp"]
    assert b0["restore_boundary"] == "history_only"
    serialized = json.dumps(detail_before.json())
    assert "cleanup_handle" not in serialized
    assert "raw transcript secret" not in serialized
    assert "permission_snapshot" not in serialized
    assert restore_env.runtime.calls == []

    resp = restore_env.client.post(
        f"{PREFIX}/runs/run-api-1/branches/branch-api-1/open-acp",
        json={
            "idempotency_key": "k-api-1",
            "expected_generation": 1,
            "expected_history_revision": 1,
        },
    )
    assert resp.status_code == 202, resp.text
    body = resp.json()
    assert body["status"] == "pending"
    assert body["poll_url"] == f"{PREFIX}/runs/run-api-1"
    assert body["restore_boundary"] == "history_only"
    assert body["generation"] == 2
    assert body["operation_id"]


def test_open_acp_404_indistinguishable_absent_and_cross_user(restore_env: RestoreEnv) -> None:
    _seed_branch(restore_env, run_id="run-other", branch_id="b-other", owner_id=9999, session_id="child-other")
    r_absent = restore_env.client.post(
        f"{PREFIX}/runs/missing-run/branches/missing-b/open-acp",
        json={"idempotency_key": "k1", "expected_generation": 0, "expected_history_revision": 0},
    )
    r_cross = restore_env.client.post(
        f"{PREFIX}/runs/run-other/branches/b-other/open-acp",
        json={"idempotency_key": "k1", "expected_generation": 1, "expected_history_revision": 1},
    )
    assert r_absent.status_code == 404
    assert r_cross.status_code == 404
    assert r_absent.json() == r_cross.json()


def test_open_acp_403_revoked_and_503_missing_rg_policy(restore_env: RestoreEnv) -> None:
    _seed_branch(restore_env)
    restore_env.revoked.add(TEST_USER_ID)
    r_revoked = restore_env.client.post(
        f"{PREFIX}/runs/run-api-1/branches/branch-api-1/open-acp",
        json={"idempotency_key": "k-revoked", "expected_generation": 1, "expected_history_revision": 1},
    )
    assert r_revoked.status_code == 403
    restore_env.revoked.clear()

    # Fail closed when required Resource Governor policy is missing (e.g., RG_POLICY_STORE=db with missing row).
    class _EmptyLoader:
        def get_policy(self, policy_id: str) -> dict[str, Any] | None:
            del policy_id
            return None

    restore_env.app.state.rg_policy_loader = _EmptyLoader()
    r_missing = restore_env.client.post(
        f"{PREFIX}/runs/run-api-1/branches/branch-api-1/open-acp",
        json={"idempotency_key": "k-no-policy", "expected_generation": 1, "expected_history_revision": 1},
    )
    assert r_missing.status_code == 503


@pytest.mark.parametrize(
    ("kwargs", "expected_code"),
    [
        ({"run_status": "running"}, "macro_run_not_terminal"),
        ({"strategy": "chat_native", "retained": False, "history_status": "none", "session_id": None}, "branch_not_retained"),
        ({"retained": True, "history_status": "none", "session_id": "legacy-s1"}, "branch_not_retained"),
        ({"activity_at": datetime.now(timezone.utc) - timedelta(days=60)}, "history_expired"),
        ({"raw_override": {"role": "assistant", "type": "tool_use", "content": "x"}}, "history_not_restorable"),
        ({"runtime_status": "stopping"}, "cleanup_pending"),
        ({"runtime_status": "unknown"}, "recovery_required"),
    ],
)
def test_open_acp_409_lifecycle_conflicts_and_disabled_actions(
    restore_env: RestoreEnv,
    kwargs: dict[str, Any],
    expected_code: str,
) -> None:
    _seed_branch(restore_env, **kwargs)
    detail = restore_env.client.get(f"{PREFIX}/runs/run-api-1")
    assert detail.status_code == 200
    assert detail.json()["branches"][0]["permitted_actions"] == []

    resp = restore_env.client.post(
        f"{PREFIX}/runs/run-api-1/branches/branch-api-1/open-acp",
        json={
            "idempotency_key": "k-conflict",
            "expected_generation": 1 if kwargs.get("session_id", "x") is not None else 0,
            "expected_history_revision": 1 if kwargs.get("session_id", "x") is not None else 0,
        },
    )
    assert resp.status_code == 409, resp.text
    assert resp.json()["detail"]["code"] == expected_code


def test_open_acp_429_and_503_runtime_unavailable(restore_env: RestoreEnv) -> None:
    _seed_branch(restore_env)
    # Missing linked service -> 503 runtime_unavailable.
    restore_env.app.dependency_overrides[try_get_acp_linked_session_service] = lambda: None
    r_unavail = restore_env.client.post(
        f"{PREFIX}/runs/run-api-1/branches/branch-api-1/open-acp",
        json={"idempotency_key": "k-unavail", "expected_generation": 1, "expected_history_revision": 1},
    )
    assert r_unavail.status_code == 503

    restore_env.app.dependency_overrides[try_get_acp_linked_session_service] = lambda: restore_env.linked_svc

    class _QuotaRejectJM:
        def create_job(self, **kwargs: Any) -> dict[str, Any]:
            raise ValueError("Quota exceeded")

        def get_job_or_archived_by_idempotency_key(self, **kwargs: Any) -> dict[str, Any] | None:
            return None

    restore_env.app.dependency_overrides[try_get_job_manager] = lambda: _QuotaRejectJM()
    r_quota = restore_env.client.post(
        f"{PREFIX}/runs/run-api-1/branches/branch-api-1/open-acp",
        json={"idempotency_key": "k-quota", "expected_generation": 1, "expected_history_revision": 1},
    )
    assert r_quota.status_code == 429


def test_prompt_operation_status_endpoint_contract(restore_env: RestoreEnv) -> None:
    _seed_branch(restore_env, runtime_status="stopped")
    branch = BranchRef(user_id=TEST_USER_ID, run_id="run-api-1", branch_id="branch-api-1")
    # Seed a completed reopen + prompt receipt directly in ACPLinkedStore.
    create_rcpt = restore_env.store.claim_operation(branch, 1, 1, "k-create", "reopen", "c" * 64)
    restore_env.store.record_runtime(create_rcpt.receipt_id, "child-api-1", "owner-api", 1)
    restore_env.store.set_cleanup_handle(create_rcpt.receipt_id, "secret-cleanup-handle")
    conn = restore_env.acp_db._get_conn()
    conn.execute(
        "UPDATE sessions SET status = 'active', linked_teardown_verified = 0, linked_generation = ? "
        "WHERE session_id = 'child-api-1'",
        (create_rcpt.generation,),
    )
    conn.commit()
    from tldw_Server_API.app.services.acp_linked_session_service import _prompt_storage_key

    storage_key = _prompt_storage_key("child-api-1", create_rcpt.generation, "caller-prompt-1")
    prompt_rcpt = restore_env.store.claim_operation(
        branch, create_rcpt.generation, 1, storage_key, "prompt", "d" * 64
    )
    restore_env.store.mark_completed(prompt_rcpt.receipt_id)

    # Missing generation query param -> 422.
    r_missing_gen = restore_env.client.get("/api/v1/acp/sessions/child-api-1/prompt-operations/caller-prompt-1")
    assert r_missing_gen.status_code == 422

    # Valid read -> 200 sanitized receipt.
    r_ok = restore_env.client.get(
        f"/api/v1/acp/sessions/child-api-1/prompt-operations/caller-prompt-1?generation={create_rcpt.generation}"
    )
    assert r_ok.status_code == 200, r_ok.text
    payload = r_ok.json()
    assert payload["operation_id"] == prompt_rcpt.receipt_id
    assert payload["state"] == "completed"
    assert payload["turn_id"] == prompt_rcpt.turn_id
    assert "cleanup_handle" not in json.dumps(payload)
    assert "input_fingerprint" not in json.dumps(payload)
    assert restore_env.runtime.calls == []

    # Stale generation -> 409 (never rebinds).
    r_stale = restore_env.client.get(
        "/api/v1/acp/sessions/child-api-1/prompt-operations/caller-prompt-1?generation=1"
    )
    assert r_stale.status_code == 409

    # Absent receipt -> 404.
    r_absent = restore_env.client.get(
        f"/api/v1/acp/sessions/child-api-1/prompt-operations/no-such-key?generation={create_rcpt.generation}"
    )
    assert r_absent.status_code == 404

    # Revoked permission -> 403.
    restore_env.revoked.add(TEST_USER_ID)
    r_revoked = restore_env.client.get(
        f"/api/v1/acp/sessions/child-api-1/prompt-operations/caller-prompt-1?generation={create_rcpt.generation}"
    )
    assert r_revoked.status_code == 403
