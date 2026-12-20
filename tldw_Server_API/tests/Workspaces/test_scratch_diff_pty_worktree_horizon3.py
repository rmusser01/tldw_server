"""Horizon 3 (H3.3) tests for Scratch Workspaces, Turn Diffs & Guarded Undo, Persistent PTY, and Git Worktrees."""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints.workspaces import router as workspaces_router
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Orchestration_DB import OrchestrationDB
from tldw_Server_API.app.core.Workspaces import pty_terminal_manager
from tldw_Server_API.app.core.Workspaces.pty_terminal_manager import (
    PTYQuotaExceededError,
    PTYSessionManager,
)
from tldw_Server_API.app.core.Workspaces.root_binding_service import (
    WorkspaceRootConfigurationError,
    WorkspaceRootValidationError,
)
from tldw_Server_API.app.core.Workspaces.scratch_workspace_service import ScratchWorkspaceService
from tldw_Server_API.app.core.Workspaces.subagent_worktree_service import (
    SubagentWorktreeService,
    WorktreeConflictError,
)
from tldw_Server_API.app.core.Workspaces.turn_diff_service import (
    TurnDiffConflictError,
    TurnDiffService,
)


def test_host_pty_manager_imports_and_refuses_spawn_without_posix_modules() -> None:
    script = """
import asyncio
import subprocess
import sys

sys.modules.update(dict.fromkeys(("fcntl", "pty", "termios")))
from tldw_Server_API.app.core.Workspaces.pty_terminal_manager import PTYSessionManager, host_pty_supported

assert not host_pty_supported()
try:
    PTYSessionManager().create_terminal(user_id=7, workspace_id="ws", cwd=".")
except NotImplementedError:
    pass
else:
    raise AssertionError("An unsupported host accepted a terminal spawn")
"""
    result = subprocess.run(  # nosec B603 - fixed local Python capability probe
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(repo_dir: Path, *, crlf: bool = False) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.email", "test@example.com")
    _git(repo_dir, "config", "user.name", "Test User")
    if crlf:
        # Keep CRLF in the Git blob even on POSIX, independently of user settings.
        _git(repo_dir, "config", "core.autocrlf", "false")
        (repo_dir / "README.md").write_bytes(b"initial\r\n")
    else:
        (repo_dir / "README.md").write_text("initial\n", encoding="utf-8")
    _git(repo_dir, "add", "README.md")
    _git(repo_dir, "commit", "-m", "init")
    return _git(repo_dir, "rev-parse", "HEAD")


def test_scratch_workspace_isolation_promotion_and_cleanup(tmp_path: Path) -> None:
    orch_dir = tmp_path / "orch"
    orch_dir.mkdir()
    orch_db = OrchestrationDB(user_id=7, db_dir=str(orch_dir))
    chacha_db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="test_client")
    svc = ScratchWorkspaceService(user_id=7, orchestration_db=orch_db, base_dir=tmp_path / "scratch_base")

    s1 = svc.get_or_create(session_key="session-alpha")
    s2 = svc.get_or_create(session_key="session-beta")
    assert s1["scratch_id"] != s2["scratch_id"]
    assert Path(s1["root_path"]) != Path(s2["root_path"])
    assert Path(s1["root_path"]).is_dir()
    assert Path(s2["root_path"]).is_dir()

    # Same session_key reuses active scratch
    assert svc.get_or_create(session_key="session-alpha")["scratch_id"] == s1["scratch_id"]

    # File in session 1 does not bleed into session 2
    (Path(s1["root_path"]) / "draft.txt").write_text("alpha only", encoding="utf-8")
    assert not (Path(s2["root_path"]) / "draft.txt").exists()

    # Attach-later promotion MUST route through root-binding policy (refuses unconfigured/disallowed roots)
    with pytest.raises((WorkspaceRootConfigurationError, WorkspaceRootValidationError)):
        svc.promote_to_workspace(
            scratch_id=s1["scratch_id"],
            chacha_db=chacha_db,
            workspace_name="Blocked Without Policy",
            allowed_roots=[tmp_path / "other_allowed_root"],
        )

    # When scratch base is within allowed roots, promotion binds canonical Workspace host_local primary root
    promoted = svc.promote_to_workspace(
        scratch_id=s1["scratch_id"],
        chacha_db=chacha_db,
        workspace_name="Alpha Promoted",
        allowed_roots=[tmp_path / "scratch_base"],
    )
    assert promoted["status"] == "promoted"
    root = chacha_db.workspace_store.get_workspace_primary_root(promoted["workspace_id"])
    assert root is not None
    assert root["absolute_root"] == s1["root_path"]
    assert (Path(root["absolute_root"]) / "draft.txt").read_text(encoding="utf-8") == "alpha only"

    # Explicit cleanup removes session 2 scratch
    cleaned = svc.cleanup_scratch(s2["scratch_id"])
    assert cleaned["deleted"] is True
    assert not Path(s2["root_path"]).exists()
    orch_db.close()
    chacha_db.close_connection()


@pytest.mark.parametrize("ending", ["\n", ""])
def test_turn_diff_feedback_and_sha256_guarded_undo(tmp_path: Path, ending: str) -> None:
    orch_dir = tmp_path / "orch"
    orch_dir.mkdir()
    orch_db = OrchestrationDB(user_id=7, db_dir=str(orch_dir))
    root_dir = tmp_path / "project"
    root_dir.mkdir()
    target = root_dir / "app.py"
    target.write_text("x = 1" + ending, encoding="utf-8")

    svc = TurnDiffService(user_id=7, orchestration_db=orch_db)
    before = {"app.py": "x = 1" + ending}

    # Simulate agent edit
    target.write_text("x = 2\ny = 3" + ending, encoding="utf-8")
    snap = svc.record_turn_diff(
        workspace_id="ws-1",
        attempt_id="att-1",
        root_path=root_dir,
        before_contents=before,
    )
    assert len(snap["files"]) == 1
    assert snap["files"][0]["path"] == "app.py"
    assert "+x = 2" in snap["files"][0]["patch"]
    assert snap["files"][0]["hunks"] == [
        {"index": 0, "old_start": 1, "old_count": 1, "new_start": 1, "new_count": 2}
    ]

    # Add anchored feedback
    fb = svc.add_feedback(
        workspace_id="ws-1",
        attempt_id="att-1",
        file_path="app.py",
        hunk_index=0,
        line_number=2,
        comment="Rename y to total",
    )
    assert fb["file_path"] == "app.py"
    fetched = svc.get_turn_diff(workspace_id="ws-1", attempt_id="att-1")
    assert fetched is not None
    assert len(fetched["feedback"]) == 1

    # Simulate intervening user edit -> guarded undo MUST refuse with file_modified_since_turn
    target.write_text("x = 2\ny = 999\n", encoding="utf-8")
    with pytest.raises(TurnDiffConflictError) as exc_info:
        svc.guarded_undo(workspace_id="ws-1", attempt_id="att-1")
    assert exc_info.value.code == "file_modified_since_turn"
    assert target.read_text(encoding="utf-8") == "x = 2\ny = 999\n"

    # Restore agent postimage -> guarded undo now succeeds and restores preimage!
    target.write_text("x = 2\ny = 3" + ending, encoding="utf-8")
    undone = svc.guarded_undo(
        workspace_id="ws-1",
        attempt_id="att-1",
        expected_new_sha256_by_path={"app.py": snap["files"][0]["new_sha256"]},
    )
    assert undone["reverted_paths"] == ["app.py"]
    assert target.read_text(encoding="utf-8") == "x = 1" + ending
    orch_db.close()


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "posix", reason="requires a real POSIX PTY")
async def test_persistent_pty_detach_replay_resize_and_authority_isolation(tmp_path: Path) -> None:
    mgr = PTYSessionManager()
    meta = mgr.create_terminal(
        user_id=7,
        workspace_id="ws-pty",
        cwd=tmp_path,
        authority_lane="user_cli",
        cols=100,
        rows=30,
        shell="/bin/sh",
    )
    term_id = meta["terminal_id"]
    try:
        # Agent-shell caller MUST NOT be able to write to user_cli terminal (W05)
        with pytest.raises(PermissionError, match="agent_cannot_write_user_cli"):
            mgr.write_input(
                terminal_id=term_id,
                user_id=7,
                data="echo bad\n",
                caller_lane="agent_shell",
            )

        # Subscribe, write command, detach observer, verify process keeps running, then reattach & replay!
        sub1, q1, _ = mgr.subscribe(terminal_id=term_id, user_id=7, from_seq=0)
        mgr.write_input(terminal_id=term_id, user_id=7, data="echo PTY_PERSIST_MARKER_1\n", caller_lane="user_cli")

        collected_1 = ""
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and "PTY_PERSIST_MARKER_1" not in collected_1:
            try:
                frame = await asyncio.wait_for(q1.get(), timeout=0.25)
                if frame.get("type") == "output":
                    collected_1 += frame.get("data", "")
            except asyncio.TimeoutError:
                pass
        assert "PTY_PERSIST_MARKER_1" in collected_1

        # Detach observer 1 (simulating WS disconnect / switching Zone 4 tab)
        mgr.unsubscribe(terminal_id=term_id, user_id=7, subscriber_id=sub1)

        # Resize and emit a second marker while zero observers are attached
        resized = mgr.resize(terminal_id=term_id, user_id=7, cols=132, rows=40)
        assert resized["cols"] == 132
        assert resized["rows"] == 40
        mgr.write_input(terminal_id=term_id, user_id=7, data="echo PTY_WHILE_DETACHED_2\n", caller_lane="user_cli")
        await asyncio.sleep(0.35)

        # Reattach from_seq=0 -> replays missed output including marker 2!
        sub2, q2, meta2 = mgr.subscribe(terminal_id=term_id, user_id=7, from_seq=0)
        assert meta2["running"] is True
        replayed = ""
        while not q2.empty():
            frame = q2.get_nowait()
            if frame.get("type") == "output":
                replayed += frame.get("data", "")
        assert "PTY_PERSIST_MARKER_1" in replayed
        assert "PTY_WHILE_DETACHED_2" in replayed
        mgr.unsubscribe(terminal_id=term_id, user_id=7, subscriber_id=sub2)
    finally:
        closed = mgr.close_terminal(terminal_id=term_id, user_id=7)
        assert closed["closed"] is True
        assert closed["cleanup_complete"] is True


@pytest.mark.parametrize("crlf", [False, True], ids=["native", "crlf"])
def test_survivor_git_worktree_diff_guarded_apply_and_clean_discard(tmp_path: Path, crlf: bool) -> None:
    orch_dir = tmp_path / "orch"
    orch_dir.mkdir()
    orch_db = OrchestrationDB(user_id=7, db_dir=str(orch_dir))
    repo_dir = tmp_path / "repo"
    base_commit = _init_git_repo(repo_dir, crlf=crlf)
    # Create an unrelated branch that MUST NOT be harmed by worktree discard
    _git(repo_dir, "branch", "keep-unrelated-branch")

    svc = SubagentWorktreeService(user_id=7, orchestration_db=orch_db)
    wt = svc.create_worktree(
        workspace_id="ws-git",
        repo_root=repo_dir,
        parent_session_id="parent-1",
        child_session_id="child-1",
        worktree_base_dir=tmp_path / "worktrees",
    )
    wt_path = Path(wt["worktree_path"])
    assert wt_path.is_dir()

    # Subagent edits a file inside its worktree
    newline = "\r\n" if crlf else None
    (wt_path / "README.md").write_text("initial\nsubagent edit\n", encoding="utf-8", newline=newline)
    (wt_path / "new_helper.py").write_text("def ok(): return True\n", encoding="utf-8", newline=newline)

    diff_preview = svc.diff_worktree(wt["worktree_id"])
    assert diff_preview["has_changes"] is True
    assert "+subagent edit" in diff_preview["patch"]

    # Dirty primary tree MUST refuse apply
    (repo_dir / "README.md").write_text("dirty local change\n", encoding="utf-8")
    with pytest.raises(WorktreeConflictError) as dirty_exc:
        svc.apply_worktree(worktree_id=wt["worktree_id"], repo_root=repo_dir)
    assert dirty_exc.value.code == "dirty_workspace"

    # Clean primary tree but wrong expected base commit MUST refuse apply
    _git(repo_dir, "checkout", "--", "README.md")
    with pytest.raises(WorktreeConflictError) as base_exc:
        svc.apply_worktree(
            worktree_id=wt["worktree_id"],
            repo_root=repo_dir,
            expected_base_commit="0" * 40,
        )
    assert base_exc.value.code == "base_commit_changed"

    # Matching clean base commit applies cleanly (including new untracked file)
    applied = svc.apply_worktree(
        worktree_id=wt["worktree_id"],
        repo_root=repo_dir,
        expected_base_commit=base_commit,
    )
    assert applied["status"] == "applied"
    assert "subagent edit" in (repo_dir / "README.md").read_text(encoding="utf-8")
    assert (repo_dir / "new_helper.py").exists()
    if crlf:
        for name in ("README.md", "new_helper.py"):
            if (repo_dir / name).read_bytes() != (wt_path / name).read_bytes():
                pytest.fail(f"Worktree apply changed line endings in {name}")

    # Discard removes ONLY the subagent worktree & its branch, preserving unrelated branch
    discarded = svc.discard_worktree(worktree_id=wt["worktree_id"], repo_root=repo_dir)
    assert discarded["status"] == "discarded"
    assert not wt_path.exists()
    branches = _git(repo_dir, "branch", "--list")
    assert "keep-unrelated-branch" in branches
    assert wt["branch_name"] not in branches
    orch_db.close()


def test_workspace_file_endpoints_and_adr050_close_fence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WORKSPACE_PTY_ENABLED", "1")
    chacha_db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="test_client")
    root_dir = tmp_path / "proj"
    root_dir.mkdir()
    (root_dir / "notes.md").write_text("hello horizon3 needle\n", encoding="utf-8")

    ws = chacha_db.workspace_store.upsert_workspace("ws-close-test", "Close Fence Workspace")
    chacha_db.workspace_store.upsert_workspace_primary_root(
        ws["id"],
        {
            "root_id": "root-1",
            "backend": "host_local",
            "absolute_root": str(root_dir),
            "display_name": "proj",
            "root_state": "ready",
        },
    )

    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(workspaces_router, prefix="/api/v1/workspaces")
    fake_user = SimpleNamespace(id=7, id_int=7, username="tester", roles=["admin"], is_admin=True)
    app.dependency_overrides[get_request_user] = lambda: fake_user
    app.dependency_overrides[get_chacha_db_for_user] = lambda: chacha_db

    client = TestClient(app)

    # Read & search confined files
    r_read = client.get(f"/api/v1/workspaces/{ws['id']}/files/read", params={"path": "notes.md"})
    assert r_read.status_code == 200
    assert "horizon3 needle" in r_read.json()["content"]

    r_escape = client.get(f"/api/v1/workspaces/{ws['id']}/files/read", params={"path": "../chacha.db"})
    assert r_escape.status_code == 403

    r_search = client.get(f"/api/v1/workspaces/{ws['id']}/files/search", params={"q": "needle"})
    assert r_search.status_code == 200
    assert r_search.json()["matches"][0]["path"] == "notes.md"

    # Close workspace (ADR-050 admission fence) -> mutating terminal spawn rejected with 409 workspace_closing
    chacha_db.workspace_store._begin_native_workspace_delete(ws["id"], expected_version=None, hard=False)
    r_term = client.post(
        f"/api/v1/workspaces/{ws['id']}/terminals",
        json={"authority_lane": "user_cli"},
    )
    assert r_term.status_code == 409
    assert r_term.json()["detail"]["code"] == "workspace_closing"
    chacha_db.close_connection()


def test_workspace_pty_security_gates_and_unsupported_platform(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.AuthNZ import settings as auth_settings

    monkeypatch.setattr(pty_terminal_manager, "pty", None)
    chacha_db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="test_client")
    root_dir = tmp_path / "proj"
    root_dir.mkdir()
    ws = chacha_db.workspace_store.upsert_workspace("ws-pty-sec", "PTY Security")
    chacha_db.workspace_store.upsert_workspace_primary_root(
        ws["id"],
        {
            "root_id": "root-1",
            "backend": "host_local",
            "absolute_root": str(root_dir),
            "display_name": "proj",
            "root_state": "ready",
        },
    )

    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(workspaces_router, prefix="/api/v1/workspaces")
    current_user_box = [SimpleNamespace(id=7, id_int=7, username="admin", roles=["admin"], is_admin=True)]
    app.dependency_overrides[get_request_user] = lambda: current_user_box[0]
    app.dependency_overrides[get_chacha_db_for_user] = lambda: chacha_db
    client = TestClient(app)

    # 1) Server opt-in default OFF -> rejected with 403 workspace_pty_disabled even for admin
    monkeypatch.delenv("WORKSPACE_PTY_ENABLED", raising=False)
    monkeypatch.delenv("TLDW_WORKSPACE_PTY_ENABLED", raising=False)
    r_disabled = client.post(f"/api/v1/workspaces/{ws['id']}/terminals", json={"authority_lane": "user_cli"})
    assert r_disabled.status_code == 403
    assert r_disabled.json()["detail"]["code"] == "workspace_pty_disabled"

    # 2) Enabled, multi-user mode, non-admin caller -> rejected with 403 workspace_pty_admin_required
    monkeypatch.setenv("WORKSPACE_PTY_ENABLED", "1")
    monkeypatch.setattr(auth_settings, "is_single_user_mode", lambda: False)
    current_user_box[0] = SimpleNamespace(id=8, id_int=8, username="regular", roles=["user"], is_admin=False)

    r_non_admin_list = client.get(f"/api/v1/workspaces/{ws['id']}/terminals")
    assert r_non_admin_list.status_code == 403
    assert r_non_admin_list.json()["detail"]["code"] == "workspace_pty_admin_required"

    r_non_admin_create = client.post(f"/api/v1/workspaces/{ws['id']}/terminals", json={"authority_lane": "user_cli"})
    assert r_non_admin_create.status_code == 403
    assert r_non_admin_create.json()["detail"]["code"] == "workspace_pty_admin_required"

    r_non_admin_close = client.delete(f"/api/v1/workspaces/{ws['id']}/terminals/pty_any")
    assert r_non_admin_close.status_code == 403
    assert r_non_admin_close.json()["detail"]["code"] == "workspace_pty_admin_required"

    current_user_box[0] = SimpleNamespace(id=7, id_int=7, username="admin", roles=["admin"], is_admin=True)
    rootless = chacha_db.workspace_store.upsert_workspace("ws-no-root", "Workspace without root")
    no_root = client.post(f"/api/v1/workspaces/{rootless['id']}/terminals", json={})
    assert no_root.status_code == 409
    assert no_root.json()["detail"]["code"] == "workspace_no_root"

    url = f"/api/v1/workspaces/{ws['id']}/terminals"
    for response in (client.get(url), client.post(url, json={}), client.delete(f"{url}/pty_any")):
        assert response.status_code == 501
        assert response.json()["detail"]["code"] == "workspace_pty_unsupported_platform"
    chacha_db.close_connection()


@pytest.mark.asyncio
async def test_workspace_pty_checks_authenticated_claims_even_in_single_user_mode(monkeypatch):
    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.endpoints import workspaces
    from tldw_Server_API.app.core.AuthNZ import settings, websocket_principal
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_single_user_instance

    monkeypatch.setenv("WORKSPACE_PTY_ENABLED", "1")
    monkeypatch.setattr(settings, "is_single_user_mode", lambda: True)
    monkeypatch.setattr(pty_terminal_manager, "pty", None)
    workspaces._require_workspace_pty_access(get_single_user_instance())
    regular = SimpleNamespace(id=7, user_id=7, roles=["user"], is_admin=False)
    with pytest.raises(HTTPException) as denied:
        workspaces._require_workspace_pty_access(regular)
    assert denied.value.status_code == 403

    monkeypatch.setattr(websocket_principal, "resolve_ws_principal", AsyncMock(return_value=regular))
    websocket = SimpleNamespace(close=AsyncMock())
    await workspaces.stream_workspace_terminal(websocket, "ws", "pty_any", from_seq=0)
    websocket.close.assert_awaited_once_with(code=4403)


@pytest.mark.asyncio
async def test_unsupported_platform_refuses_workspace_terminal_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.api.v1.endpoints.workspaces import stream_workspace_terminal
    from tldw_Server_API.app.core.AuthNZ import websocket_principal

    monkeypatch.setenv("WORKSPACE_PTY_ENABLED", "1")
    monkeypatch.setattr(pty_terminal_manager, "pty", None)
    resolve = AsyncMock(return_value=SimpleNamespace(user_id=7, is_admin=True))
    monkeypatch.setattr(websocket_principal, "resolve_ws_principal", resolve)
    websocket = SimpleNamespace(close=AsyncMock())

    await stream_workspace_terminal(websocket, "ws", "pty_any", from_seq=0)

    resolve.assert_awaited_once_with(websocket, required_scope="write")
    websocket.close.assert_awaited_once_with(code=1008, reason="workspace_pty_unsupported_platform")


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "posix", reason="requires a real POSIX PTY")
async def test_workspace_pty_minimal_env_strips_server_secrets_and_enforces_quota(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("JWT_SECRET_KEY", "SUPER_SECRET_JWT_VALUE_123")
    monkeypatch.setenv("DATABASE_URL", "postgresql://secret:pass@db/prod")
    monkeypatch.setenv("SINGLE_USER_API_KEY", "SUPER_SECRET_API_KEY_456")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-openai-789")

    mgr = PTYSessionManager(max_sessions_per_user=1, max_total_sessions=2)
    t1 = mgr.create_terminal(
        user_id=7,
        workspace_id="ws-env",
        cwd=tmp_path,
        authority_lane="user_cli",
        shell="/bin/sh",
    )
    t2_id: str | None = None
    try:
        # Per-user quota cap (max_sessions_per_user=1) rejects 2nd terminal for same user
        with pytest.raises(PTYQuotaExceededError) as user_quota_exc:
            mgr.create_terminal(
                user_id=7,
                workspace_id="ws-env",
                cwd=tmp_path,
                authority_lane="user_cli",
                shell="/bin/sh",
            )
        assert user_quota_exc.value.code == "pty_user_quota_exceeded"

        # Different user consumes global slot 2; 3rd user hits global quota cap (max_total_sessions=2)
        t2 = mgr.create_terminal(
            user_id=8,
            workspace_id="ws-env",
            cwd=tmp_path,
            authority_lane="user_cli",
            shell="/bin/sh",
        )
        t2_id = t2["terminal_id"]
        with pytest.raises(PTYQuotaExceededError) as global_quota_exc:
            mgr.create_terminal(
                user_id=9,
                workspace_id="ws-env",
                cwd=tmp_path,
                authority_lane="user_cli",
                shell="/bin/sh",
            )
        assert global_quota_exc.value.code == "pty_global_quota_exceeded"

        # Inspect spawned shell environment -> server secrets MUST NOT leak!
        sub, q, _ = mgr.subscribe(terminal_id=t1["terminal_id"], user_id=7, workspace_id="ws-env", from_seq=0)
        mgr.write_input(
            terminal_id=t1["terminal_id"],
            user_id=7,
            workspace_id="ws-env",
            data="env; echo ENV_DUMP_DONE\n",
            caller_lane="user_cli",
        )
        output = ""
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and "ENV_DUMP_DONE" not in output:
            try:
                frame = await asyncio.wait_for(q.get(), timeout=0.25)
                if frame.get("type") == "output":
                    output += frame.get("data", "")
            except asyncio.TimeoutError:
                pass
        mgr.unsubscribe(terminal_id=t1["terminal_id"], user_id=7, workspace_id="ws-env", subscriber_id=sub)

        assert "ENV_DUMP_DONE" in output
        assert "SUPER_SECRET_JWT_VALUE_123" not in output
        assert "postgresql://secret:pass@db/prod" not in output
        assert "SUPER_SECRET_API_KEY_456" not in output
        assert "sk-secret-openai-789" not in output
    finally:
        mgr.close_terminal(terminal_id=t1["terminal_id"], user_id=7, workspace_id="ws-env")
        if t2_id is not None:
            mgr.close_terminal(terminal_id=t2_id, user_id=8, workspace_id="ws-env")


def test_cross_workspace_idor_rejected_for_worktrees_and_terminals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.api.v1.endpoints import workspaces as ws_endpoints

    monkeypatch.setenv("WORKSPACE_PTY_ENABLED", "1")
    chacha_db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="test_client")
    orch_dir = tmp_path / "orch"
    orch_dir.mkdir()
    orch_db = OrchestrationDB(user_id=7, db_dir=str(orch_dir))

    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    _init_git_repo(repo_a)
    _init_git_repo(repo_b)

    ws_a = chacha_db.workspace_store.upsert_workspace("ws-idor-a", "Workspace A")
    ws_b = chacha_db.workspace_store.upsert_workspace("ws-idor-b", "Workspace B")
    for ws_obj, repo in ((ws_a, repo_a), (ws_b, repo_b)):
        chacha_db.workspace_store.upsert_workspace_primary_root(
            ws_obj["id"],
            {
                "root_id": f"root-{ws_obj['id']}",
                "backend": "host_local",
                "absolute_root": str(repo),
                "display_name": repo.name,
                "root_state": "ready",
            },
        )

    wt_svc = SubagentWorktreeService(user_id=7, orchestration_db=orch_db)
    wt_a = wt_svc.create_worktree(
        workspace_id=ws_a["id"],
        repo_root=repo_a,
        parent_session_id="parent-a",
        child_session_id="child-a",
        worktree_base_dir=tmp_path / "worktrees",
    )

    isolated_pty_mgr = PTYSessionManager()
    monkeypatch.setattr(ws_endpoints, "_PTY_MANAGER", isolated_pty_mgr)

    def database_for_user(user_id: int) -> OrchestrationDB:
        assert user_id == 7
        return orch_db

    monkeypatch.setattr(OrchestrationDB, "for_user", staticmethod(database_for_user))

    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(workspaces_router, prefix="/api/v1/workspaces")
    fake_admin = SimpleNamespace(id=7, id_int=7, username="admin", roles=["admin"], is_admin=True)
    app.dependency_overrides[get_request_user] = lambda: fake_admin
    app.dependency_overrides[get_chacha_db_for_user] = lambda: chacha_db
    client = TestClient(app)

    term_a = None
    try:
        # Cross-workspace worktree IDOR attempts from Workspace B against Workspace A's worktree MUST return 404
        r_diff = client.get(f"/api/v1/workspaces/{ws_b['id']}/worktrees/{wt_a['worktree_id']}/diff")
        assert r_diff.status_code == 404
        assert "not found" in str(r_diff.json()["detail"]).lower()

        r_apply = client.post(f"/api/v1/workspaces/{ws_b['id']}/worktrees/{wt_a['worktree_id']}/apply", json={})
        assert r_apply.status_code == 404
        assert "not found" in str(r_apply.json()["detail"]).lower()

        r_discard = client.post(f"/api/v1/workspaces/{ws_b['id']}/worktrees/{wt_a['worktree_id']}/discard")
        assert r_discard.status_code == 404
        assert "not found" in str(r_discard.json()["detail"]).lower()
        assert Path(wt_a["worktree_path"]).is_dir()

        if os.name != "posix":
            unsupported = client.delete(f"/api/v1/workspaces/{ws_b['id']}/terminals/pty_any")
            assert unsupported.status_code == 501
            assert unsupported.json()["detail"]["code"] == "workspace_pty_unsupported_platform"
            return

        term_a = isolated_pty_mgr.create_terminal(
            user_id=7,
            workspace_id=ws_a["id"],
            cwd=repo_a,
            authority_lane="user_cli",
            shell="/bin/sh",
        )
        # Cross-workspace terminal IDOR attempt from Workspace B against Workspace A's terminal MUST return 404
        r_close = client.delete(f"/api/v1/workspaces/{ws_b['id']}/terminals/{term_a['terminal_id']}")
        assert r_close.status_code == 404
        assert "not found" in str(r_close.json()["detail"]).lower()
        assert len(isolated_pty_mgr.list_terminals(user_id=7, workspace_id=ws_a["id"])) == 1
    finally:
        if term_a is not None:
            isolated_pty_mgr.close_terminal(terminal_id=term_a["terminal_id"], user_id=7, workspace_id=ws_a["id"])
        wt_svc.discard_worktree(worktree_id=wt_a["worktree_id"], repo_root=repo_a, workspace_id=ws_a["id"])
        orch_db.close()
        chacha_db.close_connection()
