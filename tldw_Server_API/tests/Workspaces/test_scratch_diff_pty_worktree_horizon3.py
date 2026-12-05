"""Horizon 3 (H3.3) tests for Scratch Workspaces, Turn Diffs & Guarded Undo, Persistent PTY, and Git Worktrees."""
from __future__ import annotations

import asyncio
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints.workspaces import router as workspaces_router
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Orchestration_DB import OrchestrationDB
from tldw_Server_API.app.core.Workspaces.pty_terminal_manager import PTYSessionManager
from tldw_Server_API.app.core.Workspaces.scratch_workspace_service import ScratchWorkspaceService
from tldw_Server_API.app.core.Workspaces.subagent_worktree_service import (
    SubagentWorktreeService,
    WorktreeConflictError,
)
from tldw_Server_API.app.core.Workspaces.turn_diff_service import (
    TurnDiffConflictError,
    TurnDiffService,
)


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.email", "test@example.com")
    _git(repo_dir, "config", "user.name", "Test User")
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

    # Attach-later promotion binds scratch directory as canonical Workspace host_local primary root
    promoted = svc.promote_to_workspace(
        scratch_id=s1["scratch_id"],
        chacha_db=chacha_db,
        workspace_name="Alpha Promoted",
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


def test_turn_diff_feedback_and_sha256_guarded_undo(tmp_path: Path) -> None:
    orch_dir = tmp_path / "orch"
    orch_dir.mkdir()
    orch_db = OrchestrationDB(user_id=7, db_dir=str(orch_dir))
    root_dir = tmp_path / "project"
    root_dir.mkdir()
    target = root_dir / "app.py"
    target.write_text("x = 1\n", encoding="utf-8")

    svc = TurnDiffService(user_id=7, orchestration_db=orch_db)
    before = {"app.py": "x = 1\n"}

    # Simulate agent edit
    target.write_text("x = 2\ny = 3\n", encoding="utf-8")
    snap = svc.record_turn_diff(
        workspace_id="ws-1",
        attempt_id="att-1",
        root_path=root_dir,
        before_contents=before,
    )
    assert len(snap["files"]) == 1
    assert snap["files"][0]["path"] == "app.py"
    assert "+x = 2" in snap["files"][0]["patch"]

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
    target.write_text("x = 2\ny = 3\n", encoding="utf-8")
    undone = svc.guarded_undo(
        workspace_id="ws-1",
        attempt_id="att-1",
        expected_new_sha256_by_path={"app.py": snap["files"][0]["new_sha256"]},
    )
    assert undone["reverted_paths"] == ["app.py"]
    assert target.read_text(encoding="utf-8") == "x = 1\n"
    orch_db.close()


@pytest.mark.asyncio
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


def test_survivor_git_worktree_diff_guarded_apply_and_clean_discard(tmp_path: Path) -> None:
    orch_dir = tmp_path / "orch"
    orch_dir.mkdir()
    orch_db = OrchestrationDB(user_id=7, db_dir=str(orch_dir))
    repo_dir = tmp_path / "repo"
    base_commit = _init_git_repo(repo_dir)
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
    (wt_path / "README.md").write_text("initial\nsubagent edit\n", encoding="utf-8")
    (wt_path / "new_helper.py").write_text("def ok(): return True\n", encoding="utf-8")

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

    # Discard removes ONLY the subagent worktree & its branch, preserving unrelated branch
    discarded = svc.discard_worktree(worktree_id=wt["worktree_id"], repo_root=repo_dir)
    assert discarded["status"] == "discarded"
    assert not wt_path.exists()
    branches = _git(repo_dir, "branch", "--list")
    assert "keep-unrelated-branch" in branches
    assert wt["branch_name"] not in branches
    orch_db.close()


def test_workspace_file_endpoints_and_adr050_close_fence(tmp_path: Path) -> None:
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
