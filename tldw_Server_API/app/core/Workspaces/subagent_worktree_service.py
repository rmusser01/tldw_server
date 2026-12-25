"""Survivor-retaining Git worktree isolation and recovery for subagents (W08)."""
from __future__ import annotations

import shutil
import subprocess  # nosec B404 - fixed git argv calls, zero shell=True
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.DB_Management.Orchestration_DB import OrchestrationDB


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run_git(
    cwd: Path, args: list[str], *, check: bool = True, input_bytes: bytes | None = None
) -> subprocess.CompletedProcess[bytes]:
    """Keep patches byte-exact. Text-mode subprocess pipes translate CRLF on read and write."""
    return subprocess.run(  # nosec B603 B607 - fixed git executable + explicit argv list
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        input=input_bytes,
        check=check,
        timeout=30,
    )


class WorktreeConflictError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class SubagentWorktreeService:
    """Manages isolated Git worktrees for subagent runs with survivor retention, guarded apply, and clean discard."""

    def __init__(self, *, user_id: int, orchestration_db: OrchestrationDB | None = None) -> None:
        self._user_id = int(user_id)
        self._db = orchestration_db or OrchestrationDB.for_user(self._user_id)

    def create_worktree(
        self,
        *,
        workspace_id: str,
        repo_root: str | Path,
        parent_session_id: str,
        child_session_id: str,
        worktree_base_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        repo = Path(repo_root).resolve(strict=True)
        head_proc = _run_git(repo, ["rev-parse", "HEAD"], check=False)
        if head_proc.returncode != 0:
            raise WorktreeConflictError("not_a_git_repo", f"Path '{repo}' is not a valid git repository with commits")
        base_commit = head_proc.stdout.decode("ascii").strip()

        wt_id = f"wt_{uuid.uuid4().hex[:12]}"
        branch_name = f"tldw-subagent/{wt_id}"
        base_container = Path(worktree_base_dir).resolve() if worktree_base_dir else (repo.parent / f".tldw-worktrees-{repo.name}").resolve()
        base_container.mkdir(parents=True, exist_ok=True)
        wt_path = (base_container / wt_id).resolve()

        self._db._ensure_schema()
        conn = self._db._get_conn()
        now = _now_iso()

        add_proc = _run_git(repo, ["worktree", "add", "-b", branch_name, str(wt_path), base_commit], check=False)
        if add_proc.returncode != 0:
            err_msg = (add_proc.stderr or add_proc.stdout or b"git worktree add failed").decode(errors="replace").strip()
            conn.execute(
                """
                INSERT INTO subagent_worktrees (
                    worktree_id, user_id, workspace_id, parent_session_id, child_session_id,
                    branch_name, worktree_path, base_commit, status, error, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'failed_setup', ?, ?, ?)
                """,
                (wt_id, self._user_id, workspace_id, parent_session_id, child_session_id, branch_name, str(wt_path), base_commit, err_msg, now, now),
            )
            conn.commit()
            raise WorktreeConflictError("worktree_setup_failed", err_msg)

        conn.execute(
            """
            INSERT INTO subagent_worktrees (
                worktree_id, user_id, workspace_id, parent_session_id, child_session_id,
                branch_name, worktree_path, base_commit, status, error, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', NULL, ?, ?)
            """,
            (wt_id, self._user_id, workspace_id, parent_session_id, child_session_id, branch_name, str(wt_path), base_commit, now, now),
        )
        conn.commit()
        return self.get_worktree(wt_id) or {}

    def get_worktree(self, worktree_id: str, *, workspace_id: str | None = None) -> dict[str, Any] | None:
        self._db._ensure_schema()
        conn = self._db._get_conn()
        if workspace_id is not None:
            row = conn.execute(
                "SELECT * FROM subagent_worktrees WHERE worktree_id = ? AND user_id = ? AND workspace_id = ?",
                (str(worktree_id), self._user_id, str(workspace_id)),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM subagent_worktrees WHERE worktree_id = ? AND user_id = ?",
                (str(worktree_id), self._user_id),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_worktrees(self, *, workspace_id: str | None = None, parent_session_id: str | None = None) -> list[dict[str, Any]]:
        self._db._ensure_schema()
        conn = self._db._get_conn()
        if workspace_id is not None and parent_session_id is not None:
            rows = conn.execute(
                "SELECT * FROM subagent_worktrees WHERE user_id = ? AND workspace_id = ? AND parent_session_id = ? ORDER BY created_at DESC",
                (self._user_id, workspace_id, parent_session_id),
            ).fetchall()
        elif workspace_id is not None:
            rows = conn.execute(
                "SELECT * FROM subagent_worktrees WHERE user_id = ? AND workspace_id = ? ORDER BY created_at DESC",
                (self._user_id, workspace_id),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM subagent_worktrees WHERE user_id = ? ORDER BY created_at DESC",
                (self._user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def diff_worktree(self, worktree_id: str, *, workspace_id: str | None = None) -> dict[str, Any]:
        wt = self.get_worktree(worktree_id, workspace_id=workspace_id)
        if wt is None:
            raise KeyError(f"Worktree '{worktree_id}' not found")
        wt_path = Path(wt["worktree_path"])
        if not wt_path.exists():
            return {**wt, "status_lines": [], "patch": "", "has_changes": False}
        # Include untracked files safely in preview via status + diff against base_commit
        status_proc = _run_git(wt_path, ["status", "--porcelain"], check=False)
        diff_proc = _run_git(wt_path, ["diff", wt["base_commit"]], check=False)
        status_lines = [line for line in status_proc.stdout.decode(errors="replace").splitlines() if line.strip()]
        patch = diff_proc.stdout.decode(errors="replace")
        return {
            **wt,
            "status_lines": status_lines,
            "patch": patch,
            "has_changes": bool(status_lines or patch.strip()),
        }

    def apply_worktree(
        self,
        *,
        worktree_id: str,
        repo_root: str | Path,
        workspace_id: str | None = None,
        expected_base_commit: str | None = None,
    ) -> dict[str, Any]:
        """Apply surviving worktree changes onto primary repo ONLY when clean and on expected base commit."""
        wt = self.get_worktree(worktree_id, workspace_id=workspace_id)
        if wt is None:
            raise KeyError(f"Worktree '{worktree_id}' not found")
        repo = Path(repo_root).resolve(strict=True)
        wt_path = Path(wt["worktree_path"]).resolve()
        if not wt_path.exists():
            raise WorktreeConflictError("worktree_missing", "Worktree directory no longer exists")

        # Guard 1: primary repo must have clean working tree
        primary_status = _run_git(repo, ["status", "--porcelain"], check=False)
        if primary_status.stdout.strip():
            raise WorktreeConflictError(
                "dirty_workspace",
                "Primary workspace has uncommitted changes; commit or stash before applying worktree",
            )

        # Guard 2: primary HEAD must ALWAYS match the persisted worktree base_commit;
        # an optional caller-supplied expected_base_commit can tighten (never override) the check.
        head_now = _run_git(repo, ["rev-parse", "HEAD"], check=True).stdout.decode("ascii").strip()
        recorded_base = str(wt.get("base_commit") or "").strip()
        if recorded_base and head_now != recorded_base:
            raise WorktreeConflictError(
                "base_commit_changed",
                f"Primary HEAD ({head_now[:8]}) moved since worktree base ({recorded_base[:8]})",
            )
        if expected_base_commit and str(expected_base_commit).strip() != (recorded_base or head_now):
            raise WorktreeConflictError(
                "base_commit_changed",
                f"Caller expected base ({str(expected_base_commit).strip()[:8]}) does not match worktree base ({(recorded_base or head_now)[:8]})",
            )

        # Stage all changes in worktree (including untracked) to produce a complete diff against base_commit
        _run_git(wt_path, ["add", "-A"], check=True)
        patch = _run_git(wt_path, ["diff", "--cached", wt["base_commit"]], check=True).stdout
        if patch.strip():
            apply_proc = _run_git(repo, ["apply", "--3way", "-"], input_bytes=patch, check=False)
            if apply_proc.returncode != 0:
                raise WorktreeConflictError(
                    "apply_failed",
                    (apply_proc.stderr or apply_proc.stdout or b"git apply failed").decode(errors="replace").strip(),
                )

        conn = self._db._get_conn()
        conn.execute(
            "UPDATE subagent_worktrees SET status = 'applied', updated_at = ? WHERE worktree_id = ? AND user_id = ?",
            (_now_iso(), worktree_id, self._user_id),
        )
        conn.commit()
        return {"worktree_id": worktree_id, "status": "applied", "patch_bytes": len(patch)}

    def discard_worktree(
        self,
        *,
        worktree_id: str,
        repo_root: str | Path,
        workspace_id: str | None = None,
    ) -> dict[str, Any]:
        """Remove ONLY this worktree and its dedicated tldw-subagent branch, never touching unrelated branches."""
        wt = self.get_worktree(worktree_id, workspace_id=workspace_id)
        if wt is None:
            raise KeyError(f"Worktree '{worktree_id}' not found")
        repo = Path(repo_root).resolve(strict=True)
        wt_path = Path(wt["worktree_path"])
        if wt_path.exists():
            _run_git(repo, ["worktree", "remove", "--force", str(wt_path)], check=False)
            if wt_path.exists():
                shutil.rmtree(wt_path, ignore_errors=True)
        branch = str(wt.get("branch_name") or "")
        if branch.startswith("tldw-subagent/"):
            _run_git(repo, ["branch", "-D", branch], check=False)
        conn = self._db._get_conn()
        conn.execute(
            "UPDATE subagent_worktrees SET status = 'discarded', updated_at = ? WHERE worktree_id = ? AND user_id = ?",
            (_now_iso(), worktree_id, self._user_id),
        )
        conn.commit()
        return {"worktree_id": worktree_id, "status": "discarded"}
