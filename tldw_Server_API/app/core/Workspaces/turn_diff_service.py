"""Per-turn diff snapshots, anchored hunk/line feedback, and sha256-guarded Undo (W07)."""
from __future__ import annotations

import difflib
import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.DB_Management.Orchestration_DB import OrchestrationDB
from tldw_Server_API.app.core.MCP_unified.modules.implementations.filesystem_diff import (
    FilesystemPatchError,
    parse_unified_diff,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_text(text: str | None) -> str | None:
    if text is None:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class TurnDiffConflictError(RuntimeError):
    """Raised when guarded undo detects intervening user edits on disk."""

    def __init__(self, path: str, expected_sha256: str | None, actual_sha256: str | None) -> None:
        super().__init__(f"File '{path}' was modified since the turn completed")
        self.code = "file_modified_since_turn"
        self.path = path
        self.expected_sha256 = expected_sha256
        self.actual_sha256 = actual_sha256


class TurnDiffService:
    """Persists per-attempt unified diffs, anchored feedback, and preimage-guarded undo."""

    def __init__(self, *, user_id: int, orchestration_db: OrchestrationDB | None = None) -> None:
        self._user_id = int(user_id)
        self._db = orchestration_db or OrchestrationDB.for_user(self._user_id)

    @staticmethod
    def _resolve_confined_path(root_dir: Path, rel_path: str) -> Path:
        root_resolved = root_dir.resolve()
        candidate = (root_resolved / rel_path).resolve()
        if not candidate.is_relative_to(root_resolved):
            raise ValueError(f"Path '{rel_path}' escapes workspace root")
        return candidate

    def record_turn_diff(
        self,
        *,
        workspace_id: str,
        attempt_id: str,
        root_path: str | Path,
        before_contents: dict[str, str | None],
    ) -> dict[str, Any]:
        """Compare pre-turn contents against live files under root_path and persist diff snapshot."""
        root_dir = Path(root_path).resolve()
        files_payload: list[dict[str, Any]] = []
        for rel_path, old_text in sorted(before_contents.items()):
            target = self._resolve_confined_path(root_dir, rel_path)
            new_text = target.read_text(encoding="utf-8") if target.exists() and target.is_file() else None
            if old_text == new_text:
                continue
            old_lines = (old_text or "").splitlines(keepends=True)
            new_lines = (new_text or "").splitlines(keepends=True)
            diff_lines = difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{rel_path}", tofile=f"b/{rel_path}")
            # Keep adjacent removed/added lines distinct when either side ends without a newline.
            patch_text = "".join(
                line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
                for line in diff_lines
            )
            parsed_hunks: list[dict[str, Any]] = []
            if patch_text.strip():
                try:
                    parsed_files = parse_unified_diff(patch_text, max_files=1, max_hunks=200, max_bytes=1_000_000)
                    for pf in parsed_files:
                        for h_idx, hunk in enumerate(pf.hunks):
                            parsed_hunks.append(
                                {
                                    "index": h_idx,
                                    "old_start": hunk.old_start,
                                    "old_count": hunk.old_count,
                                    "new_start": hunk.new_start,
                                    "new_count": hunk.new_count,
                                }
                            )
                except FilesystemPatchError:
                    # Oversized or unsupported diffs still retain the patch and guarded undo.
                    parsed_hunks = []
            files_payload.append(
                {
                    "path": rel_path,
                    "old_sha256": _sha256_text(old_text),
                    "new_sha256": _sha256_text(new_text),
                    "old_content": old_text,
                    "new_content": new_text,
                    "patch": patch_text,
                    "hunks": parsed_hunks,
                    "reverted": False,
                }
            )

        self._db._ensure_schema()
        conn = self._db._get_conn()
        snap_id = f"diff_{uuid.uuid4().hex[:16]}"
        now = _now_iso()
        conn.execute(
            """
            INSERT INTO turn_diff_snapshots (id, user_id, workspace_id, attempt_id, root_path, files_json, reverted, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 0, ?)
            ON CONFLICT(user_id, workspace_id, attempt_id) DO UPDATE SET
                root_path = excluded.root_path,
                files_json = excluded.files_json,
                reverted = 0
            """,
            (snap_id, self._user_id, workspace_id, attempt_id, str(root_dir), json.dumps(files_payload), now),
        )
        conn.commit()
        return self.get_turn_diff(workspace_id=workspace_id, attempt_id=attempt_id) or {}

    def get_turn_diff(self, *, workspace_id: str, attempt_id: str) -> dict[str, Any] | None:
        self._db._ensure_schema()
        conn = self._db._get_conn()
        row = conn.execute(
            "SELECT * FROM turn_diff_snapshots WHERE user_id = ? AND workspace_id = ? AND attempt_id = ?",
            (self._user_id, workspace_id, attempt_id),
        ).fetchone()
        if row is None:
            return None
        files = json.loads(row["files_json"] or "[]")
        feedback_rows = conn.execute(
            "SELECT * FROM turn_diff_feedback WHERE user_id = ? AND workspace_id = ? AND attempt_id = ? ORDER BY created_at ASC",
            (self._user_id, workspace_id, attempt_id),
        ).fetchall()
        return {
            "id": row["id"],
            "workspace_id": row["workspace_id"],
            "attempt_id": row["attempt_id"],
            "root_path": row["root_path"],
            "reverted": bool(row["reverted"]),
            "created_at": row["created_at"],
            "files": [
                {
                    "path": f["path"],
                    "old_sha256": f["old_sha256"],
                    "new_sha256": f["new_sha256"],
                    "patch": f["patch"],
                    "hunks": f.get("hunks", []),
                    "reverted": bool(f.get("reverted", False)),
                }
                for f in files
            ],
            "feedback": [dict(r) for r in feedback_rows],
        }

    def add_feedback(
        self,
        *,
        workspace_id: str,
        attempt_id: str,
        file_path: str,
        hunk_index: int = 0,
        line_number: int | None = None,
        comment: str,
    ) -> dict[str, Any]:
        cleaned = str(comment or "").strip()
        if not cleaned:
            raise ValueError("Feedback comment is required")
        self._db._ensure_schema()
        conn = self._db._get_conn()
        fb_id = f"fb_{uuid.uuid4().hex[:16]}"
        now = _now_iso()
        conn.execute(
            """
            INSERT INTO turn_diff_feedback (
                id, user_id, workspace_id, attempt_id, file_path, hunk_index, line_number, comment, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)
            """,
            (fb_id, self._user_id, workspace_id, attempt_id, file_path, int(hunk_index), line_number, cleaned, now),
        )
        conn.commit()
        return {
            "id": fb_id,
            "workspace_id": workspace_id,
            "attempt_id": attempt_id,
            "file_path": file_path,
            "hunk_index": int(hunk_index),
            "line_number": line_number,
            "comment": cleaned,
            "status": "open",
            "created_at": now,
        }

    def guarded_undo(
        self,
        *,
        workspace_id: str,
        attempt_id: str,
        paths: list[str] | None = None,
        expected_new_sha256_by_path: dict[str, str | None] | None = None,
    ) -> dict[str, Any]:
        """Revert files from a turn ONLY if live disk sha256 still matches the turn's postimage."""
        self._db._ensure_schema()
        conn = self._db._get_conn()
        row = conn.execute(
            "SELECT * FROM turn_diff_snapshots WHERE user_id = ? AND workspace_id = ? AND attempt_id = ?",
            (self._user_id, workspace_id, attempt_id),
        ).fetchone()
        if row is None:
            raise KeyError(f"No diff snapshot found for attempt '{attempt_id}'")
        root_dir = Path(row["root_path"]).resolve()
        files: list[dict[str, Any]] = json.loads(row["files_json"] or "[]")
        target_set = set(paths) if paths else {f["path"] for f in files}

        # Phase 1: Verify EVERY requested file's current sha256 BEFORE mutating disk!
        to_revert: list[tuple[dict[str, Any], Path]] = []
        for entry in files:
            rel_path = entry["path"]
            if rel_path not in target_set or entry.get("reverted"):
                continue
            disk_path = self._resolve_confined_path(root_dir, rel_path)
            live_text = disk_path.read_text(encoding="utf-8") if disk_path.exists() and disk_path.is_file() else None
            live_sha = _sha256_text(live_text)
            expected_sha = entry.get("new_sha256")
            if expected_new_sha256_by_path and rel_path in expected_new_sha256_by_path:
                caller_sha = expected_new_sha256_by_path[rel_path]
                if live_sha != caller_sha or expected_sha != caller_sha:
                    raise TurnDiffConflictError(rel_path, caller_sha, live_sha)
            if live_sha != expected_sha:
                raise TurnDiffConflictError(rel_path, expected_sha, live_sha)
            to_revert.append((entry, disk_path))

        # Phase 2: Apply exact preimage restore
        reverted_paths: list[str] = []
        for entry, disk_path in to_revert:
            old_content = entry.get("old_content")
            if old_content is None:
                if disk_path.exists():
                    disk_path.unlink()
            else:
                disk_path.parent.mkdir(parents=True, exist_ok=True)
                disk_path.write_text(old_content, encoding="utf-8")
            entry["reverted"] = True
            reverted_paths.append(entry["path"])

        all_reverted = all(bool(f.get("reverted")) for f in files)
        conn.execute(
            "UPDATE turn_diff_snapshots SET files_json = ?, reverted = ? WHERE id = ?",
            (json.dumps(files), 1 if all_reverted else 0, row["id"]),
        )
        conn.commit()
        return {
            "attempt_id": attempt_id,
            "workspace_id": workspace_id,
            "reverted_paths": reverted_paths,
            "all_reverted": all_reverted,
        }
