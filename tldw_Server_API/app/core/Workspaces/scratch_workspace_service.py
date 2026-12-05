"""Per-session private scratch workspace lifecycle (W02)."""
from __future__ import annotations

import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.DB_Management.Orchestration_DB import OrchestrationDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ScratchWorkspaceService:
    """Provides isolated per-(user, session_key) scratch roots without requiring a bound project folder."""

    def __init__(self, *, user_id: int, orchestration_db: OrchestrationDB | None = None, base_dir: Path | None = None) -> None:
        self._user_id = int(user_id)
        self._db = orchestration_db or OrchestrationDB.for_user(self._user_id)
        if base_dir is not None:
            self._scratch_base = Path(base_dir).resolve()
        else:
            self._scratch_base = (DatabasePaths.get_user_base_directory(self._user_id) / "scratch_workspaces").resolve()
        self._scratch_base.mkdir(parents=True, exist_ok=True)

    def get_or_create(self, *, session_key: str, ttl_hours: int = 72) -> dict[str, Any]:
        clean_key = str(session_key or "").strip()
        if not clean_key:
            raise ValueError("session_key is required")
        self._db._ensure_schema()
        conn = self._db._get_conn()
        existing = conn.execute(
            "SELECT * FROM scratch_workspaces WHERE user_id = ? AND session_key = ? AND status = 'active' LIMIT 1",
            (self._user_id, clean_key),
        ).fetchone()
        if existing is not None:
            item = dict(existing)
            Path(item["root_path"]).mkdir(parents=True, exist_ok=True)
            return item

        scratch_id = f"scratch_{uuid.uuid4().hex[:16]}"
        root_dir = (self._scratch_base / scratch_id).resolve()
        if not root_dir.is_relative_to(self._scratch_base):
            raise ValueError("Invalid scratch directory path")
        root_dir.mkdir(parents=True, exist_ok=True)

        now = _now_iso()
        expires_at = (datetime.now(timezone.utc) + timedelta(hours=max(1, int(ttl_hours)))).isoformat()
        conn.execute(
            """
            INSERT INTO scratch_workspaces (
                scratch_id, user_id, session_key, root_path, status, expires_at, created_at, updated_at
            ) VALUES (?, ?, ?, ?, 'active', ?, ?, ?)
            """,
            (scratch_id, self._user_id, clean_key, str(root_dir), expires_at, now, now),
        )
        conn.commit()
        return {
            "scratch_id": scratch_id,
            "user_id": self._user_id,
            "session_key": clean_key,
            "root_path": str(root_dir),
            "promoted_workspace_id": None,
            "status": "active",
            "expires_at": expires_at,
            "created_at": now,
            "updated_at": now,
        }

    def get_scratch(self, scratch_id: str) -> dict[str, Any] | None:
        self._db._ensure_schema()
        conn = self._db._get_conn()
        row = conn.execute(
            "SELECT * FROM scratch_workspaces WHERE scratch_id = ? AND user_id = ?",
            (str(scratch_id), self._user_id),
        ).fetchone()
        return dict(row) if row is not None else None

    def promote_to_workspace(
        self,
        *,
        scratch_id: str,
        chacha_db: Any,
        workspace_name: str,
        workspace_id: str | None = None,
    ) -> dict[str, Any]:
        """Attach a private scratch directory as the primary host_local root of a canonical Workspace."""
        scratch = self.get_scratch(scratch_id)
        if scratch is None or scratch.get("status") != "active":
            raise ValueError(f"Active scratch workspace '{scratch_id}' not found")
        ws_id = workspace_id or f"ws_{uuid.uuid4().hex[:12]}"
        ws = chacha_db.upsert_workspace(ws_id, str(workspace_name or "Promoted Scratch").strip() or "Promoted Scratch")
        root_id = f"root_{uuid.uuid4().hex[:12]}"
        chacha_db.upsert_workspace_primary_root(
            ws["id"],
            {
                "root_id": root_id,
                "backend": "host_local",
                "absolute_root": scratch["root_path"],
                "display_name": workspace_name or "Promoted Scratch",
                "root_state": "ready",
            },
        )
        now = _now_iso()
        conn = self._db._get_conn()
        conn.execute(
            "UPDATE scratch_workspaces SET promoted_workspace_id = ?, status = 'promoted', updated_at = ? WHERE scratch_id = ? AND user_id = ?",
            (ws["id"], now, scratch_id, self._user_id),
        )
        conn.commit()
        return {
            "scratch_id": scratch_id,
            "workspace_id": ws["id"],
            "root_id": root_id,
            "root_path": scratch["root_path"],
            "status": "promoted",
        }

    def cleanup_scratch(self, scratch_id: str) -> dict[str, Any]:
        scratch = self.get_scratch(scratch_id)
        if scratch is None:
            return {"scratch_id": scratch_id, "deleted": False, "reason": "not_found"}
        root_path = Path(scratch["root_path"]).resolve()
        if root_path.is_relative_to(self._scratch_base) and root_path.exists():
            shutil.rmtree(root_path, ignore_errors=True)
        conn = self._db._get_conn()
        conn.execute(
            "UPDATE scratch_workspaces SET status = 'cleaned', updated_at = ? WHERE scratch_id = ? AND user_id = ?",
            (_now_iso(), scratch_id, self._user_id),
        )
        conn.commit()
        return {"scratch_id": scratch_id, "deleted": True}
