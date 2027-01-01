"""Per-session private scratch workspace lifecycle (W02)."""
from __future__ import annotations

import shutil
import uuid
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Orchestration_DB import OrchestrationDB
from tldw_Server_API.app.core.Workspaces.root_binding_service import (
    WorkspaceRootAttachRequest,
    WorkspaceRootValidationError,
    attach_primary_workspace_root,
)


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

    def _is_expired(self, item: dict[str, Any]) -> bool:
        raw = str(item.get("expires_at") or "").strip()
        if not raw:
            return False
        try:
            expires_dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if expires_dt.tzinfo is None:
                expires_dt = expires_dt.replace(tzinfo=timezone.utc)
            return expires_dt <= datetime.now(timezone.utc)
        except ValueError:
            return False

    def _expire_scratch_row(self, conn: Any, item: dict[str, Any]) -> None:
        scratch_id = str(item.get("scratch_id") or "")
        conn.execute(
            "UPDATE scratch_workspaces SET status = 'expired', updated_at = ? WHERE scratch_id = ? AND user_id = ?",
            (_now_iso(), scratch_id, self._user_id),
        )
        conn.commit()
        root_raw = str(item.get("root_path") or "").strip()
        if root_raw:
            try:
                root_dir = Path(root_raw).resolve()
                if root_dir.is_relative_to(self._scratch_base) and root_dir.exists():
                    shutil.rmtree(root_dir, ignore_errors=True)
            except OSError:
                pass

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
            if self._is_expired(item):
                self._expire_scratch_row(conn, item)
            else:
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
        if row is None:
            return None
        item = dict(row)
        if item.get("status") == "active" and self._is_expired(item):
            self._expire_scratch_row(conn, item)
            item["status"] = "expired"
        return item

    def promote_to_workspace(
        self,
        *,
        scratch_id: str,
        chacha_db: Any,
        workspace_name: str,
        workspace_id: str | None = None,
        allowed_roots: Sequence[Path | str] | None = None,
    ) -> dict[str, Any]:
        """Attach a private scratch directory as the primary host_local root through root-binding policy."""
        scratch = self.get_scratch(scratch_id)
        if scratch is None or scratch.get("status") != "active":
            raise ValueError(f"Active scratch workspace '{scratch_id}' not found")
        scratch_root = Path(str(scratch["root_path"])).resolve()
        if not scratch_root.is_relative_to(self._scratch_base) or not scratch_root.is_dir():
            raise WorkspaceRootValidationError(
                "Scratch workspace path is outside the allowed scratch base directory.",
                code="workspace_scratch_root_invalid",
            )
        ws_id = workspace_id or f"ws_{uuid.uuid4().hex[:12]}"
        display_name = str(workspace_name or "Promoted Scratch").strip() or "Promoted Scratch"
        ws_store = getattr(chacha_db, "workspace_store", chacha_db)
        existed_before = ws_store.get_workspace(ws_id) is not None
        ws = ws_store.upsert_workspace(ws_id, display_name)
        root_id = f"root_{uuid.uuid4().hex[:12]}"
        try:
            attached = attach_primary_workspace_root(
                db=chacha_db,
                workspace_id=ws["id"],
                user_id=str(self._user_id),
                request=WorkspaceRootAttachRequest(
                    backend="host_local",
                    root_id=root_id,
                    absolute_root=str(scratch_root),
                    display_name=display_name,
                    replace_existing=False,
                ),
                allowed_roots=allowed_roots,
            )
        except Exception:
            if not existed_before and hasattr(ws_store, "delete_workspace"):
                try:
                    ws_store.delete_workspace(ws["id"])
                except (CharactersRAGDBError, OSError, RuntimeError, TypeError, ValueError):
                    pass
            raise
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
            "root_id": str((attached or {}).get("root_id") or root_id),
            "root_path": str((attached or {}).get("absolute_root") or scratch_root),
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
