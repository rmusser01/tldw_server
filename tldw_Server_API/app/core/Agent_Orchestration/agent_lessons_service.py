"""Agent Lessons to ordinary Notes & Managed Skill / Workspace Instruction promotion (X11-X12)."""
from __future__ import annotations

import hashlib
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.DB_Management.Orchestration_DB import OrchestrationDB
from tldw_Server_API.app.core.Skills.exceptions import SkillConflictError, SkillNotFoundError


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_lesson_payload_sha256(title: str, markdown: str) -> str:
    canonical = f"{str(title or '').strip()}\n---\n{str(markdown or '')}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AgentLessonError(RuntimeError):
    """Domain error with explicit HTTP status and machine-readable code."""

    def __init__(self, code: str, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = int(status_code)


class AgentLessonsService:
    """Manages review-gated agent lesson proposals, Note commits, and Skill/Instruction promotions."""

    def __init__(self, *, user_id: int, orchestration_db: OrchestrationDB | None = None) -> None:
        self._user_id = int(user_id)
        self._db = orchestration_db or OrchestrationDB.for_user(self._user_id)

    def create_proposal(
        self,
        *,
        actor_role: str = "supervisor",
        title: str,
        markdown: str,
        source_session_id: str | None = None,
        source_attempt_id: str | None = None,
        target_note_id: str | None = None,
        expected_note_version: int | None = None,
    ) -> dict[str, Any]:
        role = str(actor_role or "supervisor").strip().lower()
        if role not in {"supervisor", "subagent", "user"}:
            raise AgentLessonError("invalid_actor_role", "actor_role must be supervisor, subagent, or user", status_code=400)
        clean_title = str(title or "").strip()
        if not clean_title:
            raise AgentLessonError("title_required", "Lesson title is required", status_code=400)
        body = str(markdown or "")
        if not body.strip():
            raise AgentLessonError("markdown_required", "Lesson markdown content is required", status_code=400)

        self._db._ensure_schema()
        conn = self._db._get_conn()
        proposal_id = f"lesson_{uuid.uuid4().hex[:14]}"
        payload_sha = compute_lesson_payload_sha256(clean_title, body)
        now = _now_iso()
        conn.execute(
            """
            INSERT INTO agent_lesson_proposals (
                proposal_id, user_id, actor_role, source_session_id, source_attempt_id,
                target_note_id, expected_note_version, title, markdown, payload_sha256,
                status, idempotency_key, committed_note_id, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_review', NULL, NULL, ?, ?)
            """,
            (
                proposal_id,
                self._user_id,
                role,
                source_session_id,
                source_attempt_id,
                target_note_id,
                expected_note_version,
                clean_title,
                body,
                payload_sha,
                now,
                now,
            ),
        )
        conn.commit()
        return self.get_proposal(proposal_id) or {}

    def get_proposal(self, proposal_id: str) -> dict[str, Any] | None:
        self._db._ensure_schema()
        conn = self._db._get_conn()
        row = conn.execute(
            "SELECT * FROM agent_lesson_proposals WHERE proposal_id = ? AND user_id = ?",
            (str(proposal_id), self._user_id),
        ).fetchone()
        return dict(row) if row is not None else None

    def list_proposals(self, *, status: str | None = None) -> list[dict[str, Any]]:
        self._db._ensure_schema()
        conn = self._db._get_conn()
        if status:
            rows = conn.execute(
                "SELECT * FROM agent_lesson_proposals WHERE user_id = ? AND status = ? ORDER BY created_at DESC",
                (self._user_id, str(status)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM agent_lesson_proposals WHERE user_id = ? ORDER BY created_at DESC",
                (self._user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def apply_proposal(
        self,
        *,
        proposal_id: str,
        caller_role: str,
        expected_payload_sha256: str,
        chacha_db: Any,
        expected_note_version: int | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Commit an owner-reviewed lesson proposal into an ordinary Note (X11)."""
        if str(caller_role or "").strip().lower() == "subagent":
            raise AgentLessonError(
                "subagent_cannot_commit_lesson",
                "Subagents may draft lesson proposals only; foreground owner review is required to commit.",
                status_code=403,
            )
        proposal = self.get_proposal(proposal_id)
        if proposal is None:
            raise AgentLessonError("proposal_not_found", f"Lesson proposal '{proposal_id}' not found", status_code=404)

        clean_idem = str(idempotency_key or "").strip() or None
        if proposal["status"] == "applied":
            if clean_idem and proposal.get("idempotency_key") == clean_idem:
                note = chacha_db.note_store.get_note_by_id(proposal["committed_note_id"]) if proposal.get("committed_note_id") else None
                return {
                    "proposal_id": proposal_id,
                    "status": "applied",
                    "note_id": proposal.get("committed_note_id"),
                    "note_version": (note or {}).get("version"),
                    "payload_sha256": proposal["payload_sha256"],
                    "idempotent_replay": True,
                }
            raise AgentLessonError(
                "proposal_already_applied",
                f"Lesson proposal '{proposal_id}' has already been applied.",
                status_code=409,
            )

        if str(expected_payload_sha256 or "").strip() != proposal["payload_sha256"]:
            raise AgentLessonError(
                "payload_digest_mismatch",
                "expected_payload_sha256 does not match the reviewed lesson payload.",
                status_code=409,
            )

        target_note_id = proposal.get("target_note_id")
        resolved_expected_version = (
            expected_note_version
            if expected_note_version is not None
            else proposal.get("expected_note_version")
        )

        if target_note_id:
            existing_note = chacha_db.note_store.get_note_by_id(target_note_id)
            if existing_note is None:
                raise AgentLessonError("target_note_not_found", f"Target note '{target_note_id}' not found", status_code=404)
            live_version = int(existing_note.get("version") or 1)
            if resolved_expected_version is None or int(resolved_expected_version) != live_version:
                raise AgentLessonError(
                    "note_version_conflict",
                    f"Target note '{target_note_id}' version changed since preview (expected {resolved_expected_version}, live {live_version}).",
                    status_code=409,
                )
            updated_ok = chacha_db.note_store.update_note(
                target_note_id,
                {"title": proposal["title"], "content": proposal["markdown"]},
                expected_version=int(resolved_expected_version),
            )
            if not updated_ok:
                raise AgentLessonError(
                    "note_version_conflict",
                    f"Concurrent update conflict on note '{target_note_id}'.",
                    status_code=409,
                )
            committed_note_id = str(target_note_id)
        else:
            created_id = chacha_db.note_store.add_note(
                title=proposal["title"],
                content=proposal["markdown"],
            )
            if not created_id:
                raise AgentLessonError("note_create_failed", "Failed to create ordinary Note from lesson", status_code=500)
            committed_note_id = str(created_id)

        conn = self._db._get_conn()
        conn.execute(
            """
            UPDATE agent_lesson_proposals
            SET status = 'applied', idempotency_key = ?, committed_note_id = ?, updated_at = ?
            WHERE proposal_id = ? AND user_id = ?
            """,
            (clean_idem, committed_note_id, _now_iso(), proposal_id, self._user_id),
        )
        conn.commit()
        final_note = chacha_db.note_store.get_note_by_id(committed_note_id)
        return {
            "proposal_id": proposal_id,
            "status": "applied",
            "note_id": committed_note_id,
            "note_version": (final_note or {}).get("version"),
            "payload_sha256": proposal["payload_sha256"],
            "idempotent_replay": False,
        }

    async def promote_proposal(
        self,
        *,
        proposal_id: str,
        caller_role: str,
        destination: str,
        chacha_db: Any,
        workspace_id: str | None = None,
        instruction_file: str = "AGENTS.md",
        expected_root_id: str | None = None,
        expected_file_sha256: str | None = None,
        skills_service: Any | None = None,
        skill_name: str | None = None,
        expected_skill_version: int | None = None,
        approve_trust: bool = False,
        actor_id: str | None = None,
    ) -> dict[str, Any]:
        """Promote a lesson into Workspace Instructions or a Managed Skill with strict authority revalidation (X12)."""
        if str(caller_role or "").strip().lower() == "subagent":
            raise AgentLessonError(
                "subagent_cannot_commit_lesson",
                "Subagents cannot promote lessons to instructions or skills; owner confirmation required.",
                status_code=403,
            )
        proposal = self.get_proposal(proposal_id)
        if proposal is None:
            raise AgentLessonError("proposal_not_found", f"Lesson proposal '{proposal_id}' not found", status_code=404)

        dest = str(destination or "").strip().lower()
        if dest not in {"workspace_instructions", "managed_skill"}:
            raise AgentLessonError(
                "invalid_destination",
                "destination must be 'workspace_instructions' or 'managed_skill'",
                status_code=400,
            )

        # Atomically claim pending_review -> promoting so concurrent or repeated
        # promotions cannot append to AGENTS.md or rewrite a managed skill twice.
        conn = self._db._get_conn()
        claim = conn.execute(
            """
            UPDATE agent_lesson_proposals
            SET status = 'promoting', updated_at = ?
            WHERE proposal_id = ? AND user_id = ? AND status = 'pending_review'
            """,
            (_now_iso(), str(proposal_id), self._user_id),
        )
        conn.commit()
        if claim.rowcount != 1:
            raise AgentLessonError(
                "proposal_not_pending",
                f"Lesson proposal '{proposal_id}' is not pending review (status={proposal.get('status')}).",
                status_code=409,
            )

        try:
            return await self._promote_claimed_proposal(
                proposal_id=proposal_id,
                proposal=proposal,
                dest=dest,
                chacha_db=chacha_db,
                workspace_id=workspace_id,
                instruction_file=instruction_file,
                expected_root_id=expected_root_id,
                expected_file_sha256=expected_file_sha256,
                skills_service=skills_service,
                skill_name=skill_name,
                expected_skill_version=expected_skill_version,
                approve_trust=approve_trust,
                actor_id=actor_id,
            )
        except Exception:
            # Release claim back to pending_review if destination mutation failed.
            conn.execute(
                """
                UPDATE agent_lesson_proposals
                SET status = 'pending_review', updated_at = ?
                WHERE proposal_id = ? AND user_id = ? AND status = 'promoting'
                """,
                (_now_iso(), str(proposal_id), self._user_id),
            )
            conn.commit()
            raise

    async def _promote_claimed_proposal(
        self,
        *,
        proposal_id: str,
        proposal: dict[str, Any],
        dest: str,
        chacha_db: Any,
        workspace_id: str | None,
        instruction_file: str,
        expected_root_id: str | None,
        expected_file_sha256: str | None,
        skills_service: Any,
        skill_name: str | None,
        expected_skill_version: int | None,
        approve_trust: bool,
        actor_id: str | None,
    ) -> dict[str, Any]:
        if dest == "workspace_instructions":
            if not workspace_id:
                raise AgentLessonError("workspace_id_required", "workspace_id is required for workspace_instructions promotion", status_code=400)
            ws_store = getattr(chacha_db, "workspace_store", chacha_db)
            ws = ws_store.get_workspace(workspace_id)
            if not ws:
                raise AgentLessonError("workspace_not_found", f"Workspace '{workspace_id}' not found", status_code=404)
            if bool(ws.get("native_chat_admission_closed")) or bool(ws.get("deleted")):
                raise AgentLessonError("workspace_closing", "Workspace is closing; promotion fenced.", status_code=409)
            root = ws_store.get_workspace_primary_root(workspace_id)
            if not isinstance(root, dict):
                raise AgentLessonError("workspace_no_root", "Workspace has no primary project root.", status_code=409)
            if expected_root_id is not None and str(root.get("root_id") or "") != str(expected_root_id):
                raise AgentLessonError(
                    "workspace_root_changed",
                    f"Workspace primary root changed since preview (expected {expected_root_id}, live {root.get('root_id')}).",
                    status_code=409,
                )
            root_raw = str(root.get("absolute_root") or root.get("host_path") or "").strip()
            root_dir = Path(root_raw).resolve()
            if not root_dir.is_dir():
                raise AgentLessonError("workspace_root_missing", "Workspace primary root directory missing.", status_code=409)

            rel_file = str(instruction_file or "AGENTS.md").strip() or "AGENTS.md"
            target_file = (root_dir / rel_file).resolve()
            if not target_file.is_relative_to(root_dir):
                raise AgentLessonError("path_escape", "Instruction file path escapes workspace root.", status_code=403)

            existing_bytes = target_file.read_bytes() if target_file.exists() and target_file.is_file() else None
            live_sha = hashlib.sha256(existing_bytes).hexdigest() if existing_bytes is not None else ""
            if expected_file_sha256 is not None and str(expected_file_sha256).strip() != live_sha:
                raise AgentLessonError(
                    "instruction_file_changed",
                    f"Instruction file '{rel_file}' changed since preview.",
                    status_code=409,
                )

            existing_text = existing_bytes.decode("utf-8", errors="replace") if existing_bytes is not None else ""
            separator = "\n\n" if existing_text and not existing_text.endswith("\n\n") else ""
            updated_text = f"{existing_text}{separator}## {proposal['title']}\n\n{proposal['markdown'].strip()}\n"
            target_file.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".lesson_promote_", dir=str(target_file.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(updated_text)
                os.replace(tmp_name, target_file)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise

            new_sha = hashlib.sha256(updated_text.encode("utf-8")).hexdigest()
            self._mark_promoted(proposal_id)
            return {
                "proposal_id": proposal_id,
                "destination": "workspace_instructions",
                "workspace_id": workspace_id,
                "root_id": root.get("root_id"),
                "instruction_file": rel_file,
                "file_sha256": new_sha,
                "status": "promoted",
            }

        if dest == "managed_skill":
            if skills_service is None:
                raise AgentLessonError("skills_service_unavailable", "SkillsService is required for managed_skill promotion", status_code=503)
            clean_skill = str(skill_name or "").strip().lower()
            if not clean_skill:
                raise AgentLessonError("skill_name_required", "skill_name is required for managed_skill promotion", status_code=400)

            skill_markdown = (
                f"---\n"
                f"name: {clean_skill}\n"
                f"description: {proposal['title']}\n"
                f"---\n\n"
                f"# {proposal['title']}\n\n"
                f"{proposal['markdown'].strip()}\n"
            )
            existing_skill: dict[str, Any] | None = None
            try:
                existing_skill = await skills_service.get_skill(clean_skill, enforce_integrity=False)
            except SkillNotFoundError:
                existing_skill = None

            if existing_skill is not None:
                if expected_skill_version is None:
                    raise AgentLessonError(
                        "skill_version_required",
                        "expected_skill_version is required when updating an existing managed skill.",
                        status_code=409,
                    )
                try:
                    saved = await skills_service.update_skill(
                        clean_skill,
                        content=skill_markdown,
                        expected_version=int(expected_skill_version),
                    )
                except SkillConflictError as exc:
                    raise AgentLessonError("skill_version_conflict", str(exc), status_code=409) from exc
            else:
                try:
                    saved = await skills_service.create_skill(clean_skill, content=skill_markdown)
                except SkillConflictError as exc:
                    raise AgentLessonError("skill_conflict", str(exc), status_code=409) from exc

            raw_saved = str(saved.get("raw_content") or saved.get("content") or skill_markdown)
            content_sha = hashlib.sha256(raw_saved.encode("utf-8")).hexdigest()
            skill_version = int(saved.get("version") or 1)

            trust_result: dict[str, Any] | None = None
            if approve_trust:
                trust_result = await skills_service.approve_skill_trust(
                    clean_skill,
                    expected_version=skill_version,
                    expected_content_sha256=content_sha,
                    actor_id=actor_id,
                )

            self._mark_promoted(proposal_id)
            return {
                "proposal_id": proposal_id,
                "destination": "managed_skill",
                "skill_name": clean_skill,
                "skill_version": skill_version,
                "content_sha256": content_sha,
                "trusted": bool(trust_result and trust_result.get("trusted")),
                "trust_approval": trust_result,
                "status": "promoted",
            }

        raise AgentLessonError(
            "invalid_destination",
            "destination must be 'workspace_instructions' or 'managed_skill'",
            status_code=400,
        )

    def _mark_promoted(self, proposal_id: str) -> None:
        conn = self._db._get_conn()
        conn.execute(
            "UPDATE agent_lesson_proposals SET status = 'promoted', updated_at = ? WHERE proposal_id = ? AND user_id = ? AND status = 'promoting'",
            (_now_iso(), str(proposal_id), self._user_id),
        )
        conn.commit()
