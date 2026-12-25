"""Async parent-child subagent fleet orchestration and supervisor mailbox (A12-A14)."""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import (
    get_acp_interactive_control_hub,
)
from tldw_Server_API.app.core.DB_Management.Orchestration_DB import OrchestrationDB

VALID_TERMINAL_CHILD_STATUSES = frozenset({"completed", "failed", "cancelled"})


def _now_iso() -> str:
    """Return the current UTC timestamp formatted as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


class FleetPolicyError(RuntimeError):
    """Raised when a fleet concurrency, budget, or consent-isolation guard blocks an operation."""

    def __init__(self, code: str, message: str, *, status_code: int = 409) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = int(status_code)


class FleetSupervisorService:
    """Manages concurrent subagent children, budget/consent isolation, and single-delivery parent wakeups."""

    def __init__(self, *, user_id: int, orchestration_db: OrchestrationDB | None = None) -> None:
        self._user_id = int(user_id)
        self._db = orchestration_db or OrchestrationDB.for_user(self._user_id)

    def spawn_child(
        self,
        *,
        parent_session_id: str,
        label: str = "",
        child_session_id: str | None = None,
        worktree_id: str | None = None,
        parent_child_id: str | None = None,
        budget_tokens: int | None = None,
        max_concurrent_children: int = 4,
        shared_fleet_budget: int | None = None,
    ) -> dict[str, Any]:
        parent_id = str(parent_session_id or "").strip()
        if not parent_id:
            raise ValueError("parent_session_id is required")

        self._db._ensure_schema()
        conn = self._db._get_conn()

        running_count = int(
            conn.execute(
                "SELECT COUNT(*) FROM fleet_children WHERE user_id = ? AND parent_session_id = ? AND status = 'running'",
                (self._user_id, parent_id),
            ).fetchone()[0]
        )
        if running_count >= max(1, int(max_concurrent_children)):
            raise FleetPolicyError(
                "fleet_concurrency_limit",
                f"Parent session already has {running_count} running subagent children (limit {max_concurrent_children}).",
                status_code=429,
            )

        if shared_fleet_budget is not None:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(used_tokens), 0) AS used_sum,
                       COALESCE(SUM(CASE WHEN status = 'running' THEN COALESCE(budget_tokens, 0) ELSE 0 END), 0) AS reserved_sum
                FROM fleet_children
                WHERE user_id = ? AND parent_session_id = ?
                """,
                (self._user_id, parent_id),
            ).fetchone()
            used_sum = int(row["used_sum"] or 0)
            reserved_sum = int(row["reserved_sum"] or 0)
            requested = max(0, int(budget_tokens or 0))
            if used_sum + reserved_sum + requested > int(shared_fleet_budget):
                raise FleetPolicyError(
                    "fleet_budget_exceeded",
                    f"Shared fleet token budget ({shared_fleet_budget}) exceeded by child request.",
                    status_code=429,
                )

        child_id = f"child_{uuid.uuid4().hex[:14]}"
        resolved_child_session = str(child_session_id or f"acp_child_{uuid.uuid4().hex[:14]}").strip()
        now = _now_iso()
        conn.execute(
            """
            INSERT INTO fleet_children (
                child_id, user_id, parent_session_id, child_session_id, label,
                status, consent_scope, worktree_id, parent_child_id,
                budget_tokens, used_tokens, result_summary, created_at, completed_at
            ) VALUES (?, ?, ?, ?, ?, 'running', 'child_isolated', ?, ?, ?, 0, '', ?, NULL)
            """,
            (
                child_id,
                self._user_id,
                parent_id,
                resolved_child_session,
                str(label or "").strip() or child_id,
                worktree_id,
                parent_child_id,
                int(budget_tokens) if budget_tokens is not None else None,
                now,
            ),
        )
        conn.commit()
        return self.get_child(parent_session_id=parent_id, child_id=child_id) or {}

    def get_child(self, *, parent_session_id: str, child_id: str) -> dict[str, Any] | None:
        self._db._ensure_schema()
        conn = self._db._get_conn()
        row = conn.execute(
            """
            SELECT * FROM fleet_children
            WHERE user_id = ? AND parent_session_id = ? AND child_id = ?
            """,
            (self._user_id, str(parent_session_id), str(child_id)),
        ).fetchone()
        return dict(row) if row is not None else None

    def list_children(self, *, parent_session_id: str) -> dict[str, Any]:
        self._db._ensure_schema()
        conn = self._db._get_conn()
        rows = conn.execute(
            """
            SELECT * FROM fleet_children
            WHERE user_id = ? AND parent_session_id = ?
            ORDER BY created_at ASC
            """,
            (self._user_id, str(parent_session_id)),
        ).fetchall()
        children = [dict(r) for r in rows]
        running_count = sum(1 for c in children if c.get("status") == "running")
        total_used_tokens = sum(int(c.get("used_tokens") or 0) for c in children)
        return {
            "parent_session_id": str(parent_session_id),
            "children": children,
            "running_count": running_count,
            "total_used_tokens": total_used_tokens,
        }

    def verify_decision_scope(
        self,
        *,
        parent_session_id: str,
        child_id: str,
        grantor_session_id: str,
    ) -> dict[str, Any]:
        """Enforce strict parent-vs-child consent isolation (A12): parent grants NEVER authorize child calls."""
        child = self.get_child(parent_session_id=parent_session_id, child_id=child_id)
        if child is None:
            raise FleetPolicyError("child_not_found", f"Subagent child '{child_id}' not found", status_code=404)
        if str(grantor_session_id or "").strip() != str(child["child_session_id"]):
            raise FleetPolicyError(
                "child_consent_isolated",
                "Parent or foreign session grants cannot authorize a child subagent decision; approve directly on the child session.",
                status_code=403,
            )
        return {
            "allowed": True,
            "child_id": child_id,
            "child_session_id": child["child_session_id"],
            "consent_scope": child["consent_scope"],
        }

    def record_child_usage(
        self,
        *,
        parent_session_id: str,
        child_id: str,
        tokens_delta: int,
        shared_fleet_budget: int | None = None,
    ) -> dict[str, Any]:
        child = self.get_child(parent_session_id=parent_session_id, child_id=child_id)
        if child is None:
            raise FleetPolicyError("child_not_found", f"Subagent child '{child_id}' not found", status_code=404)
        delta = max(0, int(tokens_delta))
        new_used = int(child.get("used_tokens") or 0) + delta
        if child.get("budget_tokens") is not None and new_used > int(child["budget_tokens"]):
            raise FleetPolicyError(
                "child_budget_exceeded",
                f"Subagent child '{child_id}' exceeded token budget ({child['budget_tokens']}).",
                status_code=429,
            )
        conn = self._db._get_conn()
        if shared_fleet_budget is not None:
            total_other = int(
                conn.execute(
                    """
                    SELECT COALESCE(SUM(used_tokens), 0)
                    FROM fleet_children
                    WHERE user_id = ? AND parent_session_id = ? AND child_id != ?
                    """,
                    (self._user_id, str(parent_session_id), str(child_id)),
                ).fetchone()[0]
            )
            if total_other + new_used > int(shared_fleet_budget):
                raise FleetPolicyError(
                    "fleet_budget_exceeded",
                    f"Shared fleet token budget ({shared_fleet_budget}) exceeded.",
                    status_code=429,
                )
        conn.execute(
            "UPDATE fleet_children SET used_tokens = ? WHERE user_id = ? AND parent_session_id = ? AND child_id = ?",
            (new_used, self._user_id, str(parent_session_id), str(child_id)),
        )
        conn.commit()
        return self.get_child(parent_session_id=parent_session_id, child_id=child_id) or {}

    def _enqueue_mailbox_once(
        self,
        *,
        parent_session_id: str,
        child_id: str,
        event_type: str,
        payload: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        """Insert a single-delivery supervisor mailbox entry using unique (parent, child, event_type)."""
        self._db._ensure_schema()
        conn = self._db._get_conn()
        msg_id = f"mbx_{uuid.uuid4().hex[:14]}"
        now = _now_iso()
        created = True
        try:
            conn.execute(
                """
                INSERT INTO supervisor_mailbox (
                    id, user_id, parent_session_id, child_id, event_type,
                    payload_json, delivered, acked, created_at, acked_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?, NULL)
                """,
                (
                    msg_id,
                    self._user_id,
                    str(parent_session_id),
                    str(child_id),
                    str(event_type),
                    json.dumps(payload),
                    now,
                ),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            created = False
        row = conn.execute(
            """
            SELECT * FROM supervisor_mailbox
            WHERE user_id = ? AND parent_session_id = ? AND child_id = ? AND event_type = ?
            """,
            (self._user_id, str(parent_session_id), str(child_id), str(event_type)),
        ).fetchone()
        entry = self._row_to_mailbox_dict(row)
        return entry, created

    @staticmethod
    def _row_to_mailbox_dict(row: Any) -> dict[str, Any]:
        item = dict(row)
        try:
            item["payload"] = json.loads(item.pop("payload_json", "{}") or "{}")
        except (TypeError, json.JSONDecodeError):
            item["payload"] = {}
        item["delivered"] = bool(item.get("delivered"))
        item["acked"] = bool(item.get("acked"))
        return item

    def cancel_child(
        self,
        *,
        parent_session_id: str,
        child_id: str,
        reason: str = "cancelled_by_user",
    ) -> tuple[dict[str, Any], dict[str, Any], bool]:
        """Cancel ONLY the named child, leaving sibling children running untouched (A13)."""
        return self.complete_child(
            parent_session_id=parent_session_id,
            child_id=child_id,
            status="cancelled",
            result_summary=str(reason or "cancelled_by_user"),
        )

    def complete_child(
        self,
        *,
        parent_session_id: str,
        child_id: str,
        status: str = "completed",
        result_summary: str = "",
        used_tokens: int | None = None,
        shared_fleet_budget: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], bool]:
        """Transition a child to a terminal state and record exactly one parent mailbox wake event."""
        norm_status = str(status or "completed").strip().lower()
        if norm_status not in VALID_TERMINAL_CHILD_STATUSES:
            raise ValueError(f"Invalid terminal child status: {status}")
        child = self.get_child(parent_session_id=parent_session_id, child_id=child_id)
        if child is None:
            raise FleetPolicyError("child_not_found", f"Subagent child '{child_id}' not found", status_code=404)

        conn = self._db._get_conn()
        now = _now_iso()
        final_tokens = max(0, int(used_tokens)) if used_tokens is not None else int(child.get("used_tokens") or 0)
        if child.get("status") not in VALID_TERMINAL_CHILD_STATUSES:
            if used_tokens is not None:
                if child.get("budget_tokens") is not None and final_tokens > int(child["budget_tokens"]):
                    raise FleetPolicyError(
                        "child_budget_exceeded",
                        f"Subagent child '{child_id}' exceeded token budget ({child['budget_tokens']}).",
                        status_code=429,
                    )
                if shared_fleet_budget is not None:
                    total_other = int(
                        conn.execute(
                            """
                            SELECT COALESCE(SUM(used_tokens), 0)
                            FROM fleet_children
                            WHERE user_id = ? AND parent_session_id = ? AND child_id != ?
                            """,
                            (self._user_id, str(parent_session_id), str(child_id)),
                        ).fetchone()[0]
                    )
                    if total_other + final_tokens > int(shared_fleet_budget):
                        raise FleetPolicyError(
                            "fleet_budget_exceeded",
                            f"Shared fleet token budget ({shared_fleet_budget}) exceeded.",
                            status_code=429,
                        )
            conn.execute(
                """
                UPDATE fleet_children
                SET status = ?, result_summary = ?, used_tokens = ?, completed_at = ?
                WHERE user_id = ? AND parent_session_id = ? AND child_id = ?
                """,
                (
                    norm_status,
                    str(result_summary or ""),
                    final_tokens,
                    now,
                    self._user_id,
                    str(parent_session_id),
                    str(child_id),
                ),
            )
            conn.commit()
        updated = self.get_child(parent_session_id=parent_session_id, child_id=child_id) or child
        event_type = f"child_{updated['status']}"
        mailbox_entry, created = self._enqueue_mailbox_once(
            parent_session_id=parent_session_id,
            child_id=child_id,
            event_type=event_type,
            payload={
                "child_id": child_id,
                "child_session_id": updated["child_session_id"],
                "label": updated.get("label", ""),
                "status": updated["status"],
                "result_summary": updated.get("result_summary", ""),
                "used_tokens": int(updated.get("used_tokens") or 0),
                "worktree_id": updated.get("worktree_id"),
            },
        )
        return updated, mailbox_entry, created

    async def publish_supervisor_wake(
        self,
        *,
        parent_session_id: str,
        mailbox_entry: dict[str, Any],
    ) -> int:
        """Publish a single-delivery supervisor wake event onto the parent session's SessionEventBus."""
        try:
            from tldw_Server_API.app.core.Agent_Client_Protocol.runner_client import (
                _publish_acp_bus_event,
            )

            seq = await _publish_acp_bus_event(
                parent_session_id,
                "supervisor_wake",
                {
                    "type": "supervisor_wake",
                    "mailbox_id": mailbox_entry["id"],
                    "child_id": mailbox_entry["child_id"],
                    "event_type": mailbox_entry["event_type"],
                    "payload": mailbox_entry.get("payload") or {},
                },
                metadata={"source": "fleet_supervisor"},
            )
            if seq > 0:
                conn = self._db._get_conn()
                conn.execute(
                    "UPDATE supervisor_mailbox SET delivered = 1 WHERE id = ? AND user_id = ?",
                    (mailbox_entry["id"], self._user_id),
                )
                conn.commit()
            return seq
        except Exception:  # noqa: BLE001 -- notification failures must not roll back the persisted mailbox entry
            logger.exception(
                "Failed to publish supervisor wake for parent={} child={} mailbox_id={}",
                parent_session_id,
                mailbox_entry.get("child_id"),
                mailbox_entry.get("id"),
            )
            return 0

    def steer_child(
        self,
        *,
        parent_session_id: str,
        child_id: str,
        content: str,
        mode: str = "steer",
    ) -> dict[str, Any]:
        """Queue a steer or follow-up directive exclusively on the target child session."""
        child = self.get_child(parent_session_id=parent_session_id, child_id=child_id)
        if child is None:
            raise FleetPolicyError("child_not_found", f"Subagent child '{child_id}' not found", status_code=404)
        hub = get_acp_interactive_control_hub()
        directive = hub.record_directive(
            session_id=str(child["child_session_id"]),
            mode="redirect" if mode == "redirect" else "steer",
            content=content,
        )
        return {
            "child_id": child_id,
            "child_session_id": child["child_session_id"],
            "directive": directive.to_dict(),
        }

    def list_mailbox(
        self,
        *,
        parent_session_id: str,
        include_acked: bool = False,
    ) -> list[dict[str, Any]]:
        self._db._ensure_schema()
        conn = self._db._get_conn()
        if include_acked:
            rows = conn.execute(
                """
                SELECT * FROM supervisor_mailbox
                WHERE user_id = ? AND parent_session_id = ?
                ORDER BY created_at ASC
                """,
                (self._user_id, str(parent_session_id)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM supervisor_mailbox
                WHERE user_id = ? AND parent_session_id = ? AND acked = 0
                ORDER BY created_at ASC
                """,
                (self._user_id, str(parent_session_id)),
            ).fetchall()
        return [self._row_to_mailbox_dict(r) for r in rows]

    def claim_mailbox(self, *, parent_session_id: str, message_id: str) -> dict[str, Any] | None:
        """Atomically claim an unacked supervisor mailbox entry so only one consumer processes it."""
        self._db._ensure_schema()
        conn = self._db._get_conn()
        now = _now_iso()
        cur = conn.execute(
            """
            UPDATE supervisor_mailbox
            SET acked = 1, acked_at = ?
            WHERE user_id = ? AND parent_session_id = ? AND id = ? AND acked = 0
            """,
            (now, self._user_id, str(parent_session_id), str(message_id)),
        )
        conn.commit()
        if cur.rowcount != 1:
            return None
        updated = conn.execute(
            "SELECT * FROM supervisor_mailbox WHERE user_id = ? AND id = ?",
            (self._user_id, str(message_id)),
        ).fetchone()
        return self._row_to_mailbox_dict(updated) if updated is not None else None

    def ack_mailbox(self, *, parent_session_id: str, message_id: str) -> dict[str, Any]:
        self._db._ensure_schema()
        conn = self._db._get_conn()
        row = conn.execute(
            """
            SELECT * FROM supervisor_mailbox
            WHERE user_id = ? AND parent_session_id = ? AND id = ?
            """,
            (self._user_id, str(parent_session_id), str(message_id)),
        ).fetchone()
        if row is None:
            raise FleetPolicyError("mailbox_message_not_found", f"Mailbox message '{message_id}' not found", status_code=404)
        now = _now_iso()
        cur = conn.execute(
            "UPDATE supervisor_mailbox SET acked = 1, acked_at = ? WHERE user_id = ? AND id = ? AND acked = 0",
            (now, self._user_id, str(message_id)),
        )
        conn.commit()
        updated = conn.execute(
            "SELECT * FROM supervisor_mailbox WHERE user_id = ? AND id = ?",
            (self._user_id, str(message_id)),
        ).fetchone()
        result = self._row_to_mailbox_dict(updated)
        result["claimed"] = cur.rowcount == 1
        return result
