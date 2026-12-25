"""Track owned Persona session activity, pending plans and recent turns.

Activity exactly one TTL old is still live, matching durable transcripts (ADR-091).
Turn metadata defaults to 4,096 serialized ASCII JSON characters (minimum 32),
plus at most 512 characters for retention diagnostics. Oversized inputs retain
counts and up to 32 key names whose escaped list fits the payload budget.
"""

from __future__ import annotations

import heapq
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from threading import RLock
from typing import Any

from tldw_Server_API.app.core.DB_Management.chacha.persona_transcript_limits import (
    TURN_METADATA_DIAGNOSTIC_CHARS,
)

_VALID_PERSONA_PLAN_STEP_TYPES = frozenset({"mcp_tool", "skill", "rag_query", "final_answer"})
_TRUNCATION_SUFFIX = "... [truncated]"
_MAX_PENDING_PLAN_REVIEW_STEPS = 100
_MAX_PENDING_PLAN_REVIEW_BYTES = 65_536


def _truncate_text(value: Any, *, max_chars: int) -> tuple[str, bool, int]:
    text = str(value or "")
    original_length = len(text)
    safe_limit = max(1, int(max_chars))
    if original_length <= safe_limit:
        return text, False, original_length
    if safe_limit <= len(_TRUNCATION_SUFFIX):
        return text[:safe_limit], True, original_length
    retained = text[: safe_limit - len(_TRUNCATION_SUFFIX)]
    return f"{retained}{_TRUNCATION_SUFFIX}", True, original_length


def _normalize_turn_metadata(
    metadata: dict[str, Any] | None,
    *,
    max_chars: int,
) -> tuple[dict[str, Any], bool, int]:
    """Keep ordinary metadata or summarize oversized payloads within the key budget.

    The JSON-escaped list of retained names fits the payload limit. Counts and
    retention flags share the fixed diagnostic allowance in ADR-091.
    """
    if isinstance(metadata, dict):
        payload: dict[str, Any] = dict(metadata)
    elif metadata is None:
        payload = {}
    else:
        payload = {"value": str(metadata)}

    safe_limit = max(1, int(max_chars))
    try:
        serialized = json.dumps(payload, ensure_ascii=True, sort_keys=True, default=str)
    except Exception:
        payload = {"_unserializable_metadata": str(payload)}
        serialized = json.dumps(payload, ensure_ascii=True, sort_keys=True)

    original_length = len(serialized)
    if original_length <= safe_limit:
        return payload, False, original_length

    retained_keys: list[str] = []
    remaining = safe_limit - len("[]")
    for key in heapq.nsmallest(32, (str(key) for key in payload)):
        if len(key) > remaining:
            continue
        cost = len(json.dumps(key, ensure_ascii=True)) + (2 if retained_keys else 0)
        if cost <= remaining:
            retained_keys.append(key)
            remaining -= cost
    return (
        {
            "_truncated": True,
            "key_count": len(payload),
            "retained_key_count": len(retained_keys),
            "retained_keys": retained_keys,
            "original_char_count": original_length,
        },
        True,
        original_length,
    )


def _infer_step_type_from_tool(tool_name: str) -> str:
    normalized = str(tool_name or "").strip().lower()
    if normalized == "rag_search":
        return "rag_query"
    if normalized == "summarize":
        return "final_answer"
    return "mcp_tool"


def _normalize_step_type(step_type: Any, *, tool_name: str) -> str:
    candidate = str(step_type or "").strip().lower()
    if candidate in _VALID_PERSONA_PLAN_STEP_TYPES:
        return candidate
    return _infer_step_type_from_tool(tool_name)


@dataclass
class PlanStep:
    idx: int
    tool: str
    step_type: str = "mcp_tool"
    args: dict[str, Any] = field(default_factory=dict)
    description: str | None = None
    why: str | None = None


@dataclass
class PendingPlan:
    plan_id: str
    session_id: str
    created_at: datetime
    steps: list[PlanStep] = field(default_factory=list)
    requires_persisted_session: bool = False


@dataclass
class Session:
    session_id: str
    user_id: str
    persona_id: str
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    preferences: dict[str, Any] = field(default_factory=dict)
    turns: list[dict] = field(default_factory=list)
    pending_plans: dict[str, PendingPlan] = field(default_factory=dict)
    transcript_revision: int = 0
    transcript_retired: bool = False
    persisted: bool = False


class PlanConfirmationError(ValueError):
    """A pending plan cannot be admitted for confirmation."""

    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(message)
        self.reason_code = reason_code


class SessionManager:
    def __init__(
        self,
        *,
        max_turns_per_session: int = 200,
        max_pending_plans_per_session: int = 20,
        session_ttl_seconds: int = 86_400,
        max_sessions_per_user: int = 200,
        max_turn_content_chars: int = 8_192,
        max_turn_metadata_chars: int = 4_096,
    ):
        self._sessions: dict[str, Session] = {}
        self._by_owner: dict[str, dict[str, Session]] = {}
        self._expiry_heap: list[tuple[datetime, str]] = []
        self._lock = RLock()
        self._max_turns_per_session = max(1, int(max_turns_per_session))
        self._max_pending_plans_per_session = max(1, int(max_pending_plans_per_session))
        self._session_ttl_seconds = max(1, int(session_ttl_seconds))
        self._max_sessions_per_user = max(1, int(max_sessions_per_user))
        self._max_turn_content_chars = max(16, int(max_turn_content_chars))
        self._max_turn_metadata_chars = max(32, int(max_turn_metadata_chars))

    @property
    def max_sessions_per_user(self) -> int:
        """Upper bound for the matching connection-local session cache."""
        return self._max_sessions_per_user

    @property
    def session_ttl_seconds(self) -> int:
        """Idle lifetime shared with per-socket state."""
        return self._session_ttl_seconds

    def _bound_expiry_heap_locked(self) -> None:
        """Discard stale checkpoints left by cap eviction, ID reuse or clock rollback."""
        if len(self._expiry_heap) > 2 * len(self._sessions):
            self._expiry_heap = [(s.updated_at, s.session_id) for s in self._sessions.values()]
            heapq.heapify(self._expiry_heap)

    def _touch_session(self, session: Session) -> None:
        now = datetime.now(timezone.utc)
        previous = session.updated_at
        session.updated_at = now
        # Forward activity can wait for the existing checkpoint. Only a clock
        # rollback can bring the expiry deadline forward.
        if now < previous:
            heapq.heappush(self._expiry_heap, (now, session.session_id))
            self._bound_expiry_heap_locked()

    def _remove_session_locked(self, session: Session) -> None:
        """Drop the runtime identity and its owner membership together."""
        del self._sessions[session.session_id]
        owned = self._by_owner[session.user_id]
        del owned[session.session_id]
        if not owned:
            del self._by_owner[session.user_id]

    def _prune_expired_sessions_locked(self) -> datetime:
        """Revisit only due checkpoints and return the durable store's strict cutoff."""
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=self._session_ttl_seconds)
        while self._expiry_heap and self._expiry_heap[0][0] < cutoff:
            _, session_id = heapq.heappop(self._expiry_heap)
            session = self._sessions.get(session_id)
            if session is None:
                continue
            if session.updated_at < cutoff:
                self._remove_session_locked(session)
            else:
                # A turn, explicit resume or replacement advanced this session.
                heapq.heappush(self._expiry_heap, (session.updated_at, session_id))
        self._bound_expiry_heap_locked()
        return cutoff

    def _active_session_locked(self, session_id: str | None, *, cutoff: datetime | None = None) -> Session | None:
        """Check the requested mutable session even if its checkpoint is still in the future."""
        if cutoff is None:
            cutoff = self._prune_expired_sessions_locked()
        session = self._sessions.get(session_id) if session_id is not None else None
        if session is not None and session.updated_at < cutoff:
            self._remove_session_locked(session)
            self._bound_expiry_heap_locked()
            return None
        return session

    def _trim_turns_locked(self, session: Session) -> None:
        if len(session.turns) > self._max_turns_per_session:
            session.turns = session.turns[-self._max_turns_per_session :]

    def _trim_pending_plans_locked(self, session: Session) -> None:
        if len(session.pending_plans) <= self._max_pending_plans_per_session:
            return
        ordered_plan_ids = [
            plan_id
            for _, plan_id in sorted(
                enumerate(session.pending_plans),
                key=lambda item: (session.pending_plans[item[1]].created_at, item[0]),
                reverse=True,
            )
        ]
        keep_ids = set(ordered_plan_ids[: self._max_pending_plans_per_session])
        drop_ids = [plan_id for plan_id in session.pending_plans if plan_id not in keep_ids]
        for plan_id in drop_ids:
            session.pending_plans.pop(plan_id, None)

    def _enforce_user_session_cap_locked(self, user_id: str, *, keep_session_id: str) -> None:
        owned = self._by_owner[user_id]
        if len(owned) <= self._max_sessions_per_user:
            return
        # Retain the newly admitted identity even when the clock ties or moves backward.
        ordered = sorted(owned.values(), key=lambda s: (s.session_id == keep_session_id, s.updated_at), reverse=True)
        for session in ordered[self._max_sessions_per_user :]:
            self._remove_session_locked(session)
        self._bound_expiry_heap_locked()

    def create(
        self, user_id: str, persona_id: str, resume_session_id: str | None = None, *, persisted: bool = False
    ) -> Session:
        with self._lock:
            existing = self._active_session_locked(resume_session_id)
            if existing is not None:
                if existing.user_id != user_id:
                    raise ValueError("session ownership mismatch")
                if existing.persona_id != persona_id:
                    raise ValueError("session persona mismatch")
                existing.persisted = existing.persisted or persisted
                self._touch_session(existing)
                return existing
            sid = resume_session_id or str(uuid.uuid4())
            sess = Session(
                session_id=sid,
                user_id=user_id,
                persona_id=persona_id,
                preferences={"use_memory_context": True},
                persisted=persisted,
            )
            self._sessions[sid] = sess
            self._by_owner.setdefault(user_id, {})[sid] = sess
            heapq.heappush(self._expiry_heap, (sess.updated_at, sid))
            self._enforce_user_session_cap_locked(user_id, keep_session_id=sid)
            return self._sessions[sid]

    def get(self, session_id: str) -> Session | None:
        with self._lock:
            return self._active_session_locked(session_id)

    def put_plan(
        self,
        *,
        session_id: str,
        user_id: str,
        persona_id: str,
        plan_id: str,
        steps: list[dict[str, Any]],
        requires_persisted_session: bool = False,
    ) -> PendingPlan:
        if not session_id:
            raise ValueError("session_id is required")
        if not plan_id:
            raise ValueError("plan_id is required")
        with self._lock:
            session = self.create(user_id=user_id, persona_id=persona_id, resume_session_id=session_id)
            session.persisted = session.persisted or requires_persisted_session
            normalized_steps: list[PlanStep] = []
            for raw in steps:
                if not isinstance(raw, dict):
                    continue
                try:
                    idx = int(raw.get("idx"))
                except (TypeError, ValueError):
                    continue
                tool = str(raw.get("tool") or "").strip()
                if not tool:
                    continue
                step_type = _normalize_step_type(raw.get("step_type"), tool_name=tool)
                args = raw.get("args")
                if not isinstance(args, dict):
                    args = {}
                description = raw.get("description")
                if description is not None:
                    description = str(description)
                why = raw.get("why")
                if why is not None:
                    why = str(why)
                normalized_steps.append(
                    PlanStep(
                        idx=idx,
                        tool=tool,
                        step_type=step_type,
                        args=args,
                        description=description,
                        why=why,
                    )
                )
            if not normalized_steps:
                raise ValueError("no valid plan steps")
            normalized_steps.sort(key=lambda step: step.idx)
            pending = PendingPlan(
                plan_id=plan_id,
                session_id=session_id,
                created_at=datetime.now(timezone.utc),
                steps=normalized_steps,
                requires_persisted_session=session.persisted,
            )
            session.pending_plans[plan_id] = pending
            self._trim_pending_plans_locked(session)
            self._touch_session(session)
            return session.pending_plans[plan_id]

    def get_plan(
        self,
        *,
        session_id: str,
        plan_id: str,
        user_id: str | None = None,
        consume: bool = False,
    ) -> PendingPlan | None:
        with self._lock:
            session = self._active_session_locked(session_id)
            if session is None:
                return None
            if user_id is not None and session.user_id != user_id:
                return None
            pending = session.pending_plans.get(plan_id)
            if pending is None:
                return None
            if consume:
                session.pending_plans.pop(plan_id, None)
                self._touch_session(session)
            return pending

    def consume_plan_for_confirmation(
        self,
        *,
        session_id: str,
        plan_id: str,
        user_id: str,
        session_exists: bool,
        session_terminal: bool,
    ) -> PendingPlan:
        """Validate and consume a pending plan under the runtime lock.

        Lifecycle flags must come from the server's owner-filtered persisted
        lookup. This serializes runtime ownership/retention checks and removal,
        not database lifecycle writes; the persisted flags are a read snapshot.
        Rejection leaves an unexpired plan available. Execution must still check
        current scopes and tool policy after admission.
        """
        with self._lock:
            pending = self.get_plan(session_id=session_id, plan_id=plan_id, user_id=user_id)
            if pending is None:
                raise PlanConfirmationError("PLAN_NOT_FOUND", "Invalid plan_id/session_id")
            session = self._sessions[session_id]
            session.persisted = session.persisted or session_exists
            if session_terminal:
                raise PlanConfirmationError("SESSION_TERMINAL", "Persona session is stopped.")
            if (pending.requires_persisted_session or session.persisted) and not session_exists:
                raise PlanConfirmationError("SESSION_NOT_FOUND", "Persona session is unavailable.")
            session.pending_plans.pop(plan_id)
            self._touch_session(session)
            return pending

    def admit_tool_session(self, expected: Session, *, user_id: str, persona_id: str, persisted: bool) -> bool:
        """Fence a completed storage preflight against runtime replacement or promotion."""
        with self._lock:
            current = self.get(expected.session_id)
            if (
                current is not expected
                or current.user_id != user_id
                or current.persona_id != persona_id
                or (current.persisted and not persisted)
            ):
                return False
            current.persisted = current.persisted or persisted
            return True

    def put_retry_approval(self, *, session_id: str, user_id: str, key: str, approval: dict[str, Any]) -> None:
        """Retain one server-owned approval without reviving consumed entries."""
        with self._lock:
            session = self.get(session_id)
            if session is None or session.user_id != user_id:
                raise ValueError("Persona retry session is unavailable.")
            raw = session.preferences.get("pending_retry_approvals")
            retries = (
                {k: dict(v) for k, v in raw.items() if isinstance(k, str) and isinstance(v, dict)}
                if isinstance(raw, dict)
                else {}
            )
            retries[key] = dict(approval)
            session.preferences["pending_retry_approvals"] = retries
            self._touch_session(session)

    def consume_retry_approval(
        self, *, session_id: str, user_id: str, key: str, session_exists: bool
    ) -> dict[str, Any] | None:
        """Consume exactly once and reject a promotion after the database preflight."""
        with self._lock:
            session = self.get(session_id)
            if session is None or session.user_id != user_id:
                return None
            if session.persisted and not session_exists:
                raise PlanConfirmationError("SESSION_NOT_FOUND", "Persona session is unavailable.")
            raw = session.preferences.get("pending_retry_approvals")
            retries = (
                {k: dict(v) for k, v in raw.items() if isinstance(k, str) and isinstance(v, dict)}
                if isinstance(raw, dict)
                else {}
            )
            entry = retries.pop(key, None)
            if entry is None:
                return None
            session.persisted = session.persisted or session_exists
            session.preferences["pending_retry_approvals"] = retries
            self._touch_session(session)
            return entry

    def get_latest_plan_snapshot(
        self,
        *,
        session_id: str,
        user_id: str,
        persona_id: str,
    ) -> dict[str, Any] | None:
        """Read the latest retained plan for review without consuming or renewing it.

        The detached projection omits oversized plans entirely and contains no
        authorization decisions. The caller must also check persisted lifecycle.
        """
        with self._lock:
            session = self._active_session_locked(session_id)
            if session is None or session.user_id != user_id or session.persona_id != persona_id:
                return None
            if not session.pending_plans:
                return None
            # Prefer the most recently inserted plan when timestamps tie.
            pending = max(reversed(session.pending_plans.values()), key=lambda plan: plan.created_at)
            if len(pending.steps) > _MAX_PENDING_PLAN_REVIEW_STEPS:
                return None
            payload = {
                "plan_id": pending.plan_id,
                "steps": [
                    {
                        "idx": step.idx,
                        "tool": step.tool,
                        "step_type": step.step_type,
                        "args": step.args,
                        "description": step.description,
                        "why": step.why,
                    }
                    for step in pending.steps
                ],
            }
            try:
                encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError):
                return None
            if len(encoded.encode("utf-8")) > _MAX_PENDING_PLAN_REVIEW_BYTES:
                return None
            return json.loads(encoded)

    def clear_plans(
        self,
        *,
        session_id: str,
        user_id: str | None = None,
    ) -> int:
        with self._lock:
            session = self._active_session_locked(session_id)
            if session is None:
                return 0
            if user_id is not None and session.user_id != user_id:
                return 0
            cleared = len(session.pending_plans)
            session.pending_plans.clear()
            if cleared:
                self._touch_session(session)
            return cleared

    def append_turn(
        self,
        *,
        session_id: str,
        user_id: str,
        persona_id: str,
        role: str,
        content: str,
        turn_type: str = "text",
        metadata: dict[str, Any] | None = None,
        ephemeral_only: bool = False,
    ) -> dict[str, Any]:
        turn = self.prepare_turn(role=role, content=content, turn_type=turn_type, metadata=metadata)
        with self._lock:
            session = self.create(user_id=user_id, persona_id=persona_id, resume_session_id=session_id)
            if ephemeral_only and session.persisted:
                raise ValueError("Saved Persona sessions require durable turn storage.")
            session.turns.append(turn)
            self._trim_turns_locked(session)
            self._touch_session(session)
            return turn

    def prepare_turn(
        self,
        *,
        role: str,
        content: str,
        turn_type: str = "text",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Prepare the actual bounded identity once, without publishing completion."""
        with self._lock:
            bounded_content, content_truncated, original_content_length = _truncate_text(
                content,
                max_chars=self._max_turn_content_chars,
            )
            bounded_metadata, metadata_truncated, original_metadata_length = _normalize_turn_metadata(
                metadata,
                max_chars=self._max_turn_metadata_chars,
            )
            if content_truncated or metadata_truncated:
                bounded_metadata = dict(bounded_metadata)
                retention_meta = bounded_metadata.get("_retention")
                if not isinstance(retention_meta, dict):
                    retention_meta = {}
                retention_meta.update(
                    {
                        "content_truncated": bool(content_truncated),
                        "content_original_length": int(original_content_length),
                        "content_retained_length": len(bounded_content),
                        "metadata_truncated": bool(metadata_truncated),
                        "metadata_original_char_count": int(original_metadata_length),
                        "metadata_max_char_count": int(self._max_turn_metadata_chars),
                    }
                )
                bounded_metadata["_retention"] = retention_meta
            bounded_metadata = json.loads(json.dumps(bounded_metadata, ensure_ascii=True, sort_keys=True, default=str))
            if (
                len(json.dumps(bounded_metadata, ensure_ascii=True, sort_keys=True))
                > self._max_turn_metadata_chars + TURN_METADATA_DIAGNOSTIC_CHARS
            ):
                bounded_metadata = {
                    "_truncated": True,
                    "original_char_count": original_metadata_length,
                    "_retention": bounded_metadata.get("_retention", {}),
                }
            turn: dict[str, Any] = {
                "turn_id": uuid.uuid4().hex,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "role": str(role or "unknown"),
                "type": str(turn_type or "text"),
                "content": bounded_content,
                "metadata": bounded_metadata,
            }
            return turn

    def publish_transcript(
        self, *, user_id: str, snapshot: dict[str, Any], touch: bool = False, expected_turn: dict[str, Any] | None = None
    ) -> bool:
        """Publish only a current owned snapshot; retirement cannot recreate a session."""
        with self._lock:
            session = self._active_session_locked(str(snapshot["session_id"]))
            if session is None or session.user_id != user_id or session.persona_id != snapshot["persona_id"]:
                return False
            revision = int(snapshot["revision"])
            if revision < session.transcript_revision:
                # Another connection can publish a later commit which already contains this turn.
                return expected_turn is not None and expected_turn in session.turns
            turns = snapshot.get("turns") or []
            retired = bool(snapshot.get("retired", not turns))
            if revision == session.transcript_revision:
                if session.transcript_retired and not retired:
                    return False
                if not retired and session.turns != turns:
                    return False
            session.persisted = True
            session.transcript_revision = revision
            session.transcript_retired = retired
            session.turns = [] if retired else json.loads(json.dumps(turns))
            if touch:
                self._touch_session(session)
            return True

    def list_turns(
        self,
        *,
        session_id: str,
        user_id: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            session = self._active_session_locked(session_id)
            if session is None:
                return []
            if user_id is not None and session.user_id != user_id:
                return []
            return self._recent_turns(session, limit)

    @staticmethod
    def _recent_turns(session: Session, limit: int | None) -> list[dict[str, Any]]:
        """Copy the requested tail without another session lookup or activity update."""
        if limit is None:
            return list(session.turns)
        try:
            safe_limit = int(limit)
        except (TypeError, ValueError):
            return []
        return session.turns[-safe_limit:] if safe_limit > 0 else []

    def update_preferences(
        self,
        *,
        session_id: str,
        user_id: str,
        preferences: dict[str, Any],
    ) -> dict[str, Any]:
        with self._lock:
            session = self._active_session_locked(session_id)
            if session is None or session.user_id != user_id:
                raise ValueError("session not found or ownership mismatch")
            for key, value in (preferences or {}).items():
                if not isinstance(key, str) or not key.strip():
                    continue
                if value is None:
                    session.preferences.pop(key, None)
                else:
                    session.preferences[key] = value
            self._touch_session(session)
            return dict(session.preferences)

    def get_preferences(
        self,
        *,
        session_id: str,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            session = self._active_session_locked(session_id)
            if session is None:
                return {}
            if user_id is not None and session.user_id != user_id:
                return {}
            return dict(session.preferences)

    def list_sessions(
        self,
        *,
        user_id: str,
        persona_id: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            cutoff = self._prune_expired_sessions_locked()
            sessions = []
            for session_id in list(self._by_owner.get(user_id, {})):
                session = self._active_session_locked(session_id, cutoff=cutoff)
                if session is None or session.user_id != user_id:
                    continue
                if persona_id is None or session.persona_id == persona_id:
                    sessions.append(session)
            sessions.sort(key=lambda s: s.updated_at, reverse=True)
            if limit is not None:
                try:
                    safe_limit = max(0, int(limit))
                except (TypeError, ValueError):
                    safe_limit = 0
                sessions = sessions[:safe_limit] if safe_limit else []
            return [
                {
                    "session_id": session.session_id,
                    "persona_id": session.persona_id,
                    "created_at": session.created_at.isoformat(),
                    "updated_at": session.updated_at.isoformat(),
                    "turn_count": len(session.turns),
                    "pending_plan_count": len(session.pending_plans),
                    "preferences": dict(session.preferences),
                }
                for session in sessions
            ]

    def get_session_snapshot(
        self,
        *,
        session_id: str,
        user_id: str,
        limit_turns: int | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            session = self._active_session_locked(session_id)
            if session is None or session.user_id != user_id:
                return None
            turns = self._recent_turns(session, limit_turns)
            return {
                "session_id": session.session_id,
                "persona_id": session.persona_id,
                "created_at": session.created_at.isoformat(),
                "updated_at": session.updated_at.isoformat(),
                "turn_count": len(session.turns),
                "pending_plan_count": len(session.pending_plans),
                "preferences": dict(session.preferences),
                "turns": turns,
            }


_singleton: SessionManager | None = None


def get_session_manager() -> SessionManager:
    global _singleton
    if _singleton is None:
        _singleton = SessionManager()
    return _singleton
