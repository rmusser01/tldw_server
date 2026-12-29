"""ACP Session persistence and admin query service.

Stores session metadata with SQLite-backed persistence via ACPSessionsDB,
enabling session listing, usage tracking, and admin visibility.

The public API (SessionRecord, SessionTokenUsage, async methods) is preserved
while all state is delegated to the SQLite backend.
"""
from __future__ import annotations

import asyncio
import copy
import fnmatch
import threading
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import wraps
from typing import Any, Concatenate, ParamSpec, TypeVar
from weakref import WeakValueDictionary

from anyio import CancelScope
from fastapi import HTTPException
from loguru import logger

from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.core.Usage.pricing_catalog import compute_token_cost, find_model_token_rates


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SessionTokenUsage:
    """Accumulated token usage for a session."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, prompt: int = 0, completion: int = 0) -> None:
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += prompt + completion

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class SessionRecord:
    """Persistent metadata for an ACP session."""
    session_id: str
    user_id: int
    agent_type: str = "custom"
    name: str = ""
    status: str = "active"  # active | closed | error
    cwd: str = ""
    created_at: str = ""
    last_activity_at: str | None = None
    message_count: int = 0
    usage: SessionTokenUsage = field(default_factory=SessionTokenUsage)
    tags: list[str] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    mcp_servers: list[dict[str, Any]] = field(default_factory=list)
    persona_id: str | None = None
    workspace_id: str | None = None
    workspace_group_id: str | None = None
    scope_snapshot_id: str | None = None
    sandbox_session_id: str | None = None
    sandbox_run_id: str | None = None
    policy_snapshot_version: str | None = None
    policy_snapshot_fingerprint: str | None = None
    policy_snapshot_refreshed_at: str | None = None
    policy_summary: dict[str, Any] | None = None
    policy_provenance_summary: dict[str, Any] | None = None
    policy_refresh_error: str | None = None
    bootstrap_ready: bool = True
    needs_bootstrap: bool = False
    # Forking lineage
    forked_from: str | None = None
    ancestry_chain: list[str] = field(default_factory=list)
    # Model used for cost estimation
    model: str | None = None
    # Token budget fields
    token_budget: int | None = None
    auto_terminate_at_budget: bool = False
    budget_exhausted: bool = False

    def to_info_dict(self, *, has_websocket: bool = False) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "agent_type": self.agent_type,
            "name": self.name,
            "status": self.status,
            "created_at": self.created_at,
            "last_activity_at": self.last_activity_at,
            "message_count": self.message_count,
            "usage": self.usage.to_dict(),
            "tags": list(self.tags),
            "has_websocket": has_websocket,
            "persona_id": self.persona_id,
            "workspace_id": self.workspace_id,
            "workspace_group_id": self.workspace_group_id,
            "scope_snapshot_id": self.scope_snapshot_id,
            "sandbox_session_id": self.sandbox_session_id,
            "sandbox_run_id": self.sandbox_run_id,
            "policy_snapshot_version": self.policy_snapshot_version,
            "policy_snapshot_fingerprint": self.policy_snapshot_fingerprint,
            "policy_snapshot_refreshed_at": self.policy_snapshot_refreshed_at,
            "policy_summary": self.policy_summary,
            "policy_provenance_summary": self.policy_provenance_summary,
            "policy_refresh_error": self.policy_refresh_error,
            "forked_from": self.forked_from,
            "ancestry_chain": list(self.ancestry_chain),
            "model": self.model,
            "estimated_cost_usd": compute_token_cost(
                model=self.model,
                prompt_tokens=self.usage.prompt_tokens,
                completion_tokens=self.usage.completion_tokens,
            ),
            "token_budget": self.token_budget,
            "auto_terminate_at_budget": self.auto_terminate_at_budget,
            "budget_exhausted": self.budget_exhausted,
            "budget_remaining": (
                max(0, self.token_budget - self.usage.total_tokens)
                if self.token_budget is not None
                else None
            ),
        }

    def to_detail_dict(
        self,
        *,
        has_websocket: bool = False,
        fork_lineage: list[str] | None = None,
    ) -> dict[str, Any]:
        d = self.to_info_dict(has_websocket=has_websocket)
        d["messages"] = list(self.messages)
        d["cwd"] = self.cwd
        d["fork_lineage"] = fork_lineage or []
        return d


# Re-use the canonical implementation from the DB layer
_normalize_text_content = ACPSessionsDB._normalize_text_content


def _normalize_prompt_messages(prompt: list[dict[str, Any]], timestamp: str) -> tuple[list[dict[str, Any]], bool]:
    entries: list[dict[str, Any]] = []
    bootstrap_ready = True
    for item in prompt:
        role = "user"
        if isinstance(item, dict):
            role = str(item.get("role") or "user")
            content = _normalize_text_content(item.get("content"))
            entry: dict[str, Any] = {"role": role, "content": content, "timestamp": timestamp}
            entry["raw_prompt"] = copy.deepcopy(item)
        else:
            content = None
            entry = {"role": role, "content": None, "timestamp": timestamp, "raw_prompt": copy.deepcopy(item)}
        if content is None:
            bootstrap_ready = False
        entries.append(entry)
    return entries, bootstrap_ready


def _normalize_result_message(
    result: dict[str, Any], timestamp: str, assistant_text: str | None = None,
) -> tuple[dict[str, Any], bool]:
    content = ACPSessionsDB.select_assistant_text(result, assistant_text)
    entry: dict[str, Any] = {
        "role": "assistant",
        "content": content,
        "timestamp": timestamp,
        "raw_result": copy.deepcopy(result),
    }
    return entry, bool(content.strip())


def _messages_bootstrap_ready(messages: list[dict[str, Any]]) -> bool:
    for message in messages:
        if not isinstance(message, dict):
            return False
        role = str(message.get("role") or "").strip()
        content = message.get("content")
        if not role or not isinstance(content, str) or not content.strip():
            return False
    return True


# ---------------------------------------------------------------------------
# Permission Policy store
# ---------------------------------------------------------------------------

def _policy_scope_id(value: str | int | None) -> int | None:
    """Convert ACP's numeric TEXT to an admin scope without treating opaque IDs as global."""
    if value is None:
        return None
    text = str(value).strip()
    digits = text[1:] if text.startswith(("+", "-")) else text
    if not digits.isascii() or not digits.isdecimal():
        raise ValueError("Invalid numeric ACP permission scope")
    return int(text)


@dataclass
class PermissionPolicyRule:
    tool_pattern: str
    tier: str  # auto | batch | individual


@dataclass
class PermissionPolicy:
    id: int
    name: str
    description: str = ""
    rules: list[PermissionPolicyRule] = field(default_factory=list)
    org_id: int | None = None
    team_id: int | None = None
    priority: int = 0
    created_at: str = ""
    updated_at: str | None = None


# ---------------------------------------------------------------------------
# Agent Config store
# ---------------------------------------------------------------------------

@dataclass
class AgentConfig:
    id: int
    type: str
    name: str
    description: str = ""
    system_prompt: str | None = None
    allowed_tools: list[str] | None = None
    denied_tools: list[str] | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    requires_api_key: str | None = None
    org_id: int | None = None
    team_id: int | None = None
    enabled: bool = True
    created_at: str = ""
    updated_at: str | None = None
    default_token_budget: int | None = None
    default_auto_terminate_at_budget: bool = True
    max_token_budget: int | None = None

    def to_dict(self) -> dict[str, Any]:
        import os
        is_configured = True
        if self.requires_api_key:
            is_configured = bool(os.getenv(self.requires_api_key, ""))
        return {
            "id": self.id,
            "type": self.type,
            "name": self.name,
            "description": self.description,
            "system_prompt": self.system_prompt,
            "allowed_tools": self.allowed_tools,
            "denied_tools": self.denied_tools,
            "parameters": dict(self.parameters),
            "requires_api_key": self.requires_api_key,
            "org_id": self.org_id,
            "team_id": self.team_id,
            "enabled": self.enabled,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "is_configured": is_configured,
            "default_token_budget": self.default_token_budget,
            "default_auto_terminate_at_budget": self.default_auto_terminate_at_budget,
            "max_token_budget": self.max_token_budget,
        }


# ---------------------------------------------------------------------------
# Singleton session store
# ---------------------------------------------------------------------------

_P = ParamSpec("_P")
_R = TypeVar("_R")


def _storage_worker(
    *, creates_session: bool = False,
) -> Callable[
    [Callable[Concatenate[ACPSessionStore, _P], _R]],
    Callable[Concatenate[ACPSessionStore, _P], Coroutine[Any, Any, _R]],
]:
    """Keep a complete SQLite operation, including conversion, on one worker."""

    def decorate(
        operation: Callable[Concatenate[ACPSessionStore, _P], _R],
    ) -> Callable[Concatenate[ACPSessionStore, _P], Coroutine[Any, Any, _R]]:
        @wraps(operation)
        async def run(store: ACPSessionStore, /, *args: _P.args, **kwargs: _P.kwargs) -> _R:
            def execute() -> _R:
                try:
                    return operation(store, *args, **kwargs)
                except BaseException:
                    # Never return a worker with a failed transaction to the pool.
                    store._db.close()
                    raise

            worker = asyncio.create_task(asyncio.to_thread(execute))
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                # SQLite cannot be cancelled mid-write. Drain before releasing
                # any session lock or returning control to runtime cleanup.
                with CancelScope(shield=True):
                    await store._finish_cancelled(worker, creates_session=creates_session)
                raise

        return run

    return decorate


class ACPSessionStore:
    """SQLite-backed session metadata store with query capabilities.

    Delegates all persistent state to an ``ACPSessionsDB`` instance while
    preserving the original async public API.
    """

    def __init__(self, db: ACPSessionsDB | None = None) -> None:
        if db is None:
            self._db = ACPSessionsDB()
        else:
            self._db = db
        self._session_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        # Session TTL cleanup task
        self._cleanup_task: asyncio.Task | None = None
        # Quotas (loaded from config on first use)
        self._session_ttl_seconds: int = 86400
        self._max_concurrent_per_user: int = 5
        self._max_tokens_per_session: int = 1_000_000
        self._max_session_duration_seconds: int = 14400
        self._session_retention_days: int = 30
        self._audit_retention_days: int = 30

    async def _finish_cancelled(self, worker: asyncio.Task[Any], *, creates_session: bool) -> None:
        """Allow commit or rollback and retire any newly orphaned session."""
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if worker.cancelled():
            return
        if worker.exception() is not None:
            logger.warning("ACP storage operation failed during cancellation")
        elif creates_session and (record := worker.result()) is not None:
            await self.close_session(record.session_id)

    def _session_lock(self, session_id: str) -> asyncio.Lock:
        """Order related transcript operations without queuing unrelated sessions."""
        return self._session_locks.setdefault(session_id, asyncio.Lock())

    def get_db(self) -> ACPSessionsDB:
        """Return the underlying database instance."""
        return self._db

    @_storage_worker()
    def get_close_state(self, session_id: str) -> tuple[SessionRecord | None, dict[str, Any] | None]:
        """Read session metadata and any runner acknowledgement without loading messages."""
        session, receipt = self._db.get_close_state(session_id)
        return self._dict_to_record(session) if session else None, receipt

    @_storage_worker()
    def acknowledge_close(
        self,
        session_id: str,
        owner_user_id: int,
        created_at: str | None,
        action: str,
        actor_id: int,
    ) -> dict[str, Any]:
        """Persist the runner's acknowledgement independently of final status."""
        return self._db.acknowledge_close(session_id, owner_user_id, created_at, action, actor_id)

    @_storage_worker()
    def finish_acknowledged_close(self, session_id: str, receipt: dict[str, Any]) -> bool:
        """Return whether this caller transitioned the acknowledged session to closed."""
        return self._db.finish_acknowledged_close(session_id, receipt)

    # ------------------------------------------------------------------
    # Internal helpers — convert DB dicts to public dataclasses
    # ------------------------------------------------------------------

    def _db_messages_to_record_messages(self, db_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert DB message rows to the SessionRecord.messages format.

        DB stores a single ``raw_data`` column; the public API expects
        ``raw_prompt`` for user messages and ``raw_result`` for assistant
        messages.
        """
        result: list[dict[str, Any]] = []
        for msg in db_messages:
            content = msg.get("content")
            # The DB stores empty string for non-normalizable content;
            # the public API expects None in that case.
            if isinstance(content, str) and not content.strip():
                content = None
            entry: dict[str, Any] = {
                "role": msg["role"],
                "content": content,
                "timestamp": msg.get("timestamp", ""),
            }
            raw = msg.get("raw_data")
            if msg["role"] == "assistant":
                entry["raw_result"] = raw
            else:
                entry["raw_prompt"] = raw
            result.append(entry)
        return result

    def _dict_to_record(
        self,
        d: dict[str, Any],
        messages: list[dict[str, Any]] | None = None,
    ) -> SessionRecord:
        """Convert a DB session dict to a ``SessionRecord`` dataclass."""
        usage = SessionTokenUsage(
            prompt_tokens=d.get("prompt_tokens", 0),
            completion_tokens=d.get("completion_tokens", 0),
            total_tokens=d.get("total_tokens", 0),
        )
        return SessionRecord(
            session_id=d["session_id"],
            user_id=d["user_id"],
            agent_type=d.get("agent_type", "custom"),
            name=d.get("name", ""),
            status=d.get("status", "active"),
            cwd=d.get("cwd", ""),
            created_at=d.get("created_at", ""),
            last_activity_at=d.get("last_activity_at"),
            message_count=d.get("message_count", 0),
            usage=usage,
            tags=d.get("tags", []),
            messages=messages or [],
            mcp_servers=d.get("mcp_servers", []),
            persona_id=d.get("persona_id"),
            workspace_id=d.get("workspace_id"),
            workspace_group_id=d.get("workspace_group_id"),
            scope_snapshot_id=d.get("scope_snapshot_id"),
            sandbox_session_id=d.get("sandbox_session_id"),
            sandbox_run_id=d.get("sandbox_run_id"),
            policy_snapshot_version=d.get("policy_snapshot_version"),
            policy_snapshot_fingerprint=d.get("policy_snapshot_fingerprint"),
            policy_snapshot_refreshed_at=d.get("policy_snapshot_refreshed_at"),
            policy_summary=d.get("policy_summary"),
            policy_provenance_summary=d.get("policy_provenance_summary"),
            policy_refresh_error=d.get("policy_refresh_error"),
            bootstrap_ready=d.get("bootstrap_ready", True),
            needs_bootstrap=d.get("needs_bootstrap", False),
            forked_from=d.get("forked_from"),
            ancestry_chain=d.get("ancestry_chain_json") or [],
            model=d.get("model"),
            token_budget=d.get("token_budget"),
            auto_terminate_at_budget=d.get("auto_terminate_at_budget", False),
            budget_exhausted=d.get("budget_exhausted", False),
        )

    # ------------------------------------------------------------------
    # Quota configuration
    # ------------------------------------------------------------------

    def configure_quotas(
        self,
        session_ttl_seconds: int = 86400,
        max_concurrent_per_user: int = 5,
        max_tokens_per_session: int = 1_000_000,
        max_session_duration_seconds: int = 14400,
    ) -> None:
        """Set quota limits from config."""
        self._session_ttl_seconds = session_ttl_seconds
        self._max_concurrent_per_user = max_concurrent_per_user
        self._max_tokens_per_session = max_tokens_per_session
        self._max_session_duration_seconds = max_session_duration_seconds
        self._db.configure_quotas(
            max_concurrent_per_user=max_concurrent_per_user,
            max_tokens_per_session=max_tokens_per_session,
            session_ttl_seconds=session_ttl_seconds,
            max_session_duration_seconds=max_session_duration_seconds,
        )

    def configure_retention(
        self,
        *,
        session_retention_days: int = 30,
        audit_retention_days: int = 30,
    ) -> None:
        """Set ACP hard-delete retention windows."""
        self._session_retention_days = int(session_retention_days)
        self._audit_retention_days = max(0, int(audit_retention_days))

    def start_cleanup_task(self) -> None:
        """Start background task to evict expired sessions."""
        if self._cleanup_task is None or self._cleanup_task.done():
            self._cleanup_task = asyncio.ensure_future(self._cleanup_loop())

    def stop_cleanup_task(self) -> None:
        """Cancel the cleanup background task."""
        if self._cleanup_task and not self._cleanup_task.done():
            self._cleanup_task.cancel()
            self._cleanup_task = None

    async def _cleanup_loop(self) -> None:
        """Periodically evict expired sessions and enforce retention."""
        while True:
            try:
                await asyncio.sleep(300)  # Check every 5 minutes
                await self.run_retention_maintenance()
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error("ACP session cleanup error: {}", exc)
                await asyncio.sleep(60)

    @_storage_worker()
    def _evict_expired_sessions(self) -> int:
        """Evict sessions past TTL or max duration. Returns count evicted."""
        return self._db.evict_expired_sessions()

    @_storage_worker()
    def run_retention_maintenance(self, *, audit_db: Any | None = None) -> dict[str, int]:
        """Enforce ACP TTL and hard-delete retention policies."""
        sessions_evicted = self._db.evict_expired_sessions()
        sessions_purged = self._db.purge_retained_sessions(
            retention_days=self._session_retention_days,
        )
        if audit_db is None:
            from tldw_Server_API.app.core.DB_Management.ACP_Audit_DB import get_acp_audit_db

            audit_db = get_acp_audit_db(retention_days=self._audit_retention_days)
        audit_db.flush()
        audit_events_purged = audit_db.purge_old_events()
        return {
            "sessions_evicted": int(sessions_evicted),
            "sessions_purged": int(sessions_purged),
            "audit_events_purged": int(audit_events_purged),
        }

    @_storage_worker()
    def check_session_quota(self, user_id: int) -> dict[str, Any] | None:
        """Check if user can create a new session. Returns None if ok, or error dict."""
        return self._db.check_session_quota(user_id)

    @_storage_worker()
    def check_token_quota(self, session_id: str) -> dict[str, Any] | None:
        """Check if a session has exceeded its token quota. Returns None if ok."""
        return self._db.check_token_quota(session_id)

    @_storage_worker()
    def get_quota_status(self, user_id: int, session_id: str | None = None) -> dict[str, Any]:
        """Get current quota usage for a user/session."""
        result = self._db.get_quota_status(user_id, session_id=session_id)
        # Add TTL fields that the DB layer doesn't include
        result["session_ttl_seconds"] = self._session_ttl_seconds
        result["max_session_duration_seconds"] = self._max_session_duration_seconds
        return result

    # -- Session CRUD -------------------------------------------------------

    @_storage_worker(creates_session=True)
    def register_session(
        self,
        session_id: str,
        user_id: int,
        agent_type: str = "custom",
        name: str = "",
        cwd: str = "",
        tags: list[str] | None = None,
        mcp_servers: list[dict[str, Any]] | None = None,
        persona_id: str | None = None,
        workspace_id: str | None = None,
        workspace_group_id: str | None = None,
        scope_snapshot_id: str | None = None,
        sandbox_session_id: str | None = None,
        sandbox_run_id: str | None = None,
        policy_snapshot_version: str | None = None,
        policy_snapshot_fingerprint: str | None = None,
        policy_snapshot_refreshed_at: str | None = None,
        policy_summary: dict[str, Any] | None = None,
        policy_provenance_summary: dict[str, Any] | None = None,
        policy_refresh_error: str | None = None,
        forked_from: str | None = None,
        model: str | None = None,
        token_budget: int | None = None,
        auto_terminate_at_budget: bool = False,
        *,
        enforce_quota: bool = False,
    ) -> SessionRecord:
        d = self._db.register_session(
            session_id=session_id,
            user_id=user_id,
            agent_type=agent_type,
            name=name,
            cwd=cwd,
            tags=tags,
            mcp_servers=mcp_servers,
            persona_id=persona_id,
            workspace_id=workspace_id,
            workspace_group_id=workspace_group_id,
            scope_snapshot_id=scope_snapshot_id,
            sandbox_session_id=sandbox_session_id,
            sandbox_run_id=sandbox_run_id,
            policy_snapshot_version=policy_snapshot_version,
            policy_snapshot_fingerprint=policy_snapshot_fingerprint,
            policy_snapshot_refreshed_at=policy_snapshot_refreshed_at,
            policy_summary=policy_summary,
            policy_provenance_summary=policy_provenance_summary,
            policy_refresh_error=policy_refresh_error,
            forked_from=forked_from,
            model=model,
            token_budget=token_budget,
            auto_terminate_at_budget=auto_terminate_at_budget,
            enforce_quota=enforce_quota,
        )
        logger.debug("Registered ACP session {} for user {}", session_id, user_id)
        return self._dict_to_record(d)

    @_storage_worker()
    def update_session_budget(
        self,
        session_id: str,
        token_budget: int | None,
        auto_terminate_at_budget: bool,
    ) -> SessionRecord | None:
        """Update the token budget for a session. Returns updated record or None."""
        updated = self._db.update_session_budget(
            session_id, token_budget, auto_terminate_at_budget,
        )
        if not updated:
            return None
        return self._read_session(session_id, include_messages=True)

    @_storage_worker()
    def check_and_enforce_budget(self, session_id: str) -> bool:
        """Check if session has exceeded its token budget.

        Returns True if the session was terminated due to budget exhaustion.
        """
        return self._db.check_budget_and_terminate(session_id)

    @_storage_worker()
    def update_policy_snapshot_state(
        self,
        session_id: str,
        *,
        policy_snapshot_version: str | None,
        policy_snapshot_fingerprint: str | None,
        policy_snapshot_refreshed_at: str | None,
        policy_summary: dict[str, Any] | None,
        policy_provenance_summary: dict[str, Any] | None,
        policy_refresh_error: str | None,
    ) -> SessionRecord | None:
        self._db.update_policy_snapshot_state(
            session_id,
            policy_snapshot_version=policy_snapshot_version,
            policy_snapshot_fingerprint=policy_snapshot_fingerprint,
            policy_snapshot_refreshed_at=policy_snapshot_refreshed_at,
            policy_summary=policy_summary,
            policy_provenance_summary=policy_provenance_summary,
            policy_refresh_error=policy_refresh_error,
        )
        return self._read_session(session_id, include_messages=False)

    @_storage_worker()
    def close_session(self, session_id: str) -> None:
        self._db.close_session(session_id)

    async def record_prompt(
        self,
        session_id: str,
        prompt: list[dict[str, Any]],
        result: dict[str, Any],
        *, assistant_text: str | None = None,
    ) -> SessionTokenUsage | None:
        """Record a prompt+response exchange and accumulate token usage."""
        async with self._session_lock(session_id):
            return await self._record_prompt(session_id, prompt, result, assistant_text=assistant_text)

    @_storage_worker()
    def _record_prompt(
        self,
        session_id: str,
        prompt: list[dict[str, Any]],
        result: dict[str, Any],
        *, assistant_text: str | None = None,
    ) -> SessionTokenUsage | None:
        """Record a prompt+response exchange and accumulate token usage."""
        # 1. Persist to DB
        usage_dict = self._db.record_prompt(session_id, prompt, result, assistant_text=assistant_text)
        if usage_dict is None:
            return None

        # 2. Handle bootstrap_ready tracking (DB doesn't track this)
        now = datetime.now(timezone.utc).isoformat()
        _, prompt_bootstrap_ready = _normalize_prompt_messages(prompt, now)
        _, result_bootstrap_ready = _normalize_result_message(result, now, assistant_text)

        if not (prompt_bootstrap_ready and result_bootstrap_ready):
            self._db.set_bootstrap_ready(session_id, False)

        return SessionTokenUsage(
            prompt_tokens=usage_dict["prompt_tokens"],
            completion_tokens=usage_dict["completion_tokens"],
            total_tokens=usage_dict["total_tokens"],
        )

    @_storage_worker()
    def get_session_metadata(self, session_id: str) -> SessionRecord | None:
        """Read counters, policy and ownership without fetching the transcript."""
        return self._read_session(session_id, include_messages=False)

    @_storage_worker()
    def get_session(self, session_id: str) -> SessionRecord | None:
        """Load a full session for transcript consumers."""
        return self._read_session(session_id, include_messages=True)

    def _read_session(self, session_id: str, *, include_messages: bool) -> SessionRecord | None:
        d = self._db.get_session(session_id)
        if d is None:
            return None
        if not include_messages:
            return self._dict_to_record(d)
        db_messages = self._db.get_messages(session_id)
        messages = self._db_messages_to_record_messages(db_messages)
        return self._dict_to_record(d, messages)

    @_storage_worker()
    def get_fork_lineage(self, session_id: str, *, max_depth: int = 50) -> list[str]:
        """Walk the forked_from chain and return ancestor session IDs (oldest first)."""
        return self._db.get_fork_lineage(session_id, max_depth=max_depth)

    async def build_bootstrap_prompt(
        self,
        session_id: str,
        prompt: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], bool]:
        async with self._session_lock(session_id):
            return await self._build_bootstrap_prompt(session_id, prompt)

    @_storage_worker()
    def _build_bootstrap_prompt(
        self,
        session_id: str,
        prompt: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], bool]:
        d = self._db.get_session(session_id)
        if d is None or not d.get("needs_bootstrap"):
            return copy.deepcopy(prompt), False

        db_messages = self._db.get_messages(session_id)
        messages = self._db_messages_to_record_messages(db_messages)

        if not _messages_bootstrap_ready(messages):
            self._db.set_bootstrap_ready(session_id, False)
            raise ValueError("fork_not_resumable")

        bootstrap_prompt = [
            {"role": str(msg["role"]), "content": str(msg["content"])}
            for msg in messages
        ]
        return bootstrap_prompt + copy.deepcopy(prompt), True

    @_storage_worker()
    def clear_bootstrap(self, session_id: str) -> None:
        self._db.clear_needs_bootstrap(session_id)

    @_storage_worker()
    def list_sessions(
        self,
        *,
        user_id: int | None = None,
        status: str | None = None,
        agent_type: str | None = None,
        workspace_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[SessionRecord], int]:
        """List sessions with optional filters. Returns (records, total_count)."""
        rows, total = self._db.list_sessions(
            user_id=user_id, status=status, agent_type=agent_type,
            workspace_id=workspace_id,
            limit=limit, offset=offset,
        )
        records = [self._dict_to_record(d) for d in rows]
        return records, total

    async def list_sessions_with_messages_since(
        self,
        *,
        since: datetime,
        page_size: int = 1000,
    ) -> list[SessionRecord]:
        """List sessions in the lookback window with messages batch-loaded."""
        return await asyncio.to_thread(
            self._list_sessions_with_messages_since_sync,
            since,
            page_size,
        )

    def _list_sessions_with_messages_since_sync(
        self,
        since: datetime,
        page_size: int,
    ) -> list[SessionRecord]:
        """Synchronously page filtered sessions and batch-load messages."""
        from tldw_Server_API.app.core.Agent_Client_Protocol.execution_health import (
            session_within_range,
        )

        if since.tzinfo:
            since_iso = since.astimezone(timezone.utc).isoformat()
        else:
            since_iso = since.replace(tzinfo=timezone.utc).isoformat()
        safe_page_size = max(1, min(int(page_size), 1000))
        offset = 0
        rows_in_range: list[dict[str, Any]] = []

        while True:
            rows, total = self._db.list_sessions_since(
                since_iso=since_iso,
                limit=safe_page_size,
                offset=offset,
            )
            if not rows:
                break
            rows_in_range.extend(row for row in rows if session_within_range(row, since=since))
            offset += len(rows)
            if offset >= total:
                break

        messages_by_id = self._db.get_messages_for_sessions([
            str(row["session_id"]) for row in rows_in_range
        ])
        return [
            self._dict_to_record(
                row,
                self._db_messages_to_record_messages(
                    messages_by_id.get(str(row["session_id"]), []),
                ),
            )
            for row in rows_in_range
        ]

    @_storage_worker()
    def get_agent_usage_stats(self, *, range_days: int = 7) -> list[dict[str, Any]]:
        """Return per-agent aggregated token usage for the last *range_days* days."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=range_days)).isoformat()
        rows = self._db.get_agent_usage_stats(since_iso=cutoff, by_model=True)
        agents: dict[str, dict[str, Any]] = {}
        counts = ("invocation_count", "prompt_tokens", "completion_tokens", "total_tokens", "error_count")
        for row in rows:
            name = row["agent_type"]
            agent = agents.setdefault(
                name, {"agent_type": name, **dict.fromkeys(counts, 0), "estimated_cost_usd": 0.0}
            )
            for key in counts:
                agent[key] += row[key]
            if row["incomplete_tokens"]:
                agent["estimated_cost_usd"] = None
            if agent["estimated_cost_usd"] is None or not row["total_tokens"]:
                continue
            rates = find_model_token_rates(row["cost_model"], exact_only=True)
            if rates is None:
                agent["estimated_cost_usd"] = None
            else:
                agent["estimated_cost_usd"] += (
                    row["prompt_tokens"] * rates[0] + row["completion_tokens"] * rates[1]
                ) / 1000
        for agent in agents.values():
            agent["avg_tokens_per_session"] = agent["total_tokens"] / agent["invocation_count"]
            if agent["estimated_cost_usd"] is not None:
                agent["estimated_cost_usd"] = round(agent["estimated_cost_usd"], 6)
        return sorted(agents.values(), key=lambda agent: (-agent["total_tokens"], agent["agent_type"]))

    async def fork_session(
        self,
        source_session_id: str,
        new_session_id: str,
        message_index: int,
        user_id: int,
        name: str | None = None,
    ) -> SessionRecord | None:
        """Fork a session, copying messages up to message_index."""
        async with self._session_lock(source_session_id):
            return await self._fork_session(source_session_id, new_session_id, message_index, user_id, name)

    @_storage_worker(creates_session=True)
    def _fork_session(
        self,
        source_session_id: str,
        new_session_id: str,
        message_index: int,
        user_id: int,
        name: str | None = None,
    ) -> SessionRecord | None:
        """Fork a session, copying messages up to message_index."""
        with self._db.fork_session_transaction(
            source_session_id, new_session_id, message_index, user_id, name,
        ) as child:
            if child is None:
                return None
            messages = self._db_messages_to_record_messages(self._db.get_messages(new_session_id))
            if not _messages_bootstrap_ready(messages):
                self._db.set_bootstrap_ready(new_session_id, False)
                child["bootstrap_ready"] = False
            return self._dict_to_record(child, messages)

    # -- Aggregation --------------------------------------------------------

    async def get_realtime_stats(self) -> dict[str, Any]:
        """Fetch the dashboard counters without loading historical sessions or pricing."""
        return await asyncio.to_thread(self._db.get_realtime_stats)

    @_storage_worker()
    def get_agent_metrics(self) -> list[dict[str, Any]]:
        """Aggregate session metrics per agent type.

        Delegates to the SQLite backend for an efficient GROUP BY query,
        then enriches each entry with ``total_estimated_cost_usd`` computed
        from per-session model and token counts via the pricing catalog.
        """
        metrics = self._db.aggregate_metrics_by_agent()

        # Compute per-session costs and aggregate by agent_type
        cost_by_agent: dict[str, float] = {}
        try:
            for row in self._db.get_session_cost_data():
                cost = compute_token_cost(
                    model=row.get("model"),
                    prompt_tokens=row.get("prompt_tokens", 0) or 0,
                    completion_tokens=row.get("completion_tokens", 0) or 0,
                )
                if cost is not None:
                    agent = row.get("agent_type", "custom")
                    cost_by_agent[agent] = cost_by_agent.get(agent, 0.0) + cost
        except Exception as exc:
            logger.warning("Failed to compute agent cost metrics: {}", exc)

        for m in metrics:
            agent = m["agent_type"]
            total_cost = cost_by_agent.get(agent)
            m["total_estimated_cost_usd"] = round(total_cost, 6) if total_cost else None

        return metrics

    # -- Run history queries ------------------------------------------------

    @_storage_worker()
    def list_runs(
        self,
        *,
        user_id: int | None = None,
        status: str | None = None,
        agent_type: str | None = None,
        from_date: str | None = None,
        to_date: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Query session records with filters. Returns paged results."""
        rows, total = self._db.list_runs(
            user_id=user_id,
            status=status,
            agent_type=agent_type,
            from_date=from_date,
            to_date=to_date,
            limit=limit,
            offset=offset,
        )
        records = [self._dict_to_record(d) for d in rows]
        items = [rec.to_info_dict() for rec in records]
        return {
            "items": items,
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    @_storage_worker()
    def aggregate_runs(
        self,
        *,
        user_id: int | None = None,
        from_date: str | None = None,
        to_date: str | None = None,
    ) -> dict[str, Any]:
        """Aggregate token usage and costs across sessions."""
        agg = self._db.aggregate_runs(
            user_id=user_id,
            from_date=from_date,
            to_date=to_date,
        )

        # Compute estimated total cost from per-session data using Decimal
        # to avoid floating-point accumulation errors.
        from decimal import Decimal

        estimated_cost: float | None = None
        cost_rows = agg.pop("_cost_rows", [])
        try:
            total_cost = Decimal("0")
            has_any_cost = False
            for row in cost_rows:
                cost = compute_token_cost(
                    model=row.get("model"),
                    prompt_tokens=row.get("prompt_tokens", 0) or 0,
                    completion_tokens=row.get("completion_tokens", 0) or 0,
                )
                if cost is not None:
                    total_cost += Decimal(str(cost))
                    has_any_cost = True
            if has_any_cost:
                estimated_cost = float(total_cost.quantize(Decimal("0.000001")))
        except Exception as exc:
            logger.warning("Failed to compute aggregate cost: {}", exc)

        agg["estimated_cost_usd"] = estimated_cost
        return agg

    # -- Agent Config CRUD --------------------------------------------------

    @_storage_worker()
    def create_agent_config(self, data: dict[str, Any]) -> AgentConfig:
        """Persist an admin configuration separately from the ACP runtime registry."""
        created_at = datetime.now(timezone.utc).isoformat()
        config = AgentConfig(id=0, created_at=created_at, **data)
        config.id = self._db.create_admin_agent_config(data, created_at)
        return config

    @_storage_worker()
    def update_agent_config(self, config_id: int, data: dict[str, Any]) -> AgentConfig | None:
        """Replace only supplied operator-editable settings in the shared database."""
        settings = {
            key: value for key, value in data.items()
            if key in AgentConfig.__dataclass_fields__ and key not in {"id", "created_at", "updated_at"}
        }
        row = self._db.update_admin_agent_config(config_id, settings)
        return AgentConfig(**row) if row is not None else None

    @_storage_worker()
    def delete_agent_config(self, config_id: int) -> bool:
        """Delete the shared editor configuration by its stable ID."""
        return self._db.delete_admin_agent_config(config_id)

    @_storage_worker()
    def get_agent_config(self, config_id: int) -> AgentConfig | None:
        """Read an editor configuration from the shared database."""
        row = self._db.get_admin_agent_config(config_id)
        return AgentConfig(**row) if row is not None else None

    @_storage_worker()
    def list_agent_configs(
        self,
        *,
        org_id: int | None = None,
        team_id: int | None = None,
        enabled_only: bool = False,
    ) -> list[AgentConfig]:
        """Read applicable configurations in creation order."""
        rows = self._db.list_admin_agent_configs(org_id, team_id, enabled_only)
        return [AgentConfig(**row) for row in rows]

    # -- Permission Policy CRUD --------------------------------------------

    @_storage_worker()
    def create_permission_policy(self, data: dict[str, Any]) -> PermissionPolicy:
        import json as _json
        rules_raw = data.get("rules", [])
        rules_json = _json.dumps(rules_raw)
        policy_id = self._db.create_permission_policy(
            name=data["name"],
            rules_json=rules_json,
            priority=data.get("priority", 0),
            description=data.get("description", ""),
            org_id=data.get("org_id"),
            team_id=data.get("team_id"),
        )
        row = self._db.get_permission_policy(policy_id)
        return self._db_row_to_permission_policy(row)  # type: ignore[arg-type]

    @_storage_worker()
    def update_permission_policy(self, policy_id: int, data: dict[str, Any]) -> PermissionPolicy | None:
        import json as _json
        kwargs: dict[str, Any] = {}
        for key in ("name", "description", "org_id", "team_id", "priority"):
            if key in data:
                kwargs[key] = data[key]
        if "rules" in data:
            kwargs["rules_json"] = _json.dumps(data["rules"])
        if not kwargs:
            row = self._db.get_permission_policy(policy_id)
            if row is None:
                return None
            return self._db_row_to_permission_policy(row)
        updated = self._db.update_permission_policy(policy_id, **kwargs)
        if not updated:
            return None
        row = self._db.get_permission_policy(policy_id)
        if row is None:
            return None
        return self._db_row_to_permission_policy(row)

    @_storage_worker()
    def delete_permission_policy(self, policy_id: int) -> bool:
        return self._db.delete_permission_policy(policy_id)

    @_storage_worker()
    def list_permission_policies(
        self,
        *,
        org_id: int | None = None,
        team_id: int | None = None,
    ) -> list[PermissionPolicy]:
        rows = self._db.list_permission_policies()
        results: list[PermissionPolicy] = []
        for row in rows:
            try:
                pol = self._db_row_to_permission_policy(row)
            except ValueError:
                # The DB also accepts opaque scopes that the integer API cannot represent.
                logger.warning("Skipping ACP permission policy {} with unsupported scope", row["id"])
                continue
            if org_id is not None and pol.org_id is not None and pol.org_id != org_id:
                continue
            if team_id is not None and pol.team_id is not None and pol.team_id != team_id:
                continue
            results.append(pol)
        return results

    def resolve_permission_tier(self, tool_name: str) -> str | None:
        """Consult DB-backed policies to determine a permission tier for a tool.

        Returns None if no policy rule matches (caller should fall back to
        the default heuristic).
        """
        return self._db.resolve_permission_tier(tool_name)

    @staticmethod
    def _db_row_to_permission_policy(row: dict[str, Any]) -> PermissionPolicy:
        """Convert a DB dict row to a PermissionPolicy dataclass."""
        import json as _json
        raw = row.get("rules_json", "[]")
        try:
            rules_list = _json.loads(raw) if isinstance(raw, str) else raw
        except (_json.JSONDecodeError, TypeError):
            rules_list = []
        rules = [
            PermissionPolicyRule(tool_pattern=r.get("tool_pattern", ""), tier=r.get("tier", ""))
            for r in (rules_list or [])
        ]
        return PermissionPolicy(
            id=row["id"],
            name=row["name"],
            description=row.get("description", ""),
            rules=rules,
            org_id=_policy_scope_id(row["org_id"]),
            team_id=_policy_scope_id(row["team_id"]),
            priority=row.get("priority", 0),
            created_at=row.get("created_at", ""),
            updated_at=row.get("updated_at"),
        )


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_store: ACPSessionStore | None = None
_store_lock = asyncio.Lock()


async def get_acp_session_store() -> ACPSessionStore:
    global _store
    if _store is None:
        async with _store_lock:
            if _store is None:
                store = ACPSessionStore()
                # Initialize quotas from ACP config
                try:
                    from tldw_Server_API.app.core.Agent_Client_Protocol.config import load_acp_sandbox_config
                    cfg = load_acp_sandbox_config()
                    store.configure_quotas(
                        session_ttl_seconds=cfg.session_ttl_seconds,
                        max_concurrent_per_user=cfg.max_concurrent_sessions_per_user,
                        max_tokens_per_session=cfg.max_tokens_per_session,
                        max_session_duration_seconds=cfg.max_session_duration_seconds,
                    )
                    store.configure_retention(
                        session_retention_days=cfg.session_retention_days,
                        audit_retention_days=cfg.audit_retention_days,
                    )
                except Exception as exc:
                    logger.warning("Failed to load ACP quota config, using defaults: {}", exc)

                # Wire the agent registry and health monitor with DB
                try:
                    from tldw_Server_API.app.core.Agent_Client_Protocol.agent_registry import (
                        get_agent_registry,
                        set_registry_db,
                    )
                    from tldw_Server_API.app.core.Agent_Client_Protocol.health_monitor import (
                        configure_health_monitor,
                    )

                    set_registry_db(store._db)
                    registry = get_agent_registry()
                    monitor = configure_health_monitor(registry=registry, db=store._db)
                    await monitor.start()
                except Exception as exc:
                    logger.warning("Failed to wire agent registry/health monitor: {}", exc)

                store.start_cleanup_task()
                try:
                    await store.run_retention_maintenance()
                except Exception as exc:
                    logger.warning("Failed to run ACP retention maintenance at startup: {}", exc)
                _store = store
    return _store


_ACP_CLOSE_LOCKS: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
_ACP_RECONCILIATION_LOCK = threading.Lock()
_ACP_RECONCILIATION: OrderedDict[str, dict[str, Any]] = OrderedDict()


def mark_acp_reconciliation(
    *,
    session_id: str,
    status_value: str,
    reason_code: str,
    error: str | None = None,
    max_entries: int = 5000,
) -> dict[str, Any]:
    key = str(session_id)
    payload = {
        "session_id": key,
        "status": str(status_value),
        "reason_code": str(reason_code),
        "error": str(error) if error else None,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    with _ACP_RECONCILIATION_LOCK:
        _ACP_RECONCILIATION.pop(key, None)
        _ACP_RECONCILIATION[key] = payload
        while len(_ACP_RECONCILIATION) > max_entries:
            _ACP_RECONCILIATION.popitem(last=False)
    return dict(payload)


def get_acp_reconciliation(session_id: str) -> dict[str, Any]:
    with _ACP_RECONCILIATION_LOCK:
        existing = _ACP_RECONCILIATION.get(str(session_id))
        if existing:
            return dict(existing)
    return {
        "session_id": str(session_id),
        "status": "not_recorded",
        "reason_code": "not_recorded",
        "error": None,
        "updated_at": None,
    }


def _default_record_audit_event(
    *,
    action: str,
    user_id: int,
    session_id: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    try:
        from tldw_Server_API.app.core.DB_Management.ACP_Audit_DB import get_acp_audit_db

        audit_db = get_acp_audit_db()
        audit_db.record_event(
            action=action,
            user_id=user_id,
            session_id=session_id,
            metadata=dict(metadata or {}),
        )
        audit_db.flush_if_needed(threshold=10)
    except Exception:
        logger.warning("ACP audit persistence failed")


def _close_failure(
    session_id: str,
    actor_id: int,
    action: str,
    metadata: dict[str, Any],
    reason: str,
    code: int,
    *,
    record_audit_event: Callable[..., Any],
    max_entries: int,
) -> HTTPException:
    """Record a bounded failure without echoing runner or storage details."""
    label = "close" if action == "admin_close" else action
    message = f"ACP session {label} failed"
    logger.error("ACP {} failed for user {} ({})", action, actor_id, reason)
    record = mark_acp_reconciliation(
        session_id=session_id,
        status_value="reconcile_failed" if action == "reconcile" else "teardown_failed",
        reason_code=reason,
        error=message,
        max_entries=max_entries,
    )
    record_audit_event(
        action=f"{action}_failed",
        user_id=actor_id,
        session_id=session_id,
        metadata={**metadata, "reason_code": reason},
    )
    return HTTPException(status_code=code, detail=message if label == "close" else record)


async def close_acp_session(
    session_id: str,
    *,
    actor_id: int,
    action: str,
    store_provider: Callable[[], Awaitable[ACPSessionStore]] = get_acp_session_store,
    runner_provider: Callable[[], Awaitable[Any]] | None = None,
    emit_closed_event: Callable[..., Awaitable[Any]] | None = None,
    record_audit_event: Callable[..., Any] | None = None,
    reconciliation_max_entries: Callable[[], int] | None = None,
) -> dict[str, Any]:
    """Close the runner once and retry only the durable write after acknowledgement."""
    async with _ACP_CLOSE_LOCKS.setdefault(session_id, asyncio.Lock()):
        return await _close_session_locked(
            session_id,
            actor_id=actor_id,
            action=action,
            store=await store_provider(),
            runner_provider=runner_provider,
            emit_closed_event=emit_closed_event,
            record_audit_event=record_audit_event or _default_record_audit_event,
            max_entries=reconciliation_max_entries() if reconciliation_max_entries else 5000,
        )


async def _close_session_locked(
    session_id: str,
    *,
    actor_id: int,
    action: str,
    store: ACPSessionStore,
    runner_provider: Callable[[], Awaitable[Any]] | None,
    emit_closed_event: Callable[..., Awaitable[Any]] | None,
    record_audit_event: Callable[..., Any],
    max_entries: int,
) -> dict[str, Any]:
    """Coordinate a single close using a fresh owner check after acquiring the lock."""
    admin = action == "admin_close"
    metadata: dict[str, Any] = {}
    try:
        session, receipt = await store.get_close_state(session_id)
        if (admin and not session) or (not admin and session and session.user_id != actor_id):
            raise HTTPException(status_code=404, detail="session_not_found")
        owner_id = session.user_id if session else actor_id
        metadata["owner_user_id"] = owner_id
        if session and session.status == "closed":
            record_audit_event(action=f"{action}_noop", user_id=actor_id, session_id=session_id, metadata=metadata)
            current = get_acp_reconciliation(session_id)
            if current["status"] in {"teardown_completed", "reconciled"}:
                return current
            restored_status = (
                "reconciled"
                if action == "reconcile" or (receipt and receipt.get("action") == "reconcile")
                else "teardown_completed"
            )
            return mark_acp_reconciliation(
                session_id=session_id,
                status_value=restored_status,
                reason_code="success",
                max_entries=max_entries,
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise _close_failure(
            session_id,
            actor_id,
            action,
            metadata,
            "failed_persistence",
            503,
            record_audit_event=record_audit_event,
            max_entries=max_entries,
        ) from exc

    if receipt is None:
        try:
            if runner_provider is None:
                from tldw_Server_API.app.core.Agent_Client_Protocol.runner_client import get_runner_client

                client = await get_runner_client()
            else:
                client = await runner_provider()
            if not admin:
                verifier = getattr(client, "verify_session_access", None)
                if not callable(verifier) or not await verifier(session_id, owner_id):
                    raise HTTPException(status_code=404, detail="session_not_found")
            mark_acp_reconciliation(
                session_id=session_id,
                status_value="teardown_started",
                reason_code="teardown_requested",
                max_entries=max_entries,
            )
            await client.close_session(session_id)
        except HTTPException:
            raise
        except Exception as exc:
            # ACPProtocolClient wraps an RPC deadline in a transport error.
            if isinstance(exc, TimeoutError) or isinstance(exc.__cause__, TimeoutError):
                raise _close_failure(
                    session_id,
                    actor_id,
                    action,
                    metadata,
                    "timed_out",
                    504,
                    record_audit_event=record_audit_event,
                    max_entries=max_entries,
                ) from exc
            raise _close_failure(
                session_id,
                actor_id,
                action,
                metadata,
                "failed_runtime",
                502,
                record_audit_event=record_audit_event,
                max_entries=max_entries,
            ) from exc

    async def persist_close(session: SessionRecord | None, receipt: dict[str, Any] | None) -> dict[str, Any]:
        """Record the runner reply and publish the transition under the session lock."""
        try:
            if receipt is None:
                created_at = session.created_at if session is not None else None
                receipt = await store.acknowledge_close(session_id, owner_id, created_at, action, actor_id)
            metadata.update(acknowledged_action=receipt["action"], acknowledged_by=receipt["actor_user_id"])
            closed = await store.finish_acknowledged_close(session_id, receipt)
        except Exception as exc:
            raise _close_failure(
                session_id,
                actor_id,
                action,
                metadata,
                "failed_persistence",
                503,
                record_audit_event=record_audit_event,
                max_entries=max_entries,
            ) from exc

        record = mark_acp_reconciliation(
            session_id=session_id,
            status_value="reconciled" if action == "reconcile" else "teardown_completed",
            reason_code="success",
            max_entries=max_entries,
        )
        record_audit_event(
            action=action if closed else f"{action}_noop",
            user_id=actor_id,
            session_id=session_id,
            metadata=metadata,
        )
        if closed and emit_closed_event is not None:
            await emit_closed_event(
                "acp_session_closed", {"session_id": session_id, "user_id": owner_id}, category="acp"
            )
        return record

    # The runner has replied. Keep the lock until a retry can see the receipt
    # and the caller that committed the transition has published its event.
    finalization = asyncio.create_task(persist_close(session, receipt))
    try:
        return await asyncio.shield(finalization)
    except asyncio.CancelledError:
        with CancelScope(shield=True):
            while not finalization.done():
                try:
                    await asyncio.shield(finalization)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
        if not finalization.cancelled() and finalization.exception() is not None:
            logger.error("ACP close finalization failed after caller cancellation")
        raise
