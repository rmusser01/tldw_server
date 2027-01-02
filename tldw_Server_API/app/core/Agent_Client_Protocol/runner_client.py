from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import json
import sqlite3
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Coroutine
from dataclasses import dataclass, field
from typing import Any, Callable

from loguru import logger

from tldw_Server_API.app.core.Agent_Client_Protocol.config import (
    ACPRunnerConfig,
    load_acp_runner_config,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.hardening import (
    ACP_STREAM_BUFFER_MAX_BYTES,
    bounded_session_update_payload,
    make_session_update_queue,
    prepare_mcp_servers_for_session,
    validate_acp_session_launch_inputs,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.permission_decision_service import PermissionDecisionService
from tldw_Server_API.app.core.Agent_Client_Protocol.permission_tiers import determine_permission_tier
from tldw_Server_API.app.core.Agent_Client_Protocol.policy_conditions import snapshot_conditions_match
from tldw_Server_API.app.core.Agent_Client_Protocol.prompt_utils import normalize_prompt_content
from tldw_Server_API.app.core.Agent_Client_Protocol.stdio_client import (
    ACPMessage,
    ACPResponseError,
    ACPStdioClient,
)
from tldw_Server_API.app.core.AuthNZ.database import await_cancellation_safe_cleanup
from tldw_Server_API.app.services.acp_runtime_policy_service import (
    ACPRuntimePolicyService,
    ACPRuntimePolicySnapshot,
)

# Permission timeout in seconds (5 minutes)
PERMISSION_TIMEOUT_SECONDS = 300
_POLICY_RECHECK_SECONDS = 5.0
_policy_clock = time.monotonic

_ACP_GOVERNANCE_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    KeyError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    json.JSONDecodeError,
)


def _is_method_not_found_error(exc: ACPResponseError, method: str) -> bool:
    if getattr(exc, "code", None) == -32601:
        return True
    message = str(exc).lower()
    return (
        "method not found" in message
        or "-32601" in message
        or ("not supported" in message and method.lower() in message)
    )


async def _call_session_close_with_fallback(client: Any, session_id: str) -> None:
    params = {"sessionId": session_id}
    try:
        await client.call("session/close", params)
    except ACPResponseError as exc:
        if not _is_method_not_found_error(exc, "session/close"):
            raise
        await client.call("_tldw/session/close", params)


def _policy_match_patterns(policy_document: dict[str, Any], *keys: str) -> list[str]:
    patterns: list[str] = []
    for key in keys:
        value = policy_document.get(key)
        if isinstance(value, str):
            candidate = value.strip()
            if candidate:
                patterns.append(candidate)
        elif isinstance(value, (list, tuple, set)):
            for entry in value:
                candidate = str(entry or "").strip()
                if candidate:
                    patterns.append(candidate)
    seen: set[str] = set()
    out: list[str] = []
    for pattern in patterns:
        if pattern in seen:
            continue
        seen.add(pattern)
        out.append(pattern)
    return out


def _tool_matches_policy(tool_name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(tool_name, pattern) for pattern in patterns)


def _resolve_runtime_permission_outcome(
    snapshot: ACPRuntimePolicySnapshot | None,
    tool_name: str,
    *,
    client_ip: str | None = None,
) -> dict[str, Any]:
    if snapshot is None:
        return {
            "action": "deny",
            "deny_reason": "policy_snapshot_unavailable",
            "approval_requirement": "denied",
            "policy_snapshot_fingerprint": None,
            "provenance_summary": {},
        }

    policy_document = dict(snapshot.resolved_policy_document or {})
    denied_patterns = _policy_match_patterns(policy_document, "denied_tools")
    if denied_patterns and _tool_matches_policy(tool_name, denied_patterns):
        return {
            "action": "deny",
            "deny_reason": "tool_denied_by_policy",
            "approval_requirement": "denied",
            "policy_snapshot_fingerprint": snapshot.policy_snapshot_fingerprint,
            "provenance_summary": dict(snapshot.policy_provenance_summary or {}),
        }

    if "conditions" in policy_document and not snapshot_conditions_match(
        policy_document["conditions"], {**snapshot.context_summary, "client_ip": client_ip}
    ):
        return {
            "action": "deny",
            "deny_reason": "policy_conditions_not_met",
            "approval_requirement": "denied",
            "policy_snapshot_fingerprint": snapshot.policy_snapshot_fingerprint,
            "provenance_summary": dict(snapshot.policy_provenance_summary or {}),
        }

    allowed_patterns = _policy_match_patterns(
        policy_document,
        "allowed_tools",
        "tool_names",
        "tool_patterns",
    )
    if not allowed_patterns or not _tool_matches_policy(tool_name, allowed_patterns):
        return {
            "action": "deny",
            "deny_reason": "tool_not_allowed_by_policy",
            "approval_requirement": "denied",
            "policy_snapshot_fingerprint": snapshot.policy_snapshot_fingerprint,
            "provenance_summary": dict(snapshot.policy_provenance_summary or {}),
        }

    # Check tool_tier_overrides -- Bash prefix patterns like Bash(git:*) -> auto
    overrides = policy_document.get("tool_tier_overrides", {})
    if isinstance(overrides, dict):
        for pattern, tier in overrides.items():
            if fnmatch.fnmatch(tool_name, pattern):
                tier_lower = str(tier or "").strip().lower()
                if tier_lower == "auto":
                    return {
                        "action": "approve",
                        "approval_requirement": "allow",
                        "policy_snapshot_fingerprint": snapshot.policy_snapshot_fingerprint,
                        "provenance_summary": dict(snapshot.policy_provenance_summary or {}),
                    }
                # Any non-auto tier (individual, batch, etc.) requires approval
                return {
                    "action": "prompt",
                    "approval_requirement": "approval_required",
                    "governance_reason": f"tool_tier_override_{tier_lower}",
                    "policy_snapshot_fingerprint": snapshot.policy_snapshot_fingerprint,
                    "provenance_summary": dict(snapshot.policy_provenance_summary or {}),
                }

    approval_mode = str(
        (snapshot.approval_summary or {}).get("mode")
        or policy_document.get("approval_mode")
        or ""
    ).strip().lower()
    if approval_mode in {"require_approval", "approval_required", "ask", "ask_on_broaden"}:
        return {
            "action": "prompt",
            "approval_requirement": "approval_required",
            "governance_reason": "policy_approval_required",
            "policy_snapshot_fingerprint": snapshot.policy_snapshot_fingerprint,
            "provenance_summary": dict(snapshot.policy_provenance_summary or {}),
        }

    return {
        "action": "approve",
        "approval_requirement": "allow",
        "policy_snapshot_fingerprint": snapshot.policy_snapshot_fingerprint,
        "provenance_summary": dict(snapshot.policy_provenance_summary or {}),
    }


def _exact_tool_input_hash(tool_name: str, tool_arguments: Any) -> str:
    canonical = json.dumps(
        {"tool": str(tool_name), "args": tool_arguments},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


async def _publish_acp_bus_event(
    session_id: str,
    kind_name: str,
    payload: dict[str, Any],
    *,
    metadata: dict[str, Any] | None = None,
) -> int:
    """Publish a live ACP runtime event onto the session's SessionEventBus."""
    try:
        from tldw_Server_API.app.core.Agent_Client_Protocol.event_bus import (
            get_or_create_session_event_bus,
        )
        from tldw_Server_API.app.core.Agent_Client_Protocol.events import (
            AgentEvent,
            AgentEventKind,
        )

        bus = get_or_create_session_event_bus(str(session_id))
        kind_map = {
            "agent_thought_chunk": AgentEventKind.THINKING,
            "thought": AgentEventKind.THINKING,
            "thinking": AgentEventKind.THINKING,
            "tool_call": AgentEventKind.TOOL_CALL,
            "tool_call_update": AgentEventKind.TOOL_RESULT,
            "tool_result": AgentEventKind.TOOL_RESULT,
            "file_change": AgentEventKind.FILE_CHANGE,
            "terminal_output": AgentEventKind.TERMINAL_OUTPUT,
            "permission_request": AgentEventKind.PERMISSION_REQUEST,
            "permission_response": AgentEventKind.PERMISSION_RESPONSE,
            "prompt_complete": AgentEventKind.COMPLETION,
            "prompt_settled": AgentEventKind.STATUS_CHANGE,
            "error": AgentEventKind.ERROR,
            "token_usage": AgentEventKind.TOKEN_USAGE,
        }
        event_kind = kind_map.get(kind_name, AgentEventKind.LIFECYCLE)
        event = AgentEvent(
            session_id=str(session_id),
            kind=event_kind,
            payload=dict(payload),
            metadata=dict(metadata or {}),
        )
        await bus.publish(event)
        return int(event.sequence)
    except Exception:
        return 0


@dataclass
class ActivePrompt:
    """Own permission futures until this prompt's actual call settles."""
    attempt_id: str = field(default_factory=lambda: f"att_{uuid.uuid4().hex[:16]}")
    generation: int = 1
    command_id: str | None = None
    cancelled: bool = False
    permission_ids: set[str] = field(default_factory=set)
    task: asyncio.Task[ACPMessage] | None = None
    stop_task: asyncio.Task[None] | None = None
    on_native_text: Callable[[str], None] | None = None
    source_client: Any = None
    client_ip: str | None = None
    native_text: list[str] = field(default_factory=list)
    native_bytes: int = 0
    native_overflow: bool = False
    capture_closed: bool = False
    started_at: float = field(default_factory=time.time)

    def close_native_capture(self) -> None:
        """Stop capture synchronously when the actual prompt reply is read."""
        self.capture_closed = True

    def capture_native_text(self, text: str) -> None:
        """Bound exact native text only for callers requesting a transcript."""
        if self.capture_closed or self.on_native_text is None or not text or self.native_overflow:
            return
        self.native_bytes += len(text.encode("utf-8"))
        if self.native_bytes > ACP_STREAM_BUFFER_MAX_BYTES:
            self.native_overflow = True
            self.native_text.clear()
        else:
            self.native_text.append(text)

    def publish_native_text(self, result: Any) -> None:
        """Publish once after actual successful, uncancelled RPC settlement."""
        if self.cancelled or (isinstance(result, dict) and result.get("stopReason") == "cancelled"):
            return
        if self.native_overflow:
            raise ACPResponseError("Native assistant response exceeded ACP stream buffer limit")
        if self.on_native_text is not None and self.native_text:
            self.on_native_text("".join(self.native_text))


@dataclass
class PendingPermission:
    """Tracks a pending permission request."""
    request_id: str
    session_id: str
    tool_name: str
    tool_arguments: dict[str, Any]
    acp_message_id: Any  # The original ACP message ID for responding
    tier: str = "individual"
    attempt_id: str | None = None
    generation: int = 0
    approval_requirement: str | None = None
    governance_reason: str | None = None
    deny_reason: str | None = None
    provenance_summary: dict[str, Any] = field(default_factory=dict)
    runtime_narrowing_reason: str | None = None
    policy_snapshot_fingerprint: str | None = None
    created_at: float = field(default_factory=time.monotonic)
    expires_at: float = field(default_factory=lambda: time.monotonic() + PERMISSION_TIMEOUT_SECONDS)
    # Future is created when permission request is processed, not at dataclass init
    # This avoids the deprecated asyncio.get_event_loop() call
    future: asyncio.Future | None = field(default=None)


@dataclass
class SessionWebSocketRegistry:
    """Tracks WebSocket connections and state per session."""
    session_id: str
    websockets: set[Callable[[dict[str, Any]], Coroutine[Any, Any, None]]] = field(default_factory=set)
    pending_permissions: dict[str, PendingPermission] = field(default_factory=dict)
    # Tiers that are batch-approved for this session
    batch_approved_tiers: set[str] = field(default_factory=set)
    # Exact (tool_name, tool_arguments) SHA-256 grants approved for this session
    exact_approved_hashes: set[str] = field(default_factory=set)


    # At most one send in progress plus this many queued events per subscriber.
    delivery_limit = 64
    senders: dict[Callable, SessionWebSocketSender] = field(default_factory=dict)
    retiring: set[asyncio.Task[None]] = field(default_factory=set)

    def sender_for(self, callback: Callable) -> SessionWebSocketSender:
        if callback not in self.senders:
            self.senders[callback] = SessionWebSocketSender(self, callback)
        return self.senders[callback]

    def remove(self, callback: Callable) -> asyncio.Task[None] | None:
        """Detach one subscriber and settle decisions if no reviewer remains."""
        self.websockets.discard(callback)
        sender = self.senders.pop(callback, None)
        task = sender.worker if sender is not None else None
        if sender is not None:
            for _msg, waiter in sender.queue:
                if waiter is not None and not waiter.done():
                    waiter.set_exception(ConnectionError("ACP WebSocket subscription closed"))
            sender.queue.clear()
            sender._space_available.set()
        if task is not None and task is not asyncio.current_task():
            self.retiring.add(task)
            task.add_done_callback(self.retiring.discard)
            task.cancel()
        if not self.websockets:
            for pending in self.pending_permissions.values():
                if pending.future is not None and not pending.future.done():
                    pending.future.set_result({"outcome": "cancelled"})
            self.pending_permissions.clear()
        return task


@dataclass
class SessionWebSocketSender:
    """One FIFO for runner broadcasts and direct replies to this connection."""

    registry: SessionWebSocketRegistry
    callback: Callable[[dict[str, Any]], Coroutine[Any, Any, None]]
    queue: deque[tuple[dict[str, Any], asyncio.Future[None] | None]] = field(default_factory=deque)
    worker: asyncio.Task[None] | None = None
    failed: asyncio.Event = field(default_factory=asyncio.Event)
    _space_available: asyncio.Event = field(default_factory=asyncio.Event)

    def __post_init__(self) -> None:
        self._space_available.set()

    def enqueue(self, message: dict[str, Any], *, done: asyncio.Future[None] | None = None) -> bool:
        if self.registry.senders.get(self.callback) is not self:
            return False
        if len(self.queue) >= self.registry.delivery_limit:
            logger.warning("Removing slow ACP subscriber for session {}", self.registry.session_id)
            self.failed.set()
            self._space_available.set()
            self.registry.remove(self.callback)
            return False
        self.queue.append((message, done))
        if len(self.queue) >= self.registry.delivery_limit:
            self._space_available.clear()
        if self.worker is None:
            self.worker = asyncio.create_task(self._deliver())
        return True

    async def send_json(self, message: dict[str, Any]) -> None:
        if not self.enqueue(message):
            raise ConnectionError("ACP WebSocket subscription closed")

    async def send_json_and_wait(self, message: dict[str, Any]) -> None:
        """Enqueue on the shared FIFO and await delivery to pace replay and catch-up."""
        done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        while (
            self.registry.senders.get(self.callback) is self
            and not self.failed.is_set()
            and len(self.queue) >= self.registry.delivery_limit
        ):
            self._space_available.clear()
            await self._space_available.wait()
        if not self.enqueue(message, done=done):
            raise ConnectionError("ACP WebSocket subscription closed")
        await done

    async def _deliver(self) -> None:
        current_done: asyncio.Future[None] | None = None
        try:
            while self.queue:
                item, current_done = self.queue.popleft()
                if len(self.queue) < self.registry.delivery_limit:
                    self._space_available.set()
                await self.callback(item)
                if current_done is not None and not current_done.done():
                    current_done.set_result(None)
                current_done = None
        except Exception as exc:
            logger.warning("ACP WebSocket send failed for session {}: {}", self.registry.session_id, type(exc).__name__)
            if current_done is not None and not current_done.done():
                current_done.set_exception(exc)
            self.failed.set()
            self._space_available.set()
            if self.registry.senders.get(self.callback) is self:
                self.registry.remove(self.callback)
        finally:
            if current_done is not None and not current_done.done():
                current_done.set_exception(ConnectionError("ACP WebSocket subscription closed"))
            self._space_available.set()
            self.worker = None


def _pending_permission_to_metadata(pending: PendingPermission | None) -> dict[str, Any]:
    if pending is None:
        return {}
    return {
        "tool_name": pending.tool_name,
        "approval_requirement": pending.approval_requirement,
        "governance_reason": pending.governance_reason,
        "deny_reason": pending.deny_reason,
        "runtime_narrowing_reason": pending.runtime_narrowing_reason,
        "policy_snapshot_fingerprint": pending.policy_snapshot_fingerprint,
    }


class ACPRuntimePolicySupportMixin:
    """Shared runtime policy snapshot caching and pending-permission helpers."""

    _runtime_policy_service: ACPRuntimePolicyService
    _runtime_policy_snapshots: dict[str, ACPRuntimePolicySnapshot]
    _policy_deadlines: dict[str, float]
    _runtime_policy_refresh_tasks: dict[str, asyncio.Task[ACPRuntimePolicySnapshot | None]]
    _runtime_policy_refresh_lock: asyncio.Lock
    _ws_registry: dict[str, SessionWebSocketRegistry]
    _ws_registry_lock: asyncio.Lock
    _runtime_policy_log_label: str

    def get_active_attempt_snapshot(self, session_id: str) -> dict[str, Any] | None:
        active_prompts = getattr(self, "_active_prompts", None)
        if not isinstance(active_prompts, dict):
            return None
        op = active_prompts.get(session_id)
        if op is None:
            return None
        return {
            "attempt_id": op.attempt_id,
            "generation": op.generation,
            "command_id": op.command_id,
            "cancelled": op.cancelled,
            "pending_permission_ids": sorted(op.permission_ids),
            "started_at": op.started_at,
        }

    def list_pending_permissions_snapshot(self, session_id: str) -> list[dict[str, Any]]:
        registry = self._ws_registry.get(session_id)
        if registry is None:
            return []
        now_mono = time.monotonic()
        items: list[dict[str, Any]] = []
        for pending in list(registry.pending_permissions.values()):
            remaining = max(0, int(pending.expires_at - now_mono))
            items.append(
                {
                    "type": "permission_request",
                    "request_id": pending.request_id,
                    "session_id": pending.session_id,
                    "attempt_id": pending.attempt_id,
                    "generation": pending.generation,
                    "tool_name": pending.tool_name,
                    "tool_arguments": pending.tool_arguments,
                    "tier": pending.tier,
                    "approval_requirement": pending.approval_requirement,
                    "governance_reason": pending.governance_reason,
                    "provenance_summary": pending.provenance_summary,
                    "runtime_narrowing_reason": pending.runtime_narrowing_reason,
                    "policy_snapshot_fingerprint": pending.policy_snapshot_fingerprint,
                    "timeout_seconds": remaining,
                }
            )
        return items

    def revoke_session_grants(self, session_id: str) -> dict[str, int]:
        registry = self._ws_registry.get(session_id)
        if registry is None:
            return {"revoked_tiers": 0, "revoked_exact_grants": 0}
        tiers = len(registry.batch_approved_tiers)
        exacts = len(registry.exact_approved_hashes)
        registry.batch_approved_tiers.clear()
        registry.exact_approved_hashes.clear()
        return {"revoked_tiers": tiers, "revoked_exact_grants": exacts}

    async def register_websocket(
        self,
        session_id: str,
        send_callback: Callable[[dict[str, Any]], Coroutine[Any, Any, None]],
    ) -> SessionWebSocketSender:
        """Register a connection and return its ordered channel for direct replies."""
        async with self._ws_registry_lock:
            if session_id not in self._ws_registry:
                self._ws_registry[session_id] = SessionWebSocketRegistry(session_id=session_id)
            self._ws_registry[session_id].websockets.add(send_callback)
            return self._ws_registry[session_id].sender_for(send_callback)

    async def unregister_websocket(
        self,
        session_id: str,
        send_callback: Callable[[dict[str, Any]], Coroutine[Any, Any, None]],
    ) -> None:
        """Unregister a WebSocket send callback for a session."""
        async with self._ws_registry_lock:
            registry = self._ws_registry.get(session_id)
            task = registry.remove(send_callback) if registry is not None else None
        if task is not None and task is not asyncio.current_task():
            await asyncio.gather(task, return_exceptions=True)

    def has_websocket_connections(self, session_id: str) -> bool:
        """Check if a session has any active WebSocket connections."""
        registry = self._ws_registry.get(session_id)
        return registry is not None and len(registry.websockets) > 0

    async def _broadcast_to_session(self, session_id: str, message: dict[str, Any]) -> None:
        registry = self._ws_registry.get(session_id)
        if registry is not None:
            for callback in tuple(registry.websockets):
                registry.sender_for(callback).enqueue(message)

    async def _close_session_websockets(self, session_id: str) -> None:
        registry = self._ws_registry.pop(session_id, None)
        if registry is not None:
            for callback in tuple(registry.websockets):
                registry.remove(callback)
            await asyncio.gather(*registry.retiring, return_exceptions=True)

    async def _get_acp_session_store(self) -> Any:
        from tldw_Server_API.app.services.admin_acp_sessions_service import get_acp_session_store

        return await get_acp_session_store()

    async def _persist_pending_decision(
        self,
        *,
        request_id: str,
        session_id: str,
        attempt_id: str | None,
        generation: int,
        decision_kind: str,
        tool_name: str | None,
        payload: dict[str, Any],
        expires_at: str | None = None,
    ) -> None:
        try:
            store = await self._get_acp_session_store()
            db = getattr(store, "_db", None)
            if db is not None and hasattr(db, "upsert_pending_decision"):
                db.upsert_pending_decision(
                    request_id=request_id,
                    session_id=session_id,
                    attempt_id=attempt_id,
                    generation=int(generation),
                    decision_kind=decision_kind,
                    tool_name=tool_name,
                    payload=payload,
                    expires_at=expires_at,
                )
        except Exception as exc:  # noqa: BLE001 - preserve best-effort delivery of other ACP events
            logger.warning("ACP pending decision persistence failed error_type={}", type(exc).__name__)

    async def _resolve_persisted_decision(self, request_id: str, *, status: str) -> None:
        try:
            store = await self._get_acp_session_store()
            db = getattr(store, "_db", None)
            if db is not None and hasattr(db, "resolve_pending_decision"):
                db.resolve_pending_decision(request_id, status=status)
        except Exception as exc:  # noqa: BLE001 - preserve best-effort delivery of other ACP events
            logger.warning("ACP pending decision resolution failed error_type={}", type(exc).__name__)

    async def _evaluate_tool_hooks(
        self,
        session_id: str,
        *,
        phase: str,
        tool_name: str,
        tool_arguments: dict[str, Any],
        outcome: dict[str, Any] | None = None,
    ) -> Any:
        from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import (
            get_acp_interactive_control_hub,
        )

        payload: dict[str, Any] = {
            "session_id": session_id,
            "tool_name": tool_name,
            "tool_arguments": tool_arguments,
        }
        if outcome is not None:
            payload["outcome"] = outcome
        return await get_acp_interactive_control_hub().evaluate_hooks(
            session_id,
            phase=phase,
            payload=payload,
        )

    async def _refresh_runtime_policy_snapshot(
        self,
        session_id: str,
        *,
        session_store: Any | None = None,
        session_record: Any | None = None,
    ) -> ACPRuntimePolicySnapshot | None:
        label = str(getattr(self, "_runtime_policy_log_label", "ACP runtime policy"))

        async def _build() -> ACPRuntimePolicySnapshot | None:
            store = session_store or await self._get_acp_session_store()
            record = session_record or await store.get_session_metadata(session_id)
            if record is None:
                return None
            # Age from the start of resolution, not a later DB write by this or another worker.
            deadline = _policy_clock() + _POLICY_RECHECK_SECONDS
            self._policy_deadlines.pop(session_id, None)
            try:
                snapshot = await self._runtime_policy_service.build_snapshot(
                    session_record=record,
                    user_id=int(record.user_id),
                )
                if snapshot.refresh_error or not snapshot.policy_snapshot_fingerprint:
                    raise ValueError("Missing authoritative policy fingerprint")
                await self._runtime_policy_service.persist_snapshot(
                    session_store=store,
                    snapshot=snapshot,
                )
                self._policy_deadlines[session_id] = deadline
                self._runtime_policy_snapshots[str(session_id)] = snapshot
                return snapshot
            except Exception as exc:
                logger.warning("{} refresh failed for session {}: {}", label, session_id, exc)
                self._runtime_policy_snapshots.pop(str(session_id), None)
                try:
                    await store.update_policy_snapshot_state(
                        session_id,
                        policy_snapshot_version=None,
                        policy_snapshot_fingerprint=None,
                        policy_snapshot_refreshed_at=None,
                        policy_summary=None,
                        policy_provenance_summary=None,
                        policy_refresh_error=str(exc),
                    )
                except Exception as persist_exc:
                    logger.warning(
                        "Failed to persist {} refresh error for session {}: {}",
                        label.lower(),
                        session_id,
                        persist_exc,
                    )
                return None

        async with self._runtime_policy_refresh_lock:
            refresh_task = self._runtime_policy_refresh_tasks.get(str(session_id))
            if refresh_task is None or refresh_task.done():
                refresh_task = asyncio.create_task(_build())
                self._runtime_policy_refresh_tasks[str(session_id)] = refresh_task
        try:
            return await refresh_task
        finally:
            async with self._runtime_policy_refresh_lock:
                current = self._runtime_policy_refresh_tasks.get(str(session_id))
                if current is refresh_task and refresh_task.done():
                    self._runtime_policy_refresh_tasks.pop(str(session_id), None)

    async def _get_runtime_policy_snapshot(
        self,
        session_id: str,
        *,
        force_refresh: bool = False,
    ) -> ACPRuntimePolicySnapshot | None:
        store = await self._get_acp_session_store()
        record = await store.get_session_metadata(session_id)
        if record is None:
            return None

        cached = self._runtime_policy_snapshots.get(str(session_id))
        persisted_fingerprint = getattr(record, "policy_snapshot_fingerprint", None)
        if (
            not force_refresh
            and cached is not None
            and cached.user_id == record.user_id
            and not getattr(record, "policy_refresh_error", None)
            and persisted_fingerprint
            and persisted_fingerprint == cached.policy_snapshot_fingerprint
            and _policy_clock() < self._policy_deadlines.get(session_id, 0.0)
        ):
            return cached

        return await self._refresh_runtime_policy_snapshot(
            session_id,
            session_store=store,
            session_record=record,
        )

    def _clear_runtime_policy_session_state(self, session_id: str) -> None:
        self._runtime_policy_snapshots.pop(str(session_id), None)
        self._policy_deadlines.pop(session_id, None)
        refresh_task = self._runtime_policy_refresh_tasks.pop(str(session_id), None)
        if refresh_task is not None and not refresh_task.done():
            refresh_task.cancel()

    async def _permission_outcome(
        self,
        *,
        session_id: str,
        owner: int | None,
        snapshot: ACPRuntimePolicySnapshot | None,
        tool_name: str,
        client_ip: str | None,
        tier: str,
        governance: dict[str, Any] | None,
        batch_tier_approved: bool,
        exact_input_approved: bool,
    ) -> dict[str, Any]:
        """A remembered choice may replace heuristic review, never a stronger policy."""
        runtime = _resolve_runtime_permission_outcome(snapshot, tool_name, client_ip=client_ip)
        merged = _merge_runtime_and_governance_permission_outcome(
            tier=tier,
            batch_tier_approved=owner is not None and batch_tier_approved,
            runtime_outcome=runtime,
            governance=governance,
            exact_input_approved=owner is not None and exact_input_approved,
        )
        if merged["action"] == "deny" or snapshot is None:
            return merged
        if snapshot.session_id != session_id or (owner is not None and owner != snapshot.user_id):
            merged.update(action="deny", deny_reason="policy_owner_mismatch", approval_requirement="denied")
            return merged
        if owner is None:
            return merged

        try:
            store = await self._get_acp_session_store()
            db = store.get_db()
            decision = await asyncio.to_thread(
                PermissionDecisionService(db).check, snapshot.user_id, tool_name, session_id
            )
            if decision == "deny":
                merged.update(action="deny", deny_reason="remembered_deny", approval_requirement="denied")
            elif (
                decision == "allow"
                and runtime["action"] == "approve"
                and ACPGovernanceCoordinator.resolve_permission_outcome(
                    tier="auto", batch_tier_approved=False, governance=governance,
                ) == "approve"
                and await asyncio.to_thread(db.resolve_permission_tier, tool_name) in (None, "auto")
            ):
                merged.update(action="approve", approval_requirement="allow")
                merged.pop("governance_reason", None)
        except (sqlite3.Error, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            logger.warning("ACP remembered decisions unavailable ({})", type(exc).__name__)
            merged.update(
                action="prompt",
                approval_requirement="approval_required",
                governance_reason="decision_storage_unavailable",
            )
        return merged

    def _should_force_runtime_policy_refresh(self, *, tier: str) -> bool:
        return str(tier or "").strip().lower() != "auto"

    def get_pending_permission_metadata(self, session_id: str, request_id: str) -> dict[str, Any]:
        registry = self._ws_registry.get(str(session_id))
        if registry is None:
            return {}
        pending = registry.pending_permissions.get(str(request_id))
        return _pending_permission_to_metadata(pending)


class ACPGovernanceDeniedError(ACPResponseError):
    """Raised when ACP governance blocks prompt execution."""

    def __init__(
        self,
        message: str = "Prompt blocked by governance policy",
        *,
        governance: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.governance = governance or {}


class ACPGovernanceCoordinator:
    """Shared governance checks and approval outcome merge logic for ACP."""

    def __init__(self) -> None:
        self._service: Any | None = None
        self._lock = asyncio.Lock()

    @staticmethod
    def _decision_action(decision: dict[str, Any] | None) -> str:
        if not isinstance(decision, dict):
            return ""
        action = str(decision.get("action") or decision.get("status") or "").strip().lower()
        return action

    @staticmethod
    def _decision_rollout_mode(decision: dict[str, Any] | None) -> str:
        """Return normalized rollout mode from governance decision payload."""
        if not isinstance(decision, dict):
            return "enforce"
        candidate = str(decision.get("rollout_mode") or "").strip().lower()
        return candidate if candidate in {"off", "shadow", "enforce"} else "enforce"

    @classmethod
    def is_denied(cls, decision: dict[str, Any] | None) -> bool:
        return cls._decision_action(decision) == "deny"

    @classmethod
    def is_denied_with_enforcement(cls, decision: dict[str, Any] | None) -> bool:
        """Return True only when governance denies and rollout mode is enforce."""
        return cls.is_denied(decision) and cls._decision_rollout_mode(decision) == "enforce"

    @classmethod
    def resolve_permission_outcome(
        cls,
        *,
        tier: str,
        batch_tier_approved: bool,
        governance: dict[str, Any] | None,
    ) -> str:
        """Return one of: approve | deny | prompt."""
        action = cls._decision_action(governance)
        rollout_mode = cls._decision_rollout_mode(governance)

        if action == "deny" and rollout_mode == "enforce":
            return "deny"
        if action == "require_approval" and rollout_mode in {"shadow", "enforce"}:
            return "prompt"
        if tier == "auto":
            return "approve"
        if tier == "batch" and batch_tier_approved:
            return "approve"
        return "prompt"

    @classmethod
    def _serialize_decision(cls, decision: Any) -> dict[str, Any]:
        if decision is None:
            return {}
        if isinstance(decision, dict):
            return {str(k): v for k, v in decision.items()}
        dump = getattr(decision, "model_dump", None)
        if callable(dump):
            try:
                dumped = dump()
                if isinstance(dumped, dict):
                    return {str(k): v for k, v in dumped.items()}
            except _ACP_GOVERNANCE_NONCRITICAL_EXCEPTIONS:
                pass
        payload: dict[str, Any] = {}
        for key in ("action", "status", "category", "category_source", "fallback_reason", "matched_rules"):
            value = getattr(decision, key, None)
            if value is not None:
                payload[key] = value
        return payload

    async def _ensure_service(self) -> Any | None:
        if self._service is not None:
            return self._service

        async with self._lock:
            if self._service is not None:
                return self._service
            try:
                from tldw_Server_API.app.core.Governance.service import GovernanceService
                from tldw_Server_API.app.core.MCP_unified.config import get_config
            except _ACP_GOVERNANCE_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug("ACP governance coordinator unavailable (import failure): {}", exc)
                return None

            try:
                cfg = get_config()
                service = await GovernanceService.from_sqlite(cfg)
                if service.store_ready:
                    self._service = service
                return service
            except _ACP_GOVERNANCE_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug("ACP governance coordinator disabled (service init failure): {}", exc)
                self._service = None
                return None

    async def validate_change(
        self,
        *,
        surface: str,
        summary: str,
        category: str,
        metadata: dict[str, Any],
    ) -> dict[str, Any] | None:
        service = await self._ensure_service()
        if service is None:
            return None

        try:
            decision = await service.validate_change(
                surface=surface,
                summary=summary,
                category=category,
                metadata=metadata,
            )
            return self._serialize_decision(decision)
        except _ACP_GOVERNANCE_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("ACP governance validation failed open: {}", exc)
            return None


def _merge_runtime_and_governance_permission_outcome(
    *,
    tier: str,
    batch_tier_approved: bool,
    runtime_outcome: dict[str, Any],
    governance: dict[str, Any] | None,
    exact_input_approved: bool = False,
) -> dict[str, Any]:
    merged = dict(runtime_outcome or {})
    runtime_action = str(merged.get("action") or "deny").strip().lower() or "deny"
    if runtime_action == "deny":
        merged["approval_requirement"] = "denied"
        return merged

    approval_outcome = ACPGovernanceCoordinator.resolve_permission_outcome(
        tier=tier,
        batch_tier_approved=(batch_tier_approved or exact_input_approved),
        governance=governance,
    )
    if approval_outcome == "deny":
        merged["action"] = "deny"
        merged["approval_requirement"] = "denied"
        merged["deny_reason"] = "governance_denied"
        merged["governance_reason"] = "governance_denied"
        return merged

    if exact_input_approved:
        merged["action"] = "approve"
        merged["approval_requirement"] = "allow"
        merged.pop("deny_reason", None)
        return merged

    if runtime_action == "prompt" or approval_outcome == "prompt":
        merged["action"] = "prompt"
        merged["approval_requirement"] = "approval_required"
        if approval_outcome == "prompt" and runtime_action != "prompt":
            merged["governance_reason"] = "governance_approval_required"
        return merged

    merged["action"] = "approve"
    merged["approval_requirement"] = "allow"
    merged.pop("deny_reason", None)
    return merged


class ACPRunnerClient(ACPRuntimePolicySupportMixin):
    def __init__(self, config: ACPRunnerConfig) -> None:
        self.config = config
        self._client = ACPStdioClient(
            command=config.command,
            args=config.args,
            env=config.env,
            cwd=config.cwd,
        )
        self._client.set_notification_handler(self._handle_notification)
        self._client.set_request_handler(self._handle_request)
        self._updates: dict[str, deque[dict[str, Any]]] = defaultdict(make_session_update_queue)
        self._session_owners: dict[str, int] = {}
        self._active_prompts: dict[str, ActivePrompt] = {}
        self._session_generations: dict[str, int] = {}
        self._agent_capabilities: dict[str, Any] = {}
        # WebSocket registry per session
        self._ws_registry: dict[str, SessionWebSocketRegistry] = {}
        self._ws_registry_lock = asyncio.Lock()
        self._governance = ACPGovernanceCoordinator()
        self._runtime_policy_log_label = "ACP runtime policy"
        self._runtime_policy_service = ACPRuntimePolicyService()
        self._runtime_policy_snapshots: dict[str, ACPRuntimePolicySnapshot] = {}
        self._policy_deadlines: dict[str, float] = {}
        self._runtime_policy_refresh_tasks: dict[str, asyncio.Task[ACPRuntimePolicySnapshot | None]] = {}
        self._runtime_policy_refresh_lock = asyncio.Lock()

    @classmethod
    def from_config(cls) -> ACPRunnerClient:
        return cls(load_acp_runner_config())

    @property
    def agent_capabilities(self) -> dict[str, Any]:
        return self._agent_capabilities

    @property
    def is_running(self) -> bool:
        return self._client.is_running

    async def start(self) -> None:
        if not self._client.is_running:
            await self._client.start()
        if self.config.startup_timeout_sec > 0:
            await asyncio.wait_for(self.initialize(), timeout=self.config.startup_timeout_sec)
        else:
            await self.initialize()

    async def initialize(self) -> dict[str, Any]:
        response = await self._client.call(
            "initialize",
            {
                "protocolVersion": 1,
                "clientCapabilities": {
                    "fs": {"readTextFile": False, "writeTextFile": False},
                    "terminal": False,
                },
                "clientInfo": {
                    "name": "tldw-server",
                    "title": "TLDW Server",
                    "version": "0.1.0",
                },
            },
        )
        result = response.result or {}
        self._agent_capabilities = result.get("agentCapabilities", {}) or {}
        return result

    async def create_session(
        self,
        cwd: str,
        mcp_servers: list[dict[str, Any]] | None = None,
        agent_type: str | None = None,
        user_id: int | None = None,
        session_env: dict[str, str] | None = None,
    ) -> str:
        try:
            validate_acp_session_launch_inputs(
                cwd=cwd,
                allowed_cwd_roots=list(self.config.allowed_session_cwd_roots),
                runner_cwd=self.config.cwd,
                mcp_servers=mcp_servers,
                session_env=session_env,
                allow_session_env=self.config.allow_session_env,
                allow_inline_stdio_mcp_servers=self.config.allow_inline_stdio_mcp_servers,
                allow_private_mcp_http=self.config.allow_private_mcp_http,
            )
        except ValueError as exc:
            raise ACPResponseError(str(exc)) from exc

        params: dict[str, Any] = {
            "cwd": cwd,
            "mcpServers": prepare_mcp_servers_for_session(mcp_servers),
        }
        if agent_type:
            params["agentType"] = agent_type
        if session_env:
            params["env"] = dict(session_env)
        try:
            response = await self._client.call("session/new", params)
        except ACPResponseError as exc:
            if "invalid params" not in str(exc).lower():
                raise
            fallback_params = dict(params)
            if "agentType" in fallback_params:
                fallback_params.pop("agentType", None)
                logger.debug(
                    "ACP session/new rejected agentType for this runner; retrying without agentType"
                )
                try:
                    response = await self._client.call("session/new", fallback_params)
                except ACPResponseError as second_exc:
                    if "invalid params" not in str(second_exc).lower() or mcp_servers:
                        raise
                    fallback_params.pop("mcpServers", None)
                    logger.debug(
                        "ACP session/new rejected mcpServers for this runner; retrying without mcpServers"
                    )
                    response = await self._client.call("session/new", fallback_params)
            else:
                if mcp_servers:
                    raise
                fallback_params.pop("mcpServers", None)
                logger.debug(
                    "ACP session/new rejected mcpServers for this runner; retrying without mcpServers"
                )
                response = await self._client.call("session/new", fallback_params)
        result = response.result or {}
        session_id = result.get("sessionId")
        if not session_id:
            raise ACPResponseError("Missing sessionId in response")
        if user_id is not None:
            self._session_owners[str(session_id)] = int(user_id)
            self._client._register_permission_session(str(session_id))
        return session_id

    async def list_agents(self) -> dict[str, Any]:
        response = await self._client.call("agent/list", {})
        return response.result or {}

    @staticmethod
    def _safe_json_summary(payload: Any, *, max_chars: int = 1200) -> str:
        try:
            rendered = json.dumps(payload or {}, sort_keys=True, default=str)
        except _ACP_GOVERNANCE_NONCRITICAL_EXCEPTIONS:
            rendered = str(payload)
        if len(rendered) > max_chars:
            return rendered[:max_chars]
        return rendered

    @staticmethod
    def _resolve_tool_category(tool_name: str) -> str:
        if isinstance(tool_name, str) and "." in tool_name:
            prefix = tool_name.split(".", 1)[0].strip().lower()
            if prefix:
                return prefix
        return "acp"

    @staticmethod
    def _resolve_governance_rollout_mode(metadata: dict[str, Any] | None = None) -> str:
        """Resolve ACP rollout mode with optional per-request metadata override."""
        raw_mode = None
        if isinstance(metadata, dict):
            raw_mode = metadata.get("governance_rollout_mode")
        try:
            from tldw_Server_API.app.core import config as app_config

            return app_config.resolve_governance_rollout_mode(
                str(raw_mode) if raw_mode is not None else None
            )
        except _ACP_GOVERNANCE_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("ACP governance rollout mode resolution failed; defaulting to off: {}", exc)
            candidate = str(raw_mode or "").strip().lower()
            return candidate if candidate in {"off", "shadow", "enforce"} else "off"

    @staticmethod
    def _record_governance_check(
        *,
        surface: str,
        category: str,
        status: str,
        rollout_mode: str,
    ) -> None:
        """Emit ACP governance metric via the shared MCP metrics collector."""
        try:
            from tldw_Server_API.app.core.MCP_unified.monitoring.metrics import get_metrics_collector

            get_metrics_collector().record_governance_check(
                surface=surface,
                category=category,
                status=status,
                rollout_mode=rollout_mode,
            )
        except _ACP_GOVERNANCE_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("ACP governance metric emit failed open: {}", exc)

    def _build_governance_metadata(
        self,
        session_id: str,
        *,
        metadata: dict[str, Any] | None = None,
        user_id: int | None = None,
    ) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        if isinstance(metadata, dict):
            merged.update(metadata)
        merged.setdefault("session_id", str(session_id))
        owner = self._session_owners.get(str(session_id))
        if owner is not None:
            merged.setdefault("user_id", int(owner))
        if user_id is not None:
            merged.setdefault("user_id", int(user_id))
        return merged

    async def check_prompt_governance(
        self,
        session_id: str,
        prompt: list[dict[str, Any]],
        *,
        user_id: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        merged_metadata = self._build_governance_metadata(
            session_id,
            metadata=metadata,
            user_id=user_id,
        )
        rollout_mode = self._resolve_governance_rollout_mode(merged_metadata)
        if rollout_mode == "off":
            self._record_governance_check(
                surface="acp_prompt",
                category="acp",
                status="unknown",
                rollout_mode=rollout_mode,
            )
            return {
                "action": "allow",
                "status": "allow",
                "category": "acp",
                "rollout_mode": rollout_mode,
            }

        decision = await self._governance.validate_change(
            surface="acp_prompt",
            summary=f"session={session_id}; prompt={self._safe_json_summary(prompt)}",
            category="acp",
            metadata=merged_metadata,
        )
        payload = dict(decision or {})
        payload.setdefault("rollout_mode", rollout_mode)
        status = str(payload.get("action") or payload.get("status") or "unknown").strip().lower() or "unknown"
        self._record_governance_check(
            surface="acp_prompt",
            category="acp",
            status=status,
            rollout_mode=rollout_mode,
        )
        return payload

    async def check_permission_governance(
        self,
        session_id: str,
        tool_name: str,
        tool_arguments: dict[str, Any],
        *,
        tier: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        merged_metadata = self._build_governance_metadata(
            session_id,
            metadata=metadata,
        )
        merged_metadata.setdefault("permission_tier", tier)
        merged_metadata.setdefault("tool_name", tool_name)
        category = self._resolve_tool_category(tool_name)
        rollout_mode = self._resolve_governance_rollout_mode(merged_metadata)
        if rollout_mode == "off":
            self._record_governance_check(
                surface="acp_permission",
                category=category,
                status="unknown",
                rollout_mode=rollout_mode,
            )
            return {
                "action": "allow",
                "status": "allow",
                "category": category,
                "rollout_mode": rollout_mode,
            }

        decision = await self._governance.validate_change(
            surface="acp_permission",
            summary=(
                f"session={session_id}; tier={tier}; tool={tool_name}; "
                f"input={self._safe_json_summary(tool_arguments)}"
            ),
            category=category,
            metadata=merged_metadata,
        )
        payload = dict(decision or {})
        payload.setdefault("rollout_mode", rollout_mode)
        status = str(payload.get("action") or payload.get("status") or "unknown").strip().lower() or "unknown"
        self._record_governance_check(
            surface="acp_permission",
            category=category,
            status=status,
            rollout_mode=rollout_mode,
        )
        return payload

    async def prompt(
        self, session_id: str, prompt: list[dict[str, Any]], *,
        on_native_text: Callable[[str], None] | None = None,
        client_ip: str | None = None,
        attempt_id: str | None = None,
        command_id: str | None = None,
        generation: int | None = None,
    ) -> dict[str, Any]:
        if session_id in self._active_prompts:
            raise ACPResponseError("A prompt is already active for this session")
        wire_prompt = normalize_prompt_content(prompt)
        next_local = self._session_generations.get(session_id, 0) + 1
        resolved_gen = max(next_local, int(generation)) if generation is not None and int(generation) > 0 else next_local
        self._session_generations[session_id] = resolved_gen
        operation = ActivePrompt(
            attempt_id=attempt_id or f"att_{uuid.uuid4().hex[:16]}",
            generation=resolved_gen,
            command_id=command_id,
            on_native_text=on_native_text,
            client_ip=client_ip,
        )
        self._active_prompts[session_id] = operation
        try:
            governance = await self.check_prompt_governance(session_id, prompt)
            if self._governance.is_denied_with_enforcement(governance):
                raise ACPGovernanceDeniedError(governance=governance or {})
            if operation.cancelled:
                raise ACPResponseError("Prompt cancelled before dispatch")
            operation.task = asyncio.create_task(self._run_prompt_rpc(session_id, operation, wire_prompt))
            operation.task.add_done_callback(self._observe_prompt_rpc)
            try:
                rpc_timeout = self._client.rpc_timeout_sec
                if rpc_timeout is not None and rpc_timeout > 0:
                    response = await asyncio.wait_for(
                        asyncio.shield(operation.task), timeout=rpc_timeout,
                    )
                else:
                    response = await asyncio.shield(operation.task)
            except asyncio.TimeoutError as exc:
                await self._stop_interrupted_prompt(session_id, operation)
                raise ACPResponseError("ACP call timed out waiting for session/prompt", code=-32000) from exc
            except asyncio.CancelledError:
                await self._stop_interrupted_prompt(session_id, operation)
                raise
            return response.result or {}
        finally:
            # Once dispatched, only the actual RPC task may release admission.
            # A caller deadline/cancellation cannot establish downstream settlement.
            if operation.task is None:
                await self._finish_prompt_operation(session_id, operation)

    async def _run_prompt_rpc(
        self, session_id: str, operation: ActivePrompt, prompt: list[dict[str, Any]],
    ) -> ACPMessage:
        try:
            if operation.cancelled:
                raise ACPResponseError("Prompt cancelled before dispatch")
            rpc_params: dict[str, Any] = {
                "sessionId": session_id,
                "prompt": prompt,
                "attemptId": operation.attempt_id,
                "generation": operation.generation,
            }
            response = await self._client.call(
                "session/prompt", rpc_params, timeout_sec=0,
                on_response_received=operation.close_native_capture,
            )
            if operation.cancelled and not (
                isinstance(response.result, dict) and response.result.get("stopReason") == "cancelled"
            ):
                raise ACPResponseError("ACP prompt cancelled before its reply settled")
            if self._active_prompts.get(session_id) is operation:
                operation.publish_native_text(response.result)
            return response
        finally:
            await self._finish_prompt_operation(session_id, operation)

    async def _finish_prompt_operation(self, session_id: str, operation: ActivePrompt) -> None:
        await self._retire_prompt_permissions(session_id, operation)
        if operation.stop_task is not None:
            await asyncio.gather(operation.stop_task, return_exceptions=True)
        if self._active_prompts.get(session_id) is operation:
            self._active_prompts.pop(session_id, None)
            await _publish_acp_bus_event(
                session_id,
                "prompt_settled",
                {
                    "type": "prompt_settled",
                    "session_id": session_id,
                    "attempt_id": operation.attempt_id,
                    "generation": operation.generation,
                    "cancelled": operation.cancelled,
                },
            )
            await self._broadcast_to_session(session_id, {
                "type": "prompt_settled", "session_id": session_id,
            })

    @staticmethod
    def _observe_prompt_rpc(task: asyncio.Task[ACPMessage]) -> None:
        # An interrupted caller no longer awaits this task, but its actual RPC
        # response/error remains owned and must be observed through settlement.
        if not task.cancelled():
            task.exception()

    async def _stop_interrupted_prompt(self, session_id: str, operation: ActivePrompt) -> None:
        if self._active_prompts.get(session_id) is not operation:
            return
        try:
            await self.cancel(session_id)
        except _ACP_GOVERNANCE_NONCRITICAL_EXCEPTIONS:
            # Transport failure does not prove settlement or replace the caller's
            # original timeout/cancellation. The owned RPC drains on reply/EOF.
            logger.warning("ACP interrupted prompt Stop could not be sent")

    async def _retire_prompt_permissions(self, session_id: str, operation: ActivePrompt) -> None:
        """Cancel only this operation's futures before Stop or close is sent."""
        operation.cancelled = True
        try:
            from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import (
                get_acp_interactive_control_hub,
            )

            get_acp_interactive_control_hub().cancel_ask_user_for_session(
                session_id, attempt_id=operation.attempt_id
            )
        except Exception:
            logger.warning(
                "Failed to retire pending ask_user cards during prompt cancel (session={} attempt={})",
                session_id,
                operation.attempt_id,
                exc_info=True,
            )
        async with self._ws_registry_lock:
            registry = self._ws_registry.get(session_id)
            for request_id in operation.permission_ids:
                pending = registry.pending_permissions.pop(request_id, None) if registry else None
                if pending is not None and pending.future is not None and not pending.future.done():
                    pending.future.set_result({"outcome": "cancelled"})
            operation.permission_ids.clear()

    async def cancel(
        self,
        session_id: str,
        *,
        attempt_id: str | None = None,
        generation: int | None = None,
    ) -> bool:
        operation = self._active_prompts.get(session_id)
        if operation is None:
            return False
        if attempt_id is not None and operation.attempt_id != attempt_id:
            return False
        if generation is not None and int(generation) > 0 and operation.generation != int(generation):
            return False
        # Register the Stop before yielding. Actual RPC settlement then retains
        # this operation's admission until its bound control send has finished.
        operation.cancelled = True
        if operation.stop_task is None:
            operation.stop_task = asyncio.create_task(self._send_operation_stop(session_id, operation))
        await asyncio.shield(operation.stop_task)
        return True

    async def _send_operation_stop(self, session_id: str, operation: ActivePrompt) -> None:
        await self._retire_prompt_permissions(session_id, operation)
        await self._client.notify(
            "session/cancel",
            {
                "sessionId": session_id,
                "attemptId": operation.attempt_id,
                "generation": operation.generation,
            },
        )

    async def close_session(self, session_id: str) -> None:
        operation = self._active_prompts.get(session_id)
        await self.cancel(session_id)
        await _call_session_close_with_fallback(self._client, session_id)
        await self._client._unregister_permission_session(session_id)
        if operation is not None and operation.task is not None:
            await asyncio.gather(operation.task, return_exceptions=True)
        await self._close_session_websockets(session_id)
        self._updates.pop(session_id, None)
        self._session_owners.pop(str(session_id), None)
        self._clear_runtime_policy_session_state(session_id)

    def pop_updates(self, session_id: str, limit: int = 100) -> list[dict[str, Any]]:
        updates = []
        queue = self._updates.get(session_id)
        if not queue:
            return updates
        for _ in range(min(limit, len(queue))):
            updates.append(queue.popleft())
        return updates

    async def verify_session_access(self, session_id: str, user_id: int) -> bool:
        """Verify that the given user owns the ACP session.

        Returns False when the session is unknown or ownership does not match.
        """
        owner = self._session_owners.get(str(session_id))
        if owner is None:
            return False
        return int(owner) == int(user_id)

    async def shutdown(self) -> None:
        operations = list(self._active_prompts.items())
        for session_id, operation in operations:
            await self._retire_prompt_permissions(session_id, operation)
        await self._client.close()
        await asyncio.gather(*(operation.task for _, operation in operations if operation.task is not None),
                             return_exceptions=True)
        for session_id in tuple(self._ws_registry):
            await self._close_session_websockets(session_id)

    # -------------------------------------------------------------------------
    # WebSocket Registry Management
    # -------------------------------------------------------------------------

    # -------------------------------------------------------------------------
    # Permission Management
    # -------------------------------------------------------------------------

    async def respond_to_permission(
        self,
        session_id: str,
        request_id: str,
        approved: bool,
        batch_approve_tier: str | None = None,
        *,
        scope: str | None = None,
        attempt_id: str | None = None,
        generation: int | None = None,
    ) -> bool:
        """Respond to a pending permission request.

        Returns True if the permission was found and responded to.
        """
        registry = self._ws_registry.get(session_id)
        if not registry:
            logger.warning("No registry for session {} when responding to permission", session_id)
            return False

        pending = registry.pending_permissions.get(request_id)
        if not pending:
            logger.warning("Permission request {} not found for session {}", request_id, session_id)
            return False
        if attempt_id is not None and pending.attempt_id and pending.attempt_id != attempt_id:
            return False
        if generation is not None and int(generation) > 0 and pending.generation != int(generation):
            return False

        registry.pending_permissions.pop(request_id, None)
        operation = self._active_prompts.get(session_id)
        if operation is None or operation.cancelled or request_id not in operation.permission_ids:
            if pending.future is not None and not pending.future.done():
                pending.future.set_result({"outcome": "cancelled"})
            return False
        operation.permission_ids.discard(request_id)

        # Handle session exact-input or tier grants
        effective_scope = (scope or "").strip().lower()
        if approved and effective_scope == "session_exact":
            registry.exact_approved_hashes.add(
                _exact_tool_input_hash(pending.tool_name, pending.tool_arguments)
            )
        if approved and (batch_approve_tier or effective_scope == "session_tier"):
            tier_to_approve = batch_approve_tier or pending.tier
            if tier_to_approve:
                registry.batch_approved_tiers.add(tier_to_approve)
                logger.info("Batch-approved tier {} for session {}", tier_to_approve, session_id)

        # Resolve the permission future
        outcome = "approved" if approved else "denied"
        if pending.future is not None and not pending.future.done():
            pending.future.set_result({"outcome": outcome})

        await _publish_acp_bus_event(
            session_id,
            "permission_response",
            {
                "type": "permission_response",
                "request_id": request_id,
                "session_id": session_id,
                "attempt_id": pending.attempt_id,
                "generation": pending.generation,
                "approved": bool(approved),
                "scope": effective_scope or ("session_tier" if batch_approve_tier else "once"),
            },
        )
        return True

    def _determine_permission_tier(self, tool_name: str) -> str:
        """Determine the permission tier for a tool based on policies then heuristics."""
        return determine_permission_tier(tool_name)

    # -------------------------------------------------------------------------
    # Notification and Request Handlers
    # -------------------------------------------------------------------------

    async def forward_session_control(
        self,
        session_id: str,
        *,
        mode: str,
        content: str,
        attempt_id: str | None = None,
        generation: int = 0,
        command_id: str | None = None,
    ) -> dict[str, Any]:
        """Forward a steer or redirect directive to the live ACP runner when supported."""
        if not self.is_running:
            return {"forwarded": False, "delivery": "queued_for_next_turn"}
        method = "session/steer" if mode == "steer" else "session/redirect"
        params = {
            "sessionId": session_id,
            "content": content,
            "mode": mode,
            "attemptId": attempt_id,
            "generation": int(generation),
            "commandId": command_id,
        }
        try:
            resp = await self._client.call(method, params, timeout_sec=15.0)
            return {"forwarded": True, "delivery": "runner_rpc", "result": resp.result}
        except ACPResponseError as exc:
            if _is_method_not_found_error(exc, method):
                return {"forwarded": False, "delivery": "queued_for_next_turn"}
            logger.warning("ACP {} forward failed for session {}: {}", method, session_id, exc)
            return {"forwarded": False, "delivery": "queued_for_next_turn", "error": str(exc)}

    async def _handle_notification(self, msg: ACPMessage) -> None:
        if msg.method != "session/update":
            return
        params = msg.params or {}
        session_id = params.get("sessionId")
        if not session_id:
            return

        update = params.get("update")
        update = update if isinstance(update, dict) else {}
        kind = update.get("sessionUpdate") or params.get("type", "unknown")
        if kind == "agent_message_chunk":
            operation = self._active_prompts.get(session_id)
            if operation is None or operation.cancelled or operation.capture_closed or operation.task is None or operation.task.done():
                return
            content = update.get("content")
            if isinstance(content, dict) and content.get("type") == "text" and isinstance(content.get("text"), str):
                operation.capture_native_text(content["text"])

        if kind in {"plan", "plan_update"}:
            try:
                from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import (
                    get_acp_interactive_control_hub,
                )

                raw_tasks = update.get("tasks") or update.get("entries") or params.get("tasks") or []
                if isinstance(raw_tasks, list):
                    op_now = self._active_prompts.get(session_id)
                    plan_snap = get_acp_interactive_control_hub().update_plan(
                        session_id,
                        tasks=raw_tasks,
                        attempt_id=op_now.attempt_id if op_now else None,
                        generation=op_now.generation if op_now else 0,
                    )
                    seq = await _publish_acp_bus_event(session_id, "plan_update", plan_snap)
                    await self._broadcast_to_session(
                        session_id,
                        {**plan_snap, "sequence": seq} if seq > 0 else plan_snap,
                    )
            except Exception as exc:  # noqa: BLE001 - preserve best-effort delivery of other ACP events
                logger.warning("ACP plan update failed error_type={}", type(exc).__name__)

        # Queue update for polling clients
        self._updates[str(session_id)].append(bounded_session_update_payload(params))

        # Broadcast to WebSocket clients
        operation = self._active_prompts.get(session_id)
        prompt_active = bool(
            operation is not None
            and operation.task is not None and not operation.task.done()
            and not operation.capture_closed
        )
        update_message = {
            "type": "update",
            "session_id": session_id,
            "update_type": kind,
            "prompt_active": prompt_active,
            "data": params,
        }
        seq = await _publish_acp_bus_event(
            session_id,
            str(kind),
            update_message,
            metadata={
                "attempt_id": operation.attempt_id if operation is not None else None,
                "generation": operation.generation if operation is not None else 0,
            },
        )
        if seq > 0:
            update_message["sequence"] = seq
        await self._broadcast_to_session(session_id, update_message)

    async def _handle_request(self, msg: ACPMessage) -> ACPMessage:
        if msg.method == "session/ask_user":
            params = msg.params or {}
            session_id = str(params.get("sessionId") or "")
            operation = self._active_prompts.get(session_id)
            if operation is None or operation.cancelled:
                return ACPMessage(jsonrpc="2.0", id=msg.id, result={"outcome": "cancelled"})
            from tldw_Server_API.app.core.Agent_Client_Protocol.interactive_controls import (
                get_acp_interactive_control_hub,
            )

            hub = get_acp_interactive_control_hub()
            try:
                pending_ask = hub.create_ask_user(
                    session_id=session_id,
                    question=str(params.get("question") or ""),
                    options=params.get("options") if isinstance(params.get("options"), list) else [],
                    allow_free_text=bool(params.get("allowFreeText", params.get("allow_free_text", True))),
                    multi_select=bool(params.get("multiSelect", params.get("multi_select", False))),
                    timeout_seconds=int(params.get("timeoutSeconds", params.get("timeout_seconds", 300))),
                    attempt_id=operation.attempt_id,
                    generation=operation.generation,
                )
            except ValueError as exc:
                return ACPMessage(jsonrpc="2.0", id=msg.id, error={"code": -32602, "message": str(exc)})
            card = pending_ask.to_wire_card()
            seq = await _publish_acp_bus_event(
                session_id,
                "ask_user_request",
                card,
                metadata={"attempt_id": operation.attempt_id, "generation": operation.generation},
            )
            if seq > 0:
                card["sequence"] = seq
            await self._persist_pending_decision(
                request_id=pending_ask.request_id,
                session_id=session_id,
                attempt_id=operation.attempt_id,
                generation=operation.generation,
                decision_kind="ask_user",
                tool_name="session/ask_user",
                payload=card,
            )
            await self._broadcast_to_session(session_id, card)
            outcome = await hub.wait_for_ask_user(pending_ask)
            await self._resolve_persisted_decision(
                pending_ask.request_id,
                status=str((outcome or {}).get("outcome") or "resolved"),
            )
            return ACPMessage(jsonrpc="2.0", id=msg.id, result=outcome)

        if msg.method != "session/request_permission":
            return ACPMessage(jsonrpc="2.0", id=msg.id, error={"code": -32601, "message": "method not found"})

        params = msg.params or {}
        session_id = params.get("sessionId", "")
        operation = self._active_prompts.get(session_id)
        if operation is None or operation.cancelled:
            return ACPMessage(jsonrpc="2.0", id=msg.id, result={"outcome": {"outcome": "cancelled"}})
        tool_name = params.get("tool", {}).get("name", "unknown")
        tool_arguments = params.get("tool", {}).get("input", {})

        # Determine permission tier
        tier = self._determine_permission_tier(tool_name)
        registry = self._ws_registry.get(session_id)
        exact_hash = _exact_tool_input_hash(tool_name, tool_arguments)
        exact_input_approved = bool(registry and exact_hash in registry.exact_approved_hashes)
        batch_tier_approved = bool(registry and tier in registry.batch_approved_tiers)
        runtime_snapshot = await self._get_runtime_policy_snapshot(
            session_id,
            force_refresh=self._should_force_runtime_policy_refresh(tier=tier),
        )
        governance = await self.check_permission_governance(
            session_id,
            tool_name,
            tool_arguments,
            tier=tier,
        )
        permission_outcome = await self._permission_outcome(
            session_id=session_id,
            owner=self._session_owners.get(session_id),
            snapshot=runtime_snapshot,
            tool_name=tool_name,
            client_ip=operation.client_ip,
            tier=tier,
            batch_tier_approved=batch_tier_approved,
            governance=governance,
            exact_input_approved=exact_input_approved,
        )
        if self._active_prompts.get(session_id) is not operation or operation.cancelled:
            return ACPMessage(jsonrpc="2.0", id=msg.id, result={"outcome": {"outcome": "cancelled"}})

        pre_hook = await self._evaluate_tool_hooks(
            session_id,
            phase="pre_tool",
            tool_name=tool_name,
            tool_arguments=tool_arguments,
        )
        if not pre_hook.allowed:
            return ACPMessage(
                jsonrpc="2.0",
                id=msg.id,
                result={
                    "outcome": {
                        "outcome": "denied",
                        "deny_reason": "hook_refused",
                        "hook_name": pre_hook.hook_name,
                        "refusal_reason": pre_hook.refusal_reason,
                    }
                },
            )

        if permission_outcome["action"] == "deny":
            outcome_payload: dict[str, Any] = {
                "outcome": "denied",
                "deny_reason": permission_outcome.get("deny_reason"),
                "policy_snapshot_fingerprint": permission_outcome.get("policy_snapshot_fingerprint"),
                "provenance_summary": permission_outcome.get("provenance_summary"),
            }
            if isinstance(governance, dict) and governance:
                outcome_payload["governance"] = governance
            return ACPMessage(
                jsonrpc="2.0",
                id=msg.id,
                result={"outcome": outcome_payload},
            )

        if permission_outcome["action"] == "approve":
            logger.debug("Auto-approving {} (runtime policy or exact grant)", tool_name)
            return ACPMessage(
                jsonrpc="2.0",
                id=msg.id,
                result={"outcome": {"outcome": "approved"}},
            )

        # D5: Park pending permission with stable server deadline even with 0 WS observers
        # so reconnecting WebSockets or REST decision endpoints can resolve it cleanly.
        request_id = str(uuid.uuid4())
        pending = PendingPermission(
            request_id=request_id,
            session_id=session_id,
            tool_name=tool_name,
            tool_arguments=tool_arguments,
            acp_message_id=msg.id,
            tier=tier,
            attempt_id=operation.attempt_id,
            generation=operation.generation,
            approval_requirement=permission_outcome.get("approval_requirement"),
            governance_reason=permission_outcome.get("governance_reason"),
            deny_reason=permission_outcome.get("deny_reason"),
            provenance_summary=dict(permission_outcome.get("provenance_summary") or {}),
            runtime_narrowing_reason=permission_outcome.get("runtime_narrowing_reason"),
            policy_snapshot_fingerprint=permission_outcome.get("policy_snapshot_fingerprint"),
            future=asyncio.get_running_loop().create_future(),
        )

        # Register pending permission
        async with self._ws_registry_lock:
            if self._active_prompts.get(session_id) is not operation or operation.cancelled:
                return ACPMessage(jsonrpc="2.0", id=msg.id, result={"outcome": {"outcome": "cancelled"}})
            if session_id not in self._ws_registry:
                self._ws_registry[session_id] = SessionWebSocketRegistry(session_id=session_id)
            self._ws_registry[session_id].pending_permissions[request_id] = pending
            operation.permission_ids.add(request_id)

        # Broadcast permission request to any attached WS observers & publish to EventBus
        permission_message = {
            "type": "permission_request",
            "request_id": request_id,
            "session_id": session_id,
            "attempt_id": operation.attempt_id,
            "generation": operation.generation,
            "tool_name": tool_name,
            "tool_arguments": tool_arguments,
            "tier": tier,
            "approval_requirement": permission_outcome.get("approval_requirement"),
            "governance_reason": permission_outcome.get("governance_reason"),
            "provenance_summary": permission_outcome.get("provenance_summary"),
            "runtime_narrowing_reason": permission_outcome.get("runtime_narrowing_reason"),
            "policy_snapshot_fingerprint": permission_outcome.get("policy_snapshot_fingerprint"),
            "timeout_seconds": PERMISSION_TIMEOUT_SECONDS,
        }
        if isinstance(governance, dict) and governance:
            permission_message["governance"] = governance
        seq = await _publish_acp_bus_event(
            session_id,
            "permission_request",
            permission_message,
            metadata={"attempt_id": operation.attempt_id, "generation": operation.generation},
        )
        if seq > 0:
            permission_message["sequence"] = seq
        await self._persist_pending_decision(
            request_id=request_id,
            session_id=session_id,
            attempt_id=operation.attempt_id,
            generation=operation.generation,
            decision_kind="permission",
            tool_name=tool_name,
            payload=permission_message,
        )

        # Wait for permission response (WS or REST) until server deadline (D5: parks even at 0 WS observers)
        settled_status = "cancelled"
        try:
            await self._broadcast_to_session(session_id, permission_message)
            result = await asyncio.wait_for(
                pending.future,
                timeout=PERMISSION_TIMEOUT_SECONDS,
            )
            settled_status = str((result or {}).get("outcome") or "resolved")
            logger.info("Permission {} for tool {} result: {}", request_id, tool_name, result)
            return ACPMessage(
                jsonrpc="2.0",
                id=msg.id,
                result={"outcome": result},
            )
        except asyncio.TimeoutError:
            settled_status = "timeout"
            logger.warning("Permission request {} timed out for tool {}", request_id, tool_name)
            return ACPMessage(
                jsonrpc="2.0",
                id=msg.id,
                result={"outcome": {"outcome": "denied", "deny_reason": "permission_timeout"}},
            )
        finally:
            await self._resolve_persisted_decision(request_id, status=settled_status)
            operation.permission_ids.discard(request_id)
            async with self._ws_registry_lock:
                registry = self._ws_registry.get(session_id)
                if registry is not None and registry.pending_permissions.get(request_id) is pending:
                    registry.pending_permissions.pop(request_id, None)


_runner_client: ACPRunnerClient | None = None
_runner_lock = asyncio.Lock()
_sandbox_client: Any | None = None


def get_existing_runner_client() -> Any | None:
    """Return the configured running client without creating a runtime."""
    from tldw_Server_API.app.core.Agent_Client_Protocol.config import load_acp_sandbox_config

    try:
        sandbox_config = load_acp_sandbox_config()
    except _ACP_GOVERNANCE_NONCRITICAL_EXCEPTIONS:
        return None
    client = _sandbox_client if sandbox_config and sandbox_config.enabled else _runner_client
    return client if client is not None and client.is_running else None


async def get_runner_client() -> ACPRunnerClient:
    global _runner_client
    global _sandbox_client
    async with _runner_lock:
        try:
            from tldw_Server_API.app.core.Agent_Client_Protocol.config import load_acp_sandbox_config
            sb_cfg = load_acp_sandbox_config()
        except Exception:
            sb_cfg = None
        if sb_cfg and getattr(sb_cfg, "enabled", False):
            if _sandbox_client is None or not getattr(_sandbox_client, "is_running", True):
                from tldw_Server_API.app.core.Agent_Client_Protocol.sandbox_runner_client import (
                    ACPSandboxRunnerManager,
                )
                _sandbox_client = ACPSandboxRunnerManager(sb_cfg)
                await _sandbox_client.start()
            return _sandbox_client  # type: ignore[return-value]
        if _runner_client is not None and not _runner_client.is_running:
            await _runner_client.shutdown()
            _runner_client = None
        if _runner_client is None:
            candidate = ACPRunnerClient.from_config()
            try:
                await candidate.start()
            except BaseException:
                # Cancellation while joining callbacks must not release the
                # singleton lock before the failed process has been reaped.
                await await_cancellation_safe_cleanup(candidate.shutdown())
                raise
            _runner_client = candidate
        return _runner_client
