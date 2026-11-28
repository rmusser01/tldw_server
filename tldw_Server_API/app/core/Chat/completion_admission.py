"""Admission-side helpers of the chat completion use cases (TASK-13950.26)."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from collections import defaultdict, deque
from weakref import WeakKeyDictionary

from fastapi import HTTPException, Request
from loguru import logger

from tldw_Server_API.app.core.Chat.Chat_Deps import ChatAPIError
from tldw_Server_API.app.core.Chat.chat_exceptions import ChatDatabaseError, ChatModuleException
from tldw_Server_API.app.core.Chat_Macros.service import ChatMacroCatalogItem, ChatMacrosService
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError, ConflictError, InputError
from tldw_Server_API.app.core.Resource_Governance.deps import derive_entity_key
from tldw_Server_API.app.core.Resource_Governance.governor import RGRequest
from tldw_Server_API.app.core.testing import is_truthy as _shared_is_truthy


_CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS = (
    asyncio.TimeoutError,
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    UnicodeDecodeError,
    json.JSONDecodeError,
    ChatAPIError,
    HTTPException,
    ChatModuleException,
    ChatDatabaseError,
    CharactersRAGDBError,
    ConflictError,
    InputError,
)


def _mandatory_audit_unavailable_detail() -> dict[str, str]:
    """Return the standardized chat-module payload for mandatory audit failures."""
    return {
        "error_code": "mandatory_audit_unavailable",
        "message": "Mandatory audit persistence is currently unavailable",
    }


# Test-mode only: lightweight recent-call tracker to heuristically detect
# concurrent bursts in integration tests and avoid suite-order flakiness
_RECENT_CALLS_WINDOW_SEC = 0.25
_RECENT_CALLS_MIN_CONCURRENT = 3
_recent_calls_by_user: dict[str, deque] = defaultdict(lambda: deque(maxlen=16))
_active_request_counts: dict[str, int] = defaultdict(int)
_active_request_locks: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = WeakKeyDictionary()
_active_request_guard = threading.Lock()


def _get_active_request_lock() -> asyncio.Lock:
    """
    Return an asyncio.Lock scoped to the current event loop.
    Using a WeakKeyDictionary avoids retaining locks for closed loops.
    """
    loop = asyncio.get_running_loop()
    with _active_request_guard:
        lock = _active_request_locks.get(loop)
        if lock is None:
            lock = asyncio.Lock()
            _active_request_locks[loop] = lock
    return lock


def _find_enabled_chat_macro(
    service: ChatMacrosService,
    command: str,
) -> ChatMacroCatalogItem | None:
    """Return the enabled macro bound to a slash command, if one exists."""
    normalized = str(command or "").strip().lower()
    if not normalized:
        return None
    return next(
        (item for item in service.list_macros() if item.enabled and item.command == normalized),
        None,
    )


class _ChatMacroJobsUnavailableError(RuntimeError):
    """Raised when a macro run cannot be dispatched because Jobs is unavailable."""


async def _increment_active_request(user_id: str) -> int:
    """Increment the active request counter for a user and return the new count.

    Note: Uses only asyncio.Lock for synchronization. The threading.Lock
    (_active_request_guard) is only used for lazy initialization of the
    per-loop asyncio lock, not for protecting the counter dict operations.
    This avoids deadlock risk from nested sync/async locking.
    """
    lock = _get_active_request_lock()
    async with lock:
        _active_request_counts[user_id] += 1
        return _active_request_counts[user_id]


async def _decrement_active_request(user_id: str) -> None:
    """Decrement the active request counter for a user.

    Note: Uses only asyncio.Lock for synchronization. See _increment_active_request
    for rationale on avoiding nested sync/async locking.
    """
    lock = _get_active_request_lock()
    async with lock:
        current = _active_request_counts.get(user_id, 0)
        if current <= 1:
            _active_request_counts.pop(user_id, None)
        else:
            _active_request_counts[user_id] = current - 1


async def _maybe_rg_shadow_chat_decision(
    request: Request | None,
    limiter_user_id: str,
    limiter_conversation_id: str | None,  # noqa: ARG001 - intentionally unused (reserved for future use)
    estimated_tokens: int,
    legacy_allowed: bool,
) -> None:
    """
    Optional shadow-mode comparison between the legacy ConversationRateLimiter and
    the shared ResourceGovernor for chat completions.

    When RG_SHADOW_CHAT=1 and RG_ENABLED is true, this helper evaluates the same
    request against the governor (policy chat.default) and emits a
    rg_shadow_decision_mismatch_total metric when the allow/deny decisions differ.

    Control flow always follows the legacy limiter; RG is observability-only for
    *enforcement* in this path. The shadow decision uses the same governor
    instance but only issues a read-only ``check`` call, so it does not reserve
    or commit units and therefore does not consume quota or mutate governor
    windows/concurrency state. This avoids double-counting when other RG
    enforcement paths are enabled for chat.
    """
    if request is None:
        return

    try:
        if not _shared_is_truthy(os.getenv("RG_SHADOW_CHAT", "") or ""):
            return
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:  # noqa: BLE001 - defensive: RG shadow must not affect control flow
        logger.debug("RG shadow: env flag check failed, skipping shadow comparison: {}", exc)
        return

    try:
        from tldw_Server_API.app.core.config import rg_enabled as _rg_enabled_flag
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:  # noqa: BLE001 - defensive
        logger.debug("RG shadow: rg_enabled import failed, skipping shadow comparison: {}", exc)
        return

    try:
        if not bool(_rg_enabled_flag(True)):  # type: ignore[arg-type]
            return
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:  # noqa: BLE001 - defensive
        logger.debug("RG shadow: rg_enabled check failed, skipping shadow comparison: {}", exc)
        return

    try:
        gov = getattr(request.app.state, "rg_governor", None)
        if gov is None:
            return
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:  # noqa: BLE001 - defensive
        logger.debug("RG shadow: governor lookup failed, skipping shadow comparison: {}", exc)
        return

    try:
        entity = derive_entity_key(request)
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:  # noqa: BLE001 - defensive
        logger.debug("RG shadow: entity derivation failed, falling back to limiter_user_id: {}", exc)
        entity = f"user:{limiter_user_id}"

    path = request.url.path or "/api/v1/chat/completions"

    # Build RG request mirroring chat policy (requests + optional tokens)
    cats: dict[str, dict[str, int]] = {"requests": {"units": 1}}
    try:
        est_tokens = int(estimated_tokens or 0)
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:  # noqa: BLE001 - defensive
        logger.debug("RG shadow: estimated_tokens cast failed, treating as 0: {}", exc)
        est_tokens = 0
    if est_tokens > 0:
        cats["tokens"] = {"units": est_tokens}

    policy_id = "chat.default"
    try:
        loader = getattr(request.app.state, "rg_policy_loader", None)
        if loader is not None:
            snap = loader.get_snapshot()
            route_map = dict(getattr(snap, "route_map", {}) or {})
            by_path = dict(route_map.get("by_path") or {})
            for pat, pol in by_path.items():
                s = str(pat)
                if s.endswith("*"):
                    if path.startswith(s[:-1]):
                        policy_id = str(pol)
                        break
                elif path == s:
                    policy_id = str(pol)
                    break
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:  # noqa: BLE001 - defensive
        logger.debug("RG shadow: policy lookup failed, defaulting to chat.default: {}", exc)
        policy_id = "chat.default"

    try:
        dec = await gov.check(
            RGRequest(
                entity=entity,
                categories=cats,
                tags={"policy_id": policy_id, "endpoint": path},
            )
        )
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:  # noqa: BLE001 - defensive
        logger.debug("RG shadow: check failed, skipping shadow comparison: {}", exc)
        return

    legacy_dec = "allow" if legacy_allowed else "deny"
    rg_dec = "allow" if getattr(dec, "allowed", False) else "deny"

    if legacy_dec != rg_dec:
        try:
            from tldw_Server_API.app.core.Resource_Governance.metrics_rg import record_shadow_mismatch

            record_shadow_mismatch(
                module="chat",
                route=path,
                policy_id=policy_id,
                legacy=legacy_dec,
                rg=rg_dec,
            )
        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:  # noqa: BLE001 - defensive
            # Metrics must never affect control flow
            logger.debug("RG shadow: mismatch metric recording failed: {}", exc)
