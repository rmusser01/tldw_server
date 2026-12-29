"""FastAPI dependencies for per-user usage quotas (spec 2 §4)."""

from __future__ import annotations

from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from typing import Any

from fastapi import Depends, HTTPException, status

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.exceptions import LLMQuotaExceededError
from tldw_Server_API.app.core.Usage.llm_call_context import (
    bind_llm_call_user,
    mark_llm_quota_prechecked,
)
from tldw_Server_API.app.core.Usage.own_key_credentials import (
    users_own_key_credentials as _core_users_own_key_credentials,
)
from tldw_Server_API.app.core.Usage.own_key_credentials import (
    users_own_key_serves,
)
from tldw_Server_API.app.core.Usage.quota_checks import (
    as_quota_user_id,
    llm_quota_refusal,
    rag_queries_decision,
    seconds_until_utc_midnight,
)


class MediaAnalysisQuotaDeniedBeforeSave(HTTPException):
    """Only the analysis admission check ran; provider execution and media storage have not started."""


@contextmanager
def media_analysis_quota_before_save() -> Iterator[None]:
    """Preserve the existing HTTP refusal while identifying a retryable, unpublished attempt."""
    try:
        yield
    except HTTPException as exc:
        if exc.status_code != status.HTTP_402_PAYMENT_REQUIRED:
            raise
        raise MediaAnalysisQuotaDeniedBeforeSave(exc.status_code, exc.detail, headers=exc.headers) from exc


async def enforce_rag_query_quota(user_id: Any, units: int) -> None:
    """402 limit_exceeded when the user's daily RAG-query allowance would be exceeded."""
    decision = await rag_queries_decision(user_id, units)
    if decision.allowed:
        return
    raise HTTPException(
        status_code=status.HTTP_402_PAYMENT_REQUIRED,
        detail={
            "error": "limit_exceeded",
            "category": "rag_queries_day",
            "current": int(decision.used),
            "limit": decision.limit,
            "message": "Daily RAG query limit reached",
        },
        headers={"Retry-After": str(seconds_until_utc_midnight())},
    )


def require_rag_query_quota(units: int = 1):
    """Dependency factory enforcing ``limits.rag_queries_per_day`` for the request user."""

    async def _check(current_user: User = Depends(get_request_user)) -> None:
        await enforce_rag_query_quota(getattr(current_user, "id", None), units)

    return _check


async def users_own_key_credentials(
    user_id: Any, provider: str | None, *, model: str | None = None, policy: bool = True
) -> Any:
    """Delegate to the core BYOK credential resolver while preserving monkeypatch compatibility on ``users_own_key_serves``."""
    return await _core_users_own_key_credentials(
        user_id,
        provider,
        model=model,
        policy=policy,
        _serves_fn=users_own_key_serves,
    )


async def enforce_llm_quota(
    user_id: Any,
    estimated_tokens: int = 1,
    *,
    provider: str | Collection[str | None] | None = None,
    own_key: bool | None = None,
) -> None:
    """402 limit_exceeded when the user is over an LLM quota; otherwise mark the request admitted (spec §4a).

    An over-limit user whose ``provider`` runs on their own key is let through
    unmarked: each call is then checked where its key is known, and a call on
    the user's own key is not checked (TASK-13955). ``provider`` names the
    provider of every LLM call the request makes: one name, or several (an
    evaluation batch's items, TASK-13956). A request that names none, or names
    one the user has no own key for, is refused. ``own_key`` is the caller's
    ``users_own_key_serves`` answer for a single provider, when it already has
    one; None looks it up, and so does a collection, whatever ``own_key`` says.
    """
    # Preserve the authenticated identity for provider reservations, including
    # streamed and native calls without an ambient content database scope.
    bind_llm_call_user(as_quota_user_id(user_id))
    refusal = await llm_quota_refusal(user_id, estimated_tokens)
    if refusal is None:
        mark_llm_quota_prechecked()
        return
    names = [provider] if isinstance(provider, str) else list(provider or ())
    if not isinstance(provider, str):
        own_key = None  # a caller's answer is for one provider; several are each looked up
    if names and all(names) and (own_key if own_key is not None else await _own_key_serves_each(user_id, names)):
        return
    raise LLMQuotaExceededError(**asdict(refusal))


async def enforce_llm_quota_on_own_key(user_id: Any, provider: str | None, *, model: str | None = None) -> Any:
    """``enforce_llm_quota`` for a request whose LLM calls all run on ``provider``, with the handle for the
    user's own key for it (``users_own_key_credentials``) as its answer; returns that handle, or None for the
    server's key (TASK-15426). An over-limit user is let through, unmarked, only when the handle was issued.
    """
    handle = await users_own_key_credentials(user_id, provider, model=model)
    await enforce_llm_quota(user_id, provider=provider, own_key=handle is not None)
    return handle


async def _own_key_serves_each(user_id: Any, providers: list[str]) -> bool:
    """``users_own_key_serves`` for each provider once, stopping at the first that is not the user's own key."""
    for name in dict.fromkeys(providers):
        if not await users_own_key_serves(user_id, name):
            return False
    return True


async def require_llm_quota(current_user: User = Depends(get_request_user)) -> None:
    """``enforce_llm_quota`` as a dependency, for endpoints that always do LLM work."""
    await enforce_llm_quota(getattr(current_user, "id", None))


async def enforce_llm_quota_if_the_router_was_refused(user_id: Any, routing_debug: Any) -> None:
    """The 402 when auto-routing found candidates but no route because its router call was refused at the call.

    The quota refused the router call, so the request gets the 402, not ``503 auto_routing_failed``
    (TASK-13956). Preserves the router call's original refusal payload so the 402 cannot degrade
    into a 503 if a subsequent quota check would admit or fail. A router call that failed for any
    other reason keeps the 503, for every user.
    """
    router = routing_debug.get("llm_router") if isinstance(routing_debug, dict) else None
    if isinstance(router, dict) and router.get("error") == LLMQuotaExceededError.__name__:
        preserved = router.get("quota_refusal")
        if isinstance(preserved, dict):
            required = ("category", "current", "limit", "message", "retry_after")
            if all(key in preserved for key in required):
                raise LLMQuotaExceededError(
                    category=str(preserved["category"]),
                    current=preserved["current"],
                    limit=preserved["limit"],
                    message=str(preserved["message"]),
                    retry_after=int(preserved["retry_after"]),
                )
        await enforce_llm_quota(user_id)
