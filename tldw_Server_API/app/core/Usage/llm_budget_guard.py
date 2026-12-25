from __future__ import annotations

import os

from fastapi import HTTPException, Request
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.auth_governor import get_auth_governor
from tldw_Server_API.app.core.AuthNZ.key_resolution import resolve_api_key_by_hash
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.testing import env_flag_enabled
from tldw_Server_API.app.core.Usage.llm_budget_admission import budget_already_admitted, budget_principal


async def enforce_llm_budget(request: Request) -> None:
    """FastAPI dependency for a single LLM request already checked by middleware."""
    await enforce_llm_call_budget(request, reuse_request_admission=True)


async def enforce_llm_call_budget(request: Request, *, reuse_request_admission: bool) -> None:
    """
    Enforces LLM budgets for virtual API keys on incoming requests.

    If budget enforcement is enabled and the request is associated with an API key that is marked virtual, verifies the key's token and USD limits and raises HTTPException(402) with a detail payload when the key is over its budget. This dependency is a no-op for requests without an API key or when virtual keys or budget enforcement are disabled.
    """
    settings = get_settings()
    _dbg = (
        env_flag_enabled("BUDGET_MW_DEBUG")
        or os.getenv("PYTEST_CURRENT_TEST") is not None
    )
    if not getattr(settings, "VIRTUAL_KEYS_ENABLED", True):
        return
    if not getattr(settings, "LLM_BUDGET_ENFORCE", True):
        return

    # Already bound by earlier auth dependency?
    key_id: int | None = getattr(request.state, "api_key_id", None)

    # Otherwise, resolve from headers deterministically
    if not key_id:
        api_key = request.headers.get("X-API-KEY") or request.headers.get("x-api-key")
        if not api_key:
            auth = request.headers.get("authorization") or request.headers.get("Authorization")
            if isinstance(auth, str) and auth.lower().startswith("bearer "):
                api_key = auth.split(" ", 1)[1].strip()

        if api_key:
            info = await resolve_api_key_by_hash(api_key, settings=settings)
            if info:
                key_id = info.get("id")
                try:
                    request.state.api_key_id = key_id
                    request.state.user_id = info.get("user_id")
                except Exception as exc:
                    # Do not proceed silently with missing auth state; log with context and stop.
                    user_id_value = info.get("user_id") if isinstance(info, dict) else None
                    path = getattr(getattr(request, "url", None), "path", None) or request.scope.get("path")
                    logger.exception(
                        "LLM guard: failed to set request.state attributes (path={path}, api_key_id={key_id}, user_id={user_id})",
                        path=path,
                        key_id=key_id,
                        user_id=user_id_value,
                    )
                    raise HTTPException(
                        status_code=500,
                        detail={
                            "error": "internal_state_error",
                            "message": "Failed to attach authorization context to request state",
                            "details": {
                                "path": path,
                                "attributes": ["api_key_id", "user_id"],
                            },
                        },
                    ) from exc
            elif _dbg:
                logger.debug("LLM guard: no key_id found via hash lookup")

    if not key_id:
        # JWT or anonymous path; budgets apply only to API keys
        if _dbg:
            logger.debug("LLM guard: skipping budget enforcement (no api_key_id)")
        return

    principal = budget_principal(request, key_id)
    # A middleware decision covers one HTTP request, not each generation in an RPC batch.
    if reuse_request_admission and budget_already_admitted(request, principal, key_id):
        return

    auth_gov = await get_auth_governor()
    result = await auth_gov.check_llm_budget_for_api_key(principal, key_id)

    # A failed inspection has no limits. Honor the governor's denial before the non-virtual shortcut.
    if result.get("over") and result.get("error") == "budget_check_failed":
        raise HTTPException(
            status_code=503,
            detail={"error": "budget_check_failed", "message": "LLM budget check unavailable"},
        )

    limits = result.get("limits") or {}
    if not limits or not limits.get("is_virtual"):
        if _dbg:
            logger.debug(f"LLM guard: key {key_id} not virtual or limits missing; skipping")
        return

    if _dbg:
        debug_limits = result.get("limits", {}) or {}
        subset = {
            "llm_budget_day_tokens": debug_limits.get("llm_budget_day_tokens"),
            "llm_budget_day_usd": debug_limits.get("llm_budget_day_usd"),
            "llm_budget_month_tokens": debug_limits.get("llm_budget_month_tokens"),
            "llm_budget_month_usd": debug_limits.get("llm_budget_month_usd"),
        }
        logger.debug(
            f"LLM guard: over_budget={result.get('over')} reasons={result.get('reasons')} "
            f"day={result.get('day')} month={result.get('month')} limits={subset}"
        )
    if result.get("over"):
        raise HTTPException(status_code=402, detail={
            "error": "budget_exceeded",
            "message": "Virtual key budget exceeded",
            "details": result,
        })
