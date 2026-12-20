"""
billing_deps.py

FastAPI dependencies for billing and limit enforcement.
Provides guards that check subscription limits before allowing operations.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, TypeAlias
from uuid import uuid4

from fastapi import Depends, Header, HTTPException, Query, Request, Response, status
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.API_Deps.org_deps import _is_membership_active
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.platform_admin import PLATFORM_ADMIN_PERMISSIONS
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.Billing.enforcement import (
    EnforcementAction,
    LimitCategory,
    LimitCheckResult,
    billing_checks_active,
    enforcement_enabled,
    get_billing_enforcer,
)
from tldw_Server_API.app.core.Resource_Governance import cost_units

# FastAPI injects the concrete request. Direct callers may omit it.
if TYPE_CHECKING:
    _BillingRequest: TypeAlias = Request | None
else:
    _BillingRequest = Request

# Warning header name for soft limit notifications
BILLING_WARNING_HEADER = "X-Billing-Warning"
BILLING_LIMIT_HEADER = "X-Billing-Limit"
BILLING_USAGE_HEADER = "X-Billing-Usage"
_BILLING_HEADERS = (BILLING_LIMIT_HEADER, BILLING_USAGE_HEADER, BILLING_WARNING_HEADER)
_ADMIN_CLAIM_PERMISSIONS = PLATFORM_ADMIN_PERMISSIONS  # see core/AuthNZ/platform_admin.py


def billing_headers(response: Response) -> dict[str, str]:
    """Return only the public meter headers written by the limit checker."""
    return {name: value for name in _BILLING_HEADERS if (value := response.headers.get(name)) is not None}


def propagate_billing_headers(source: Response, target: Response) -> None:
    """Copy billing headers written by ``require_within_limit`` onto an explicit JSONResponse."""
    target.headers.update(billing_headers(source))


def _principal_has_admin_claims(principal: AuthPrincipal) -> bool:
    roles = {str(role).strip().lower() for role in (principal.roles or []) if str(role).strip()}
    if "admin" in roles:
        return True
    permissions = {
        str(permission).strip().lower() for permission in (principal.permissions or []) if str(permission).strip()
    }
    return bool(permissions & _ADMIN_CLAIM_PERMISSIONS)


def _allow_orgless_billing_access() -> bool:
    """
    Return True when org-less billing checks are acceptable.

    Single-user mode has no organization context by design and should remain
    permissive. Multi-user mode must require explicit org context.
    """
    try:
        from tldw_Server_API.app.core.AuthNZ.settings import get_settings
        from tldw_Server_API.app.core.testing import is_explicit_pytest_runtime, is_test_mode

        settings = get_settings()
        auth_mode = str(getattr(settings, "AUTH_MODE", "") or "").strip().lower()
        if auth_mode == "single_user":
            return True
        # Keep auth/claims/quota-focused test suites independent from org billing
        # context setup unless they explicitly monkeypatch this guard.
        return is_test_mode() or is_explicit_pytest_runtime()
    except Exception:
        # Fail closed when settings resolution fails.
        return False


async def _resolve_org_id(
    principal: AuthPrincipal,
    org_id: int | None = None,
    x_tldw_org_id: int | None = None,
) -> int | None:
    """
    Resolve the organization ID for billing purposes.

    Priority:
    1. org_id query parameter
    2. X-TLDW-Org-Id header
    3. Validated active organization from the principal
    4. First org in user's membership list
    5. None (user has no orgs)
    """
    try:
        pool = await get_db_pool()
        repo = AuthnzOrgsTeamsRepo(db_pool=pool)

        def _check_claim_scope(selected_org_id: int) -> None:
            if principal.org_ids and selected_org_id not in principal.org_ids:
                if principal.kind == "api_key" or not _principal_has_admin_claims(principal):
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail="Organization is outside the credential scope",
                    )

        if org_id is not None:
            _check_claim_scope(org_id)
            if _principal_has_admin_claims(principal):
                return org_id
            membership = await repo.get_org_member(org_id, principal.user_id)
            if not membership or not _is_membership_active(membership):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="You do not have active access to the specified organization",
                )
            return org_id

        if x_tldw_org_id is not None:
            _check_claim_scope(x_tldw_org_id)
            if _principal_has_admin_claims(principal):
                return x_tldw_org_id
            membership = await repo.get_org_member(x_tldw_org_id, principal.user_id)
            if membership and _is_membership_active(membership):
                return x_tldw_org_id
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have active access to the specified organization",
            )

        if principal.active_org_id is not None:
            active_org_id = int(principal.active_org_id)
            _check_claim_scope(active_org_id)
            if _principal_has_admin_claims(principal):
                return active_org_id
            membership = await repo.get_org_member(active_org_id, principal.user_id)
            if membership and _is_membership_active(membership):
                return active_org_id
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have active access to the active organization",
            )

        memberships = await repo.list_org_memberships_for_user(principal.user_id)
        if memberships:
            for membership in memberships:
                if principal.org_ids and membership.get("org_id") not in principal.org_ids:
                    continue
                if _is_membership_active(membership):
                    return membership.get("org_id")
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have an active organization membership",
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to resolve org_id for billing enforcement")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to resolve organization for billing enforcement",
        ) from exc

    return None


async def get_billing_org_id(
    principal: AuthPrincipal = Depends(get_auth_principal),
    x_tldw_org_id: int | None = Header(None, alias="X-TLDW-Org-Id"),
    org_id: int | None = Query(None, description="Organization ID"),
) -> int | None:
    """
    Resolve the billing org ID without enforcing any limit.

    Returns None when enforcement is disabled, the user has no org,
    or single-user mode is active.  Intended for handler bodies that
    need an org_id to create a ``LimitEnforcer`` context manager.
    """
    if not await billing_checks_active():
        return None
    try:
        resolved = await _resolve_org_id(principal, org_id, x_tldw_org_id)
    except HTTPException:
        if _allow_orgless_billing_access():
            return None
        raise
    return resolved


async def resolve_org_id_for_principal(principal: AuthPrincipal) -> int | None:
    """
    Resolve the billing org ID from an ``AuthPrincipal`` without FastAPI DI.

    Useful in WebSocket handlers where ``Depends()`` is unavailable.
    Returns None when enforcement is disabled or org context is absent.
    """
    if not await billing_checks_active():
        return None
    try:
        return await _resolve_org_id(principal, None, None)
    except HTTPException:
        if _allow_orgless_billing_access():
            return None
        raise
    except Exception:
        logger.debug("resolve_org_id_for_principal failed")
        return None


def require_within_limit(category: LimitCategory, units: int = 1):
    """
    Dependency factory that enforces a billing limit.

    Blocks requests that would exceed the organization's limit.
    Adds warning headers when approaching limits.

    Args:
        category: The limit category to check
        units: Number of units this operation will consume

    Usage:
        @router.post("/chat")
        async def chat(
            _: LimitCheckResult = Depends(require_within_limit(LimitCategory.LLM_TOKENS_MONTH, 1000))
        ):
            ...
    """

    async def _check_limit(
        response: Response,
        principal: AuthPrincipal = Depends(get_auth_principal),
        x_tldw_org_id: int | None = Header(None, alias="X-TLDW-Org-Id"),
        org_id: int | None = Query(None, description="Organization ID"),
        request: _BillingRequest = None,
    ) -> LimitCheckResult:
        # Only RAG's HTTP ledger needs a verified selection when plan checks are disabled.
        rag_request = request if category == LimitCategory.RAG_QUERIES_DAY else None
        if not await billing_checks_active():
            if rag_request is not None:
                try:
                    rag_request.state.rag_billing_org_id = await _resolve_org_id(principal, org_id, x_tldw_org_id)
                except HTTPException:
                    # No verified org. Keep per-user telemetry without charging a different membership.
                    rag_request.state.rag_billing_org_id = None
            return LimitCheckResult(
                category=category.value,
                action=EnforcementAction.ALLOW,
                current=0,
                limit=-1,
                percent_used=0,
                unlimited=True,
            )

        # Resolve org_id
        org_id = await _resolve_org_id(principal, org_id, x_tldw_org_id)
        if rag_request is not None:
            rag_request.state.rag_billing_org_id = org_id

        if org_id is None:
            if _allow_orgless_billing_access():
                # No org is expected in single-user mode.
                return LimitCheckResult(
                    category=category.value,
                    action=EnforcementAction.ALLOW,
                    current=0,
                    limit=-1,
                    percent_used=0,
                    unlimited=True,
                )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="An active organization context is required for billing enforcement",
            )

        # Check the limit
        enforcer = get_billing_enforcer()
        result = await enforcer.check_limit(org_id, category, requested_units=units)

        # Add headers
        response.headers[BILLING_LIMIT_HEADER] = str(result.limit) if not result.unlimited else "unlimited"
        response.headers[BILLING_USAGE_HEADER] = str(result.current)

        if result.should_warn and result.message:
            response.headers[BILLING_WARNING_HEADER] = result.message

        # Block if limit exceeded
        if result.should_block:
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED
                if result.action == EnforcementAction.SOFT_BLOCK
                else status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "error": "limit_exceeded",
                    "category": category.value,
                    "current": result.current,
                    "limit": result.limit,
                    "message": result.message or f"Limit exceeded for {category.value}",
                    "upgrade_url": "/billing/plans",  # Frontend can use this
                },
                headers={
                    "Retry-After": str(result.retry_after) if result.retry_after else "3600",
                },
            )

        return result

    return _check_limit


def require_feature(feature: str):
    """
    Dependency factory that checks feature access.

    Blocks requests if the organization doesn't have access to the feature.

    Args:
        feature: Feature name (e.g., "advanced_analytics", "sso_enabled")

    Usage:
        @router.get("/analytics")
        async def get_analytics(
            _: bool = Depends(require_feature("advanced_analytics"))
        ):
            ...
    """

    async def _check_feature(
        principal: AuthPrincipal = Depends(get_auth_principal),
        x_tldw_org_id: int | None = Header(None, alias="X-TLDW-Org-Id"),
        org_id: int | None = Query(None, description="Organization ID"),
    ) -> bool:
        # Skip enforcement if disabled
        if not await billing_checks_active():
            return True

        # Resolve org_id
        org_id = await _resolve_org_id(principal, org_id, x_tldw_org_id)

        if org_id is None:
            if _allow_orgless_billing_access():
                # No org is expected in single-user mode.
                return True
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="An active organization context is required for billing feature checks",
            )

        # Check feature access
        enforcer = get_billing_enforcer()
        has_access = await enforcer.check_feature_access(org_id, feature)

        if not has_access:
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail={
                    "error": "feature_not_available",
                    "feature": feature,
                    "message": f"Your subscription plan does not include {feature.replace('_', ' ')}",
                    "upgrade_url": "/billing/plans",
                },
            )

        return True

    return _check_feature


async def get_org_limits(
    principal: AuthPrincipal = Depends(get_auth_principal),
    x_tldw_org_id: int | None = Header(None, alias="X-TLDW-Org-Id"),
    org_id: int | None = Query(None, description="Organization ID"),
) -> dict[str, Any]:
    """
    Dependency that returns the current org's subscription limits.

    Use this when you need to access limits for informational purposes
    without enforcing them.
    """
    org_id = await _resolve_org_id(principal, org_id, x_tldw_org_id)

    if org_id is None:
        if _allow_orgless_billing_access():
            # Return permissive defaults in single-user mode.
            return {
                "api_calls_day": -1,
                "llm_tokens_month": -1,
                "storage_mb": -1,
                "team_members": -1,
                "unlimited": True,
            }
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="An active organization context is required to fetch billing limits",
        )

    enforcer = get_billing_enforcer()
    return await enforcer.get_org_limits(org_id)


async def add_billing_headers(
    response: Response,
    principal: AuthPrincipal = Depends(get_auth_principal),
    x_tldw_org_id: int | None = Header(None, alias="X-TLDW-Org-Id"),
    org_id: int | None = Query(None, description="Organization ID"),
) -> None:
    """
    Dependency that adds billing info headers to the response.

    Useful for endpoints that don't enforce limits but want to inform
    clients about their usage.
    """
    if not await billing_checks_active():
        return

    org_id = await _resolve_org_id(principal, org_id, x_tldw_org_id)
    if org_id is None:
        return

    try:
        enforcer = get_billing_enforcer()
        limits = await enforcer.get_org_limits(org_id)
        usage = await enforcer.get_org_usage(org_id)

        # Add summary headers
        response.headers["X-Billing-Plan-Api-Limit"] = str(limits.get("api_calls_day", "unlimited"))
        response.headers["X-Billing-Api-Usage-Today"] = str(usage.api_calls_today)

    except Exception:
        logger.debug("Failed to add billing headers")


class LimitEnforcer:
    """
    Context manager for limit enforcement with automatic recording.

    Usage:
        async with LimitEnforcer(org_id, LimitCategory.LLM_TOKENS_MONTH, estimated=1000) as enforcer:
            # Do the operation
            actual_tokens = await call_llm(...)
            enforcer.record_actual(actual_tokens)
    """

    def __init__(
        self,
        org_id: int,
        category: LimitCategory,
        estimated_units: int = 1,
        *,
        op_id: str | None = None,
    ):
        self._op_id = op_id
        self._settlement: tuple[int, str, datetime] | None = None
        self.org_id = org_id
        self.category = category
        self.estimated_units = estimated_units
        self.actual_units: int | None = None
        self._enforcer = get_billing_enforcer()
        self._check_result: LimitCheckResult | None = None

    async def __aenter__(self) -> LimitEnforcer:
        """Check limit on entry."""
        self.actual_units = None
        if self._op_id is None:
            self._settlement = None
        if await billing_checks_active():
            self._check_result = await self._enforcer.check_limit(
                self.org_id,
                self.category,
                requested_units=self.estimated_units,
            )

            if self._check_result.should_block:
                status_code = (
                    status.HTTP_402_PAYMENT_REQUIRED
                    if self._check_result.action == EnforcementAction.SOFT_BLOCK
                    else status.HTTP_429_TOO_MANY_REQUESTS
                )
                raise HTTPException(
                    status_code=status_code,
                    detail={
                        "error": "limit_exceeded",
                        "category": self.category.value,
                        "message": self._check_result.message,
                    },
                )

        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Record actual usage on exit (if operation succeeded)."""
        if self.actual_units is not None:
            if exc_type is None and enforcement_enabled():
                await self.settle_actual(self.actual_units)
            else:
                self._enforcer.invalidate_cache(self.org_id)

    async def settle_actual(self, units: int) -> None:
        """Mirror one completed operation. Retrying preserves its units, UTC day and cache delta."""
        invalidate = False
        if self._settlement is None:
            try:
                units = int(units)
            except (TypeError, ValueError, OverflowError):
                units = 0
            if units <= 0:
                self._enforcer.invalidate_cache(self.org_id)
                return
            self._settlement = (units, self._op_id or f"billing:{uuid4().hex}", datetime.now(timezone.utc))
            try:
                updated = self._enforcer.apply_usage_delta(self.org_id, self.category, units)
            except Exception:
                logger.debug("LimitEnforcer usage delta recording failed")
                updated = False
            invalidate = not updated

        units, op_id, occurred_at = self._settlement
        tokens = units if self.category == LimitCategory.LLM_TOKENS_MONTH else 0
        minutes = float(units) if self.category == LimitCategory.TRANSCRIPTION_MINUTES_MONTH else 0.0
        requests = units if self.category in (LimitCategory.API_CALLS_DAY, LimitCategory.RAG_QUERIES_DAY) else 0
        if tokens or minutes or requests:
            try:
                await cost_units.record_cost_units_for_entity(
                    entity_scope="org", entity_value=str(self.org_id), tokens=tokens, minutes=minutes,
                    requests=requests, op_id=op_id, occurred_at=occurred_at,
                )
            except Exception:
                logger.debug("LimitEnforcer cost-units ledger write failed")
        if invalidate:
            self._enforcer.invalidate_cache(self.org_id)

    def record_actual(self, units: int) -> None:
        """Record the actual units consumed by the operation."""
        self.actual_units = units

    @property
    def check_result(self) -> LimitCheckResult | None:
        """Get the limit check result."""
        return self._check_result
