"""Shared admission for fresh and resumed RAG batches."""

from typing import Any

from fastapi import HTTPException, Request, Response

from tldw_Server_API.app.api.v1.API_Deps import billing_deps
from tldw_Server_API.app.api.v1.API_Deps.usage_quota_deps import enforce_rag_query_quota
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Billing.enforcement import LimitCategory


async def admit_batch(
    request: Request,
    response: Response,
    principal: AuthPrincipal,
    user_id: int | None,
    units: int,
    *,
    checkpoint_config: dict[str, Any] | None = None,
) -> None:
    """Validate the billing selection for the execution owner before dispatch."""
    try:
        raw = request.query_params.get("org_id", request.headers.get("X-TLDW-Org-Id"))
        selected = int(raw) if raw is not None else None
    except ValueError:
        raise HTTPException(status_code=422, detail="Invalid organization ID") from None
    if checkpoint_config is not None and "billing_org_id" in checkpoint_config:
        saved_org = checkpoint_config["billing_org_id"]
        if selected is not None and selected != saved_org:
            raise HTTPException(status_code=403, detail="Checkpoint billing organization mismatch")
        if saved_org is None:
            # Unlike legacy checkpoints, this batch was explicitly admitted without an organization.
            if await billing_deps.billing_checks_active() and not billing_deps._allow_orgless_billing_access():
                raise HTTPException(
                    status_code=403, detail="An active organization context is required for billing enforcement"
                )
            request.state.rag_billing_org_id = None
            await enforce_rag_query_quota(user_id, units)
            return
        if type(saved_org) is not int or saved_org < 1:
            raise HTTPException(status_code=403, detail="Invalid checkpoint billing organization")
        selected = saved_org
    if checkpoint_config is not None and principal.user_id != user_id and user_id is not None:
        # An administering caller cannot lend their memberships or exemption to the owner.
        principal = AuthPrincipal(kind="user", user_id=user_id)
    check = billing_deps.require_within_limit(LimitCategory.RAG_QUERIES_DAY, units)
    try:
        await check(response=response, principal=principal, request=request, x_tldw_org_id=None, org_id=selected)
        await enforce_rag_query_quota(user_id, units)
    except HTTPException as exc:
        exc.headers = {**billing_deps.billing_headers(response), **(exc.headers or {})}
        raise
