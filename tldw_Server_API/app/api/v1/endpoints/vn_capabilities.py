"""VN platform capabilities endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from tldw_Server_API.app.api.v1.schemas.vn_capabilities_schemas import VNCapabilitiesResponse
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.DB_Management.VNPolicy_DB import VNPolicyProfileStore
from tldw_Server_API.app.core.VN_Platform.capabilities import build_vn_capabilities

router = APIRouter(prefix="/vn-capabilities", tags=["vn-capabilities"])


@router.get("", response_model=VNCapabilitiesResponse, operation_id="get_vn_capabilities")
async def get_vn_capabilities(request: Request, db_pool: DatabasePool = Depends(get_db_pool)) -> VNCapabilitiesResponse:
    """Return route-aware capability metadata for VN clients."""
    store = await VNPolicyProfileStore.for_pool(db_pool, initialize=False)
    policy, generation = await store.get_visible_profile_summaries_cached()
    return VNCapabilitiesResponse.model_validate(
        build_vn_capabilities(request.app.routes, policy_profiles=policy, generation_profiles=generation)
    )
