from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import RequirePermission
from tldw_Server_API.app.api.v1.schemas.admin_schemas import (
    AdminCircuitBreakerListFilters,
    AdminCircuitBreakerListResponse,
    AdminCircuitBreakerStatus,
)
from tldw_Server_API.app.core.AuthNZ.permissions import SYSTEM_LOGS
from tldw_Server_API.app.core.Infrastructure.circuit_breaker import (
    registry as circuit_breaker_registry,
)

router = APIRouter()


@router.get(
    "/circuit-breakers",
    response_model=AdminCircuitBreakerListResponse,
    dependencies=[Depends(RequirePermission(SYSTEM_LOGS))],
)
async def list_unified_circuit_breakers(
    filters: AdminCircuitBreakerListFilters = Depends(),
) -> AdminCircuitBreakerListResponse:
    """List unified circuit breaker status with optional filters.

    Source classification:
    - ``memory``: breaker exists only in this process registry
    - ``persistent``: row exists only in shared persisted registry state
    - ``mixed``: breaker exists in both (expected when persistence is enabled)
    """
    statuses = await asyncio.to_thread(circuit_breaker_registry.get_all_status, include_sources=True)
    items: list[AdminCircuitBreakerStatus] = []
    for breaker_name in sorted(statuses):
        row = AdminCircuitBreakerStatus.model_validate(statuses[breaker_name])
        if filters.state and row.state != filters.state:
            continue
        if filters.category and row.category != filters.category:
            continue
        if filters.service and row.service != filters.service:
            continue
        if filters.name_prefix and not row.name.startswith(filters.name_prefix):
            continue
        items.append(row)

    return AdminCircuitBreakerListResponse(items=items, total=len(items))
