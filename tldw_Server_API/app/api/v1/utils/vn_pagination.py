"""Shared offset bounds and legacy list aliases for VN routes."""

from typing import Any

from tldw_Server_API.app.api.v1.utils.pagination import build_offset_pagination_meta


def bound_vn_pagination(limit: int, offset: int) -> tuple[int, int]:
    """Clamp the VN page size and starting offset before querying the service."""
    return max(1, min(int(limit), 100)), max(0, int(offset))


def vn_pagination_payload(*, limit: int, offset: int, total: int) -> dict[str, Any]:
    """Project top-level aliases from one canonical known-total VN page."""
    # VN advances by the bounded page size even when a stale total accompanies a short page.
    pagination = build_offset_pagination_meta(limit=limit, offset=offset, total=total, count=limit)
    return {"pagination": pagination, **pagination.model_dump(exclude={"mode"})}
