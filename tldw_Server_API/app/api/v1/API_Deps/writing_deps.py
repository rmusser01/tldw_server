"""User-level rate limits shared by the Writing and manuscript routers."""

from fastapi import HTTPException, status
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import RateLimiter
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError, NotFoundError


async def enforce_writing_rate_limit(rate_limiter: RateLimiter, user_id: int, scope: str) -> None:
    """Apply the route's user bucket independently of its RBAC dependency."""
    try:
        allowed, meta = await rate_limiter.check_user_rate_limit(int(user_id), scope)
    except (
        AssertionError,
        AttributeError,
        CharactersRAGDBError,
        ImportError,
        LookupError,
        NotFoundError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        logger.error("Rate limiter check failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Rate limiter unavailable",
            headers={"Retry-After": "60"},
        ) from exc
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded for {scope}",
            headers={"Retry-After": str(meta.get("retry_after", 60))},
        )
