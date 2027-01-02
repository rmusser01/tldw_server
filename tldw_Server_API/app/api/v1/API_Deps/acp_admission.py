"""Translate shared ACP quota decisions at the HTTP boundary."""

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import HTTPException

from tldw_Server_API.app.core.Agent_Client_Protocol.session_capacity import (
    SessionAdmissionUnavailable,
    SessionQuotaExceeded,
)
from tldw_Server_API.app.services.admin_acp_sessions_service import ACPSessionStore


@asynccontextmanager
async def admit_acp_sessions(
    get_store: Callable[[], Awaitable[ACPSessionStore]], user_id: int, slots: int = 1,
) -> AsyncIterator[tuple[ACPSessionStore, str]]:
    """Fail closed when the store is unavailable and retain the public 429 shape."""
    try:
        store = await get_store()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="ACP session store unavailable") from exc
    try:
        async with store.reserve_slots(user_id, slots) as token:
            yield store, token
    except SessionQuotaExceeded as exc:
        raise HTTPException(status_code=429, detail=exc.detail) from exc
    except SessionAdmissionUnavailable as exc:
        raise HTTPException(status_code=503, detail="ACP session capacity unavailable") from exc
