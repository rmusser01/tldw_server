"""HTTP errors and request-scoped database access for workspace memberships."""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from typing import Any

from fastapi import HTTPException, Request
from fastapi.concurrency import contextmanager_in_threadpool
from starlette.concurrency import run_in_threadpool

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import try_get_media_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.Prompts_DB_Deps import try_get_prompts_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.Watchlists_DB_Deps import try_get_watchlists_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.Workflows_DB_Deps import try_get_workflows_db_for_user
from tldw_Server_API.app.core.exceptions import WorkspaceMembershipServiceError


def membership_service_error_to_http(exc: WorkspaceMembershipServiceError) -> HTTPException:
    """Keep the same structured error for workspace and reverse lookup routes."""
    return HTTPException(
        status_code=exc.status_code,
        detail={"code": exc.code, "message": exc.message, "details": exc.details},
    )


@asynccontextmanager
async def membership_databases(
    request: Request, current_user: User, resource_types: set[str]
) -> AsyncIterator[dict[str, Any]]:
    """Acquire each selected store once and release yielded sessions on every exit."""
    async with AsyncExitStack() as stack:

        async def acquire(dependency: Callable[..., Any], **kwargs: Any) -> Any:
            """Supply the already authenticated request to the provider or its override."""
            provider = request.app.dependency_overrides.get(dependency, dependency)
            if provider is not dependency:
                parameters = inspect.signature(provider).parameters
                kwargs = {name: value for name, value in kwargs.items() if name in parameters}
            if inspect.isasyncgenfunction(provider):
                return await stack.enter_async_context(asynccontextmanager(provider)(**kwargs))
            if inspect.isgeneratorfunction(provider):
                return await stack.enter_async_context(contextmanager_in_threadpool(contextmanager(provider)(**kwargs)))
            if inspect.iscoroutinefunction(provider):
                return await provider(**kwargs)
            return await run_in_threadpool(provider, **kwargs)

        handles: dict[str, Any] = {}
        if "media" in resource_types:
            handles["media_db"] = await acquire(try_get_media_db_for_user, request=request, current_user=current_user)
        if "prompt" in resource_types:
            handles["prompts_db"] = await acquire(
                try_get_prompts_db_for_user, request=request, current_user=current_user
            )
        if "workflow" in resource_types:
            handles["workflows_db"] = await acquire(try_get_workflows_db_for_user)
        if "watchlist" in resource_types:
            handles["watchlists_db"] = await acquire(try_get_watchlists_db_for_user, current_user=current_user)
        yield handles
