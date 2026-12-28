from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import redis.asyncio as aioredis
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from loguru import logger
from redis.exceptions import RedisError

from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import is_single_user_profile_mode
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.Embeddings import ingest_pressure
from tldw_Server_API.app.core.Infrastructure.redis_factory import (
    create_async_redis_client,
    ensure_async_client_closed,
)

_BACKPRESSURE_NONCRITICAL_EXCEPTIONS = (
    AttributeError,
    ConnectionError,
    KeyError,
    OSError,
    RedisError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)


_INGEST_REDIS_CONNECT_TIMEOUT_SECONDS = 2.0
_INGEST_REDIS_SOCKET_TIMEOUT_SECONDS = 2.0
_MISSING_STATE_ATTR = object()


async def _get_redis_client() -> aioredis.Redis:
    return await create_async_redis_client(
        context="ingest_backpressure",
        redis_kwargs={
            "socket_connect_timeout": _INGEST_REDIS_CONNECT_TIMEOUT_SECONDS,
            "socket_timeout": _INGEST_REDIS_SOCKET_TIMEOUT_SECONDS,
        },
    )


def _cfg_int(name: str, default_val: int) -> int:
    try:
        v = settings.get(name, None)
        if isinstance(v, (int, float)):
            return int(v)
    except _BACKPRESSURE_NONCRITICAL_EXCEPTIONS:
        pass
    try:
        env = os.getenv(name)
        if env is not None and str(env).strip() != "":
            return int(env)
    except _BACKPRESSURE_NONCRITICAL_EXCEPTIONS:
        pass
    return int(default_val)


def _cfg_float(name: str, default_val: float) -> float:
    try:
        v = settings.get(name, None)
        if isinstance(v, (int, float)):
            return float(v)
    except _BACKPRESSURE_NONCRITICAL_EXCEPTIONS:
        pass
    try:
        env = os.getenv(name)
        if env is not None and str(env).strip() != "":
            return float(env)
    except _BACKPRESSURE_NONCRITICAL_EXCEPTIONS:
        pass
    return float(default_val)


def _bp_limits() -> tuple[int, float]:
    """Return the current backpressure limits using latest config/env overrides."""
    max_depth = _cfg_int("EMB_BACKPRESSURE_MAX_DEPTH", 25000)
    max_age = _cfg_float("EMB_BACKPRESSURE_MAX_AGE_SECONDS", 300.0)
    return max_depth, max_age


@asynccontextmanager
async def ingest_redis_lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Own one lazy Redis pool per running app. A failed connect can be retried."""
    client: aioredis.Redis | None = None
    inflight: asyncio.Task[aioredis.Redis] | None = None
    closed = False

    async def _connect() -> aioredis.Redis:
        nonlocal client, inflight
        created: aioredis.Redis | None = None
        try:
            created = await _get_redis_client()
            if closed:
                await ensure_async_client_closed(created)
                created = None
                raise RuntimeError("Ingest Redis lifespan closed during connect")
            client = created
            created = None
            return client
        finally:
            inflight = None
            if created is not None:
                await ensure_async_client_closed(created)

    def _consume_exception(task: asyncio.Task[aioredis.Redis]) -> None:
        if not task.cancelled():
            task.exception()

    async def acquire() -> aioredis.Redis:
        nonlocal inflight
        if client is not None:
            return client
        if closed:
            raise RuntimeError("Ingest Redis lifespan is closed")
        if inflight is None:
            inflight = asyncio.create_task(_connect())
            inflight.add_done_callback(_consume_exception)
        pending = inflight
        try:
            return await asyncio.shield(pending)
        except asyncio.CancelledError:
            if closed and pending.cancelled():
                raise RuntimeError("Ingest Redis lifespan closed during connect") from None
            raise

    previous = getattr(app.state, "ingest_redis_client", _MISSING_STATE_ATTR)
    app.state.ingest_redis_client = acquire
    try:
        yield
    finally:
        closed = True
        if previous is _MISSING_STATE_ATTR:
            if getattr(app.state, "ingest_redis_client", None) is acquire:
                delattr(app.state, "ingest_redis_client")
        else:
            app.state.ingest_redis_client = previous
        pending = inflight
        if pending is not None and not pending.done():
            pending.cancel()
            try:
                await pending
            except (asyncio.CancelledError, *_BACKPRESSURE_NONCRITICAL_EXCEPTIONS):
                pass
        if client is not None:
            await ensure_async_client_closed(client)


def _principal_has_admin_claims(principal: AuthPrincipal) -> bool:
    try:
        roles = {
            str(role).strip().lower()
            for role in (principal.roles or [])
            if str(role).strip()
        }
        permissions = {
            str(perm).strip().lower()
            for perm in (principal.permissions or [])
            if str(perm).strip()
        }
        if "admin" in roles:
            return True
        if "*" in permissions:
            return True
        if "system.configure" in permissions:
            return True
    except _BACKPRESSURE_NONCRITICAL_EXCEPTIONS:
        return False
    return False


def _should_enforce_ingest_tenant_rps(request: Request, current_user: User) -> bool:
    """
    Decide whether to enforce per-tenant RPS quotas for ingestion.

    Behaviour:
    - In single-user-style profiles (local/desktop), do not enforce quotas
      for admin principals to keep local/dev runs free of tenant-style 429s.
    - Otherwise, enforce quotas when a positive RPS limit is configured.
    """
    _ = current_user
    try:
        ctx = getattr(request.state, "auth", None)
        principal: AuthPrincipal | None = ctx.principal if isinstance(ctx, AuthContext) else None
    except _BACKPRESSURE_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug("Failed to extract principal from request.state.auth: {}", type(exc).__name__)
        principal = None

    is_admin = _principal_has_admin_claims(principal) if principal is not None else False

    try:
        single_profile = is_single_user_profile_mode()
    except _BACKPRESSURE_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug("Failed to determine single-user profile mode: {}", type(exc).__name__)
        single_profile = False

    # Local single-user-style profiles: never enforce tenant quotas for admin principals.
    if is_admin and single_profile:
        return False

    # If we lack principal context entirely, treat local single-user-style profiles
    # as non-tenant for ingestion quotas.
    return not (principal is None and single_profile)


async def guard_backpressure_and_quota(
    request: Request,
    response: Response,
    current_user: User = Depends(get_request_user),
):
    """Check queue pressure before charging the tenant's fixed-window quota."""
    rps = _cfg_int("INGEST_TENANT_RPS", 0) or _cfg_int("EMBEDDINGS_TENANT_RPS", 0)
    enforce = rps > 0 and _should_enforce_ingest_tenant_rps(request, current_user)
    state = getattr(getattr(request, "app", None), "state", None)
    acquire = getattr(state, "ingest_redis_client", None)
    client = None
    try:
        client = await (acquire or _get_redis_client)()
        max_depth, max_age = _bp_limits()
        try:
            depth, age = await ingest_pressure.orchestrator_depth_and_age(client, stop_at=max_depth)
        except _BACKPRESSURE_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("Ingest queue pressure unavailable ({})", type(exc).__name__)
        else:
            if depth >= max_depth or age >= max_age:
                retry_after = min(60, int(max(5, age / 2))) if age >= max_age else 5
                raise HTTPException(
                    status_code=429, detail="Backpressure: queue overload",
                    headers={"Retry-After": str(retry_after)},
                )
        if not enforce:
            return

        key = f"ingest:tenant:rps:{getattr(current_user, 'id', 'anon')}:{int(time.time())}"
        async with client.pipeline(transaction=True) as pipe:
            pipe.incr(key)
            pipe.expire(key, 2)
            current, expires = await pipe.execute()
        if not expires:
            raise RedisError("Quota counter has no expiry")
        headers = {"X-RateLimit-Limit": str(rps), "X-RateLimit-Remaining": str(max(0, rps - int(current)))}
        if current > rps:
            raise HTTPException(status_code=429, detail="Tenant quota exceeded", headers={"Retry-After": "1", **headers})
        response.headers.update(headers)
    except _BACKPRESSURE_NONCRITICAL_EXCEPTIONS as exc:
        if not enforce:
            return
        logger.bind(
            tenant_id=str(getattr(current_user, "id", "anon")),
            exception_type=type(exc).__name__,
            event="ingest_tenant_quota_redis_unavailable",
        ).opt(exception=exc).warning("Ingest tenant quota Redis unavailable; failing closed")
        raise HTTPException(
            status_code=503, detail="Tenant quota temporarily unavailable", headers={"Retry-After": "1"},
        ) from exc
    finally:
        # Direct callers and embedded apps without our lifespan own one request client.
        if acquire is None and client is not None:
            await ensure_async_client_closed(client)
