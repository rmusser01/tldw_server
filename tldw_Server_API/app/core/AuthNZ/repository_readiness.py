"""Share successful repository readiness checks for one AuthNZ pool generation."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from tldw_Server_API.app.core.exceptions import SchemaReadinessError


@dataclass
class _Readiness:
    generation: tuple[Any, ...]
    ready: set[str] = field(default_factory=set)
    locks: dict[str, asyncio.Lock] = field(default_factory=dict)


def _generation(pool: Any) -> tuple[Any, ...]:
    """Distinguish driver replacement, in-memory anchors and replaced SQLite files."""
    driver = getattr(pool, "pool", None)
    if driver is not None:
        return (driver,)
    path = getattr(pool, "db_path", None)
    fs_path = getattr(pool, "_sqlite_fs_path", None) if getattr(pool, "_sqlite_uri", False) else path
    file_id = None
    if isinstance(fs_path, str) and fs_path and fs_path != ":memory:":
        try:
            info = os.stat(fs_path)
        except OSError:
            # A missing file must be checked again and never reuse the old marker.
            return path, object()
        else:
            file_id = info.st_dev, info.st_ino
    return path, file_id, getattr(pool, "_sqlite_memory_anchor", None)


async def ensure_repository_ready(
    pool: Any,
    name: str,
    check: Callable[[], Awaitable[None]],
) -> None:
    """Serialize one cold check per repository. A failed or cancelled check remains retryable."""
    if pool is None:
        await check()
        return
    state = getattr(pool, "_repository_readiness", None)
    generation = _generation(pool)
    if not isinstance(state, _Readiness) or state.generation != generation:
        state = _Readiness(generation)
        try:
            pool._repository_readiness = state
        except AttributeError:
            # Some standalone connection adapters cannot hold pool-local state.
            await check()
            return
    if name in state.ready:
        return
    async with state.locks.setdefault(name, asyncio.Lock()):
        if name not in state.ready:
            await check()
            state.ready.add(name)


async def ensure_postgres_repository(
    pool: Any,
    provision: Callable[[Any], Awaitable[bool]],
    probes: tuple[str, ...],
) -> None:
    """Only owners can provision. Verify actual columns even after a nominal bootstrap success."""
    from tldw_Server_API.app.core.AuthNZ.postgres_runtime_schema import POSTGRES_AUTH_MIGRATION_AUTHORITY_SQL

    async with pool.transaction() as conn:
        owner = await conn.fetchval(POSTGRES_AUTH_MIGRATION_AUTHORITY_SQL)
    if owner is True:
        if not await provision(pool):
            raise SchemaReadinessError("PostgreSQL AuthNZ repository bootstrap failed")
    elif owner is not False:
        raise SchemaReadinessError("PostgreSQL AuthNZ migration authority is unavailable")
    async with pool.transaction() as conn:
        for sql in probes:
            await conn.fetch(sql)
