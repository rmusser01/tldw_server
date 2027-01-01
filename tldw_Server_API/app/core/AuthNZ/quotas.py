from __future__ import annotations

import threading
import time

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.repos.quotas_repo import AuthnzQuotasRepo
from tldw_Server_API.app.core.config_sections.auth import virtual_key_usage_ttl_seconds
from tldw_Server_API.app.core.exceptions import DatabaseError

_LOCAL_USAGE: dict[tuple[str, str], tuple[int, float]] = {}
_LOCAL_LOCK = threading.Lock()


def consume_local_quota(key: tuple[str, str], limit: int) -> tuple[bool, int]:
    """Enforce a process-local fallback until the shared store is available again.

    Match the persistent counter identity, including any daily bucket. Rejected
    attempts do not extend the existing idle timeout or allocate new entries.
    """
    ttl = virtual_key_usage_ttl_seconds()
    with _LOCAL_LOCK:
        now = time.monotonic()
        for expired in [k for k, (_, deadline) in _LOCAL_USAGE.items() if deadline <= now]:
            del _LOCAL_USAGE[expired]
        count, _ = _LOCAL_USAGE.get(key, (0, 0.0))
        if count >= limit:
            return False, count
        _LOCAL_USAGE[key] = (count + 1, now + ttl)
        return True, count + 1


async def increment_and_check_jwt_quota(
    db_pool: DatabasePool,
    jti: str,
    counter_type: str,
    limit: int | None,
    bucket: str | None = None,
) -> tuple[bool, int]:
    """
    Atomically increment JWT (by jti) quota counter and compare to ``limit``.

    Return the shared decision on success, or the local decision if
    persistence fails. Only unmetered inputs return (True, -1).
    """
    repo = AuthnzQuotasRepo(db_pool=db_pool)
    try:
        return await repo.increment_and_check_jwt_quota(
            jti=jti,
            counter_type=counter_type,
            limit=limit,
            bucket=bucket,
        )
    except DatabaseError:
        if limit is None:
            raise
        counter = f"{counter_type}@{bucket}" if bucket else counter_type
        return consume_local_quota((f"jwt:{jti}", counter), limit)


async def increment_and_check_api_key_quota(
    db_pool: DatabasePool,
    api_key_id: int,
    counter_type: str,
    limit: int | None,
    bucket: str | None = None,
) -> tuple[bool, int]:
    """
    Atomically increment API Key quota counter and compare to ``limit``.

    Return the shared decision on success, or the local decision if
    persistence fails. Only unmetered inputs return (True, -1).
    """
    repo = AuthnzQuotasRepo(db_pool=db_pool)
    try:
        return await repo.increment_and_check_api_key_quota(
            api_key_id=api_key_id,
            counter_type=counter_type,
            limit=limit,
            bucket=bucket,
        )
    except DatabaseError:
        if limit is None:
            raise
        counter = f"{counter_type}@{bucket}" if bucket else counter_type
        return consume_local_quota((f"apikey:{api_key_id}", counter), limit)
