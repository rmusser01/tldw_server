"""SQLite coverage for nonblocking request-scoped RBAC enrichment."""

import asyncio
import threading
from pathlib import Path
from weakref import WeakKeyDictionary

import pytest
from starlette.requests import Request

from tldw_Server_API.app.core.AuthNZ import User_DB_Handling as auth
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.db_config import get_configured_user_database
from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.tests.AuthNZ_SQLite.test_claims_rbac_overlaps_sqlite import (
    _assign_user_role,
    _attach_role_permission,
    _base_env,
    _create_api_key,
    _ensure_permission,
    _ensure_role,
    _seed_user,
    _set_user_override,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["jwt", "api-key"])
async def test_delayed_sqlite_rbac_reads_are_off_loop_and_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fresh_services, kind: str
) -> None:
    """A second lookup on this request must not repeat the three SELECTs."""
    _base_env(tmp_path, monkeypatch)
    reset_settings()
    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))
    uid = await _seed_user(pool, "request-rbac")
    denied = await _ensure_permission(pool, "demo.denied")
    allowed = await _ensure_permission(pool, "demo.allowed")
    for name in ("second", "first"):
        role = await _ensure_role(pool, name)
        await _assign_user_role(pool, uid, role)
        await _attach_role_permission(pool, role, denied)
    await _set_user_override(pool, uid, denied, granted=False)
    await _set_user_override(pool, uid, allowed, granted=True)

    key = await _create_api_key(uid) if kind == "api-key" else None
    token = get_jwt_service().create_access_token(uid, "request-rbac", "user") if kind == "jwt" else None
    request = Request({"type": "http", "method": "GET", "path": "/", "headers": [], "client": ("127.0.0.1", 0)})
    loop = asyncio.get_running_loop()
    progress = threading.Event()
    calls = []
    backend = type(get_configured_user_database().backend)
    execute = backend.execute

    def delayed_read(self, query, *args, **kwargs):
        text = " ".join(query.lower().split())
        if "from roles r join user_roles" in text or "from permissions p join" in text:
            progress.clear()
            loop.call_soon_threadsafe(progress.set)
            calls.append(progress.wait(timeout=2))
        return execute(self, query, *args, **kwargs)

    monkeypatch.setattr(backend, "execute", delayed_read)
    user = await auth.get_request_user(request, api_key=key, token=token)
    assert await auth.get_request_user(request, api_key=key, token=token) is user
    assert calls == [True, True, True]
    assert user.roles == ["first", "second"]
    assert user.permissions == ["demo.allowed"]


@pytest.mark.asyncio
async def test_mixed_jwt_and_api_key_requests_bound_rbac_concurrency_and_keep_executor_responsive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fresh_services
) -> None:
    """Both JWT and API-key entrypoints share _RBAC_WORKERS without starving unrelated off-loop work."""
    _base_env(tmp_path, monkeypatch)
    reset_settings()
    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))
    uid = await _seed_user(pool, "bounded-rbac")
    allowed = await _ensure_permission(pool, "demo.allowed")
    role = await _ensure_role(pool, "member")
    await _assign_user_role(pool, uid, role)
    await _attach_role_permission(pool, role, allowed)

    key = await _create_api_key(uid)
    token = get_jwt_service().create_access_token(uid, "bounded-rbac", "user")

    loop = asyncio.get_running_loop()
    saturated = asyncio.Event()
    release = threading.Event()
    lock = threading.Lock()
    active = 0
    peak = 0
    original_enrich = auth._enrich_user_with_rbac

    def gated_enrich(user_id, user_data, *, pii_redact_logs=True):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            if active == 2:
                loop.call_soon_threadsafe(saturated.set)
        try:
            if not release.wait(timeout=5):
                raise TimeoutError("test did not release RBAC workers")
            return original_enrich(user_id, user_data, pii_redact_logs=pii_redact_logs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(auth, "_RBAC_WORKERS", 2)
    monkeypatch.setattr(auth, "_rbac_slots", WeakKeyDictionary())
    monkeypatch.setattr(auth, "_enrich_user_with_rbac", gated_enrich)

    def _req() -> Request:
        return Request({"type": "http", "method": "GET", "path": "/", "headers": [], "client": ("127.0.0.1", 0)})

    tasks = [
        asyncio.create_task(auth.get_request_user(_req(), api_key=None, token=token)),
        asyncio.create_task(auth.get_request_user(_req(), api_key=key, token=None)),
        asyncio.create_task(auth.get_request_user(_req(), api_key=None, token=token)),
        asyncio.create_task(auth.get_request_user(_req(), api_key=key, token=None)),
    ]
    try:
        await asyncio.wait_for(saturated.wait(), timeout=3)
        await asyncio.sleep(0.05)
        with lock:
            assert active == 2
            assert peak == 2
        probe = await asyncio.wait_for(asyncio.to_thread(lambda: "executor-free"), timeout=2)
        assert probe == "executor-free"
    finally:
        release.set()

    users = await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)
    assert peak == 2
    assert all(u.roles == ["member"] and u.permissions == ["demo.allowed"] for u in users)
