"""Mounted policy changes must be visible to the existing enforcement backend."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import resource_governor as endpoint
from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis
from tldw_Server_API.app.core.Resource_Governance import (
    MemoryResourceGovernor,
    PolicyLoader,
    RedisResourceGovernor,
    RGRequest,
    authnz_policy_store,
    policy_admin,
)
from tldw_Server_API.app.core.Resource_Governance.middleware_simple import RGSimpleMiddleware

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
URL = "/resource-governor/policy"


class Catalog:
    """Inject failures and pause a read below the real AuthNZ policy store."""

    def __init__(self):
        self.rows = {}
        self.down = False
        self.reading = asyncio.Event()
        self.resume = asyncio.Event()
        self.resume.set()

    async def fetchall(self, query):
        if self.down:
            raise OSError("temporary storage outage")
        rows = list(self.rows.values())
        self.reading.set()
        await self.resume.wait()
        return rows

    async def upsert_policy(self, policy_id, payload, *, version):
        self.rows[policy_id] = (policy_id, payload, version, float(version))

    async def delete_policy(self, policy_id, *, version):
        return bool(self.rows.pop(policy_id, None))


@pytest.fixture(params=["memory", "redis"])
async def live(request, tmp_path, monkeypatch):
    original = tmp_path / "original.yaml"
    original.write_text("version: 2\npolicies: {probe: {requests: {rpm: 10}}}\n")
    loader = PolicyLoader(original)
    await loader.load_once()
    app = FastAPI()
    app.include_router(endpoint.router)
    for route in endpoint.router.routes:
        if route.path.startswith(URL):
            for dep in route.dependencies:
                app.dependency_overrides[dep.dependency] = lambda: None
    if request.param == "memory":
        gov = MemoryResourceGovernor(policy_loader=loader)
    else:
        gov = RedisResourceGovernor(policy_loader=loader, ns="rg_publication_" + request.node.name)
        gov._client = InMemoryAsyncRedis()
    app.state.rg_policy_loader = loader
    app.state.rg_policy_store = "file"
    app.state.rg_governor = gov
    catalog = Catalog()

    async def get_pool():
        return catalog

    monkeypatch.setattr(endpoint, "_get_app", lambda: app)
    monkeypatch.setattr(authnz_policy_store, "get_db_pool", get_pool)
    monkeypatch.setattr(policy_admin, "AuthNZPolicyAdmin", lambda: catalog)
    monkeypatch.setenv("RG_POLICY_STORE", "db")
    monkeypatch.setenv("RG_POLICY_PATH", str(original))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield app, client, gov, catalog


async def _two_requests(gov, user):
    request = RGRequest(entity=user, categories={"requests": {"units": 1}}, tags={"policy_id": "probe"})
    return [(await gov.reserve(request, op_id=f"{user}-{i}"))[0].allowed for i in range(2)]


async def _put(client, version=8):
    return await client.put(URL + "/probe", json={"payload": {"requests": {"rpm": 1}}, "version": version})


async def test_admin_changes_apply_to_running_governor_with_live_lease(live):
    app, client, gov, catalog = live
    lease = RGRequest(
        entity="user:held", categories={"jobs": {"units": 1, "max_concurrent": 1}}, tags={"policy_id": "probe"}
    )
    decision, handle = await gov.reserve(lease, op_id="lease")
    assert decision.allowed and handle
    assert (await _put(client)).json()["refresh"] == "active"
    assert await _two_requests(gov, "user:after") == [True, False]
    assert app.state.rg_governor is gov
    assert app.state.rg_policy_version == 8
    assert not (await gov.reserve(lease, op_id="held"))[0].allowed
    await gov.release(handle)
    assert (await gov.reserve(lease, op_id="released"))[0].allowed
    assert (await client.delete(URL + "/probe")).status_code == 200
    assert app.state.rg_policy_count == 0
    assert await _two_requests(gov, "user:deleted") == [True, True]


async def test_unavailable_database_preserves_enforcement_and_get_retries(live):
    app, client, gov, catalog = live
    catalog.down = True
    response = await _put(client)
    assert (await client.get(URL)).json()["version"] == 2
    assert response.json()["refresh"] == "pending"
    assert app.state.rg_policy_store == "file"
    catalog.down = False
    assert (await client.get(URL)).json()["version"] == 8
    assert await _two_requests(gov, "user:retried") == [True, False]
    catalog.down = True
    assert (await client.delete(URL + "/probe")).json()["refresh"] == "pending"
    assert (await client.get(URL)).json()["version"] == 8
    assert await _two_requests(gov, "user:retained") == [True, False]
    catalog.down = False
    assert (await client.get(URL)).json()["policies_count"] == 0


async def test_late_reader_cannot_replace_newer_publication(live):
    app, client, gov, catalog = live
    catalog.resume.clear()
    first = asyncio.create_task(_put(client, 3))
    await asyncio.wait_for(catalog.reading.wait(), timeout=5)
    try:
        assert app.state.rg_policy_loader.get_snapshot().version == 2
        assert await _two_requests(gov, "user:reading") == [True, True]
        second = asyncio.create_task(_put(client, 4))
        await asyncio.sleep(0)
    finally:
        catalog.resume.set()
    assert all(r.status_code == 200 for r in await asyncio.gather(first, second))
    assert app.state.rg_policy_loader.get_snapshot().version == 4
    assert await _two_requests(gov, "user:published") == [True, False]


async def test_middleware_file_switch_and_failed_replacement(live, tmp_path, monkeypatch):
    app, client, gov, _ = live
    monkeypatch.setenv("RG_POLICY_STORE", "file")
    path = tmp_path / "new.yaml"
    path.write_text("version: 9\npolicies: {probe: {requests: {rpm: 1}}}\n")
    monkeypatch.setenv("RG_POLICY_PATH", str(path))
    await RGSimpleMiddleware(app)._ensure_loader_matches_env(SimpleNamespace(app=app))
    assert await _two_requests(gov, "user:switched") == [True, False]
    assert app.state.rg_policy_version == 9
    monkeypatch.setenv("RG_POLICY_PATH", str(tmp_path / "missing.yaml"))
    snapshot = (await client.get(URL)).json()
    assert snapshot["version"] == 9 and snapshot["refresh"] == "pending"
    assert await _two_requests(gov, "user:old") == [True, False]


async def test_configured_database_recovers_after_startup_fallback(live, monkeypatch):
    from tldw_Server_API.app.core import config
    from tldw_Server_API.app.services.startup_resource_governor import init_resource_governor

    app, client, gov, catalog = live
    backend = "memory" if isinstance(gov, MemoryResourceGovernor) else "redis"
    monkeypatch.setattr(config, "rg_policy_store", lambda: "db")
    monkeypatch.setattr(config, "rg_policy_reload_enabled", lambda: False)
    monkeypatch.setattr(config, "rg_enabled", lambda *_: True)
    monkeypatch.setattr(config, "rg_backend", lambda: backend)
    monkeypatch.setattr(config, "rg_redis_fail_mode", lambda: "fail_open")
    monkeypatch.delenv("RG_POLICY_STORE")
    catalog.down = True
    await init_resource_governor(app)
    running = app.state.rg_governor
    assert isinstance(running, type(gov))
    if backend == "redis":
        running._client = InMemoryAsyncRedis()
    assert app.state.rg_policy_store == "file"
    assert (await client.get(URL)).json()["version"] == 2
    catalog.down = False
    await catalog.upsert_policy("probe", {"requests": {"rpm": 1}}, version=6)
    assert (await client.get(URL)).json()["version"] == 6
    assert await _two_requests(running, "user:recovery") == [True, False]


@pytest.mark.asyncio
async def test_authnz_policy_store_wraps_asyncpg_and_authnz_database_errors(tmp_path, monkeypatch):
    """PostgreSQL driver and AuthNZ database errors trigger fallback_on_startup and refresh retry."""
    import asyncpg

    from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError as AuthNZDatabaseError
    from tldw_Server_API.app.core.Resource_Governance.authnz_policy_store import AuthNZPolicyStore
    from tldw_Server_API.app.core.Resource_Governance.policy_loader import PolicyLoader, PolicyReloadConfig

    policy_file = tmp_path / "fallback.yaml"
    policy_file.write_text("schema_version: 1\npolicies:\n  probe:\n    requests:\n      rpm: 3\n")
    monkeypatch.setenv("RG_POLICY_PATH", str(policy_file))
    monkeypatch.delenv("RG_POLICY_STORE", raising=False)

    for err in (asyncpg.UndefinedTableError("rg_policies missing"), AuthNZDatabaseError("pool unavailable")):
        class _FailingPool:
            def __init__(self, exc: BaseException) -> None:
                self._exc = exc

            async def fetchall(self, *_args, **_kwargs):
                raise self._exc

        store = AuthNZPolicyStore(pool=_FailingPool(err))
        with pytest.raises(RuntimeError, match="Policy store unavailable"):
            await store.get_latest_policy()

        loader = PolicyLoader(
            str(policy_file),
            PolicyReloadConfig(enabled=False),
            store=store,
        )
        loader.fallback_on_startup = True
        snap = await loader.load_once()
        assert "probe" in snap.policies


@pytest.mark.asyncio
async def test_middleware_fast_path_skips_lock_and_path_resolution_when_env_unchanged(tmp_path, monkeypatch):
    """Repeated requests with unchanged RG_POLICY_PATH avoid lock acquisition and filesystem syscalls."""
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Resource_Governance import policy_loader
    from tldw_Server_API.app.core.Resource_Governance.middleware_simple import RGSimpleMiddleware

    policy_file = tmp_path / "rg.yaml"
    policy_file.write_text("schema_version: 1\npolicies:\n  probe:\n    requests:\n      rpm: 5\n")
    monkeypatch.setenv("RG_POLICY_PATH", str(policy_file))
    monkeypatch.delenv("RG_POLICY_STORE", raising=False)

    app = SimpleNamespace(state=SimpleNamespace())
    req = SimpleNamespace(app=app)
    mw = RGSimpleMiddleware(app=lambda *_a, **_k: None)

    await mw._ensure_loader_matches_env(req)
    assert getattr(app.state, "rg_policy_env_path", None) == str(policy_file)

    calls = 0
    real_publish = policy_loader.publish_policy

    async def _counting_publish(*args, **kwargs):
        nonlocal calls
        calls += 1
        return await real_publish(*args, **kwargs)

    monkeypatch.setattr(policy_loader, "publish_policy", _counting_publish)
    await mw._ensure_loader_matches_env(req)
    await mw._ensure_loader_matches_env(req)
    assert calls == 0

    # Broken new path fails once and does not retry synchronously on every subsequent request.
    broken = tmp_path / "broken.yaml"
    broken.write_text(":::bad: [yaml")
    monkeypatch.setenv("RG_POLICY_PATH", str(broken))
    await mw._ensure_loader_matches_env(req)
    assert calls == 1
    await mw._ensure_loader_matches_env(req)
    await mw._ensure_loader_matches_env(req)
    assert calls == 1
