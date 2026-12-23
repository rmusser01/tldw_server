from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from redis import exceptions as redis_exceptions

from tldw_Server_API.app.core.Resource_Governance.governor import RGDecision
from tldw_Server_API.app.core.Resource_Governance.middleware_simple import RGSimpleMiddleware
from tldw_Server_API.app.core.Resource_Governance.policy_loader import PolicyLoader, PolicyReloadConfig

pytestmark = pytest.mark.rate_limit


class _Snap:
    def __init__(self, route_map, tenant=None):
        self.route_map = route_map
        self.tenant = tenant or {}


class _Loader:
    def __init__(self, route_map, policies=None, tenant=None):
        self._snap = _Snap(route_map, tenant=tenant)
        self._policies = policies or {}

    def get_snapshot(self):

        return self._snap

    def get_policy(self, policy_id):
        return dict(self._policies.get(policy_id) or {})


class _Gov:
    def __init__(self):
        pass

    async def reserve(self, req, op_id=None):
        pid = (req.tags or {}).get("policy_id")
        # Any policy id starting with 'deny' will be denied
        if pid and pid.startswith("deny"):
            dec = RGDecision(
                allowed=False,
                retry_after=12,
                details={
                    "policy_id": pid,
                    "categories": {"requests": {"allowed": False, "retry_after": 12, "limit": 2}},
                },
            )
            return dec, None
        dec = RGDecision(
            allowed=True,
            retry_after=None,
            details={"policy_id": pid, "categories": {"requests": {"allowed": True, "limit": 2, "retry_after": 0}}},
        )
        return dec, "h1"

    async def commit(self, handle_id, actuals=None):
        return None


class _ExplodingGov:
    def __init__(self, error: Exception | None = None):
        self._error = error or RuntimeError("resource governor unavailable")

    async def reserve(self, req, op_id=None):
        raise self._error


class _CaptureGov:
    def __init__(self):
        self.requests = []

    async def reserve(self, req, op_id=None):
        self.requests.append(req)
        dec = RGDecision(
            allowed=True,
            retry_after=None,
            details={
                "policy_id": req.tags.get("policy_id"),
                "categories": {"requests": {"allowed": True, "limit": 2, "retry_after": 0}},
            },
        )
        return dec, "h-capture"

    async def commit(self, handle_id, actuals=None):
        return None


class _DenyCaptureGov(_CaptureGov):
    async def reserve(self, req, op_id=None):
        self.requests.append(req)
        policy_id = req.tags.get("policy_id")
        return RGDecision(
            allowed=False,
            retry_after=12,
            details={
                "policy_id": policy_id,
                "categories": {
                    "requests": {"allowed": False, "retry_after": 12, "limit": 2}
                },
            },
        ), None


def _make_app(route_map):


    app = FastAPI()
    app.add_middleware(RGSimpleMiddleware)

    @app.get("/api/v1/chat/completions", tags=["chat"])
    async def chat_route():  # pragma: no cover - exercised via client
        return {"ok": True}

    @app.get("/api/v1/embeddings/vec")
    async def emb_route():  # pragma: no cover
        return {"ok": True}

    # Attach RG components
    app.state.rg_policy_loader = _Loader(route_map)
    app.state.rg_governor = _Gov()
    return app


@pytest.mark.asyncio
async def test_middleware_denies_with_retry_after_and_headers_by_tag():
    route_map = {"by_tag": {"chat": "deny.chat"}, "by_path": {"/api/v1/chat/*": "deny.chat"}}
    app = _make_app(route_map)
    with TestClient(app) as c:
        r = c.get("/api/v1/chat/completions")
        assert r.status_code == 429
        assert r.json().get("policy_id") == "deny.chat"
        # Headers present
        assert r.headers.get("Retry-After") == "12"
        assert r.headers.get("X-RateLimit-Limit") == "2"
        assert r.headers.get("X-RateLimit-Remaining") == "0"
        assert r.headers.get("X-RateLimit-Reset") == "12"


@pytest.mark.asyncio
async def test_middleware_denies_with_retry_after_by_path():
    route_map = {"by_path": {"/api/v1/embeddings*": "deny.emb"}}
    app = _make_app(route_map)
    with TestClient(app) as c:
        r = c.get("/api/v1/embeddings/vec")
        assert r.status_code == 429
        assert r.json().get("policy_id") == "deny.emb"
        assert r.headers.get("Retry-After") == "12"


@pytest.mark.asyncio
async def test_skills_requests_use_repo_core_default_policy_and_return_429():
    policy_path = Path(__file__).resolve().parents[2] / "Config_Files" / "resource_governor_policies.yaml"
    loader = PolicyLoader(str(policy_path), PolicyReloadConfig(enabled=False, interval_sec=999))
    await loader.load_once()
    governor = _DenyCaptureGov()
    app = FastAPI()
    app.add_middleware(RGSimpleMiddleware)

    @app.get("/api/v1/skills/trash", tags=["skills"])
    async def skills_route():  # pragma: no cover - middleware denies before routing
        return {"ok": True}

    app.state.rg_policy_loader = loader
    app.state.rg_governor = governor

    with TestClient(app) as client:
        response = client.get("/api/v1/skills/trash")

    assert response.status_code == 429
    assert response.json()["policy_id"] == "core.default"
    assert governor.requests[0].tags["policy_id"] == "core.default"


@pytest.mark.asyncio
async def test_middleware_allows_when_policy_allows():
    route_map = {"by_tag": {"chat": "allow.chat"}, "by_path": {"/api/v1/chat/*": "allow.chat"}}
    app = _make_app(route_map)
    with TestClient(app) as c:
        r = c.get("/api/v1/chat/completions")
        assert r.status_code == 200
        assert r.json().get("ok") is True
        # Success-path rate-limit headers present
        assert r.headers.get("X-RateLimit-Limit") == "2"
        assert r.headers.get("X-RateLimit-Remaining") == "1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path, pattern, policy_id",
    [
        ("/api/v1/research/websearch", "/api/v1/research/*", "deny.research"),
        ("/api/v1/workflows/definitions", "/api/v1/workflows/*", "deny.workflows"),
        ("/api/v1/scheduler/workflows/status", "/api/v1/scheduler/workflows/*", "deny.workflows"),
        ("/api/v1/prompt-studio/projects", "/api/v1/prompt-studio/*", "deny.prompt_studio"),
        ("/api/v1/rag/search", "/api/v1/rag/*", "deny.rag"),
        ("/api/v1/media/process-videos", "/api/v1/media/*", "deny.media"),
    ],
)
async def test_middleware_resolves_new_domain_paths(path: str, pattern: str, policy_id: str):
    route_map = {"by_path": {pattern: policy_id}}
    app = _make_app(route_map)
    with TestClient(app) as c:
        r = c.get(path)
        assert r.status_code == 429
        assert r.json().get("policy_id") == policy_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [RuntimeError("resource governor unavailable"), redis_exceptions.ConnectionError("Connection refused")],
    ids=["builtin", "redis"],
)
async def test_middleware_fail_closed_on_reserve_error_when_policy_requires_it(error):
    app = FastAPI()
    app.add_middleware(RGSimpleMiddleware)

    @app.get("/api/v1/fail-closed")
    async def route():  # pragma: no cover - exercised via client
        return {"ok": True}

    route_map = {"by_path": {"/api/v1/fail-closed": "fail.closed"}}
    app.state.rg_policy_loader = _Loader(route_map, policies={"fail.closed": {"fail_mode": "fail_closed"}})
    app.state.rg_governor = _ExplodingGov(error)

    with TestClient(app) as c:
        r = c.get("/api/v1/fail-closed")

    assert r.status_code == 503
    assert r.json()["error"] == "resource_governance_unavailable"
    assert r.json()["policy_id"] == "fail.closed"


@pytest.mark.asyncio
async def test_middleware_ignores_an_unvalidated_tenant_header():
    app = FastAPI()
    app.add_middleware(RGSimpleMiddleware)

    @app.get("/api/v1/tenant-scoped")
    async def route():  # pragma: no cover - exercised via client
        return {"ok": True}

    route_map = {"by_path": {"/api/v1/tenant-scoped": "tenant.only"}}
    gov = _CaptureGov()
    app.state.rg_policy_loader = _Loader(
        route_map,
        policies={"tenant.only": {"requests": {"rpm": 2}, "scopes": ["tenant"]}},
        tenant={"enabled": True, "header": "X-TLDW-Tenant"},
    )
    app.state.rg_governor = gov

    with TestClient(app) as c:
        r = c.get("/api/v1/tenant-scoped", headers={"X-TLDW-Tenant": "acme"})

    assert r.status_code == 200
    assert gov.requests
    # TASK-13402: an anonymous caller cannot name a tenant bucket; it pays its IP.
    assert gov.requests[0].entity.startswith("ip:")


def _ingress_entity_app(governor):
    """App whose route echoes the rg_ingress_entity ingress left on request.state."""
    from fastapi import Request

    app = FastAPI()
    app.add_middleware(RGSimpleMiddleware)

    @app.get("/api/v1/echo")
    async def echo(request: Request):  # pragma: no cover - exercised via client
        return {"entity": getattr(request.state, "rg_ingress_entity", None)}

    app.state.rg_policy_loader = _Loader({"by_path": {"/api/v1/echo": "allow.echo"}})
    app.state.rg_governor = governor
    return app


def test_ingress_entity_is_recorded_only_when_ingress_charged():
    gov = _CaptureGov()
    with TestClient(_ingress_entity_app(gov)) as c:
        charged = c.get("/api/v1/echo").json()["entity"]
    assert charged and charged == gov.requests[0].entity

    with TestClient(_ingress_entity_app(_ExplodingGov())) as c:
        r = c.get("/api/v1/echo")
    assert r.status_code == 200 and r.json()["entity"] is None


_FRACTIONAL = {"frac": {"requests": {"rpm": 0.3, "burst": 10.0}, "scopes": ["ip"]}}


def _fractional_app(governor_factory: Callable[[_Loader], Any]) -> FastAPI:
    """An echo app whose only route is governed by a fractional policy (rpm 0.3, burst 10)."""
    app = _ingress_entity_app(None)
    app.state.rg_policy_loader = _Loader({"by_path": {"/api/v1/echo": "frac"}}, policies=_FRACTIONAL)
    app.state.rg_governor = governor_factory(app.state.rg_policy_loader)
    return app


def _memory_governor(loader: _Loader) -> Any:
    """A memory-backend governor over ``loader``."""
    from tldw_Server_API.app.core.Resource_Governance.governor import MemoryResourceGovernor

    return MemoryResourceGovernor(policy_loader=loader)


def _redis_governor(loader: _Loader) -> Any:
    """A Redis-backend governor over ``loader``, on the in-process stub client."""
    from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis
    from tldw_Server_API.app.core.Resource_Governance.governor_redis import RedisResourceGovernor

    gov = RedisResourceGovernor(policy_loader=loader, ns="rg_t_mw_fractional")
    gov._client = InMemoryAsyncRedis()  # never touch a real Redis on :6379
    return gov


@pytest.mark.unit
@pytest.mark.parametrize("factory", [_memory_governor, _redis_governor], ids=["memory", "redis"])
def test_repeated_client_request_id_is_still_charged(factory: Callable[[_Loader], Any]) -> None:
    # A client-chosen X-Request-ID must not become the reserve op_id: the governor
    # replays a repeated op_id's cached decision without charging.
    app = _ingress_entity_app(None)
    app.state.rg_policy_loader = _Loader(
        {"by_path": {"/api/v1/echo": "tight"}},
        policies={"tight": {"requests": {"rpm": 1, "burst": 1.0}, "scopes": ["ip"]}},
    )
    app.state.rg_governor = factory(app.state.rg_policy_loader)
    with TestClient(app) as c:
        codes = [c.get("/api/v1/echo", headers={"X-Request-ID": "fixed"}).status_code for _ in range(2)]
    assert codes == [200, 429]


@pytest.mark.unit
@pytest.mark.parametrize("factory", [_memory_governor, _redis_governor], ids=["memory", "redis"])
def test_fractional_policy_headers_report_capacity_not_zero(factory: Callable[[_Loader], Any]) -> None:
    with TestClient(_fractional_app(factory)) as c:
        responses = [c.get("/api/v1/echo") for _ in range(4)]
    assert [(r.status_code, r.headers.get("X-RateLimit-Limit")) for r in responses] == [(200, "3")] * 3 + [(429, "3")]


class _NoLimitGov:
    """A decision without a requests limit, so the middleware falls back to the policy."""

    def __init__(self, allowed: bool) -> None:
        self.allowed = allowed

    async def reserve(self, req: Any, op_id: str | None = None) -> tuple[RGDecision, str | None]:
        cats = {"requests": {"allowed": self.allowed, "retry_after": 0 if self.allowed else 5}}
        dec = RGDecision(allowed=self.allowed, retry_after=None if self.allowed else 5, details={"categories": cats})
        return dec, ("h" if self.allowed else None)

    async def commit(self, handle_id: str, actuals: dict[str, int] | None = None) -> None:
        return None


@pytest.mark.unit
@pytest.mark.parametrize("allowed, status", [(True, 200), (False, 429)])
def test_fractional_policy_header_fallback_reports_capacity_not_zero(allowed: bool, status: int) -> None:
    with TestClient(_fractional_app(lambda _loader: _NoLimitGov(allowed))) as c:
        r = c.get("/api/v1/echo")
    assert (r.status_code, r.headers.get("X-RateLimit-Limit")) == (status, "3")


def _redis_down_governor(loader: _Loader) -> Any:
    """A Redis-backend governor whose server has gone: every command raises redis.exceptions.ConnectionError."""
    import redis.asyncio as aioredis
    from redis.asyncio.retry import Retry
    from redis.backoff import NoBackoff

    from tldw_Server_API.app.core.Resource_Governance.governor_redis import RedisResourceGovernor

    gov = RedisResourceGovernor(policy_loader=loader, ns="rg_t_mw_redis_down")
    # Nothing listens on port 1, and retries are off, so each command fails at once.
    gov._client = aioredis.Redis(host="127.0.0.1", port=1, socket_connect_timeout=0.2, retry=Retry(NoBackoff(), 0))
    return gov


@pytest.mark.unit
@pytest.mark.parametrize("fail_mode, status", [("fail_open", 200), ("fallback_memory", 200), ("fail_closed", 429)])
def test_ingress_honours_the_fail_mode_when_redis_raises_connection_error(
    fail_mode: str, status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RG_REDIS_FAIL_MODE", fail_mode)
    with TestClient(_fractional_app(_redis_down_governor)) as c:
        r = c.get("/api/v1/echo")
    # The governor decided (the policy's limit is in the headers): not a 500, and not the 503 for a governor error.
    assert (r.status_code, r.headers.get("X-RateLimit-Limit")) == (status, "3")
