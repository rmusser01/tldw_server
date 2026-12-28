"""
Tests for Resource Governor endpoint coverage audit.

Covers:
- Correct route classification (protected vs unprotected)
- Coverage percentage calculation
- Custom excluded prefixes
- Edge cases (empty app, all excluded, none excluded)
"""
from __future__ import annotations

import pytest
from fastapi import APIRouter, FastAPI

from tldw_Server_API.app.core.Resource_Governance.coverage_audit import (
    DEFAULT_EXCLUDED_PREFIXES,
    audit_governor_coverage,
)
from tldw_Server_API.app.core.Resource_Governance.middleware_simple import RGSimpleMiddleware


@pytest.fixture(autouse=True)
def _enable_governor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RG_ENABLED", "1")


# ---------------------------------------------------------------------------
# Helpers: mock FastAPI app with routes
# ---------------------------------------------------------------------------


class _MockRoute:
    """Minimal mock of a FastAPI route."""

    def __init__(self, path: str, methods: set[str] | None = None):
        self.path = path
        self.methods = methods or {"GET"}
        self.tags = []


class _MockApp:
    """Minimal mock of a FastAPI app."""

    def __init__(self, routes: list[_MockRoute] | None = None, *, user_middleware=None, state=None):
        self.routes = routes or []
        self.user_middleware = user_middleware or []
        self.state = state


class _Middleware:
    def __init__(self, cls):
        self.cls = cls


class _Snap:
    def __init__(self, route_map):
        self.route_map = route_map


class _Loader:
    def __init__(self, route_map):
        self._snap = _Snap(route_map)

    def get_snapshot(self):
        return self._snap

    def get_policy(self, pid):
        return {"requests": {"rpm": 1}}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestAuditGovernorCoverage:
    """Tests for audit_governor_coverage."""

    def test_empty_app_returns_zero_coverage(self):
        app = _MockApp(routes=[])
        result = audit_governor_coverage(app)

        assert result["total_routes"] == 0
        assert result["protected_count"] == 0
        assert result["unprotected_count"] == 0
        assert result["coverage_pct"] == 0.0

    def test_all_protected(self):
        """All routes under /api/ are considered protected."""
        app = _MockApp(routes=[
            _MockRoute("/api/v1/chat", {"POST"}),
            _MockRoute("/api/v1/media", {"GET"}),
            _MockRoute("/api/v1/rag/search", {"POST"}),
        ], user_middleware=[_Middleware(RGSimpleMiddleware)], state=type("State", (), {
            "rg_policy_loader": _Loader({"by_path": {"/api/v1/*": "api.default"}})
        })())
        result = audit_governor_coverage(app)

        assert result["total_routes"] == 3
        assert result["protected_count"] == 3
        assert result["unprotected_count"] == 0
        assert result["coverage_pct"] == 100.0

    def test_excluded_routes_are_unprotected(self):
        """Routes under excluded prefixes are classified as unprotected."""
        app = _MockApp(routes=[
            _MockRoute("/api/v1/chat", {"POST"}),
            _MockRoute("/docs", {"GET"}),
            _MockRoute("/healthz", {"GET"}),
            _MockRoute("/openapi.json", {"GET"}),
        ], user_middleware=[_Middleware(RGSimpleMiddleware)], state=type("State", (), {
            "rg_policy_loader": _Loader({"by_path": {"/api/v1/chat": "chat.default"}})
        })())
        result = audit_governor_coverage(app)

        assert result["total_routes"] == 4
        assert result["protected_count"] == 1
        assert result["unprotected_count"] == 3
        assert result["coverage_pct"] == 25.0

    def test_custom_excluded_prefixes(self):
        """Custom excluded prefixes override defaults."""
        app = _MockApp(routes=[
            _MockRoute("/api/v1/chat", {"POST"}),
            _MockRoute("/api/v1/internal/debug", {"GET"}),
            _MockRoute("/docs", {"GET"}),
        ], user_middleware=[_Middleware(RGSimpleMiddleware)], state=type("State", (), {
            "rg_policy_loader": _Loader({"by_path": {
                "/api/v1/chat": "chat.default",
                "/docs": "docs.default",
            }})
        })())
        result = audit_governor_coverage(
            app, excluded_prefixes=["/api/v1/internal"]
        )

        # /docs is NOT excluded with custom prefixes (unless included)
        assert result["protected_count"] == 2  # /api/v1/chat + /docs
        assert result["unprotected_count"] == 1  # /api/v1/internal/debug

    def test_multiple_methods_counted_separately(self):
        """Each HTTP method on a route counts as a separate entry."""
        app = _MockApp(routes=[
            _MockRoute("/api/v1/items", {"GET", "POST", "DELETE"}),
        ], user_middleware=[_Middleware(RGSimpleMiddleware)], state=type("State", (), {
            "rg_policy_loader": _Loader({"by_path": {"/api/v1/items": "items.default"}})
        })())
        result = audit_governor_coverage(app)

        assert result["total_routes"] == 3
        assert result["protected_count"] == 3

    def test_default_excluded_prefixes_used(self):
        """Default excluded prefixes are applied when none specified."""
        app = _MockApp(routes=[
            _MockRoute("/health", {"GET"}),
            _MockRoute("/readyz", {"GET"}),
            _MockRoute("/api/v1/chat", {"POST"}),
        ], user_middleware=[_Middleware(RGSimpleMiddleware)], state=type("State", (), {
            "rg_policy_loader": _Loader({"by_path": {"/api/v1/chat": "chat.default"}})
        })())
        result = audit_governor_coverage(app)

        assert result["excluded_prefixes"] == DEFAULT_EXCLUDED_PREFIXES
        assert result["unprotected_count"] == 2
        assert result["protected_count"] == 1

    def test_unprotected_routes_capped_at_50(self):
        """Unprotected routes list is capped at 50 for readability."""
        routes = [_MockRoute(f"/docs/page{i}", {"GET"}) for i in range(60)]
        app = _MockApp(routes=routes)
        result = audit_governor_coverage(app)

        assert len(result["unprotected_routes"]) == 50
        assert result["unprotected_count"] == 60

    def test_protected_routes_capped_at_50(self):
        """Protected routes list is capped at 50 for readability."""
        routes = [_MockRoute(f"/api/v1/endpoint{i}", {"GET"}) for i in range(60)]
        app = _MockApp(routes=routes, user_middleware=[_Middleware(RGSimpleMiddleware)], state=type("State", (), {
            "rg_policy_loader": _Loader({"by_path": {"/api/v1/*": "api.default"}})
        })())
        result = audit_governor_coverage(app)

        assert len(result["protected_routes"]) == 50
        assert result["protected_count"] == 60

    @pytest.mark.unit
    def test_route_limit_returns_full_lists(self):
        """route_limit lets admin callers fetch the complete audit (#2890)."""
        routes = [_MockRoute(f"/docs/page{i}", {"GET"}) for i in range(60)]
        app = _MockApp(routes=routes)
        result = audit_governor_coverage(app, route_limit=1000)

        assert len(result["unprotected_routes"]) == 60
        assert result["unprotected_count"] == 60
        assert result["route_list_limit"] == 1000

    @pytest.mark.unit
    def test_route_list_limit_reported_for_default_cap(self):
        """Clients can detect truncation from the reported list limit (#2890)."""
        routes = [_MockRoute(f"/docs/page{i}", {"GET"}) for i in range(60)]
        app = _MockApp(routes=routes)
        result = audit_governor_coverage(app)

        assert result["route_list_limit"] == 50
        assert len(result["unprotected_routes"]) == result["route_list_limit"]

    def test_routes_without_methods_skipped(self):
        """Routes without methods attribute are skipped (e.g., Mount)."""

        class _MountRoute:
            def __init__(self, path: str):
                self.path = path
                # No 'methods' attribute

        app = _MockApp(routes=[
            _MockRoute("/api/v1/chat", {"POST"}),
            _MountRoute("/static"),
        ], user_middleware=[_Middleware(RGSimpleMiddleware)], state=type("State", (), {
            "rg_policy_loader": _Loader({"by_path": {"/api/v1/chat": "chat.default"}})
        })())
        result = audit_governor_coverage(app)

        assert result["total_routes"] == 1

    def test_coverage_percentage_rounded(self):
        """Coverage percentage is rounded to 1 decimal."""
        app = _MockApp(routes=[
            _MockRoute("/api/v1/a", {"GET"}),
            _MockRoute("/api/v1/b", {"GET"}),
            _MockRoute("/docs", {"GET"}),
        ], user_middleware=[_Middleware(RGSimpleMiddleware)], state=type("State", (), {
            "rg_policy_loader": _Loader({"by_path": {"/api/v1/*": "api.default"}})
        })())
        result = audit_governor_coverage(app)

        # 2/3 = 66.666...% -> 66.7
        assert result["coverage_pct"] == 66.7

    def test_api_route_without_middleware_or_route_map_is_unprotected(self):
        app = _MockApp(routes=[
            _MockRoute("/api/v1/chat", {"POST"}),
        ])

        result = audit_governor_coverage(app)

        assert result["protected_count"] == 0
        assert result["unprotected_count"] == 1
        assert result["coverage_pct"] == 0.0
        assert result["unprotected_routes"][0]["reason"] == "rg_middleware_missing"

    @pytest.mark.unit
    def test_routes_behind_include_router_are_audited_at_their_served_path(self):
        """FastAPI >= 0.137 keeps included routers out of app.routes; the audit must still count them."""
        router = APIRouter()

        @router.get("/items")
        def items() -> list[str]:
            return []

        app = FastAPI()
        app.include_router(router, prefix="/api/v1")
        app.user_middleware.append(_Middleware(RGSimpleMiddleware))
        app.state.rg_policy_loader = _Loader({"by_path": {"/api/v1/items": "items.default"}})

        result = audit_governor_coverage(app)

        assert {"method": "GET", "path": "/api/v1/items"} in result["protected_routes"]

    @pytest.mark.unit
    def test_tag_only_included_route_is_protected(self):
        router = APIRouter(tags=["writing"])

        @router.get("/docs")
        def docs() -> list[str]:
            return []

        app = FastAPI()
        app.include_router(router, prefix="/api/v1/writing")
        app.user_middleware.append(_Middleware(RGSimpleMiddleware))
        app.state.rg_policy_loader = _Loader({"by_path": {}, "by_tag": {"writing": "core.default"}})

        result = audit_governor_coverage(app)

        assert {"method": "GET", "path": "/api/v1/writing/docs"} in result["protected_routes"]

    @pytest.mark.unit
    def test_unmapped_api_route_is_protected_by_default(self):
        app = _MockApp(routes=[_MockRoute("/api/v1/anything", {"GET"})], user_middleware=[_Middleware(RGSimpleMiddleware)], state=type("State", (), {
            "rg_policy_loader": _Loader({"by_path": {}, "by_tag": {}})
        })())
        assert audit_governor_coverage(app)["protected_count"] == 1

    @pytest.mark.unit
    def test_route_mapped_to_undefined_policy_is_reported(self):
        class _Partial(_Loader):
            def get_policy(self, pid):
                return None

        app = _MockApp(routes=[_MockRoute("/api/v1/x", {"GET"})], user_middleware=[_Middleware(RGSimpleMiddleware)], state=type("State", (), {
            "rg_policy_loader": _Partial({"by_path": {"/api/v1/x": "typo.policy"}})
        })())
        result = audit_governor_coverage(app)
        assert result["unprotected_routes"][0]["reason"] == "policy_undefined"


@pytest.mark.unit
def test_only_active_middleware_counts_mapped_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    app = FastAPI(openapi_url=None)
    app.state.rg_policy_loader = _Loader({"by_path": {"/items": "items.default"}})

    @app.get("/items")
    @app.get("/other")
    @app.get("/health")
    def items() -> list[str]:
        return []

    assert audit_governor_coverage(app)["protected_count"] == 0
    app.add_middleware(RGSimpleMiddleware)
    monkeypatch.setenv("RG_ENABLED", "0")
    disabled = audit_governor_coverage(app)
    assert disabled["protected_count"] == 0
    reasons = {row["path"]: row["reason"] for row in disabled["unprotected_routes"]}
    assert reasons["/items"] == "rg_disabled"
    assert reasons["/health"] == "excluded_prefix"

    # The flag gates lazy initialization. An existing governor still handles traffic.
    app.state.rg_governor = object()
    active = audit_governor_coverage(app, route_limit=1)
    assert active["protected_routes"] == [{"method": "GET", "path": "/items"}]
    assert active["total_routes"] == 3
    assert active["protected_count"] == 1
    assert active["unprotected_count"] == 2
    assert len(active["unprotected_routes"]) == 1


@pytest.mark.unit
def test_unrelated_middleware_name_does_not_imply_coverage() -> None:
    class OtherRGSimpleMiddleware:
        pass

    app = FastAPI(openapi_url=None)
    app.state.rg_policy_loader = _Loader({"by_path": {"/items": "items.default"}})
    app.user_middleware.append(_Middleware(OtherRGSimpleMiddleware))

    @app.get("/items")
    def items() -> list[str]:
        return []

    assert audit_governor_coverage(app)["protected_count"] == 0


@pytest.mark.unit
def test_empty_policy_id_is_unmapped_even_with_a_governor_subclass() -> None:
    class Ingress(RGSimpleMiddleware):
        pass

    app = FastAPI(openapi_url=None)
    app.add_middleware(Ingress)
    app.state.rg_policy_loader = _Loader({"by_path": {"/api/items": ""}})

    @app.get("/api/items")
    def items() -> list[str]:
        return []

    assert audit_governor_coverage(app)["unprotected_routes"] == [
        {"path": "/api/items", "method": "GET", "reason": "route_unmapped"}
    ]
