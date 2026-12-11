"""Application ownership, opt-in and telemetry safety for image search."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.core.Image_Search.config import ImageSearchSettings
from tldw_Server_API.tests.Image_Search.test_service import service as service
from tldw_Server_API.tests.Resource_Governance.integration.conftest import (
    real_redis as real_redis,
)
from tldw_Server_API.tests.Resource_Governance.integration.conftest import (
    rg_unique_ns as rg_unique_ns,
)


@pytest.fixture
def runtime(monkeypatch):
    from tldw_Server_API.app.services import startup_image_search

    monkeypatch.setenv("MCP_ENABLE_IMAGE_SEARCH_MODULE", "true")
    monkeypatch.setenv("IMAGE_SEARCH_CONFIG", '{"single_worker":true}')
    return startup_image_search


async def test_disabled_feature_creates_no_clients(monkeypatch):
    from tldw_Server_API.app.services import startup_image_search

    monkeypatch.setenv("MCP_ENABLE_IMAGE_SEARCH_MODULE", "false")
    app = FastAPI()
    await startup_image_search.initialize_image_search(app, None)
    assert getattr(app.state, "image_search_service", None) is None


async def test_external_preinstrumentation_fails_before_client_creation(runtime):
    app = FastAPI()
    app._is_instrumented_by_opentelemetry = True
    with pytest.raises(ValueError, match="tracing"):
        await runtime.initialize_image_search(app, None)
    assert getattr(app.state, "image_search_clients", ()) == ()


@pytest.mark.parametrize("owned_tracing", [False, True])
async def test_application_owns_distinct_clients_and_closes_without_workers(runtime, service, owned_tracing):
    instance, _, _, loader = service
    app = FastAPI()
    app._is_instrumented_by_opentelemetry = owned_tracing
    app._tldw_otel_image_exclusions = owned_tracing
    app.state.rg_governor = instance.governor
    app.state.rg_policy_loader = loader
    await runtime.initialize_image_search(app, None)
    actual = app.state.image_search_service
    assert actual.governor is instance.governor
    assert actual.source_client is not actual.provider_client
    assert actual.roles_for_user is not None
    await runtime.close_image_search(app)
    assert actual.source_client.is_closed and actual.provider_client.is_closed
    assert app.state.image_search_settings is None


@pytest.mark.parametrize("topology", ["distributed_memory", "stub_redis", "unavailable_redis", "stalled_probe"])
async def test_actual_initializer_rejects_unsafe_topology_before_publication_and_refresh(
    runtime, service, monkeypatch, topology
):
    from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis
    from tldw_Server_API.app.core.Resource_Governance.governor_redis import RedisResourceGovernor

    instance, _, config, loader = service
    monkeypatch.setenv("IMAGE_SEARCH_CONFIG", '{"single_worker":false}')
    settings = ImageSearchSettings(single_worker=False, backends={"b": config})
    monkeypatch.setattr(runtime, "load_image_search_settings", lambda: settings)
    app = FastAPI()
    app.state.rg_policy_loader = loader
    app.state.rg_governor = instance.governor
    clients = [httpx.AsyncClient(), httpx.AsyncClient()]
    pending_clients = iter(clients)
    monkeypatch.setattr(runtime, "create_async_client", lambda **kwargs: next(pending_clients))
    refreshes = []

    async def refresh(**kwargs):
        refreshes.append(getattr(app.state, "image_search_service", None))

    monkeypatch.setattr(runtime.custom_http, "get_capabilities", refresh)
    if topology in {"stub_redis", "unavailable_redis"}:
        governor = RedisResourceGovernor(policy_loader=loader)
        governor._client = InMemoryAsyncRedis()
        app.state.rg_governor = governor
        if topology == "unavailable_redis":

            async def offline():
                raise RuntimeError("private redis failure")

            monkeypatch.setattr(governor, "_is_real_redis", offline)
    if topology == "stalled_probe":

        async def stalled():
            await asyncio.Event().wait()

        monkeypatch.setattr(instance.governor, "capabilities", stalled)
        timeout = asyncio.timeout
        monkeypatch.setattr(asyncio, "timeout", lambda seconds: timeout(0.01 if seconds == 60 else seconds))
    try:
        with pytest.raises(ValueError, match="runtime is unavailable"):
            await asyncio.wait_for(runtime.initialize_image_search(app, None), 1)
        assert getattr(app.state, "image_search_service", None) is None
        assert refreshes == []
        assert app.state.image_search_clients == []
        assert all(client.is_closed for client in clients)
    finally:
        await runtime.close_image_search(app)


@pytest.mark.usefixtures("rg_unique_ns")
async def test_actual_initializer_accepts_real_shared_redis(runtime, service, monkeypatch, request):
    from tldw_Server_API.app.core.Resource_Governance.governor_redis import RedisResourceGovernor

    _, _, _, loader = service
    monkeypatch.setenv("IMAGE_SEARCH_CONFIG", '{"single_worker":false}')
    governor = RedisResourceGovernor(policy_loader=loader, ns=request.getfixturevalue("rg_unique_ns"))
    app = FastAPI()
    app.state.rg_governor, app.state.rg_policy_loader = governor, loader
    try:
        await runtime.initialize_image_search(app, None)
        assert app.state.image_search_service.governor is governor
        assert app.state.image_search_service.single_worker is False
    finally:
        await runtime.close_image_search(app)
        if governor._client is not None:
            await governor._client.aclose()


async def test_partial_factory_failure_closes_created_client(runtime, monkeypatch, service):
    instance, _, _, loader = service
    app = FastAPI()
    app.state.rg_governor = instance.governor
    app.state.rg_policy_loader = loader
    source = httpx.AsyncClient()
    calls = 0

    def factory(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("private-factory-failure")
        return source

    monkeypatch.setattr(runtime, "create_async_client", factory)
    with pytest.raises(ValueError, match="unavailable"):
        await runtime.initialize_image_search(app, None)
    assert source.is_closed


async def test_capability_refresh_is_bounded_and_worker_registered(runtime, monkeypatch):
    from tldw_Server_API.app.services.startup_maintenance_schedulers import provide_maintenance_scheduler_worker_specs

    app = FastAPI()
    app.state.image_search_service = object()
    app.state.image_search_settings = ImageSearchSettings()
    specs = provide_maintenance_scheduler_worker_specs()
    spec = next(spec for spec in specs if spec.name == "image_search_capabilities")
    assert spec.enabled(SimpleNamespace(app=app))
    assert await runtime.refresh_image_search_capabilities(app) is None


@pytest.mark.parametrize("failure", ["sequence", "validation", "cancelled"])
async def test_actual_lifespan_rolls_back_image_clients_before_yield(runtime, monkeypatch, service, failure):
    from tldw_Server_API.app import main
    from tldw_Server_API.app.services import lifespan_startup_sequence

    instance, _, _, loader = service
    app = FastAPI()
    app.state.rg_governor = instance.governor
    app.state.rg_policy_loader = loader
    clients = []

    async def startup(**kwargs):
        await runtime.initialize_image_search(app, None)
        clients.extend(app.state.image_search_clients)
        if failure == "sequence":
            raise RuntimeError("startup failure")
        if failure == "cancelled":
            raise asyncio.CancelledError
        return SimpleNamespace(heavy_startup_handles=None)

    def validation():
        raise RuntimeError("validation failure")

    monkeypatch.setattr(lifespan_startup_sequence, "run_lifespan_startup_sequence", startup)
    monkeypatch.setattr(main, "_run_startup_config_validation", validation)
    with pytest.raises(asyncio.CancelledError if failure == "cancelled" else RuntimeError):
        async with main.lifespan(app):
            pytest.fail("Startup should not yield")
    assert len(clients) == 2 and all(client.is_closed for client in clients)


async def test_actual_otel_excludes_image_exception_events_and_retains_sibling_spans(monkeypatch):
    pytest.importorskip(
        "opentelemetry.instrumentation.fastapi", reason="Optional FastAPI instrumentation not installed"
    )
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from tldw_Server_API.app.core.Metrics.telemetry import instrument_fastapi_app

    monkeypatch.setenv("OTEL_SDK_DISABLED", "false")
    app = FastAPI()
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    @app.post("/api/v1/research/image-sources")
    async def image():
        raise RuntimeError("private-image-body")

    @app.get("/api/v1/research/image-staging/{token}")
    async def staged(token):
        raise RuntimeError("private-image-body")

    @app.get("/sibling")
    async def sibling():
        return {"ok": True}

    assert instrument_fastapi_app(app, SimpleNamespace(tracer_provider=provider, meter_provider=None))
    assert getattr(app, "_tldw_otel_image_exclusions", False)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
    ) as client:
        await client.post("/api/v1/research/image-sources")
        await client.get("/api/v1/research/image-staging/private-token")
        await client.get("/sibling")
    spans = exporter.get_finished_spans()
    assert spans
    assert all("private" not in span.to_json() and "image-" not in span.to_json() for span in spans)
    provider.shutdown()


def test_owned_otel_exclusions_are_idempotent_and_not_claimed_for_external_instrumentation(monkeypatch):
    import re

    from tldw_Server_API.app.core.Metrics import telemetry

    calls = []

    class Instrumentor:
        @staticmethod
        def instrument_app(app, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(telemetry, "OTEL_AVAILABLE", True)
    monkeypatch.setattr(telemetry, "FastAPIInstrumentor", Instrumentor)
    app = FastAPI()
    manager = SimpleNamespace(tracer_provider=None, meter_provider=None)
    assert telemetry.instrument_fastapi_app(app, manager)
    assert telemetry.instrument_fastapi_app(app, manager)
    assert len(calls) == 1 and app._tldw_otel_image_exclusions
    patterns = calls[0]["excluded_urls"].split(",")
    for path in [
        "image-sources",
        "image-similar",
        "image-identify",
        "image-staging/secret",
        "image-staging/secret/",
        "image-staging/secret/extra",
    ]:
        assert any(re.search(pattern, "https://test/api/v1/research/" + path) for pattern in patterns)
    assert not any(re.search(pattern, "https://test/sibling") for pattern in patterns)
    for route in ("tools/execute", "request", "request/batch", "ws"):
        for suffix in ("", "/", "/suffix"):
            assert any(re.search(pattern, "https://test/api/v1/mcp/" + route + suffix) for pattern in patterns)
    external = FastAPI()
    external._is_instrumented_by_opentelemetry = True
    assert telemetry.instrument_fastapi_app(external, manager)
    assert not getattr(external, "_tldw_otel_image_exclusions", False)


async def test_deferred_startup_binds_image_host_before_lazy_mcp_ingress(monkeypatch):
    from tldw_Server_API.app.core import MCP_unified
    from tldw_Server_API.app.services import startup_heavy_init

    app = FastAPI()
    app.state.image_search_service = object()
    server = SimpleNamespace(app_host=None)

    async def defer_initialization(*args, **kwargs):
        pass

    monkeypatch.setattr(MCP_unified, "get_mcp_server", lambda: server)
    monkeypatch.setattr(startup_heavy_init, "run_heavy_initializations", defer_initialization)
    await startup_heavy_init.start_heavy_initializations(app, route_enabled=lambda _: True, defer_heavy=True)
    try:
        assert server.app_host is app
    finally:
        await app.state.bg_tasks["deferred_startup"]


def test_mcp_ingress_managed_prefixes_include_dedicated_staging_origin():
    from tldw_Server_API.app.core.MCP_unified.server import MCPServer

    server = MCPServer()
    server.app_host = FastAPI()
    server.app_host.state.image_search_staging = SimpleNamespace(base_url="https://staging.example/base")
    assert "https://staging.example/base/api/v1/research/image-staging" in server._image_search_managed_url_prefixes()


async def test_native_fastapi_excludes_image_spans_logs_and_processor_data(monkeypatch):
    from fastapi.telemetry import get_telemetry_data
    from opentelemetry.sdk._logs import LoggerProvider
    from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter, SimpleLogRecordProcessor
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from tldw_Server_API.app.core.Image_Search.contracts import ImageSearchRequest
    from tldw_Server_API.app.core.Metrics.telemetry import instrument_fastapi_app

    monkeypatch.setenv("OTEL_SDK_DISABLED", "false")
    monkeypatch.setenv("OTEL_PYTHON_FASTAPI_EXCLUDED_URLS", "/env-excluded")
    snapshots, prior_calls = [], []
    traces, logs = InMemorySpanExporter(), InMemoryLogRecordExporter()

    class SpanCapture(SimpleSpanProcessor):
        def on_end(self, span):
            snapshots.append(repr(get_telemetry_data()))
            super().on_end(span)

    class LogCapture(SimpleLogRecordProcessor):
        def on_emit(self, record):
            snapshots.append(repr(get_telemetry_data(record.log_record.context)))
            super().on_emit(record)

    tracer, logger = TracerProvider(), LoggerProvider()
    tracer.add_span_processor(SpanCapture(traces))
    logger.add_log_record_processor(LogCapture(logs))

    def prior(scope):
        prior_calls.append(scope["path"])
        return scope["path"] == "/prior-excluded"

    app = FastAPI(
        telemetry={
            "tracer_provider": tracer,
            "logger_provider": logger,
            "metrics": False,
            "auto_configure": False,
            "exclude": prior,
        }
    )

    @app.post("/api/v1/research/image-sources")
    @app.post("/api/v1/research/image-similar")
    async def image(body: ImageSearchRequest):
        raise RuntimeError("private-image-body https://source.example/private-token")

    @app.get("/api/v1/research/image-staging/{token}")
    async def staging(token: str):
        raise RuntimeError("private-image-body " + token)

    @app.get("/sibling")
    @app.get("/prior-excluded")
    @app.get("/env-excluded")
    async def sibling():
        raise RuntimeError("safe sibling failure")

    instrument_fastapi_app(app, SimpleNamespace(tracer_provider=tracer, meter_provider=None))
    instrument_fastapi_app(app, SimpleNamespace(tracer_provider=tracer, meter_provider=None))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="https://test"
        ) as session:
            await session.post(
                "/api/v1/research/image-sources", json={"image_base64": "private-image-body", "mime_type": "image/png"}
            )
            await session.post("/api/v1/research/image-similar", json={"upload_id": 1})
            for path in ("private-token", "private-token/", "private-token/suffix"):
                await session.get("/api/v1/research/image-staging/" + path)
            for path in ("/sibling", "/prior-excluded", "/env-excluded"):
                await session.get(path)
        spans, records = traces.get_finished_spans(), logs.get_finished_logs()
        assert spans and records and snapshots
        captured = (
            repr(snapshots)
            + "".join(record.to_json() for record in records)
            + "".join(span.to_json() for span in spans)
        )
        assert all(
            value not in captured
            for value in (
                "private-image-body",
                "private-token",
                "image-sources",
                "image-similar",
                "image-staging",
                "prior-excluded",
                "env-excluded",
            )
        )
        assert "sibling" in captured
        assert any(value != "None" for value in snapshots)
        assert all("image-" not in path for path in prior_calls)
    finally:
        tracer.shutdown()
        logger.shutdown()


async def test_real_mcp_http_native_exclusion_retains_safe_protocol_spans(service, monkeypatch):
    from functools import partial

    from fastapi.telemetry import get_telemetry_data
    from opentelemetry.sdk._logs import LoggerProvider
    from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter, SimpleLogRecordProcessor
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from tldw_Server_API.app.api.v1.endpoints import mcp_unified_endpoint as endpoint
    from tldw_Server_API.app.core.MCP_unified.auth.jwt_manager import TokenData
    from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
    from tldw_Server_API.app.core.MCP_unified.modules.implementations.image_search_module import ImageSearchModule
    from tldw_Server_API.app.core.MCP_unified.modules.registry import ModuleRegistry
    from tldw_Server_API.app.core.MCP_unified.server import MCPServer
    from tldw_Server_API.app.core.MCP_unified.tests.test_protocol_tool_hooks import _protocol
    from tldw_Server_API.app.core.Metrics.telemetry import TelemetryManager, instrument_fastapi_app

    monkeypatch.setenv("OTEL_SDK_DISABLED", "false")
    instance, submissions, _, _ = service
    registry = ModuleRegistry()
    await registry.register_module(
        "image_search", partial(ImageSearchModule, service=instance), ModuleConfig(name="image_search")
    )
    module = await registry.get_module("image_search")
    server = MCPServer()
    protocol, _, _ = _protocol(module=module)
    protocol.module_registry = registry
    server.protocol, server.module_registry, server.initialized = protocol, registry, True
    snapshots, spans, logs = [], InMemorySpanExporter(), InMemoryLogRecordExporter()

    class Capture(SimpleSpanProcessor):
        def on_start(self, span, parent_context=None):
            snapshots.append(repr(get_telemetry_data()))
            super().on_start(span, parent_context)

    tracer, logger = TracerProvider(), LoggerProvider()
    tracer.add_span_processor(Capture(spans))
    logger.add_log_record_processor(SimpleLogRecordProcessor(logs))
    manager = TelemetryManager.__new__(TelemetryManager)
    manager.get_tracer = lambda: tracer.get_tracer("mcp-test")
    protocol.dependencies.telemetry_provider = manager
    app = FastAPI(
        telemetry={"tracer_provider": tracer, "logger_provider": logger, "metrics": False, "auto_configure": False}
    )
    app.include_router(endpoint.router, prefix="/api/v1")
    app.dependency_overrides[endpoint.get_mcp_server_dep] = lambda: server
    app.dependency_overrides[endpoint.get_mcp_auth_context] = lambda: endpoint.McpAuthContext(
        user=TokenData(sub="u1"), principal=None, api_key_info=None, raw_api_key=None
    )
    instrument_fastapi_app(app, SimpleNamespace(tracer_provider=tracer, meter_provider=None))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="https://test"
        ) as session:
            invalid = await session.post(
                "/api/v1/mcp/tools/execute",
                json={
                    "tool_name": "web.image_sources",
                    "arguments": {"image_base64": "private-image-body", "mime_type": "image/png"},
                },
            )
            sibling = await session.post("/api/v1/mcp/request", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert invalid.status_code == 400 and sibling.status_code == 200
        assert submissions == []
        finished = spans.get_finished_spans()
        assert any(span.name == "mcp.request" and span.attributes.get("mcp.method") == "ping" for span in finished)
        assert all(span.name == "mcp.request" for span in finished)
        assert snapshots and set(snapshots) == {"None"}
        assert "private-image-body" not in "".join(record.to_json() for record in logs.get_finished_logs())
    finally:
        await registry.shutdown_all()
        tracer.shutdown()
        logger.shutdown()


async def test_real_mcp_predispatch_failure_never_logs_image_arguments(monkeypatch):
    from loguru import logger

    from tldw_Server_API.app.api.v1.endpoints import mcp_unified_endpoint as endpoint
    from tldw_Server_API.app.api.v1.utils.exception_handlers import global_unhandled_exception_handler
    from tldw_Server_API.app.core.MCP_unified.auth.jwt_manager import TokenData
    from tldw_Server_API.app.core.MCP_unified.server import MCPServer
    from tldw_Server_API.app.core.Metrics.telemetry import configure_native_image_exclusions

    server = MCPServer()

    async def fail_initialization():
        raise RuntimeError("private-image-body")

    monkeypatch.setattr(server, "initialize", fail_initialization)
    app = FastAPI()
    app.include_router(endpoint.router, prefix="/api/v1")
    app.dependency_overrides[endpoint.get_mcp_server_dep] = lambda: server
    app.add_exception_handler(Exception, global_unhandled_exception_handler)
    app.dependency_overrides[endpoint.get_mcp_auth_context] = lambda: endpoint.McpAuthContext(
        user=TokenData(sub="u1"), principal=None, api_key_info=None, raw_api_key=None
    )
    configure_native_image_exclusions(app)
    records = []
    sink = logger.add(lambda message: records.append(message.record), format="{message}")
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="https://test"
        ) as session:
            result = await session.post(
                "/api/v1/mcp/tools/execute",
                json={
                    "tool_name": "web.image_sources",
                    "arguments": {"image_base64": "private-image-body", "mime_type": "image/png"},
                },
            )
    finally:
        logger.remove(sink)
    assert result.status_code == 500
    assert records and all(record["exception"] is None for record in records)
    assert "private-image-body" not in "".join(record["message"] for record in records)
    assert result.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("shape", ["unknown", "mismatched"])
async def test_unknown_native_telemetry_shape_fails_before_clients(runtime, shape):
    app = FastAPI()
    if shape == "unknown":
        app._native_telemetry = object()
    else:
        app._telemetry = dict(app._telemetry)
    with pytest.raises(ValueError, match="tracing"):
        await runtime.initialize_image_search(app, None)
    assert getattr(app.state, "image_search_clients", ()) == ()


@pytest.mark.parametrize("specific", [False, True])
def test_native_exclusions_preserve_environment_precedence_and_older_app_support(monkeypatch, specific):
    from tldw_Server_API.app.core.Metrics.telemetry import configure_native_image_exclusions

    monkeypatch.setenv("OTEL_PYTHON_EXCLUDED_URLS", "/general")
    if specific:
        monkeypatch.setenv("OTEL_PYTHON_FASTAPI_EXCLUDED_URLS", "/specific")
    else:
        monkeypatch.delenv("OTEL_PYTHON_FASTAPI_EXCLUDED_URLS", raising=False)
    app = FastAPI()
    configure_native_image_exclusions(app)
    exclude = app._telemetry["exclude"]

    def scope(path):
        return {
            "type": "http",
            "path": path,
            "query_string": b"",
            "headers": [],
            "scheme": "https",
            "server": ("test", 443),
        }

    assert exclude(scope("/general")) is (not specific)
    assert exclude(scope("/specific")) is specific
    for route in ("tools/execute", "request", "request/batch", "ws"):
        assert exclude(scope("/api/v1/mcp/" + route + "/suffix"))
    configure_native_image_exclusions(SimpleNamespace())


async def test_runtime_uses_actual_authnz_role_revocation_not_claimed_metadata(runtime, service, monkeypatch, tmp_path):
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.repos import rbac_repo
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.UserDatabase_v2 import UserDatabase
    from tldw_Server_API.app.core.Image_Search.contracts import ImageSearchError, SearchContext
    from tldw_Server_API.tests.Image_Search.test_service import inline

    path = tmp_path / "roles.db"
    pool = DatabasePool(
        get_settings().model_copy(update={"DATABASE_URL": f"sqlite:///{path}", "AUTH_MODE": "single_user"})
    )
    await pool.initialize()
    db = await asyncio.to_thread(
        UserDatabase,
        config=DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path)),
        client_id="image-test",
    )
    monkeypatch.setattr(rbac_repo, "get_configured_user_database", lambda **kwargs: db)
    user_id = await asyncio.to_thread(db.create_user, "image-user", "image@example.org", "test-hash", role="admin")
    await asyncio.to_thread(db.assign_role, user_id, "user")
    original, submissions, config, loader = service
    config.allowed_user_ids = []
    config.allowed_roles = ["user"]
    app = FastAPI()
    app.state.rg_governor, app.state.rg_policy_loader = original.governor, loader
    await runtime.initialize_image_search(app, pool)
    instance = app.state.image_search_service
    instance.backend_configs, instance.defaults = original.backend_configs, original.defaults
    instance.adapters, instance.capabilities = original.adapters, original.capabilities
    instance.private_submission = "direct"
    context = SearchContext(str(user_id), frozenset({"user"}), "roles", None)
    try:
        await instance.search("sources", inline(), context)
        await asyncio.to_thread(db.revoke_role, user_id, "user")
        assert await instance.authorize("sources", context)  # Admin still has core tool permission.
        with pytest.raises(ImageSearchError) as error:
            await instance.search("sources", inline(), context)
        assert error.value.reason_code == "backend_not_found"
        assert len(submissions) == 1
    finally:
        await runtime.close_image_search(app)
        await pool.close()


async def test_real_auth_startup_constructs_image_service_after_shared_governor(runtime, service, monkeypatch):
    from loguru import logger

    from tldw_Server_API.app.services import startup_auth_runtime

    instance, _, _, loader = service
    app = FastAPI()

    async def pool():
        return object()

    async def governor(actual):
        actual.state.rg_governor = instance.governor
        actual.state.rg_policy_loader = loader

    monkeypatch.setattr(startup_auth_runtime, "_init_auth_services", pool)
    monkeypatch.setattr(startup_auth_runtime, "_init_resource_governor", governor)

    async def warn_if_plan_limits_unenforced():
        pass

    monkeypatch.setattr(startup_auth_runtime, "_warn_if_plan_limits_unenforced", warn_if_plan_limits_unenforced)
    monkeypatch.setattr(startup_auth_runtime, "_warn_if_llm_quotas_defeated", lambda: None)
    monkeypatch.setattr(startup_auth_runtime, "_validate_auth_rg_startup_guards", lambda app: None)
    monkeypatch.setattr(startup_auth_runtime, "_get_session_manager", pool)
    monkeypatch.setattr(
        startup_auth_runtime,
        "_get_security_alert_dispatcher",
        lambda: SimpleNamespace(validate_configuration=lambda: None, enabled=False),
    )
    await startup_auth_runtime.initialize_auth_runtime_services(
        app=app, logger=logger, startup_guard_exceptions=(RuntimeError,)
    )
    assert app.state.image_search_service.governor is instance.governor
    await runtime.close_image_search(app)


async def test_normal_resource_shutdown_closes_image_clients(runtime, service, monkeypatch):
    from tldw_Server_API.app.services import shutdown_resource_cleanup

    instance, _, _, loader = service
    app = FastAPI()
    app.state.rg_governor = instance.governor
    app.state.rg_policy_loader = loader
    await runtime.initialize_image_search(app, None)
    clients = list(app.state.image_search_clients)

    async def unrelated_cleanup(**kwargs):
        pass

    for name in vars(shutdown_resource_cleanup):
        if name.startswith("_shutdown_"):
            monkeypatch.setattr(shutdown_resource_cleanup, name, unrelated_cleanup)
    await shutdown_resource_cleanup.shutdown_resource_cleanup(
        app=app,
        session_manager=None,
        heavy_startup_handles=None,
        in_pytest_for_tts_shutdown=True,
        import_exceptions=(ImportError,),
        startup_guard_exceptions=(RuntimeError,),
    )
    assert all(client.is_closed for client in clients)
