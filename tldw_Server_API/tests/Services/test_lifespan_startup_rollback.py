"""Failed ASGI startup must give back only the resources it acquired."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps import Prompts_DB_Deps as prompts
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services import startup_pre_core

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


async def test_two_failed_lifespans_release_only_their_prompts_worker(monkeypatch):
    from tldw_Server_API.app import main
    from tldw_Server_API.app.services.app_lifecycle import get_or_create_lifecycle_state

    app = FastAPI()
    monkeypatch.setattr(main, "READINESS_STATE", {"ready": False})
    monkeypatch.setattr(JobManager, "_ACQUIRE_GATE_ENABLED", True)
    monkeypatch.setattr(startup_pre_core, "_run_startup_preflight_checks", AsyncMock())
    failure = ValueError("configuration refused")
    workers = []

    def refuse(**kwargs):
        assert main.READINESS_STATE["ready"] and not JobManager._ACQUIRE_GATE_ENABLED
        workers.append(prompts._pending_close_task)
        raise failure

    monkeypatch.setattr(startup_pre_core, "_validate_startup_mcp_configuration", refuse)
    for slot in ("_pending_close_task", "_pending_close_queue", "_pending_close_loop"):
        monkeypatch.setattr(prompts, slot, None)
    try:
        for _ in range(2):
            with pytest.raises(ValueError) as actual:
                async with main.lifespan(app):
                    pytest.fail("failed startup yielded")
            assert actual.value is failure
            assert workers[-1].done()
            assert prompts._pending_close_task is None
            assert not get_or_create_lifecycle_state(app).ready
            assert not main.READINESS_STATE["ready"] and JobManager._ACQUIRE_GATE_ENABLED
        assert workers[0] is not workers[1]
        # A worker started by another owner remains its responsibility.
        assert prompts.start_prompts_pending_close_worker()
        with pytest.raises(ValueError):
            async with main.lifespan(app):
                pytest.fail("failed startup yielded")
        assert prompts._pending_close_task is workers[-1] and not workers[-1].done()
    finally:
        await prompts.stop_prompts_pending_close_worker()


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
async def test_failure_inside_auth_admission_releases_new_pool_only(monkeypatch, tmp_path, request, backend):
    from tldw_Server_API.app import main
    from tldw_Server_API.app.core.AuthNZ import database, initialize
    from tldw_Server_API.app.core.Utils import app_services as container
    from tldw_Server_API.app.services import startup_auth, startup_core_initialization

    services = container.AppServices()
    monkeypatch.setattr(container, "_SERVICES", services)
    url = (request.getfixturevalue("pg_temp_db")["dsn"] if backend == "postgres"
           else f"sqlite:///{tmp_path / 'auth.sqlite'}")
    settings = database.get_settings().model_copy(update={"DATABASE_URL": url})
    monkeypatch.setattr(database, "get_settings", lambda: settings)
    monkeypatch.setattr(startup_pre_core, "prepare_startup_pre_core", AsyncMock(return_value=False))
    monkeypatch.setattr(startup_core_initialization, "_run_startup_validations", AsyncMock())
    captures = []

    async def refuse():
        captures.append(services.db_pool)
        raise RuntimeError("schema readiness check refused")

    monkeypatch.setattr(initialize, "ensure_authnz_schema_ready_once", refuse)
    try:
        for owned in (True, False):
            existing = None if owned else await database.get_db_pool()
            with pytest.raises(startup_auth.AuthStartupError, match="AUTHNZ_SCHEMA_NOT_READY"):
                async with main.lifespan(FastAPI()):
                    pytest.fail("failed startup yielded")
            assert captures[-1] is not None
            assert captures[-1]._initialized is (not owned)
            assert services.db_pool is existing
    finally:
        if services.db_pool is not None:
            await services.db_pool.close()


@pytest.mark.parametrize("phase", ["inline", "warning", "cancel", "provider-start", "queue-start"])
async def test_core_failure_releases_warmup_and_heavy_resources(monkeypatch, phase):
    from tldw_Server_API.app import main
    from tldw_Server_API.app.core import config
    from tldw_Server_API.app.core.Chat import provider_manager, request_queue
    from tldw_Server_API.app.core.Utils import app_services as container
    from tldw_Server_API.app.services import (
        lifespan_startup_sequence,
        startup_chacha_warmup,
    )
    from tldw_Server_API.app.services import (
        startup_core_initialization as core,
    )
    from tldw_Server_API.app.services import (
        startup_heavy_init as heavy,
    )

    app = FastAPI()
    monkeypatch.setattr(container, "_SERVICES", container.AppServices())
    monkeypatch.setattr(startup_pre_core, "prepare_startup_pre_core", AsyncMock(return_value=phase == "cancel"))
    for name in ("_run_startup_validations", "_initialize_auth_runtime_services"):
        monkeypatch.setattr(core, name, AsyncMock())
    for name in ("_validate_startup_privilege_metadata", "_load_startup_catalogs", "_register_moderation_hooks"):
        monkeypatch.setattr(core, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(core, "_sandbox_startup_warning_configured", lambda: False)
    monkeypatch.setattr(startup_chacha_warmup, "is_test_mode", lambda: False)
    monkeypatch.setattr(startup_chacha_warmup, "_is_single_user_mode", lambda: True)
    monkeypatch.setattr(startup_chacha_warmup, "_get_auth_settings", lambda: SimpleNamespace(SINGLE_USER_FIXED_ID=1))
    warm_started = asyncio.Event()
    heavy_started = asyncio.Event()
    tasks = []
    released = []
    previous_provider, previous_queue = object(), object()
    monkeypatch.setattr(provider_manager, "_provider_manager", previous_provider)
    monkeypatch.setattr(request_queue, "_request_queue", previous_queue)
    monkeypatch.setattr(config, "chat_queued_execution_enabled", lambda cfg: True)
    failure = RuntimeError("blocking startup warning")

    async def warm(*args):
        tasks.append(asyncio.current_task())
        warm_started.set()
        await asyncio.Event().wait()

    async def start_queue(self, **kwargs):
        if phase == "queue-start":
            heavy_started.set()
            await asyncio.Event().wait()

    async def start_provider(self):
        if phase == "provider-start":
            heavy_started.set()
            await asyncio.Event().wait()

    async def close_queue(self):
        released.append("queue")
        # One faulty closer must neither replace the diagnosis nor skip earlier owners.
        raise RuntimeError("queue cleanup failed")

    async def stop_provider(self):
        released.append("provider")

    async def heavy_tail(**kwargs):
        await warm_started.wait()
        heavy_started.set()
        if phase == "inline":
            raise failure
        if phase == "cancel":
            await asyncio.Event().wait()

    async def worker_bootstrap(**kwargs):
        await heavy_started.wait()
        await asyncio.Event().wait()

    def warning(*args):
        if phase == "warning":
            raise failure

    monkeypatch.setattr(startup_chacha_warmup, "_warm_chacha_db_for_user", warm)
    for name in ("_init_local_llm_manager", "_init_mcp_server", "_init_rate_limiter",
                 "_init_tts_service", "_init_chunking_templates"):
        monkeypatch.setattr(heavy, name, AsyncMock(return_value=None))
    monkeypatch.setattr(provider_manager.ProviderManager, "start_health_checks", start_provider)
    monkeypatch.setattr(provider_manager.ProviderManager, "stop_health_checks", stop_provider)
    monkeypatch.setattr(request_queue.RateLimitedQueue, "start", start_queue)
    monkeypatch.setattr(request_queue.RateLimitedQueue, "stop", close_queue)
    monkeypatch.setattr(heavy, "_init_embeddings_dim_check", heavy_tail)
    monkeypatch.setattr(lifespan_startup_sequence, "_raise_if_startup_blocked", warning)
    monkeypatch.setattr(lifespan_startup_sequence, "_run_startup_warning_producers", lambda **kwargs: None)
    from tldw_Server_API.app.services import startup_worker_bootstrap

    monkeypatch.setattr(startup_worker_bootstrap, "initialize_startup_worker_bootstrap", worker_bootstrap)

    async def serve():
        async with main.lifespan(app):
            pytest.fail("failed startup yielded")

    service = asyncio.create_task(serve())
    try:
        if phase in {"cancel", "provider-start", "queue-start"}:
            await asyncio.wait_for(heavy_started.wait(), timeout=3)
            service.cancel()
            with pytest.raises(asyncio.CancelledError):
                await service
            assert getattr(app.state, "bg_tasks", {}).get("deferred_startup") is None
        else:
            with pytest.raises(RuntimeError) as actual:
                await service
            assert actual.value is failure
        assert released == (["provider"] if phase == "provider-start" else ["queue", "provider"])
        assert provider_manager.get_provider_manager() is previous_provider
        assert request_queue.get_request_queue() is previous_queue
        assert tasks and all(task.done() for task in tasks)
    finally:
        cleanup = list(tasks)
        cleanup += list(getattr(app.state, "bg_tasks", {}).values())
        for task in cleanup:
            task.cancel()
        await asyncio.gather(*cleanup, return_exceptions=True)


@pytest.mark.parametrize("interrupt", ["first_yield", "worker_tail", "late_validation"])
async def test_lifespan_keeps_worker_ownership_through_startup_and_retry(monkeypatch, interrupt):
    from tldw_Server_API.app import main
    from tldw_Server_API.app.core.Utils import app_services as container
    from tldw_Server_API.app.services import (
        lifespan_startup_sequence,
        startup_auth,
        startup_core_initialization,
        startup_openapi,
        startup_transition_gate,
        startup_worker_bootstrap,
    )
    from tldw_Server_API.app.services.lifecycle_worker_specs import WorkerSpec
    from tldw_Server_API.app.services.lifecycle_workers import ShutdownPhase

    app = FastAPI()
    monkeypatch.setattr(container, "_SERVICES", container.AppServices())
    monkeypatch.setattr(main, "READINESS_STATE", {"ready": False})
    monkeypatch.setattr(JobManager, "_ACQUIRE_GATE_ENABLED", True)
    failure = RuntimeError("late startup validation")
    interrupted = True
    at_tail = asyncio.Event()
    serving = asyncio.Event()
    owned = []
    closed = []

    async def prepare(**kwargs):
        startup_transition_gate.apply_startup_transition_gate(
            app=app, readiness_state=main.READINESS_STATE, import_exceptions=(ImportError,),
        )
        return False

    async def worker(name, stop):
        owned.append(asyncio.current_task())
        try:
            if interrupted and interrupt == "first_yield" and name == "second":
                # This task runs on the first yield in _create_handle, before
                # the engine can place its handle in the worker session.
                lifespan_task.cancel()
            await stop.wait()
        finally:
            closed.append(name)

    def spec(name, depends_on=()):
        return WorkerSpec(name=name, task_name=name, category="test",
                          phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN, depends_on=depends_on,
                          factory=lambda context, stop: worker(name, stop))

    async def tail(**kwargs):
        at_tail.set()
        if interrupted and interrupt == "worker_tail":
            await asyncio.Event().wait()

    def validate():
        if interrupted and interrupt == "late_validation":
            raise failure

    monkeypatch.setattr(startup_pre_core, "prepare_startup_pre_core", prepare)
    monkeypatch.setattr(startup_core_initialization, "initialize_startup_core_components",
                        AsyncMock(return_value=SimpleNamespace(heavy_startup_handles=None)))
    monkeypatch.setattr(lifespan_startup_sequence, "_run_startup_warning_producers", lambda **kwargs: None)
    monkeypatch.setattr(startup_worker_bootstrap, "_collect_startup_worker_specs",
                        lambda context: (spec("first"), spec("second", ("first",))))
    monkeypatch.setattr(startup_worker_bootstrap, "_run_startup_non_worker_tail", tail)
    monkeypatch.setattr(main, "_run_startup_config_validation", validate)
    monkeypatch.setattr(startup_openapi, "warm_openapi_schema", AsyncMock())
    monkeypatch.setattr(startup_auth, "refresh_provider_override_snapshot", AsyncMock())

    async def serve():
        async with main.lifespan(app):
            assert main.READINESS_STATE["ready"] and not JobManager._ACQUIRE_GATE_ENABLED
            serving.set()
            await asyncio.Event().wait()

    try:
        lifespan_task = asyncio.create_task(serve())
        if interrupt == "worker_tail":
            await asyncio.wait_for(at_tail.wait(), 4)
            lifespan_task.cancel()
        with pytest.raises(RuntimeError if interrupt == "late_validation" else asyncio.CancelledError) as actual:
            await asyncio.wait_for(lifespan_task, 4)
        if interrupt == "late_validation":
            assert actual.value is failure
        assert len(owned) == 2 and all(task.done() for task in owned)
        assert closed == ["second", "first"]
        assert not serving.is_set() and not main.READINESS_STATE["ready"] and JobManager._ACQUIRE_GATE_ENABLED

        # The same loop and app can now start normally and drain on a body cancellation.
        interrupted = False
        lifespan_task = asyncio.create_task(serve())
        await asyncio.wait_for(serving.wait(), 4)
        lifespan_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await lifespan_task
        assert len(owned) == 4 and all(task.done() for task in owned)
        assert closed == ["second", "first", "second", "first"]
        assert not main.READINESS_STATE["ready"]
        # The regular post-runtime cleanup resets the process gate after shutdown.
        assert not JobManager._ACQUIRE_GATE_ENABLED
    finally:
        for task in [lifespan_task, *owned]:
            task.cancel()
        await asyncio.gather(lifespan_task, *owned, return_exceptions=True)


async def test_failed_lifespan_preserves_process_tracing_for_next_lifespan(monkeypatch):
    from loguru import logger

    from tldw_Server_API.app import main
    from tldw_Server_API.app.core.Metrics import telemetry
    from tldw_Server_API.app.services import (
        lifespan_shutdown_sequence,
        lifespan_startup_sequence,
        startup_auth,
        startup_openapi,
        startup_telemetry,
    )

    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    # Install a process-owned recorder without mutating SDK-wide registration in pytest.
    monkeypatch.setenv("OTEL_SDK_DISABLED", "false")
    provider = TracerProvider(shutdown_on_exit=False)
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(telemetry, "_get_global_tracer_provider", lambda: provider)
    monkeypatch.setattr(startup_telemetry, "_instrument_fastapi_app", lambda *args: False)
    monkeypatch.setenv("OTEL_TRACES_EXPORTER", "console")
    monkeypatch.setenv("OTEL_METRICS_EXPORTER", "none")
    monkeypatch.setattr(telemetry, "_telemetry_manager", None)
    first_owner = telemetry.initialize_telemetry()
    managers = []

    async def start(**kwargs):
        startup_pre_core._initialize_startup_telemetry(
            app=kwargs["app"], logger=logger, startup_guard_exceptions=(RuntimeError,),
        )
        managers.append(telemetry._telemetry_manager)
        if len(managers) == 1:
            raise RuntimeError("refused after telemetry")
        return SimpleNamespace(heavy_startup_handles=None)

    monkeypatch.setattr(lifespan_startup_sequence, "run_lifespan_startup_sequence", start)
    monkeypatch.setattr(lifespan_shutdown_sequence, "run_lifespan_shutdown_sequence", AsyncMock())
    monkeypatch.setattr(main, "_run_startup_config_validation", lambda: None)
    monkeypatch.setattr(startup_openapi, "warm_openapi_schema", AsyncMock())
    monkeypatch.setattr(startup_auth, "refresh_provider_override_snapshot", AsyncMock())
    app = FastAPI()
    try:
        with pytest.raises(RuntimeError, match="refused after telemetry"):
            async with main.lifespan(app):
                pytest.fail("failed startup yielded")
        assert telemetry._telemetry_manager is first_owner
        async with main.lifespan(app):
            assert managers[1].tracer_provider is provider
            with managers[1].tracer.start_as_current_span("next-lifespan"):
                pass
        assert [span.name for span in exporter.get_finished_spans()] == ["next-lifespan"]
    finally:
        provider.shutdown()


async def test_cancelled_local_manager_construction_drains_and_releases_result(monkeypatch):
    from tldw_Server_API.app.core import Local_LLM
    from tldw_Server_API.app.services import startup_heavy_init

    started = asyncio.Event()
    finish = threading.Event()
    released = []
    loop = asyncio.get_running_loop()

    class Manager:
        def __init__(self, config):
            loop.call_soon_threadsafe(started.set)
            assert finish.wait(3)

        def cleanup_on_exit(self):
            released.append(self)

    monkeypatch.setattr(Local_LLM, "LLMInferenceManager", Manager)
    monkeypatch.setattr(startup_heavy_init, "_llamacpp_handler_config", lambda: None)
    app = FastAPI()
    task = asyncio.create_task(startup_heavy_init._init_local_llm_manager(app, lambda route: True, deferred=False))
    try:
        await asyncio.wait_for(started.wait(), 3)
        task.cancel()
        await asyncio.sleep(0)
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(released) == 1
        assert getattr(app.state, "llm_manager", None) is None
    finally:
        finish.set()
        await asyncio.gather(task, return_exceptions=True)
