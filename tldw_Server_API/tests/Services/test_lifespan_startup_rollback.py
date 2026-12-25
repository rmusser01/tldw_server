"""Failed ASGI startup must give back only the resources it acquired."""

import asyncio
import threading

import pytest
import pytest_asyncio
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps import Prompts_DB_Deps as prompts
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services import startup_pre_core

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture
def rollback_app(monkeypatch):
    """Give each lifespan ownership of its service container, readiness and job gate."""
    from tldw_Server_API.app import main
    from tldw_Server_API.app.core.Utils import app_services as container

    monkeypatch.setattr(container, "_SERVICES", container.AppServices())
    monkeypatch.setattr(main, "READINESS_STATE", {"ready": False})
    monkeypatch.setattr(JobManager, "_ACQUIRE_GATE_ENABLED", True)
    return FastAPI()


@pytest.fixture
def prepared_app(rollback_app, monkeypatch):
    """Enter the real transition gate without running unrelated environment probes."""
    from tldw_Server_API.app.services import startup_bg_tasks, startup_transition_gate

    async def prepare(*, app, readiness_state, import_exceptions, startup_guard_exceptions, **kwargs):
        assert app is rollback_app
        startup_transition_gate.apply_startup_transition_gate(
            app=app, readiness_state=readiness_state, import_exceptions=import_exceptions
        )
        startup_bg_tasks.prepare_startup_bg_tasks(app=app, startup_guard_exceptions=startup_guard_exceptions)
        return getattr(app.state, "defer_heavy", False)

    monkeypatch.setattr(startup_pre_core, "prepare_startup_pre_core", prepare)
    return rollback_app


@pytest.fixture
def auth_settings(monkeypatch, tmp_path, request):
    """Target the same temporary store for integrity preflight, pool creation and warm-up."""
    from tldw_Server_API.app.core.AuthNZ import database, settings
    from tldw_Server_API.app.services import startup_validation

    url = (request.getfixturevalue("pg_temp_db")["dsn"] if getattr(request, "param", "sqlite") == "postgres"
           else f"sqlite:///{tmp_path / 'auth.sqlite'}")
    local = settings.get_settings().model_copy(update={
        "DATABASE_URL": url, "AUTH_MODE": "single_user", "SINGLE_USER_FIXED_ID": 1,
    })
    for source in (settings, database, startup_validation):
        monkeypatch.setattr(source, "get_settings", lambda: local)
    return local


@pytest.fixture
def serving_app(prepared_app, monkeypatch):
    """A minimal API without a policy database. Require a real schema before policy refresh."""
    from tldw_Server_API.app.services import startup_auth

    async def refresh(pool):
        assert pool is None
        assert prepared_app.openapi_schema["info"]["title"] == prepared_app.title
        prepared_app.state.policy_refreshes += 1

    prepared_app.state.policy_refreshes = 0
    monkeypatch.setattr(startup_auth, "refresh_provider_override_snapshot", refresh)
    return prepared_app


async def test_two_failed_lifespans_release_only_their_prompts_worker(monkeypatch, rollback_app):
    from tldw_Server_API.app import main
    from tldw_Server_API.app.services.app_lifecycle import get_or_create_lifecycle_state

    app = rollback_app

    async def preflight(**kwargs):
        assert main.READINESS_STATE["ready"] and not JobManager._ACQUIRE_GATE_ENABLED

    monkeypatch.setattr(startup_pre_core, "_run_startup_preflight_checks", preflight)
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


@pytest.mark.parametrize("auth_settings", ["sqlite", "postgres"], indirect=True)
async def test_failure_inside_auth_admission_releases_new_pool_only(monkeypatch, prepared_app, auth_settings):
    from tldw_Server_API.app import main
    from tldw_Server_API.app.core.AuthNZ import database, initialize
    from tldw_Server_API.app.core.Utils.app_services import app_services
    from tldw_Server_API.app.services import startup_auth

    services = app_services()
    captures = []

    async def refuse():
        captures.append(services.db_pool)
        raise RuntimeError("schema readiness check refused")

    monkeypatch.setattr(initialize, "ensure_authnz_schema_ready_once", refuse)
    try:
        for owned in (True, False):
            existing = None if owned else await database.get_db_pool()
            with pytest.raises(startup_auth.AuthStartupError, match="AUTHNZ_SCHEMA_NOT_READY"):
                async with main.lifespan(prepared_app):
                    pytest.fail("failed startup yielded")
            assert prepared_app.state.services is services
            assert captures[-1] is not None
            assert captures[-1].settings.DATABASE_URL == auth_settings.DATABASE_URL
            assert captures[-1]._initialized is (not owned)
            assert services.db_pool is existing
    finally:
        if services.db_pool is not None:
            await services.db_pool.close()


@pytest.fixture
def chat_app(prepared_app, auth_settings, monkeypatch):
    """Keep AuthNZ pool ownership and chat startup real, with no remote or model services."""
    from tldw_Server_API.app.services import startup_auth, startup_chacha_warmup
    from tldw_Server_API.app.services import startup_core_initialization as core
    from tldw_Server_API.app.services import startup_heavy_init as heavy

    async def open_auth_store(**kwargs):
        pool = await startup_auth._get_startup_db_pool()
        assert pool.settings.DATABASE_URL == auth_settings.DATABASE_URL
        prepared_app.state.startup_pool = pool

    async def offline(*args, **kwargs):
        return None

    monkeypatch.setattr(core, "_initialize_auth_runtime_services", open_auth_store)
    # Catalogs and hooks mutate global registries unrelated to the chat resources.
    monkeypatch.setattr(core, "_load_startup_catalogs", lambda **kwargs: None)
    monkeypatch.setattr(core, "_register_moderation_hooks", lambda app: None)
    monkeypatch.delenv("TLDW_SANDBOX_MACOS_HELPER_SOCKET", raising=False)
    monkeypatch.setenv("CHAT_QUEUED_EXECUTION", "true")
    monkeypatch.setattr(startup_chacha_warmup, "is_test_mode", lambda: False)
    for name in ("_init_local_llm_manager", "_init_mcp_server", "_init_rate_limiter",
                 "_init_tts_service", "_init_chunking_templates"):
        monkeypatch.setattr(heavy, name, offline)
    return prepared_app


@pytest_asyncio.fixture
async def chat_owners(chat_app, phase, monkeypatch):
    """Observe real worker shutdown and keep a pre-existing pair running through rollback."""
    from tldw_Server_API.app.core.Chat import provider_manager, request_queue

    previous_provider = provider_manager.ProviderManager(["existing"])
    previous_queue = request_queue.RateLimitedQueue()
    monkeypatch.setattr(provider_manager, "_provider_manager", previous_provider)
    monkeypatch.setattr(request_queue, "_request_queue", previous_queue)
    started = asyncio.Event()
    acquired = []
    released = []
    start_queue = request_queue.RateLimitedQueue.start
    stop_queue = request_queue.RateLimitedQueue.stop
    start_provider = provider_manager.ProviderManager.start_health_checks
    stop_provider = provider_manager.ProviderManager.stop_health_checks

    async def observe_queue(self, **kwargs):
        await start_queue(self, **kwargs)
        assert self._workers
        acquired.extend(self._workers)
        if phase == "queue-start":
            started.set()
            await asyncio.Event().wait()

    async def observe_provider(self):
        await start_provider(self)
        acquired.append(self._health_check_task)
        if phase == "provider-start":
            started.set()
            await asyncio.Event().wait()

    async def close_queue(self):
        await stop_queue(self)
        released.append("queue")
        # One faulty closer must neither replace the diagnosis nor skip earlier owners.
        raise RuntimeError("queue cleanup failed")

    async def close_provider(self):
        await stop_provider(self)
        released.append("provider")

    try:
        await previous_provider.start_health_checks()
        await previous_queue.start(num_workers=1)
        previous_tasks = [previous_provider._health_check_task, *previous_queue._workers]
        monkeypatch.setattr(provider_manager.ProviderManager, "start_health_checks", observe_provider)
        monkeypatch.setattr(provider_manager.ProviderManager, "stop_health_checks", close_provider)
        monkeypatch.setattr(request_queue.RateLimitedQueue, "start", observe_queue)
        monkeypatch.setattr(request_queue.RateLimitedQueue, "stop", close_queue)
        yield started
        assert released == (["provider"] if phase == "provider-start" else ["queue", "provider"])
        assert provider_manager.get_provider_manager() is previous_provider
        assert request_queue.get_request_queue() is previous_queue
        assert acquired and all(task.done() for task in acquired)
        assert all(not task.done() for task in previous_tasks)
    finally:
        for task in acquired:
            task.cancel()
        await asyncio.gather(*acquired, return_exceptions=True)
        await stop_queue(previous_queue)
        await stop_provider(previous_provider)


@pytest.mark.parametrize("phase", ["inline", "warning", "cancel", "provider-start", "queue-start"])
async def test_core_failure_releases_warmup_and_heavy_resources(monkeypatch, phase, chat_app, chat_owners):
    from tldw_Server_API.app import main
    from tldw_Server_API.app.services import startup_chacha_warmup, startup_heavy_init, startup_worker_bootstrap
    from tldw_Server_API.app.services.startup_warning_models import StartupWarningRecord

    app = chat_app
    app.state.defer_heavy = phase == "cancel"
    warm_started = asyncio.Event()
    heavy_started = chat_owners
    tasks = []
    failure = RuntimeError("inline startup failed")

    warm_calls = []

    async def warm(user_id, client_id):
        warm_calls.append((user_id, client_id))
        tasks.append(asyncio.current_task())
        warm_started.set()
        await asyncio.Event().wait()

    async def heavy_tail(**kwargs):
        await asyncio.wait_for(warm_started.wait(), 3)
        heavy_started.set()
        if phase == "inline":
            raise failure
        if phase == "cancel":
            await asyncio.Event().wait()
        if phase == "warning":
            app.state.startup_warning_registry.add_warning(StartupWarningRecord(
                component="test", severity="error", startup_action="block_startup", code="CHAT_REFUSED",
                summary="blocking startup warning", remediation="check the chat settings",
            ))

    async def worker_bootstrap(**kwargs):
        assert phase == "cancel"
        await heavy_started.wait()
        await asyncio.Event().wait()

    monkeypatch.setattr(startup_chacha_warmup, "_warm_chacha_db_for_user", warm)
    monkeypatch.setattr(startup_heavy_init, "_init_embeddings_dim_check", heavy_tail)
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
        elif phase == "warning":
            with pytest.raises(RuntimeError, match="startup blocked by CHAT_REFUSED: blocking startup warning"):
                await service
        else:
            with pytest.raises(RuntimeError) as actual:
                await service
            assert actual.value is failure
        assert app.state.services.db_pool is None
        assert not app.state.startup_pool._initialized
        assert not main.READINESS_STATE["ready"] and JobManager._ACQUIRE_GATE_ENABLED
        assert warm_calls == [(1, "1")]
        assert tasks and all(task.done() for task in tasks)
    finally:
        cleanup = [service, *tasks]
        cleanup += list(getattr(app.state, "bg_tasks", {}).values())
        for task in cleanup:
            task.cancel()
        await asyncio.gather(*cleanup, return_exceptions=True)


@pytest.fixture
def worker_startup(serving_app, monkeypatch):
    from tldw_Server_API.app.services import startup_core_initialization as core

    async def admitted(*, app, **kwargs):
        assert app is serving_app and app.state.services.db_pool is None
        assert not JobManager._ACQUIRE_GATE_ENABLED
        return core.StartupCoreInitializationHandles()

    monkeypatch.setattr(core, "initialize_startup_core_components", admitted)


@pytest.mark.parametrize("interrupt", ["first_yield", "worker_tail", "late_validation"])
@pytest.mark.usefixtures("worker_startup")
async def test_lifespan_keeps_worker_ownership_through_startup_and_retry(monkeypatch, interrupt, serving_app):
    from tldw_Server_API.app import main
    from tldw_Server_API.app.services import startup_worker_bootstrap
    from tldw_Server_API.app.services.lifecycle_worker_specs import WorkerSpec
    from tldw_Server_API.app.services.lifecycle_workers import ShutdownPhase

    app = serving_app
    failure = RuntimeError("late startup validation")
    interrupted = True
    at_tail = asyncio.Event()
    serving = asyncio.Event()
    owned = []
    closed = []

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

    monkeypatch.setattr(startup_worker_bootstrap, "_collect_startup_worker_specs",
                        lambda context: (spec("first"), spec("second", ("first",))))
    monkeypatch.setattr(startup_worker_bootstrap, "_run_startup_non_worker_tail", tail)
    monkeypatch.setattr(main, "_run_startup_config_validation", validate)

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
        assert app.state.policy_refreshes == 1
        assert len(owned) == 4 and all(task.done() for task in owned)
        assert closed == ["second", "first", "second", "first"]
        assert not main.READINESS_STATE["ready"]
        # The regular post-runtime cleanup resets the process gate after shutdown.
        assert not JobManager._ACQUIRE_GATE_ENABLED
    finally:
        for task in [lifespan_task, *owned]:
            task.cancel()
        await asyncio.gather(lifespan_task, *owned, return_exceptions=True)


@pytest.fixture
def process_tracer(monkeypatch):
    from tldw_Server_API.app.core.Metrics import telemetry
    from tldw_Server_API.app.services import startup_telemetry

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
    try:
        yield first_owner, provider, exporter
    finally:
        telemetry.shutdown_telemetry()
        provider.shutdown()


async def test_failed_lifespan_preserves_process_tracing_for_next_lifespan(monkeypatch, serving_app, process_tracer):
    from loguru import logger

    from tldw_Server_API.app import main
    from tldw_Server_API.app.core.Metrics import telemetry
    from tldw_Server_API.app.services import lifespan_shutdown_sequence, lifespan_startup_sequence
    from tldw_Server_API.app.services.shutdown_telemetry_services import shutdown_telemetry_services

    first_owner, provider, exporter = process_tracer
    managers = []

    async def start(**kwargs):
        startup_pre_core._initialize_startup_telemetry(
            app=kwargs["app"], logger=logger, startup_guard_exceptions=(RuntimeError,),
        )
        managers.append(telemetry._telemetry_manager)
        if len(managers) == 1:
            raise RuntimeError("refused after telemetry")
        return lifespan_startup_sequence.LifespanStartupSequenceHandles()

    async def shutdown(**kwargs):
        await shutdown_telemetry_services(import_exceptions=(ImportError,))

    monkeypatch.setattr(lifespan_startup_sequence, "run_lifespan_startup_sequence", start)
    monkeypatch.setattr(lifespan_shutdown_sequence, "run_lifespan_shutdown_sequence", shutdown)
    with pytest.raises(RuntimeError, match="refused after telemetry"):
        async with main.lifespan(serving_app):
            pytest.fail("failed startup yielded")
    assert telemetry._telemetry_manager is first_owner
    assert serving_app.state.policy_refreshes == 0
    async with main.lifespan(serving_app):
        assert managers[1].tracer_provider is provider
        with managers[1].tracer.start_as_current_span("next-lifespan"):
            pass
    assert serving_app.state.policy_refreshes == 1
    assert telemetry._telemetry_manager is None
    assert [span.name for span in exporter.get_finished_spans()] == ["next-lifespan"]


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
