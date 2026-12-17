"""
Startup worker-bootstrap helper extracted from the application lifespan.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Callable

from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker
from tldw_Server_API.app.core.testing import env_flag_enabled
from tldw_Server_API.app.services.lifecycle_worker_engine import LifecycleWorkerEngine
from tldw_Server_API.app.services.lifecycle_worker_session import WorkerLifecycleSession
from tldw_Server_API.app.services.lifecycle_worker_specs import (
    WorkerLifecycleContext,
    WorkerSpec,
)
from tldw_Server_API.app.services.lifecycle_workers import ShutdownPhase
from tldw_Server_API.app.services.personalization_consolidation import ConsolidationLifespan
from tldw_Server_API.app.services.startup_rollback import on_startup_failure


@dataclass
class StartupWorkerBootstrapHandles:
    """Combined handles returned from the worker-bootstrap startup block."""

    worker_lifecycle_session: WorkerLifecycleSession | None = None


async def initialize_startup_worker_bootstrap(
    *,
    app: Any,
    test_mode: bool,
    route_enabled: Callable[..., bool],
    run_pg_rls_auto_ensure: Callable[..., Any],
    register_owned_job_poller: Callable[..., None],
    replace_owned_job_poller_inventory: Callable[..., None],
    logger: Any,
    startup_api_key_log_value: Any,
    shared_is_truthy: Callable[..., bool],
    startup_guard_exceptions: tuple[type[BaseException], ...],
    import_exceptions: tuple[type[BaseException], ...],
    consolidation_lifespan: ConsolidationLifespan | None = None,
) -> StartupWorkerBootstrapHandles:
    """Start lifecycle workers and run non-worker startup tail setup."""
    app_settings = _load_app_settings()
    owns_consolidation_startup = consolidation_lifespan is None
    consolidation_lifespan = consolidation_lifespan or ConsolidationLifespan()
    context = WorkerLifecycleContext(
        app=app,
        test_mode=test_mode,
        settings=app_settings,
        route_enabled=route_enabled,
        logger=logger,
        startup_guard_exceptions=startup_guard_exceptions,
        import_exceptions=import_exceptions,
        sidecar_mode=env_flag_enabled("TLDW_WORKERS_SIDECAR_MODE"),
        consolidation_lifespan=consolidation_lifespan,
    )
    # Providers import worker modules and prepare stores synchronously. Only
    # collect descriptors here. The lifecycle engine starts tasks on this loop.
    worker_specs = await await_owned_worker(asyncio.to_thread(_collect_startup_worker_specs, context))
    worker_lifecycle_session = None
    lifespan_owns_session = False
    try:
        worker_lifecycle_session = await _start_lifecycle_workers(context, worker_specs)
        lifespan_owns_session = on_startup_failure(
            _stop_lifecycle_workers_after_tail_failure, worker_lifecycle_session, logger=logger,
        )
        await _run_startup_non_worker_tail(
            app=app,
            app_settings=app_settings,
            run_pg_rls_auto_ensure=run_pg_rls_auto_ensure,
            logger=logger,
            startup_api_key_log_value=startup_api_key_log_value,
            shared_is_truthy=shared_is_truthy,
            startup_guard_exceptions=startup_guard_exceptions,
            import_exceptions=import_exceptions,
        )
    except (Exception, asyncio.CancelledError):
        consolidation_lifespan.close()
        if not lifespan_owns_session:
            await _stop_lifecycle_workers_after_tail_failure(worker_lifecycle_session, logger=logger)
        raise
    if owns_consolidation_startup:
        consolidation_lifespan.activate()
    return StartupWorkerBootstrapHandles(
        worker_lifecycle_session=worker_lifecycle_session,
    )


def _load_app_settings():
    from tldw_Server_API.app.core.config import settings as app_settings

    return app_settings


def _collect_startup_worker_specs(
    context: WorkerLifecycleContext,
) -> tuple[WorkerSpec, ...]:
    """Collect startup worker specs after building the shared lifecycle context."""

    from tldw_Server_API.app.services.startup_worker_groups import (
        collect_startup_worker_specs,
    )

    return collect_startup_worker_specs(context)


async def _start_lifecycle_workers(
    context: WorkerLifecycleContext,
    specs: tuple[WorkerSpec, ...],
) -> WorkerLifecycleSession:
    return await LifecycleWorkerEngine().start(context, specs)


async def _stop_lifecycle_workers_after_tail_failure(
    session: WorkerLifecycleSession | None,
    *,
    logger: Any,
) -> None:
    """Best-effort cleanup for workers started before non-worker startup fails."""

    if session is None:
        return

    engine = LifecycleWorkerEngine()
    try:
        for phase in (
            ShutdownPhase.JOB_POLLER_QUIESCE,
            ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
            ShutdownPhase.POST_WORKER_SHUTDOWN,
        ):
            await engine.stop_phase(session, phase)
    except Exception as exc:  # noqa: BLE001 - preserve the original startup failure.
        logger.warning(
            "Lifecycle worker cleanup after startup-tail failure skipped after {}",
            type(exc).__name__,
        )


async def _run_startup_non_worker_tail(
    *,
    app: Any,
    app_settings: Any,
    run_pg_rls_auto_ensure: Callable[..., Any],
    logger: Any,
    startup_api_key_log_value: Any,
    shared_is_truthy: Callable[..., bool],
    startup_guard_exceptions: tuple[type[BaseException], ...],
    import_exceptions: tuple[type[BaseException], ...],
) -> None:
    await _run_startup_infra_non_worker_setup(
        run_pg_rls_auto_ensure=run_pg_rls_auto_ensure,
    )
    await _report_startup_environment(
        app=app,
        logger=logger,
        startup_api_key_log_value=startup_api_key_log_value,
        shared_is_truthy=shared_is_truthy,
        startup_guard_exceptions=startup_guard_exceptions,
        import_exceptions=import_exceptions,
    )


async def _run_startup_infra_non_worker_setup(**kwargs: Any) -> None:
    from tldw_Server_API.app.services.startup_infra_services import (
        run_startup_infra_non_worker_setup,
    )

    await run_startup_infra_non_worker_setup(**kwargs)


async def _report_startup_environment(**kwargs: Any) -> None:
    from tldw_Server_API.app.services.startup_environment_reporting import (
        report_startup_environment,
    )

    await report_startup_environment(**kwargs)
