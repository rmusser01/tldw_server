"""
Startup pre-core helper extracted from the application lifespan.
"""

from __future__ import annotations

from typing import Any, Callable


async def prepare_startup_pre_core(
    *,
    app: Any,
    logger: Any,
    readiness_state: Any,
    shared_is_truthy: Callable[..., bool],
    route_enabled: Callable[..., bool],
    get_mcp_config: Callable[..., Any],
    validate_mcp_config: Callable[..., Any],
    startup_guard_exceptions: tuple[type[BaseException], ...],
    import_exceptions: tuple[type[BaseException], ...],
    test_mode: bool,
) -> bool:
    """Run the remaining startup pre-core block in the legacy order."""
    _validate_startup_test_runtime(
        logger=logger,
        import_exceptions=import_exceptions,
    )
    _apply_startup_transition_gate(
        app=app,
        readiness_state=readiness_state,
        import_exceptions=import_exceptions,
    )
    await _run_startup_preflight_checks(
        logger=logger,
        startup_guard_exceptions=startup_guard_exceptions,
    )
    defer_heavy = _resolve_deferred_heavy_startup(
        shared_is_truthy=shared_is_truthy,
        startup_guard_exceptions=startup_guard_exceptions,
    )
    _prepare_startup_bg_tasks(
        app=app,
        startup_guard_exceptions=startup_guard_exceptions,
    )
    _start_prompts_close_worker(
        logger=logger,
        startup_guard_exceptions=startup_guard_exceptions,
    )
    _validate_startup_mcp_configuration(
        get_mcp_config=get_mcp_config,
        validate_mcp_config=validate_mcp_config,
        logger=logger,
        startup_guard_exceptions=startup_guard_exceptions,
        test_mode=test_mode,
    )
    _validate_startup_acp_configuration(
        route_enabled=route_enabled,
        logger=logger,
        startup_guard_exceptions=startup_guard_exceptions,
    )
    _validate_startup_content_backend(logger=logger)
    _validate_startup_claims_prompt_validation(
        logger=logger,
        startup_guard_exceptions=startup_guard_exceptions,
    )
    _warm_lazy_evaluations_managers(
        route_enabled=route_enabled,
        logger=logger,
        startup_guard_exceptions=startup_guard_exceptions,
        test_mode=test_mode,
    )
    _initialize_startup_telemetry(
        app=app,
        logger=logger,
        startup_guard_exceptions=startup_guard_exceptions,
    )
    _start_worker_metrics_snapshots()
    _initialize_startup_sentry(
        logger=logger,
        startup_guard_exceptions=startup_guard_exceptions,
        import_exceptions=import_exceptions,
    )
    return defer_heavy


def _validate_startup_test_runtime(**kwargs) -> None:
    from tldw_Server_API.app.services.startup_test_runtime_guard import (
        validate_startup_test_runtime,
    )

    validate_startup_test_runtime(**kwargs)


def _apply_startup_transition_gate(**kwargs) -> None:
    from tldw_Server_API.app.services.startup_transition_gate import (
        apply_startup_transition_gate,
    )

    apply_startup_transition_gate(**kwargs)


async def _run_startup_preflight_checks(**kwargs) -> None:
    from tldw_Server_API.app.services.startup_preflight_reporting import (
        run_startup_preflight_checks,
    )

    await run_startup_preflight_checks(**kwargs)


def _resolve_deferred_heavy_startup(**kwargs) -> bool:
    from tldw_Server_API.app.services.startup_heavy_policy import (
        resolve_deferred_heavy_startup,
    )

    return resolve_deferred_heavy_startup(**kwargs)


def _prepare_startup_bg_tasks(**kwargs) -> None:
    from tldw_Server_API.app.services.startup_bg_tasks import prepare_startup_bg_tasks

    prepare_startup_bg_tasks(**kwargs)


def _start_prompts_close_worker(**kwargs) -> None:
    from tldw_Server_API.app.services.startup_prompts_close_worker import (
        start_prompts_close_worker,
    )

    start_prompts_close_worker(**kwargs)


def _validate_startup_mcp_configuration(**kwargs) -> None:
    from tldw_Server_API.app.services.startup_mcp_validation import (
        validate_startup_mcp_configuration,
    )

    validate_startup_mcp_configuration(**kwargs)


def _validate_startup_acp_configuration(**kwargs) -> None:
    from tldw_Server_API.app.services.startup_acp_validation import (
        validate_startup_acp_configuration,
    )

    validate_startup_acp_configuration(**kwargs)


def _validate_startup_content_backend(**kwargs) -> None:
    from tldw_Server_API.app.services.startup_content_backend_validation import (
        validate_startup_content_backend,
    )

    validate_startup_content_backend(**kwargs)


def _validate_startup_claims_prompt_validation(**kwargs) -> None:
    from tldw_Server_API.app.services.startup_claims_prompt_validation import (
        validate_startup_claims_prompt_validation,
    )

    validate_startup_claims_prompt_validation(**kwargs)


def _warm_lazy_evaluations_managers(**kwargs) -> None:
    from tldw_Server_API.app.services.startup_evaluations_warmup import (
        warm_lazy_evaluations_managers,
    )

    warm_lazy_evaluations_managers(**kwargs)


def _initialize_startup_telemetry(**kwargs) -> None:
    from tldw_Server_API.app.core.Metrics import telemetry
    from tldw_Server_API.app.services.startup_rollback import on_startup_failure
    from tldw_Server_API.app.services.startup_telemetry import (
        initialize_startup_telemetry,
    )

    previous = telemetry._telemetry_manager
    manager = initialize_startup_telemetry(**kwargs)
    if manager is not None and manager is not previous:
        def release_telemetry() -> None:
            if telemetry._telemetry_manager is manager:
                telemetry.shutdown_telemetry()
                telemetry._telemetry_manager = previous

        on_startup_failure(release_telemetry)


def _start_worker_metrics_snapshots() -> None:
    """Share this worker's counters with the other API workers of the server (ADR-375)."""
    from tldw_Server_API.app.core.Metrics import worker_snapshots

    directory = worker_snapshots.shared_directory()
    if not directory:
        return
    from tldw_Server_API.app.core.MCP_unified.monitoring.metrics import get_metrics_collector
    from tldw_Server_API.app.core.Utils.app_services import app_services
    from tldw_Server_API.app.services.startup_rollback import on_startup_failure

    collector = get_metrics_collector()  # here, not in the thread: creating the singleton takes no lock
    stop = worker_snapshots.start(
        directory,
        {
            "app": worker_snapshots.render_own_metrics,
            "mcp": lambda: collector.get_prometheus_metrics().decode("utf-8"),
        },
    )
    app_services().stop_metrics_snapshots = stop
    on_startup_failure(stop)


def _initialize_startup_sentry(**kwargs) -> None:
    from tldw_Server_API.app.services.startup_sentry import initialize_startup_sentry

    initialize_startup_sentry(**kwargs)
