"""
Health and status commands for tldw Evaluations CLI.

Provides comprehensive health monitoring and status reporting
for all evaluation system components.
"""

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import click
from loguru import logger

from tldw_Server_API.cli.utils.config import get_config_value
from tldw_Server_API.cli.utils.output import (
    format_bytes,
    format_duration,
    format_timestamp,
    print_error,
    print_health_status,
    print_info,
    print_json,
    print_metrics_summary,
)
from tldw_Server_API.cli.utils.probes import bounded, probe_timeout

_HEALTH_NONCRITICAL_EXCEPTIONS = (
    AttributeError,
    ConnectionError,
    ImportError,
    KeyError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)


@click.group()
def health_group():
    """Health monitoring and status commands."""
    pass


@health_group.command('check')
@click.option('--components', is_flag=True, help='Show detailed component health')
@click.option('--format', 'output_format', type=click.Choice(['table', 'json']), default='table', help='Output format')
@click.pass_context
def health_check(ctx, components, output_format):
    """
    Check overall system health.

    Performs comprehensive health checks on all evaluation system components
    including database connections, configuration validity, and service status.

    Examples:
        tldw-evals health check                    # Basic health check
        tldw-evals health check --components       # Detailed component status
        tldw-evals health check --format json     # JSON output
    """
    cli_context = ctx.obj['cli_context']

    try:
        import inspect

        try:
            sig = inspect.signature(cli_context.load_config)
            accepts_create_dirs = (
                "create_dirs" in sig.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            )
        except (TypeError, ValueError):
            accepts_create_dirs = False
        if accepts_create_dirs:
            cli_context.load_config(create_dirs=False)
        else:
            cli_context.load_config()
        health_data = _perform_health_check(cli_context.config, detailed=components)

        if output_format == 'json':
            click.echo(json.dumps(health_data, default=str))
        else:
            print_health_status(health_data)

        # Exit with error code if unhealthy
        if health_data.get('status') == 'unhealthy':
            sys.exit(1)

    except _HEALTH_NONCRITICAL_EXCEPTIONS as e:
        logger.exception("Health check failed")
        print_error(f"Health check failed: {e}")
        sys.exit(1)


@health_group.command('status')
@click.option('--format', 'output_format', type=click.Choice(['table', 'json']), default='table', help='Output format')
@click.pass_context
def status(ctx, output_format):
    """
    Show current system status and basic metrics.

    Displays system uptime, recent activity, and key performance indicators.

    Examples:
        tldw-evals health status              # Show system status
        tldw-evals health status --format json    # JSON output
    """
    cli_context = ctx.obj['cli_context']

    try:
        cli_context.load_config()
        status_data = _get_system_status(cli_context.config)

        if output_format == 'json':
            print_json(status_data, "System Status")
        else:
            _display_status_table(status_data)

    except _HEALTH_NONCRITICAL_EXCEPTIONS as e:
        logger.exception("Status check failed")
        print_error(f"Status check failed: {e}")
        sys.exit(1)


@health_group.command('metrics')
@click.option('--component', help='Show metrics for specific component')
@click.option('--format', 'output_format', type=click.Choice(['table', 'json']), default='table', help='Output format')
@click.pass_context
def metrics(ctx, component, output_format):
    """
    Display system metrics and performance data.

    Shows detailed metrics including request counts, response times,
    error rates, and resource utilization.

    Examples:
        tldw-evals health metrics                    # All metrics
        tldw-evals health metrics --component database    # Database metrics only
    """
    cli_context = ctx.obj['cli_context']

    try:
        cli_context.load_config()
        metrics_data = _get_system_metrics(cli_context.config, component)

        if output_format == 'json':
            print_json(metrics_data, "System Metrics")
        else:
            print_metrics_summary(metrics_data)

    except _HEALTH_NONCRITICAL_EXCEPTIONS as e:
        logger.exception("Metrics collection failed")
        print_error(f"Metrics collection failed: {e}")
        sys.exit(1)


def _database_health(config: dict[str, Any]) -> dict[str, Any]:
    """Read the selected file without creating one or inspecting a different global pool."""
    path = get_config_value(config, "database.path")
    if path:
        from tldw_Server_API.app.core.DB_Management.evaluation_store_maintenance import evaluation_store_status

        report = evaluation_store_status(Path(path))
        return {"status": report["connection_health"], **report}

    from tldw_Server_API.app.core.Evaluations.connection_pool import get_connection_health

    return get_connection_health()


def _configuration_health(config: dict[str, Any]) -> dict[str, Any]:
    """Validate the loaded CLI settings without mutating filesystem directories."""
    if get_config_value(config, "database.path"):
        from tldw_Server_API.cli.utils.config import _validate_config

        _validate_config(config, create_dirs=False)
    else:
        from tldw_Server_API.app.core.Evaluations.config_manager import validate_config

        errors = validate_config()
        if errors:
            return {"status": "error", "errors": errors}
    return {"status": "ok", "message": "Configuration is valid"}


def _resolve_evaluations_db_path(path: str | None) -> Path:
    if path:
        return Path(path)
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    return (
        DatabasePaths.resolve_user_base_directory(DatabasePaths.get_single_user_id())
        / DatabasePaths.EVALUATIONS_SUBDIR
        / DatabasePaths.EVALUATIONS_DB_NAME
    )


def _rate_limit_health(path: str | None) -> dict[str, Any]:
    """Read rate-limit tables read-only without DDL, writes, or AuthNZ lookups."""
    from tldw_Server_API.app.core.DB_Management.evaluation_store_maintenance import (
        evaluation_rate_limit_status,
    )

    return evaluation_rate_limit_status(_resolve_evaluations_db_path(path))


def _webhook_health(path: str | None) -> dict[str, Any]:
    """Read local registrations read-only. A health check never mutates or sends a webhook."""
    from tldw_Server_API.app.core.DB_Management.evaluation_store_maintenance import (
        evaluation_webhook_status,
    )

    return evaluation_webhook_status(_resolve_evaluations_db_path(path))


def _metrics_health() -> dict[str, Any]:
    from tldw_Server_API.app.core.Evaluations.metrics import get_metrics

    enabled = get_metrics().get_health_metrics()["metrics_enabled"]
    return {"status": "ok" if enabled else "not_configured", "enabled": enabled}


async def _audit_health(config: dict[str, Any]) -> dict[str, Any]:
    """Keep the audit lifecycle on one loop without silently creating missing DB files."""
    from tldw_Server_API.app.core.Audit.unified_audit_service import (
        UnifiedAuditService,
        _resolve_shared_db_path,
        _resolve_storage_mode,
    )

    path = get_config_value(config, "security.audit.db_path")
    if path:
        if not Path(path).exists():
            return {"status": "error", "error": f"Audit database not found: {path}"}
    elif (
        isinstance(UnifiedAuditService, type)
        and UnifiedAuditService.__module__ == "tldw_Server_API.app.core.Audit.unified_audit_service"
    ):
        default_path = (
            Path(_resolve_shared_db_path())
            if _resolve_storage_mode(None) == "shared"
            else Path("./Databases") / "unified_audit.db"
        )
        if not default_path.exists():
            return {"status": "not_configured", "message": "Audit database not initialized"}
    svc = UnifiedAuditService(inline_io=True, **({"db_path": path} if path else {}))
    try:
        await svc.initialize()
        events = await svc.query_events(limit=1)
        return {"status": "ok", "message": "Audit storage readable", "recent_events": len(events)}
    finally:
        await svc.stop()


def _perform_health_check(config: dict[str, Any], detailed: bool = False) -> dict[str, Any]:
    """Report each component and compute severity once, independently of probe order."""
    timeout = probe_timeout(config)
    components: dict[str, dict[str, Any]] = {}
    path = get_config_value(config, "database.path")

    def check(name: str, probe: Callable[[], dict[str, Any]], *, budget: float = timeout) -> None:
        try:
            components[name] = bounded(probe, budget)
        except TimeoutError:
            components[name] = {"status": "timeout", "error": "Probe timed out"}
        except Exception as exc:  # noqa: BLE001 - isolate each driver failure
            components[name] = {"status": "error", "error": str(exc)}

    def check_async(name: str, probe: Callable[[], Awaitable[dict[str, Any]]]) -> None:
        async def run() -> dict[str, Any]:
            return await asyncio.wait_for(probe(), timeout=timeout)

        # Give cooperative cancellation time to run finally blocks before
        # the outer deadline cuts off a blocked driver.
        check(name, lambda: asyncio.run(run()), budget=timeout + 0.1)

    check("database", lambda: _database_health(config))
    check("configuration", lambda: _configuration_health(config))
    # Skip downstream SQLite storage probes when the database read-only check failed.
    readable = components["database"].get("status") in {"healthy", "ok", "degraded"}
    if not readable:
        components["rate_limiting"] = {"status": "not_tested", "message": "Database unavailable"}
        components["webhooks"] = {"status": "not_tested", "message": "Database unavailable"}
    else:
        if get_config_value(config, "rate_limiting.enabled", True):
            check("rate_limiting", lambda: _rate_limit_health(path))
        else:
            components["rate_limiting"] = {"status": "not_configured"}
        if get_config_value(config, "webhooks.enabled", True):
            check("webhooks", lambda: _webhook_health(path))
        else:
            components["webhooks"] = {"status": "not_configured"}
    if get_config_value(config, "monitoring.metrics.enabled", True):
        check("metrics", _metrics_health)
    else:
        components["metrics"] = {"status": "not_configured"}
    if get_config_value(config, "security.audit.enabled", True):
        check_async("audit_logging", lambda: _audit_health(config))
    else:
        components["audit_logging"] = {"status": "not_configured"}

    status = "healthy"
    for name, result in components.items():
        state = result.get("status")
        if state in {"ok", "healthy", "not_configured"}:
            continue
        if state != "degraded" and name != "metrics":
            status = "unhealthy"
            break
        status = "degraded"
    return {"status": status, "timestamp": datetime.now(timezone.utc).isoformat(), "components": components}


def _get_system_status(config: dict[str, Any]) -> dict[str, Any]:
    """Get current system status."""
    status_data = {
        'timestamp': format_timestamp(None),
        'configuration': {
            'config_loaded': bool(config),
            'database_path': config.get('database', {}).get('path', 'Unknown'),
            'log_level': config.get('monitoring', {}).get('logging', {}).get('level', 'INFO')
        }
    }

    # Database statistics
    try:
        from tldw_Server_API.app.core.Evaluations.connection_pool import get_connection_stats
        db_stats = get_connection_stats()
        status_data['database'] = {
            'total_connections': db_stats.total_connections,
            'active_connections': db_stats.active_connections,
            'idle_connections': db_stats.idle_connections,
            'checkout_count': db_stats.checkout_count,
            'avg_checkout_time': f"{db_stats.avg_checkout_time:.3f}s"
        }

    except _HEALTH_NONCRITICAL_EXCEPTIONS as e:
        logger.warning(f"Could not get database stats: {e}")
        status_data['database'] = {'error': str(e)}

    # Evaluation statistics
    try:
        from tldw_Server_API.app.core.Evaluations.evaluation_manager import EvaluationManager
        eval_manager = EvaluationManager()

        # get_history is async; run it synchronously here
        history = asyncio.run(eval_manager.get_history(limit=10))
        items = history.get('items', []) if isinstance(history, dict) else []

        # Determine last evaluation timestamp if available
        last_eval_display = 'None'
        if items:
            last_created = items[0].get('created_at')
            try:
                last_eval_display = format_timestamp(last_created)
            except (TypeError, ValueError):
                last_eval_display = str(last_created)

        status_data['evaluations'] = {
            'recent_count': len(items),
            'last_evaluation': last_eval_display
        }

    except _HEALTH_NONCRITICAL_EXCEPTIONS as e:
        logger.warning(f"Could not get evaluation stats: {e}")
        status_data['evaluations'] = {'error': str(e)}

    return status_data


def _get_system_metrics(config: dict[str, Any], component: str = None) -> dict[str, Any]:
    """Get system metrics."""
    metrics_data = {}

    try:
        from tldw_Server_API.app.core.Evaluations.metrics import get_metrics
        metrics = get_metrics()

        if metrics.enabled:
            # Get Prometheus metrics
            metrics_bytes = metrics.get_metrics()
            metrics_data['prometheus_enabled'] = True
            metrics_data['metrics_size'] = format_bytes(len(metrics_bytes))
        else:
            metrics_data['prometheus_enabled'] = False
            metrics_data['message'] = 'Prometheus client not available'

        # Add health metrics
        health_metrics = metrics.get_health_metrics()
        metrics_data.update(health_metrics)

    except _HEALTH_NONCRITICAL_EXCEPTIONS as e:
        logger.warning(f"Could not collect metrics: {e}")
        metrics_data['error'] = str(e)

    # Database metrics
    if not component or component == 'database':
        try:
            from tldw_Server_API.app.core.Evaluations.connection_pool import get_connection_stats
            db_stats = get_connection_stats()

            metrics_data['database'] = {
                'total_connections': db_stats.total_connections,
                'active_connections': db_stats.active_connections,
                'idle_connections': db_stats.idle_connections,
                'created_connections': db_stats.created_connections,
                'closed_connections': db_stats.closed_connections,
                'checkout_count': db_stats.checkout_count,
                'avg_checkout_time': format_duration(db_stats.avg_checkout_time),
                'max_checkout_time': format_duration(db_stats.max_checkout_time),
                'connection_errors': db_stats.connection_errors,
                'pool_exhausted_count': db_stats.pool_exhausted_count
            }

        except _HEALTH_NONCRITICAL_EXCEPTIONS as e:
            logger.warning(f"Could not get database metrics: {e}")
            if 'database' not in metrics_data:
                metrics_data['database'] = {}
            metrics_data['database']['error'] = str(e)

    return metrics_data


def _display_status_table(status_data: dict[str, Any]):
    """Display status data in table format."""
    from rich.table import Table

    from tldw_Server_API.cli.utils.output import console

    # Configuration table
    if 'configuration' in status_data:
        config_table = Table(title="Configuration Status", show_header=True, header_style="bold cyan")
        config_table.add_column("Setting")
        config_table.add_column("Value")

        for key, value in status_data['configuration'].items():
            config_table.add_row(key.replace('_', ' ').title(), str(value))

        console.print(config_table)

    # Database table
    if 'database' in status_data and 'error' not in status_data['database']:
        db_table = Table(title="Database Status", show_header=True, header_style="bold green")
        db_table.add_column("Metric")
        db_table.add_column("Value")

        for key, value in status_data['database'].items():
            db_table.add_row(key.replace('_', ' ').title(), str(value))

        console.print(db_table)

    # Evaluations table
    if 'evaluations' in status_data and 'error' not in status_data['evaluations']:
        eval_table = Table(title="Evaluation Status", show_header=True, header_style="bold magenta")
        eval_table.add_column("Metric")
        eval_table.add_column("Value")

        for key, value in status_data['evaluations'].items():
            eval_table.add_row(key.replace('_', ' ').title(), str(value))

        console.print(eval_table)

    # Show timestamp
    print_info(f"Status checked at: {status_data['timestamp']}")
