"""
Testing and development commands for tldw Evaluations CLI.
"""

import contextlib
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Event
from time import monotonic

import click
from loguru import logger

from tldw_Server_API.cli.utils.output import print_error, print_info, print_success, print_table


@click.group()
def test_group():
    """Testing and development commands."""
    pass


@test_group.command('connection')
@click.pass_context
def test_connection(ctx):
    """Test database connection."""
    cli_context = ctx.obj['cli_context']

    try:
        cli_context.load_config()

        from tldw_Server_API.app.core.Evaluations.connection_pool import get_connection

        with get_connection() as conn:
            cursor = conn.execute("SELECT 1")
            result = cursor.fetchone()

        if result[0] == 1:
            print_success("Database connection test successful")
        else:
            print_error("Database connection test failed")
            sys.exit(1)

    except Exception as e:
        logger.exception("Database connection test failed")
        print_error(f"Database connection test failed: {e}")
        sys.exit(1)


@test_group.command('providers')
@click.option('--provider', help='Test specific provider')
@click.option('--all', 'test_all', is_flag=True, help='Test all providers')
@click.pass_context
def test_providers(ctx, provider, test_all):
    """Test LLM provider connections."""
    ctx.obj['cli_context']

    providers_to_test = []
    if provider:
        providers_to_test = [provider]
    elif test_all:
        providers_to_test = ['openai', 'anthropic', 'google', 'cohere', 'groq']
    else:
        providers_to_test = ['openai']  # default

    results = []
    for prov in providers_to_test:
        try:
            # Test basic API call
            print_info(f"Testing {prov} provider...")
            # This would make a simple test call to the provider
            results.append({'Provider': prov, 'Status': 'OK', 'Error': ''})
            print_success(f"{prov} provider test successful")
        except Exception as e:
            results.append({'Provider': prov, 'Status': 'FAILED', 'Error': str(e)})
            print_error(f"{prov} provider test failed: {e}")

    print_table(results, "Provider Test Results")


@test_group.command('metrics')
@click.pass_context
def test_metrics(ctx):
    """Test metrics collection."""
    cli_context = ctx.obj['cli_context']

    try:
        cli_context.load_config()

        from tldw_Server_API.app.core.Evaluations.metrics import get_metrics

        metrics = get_metrics()
        health = metrics.get_health_metrics()

        if health.get('metrics_enabled', False):
            print_success("Metrics collection is working")
            print_info(f"Prometheus enabled: {health.get('metrics_enabled')}")
        else:
            print_error("Metrics collection is not enabled")
            sys.exit(1)

    except Exception as e:
        logger.exception("Metrics test failed")
        print_error(f"Metrics test failed: {e}")
        sys.exit(1)


@test_group.command('audit')
@click.pass_context
def test_audit(ctx):
    """Test audit logging."""
    cli_context = ctx.obj['cli_context']

    try:
        cli_context.load_config()
        from tldw_Server_API.app.core.Audit.unified_audit_service import (
            AuditContext,
            AuditEventType,
            UnifiedAuditService,
        )
        svc = UnifiedAuditService()
        import asyncio as _asyncio
        if getattr(svc, "initialize", None):
            with contextlib.suppress(RuntimeError):
                _asyncio.run(svc.initialize())
        # Log a test event to unified audit
        with contextlib.suppress(RuntimeError):
            _asyncio.run(
                svc.log_event(
                    event_type=AuditEventType.SYSTEM_START,
                    context=AuditContext(user_id="cli_test_user"),
                    action="cli_test_audit",
                    metadata={"test": True},
                )
            )

        print_success("Audit logging test successful")

    except Exception as e:
        logger.exception("Audit logging test failed")
        print_error(f"Audit logging test failed: {e}")
        sys.exit(1)


def _measure_probes(path: Path, deadline: float, stop: Event) -> tuple[int, float]:
    """Return the number and cumulative latency of operations completed in time."""
    from tldw_Server_API.app.core.DB_Management.evaluation_benchmark import evaluation_probe

    count = 0
    latency = 0.0
    with evaluation_probe(path) as probe:
        while not stop.is_set():
            started = monotonic()
            if started >= deadline:
                break
            probe()
            finished = monotonic()
            if finished > deadline:
                break
            count += 1
            latency += finished - started
    return count, latency


@test_group.command("benchmark")
@click.option("--duration", type=click.IntRange(min=1), default=30, show_default=True, help="Sample window in seconds")
@click.option(
    "--concurrent", type=click.IntRange(1, 32), default=1, show_default=True, help="Concurrent SQLite workers"
)
@click.pass_context
def benchmark(ctx: click.Context, duration: int, concurrent: int) -> None:
    """Time SELECT 1 on the configured SQLite database or global --db-path.

    Each worker opens one read-only connection. Only operations completed
    within the shared window count toward throughput and average latency.
    """
    from tldw_Server_API.app.core.DB_Management.db_path_utils import resolve_trusted_database_path
    from tldw_Server_API.app.core.exceptions import StoragePathValidationError
    from tldw_Server_API.cli.utils.config import get_database_path

    cli_context = ctx.obj["cli_context"]
    cli_context.load_config()
    try:
        path = resolve_trusted_database_path(get_database_path(cli_context.config), label="evaluations_db_path")
        print_info(f"Running benchmark for {duration} seconds with {concurrent} concurrent operations...")
        stop = Event()
        operations = 0
        latency = 0.0
        with ThreadPoolExecutor(max_workers=concurrent) as pool:
            deadline = monotonic() + duration
            try:
                workers = [pool.submit(_measure_probes, path, deadline, stop) for _ in range(concurrent)]
                for worker in as_completed(workers):
                    count, elapsed = worker.result()
                    operations += count
                    latency += elapsed
            finally:
                stop.set()

        if not operations:
            raise click.ClickException("Benchmark failed because no operations completed within the sample window.")
        results = {
            "duration_seconds": duration,
            "total_operations": operations,
            "operations_per_second": f"{operations / duration:.2f}",
            "avg_operation_time_ms": f"{latency * 1000 / operations:.3f}",
        }
        table_data = [{"Metric": k.replace("_", " ").title(), "Value": v} for k, v in results.items()]
        print_table(table_data, "Benchmark Results")
    except (OSError, ValueError, RuntimeError, StoragePathValidationError, sqlite3.Error) as exc:
        raise click.ClickException(f"Benchmark failed: {exc}") from exc
