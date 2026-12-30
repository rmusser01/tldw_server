"""
Testing and development commands for tldw Evaluations CLI.
"""

import asyncio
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
from tldw_Server_API.cli.utils.probes import bounded, probe_timeout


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


@test_group.command("providers")
@click.option("--provider", help="Test one deployed LLM provider")
@click.option("--all", "test_all", is_flag=True, help="Test the standard provider set")
@click.pass_context
def test_providers(ctx, provider, test_all):
    """Make a minimal provider validation call. Configured providers may charge for it."""
    if provider and test_all:
        raise click.UsageError("Choose either --provider or --all")
    cli_context = ctx.obj["cli_context"]
    cli_context.load_config()
    timeout = probe_timeout(cli_context.config)
    selected = ["openai", "anthropic", "google", "cohere", "groq"] if test_all else [provider or "openai"]
    print_info("Testing selected LLM providers...")
    try:
        # Keep shared provider and database resources on one loop. Allow per-provider
        # cleanup overhead so cooperative timeouts produce table rows instead of aborting --all.
        outer_budget = (timeout + 0.5) * len(selected) + 1.0
        results = bounded(lambda: asyncio.run(_probe_providers(selected, timeout)), outer_budget)
    except TimeoutError:
        raise click.ClickException("Provider checks timed out") from None
    print_table(results, "Provider Test Results")
    statuses = {row["Status"] for row in results}
    if "OK" not in statuses or statuses - {"OK", "UNCONFIGURED"}:
        ctx.exit(1)


async def _probe_providers(selected: list[str], timeout: float) -> list[dict[str, str]]:
    """Use the deployed provider service, including its override and model checks."""
    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.schemas.admin_schemas import LLMProviderTestRequest
    from tldw_Server_API.app.services import admin_llm_providers_service

    results = []
    for name in selected:
        try:
            response = await asyncio.wait_for(
                admin_llm_providers_service.test_provider(
                    LLMProviderTestRequest(provider=name), timeout_seconds=timeout
                ),
                timeout=timeout + 0.25,
            )
            status = "OK" if response.status == "valid" else "FAILED"
        except (asyncio.TimeoutError, TimeoutError):
            status = "TIMEOUT"
        except HTTPException as exc:
            if exc.status_code == 400 and exc.detail == "Provider credentials are not configured":
                status = "UNCONFIGURED"
            elif exc.status_code == 504:
                status = "TIMEOUT"
            else:
                status = "FAILED"
        except Exception as exc:  # noqa: BLE001 - isolate failed providers and withhold private details
            logger.warning("Provider probe failed ({})", type(exc).__name__)
            status = "FAILED"
        results.append({"Provider": name, "Status": status})
    return results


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
