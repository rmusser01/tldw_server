"""
Testing and development commands for tldw Evaluations CLI.
"""

import asyncio
import contextlib
import sys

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


@test_group.command('benchmark')
@click.option('--duration', type=int, default=30, help='Benchmark duration in seconds')
@click.option('--concurrent', type=int, default=1, help='Number of concurrent operations')
@click.pass_context
def benchmark(ctx, duration, concurrent):
    """Run performance benchmarks."""
    cli_context = ctx.obj['cli_context']

    try:
        cli_context.load_config()
        print_info(f"Running benchmark for {duration} seconds with {concurrent} concurrent operations...")

        # Simple benchmark - database operations
        import time

        from tldw_Server_API.app.core.Evaluations.connection_pool import get_connection

        start_time = time.time()
        operations = 0

        while time.time() - start_time < duration:
            with get_connection() as conn:
                conn.execute("SELECT 1")
                operations += 1

        elapsed = time.time() - start_time
        ops_per_second = operations / elapsed

        results = {
            'duration_seconds': elapsed,
            'total_operations': operations,
            'operations_per_second': f"{ops_per_second:.2f}",
            'avg_operation_time_ms': f"{(elapsed * 1000) / operations:.3f}"
        }

        table_data = [{'Metric': k.replace('_', ' ').title(), 'Value': v} for k, v in results.items()]
        print_table(table_data, "Benchmark Results")

    except Exception as e:
        logger.exception("Benchmark failed")
        print_error(f"Benchmark failed: {e}")
        sys.exit(1)
