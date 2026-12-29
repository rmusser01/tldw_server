# monitoring.py
# Monitoring and metrics integration for Prompt Studio

import os
import threading
import time
import weakref
from contextlib import contextmanager
from datetime import datetime
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Metrics.metrics_manager import (
    MetricDefinition,
    MetricsRegistry,
    MetricType,
    get_metrics_registry,
)
from tldw_Server_API.app.core.Metrics.traces import start_span

########################################################################################################################
# Prompt Studio Metrics

class PromptStudioMetrics:
    """Metrics collection for Prompt Studio operations."""

    _SENTINEL_METRICS = (
        "prompt_studio_mcts_errors_total",
        "prompt_studio.mcts.errors_total",
    )

    def __init__(self, registry: MetricsRegistry | None = None) -> None:
        """Initialize Prompt Studio metrics."""
        self._explicit_registry: MetricsRegistry | None = registry
        self._registry_lock = threading.RLock()
        self._registered_registry_ref: weakref.ReferenceType[MetricsRegistry] | None = None
        _ = self.metrics_manager

    def _is_registry_registered(self, registry: MetricsRegistry) -> bool:
        if self._registered_registry_ref is None or self._registered_registry_ref() is not registry:
            return False
        metrics = getattr(registry, "metrics", None)
        if isinstance(metrics, dict):
            return any(name in metrics for name in self._SENTINEL_METRICS)
        return True

    def _mark_registered(self, registry: MetricsRegistry) -> None:
        try:
            self._registered_registry_ref = weakref.ref(registry)
        except TypeError:
            self._registered_registry_ref = None

    @property
    def metrics_manager(self) -> MetricsRegistry:
        """Resolve the active registry, re-registering definitions if the global registry resets."""
        registry = self._explicit_registry if self._explicit_registry is not None else get_metrics_registry()
        if not self._is_registry_registered(registry):
            with self._registry_lock:
                if not self._is_registry_registered(registry):
                    self._register_metrics(registry)
        return registry

    @metrics_manager.setter
    def metrics_manager(self, registry: MetricsRegistry) -> None:
        with self._registry_lock:
            self._explicit_registry = registry
            self._registered_registry_ref = None
            self._register_metrics(registry)

    def _register_metrics(self, registry: MetricsRegistry | None = None):
        """Register Prompt Studio specific metrics."""
        target = (
            registry
            if registry is not None
            else (self._explicit_registry if self._explicit_registry is not None else get_metrics_registry())
        )
        with self._registry_lock:
            self._registered_registry_ref = None
            self._register_metrics_unlocked(target)
            self._mark_registered(target)

    def _register_metrics_unlocked(self, target: MetricsRegistry) -> None:
        """Register all Prompt Studio metric definitions on target."""

        # Prompt execution metrics
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.executions.total",
                type=MetricType.COUNTER,
                description="Total number of prompt executions",
                labels=["provider", "model", "status"]
            )
        )

        target.register_metric(
            MetricDefinition(
                name="prompt_studio.executions.duration_seconds",
                type=MetricType.HISTOGRAM,
                description="Prompt execution duration",
                unit="s",
                labels=["provider", "model"],
                buckets=[0.1, 0.5, 1, 2, 5, 10, 30]
            )
        )

        target.register_metric(
            MetricDefinition(
                name="prompt_studio.tokens.used",
                type=MetricType.COUNTER,
                description="Total tokens used",
                labels=["provider", "model", "type"]
            )
        )

        target.register_metric(
            MetricDefinition(
                name="prompt_studio.cost.total",
                type=MetricType.COUNTER,
                description="Total cost in USD",
                unit="usd",
                labels=["provider", "model"]
            )
        )

        # Test and evaluation metrics
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.tests.total",
                type=MetricType.COUNTER,
                description="Total test cases executed",
                labels=["project", "status"]
            )
        )

        target.register_metric(
            MetricDefinition(
                name="prompt_studio.evaluations.score",
                type=MetricType.HISTOGRAM,
                description="Evaluation scores",
                labels=["project", "metric_type"],
                buckets=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
            )
        )

        target.register_metric(
            MetricDefinition(
                name="prompt_studio.evaluations.duration_seconds",
                type=MetricType.HISTOGRAM,
                description="Evaluation duration",
                unit="s",
                labels=["project"],
                buckets=[1, 5, 10, 30, 60, 300, 600]
            )
        )

        # Optimization metrics
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.optimizations.total",
                type=MetricType.COUNTER,
                description="Total optimizations run",
                labels=["strategy", "status"]
            )
        )

        target.register_metric(
            MetricDefinition(
                name="prompt_studio.optimizations.improvement",
                type=MetricType.HISTOGRAM,
                description="Optimization improvement percentage",
                labels=["strategy"],
                buckets=[-50, -25, -10, 0, 10, 25, 50, 100, 200]
            )
        )

        target.register_metric(
            MetricDefinition(
                name="prompt_studio.optimizations.iterations",
                type=MetricType.HISTOGRAM,
                description="Number of optimization iterations",
                labels=["strategy"],
                buckets=[1, 5, 10, 20, 50, 100]
            )
        )

        self._register_job_metrics(target)
        self._register_infra_and_mcts_metrics(target)

    def _register_job_metrics(self, target: MetricsRegistry) -> None:
        """Register Prompt Studio job queue metrics."""
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.jobs.queued",
                type=MetricType.GAUGE,
                description="Number of queued jobs",
                labels=["job_type"],
            )
        )

        target.register_metric(
            MetricDefinition(
                name="prompt_studio.jobs.processing",
                type=MetricType.GAUGE,
                description="Number of processing jobs",
                labels=["job_type"],
            )
        )

        # A worker may be tracking a job while the status route refreshes the DB snapshot.
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.jobs.in_flight",
                type=MetricType.UP_DOWN_COUNTER,
                description="Jobs currently running in this Prompt Studio process",
                labels=["job_type"],
            )
        )

        target.register_metric(
            MetricDefinition(
                name="prompt_studio.jobs.completed",
                type=MetricType.COUNTER,
                description="Total completed jobs",
                labels=["job_type", "status"],
            )
        )

        target.register_metric(
            MetricDefinition(
                name="prompt_studio.jobs.duration_seconds",
                type=MetricType.HISTOGRAM,
                description="Job processing duration",
                unit="s",
                labels=["job_type"],
                buckets=[1, 5, 10, 30, 60, 300, 600, 1800],
            )
        )

        # Additional job metrics
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.jobs.queue_latency_seconds",
                type=MetricType.HISTOGRAM,
                description="Time spent in queue before processing",
                unit="s",
                labels=["job_type"],
                buckets=[0.1, 0.5, 1, 2, 5, 10, 30, 60, 300],
            )
        )

        target.register_metric(
            MetricDefinition(
                name="prompt_studio.jobs.retries_total",
                type=MetricType.COUNTER,
                description="Total job retries",
                labels=["job_type"],
            )
        )

        target.register_metric(
            MetricDefinition(
                name="prompt_studio.jobs.scheduled_total",
                type=MetricType.COUNTER,
                description="Total jobs scheduled",
                labels=["job_type"],
            )
        )

        target.register_metric(
            MetricDefinition(
                name="prompt_studio.jobs.failures_total",
                type=MetricType.COUNTER,
                description="Total job failures",
                labels=["job_type", "reason"],
            )
        )

        target.register_metric(
            MetricDefinition(
                name="prompt_studio.jobs.lease_renewals_total",
                type=MetricType.COUNTER,
                description="Total lease renewals during processing",
                labels=["job_type"],
            )
        )

        target.register_metric(
            MetricDefinition(
                name="prompt_studio.jobs.reclaims_total",
                type=MetricType.COUNTER,
                description="Total jobs reclaimed after lease expiry",
                labels=["job_type"],
            )
        )

        target.register_metric(
            MetricDefinition(
                name="prompt_studio.jobs.stale_processing",
                type=MetricType.GAUGE,
                description="Jobs in processing with missing/expired lease (aggregate)",
            )
        )

        target.register_metric(
            MetricDefinition(
                name="prompt_studio.jobs.backlog",
                type=MetricType.GAUGE,
                description="Backlog = queued - processing",
                labels=["job_type"],
            )
        )

    def _register_infra_and_mcts_metrics(self, target: MetricsRegistry) -> None:
        """Register Prompt Studio idempotency, lock, WebSocket, DB, and MCTS metrics."""
        # Idempotency
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.idempotency.hit_total",
                type=MetricType.COUNTER,
                description="Idempotency key hits",
                labels=["entity_type"]
            )
        )
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.idempotency.miss_total",
                type=MetricType.COUNTER,
                description="Idempotency key misses",
                labels=["entity_type"]
            )
        )

        # Postgres advisory locks
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.pg_advisory.lock_attempts_total",
                type=MetricType.COUNTER,
                description="Advisory lock attempts"
            )
        )
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.pg_advisory.locks_acquired_total",
                type=MetricType.COUNTER,
                description="Advisory locks acquired"
            )
        )
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.pg_advisory.unlocks_total",
                type=MetricType.COUNTER,
                description="Advisory locks released"
            )
        )

        # WebSocket metrics
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.websocket.connections",
                type=MetricType.GAUGE,
                description="Active WebSocket connections"
            )
        )

        target.register_metric(
            MetricDefinition(
                name="prompt_studio.websocket.messages",
                type=MetricType.COUNTER,
                description="WebSocket messages sent",
                labels=["event_type"]
            )
        )

        # Database metrics
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.database.operations",
                type=MetricType.COUNTER,
                description="Database operations",
                labels=["operation", "table"]
            )
        )

        target.register_metric(
            MetricDefinition(
                name="prompt_studio.database.latency_ms",
                type=MetricType.HISTOGRAM,
                description="Database operation latency",
                unit="ms",
                labels=["operation"],
                buckets=[1, 5, 10, 25, 50, 100, 250, 500, 1000]
            )
        )

        # MCTS metrics
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.mcts.sims_total",
                type=MetricType.COUNTER,
                description="Total MCTS simulations run",
                labels=["strategy"]
            )
        )
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.mcts.tree_nodes",
                type=MetricType.HISTOGRAM,
                description="Total nodes created during MCTS",
                labels=["strategy"],
                buckets=[1, 2, 5, 10, 20, 50, 100, 200, 500]
            )
        )
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.mcts.avg_branching",
                type=MetricType.HISTOGRAM,
                description="Average branching factor per expanded node",
                labels=["strategy"],
                buckets=[0.5, 1, 1.5, 2, 3, 4, 5]
            )
        )
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.mcts.best_reward",
                type=MetricType.HISTOGRAM,
                description="Best reward/score achieved in an MCTS run",
                labels=["strategy"],
                buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
            )
        )
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.mcts.tokens_spent",
                type=MetricType.COUNTER,
                description="Total tokens spent during MCTS runs",
                labels=["strategy"]
            )
        )
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.mcts.duration_ms",
                type=MetricType.HISTOGRAM,
                description="MCTS run duration in milliseconds",
                unit="ms",
                labels=["strategy"],
                buckets=[100, 250, 500, 1000, 2000, 5000, 10000, 30000]
            )
        )
        # Error counters (prunes, scorer failures, evaluator timeouts)
        target.register_metric(
            MetricDefinition(
                name="prompt_studio.mcts.errors_total",
                type=MetricType.COUNTER,
                description="MCTS error/prune counters",
                labels=["strategy", "error"]
            )
        )

    ####################################################################################################################
    # Context Managers for Tracking

    @contextmanager
    def track_prompt_execution(self, provider: str, model: str):
        """
        Track prompt execution metrics.

        Args:
            provider: LLM provider
            model: Model name
        """
        start_time = time.time()
        labels = {"provider": provider, "model": model}
        registry = self.metrics_manager

        try:
            yield
            # Success
            registry.increment(
                "prompt_studio.executions.total",
                labels={**labels, "status": "success"}
            )
        except Exception:
            # Failure
            registry.increment(
                "prompt_studio.executions.total",
                labels={**labels, "status": "error"}
            )
            raise
        finally:
            # Record duration
            duration = time.time() - start_time
            registry.observe(
                "prompt_studio.executions.duration_seconds",
                duration,
                labels=labels
            )

    @contextmanager
    def track_evaluation(self, project_id: str):
        """
        Track evaluation metrics.

        Args:
            project_id: Project identifier
        """
        start_time = time.time()
        registry = self.metrics_manager

        try:
            yield
        finally:
            duration = time.time() - start_time
            registry.observe(
                "prompt_studio.evaluations.duration_seconds",
                duration,
                labels={"project": str(project_id)}
            )

    @contextmanager
    def track_optimization(self, strategy: str):
        """
        Track optimization metrics.

        Args:
            strategy: Optimization strategy
        """
        time.time()
        registry = self.metrics_manager

        try:
            yield
            registry.increment(
                "prompt_studio.optimizations.total",
                labels={"strategy": strategy, "status": "success"}
            )
        except Exception:
            registry.increment(
                "prompt_studio.optimizations.total",
                labels={"strategy": strategy, "status": "failed"}
            )
            raise

    @contextmanager
    def track_job_processing(self, job_type: str):
        """
        Track job processing metrics.

        Args:
            job_type: Type of job
        """
        start_time = time.time()
        registry = self.metrics_manager

        # Increment processing gauge
        registry.increment("prompt_studio.jobs.in_flight", labels={"job_type": job_type})

        try:
            yield
            # Success
            registry.increment(
                "prompt_studio.jobs.completed", labels={"job_type": job_type, "status": "success"}
            )
        except Exception:
            # Failure
            registry.increment(
                "prompt_studio.jobs.completed", labels={"job_type": job_type, "status": "failed"}
            )
            raise
        finally:
            # Decrement processing gauge
            registry.increment("prompt_studio.jobs.in_flight", value=-1, labels={"job_type": job_type})

            # Record duration
            duration = time.time() - start_time
            registry.observe("prompt_studio.jobs.duration_seconds", duration, labels={"job_type": job_type})

    ####################################################################################################################
    # Metric Recording Methods

    def record_token_usage(self, provider: str, model: str,
                          input_tokens: int, output_tokens: int):
        """Record token usage."""
        self.metrics_manager.increment(
            "prompt_studio.tokens.used",
            value=input_tokens,
            labels={"provider": provider, "model": model, "type": "input"}
        )

        self.metrics_manager.increment(
            "prompt_studio.tokens.used",
            value=output_tokens,
            labels={"provider": provider, "model": model, "type": "output"}
        )

    def record_cost(self, provider: str, model: str, cost: float):
        """Record cost in USD."""
        self.metrics_manager.increment(
            "prompt_studio.cost.total",
            value=cost,
            labels={"provider": provider, "model": model}
        )

    def record_test_execution(self, project_id: str, success: bool):
        """Record test case execution."""
        status = "success" if success else "failed"
        self.metrics_manager.increment(
            "prompt_studio.tests.total",
            labels={"project": str(project_id), "status": status}
        )

    def record_evaluation_score(self, project_id: str, metric_type: str, score: float):
        """Record evaluation score."""
        self.metrics_manager.observe(
            "prompt_studio.evaluations.score",
            score,
            labels={"project": str(project_id), "metric_type": metric_type}
        )

    def record_optimization_improvement(self, strategy: str, improvement: float,
                                       iterations: int):
        """Record optimization improvement."""
        self.metrics_manager.observe(
            "prompt_studio.optimizations.improvement",
            improvement * 100,  # Convert to percentage
            labels={"strategy": strategy}
        )

        self.metrics_manager.observe(
            "prompt_studio.optimizations.iterations",
            iterations,
            labels={"strategy": strategy}
        )

    def update_job_queue_size(self, job_type: str, queued_count: int):
        """Update job queue size."""
        self.metrics_manager.set_gauge("prompt_studio.jobs.queued", queued_count, labels={"job_type": job_type})

    def update_websocket_connections(self, count: int):
        """Update WebSocket connection count."""
        self.metrics_manager.set_gauge(
            "prompt_studio.websocket.connections",
            count
        )

    def record_websocket_message(self, event_type: str):
        """Record WebSocket message sent."""
        self.metrics_manager.increment(
            "prompt_studio.websocket.messages",
            labels={"event_type": event_type}
        )

    def record_database_operation(self, operation: str, table: str, latency_ms: float):
        """Record database operation."""
        self.metrics_manager.increment(
            "prompt_studio.database.operations",
            labels={"operation": operation, "table": table}
        )

        self.metrics_manager.observe(
            "prompt_studio.database.latency_ms",
            latency_ms,
            labels={"operation": operation}
        )

    def record_mcts_summary(
        self,
        *,
        sims_total: int,
        tree_nodes: int,
        avg_branching: float,
        best_reward: float,
        tokens_spent: int,
        duration_ms: float,
        strategy: str = "mcts",
    ) -> None:
        """Record a summary of an MCTS optimization run."""
        s = {"strategy": strategy}
        try:
            self.metrics_manager.increment("prompt_studio.mcts.sims_total", value=int(sims_total), labels=s)
            self.metrics_manager.observe("prompt_studio.mcts.tree_nodes", int(tree_nodes), labels=s)
            self.metrics_manager.observe("prompt_studio.mcts.avg_branching", float(avg_branching), labels=s)
            self.metrics_manager.observe("prompt_studio.mcts.best_reward", float(best_reward), labels=s)
            self.metrics_manager.increment("prompt_studio.mcts.tokens_spent", value=int(tokens_spent), labels=s)
            self.metrics_manager.observe("prompt_studio.mcts.duration_ms", float(duration_ms), labels=s)
        except Exception as e:
            logger.debug(f"Failed to record MCTS metrics: {e}")

    def record_mcts_error(self, *, error: str, count: int = 1, strategy: str = "mcts") -> None:
        """Record an MCTS error/prune occurrence.

        Args:
            error: One of prune_low_quality, prune_dedup, scorer_failure, evaluator_timeout
            count: Increment amount
            strategy: Strategy label (default 'mcts')
        """
        try:
            self.metrics_manager.increment(
                "prompt_studio.mcts.errors_total",
                value=int(count),
                labels={"strategy": strategy, "error": str(error)},
            )
        except Exception as e:
            logger.debug(f"Failed to record MCTS error metric: {e}")

########################################################################################################################
# Monitoring Decorators

def monitor_prompt_execution(provider: str, model: str):
    """
    Decorator to monitor prompt execution.

    Args:
        provider: LLM provider
        model: Model name
    """
    def decorator(func):
        async def async_wrapper(*args, **kwargs):
            metrics = prompt_studio_metrics
            with metrics.track_prompt_execution(provider, model):
                with start_span(f"prompt_execution_{provider}_{model}"):
                    result = await func(*args, **kwargs)

                    # Extract metrics from result if available
                    if isinstance(result, dict):
                        if "tokens_used" in result:
                            metrics.record_token_usage(
                                provider, model,
                                result.get("input_tokens", 0),
                                result.get("output_tokens", result["tokens_used"])
                            )
                        if "cost_estimate" in result:
                            metrics.record_cost(provider, model, result["cost_estimate"])

                    return result

        def sync_wrapper(*args, **kwargs):
            metrics = prompt_studio_metrics
            with metrics.track_prompt_execution(provider, model):
                with start_span(f"prompt_execution_{provider}_{model}"):
                    result = func(*args, **kwargs)

                    # Extract metrics from result if available
                    if isinstance(result, dict):
                        if "tokens_used" in result:
                            metrics.record_token_usage(
                                provider, model,
                                result.get("input_tokens", 0),
                                result.get("output_tokens", result["tokens_used"])
                            )
                        if "cost_estimate" in result:
                            metrics.record_cost(provider, model, result["cost_estimate"])

                    return result

        # Return appropriate wrapper based on function type
        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper

    return decorator

def monitor_optimization(strategy: str):
    """
    Decorator to monitor optimization operations.

    Args:
        strategy: Optimization strategy name
    """
    def decorator(func):
        async def async_wrapper(*args, **kwargs):
            metrics = prompt_studio_metrics
            with metrics.track_optimization(strategy), start_span(f"optimization_{strategy}"):
                result = await func(*args, **kwargs)

                # Record improvement if available
                if isinstance(result, dict) and "improvement" in result and "iterations" in result:
                    metrics.record_optimization_improvement(
                        strategy,
                        result["improvement"],
                        result["iterations"]
                    )

                return result

        def sync_wrapper(*args, **kwargs):
            metrics = prompt_studio_metrics
            with metrics.track_optimization(strategy), start_span(f"optimization_{strategy}"):
                result = func(*args, **kwargs)

                # Record improvement if available
                if isinstance(result, dict) and "improvement" in result and "iterations" in result:
                    metrics.record_optimization_improvement(
                        strategy,
                        result["improvement"],
                        result["iterations"]
                    )

                return result

        # Return appropriate wrapper based on function type
        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return sync_wrapper

    return decorator

########################################################################################################################
# Health Check and Status

class PromptStudioHealthCheck:
    """Health check for Prompt Studio components."""

    def __init__(self, db, job_manager=None, websocket_manager=None):
        """
        Initialize health check.

        Args:
            db: Database instance
            job_manager: Optional job manager
            websocket_manager: Optional WebSocket manager
        """
        self.db = db
        self.job_manager = job_manager
        self.websocket_manager = websocket_manager
        self.metrics = prompt_studio_metrics

    def check_health(self) -> dict[str, Any]:
        """
        Check health of Prompt Studio components.

        Returns:
            Health status dictionary
        """
        health = {
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "components": {}
        }

        # Check database
        try:
            conn = self.db.get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM prompt_studio_projects")
            project_count = cursor.fetchone()[0]

            health["components"]["database"] = {
                "status": "healthy",
                "projects": project_count
            }
        except Exception as e:
            health["components"]["database"] = {
                "status": "unhealthy",
                "error": str(e)
            }
            health["status"] = "degraded"

        # Check job queue (core Jobs)
        job_manager = self.job_manager
        if job_manager is None:
            try:
                from tldw_Server_API.app.core.Jobs.manager import JobManager
                db_url = (os.getenv("JOBS_DB_URL") or "").strip()
                backend = "postgres" if db_url.startswith("postgres") else None
                job_manager = JobManager(backend=backend, db_url=db_url) if db_url else JobManager()
            except Exception:
                job_manager = None

        if job_manager is not None:
            try:
                domain = "prompt_studio"
                queue = (os.getenv("PROMPT_STUDIO_JOBS_QUEUE") or "default").strip() or "default"
                by_status = job_manager.summarize_by_status(domain=domain)
                queue_stats = job_manager.get_queue_stats(domain=domain, queue=queue)

                health["components"]["job_queue"] = {
                    "status": "healthy",
                    "queued": int(by_status.get("queued", 0) or 0),
                    "processing": int(by_status.get("processing", 0) or 0),
                }

                # Update metrics with per-type queue counts (queued + scheduled)
                for entry in queue_stats:
                    job_type = str(entry.get("job_type") or "")
                    if not job_type:
                        continue
                    queued_ready = int(entry.get("queued", 0) or 0)
                    scheduled = int(entry.get("scheduled", 0) or 0)
                    self.metrics.update_job_queue_size(job_type, queued_ready + scheduled)

            except Exception as e:
                health["components"]["job_queue"] = {
                    "status": "unhealthy",
                    "error": str(e)
                }
                health["status"] = "degraded"

        # Check WebSocket connections
        if self.websocket_manager:
            try:
                connection_count = self.websocket_manager.get_connection_count()
                health["components"]["websocket"] = {
                    "status": "healthy",
                    "connections": connection_count
                }

                # Update metrics
                self.metrics.update_websocket_connections(connection_count)

            except Exception as e:
                health["components"]["websocket"] = {
                    "status": "unhealthy",
                    "error": str(e)
                }

        return health

    def get_metrics_summary(self) -> dict[str, Any]:
        """
        Get summary of current metrics.

        Returns:
            Metrics summary
        """
        names = (
            "prompt_studio.executions.total",
            "prompt_studio.tokens.used",
            "prompt_studio.cost.total",
            "prompt_studio.tests.total",
            "prompt_studio.evaluations.score",
            "prompt_studio.optimizations.total",
            "prompt_studio.jobs.queued",
            "prompt_studio.jobs.processing",
            "prompt_studio.websocket.connections",
        )
        registry = self.metrics.metrics_manager
        summary = {name: registry.get_metric_stats(name) for name in names}
        summary["prompt_studio.jobs.in_flight"] = registry.get_cumulative_counter_totals_by_label(
            "prompt_studio.jobs.in_flight", "job_type"
        )
        summary["prompt_studio.mcts.sims_total"] = registry.get_cumulative_counter_totals_by_label(
            "prompt_studio.mcts.sims_total", "strategy"
        )
        return summary

# Global metrics instance (singleton)
# NOTE: This is created at module import time. Thread safety depends on the
# underlying MetricsRegistry implementation. In multi-worker deployments (e.g.,
# gunicorn with multiple workers), each worker will have its own instance.
# For cross-worker aggregation, use an external metrics collector like Prometheus.
prompt_studio_metrics = PromptStudioMetrics()
