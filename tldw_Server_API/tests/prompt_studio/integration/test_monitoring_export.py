"""Prompt Studio metrics must reach the same scrape as the Jobs service."""

import asyncio

import pytest

from tldw_Server_API.app.api.v1.endpoints import metrics
from tldw_Server_API.app.core.Jobs import metrics as jobs_metrics
from tldw_Server_API.app.core.Metrics import metrics_manager
from tldw_Server_API.app.core.Metrics.metrics_manager import MetricsRegistry
from tldw_Server_API.app.core.Prompt_Management.prompt_studio import monitoring

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def isolated_metrics_registry(monkeypatch: pytest.MonkeyPatch) -> MetricsRegistry:
    """Isolate each test from the process-global MetricsRegistry singleton."""
    fresh = MetricsRegistry()
    monkeypatch.setattr(metrics_manager, "_metrics_registry", fresh)
    monkeypatch.setattr(metrics_manager, "get_metrics_registry", lambda: fresh)
    monkeypatch.setattr(monitoring, "get_metrics_registry", lambda: fresh)
    return fresh


def _prometheus_sample_map(scrape: str) -> dict[str, float]:
    samples: dict[str, float] = {}
    for line in scrape.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) == 2:
            try:
                samples[parts[0]] = float(parts[1])
            except ValueError:
                continue
    return samples


@pytest.mark.asyncio
async def test_decorators_and_mcts_share_the_application_scrape(
    monkeypatch: pytest.MonkeyPatch,
    isolated_metrics_registry: MetricsRegistry,
) -> None:
    """Calling decorators repeatedly must not recreate any Studio instruments."""
    registry = isolated_metrics_registry
    assert monitoring.prompt_studio_metrics.metrics_manager is registry  # nosec B101 - pytest assertion
    registrations: list[str] = []
    register = MetricsRegistry.register_metric

    def count_registration(self, definition, *args, **kwargs):
        if definition.name.startswith("prompt_studio."):
            registrations.append(definition.name)
        return register(self, definition, *args, **kwargs)

    monkeypatch.setattr(MetricsRegistry, "register_metric", count_registration)

    @monitoring.monitor_prompt_execution("fixture", "offline")
    def run() -> None:
        pass

    @monitoring.monitor_optimization("test-strategy")
    async def optimize() -> None:
        pass

    run()
    run()
    await optimize()
    monitoring.prompt_studio_metrics.record_mcts_summary(
        sims_total=7,
        tree_nodes=3,
        avg_branching=1,
        best_reward=0.5,
        tokens_spent=4,
        duration_ms=23,
        strategy="test-strategy",
    )
    assert not registrations  # nosec B101
    summary = monitoring.PromptStudioHealthCheck(None).get_metrics_summary()
    assert summary["prompt_studio.mcts.sims_total"]["test-strategy"] == 7  # nosec B101
    response = await metrics.get_prometheus_metrics()
    samples = _prometheus_sample_map(bytes(response.body).decode())
    assert samples['prompt_studio_executions_total{model="offline",provider="fixture",status="success"}'] == 2.0  # nosec B101 - pytest assertion
    assert samples['prompt_studio_optimizations_total{status="success",strategy="test-strategy"}'] == 1.0  # nosec B101 - pytest assertion
    assert samples['prompt_studio_mcts_sims_total{strategy="test-strategy"}'] == 7.0  # nosec B101 - pytest assertion


def test_jobs_and_studio_can_publish_at_the_same_time(isolated_metrics_registry: MetricsRegistry) -> None:
    """The general Jobs service retains its own queue and domain labels."""
    jobs_metrics.ensure_jobs_metrics_registered()
    jobs_metrics.set_queue_gauges("fixture", "default", "generate", queued=9, processing=1)
    studio = monitoring.prompt_studio_metrics
    studio.update_job_queue_size("generate", 3)
    registry = isolated_metrics_registry
    samples = _prometheus_sample_map(registry.export_prometheus_format())
    assert samples['prompt_studio_jobs_queued{job_type="generate"}'] == 3.0  # nosec B101 - pytest assertion
    assert (
        registry.get_metric_stats("jobs.queued", {"domain": "fixture", "queue": "default"})["latest"] == 9
    )  # nosec B101
    health = monitoring.PromptStudioHealthCheck(None)
    summary = health.get_metrics_summary()
    assert summary["prompt_studio.jobs.queued"]["latest"] == 3  # nosec B101
    assert "jobs.queued" not in summary  # nosec B101


@pytest.mark.parametrize("error", [RuntimeError("original"), asyncio.CancelledError()])
def test_tracking_preserves_failures_and_releases_in_flight_jobs(error: BaseException) -> None:
    """An inner failure releases only the inner job."""
    studio = monitoring.prompt_studio_metrics
    registry = studio.metrics_manager

    def active() -> float:
        return registry.get_cumulative_counter("prompt_studio.jobs.in_flight", {"job_type": "nested"})

    with studio.track_job_processing("nested"):
        with pytest.raises(type(error)) as caught, studio.track_job_processing("nested"):
            assert active() == 2  # nosec B101
            summary = monitoring.PromptStudioHealthCheck(None).get_metrics_summary()
            assert summary["prompt_studio.jobs.in_flight"]["nested"] == 2  # nosec B101
            raise error
        assert caught.value is error  # nosec B101
        assert active() == 1  # nosec B101
    assert active() == 0  # nosec B101
