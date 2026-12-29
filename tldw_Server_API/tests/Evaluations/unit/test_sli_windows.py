"""Prometheus SLI samples for evaluation requests completed within a minute."""

import pytest

from tldw_Server_API.app.core.Evaluations import metrics_advanced

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(not metrics_advanced.PROMETHEUS_AVAILABLE, reason="Prometheus client unavailable"),
]


class Clock:
    now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def metrics(clock: Clock) -> metrics_advanced.AdvancedEvaluationMetrics:
    return metrics_advanced.AdvancedEvaluationMetrics(use_separate_registry=True, clock=clock)


def record(metrics: metrics_advanced.AdvancedEvaluationMetrics, successes: int, failures: int = 0) -> None:
    for _ in range(successes):
        with metrics.track_sli_request("/evaluations/geval"):
            pass
    for _ in range(failures):
        with pytest.raises(RuntimeError), metrics.track_sli_request("/evaluations/geval"):
            raise RuntimeError("evaluation failed")


def assert_samples(metrics: metrics_advanced.AdvancedEvaluationMetrics, *, error_rate: float, budget: float) -> None:
    sample = metrics.registry.get_sample_value
    assert sample("evaluation_error_rate_sli", {"time_window": "1m"}) == pytest.approx(error_rate)
    assert sample("evaluation_error_budget_remaining_percentage", {"slo_type": "availability"}) == pytest.approx(budget)


@pytest.mark.parametrize(
    ("successes", "failures", "rate", "budget"),
    [(0, 0, 0, 100), (1000, 0, 0, 100), (999, 1, 0.001, 0), (1999, 1, 0.0005, 50), (1, 1, 0.5, 0)],
)
def test_availability_budget_uses_observed_counts(metrics, successes, failures, rate, budget):
    record(metrics, successes, failures)
    metrics._calculate_slos()
    assert_samples(metrics, error_rate=rate, budget=budget)


def test_expiry_during_idle_scrapes(metrics, clock: Clock):
    record(metrics, 0, 1)
    clock.now += 30
    record(metrics, 2, 1)
    clock.now += 29
    assert_samples(metrics, error_rate=0.5, budget=0)
    clock.now += 1
    assert_samples(metrics, error_rate=1 / 3, budget=0)
    clock.now += 30
    assert_samples(metrics, error_rate=0, budget=100)
    sample = metrics.registry.get_sample_value
    assert sample("evaluation_slo_compliance", {"slo_type": "availability", "target": "0.999"}) == 100
    assert sample("evaluation_slo_compliance", {"slo_type": "error_rate", "target": "0.001"}) == 100


def test_live_requests_survive_previous_reset_threshold(metrics):
    record(metrics, 10000, 1)
    metrics._calculate_slos()
    record(metrics, 999)
    metrics._calculate_slos()
    assert_samples(metrics, error_rate=1 / 11000, budget=100 * 10 / 11)


def test_window_tracks_completion_time(metrics, clock: Clock):
    with pytest.raises(RuntimeError), metrics.track_sli_request("/evaluations/geval"):
        clock.now += 80
        raise RuntimeError("delayed failure")
    clock.now += 59
    assert_samples(metrics, error_rate=1, budget=0)
    clock.now += 1
    assert_samples(metrics, error_rate=0, budget=100)


def test_multiple_minutes_without_scraping(metrics, clock: Clock) -> None:
    for _ in range(120):
        record(metrics, 0, 1)
        clock.now += 1
    for _ in range(59):
        record(metrics, 1)
        clock.now += 1
    assert len(metrics._sli_seconds) <= 60
    assert_samples(metrics, error_rate=0, budget=100)
