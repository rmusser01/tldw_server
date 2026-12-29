"""Verify current gauges and declared histogram buckets across local and SDK exports."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from tldw_Server_API.app.core.Metrics import metrics_manager as mm
from tldw_Server_API.app.core.Metrics import telemetry

pytestmark = pytest.mark.unit


@pytest.fixture(params=["owned", "external"])
def sdk_registry(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[mm.MetricsRegistry, Any]]:
    """Exercise both provider paths without replacing process-wide SDK globals."""
    sdk = pytest.importorskip("opentelemetry.sdk.metrics")
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.resources import Resource

    monkeypatch.setenv("OTEL_SDK_DISABLED", "false")
    monkeypatch.setenv("ENABLE_METRICS", "true")
    monkeypatch.setenv("METRICS_RING_BUFFER_MAXLEN_OR_UNBOUNDED", "2")
    monkeypatch.setenv("METRICS_CUMULATIVE_SERIES_MAX_PER_METRIC", "2")
    reader = InMemoryMetricReader()
    external = sdk.MeterProvider(metric_readers=[reader]) if request.param == "external" else None
    monkeypatch.setattr(telemetry, "_get_global_meter_provider", lambda: external)
    monkeypatch.setattr(telemetry.TelemetryManager, "_initialize", lambda manager: None)
    config = telemetry.TelemetryConfig()
    config.metrics_exporters = ["in_memory"]
    manager = telemetry.TelemetryManager(config)
    monkeypatch.setattr(manager, "_create_metric_reader", lambda name: reader)
    manager._initialize_metrics(Resource.create({}))
    monkeypatch.setattr(mm, "get_telemetry_manager", lambda: manager)
    try:
        if external is not None:
            assert manager.meter_provider is external
        yield mm.MetricsRegistry(), reader
    finally:
        manager.meter_provider.shutdown()


def _exported(reader: Any, name: str) -> list[Any]:
    """Collect just the named data from the reader."""
    data = reader.get_metrics_data()
    if data is None:
        return []
    return [
        metric
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        if metric.name == name
    ]


def test_quiet_gauge_survives_history_rotation_and_series_limit(sdk_registry: tuple) -> None:
    registry, reader = sdk_registry
    name = "latest_export_test"
    registry.register_metric(mm.MetricDefinition(name, mm.MetricType.GAUGE, "latest", labels=["tenant"]))
    for tenant, value in [("quiet", 11), ("busy", 21), ("busy", 22), ("overflow", 33)]:
        registry.set_gauge(name, value, labels={"tenant": tenant})
    assert registry.get_metric_stats(name, {"tenant": "quiet"}) == {}
    assert registry.get_metric_stats(name, {"tenant": "busy"})["count"] == 2
    local = registry.export_prometheus_format()
    assert 'latest_export_test{tenant="quiet"} 11' in local
    assert 'latest_export_test{tenant="busy"} 22' in local
    assert 'tenant="overflow"' not in local
    (metric,) = _exported(reader, name)
    assert {p.attributes["tenant"]: p.value for p in metric.data.data_points} == {"quiet": 11, "busy": 22}
    registry.reset()
    assert registry.get_metric_stats(name) == {}
    assert name not in registry.export_prometheus_format()
    assert not _exported(reader, name)


def test_histogram_boundaries_apply_before_first_observation(sdk_registry: tuple) -> None:
    registry, reader = sdk_registry
    name = "export_size_chars"
    registry.register_metric(mm.MetricDefinition(name, mm.MetricType.HISTOGRAM, "sizes", unit="chars", buckets=[3, 7]))
    for size in (2, 3, 4, 7, 8):
        registry.observe(name, size)
    registry.observe("http_request_duration_seconds", 0.01, labels={"method": "GET", "endpoint": "/"})
    local = registry.export_prometheus_format()
    assert 'export_size_chars_bucket{le="3"} 2' in local
    assert 'export_size_chars_bucket{le="7"} 4' in local
    (metric,) = _exported(reader, name)
    assert metric.unit == "chars"
    (point,) = metric.data.data_points
    assert tuple(point.explicit_bounds) == (3, 7)
    assert tuple(point.bucket_counts) == (2, 2, 1)
    (http,) = _exported(reader, "http_request_duration_seconds")
    assert http.unit == "s"
    assert list(http.data.data_points[0].explicit_bounds) == registry.metrics[http.name].buckets


def test_disabled_sdk_keeps_local_histogram(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    manager = telemetry.TelemetryManager()
    monkeypatch.setattr(mm, "get_telemetry_manager", lambda: manager)
    registry = mm.MetricsRegistry()
    registry.register_metric(mm.MetricDefinition("local_size", mm.MetricType.HISTOGRAM, "sizes", buckets=[3]))
    registry.observe("local_size", 3)
    assert not registry.instruments
    assert 'local_size_bucket{le="3"} 1' in registry.export_prometheus_format()


def test_external_view_can_override_instrument_advice(monkeypatch: pytest.MonkeyPatch) -> None:
    """An operator-owned aggregation view remains authoritative."""
    sdk = pytest.importorskip("opentelemetry.sdk.metrics")
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View

    monkeypatch.setenv("OTEL_SDK_DISABLED", "false")
    monkeypatch.setenv("ENABLE_METRICS", "true")
    reader = InMemoryMetricReader()
    provider = sdk.MeterProvider(
        metric_readers=[reader],
        views=[View(instrument_name="host_size", aggregation=ExplicitBucketHistogramAggregation(boundaries=[4]))],
    )
    try:
        monkeypatch.setattr(telemetry.TelemetryManager, "_initialize", lambda manager: None)
        manager = telemetry.TelemetryManager()
        manager.meter_provider = provider
        monkeypatch.setattr(mm, "get_telemetry_manager", lambda: manager)
        registry = mm.MetricsRegistry()
        registry.register_metric(mm.MetricDefinition("host_size", mm.MetricType.HISTOGRAM, "sizes", buckets=[3]))
        registry.observe("host_size", 4)
        (metric,) = _exported(reader, "host_size")
        assert tuple(metric.data.data_points[0].explicit_bounds) == (4,)
        assert 'host_size_bucket{le="3"} 0' in registry.export_prometheus_format()
    finally:
        provider.shutdown()
