"""Exercise process-global OpenTelemetry providers and the application's scrape routes."""

from __future__ import annotations

import os
import subprocess  # nosec B404
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["default", "disabled", "external"])
def test_prometheus_provider_in_fresh_process(mode: str, tmp_path: Path) -> None:
    pytest.importorskip("opentelemetry.exporter.prometheus")
    env = os.environ.copy()
    for key in ("OTEL_METRICS_EXPORTER", "OTEL_TRACES_EXPORTER", "ENABLE_METRICS", "ENABLE_TRACING"):
        env.pop(key, None)
    env.update(
        OTEL_SDK_DISABLED="true" if mode == "disabled" else "false",
        PROMETHEUS_HOST="127.0.0.1",
        PROMETHEUS_PORT="19091",
        MINIMAL_TEST_APP="1",
        TLDW_DATA_DIR=str(tmp_path),
    )
    result = subprocess.run(  # nosec B603
        [sys.executable, "-m", "tldw_Server_API.tests.Metrics.test_prometheus_reader_startup", mode],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]


def _check_startup(mode: str) -> None:
    from fastapi import FastAPI
    from loguru import logger
    from opentelemetry import metrics, trace
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace import TracerProvider

    if mode == "external":
        reader = InMemoryMetricReader()
        external_meter = MeterProvider(metric_readers=[reader])
        external_tracer = TracerProvider()
        metrics.set_meter_provider(external_meter)
        trace.set_tracer_provider(external_tracer)

    with patch("socket.socket.listen", side_effect=AssertionError("telemetry opened a listener")) as listen:
        from tldw_Server_API.app.services.startup_telemetry import initialize_startup_telemetry

        if mode == "default":
            from tldw_Server_API.app.main import app
        else:
            app = FastAPI()
        with patch("socket.socket.bind", side_effect=AssertionError("telemetry bound a socket")) as bind:
            manager = initialize_startup_telemetry(app=app, logger=logger, startup_guard_exceptions=())
        bind.assert_not_called()
        listen.assert_not_called()
        assert manager.initialized is (mode != "disabled")
        if mode == "disabled":
            assert manager.meter_provider is None and manager.tracer_provider is None
            return
        counter = manager.get_meter("startup.test").create_counter("startup_test_requests")
        counter.add(7)

    if mode == "external":
        assert manager.meter_provider is external_meter and manager.tracer_provider is external_tracer
        manager.shutdown()
        counter.add(1)
        data = reader.get_metrics_data().resource_metrics[0].scope_metrics
        exported = [metric for scope in data for metric in scope.metrics if metric.name == "startup_test_requests"]
        assert exported[0].data.data_points[0].value == 8
        return

    from fastapi.testclient import TestClient
    from prometheus_client.parser import text_string_to_metric_families

    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
    from tldw_Server_API.app.api.v1.utils import embeddings_requests
    from tldw_Server_API.app.core.AuthNZ.permissions import SYSTEM_LOGS
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal

    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=1, subject="metrics-test", roles=["user"], permissions=[SYSTEM_LOGS]
    )
    client = TestClient(app)
    # Exercise the real refresh path without making a Redis connection.
    with patch.object(embeddings_requests, "_get_redis_client", side_effect=ConnectionError("offline")):
        for path in ("/metrics", "/api/v1/metrics/text"):
            response = client.get(path)
            assert response.status_code == 200, (path, response.status_code)
            values = [
                sample.value
                for family in text_string_to_metric_families(response.text)
                for sample in family.samples
                if sample.name == "startup_test_requests_total"
            ]
            assert values == [7], path


if __name__ == "__main__":
    _check_startup(sys.argv[1])
