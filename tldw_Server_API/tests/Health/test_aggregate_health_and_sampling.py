"""Combined probe severity and event loop progress during metrics sampling."""

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import psutil
import pytest

from tldw_Server_API.app.api.v1.endpoints import health
from tldw_Server_API.app.core.Embeddings.health_checks import HealthChecker, HealthStatus


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("database", "metrics", "chacha", "status", "code"),
    [
        ("healthy", "healthy", "ok", "ok", 200),
        ("degraded", "healthy", "ok", "degraded", 206),
        ("healthy", "missing", "ok", "degraded", 206),
        ("healthy", "healthy", "error", "degraded", 206),
        ("error", "healthy", "ok", "unhealthy", 503),
        ("error", "healthy", "error", "unhealthy", 503),
        ("degraded", "error", "error", "unhealthy", 503),
    ],
)
async def test_aggregate_health_retains_the_worst_probe_result(monkeypatch, database, metrics, chacha, status, code):
    def probe(value):
        if value == "error":
            raise RuntimeError("Probe unavailable")
        return {"status": value}

    pool = SimpleNamespace(health_check=AsyncMock(side_effect=lambda: probe(database)))
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.database.get_db_pool", AsyncMock(return_value=pool))
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Metrics.metrics_manager.get_metrics_registry",
        lambda: None if metrics == "missing" else probe(metrics),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps.get_chacha_health_snapshot",
        lambda: probe(chacha),
    )

    response = await health.api_health()
    report = json.loads(response.body)
    assert (report["status"], response.status_code) == (status, code)
    checks = report["checks"]
    assert checks["database"]["status"] == ("unhealthy" if database == "error" else database)
    assert checks["metrics"]["status"] == ("healthy" if metrics == "healthy" else "unhealthy")
    assert checks["chacha_notes"]["status"] == ("unhealthy" if chacha == "error" else chacha)


@pytest.mark.asyncio
@pytest.mark.parametrize("consumer", ["api", "embeddings"])
async def test_system_sample_allows_event_loop_progress(monkeypatch, consumer):
    loop = asyncio.get_running_loop()
    sampling = asyncio.Event()
    heartbeat = threading.Event()
    cpu_saw_heartbeat = []

    def sample_cpu(interval):
        assert interval == 0.1
        loop.call_soon_threadsafe(sampling.set)
        cpu_saw_heartbeat.append(heartbeat.wait(timeout=2))
        return 90.0

    memory = SimpleNamespace(total=100, available=12, percent=88.0, used=88, free=10)
    disk = SimpleNamespace(total=200, used=20, free=180, percent=10.0)
    monkeypatch.setattr(psutil, "cpu_percent", sample_cpu)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: memory)
    monkeypatch.setattr(psutil, "disk_usage", lambda path: disk)
    checker = HealthChecker.__new__(HealthChecker)
    checker.thresholds = {"cpu_percent": 85, "memory_percent": 80, "disk_percent": 90}
    call = health.api_health_metrics if consumer == "api" else checker._check_system_health
    pending = asyncio.create_task(call())
    try:
        await asyncio.wait_for(sampling.wait(), timeout=5)
    finally:
        heartbeat.set()
    result = await pending
    assert cpu_saw_heartbeat == [True]
    if consumer == "api":
        assert result == {"cpu": {"percent": 90.0}, "memory": vars(memory), "disk": vars(disk)}
    else:
        assert result.status == HealthStatus.UNHEALTHY
        assert result.message == "High CPU: 90.0%, High memory: 88.0%"
        assert result.metadata["disk_free_gb"] == 180 / 1024**3
