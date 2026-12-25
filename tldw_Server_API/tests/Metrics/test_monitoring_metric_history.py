"""Historical reads report observed measurements and exclude other windows and scopes."""
from datetime import datetime, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import monitoring
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Metrics.metrics_manager import MetricsRegistry


def test_history_http_windows_granularity_and_job_scope(monkeypatch):
    import tldw_Server_API.app.core.Metrics.metrics_manager as metrics_module

    registry = MetricsRegistry()
    base = datetime(2026, 2, 2, 12, tzinfo=timezone.utc).timestamp()
    from tldw_Server_API.app.core.Metrics import monitoring_history as history
    monkeypatch.setattr(history, 'get_metrics_registry', lambda: registry)
    for seconds, cpu, depth in [(0, 15, 3), (30, 25, 0), (3600, 31, 7)]:
        with monkeypatch.context() as stamp:
            # Registry appends using the system clock; set only the metric sample constructor.
            real = metrics_module.MetricValue
            stamp.setattr(metrics_module, 'MetricValue', lambda value, timestamp=None, labels=None: real(value, base + seconds, labels or {}))
            registry.set_gauge('system_cpu_usage_percent', cpu)
            registry.set_gauge('jobs_queue_depth', depth)

    principal = AuthPrincipal(kind='user', user_id=1, roles=['admin'], is_admin=True, permissions=['system.logs'])
    app = FastAPI()
    app.include_router(monitoring.router, prefix='/api/v1')
    app.dependency_overrides[get_auth_principal] = lambda: principal
    url = '/api/v1/monitoring/metrics'
    def instant(seconds):
        return datetime.fromtimestamp(base + seconds, timezone.utc).isoformat()
    def query(client, start, end, **params):
        return client.get(url, params={'start': instant(start), 'end': instant(end), 'granularity': '1m', **params})

    with TestClient(app) as client:
        first = query(client, 0, 3600)
        assert first.status_code == 200
        assert [(row['cpu'], row['queue_depth']) for row in first.json()['items']] == [(25, 0)]
        assert first.json()['items'][0]['timestamp'].startswith('2026-02-02T12:00:30')
        assert 'memory' not in first.json()['items'][0]
        after = query(client, 3600, 7200, series='queue_depth')
        assert [row['queue_depth'] for row in after.json()['items']] == [7]
        assert 'cpu' not in after.json()['items'][0]
        assert query(client, 7200, 10800).json()['items'] == []
        assert query(client, 0, 3600 * 100).status_code == 422
        monkeypatch.setenv('JOBS_DOMAIN_SCOPED_RBAC', '1')
        monkeypatch.setenv('JOBS_DOMAIN_ALLOWLIST_1', 'one-domain')
        assert query(client, 0, 3600, series='queue_depth').status_code == 403
        assert 'queue_depth' not in query(client, 0, 3600).json()['items'][0]


@pytest.mark.asyncio
async def test_history_producers_record_observed_host_and_global_job_stats(tmp_path, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import jobs_admin
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.core.Metrics import metrics_manager, system_resources
    import psutil

    registry = MetricsRegistry()
    monkeypatch.setattr(metrics_manager, 'get_metrics_registry', lambda: registry)
    principal = AuthPrincipal(kind='user', user_id=1, roles=['admin'], is_admin=True)
    monkeypatch.delenv('JOBS_DB_URL', raising=False)
    monkeypatch.setenv('JOBS_DB_PATH', str(tmp_path / 'jobs.db'))
    manager = JobManager()
    for domain in ['first', 'second']:
        manager.create_job(domain=domain, queue='default', job_type='fixture', payload={}, owner_user_id='1')
    await jobs_admin.get_jobs_stats(domain='first', principal=principal)
    assert registry.get_gauge_samples('jobs_queue_depth', 0, float('inf')) == []
    await jobs_admin.get_jobs_stats(principal=principal)
    assert [value for _, value in registry.get_gauge_samples('jobs_queue_depth', 0, float('inf'))] == [2]

    monkeypatch.setattr(psutil, 'cpu_percent', lambda interval: 50.0)
    registry.increment('http_requests_total', 2, {'method': 'GET', 'endpoint': '/fixture', 'status': '200'})
    await system_resources.sample_system_resources()
    registry.increment('http_requests_total', 1, {'method': 'GET', 'endpoint': '/fixture', 'status': '200'})
    await system_resources.sample_system_resources()
    for name in ['system_cpu_usage_percent', 'system_memory_usage_percent', 'system_disk_usage_percent']:
        assert len(registry.get_gauge_samples(name, 0, float('inf'))) == 2
    assert registry.get_gauge_samples('http_requests_per_second', 0, float('inf'))[0][1] > 0


def test_running_app_mounts_history_at_the_standalone_admin_client_path():
    from tldw_Server_API.app.main import app
    from tldw_Server_API.app.core.Utils.fastapi_routes import iter_served_routes

    routes = [route for route in iter_served_routes(app.routes) if route.endpoint is monitoring.get_metric_history]
    assert [(route.path, route.methods) for route in routes] == [('/api/v1/monitoring/metrics', {'GET'})]
