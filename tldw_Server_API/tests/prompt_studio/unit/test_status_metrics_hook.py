import pytest

from tldw_Server_API.app.api.v1.endpoints.prompt_studio import prompt_studio_status
from tldw_Server_API.app.core.Jobs.queue_stats import QueueSnapshot
from tldw_Server_API.app.core.Metrics import metrics_manager
from tldw_Server_API.app.core.Prompt_Management.prompt_studio import monitoring

pytestmark = pytest.mark.unit


_STATUS_SENSITIVE_MARKERS = (
    "prompt studio jobs exploded",
    "metrics registry leaked",
    "per type gauge leaked",
    "/private/jobs.db",
    "/private/metrics.sock",
    "/private/gauges.sock",
)


class _LoggerStub:
    def __init__(self):
        self.errors: list[tuple[str, tuple[object, ...], dict[str, object]]] = []
        self.debugs: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    def error(self, message: str, *args: object, **kwargs: object) -> None:
        self.errors.append((message, args, kwargs))

    def debug(self, message: str, *args: object, **kwargs: object) -> None:
        self.debugs.append((message, args, kwargs))


@pytest.fixture
def snapshot():
    return QueueSnapshot(
        by_status={"queued": 1},
        by_type={"optimization": 1},
        queued_by_type={"optimization": 1},
        processing_by_type={},
        leases={"active": 0, "expiring_soon": 0, "stale_processing": 0},
        avg_processing_time_seconds=0.0,
        success_rate=0.0,
    )


def test_status_endpoint_never_publishes_global_gauges(prompt_studio_dual_backend_client, monkeypatch):
    _, client, _ = prompt_studio_dual_backend_client
    registry = metrics_manager.MetricsRegistry()
    studio = monitoring.PromptStudioMetrics()
    monkeypatch.setattr(metrics_manager, "get_metrics_registry", lambda: registry)
    monkeypatch.setattr(monitoring, "prompt_studio_metrics", studio)
    response = client.get("/api/v1/prompt-studio/status")
    assert response.status_code == 200
    assert response.json()["success"] is True
    for name in (
        "prompt_studio_queue_depth",
        "prompt_studio_processing",
        "prompt_studio_leases_active",
        "prompt_studio_leases_expiring_soon",
        "prompt_studio_leases_stale_processing",
    ):
        assert registry.get_metric_stats(name) == {}
    assert studio.metrics_manager.get_metric_stats("jobs.stale_processing") == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", [None, "", "   "])
async def test_missing_owner_cannot_return_a_global_snapshot(owner):
    response = await prompt_studio_status.get_prompt_studio_status(
        warn_seconds=30, user_context={"user_id": owner, "is_admin": True}
    )
    assert response.success is False
    assert response.data is None


@pytest.mark.asyncio
async def test_status_sanitizes_backend_failure(monkeypatch):
    logger_stub = _LoggerStub()

    def _raise_backend_failure():
        raise RuntimeError("prompt studio jobs exploded at /private/jobs.db")

    monkeypatch.setattr(prompt_studio_status, "logger", logger_stub)
    monkeypatch.setattr(prompt_studio_status.jobs_deps, "get_job_manager", _raise_backend_failure)

    response = await prompt_studio_status.get_prompt_studio_status(
        warn_seconds=30,
        user_context={"user_id": "user-1", "is_admin": False},
    )

    assert response.success is False
    assert response.error == "Failed to compute Prompt Studio status"
    assert logger_stub.errors == [("Failed to compute Prompt Studio status", (), {})]
    rendered = " ".join([logger_stub.errors[0][0], *(str(arg) for arg in logger_stub.errors[0][1])])
    for marker in _STATUS_SENSITIVE_MARKERS:
        assert marker not in rendered


@pytest.mark.parametrize(
    "failure,message",
    [("registry", "Failed to set Prompt Studio gauges"), ("per_type", "Failed to refresh per-type gauges")],
)
def test_publisher_sanitizes_gauge_failures(monkeypatch, snapshot, failure, message):
    logger_stub = _LoggerStub()
    studio = monitoring.PromptStudioMetrics()

    def fail(*args, **kwargs):
        raise RuntimeError("metrics registry leaked /private/metrics.sock per type gauge leaked /private/gauges.sock")

    monkeypatch.setattr(monitoring, "logger", logger_stub)
    if failure == "registry":
        monkeypatch.setattr(metrics_manager, "get_metrics_registry", fail)
    else:
        registry = metrics_manager.MetricsRegistry()
        monkeypatch.setattr(metrics_manager, "get_metrics_registry", lambda: registry)
        monkeypatch.setattr(studio, "update_job_queue_size", fail)
    studio.publish_job_queue("sqlite", snapshot)
    assert logger_stub.debugs == [(message, (), {})]
    for marker in _STATUS_SENSITIVE_MARKERS:
        assert marker not in repr(logger_stub.debugs)
