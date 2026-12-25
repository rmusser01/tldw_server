"""Build bounded UTC history buckets from measurements in the process metric registry."""
from datetime import datetime, timezone
from math import isfinite

from tldw_Server_API.app.core.Metrics.metrics_manager import get_metrics_registry

GRANULARITY_SECONDS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "6h": 21600, "1d": 86400}

_SERIES = {
    "cpu": "system_cpu_usage_percent", "memory": "system_memory_usage_percent",
    "disk_usage": "system_disk_usage_percent", "throughput": "http_requests_per_second",
    "active_connections": "db_connections_active", "queue_depth": "jobs_queue_depth",
}


def metric_history(
    start: datetime, end: datetime, step: int, *, include_queue: bool, queue_only: bool,
) -> list[dict]:
    """Return the latest measured value per series per interval, without filling gaps."""
    registry = get_metrics_registry()
    lower, upper = start.timestamp(), end.timestamp()
    buckets: dict[int, dict[str, tuple[float, float]]] = {}
    for field, name in _SERIES.items():
        if (field == "queue_depth" and not include_queue) or (queue_only and field != "queue_depth"):
            continue
        labels = {"database": "authnz"} if field == "active_connections" else None
        for at, value in registry.get_gauge_samples(name, lower, upper, labels=labels):
            if isfinite(value):
                bucket = buckets.setdefault(int((at - lower) // step), {})
                if field not in bucket or at >= bucket[field][0]:
                    bucket[field] = (at, value)
    return [
        {"timestamp": datetime.fromtimestamp(max(at for at, _ in values.values()), timezone.utc),
         **{field: value for field, (_, value) in values.items()}}
        for _, values in sorted(buckets.items())
    ]
