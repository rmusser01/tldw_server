"""Host resource readings shared by the API and embeddings health checks."""

import asyncio
from typing import Any


async def sample_system_resources() -> tuple[float, Any, Any]:
    """Take a timed CPU sample and read platform-specific memory and disk statistics off-loop."""

    def sample() -> tuple[float, Any, Any]:
        import psutil

        return psutil.cpu_percent(interval=0.1), psutil.virtual_memory(), psutil.disk_usage("/")

    cpu, memory, disk = await asyncio.to_thread(sample)
    from tldw_Server_API.app.core.Metrics.metrics_manager import get_metrics_registry

    registry = get_metrics_registry()
    registry.set_gauge("system_cpu_usage_percent", cpu)
    registry.set_gauge("system_memory_usage_percent", memory.percent)
    registry.set_gauge("system_disk_usage_percent", disk.percent)
    registry.record_http_rate()
    return cpu, memory, disk
