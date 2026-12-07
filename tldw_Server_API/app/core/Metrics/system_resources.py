"""Host resource readings shared by the API and embeddings health checks."""

import asyncio
from typing import Any


async def sample_system_resources() -> tuple[float, Any, Any]:
    """Take a timed CPU sample and read platform-specific memory and disk statistics off-loop."""

    def sample() -> tuple[float, Any, Any]:
        import psutil

        return psutil.cpu_percent(interval=0.1), psutil.virtual_memory(), psutil.disk_usage("/")

    return await asyncio.to_thread(sample)
