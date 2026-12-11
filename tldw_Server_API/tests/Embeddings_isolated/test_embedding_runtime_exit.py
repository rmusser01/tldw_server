"""The embeddings runtime cleans up at exit in a process that never imports the endpoint (workers, A/B runs).

A client pooled on a loop that is still running at exit is closed on that loop (TASK-13950.222).
"""

from __future__ import annotations

import subprocess  # nosec B404  # fixed argv, no shell
import sys
import textwrap

import pytest

pytestmark = pytest.mark.unit

_PROGRAM = """
import asyncio
import sys
import threading

import tldw_Server_API.app.core.Embeddings.provider_runtime as runtime

# A daemon thread is still running while atexit handlers run, so its loop is live at exit.
loop = asyncio.new_event_loop()
threading.Thread(target=loop.run_forever, daemon=True).start()


class FakeClient:
    is_closed = False

    async def aclose(self):
        if asyncio.get_running_loop() is loop:
            print("closed the client on its loop", flush=True)


runtime._create_async_client = lambda **_kwargs: FakeClient()
asyncio.run_coroutine_threadsafe(runtime.connection_manager.get_session("openai"), loop).result(5)


async def stop_cleanup_task():
    print("stopped the cache task", flush=True)


runtime.embedding_cache.stop_cleanup_task = stop_cleanup_task
assert not any(name.startswith("tldw_Server_API.app.api.v1.endpoints") for name in sys.modules)
"""


def test_the_runtime_registers_its_own_exit_cleanup() -> None:
    result = subprocess.run(  # nosec B603  # fixed argv, no shell
        [sys.executable, "-c", textwrap.dedent(_PROGRAM)], capture_output=True, text=True, timeout=120, check=False
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "stopped the cache task" in result.stdout
    assert "closed the client on its loop" in result.stdout
