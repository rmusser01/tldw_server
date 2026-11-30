"""The embeddings runtime cleans up at exit in a process that never imports the endpoint (workers, A/B runs)."""

from __future__ import annotations

import subprocess  # nosec B404  # fixed argv, no shell
import sys
import textwrap

import pytest

pytestmark = pytest.mark.unit

_PROGRAM = """
import sys
import tldw_Server_API.app.core.Embeddings.provider_runtime as runtime

async def close_all():
    print("closed the sessions", flush=True)

async def stop_cleanup_task():
    print("stopped the cache task", flush=True)

runtime.connection_manager.close_all = close_all
runtime.embedding_cache.stop_cleanup_task = stop_cleanup_task
assert not any(name.startswith("tldw_Server_API.app.api.v1.endpoints") for name in sys.modules)
"""


def test_the_runtime_registers_its_own_exit_cleanup() -> None:
    result = subprocess.run(  # nosec B603  # fixed argv, no shell
        [sys.executable, "-c", textwrap.dedent(_PROGRAM)], capture_output=True, text=True, timeout=120, check=False
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "stopped the cache task" in result.stdout
    assert "closed the sessions" in result.stdout
