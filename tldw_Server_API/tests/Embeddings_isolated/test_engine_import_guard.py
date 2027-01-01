"""A missing embeddings engine package leaves the app importable and embeddings degraded (TASK-13950.224)."""

from __future__ import annotations

import json
import os
import subprocess  # nosec B404  # fixed argv, no shell
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]

_SCRIPT = """
import asyncio, json, sys
# A missing optional package makes the engine import raise ImportError.
sys.modules["tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create"] = None
import tldw_Server_API.app.main  # noqa: F401  (the app imports)
from tldw_Server_API.app.api.v1.endpoints import embeddings_v5_production_enhanced as endpoint
from tldw_Server_API.app.core.Embeddings import engine_execution
response = asyncio.run(endpoint.health_check())
print("RESULT " + json.dumps({"available": engine_execution.EMBEDDINGS_AVAILABLE, "status": response.status_code}))
"""


def test_a_missing_engine_leaves_the_app_importable_and_embeddings_unavailable() -> None:
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "TEST_MODE": "true",
        "DISABLE_HEAVY_STARTUP": "1",
        "HTTP_PROXY": "http://127.0.0.1:9",
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "NO_PROXY": "localhost,127.0.0.1",
    }
    result = subprocess.run(  # nosec B603  # fixed argv, no shell
        [sys.executable, "-c", textwrap.dedent(_SCRIPT)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    line = next(item for item in result.stdout.splitlines() if item.startswith("RESULT "))
    assert json.loads(line.removeprefix("RESULT ")) == {"available": False, "status": 503}
