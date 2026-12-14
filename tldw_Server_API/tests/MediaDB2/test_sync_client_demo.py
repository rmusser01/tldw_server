"""Regression checks for both ways of running the retired media sync demo."""

import os
import subprocess  # nosec B404
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
MODULE = "tldw_Server_API.app.core.Sync.Sync_Client"


@pytest.mark.parametrize("invocation", ["script", "module"])
def test_legacy_demo_exits_before_writing_client_state(tmp_path: Path, invocation: str) -> None:
    args = ["-m", MODULE] if invocation == "module" else [str(ROOT / "tldw_Server_API/app/core/Sync/Sync_Client.py")]
    state = tmp_path / "client_sync_state.json"
    original = b'{"last_local_log_id_sent":17,"last_server_log_id_processed":31}'
    state.write_bytes(original)

    # Both invocations use the current interpreter and fixed repository paths without a shell.
    result = subprocess.run(  # nosec B603
        [sys.executable, *args],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
            "SYNC_SERVER_API_URL": "disabled://retired.invalid",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert list(tmp_path.iterdir()) == [state]
    assert state.read_bytes() == original
    assert result.returncode != 0
    assert "retired" in result.stderr
    assert "Sync v2" in result.stderr
    assert "Docs/API/sync-v2.md" in result.stderr
    assert "Traceback" not in result.stderr
