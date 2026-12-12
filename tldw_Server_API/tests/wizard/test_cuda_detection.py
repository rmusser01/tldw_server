"""Wizard facts distinguish a confirmed empty inventory from an unavailable probe."""

from __future__ import annotations

import subprocess  # nosec B404 - simulated results and a fixed isolated Python import test
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.cli.wizard import cli
from tldw_Server_API.tests.wizard.cli_runner import CliRunner
from tldw_Server_API.tests.wizard.helpers import assert_wizard_json


@pytest.mark.parametrize("command", ["init", "verify"])
@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("GPU 0: Test GPU (UUID: GPU-123)\n", True),
        ("No devices were found\n", False),
        ("", False),
        ("Failed to determine GPU count", None),
        ("missing", None),
        ("exit_error", None),
        ("timeout", None),
        ("os_error", None),
        ("decode_error", None),
    ],
)
def test_wizard_cuda_inventory(monkeypatch, tmp_path, command, output, expected):
    monkeypatch.chdir(tmp_path)
    # Package selection overrides do not change the hardware inventory.
    monkeypatch.setenv("TLDW_SETUP_FORCE_CPU", "1" if expected else "0")
    monkeypatch.setenv("TLDW_SETUP_FORCE_GPU", "0" if expected else "1")
    calls = []

    def which(name):
        if name == "nvidia-smi" and output != "missing":
            return "/tools/nvidia-smi"
        return None

    def run(cmd, *, check, text, capture_output, timeout):
        calls.append(cmd)
        assert check is False and text and capture_output and timeout == 3
        if output == "timeout":
            raise subprocess.TimeoutExpired(cmd, timeout)
        if output == "os_error":
            raise OSError("driver unavailable")
        if output == "decode_error":
            raise UnicodeDecodeError("utf-8", b"\\xff", 0, 1, "invalid output")
        if output == "exit_error":
            return SimpleNamespace(returncode=1, stdout="GPU 0: stale results")
        return SimpleNamespace(returncode=0, stdout=output)

    monkeypatch.setattr("shutil.which", which)
    monkeypatch.setattr(subprocess, "run", run)
    result = CliRunner().invoke(cli.app, [command, "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    payload = assert_wizard_json(result.output, command=command, status="ok")
    assert payload["facts"]["cuda"] is expected
    assert calls == ([] if output == "missing" else [["/tools/nvidia-smi", "-L"]])


def test_detection_without_site_packages():
    """Import and run the missing-tool path with only the standard library."""
    root = Path(__file__).resolve().parents[3]
    subprocess.run(  # nosec B603 - fixed interpreter and inline script, no shell
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            """
import shutil
import sys
sys.path.insert(0, sys.argv[1])
shutil.which = lambda name: None
from tldw_Server_API.cli.wizard.utils.detect import has_cuda
assert has_cuda() is None
assert "tldw_Server_API.app.core.Setup.install_manager" not in sys.modules
assert "torch" not in sys.modules
""",
            str(root),
        ],
        check=True,
        timeout=10,
    )
