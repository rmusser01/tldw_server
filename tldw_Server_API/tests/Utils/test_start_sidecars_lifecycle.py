"""Exercise the POSIX launcher with local synthetic processes and a fake health client."""

import json
import os
import shutil
import signal
import subprocess  # nosec B404 - exercise the actual Bash launcher
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups and signals")
SCRIPT_PATH = Path(__file__).resolve().parents[3] / "start-sidecars.sh"


@contextmanager
def stack(tmp: Path, **settings: str) -> Iterator[subprocess.Popen[str]]:
    """Launch in a private session so even a broken supervisor cannot leak test children."""
    manifest = tmp / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "default_workers": ["audio", "tts"],
                "workers": [{"key": name, "slug": name, "module": name} for name in ("audio", "tts")],
            }
        )
    )
    command = tmp / "python-wrapper"
    command.write_text("""#!/bin/sh
if [ "$1" = "-" ]; then exec "$TEST_PYTHON" "$@"; fi
exec "$TEST_PYTHON" "$TEST_DIR/child.py" "$2"
""")
    command.chmod(0o700)
    (tmp / "child.py").write_text("""import os, signal, sys, time
from pathlib import Path
name = sys.argv[1]
root = Path(os.environ["TEST_DIR"])
if os.environ.get("IGNORE_TERM") == name:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
print(name, flush=True)
tmp_marker = root / f".{name}.tmp"
tmp_marker.write_text(str(os.getpid()))
os.replace(tmp_marker, root / name)
if os.environ.get("EXIT_CHILD") == name:
    if os.environ.get("EXIT_AFTER_PROBE") == "1":
        deadline = time.monotonic() + 3
        while not (root / "probes").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
    sys.exit(int(os.environ["EXIT_STATUS"]))
signal.pause()
""")
    curl = tmp / "curl"
    curl.write_text("""#!/bin/sh
echo "$@" >> "$TEST_DIR/probes"
exit "$CURL_STATUS"
""")
    curl.chmod(0o700)
    env = {
        "PATH": f"{tmp}{os.pathsep}{os.environ['PATH']}",
        "TEST_PYTHON": sys.executable,
        "TEST_DIR": str(tmp),
        "PYTHON_BIN": str(command),
        "TLDW_LOG_DIR": str(tmp / "logs"),
        "TLDW_WORKERS_MANIFEST": str(manifest),
        "TLDW_SERVER_HEALTH_RETRIES": "2",
        "TLDW_SERVER_HEALTH_INTERVAL": "0.05",
        "CURL_STATUS": "0",
        **settings,
    }
    output = tmp / "output"
    with (
        output.open("w") as stream,
        subprocess.Popen(  # nosec B603 - fixed script with temporary fixture commands
            [shutil.which("bash") or "/bin/bash", str(SCRIPT_PATH)],
            env=env,
            text=True,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as process,
    ):
        try:
            yield process
            for name in ("uvicorn", "audio", "tts"):
                marker = tmp / name
                if marker.exists():
                    with pytest.raises(ProcessLookupError):
                        os.kill(int(marker.read_text()), 0)
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def wait_for(path: Path, text: str = "") -> None:
    """Wait for a process milestone without relying on startup timing."""
    deadline = time.monotonic() + 5
    while True:
        if path.exists():
            content = path.read_text()
            if text in content if text else bool(content.strip()):
                return
        if time.monotonic() > deadline:
            pytest.fail(f"Missing {text!r} in {path.name}")
        time.sleep(0.02)


@pytest.mark.parametrize("status", ["0", "17"])
def test_unexpected_worker_exit_stops_siblings(tmp_path: Path, status: str) -> None:
    with stack(tmp_path, EXIT_CHILD="tts", EXIT_STATUS=status) as process:
        assert process.wait(timeout=4) != 0
        output = (tmp_path / "output").read_text()
        assert "tts-worker exited" in output and f"status={status}" in output
        assert (tmp_path / "logs/tts-worker.log").read_text().strip() == "tts"


def test_api_exit_interrupts_long_retry_delay(tmp_path: Path) -> None:
    with stack(
        tmp_path,
        EXIT_CHILD="uvicorn",
        EXIT_AFTER_PROBE="1",
        EXIT_STATUS="23",
        CURL_STATUS="1",
        TLDW_SERVER_HEALTH_INTERVAL="15",
    ) as process:
        assert process.wait(timeout=4) != 0
        assert (tmp_path / "probes").exists()
        assert "server exited" in (tmp_path / "output").read_text()
        assert not (tmp_path / "logs/audio-worker.log").exists()


def test_health_failure_bounds_each_probe_and_cleans_up(tmp_path: Path) -> None:
    with stack(tmp_path, CURL_STATUS="28") as process:
        assert process.wait(timeout=4) != 0
        probes = (tmp_path / "probes").read_text().splitlines()
        assert len(probes) == 2
        for probe in probes:
            args = probe.split()
            assert (
                0 < float(args[args.index("--connect-timeout") + 1]) <= float(args[args.index("--max-time") + 1]) <= 5
            )
        assert "failed health check" in (tmp_path / "output").read_text()
        assert not (tmp_path / "logs/audio-worker.log").exists()


@pytest.mark.parametrize(("profile", "stop"), [("full", signal.SIGTERM), ("ingest-only", signal.SIGINT)])
def test_operator_stop_is_successful_with_or_without_workers(
    tmp_path: Path, profile: str, stop: signal.Signals
) -> None:
    with stack(tmp_path, TLDW_SIDECAR_PROFILE=profile) as process:
        wait_for(tmp_path / "output", "Sidecar stack running")
        wait_for(tmp_path / "uvicorn")
        if profile == "full":
            wait_for(tmp_path / "tts")
            wait_for(tmp_path / "audio")
        else:
            assert not (tmp_path / "logs/audio-worker.log").exists()
        process.send_signal(stop)
        assert process.wait(timeout=4) == 0
        assert (tmp_path / "output").read_text().count("Stopping sidecar stack") == 1


def test_stubborn_worker_cannot_block_shutdown(tmp_path: Path) -> None:
    with stack(tmp_path, IGNORE_TERM="audio", TLDW_WAIT_FOR_SERVER_HEALTH="false") as process:
        wait_for(tmp_path / "audio")
        assert not (tmp_path / "probes").exists()
        process.terminate()
        assert process.wait(timeout=9) == 0
        assert "audio-worker did not stop after TERM, sending KILL" in (tmp_path / "output").read_text()


@pytest.mark.parametrize("stop", [signal.SIGINT, signal.SIGTERM])
def test_terminal_interrupt_during_startup_stops_retry_and_server(
    tmp_path: Path, stop: signal.Signals
) -> None:
    with stack(tmp_path, CURL_STATUS="1", TLDW_SERVER_HEALTH_INTERVAL="15") as process:
        wait_for(tmp_path / "uvicorn")
        wait_for(tmp_path / "probes")
        os.killpg(process.pid, stop)
        assert process.wait(timeout=4) == 0
        assert not (tmp_path / "logs/audio-worker.log").exists()


def test_terminal_interrupt_after_startup_stops_all_children(tmp_path: Path) -> None:
    with stack(tmp_path) as process:
        wait_for(tmp_path / "output", "Sidecar stack running")
        wait_for(tmp_path / "audio")
        wait_for(tmp_path / "tts")
        os.killpg(process.pid, signal.SIGINT)
        assert process.wait(timeout=4) == 0
        assert (tmp_path / "output").read_text().count("Stopping sidecar stack") == 1
