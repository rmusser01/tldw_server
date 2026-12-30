from __future__ import annotations

import os
import shutil
import subprocess  # nosec B404
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / "Helper_Scripts"
LAUNCH = SCRIPTS / "launch_postgres.sh"
FOR_TESTS = SCRIPTS / "Testing-related" / "start_postgres_for_tests.sh"

# Never the real docker: the test script removes a container that other checkouts share.
FAKE_DOCKER = """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$DOCKER_LOG"
case "$*" in
  "ps "*) echo "$EXISTING_CONTAINER" ;;
  "port "*) printf '%b\\n' "$PUBLISHED" ;;
  *psql*) echo 1 ;;
esac
"""

pytestmark = pytest.mark.skipif(os.name == "nt", reason="bash scripts")


def _run(script: Path, tmp_path: Path, **env: str) -> tuple[list[str], str]:
    """Run a script against a fake docker; return the docker calls and stderr."""
    docker = tmp_path / "docker"
    docker.write_text(FAKE_DOCKER, encoding="utf-8")
    docker.chmod(0o755)
    log = tmp_path / "docker.log"
    result = subprocess.run(  # nosec B603
        [shutil.which("bash") or "bash", str(script)],
        env={
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "DOCKER_HOST": f"unix://{tmp_path}/none.sock",  # a real client would reach nothing
            "DOCKER_LOG": str(log),
            "EXISTING_CONTAINER": "",
            "PUBLISHED": "127.0.0.1:15432",
            "PG_PORT": "15432",
            **env,
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    return log.read_text(encoding="utf-8").splitlines(), result.stderr


@pytest.mark.parametrize("script", [LAUNCH, FOR_TESTS], ids=lambda path: path.name)
def test_script_publishes_postgres_on_loopback_only(script: Path, tmp_path: Path) -> None:
    calls, _ = _run(script, tmp_path)
    (run,) = [call.split() for call in calls if call.startswith("run ")]
    published = [run[i + 1] for i, arg in enumerate(run) if arg in {"-p", "--publish"}]
    assert published == ["127.0.0.1:15432:5432"]


@pytest.mark.parametrize(
    ("published", "warns"),
    [("127.0.0.1:15432", False), ("0.0.0.0:15432\\n[::]:15432", True)],
)
def test_launch_warns_about_a_reused_container_that_other_machines_can_reach(
    published: str, warns: bool, tmp_path: Path
) -> None:
    calls, stderr = _run(LAUNCH, tmp_path, EXISTING_CONTAINER="tldw_postgres_dev", PUBLISHED=published)
    assert not [call for call in calls if call.startswith("run ")]
    assert ("reachable from other machines" in stderr) is warns
