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
  *pg_isready*"-h 127.0.0.1"*)
    # The first $TCP_FAILURES probes find only the image's temporary first-start server.
    [ "$(grep -c pg_isready "$DOCKER_LOG")" -gt "$TCP_FAILURES" ] || exit 2 ;;
  *pg_isready*) ;;  # the temporary server answers on its socket
  *psql*) echo 1 ;;
esac
"""

pytestmark = pytest.mark.skipif(os.name == "nt", reason="bash scripts")


def _run(script: Path, tmp_path: Path, **env: str) -> tuple[list[str], subprocess.CompletedProcess[str]]:
    """Run a script against a fake docker, without real waits; return the docker calls and the result."""
    for name, body in (("docker", FAKE_DOCKER), ("sleep", "#!/usr/bin/env bash\n")):
        fake = tmp_path / name
        fake.write_text(body, encoding="utf-8")
        fake.chmod(0o755)
    log = tmp_path / "docker.log"
    result = subprocess.run(  # nosec B603
        [shutil.which("bash") or "bash", str(script)],
        env={
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "DOCKER_HOST": f"unix://{tmp_path}/none.sock",  # a real client would reach nothing
            "DOCKER_LOG": str(log),
            "EXISTING_CONTAINER": "",
            "PUBLISHED": "127.0.0.1:15432",
            "TCP_FAILURES": "0",
            "PG_PORT": "15432",
            **env,
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return log.read_text(encoding="utf-8").splitlines(), result


@pytest.mark.parametrize("script", [LAUNCH, FOR_TESTS], ids=lambda path: path.name)
def test_script_publishes_postgres_on_loopback_only(script: Path, tmp_path: Path) -> None:
    calls, result = _run(script, tmp_path)
    assert result.returncode == 0, result.stderr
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
    calls, result = _run(LAUNCH, tmp_path, EXISTING_CONTAINER="tldw_postgres_dev", PUBLISHED=published)
    assert result.returncode == 0, result.stderr
    assert not [call for call in calls if call.startswith("run ")]
    assert ("reachable from other machines" in result.stderr) is warns


@pytest.mark.parametrize("script", [LAUNCH, FOR_TESTS], ids=lambda path: path.name)
def test_script_waits_until_the_server_accepts_tcp(script: Path, tmp_path: Path) -> None:
    calls, result = _run(script, tmp_path, TCP_FAILURES="3")
    assert result.returncode == 0, result.stderr
    assert len([call for call in calls if "pg_isready" in call]) == 4


@pytest.mark.parametrize("script", [LAUNCH, FOR_TESTS], ids=lambda path: path.name)
def test_script_fails_when_the_server_never_accepts_tcp(script: Path, tmp_path: Path) -> None:
    calls, result = _run(script, tmp_path, TCP_FAILURES="1000")
    assert result.returncode == 1
    assert "did not become ready" in result.stderr
    assert "ready." not in result.stdout.replace("to become ready...", "").lower()
    assert not [call for call in calls if "psql" in call]
