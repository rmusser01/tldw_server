"""Behavior of .github/actions/apt-bounded.sh: a stalled apt-get is cut off and retried (TASK-13415)."""

import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml
from pytest import MonkeyPatch

pytestmark = pytest.mark.unit

HELPER = Path(".github/actions/apt-bounded.sh").resolve()

_TIMEOUT_SHIM = """#!/usr/bin/env python3
import subprocess, sys
args = [a for a in sys.argv[1:] if not a.startswith("--kill-after")]
proc = subprocess.Popen(args[1:])
try:
    sys.exit(proc.wait(timeout=float(args[0])))
except subprocess.TimeoutExpired:
    proc.kill()
    proc.wait()
    sys.exit(124)
"""

# Hangs on the first call, then succeeds; always fails; or always hangs. Stubs exec
# their sleep so the timeout kills the process holding the output pipe, like apt-get.
_APT_GET_STUB = """#!/bin/bash
case "$APT_STUB_MODE" in
  hang-once)
    if [ ! -f "$APT_STUB_STATE" ]; then touch "$APT_STUB_STATE"; exec sleep 30; fi
    echo "apt-get ok: $*" ;;
  fail) echo "apt-get called"; exit 100 ;;
  hang) exec sleep 30 ;;
esac
"""


def _run_helper(
    tmp_path: Path, mode: str, *, total_seconds: str = "600", dpkg_body: str = "exit 0"
) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    child_path = f"{bin_dir}:/usr/bin:/bin"
    stubs = {
        "apt-get": _APT_GET_STUB,
        "sudo": '#!/bin/bash\nexec "$@"\n',
        "dpkg": f"#!/bin/bash\n{dpkg_body}\n",
    }
    if shutil.which("timeout", path=child_path) is None:  # macOS has no coreutils timeout
        stubs["timeout"] = _TIMEOUT_SHIM
    for name, body in stubs.items():
        stub = bin_dir / name
        stub.write_text(body, encoding="utf-8")
        stub.chmod(0o755)
    script = f'source "{HELPER}"; apt_bounded update "${{apt_opts[@]}}"'
    env = {
        "PATH": child_path,
        "APT_ATTEMPT_SECONDS": "2",
        "APT_TOTAL_SECONDS": total_seconds,
        "APT_RETRY_BASE_SECONDS": "0",
        "APT_STUB_MODE": mode,
        "APT_STUB_STATE": str(tmp_path / "seen"),
    }
    return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=60)


def test_stalled_attempt_is_cut_off_and_retried(tmp_path: Path) -> None:
    result = _run_helper(tmp_path, "hang-once")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "::warning::apt-get update attempt 1 failed or timed out" in result.stdout
    assert "apt-get ok: update -o Acquire::Retries=3" in result.stdout


def test_parent_only_timeout_does_not_disable_child_shim(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(
            shutil,
            "which",
            lambda command, *, path=None: "/parent-only/timeout" if path is None else None,
        )
        result = _run_helper(tmp_path, "hang-once")

    assert (tmp_path / "bin" / "timeout").is_file(), result.stdout + result.stderr
    assert result.returncode == 0, result.stdout + result.stderr


def test_persistent_failure_stops_after_three_attempts(tmp_path: Path) -> None:
    result = _run_helper(tmp_path, "fail")

    assert result.returncode == 1
    assert result.stdout.count("apt-get called") == 3
    # Only the first two failures announce a retry; the third ends with the error.
    assert result.stdout.count("::warning::apt-get update attempt") == 2
    assert "::error::apt-get update failed within the apt time budget" in result.stdout


def test_shared_deadline_stops_retries_before_three_attempts(tmp_path: Path) -> None:
    start = time.monotonic()
    result = _run_helper(tmp_path, "hang", total_seconds="3")

    assert result.returncode == 1
    assert time.monotonic() - start < 20
    assert result.stdout.count("::warning::apt-get update attempt") < 3
    assert "::error::apt-get update failed within the apt time budget" in result.stdout


def test_hanging_dpkg_recovery_is_bounded(tmp_path: Path) -> None:
    start = time.monotonic()
    result = _run_helper(tmp_path, "fail", total_seconds="4", dpkg_body="exec sleep 30")

    assert result.returncode == 1
    assert time.monotonic() - start < 25


@pytest.mark.parametrize("action", ["setup-ffmpeg", "wait-for-postgres"])
@pytest.mark.parametrize("layout", ["classic-and-mirror", "mirror-only", "absent"])
def test_action_preflight_normalizes_active_apt_mirrors(tmp_path: Path, action: str, layout: str) -> None:
    """Run the owning Linux normalization without touching host apt configuration."""
    action_path = HELPER.parent / action / "action.yml"
    steps = yaml.safe_load(action_path.read_text(encoding="utf-8"))["runs"]["steps"]
    linux_script = next(step["run"] for step in steps if "runner.os == 'Linux'" in step.get("if", ""))
    preflight = linux_script[linux_script.index("if [ -d /etc/apt/") :].split('source "', 1)[0]
    apt_dir = tmp_path / "apt"
    apt_dir.mkdir()
    original = "http://azure.archive.ubuntu.com/ubuntu\nhttps://security.ubuntu.com/ubuntu\n"
    normalized = "https://archive.ubuntu.com/ubuntu\nhttps://security.ubuntu.com/ubuntu\n"
    mirror_list = apt_dir / "apt-mirrors.txt"
    if layout != "absent":
        mirror_list.write_text(original, encoding="utf-8")
    if layout == "classic-and-mirror":
        sources_dir = apt_dir / "sources.list.d"
        sources_dir.mkdir()
        for path in [apt_dir / "sources.list", sources_dir / "ubuntu.sources"]:
            path.write_text(original, encoding="utf-8")
        (sources_dir / "microsoft.list").write_text("https://packages.microsoft.com/ubuntu\n", encoding="utf-8")
        (sources_dir / "unrelated.list").write_text("https://example.com/ubuntu\n", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sudo = bin_dir / "sudo"
    # The actions use GNU sed; macOS needs its native in-place spelling for the same expression.
    sed_compat = (
        'if [ "$1" = sed ] && [ "$2" = -i ]; then shift 2; exec /usr/bin/sed -i "" "$@"; fi\n'
        if sys.platform == "darwin"
        else ""
    )
    sudo.write_text("#!/bin/bash\n" + sed_compat + 'exec "$@"\n', encoding="utf-8")
    sudo.chmod(0o755)
    preflight = preflight.replace("/etc/apt", str(apt_dir))
    assert "/etc/apt" not in preflight
    # Execute fixed repository code with test-owned paths and literal arguments.
    result = subprocess.run(
        ["/bin/bash", "-e", "-o", "pipefail", "-c", preflight],
        env={"PATH": f"{bin_dir}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    if layout == "absent":
        assert list(apt_dir.iterdir()) == []
    else:
        assert mirror_list.read_text(encoding="utf-8") == normalized
    if layout == "classic-and-mirror":
        for path in [apt_dir / "sources.list", sources_dir / "ubuntu.sources"]:
            assert path.read_text(encoding="utf-8") == normalized
        assert not (sources_dir / "microsoft.list").exists()
        assert (sources_dir / "unrelated.list").read_text(encoding="utf-8") == "https://example.com/ubuntu\n"


@pytest.mark.parametrize("version", ["18", "18;exit 0"])
def test_requested_pg_tools_are_selected_despite_existing_readiness_client(tmp_path: Path, version: str) -> None:
    """A preinstalled older readiness client cannot bypass the requested backup tools."""
    action = yaml.safe_load((HELPER.parent / "wait-for-postgres/action.yml").read_text())
    script = next(step["run"] for step in action["runs"]["steps"] if step["name"] == "Select versioned client (Linux)")
    client_root = tmp_path / "postgresql"
    client_bin = client_root / "18/bin"
    client_bin.mkdir(parents=True)
    for name in ("pg_dump", "pg_restore"):
        tool = client_bin / name
        tool.write_text("#!/bin/sh\necho PostgreSQL 18\n")
        tool.chmod(0o755)
    github_path = tmp_path / "github-path"
    script = script.replace("/usr/lib/postgresql", str(client_root))
    result = subprocess.run(  # nosec B603 - Run the trusted repository action in isolated fixture paths.
        ["/bin/bash", "-e", "-c", script],
        env={"PATH": "/usr/bin:/bin", "PG_CLIENT_VERSION": version, "GITHUB_PATH": str(github_path)},
        capture_output=True, text=True, timeout=10,
    )
    if version == "18":
        assert result.returncode == 0, result.stdout + result.stderr  # nosec B101 - Client selection must succeed.
        assert github_path.read_text().strip() == str(client_bin)  # nosec B101 - Later jobs must use the matching tools.
    else:
        assert result.returncode != 0  # nosec B101 - Refuse shell syntax in the requested major.
        assert not github_path.exists()  # nosec B101 - Rejected input cannot change downstream PATH.


@pytest.mark.parametrize("mode", ["reset-once", "reset-always", "preinstalled"])
def test_pgdg_key_fetch_retries_resets_before_enrolling_source(tmp_path: Path, mode: str) -> None:
    """Run real curl: a reset may recover, but failed key fetches cannot enroll apt."""
    curl = shutil.which("curl")
    if curl is None:
        pytest.skip("curl is required to exercise the Linux PostgreSQL client installer")
    key = b"isolated PGDG public key fixture\n"
    requests = []

    class KeyHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            if mode != "reset-once" or len(requests) == 1:
                # Abort an established transfer with TCP RST, the hosted curl56 failure.
                linger_format = "hh" if sys.platform == "win32" else "ii"
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack(linger_format, 1, 0))
                self.connection.close()
                self.close_connection = True
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(key)))
            self.end_headers()
            self.wfile.write(key)

        def log_message(self, *args):
            pass

    action = yaml.safe_load((HELPER.parent / "wait-for-postgres/action.yml").read_text())
    script = next(step["run"] for step in action["runs"]["steps"] if step["name"] == "Select versioned client (Linux)")
    client_root = tmp_path / "postgresql"
    client_bin = client_root / "18/bin"
    key_dir = tmp_path / "pgdg"
    source_list = tmp_path / "pgdg.list"
    apt_calls = tmp_path / "apt-calls"
    github_path = tmp_path / "github-path"
    os_release = tmp_path / "os-release"
    os_release.write_text("VERSION_CODENAME=fixture\n", encoding="utf-8")
    tool_body = "#!/bin/sh\necho PostgreSQL 18\n"
    if mode == "preinstalled":
        client_bin.mkdir(parents=True)
        for name in ("pg_dump", "pg_restore"):
            tool = client_bin / name
            tool.write_text(tool_body, encoding="utf-8")
            tool.chmod(0o755)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {
        "sudo": '#!/bin/bash\nexec "$@"\n',
        "apt-get": """#!/bin/bash
printf '%s\\n' "$1" >> "$APT_STUB_CALLS"
if [ "$1" = install ]; then
  mkdir -p "$CLIENT_FIXTURE_BIN"
  for name in pg_dump pg_restore; do
    printf '#!/bin/sh\\necho PostgreSQL 18\\n' > "$CLIENT_FIXTURE_BIN/$name"
    chmod +x "$CLIENT_FIXTURE_BIN/$name"
  done
fi
""",
    }
    if shutil.which("timeout") is None:
        stubs["timeout"] = _TIMEOUT_SHIM
    for name, body in stubs.items():
        stub = bin_dir / name
        stub.write_text(body, encoding="utf-8")
        stub.chmod(0o755)
    server = ThreadingHTTPServer(("127.0.0.1", 0), KeyHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        script = script.replace("/usr/lib/postgresql", str(client_root))
        script = script.replace("/usr/share/postgresql-common/pgdg", str(key_dir))
        script = script.replace("/etc/apt/sources.list.d/pgdg.list", str(source_list))
        script = script.replace("/etc/os-release", str(os_release))
        script = script.replace("${{ github.action_path }}/../apt-bounded.sh", str(HELPER))
        script = script.replace(
            "https://www.postgresql.org/media/keys/ACCC4CF8.asc",
            f"http://127.0.0.1:{server.server_port}/key.asc",
        )
        result = subprocess.run(  # nosec B603 - Trusted action; all writes/commands target isolated fixtures.
            ["/bin/bash", "-e", "-o", "pipefail", "-c", script],
            env={
                "PATH": f"{bin_dir}:{Path(curl).parent}:/usr/bin:/bin",
                "CURL_HOME": str(tmp_path),
                "PG_CLIENT_VERSION": "18",
                "GITHUB_PATH": str(github_path),
                "APT_STUB_CALLS": str(apt_calls),
                "CLIENT_FIXTURE_BIN": str(client_bin),
            },
            capture_output=True, text=True, timeout=20,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    if mode == "reset-always":
        assert result.returncode == 56, result.stdout + result.stderr
        assert requests == ["/key.asc"] * 3
        assert not source_list.exists()
        assert not apt_calls.exists()
        assert not github_path.exists()
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        assert github_path.read_text().strip() == str(client_bin)
        if mode == "reset-once":
            assert requests == ["/key.asc"] * 2
            assert (key_dir / "apt.postgresql.org.asc").read_bytes() == key
            assert source_list.read_text() == (
                f"deb [signed-by={key_dir}/apt.postgresql.org.asc] "
                "https://apt.postgresql.org/pub/repos/apt fixture-pgdg main\n"
            )
            assert apt_calls.read_text().splitlines() == ["update", "install"]
        else:
            assert requests == []
            assert not source_list.exists()
            assert not apt_calls.exists()
