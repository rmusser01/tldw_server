"""Safety controls for the opt-in, loopback-only vector UAT runner."""

import asyncio
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from configparser import ConfigParser
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import psutil
import pytest
import yaml
from Helper_Scripts.Workspaces.vector_acceptance import run as runner
from Helper_Scripts.Workspaces.vector_acceptance.run import scenario


@pytest.fixture(autouse=True)
def _restore_signals() -> Iterator[None]:
    """The runner ignores interruptions during cleanup; the test process must not keep that."""
    previous = {number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGINT)}
    yield
    for number, handler in previous.items():
        signal.signal(number, handler)


def test_provider_ledger_is_mandatory_even_when_tests_pass(tmp_path: Path) -> None:
    """Never count a missing ledger or an unexpected provider call as success."""
    with pytest.raises(FileNotFoundError):
        runner.check_calls(tmp_path, [])
    (tmp_path / "calls").write_text("start\nindex:ok\n", encoding="ascii")
    with pytest.raises(RuntimeError, match="provider"):
        runner.check_calls(tmp_path, [])
    runner.check_calls(tmp_path, ["start", "index:ok"])


def test_acceptance_proves_both_recovery_branches() -> None:
    """Negative controls precede work and restoration precedes paid rebuilding."""
    events = []
    scenario(lambda kind, action: events.append((kind, action)))
    ui = [action for kind, action in events if kind == "ui"]
    assert ui == ["cancel", "fail", "retry", "ready", "restored", "negative", "lost", "rebuild"]
    assert events.index(("ui", "cancel")) < events.index(("oracle", "miss"))
    assert events.index(("ui", "retry")) < events.index(("restart", "ingest")) < events.index(("ui", "ready"))
    controls = [action for kind, action in events if kind == "oracle"]
    assert controls == ["miss", "hit", "hide", "miss", "restore", "hit", "hide", "miss", "rebuilt"]
    assert events[events.index(("ui", "negative")) - 1] == ("oracle", "miss")


HOST_SETTINGS = {"PATH", "VIRTUAL_ENV", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "PYTHONPATH"}
# Each of these otherwise names a file or directory in the checkout.
REDIRECTED = {
    "ACP_AUDIT_DB_PATH",
    "ACP_SESSIONS_DB_PATH",
    "AUDIT_SHARED_DB_PATH",
    "CIRCUIT_BREAKER_REGISTRY_DB_PATH",
    "CODEGRAPH_INDEX_BASE_DIR",
    "DATABASE_URL",
    "EMAIL_MOCK_FILE_PATH",
    "EMBEDDINGS_MODEL_STORAGE_DIR",
    "EMBEDDINGS_STORAGE_ALLOWLIST_ROOT",
    "FILE_STORAGE_PATH",
    "JOBS_AUDIT_DB_PATH",
    "JOBS_DB_PATH",
    "JOBS_WEBHOOKS_CURSOR_PATH",
    "MCP_MODULES_CONFIG",
    "MEDIA_STORAGE_PATH",
    "MODERATION_REVIEW_DB_PATH",
    "MODERATION_RUNTIME_OVERRIDES_FILE",
    "MODERATION_USER_OVERRIDES_FILE",
    "MONITORING_ALERTS_DB",
    "MONITORING_NOTIFY_ALLOWED_DIRS",
    "MONITORING_NOTIFY_FILE",
    "RAG_SEMANTIC_CACHE_DIR",
    "SANDBOX_SNAPSHOT_PATH",
    "SCHEDULER_BASE_PATH",
    "SCHEDULER_DATABASE_URL",
    "SECURITY_ALERT_FILE_PATH",
    "SYSTEM_LOG_FILE_PATH",
    "SYSTEM_OPS_STORE_PATH",
    "TLDW_CONFIG_PROFILES_FILE",
    "TLDW_CONTENT_SQLITE_PATH",
    "TLDW_DB_BACKUP_PATH",
    "USER_DB_BASE_DIR",
    "WATCHLIST_TEMPLATE_DIR",
    "WORKFLOWS_ARTIFACTS_DIR",
}


def test_runtime_requires_private_storage_and_loopback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An opt-in probe cannot load an existing auth store or provider configuration."""
    from Helper_Scripts.Workspaces.vector_acceptance.runtime import build_env

    tmp_path.chmod(0o700)
    monkeypatch.setenv("TLDW_VECTOR_UAT_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="private"):
        build_env()
    (tmp_path / ".vector-uat").touch()
    for n, name in enumerate(("API", "WEB", "CDP"), 1):
        monkeypatch.setenv("TLDW_VECTOR_UAT_" + name, f"http://127.0.0.1:400{n}")
    monkeypatch.setenv("TLDW_VECTOR_UAT_EMBED", "https://example.invalid/v1/embeddings")
    with pytest.raises(ValueError, match="loopback"):
        build_env()
    monkeypatch.setenv("TLDW_VECTOR_UAT_EMBED", "http://127.0.0.1:4004/v1/embeddings")
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    monkeypatch.setenv("JOBS_DB_URL", "postgresql://example.invalid/jobs")
    env = build_env()
    assert "OPENAI_API_KEY" not in env and "JOBS_DB_URL" not in env
    assert Path(env["JOBS_DB_PATH"]).parent == tmp_path
    assert env["JWT_SECRET_KEY"] == build_env()["JWT_SECRET_KEY"]
    assert env["REDIS_ENABLED"] == "false"
    assert env["HOME"] == str(tmp_path)

    # Children inherit nothing else, so a storage setting left out falls back to the checkout.
    assert env.keys() >= REDIRECTED
    config = ConfigParser(interpolation=None)
    config.read(env["TLDW_CONFIG_FILE"])
    settings = {f"{section}.{key}": value for section in config.sections() for key, value in config[section].items()}
    settings |= {name: value for name, value in env.items() if name not in HOST_SETTINGS}
    paths = {
        name: Path(value.removeprefix("sqlite:///"))
        for name, value in settings.items()
        if "http://" not in value
        and name != "Embeddings.embedding_model"
        and ("/" in value or name.upper().endswith(("PATH", "DIR", "_FILE", "_DB", "_HOME", "_CONFIG", "DATABASE_URL")))
    }
    assert paths.keys() >= REDIRECTED
    escaping = {
        name: str(path)
        for name, path in paths.items()
        if not path.is_absolute() or not path.resolve().is_relative_to(tmp_path)
    }
    assert escaping == {}
    assert yaml.safe_load(Path(env["MCP_MODULES_CONFIG"]).read_text(encoding="utf-8")) == {"modules": []}
    assert env["RAG_PAYLOAD_EXEMPLAR_SAMPLING"] == "0"  # This sink refuses paths outside the checkout.
    # Code still comes from this checkout, wherever the runner was started.
    for entry in env["PYTHONPATH"].split(os.pathsep):
        assert Path(entry).is_absolute() and Path(entry).is_dir()


def test_ledger_rejects_unsolicited_and_unfinished_calls(tmp_path: Path) -> None:
    """A successful restart or a query cannot excuse an unrelated charge."""
    from Helper_Scripts.Workspaces.vector_acceptance.run import verify_calls

    ledger = tmp_path / "calls"
    ledger.write_text("start\nindex:ok\n", encoding="ascii")
    with pytest.raises(RuntimeError, match="provider"):
        verify_calls(tmp_path, [], "ingest")
    with pytest.raises(RuntimeError, match="provider"):
        verify_calls(tmp_path, [], "ready")
    expected = verify_calls(tmp_path, [], "retry")
    ledger.write_text("start\nindex:ok\nstart\n", encoding="ascii")
    with pytest.raises(RuntimeError, match="provider"):
        verify_calls(tmp_path, expected, "negative")
    ledger.write_text("start\nindex:ok\nstart\nquery:ok\n", encoding="ascii")
    assert verify_calls(tmp_path, expected, "negative") == ["start", "index:ok", "start", "query:ok"]


INDEXED = ["start", "index:ok"]
QUERIED = ["start", "query:ok"]


@pytest.mark.parametrize(
    ("action", "added"),
    [
        ("create", []),
        ("cancel", []),
        ("fail", ["start", "index:unavailable"]),
        ("retry", INDEXED),
        ("verify", []),
        ("ingest", []),
        ("ready", QUERIED),
        ("hit", QUERIED),
        ("hide", []),
        ("miss", QUERIED),
        ("restore", []),
        ("restored", []),
        ("negative", QUERIED),
        ("lost", []),
        ("rebuild", INDEXED),
        ("rebuilt", QUERIED),
    ],
)
def test_every_action_has_one_exact_provider_cost(tmp_path: Path, action: str, added: list[str]) -> None:
    """Once a receipt exists, neither a missing nor a substituted call is acceptable."""
    ledger = tmp_path / "calls"
    for wrong in ([], INDEXED, QUERIED, ["start", "index:unavailable"], ["start", "index:rejected"]):
        if wrong != added:
            ledger.write_text("\n".join(INDEXED + wrong) + "\n", encoding="ascii")
            with pytest.raises(RuntimeError, match="provider"):
                runner.verify_calls(tmp_path, INDEXED, action)
    ledger.write_text("\n".join(INDEXED + added) + "\n", encoding="ascii")
    assert runner.verify_calls(tmp_path, INDEXED, action) == INDEXED + added


def test_scenario_has_a_known_cost_for_every_action(tmp_path: Path) -> None:
    """The first miss has no receipt, so retrieval must stop before embedding the query."""
    ledger = tmp_path / "calls"
    ledger.touch()
    with pytest.raises(RuntimeError, match="Unknown"):
        runner.verify_calls(tmp_path, [], "surprise")
    failed = ["start", "index:unavailable"]
    ledger.write_text("\n".join(failed) + "\n", encoding="ascii")
    assert runner.verify_calls(tmp_path, failed, "miss") == failed
    actions: list[str] = []
    scenario(lambda _kind, action: actions.append(action))
    assert set(actions) == runner.CALLS.keys() | {"miss"}


def _harness(root: Path, monkeypatch: pytest.MonkeyPatch, body: Callable[[list[str]], None]) -> runner.Run:
    """A runner whose services and child commands are inert, with real accounting."""
    run = object.__new__(runner.Run)
    run.root, run.expected, run.env, run.web_env = root, [], {}, {}
    run.services = {"ingest": SimpleNamespace(poll=lambda: None), "api": SimpleNamespace(poll=lambda: None)}
    (root / "calls").touch()
    monkeypatch.setattr(run, "stop", lambda name: None)
    monkeypatch.setattr(run, "start", lambda name, ready=None: None)
    monkeypatch.setattr(run, "check_storage", lambda: None)
    monkeypatch.setattr(subprocess, "run", lambda cmd, **_: body(cmd))
    return run


def test_open_checkout_storage_in_a_service_group_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The live run proves isolation itself, including for processes a service starts."""
    shared, private = tmp_path / "Databases", tmp_path / "run"
    for directory in (shared, private):
        directory.mkdir()
        (directory / "held.db").touch()
    monkeypatch.setattr(runner, "SHARED_STORAGE", (shared,))
    run = object.__new__(runner.Run)
    hold = "import sys, time; f = open(sys.argv[1]); print('open', flush=True); time.sleep(30)"
    nested = "import subprocess, sys; subprocess.run([sys.executable, '-c', *sys.argv[1:]])"

    def check(*argv: str) -> None:
        """Check one service that holds a file directly or through a child."""
        with subprocess.Popen([sys.executable, "-c", *argv], stdout=subprocess.PIPE, start_new_session=True) as proc:
            try:
                assert proc.stdout is not None and proc.stdout.readline() == b"open\n"
                run.services = {"api": proc}
                run.check_storage()
            finally:
                os.killpg(proc.pid, signal.SIGKILL)

    check(hold, str(private / "held.db"))
    for argv in ((hold,), (nested, hold)):
        with pytest.raises(RuntimeError, match=r"api .*held\.db"):
            check(*argv, str(shared / "held.db"))


def test_storage_is_checked_before_every_step_and_before_the_final_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first step follows startup; steps and the final drain stop services, losing evidence."""
    events: list[str] = []
    run = _harness(tmp_path, monkeypatch, lambda cmd: events.append("step"))
    run.commands, run.api, run.web, run.embed, run.cdp = {}, *["http://127.0.0.1:4001"] * 4
    monkeypatch.setattr(run, "check_storage", lambda: events.append("check"))
    monkeypatch.setattr(run, "stop", lambda name: events.append("stop"))
    run.step("oracle", "hide")
    assert events == ["check", "stop", "stop", "stop", "step"]

    events.clear()
    monkeypatch.setattr(run, "build", lambda: None)
    monkeypatch.setattr(run, "wait", lambda name, ready: None)
    monkeypatch.setattr(runner, "scenario", lambda step: events.append("scenario"))
    # Restored afterwards: execute ignores SIGTERM once it starts cleaning up.
    previous = signal.getsignal(signal.SIGTERM)
    try:
        run.execute()
    finally:
        signal.signal(signal.SIGTERM, previous)
    # The first event is the ingest worker's heartbeat check.
    assert events[:4] == ["step", "scenario", "check", "stop"]


def test_children_do_not_depend_on_the_callers_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Repository-relative defaults and imports must resolve from any starting directory."""
    checkout = Path(__file__).resolve().parents[3]
    seen: list[object] = []
    run = object.__new__(runner.Run)
    run.root, run.expected, run.env, run.web_env, run.provider_env = tmp_path, [], {}, {}, {}
    run.services, run.commands = {}, {"api": [], "web": []}
    (tmp_path / "calls").touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **options: seen.append(options["cwd"]))
    monkeypatch.setattr(subprocess, "run", lambda cmd, **options: seen.append(options["cwd"]))
    run.start("api")
    run.start("web")
    run.services = {}
    run.step("oracle", "restore")
    assert seen == [checkout, checkout / "apps/tldw-frontend", checkout]


def test_webui_is_built_once_for_this_api_before_any_service_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dev server evicts and recompiles routes between steps; a finished build cannot."""
    tmp_path.chmod(0o700)
    for name in ("DIR", "API", "WEB", "EMBED", "CDP"):
        monkeypatch.setenv(f"TLDW_VECTOR_UAT_{name}", "")  # Run overwrites these; restore them afterwards.
    run = runner.Run(tmp_path)
    started: list[tuple[str, list[str], dict[str, str], object]] = []
    code = 1

    def launch(cmd: list[str], **options: object) -> SimpleNamespace:
        """Record a child that has already exited, in case of the build with a chosen code."""
        name = Path(options["stdout"].name).stem  # type: ignore[attr-defined]  # Popen options are untyped here
        started.append((name, cmd, options["env"], options["cwd"]))  # type: ignore[arg-type]  # Popen options are untyped here
        return SimpleNamespace(pid=-1, poll=lambda: code, wait=lambda timeout=None: code)

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(run, "wait", lambda name, ready: None)
    monkeypatch.setattr(run, "start_ingest", lambda: run.start("ingest"))
    monkeypatch.setattr(run, "check_storage", lambda: None)
    monkeypatch.setattr(runner, "scenario", lambda step: None)
    previous = signal.getsignal(signal.SIGTERM)
    try:
        with pytest.raises(RuntimeError, match="build"):
            run.execute()
        assert [name for name, *_ in started] == ["build"]
        started.clear()
        code = 0
        run.execute()
    finally:
        signal.signal(signal.SIGTERM, previous)

    names = [name for name, *_ in started]
    assert names[0] == "build" and names.count("build") == 1
    commands = {name: (cmd, env, cwd) for name, cmd, env, cwd in started}
    build, build_env, build_cwd = commands["build"]
    serve, web_env, web_cwd = commands["web"]
    assert build == ["node", "scripts/build-with-profile.mjs", "--bundler=turbopack"]
    assert serve[:2] == ["./node_modules/.bin/next", "start"]
    assert build_env == web_env and build_cwd == web_cwd == runner.WEB
    # The origin is inlined; the production profile would discard it.
    assert build_env["NEXT_PUBLIC_API_URL"] == run.api
    assert build_env["TLDW_BUILD_PROFILE"] == "development"


@pytest.mark.parametrize(("phase", "children"), [("build", 1), ("serving", 7)])
def test_sigterm_stops_every_service_and_removes_the_run(tmp_path: Path, phase: str, children: int) -> None:
    """A terminated runner must not orphan its services or leave private data behind."""
    driver = """
import sys
import time
from pathlib import Path
from Helper_Scripts.Workspaces.vector_acceptance import run as runner

start = runner.Run.start

def inert(self, name, ready=None):
    self.commands[name] = ["/bin/sh", "-c", "trap 'sleep 0.3; exit' TERM; sleep 60 & wait"]
    building = name == "build" and sys.argv[1] == "build"
    if name == "build" and not building:
        self.commands[name] = ["/bin/sh", "-c", "exit 0"]
    start(self, name)
    print("service", self.services[name].pid, flush=True)
    if building:
        print("waiting", flush=True)

def block(self, name, ready):
    print("waiting", flush=True)
    time.sleep(60)

runner.WEB = Path.cwd()
runner.Run.start, runner.Run.wait = inert, block
runner.Run.start_ingest = lambda self: self.start("ingest")
runner.main()
"""
    checkout = Path(__file__).resolve().parents[3]
    env = {**os.environ, "PYTHONPATH": str(checkout), "TMPDIR": str(tmp_path)}
    proc = subprocess.Popen(
        [sys.executable, "-c", driver, phase], cwd=tmp_path, env=env, stdout=subprocess.PIPE, text=True
    )
    pids: list[int] = []
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.startswith("service"):
                pids.append(int(line.split()[1]))
            elif line.startswith("waiting"):
                break
        assert len(pids) == children and list(tmp_path.iterdir())
        proc.terminate()
        time.sleep(0.5)
        proc.terminate()  # An impatient second signal must not cut the cleanup short.
        assert proc.wait(timeout=20) == 128 + signal.SIGTERM
        assert [pid for pid in pids if psutil.pid_exists(pid)] == []
        assert list(tmp_path.iterdir()) == []
    finally:
        proc.kill()
        proc.communicate()
        for pid in pids:
            with suppress(ProcessLookupError):
                os.killpg(pid, signal.SIGKILL)


def test_stop_reaches_children_of_a_service_that_already_died(tmp_path: Path) -> None:
    """A crashed leader must not leave workers writing into the directory about to be removed."""
    run = object.__new__(runner.Run)
    run.root = tmp_path
    ours = {**os.environ, "TLDW_VECTOR_UAT_DIR": str(tmp_path)}
    foreign = {**os.environ, "TLDW_VECTOR_UAT_DIR": "elsewhere"}
    child = (
        "import subprocess, sys; print(subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],"
        " stdout=subprocess.DEVNULL).pid)"
    )
    pids: list[int] = []
    try:
        for env in (ours, foreign):
            leader = subprocess.Popen(
                [sys.executable, "-c", child], env=env, stdout=subprocess.PIPE, start_new_session=True, text=True
            )
            assert leader.stdout is not None
            pids.append(int(leader.stdout.readline()))
            assert leader.wait(timeout=30) == 0
            run.services = {"web": leader}
            run.stop("web")
            assert run.services == {}
        deadline = time.monotonic() + 10
        while psutil.pid_exists(pids[0]) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not psutil.pid_exists(pids[0])
        # A reused group ID may belong to someone else.
        assert psutil.pid_exists(pids[1])
    finally:
        for pid in pids:
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


def test_stop_tolerates_a_service_that_dies_while_being_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A process group that vanished after the liveness check is already stopped."""
    run = object.__new__(runner.Run)
    run.root = tmp_path
    leader = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    run.services = {"web": leader}
    killpg = os.killpg

    def vanish(pid: int, sig: int) -> None:
        killpg(pid, signal.SIGKILL)
        raise ProcessLookupError

    monkeypatch.setattr(runner.os, "killpg", vanish)
    try:
        run.stop("web")
        assert run.services == {}
        assert leader.returncode == -signal.SIGKILL
    finally:
        leader.kill()
        leader.wait()


def test_one_failed_stop_does_not_orphan_the_other_services(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cleanup reaches every service, ignores a second Ctrl-C, and still reports the failure."""
    run = _harness(tmp_path, monkeypatch, lambda cmd: None)
    run.commands, run.api, run.web, run.embed, run.cdp = {}, *["http://127.0.0.1:4001"] * 4
    stopped: list[str] = []

    def stop(name: str) -> None:
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
        if name == "chrome":
            raise PermissionError
        stopped.append(name)

    def fail() -> None:
        raise RuntimeError("build failed")

    run.services = dict.fromkeys(["provider", "chrome", "web"])
    monkeypatch.setattr(run, "stop", stop)
    monkeypatch.setattr(run, "build", fail)
    with pytest.raises(RuntimeError, match="could not stop chrome") as caught:
        run.execute()
    assert stopped == ["web", "provider"]
    assert "build failed" in str(caught.value.__context__)


def test_step_rejects_a_call_made_between_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A late charge fails before the next action can absorb it into its own delta."""
    ran: list[list[str]] = []
    run = _harness(tmp_path, monkeypatch, ran.append)
    run.step("seed", "verify")
    (tmp_path / "calls").write_text("start\nquery:ok\n", encoding="ascii")
    with pytest.raises(RuntimeError, match="provider"):
        run.step("oracle", "hit")
    assert len(ran) == 1


def test_restart_requires_a_live_replacement_with_its_own_heartbeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cutoff follows the old worker's exit; the new process must outlive the check."""
    events: list[object] = []
    codes: list[int | None] = [None]

    def check(cmd: list[str]) -> None:
        """Stand in for heartbeat.py, recording the cutoff that it receives."""
        assert Path(cmd[1]).name == "heartbeat.py"
        events.append(float(cmd[2]))

    run = _harness(tmp_path, monkeypatch, check)
    run.services["ingest"] = SimpleNamespace(poll=lambda: codes[0])
    monkeypatch.setattr(run, "stop", lambda name: events.append(time.time()))
    monkeypatch.setattr(run, "start", lambda name, ready=None: events.append(time.time()))
    run.step("restart", "ingest")
    assert events[0] <= events[2] <= events[1]

    codes[0] = 1
    with pytest.raises(RuntimeError, match="ingest exited"):
        run.step("restart", "ingest")
    assert len(events) == 5  # Dead on arrival: no wait for a heartbeat that cannot come.

    codes[0] = None
    monkeypatch.setattr(subprocess, "run", lambda cmd, **_: codes.__setitem__(0, 1))
    with pytest.raises(RuntimeError, match="ingest exited"):
        run.step("restart", "ingest")


@pytest.mark.parametrize("error", [subprocess.CalledProcessError, subprocess.TimeoutExpired])
def test_worker_exit_during_its_wait_hides_the_heartbeat_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[subprocess.SubprocessError]
) -> None:
    """The command holds private paths, and an attached exception would print it."""
    codes: list[int | None] = [None]
    commands: list[list[str]] = []

    def die(cmd: list[str]) -> None:
        """The worker exits while heartbeat.py is waiting for it."""
        commands.append(cmd)
        codes[0] = 1
        raise error(1, cmd) if error is subprocess.CalledProcessError else error(cmd, 900)

    run = _harness(tmp_path, monkeypatch, die)
    run.services["ingest"] = SimpleNamespace(poll=lambda: codes[0])
    with pytest.raises(RuntimeError) as failure:
        run.start_ingest()
    assert str(failure.value) == "ingest exited"
    printed = "".join(traceback.format_exception(failure.value))
    (command,) = commands
    assert [part for part in (*command, str(command), error.__name__) if part in printed] == []


@pytest.mark.parametrize(("kind", "action"), [("seed", "verify"), ("oracle", "hit"), ("ui", "fail")])
@pytest.mark.parametrize(
    ("error", "reason"),
    [(subprocess.CalledProcessError, "failed with exit code 3"), (subprocess.TimeoutExpired, "timed out")],
)
def test_a_failed_step_is_named_without_its_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    action: str,
    error: type[subprocess.SubprocessError],
    reason: str,
) -> None:
    """The reason must be clear without printing private paths."""
    commands: list[list[str]] = []

    def fail(cmd: list[str]) -> None:
        """Fail while any simulated outage is in place."""
        commands.append(cmd)
        assert (tmp_path / "unavailable").exists() is (action == "fail")
        raise error(3, cmd) if error is subprocess.CalledProcessError else error(cmd, 900)

    run = _harness(tmp_path, monkeypatch, fail)
    with pytest.raises(RuntimeError) as failure:
        run.step(kind, action)
    assert str(failure.value) == f"{kind} {action} {reason}"
    printed = "".join(traceback.format_exception(failure.value))
    (command,) = commands
    # The message must name the action. "test" is a Playwright argument, but also part of this file's name.
    private = {*command, str(command), error.__name__} - {action, "test"}
    assert [part for part in private if part in printed] == []
    assert not (tmp_path / "unavailable").exists() and run.expected == []


@pytest.mark.parametrize("launch", ["first", "relaunch"])
@pytest.mark.parametrize("registers", [True, False])
def test_every_ingest_launch_waits_for_its_own_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launch: str, registers: bool
) -> None:
    """Until the new worker registers, the server offers no action and an idle page never asks again."""
    events: list[tuple[str, float]] = []

    def command(cmd: list[str]) -> None:
        """Stand in for heartbeat.py and the browser."""
        if Path(cmd[1]).name == "heartbeat.py":
            events.append(("heartbeat", float(cmd[2])))
            if not registers:
                raise subprocess.CalledProcessError(1, cmd)
        elif cmd[1] == "test":
            events.append(("browser", time.time()))
            (tmp_path / "passed-restored").touch()

    def start(name: str, ready: str | None = None) -> None:
        """Record when each service is launched."""
        events.append((name, time.time()))
        run.services[name] = SimpleNamespace(poll=lambda: None)

    run = _harness(tmp_path, monkeypatch, command)
    run.commands, run.api, run.web, run.embed, run.cdp = {}, *["http://127.0.0.1:4001"] * 4
    monkeypatch.setattr(run, "start", start)
    monkeypatch.setattr(run, "stop", lambda name: run.services.pop(name))
    monkeypatch.setattr(run, "build", lambda: None)
    monkeypatch.setattr(run, "wait", lambda name, ready: None)
    monkeypatch.setattr(runner, "scenario", lambda step: events.append(("scenario", time.time())))

    def go() -> None:
        """Launch the worker by the route under test, up to the work that depends on it."""
        if launch == "first":
            run.execute()
        else:
            run.services["clone"] = run.services["api"]
            run.step("oracle", "hide")
            assert run.services == {}
            run.step("ui", "restored")

    previous = signal.getsignal(signal.SIGTERM)
    try:
        if registers:
            go()
        else:
            with pytest.raises(RuntimeError, match="ingest worker did not register") as failure:
                go()
            assert failure.value.__context__ is None  # It would print the heartbeat command.
            if launch == "first":
                assert run.services == {}  # The unready worker was stopped with everything else.
    finally:
        signal.signal(signal.SIGTERM, previous)

    names = [name for name, _ in events]
    times = dict(events)
    assert names.count("ingest") == names.count("heartbeat") == 1
    assert names.index("api") < names.index("ingest") < names.index("heartbeat")
    # The cutoff precedes this launch, so only this worker's presence can satisfy it.
    assert times["api"] <= times["heartbeat"] <= times["ingest"]
    dependent = "scenario" if launch == "first" else "browser"
    assert (dependent in names[names.index("heartbeat") :]) is registers
    assert names.count(dependent) == registers


@contextmanager
def _slow_server(delay: float) -> Iterator[tuple[str, list[float]]]:
    """Answer 200 only after a delay."""
    arrivals: list[float] = []
    released = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - stdlib handler name
            """Count abandoned requests as well as answered ones."""
            arrivals.append(time.monotonic())
            released.wait(delay)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_: object) -> None:
            """Keep test output quiet."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", arrivals
    finally:
        released.set()
        server.shutdown()
        server.server_close()


def test_wait_fails_promptly_when_the_process_exits_mid_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A patient request must not hide a server that has already died."""
    run = _harness(tmp_path, monkeypatch, lambda cmd: None)
    with _slow_server(60) as (url, arrivals):
        run.services["web"] = SimpleNamespace(poll=lambda: 1 if arrivals else None)
        start = time.monotonic()
        with pytest.raises(RuntimeError, match="web unavailable"):
            run.wait("web", url)
        assert time.monotonic() - start < 4


def test_provider_records_arrival_then_the_real_outcome(tmp_path: Path) -> None:
    """Unusable and failed requests are charged too; no request text is recorded."""
    from fastapi.testclient import TestClient
    from Helper_Scripts.Workspaces.vector_acceptance.provider import MODEL, create_app
    from Helper_Scripts.Workspaces.vector_acceptance.seed import QUERY

    ledger = tmp_path / "calls"
    ledger.touch()

    def encode(texts: list[str], **_: object) -> np.ndarray:
        """Success may not be claimed until this returns."""
        assert ledger.read_text(encoding="ascii").splitlines()[-1] == "start"
        if texts == ["broken"]:
            raise RuntimeError("encoder failed")
        return np.ones((len(texts), 384))

    client = TestClient(create_app(tmp_path, SimpleNamespace(encode=encode)), raise_server_exceptions=False)

    def post(status: int, outcome: str, **request: object) -> None:
        """Send one request and require exactly one new pair of entries."""
        ledger.write_text("", encoding="ascii")
        assert client.post("/v1/embeddings", **request).status_code == status
        assert ledger.read_text(encoding="ascii") == f"start\n{outcome}\n"

    post(200, "query:ok", json={"model": MODEL, "texts": [QUERY]})
    post(200, "index:ok", json={"model": f"local_api:{MODEL}", "texts": ["passage"]})
    post(200, "index:ok", json={"model": MODEL, "texts": [QUERY + " "]})
    post(200, "index:ok", json={"model": MODEL, "texts": [QUERY, QUERY]})
    post(400, "query:rejected", json={"model": "other", "texts": [QUERY]})
    post(422, "index:rejected", json={"model": MODEL, "texts": []})
    post(422, "index:rejected", content=b"not json")
    post(500, "index:error", json={"model": MODEL, "texts": ["broken"]})
    (tmp_path / "unavailable").touch()
    post(503, "index:unavailable", json={"model": MODEL, "texts": ["passage"]})
    post(503, "query:unavailable", json={"model": MODEL, "texts": [QUERY]})


@pytest.mark.parametrize(
    ("deployment", "heartbeats", "accepted"),
    [
        ("d" * 64, False, False),
        ("d" * 64, True, True),
        ("e" * 64, True, False),
        (None, False, False),
    ],
    ids=["old-only", "fresh-compatible", "fresh-incompatible", "never-registered"],
)
def test_heartbeat_accepts_only_the_replacement_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deployment: str | None, heartbeats: bool, accepted: bool
) -> None:
    """Presence left by the stopped worker stays live for 60 seconds and proves nothing."""
    from Helper_Scripts.Workspaces.vector_acceptance.heartbeat import replacement_ready

    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.core.workspace_vector_contract import vector_queue

    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    manager = JobManager(tmp_path / "jobs.db", backend="sqlite")
    queue = vector_queue("default")
    launched = now = 1_000_000.0

    def beat() -> None:
        """Refresh this case's worker, if it has one."""
        if deployment:
            manager.register_vector_worker(worker_id="worker", queue=queue, deployment_id=deployment)

    def sleep(seconds: float) -> None:
        """Heartbeats expire at database time, so age the stored row with the injected clock."""
        nonlocal now
        now += seconds
        if heartbeats:
            beat()
        else:
            with manager._vector_store() as store:
                store.execute(
                    "UPDATE workspace_vector_capabilities "
                    "SET heartbeat_at=strftime('%Y-%m-%d %H:%M:%f', heartbeat_at, ?)",
                    (f"-{seconds} seconds",),
                )

    beat()
    # A compatible row is live at once, whichever process wrote it.
    assert manager.vector_worker_available(queue=queue, deployment_id="d" * 64) is (deployment == "d" * 64)
    ready = replacement_ready(manager, queue, "d" * 64, launched, clock=lambda: now, sleep=sleep)
    assert ready is accepted
    assert 61 <= now - launched <= 301
    assert accepted or now - launched >= 300


@pytest.mark.parametrize("readable", [True, False], ids=["loaded", "unreadable"])
def test_oracle_loads_provider_policy_before_its_vector_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, readable: bool
) -> None:
    """The API loads this policy at startup, but the oracle is a separate process that must do it itself."""
    from Helper_Scripts.Workspaces.vector_acceptance import oracle

    from tldw_Server_API.app.core.DB_Management import media_vector_publication
    from tldw_Server_API.app.core.DB_Management.media_db import api as media_api
    from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides as overrides
    from tldw_Server_API.app.core.RAG.rag_service import database_retrievers as retrieval

    events: list[tuple[str, object]] = []

    class Repo:
        """Stand in for the AuthNZ table only; the policy cache and its checks are real."""

        def __init__(self, pool: object) -> None:
            """Accept the unused pool."""

        async def list_overrides(self) -> list[dict[str, object]]:
            """Report no overrides, or a store that cannot be read."""
            events.append(("load", asyncio.get_running_loop()))
            if not readable:
                raise RuntimeError("store unavailable")
            return []

    async def pool() -> object:
        """Open no real AuthNZ store."""
        return object()

    async def retrieve(query: str, *, alpha: float, allowed_media_ids: list[int]) -> list[object]:
        """Apply the policy where a real vector query does: after FTS, before the provider call."""
        if alpha == 0:
            return [SimpleNamespace(id=1, content="marker", metadata={"retrieval_mode": "fts"})]
        overrides.capture_provider_override_call_snapshot("local_api").enforce(oracle.MODEL, allowlist=True)
        events.append(("query", asyncio.get_running_loop()))
        return []

    store = object.__new__(retrieval.ChromaDBAdapter)
    store.config = SimpleNamespace(user_id="2")
    monkeypatch.setattr(store, "_embedding_config", lambda: {"USER_DB_BASE_DIR": str(tmp_path)}, raising=False)
    retriever = SimpleNamespace(vector_store=store, retrieve_hybrid=retrieve)
    monkeypatch.setattr(retrieval, "MediaDBRetriever", lambda *_, **__: retriever)
    monkeypatch.setattr(media_vector_publication, "read_publication_state", lambda *_, **__: ({}, {}, None))
    monkeypatch.setattr(media_api, "read_vector_snapshot", lambda *_: None)
    monkeypatch.setattr(oracle, "check_route", lambda: None)
    monkeypatch.setattr(oracle, "physical_check", lambda *_: None)
    monkeypatch.setattr(overrides, "get_db_pool", pool)
    monkeypatch.setattr(overrides, "AuthnzLLMProviderOverridesRepo", Repo)
    monkeypatch.setattr(overrides, "_OVERRIDE_CACHE_HEALTHY", False)
    data = {"recipient": {"id": 2}, "media_id": 1, "query": "marker", "marker": "marker"}

    def probe() -> dict[str, object]:
        """Use one event loop, as the oracle does."""
        return asyncio.run(oracle.probe("miss", tmp_path, data, None, tmp_path / "2" / "chroma"))

    if readable:
        assert probe()["vector_hits"] == 0
        assert [name for name, _ in events] == ["load", "query"]
        assert events[0][1] is events[1][1]
    else:
        with pytest.raises(overrides.LLMProviderOverridesRefreshError):
            probe()
        assert "query" not in [name for name, _ in events]
