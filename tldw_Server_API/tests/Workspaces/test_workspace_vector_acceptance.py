"""Safety controls for the opt-in, loopback-only vector UAT runner."""

import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from Helper_Scripts.Workspaces.vector_acceptance import run as runner
from Helper_Scripts.Workspaces.vector_acceptance.run import scenario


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
    monkeypatch.setattr(subprocess, "run", lambda cmd, **_: body(cmd))
    return run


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


@contextmanager
def _slow_server(delay: float) -> Iterator[tuple[str, list[float]]]:
    """Answer 200 only after a delay, like the first compile of a Next route."""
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


def test_web_warmup_waits_for_one_slow_compile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Abandoning a compile after five seconds restarts it until the cap is spent."""
    run = _harness(tmp_path, monkeypatch, lambda cmd: None)
    run.services["web"] = SimpleNamespace(poll=lambda: None)
    with _slow_server(6) as (url, arrivals):
        run.wait("web", url)
    assert len(arrivals) == 1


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
    assert 61 <= now - launched <= 121
    assert accepted or now - launched >= 120
