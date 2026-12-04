"""Offline regressions for the isolated live harness; never invoke Docker."""

import importlib.util
import json
import signal
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from subprocess import TimeoutExpired  # nosec B404
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol import stdio_client
from tldw_Server_API.app.core.Agent_Client_Protocol.macro_runtime_eligibility import REQUIRED_CHECKS


def _harness():
    from tldw_Server_API.tests.Chat_Macros import acp_proof_helpers

    return acp_proof_helpers


def test_bridge_module_imports_from_container_mount(monkeypatch):
    h = _harness()
    spec = importlib.util.spec_from_file_location("mounted_proof", h.__file__)
    mounted = importlib.util.module_from_spec(spec)
    mounted.__file__ = "/probe/harness.py"
    monkeypatch.setitem(sys.modules, spec.name, mounted)

    spec.loader.exec_module(mounted)

    assert callable(mounted._bridge)


def test_receipt_is_not_visible_until_synced_and_cannot_be_replaced(tmp_path, monkeypatch):
    h = _harness()
    receipt = tmp_path / "container-id"

    def fail_sync(_fd):
        raise OSError("synthetic sync failure")

    with monkeypatch.context() as patch:
        patch.setattr(h.os, "fsync", fail_sync)
        with pytest.raises(OSError, match="synthetic sync failure"):
            h._write_new(receipt, "first")

    assert not receipt.exists()
    h._write_new(receipt, "first")
    with pytest.raises(FileExistsError):
        h._write_new(receipt, "replacement")
    assert receipt.read_text() == "first"


def test_direct_worker_drops_inherited_environment_before_dispatch(tmp_path, monkeypatch):
    h = _harness()
    env = {
        h.DOCKER_ENV: "/trusted/docker",
        h.SOCKET_ENV: "/trusted/socket",
        h.RUNNER_PIN_ENV: "a" * 64,
        "DOCKER_CONTEXT": "unexpected",
        "JOBS_DB_URL": "unexpected",
        "PROVIDER_KEY": "unexpected",
    }
    monkeypatch.setattr(h.os, "environ", env)
    monkeypatch.setattr(h.sys, "dont_write_bytecode", h.sys.dont_write_bytecode)
    seen = []

    async def worker(root):
        assert root == tmp_path
        seen.append(dict(h.os.environ))

    monkeypatch.setattr(h, "run_proof_worker", worker)
    h._worker_main(tmp_path)

    assert len(seen) == 1
    assert not {"DOCKER_CONTEXT", "JOBS_DB_URL", "PROVIDER_KEY"} & seen[0].keys()
    assert seen[0]["TLDW_CONFIG_FILE"] == str(tmp_path / "config.txt")


@pytest.mark.parametrize("interrupt", [TimeoutExpired("synthetic-worker", 100), KeyboardInterrupt()])
def test_aborted_worker_kills_group_then_reaps_before_recovery(tmp_path, monkeypatch, interrupt):
    h = _harness()
    root = tmp_path / "evidence.json.work"
    docker = FakeDocker(root)
    events = []
    for key in (h.DOCKER_ENV, h.SOCKET_ENV, h.RUNNER_PIN_ENV):
        monkeypatch.setenv(key, "synthetic")
    monkeypatch.setattr(h, "_stage_assets", lambda _root: {})
    monkeypatch.setattr(h.Docker, "from_environment", lambda _root: docker)

    class Worker:
        pid = 12345

        def __init__(self, _args, *, start_new_session, **_kwargs):
            assert start_new_session is True
            h._create_container(root, docker)

        def wait(self, timeout):
            if not events:
                events.append("interrupted")
                raise interrupt
            assert events[-1] == "group stopped"
            events.append("worker reaped")
            return -signal.SIGKILL

    def killpg(pid, sig):
        assert (pid, sig) == (Worker.pid, signal.SIGKILL)
        events.append("group stopped")

    def reconcile(proof_root):
        assert events[-1] == "worker reaped"
        events.append("reconciled")
        return h._reconcile_locked(proof_root, docker)

    monkeypatch.setattr(h.subprocess, "Popen", Worker)
    monkeypatch.setattr(h.os, "killpg", killpg)
    monkeypatch.setattr(h, "reconcile_runtime", reconcile)

    evidence = tmp_path / "evidence.json"
    assert h.run_runtime_proof("opencode", evidence) == dict.fromkeys(REQUIRED_CHECKS, False)
    assert events == ["interrupted", "group stopped", "worker reaped", "reconciled"]
    assert json.loads(evidence.read_text())["observations"]["container_absent"] is True


class FakeDocker:
    def __init__(self, root, *, acknowledge=True):
        self.root = root
        self.acknowledge = acknowledge
        self.identity = "a" * 64
        self.label = None
        self.name = None
        self.exists = False
        self.calls = []
        self.keep_after_remove = False

    def run(self, *args):
        h = _harness()
        self.calls.append(args)
        if args[0] == "info":
            return "test-daemon"
        if args[0] == "create":
            receipt = json.loads((self.root / "runtime.json").read_text())
            self.name = args[args.index("--name") + 1]
            key, self.label = args[args.index("--label") + 1].split("=", 1)
            assert key == h.OPERATION_LABEL
            assert receipt["operation_id"] == self.label
            assert receipt["container_name"] == self.name
            self.exists = True
            if not self.acknowledge:
                raise h.ProofBlocked("docker_command_failed")
            return self.identity
        if args[:2] == ("image", "inspect"):
            return f"linux/arm64 {h.PYTHON_IMAGE}"
        if args[:2] == ("container", "ls"):
            selector = args[args.index("--filter") + 1]
            if self.exists and selector in {f"name=^/{self.name}$", f"id={self.identity}"}:
                return self.identity
            return ""
        if args[:2] == ("container", "inspect"):
            assert args[-1] == self.identity and self.exists
            return json.dumps([self.identity, f"/{self.name}", h.PYTHON_IMAGE, self.label])
        if args[:3] == ("container", "rm", "--force"):
            assert args[-1] == self.identity
            assert (self.root / "container-id").read_text().strip() == self.identity
            self.exists = self.keep_after_remove
            return self.identity
        pytest.fail(f"Unexpected fake Docker call: {args!r}")


def test_missing_opt_in_writes_blocked_evidence_without_touching_docker(tmp_path, monkeypatch):
    h = _harness()
    monkeypatch.delenv("TLDW_ACP_PROOF_ASSETS", raising=False)
    monkeypatch.setattr(h, "_run_worker_process", lambda *_: pytest.fail("worker launched"))
    evidence = tmp_path / "evidence.json"

    assert h.run_runtime_proof("opencode", evidence) == dict.fromkeys(REQUIRED_CHECKS, False)
    payload = json.loads(evidence.read_text())
    assert payload["status"] == "blocked"
    assert payload["reason"] == "configuration_missing"
    assert not (tmp_path / "evidence.json.work" / "runtime.json").exists()


def test_changed_asset_does_not_launch_or_enter_the_proof_snapshot(tmp_path, monkeypatch):
    h = _harness()
    source = tmp_path / "source"
    (source / "opencode-1.19.6").mkdir(parents=True)
    (source / "opencode-1.19.6" / "opencode").write_bytes(b"synthetic wrong asset")
    monkeypatch.setenv(h.ASSETS_ENV, str(source))
    monkeypatch.setenv(h.RUNNER_PIN_ENV, "a" * 64)
    monkeypatch.setattr(h.Docker, "from_environment", lambda _root: None)
    monkeypatch.setattr(h, "_run_worker_process", lambda *_: pytest.fail("worker launched"))
    evidence = tmp_path / "evidence.json"

    assert h.run_runtime_proof("opencode", evidence) == dict.fromkeys(REQUIRED_CHECKS, False)
    assert json.loads(evidence.read_text())["reason"] == "asset_identity_mismatch"
    assert not (tmp_path / "evidence.json.work" / "assets").exists()


def test_launch_is_one_local_readonly_stdio_container(tmp_path):
    h = _harness()
    docker = FakeDocker(tmp_path)
    assert h._create_container(tmp_path, docker) == docker.identity
    create = next(call for call in docker.calls if call[0] == "create")
    for flag, value in {
        "--platform": "linux/arm64",
        "--network": "none",
        "--pull": "never",
        "--user": "65532:65532",
        "--cap-drop": "ALL",
        "--log-driver": "none",
    }.items():
        assert create[create.index(flag) + 1] == value
    assert "--read-only" in create and "--interactive" in create
    assert "--rm" not in create and "--privileged" not in create
    assert all(create[i + 1].endswith(",readonly") for i, value in enumerate(create) if value == "--mount")
    assert h.PYTHON_IMAGE in create


def test_lost_create_ack_recovers_exact_id_but_never_launches_again(tmp_path):
    h = _harness()
    docker = FakeDocker(tmp_path, acknowledge=False)
    with pytest.raises(h.ProofBlocked, match="docker_command_failed"):
        h._create_container(tmp_path, docker)
    assert not (tmp_path / "container-id").exists()

    with pytest.raises(h.RuntimeRecoveryRequired):
        h._create_container(tmp_path, docker)
    assert h.reconcile_runtime(tmp_path, docker) == docker.identity
    assert sum(call[0] == "create" for call in docker.calls) == 1
    assert ("container", "rm", "--force", docker.identity) in docker.calls


@pytest.mark.parametrize("change", ["no_identity", "wrong_label", "wrong_daemon", "still_present"])
def test_no_absence_claim_without_verified_identity_and_absence(tmp_path, change):
    h = _harness()
    docker = FakeDocker(tmp_path, acknowledge=False)
    with pytest.raises(h.ProofBlocked):
        h._create_container(tmp_path, docker)
    if change == "no_identity":
        docker.exists = False
    elif change == "wrong_label":
        docker.label = "foreign-operation"
    elif change == "wrong_daemon":
        original = docker.run
        docker.run = lambda *args: "other-daemon" if args[0] == "info" else original(*args)
    else:
        docker.keep_after_remove = True

    with pytest.raises(h.RuntimeRecoveryRequired):
        h.reconcile_runtime(tmp_path, docker)
    if change != "still_present":
        assert not any(call[:2] == ("container", "rm") for call in docker.calls)


def test_known_id_absence_is_rechecked_and_replacement_is_not_touched(tmp_path):
    h = _harness()
    docker = FakeDocker(tmp_path)
    original_id = h._create_container(tmp_path, docker)
    assert h.reconcile_runtime(tmp_path, docker) == original_id
    docker.identity = "b" * 64
    docker.exists = True
    docker.calls.clear()

    with pytest.raises(h.RuntimeRecoveryRequired):
        h.reconcile_runtime(tmp_path, docker)
    assert not any(call[:2] == ("container", "rm") for call in docker.calls)


def test_worker_timeout_reconciles_without_relaunching_or_passing_the_gate(tmp_path, monkeypatch):
    h = _harness()
    evidence = tmp_path / "evidence.json"
    docker = FakeDocker(tmp_path / "evidence.json.work")
    monkeypatch.setattr(h, "_stage_assets", lambda _root: {})
    monkeypatch.setattr(h.Docker, "from_environment", lambda _root: docker)

    def lose_worker(root):
        h._create_container(root, docker)
        raise TimeoutExpired("synthetic-worker", 0)

    monkeypatch.setattr(h, "_run_worker_process", lose_worker)

    assert h.run_runtime_proof("opencode", evidence) == dict.fromkeys(REQUIRED_CHECKS, False)
    assert json.loads(evidence.read_text())["observations"]["container_absent"] is True
    assert h.run_runtime_proof("opencode", evidence) == dict.fromkeys(REQUIRED_CHECKS, False)
    assert sum(call[0] == "create" for call in docker.calls) == 1


def test_unknown_create_after_interrupt_reports_private_recovery_path(tmp_path, monkeypatch):
    h = _harness()
    evidence = tmp_path / "evidence.json"
    docker = FakeDocker(tmp_path / "evidence.json.work", acknowledge=False)
    monkeypatch.setattr(h, "_stage_assets", lambda _root: {})
    monkeypatch.setattr(h.Docker, "from_environment", lambda _root: docker)

    def lose_worker(root):
        with pytest.raises(h.ProofBlocked):
            h._create_container(root, docker)
        docker.exists = False
        raise KeyboardInterrupt

    monkeypatch.setattr(h, "_run_worker_process", lose_worker)

    assert h.run_runtime_proof("opencode", evidence) == dict.fromkeys(REQUIRED_CHECKS, False)
    payload = json.loads(evidence.read_text())
    assert payload["reason"] == "runtime_recovery_required"
    assert payload["recovery_directory"] == "evidence.json.work"
    assert payload["observations"]["container_absent"] is False


@pytest.mark.parametrize("failure", ["initialize", "session/new", "session/prompt"])
async def test_runner_reports_only_primary_protocol_phase(tmp_path, monkeypatch, failure):
    h = _harness()
    docker = FakeDocker(tmp_path)
    docker.binary = Path("/trusted/docker")
    docker.args = []
    observations = dict.fromkeys(h.OBSERVATIONS, False)
    raw = "synthetic provider text must not enter proof evidence"

    class Client:
        def __init__(self, **_kwargs):
            pass

        async def start(self):
            pass

        async def close(self):
            raise OSError(raw)

        async def call(self, method, _params, **_kwargs):
            if method in {failure, "session/close"}:
                raise stdio_client.ACPResponseError(raw, error={"message": raw})
            if method == "initialize":
                return SimpleNamespace(
                    result={
                        "protocolVersion": 1,
                        "agentInfo": {
                            "name": "tldw-agent-runner",
                            "version": "0.1.0",
                        },
                    }
                )
            return SimpleNamespace(result={"sessionId": "synthetic-session"})

    monkeypatch.setattr(stdio_client, "ACPStdioClient", Client)
    phase = {
        "initialize": "runner_initialize_failed",
        "session/new": "runner_session_new_failed",
        "session/prompt": "runner_prompt_failed",
    }[failure]
    with pytest.raises(h.ProofBlocked, match=f"^{phase}$"):
        async with h._runner(tmp_path, docker, observations) as (client, session_id):
            receipt = json.loads((tmp_path / "session.json").read_text())
            assert receipt == {"session_id": session_id}
            await client.call("session/prompt", {"sessionId": session_id})

    assert observations["runner_close_ack"] is False
    assert observations["container_absent"] is True


async def test_real_jobs_worker_consumes_once_without_promoting_fake_session(tmp_path, monkeypatch):
    h = _harness()
    docker = FakeDocker(tmp_path)
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "harness.py").write_bytes(Path(h.__file__).read_bytes())
    monkeypatch.setattr(h, "_validate_assets", lambda _assets: {})
    monkeypatch.setattr(h.Docker, "from_environment", lambda _root: docker)
    entered = []

    @asynccontextmanager
    async def fake_runner(root, _docker, _observations):
        assert (root / "jobs.db").is_file()
        entered.append(True)
        yield None, "fake-session"

    async def fake_session(_client, session_id):
        assert session_id == "fake-session"

    monkeypatch.setattr(h, "_runner", fake_runner)
    await h.run_proof_worker(tmp_path, on_session=fake_session)
    assert json.loads((tmp_path / "worker-result.json").read_text())["observations"]["jobs_completed"] is True
    await h.run_proof_worker(tmp_path, on_session=fake_session)
    result = json.loads((tmp_path / "worker-result.json").read_text())
    assert entered == [True]
    assert result["reason"] == "runtime_recovery_required"
    assert result["observations"]["synthetic_text_received"] is False


async def test_jobs_worker_routes_the_created_session_through_the_authenticated_api(tmp_path, monkeypatch):
    h = _harness()
    docker = FakeDocker(tmp_path)
    client = object()
    (tmp_path / "assets").mkdir()
    monkeypatch.setattr(h, "_validate_assets", lambda _assets: {})
    monkeypatch.setattr(h.Docker, "from_environment", lambda _root: docker)

    @asynccontextmanager
    async def fake_runner(_root, _docker, _observations):
        yield client, "existing-session"

    async def authenticated_turn(root, owned_client, session_id, *, job_owner_id):
        assert (root, owned_client, session_id) == (tmp_path, client, "existing-session")
        assert job_owner_id == 1
        return {"authenticated_api_attach": True, "authenticated_api_prompt": True}

    monkeypatch.setattr(h, "_runner", fake_runner)
    monkeypatch.setattr(h, "_authenticated_turn", authenticated_turn, raising=False)
    await h.run_proof_worker(tmp_path)

    result = json.loads((tmp_path / "worker-result.json").read_text())
    assert result["observations"]["jobs_completed"] is True
    assert result["observations"]["authenticated_api_attach"] is True
    assert result["observations"]["authenticated_api_prompt"] is True


@pytest.mark.parametrize("late", [False, True])
async def test_real_turn_probe_requires_all_text_before_response_frame(late):
    h = _harness()

    class Client:
        def set_notification_handler(self, handler):
            self.handler = handler

        async def call(self, method, _params, *, on_response_received=None):
            assert method == "session/prompt"
            for index, text in enumerate(h.TEXT):
                if index and late and on_response_received:
                    on_response_received()
                await self.handler(
                    SimpleNamespace(
                        method="session/update",
                        params={
                            "sessionId": "synthetic",
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": text},
                            },
                        },
                    )
                )
            if not late and on_response_received:
                on_response_received()
            return SimpleNamespace(result={"stopReason": "end_turn"})

    if late:
        with pytest.raises(h.ProofBlocked, match="unexpected_synthetic_turn"):
            await h._text_probe(Client(), "synthetic")
    else:
        await h._text_probe(Client(), "synthetic")
