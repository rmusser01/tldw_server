"""Exercise the Docker startup gate against the in-memory host firewall."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Sandbox import network_policy as policy
from tldw_Server_API.app.core.Sandbox.models import RunPhase, RunSpec, RuntimeType
from tldw_Server_API.app.core.Sandbox.runners import docker_runner as docker
from tldw_Server_API.tests.sandbox.test_network_policy_enforcement_path import Firewall

pytestmark = pytest.mark.unit


class Host:
    """Model only Docker lifecycle operations and delegate host rules to Firewall."""

    def __init__(self):
        self.firewall = Firewall()
        self.original = deepcopy(self.firewall.chains)
        self.addresses = {"alpha": "172.18.0.2", "beta": "172.19.0.2"}
        self.networks: set[str] = set()
        self.containers: dict[str, list[str]] = {}
        self.released: list[str] = []
        self.waiting = threading.Event()
        self.finish = threading.Event()
        self.finish.set()

    def output(self, args, **kwargs):
        if args[:2] == ["docker", "create"]:
            run = args[args.index("--name") + 1].removeprefix("tldw-sbx-")
            self.containers[run] = args
            return run
        if args[:2] == ["docker", "inspect"]:
            run = args[2]
            return json.dumps({f"tldw_sbx_{run}": {"IPAddress": self.addresses[run]}})
        if args[:2] == ["docker", "image"]:
            return "sha256:mock"
        return self.firewall.output(args, **kwargs)

    def call(self, args, **kwargs):
        if args[:2] == ["docker", "exec"]:
            self.released.append(args[2])
        elif args[:3] == ["docker", "rm", "-f"]:
            del self.containers[args[3]]
        elif args[:2] != ["docker", "start"]:
            pytest.fail(f"unexpected call {args!r}")
        return 0

    def run(self, args, **kwargs):
        if args[:3] == ["docker", "network", "create"]:
            self.networks.add(args[-1])
        elif args[:3] == ["docker", "network", "rm"]:
            self.networks.remove(args[-1])
        elif args[:2] == ["docker", "wait"]:
            if args[2] == "alpha":
                self.waiting.set()
                if not self.finish.wait(10):
                    pytest.fail("run never released")
        else:
            return self.firewall.run(args, **kwargs)
        return SimpleNamespace(returncode=0, stdout="0")


def assert_clean(host: Host) -> None:
    assert not host.containers
    assert not host.networks
    assert host.firewall.chains == host.original
    assert not docker.DockerRunner._active_cid
    assert not docker.DockerRunner._active_logs
    assert not docker.DockerRunner._egress_net
    assert not docker.DockerRunner._egress_label


@pytest.fixture
def host(monkeypatch, tmp_path):
    host = Host()
    monkeypatch.setenv("TLDW_SANDBOX_DOCKER_FAKE_EXEC", "0")
    monkeypatch.setenv("TLDW_SANDBOX_DOCKER_AVAILABLE", "1")
    monkeypatch.setenv("SANDBOX_EGRESS_ENFORCEMENT", "true")
    monkeypatch.setenv("SANDBOX_EGRESS_GRANULAR_ENFORCEMENT", "true")
    monkeypatch.setenv("SANDBOX_EGRESS_ALLOWLIST", "192.0.2.10")
    monkeypatch.setattr(policy, "_EGRESS_LOCK_PATH", tmp_path / "host.lock")
    for name in ("_active_cid", "_active_logs", "_egress_net", "_egress_label"):
        monkeypatch.setattr(docker.DockerRunner, name, {})
    for name in (
        "_resolve_cgroup_cpu_file_by_cid",
        "_read_cgroup_cpu_time_sec_by_cid",
        "_read_cgroup_mem_peak_mb_by_cid",
        "_docker_version",
    ):
        monkeypatch.setattr(docker.DockerRunner, name, Mock(return_value=None))
    monkeypatch.setattr(docker, "get_hub", Mock(return_value=Mock(get_log_bytes=lambda _: 0)))
    monkeypatch.setattr(docker.subprocess, "check_output", host.output)
    monkeypatch.setattr(docker.subprocess, "check_call", host.call)
    monkeypatch.setattr(docker.subprocess, "run", host.run)
    monkeypatch.setattr(docker.subprocess, "Popen", Mock())
    monkeypatch.setattr(docker, "drain_process_output", Mock(return_value=0))
    return host


def start(name="alpha"):
    spec = RunSpec(None, RuntimeType.docker, "image", ["workload"], network_policy="allowlist")
    return docker.DockerRunner().start_run(name, spec)


def test_invalid_command_leaves_no_network(host):
    with pytest.raises(RuntimeError, match="No command"):
        docker.DockerRunner().start_run(
            "alpha", RunSpec(None, RuntimeType.docker, "image", [], network_policy="allowlist")
        )
    assert_clean(host)


def test_network_creation_failure_cleans_staging_but_keeps_foreign_bridge(host, monkeypatch, tmp_path):
    host.networks.add("tldw_sbx_alpha")
    staged = docker.tempfile.TemporaryDirectory(dir=tmp_path)
    monkeypatch.setattr(docker.tempfile, "TemporaryDirectory", Mock(return_value=staged))

    def conflict(args, **kwargs):
        if args[:3] == ["docker", "network", "create"]:
            raise OSError("network already exists")
        return host.run(args, **kwargs)

    monkeypatch.setattr(docker.subprocess, "run", conflict)
    spec = RunSpec(
        None, RuntimeType.docker, "image", ["workload"], network_policy="allowlist", files_inline=[("a.txt", b"test")]
    )
    with pytest.raises(RuntimeError, match="dedicated IPv4 network"):
        docker.DockerRunner().start_run("alpha", spec)
    assert not Path(staged.name).exists()
    assert host.networks == {"tldw_sbx_alpha"}
    assert not host.containers


@pytest.mark.parametrize("failure", [PermissionError, ValueError])
def test_docker_create_error_reclaims_bridge(host, monkeypatch, failure):
    launch = Mock(side_effect=failure("cannot launch"))
    monkeypatch.setattr(docker.subprocess, "check_output", launch)
    with pytest.raises((OSError, ValueError), match="cannot launch"):
        start()
    assert launch.call_args.kwargs["stderr"] == docker.subprocess.DEVNULL
    assert_clean(host)


def test_failed_termination_retains_ownership_without_admission(host, monkeypatch):
    host.addresses["alpha"] = ""

    def fail_removal(args, **kwargs):
        if args[:3] == ["docker", "rm", "-f"]:
            raise OSError("daemon unavailable")
        return host.call(args, **kwargs)

    monkeypatch.setattr(docker.subprocess, "check_call", fail_removal)
    status = start()
    assert status.message == "backend_termination_unconfirmed"
    assert not host.released
    assert docker.DockerRunner._active_cid == {"alpha": "alpha"}
    assert docker.DockerRunner._egress_net == {"alpha": "tldw_sbx_alpha"}
    assert host.networks == {"tldw_sbx_alpha"}


@pytest.mark.parametrize("failure", ["ip", "expand", "fallback", "readback"])
def test_provisioning_failure_never_releases_workload(host, monkeypatch, failure):
    if failure == "ip":
        host.addresses["alpha"] = ""
    elif failure == "expand":
        monkeypatch.setattr(docker, "expand_allowlist_to_targets", Mock(side_effect=ValueError("unavailable")))
    elif failure == "fallback":
        host.firewall.fallback = True
        host.firewall.fail_jump = True
    else:
        host.firewall.omit_drop = True

    with pytest.raises(RuntimeError, match="egress allowlist setup failed"):
        start()

    assert not host.released
    assert_clean(host)


@pytest.mark.parametrize("fallback", [False, True])
def test_verified_policy_precedes_release_and_survives_peer_cleanup(host, monkeypatch, fallback):
    host.firewall.fallback = fallback
    reading = threading.Event()
    resume = threading.Event()
    output = host.firewall.output

    def delay_readback(*args, **kwargs):
        snapshot = output(*args, **kwargs)
        if "tldw-run-alpha" in snapshot and not reading.is_set():
            reading.set()
            if not resume.wait(10):
                pytest.fail("readback never released")
        return snapshot

    monkeypatch.setattr(host.firewall, "output", delay_readback)
    host.finish.clear()
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(start)
        try:
            assert reading.wait(10)
            command = host.containers["alpha"][-1]
            assert command.index("while [ ! -f /tmp/tldw-egress-ready ]") < command.index("exec workload")
            assert not host.released
            resume.set()
            assert host.waiting.wait(10)
            assert host.released == ["alpha"]
            installed = deepcopy(host.firewall.chains)
            assert start("beta").phase == RunPhase.completed
            assert host.released == ["alpha", "beta"]
            assert host.firewall.chains == installed
            assert host.networks == {"tldw_sbx_alpha"}
            for entry in ("INPUT", "FORWARD"):
                assert host.firewall.verdict(entry, host.addresses["alpha"], "192.0.2.10") == "ACCEPT"
                assert host.firewall.verdict(entry, host.addresses["alpha"], "192.0.2.11") == "DROP"
        finally:
            resume.set()
            host.finish.set()
        assert first.result().phase == RunPhase.completed
    assert_clean(host)
