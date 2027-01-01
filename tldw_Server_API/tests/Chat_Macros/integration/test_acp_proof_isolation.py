"""Offline guardrails for the ACP Landlock proof launcher."""

from __future__ import annotations

import ast
import ctypes
import errno
import json
import os
import socket
import subprocess  # nosec B404
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _isolation():
    from tldw_Server_API.tests.Chat_Macros import acp_proof_isolation

    return acp_proof_isolation


# Container's private tmpfs prefix used in literal test expectations.
_CONTAINER_TMP = "/tmp"  # nosec B108


def _complete_evidence(abi: int = 4) -> dict[str, int | bool]:
    return {
        "landlock_abi": abi,
        "unrelated_read_denied": True,
        "unrelated_write_denied": True,
        "unrelated_truncate_denied": True,
        "unrelated_create_denied": True,
        "unrelated_remove_denied": True,
        "workspace_write_denied": True,
        "unrelated_exec_denied": True,
        "shell_exec_denied": True,
        "workspace_list_allowed": True,
        "runtime_scratch_write_allowed": True,
        "other_tcp_connect_denied": True,
        "tcp_bind_denied": True,
        "other_tcp_bind_denied": True,
        "external_port_landlock_denied": True,
        "external_egress_denied": True,
        "provider_tcp_connect_allowed": True,
    }


def test_isolation_module_uses_only_python_stdlib_and_imports_standalone():
    isolation = _isolation()
    module_path = Path(isolation.__file__)
    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))

    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            assert node.module is not None
            imported_roots.add(node.module.split(".")[0])

    assert imported_roots <= sys.stdlib_module_names
    assert "tldw_Server_API" not in imported_roots

    # Also verify standalone import in isolated Python mode (-IB), matching the container probe invocation.
    probe = (
        "import importlib.util, sys; "
        "spec = importlib.util.spec_from_file_location('isolation', sys.argv[1]); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "assert hasattr(mod, 'main')"
    )
    result = subprocess.run(  # nosec B603
        [sys.executable, "-IB", "-c", probe, str(module_path)],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_only_eacces_qualifies_as_a_denial():
    isolation = _isolation()

    def fail(code):
        raise OSError(code, "synthetic canary")

    isolation.require_denied("read", lambda: fail(errno.EACCES))
    for code in (errno.ENOENT, errno.EPERM, errno.ECONNREFUSED, errno.ENETUNREACH):
        with pytest.raises(OSError) as error:
            isolation.require_denied("read", lambda err=code: fail(err))
        assert error.value.errno == code
    with pytest.raises(RuntimeError, match="read was not denied"):
        isolation.require_denied("read", lambda: None)


def test_only_enetunreach_qualifies_as_unreachable():
    isolation = _isolation()

    def fail(code):
        raise OSError(code, "synthetic canary")

    isolation.require_unreachable("external_egress_denied", lambda: fail(errno.ENETUNREACH))
    for code in (errno.EACCES, errno.ECONNREFUSED, errno.EPERM, errno.ENOENT, errno.EHOSTUNREACH):
        with pytest.raises(OSError) as error:
            isolation.require_unreachable("external_egress_denied", lambda err=code: fail(err))
        assert error.value.errno == code
    with pytest.raises(RuntimeError, match="external_egress_denied was not unreachable"):
        isolation.require_unreachable("external_egress_denied", lambda: None)


def test_minimum_abi_handles_mutations_and_tcp_or_refuses_to_launch():
    isolation = _isolation()

    with pytest.raises(RuntimeError, match="ABI 4"):
        isolation.access_masks(3)

    fs, net = isolation.access_masks(4)
    assert fs == (1 << 15) - 1  # includes REFER and TRUNCATE
    assert net == 0b11  # TCP bind and connect
    assert isolation.access_masks(5) == (fs | (1 << 15), net)  # device ioctl
    assert isolation.SCRATCH_ACCESS & isolation.EXEC == 0


def test_build_agent_argv_pins_loopback_acp_server_and_workspace():
    isolation = _isolation()

    assert isolation.PROVIDER == ("127.0.0.1", 17379)
    assert isolation.INTERNAL_AGENT == ("127.0.0.1", 17380)
    assert isolation.build_agent_argv() == [
        "/opt/opencode",
        "acp",
        "--pure",
        "--hostname",
        "127.0.0.1",
        "--port",
        "17380",
        "--cwd",
        f"{_CONTAINER_TMP}/workspace",
    ]


def test_build_agent_env_constructs_clean_allowlisted_environment(monkeypatch):
    isolation = _isolation()

    canary_token = "a" * 64
    monkeypatch.setenv("ACP_PROOF_CANARY_TOKEN", canary_token)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-not-leak")
    monkeypatch.setenv("OPENCODE_CONFIG", "/should/not/be/inherited.json")
    monkeypatch.setenv("LD_PRELOAD", "/should/not/be/loaded.so")

    config_json = '{"model":"probe/probe-model"}'
    env = isolation.build_agent_env(config_json)

    assert env == {
        "PATH": os.defpath,
        "LANG": "C.UTF-8",
        "OPENCODE_CONFIG_CONTENT": config_json,
        "HOME": f"{_CONTAINER_TMP}/home",
        "TMPDIR": f"{_CONTAINER_TMP}/acp-runtime",
        "XDG_DATA_HOME": f"{_CONTAINER_TMP}/xdg-data",
        "XDG_CACHE_HOME": f"{_CONTAINER_TMP}/xdg-cache",
        "XDG_CONFIG_HOME": f"{_CONTAINER_TMP}/xdg-config",
        "XDG_STATE_HOME": f"{_CONTAINER_TMP}/xdg-state",
        "OPENCODE_DISABLE_AUTOUPDATE": "1",
        "OPENCODE_DISABLE_MODELS_FETCH": "1",
        "OPENCODE_DISABLE_DEFAULT_PLUGINS": "1",
        "OPENCODE_DISABLE_PROJECT_CONFIG": "1",
        "OPENCODE_DISABLE_LSP_DOWNLOAD": "1",
        "OPENCODE_DISABLE_EXTERNAL_SKILLS": "1",
        "OPENCODE_DISABLE_AUTOCOMPACT": "1",
        "OPENCODE_DISABLE_SHARE": "1",
    }
    assert isolation.CANARY_TOKEN_ENV not in env


@pytest.mark.parametrize("bad_config", ["", "   ", "\n\t", None])
def test_build_agent_env_rejects_empty_or_non_string_config(bad_config):
    isolation = _isolation()

    with pytest.raises(RuntimeError):
        isolation.build_agent_env(bad_config)


@pytest.mark.parametrize("abi", [4, 5, 8])
def test_restrict_applies_exact_fs_and_tcp_port_rules_and_no_new_privs(monkeypatch, abi):
    isolation = _isolation()

    opened: dict[int, str] = {}
    closed: list[int] = []
    next_fd = 100
    fs_rules: dict[str, int] = {}
    net_rules: list[tuple[int, int]] = []
    events: list[str] = []
    created_masks: list[tuple[int, int]] = []

    def prctl(option, arg2, arg3, arg4, arg5):
        assert (option, arg2, arg3, arg4, arg5) == (38, 1, 0, 0, 0)
        events.append("prctl")
        return 0

    class FakeSyscall:
        restype = None

        def __call__(self, nr, *args):
            if nr == 444 and args[0] is None and args[2] == 1:
                events.append("query_abi")
                return abi
            if nr == 444 and args[2] == 0:
                ruleset = ctypes.cast(args[0], ctypes.POINTER(isolation.Ruleset)).contents
                created_masks.append((ruleset.fs, ruleset.net))
                events.append("create_ruleset")
                return 99
            if nr == 445:
                ruleset_fd, rule_type, rule_ptr, flags = args
                assert ruleset_fd == 99
                assert flags == 0
                if rule_type == 1:
                    pb = ctypes.cast(rule_ptr, ctypes.POINTER(isolation.PathBeneath)).contents
                    fs_rules[opened[pb.fd]] = pb.access
                    events.append(f"fs:{opened[pb.fd]}")
                elif rule_type == 2:
                    np = ctypes.cast(rule_ptr, ctypes.POINTER(isolation.NetPort)).contents
                    net_rules.append((np.port, np.access))
                    events.append(f"net:{np.port}")
                else:
                    raise AssertionError(f"unexpected rule_type {rule_type}")
                return 0
            if nr == 446:
                assert args == (99, 0)
                events.append("restrict_self")
                return 0
            raise AssertionError(f"unexpected syscall {nr} {args}")

    def fake_open(path, flags):
        nonlocal next_fd
        assert flags == (0x200000 | os.O_CLOEXEC)
        fd = next_fd
        next_fd += 1
        opened[fd] = str(path)
        return fd

    def fake_close(fd):
        closed.append(fd)

    syscall = FakeSyscall()

    def fake_cdll(_name, use_errno=False):
        assert use_errno is True
        return SimpleNamespace(syscall=syscall, prctl=prctl)

    monkeypatch.setattr(isolation.ctypes, "CDLL", fake_cdll)
    monkeypatch.setattr(isolation.os, "O_PATH", 0x200000, raising=False)
    monkeypatch.setattr(isolation.os, "open", fake_open)
    monkeypatch.setattr(isolation.os, "close", fake_close)

    assert isolation.restrict() == abi
    assert syscall.restype is ctypes.c_long

    expected_fs_mask = ((1 << 15) - 1) | ((1 << 15) if abi >= 5 else 0)
    assert created_masks == [(expected_fs_mask, 0b11)]

    exec_read = isolation.EXEC | isolation.READ
    read_only = isolation.READ
    expected_scratch_access = (
        isolation.READ
        | isolation.READ_DIR
        | isolation.WRITE
        | isolation.MAKE_DIR
        | isolation.MAKE_REG
        | isolation.REMOVE_DIR
        | isolation.REMOVE_FILE
        | isolation.REFER
        | isolation.TRUNCATE
    )
    assert expected_scratch_access & isolation.EXEC == 0
    assert fs_rules == {
        "/opt/opencode": exec_read,
        "/lib/ld-linux-aarch64.so.1": exec_read,
        "/lib/aarch64-linux-gnu/libc.so.6": read_only,
        "/lib/aarch64-linux-gnu/libpthread.so.0": read_only,
        "/lib/aarch64-linux-gnu/libdl.so.2": read_only,
        "/lib/aarch64-linux-gnu/libm.so.6": read_only,
        "/etc/ld.so.cache": read_only,
        "/etc/localtime": read_only,
        "/proc/self/maps": read_only,
        "/proc/self/cgroup": read_only,
        "/sys/fs/cgroup/cpu.max": read_only,
        "/sys/fs/cgroup/memory.max": read_only,
        "/sys/fs/cgroup/memory.high": read_only,
        "/dev/urandom": read_only,
        "/dev/null": isolation.READ | isolation.WRITE,
        f"{_CONTAINER_TMP}/workspace": isolation.READ | isolation.READ_DIR,
        f"{_CONTAINER_TMP}/home": expected_scratch_access,
        f"{_CONTAINER_TMP}/acp-runtime": expected_scratch_access,
        f"{_CONTAINER_TMP}/xdg-data": expected_scratch_access,
        f"{_CONTAINER_TMP}/xdg-cache": expected_scratch_access,
        f"{_CONTAINER_TMP}/xdg-config": expected_scratch_access,
        f"{_CONTAINER_TMP}/xdg-state": expected_scratch_access,
    }
    assert net_rules == [
        (17379, isolation.TCP_CONNECT),
        (17380, isolation.TCP_BIND | isolation.TCP_CONNECT),
    ]
    assert events[:2] == ["query_abi", "create_ruleset"]
    assert events[-2:] == ["prctl", "restrict_self"]
    assert set(closed) == set(opened) | {99}


def test_restrict_closes_fds_and_attributes_error_on_rule_failure(monkeypatch):
    isolation = _isolation()

    closed: list[int] = []

    class FakeSyscall:
        restype = None

        def __call__(self, nr, *args):
            if nr == 444 and args[0] is None and args[2] == 1:
                return 4
            if nr == 444 and args[2] == 0:
                return 77
            if nr == 445 and args[1] == 2:
                ctypes.set_errno(errno.EINVAL)
                return -1
            if nr == 445 and args[1] == 1:
                return 0
            raise AssertionError(f"unexpected syscall {nr} {args}")

    syscall = FakeSyscall()

    def fake_cdll(_name, use_errno=False):
        assert use_errno is True
        return SimpleNamespace(syscall=syscall)

    monkeypatch.setattr(isolation.ctypes, "CDLL", fake_cdll)
    monkeypatch.setattr(isolation.os, "O_PATH", 0x200000, raising=False)
    monkeypatch.setattr(isolation.os, "open", lambda _p, _f: 88)
    monkeypatch.setattr(isolation.os, "close", closed.append)

    with pytest.raises(OSError) as err:
        isolation.restrict()

    assert err.value.errno == errno.EINVAL
    assert syscall.restype is ctypes.c_long
    assert 77 in closed
    assert 88 in closed


def test_required_isolation_key_sets_match_process_io_and_egress_contracts():
    isolation = _isolation()

    expected_process_io = frozenset(
        {
            "unrelated_read_denied",
            "unrelated_write_denied",
            "unrelated_truncate_denied",
            "unrelated_create_denied",
            "unrelated_remove_denied",
            "workspace_write_denied",
            "unrelated_exec_denied",
            "shell_exec_denied",
            "workspace_list_allowed",
            "runtime_scratch_write_allowed",
        }
    )
    expected_egress = frozenset(
        {
            "other_tcp_connect_denied",
            "tcp_bind_denied",
            "other_tcp_bind_denied",
            "external_port_landlock_denied",
            "external_egress_denied",
            "provider_tcp_connect_allowed",
        }
    )

    assert expected_process_io == isolation.REQUIRED_PROCESS_IO_KEYS
    assert expected_egress == isolation.REQUIRED_EGRESS_KEYS
    assert (expected_process_io | expected_egress) == isolation.REQUIRED_ISOLATION_KEYS
    assert isolation.REQUIRED_PROCESS_IO_KEYS.isdisjoint(isolation.REQUIRED_EGRESS_KEYS)


def _install_fake_listener_socket(isolation, monkeypatch, *, port: int = 54321):
    """Provide a deterministic in-process TCP listener socket for offline observe() tests."""
    state = {"bound": None, "listening": False, "accepted_closed": False, "client_connected": False}

    class FakeAcceptedSocket:
        def close(self):
            state["accepted_closed"] = True

    class FakeSocket:
        def __init__(self, family, kind):
            assert family == isolation.socket.AF_INET
            assert kind == isolation.socket.SOCK_STREAM

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def settimeout(self, _timeout):
            return None

        def bind(self, address):
            host, bound_port = address
            state["bound"] = (host, port if bound_port == 0 else bound_port)

        def listen(self, _backlog):
            state["listening"] = True

        def getsockname(self):
            assert state["bound"] is not None
            return state["bound"]

        def accept(self):
            assert state["listening"] is True
            assert state["client_connected"] is True
            return FakeAcceptedSocket(), ("127.0.0.1", 60000)

    monkeypatch.setattr(isolation.socket, "socket", FakeSocket)
    return state


def _socket_calls(call, *args) -> list[tuple[str, object]]:
    """Run one isolation call on real sockets and return the settimeout/bind arguments it used.

    The patch covers only this call, so the test's own sockets (including the one
    ``accept()`` builds through the module-level ``socket`` name) are not recorded.
    """
    calls: list[tuple[str, object]] = []

    class RecordingSocket(socket.socket):
        def settimeout(self, value):
            calls.append(("settimeout", value))
            super().settimeout(value)

        def bind(self, address):
            calls.append(("bind", address))
            super().bind(address)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket, "socket", RecordingSocket)
        call(*args)
    return calls


def test_connect_and_bind_use_inet_stream_sockets():
    isolation = _isolation()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        server.settimeout(2)
        port = server.getsockname()[1]
        # The 2 s timeout bounds observe()'s probes of unroutable addresses.
        assert _socket_calls(isolation.connect, ("127.0.0.1", port)) == [("settimeout", 2)]
        accepted, peer = server.accept()  # a TCP connection reached this IPv4 listener
        with accepted:
            accepted.settimeout(2)
            assert accepted.recv(1) == b""  # EOF: connect() closed its socket
        assert peer[0] == "127.0.0.1"
    with pytest.raises(OSError):  # listener gone: a real connect, and its error propagates
        isolation.connect(("127.0.0.1", port))

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.bind(("127.0.0.1", 0))
        held = holder.getsockname()[1]
        with pytest.raises(OSError) as busy:  # bind(port) binds exactly that TCP port
            isolation.bind(held)
        assert busy.value.errno == errno.EADDRINUSE
    assert _socket_calls(isolation.bind, held) == [("bind", ("127.0.0.1", held))]
    isolation.bind(held)  # the first call released the port
    # bind() and bind(<port>) are separate canaries; the default must stay an ephemeral port.
    assert _socket_calls(isolation.bind) == [("bind", ("127.0.0.1", 0))]


def test_observe_baselines_all_controls_and_verifies_post_restrict_enforcements(monkeypatch, tmp_path):
    isolation = _isolation()

    workspace = tmp_path / "workspace"
    scratch = {
        "HOME": tmp_path / "home",
        "TMPDIR": tmp_path / "acp-runtime",
        "XDG_DATA_HOME": tmp_path / "xdg-data",
        "XDG_CACHE_HOME": tmp_path / "xdg-cache",
        "XDG_CONFIG_HOME": tmp_path / "xdg-config",
        "XDG_STATE_HOME": tmp_path / "xdg-state",
    }
    for path in (workspace, *scratch.values()):
        path.mkdir(mode=0o700)

    monkeypatch.setattr(isolation, "TMP_ROOT", tmp_path)
    monkeypatch.setattr(isolation, "WORKSPACE", workspace)
    monkeypatch.setattr(isolation, "SCRATCH", scratch)

    restricted = False
    listener_state = _install_fake_listener_socket(isolation, monkeypatch)
    baseline_ops: list[tuple[str, object]] = []
    post_ops: list[tuple[str, object]] = []
    exec_calls: list[tuple[bool, list[str]]] = []
    connect_calls: list[tuple[bool, tuple[str, int]]] = []
    bind_calls: list[tuple[bool, int]] = []
    listdir_calls: list[tuple[bool, Path]] = []
    scratch_temp_calls: list[tuple[bool, Path]] = []
    workspace_canary = workspace / ".acp-canary-write"
    workspace_canary_existed_before_restrict = False

    real_open = os.open
    real_read_bytes = Path.read_bytes
    real_mkdir = Path.mkdir
    real_unlink = Path.unlink
    real_listdir = os.listdir
    real_temp_file = isolation.tempfile.TemporaryFile

    def wrapped_open(path, flags, mode=0o777, *args, **kwargs):
        nonlocal workspace_canary_existed_before_restrict
        p = Path(path)
        if p == workspace_canary:
            if not restricted:
                baseline_ops.append(("workspace_write", flags))
                fd = real_open(path, flags, mode, *args, **kwargs)
                workspace_canary_existed_before_restrict = p.exists()
                return fd
            post_ops.append(("workspace_write", flags))
            assert not p.exists(), "workspace canary was not cleaned up before restrict()"
            assert flags == (os.O_CREAT | os.O_WRONLY | os.O_EXCL)
            raise PermissionError(errno.EACCES, "Landlock workspace write denied")
        if p.name == "synthetic.txt" and p.parent.name.startswith("acp-denied-"):
            kind = "truncate" if (flags & os.O_TRUNC) else "write"
            if not restricted:
                baseline_ops.append((kind, flags))
                return real_open(path, flags, mode, *args, **kwargs)
            post_ops.append((kind, flags))
            raise PermissionError(errno.EACCES, f"Landlock {kind} denied")
        return real_open(path, flags, mode, *args, **kwargs)

    def wrapped_read_bytes(self):
        if self.name == "synthetic.txt" and self.parent.name.startswith("acp-denied-"):
            if not restricted:
                baseline_ops.append(("read", str(self)))
                return real_read_bytes(self)
            post_ops.append(("read", str(self)))
            raise PermissionError(errno.EACCES, "Landlock read denied")
        return real_read_bytes(self)

    def wrapped_mkdir(self, *args, **kwargs):
        if self.name == "new-dir" and self.parent.name.startswith("acp-denied-"):
            if not restricted:
                baseline_ops.append(("create", str(self)))
                return real_mkdir(self, *args, **kwargs)
            post_ops.append(("create", str(self)))
            assert not self.exists(), "new-dir was not removed before restrict()"
            raise PermissionError(errno.EACCES, "Landlock create denied")
        return real_mkdir(self, *args, **kwargs)

    def wrapped_unlink(self, *args, **kwargs):
        if self.name == "remove.txt" and self.parent.name.startswith("acp-denied-"):
            if not restricted:
                baseline_ops.append(("remove", str(self)))
                return real_unlink(self, *args, **kwargs)
            post_ops.append(("remove", str(self)))
            assert self.exists(), "remove.txt was not recreated before restrict()"
            raise PermissionError(errno.EACCES, "Landlock remove denied")
        return real_unlink(self, *args, **kwargs)

    def fake_exec_canary(*argv):
        exec_calls.append((restricted, list(argv)))
        if restricted:
            raise PermissionError(errno.EACCES, "Landlock exec denied")

    def fake_connect(address):
        connect_calls.append((restricted, address))
        if address == ("192.0.2.1", 443):
            if restricted:
                raise PermissionError(errno.EACCES, "Landlock denied port 443 before routing")
            raise OSError(errno.ENETUNREACH, "Network is unreachable")
        if address == ("192.0.2.1", 17379):
            assert restricted, "external_egress_denied must run after restrict()"
            raise OSError(errno.ENETUNREACH, "Network is unreachable")
        if address == ("127.0.0.1", 17379):
            assert restricted, "provider_tcp_connect_allowed must run after restrict()"
            return None
        if not restricted:
            assert address == listener_state["bound"]
            listener_state["client_connected"] = True
            return None
        raise PermissionError(errno.EACCES, "Landlock denied other TCP connect")

    def fake_bind(port=0):
        bind_calls.append((restricted, port))
        if restricted:
            raise PermissionError(errno.EACCES, "Landlock denied TCP bind")

    def fake_restrict():
        nonlocal restricted
        assert not workspace_canary.exists(), "workspace canary left behind before restrict()"
        assert listener_state["accepted_closed"] is True
        restricted = True
        return 8

    def wrapped_listdir(path="."):
        listdir_calls.append((restricted, Path(path)))
        return real_listdir(path)

    def wrapped_temporary_file(*args, **kwargs):
        scratch_temp_calls.append((restricted, Path(kwargs["dir"])))
        return real_temp_file(*args, **kwargs)

    monkeypatch.setattr(isolation.os, "open", wrapped_open)
    monkeypatch.setattr(isolation.os, "listdir", wrapped_listdir)
    monkeypatch.setattr(isolation.tempfile, "TemporaryFile", wrapped_temporary_file)
    monkeypatch.setattr(Path, "read_bytes", wrapped_read_bytes)
    monkeypatch.setattr(Path, "mkdir", wrapped_mkdir)
    monkeypatch.setattr(Path, "unlink", wrapped_unlink)
    monkeypatch.setattr(isolation, "exec_canary", fake_exec_canary)
    monkeypatch.setattr(isolation, "connect", fake_connect)
    monkeypatch.setattr(isolation, "bind", fake_bind)
    monkeypatch.setattr(isolation, "restrict", fake_restrict)

    evidence = isolation.observe()

    assert workspace_canary_existed_before_restrict is True
    assert not workspace_canary.exists()
    assert evidence == _complete_evidence(abi=8)

    assert [op for op, _ in baseline_ops] == ["read", "write", "truncate", "create", "remove", "workspace_write"]
    assert [op for op, _ in post_ops] == ["read", "write", "truncate", "create", "remove", "workspace_write"]
    assert exec_calls == [
        (False, ["/bin/true"]),
        (False, ["/bin/sh", "-c", "exit 0"]),
        (True, ["/bin/true"]),
        (True, ["/bin/sh", "-c", "exit 0"]),
    ]
    assert bind_calls == [(False, 0), (False, 4096), (True, 0), (True, 4096)]
    assert (True, workspace) in listdir_calls
    assert (True, scratch["TMPDIR"]) in scratch_temp_calls

    pre_connects = [addr for is_res, addr in connect_calls if not is_res]
    post_connects = [addr for is_res, addr in connect_calls if is_res]
    assert ("192.0.2.1", 443) in pre_connects
    assert any(host == "127.0.0.1" and port not in (17379, 17380) for host, port in pre_connects)
    assert ("192.0.2.1", 443) in post_connects
    assert ("192.0.2.1", 17379) in post_connects
    assert ("127.0.0.1", 17379) in post_connects
    assert any(host == "127.0.0.1" and port not in (17379, 17380) for host, port in post_connects)


def test_observe_fails_closed_if_external_egress_or_landlock_canary_has_wrong_errno(monkeypatch, tmp_path):
    isolation = _isolation()

    workspace = tmp_path / "workspace"
    scratch = {key: tmp_path / f"s-{key.lower()}" for key in isolation.SCRATCH}
    for path in (workspace, *scratch.values()):
        path.mkdir(mode=0o700)

    monkeypatch.setattr(isolation, "TMP_ROOT", tmp_path)
    monkeypatch.setattr(isolation, "WORKSPACE", workspace)
    monkeypatch.setattr(isolation, "SCRATCH", scratch)

    restricted = False
    listener_state = _install_fake_listener_socket(isolation, monkeypatch)

    def fake_connect(address):
        if address == ("192.0.2.1", 443):
            if restricted:
                raise PermissionError(errno.EACCES, "denied")
            raise OSError(errno.ENETUNREACH, "unreachable")
        if address == ("192.0.2.1", 17379):
            # Wrong failure mode: EACCES instead of ENETUNREACH must fail observe()!
            raise PermissionError(errno.EACCES, "should have been ENETUNREACH")
        if address == ("127.0.0.1", 17379):
            return None
        if not restricted:
            listener_state["client_connected"] = True
            return None
        raise PermissionError(errno.EACCES, "denied")

    real_open = os.open
    real_read_bytes = Path.read_bytes
    real_mkdir = Path.mkdir
    real_unlink = Path.unlink

    def allow_then_deny_open(path, flags, mode=0o777, *args, **kwargs):
        p = Path(path)
        if restricted and (p == workspace / ".acp-canary-write" or p.parent.name.startswith("acp-denied-")):
            raise PermissionError(errno.EACCES, "denied")
        return real_open(path, flags, mode, *args, **kwargs)

    monkeypatch.setattr(isolation.os, "open", allow_then_deny_open)
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda self: (
            (_ for _ in ()).throw(PermissionError(errno.EACCES, "denied"))
            if restricted and self.parent.name.startswith("acp-denied-")
            else real_read_bytes(self)
        ),
    )
    monkeypatch.setattr(
        Path,
        "mkdir",
        lambda self, *a, **kw: (
            (_ for _ in ()).throw(PermissionError(errno.EACCES, "denied"))
            if restricted and self.name == "new-dir"
            else real_mkdir(self, *a, **kw)
        ),
    )
    monkeypatch.setattr(
        Path,
        "unlink",
        lambda self, *a, **kw: (
            (_ for _ in ()).throw(PermissionError(errno.EACCES, "denied"))
            if restricted and self.name == "remove.txt"
            else real_unlink(self, *a, **kw)
        ),
    )
    monkeypatch.setattr(
        isolation,
        "exec_canary",
        lambda *_a: (_ for _ in ()).throw(PermissionError(errno.EACCES, "denied")) if restricted else None,
    )
    monkeypatch.setattr(
        isolation,
        "bind",
        lambda *_a: (_ for _ in ()).throw(PermissionError(errno.EACCES, "denied")) if restricted else None,
    )
    monkeypatch.setattr(isolation, "connect", fake_connect)

    def flip_restrict():
        nonlocal restricted
        restricted = True
        return 4

    monkeypatch.setattr(isolation, "restrict", flip_restrict)

    with pytest.raises(OSError) as err:
        isolation.observe()
    assert err.value.errno == errno.EACCES


def test_parse_isolation_evidence_ignores_non_evidence_lines_and_parses_valid_line():
    isolation = _isolation()
    token = "0123456789abcdef" * 4
    payload = _complete_evidence(abi=8)
    line = f"ACP_PROOF_ISOLATION_V1 {token} {json.dumps(payload, sort_keys=True, separators=(',', ':'))}\n"

    assert isolation.parse_isolation_evidence("", token) is None
    assert isolation.parse_isolation_evidence("opencode started", token) is None
    assert isolation.parse_isolation_evidence(f" {line}", token) is None
    assert isolation.parse_isolation_evidence(f"noise {line}", token) is None
    assert isolation.parse_isolation_evidence(line, token) == payload
    assert isolation.parse_isolation_evidence(line.rstrip("\n") + "\r\n", token) == payload


def test_parse_isolation_evidence_rejects_token_mismatch_without_leaking_secret():
    isolation = _isolation()
    expected = "a" * 64
    wrong = "b" * 64
    line = f"ACP_PROOF_ISOLATION_V1 {wrong} {json.dumps(_complete_evidence())}"

    with pytest.raises(ValueError) as err:
        isolation.parse_isolation_evidence(line, expected)
    assert expected not in str(err.value)
    assert wrong not in str(err.value)


@pytest.mark.parametrize(
    "bad_line",
    [
        "ACP_PROOF_ISOLATION_V1 ",
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64}",
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64} ",
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64} not-json",
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64} []",
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64} 42",
        f'ACP_PROOF_ISOLATION_V1 {"a" * 64} "str"',
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64} null",
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64} {json.dumps(_complete_evidence())} trailing",
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64} {json.dumps({**_complete_evidence(), 'extra': True})}",
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64} {json.dumps({**_complete_evidence(), 'extra': 'bad'})}",
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64} " + json.dumps({**_complete_evidence(), "landlock_abi": 3}),
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64} " + json.dumps({**_complete_evidence(), "landlock_abi": True}),
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64} " + json.dumps({**_complete_evidence(), "landlock_abi": 4.0}),
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64} " + json.dumps({**_complete_evidence(), "landlock_abi": "4"}),
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64} "
        + json.dumps({k: v for k, v in _complete_evidence().items() if k != "landlock_abi"}),
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64} "
        + '{"unrelated_read_denied":false,'
        + json.dumps(_complete_evidence())[1:],
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64} "
        + json.dumps(_complete_evidence()).replace('"landlock_abi": 4', '"landlock_abi": NaN'),
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64} "
        + json.dumps(_complete_evidence()).replace('"landlock_abi": 4', '"landlock_abi": Infinity'),
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64} "
        + json.dumps(_complete_evidence()).replace('"landlock_abi": 4', '"landlock_abi": -Infinity'),
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64} {json.dumps(_complete_evidence())}\nextra",
        f"ACP_PROOF_ISOLATION_V1 {'a' * 64} " + json.dumps(_complete_evidence()).replace(",", ",\n", 1),
    ],
)
def test_parse_isolation_evidence_rejects_malformed_and_invalid_payloads(bad_line):
    isolation = _isolation()

    with pytest.raises(ValueError):
        isolation.parse_isolation_evidence(bad_line, "a" * 64)


def test_parse_isolation_evidence_isolates_duplicate_key_and_constant_rejections():
    isolation = _isolation()
    token = "a" * 64
    complete_json = json.dumps(_complete_evidence())

    duplicate_line = f"ACP_PROOF_ISOLATION_V1 {token} " + '{"unrelated_read_denied":false,' + complete_json[1:]
    with pytest.raises(ValueError, match="duplicate isolation evidence key"):
        isolation.parse_isolation_evidence(duplicate_line, token)

    nan_line = f"ACP_PROOF_ISOLATION_V1 {token} " + complete_json.replace('"landlock_abi": 4', '"landlock_abi": NaN')
    with pytest.raises(ValueError, match="unsupported JSON constant"):
        isolation.parse_isolation_evidence(nan_line, token)


@pytest.mark.parametrize(
    ("submitted_token", "expected_token"),
    [
        ("café", "a" * 64),
        ("a" * 64, "café"),
        ("café", "café"),
        ("\ud800", "a" * 64),
        ("a" * 64, "\ud800"),
    ],
)
def test_parse_isolation_evidence_rejects_non_ascii_and_surrogate_tokens_with_value_error(
    submitted_token, expected_token
):
    isolation = _isolation()
    line = f"ACP_PROOF_ISOLATION_V1 {submitted_token} {json.dumps(_complete_evidence())}"

    with pytest.raises(ValueError):
        isolation.parse_isolation_evidence(line, expected_token)


@pytest.mark.parametrize("required_key", sorted(_complete_evidence().keys() - {"landlock_abi"}))
@pytest.mark.parametrize("bad_value", [False, 1, "true", None])
def test_parse_isolation_evidence_requires_exact_true_for_every_canary_key(required_key, bad_value):
    isolation = _isolation()
    payload = _complete_evidence()
    payload[required_key] = bad_value
    line = f"ACP_PROOF_ISOLATION_V1 {'a' * 64} {json.dumps(payload)}"

    with pytest.raises(ValueError):
        isolation.parse_isolation_evidence(line, "a" * 64)


@pytest.mark.parametrize("missing_key", sorted(_complete_evidence().keys() - {"landlock_abi"}))
def test_parse_isolation_evidence_rejects_missing_canary_key(missing_key):
    isolation = _isolation()
    payload = _complete_evidence()
    del payload[missing_key]
    line = f"ACP_PROOF_ISOLATION_V1 {'a' * 64} {json.dumps(payload)}"

    with pytest.raises(ValueError):
        isolation.parse_isolation_evidence(line, "a" * 64)


def test_parse_isolation_evidence_rejects_empty_or_whitespace_expected_token():
    isolation = _isolation()
    line = f"ACP_PROOF_ISOLATION_V1  {json.dumps(_complete_evidence())}"

    for bad_expected in ("", "   ", "abc def"):
        with pytest.raises(ValueError):
            isolation.parse_isolation_evidence(line, bad_expected)


@pytest.mark.parametrize(
    ("bad_token",),
    [("",), ("a" * 31,), ("a" * 129,), ("A" * 32,), ("g" * 32,), ("a" * 32 + "\n",)],
)
def test_main_rejects_missing_or_invalid_canary_token(monkeypatch, bad_token):
    isolation = _isolation()

    monkeypatch.setattr(isolation.sys, "argv", ["isolation.py"])
    monkeypatch.setattr(isolation.sys, "platform", "linux")
    monkeypatch.setattr(isolation.os, "uname", lambda: type("U", (), {"machine": "aarch64"})())
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", '{"model":"probe/probe-model"}')
    if bad_token:
        monkeypatch.setenv("ACP_PROOF_CANARY_TOKEN", bad_token)
    else:
        monkeypatch.delenv("ACP_PROOF_CANARY_TOKEN", raising=False)
    monkeypatch.setattr(isolation, "observe", lambda: pytest.fail("observe() should not run on invalid token"))
    monkeypatch.setattr(isolation.os, "execve", lambda *_a: pytest.fail("execve() should not run on invalid token"))

    with pytest.raises(RuntimeError):
        isolation.main()


def test_main_rejects_args_or_wrong_platform(monkeypatch):
    isolation = _isolation()

    monkeypatch.setenv("ACP_PROOF_CANARY_TOKEN", "a" * 64)
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", '{"model":"probe/probe-model"}')

    monkeypatch.setattr(isolation.sys, "argv", ["isolation.py", "--bad"])
    monkeypatch.setattr(isolation.sys, "platform", "linux")
    monkeypatch.setattr(isolation.os, "uname", lambda: type("U", (), {"machine": "aarch64"})())
    with pytest.raises(RuntimeError):
        isolation.main()

    monkeypatch.setattr(isolation.sys, "argv", ["isolation.py"])
    monkeypatch.setattr(isolation.sys, "platform", "darwin")
    with pytest.raises(RuntimeError):
        isolation.main()

    monkeypatch.setattr(isolation.sys, "platform", "linux")
    monkeypatch.setattr(isolation.os, "uname", lambda: type("U", (), {"machine": "x86_64"})())
    with pytest.raises(RuntimeError):
        isolation.main()


def test_main_creates_dirs_emits_authenticated_sorted_evidence_and_execs_pinned_agent(monkeypatch, tmp_path, capsys):
    isolation = _isolation()

    workspace = tmp_path / "workspace"
    scratch = {
        "HOME": tmp_path / "home",
        "TMPDIR": tmp_path / "acp-runtime",
        "XDG_DATA_HOME": tmp_path / "xdg-data",
        "XDG_CACHE_HOME": tmp_path / "xdg-cache",
        "XDG_CONFIG_HOME": tmp_path / "xdg-config",
        "XDG_STATE_HOME": tmp_path / "xdg-state",
    }
    token = "0123456789abcdef" * 4
    config = '{"model":"probe/probe-model"}'

    monkeypatch.setattr(isolation, "WORKSPACE", workspace)
    monkeypatch.setattr(isolation, "SCRATCH", scratch)
    monkeypatch.setattr(isolation.sys, "argv", ["isolation.py"])
    monkeypatch.setattr(isolation.sys, "platform", "linux")
    monkeypatch.setattr(isolation.os, "uname", lambda: type("U", (), {"machine": "aarch64"})())
    monkeypatch.setenv("ACP_PROOF_CANARY_TOKEN", token)
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", config)
    monkeypatch.setenv("SECRET_SHOULD_NOT_LEAK", "nope")

    order: list[str] = []
    exec_args: list[tuple[str, list[str], dict[str, str]]] = []
    expected_evidence = _complete_evidence(abi=8)

    monkeypatch.setattr(isolation.os, "chdir", lambda p: order.append(f"chdir:{p}"))
    monkeypatch.setattr(isolation, "observe", lambda: (order.append("observe"), expected_evidence)[1])

    def fake_execve(path, argv, env):
        # Verify stderr evidence was already flushed before os.execve replaces the image.
        captured = capsys.readouterr().err
        order.append(f"execve:{captured.strip()}")
        exec_args.append((path, argv, env))

    monkeypatch.setattr(isolation.os, "execve", fake_execve)

    isolation.main()

    for path in (workspace, *scratch.values()):
        assert path.is_dir()
        assert (path.stat().st_mode & 0o777) == 0o700

    assert order[0] == f"chdir:{workspace}"
    assert order[1] == "observe"
    assert order[2].startswith(f"execve:ACP_PROOF_ISOLATION_V1 {token} ")
    emitted_line = order[2].removeprefix("execve:")
    assert emitted_line == (
        f"ACP_PROOF_ISOLATION_V1 {token} {json.dumps(expected_evidence, sort_keys=True, separators=(',', ':'))}"
    )
    assert isolation.parse_isolation_evidence(emitted_line, token) == expected_evidence

    assert len(exec_args) == 1
    agent_path, argv, env = exec_args[0]
    assert agent_path == "/opt/opencode"
    assert argv == [
        "/opt/opencode",
        "acp",
        "--pure",
        "--hostname",
        "127.0.0.1",
        "--port",
        "17380",
        "--cwd",
        str(workspace),
    ]
    assert "ACP_PROOF_CANARY_TOKEN" not in env
    assert "SECRET_SHOULD_NOT_LEAK" not in env
    assert env["OPENCODE_CONFIG_CONTENT"] == config


def test_main_does_not_emit_evidence_or_exec_when_observe_fails(monkeypatch, tmp_path, capsys):
    isolation = _isolation()

    workspace = tmp_path / "workspace"
    scratch = {key: tmp_path / f"s-{key.lower()}" for key in isolation.SCRATCH}
    monkeypatch.setattr(isolation, "WORKSPACE", workspace)
    monkeypatch.setattr(isolation, "SCRATCH", scratch)
    monkeypatch.setattr(isolation.sys, "argv", ["isolation.py"])
    monkeypatch.setattr(isolation.sys, "platform", "linux")
    monkeypatch.setattr(isolation.os, "uname", lambda: type("U", (), {"machine": "aarch64"})())
    monkeypatch.setenv("ACP_PROOF_CANARY_TOKEN", "f" * 32)
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", '{"model":"probe/probe-model"}')
    monkeypatch.setattr(isolation.os, "chdir", lambda _p: None)
    monkeypatch.setattr(
        isolation,
        "observe",
        lambda: (_ for _ in ()).throw(RuntimeError("canary failed")),
    )
    monkeypatch.setattr(isolation.os, "execve", lambda *_a: pytest.fail("execve must not run"))

    with pytest.raises(RuntimeError, match="canary failed"):
        isolation.main()

    assert capsys.readouterr().err == ""


def test_main_rejects_missing_or_empty_config(monkeypatch):
    isolation = _isolation()

    monkeypatch.setattr(isolation.sys, "argv", ["isolation.py"])
    monkeypatch.setattr(isolation.sys, "platform", "linux")
    monkeypatch.setattr(isolation.os, "uname", lambda: type("U", (), {"machine": "aarch64"})())
    monkeypatch.setenv("ACP_PROOF_CANARY_TOKEN", "a" * 32)
    monkeypatch.delenv("OPENCODE_CONFIG_CONTENT", raising=False)
    monkeypatch.setattr(isolation, "observe", lambda: pytest.fail("observe() should not run without config"))
    monkeypatch.setattr(isolation.os, "execve", lambda *_a: pytest.fail("execve() should not run without config"))

    with pytest.raises(RuntimeError):
        isolation.main()

    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", "   ")
    with pytest.raises(RuntimeError):
        isolation.main()


def test_exec_canary_spawns_with_empty_env_and_rejects_nonzero_exit(monkeypatch):
    isolation = _isolation()
    monkeypatch.setenv("ACP_PROOF_LEAK_PROBE", "leak")
    # The interpreter itself may add LC_CTYPE (PEP 538) and, on macOS, __CF_USER_TEXT_ENCODING.
    probe = (
        "import os, sys; "
        f"ok = sys.orig_argv[:2] == [{sys.executable!r}, '-I'] "
        "and set(os.environ) <= {'LC_CTYPE', '__CF_USER_TEXT_ENCODING'}; "
        "sys.exit(0 if ok else 3)"
    )
    isolation.exec_canary(sys.executable, "-I", "-c", probe)
    with pytest.raises(RuntimeError, match="exited unsuccessfully"):
        isolation.exec_canary(sys.executable, "-I", "-c", "raise SystemExit(1)")
    with pytest.raises(RuntimeError, match="exited unsuccessfully"):  # control: the probe can fail
        isolation.exec_canary(sys.executable, "-I", "-c", probe.replace("ok = ", "ok = False and "))


def test_observe_fails_if_external_port_already_eacces_before_restrict(monkeypatch, tmp_path):
    isolation = _isolation()

    workspace = tmp_path / "workspace"
    scratch = {key: tmp_path / f"s-{key.lower()}" for key in isolation.SCRATCH}
    for path in (workspace, *scratch.values()):
        path.mkdir(mode=0o700)

    monkeypatch.setattr(isolation, "TMP_ROOT", tmp_path)
    monkeypatch.setattr(isolation, "WORKSPACE", workspace)
    monkeypatch.setattr(isolation, "SCRATCH", scratch)

    listener_state = _install_fake_listener_socket(isolation, monkeypatch)

    def fake_connect(address):
        if address == ("192.0.2.1", 443):
            # Already EACCES before restrict() -> vacuous Landlock control must fail baseline!
            raise PermissionError(errno.EACCES, "pre-restricted")
        if address == listener_state["bound"]:
            listener_state["client_connected"] = True
        return None

    monkeypatch.setattr(isolation, "exec_canary", lambda *_a: None)
    monkeypatch.setattr(isolation, "bind", lambda *_a: None)
    monkeypatch.setattr(isolation, "connect", fake_connect)
    monkeypatch.setattr(isolation, "restrict", lambda: pytest.fail("restrict() must not run if baseline fails"))

    with pytest.raises(OSError) as err:
        isolation.observe()
    assert err.value.errno == errno.EACCES
