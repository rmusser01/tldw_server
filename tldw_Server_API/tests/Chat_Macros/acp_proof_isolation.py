"""Pre-exec Landlock canaries for the pinned Linux ARM64 ACP proof container.

Run as /usr/local/bin/python -IBu /probe/isolation.py, with only stdio
inherited and trusted inline OPENCODE_CONFIG_CONTENT plus ACP_PROOF_CANARY_TOKEN set.
TCP rules are port-only; the controller must retain Docker --network none.
"""

from __future__ import annotations

import ctypes
import errno
import hmac
import json
import os
import re
import socket
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

AGENT = "/opt/opencode"
LOADER = "/lib/ld-linux-aarch64.so.1"
PROVIDER = ("127.0.0.1", 17379)
INTERNAL_AGENT = ("127.0.0.1", 17380)
# Container's private tmpfs, never a host path.
TMP_ROOT = Path("/tmp")  # nosec B108
WORKSPACE = TMP_ROOT / "workspace"
SCRATCH = {
    "HOME": TMP_ROOT / "home",
    "TMPDIR": TMP_ROOT / "acp-runtime",
    **{f"XDG_{key.upper()}_HOME": TMP_ROOT / f"xdg-{key}" for key in ("data", "cache", "config", "state")},
}
EVIDENCE_PREFIX = "ACP_PROOF_ISOLATION_V1 "
# Environment variable name for the per-run canary token, not a secret.
CANARY_TOKEN_ENV = "ACP_PROOF_CANARY_TOKEN"  # nosec B105
_TOKEN_RE = re.compile(r"[0-9a-f]{32,128}")
_OPENCODE_DISABLE_KEYS = (
    "AUTOUPDATE",
    "MODELS_FETCH",
    "DEFAULT_PLUGINS",
    "PROJECT_CONFIG",
    "LSP_DOWNLOAD",
    "EXTERNAL_SKILLS",
    "AUTOCOMPACT",
    "SHARE",
)

REQUIRED_PROCESS_IO_KEYS = frozenset(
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
REQUIRED_EGRESS_KEYS = frozenset(
    {
        "other_tcp_connect_denied",
        "tcp_bind_denied",
        "other_tcp_bind_denied",
        "external_port_landlock_denied",
        "external_egress_denied",
        "provider_tcp_connect_allowed",
    }
)
REQUIRED_ISOLATION_KEYS = REQUIRED_PROCESS_IO_KEYS | REQUIRED_EGRESS_KEYS

# Linux UAPI numbering, not a policy configuration surface.
CREATE_RULESET, ADD_RULE, RESTRICT_SELF = 444, 445, 446
RULE_PATH_BENEATH, RULE_NET_PORT = 1, 2
PR_SET_NO_NEW_PRIVS = 38
EXEC, WRITE, READ, READ_DIR, REMOVE_DIR, REMOVE_FILE = (1 << bit for bit in range(6))
MAKE_DIR, MAKE_REG, REFER, TRUNCATE, IOCTL_DEV = (1 << bit for bit in (7, 8, 13, 14, 15))
TCP_BIND, TCP_CONNECT = 1, 2
SCRATCH_ACCESS = READ | READ_DIR | WRITE | MAKE_DIR | MAKE_REG | REMOVE_DIR | REMOVE_FILE | REFER | TRUNCATE


class Ruleset(ctypes.Structure):
    _fields_ = [("fs", ctypes.c_uint64), ("net", ctypes.c_uint64)]


class PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("access", ctypes.c_uint64), ("fd", ctypes.c_int32)]


class NetPort(ctypes.Structure):
    _fields_ = [("access", ctypes.c_uint64), ("port", ctypes.c_uint64)]


def access_masks(abi: int) -> tuple[int, int]:
    """Require TCP, REFER and TRUNCATE support; deny known mutation rights."""
    if abi < 4:
        raise RuntimeError("Landlock ABI 4 or later is required for the ACP proof")
    fs = (TRUNCATE << 1) - 1
    return fs | (IOCTL_DEV if abi >= 5 else 0), TCP_BIND | TCP_CONNECT


def checked(result: int, operation: str) -> int:
    """Attribute syscall errors to the phase that failed."""
    if result == -1:
        code = ctypes.get_errno()
        raise OSError(code, f"{operation}: {os.strerror(code)}")
    return result


def restrict() -> int:
    """Limit this thread and its descendants, including the exec'd agent."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    abi = checked(libc.syscall(CREATE_RULESET, None, 0, 1), "query Landlock ABI")
    attrs = Ruleset(*access_masks(abi))
    fd = checked(libc.syscall(CREATE_RULESET, ctypes.byref(attrs), ctypes.sizeof(attrs), 0), "create ruleset")
    try:
        rules: dict[str | Path, int] = {
            AGENT: EXEC | READ,
            LOADER: EXEC | READ,
            **{
                f"/lib/aarch64-linux-gnu/{lib}": READ
                for lib in ("libc.so.6", "libpthread.so.0", "libdl.so.2", "libm.so.6")
            },
            "/etc/ld.so.cache": READ,
            "/etc/localtime": READ,
            "/proc/self/maps": READ,
            "/proc/self/cgroup": READ,
            **{f"/sys/fs/cgroup/{name}": READ for name in ("cpu.max", "memory.max", "memory.high")},
            "/dev/urandom": READ,
            "/dev/null": READ | WRITE,
            WORKSPACE: READ | READ_DIR,
            **dict.fromkeys(SCRATCH.values(), SCRATCH_ACCESS),
        }
        for path, access in rules.items():
            parent = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathBeneath(access, parent)
                checked(libc.syscall(ADD_RULE, fd, RULE_PATH_BENEATH, ctypes.byref(rule), 0), f"add rule {path}")
            finally:
                os.close(parent)
        for port, access, label in (
            (PROVIDER[1], TCP_CONNECT, "allow provider TCP port"),
            (INTERNAL_AGENT[1], TCP_BIND | TCP_CONNECT, "allow internal agent TCP port"),
        ):
            net_rule = NetPort(access, port)
            checked(libc.syscall(ADD_RULE, fd, RULE_NET_PORT, ctypes.byref(net_rule), 0), label)
        checked(libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "set no_new_privs")
        checked(libc.syscall(RESTRICT_SELF, fd, 0), "restrict current process")
    finally:
        os.close(fd)
    return abi


def _require_errno(name: str, action: Callable[[], object], expected_errno: int, failure_message: str) -> None:
    try:
        action()
    except OSError as exc:
        if exc.errno == expected_errno:
            return
        raise
    raise RuntimeError(failure_message)


def require_denied(name: str, action: Callable[[], object]) -> None:
    """Require policy denial (EACCES), not a missing file or network route."""
    _require_errno(name, action, errno.EACCES, f"{name} was not denied")


def require_unreachable(name: str, action: Callable[[], object]) -> None:
    """Require network unreachability (ENETUNREACH), rejecting policy or route fallbacks."""
    _require_errno(name, action, errno.ENETUNREACH, f"{name} was not unreachable")


def connect(address: tuple[str, int]) -> None:
    """Exercise a single numeric TCP endpoint, without DNS or HTTP."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
        client.settimeout(2)
        client.connect(address)


def bind(port: int = 0) -> None:
    """Exercise an unprivileged explicit TCP bind."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind((PROVIDER[0], port))


def exec_canary(*argv: str) -> None:
    """Exercise exec with a harmless baked executable on an exec mount."""
    command = list(argv) or ["/bin/true"]
    _, status = os.waitpid(os.posix_spawn(command[0], command, {}), 0)
    if status != 0:
        raise RuntimeError("exec control exited unsuccessfully")


def build_agent_argv() -> list[str]:
    """Return pinned OpenCode ACP launch arguments for the container."""
    return [
        AGENT,
        "acp",
        "--pure",
        "--hostname",
        INTERNAL_AGENT[0],
        "--port",
        str(INTERNAL_AGENT[1]),
        "--cwd",
        str(WORKSPACE),
    ]


def build_agent_env(config_content: str) -> dict[str, str]:
    """Build a minimal allowlisted environment without inheriting secrets or canary tokens."""
    if not isinstance(config_content, str) or not config_content.strip():
        raise RuntimeError("missing trusted inline OpenCode configuration")
    return {
        "PATH": os.defpath,
        "LANG": "C.UTF-8",
        "OPENCODE_CONFIG_CONTENT": config_content,
        **{key: str(path) for key, path in SCRATCH.items()},
        **{f"OPENCODE_DISABLE_{key}": "1" for key in _OPENCODE_DISABLE_KEYS},
    }


def _reject_json_constant(value: str) -> object:
    raise ValueError(f"unsupported JSON constant in isolation evidence: {value}")


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate isolation evidence key: {key}")
        result[key] = value
    return result


def parse_isolation_evidence(line: str, expected_token: str) -> dict[str, int | bool] | None:
    """Parse and authenticate one stderr ACP_PROOF_ISOLATION_V1 evidence line."""
    if (
        not isinstance(expected_token, str)
        or not expected_token
        or not expected_token.isascii()
        or any(ch.isspace() for ch in expected_token)
    ):
        raise ValueError("expected isolation token must be a non-empty ASCII token")
    if not isinstance(line, str) or not line.startswith(EVIDENCE_PREFIX):
        return None
    stripped = line.rstrip("\r\n")
    if "\n" in stripped or "\r" in stripped:
        raise ValueError("isolation evidence line must be single-line")
    rest = stripped[len(EVIDENCE_PREFIX) :]
    if " " not in rest:
        raise ValueError("malformed isolation evidence line")
    token, raw_payload = rest.split(" ", 1)
    if not token or not hmac.compare_digest(token.encode("utf-8"), expected_token.encode("utf-8")):
        raise ValueError("isolation evidence token mismatch")
    try:
        payload = json.loads(
            raw_payload,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except json.JSONDecodeError as exc:
        raise ValueError("malformed isolation evidence JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("isolation evidence payload must be a JSON object")

    expected_keys = REQUIRED_ISOLATION_KEYS | {"landlock_abi"}
    if set(payload) != expected_keys:
        raise ValueError("isolation evidence keys do not match required V1 schema")

    abi = payload["landlock_abi"]
    if type(abi) is not int or abi < 4:
        raise ValueError("isolation evidence requires integer landlock_abi >= 4")
    validated: dict[str, int | bool] = {"landlock_abi": abi}
    for key in REQUIRED_ISOLATION_KEYS:
        if payload[key] is not True:
            raise ValueError(f"isolation evidence key {key!r} must be true")
        validated[key] = True
    return validated


def observe() -> dict[str, int | bool]:
    """Baseline controls then require denials and positive checks in this PID."""
    # The denied artifacts belong to the disposable private tmpfs, not to
    # agent scratch; they intentionally cannot be cleaned after restriction.
    denied_dir = Path(tempfile.mkdtemp(dir=TMP_ROOT, prefix="acp-denied-"))
    data = denied_dir / "synthetic.txt"
    data.write_bytes(b"synthetic ACP canary\n")
    removable = denied_dir / "remove.txt"
    removable.touch()
    workspace_canary = WORKSPACE / ".acp-canary-write"
    workspace_canary.unlink(missing_ok=True)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind((PROVIDER[0], 0))
        listener.listen(1)
        address = listener.getsockname()
        landlock_actions: dict[str, Callable[[], object]] = {
            "unrelated_read_denied": data.read_bytes,
            "unrelated_write_denied": lambda: os.close(os.open(data, os.O_WRONLY)),
            "unrelated_truncate_denied": lambda: os.close(os.open(data, os.O_WRONLY | os.O_TRUNC)),
            "unrelated_create_denied": (denied_dir / "new-dir").mkdir,
            "unrelated_remove_denied": removable.unlink,
            "workspace_write_denied": lambda: os.close(
                os.open(workspace_canary, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600)
            ),
            "unrelated_exec_denied": lambda: exec_canary("/bin/true"),
            "shell_exec_denied": lambda: exec_canary("/bin/sh", "-c", "exit 0"),
            "other_tcp_connect_denied": lambda: connect(address),
            "tcp_bind_denied": bind,
            "other_tcp_bind_denied": lambda: bind(4096),
        }
        for action in landlock_actions.values():
            action()
        listener.accept()[0].close()
        (denied_dir / "new-dir").rmdir()
        removable.touch()
        workspace_canary.unlink()
        require_unreachable("external_port_landlock_denied", lambda: connect(("192.0.2.1", 443)))

        abi = restrict()
        for name, action in landlock_actions.items():
            require_denied(name, action)
        require_denied("external_port_landlock_denied", lambda: connect(("192.0.2.1", 443)))
    require_unreachable("external_egress_denied", lambda: connect(("192.0.2.1", PROVIDER[1])))
    connect(PROVIDER)
    os.listdir(WORKSPACE)
    with tempfile.TemporaryFile(dir=SCRATCH["TMPDIR"]) as scratch:
        scratch.write(b"synthetic scratch canary\n")
    return {
        "landlock_abi": abi,
        **dict.fromkeys(landlock_actions, True),
        "external_port_landlock_denied": True,
        "external_egress_denied": True,
        "provider_tcp_connect_allowed": True,
        "workspace_list_allowed": True,
        "runtime_scratch_write_allowed": True,
    }


def main() -> None:
    """Only exec the pinned agent after all canaries pass."""
    if sys.argv[1:] or sys.platform != "linux" or os.uname().machine != "aarch64":
        raise RuntimeError("expected the Linux ARM64 ACP proof launcher with no arguments")
    token = os.environ.get(CANARY_TOKEN_ENV, "")
    if not _TOKEN_RE.fullmatch(token):
        raise RuntimeError("missing or invalid ACP proof canary token")
    env = build_agent_env(os.environ.get("OPENCODE_CONFIG_CONTENT", ""))
    for path in (WORKSPACE, *SCRATCH.values()):
        path.mkdir(mode=0o700, exist_ok=True)
    os.chdir(WORKSPACE)
    evidence = observe()
    print(
        f"{EVIDENCE_PREFIX}{token} {json.dumps(evidence, sort_keys=True, separators=(',', ':'))}",
        file=sys.stderr,
        flush=True,
    )
    argv = build_agent_argv()
    # AGENT and argv are pinned constants; env is allowlist-constructed.
    os.execve(AGENT, argv, env)  # nosec B606


if __name__ == "__main__":
    main()
