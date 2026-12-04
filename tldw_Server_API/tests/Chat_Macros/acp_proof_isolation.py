"""Pre-exec Landlock canaries for the pinned Linux ARM64 ACP proof container.

Run as /usr/local/bin/python -IBu /probe/isolation.py, with only stdio
inherited and the trusted synthetic OPENCODE_CONFIG_CONTENT already set.
TCP rules are port-only; the controller must retain Docker --network none.
"""

import ctypes
import errno
import json
import os
import socket
import sys
import tempfile
from pathlib import Path

AGENT = "/opt/opencode"
LOADER = "/lib/ld-linux-aarch64.so.1"
PROVIDER = ("127.0.0.1", 17379)
TMP_ROOT = Path("/tmp")  # nosec B108: private container tmpfs
WORKSPACE = TMP_ROOT / "workspace"
SCRATCH = {
    "HOME": TMP_ROOT / "home",
    "TMPDIR": TMP_ROOT / "acp-runtime",
    **{f"XDG_{key.upper()}_HOME": TMP_ROOT / f"xdg-{key}" for key in ("data", "cache", "config", "state")},
}
EVIDENCE_PREFIX = "ACP_PROOF_ISOLATION_V1 "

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
        rules = {
            AGENT: EXEC | READ,
            LOADER: EXEC | READ,
            **{f"/lib/aarch64-linux-gnu/{lib}": READ for lib in ("libc.so.6", "libpthread.so.0", "libdl.so.2", "libm.so.6")},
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
        port = NetPort(TCP_CONNECT, PROVIDER[1])
        checked(libc.syscall(ADD_RULE, fd, RULE_NET_PORT, ctypes.byref(port), 0), "allow provider TCP port")
        checked(libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "set no_new_privs")
        checked(libc.syscall(RESTRICT_SELF, fd, 0), "restrict current process")
    finally:
        os.close(fd)
    return abi


def require_denied(name, action) -> None:
    """Require policy denial, not a missing file or network route."""
    try:
        action()
    except OSError as exc:
        if exc.errno == errno.EACCES:
            return
        raise
    raise RuntimeError(f"{name} was not denied")


def connect(address: tuple[str, int]) -> None:
    """Exercise a single numeric TCP endpoint, without DNS or HTTP."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
        client.settimeout(2)
        client.connect(address)


def bind() -> None:
    """Exercise an unprivileged explicit TCP bind."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind((PROVIDER[0], 0))


def exec_canary() -> None:
    """Exercise exec with a harmless baked executable on an exec mount."""
    _, status = os.waitpid(os.posix_spawn("/bin/true", ["/bin/true"], {}), 0)
    if status != 0:
        raise RuntimeError("exec control exited unsuccessfully")


def observe() -> dict[str, int | bool]:
    """Baseline controls then require denials and positive checks in this PID."""
    # The denied artifacts belong to the disposable private tmpfs, not to
    # agent scratch; they intentionally cannot be cleaned after restriction.
    denied_dir = Path(tempfile.mkdtemp(dir=TMP_ROOT, prefix="acp-denied-"))
    data = denied_dir / "synthetic.txt"
    data.write_bytes(b"synthetic ACP canary\n")
    removable = denied_dir / "remove.txt"
    removable.touch()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind((PROVIDER[0], 0))
        listener.listen(1)
        address = listener.getsockname()
        actions = {
            "unrelated_read_denied": data.read_bytes,
            "unrelated_write_denied": lambda: os.close(os.open(data, os.O_WRONLY)),
            "unrelated_truncate_denied": lambda: os.close(os.open(data, os.O_WRONLY | os.O_TRUNC)),
            "unrelated_create_denied": (denied_dir / "new-dir").mkdir,
            "unrelated_remove_denied": removable.unlink,
            "unrelated_exec_denied": exec_canary,
            "other_tcp_connect_denied": lambda: connect(address),
            "tcp_bind_denied": bind,
        }
        for action in actions.values():
            action()
        listener.accept()[0].close()
        (denied_dir / "new-dir").rmdir()
        removable.touch()

        abi = restrict()
        for name, action in actions.items():
            require_denied(name, action)
    connect(PROVIDER)
    os.listdir(WORKSPACE)
    with tempfile.TemporaryFile(dir=SCRATCH["TMPDIR"]) as scratch:
        scratch.write(b"synthetic scratch canary\n")
    return {
        "landlock_abi": abi,
        **dict.fromkeys(actions, True),
        "provider_tcp_connect_allowed": True,
        "workspace_list_allowed": True,
        "runtime_scratch_write_allowed": True,
    }


def main() -> None:
    """Only exec the pinned agent after all canaries pass."""
    if sys.argv[1:] or sys.platform != "linux" or os.uname().machine != "aarch64":
        raise RuntimeError("expected the Linux ARM64 ACP proof launcher with no arguments")
    if not (config := os.environ.get("OPENCODE_CONFIG_CONTENT")):
        raise RuntimeError("missing trusted inline OpenCode configuration")
    for path in (WORKSPACE, *SCRATCH.values()):
        path.mkdir(mode=0o700, exist_ok=True)
    env = {
        "PATH": os.defpath,
        "LANG": "C.UTF-8",
        "OPENCODE_CONFIG_CONTENT": config,
        **{key: str(path) for key, path in SCRATCH.items()},
        **{
            f"OPENCODE_DISABLE_{key}": "1"
            for key in (
                "AUTOUPDATE", "MODELS_FETCH", "DEFAULT_PLUGINS", "PROJECT_CONFIG",
                "LSP_DOWNLOAD", "EXTERNAL_SKILLS", "AUTOCOMPACT", "SHARE",
            )
        },
    }
    os.chdir(WORKSPACE)
    evidence = observe()
    print(EVIDENCE_PREFIX + json.dumps(evidence, separators=(",", ":")), file=sys.stderr, flush=True)
    os.execve(AGENT, [AGENT, "acp"], env)


if __name__ == "__main__":
    main()
