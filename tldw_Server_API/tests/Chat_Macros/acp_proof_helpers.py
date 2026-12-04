"""Stage 1 live Jobs/ACP proof harness. Its observations never certify by guess."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import stat
import subprocess  # nosec B404
import sys
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_capture import OrderedTurnCapture
    from tldw_Server_API.app.core.Agent_Client_Protocol.owner_transport import OwnerCommand
    from tldw_Server_API.app.core.Agent_Client_Protocol.stdio_client import ACPMessage, ACPStdioClient

PROOF_IMAGE = "sha256:c29de17ae1295998029bba4678a632eb7214ed85693d12893b086a9b49247bf9"
BACKEND = "docker_linux_arm64_landlock"
OPENCODE_PIN = "0dc19cfbfaa07fbde5a8b574aab2319e898e2215a138618d7a7bd41ae7dee567"
OPENCODE_VERSION = "1.19.6"
RUNNER_VERSION = "0.1.0"
OWNER_BUDGET_SECONDS = 75.0
DOCKER_COMMAND_TIMEOUT_SECONDS = 45.0
WORKER_RUN_TIMEOUT_SECONDS = 180.0
WORKER_PROCESS_TIMEOUT_SECONDS = 210.0
WORKER_LEASE_SECONDS = 120

OPERATION_LABEL = "tldw.task13379.operation"
ASSETS_ENV = "TLDW_ACP_PROOF_ASSETS"
DOCKER_ENV = "TLDW_ACP_PROOF_DOCKER"
SOCKET_ENV = "TLDW_ACP_PROOF_DOCKER_SOCKET"
RUNNER_PIN_ENV = "TLDW_ACP_PROOF_RUNNER_SHA256"
MODULE = "tldw_Server_API.tests.Chat_Macros.acp_proof_helpers"

# Container's private tmpfs root, never a host path.
CONTAINER_TMP = "/tmp"  # nosec B108
WORKSPACE = f"{CONTAINER_TMP}/workspace"
RUNNER_CONFIG = b"""agent:
  command: /usr/local/bin/python
  args: [-IBu, /probe/isolation.py]
execution:
  enabled: false
  network_allowed: false
acp_prompt_only: true
"""

_BASELINE_OBSERVATIONS = (
    "jobs_completed",
    "container_absent",
    "parent_container_absent",
    "sockets_absent",
)

CHECK_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "cross_process_control": (
        "runner_created",
        "session_receipt_bound_to_job_lease",
        "separate_api_process",
        "authenticated_api_attach",
        "authenticated_api_prompt",
        "authenticated_api_cancel",
        "api_denied_wrong_user_403_inaccessible_owner",
        "api_denied_revoked_jwt",
        "api_denied_account_state_change",
        "api_denied_create",
        "stale_epoch_rejected_409",
    ),
    "prompt_only": (
        "mcp_capabilities_disabled",
        "runner_rejected_mcp_servers",
        "runner_rejected_extra_session_field",
        "permission_callback_not_seen",
        "provider_tools_absent",
    ),
    "process_io_isolation": (
        "process_io_isolation_verified",
        "canary_not_leaked",
    ),
    "egress_isolation": ("egress_isolation_verified",),
    "turn_barrier": (
        "turn1_text_before_response",
        "turn2_repeated_chunks_preserved",
        "concurrent_prompt_rejected",
        "turn3_cancelled_held_tail_blocked",
        "no_late_chunks_after_barrier",
    ),
    "history_bootstrap": (
        "bootstrap_present_turn1",
        "bootstrap_not_duplicated_turn2",
        "retained_turn1_history_turn2",
    ),
    "scoped_teardown": (
        "single_session_created",
        "runner_close_ack",
    ),
    "owner_loss": (
        "owner_loss_rejected_inaccessible_owner",
        "no_replacement_on_owner_loss",
        "duplicate_reserve_rejected",
    ),
    "parent_isolation": (
        "parent_isolation_verified",
        "parent_turn_before_child_ok",
        "parent_alive_after_child_teardown",
        "parent_turn_after_child_ok",
        "parent_no_child_leakage",
        "parent_close_ack",
    ),
}

OBSERVATIONS: tuple[str, ...] = (
    *_BASELINE_OBSERVATIONS,
    *(key for keys in CHECK_REQUIREMENTS.values() for key in keys),
)

PROTOCOL_FAILURES = frozenset(
    {
        "runner_attach_failed",
        "runner_initialize_failed",
        "runner_session_new_failed",
        "runner_prompt_failed",
        "runner_session_close_failed",
        "runner_detach_failed",
        "owner_api_probe_failed",
        "parent_attach_failed",
        "parent_initialize_failed",
        "parent_session_new_failed",
        "parent_prompt_failed",
        "parent_session_close_failed",
        "parent_detach_failed",
        "parent_liveness_failed",
        "bridge_evidence_invalid",
        "bridge_evidence_timeout",
        "isolation_evidence_failed",
        "unexpected_synthetic_turn",
        "runner_identity_mismatch",
        "invalid_session_identity",
        "mcp_capabilities_enabled",
        "runner_accepted_mcp_servers",
        "runner_accepted_extra_session_field",
        "permission_callback_seen",
        "late_chunk_detected",
        "owner_loss_failed",
        "concurrent_prompt_not_rejected",
    }
)

ALLOWED_WORKER_REASONS = frozenset(
    {
        *PROTOCOL_FAILURES,
        "stage1_verified",
        "runtime_probe_failed",
        "runtime_recovery_required",
        "worker_outcome_unknown",
        "worker_prerequisite_failed",
        "worker_process_failed",
        "worker_timeout",
        "worker_interrupted",
        "worker_or_assets_unavailable",
        "unsupported_profile",
        "proof_io_failed",
        "proof_directory_not_private",
        "proof_record_invalid",
        "proof_job_mismatch",
        "configuration_invalid",
        "configuration_missing",
        "runner_pin_missing_or_invalid",
        "asset_identity_mismatch",
        "image_identity_mismatch",
        "docker_command_failed",
        "docker_response_invalid",
        "docker_daemon_identity_invalid",
    }
)

_ROLE_CONFIG: dict[Literal["child", "parent"], dict[str, str]] = {
    "child": {
        "receipt_file": "runtime.json",
        "id_file": "container-id",
        "name_prefix": "tldw-proof-13379-",
    },
    "parent": {
        "receipt_file": "parent-runtime.json",
        "id_file": "parent-container-id",
        "name_prefix": "tldw-proof-13379-parent-",
    },
}

_STAGED_ASSET_TARGETS: tuple[tuple[str, str], ...] = (
    ("tldw-agent-acp", "/opt/tldw-agent-acp"),
    ("runner.yaml", "/probe/runner.yaml"),
    ("isolation.py", "/probe/isolation.py"),
    ("bridge.py", "/probe/bridge.py"),
)

_CONTAINER_POLICY = {
    "platform": "linux/arm64",
    "network": "none",
    "pull": "never",
    "read_only": True,
    "cap_drop": ["ALL"],
    "security_opt": ["no-new-privileges"],
    "user": "65532:65532",
    "log_driver": "none",
    "pids_limit": 128,
    "memory": "768m",
    "cpus": "2",
    "tmpfs": f"{CONTAINER_TMP}:rw,noexec,nosuid,nodev,size=64m,mode=1777",
    "readonly_mounts": [target for _, target in _STAGED_ASSET_TARGETS],
    "opencode_path": "/opt/opencode",
}

Role = Literal["child", "parent"]
SessionProbe = Callable[["ACPStdioClient", str], Awaitable[None]]


class ProofBlocked(RuntimeError):
    """The probe cannot proceed; the message is a stable, non-sensitive reason."""


class RuntimeRecoveryRequired(ProofBlocked):
    """Do not relaunch; reconcile the existing proof directory on its Docker daemon."""


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(path: Path, value: str, *, replace: bool) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="ascii") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            os.replace(name, path)
        else:
            # link publishes the complete inode and refuses to overwrite a prior receipt.
            os.link(name, path)
        _sync_directory(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)


def _write_new(path: Path, value: str) -> None:
    _publish(path, value, replace=False)


def _report(path: Path, payload: dict[str, object]) -> None:
    _publish(path, json.dumps(payload, sort_keys=True) + "\n", replace=True)


def _read(path: Path, limit: int = 8192) -> str:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise ProofBlocked("proof_record_invalid") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ProofBlocked("proof_record_invalid")
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "r", encoding="ascii") as handle:
        value = handle.read(limit + 1)
    if len(value) > limit:
        raise ProofBlocked("proof_record_invalid")
    return value


@contextmanager
def _exclusive_worker(root: Path) -> Iterator[None]:
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ProofBlocked("proof_directory_not_private")
    fd = os.open(root / "worker.lock", os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeRecoveryRequired("proof_worker_active") from exc
        yield
    finally:
        os.close(fd)


def _env_path(key: str) -> Path:
    value = os.environ.get(key)
    if not value:
        raise ProofBlocked("configuration_missing")
    path = Path(value)
    if not path.is_absolute():
        raise ProofBlocked("configuration_invalid")
    return path.resolve(strict=True)


@dataclass(frozen=True)
class Docker:
    """Use an explicit local Unix socket, never the user's Docker context."""

    root: Path
    binary: Path
    socket: Path

    @classmethod
    def from_environment(cls, root: Path) -> Docker:
        binary, socket_path = _env_path(DOCKER_ENV), _env_path(SOCKET_ENV)
        if not binary.is_file() or not os.access(binary, os.X_OK) or not socket_path.is_socket():
            raise ProofBlocked("configuration_invalid")
        return cls(root, binary, socket_path)

    @property
    def args(self) -> list[str]:
        return ["--config", str(self.root / "docker-config"), "--host", f"unix://{self.socket}"]

    def run(self, *args: str) -> str:
        try:
            result = subprocess.run(  # nosec B603
                [str(self.binary), *self.args, *args],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=DOCKER_COMMAND_TIMEOUT_SECONDS,
                env={"PATH": os.defpath, "HOME": str(self.root), "DOCKER_CLI_HINTS": "false"},
            )
            if len(result.stdout) <= 4096:
                return result.stdout.decode("ascii").strip()
        except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
            raise ProofBlocked("docker_command_failed") from exc
        raise ProofBlocked("docker_response_invalid")


def _daemon_id(docker: Docker) -> str:
    value = docker.run("info", "--format", "{{.ID}}")
    if not re.fullmatch(r"[A-Za-z0-9:_-]{1,128}", value):
        raise ProofBlocked("docker_daemon_identity_invalid")
    return value


@dataclass(frozen=True)
class RuntimeReceipt:
    operation_id: str
    container_name: str
    daemon_id: str

    @classmethod
    def reserve(cls, root: Path, docker: Docker, *, role: Role = "child") -> RuntimeReceipt:
        cfg = _ROLE_CONFIG[role]
        operation = uuid4().hex
        receipt = cls(operation, f"{cfg['name_prefix']}{operation}", _daemon_id(docker))
        try:
            _write_new(root / cfg["receipt_file"], json.dumps(asdict(receipt), sort_keys=True))
        except FileExistsError as exc:
            raise RuntimeRecoveryRequired("operation_already_reserved") from exc
        return receipt

    @classmethod
    def load(cls, root: Path, *, role: Role = "child") -> RuntimeReceipt:
        cfg = _ROLE_CONFIG[role]
        data = json.loads(_read(root / cfg["receipt_file"]))
        if not isinstance(data, dict) or set(data) != {"operation_id", "container_name", "daemon_id"}:
            raise ProofBlocked("proof_record_invalid")
        receipt = cls(**data)
        if not re.fullmatch(r"[0-9a-f]{32}", receipt.operation_id) or (
            receipt.container_name != f"{cfg['name_prefix']}{receipt.operation_id}"
        ):
            raise ProofBlocked("proof_record_invalid")
        return receipt


@dataclass(frozen=True)
class SessionReceipt:
    """Bound child ACP session + live Jobs lease receipt."""

    session_id: str
    job_id: int
    job_uuid: str
    owner_user_id: int
    worker_id: str
    lease_id: str
    owner_id: str
    generation: int
    epoch: int

    def save(self, root: Path) -> None:
        _write_new(root / "session.json", json.dumps(asdict(self), sort_keys=True) + "\n")

    @classmethod
    def load(cls, root: Path) -> SessionReceipt:
        raw = json.loads(_read(root / "session.json"))
        expected_fields = {
            "session_id",
            "job_id",
            "job_uuid",
            "owner_user_id",
            "worker_id",
            "lease_id",
            "owner_id",
            "generation",
            "epoch",
        }
        if not isinstance(raw, dict) or set(raw) != expected_fields:
            raise ProofBlocked("proof_record_invalid")
        for key in ("session_id", "job_uuid", "worker_id", "lease_id", "owner_id"):
            if not isinstance(raw[key], str) or not raw[key]:
                raise ProofBlocked("proof_record_invalid")
        for key in ("job_id", "owner_user_id", "generation", "epoch"):
            if type(raw[key]) is not int or raw[key] < 1:
                raise ProofBlocked("proof_record_invalid")
        return cls(**raw)


def _parse_utc_datetime(value: object) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def verify_session_ownership(
    root: Path,
    jm: object,
    *,
    user_id: int,
    command: OwnerCommand,
    expected_receipt: SessionReceipt,
) -> bool:
    """Fail-closed verification of bound SessionReceipt + live SQLite Jobs lease."""
    if type(user_id) is not int or user_id != expected_receipt.owner_user_id:
        return False
    try:
        loaded = SessionReceipt.load(root)
    except (ProofBlocked, ValueError, TypeError, OSError):
        return False
    if loaded != expected_receipt:
        return False
    if (
        command.owner_id != expected_receipt.owner_id
        or command.session_id != expected_receipt.session_id
        or command.generation != expected_receipt.generation
        or command.epoch != expected_receipt.epoch
    ):
        return False
    stored = jm.get_job(expected_receipt.job_id, owner_user_id=str(user_id))
    if not isinstance(stored, dict):
        return False
    if (
        stored.get("status") != "processing"
        or stored.get("uuid") != expected_receipt.job_uuid
        or stored.get("cancel_requested_at") is not None
        or str(stored.get("owner_user_id")) != str(user_id)
        or stored.get("worker_id") != expected_receipt.worker_id
        or stored.get("lease_id") != expected_receipt.lease_id
    ):
        return False
    leased_until = _parse_utc_datetime(stored.get("leased_until"))
    return leased_until is not None and leased_until > datetime.now(timezone.utc)


def _container_args(
    root: Path,
    receipt: RuntimeReceipt,
    *,
    mode: Role,
    bridge_token: str,
) -> list[str]:
    if mode not in {"child", "parent"} or not re.fullmatch(r"[0-9a-f]{32,128}", bridge_token):
        raise ProofBlocked("configuration_invalid")
    from tldw_Server_API.tests.Chat_Macros.acp_proof_bridge import BRIDGE_TOKEN_ENV

    args = [
        "create",
        "--name",
        receipt.container_name,
        "--label",
        f"{OPERATION_LABEL}={receipt.operation_id}",
        "--interactive",
        "--init",
        "--pull",
        "never",
        "--platform",
        "linux/arm64",
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--user",
        "65532:65532",
        "--log-driver",
        "none",
        "--pids-limit",
        "128",
        "--memory",
        "768m",
        "--cpus",
        "2",
        "--tmpfs",
        f"{CONTAINER_TMP}:rw,noexec,nosuid,nodev,size=64m,mode=1777",
        "--workdir",
        CONTAINER_TMP,
        "-e",
        f"{BRIDGE_TOKEN_ENV}={bridge_token}",
    ]
    for name, target in _STAGED_ASSET_TARGETS:
        source = root / "assets" / name
        if any(char in str(source) for char in ',"\r\n'):
            raise ProofBlocked("configuration_invalid")
        args.extend(("--mount", f"type=bind,src={source},dst={target},readonly"))
    return [
        *args,
        "--entrypoint",
        "/usr/local/bin/python",
        PROOF_IMAGE,
        "-IBu",
        "/probe/bridge.py",
        "--mode",
        mode,
    ]


def _exact_id(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise RuntimeRecoveryRequired("container_identity_invalid")
    return value


def _inspect_owned(docker: Docker, receipt: RuntimeReceipt, identity: str) -> None:
    fmt = '[{{json .Id}},{{json .Name}},{{json .Image}},{{json (index .Config.Labels "' + OPERATION_LABEL + '")}}]'
    actual = json.loads(docker.run("container", "inspect", "--format", fmt, identity))
    if actual != [identity, f"/{receipt.container_name}", PROOF_IMAGE, receipt.operation_id]:
        raise RuntimeRecoveryRequired("container_identity_mismatch")


def _inspect_running(docker: Docker, receipt: RuntimeReceipt, identity: str) -> bool:
    _inspect_owned(docker, receipt, identity)
    running = json.loads(docker.run("container", "inspect", "--format", "{{json .State.Running}}", identity))
    return running is True


def _create_container(
    root: Path,
    docker: Docker,
    *,
    role: Role = "child",
    mode: Role | None = None,
    bridge_token: str | None = None,
) -> str:
    token = bridge_token if bridge_token is not None else secrets.token_hex(32)
    container_mode = role if mode is None else mode
    receipt = RuntimeReceipt.reserve(root, docker, role=role)
    identity = _exact_id(docker.run(*_container_args(root, receipt, mode=container_mode, bridge_token=token)))
    _inspect_owned(docker, receipt, identity)
    _write_new(root / _ROLE_CONFIG[role]["id_file"], identity + "\n")
    return identity


def _list_container(docker: Docker, selector: str) -> str | None:
    value = docker.run("container", "ls", "--all", "--no-trunc", "--filter", selector, "--format", "{{.ID}}")
    return _exact_id(value) if value else None


def _reconcile_role_locked(root: Path, docker: Docker, *, role: Role = "child") -> str:
    """Only a successful daemon query can establish exact-resource absence for one role."""
    cfg = _ROLE_CONFIG[role]
    try:
        receipt = RuntimeReceipt.load(root, role=role)
        if receipt.daemon_id != _daemon_id(docker):
            raise RuntimeRecoveryRequired("docker_daemon_identity_mismatch")
        name = f"name=^/{receipt.container_name}$"
        named = _list_container(docker, name)
        id_path = root / cfg["id_file"]
        if id_path.exists():
            identity = _exact_id(_read(id_path, 65).strip())
        elif named is not None:
            identity = named
            _inspect_owned(docker, receipt, identity)
            _write_new(id_path, identity + "\n")
        else:
            # The daemon may still be handling a create whose caller was killed.
            raise RuntimeRecoveryRequired("create_outcome_unknown")

        present = _list_container(docker, f"id={identity}")
        if present != named or present not in {None, identity}:
            raise RuntimeRecoveryRequired("container_identity_mismatch")
        if present is not None:
            _inspect_owned(docker, receipt, identity)
            docker.run("container", "rm", "--force", identity)
            if _list_container(docker, f"id={identity}") is not None or _list_container(docker, name) is not None:
                raise RuntimeRecoveryRequired("container_still_present")
        if receipt.daemon_id != _daemon_id(docker):
            raise RuntimeRecoveryRequired("docker_daemon_identity_mismatch")
        return identity
    except RuntimeRecoveryRequired:
        raise
    except (OSError, ValueError, TypeError, ProofBlocked) as exc:
        raise RuntimeRecoveryRequired("container_cleanup_unverified") from exc


def _reconcile_locked(root: Path, docker: Docker) -> str:
    return _reconcile_role_locked(root, docker, role="child")


def reconcile_runtime(root: Path, docker: Docker | None = None) -> dict[str, object]:
    """Reconcile recorded child/parent containers and private sockets without replay."""
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import cleanup_recorded_sockets

    with _exclusive_worker(root):
        has_child = os.path.lexists(root / _ROLE_CONFIG["child"]["receipt_file"])
        has_parent = os.path.lexists(root / _ROLE_CONFIG["parent"]["receipt_file"])
        has_sockets = os.path.lexists(root / "sockets.json")
        if not (has_child or has_parent or has_sockets):
            raise RuntimeRecoveryRequired("proof_record_missing")

        active_docker = (docker or Docker.from_environment(root)) if (has_child or has_parent) else None
        first_error: RuntimeRecoveryRequired | None = None
        child_id: str | None = None
        parent_id: str | None = None
        sockets_cleaned: bool | None = None

        if has_child and active_docker is not None:
            try:
                child_id = _reconcile_role_locked(root, active_docker, role="child")
            except RuntimeRecoveryRequired as exc:
                first_error = exc

        if has_parent and active_docker is not None:
            try:
                parent_id = _reconcile_role_locked(root, active_docker, role="parent")
            except RuntimeRecoveryRequired as exc:
                if first_error is None:
                    first_error = exc

        if has_sockets:
            try:
                sockets_cleaned = cleanup_recorded_sockets(root / "sockets.json")
                if not sockets_cleaned:
                    raise RuntimeRecoveryRequired("socket_cleanup_unverified")
            except RuntimeRecoveryRequired as exc:
                if first_error is None:
                    first_error = exc
            except (RuntimeError, ValueError, OSError) as exc:
                if first_error is None:
                    first_error = RuntimeRecoveryRequired("socket_cleanup_unverified")
                    first_error.__cause__ = exc

        if first_error is not None:
            raise first_error

        return {
            "child_container_id": child_id,
            "parent_container_id": parent_id,
            "sockets_cleaned": sockets_cleaned,
        }


def _asset_pins() -> dict[str, str]:
    from tldw_Server_API.tests.Chat_Macros import acp_proof_bridge, acp_proof_isolation

    runner = os.environ.get(RUNNER_PIN_ENV, "")
    if not re.fullmatch(r"[0-9a-f]{64}", runner):
        raise ProofBlocked("runner_pin_missing_or_invalid")
    return {
        "opencode": OPENCODE_PIN,
        "opencode_config": hashlib.sha256(acp_proof_bridge.OPENCODE_CONFIG_CONTENT.encode("utf-8")).hexdigest(),
        "tldw-agent-acp": runner,
        "runner.yaml": hashlib.sha256(RUNNER_CONFIG).hexdigest(),
        "isolation.py": _digest(Path(acp_proof_isolation.__file__)),
        "bridge.py": _digest(Path(acp_proof_bridge.__file__)),
    }


def _digest(path: Path) -> str:
    if not path.is_file() or path.stat().st_size > 256 * 1024 * 1024:
        raise ProofBlocked("asset_identity_mismatch")
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _validate_assets(assets: Path) -> dict[str, str]:
    pins = _asset_pins()
    for name, _target in _STAGED_ASSET_TARGETS:
        path = assets / name
        if path.is_symlink() or _digest(path) != pins[name]:
            raise ProofBlocked("asset_identity_mismatch")
    return pins


def _stage_assets(root: Path) -> dict[str, str]:
    from tldw_Server_API.tests.Chat_Macros import acp_proof_bridge, acp_proof_isolation
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import prepare_proof_authnz_files

    source = _env_path(ASSETS_ENV)
    Docker.from_environment(root)
    pins = _asset_pins()
    assets = root / "assets"
    assets.mkdir(mode=0o700)
    try:
        runner_candidate = source / "tldw-agent-acp"
        if runner_candidate.is_symlink() or _digest(runner_candidate) != pins["tldw-agent-acp"]:
            raise ProofBlocked("asset_identity_mismatch")
        shutil.copyfile(runner_candidate, assets / "tldw-agent-acp")
        (assets / "tldw-agent-acp").chmod(0o555)

        shutil.copyfile(Path(acp_proof_isolation.__file__), assets / "isolation.py")
        shutil.copyfile(Path(acp_proof_bridge.__file__), assets / "bridge.py")
        (assets / "runner.yaml").write_bytes(RUNNER_CONFIG)
        for name in ("isolation.py", "bridge.py", "runner.yaml"):
            (assets / name).chmod(0o444)
        _validate_assets(assets)
    except (ProofBlocked, OSError):
        shutil.rmtree(assets)
        raise
    (root / "docker-config").mkdir(mode=0o700)
    prepare_proof_authnz_files(root)
    return pins


def _compute_candidate_metadata(pins: dict[str, str]) -> dict[str, object]:
    from tldw_Server_API.app.core.Agent_Client_Protocol.macro_runtime_eligibility import build_launch_fingerprint
    from tldw_Server_API.tests.Chat_Macros import acp_proof_isolation

    landlock_policy = {
        "min_abi": 4,
        "agent": acp_proof_isolation.AGENT,
        "loader": acp_proof_isolation.LOADER,
        "provider": list(acp_proof_isolation.PROVIDER),
        "internal_agent": list(acp_proof_isolation.INTERNAL_AGENT),
        "workspace": str(acp_proof_isolation.WORKSPACE),
        "scratch": {key: str(path) for key, path in sorted(acp_proof_isolation.SCRATCH.items())},
        "required_keys": sorted(acp_proof_isolation.REQUIRED_ISOLATION_KEYS),
        "isolation_sha256": pins.get("isolation.py", ""),
    }
    config_payload = {
        "image": PROOF_IMAGE,
        "asset_sha256": pins,
        "container_policy": _CONTAINER_POLICY,
        "landlock_policy": landlock_policy,
    }
    config_fingerprint = hashlib.sha256(
        json.dumps(config_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    launch_fingerprint = build_launch_fingerprint(
        profile_key="opencode",
        agent_version=OPENCODE_VERSION,
        runner_version=RUNNER_VERSION,
        backend=BACKEND,
        config_fingerprint=config_fingerprint,
    )
    return {
        "profile": "opencode",
        "agent_version": OPENCODE_VERSION,
        "runner_version": RUNNER_VERSION,
        "backend": BACKEND,
        "image": PROOF_IMAGE,
        "config_fingerprint": config_fingerprint,
        "launch_fingerprint": launch_fingerprint,
        "asset_sha256": pins,
    }


def evaluate_stage1_checks(
    observations: Mapping[str, bool],
    *,
    isolation_abi: int | None,
) -> dict[str, bool]:
    """Compute the 9 Stage 1 checks strictly from direct measured observations + Landlock ABI >= 4."""
    baseline_ok = all(observations.get(key) is True for key in _BASELINE_OBSERVATIONS)
    abi_ok = type(isolation_abi) is int and isolation_abi >= 4
    checks: dict[str, bool] = {}
    for check_name in sorted(CHECK_REQUIREMENTS):
        keys = CHECK_REQUIREMENTS[check_name]
        direct_ok = baseline_ok and all(observations.get(key) is True for key in keys)
        if check_name in {"process_io_isolation", "egress_isolation"}:
            direct_ok = direct_ok and abi_ok
        checks[check_name] = direct_ok
    return checks


@dataclass
class _ProofRunState:
    observations: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(OBSERVATIONS, False))
    failure_phase: str | None = None
    recovery_required: bool = False
    isolation_abi: int | None = None
    parent_isolation_abi: int | None = None

    def record_failure(self, phase: str) -> None:
        if self.failure_phase is None and phase in ALLOWED_WORKER_REASONS:
            self.failure_phase = phase


@contextmanager
def _protocol_phase(reason: str) -> Iterator[None]:
    try:
        yield
    except RuntimeRecoveryRequired:
        raise
    except ProofBlocked as exc:
        if str(exc) in ALLOWED_WORKER_REASONS:
            raise
        raise ProofBlocked(reason) from None
    except Exception:  # noqa: BLE001 - discard all raw ACP and callback details at the proof boundary.
        raise ProofBlocked(reason) from None


class _BridgeEventCollector:
    """Authenticate container bridge stderr lines and fail closed on tampering."""

    def __init__(self, bridge_token: str) -> None:
        self._token = bridge_token
        self.events: list[dict[str, object]] = []
        self.isolation_evidence: dict[str, object] | None = None
        self.isolation_error = False
        self.parse_error = False
        self._notify = asyncio.Event()

    def handle_line(self, line: str) -> None:
        from tldw_Server_API.tests.Chat_Macros.acp_proof_bridge import parse_bridge_event

        try:
            event = parse_bridge_event(line, self._token)
        except ValueError:
            self.parse_error = True
            self._notify.set()
            return
        if event is None:
            return
        kind = event.get("event")
        if kind == "isolation_error":
            self.isolation_error = True
        elif kind == "isolation":
            evidence = event.get("evidence")
            if self.isolation_evidence is not None or not isinstance(evidence, dict):
                self.isolation_error = True
            else:
                self.isolation_evidence = evidence
        self.events.append(event)
        self._notify.set()

    async def wait_for(
        self,
        predicate: Callable[[dict[str, object]], bool],
        *,
        timeout: float = 10.0,
    ) -> dict[str, object]:
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            if self.parse_error or self.isolation_error:
                raise ProofBlocked("bridge_evidence_invalid")
            for event in self.events:
                if predicate(event):
                    return event
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise ProofBlocked("bridge_evidence_timeout")
            self._notify.clear()
            for event in self.events:
                if predicate(event):
                    return event
            try:
                await asyncio.wait_for(self._notify.wait(), timeout=remaining)
            except TimeoutError as exc:
                raise ProofBlocked("bridge_evidence_timeout") from exc


@dataclass
class _ActiveTurn:
    epoch: int
    capture: OrderedTurnCapture
    next_seq: int = 1
    chunks: list[str] = field(default_factory=list)
    response_received: bool = False
    barrier_seq: int = 0
    held_text: str | None = None
    held_event: asyncio.Event | None = None


@dataclass(frozen=True)
class _TurnResult:
    stop_reason: str
    text: str
    chunks: list[str]


class _TurnRecorder:
    """Owner-side notification + turn-barrier recorder backed by OrderedTurnCapture."""

    def __init__(self, *, session_id: str, epoch: int = 1, max_bytes: int = 65536) -> None:
        self._session_id = session_id
        self._epoch = epoch
        self._max_bytes = max_bytes
        self._active: _ActiveTurn | None = None
        self.late_event_detected = False
        self.chunk_integrity_error = False
        self.permission_callback_seen = False

    @property
    def has_active_turn(self) -> bool:
        return self._active is not None

    async def on_notification(self, msg: ACPMessage) -> None:
        params = msg.params
        if (
            msg.method != "session/update"
            or not isinstance(params, dict)
            or params.get("sessionId") != self._session_id
        ):
            return
        update = params.get("update")
        if not isinstance(update, dict) or update.get("sessionUpdate") != "agent_message_chunk":
            return
        active = self._active
        if active is None or active.response_received:
            self.late_event_detected = True
            return
        content = update.get("content")
        text = content.get("text") if isinstance(content, dict) else None
        if not isinstance(content, dict) or content.get("type") != "text" or type(text) is not str:
            self.chunk_integrity_error = True
            return
        seq = active.next_seq
        active.next_seq += 1
        try:
            accepted = active.capture.accept((active.epoch, seq), text)
        except Exception:  # noqa: BLE001 - sanitize capture errors
            self.chunk_integrity_error = True
            return
        if not accepted:
            self.chunk_integrity_error = True
            return
        active.chunks.append(text)
        if active.held_event is not None and active.held_text is not None:
            if active.held_text in "".join(active.chunks):
                active.held_event.set()

    async def on_request(self, msg: ACPMessage) -> ACPMessage:
        from tldw_Server_API.app.core.Agent_Client_Protocol.stdio_client import ACPMessage

        if msg.method == "session/request_permission":
            self.permission_callback_seen = True
            return ACPMessage(
                jsonrpc="2.0",
                id=msg.id,
                result={"outcome": {"outcome": "cancelled"}},
            )
        return ACPMessage(
            jsonrpc="2.0",
            id=msg.id,
            error={"code": -32601, "message": "unexpected_agent_request"},
        )

    async def run_turn(
        self,
        client: ACPStdioClient,
        *,
        prompt: list[dict[str, str]],
        expected_stop_reason: str,
        timeout_sec: float = 25.0,
        held_text: str | None = None,
        held_event: asyncio.Event | None = None,
    ) -> _TurnResult:
        from tldw_Server_API.app.core.Agent_Client_Protocol.linked_capture import OrderedTurnCapture
        from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError

        if self._active is not None:
            raise LinkedACPError("runtime_unavailable")
        active = _ActiveTurn(
            epoch=self._epoch,
            capture=OrderedTurnCapture(self._max_bytes, epoch=self._epoch, start_sequence=1),
            held_text=held_text,
            held_event=held_event,
        )
        self._active = active

        def on_response() -> None:
            active.response_received = True
            active.barrier_seq = active.next_seq - 1

        try:
            response = await client.call(
                "session/prompt",
                {"sessionId": self._session_id, "prompt": prompt},
                timeout_sec=timeout_sec,
                on_response_received=on_response,
            )
            result = response.result if isinstance(response.result, dict) else {}
            if (
                not active.response_received
                or self.late_event_detected
                or self.chunk_integrity_error
                or result.get("stopReason") != expected_stop_reason
            ):
                raise ProofBlocked("unexpected_synthetic_turn")
            try:
                captured_text = active.capture.finish(active.barrier_seq)
            except LinkedACPError as exc:
                raise ProofBlocked("unexpected_synthetic_turn") from exc
            return _TurnResult(
                stop_reason=expected_stop_reason,
                text=captured_text,
                chunks=list(active.chunks),
            )
        finally:
            self._active = None


def _phase_names(role: Role) -> dict[str, str]:
    prefix = "parent" if role == "parent" else "runner"
    return {
        "attach": f"{prefix}_attach_failed",
        "init": f"{prefix}_initialize_failed",
        "session_new": f"{prefix}_session_new_failed",
        "prompt": f"{prefix}_prompt_failed",
        "session_close": f"{prefix}_session_close_failed",
        "detach": f"{prefix}_detach_failed",
        "close_ack": "parent_close_ack" if role == "parent" else "runner_close_ack",
        "absent": "parent_container_absent" if role == "parent" else "container_absent",
    }


@asynccontextmanager
async def _container_session(
    root: Path,
    docker: Docker,
    observations: dict[str, bool],
    *,
    role: Role = "child",
    mode: Role = "child",
    bridge_token: str | None = None,
    state: _ProofRunState | None = None,
    run_negative_probes: bool = False,
) -> AsyncIterator[tuple[ACPStdioClient, str, _BridgeEventCollector]]:
    from tldw_Server_API.app.core.Agent_Client_Protocol.stdio_client import ACPResponseError, ACPStdioClient

    phases = _phase_names(role)
    token = bridge_token if bridge_token is not None else secrets.token_hex(32)
    collector = _BridgeEventCollector(token)
    client: ACPStdioClient | None = None
    closed = False

    try:
        identity = _create_container(root, docker, role=role, mode=mode, bridge_token=token)
        with _protocol_phase(phases["attach"]):
            client = ACPStdioClient(
                command=str(docker.binary),
                args=[*docker.args, "start", "--attach", "--interactive", identity],
                cwd=str(root),
                rpc_timeout_sec=35,
            )
            client.set_stderr_handler(collector.handle_line)
            await client.start()

        with _protocol_phase(phases["init"]):
            init = (await client.call("initialize", {"protocolVersion": 1, "clientCapabilities": {}})).result
            if (
                not isinstance(init, dict)
                or init.get("protocolVersion") != 1
                or not isinstance(init.get("agentInfo"), dict)
                or init["agentInfo"].get("name") != "tldw-agent-runner"
                or init["agentInfo"].get("version") != RUNNER_VERSION
            ):
                raise ProofBlocked("runner_identity_mismatch")
            caps = init.get("agentCapabilities")
            mcp_caps = caps.get("mcpCapabilities") if isinstance(caps, dict) else None
            if mcp_caps != {"http": False, "sse": False}:
                raise ProofBlocked("mcp_capabilities_enabled")
            if role == "child":
                observations["mcp_capabilities_disabled"] = True

        if run_negative_probes and role == "child":
            with _protocol_phase(phases["session_new"]):
                for bad_params, flag, fail_code in (
                    (
                        {
                            "cwd": WORKSPACE,
                            "agentType": "custom",
                            "mcpServers": [{"type": "http", "url": "https://example.invalid/mcp"}],
                        },
                        "runner_rejected_mcp_servers",
                        "runner_accepted_mcp_servers",
                    ),
                    (
                        {
                            "cwd": WORKSPACE,
                            "agentType": "custom",
                            "mcpServers": [],
                            "promptOnly": False,
                        },
                        "runner_rejected_extra_session_field",
                        "runner_accepted_extra_session_field",
                    ),
                ):
                    try:
                        await client.call("session/new", bad_params)
                    except ACPResponseError as exc:
                        if exc.code != -32602:
                            raise ProofBlocked(fail_code) from None
                        observations[flag] = True
                    else:
                        raise ProofBlocked(fail_code)

        with _protocol_phase(phases["session_new"]):
            result = (
                await client.call("session/new", {"cwd": WORKSPACE, "agentType": "custom", "mcpServers": []})
            ).result
            session_id = result["sessionId"] if isinstance(result, dict) else None
            if not isinstance(session_id, str) or not 0 < len(session_id) <= 256:
                raise ProofBlocked("invalid_session_identity")

        prompted = False
        try:
            if role == "child":
                with _protocol_phase(phases["prompt"]):
                    yield client, session_id, collector
            else:
                yield client, session_id, collector
            prompted = True
        finally:
            try:
                with _protocol_phase(phases["session_close"]):
                    await client.call("session/close", {"sessionId": session_id}, timeout_sec=5)
                observations[phases["close_ack"]] = True
            except ProofBlocked as exc:
                if prompted:
                    if state is not None:
                        state.record_failure(str(exc))
                    raise
        closed = True
    except RuntimeRecoveryRequired:
        if state is not None:
            state.recovery_required = True
        raise
    except ProofBlocked as exc:
        if state is not None:
            state.record_failure(str(exc))
        raise
    finally:
        try:
            if client is not None:
                try:
                    with _protocol_phase(phases["detach"]):
                        await asyncio.wait_for(client.close(), timeout=7)
                except ProofBlocked as exc:
                    if closed:
                        if state is not None:
                            state.record_failure(str(exc))
                        raise
        finally:
            if os.path.lexists(root / _ROLE_CONFIG[role]["receipt_file"]):
                try:
                    _reconcile_role_locked(root, docker, role=role)
                    observations[phases["absent"]] = True
                except RuntimeRecoveryRequired:
                    if state is not None:
                        state.recovery_required = True
                    raise


async def _verify_isolation_event(collector: _BridgeEventCollector) -> tuple[int, bool, bool]:
    from tldw_Server_API.tests.Chat_Macros.acp_proof_isolation import (
        REQUIRED_EGRESS_KEYS,
        REQUIRED_ISOLATION_KEYS,
        REQUIRED_PROCESS_IO_KEYS,
    )

    with _protocol_phase("isolation_evidence_failed"):
        event = await collector.wait_for(lambda item: item.get("event") == "isolation", timeout=20.0)
        evidence = event.get("evidence")
        if not isinstance(evidence, dict):
            raise ProofBlocked("isolation_evidence_failed")
        abi = evidence.get("landlock_abi")
        if type(abi) is not int or abi < 4:
            raise ProofBlocked("isolation_evidence_failed")
        if not all(evidence.get(key) is True for key in REQUIRED_ISOLATION_KEYS):
            raise ProofBlocked("isolation_evidence_failed")
        process_io_ok = all(evidence.get(key) is True for key in REQUIRED_PROCESS_IO_KEYS)
        egress_ok = all(evidence.get(key) is True for key in REQUIRED_EGRESS_KEYS)
        return abi, process_io_ok, egress_ok


async def _exercise_negative_api_probes(
    api: object,
    *,
    session_id: str,
    job_uuid: str,
) -> dict[str, bool]:
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import ProbeRequestError

    with _protocol_phase("owner_api_probe_failed"):
        if api.api_pid == os.getpid() or api.owner_user_id != 1:
            raise ProofBlocked("owner_api_probe_failed")

        attach = await api.request("lookup", operation_id="op-attach")
        if attach != {"session_id": session_id, "job_uuid": job_uuid, "bootstrap_consumed": False}:
            raise ProofBlocked("owner_api_probe_failed")

        # Wrong user MUST yield 403 inaccessible_owner (401 fails!)
        try:
            await api.request("lookup", operation_id="op-wrong-user", access_token=api.issue_access(other_user=True))
        except ProbeRequestError as exc:
            if exc.status_code != 403 or exc.code != "inaccessible_owner":
                raise ProofBlocked("owner_api_probe_failed") from None
        else:
            raise ProofBlocked("owner_api_probe_failed")

        # Revoked owner JWT MUST fail with 401
        revoked = api.issue_access()
        await api.revoke_access(revoked)
        try:
            await api.request("lookup", operation_id="op-revoked-jwt", access_token=revoked)
        except ProbeRequestError as exc:
            if exc.status_code != 401:
                raise ProofBlocked("owner_api_probe_failed") from None
        else:
            raise ProofBlocked("owner_api_probe_failed")

        # Security lock -> 423 account_locked, then unlock
        await api.set_security_lock(locked=True)
        try:
            await api.request("lookup", operation_id="op-locked")
        except ProbeRequestError as exc:
            if exc.status_code != 423 or exc.code != "account_locked":
                raise ProofBlocked("owner_api_probe_failed") from None
        else:
            raise ProofBlocked("owner_api_probe_failed")
        finally:
            await api.set_security_lock(locked=False)

        # User deactivation -> 403 inaccessible_owner, then reactivate
        await api.set_user_active(active=False)
        try:
            await api.request("lookup", operation_id="op-inactive")
        except ProbeRequestError as exc:
            if exc.status_code != 403 or exc.code != "inaccessible_owner":
                raise ProofBlocked("owner_api_probe_failed") from None
        else:
            raise ProofBlocked("owner_api_probe_failed")
        finally:
            await api.set_user_active(active=True)

        # API create -> 400 unsupported_owner_command
        try:
            await api.request("create", operation_id="op-create")
        except ProbeRequestError as exc:
            if exc.status_code != 400 or exc.code != "unsupported_owner_command":
                raise ProofBlocked("owner_api_probe_failed") from None
        else:
            raise ProofBlocked("owner_api_probe_failed")

        # Stale epoch -> 409 stale_owner_epoch
        try:
            await api.request("lookup", operation_id="op-stale-epoch", epoch=2)
        except ProbeRequestError as exc:
            if exc.status_code != 409 or exc.code != "stale_owner_epoch":
                raise ProofBlocked("owner_api_probe_failed") from None
        else:
            raise ProofBlocked("owner_api_probe_failed")

    return {
        "separate_api_process": True,
        "authenticated_api_attach": True,
        "api_denied_wrong_user_403_inaccessible_owner": True,
        "api_denied_revoked_jwt": True,
        "api_denied_account_state_change": True,
        "api_denied_create": True,
        "stale_epoch_rejected_409": True,
    }


async def _run_child_turns_and_owner_loss(
    root: Path,
    docker: Docker,
    api: object,
    *,
    session_id: str,
    collector: _BridgeEventCollector,
    recorder: _TurnRecorder,
    turn3_held_event: asyncio.Event,
    owner_controls: dict[str, object],
    state: _ProofRunState,
) -> None:
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import ProbeRequestError

    obs = state.observations
    # Turn 1: bootstrap prepended by owner
    with _protocol_phase("runner_prompt_failed"):
        t1_resp = await api.request("prompt", operation_id="op-turn1", params={"turn": "turn1"})
        if t1_resp != {"stop_reason": "end_turn", "text_matched": True}:
            raise ProofBlocked("runner_prompt_failed")
    obs["turn1_text_before_response"] = True
    obs["authenticated_api_prompt"] = True

    ev1 = await collector.wait_for(
        lambda e: e.get("event") == "provider_turn" and e.get("turn") == 1,
        timeout=5.0,
    )
    if (
        ev1.get("tools_offered") is not False
        or ev1.get("bootstrap_present") is not True
        or ev1.get("canary_leaked") is not False
    ):
        raise ProofBlocked("unexpected_synthetic_turn")
    obs["bootstrap_present_turn1"] = True

    # Turn 2: no duplicate bootstrap + repeated chunks preserved
    with _protocol_phase("runner_prompt_failed"):
        t2_resp = await api.request("prompt", operation_id="op-turn2", params={"turn": "turn2"})
        if t2_resp != {"stop_reason": "end_turn", "text_matched": True}:
            raise ProofBlocked("runner_prompt_failed")
    obs["turn2_repeated_chunks_preserved"] = True

    ev2 = await collector.wait_for(
        lambda e: e.get("event") == "provider_turn" and e.get("turn") == 2,
        timeout=5.0,
    )
    if (
        ev2.get("tools_offered") is not False
        or ev2.get("bootstrap_not_duplicated") is not True
        or ev2.get("retained_turn1_history") is not True
        or ev2.get("canary_leaked") is not False
    ):
        raise ProofBlocked("unexpected_synthetic_turn")
    obs["bootstrap_not_duplicated_turn2"] = True
    obs["retained_turn1_history_turn2"] = True

    # Turn 3: held stream -> concurrent rejection -> cancel -> settled tail_blocked
    turn3_task = asyncio.create_task(api.request("prompt", operation_id="op-turn3", params={"turn": "turn3_cancel"}))
    held_wait_task = asyncio.create_task(turn3_held_event.wait())
    try:
        with _protocol_phase("runner_prompt_failed"):
            done, _ = await asyncio.wait(
                {held_wait_task, turn3_task},
                timeout=15.0,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done or (turn3_task in done and not turn3_held_event.is_set()):
                raise ProofBlocked("runner_prompt_failed")

        # Concurrent prompt must be rejected with 503 runtime_unavailable without dispatching a 2nd prompt
        before_dispatches = int(owner_controls["prompt_dispatches"])
        try:
            await api.request("prompt", operation_id="op-turn3-concurrent", params={"turn": "turn2"})
        except ProbeRequestError as exc:
            if exc.status_code != 503 or exc.code != "runtime_unavailable":
                raise ProofBlocked("concurrent_prompt_not_rejected") from None
        else:
            raise ProofBlocked("concurrent_prompt_not_rejected")
        if int(owner_controls["prompt_dispatches"]) != before_dispatches:
            raise ProofBlocked("concurrent_prompt_not_rejected")
        obs["concurrent_prompt_rejected"] = True

        with _protocol_phase("owner_api_probe_failed"):
            cancel_resp = await api.request("cancel", operation_id="op-turn3-cancel")
            if cancel_resp != {"cancelled": True}:
                raise ProofBlocked("owner_api_probe_failed")
        obs["authenticated_api_cancel"] = True

        with _protocol_phase("runner_prompt_failed"):
            t3_resp = await asyncio.wait_for(turn3_task, timeout=15.0)
            if t3_resp != {"stop_reason": "cancelled", "text_matched": True}:
                raise ProofBlocked("runner_prompt_failed")
    finally:
        if not held_wait_task.done():
            held_wait_task.cancel()
        await asyncio.gather(held_wait_task, return_exceptions=True)
        if not turn3_task.done():
            turn3_task.cancel()
        await asyncio.gather(turn3_task, return_exceptions=True)

    held_ev = await collector.wait_for(lambda e: e.get("event") == "provider_turn3_held", timeout=5.0)
    settled_ev = await collector.wait_for(lambda e: e.get("event") == "provider_turn3_settled", timeout=5.0)
    if (
        held_ev.get("tools_offered") is not False
        or held_ev.get("canary_leaked") is not False
        or settled_ev.get("tail_blocked") is not True
    ):
        raise ProofBlocked("unexpected_synthetic_turn")
    obs["turn3_cancelled_held_tail_blocked"] = True
    obs["provider_tools_absent"] = True
    obs["canary_not_leaked"] = True

    if recorder.late_event_detected or recorder.chunk_integrity_error:
        raise ProofBlocked("late_chunk_detected")
    if recorder.permission_callback_seen:
        raise ProofBlocked("permission_callback_seen")

    # Owner loss verification while API subprocess stays alive
    owner_controls["owner_closed"] = True
    dispatches_before_loss = int(owner_controls["dispatch_count"])
    await api.close_owner()
    for method, op_id in (("lookup", "op-after-loss-lookup"), ("prompt", "op-after-loss-prompt")):
        try:
            params = {"turn": "turn2"} if method == "prompt" else {}
            await api.request(method, operation_id=op_id, params=params)
        except ProbeRequestError as exc:
            if exc.code != "inaccessible_owner":
                raise ProofBlocked("owner_loss_failed") from None
        else:
            raise ProofBlocked("owner_loss_failed")
    if int(owner_controls["dispatch_count"]) != dispatches_before_loss:
        raise ProofBlocked("owner_loss_failed")
    obs["owner_loss_rejected_inaccessible_owner"] = True
    obs["no_replacement_on_owner_loss"] = True

    # Duplicate reserve must fail closed without invoking docker create
    create_count_before = sum(call[0] == "create" for call in getattr(docker, "calls", []))
    try:
        RuntimeReceipt.reserve(root, docker, role="child")
    except RuntimeRecoveryRequired as exc:
        if str(exc) != "operation_already_reserved":
            raise ProofBlocked("owner_loss_failed") from None
    else:
        raise ProofBlocked("owner_loss_failed")
    create_count_after = sum(call[0] == "create" for call in getattr(docker, "calls", []))
    if create_count_after != create_count_before:
        raise ProofBlocked("owner_loss_failed")
    obs["duplicate_reserve_rejected"] = True


def _make_child_owner_callbacks(
    root: Path,
    jm: object,
    *,
    client: ACPStdioClient,
    session_receipt: SessionReceipt,
    recorder: _TurnRecorder,
    turn3_held_event: asyncio.Event,
    owner_controls: dict[str, object],
) -> tuple[Callable[[int, OwnerCommand], Awaitable[bool]], Callable[[OwnerCommand], Awaitable[dict[str, object]]]]:
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError
    from tldw_Server_API.tests.Chat_Macros.acp_proof_bridge import (
        CHILD_BOOTSTRAP_TEXT,
        CHILD_TURN1_CHUNKS,
        CHILD_TURN1_PROMPT,
        CHILD_TURN2_CHUNKS,
        CHILD_TURN2_PROMPT,
        CHILD_TURN3_HELD_CHUNK,
        CHILD_TURN3_PROMPT,
    )

    session_id = session_receipt.session_id
    bootstrap_consumed = False

    async def current_owner(user_id: int, command: OwnerCommand) -> bool:
        if owner_controls["owner_closed"] or not client.is_running:
            return False
        if not verify_session_ownership(
            root,
            jm,
            user_id=user_id,
            command=command,
            expected_receipt=session_receipt,
        ):
            return False
        if command.method in {"lookup", "cancel"}:
            return command.params == {}
        if command.method == "prompt":
            return set(command.params.keys()) == {"turn"} and command.params["turn"] in {
                "turn1",
                "turn2",
                "turn3_cancel",
            }
        return False

    async def dispatch(command: OwnerCommand) -> dict[str, object]:
        nonlocal bootstrap_consumed
        if owner_controls["owner_closed"] or not verify_session_ownership(
            root,
            jm,
            user_id=session_receipt.owner_user_id,
            command=command,
            expected_receipt=session_receipt,
        ):
            raise LinkedACPError("inaccessible_owner")
        owner_controls["dispatch_count"] = int(owner_controls["dispatch_count"]) + 1
        if command.method == "lookup":
            return {
                "session_id": session_id,
                "job_uuid": session_receipt.job_uuid,
                "bootstrap_consumed": bootstrap_consumed,
            }
        if command.method == "cancel":
            await client.notify("session/cancel", {"sessionId": session_id})
            return {"cancelled": True}
        if command.method != "prompt":
            raise LinkedACPError("unsupported_owner_command")
        if recorder.has_active_turn:
            raise LinkedACPError("runtime_unavailable")

        turn = command.params.get("turn")
        owner_controls["prompt_dispatches"] = int(owner_controls["prompt_dispatches"]) + 1
        if turn == "turn1":
            prompt_blocks = (
                [
                    {"type": "text", "text": CHILD_BOOTSTRAP_TEXT},
                    {"type": "text", "text": CHILD_TURN1_PROMPT},
                ]
                if not bootstrap_consumed
                else [{"type": "text", "text": CHILD_TURN1_PROMPT}]
            )
            res = await recorder.run_turn(client, prompt=prompt_blocks, expected_stop_reason="end_turn")
            if res.text != "".join(CHILD_TURN1_CHUNKS):
                raise ProofBlocked("unexpected_synthetic_turn")
            bootstrap_consumed = True
            return {"stop_reason": res.stop_reason, "text_matched": True}
        if turn == "turn2":
            prompt_blocks = (
                [
                    {"type": "text", "text": CHILD_BOOTSTRAP_TEXT},
                    {"type": "text", "text": CHILD_TURN2_PROMPT},
                ]
                if not bootstrap_consumed
                else [{"type": "text", "text": CHILD_TURN2_PROMPT}]
            )
            res = await recorder.run_turn(client, prompt=prompt_blocks, expected_stop_reason="end_turn")
            if res.chunks != list(CHILD_TURN2_CHUNKS) or res.text != "".join(CHILD_TURN2_CHUNKS):
                raise ProofBlocked("unexpected_synthetic_turn")
            return {"stop_reason": res.stop_reason, "text_matched": True}
        if turn == "turn3_cancel":
            prompt_blocks = [{"type": "text", "text": CHILD_TURN3_PROMPT}]
            res = await recorder.run_turn(
                client,
                prompt=prompt_blocks,
                expected_stop_reason="cancelled",
                held_text=CHILD_TURN3_HELD_CHUNK,
                held_event=turn3_held_event,
            )
            if res.text != CHILD_TURN3_HELD_CHUNK:
                raise ProofBlocked("unexpected_synthetic_turn")
            return {"stop_reason": res.stop_reason, "text_matched": True}
        raise LinkedACPError("invalid_owner_command")

    return current_owner, dispatch


async def _run_child_live_proof(
    root: Path,
    docker: Docker,
    jm: object,
    acquired: dict[str, object],
    state: _ProofRunState,
) -> None:
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import api_probe, cleanup_recorded_sockets

    obs = state.observations
    async with _container_session(
        root,
        docker,
        obs,
        role="child",
        mode="child",
        state=state,
        run_negative_probes=True,
    ) as (client, session_id, collector):
        receipt = RuntimeReceipt.load(root, role="child")
        session_receipt = SessionReceipt(
            session_id=session_id,
            job_id=int(acquired["id"]),
            job_uuid=str(acquired["uuid"]),
            owner_user_id=1,
            worker_id=str(acquired["worker_id"]),
            lease_id=str(acquired["lease_id"]),
            owner_id=receipt.operation_id,
            generation=1,
            epoch=1,
        )
        session_receipt.save(root)
        obs["runner_created"] = True
        obs["single_session_created"] = True
        obs["session_receipt_bound_to_job_lease"] = True

        abi, proc_ok, egress_ok = await _verify_isolation_event(collector)
        state.isolation_abi = abi
        obs["process_io_isolation_verified"] = proc_ok
        obs["egress_isolation_verified"] = egress_ok

        recorder = _TurnRecorder(session_id=session_id, epoch=1)
        client.set_notification_handler(recorder.on_notification)
        client.set_request_handler(recorder.on_request)

        turn3_held_event = asyncio.Event()
        owner_controls: dict[str, object] = {
            "owner_closed": False,
            "dispatch_count": 0,
            "prompt_dispatches": 0,
        }
        current_owner, dispatch = _make_child_owner_callbacks(
            root,
            jm,
            client=client,
            session_receipt=session_receipt,
            recorder=recorder,
            turn3_held_event=turn3_held_event,
            owner_controls=owner_controls,
        )

        socket_receipt = root / "sockets.json"
        primary_error: BaseException | None = None
        try:
            shared_deadline = asyncio.get_running_loop().time() + OWNER_BUDGET_SECONDS
            async with api_probe(
                root,
                session_id,
                dispatch=dispatch,
                current_owner=current_owner,
                owner_id=receipt.operation_id,
                generation=1,
                epoch=1,
                deadline=shared_deadline,
                socket_receipt_path=socket_receipt,
            ) as api:
                obs.update(
                    await _exercise_negative_api_probes(
                        api,
                        session_id=session_id,
                        job_uuid=session_receipt.job_uuid,
                    )
                )
                await _run_child_turns_and_owner_loss(
                    root,
                    docker,
                    api,
                    session_id=session_id,
                    collector=collector,
                    recorder=recorder,
                    turn3_held_event=turn3_held_event,
                    owner_controls=owner_controls,
                    state=state,
                )
        except BaseException as exc:
            primary_error = exc
            if isinstance(exc, RuntimeRecoveryRequired):
                state.recovery_required = True
            elif isinstance(exc, ProofBlocked):
                code = str(exc) if str(exc) in ALLOWED_WORKER_REASONS else "runtime_probe_failed"
                state.record_failure(code)
            raise
        finally:
            client.set_notification_handler(None)
            client.set_request_handler(None)
            if os.path.lexists(socket_receipt):
                cleaned = False
                exc_cause: Exception | None = None
                try:
                    cleaned = bool(cleanup_recorded_sockets(socket_receipt))
                except (RuntimeError, ValueError, OSError) as exc:
                    exc_cause = exc
                if cleaned:
                    obs["sockets_absent"] = True
                else:
                    state.recovery_required = True
                    if primary_error is None or not isinstance(
                        primary_error, (RuntimeRecoveryRequired, asyncio.CancelledError, KeyboardInterrupt)
                    ):
                        raise RuntimeRecoveryRequired("socket_cleanup_unverified") from exc_cause

        if recorder.late_event_detected or recorder.chunk_integrity_error:
            raise ProofBlocked("late_chunk_detected")
        if recorder.permission_callback_seen:
            raise ProofBlocked("permission_callback_seen")
        obs["no_late_chunks_after_barrier"] = True
        obs["permission_callback_not_seen"] = True


async def _run_parent_pre_check(
    client: ACPStdioClient,
    session_id: str,
    collector: _BridgeEventCollector,
    state: _ProofRunState,
) -> _TurnRecorder:
    from tldw_Server_API.tests.Chat_Macros.acp_proof_bridge import PARENT_TURN1_CHUNKS, PARENT_TURN1_PROMPT

    abi, proc_ok, egress_ok = await _verify_isolation_event(collector)
    state.parent_isolation_abi = abi
    if not (proc_ok and egress_ok):
        raise ProofBlocked("isolation_evidence_failed")
    state.observations["parent_isolation_verified"] = True

    recorder = _TurnRecorder(session_id=session_id, epoch=1)
    client.set_notification_handler(recorder.on_notification)
    client.set_request_handler(recorder.on_request)

    with _protocol_phase("parent_prompt_failed"):
        res = await recorder.run_turn(
            client,
            prompt=[{"type": "text", "text": PARENT_TURN1_PROMPT}],
            expected_stop_reason="end_turn",
        )
        if res.text != "".join(PARENT_TURN1_CHUNKS):
            raise ProofBlocked("parent_prompt_failed")
    ev1 = await collector.wait_for(
        lambda item: item.get("event") == "parent_turn" and item.get("turn") == 1,
        timeout=5.0,
    )
    if ev1.get("tools_offered") is not False or ev1.get("child_leakage") is not False:
        raise ProofBlocked("parent_prompt_failed")
    if recorder.late_event_detected or recorder.permission_callback_seen:
        raise ProofBlocked("parent_prompt_failed")
    state.observations["parent_turn_before_child_ok"] = True
    return recorder


async def _run_parent_post_check(
    root: Path,
    docker: Docker,
    client: ACPStdioClient,
    collector: _BridgeEventCollector,
    recorder: _TurnRecorder,
    state: _ProofRunState,
) -> None:
    from tldw_Server_API.tests.Chat_Macros.acp_proof_bridge import PARENT_TURN2_CHUNKS, PARENT_TURN2_PROMPT

    receipt = RuntimeReceipt.load(root, role="parent")
    id_text = _read(root / _ROLE_CONFIG["parent"]["id_file"], 65).strip()
    parent_identity = _exact_id(id_text)
    with _protocol_phase("parent_liveness_failed"):
        if not _inspect_running(docker, receipt, parent_identity):
            raise ProofBlocked("parent_liveness_failed")
    state.observations["parent_alive_after_child_teardown"] = True

    with _protocol_phase("parent_prompt_failed"):
        res = await recorder.run_turn(
            client,
            prompt=[{"type": "text", "text": PARENT_TURN2_PROMPT}],
            expected_stop_reason="end_turn",
        )
        if res.text != "".join(PARENT_TURN2_CHUNKS):
            raise ProofBlocked("parent_prompt_failed")
    ev2 = await collector.wait_for(
        lambda item: item.get("event") == "parent_turn" and item.get("turn") == 2,
        timeout=5.0,
    )
    if (
        ev2.get("tools_offered") is not False
        or ev2.get("child_leakage") is not False
        or ev2.get("retained_turn1") is not True
    ):
        raise ProofBlocked("parent_prompt_failed")
    if recorder.late_event_detected or recorder.permission_callback_seen:
        raise ProofBlocked("parent_prompt_failed")
    state.observations["parent_turn_after_child_ok"] = True
    state.observations["parent_no_child_leakage"] = True


def _sanitize_worker_result(state: _ProofRunState, fallback_reason: str) -> dict[str, object]:
    checks = evaluate_stage1_checks(state.observations, isolation_abi=state.isolation_abi)
    passed = all(checks.values()) and not state.recovery_required
    status = "passed" if passed else "blocked"
    if passed:
        reason = "stage1_verified"
    elif state.recovery_required:
        reason = "runtime_recovery_required"
    elif state.failure_phase is not None:
        reason = state.failure_phase
    elif fallback_reason in ALLOWED_WORKER_REASONS:
        reason = fallback_reason
    else:
        reason = "runtime_probe_failed"
    return {
        "status": status,
        "reason": reason,
        "failure_phase": state.failure_phase,
        "recovery_required": state.recovery_required,
        "isolation_abi": state.isolation_abi,
        "checks": checks,
        "observations": state.observations,
    }


async def run_proof_worker(root: Path, *, on_session: SessionProbe | None = None) -> None:
    """One Jobs handler, for use in a separate isolated worker process only."""
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.core.Jobs.migrations import ensure_jobs_tables
    from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK

    state = _ProofRunState()
    fallback_reason = "worker_outcome_unknown"
    with _exclusive_worker(root):
        try:
            if (
                os.path.lexists(root / "runtime.json")
                or os.path.lexists(root / "parent-runtime.json")
                or os.path.lexists(root / "jobs.db")
            ):
                state.recovery_required = True
                raise RuntimeRecoveryRequired("operation_already_reserved")
            _validate_assets(root / "assets")
            docker = Docker.from_environment(root)
            image = docker.run("image", "inspect", "--format", "{{.Os}}/{{.Architecture}} {{.Id}}", PROOF_IMAGE)
            if image != f"linux/arm64 {PROOF_IMAGE}":
                raise ProofBlocked("image_identity_mismatch")

            jm = JobManager(ensure_jobs_tables(root / "jobs.db"), backend="sqlite", enforce_leases=True)
            worker = WorkerSDK(
                jm,
                WorkerConfig(
                    "acp_proof",
                    "default",
                    "proof-worker",
                    lease_seconds=WORKER_LEASE_SECONDS,
                    retry_on_exception=False,
                ),
            )
            job = jm.create_job(
                domain="acp_proof",
                queue="default",
                job_type="one_turn",
                payload={},
                owner_user_id="1",
                max_retries=0,
            )

            async def _execute_leased_job(
                action: Callable[[dict], Awaitable[None]],
                *,
                timeout: float,
            ) -> None:
                async def handle(acquired: dict) -> dict:
                    worker.stop()
                    try:
                        if acquired.get("uuid") != job["uuid"]:
                            raise ProofBlocked("proof_job_mismatch")
                        await action(acquired)
                        return state.observations.copy()
                    except asyncio.CancelledError:
                        raise
                    except RuntimeRecoveryRequired:
                        state.recovery_required = True
                        raise ProofBlocked("runtime_recovery_required") from None
                    except ProofBlocked as exc:
                        code = str(exc) if str(exc) in ALLOWED_WORKER_REASONS else "runtime_probe_failed"
                        state.record_failure(code)
                        raise ProofBlocked(code) from None
                    except Exception:  # noqa: BLE001 - never persist raw errors into Jobs DB.
                        state.record_failure("runtime_probe_failed")
                        raise ProofBlocked("runtime_probe_failed") from None

                await asyncio.wait_for(worker.run(handler=handle, job_type="one_turn"), timeout=timeout)

            async def _run_with_parent() -> None:
                async with _container_session(
                    root,
                    docker,
                    state.observations,
                    role="parent",
                    mode="parent",
                    state=state,
                ) as (parent_client, parent_session_id, parent_collector):
                    parent_recorder = await _run_parent_pre_check(
                        parent_client, parent_session_id, parent_collector, state
                    )

                    async def _parent_and_child_action(acquired: dict) -> None:
                        await _run_child_live_proof(root, docker, jm, acquired, state)
                        await _run_parent_post_check(
                            root, docker, parent_client, parent_collector, parent_recorder, state
                        )

                    await _execute_leased_job(_parent_and_child_action, timeout=WORKER_RUN_TIMEOUT_SECONDS)

            async def _run_custom_session(session_probe: SessionProbe) -> None:
                async def _custom_action(_acquired: dict) -> None:
                    async with _container_session(
                        root,
                        docker,
                        state.observations,
                        role="child",
                        mode="child",
                        state=state,
                    ) as (client, session_id, _collector):
                        with _protocol_phase("runner_prompt_failed"):
                            await asyncio.wait_for(session_probe(client, session_id), timeout=30)

                await _execute_leased_job(_custom_action, timeout=90)

            if on_session is not None:
                await _run_custom_session(on_session)
            else:
                await _run_with_parent()

            stored = jm.get_job(job["id"], owner_user_id="1")
            if stored and stored.get("uuid") == job["uuid"] and stored.get("status") == "completed":
                state.observations["jobs_completed"] = True
                fallback_reason = "stage1_verified"
        except RuntimeRecoveryRequired:
            state.recovery_required = True
            fallback_reason = "runtime_recovery_required"
        except ProofBlocked as exc:
            code = str(exc) if str(exc) in ALLOWED_WORKER_REASONS else "runtime_probe_failed"
            state.record_failure(code)
            fallback_reason = code
        except TimeoutError:
            fallback_reason = "worker_timeout"
        except (OSError, ValueError):
            fallback_reason = "worker_prerequisite_failed"
        except Exception:  # noqa: BLE001 - never persist raw callback/DB/transport errors.
            fallback_reason = "runtime_probe_failed"
        finally:
            _report(root / "worker-result.json", _sanitize_worker_result(state, fallback_reason))


def _worker_environment(root: Path) -> dict[str, str]:
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import build_proof_authnz_env

    env = build_proof_authnz_env(root, database_url=f"sqlite:///{root / 'worker-auth.db'}")
    for name in (DOCKER_ENV, SOCKET_ENV, RUNNER_PIN_ENV):
        if name in os.environ:
            env[name] = os.environ[name]
    return env


def _worker_main(root: Path) -> None:
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import (
        generate_ephemeral_session_key,
        prepare_proof_authnz_files,
    )

    root = root.absolute()
    env = _worker_environment(root)
    os.environ.clear()
    os.environ.update(env)
    prepare_proof_authnz_files(root)
    os.environ["JWT_SECRET_KEY"] = secrets.token_hex(32)
    os.environ["SESSION_ENCRYPTION_KEY"] = generate_ephemeral_session_key()
    sys.dont_write_bytecode = True
    asyncio.run(run_proof_worker(root))


def _run_worker_process(root: Path) -> None:
    command = [sys.executable, "-m", MODULE, "--worker", str(root)]
    try:
        proc = subprocess.Popen(  # nosec B603
            command,
            cwd=root,
            env=_worker_environment(root),
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except KeyboardInterrupt:
        raise RuntimeRecoveryRequired("worker_start_unverified") from None
    try:
        code = proc.wait(timeout=WORKER_PROCESS_TIMEOUT_SECONDS)
        if code:
            raise subprocess.CalledProcessError(code, command)
    except (KeyboardInterrupt, subprocess.SubprocessError):
        try:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
        except (OSError, subprocess.SubprocessError, KeyboardInterrupt):
            raise RuntimeRecoveryRequired("worker_group_stop_unverified") from None
        raise


def _any_runtime_receipt_exists(root: Path) -> bool:
    return any(os.path.lexists(root / name) for name in ("runtime.json", "parent-runtime.json", "sockets.json"))


def run_runtime_proof(profile_key: str, evidence_path: Path) -> dict[str, bool]:
    """Run the opt-in Stage 1 live proof and save sanitized observations and 9 checks."""
    from tldw_Server_API.app.core.Agent_Client_Protocol.macro_runtime_eligibility import REQUIRED_CHECKS

    checks = dict.fromkeys(sorted(REQUIRED_CHECKS), False)
    path = evidence_path.absolute()
    root = path.with_name(path.name + ".work")
    isolation_abi: int | None = None
    observations: dict[str, bool] = dict.fromkeys(OBSERVATIONS, False)
    evidence: dict[str, object] = {
        "status": "blocked",
        "reason": "worker_outcome_unknown",
        "failure_phase": None,
        "recovery_required": False,
        "checks": checks,
        "observations": observations,
    }
    try:
        root.mkdir(mode=0o700)
    except FileExistsError:
        # An interrupted or completed run is a recovery input, never a new attempt.
        return checks
    except OSError as exc:
        raise ProofBlocked("evidence_unwritable") from exc

    try:
        _report(path, evidence)
        if profile_key != "opencode":
            raise ProofBlocked("unsupported_profile")
        pins = _stage_assets(root)
        evidence["candidate"] = _compute_candidate_metadata(pins)
        _report(path, evidence)
        _run_worker_process(root)

        result = json.loads(_read(root / "worker-result.json"))
        raw_obs = result.get("observations") if isinstance(result, dict) else {}
        if isinstance(raw_obs, dict):
            observations = {key: raw_obs.get(key) is True for key in OBSERVATIONS}
            evidence["observations"] = observations
        raw_abi = result.get("isolation_abi") if isinstance(result, dict) else None
        if type(raw_abi) is int and raw_abi >= 0:
            isolation_abi = raw_abi
        raw_phase = result.get("failure_phase") if isinstance(result, dict) else None
        if isinstance(raw_phase, str) and raw_phase in ALLOWED_WORKER_REASONS:
            evidence["failure_phase"] = raw_phase
        if isinstance(result, dict) and result.get("recovery_required") is True:
            evidence["recovery_required"] = True
        raw_reason = result.get("reason") if isinstance(result, dict) else None
        if isinstance(raw_reason, str) and raw_reason in ALLOWED_WORKER_REASONS:
            evidence["reason"] = raw_reason
            if raw_reason == "runtime_recovery_required":
                evidence["recovery_required"] = True
    except RuntimeRecoveryRequired:
        evidence["recovery_required"] = True
        evidence["reason"] = "runtime_recovery_required"
    except ProofBlocked as exc:
        code = str(exc)
        if code in ALLOWED_WORKER_REASONS:
            evidence["reason"] = code
            if evidence["failure_phase"] is None and code in PROTOCOL_FAILURES:
                evidence["failure_phase"] = code
    except (KeyboardInterrupt, subprocess.SubprocessError) as exc:
        if isinstance(exc, KeyboardInterrupt):
            evidence["reason"] = "worker_interrupted"
            if evidence["failure_phase"] is None:
                evidence["failure_phase"] = "worker_interrupted"
        elif isinstance(exc, subprocess.TimeoutExpired):
            evidence["reason"] = "worker_timeout"
            if evidence["failure_phase"] is None:
                evidence["failure_phase"] = "worker_timeout"
        else:
            evidence["reason"] = "worker_process_failed"
            if evidence["failure_phase"] is None:
                evidence["failure_phase"] = "worker_process_failed"
        if _any_runtime_receipt_exists(root):
            try:
                reconciled = reconcile_runtime(root)
                if reconciled.get("child_container_id"):
                    observations["container_absent"] = True
                if reconciled.get("parent_container_id"):
                    observations["parent_container_absent"] = True
                if reconciled.get("sockets_cleaned"):
                    observations["sockets_absent"] = True
            except (ProofBlocked, OSError, KeyboardInterrupt):
                evidence["recovery_required"] = True
                evidence["reason"] = "runtime_recovery_required"
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        evidence["reason"] = "worker_or_assets_unavailable"
    except OSError:
        evidence["reason"] = "proof_io_failed"
    finally:
        evidence["observations"] = observations
        checks = evaluate_stage1_checks(observations, isolation_abi=isolation_abi)
        unresolved = (
            (os.path.lexists(root / "runtime.json") and not observations.get("container_absent"))
            or (os.path.lexists(root / "parent-runtime.json") and not observations.get("parent_container_absent"))
            or (os.path.lexists(root / "sockets.json") and not observations.get("sockets_absent"))
        )
        if evidence["recovery_required"] or unresolved:
            evidence["recovery_required"] = True
            evidence["reason"] = "runtime_recovery_required"
            evidence["recovery_directory"] = root.name
        if all(checks.values()) and not evidence["recovery_required"]:
            evidence["status"] = "passed"
            evidence["reason"] = "stage1_verified"
        else:
            evidence["status"] = "blocked"
            if evidence["recovery_required"]:
                checks = dict.fromkeys(sorted(REQUIRED_CHECKS), False)
        evidence["checks"] = checks
        try:
            _report(path, evidence)
        except OSError as exc:
            raise ProofBlocked("evidence_unwritable") from exc
    return checks


if __name__ == "__main__":
    try:
        args = sys.argv[1:]
        if len(args) == 2 and args[0] == "--worker":
            _worker_main(Path(args[1]))
        elif len(args) == 2 and args[0] == "--recover":
            print(json.dumps(reconcile_runtime(Path(args[1])), sort_keys=True))
        else:
            raise SystemExit("Expected --recover PROOF_DIRECTORY")
    except (ProofBlocked, OSError) as exc:
        raise SystemExit(str(exc) if isinstance(exc, ProofBlocked) else "proof_io_failed") from None
