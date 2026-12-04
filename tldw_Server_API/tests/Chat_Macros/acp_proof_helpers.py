"""Stage 1 live Jobs/ACP probe. Its observations do not certify a profile."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess  # nosec B404
import sys
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Agent_Client_Protocol.stdio_client import ACPMessage, ACPStdioClient

PYTHON_IMAGE = "sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"
OPERATION_LABEL = "tldw.task13379.operation"
ASSETS_ENV = "TLDW_ACP_PROOF_ASSETS"
DOCKER_ENV = "TLDW_ACP_PROOF_DOCKER"
SOCKET_ENV = "TLDW_ACP_PROOF_DOCKER_SOCKET"
RUNNER_PIN_ENV = "TLDW_ACP_PROOF_RUNNER_SHA256"
MODULE = "tldw_Server_API.tests.Chat_Macros.acp_proof_helpers"
# This is the container's private tmpfs, never a host path.
CONTAINER_TMP = "/tmp"  # nosec B108
WORKSPACE = f"{CONTAINER_TMP}/workspace"
OPENCODE_PIN = "0dc19cfbfaa07fbde5a8b574aab2319e898e2215a138618d7a7bd41ae7dee567"
OPENCODE_CONFIG = b"""{
  "model": "probe/probe-model", "small_model": "probe/probe-model", "enabled_providers": ["probe"],
  "autoupdate": false, "share": "disabled", "permission": {"*": "deny", "read": "deny"},
  "agent": {"title": {"disable": true}, "summary": {"disable": true}},
  "provider": {"probe": {
    "npm": "@ai-sdk/openai-compatible", "name": "Synthetic loopback probe",
    "options": {"baseURL": "http://127.0.0.1:17379/v1", "apiKey": "synthetic-probe-key"},
    "models": {"probe-model": {"name": "Probe model", "tool_call": true}}
  }}
}
"""
RUNNER_CONFIG = b"""agent:
  command: /opt/opencode
  args: [acp]
execution:
  enabled: false
  network_allowed: false
acp_prompt_only: true
"""
TEXT = ("probe final ", "reply.")
MARKERS = ("history-user-17379", "history-assistant-17379", "probe-prompt-17379")
OBSERVATIONS = (
    "jobs_completed",
    "runner_created",
    "synthetic_text_received",
    "runner_close_ack",
    "container_absent",
    "authenticated_api_attach",
    "authenticated_api_prompt",
    "api_denied_untrusted_user",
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
    }
)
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


def _report(path: Path, payload: dict) -> None:
    _publish(path, json.dumps(payload, sort_keys=True) + "\n", replace=True)


def _read(path: Path, limit: int = 4096) -> str:
    with path.open(encoding="ascii") as handle:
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
        binary, socket = _env_path(DOCKER_ENV), _env_path(SOCKET_ENV)
        if not binary.is_file() or not os.access(binary, os.X_OK) or not socket.is_socket():
            raise ProofBlocked("configuration_invalid")
        return cls(root, binary, socket)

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
                timeout=8,
                env={"PATH": os.defpath, "HOME": str(self.root)},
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
    def reserve(cls, root: Path, docker: Docker) -> RuntimeReceipt:
        operation = uuid4().hex
        receipt = cls(operation, f"tldw-proof-13379-{operation}", _daemon_id(docker))
        try:
            _write_new(root / "runtime.json", json.dumps(asdict(receipt)))
        except FileExistsError as exc:
            raise RuntimeRecoveryRequired("operation_already_reserved") from exc
        return receipt

    @classmethod
    def load(cls, root: Path) -> RuntimeReceipt:
        data = json.loads(_read(root / "runtime.json"))
        receipt = cls(**data)
        if not re.fullmatch(r"[0-9a-f]{32}", receipt.operation_id) or (
            receipt.container_name != f"tldw-proof-13379-{receipt.operation_id}"
        ):
            raise ProofBlocked("proof_record_invalid")
        return receipt


def _container_args(root: Path, receipt: RuntimeReceipt) -> list[str]:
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
    ]
    for name, target in (
        ("opencode", "/opt/opencode"),
        ("tldw-agent-acp", "/opt/tldw-agent-acp"),
        ("opencode.json", "/probe/opencode.json"),
        ("runner.yaml", "/probe/runner.yaml"),
        ("harness.py", "/probe/harness.py"),
    ):
        source = root / "assets" / name
        if any(char in str(source) for char in ',"\r\n'):
            raise ProofBlocked("configuration_invalid")
        args.extend(("--mount", f"type=bind,src={source},dst={target},readonly"))
    return [*args, "--entrypoint", "/usr/local/bin/python", PYTHON_IMAGE, "-IBu", "/probe/harness.py", "--bridge"]


def _exact_id(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise RuntimeRecoveryRequired("container_identity_invalid")
    return value


def _inspect_owned(docker: Docker, receipt: RuntimeReceipt, identity: str) -> None:
    fmt = '[{{json .Id}},{{json .Name}},{{json .Image}},{{json (index .Config.Labels "' + OPERATION_LABEL + '")}}]'
    actual = json.loads(docker.run("container", "inspect", "--format", fmt, identity))
    if actual != [identity, f"/{receipt.container_name}", PYTHON_IMAGE, receipt.operation_id]:
        raise RuntimeRecoveryRequired("container_identity_mismatch")


def _create_container(root: Path, docker: Docker) -> str:
    receipt = RuntimeReceipt.reserve(root, docker)
    identity = _exact_id(docker.run(*_container_args(root, receipt)))
    _inspect_owned(docker, receipt, identity)
    _write_new(root / "container-id", identity + "\n")
    return identity


def _list_container(docker: Docker, selector: str) -> str | None:
    value = docker.run("container", "ls", "--all", "--no-trunc", "--filter", selector, "--format", "{{.ID}}")
    return _exact_id(value) if value else None


def _reconcile_locked(root: Path, docker: Docker) -> str:
    """Only a successful daemon query can establish exact-resource absence."""
    try:
        receipt = RuntimeReceipt.load(root)
        if receipt.daemon_id != _daemon_id(docker):
            raise RuntimeRecoveryRequired("docker_daemon_identity_mismatch")
        name = f"name=^/{receipt.container_name}$"
        named = _list_container(docker, name)
        id_path = root / "container-id"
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


def reconcile_runtime(root: Path, docker: Docker | None = None) -> str:
    """Return the full recovered ID only after verifying absence; never create."""
    with _exclusive_worker(root):
        return _reconcile_locked(root, docker or Docker.from_environment(root))


def _asset_pins() -> dict[str, str]:
    runner = os.environ.get(RUNNER_PIN_ENV, "")
    if not re.fullmatch(r"[0-9a-f]{64}", runner):
        raise ProofBlocked("runner_pin_missing_or_invalid")
    return {
        "opencode": OPENCODE_PIN,
        "tldw-agent-acp": runner,
        "runner.yaml": hashlib.sha256(RUNNER_CONFIG).hexdigest(),
        "opencode.json": hashlib.sha256(OPENCODE_CONFIG).hexdigest(),
        "harness.py": _digest(Path(__file__)),
    }


def _digest(path: Path) -> str:
    if not path.is_file() or path.stat().st_size > 256 * 1024 * 1024:
        raise ProofBlocked("asset_identity_mismatch")
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _validate_assets(assets: Path) -> dict[str, str]:
    pins = _asset_pins()
    for name, expected in pins.items():
        path = assets / name
        if path.is_symlink() or _digest(path) != expected:
            raise ProofBlocked("asset_identity_mismatch")
    return pins


def _stage_assets(root: Path) -> dict[str, str]:
    source = _env_path(ASSETS_ENV)
    Docker.from_environment(root)
    pins = _asset_pins()
    assets = root / "assets"
    assets.mkdir(mode=0o700)
    try:
        for name, candidate in (
            ("opencode", source / "opencode-1.19.6/opencode"),
            ("tldw-agent-acp", source / "tldw-agent-acp"),
        ):
            if _digest(candidate) != pins[name]:
                raise ProofBlocked("asset_identity_mismatch")
            shutil.copyfile(candidate, assets / name)
            (assets / name).chmod(0o555)
        shutil.copyfile(Path(__file__), assets / "harness.py")
        (assets / "runner.yaml").write_bytes(RUNNER_CONFIG)
        (assets / "opencode.json").write_bytes(OPENCODE_CONFIG)
        for name in ("harness.py", "runner.yaml", "opencode.json"):
            (assets / name).chmod(0o444)
        _validate_assets(assets)
    except (ProofBlocked, OSError):
        shutil.rmtree(assets)
        raise
    (root / "docker-config").mkdir(mode=0o700)
    (root / "config.txt").touch(mode=0o600)
    return pins


@contextmanager
def _protocol_phase(reason: str) -> Iterator[None]:
    try:
        yield
    except ProofBlocked as exc:
        if str(exc) in PROTOCOL_FAILURES:
            raise
        raise ProofBlocked(reason) from None
    except Exception:  # noqa: BLE001 - discard all raw ACP and callback details at the proof boundary.
        raise ProofBlocked(reason) from None


@asynccontextmanager
async def _runner(
    root: Path, docker: Docker, observations: dict[str, bool]
) -> AsyncIterator[tuple[ACPStdioClient, str]]:
    from tldw_Server_API.app.core.Agent_Client_Protocol.stdio_client import ACPStdioClient

    client = None
    closed = False
    try:
        identity = _create_container(root, docker)
        with _protocol_phase("runner_attach_failed"):
            client = ACPStdioClient(
                command=str(docker.binary),
                args=[*docker.args, "start", "--attach", "--interactive", identity],
                cwd=str(root),
                rpc_timeout_sec=25,
            )
            await client.start()
        with _protocol_phase("runner_initialize_failed"):
            init = (await client.call("initialize", {"protocolVersion": 1, "clientCapabilities": {}})).result
            if (
                init["protocolVersion"] != 1
                or init["agentInfo"]["name"] != "tldw-agent-runner"
                or (init["agentInfo"]["version"] != "0.1.0")
            ):
                raise ProofBlocked("runner_identity_mismatch")
        with _protocol_phase("runner_session_new_failed"):
            result = (
                await client.call("session/new", {"cwd": WORKSPACE, "agentType": "custom", "mcpServers": []})
            ).result
            session_id = result["sessionId"]
            if not isinstance(session_id, str) or not 0 < len(session_id) <= 256:
                raise ProofBlocked("invalid_session_identity")
            _write_new(root / "session.json", json.dumps({"session_id": session_id}))
        observations["runner_created"] = True
        prompted = False
        try:
            with _protocol_phase("runner_prompt_failed"):
                yield client, session_id
            prompted = True
        finally:
            try:
                with _protocol_phase("runner_session_close_failed"):
                    await client.call("session/close", {"sessionId": session_id}, timeout_sec=5)
                observations["runner_close_ack"] = True
            except ProofBlocked:
                if prompted:
                    raise
        closed = True
    finally:
        try:
            if client is not None:
                try:
                    with _protocol_phase("runner_detach_failed"):
                        await asyncio.wait_for(client.close(), timeout=7)
                except ProofBlocked:
                    if closed:
                        raise
        finally:
            if (root / "runtime.json").exists():
                _reconcile_locked(root, docker)
                observations["container_absent"] = True


async def _text_probe(client: ACPStdioClient, session_id: str) -> None:
    expected = "".join(TEXT)
    seen = ""
    valid = True
    response_seen = False

    def response_received() -> None:
        nonlocal response_seen
        response_seen = True

    async def observe(msg: ACPMessage) -> None:
        nonlocal seen, valid
        params = msg.params
        if msg.method != "session/update" or not isinstance(params, dict) or params.get("sessionId") != session_id:
            return
        update = params.get("update", {})
        if update.get("sessionUpdate") != "agent_message_chunk":
            return
        content = update.get("content", {})
        text = content.get("text")
        if (
            response_seen
            or content.get("type") != "text"
            or not isinstance(text, str)
            or len(seen) + len(text) > len(expected)
        ):
            valid = False
        elif valid:
            seen += text

    client.set_notification_handler(observe)
    try:
        response = await client.call(
            "session/prompt",
            {
                "sessionId": session_id,
                "prompt": [
                    {
                        "type": "text",
                        "text": "Synthetic history:\nUser: history-user-17379\nAssistant: history-assistant-17379",
                    },
                    {"type": "text", "text": "probe-prompt-17379: reply with text only, without tools."},
                ],
            },
            on_response_received=response_received,
        )
        if not response_seen or not valid or seen != expected or response.result.get("stopReason") != "end_turn":
            raise ProofBlocked("unexpected_synthetic_turn")
    finally:
        client.set_notification_handler(None)


async def _authenticated_turn(
    root: Path, client: ACPStdioClient, session_id: str, *, job_owner_id: int
) -> dict[str, bool]:
    from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError
    from tldw_Server_API.app.core.Agent_Client_Protocol.owner_transport import OwnerCommand
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import ProbeRequestError, api_probe

    prompted = False
    receipt_path = root / "session.json"

    async def current_owner(user_id: int, command: OwnerCommand) -> bool:
        return (
            user_id == job_owner_id
            and client.is_running
            and not command.params
            and command.method in {"lookup", "prompt"}
            and json.loads(_read(receipt_path)) == {"session_id": command.session_id}
        )

    async def dispatch(command: OwnerCommand) -> dict[str, object]:
        nonlocal prompted
        if command.method == "lookup":
            return {"session_id": session_id}
        if command.method != "prompt" or prompted:
            raise LinkedACPError("unsupported_owner_command")
        prompted = True
        await _text_probe(client, session_id)
        return {"expected_text_received": True}

    with _protocol_phase("owner_api_probe_failed"):
        async with api_probe(
            root,
            session_id,
            current_owner=current_owner,
            dispatch=dispatch,
            owner_id=RuntimeReceipt.load(root).operation_id,
        ) as api:
            if api.api_pid == os.getpid() or api.owner_user_id != job_owner_id:
                raise ProofBlocked("owner_api_probe_failed")
            if await api.request("lookup", operation_id="lookup") != {"session_id": session_id}:
                raise ProofBlocked("owner_api_probe_failed")
            try:
                await api.request("prompt", operation_id="wrong-user", access_token=api.issue_access(other_user=True))
            except ProbeRequestError as exc:
                if exc.status_code not in {401, 403}:
                    raise
            else:
                raise ProofBlocked("owner_api_probe_failed")
            if prompted or await api.request("prompt", operation_id="prompt") != {"expected_text_received": True}:
                raise ProofBlocked("owner_api_probe_failed")
            if not prompted:
                raise ProofBlocked("owner_api_probe_failed")
    return {
        "authenticated_api_attach": True,
        "authenticated_api_prompt": True,
        "api_denied_untrusted_user": True,
        "synthetic_text_received": True,
    }


async def run_proof_worker(root: Path, *, on_session: SessionProbe | None = None) -> None:
    """One Jobs handler, for use in a separate isolated worker process only."""
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.core.Jobs.migrations import ensure_jobs_tables
    from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK

    observations = dict.fromkeys(OBSERVATIONS, False)
    reason = "worker_outcome_unknown"
    with _exclusive_worker(root):
        try:
            if (root / "runtime.json").exists() or (root / "jobs.db").exists():
                raise RuntimeRecoveryRequired("operation_already_reserved")
            _validate_assets(root / "assets")
            docker = Docker.from_environment(root)
            image = docker.run("image", "inspect", "--format", "{{.Os}}/{{.Architecture}} {{.Id}}", PYTHON_IMAGE)
            if image != f"linux/arm64 {PYTHON_IMAGE}":
                raise ProofBlocked("image_identity_mismatch")
            jm = JobManager(ensure_jobs_tables(root / "jobs.db"), backend="sqlite", enforce_leases=True)
            worker = WorkerSDK(jm, WorkerConfig("acp_proof", "default", "proof-worker", retry_on_exception=False))
            job = jm.create_job(
                domain="acp_proof", queue="default", job_type="one_turn", payload={}, owner_user_id="1", max_retries=0
            )

            async def handle(acquired: dict) -> dict:
                nonlocal reason
                worker.stop()
                if acquired.get("uuid") != job["uuid"]:
                    raise ProofBlocked("proof_job_mismatch")
                try:
                    async with _runner(root, docker, observations) as (client, session_id):
                        async with asyncio.timeout(30):
                            if on_session is not None:
                                await on_session(client, session_id)
                            else:
                                observations.update(
                                    await _authenticated_turn(root, client, session_id, job_owner_id=1)
                                )
                except RuntimeRecoveryRequired:
                    reason = "runtime_recovery_required"
                    raise ProofBlocked(reason) from None
                except ProofBlocked as exc:
                    reason = str(exc) if str(exc) in PROTOCOL_FAILURES else "runtime_probe_failed"
                    raise ProofBlocked(reason) from None
                except Exception:  # noqa: BLE001 - do not persist provider, callback or transport exception text.
                    reason = "runtime_probe_failed"
                    raise ProofBlocked(reason) from None
                return observations.copy()

            await asyncio.wait_for(worker.run(handler=handle, job_type="one_turn"), timeout=90)
            stored = jm.get_job(job["id"], owner_user_id="1")
            if stored and stored.get("uuid") == job["uuid"] and stored.get("status") == "completed":
                observations["jobs_completed"] = True
                reason = (
                    "full_stage1_unqualified"
                    if observations["authenticated_api_prompt"]
                    else "owner_proof_unimplemented"
                )
        except RuntimeRecoveryRequired:
            reason = "runtime_recovery_required"
        except ProofBlocked as exc:
            reason = str(exc)
        except (OSError, ValueError, TimeoutError):
            reason = "worker_prerequisite_failed"
        finally:
            _report(root / "worker-result.json", {"reason": reason, "observations": observations})


def _worker_environment(root: Path) -> dict[str, str]:
    env = {name: os.environ[name] for name in (DOCKER_ENV, SOCKET_ENV, RUNNER_PIN_ENV) if name in os.environ}
    repo = Path(__file__).resolve().parents[3]
    env.update(
        PATH=os.defpath,
        HOME=str(root),
        PYTHONPATH=str(repo),
        PYTHON_DOTENV_DISABLED="1",
        TLDW_CONFIG_FILE=str(root / "config.txt"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    return env


def _worker_main(root: Path) -> None:
    root = root.absolute()
    env = _worker_environment(root)
    os.environ.clear()
    os.environ.update(env)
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
        code = proc.wait(timeout=100)
        if code:
            raise subprocess.CalledProcessError(code, command)
    except (KeyboardInterrupt, subprocess.SubprocessError):
        try:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
        except (OSError, subprocess.SubprocessError, KeyboardInterrupt):
            raise RuntimeRecoveryRequired("worker_group_stop_unverified") from None
        raise


def run_runtime_proof(profile_key: str, evidence_path: Path) -> dict[str, bool]:
    """Run the opt-in candidate and save partial observations, never a gate PASS."""
    from tldw_Server_API.app.core.Agent_Client_Protocol.macro_runtime_eligibility import REQUIRED_CHECKS

    checks = dict.fromkeys(sorted(REQUIRED_CHECKS), False)
    path = evidence_path.absolute()
    root = path.with_name(path.name + ".work")
    evidence = {
        "status": "blocked",
        "reason": "worker_outcome_unknown",
        "checks": checks,
        "observations": dict.fromkeys(OBSERVATIONS, False),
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
        evidence["candidate"] = {
            "profile": "opencode",
            "agent_version": "1.19.6",
            "runner_version": "0.1.0",
            "image": PYTHON_IMAGE,
            "asset_sha256": pins,
        }
        _report(path, evidence)
        _run_worker_process(root)
        result = json.loads(_read(root / "worker-result.json"))
        evidence["observations"] = {key: result["observations"].get(key) is True for key in OBSERVATIONS}
        reason = result["reason"]
        if reason in PROTOCOL_FAILURES or reason in {
            "owner_proof_unimplemented",
            "full_stage1_unqualified",
            "runtime_probe_failed",
            "runtime_recovery_required",
            "worker_outcome_unknown",
            "worker_prerequisite_failed",
            "configuration_invalid",
            "configuration_missing",
            "runner_pin_missing_or_invalid",
            "asset_identity_mismatch",
            "image_identity_mismatch",
            "docker_command_failed",
            "docker_response_invalid",
        }:
            evidence["reason"] = reason
    except RuntimeRecoveryRequired:
        evidence["reason"] = "runtime_recovery_required"
    except ProofBlocked as exc:
        evidence["reason"] = str(exc)
    except (KeyboardInterrupt, subprocess.SubprocessError) as exc:
        if isinstance(exc, KeyboardInterrupt):
            evidence["reason"] = "worker_interrupted"
        if (root / "runtime.json").exists():
            try:
                reconcile_runtime(root)
                evidence["observations"]["container_absent"] = True
            except (ProofBlocked, OSError, KeyboardInterrupt):
                evidence["reason"] = "runtime_recovery_required"
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        evidence["reason"] = "worker_or_assets_unavailable"
    except OSError:
        evidence["reason"] = "proof_io_failed"
    finally:
        if evidence["reason"] == "runtime_recovery_required" or (
            (root / "runtime.json").exists() and not evidence["observations"]["container_absent"]
        ):
            evidence["recovery_directory"] = root.name
        try:
            _report(path, evidence)
        except OSError as exc:
            raise ProofBlocked("evidence_unwritable") from exc
    return checks


def _bridge() -> None:
    """Container entry: provide scripted loopback data; inherit stdio for real ACP."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    served = False

    class Fixture(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(5)
            super().setup()

        def log_message(self, *_args):
            return

        def do_POST(self):
            nonlocal served
            size = self.headers.get("Content-Length", "")
            if (
                served
                or self.path != "/v1/chat/completions"
                or not re.fullmatch(r"[0-9]{1,6}", size)
                or (int(size) > 262144)
            ):
                self.send_error(400)
                return
            try:
                payload = json.loads(self.rfile.read(int(size)))
                user = json.dumps([m for m in payload["messages"] if m["role"] == "user"])
                valid = (
                    payload["model"] == "probe-model"
                    and payload["stream"] is True
                    and all(marker in user for marker in MARKERS)
                )
            except (ValueError, TypeError, KeyError):
                valid = False
            if not valid:
                self.send_error(400)
                return
            served = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for delta, finish in [
                ({"role": "assistant", "content": ""}, None),
                *(({"content": text}, None) for text in TEXT),
                ({}, "stop"),
            ]:
                event = {
                    "id": "probe-1",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "probe-model",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                if finish:
                    event["usage"] = {"prompt_tokens": 16, "completion_tokens": 8, "total_tokens": 24}
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")

    env = {
        "PATH": os.defpath,
        "HOME": f"{CONTAINER_TMP}/home",
        "TMPDIR": CONTAINER_TMP,
        "LANG": "C.UTF-8",
        "OPENCODE_CONFIG": "/probe/opencode.json",
    }
    for key in ("DATA", "CACHE", "CONFIG", "STATE"):
        env[f"XDG_{key}_HOME"] = f"{CONTAINER_TMP}/xdg-{key.lower()}"
    for key in (
        "AUTOUPDATE",
        "MODELS_FETCH",
        "DEFAULT_PLUGINS",
        "PROJECT_CONFIG",
        "LSP_DOWNLOAD",
        "EXTERNAL_SKILLS",
        "AUTOCOMPACT",
        "SHARE",
    ):
        env[f"OPENCODE_DISABLE_{key}"] = "1"
    for path in (WORKSPACE, env["HOME"], *(value for key, value in env.items() if key.startswith("XDG_"))):
        Path(path).mkdir(mode=0o700)
    version = subprocess.check_output(  # nosec B603
        ["/opt/opencode", "--version"],
        env=env,
        timeout=8,
    )
    if version.strip() != b"1.19.6":
        raise ProofBlocked("agent_identity_mismatch")
    with HTTPServer(("127.0.0.1", 17379), Fixture) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        subprocess.run(  # nosec B603
            ["/opt/tldw-agent-acp", "--config", "/probe/runner.yaml"],
            cwd=WORKSPACE,
            env=env,
            timeout=75,
            check=True,
        )


if __name__ == "__main__":
    try:
        args = sys.argv[1:]
        if args == ["--bridge"]:
            _bridge()
        elif len(args) == 2 and args[0] == "--worker":
            _worker_main(Path(args[1]))
        elif len(args) == 2 and args[0] == "--recover":
            print(json.dumps({"container_id": reconcile_runtime(Path(args[1])), "container_absent": True}))
        else:
            raise SystemExit("Expected --recover PROOF_DIRECTORY")
    except (ProofBlocked, OSError) as exc:
        raise SystemExit(str(exc) if isinstance(exc, ProofBlocked) else "proof_io_failed") from None
