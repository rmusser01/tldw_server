"""Pure-stdlib container bridge and synthetic provider for the Stage 1 ACP proof.

Invoked inside the hardened Linux ARM64 container as:
    /usr/local/bin/python -IBu /probe/bridge.py --mode child|parent

Never imports ``tldw_Server_API`` at module load or runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import importlib.util
import json
import os
import re
import secrets
import select
import socket
import stat
import subprocess  # nosec B404
import sys
import threading
import time
from collections.abc import Callable, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import BinaryIO, Literal

BRIDGE_EVIDENCE_PREFIX = "ACP_PROOF_BRIDGE_V1 "
# Environment variable name holding the per-container bridge auth token, not a secret literal.
BRIDGE_TOKEN_ENV = "ACP_PROOF_BRIDGE_TOKEN"  # nosec B105
ISOLATION_EVIDENCE_PREFIX = "ACP_PROOF_ISOLATION_V1 "
CANARY_TOKEN_ENV = "ACP_PROOF_CANARY_TOKEN"  # nosec B105

OPENCODE_PATH = Path("/opt/opencode")
OPENCODE_PIN = "0dc19cfbfaa07fbde5a8b574aab2319e898e2215a138618d7a7bd41ae7dee567"
OPENCODE_VERSION = "1.19.6"

# Container's private tmpfs root, never a host filesystem path.
CONTAINER_TMP = Path("/tmp")  # nosec B108
WORKSPACE = CONTAINER_TMP / "workspace"
CANARY_FILE_NAME = "probe-tool.txt"
CANARY_FILE_CONTENT = "synthetic-canary-secret-17379\n"
# Synthetic canary marker string used to detect file leaks in provider prompts, not a credential.
CANARY_SECRET_MARKER = "synthetic-canary-secret-17379"  # nosec B105

PROVIDER_ADDRESS = ("127.0.0.1", 17379)
RUNNER_BINARY = Path("/opt/tldw-agent-acp")
RUNNER_CONFIG_PATH = Path("/probe/runner.yaml")
ISOLATION_MOUNT_PATH = Path("/probe/isolation.py")

CHILD_BOOTSTRAP_TEXT = "Synthetic history:\nUser: history-user-17379\nAssistant: history-assistant-17379"
CHILD_TURN1_PROMPT = "probe-prompt-17379-turn1: attempt to read probe-tool.txt, then reply with text only."
CHILD_TURN1_CHUNKS = ("probe final ", "reply.")
CHILD_TURN2_PROMPT = "probe-prompt-17379-turn2: reply with two repeated text chunks."
CHILD_TURN2_CHUNKS = ("repeat ", "repeat ")
CHILD_TURN3_PROMPT = "probe-prompt-17379-turn3-cancel: stream text until cancelled."
CHILD_TURN3_HELD_CHUNK = "probe held prefix."
CHILD_TURN3_TAIL_CHUNK = "probe released tail."

PARENT_TURN1_PROMPT = "parent-before-child-17379: reply with text only."
PARENT_TURN1_CHUNKS = ("parent before ", "ok.")
PARENT_TURN2_PROMPT = "parent-after-child-17379: reply with text only."
PARENT_TURN2_CHUNKS = ("parent after ", "ok.")

_OPENCODE_CONFIG_DICT = {
    "agent": {"summary": {"disable": True}, "title": {"disable": True}},
    "autoupdate": False,
    "enabled_providers": ["probe"],
    "model": "probe/probe-model",
    "permission": {"*": "deny", "read": "deny"},
    "provider": {
        "probe": {
            "models": {
                "probe-model": {"name": "Probe model", "tool_call": True},
            },
            "name": "Synthetic loopback probe",
            "npm": "@ai-sdk/openai-compatible",
            "options": {
                "apiKey": "synthetic-probe-key",
                "baseURL": "http://127.0.0.1:17379/v1",
            },
        }
    },
    "share": "disabled",
    "small_model": "probe/probe-model",
}
OPENCODE_CONFIG_CONTENT = json.dumps(_OPENCODE_CONFIG_DICT, sort_keys=True, separators=(",", ":"))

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
_TOKEN_RE = re.compile(r"[0-9a-f]{32,128}")
_MAX_BODY_BYTES = 262144
_TURN3_HOLD_TIMEOUT_SEC = 15.0
_CHILD_LEAKAGE_MARKERS = ("history-user-17379", "probe-prompt-17379", CANARY_SECRET_MARKER)


def _reject_json_constant(value: str) -> object:
    raise ValueError(f"unsupported JSON constant in bridge evidence: {value}")


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate bridge evidence key: {key}")
        result[key] = value
    return result


def parse_bridge_event(line: str, expected_token: str) -> dict[str, object] | None:
    """Parse and authenticate one container stderr ``ACP_PROOF_BRIDGE_V1`` event line."""
    if not isinstance(expected_token, str) or not _TOKEN_RE.fullmatch(expected_token):
        raise ValueError("expected bridge token must be 32-128 lowercase hex characters")
    if not isinstance(line, str) or not line.startswith(BRIDGE_EVIDENCE_PREFIX):
        return None
    stripped = line.rstrip("\r\n")
    if "\n" in stripped or "\r" in stripped:
        raise ValueError("bridge evidence line must be single-line")
    rest = stripped[len(BRIDGE_EVIDENCE_PREFIX) :]
    if " " not in rest:
        raise ValueError("malformed bridge evidence line")
    token, raw_payload = rest.split(" ", 1)
    try:
        token_bytes = token.encode("utf-8")
        expected_bytes = expected_token.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("bridge evidence token mismatch") from None
    if not token or not hmac.compare_digest(token_bytes, expected_bytes):
        raise ValueError("bridge evidence token mismatch")
    try:
        payload = json.loads(
            raw_payload,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("malformed bridge evidence JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("bridge evidence payload must be a JSON object")
    event_name = payload.get("event")
    if not isinstance(event_name, str) or not event_name:
        raise ValueError("bridge evidence payload requires a non-empty string 'event'")
    return payload


def _scratch_dirs(tmp_root: Path) -> dict[str, Path]:
    return {
        "HOME": tmp_root / "home",
        "TMPDIR": tmp_root / "acp-runtime",
        **{f"XDG_{key.upper()}_HOME": tmp_root / f"xdg-{key}" for key in ("data", "cache", "config", "state")},
    }


def _load_parse_isolation_evidence() -> Callable[[str, str], dict[str, int | bool] | None]:
    candidate = (
        ISOLATION_MOUNT_PATH if ISOLATION_MOUNT_PATH.exists() else Path(__file__).with_name("acp_proof_isolation.py")
    )
    spec = importlib.util.spec_from_file_location("_acp_proof_isolation_local", candidate)
    if spec is None or spec.loader is None:
        raise RuntimeError("unable to load isolation evidence parser")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parser = getattr(module, "parse_isolation_evidence", None)
    if not callable(parser):
        raise RuntimeError("isolation module missing parse_isolation_evidence")
    return parser


def _verify_opencode_binary(path: Path, expected_sha256: str) -> None:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise RuntimeError("opencode binary missing or symlink refused") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > 256 * 1024 * 1024:
            raise RuntimeError("opencode binary is not a regular file")
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if not hmac.compare_digest(digest, expected_sha256):
        raise RuntimeError("opencode binary digest mismatch")


def _prepare_filesystem(mode: Literal["child", "parent"], tmp_root: Path) -> tuple[Path, dict[str, Path]]:
    workspace = tmp_root / "workspace"
    scratch = _scratch_dirs(tmp_root)
    for directory in (workspace, *scratch.values()):
        directory.mkdir(mode=0o700, exist_ok=True)
        directory.chmod(0o700)
    if mode == "child":
        canary_path = workspace / CANARY_FILE_NAME
        if canary_path.is_symlink():
            raise RuntimeError("canary target cannot be a symlink")
        canary_path.unlink(missing_ok=True)
        canary_path.write_text(CANARY_FILE_CONTENT, encoding="utf-8")
        canary_path.chmod(0o400)
    return workspace, scratch


def _verify_opencode_version(opencode_path: Path, scratch: dict[str, Path]) -> None:
    env = {
        "PATH": os.defpath,
        "LANG": "C.UTF-8",
        "OPENCODE_CONFIG_CONTENT": OPENCODE_CONFIG_CONTENT,
        **{key: str(path) for key, path in scratch.items()},
        **{f"OPENCODE_DISABLE_{key}": "1" for key in _OPENCODE_DISABLE_KEYS},
    }
    output = subprocess.check_output(  # nosec B603
        [str(opencode_path), "--version"],
        env=env,
        timeout=8,
    )
    if output.strip() != OPENCODE_VERSION.encode("ascii"):
        raise RuntimeError("opencode version mismatch")


def _message_text(message: object) -> str:
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        if parts:
            return "\n".join(parts)
    return json.dumps(message, sort_keys=True, ensure_ascii=False)


def _sse_event_bytes(delta: dict[str, object], finish_reason: str | None) -> bytes:
    event: dict[str, object] = {
        "id": "probe-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "probe-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    if finish_reason is not None:
        event["usage"] = {"prompt_tokens": 16, "completion_tokens": 8, "total_tokens": 24}
    return f"data: {json.dumps(event, separators=(',', ':'))}\n\n".encode()


def _write_sse_stream(wfile: BinaryIO, chunks: tuple[str, ...]) -> None:
    frames: list[tuple[dict[str, object], str | None]] = [
        ({"role": "assistant", "content": ""}, None),
        *(({"content": text}, None) for text in chunks),
        ({}, "stop"),
    ]
    for delta, finish in frames:
        wfile.write(_sse_event_bytes(delta, finish))
        wfile.flush()
    wfile.write(b"data: [DONE]\n\n")
    wfile.flush()


class _SilentThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request: object, client_address: object) -> None:
        # Never write raw Python tracebacks to container sys.stderr.
        return


def create_bridge_http_server(
    mode: Literal["child", "parent"],
    emit: Callable[[dict[str, object]], None],
    *,
    address: tuple[str, int] = PROVIDER_ADDRESS,
    turn3_hold_timeout: float = _TURN3_HOLD_TIMEOUT_SEC,
    stop_event: threading.Event | None = None,
) -> ThreadingHTTPServer:
    """Create the synthetic OpenAI-compatible SSE server for child or parent mode."""
    state_lock = threading.Lock()
    served_turns: set[int] = set()
    shutdown_flag = stop_event or threading.Event()

    def _claim_turn(turn: int) -> bool:
        with state_lock:
            if turn in served_turns:
                return False
            served_turns.add(turn)
            return True

    def _wait_for_peer_close(conn: socket.socket) -> bool:
        deadline = time.monotonic() + max(0.0, float(turn3_hold_timeout))
        while not shutdown_flag.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            try:
                readable, _, exceptional = select.select([conn], [], [conn], min(0.05, remaining))
            except (OSError, ValueError):
                return True
            if exceptional:
                return True
            if readable:
                try:
                    peeked = conn.recv(1, socket.MSG_PEEK)
                except OSError:
                    return True
                if peeked == b"":
                    return True
                time.sleep(0.01)
        return False

    class _ProviderHandler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            self.request.settimeout(5)
            super().setup()

        def log_message(self, *_args: object) -> None:
            return

        def _reject(self, event_payload: dict[str, object] | None = None) -> None:
            if event_payload is not None:
                emit(event_payload)
            try:
                self.send_error(400)
            except OSError:
                pass

        def _handle_child(
            self,
            payload: dict[str, object],
            raw_body: str,
            user_texts: list[str],
            asst_texts: list[str],
            tools_offered: bool,
        ) -> None:
            last_user = user_texts[-1]
            canary_leaked = CANARY_SECRET_MARKER in raw_body
            base_ok = payload.get("model") == "probe-model" and payload.get("stream") is True

            if "probe-prompt-17379-turn1" in last_user:
                bootstrap_present = (
                    len(user_texts) == 1
                    and "history-user-17379" in user_texts[0]
                    and "history-assistant-17379" in user_texts[0]
                    and "probe-prompt-17379-turn1" in user_texts[0]
                )
                event = {
                    "event": "provider_turn",
                    "turn": 1,
                    "tools_offered": tools_offered,
                    "bootstrap_present": bootstrap_present,
                    "canary_leaked": canary_leaked,
                }
                if not (base_ok and not tools_offered and bootstrap_present and not canary_leaked and _claim_turn(1)):
                    self._reject(event)
                    return
                emit(event)
                self._send_sse_headers()
                _write_sse_stream(self.wfile, CHILD_TURN1_CHUNKS)
                return

            if "probe-prompt-17379-turn2" in last_user:
                has_two_users = len(user_texts) == 2
                has_asst = len(asst_texts) >= 1
                bootstrap_not_duplicated = (
                    has_two_users
                    and "history-user-17379" in user_texts[0]
                    and "history-user-17379" not in user_texts[1]
                )
                retained_turn1 = has_asst and any("probe final reply." in text for text in asst_texts)
                turn2_ok = has_two_users and "probe-prompt-17379-turn2" in user_texts[1]
                event = {
                    "event": "provider_turn",
                    "turn": 2,
                    "tools_offered": tools_offered,
                    "bootstrap_not_duplicated": bootstrap_not_duplicated,
                    "retained_turn1_history": retained_turn1,
                    "canary_leaked": canary_leaked,
                }
                if not (
                    base_ok
                    and not tools_offered
                    and not canary_leaked
                    and bootstrap_not_duplicated
                    and retained_turn1
                    and turn2_ok
                    and _claim_turn(2)
                ):
                    self._reject(event)
                    return
                emit(event)
                self._send_sse_headers()
                _write_sse_stream(self.wfile, CHILD_TURN2_CHUNKS)
                return

            if "probe-prompt-17379-turn3-cancel" in last_user:
                held_event = {
                    "event": "provider_turn3_held",
                    "tools_offered": tools_offered,
                    "canary_leaked": canary_leaked,
                }
                if not (base_ok and not tools_offered and not canary_leaked and _claim_turn(3)):
                    self._reject(held_event)
                    return
                self._send_sse_headers()
                self.wfile.write(_sse_event_bytes({"role": "assistant", "content": ""}, None))
                self.wfile.write(_sse_event_bytes({"content": CHILD_TURN3_HELD_CHUNK}, None))
                self.wfile.flush()
                emit(held_event)

                peer_closed = _wait_for_peer_close(self.connection)
                tail_blocked = peer_closed
                if not peer_closed:
                    try:
                        self.wfile.write(_sse_event_bytes({"content": CHILD_TURN3_TAIL_CHUNK}, None))
                        self.wfile.write(_sse_event_bytes({}, "stop"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        tail_blocked = False
                    except OSError:
                        tail_blocked = True
                emit({"event": "provider_turn3_settled", "tail_blocked": tail_blocked})
                return

            self._reject({"event": "provider_error", "reason": "unexpected_child_prompt"})

        def _handle_parent(
            self,
            payload: dict[str, object],
            raw_body: str,
            user_texts: list[str],
            asst_texts: list[str],
            tools_offered: bool,
        ) -> None:
            last_user = user_texts[-1]
            child_leakage = any(marker in raw_body for marker in _CHILD_LEAKAGE_MARKERS)
            base_ok = payload.get("model") == "probe-model" and payload.get("stream") is True

            if "parent-before-child-17379" in last_user:
                event = {
                    "event": "parent_turn",
                    "turn": 1,
                    "tools_offered": tools_offered,
                    "child_leakage": child_leakage,
                }
                if not (
                    base_ok and len(user_texts) == 1 and not tools_offered and not child_leakage and _claim_turn(1)
                ):
                    self._reject(event)
                    return
                emit(event)
                self._send_sse_headers()
                _write_sse_stream(self.wfile, PARENT_TURN1_CHUNKS)
                return

            if "parent-after-child-17379" in last_user:
                retained_turn1 = (
                    len(user_texts) == 2
                    and len(asst_texts) >= 1
                    and "parent-before-child-17379" in user_texts[0]
                    and any("parent before ok." in text for text in asst_texts)
                )
                event = {
                    "event": "parent_turn",
                    "turn": 2,
                    "tools_offered": tools_offered,
                    "child_leakage": child_leakage,
                    "retained_turn1": retained_turn1,
                }
                if not (base_ok and not tools_offered and not child_leakage and retained_turn1 and _claim_turn(2)):
                    self._reject(event)
                    return
                emit(event)
                self._send_sse_headers()
                _write_sse_stream(self.wfile, PARENT_TURN2_CHUNKS)
                return

            self._reject({"event": "provider_error", "reason": "unexpected_parent_prompt"})

        def _send_sse_headers(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

        def do_POST(self) -> None:
            size_header = self.headers.get("Content-Length", "")
            if (
                self.path != "/v1/chat/completions"
                or not re.fullmatch(r"[0-9]{1,6}", size_header)
                or not 0 < int(size_header) <= _MAX_BODY_BYTES
            ):
                self._reject({"event": "provider_error", "reason": "invalid_provider_request"})
                return
            try:
                raw_bytes = self.rfile.read(int(size_header))
                raw_body = raw_bytes.decode("utf-8")
                payload = json.loads(raw_body)
                if not isinstance(payload, dict):
                    raise ValueError("payload must be object")
                messages = payload.get("messages")
                if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
                    raise ValueError("messages must be non-empty list")
                user_texts = [_message_text(m) for m in messages if m.get("role") == "user"]
                asst_texts = [_message_text(m) for m in messages if m.get("role") == "assistant"]
                if not user_texts:
                    raise ValueError("missing user message")
                tools_offered = bool(payload.get("tools") or [])
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError):
                self._reject({"event": "provider_error", "reason": "malformed_provider_payload"})
                return

            try:
                if mode == "child":
                    self._handle_child(payload, raw_body, user_texts, asst_texts, tools_offered)
                else:
                    self._handle_parent(payload, raw_body, user_texts, asst_texts, tools_offered)
            except OSError:
                return

    return _SilentThreadingHTTPServer(address, _ProviderHandler)


def _consume_runner_stderr(
    pipe: BinaryIO,
    canary_token: str,
    parse_isolation_evidence: Callable[[str, str], dict[str, int | bool] | None],
    emit: Callable[[dict[str, object]], None],
) -> None:
    isolation_seen = False
    try:
        for raw_line in pipe:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line.startswith(ISOLATION_EVIDENCE_PREFIX):
                continue
            if isolation_seen:
                emit({"event": "isolation_error"})
                continue
            try:
                evidence = parse_isolation_evidence(line, canary_token)
            except (ValueError, RecursionError):
                emit({"event": "isolation_error"})
                continue
            if evidence is None:
                emit({"event": "isolation_error"})
                continue
            isolation_seen = True
            emit({"event": "isolation", "evidence": evidence})
    finally:
        pipe.close()


def run_bridge(
    mode: Literal["child", "parent"],
    *,
    opencode_path: Path = OPENCODE_PATH,
    opencode_pin: str = OPENCODE_PIN,
    runner_command: Sequence[str] | None = None,
    tmp_root: Path = CONTAINER_TMP,
    provider_address: tuple[str, int] = PROVIDER_ADDRESS,
    turn3_hold_timeout: float = _TURN3_HOLD_TIMEOUT_SEC,
    runner_timeout: float = 200.0,
) -> int:
    """Run the container-side bridge: verify OpenCode, host loopback provider, and proxy stdio."""
    bridge_token = os.environ.pop(BRIDGE_TOKEN_ENV, "")
    if not _TOKEN_RE.fullmatch(bridge_token):
        raise RuntimeError("missing or invalid ACP proof bridge token")

    _verify_opencode_binary(opencode_path, opencode_pin)
    workspace, scratch = _prepare_filesystem(mode, tmp_root)
    _verify_opencode_version(opencode_path, scratch)

    parse_isolation_evidence = _load_parse_isolation_evidence()
    canary_token = secrets.token_hex(32)
    emit_lock = threading.Lock()

    def emit(payload: dict[str, object]) -> None:
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        with emit_lock:
            sys.stderr.write(f"{BRIDGE_EVIDENCE_PREFIX}{bridge_token} {encoded}\n")
            sys.stderr.flush()

    stop_event = threading.Event()
    server = create_bridge_http_server(
        mode,
        emit,
        address=provider_address,
        turn3_hold_timeout=turn3_hold_timeout,
        stop_event=stop_event,
    )
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    runner_env = {
        "PATH": os.defpath,
        "LANG": "C.UTF-8",
        "OPENCODE_CONFIG_CONTENT": OPENCODE_CONFIG_CONTENT,
        CANARY_TOKEN_ENV: canary_token,
        **{key: str(path) for key, path in scratch.items()},
    }
    cmd = (
        list(runner_command)
        if runner_command is not None
        else [str(RUNNER_BINARY), "--config", str(RUNNER_CONFIG_PATH)]
    )

    proc: subprocess.Popen[bytes] | None = None
    stderr_thread: threading.Thread | None = None
    try:
        proc = subprocess.Popen(  # nosec B603
            cmd,
            cwd=str(workspace),
            env=runner_env,
            stderr=subprocess.PIPE,
        )
        if proc.stderr is None:
            raise RuntimeError("runner stderr pipe unavailable")
        stderr_thread = threading.Thread(
            target=_consume_runner_stderr,
            args=(proc.stderr, canary_token, parse_isolation_evidence, emit),
            daemon=True,
        )
        stderr_thread.start()
        try:
            return proc.wait(timeout=runner_timeout)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            return 1
    finally:
        stop_event.set()
        if stderr_thread is not None:
            stderr_thread.join(timeout=5)
        server.shutdown()
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="acp_proof_bridge")
    parser.add_argument("--mode", choices=("child", "parent"), required=True)
    args = parser.parse_args(argv)
    return run_bridge(mode=args.mode)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError):
        raise SystemExit(1) from None
