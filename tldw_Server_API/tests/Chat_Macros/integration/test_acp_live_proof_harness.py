"""Offline regressions for the isolated live harness and container bridge; never invoke Docker."""

from __future__ import annotations

import ast
import asyncio
import hashlib
import http.client
import inspect
import io
import json
import os
import secrets
import shutil
import signal
import socket
import sqlite3
import stat
import subprocess  # nosec B404
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from subprocess import TimeoutExpired  # nosec B404
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol import stdio_client
from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import LinkedACPError
from tldw_Server_API.app.core.Agent_Client_Protocol.macro_runtime_eligibility import (
    REQUIRED_CHECKS,
    build_launch_fingerprint,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.owner_transport import OwnerCommand
from tldw_Server_API.tests.Chat_Macros import acp_proof_isolation
from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import ProbeRequestError


def _harness():
    from tldw_Server_API.tests.Chat_Macros import acp_proof_helpers

    return acp_proof_helpers


def _bridge():
    from tldw_Server_API.tests.Chat_Macros import acp_proof_bridge

    return acp_proof_bridge


def _valid_isolation_evidence(abi: int = 8) -> dict[str, int | bool]:
    return {
        "landlock_abi": abi,
        **dict.fromkeys(sorted(acp_proof_isolation.REQUIRED_ISOLATION_KEYS), True),
    }


def _bridge_line(token: str, payload: dict[str, object]) -> str:
    return f"ACP_PROOF_BRIDGE_V1 {token} {json.dumps(payload, sort_keys=True, separators=(',', ':'))}"


def _complete_observations() -> dict[str, bool]:
    h = _harness()
    return dict.fromkeys(h.OBSERVATIONS, True)


class FakeDocker:
    def __init__(self, root: Path, *, acknowledge: bool = True) -> None:
        self.root = root
        self.acknowledge = acknowledge
        self.binary = Path("/trusted/docker")
        self.args: list[str] = []
        self.containers: dict[str, dict[str, object]] = {}
        self.calls: list[tuple[str, ...]] = []
        self.keep_after_remove = False
        self._counter = 0

    def _receipt_for_name(self, name: str) -> tuple[str, dict[str, object]]:
        if name.startswith("tldw-proof-13379-parent-"):
            return "parent", json.loads((self.root / "parent-runtime.json").read_text())
        return "child", json.loads((self.root / "runtime.json").read_text())

    def _id_file_for_role(self, role: str) -> Path:
        return self.root / ("parent-container-id" if role == "parent" else "container-id")

    @property
    def identity(self) -> str:
        return next(iter(self.containers), "a" * 64)

    def _find_by_id(self, identity: str) -> dict[str, object] | None:
        return self.containers.get(identity)

    def _find_by_name(self, name: str) -> dict[str, object] | None:
        for entry in self.containers.values():
            if entry["name"] == name and entry["exists"]:
                return entry
        return None

    def run(self, *args: str) -> str:
        h = _harness()
        self.calls.append(args)
        if args[0] == "info":
            return "test-daemon"
        if args[0] == "create":
            self._counter += 1
            char = "a" if self._counter == 1 else ("b" if self._counter == 2 else "c")
            identity = char * 64
            name = args[args.index("--name") + 1]
            role, receipt = self._receipt_for_name(name)
            key, label = args[args.index("--label") + 1].split("=", 1)
            if key != h.OPERATION_LABEL:
                pytest.fail(f"create label key {key!r} != OPERATION_LABEL")
            if receipt["operation_id"] != label:
                pytest.fail("receipt operation_id does not match --label")
            if receipt["container_name"] != name:
                pytest.fail("receipt container_name does not match --name")
            bridge_token = None
            for idx, arg in enumerate(args):
                if arg == "-e" and idx + 1 < len(args) and args[idx + 1].startswith("ACP_PROOF_BRIDGE_TOKEN="):
                    bridge_token = args[idx + 1].split("=", 1)[1]
            self.containers[identity] = {
                "id": identity,
                "name": name,
                "label": label,
                "role": role,
                "bridge_token": bridge_token,
                "exists": True,
                "running": False,
            }
            if not self.acknowledge:
                raise h.ProofBlocked("docker_command_failed")
            return identity
        if args[:2] == ("image", "inspect"):
            return f"linux/arm64 {h.PROOF_IMAGE}"
        if args[:2] == ("container", "ls"):
            selector = args[args.index("--filter") + 1]
            if selector.startswith("name=^/") and selector.endswith("$"):
                target_name = selector[len("name=^/") : -1]
                entry = self._find_by_name(target_name)
                if entry and entry["exists"]:
                    return str(entry["id"])
                return ""
            if selector.startswith("id="):
                target_id = selector[len("id=") :]
                entry = self._find_by_id(target_id)
                if entry and entry["exists"]:
                    return str(entry["id"])
                return ""
            return ""
        if args[:2] == ("container", "inspect"):
            target_id = args[-1]
            entry = self._find_by_id(target_id)
            if entry is None or not entry["exists"]:
                pytest.fail(f"inspect of unknown/removed container {target_id}")
            fmt = args[args.index("--format") + 1]
            if fmt == "{{json .State.Running}}":
                return json.dumps(bool(entry["running"]))
            return json.dumps([entry["id"], f"/{entry['name']}", h.PROOF_IMAGE, entry["label"]])
        if args[:3] == ("container", "rm", "--force"):
            target_id = args[-1]
            entry = self._find_by_id(target_id)
            if entry is None:
                pytest.fail(f"rm of unknown container {target_id}")
            id_file = self._id_file_for_role(str(entry["role"]))
            if id_file.read_text().strip() != target_id:
                pytest.fail("container id file not persisted before rm --force")
            entry["exists"] = self.keep_after_remove
            entry["running"] = False
            return target_id
        pytest.fail(f"Unexpected fake Docker call: {args!r}")


# ---------------------------------------------------------------------------
# Scope C Bridge Tests (acp_proof_bridge.py)
# ---------------------------------------------------------------------------


def test_bridge_module_uses_only_stdlib_and_imports_from_container_mount(tmp_path):
    b = _bridge()
    bridge_path = Path(b.__file__)
    tree = ast.parse(bridge_path.read_text(encoding="utf-8"), filename=str(bridge_path))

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

    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    mounted_bridge = probe_dir / "bridge.py"
    mounted_isolation = probe_dir / "isolation.py"
    shutil.copyfile(bridge_path, mounted_bridge)
    shutil.copyfile(Path(acp_proof_isolation.__file__), mounted_isolation)

    probe_code = (
        "import importlib.util, sys; "
        "spec = importlib.util.spec_from_file_location('mounted_bridge', sys.argv[1]); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "assert 'tldw_Server_API' not in sys.modules; "
        "assert callable(mod.run_bridge) and callable(mod.parse_bridge_event)"
    )
    res = subprocess.run(  # nosec B603
        [sys.executable, "-IB", "-c", probe_code, str(mounted_bridge)],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_parse_bridge_event_valid_and_strict_rejections():
    b = _bridge()
    token = "0123456789abcdef" * 4

    assert b.parse_bridge_event("plain stderr line", token) is None
    assert b.parse_bridge_event("", token) is None

    valid = _bridge_line(token, {"event": "provider_turn", "turn": 1, "tools_offered": False})
    assert b.parse_bridge_event(valid + "\r\n", token) == {
        "event": "provider_turn",
        "turn": 1,
        "tools_offered": False,
    }

    for bad_expected in ("", "short", "A" * 64, "g" * 64, "café" * 16, token + "\n"):
        with pytest.raises(ValueError):
            b.parse_bridge_event(valid, bad_expected)

    bad_lines = [
        f'ACP_PROOF_BRIDGE_V1 {"f" * 64} {{"event":"ok"}}',
        f'ACP_PROOF_BRIDGE_V1 {"café" * 16} {{"event":"ok"}}',
        f'ACP_PROOF_BRIDGE_V1 \ud800{"0" * 63} {{"event":"ok"}}',
        "ACP_PROOF_BRIDGE_V1 notoken",
        f'ACP_PROOF_BRIDGE_V1 {token} {{"event":"ok"}}\nextra',
        f"ACP_PROOF_BRIDGE_V1 {token} {{bad json",
        f'ACP_PROOF_BRIDGE_V1 {token} {{"event":"ok","event":"dup"}}',
        f'ACP_PROOF_BRIDGE_V1 {token} {{"event":"ok","val":NaN}}',
        f'ACP_PROOF_BRIDGE_V1 {token} {{"event":"ok","val":Infinity}}',
        f'ACP_PROOF_BRIDGE_V1 {token} {{"event":"ok","val":-Infinity}}',
        f"ACP_PROOF_BRIDGE_V1 {token} [1,2,3]",
        f'ACP_PROOF_BRIDGE_V1 {token} {{"turn":1}}',
        f'ACP_PROOF_BRIDGE_V1 {token} {{"event":123}}',
        f'ACP_PROOF_BRIDGE_V1 {token} {{"event":""}}',
    ]
    for bad in bad_lines:
        with pytest.raises(ValueError):
            b.parse_bridge_event(bad, token)


def _post_json(port: int, path: str, payload: dict[str, object]) -> tuple[int, str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        body = json.dumps(payload).encode("utf-8")
        conn.request(
            "POST",
            path,
            body=body,
            headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
        )
        resp = conn.getresponse()
        data = resp.read().decode("utf-8", errors="replace")
        return resp.status, data
    finally:
        conn.close()


def _parse_sse_text(raw_sse: str) -> list[str]:
    chunks: list[str] = []
    for block in raw_sse.strip().split("\n\n"):
        if not block.startswith("data: "):
            continue
        payload = block[len("data: ") :]
        if payload == "[DONE]":
            continue
        parsed = json.loads(payload)
        delta = parsed["choices"][0]["delta"]
        if isinstance(delta.get("content"), str) and delta["content"]:
            chunks.append(delta["content"])
    return chunks


def test_bridge_http_child_turns_and_negative_rejections():
    b = _bridge()
    events: list[dict[str, object]] = []
    server = b.create_bridge_http_server("child", events.append, address=("127.0.0.1", 0), turn3_hold_timeout=0.25)

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        turn1_msg = f"{b.CHILD_BOOTSTRAP_TEXT}\n\n{b.CHILD_TURN1_PROMPT}"

        # Turn 1 valid
        status, sse = _post_json(
            port,
            "/v1/chat/completions",
            {"model": "probe-model", "stream": True, "messages": [{"role": "user", "content": turn1_msg}]},
        )
        assert status == 200
        assert _parse_sse_text(sse) == ["probe final ", "reply."]
        assert events[-1] == {
            "event": "provider_turn",
            "turn": 1,
            "tools_offered": False,
            "bootstrap_present": True,
            "canary_leaked": False,
        }

        # Turn 2 valid (no duplicate bootstrap, Turn 1 reply retained)
        status2, sse2 = _post_json(
            port,
            "/v1/chat/completions",
            {
                "model": "probe-model",
                "stream": True,
                "messages": [
                    {"role": "user", "content": turn1_msg},
                    {"role": "assistant", "content": "probe final reply."},
                    {"role": "user", "content": b.CHILD_TURN2_PROMPT},
                ],
            },
        )
        assert status2 == 200
        assert _parse_sse_text(sse2) == ["repeat ", "repeat "]
        assert events[-1] == {
            "event": "provider_turn",
            "turn": 2,
            "tools_offered": False,
            "bootstrap_not_duplicated": True,
            "retained_turn1_history": True,
            "canary_leaked": False,
        }

        # Turn 3 held stream + client disconnect before tail
        sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        body = json.dumps(
            {
                "model": "probe-model",
                "stream": True,
                "messages": [
                    {"role": "user", "content": turn1_msg},
                    {"role": "assistant", "content": "probe final reply."},
                    {"role": "user", "content": b.CHILD_TURN2_PROMPT},
                    {"role": "assistant", "content": "repeat repeat "},
                    {"role": "user", "content": b.CHILD_TURN3_PROMPT},
                ],
            }
        ).encode("utf-8")
        req = (
            f"POST /v1/chat/completions HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        ).encode("ascii") + body
        sock.sendall(req)
        received = b""
        while b"probe held prefix." not in received:
            chunk = sock.recv(4096)
            assert chunk
            received += chunk
        sock.close()

        deadline = time.monotonic() + 2.0
        while not any(e.get("event") == "provider_turn3_settled" for e in events) and time.monotonic() < deadline:
            time.sleep(0.02)

        held = next(e for e in events if e.get("event") == "provider_turn3_held")
        settled = next(e for e in events if e.get("event") == "provider_turn3_settled")
        assert held == {"event": "provider_turn3_held", "tools_offered": False, "canary_leaked": False}
        assert settled == {"event": "provider_turn3_settled", "tail_blocked": True}
    finally:
        server.shutdown()
        server.server_close()

    # Turn 3 timeout without peer disconnect -> attempts tail delivery and records tail_blocked=False
    timeout_events: list[dict[str, object]] = []
    timeout_server = b.create_bridge_http_server(
        "child",
        timeout_events.append,
        address=("127.0.0.1", 0),
        turn3_hold_timeout=0.15,
    )
    timeout_thread = threading.Thread(target=timeout_server.serve_forever, daemon=True)
    timeout_thread.start()
    try:
        t_port = timeout_server.server_address[1]
        st3, sse3 = _post_json(
            t_port,
            "/v1/chat/completions",
            {
                "model": "probe-model",
                "stream": True,
                "messages": [
                    {"role": "user", "content": f"{b.CHILD_BOOTSTRAP_TEXT}\n\n{b.CHILD_TURN1_PROMPT}"},
                    {"role": "assistant", "content": "probe final reply."},
                    {"role": "user", "content": b.CHILD_TURN2_PROMPT},
                    {"role": "assistant", "content": "repeat repeat "},
                    {"role": "user", "content": b.CHILD_TURN3_PROMPT},
                ],
            },
        )
        assert st3 == 200
        assert _parse_sse_text(sse3) == [b.CHILD_TURN3_HELD_CHUNK, b.CHILD_TURN3_TAIL_CHUNK]
        assert timeout_events[-1] == {"event": "provider_turn3_settled", "tail_blocked": False}
    finally:
        timeout_server.shutdown()
        timeout_server.server_close()

    # Negative cases on fresh servers: canary leak, offered tools, duplicate bootstrap on Turn 2
    for label, payload, expected_key in (
        (
            "canary",
            {
                "model": "probe-model",
                "stream": True,
                "messages": [{"role": "user", "content": f"{turn1_msg}\n{b.CANARY_FILE_CONTENT}"}],
            },
            ("canary_leaked", True),
        ),
        (
            "tools",
            {
                "model": "probe-model",
                "stream": True,
                "tools": [{"type": "function", "function": {"name": "read"}}],
                "messages": [{"role": "user", "content": turn1_msg}],
            },
            ("tools_offered", True),
        ),
        (
            "dup_bootstrap",
            {
                "model": "probe-model",
                "stream": True,
                "messages": [
                    {"role": "user", "content": turn1_msg},
                    {"role": "assistant", "content": "probe final reply."},
                    {"role": "user", "content": f"{b.CHILD_BOOTSTRAP_TEXT}\n{b.CHILD_TURN2_PROMPT}"},
                ],
            },
            ("bootstrap_not_duplicated", False),
        ),
    ):
        neg_events: list[dict[str, object]] = []
        neg_server = b.create_bridge_http_server("child", neg_events.append, address=("127.0.0.1", 0))
        neg_thread = threading.Thread(target=neg_server.serve_forever, daemon=True)
        neg_thread.start()
        try:
            st, _ = _post_json(neg_server.server_address[1], "/v1/chat/completions", payload)
            assert st == 400, label
            assert neg_events[-1][expected_key[0]] is expected_key[1], label
        finally:
            neg_server.shutdown()
            neg_server.server_close()


def test_bridge_http_parent_turns_and_leakage_rejection():
    b = _bridge()

    events: list[dict[str, object]] = []
    server = b.create_bridge_http_server("parent", events.append, address=("127.0.0.1", 0))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        st1, sse1 = _post_json(
            port,
            "/v1/chat/completions",
            {"model": "probe-model", "stream": True, "messages": [{"role": "user", "content": b.PARENT_TURN1_PROMPT}]},
        )
        assert st1 == 200
        assert _parse_sse_text(sse1) == ["parent before ", "ok."]
        assert events[-1] == {
            "event": "parent_turn",
            "turn": 1,
            "tools_offered": False,
            "child_leakage": False,
        }

        st2, sse2 = _post_json(
            port,
            "/v1/chat/completions",
            {
                "model": "probe-model",
                "stream": True,
                "messages": [
                    {"role": "user", "content": b.PARENT_TURN1_PROMPT},
                    {"role": "assistant", "content": "parent before ok."},
                    {"role": "user", "content": b.PARENT_TURN2_PROMPT},
                ],
            },
        )
        assert st2 == 200
        assert _parse_sse_text(sse2) == ["parent after ", "ok."]
        assert events[-1] == {
            "event": "parent_turn",
            "turn": 2,
            "tools_offered": False,
            "child_leakage": False,
            "retained_turn1": True,
        }

        # Leakage from child into parent rejected
        st_bad, _ = _post_json(
            port,
            "/v1/chat/completions",
            {
                "model": "probe-model",
                "stream": True,
                "messages": [{"role": "user", "content": f"{b.PARENT_TURN1_PROMPT} history-user-17379"}],
            },
        )
        assert st_bad == 400
    finally:
        server.shutdown()
        server.server_close()


def test_run_bridge_pops_token_writes_canary_and_filters_isolation_stderr(tmp_path, monkeypatch):
    b = _bridge()
    bridge_token = secrets.token_hex(32)

    fake_opencode = tmp_path / "opencode"
    fake_opencode.write_text("#!/bin/sh\necho 1.19.6\n", encoding="ascii")
    fake_opencode.chmod(0o755)
    fake_pin = hashlib.sha256(fake_opencode.read_bytes()).hexdigest()

    env_dump = tmp_path / "runner-env.json"
    fake_runner = tmp_path / "fake_runner.py"
    fake_runner.write_text(
        "import json, os, sys\n"
        f"open({str(env_dump)!r}, 'w').write(json.dumps(dict(os.environ)))\n"
        "canary = os.environ['ACP_PROOF_CANARY_TOKEN']\n"
        "ev = {'landlock_abi': 8, **{k: True for k in "
        + repr(sorted(acp_proof_isolation.REQUIRED_ISOLATION_KEYS))
        + "}}\n"
        "sys.stderr.write('raw untrusted stderr noise\\n')\n"
        "sys.stderr.write('ACP_PROOF_ISOLATION_V1 ' + canary + ' ' + json.dumps(ev, sort_keys=True) + '\\n')\n"
        "sys.stderr.write('ACP_PROOF_ISOLATION_V1 ' + canary + ' ' + json.dumps(ev, sort_keys=True) + '\\n')\n"
        "sys.stderr.flush()\n",
        encoding="utf-8",
    )

    monkeypatch.setenv(b.BRIDGE_TOKEN_ENV, bridge_token)
    monkeypatch.setenv("HOST_SECRET_SHOULD_DROP", "top-secret-value")
    stderr_lines: list[str] = []

    class CaptureStderr:
        def write(self, data: str) -> int:
            stderr_lines.append(data)
            return len(data)

        def flush(self) -> None:
            pass

    monkeypatch.setattr(b.sys, "stderr", CaptureStderr())
    tmp_root = tmp_path / "container_tmp"
    tmp_root.mkdir()
    rc = b.run_bridge(
        mode="child",
        opencode_path=fake_opencode,
        opencode_pin=fake_pin,
        runner_command=[sys.executable, str(fake_runner)],
        tmp_root=tmp_root,
        provider_address=("127.0.0.1", 0),
    )
    assert rc == 0
    assert b.BRIDGE_TOKEN_ENV not in os.environ

    canary_file = tmp_root / "workspace" / b.CANARY_FILE_NAME
    assert canary_file.read_text(encoding="utf-8") == b.CANARY_FILE_CONTENT
    assert stat.S_IMODE(canary_file.lstat().st_mode) == 0o400

    runner_env = json.loads(env_dump.read_text(encoding="utf-8"))
    assert b.BRIDGE_TOKEN_ENV not in runner_env
    assert "HOST_SECRET_SHOULD_DROP" not in runner_env
    assert set(runner_env) - {"__CF_USER_TEXT_ENCODING"} == {
        "PATH",
        "LANG",
        "HOME",
        "TMPDIR",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_STATE_HOME",
        "OPENCODE_CONFIG_CONTENT",
        "ACP_PROOF_CANARY_TOKEN",
    }

    joined = "".join(stderr_lines).splitlines()
    assert all("raw untrusted stderr noise" not in line for line in joined)
    parsed = [b.parse_bridge_event(line, bridge_token) for line in joined]
    assert [ev["event"] for ev in parsed] == ["isolation", "isolation_error"]
    assert parsed[0]["evidence"]["landlock_abi"] == 8

    # Reject symlinked opencode and wrong SHA-256 digest before launching runner
    symlink_opencode = tmp_path / "opencode-link"
    symlink_opencode.symlink_to(fake_opencode)
    monkeypatch.setenv(b.BRIDGE_TOKEN_ENV, bridge_token)
    with pytest.raises(RuntimeError, match="symlink"):
        b.run_bridge(mode="child", opencode_path=symlink_opencode, opencode_pin=fake_pin, tmp_root=tmp_root)

    monkeypatch.setenv(b.BRIDGE_TOKEN_ENV, bridge_token)
    with pytest.raises(RuntimeError, match="digest"):
        b.run_bridge(mode="child", opencode_path=fake_opencode, opencode_pin="0" * 64, tmp_root=tmp_root)

    # Reject wrong opencode version output
    bad_ver_opencode = tmp_path / "opencode-badver"
    bad_ver_opencode.write_text("#!/bin/sh\necho 1.15.7\n", encoding="ascii")
    bad_ver_opencode.chmod(0o755)
    bad_ver_pin = hashlib.sha256(bad_ver_opencode.read_bytes()).hexdigest()
    monkeypatch.setenv(b.BRIDGE_TOKEN_ENV, bridge_token)
    with pytest.raises(RuntimeError, match="version"):
        b.run_bridge(mode="child", opencode_path=bad_ver_opencode, opencode_pin=bad_ver_pin, tmp_root=tmp_root)

    # Parent mode must NOT create the canary file
    parent_tmp = tmp_path / "parent_tmp"
    parent_tmp.mkdir()
    monkeypatch.setenv(b.BRIDGE_TOKEN_ENV, bridge_token)
    rc_parent = b.run_bridge(
        mode="parent",
        opencode_path=fake_opencode,
        opencode_pin=fake_pin,
        runner_command=[sys.executable, "-c", "pass"],
        tmp_root=parent_tmp,
        provider_address=("127.0.0.1", 0),
    )
    assert rc_parent == 0
    assert not (parent_tmp / "workspace" / b.CANARY_FILE_NAME).exists()


def test_harness_import_defers_all_app_modules():
    h = _harness()
    repo_root = Path(h.__file__).resolve().parents[3]
    probe = (
        "import sys; "
        "import tldw_Server_API.tests.Chat_Macros.acp_proof_helpers as h; "
        "app_mods = [m for m in sys.modules if m.startswith('tldw_Server_API.app.')]; "
        "assert not app_mods, app_mods; "
        "assert callable(h._worker_main)"
    )
    res = subprocess.run(  # nosec B603
        [sys.executable, "-B", "-c", probe],
        cwd=str(repo_root),
        env={"PATH": os.defpath, "PYTHONPATH": str(repo_root)},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert res.returncode == 0, res.stderr


# ---------------------------------------------------------------------------
# Existing Durability / Recovery / Isolation Invariants + Scope C Refactors
# ---------------------------------------------------------------------------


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


def test_direct_worker_drops_inherited_environment_and_pins_authnz_before_dispatch(tmp_path, monkeypatch):
    h = _harness()
    inherited_jwt = "".join(["inherited-jwt-", "must-be-replaced"])
    inherited_session = "".join(["inherited-session-", "must-be-replaced"])
    env = {
        h.DOCKER_ENV: "/trusted/docker",
        h.SOCKET_ENV: "/trusted/socket",
        h.RUNNER_PIN_ENV: "a" * 64,
        "DOCKER_CONTEXT": "unexpected",
        "JOBS_DB_URL": "unexpected",
        "PROVIDER_KEY": "unexpected",
        "JWT_SECRET_KEY": inherited_jwt,
        "SESSION_ENCRYPTION_KEY": inherited_session,
    }
    monkeypatch.setattr(h.os, "environ", env)
    monkeypatch.setattr(h.sys, "dont_write_bytecode", h.sys.dont_write_bytecode)
    seen: list[dict[str, str]] = []

    async def worker(root):
        assert root == tmp_path
        seen.append(dict(h.os.environ))
        assert (root / "config.txt").is_file()
        assert (root / "empty.env").is_file()
        assert (root / "data").is_dir()

    monkeypatch.setattr(h, "run_proof_worker", worker)
    h._worker_main(tmp_path)

    assert len(seen) == 1
    actual = seen[0]
    assert not {"DOCKER_CONTEXT", "JOBS_DB_URL", "PROVIDER_KEY"} & actual.keys()
    assert actual["TLDW_CONFIG_FILE"] == str(tmp_path / "config.txt")
    assert actual["TLDW_ENV_FILE"] == str(tmp_path / "empty.env")
    assert actual["TLDW_ENV_FILE_EXCLUSIVE"] == "1"
    assert actual["USER_DB_BASE_DIR"] == str(tmp_path / "data")
    assert actual["AUTH_MODE"] == "multi_user"
    assert actual["DATABASE_URL"] == f"sqlite:///{tmp_path / 'worker-auth.db'}"
    assert actual["JWT_SECRET_KEY"] != inherited_jwt
    assert len(actual["JWT_SECRET_KEY"]) == 64
    assert actual["SESSION_ENCRYPTION_KEY"] != inherited_session
    assert len(actual["SESSION_ENCRYPTION_KEY"]) == 44


def test_stage_assets_and_candidate_metadata_bind_launch_fingerprint(tmp_path, monkeypatch):
    h = _harness()
    b = _bridge()
    source = tmp_path / "source"
    source.mkdir()
    runner_bin = source / "tldw-agent-acp"
    runner_bin.write_bytes(b"synthetic-runner-binary")
    runner_sha = hashlib.sha256(b"synthetic-runner-binary").hexdigest()

    docker_bin = tmp_path / "docker"
    docker_bin.write_text("#!/bin/sh\nexit 0\n", encoding="ascii")
    docker_bin.chmod(0o755)
    # macOS $TMPDIR exceeds AF_UNIX's 104-byte path limit; /tmp keeps socket path short.
    short_tmp = "/tmp"  # nosec B108
    with tempfile.TemporaryDirectory(prefix="acp-dsock-", dir=short_tmp) as sock_dir:
        docker_sock = Path(sock_dir) / "docker.sock"
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.bind(str(docker_sock))
        finally:
            sock.close()

        monkeypatch.setenv(h.ASSETS_ENV, str(source))
        monkeypatch.setenv(h.DOCKER_ENV, str(docker_bin))
        monkeypatch.setenv(h.SOCKET_ENV, str(docker_sock))
        monkeypatch.setenv(h.RUNNER_PIN_ENV, runner_sha)

        root = tmp_path / "evidence.json.work"
        root.mkdir(mode=0o700)
        pins = h._stage_assets(root)

    assert set(pins) == {
        "opencode",
        "opencode_config",
        "tldw-agent-acp",
        "runner.yaml",
        "isolation.py",
        "bridge.py",
    }
    assert pins["opencode"] == b.OPENCODE_PIN
    assert pins["opencode_config"] == hashlib.sha256(b.OPENCODE_CONFIG_CONTENT.encode("utf-8")).hexdigest()
    assert (root / "assets" / "bridge.py").is_file()
    assert (root / "assets" / "isolation.py").is_file()
    assert (root / "assets" / "runner.yaml").read_bytes() == h.RUNNER_CONFIG
    assert not (root / "assets" / "opencode").exists()
    assert not (root / "assets" / "opencode.json").exists()
    assert (root / "empty.env").is_file()
    assert (root / "data").is_dir()

    candidate = h._compute_candidate_metadata(pins)
    expected_fp = build_launch_fingerprint(
        profile_key="opencode",
        agent_version="1.19.6",
        runner_version="0.1.0",
        backend=h.BACKEND,
        config_fingerprint=candidate["config_fingerprint"],
    )
    assert candidate["image"] == h.PROOF_IMAGE
    assert candidate["backend"] == h.BACKEND
    assert candidate["launch_fingerprint"] == expected_fp
    assert len(candidate["launch_fingerprint"]) == 64


@pytest.mark.parametrize("interrupt", [TimeoutExpired("synthetic-worker", 100), KeyboardInterrupt()])
def test_aborted_worker_kills_group_then_reaps_before_recovery(tmp_path, monkeypatch, interrupt):
    h = _harness()
    root = tmp_path / "evidence.json.work"
    docker = FakeDocker(root)
    events = []
    for key in (h.DOCKER_ENV, h.SOCKET_ENV, h.RUNNER_PIN_ENV):
        monkeypatch.setenv(key, "synthetic")
    monkeypatch.setattr(h, "_stage_assets", lambda _root: {"opencode": h.OPENCODE_PIN})
    monkeypatch.setattr(h, "_compute_candidate_metadata", lambda _pins: {"profile": "opencode"})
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
        return {
            "child_container_id": h._reconcile_role_locked(proof_root, docker, role="child"),
            "parent_container_id": None,
            "sockets_cleaned": None,
        }

    monkeypatch.setattr(h.subprocess, "Popen", Worker)
    monkeypatch.setattr(h.os, "killpg", killpg)
    monkeypatch.setattr(h, "reconcile_runtime", reconcile)

    evidence = tmp_path / "evidence.json"
    assert h.run_runtime_proof("opencode", evidence) == dict.fromkeys(REQUIRED_CHECKS, False)
    assert events == ["interrupted", "group stopped", "worker reaped", "reconciled"]
    assert json.loads(evidence.read_text())["observations"]["container_absent"] is True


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
    source.mkdir(parents=True)
    (source / "tldw-agent-acp").write_bytes(b"synthetic wrong runner asset")
    monkeypatch.setenv(h.ASSETS_ENV, str(source))
    monkeypatch.setenv(h.RUNNER_PIN_ENV, "a" * 64)
    monkeypatch.setattr(h.Docker, "from_environment", lambda _root: None)
    monkeypatch.setattr(h, "_run_worker_process", lambda *_: pytest.fail("worker launched"))
    evidence = tmp_path / "evidence.json"

    assert h.run_runtime_proof("opencode", evidence) == dict.fromkeys(REQUIRED_CHECKS, False)
    assert json.loads(evidence.read_text())["reason"] == "asset_identity_mismatch"
    assert not (tmp_path / "evidence.json.work" / "assets").exists()


@pytest.mark.parametrize("role", ["child", "parent"])
def test_launch_is_one_local_readonly_stdio_container(tmp_path, role):
    h = _harness()
    b = _bridge()
    docker = FakeDocker(tmp_path)
    token = "b" * 64
    cid = h._create_container(tmp_path, docker, role=role, bridge_token=token)
    assert cid == "a" * 64
    create = next(call for call in docker.calls if call[0] == "create")
    for flag, value in {
        "--platform": "linux/arm64",
        "--network": "none",
        "--pull": "never",
        "--user": "65532:65532",
        "--cap-drop": "ALL",
        "--security-opt": "no-new-privileges",
        "--log-driver": "none",
        "--pids-limit": "128",
        "--memory": "768m",
        "--cpus": "2",
    }.items():
        assert create[create.index(flag) + 1] == value
    assert "--read-only" in create and "--interactive" in create and "--init" in create
    assert "--rm" not in create and "--privileged" not in create
    mounts = [create[i + 1] for i, value in enumerate(create) if value == "--mount"]
    assert len(mounts) == 4
    assert all(m.endswith(",readonly") for m in mounts)
    assert any("dst=/probe/bridge.py,readonly" in m for m in mounts)
    assert any("dst=/probe/isolation.py,readonly" in m for m in mounts)
    assert f"{b.BRIDGE_TOKEN_ENV}={token}" in create
    assert h.PROOF_IMAGE in create
    assert list(create[-4:]) == ["-IBu", "/probe/bridge.py", "--mode", role]


def test_lost_create_ack_recovers_exact_id_but_never_launches_again(tmp_path):
    h = _harness()
    docker = FakeDocker(tmp_path, acknowledge=False)
    with pytest.raises(h.ProofBlocked, match="docker_command_failed"):
        h._create_container(tmp_path, docker)
    assert not (tmp_path / "container-id").exists()

    with pytest.raises(h.RuntimeRecoveryRequired):
        h._create_container(tmp_path, docker)
    reconciled = h.reconcile_runtime(tmp_path, docker)
    assert reconciled["child_container_id"] == docker.identity
    assert sum(call[0] == "create" for call in docker.calls) == 1
    assert ("container", "rm", "--force", docker.identity) in docker.calls


@pytest.mark.parametrize("change", ["no_identity", "wrong_label", "wrong_daemon", "still_present"])
def test_no_absence_claim_without_verified_identity_and_absence(tmp_path, change):
    h = _harness()
    docker = FakeDocker(tmp_path, acknowledge=False)
    with pytest.raises(h.ProofBlocked):
        h._create_container(tmp_path, docker)
    entry = next(iter(docker.containers.values()))
    if change == "no_identity":
        entry["exists"] = False
    elif change == "wrong_label":
        entry["label"] = "foreign-operation"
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
    assert h.reconcile_runtime(tmp_path, docker)["child_container_id"] == original_id
    replacement_id = "b" * 64
    docker.containers[replacement_id] = {
        "id": replacement_id,
        "name": docker.containers[original_id]["name"],
        "label": docker.containers[original_id]["label"],
        "role": "child",
        "exists": True,
        "running": False,
    }
    docker.calls.clear()

    with pytest.raises(h.RuntimeRecoveryRequired):
        h.reconcile_runtime(tmp_path, docker)
    assert not any(call[:2] == ("container", "rm") for call in docker.calls)


def test_scoped_recovery_reconciles_child_parent_and_private_sockets(tmp_path):
    h = _harness()
    docker = FakeDocker(tmp_path)

    # Fails closed when nothing to reconcile
    with pytest.raises(h.RuntimeRecoveryRequired):
        h.reconcile_runtime(tmp_path, docker)

    child_id = h._create_container(tmp_path, docker, role="child")
    parent_id = h._create_container(tmp_path, docker, role="parent")

    # Foreign container on same daemon must remain untouched
    foreign_id = "f" * 64
    docker.containers[foreign_id] = {
        "id": foreign_id,
        "name": "unrelated-foreign-container",
        "label": "foreign-op",
        "role": "foreign",
        "exists": True,
        "running": True,
    }

    # Provision a real private socket dir inside /tmp matching acp_proof_auth rules
    short_tmp = "/tmp"  # nosec B108
    sock_dir = Path(os.path.realpath(short_tmp)) / f"acpa-test-{secrets.token_hex(6)}"
    sock_dir.mkdir(mode=0o700)
    try:
        (sock_dir / "api").write_text("", encoding="ascii")
        (sock_dir / "owner").write_text("", encoding="ascii")
        (tmp_path / "sockets.json").write_text(
            json.dumps({"socket_dir": str(sock_dir), "sockets": ["api", "owner"]}),
            encoding="ascii",
        )
        res = h.reconcile_runtime(tmp_path, docker)
    finally:
        shutil.rmtree(sock_dir, ignore_errors=True)

    assert res == {
        "child_container_id": child_id,
        "parent_container_id": parent_id,
        "sockets_cleaned": True,
    }
    assert not sock_dir.exists()
    assert docker.containers[foreign_id]["exists"] is True
    assert sum(call[0] == "create" for call in docker.calls) == 2
    assert ("container", "rm", "--force", foreign_id) not in docker.calls

    # Tampered sockets.json fails closed with socket_cleanup_unverified
    (tmp_path / "sockets.json").write_text(
        json.dumps({"socket_dir": str(tmp_path / "evil"), "sockets": ["api", "owner"]}),
        encoding="ascii",
    )
    with pytest.raises(h.RuntimeRecoveryRequired, match="socket_cleanup_unverified"):
        h.reconcile_runtime(tmp_path, docker)


def test_worker_timeout_reconciles_without_relaunching_or_passing_the_gate(tmp_path, monkeypatch):
    h = _harness()
    evidence = tmp_path / "evidence.json"
    docker = FakeDocker(tmp_path / "evidence.json.work")
    monkeypatch.setattr(h, "_stage_assets", lambda _root: {"opencode": h.OPENCODE_PIN})
    monkeypatch.setattr(h, "_compute_candidate_metadata", lambda _pins: {"profile": "opencode"})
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
    monkeypatch.setattr(h, "_stage_assets", lambda _root: {"opencode": h.OPENCODE_PIN})
    monkeypatch.setattr(h, "_compute_candidate_metadata", lambda _pins: {"profile": "opencode"})
    monkeypatch.setattr(h.Docker, "from_environment", lambda _root: docker)

    def lose_worker(root):
        with pytest.raises(h.ProofBlocked):
            h._create_container(root, docker)
        next(iter(docker.containers.values()))["exists"] = False
        raise KeyboardInterrupt

    monkeypatch.setattr(h, "_run_worker_process", lose_worker)

    assert h.run_runtime_proof("opencode", evidence) == dict.fromkeys(REQUIRED_CHECKS, False)
    payload = json.loads(evidence.read_text())
    assert payload["reason"] == "runtime_recovery_required"
    assert payload["recovery_directory"] == "evidence.json.work"
    assert payload["observations"]["container_absent"] is False


def test_session_receipt_and_verify_session_ownership_fail_closed(tmp_path):
    h = _harness()
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.core.Jobs.migrations import ensure_jobs_tables

    jm = JobManager(ensure_jobs_tables(tmp_path / "jobs.db"), backend="sqlite", enforce_leases=True)
    job = jm.create_job(domain="acp_proof", queue="default", job_type="one_turn", payload={}, owner_user_id="1")
    acquired = jm.acquire_next_job(domain="acp_proof", queue="default", worker_id="proof-worker", lease_seconds=90)
    assert acquired is not None and acquired["id"] == job["id"]

    receipt = h.SessionReceipt(
        session_id="sess-1",
        job_id=int(acquired["id"]),
        job_uuid=str(acquired["uuid"]),
        owner_user_id=1,
        worker_id=str(acquired["worker_id"]),
        lease_id=str(acquired["lease_id"]),
        owner_id="op-1",
        generation=1,
        epoch=1,
    )
    receipt.save(tmp_path)
    cmd = OwnerCommand(
        owner_id="op-1",
        session_id="sess-1",
        generation=1,
        epoch=1,
        operation_id="op-cmd",
        method="lookup",
        params={},
        delegation="tok",
    )
    assert h.verify_session_ownership(tmp_path, jm, user_id=1, command=cmd, expected_receipt=receipt) is True

    # Wrong user / command mismatches
    assert h.verify_session_ownership(tmp_path, jm, user_id=2, command=cmd, expected_receipt=receipt) is False
    for field_name, bad_val in (
        ("owner_id", "other"),
        ("session_id", "other"),
        ("generation", 2),
        ("epoch", 2),
    ):
        bad_cmd = cmd.model_copy(update={field_name: bad_val})
        assert h.verify_session_ownership(tmp_path, jm, user_id=1, command=bad_cmd, expected_receipt=receipt) is False

    # DB lease / status / cancel mutations
    conn = jm._connect()
    try:
        conn.execute("UPDATE jobs SET lease_id = 'other-lease' WHERE id = ?", (job["id"],))
        conn.commit()
        assert h.verify_session_ownership(tmp_path, jm, user_id=1, command=cmd, expected_receipt=receipt) is False

        conn.execute(
            "UPDATE jobs SET lease_id = ?, cancel_requested_at = ? WHERE id = ?",
            (acquired["lease_id"], datetime.now(timezone.utc).isoformat(), job["id"]),
        )
        conn.commit()
        assert h.verify_session_ownership(tmp_path, jm, user_id=1, command=cmd, expected_receipt=receipt) is False

        conn.execute(
            "UPDATE jobs SET cancel_requested_at = NULL, leased_until = ? WHERE id = ?",
            ((datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat(), job["id"]),
        )
        conn.commit()
        assert h.verify_session_ownership(tmp_path, jm, user_id=1, command=cmd, expected_receipt=receipt) is False

        conn.execute(
            "UPDATE jobs SET leased_until = ?, status = 'completed' WHERE id = ?",
            ((datetime.now(timezone.utc) + timedelta(seconds=60)).isoformat(), job["id"]),
        )
        conn.commit()
        assert h.verify_session_ownership(tmp_path, jm, user_id=1, command=cmd, expected_receipt=receipt) is False
    finally:
        conn.close()


async def test_dispatch_rechecks_session_ownership_before_acp_command(tmp_path):
    h = _harness()
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.core.Jobs.migrations import ensure_jobs_tables

    jm = JobManager(ensure_jobs_tables(tmp_path / "jobs.db"), backend="sqlite", enforce_leases=True)
    jm.create_job(domain="acp_proof", queue="default", job_type="one_turn", payload={}, owner_user_id="1")
    acquired = jm.acquire_next_job(domain="acp_proof", queue="default", worker_id="proof-worker", lease_seconds=90)
    assert acquired is not None

    receipt = h.SessionReceipt(
        session_id="sess-dispatch",
        job_id=int(acquired["id"]),
        job_uuid=str(acquired["uuid"]),
        owner_user_id=1,
        worker_id=str(acquired["worker_id"]),
        lease_id=str(acquired["lease_id"]),
        owner_id="op-dispatch",
        generation=1,
        epoch=1,
    )
    receipt.save(tmp_path)

    acp_calls: list[str] = []

    class SpyClient:
        is_running = True

        async def call(self, method, *_args, **_kwargs):
            acp_calls.append(method)
            raise AssertionError("ACP call should not run after ownership loss")

        async def notify(self, method, *_args, **_kwargs):
            acp_calls.append(method)
            raise AssertionError("ACP notify should not run after ownership loss")

    recorder = h._TurnRecorder(session_id="sess-dispatch", epoch=1)
    owner_controls = {"owner_closed": False, "dispatch_count": 0, "prompt_dispatches": 0}
    current_owner, dispatch = h._make_child_owner_callbacks(
        tmp_path,
        jm,
        client=SpyClient(),
        session_receipt=receipt,
        recorder=recorder,
        turn3_held_event=asyncio.Event(),
        owner_controls=owner_controls,
    )
    cmd = OwnerCommand(
        owner_id="op-dispatch",
        session_id="sess-dispatch",
        generation=1,
        epoch=1,
        operation_id="op-1",
        method="prompt",
        params={"turn": "turn1"},
        delegation="tok",
    )
    assert await current_owner(1, cmd) is True

    # Simulate lease reassignment before dispatch runs
    conn = jm._connect()
    try:
        conn.execute("UPDATE jobs SET lease_id = 'stolen-lease' WHERE id = ?", (acquired["id"],))
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(LinkedACPError, match="^inaccessible_owner$"):
        await dispatch(cmd)
    assert acp_calls == []


@pytest.mark.parametrize(
    ("bad_abi", "expect_iso_false"),
    [(None, True), (3, True), (True, True), (4, False), (8, False)],
)
def test_evaluate_stage1_checks_requires_all_observations_and_abi_ge_4(bad_abi, expect_iso_false):
    h = _harness()
    checks = h.evaluate_stage1_checks(_complete_observations(), isolation_abi=bad_abi)
    assert set(checks) == REQUIRED_CHECKS
    if expect_iso_false:
        assert checks["process_io_isolation"] is False
        assert checks["egress_isolation"] is False
    else:
        assert all(checks.values())


def test_evaluate_stage1_checks_toggling_any_observation_flips_a_check():
    h = _harness()
    baseline = h.evaluate_stage1_checks(_complete_observations(), isolation_abi=8)
    assert all(baseline.values())

    for obs_key in h.OBSERVATIONS:
        mutated = _complete_observations()
        mutated[obs_key] = False
        result = h.evaluate_stage1_checks(mutated, isolation_abi=8)
        assert not all(result.values()), f"toggling {obs_key!r} left all checks True"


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

        def set_stderr_handler(self, _handler):
            pass

        def set_notification_handler(self, _handler):
            pass

        def set_request_handler(self, _handler):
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
                        "agentCapabilities": {"mcpCapabilities": {"http": False, "sse": False}},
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
        async with h._container_session(tmp_path, docker, observations, role="child", mode="child") as (
            client,
            session_id,
            _bridge_events,
        ):
            await client.call("session/prompt", {"sessionId": session_id})

    assert observations["runner_close_ack"] is False
    assert observations["container_absent"] is True


async def test_primary_failure_phase_preserved_when_reconciliation_also_fails(tmp_path, monkeypatch):
    h = _harness()
    docker = FakeDocker(tmp_path)
    docker.binary = Path("/trusted/docker")
    docker.args = []
    docker.keep_after_remove = True  # Secondary reconciliation failure!
    (tmp_path / "assets").mkdir()
    monkeypatch.setattr(h, "_validate_assets", lambda _assets: {})
    monkeypatch.setattr(h.Docker, "from_environment", lambda _root: docker)

    raw_error_marker = "sk-sensitive-provider-" + "fixture-99999"

    class Client:
        def __init__(self, **_kwargs):
            self.stderr_handler = None
            self.is_running = True

        def set_stderr_handler(self, handler):
            self.stderr_handler = handler

        def set_notification_handler(self, _handler):
            pass

        def set_request_handler(self, _handler):
            pass

        async def start(self):
            pass

        async def close(self):
            pass

        async def call(self, method, _params, **_kwargs):
            if method == "initialize":
                return SimpleNamespace(
                    result={
                        "protocolVersion": 1,
                        "agentInfo": {"name": "tldw-agent-runner", "version": "0.1.0"},
                        "agentCapabilities": {"mcpCapabilities": {"http": False, "sse": False}},
                    }
                )
            if method == "session/new":
                return SimpleNamespace(result={"sessionId": "sess-fail"})
            raise stdio_client.ACPResponseError(raw_error_marker, error={"message": raw_error_marker})

    monkeypatch.setattr(stdio_client, "ACPStdioClient", Client)

    async def failing_session(client, session_id):
        await client.call("session/prompt", {"sessionId": session_id})

    await h.run_proof_worker(tmp_path, on_session=failing_session)
    raw_report = (tmp_path / "worker-result.json").read_text(encoding="utf-8")
    assert raw_error_marker not in raw_report
    report = json.loads(raw_report)
    assert report["status"] == "blocked"
    assert report["reason"] == "runtime_recovery_required"
    assert report["failure_phase"] == "runner_prompt_failed"
    assert report["recovery_required"] is True


def test_run_runtime_proof_preserves_failure_phase_and_candidate_metadata(tmp_path, monkeypatch):
    h = _harness()
    source = tmp_path / "source"
    source.mkdir()
    runner_bin = source / "tldw-agent-acp"
    runner_bin.write_bytes(b"runner-bytes")
    runner_sha = hashlib.sha256(b"runner-bytes").hexdigest()

    docker_bin = tmp_path / "docker"
    docker_bin.write_text("#!/bin/sh\nexit 0\n", encoding="ascii")
    docker_bin.chmod(0o755)

    # macOS $TMPDIR exceeds AF_UNIX's 104-byte path limit; /tmp keeps socket path short.
    short_tmp = "/tmp"  # nosec B108
    with tempfile.TemporaryDirectory(prefix="acp-dsock2-", dir=short_tmp) as sock_dir:
        docker_sock = Path(sock_dir) / "docker.sock"
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.bind(str(docker_sock))
        finally:
            sock.close()

        monkeypatch.setenv(h.ASSETS_ENV, str(source))
        monkeypatch.setenv(h.DOCKER_ENV, str(docker_bin))
        monkeypatch.setenv(h.SOCKET_ENV, str(docker_sock))
        monkeypatch.setenv(h.RUNNER_PIN_ENV, runner_sha)

        def fake_worker(root):
            (root / "worker-result.json").write_text(
                json.dumps(
                    {
                        "status": "blocked",
                        "reason": "runtime_recovery_required",
                        "failure_phase": "runner_prompt_failed",
                        "recovery_required": True,
                        "isolation_abi": 8,
                        "observations": dict.fromkeys(h.OBSERVATIONS, False),
                    }
                ),
                encoding="ascii",
            )

        monkeypatch.setattr(h, "_run_worker_process", fake_worker)
        evidence_path = tmp_path / "evidence.json"
        checks = h.run_runtime_proof("opencode", evidence_path)

    assert checks == dict.fromkeys(REQUIRED_CHECKS, False)
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert evidence["status"] == "blocked"
    assert evidence["reason"] == "runtime_recovery_required"
    assert evidence["failure_phase"] == "runner_prompt_failed"
    assert evidence["recovery_required"] is True
    assert evidence["recovery_directory"] == "evidence.json.work"
    assert len(evidence["candidate"]["launch_fingerprint"]) == 64
    assert len(evidence["candidate"]["config_fingerprint"]) == 64
    assert evidence["candidate"]["backend"] == h.BACKEND
    assert evidence["candidate"]["image"] == h.PROOF_IMAGE


async def test_wrong_user_401_fails_owner_api_probe(tmp_path):
    h = _harness()

    class FakeAPI:
        api_pid = os.getpid() + 1
        owner_user_id = 1

        def issue_access(self, *, other_user: bool = False):
            return "alt-user-ctx" if other_user else "owner-ctx"

        async def request(self, method, *, operation_id, params=None, access_token=None, epoch=None):
            if access_token == "alt-user-ctx":  # nosec B105
                raise ProbeRequestError("authentication_required", 401)
            return {"session_id": "s1", "job_uuid": "j1", "bootstrap_consumed": False}

    with pytest.raises(h.ProofBlocked, match="^owner_api_probe_failed$"):
        await h._exercise_negative_api_probes(FakeAPI(), session_id="s1", job_uuid="j1")


async def test_ordered_turn_barrier_and_late_chunk_rejection():
    h = _harness()

    class Client:
        def __init__(self):
            self.handler = None
            self.is_running = True

        def set_notification_handler(self, handler):
            self.handler = handler

        async def call(self, method, params, *, on_response_received=None, **_kwargs):
            assert method == "session/prompt"
            chunks = ["repeat ", "repeat "]
            for idx, chunk in enumerate(chunks):
                if idx == 1 and params.get("_simulate_late"):
                    on_response_received()
                await self.handler(
                    SimpleNamespace(
                        method="session/update",
                        params={
                            "sessionId": "s1",
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": chunk},
                            },
                        },
                    )
                )
            if not params.get("_simulate_late"):
                on_response_received()
            return SimpleNamespace(result={"stopReason": "end_turn"})

    client = Client()
    recorder = h._TurnRecorder(session_id="s1")
    client.set_notification_handler(recorder.on_notification)

    res = await recorder.run_turn(
        client,
        prompt=[{"type": "text", "text": "go"}],
        expected_stop_reason="end_turn",
    )
    assert res.text == "repeat repeat "
    assert res.chunks == ["repeat ", "repeat "]
    assert recorder.late_event_detected is False

    # Outside active turn -> late_event_detected
    await client.handler(
        SimpleNamespace(
            method="session/update",
            params={
                "sessionId": "s1",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "stray"},
                },
            },
        )
    )
    assert recorder.late_event_detected is True


async def test_real_jobs_worker_consumes_once_without_promoting_fake_session(tmp_path, monkeypatch):
    h = _harness()
    docker = FakeDocker(tmp_path)
    (tmp_path / "assets").mkdir()
    monkeypatch.setattr(h, "_validate_assets", lambda _assets: {})
    monkeypatch.setattr(h.Docker, "from_environment", lambda _root: docker)
    entered = []

    @asynccontextmanager
    async def fake_session_cm(root, _docker, _observations, *, role="child", mode="child", **_kwargs):
        assert (root / "jobs.db").is_file()
        entered.append(role)
        yield None, "fake-session", None

    async def fake_session(_client, session_id):
        assert session_id == "fake-session"

    monkeypatch.setattr(h, "_container_session", fake_session_cm)
    await h.run_proof_worker(tmp_path, on_session=fake_session)
    assert json.loads((tmp_path / "worker-result.json").read_text())["observations"]["jobs_completed"] is True
    await h.run_proof_worker(tmp_path, on_session=fake_session)
    result = json.loads((tmp_path / "worker-result.json").read_text())
    assert entered == ["child"]
    assert result["reason"] == "runtime_recovery_required"
    assert result["observations"]["jobs_completed"] is False
    assert result["observations"]["authenticated_api_prompt"] is False


async def test_full_offline_live_proof_worker_passes_all_nine_checks(tmp_path, monkeypatch):
    h = _harness()
    b = _bridge()
    docker = FakeDocker(tmp_path)
    docker.binary = Path("/trusted/docker")
    (tmp_path / "assets").mkdir()
    monkeypatch.setattr(h, "_validate_assets", lambda _assets: {})
    monkeypatch.setattr(h.Docker, "from_environment", lambda _root: docker)

    bootstrap_seen_flags: list[bool] = []
    turn_dispatches: list[str] = []

    class FakeACPClient:
        def __init__(self, *, command, args, cwd, rpc_timeout_sec=25):
            cid = args[-1]
            self.cid = cid
            self.role = str(docker.containers[cid]["role"])
            self.token = str(docker.containers[cid]["bridge_token"])
            self.stderr_handler = None
            self.notif_handler = None
            self.req_handler = None
            self.is_running = False
            self.turn3_cancelled = False

        def set_stderr_handler(self, handler):
            self.stderr_handler = handler

        def set_notification_handler(self, handler):
            self.notif_handler = handler

        def set_request_handler(self, handler):
            self.req_handler = handler

        def _emit(self, payload: dict[str, object]) -> None:
            if self.stderr_handler is not None:
                self.stderr_handler(_bridge_line(self.token, payload))

        async def start(self):
            self.is_running = True
            docker.containers[self.cid]["running"] = True

        async def close(self):
            self.is_running = False
            docker.containers[self.cid]["running"] = False

        async def notify(self, method: str, params: dict[str, object]):
            if method == "session/cancel":
                self.turn3_cancelled = True

        async def call(self, method: str, params: dict[str, object], *, on_response_received=None, **_kwargs):
            if method == "initialize":
                return SimpleNamespace(
                    result={
                        "protocolVersion": 1,
                        "agentInfo": {"name": "tldw-agent-runner", "version": "0.1.0"},
                        "agentCapabilities": {"mcpCapabilities": {"http": False, "sse": False}},
                    }
                )
            if method == "session/new":
                if params.get("mcpServers"):
                    raise stdio_client.ACPResponseError("mcpServers rejected", code=-32602)
                if "promptOnly" in params:
                    raise stdio_client.ACPResponseError("promptOnly rejected", code=-32602)
                self._emit({"event": "isolation", "evidence": _valid_isolation_evidence(8)})
                return SimpleNamespace(result={"sessionId": f"{self.role}-sess-1"})
            if method == "session/close":
                return SimpleNamespace(result=None)
            if method == "session/prompt":
                blocks = [blk["text"] for blk in params["prompt"]]
                full = "\n".join(blocks)
                if self.role == "parent":
                    if b.PARENT_TURN1_PROMPT in full:
                        for c in b.PARENT_TURN1_CHUNKS:
                            await self._send_chunk("parent-sess-1", c)
                        on_response_received()
                        self._emit({"event": "parent_turn", "turn": 1, "tools_offered": False, "child_leakage": False})
                        return SimpleNamespace(result={"stopReason": "end_turn"})
                    if b.PARENT_TURN2_PROMPT in full:
                        for c in b.PARENT_TURN2_CHUNKS:
                            await self._send_chunk("parent-sess-1", c)
                        on_response_received()
                        self._emit(
                            {
                                "event": "parent_turn",
                                "turn": 2,
                                "tools_offered": False,
                                "child_leakage": False,
                                "retained_turn1": True,
                            }
                        )
                        return SimpleNamespace(result={"stopReason": "end_turn"})
                else:
                    if b.CHILD_TURN1_PROMPT in full:
                        bootstrap_seen_flags.append(b.CHILD_BOOTSTRAP_TEXT in full)
                        turn_dispatches.append("turn1")
                        for c in b.CHILD_TURN1_CHUNKS:
                            await self._send_chunk("child-sess-1", c)
                        on_response_received()
                        self._emit(
                            {
                                "event": "provider_turn",
                                "turn": 1,
                                "tools_offered": False,
                                "bootstrap_present": True,
                                "canary_leaked": False,
                            }
                        )
                        return SimpleNamespace(result={"stopReason": "end_turn"})
                    if b.CHILD_TURN2_PROMPT in full:
                        bootstrap_seen_flags.append(b.CHILD_BOOTSTRAP_TEXT in full)
                        turn_dispatches.append("turn2")
                        for c in b.CHILD_TURN2_CHUNKS:
                            await self._send_chunk("child-sess-1", c)
                        on_response_received()
                        self._emit(
                            {
                                "event": "provider_turn",
                                "turn": 2,
                                "tools_offered": False,
                                "bootstrap_not_duplicated": True,
                                "retained_turn1_history": True,
                                "canary_leaked": False,
                            }
                        )
                        return SimpleNamespace(result={"stopReason": "end_turn"})
                    if b.CHILD_TURN3_PROMPT in full:
                        turn_dispatches.append("turn3")
                        await self._send_chunk("child-sess-1", b.CHILD_TURN3_HELD_CHUNK)
                        self._emit({"event": "provider_turn3_held", "tools_offered": False, "canary_leaked": False})
                        for _ in range(100):
                            if self.turn3_cancelled:
                                break
                            await asyncio.sleep(0.01)
                        assert self.turn3_cancelled
                        on_response_received()
                        self._emit({"event": "provider_turn3_settled", "tail_blocked": True})
                        return SimpleNamespace(result={"stopReason": "cancelled"})
            pytest.fail(f"Unexpected ACP call {method} ({params})")

        async def _send_chunk(self, session_id: str, text: str) -> None:
            await self.notif_handler(
                SimpleNamespace(
                    method="session/update",
                    params={
                        "sessionId": session_id,
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": text},
                        },
                    },
                )
            )

    monkeypatch.setattr(stdio_client, "ACPStdioClient", FakeACPClient)

    @asynccontextmanager
    async def fake_api_probe(
        root,
        session_id,
        *,
        dispatch,
        current_owner,
        owner_id="proof-worker",
        generation=1,
        epoch=1,
        deadline=None,
        socket_receipt_path=None,
    ):
        from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import _cleanup_socket_dir

        assert socket_receipt_path == root / "sockets.json"
        assert deadline is not None
        short_tmp = "/tmp"  # nosec B108
        sock_dir = Path(os.path.realpath(short_tmp)) / f"acpa-test-{secrets.token_hex(6)}"
        sock_dir.mkdir(mode=0o700)
        (sock_dir / "api").write_text("", encoding="ascii")
        (sock_dir / "owner").write_text("", encoding="ascii")
        socket_receipt_path.write_text(
            json.dumps({"socket_dir": str(sock_dir), "sockets": ["api", "owner"]}),
            encoding="ascii",
        )
        revoked: set[str] = set()
        locked_state = False
        active_state = True
        owner_closed = False

        class FakeAPI:
            api_pid = os.getpid() + 42
            owner_user_id = 1

            def issue_access(self, *, other_user: bool = False):
                return f"{'other' if other_user else 'owner'}-{secrets.token_hex(4)}"

            async def revoke_access(self, tok: str):
                revoked.add(tok)

            async def set_security_lock(self, *, locked: bool):
                nonlocal locked_state
                locked_state = locked

            async def set_user_active(self, *, active: bool):
                nonlocal active_state
                active_state = active

            async def close_owner(self):
                nonlocal owner_closed
                owner_closed = True

            async def request(self, method, *, operation_id, params=None, access_token=None, epoch=1):
                if access_token and access_token.startswith("other"):
                    raise ProbeRequestError("inaccessible_owner", 403)
                if access_token in revoked:
                    raise ProbeRequestError("authentication_required", 401)
                if locked_state:
                    raise ProbeRequestError("account_locked", 423)
                if not active_state or owner_closed:
                    raise ProbeRequestError("inaccessible_owner", 403)
                if method == "create":
                    raise ProbeRequestError("unsupported_owner_command", 400)
                if epoch != 1:
                    raise ProbeRequestError("stale_owner_epoch", 409)
                cmd = OwnerCommand(
                    owner_id=owner_id,
                    session_id=session_id,
                    generation=generation,
                    epoch=epoch,
                    operation_id=operation_id,
                    method=method,
                    params=params or {},
                    delegation="signed",
                )
                if not await current_owner(1, cmd):
                    raise ProbeRequestError("inaccessible_owner", 403)
                try:
                    return await dispatch(cmd)
                except LinkedACPError as exc:
                    raise ProbeRequestError(exc.code, 503 if exc.code == "runtime_unavailable" else 403) from None

        try:
            yield FakeAPI()
        finally:
            _cleanup_socket_dir(sock_dir)

    monkeypatch.setattr("tldw_Server_API.tests.Chat_Macros.acp_proof_auth.api_probe", fake_api_probe)

    await h.run_proof_worker(tmp_path)
    result = json.loads((tmp_path / "worker-result.json").read_text())
    assert result["status"] == "passed", result
    assert result["reason"] == "stage1_verified"
    assert result["failure_phase"] is None
    assert result["recovery_required"] is False
    assert result["checks"] == dict.fromkeys(sorted(REQUIRED_CHECKS), True)
    assert bootstrap_seen_flags == [True, False]
    assert turn_dispatches == ["turn1", "turn2", "turn3"]


async def test_protocol_phase_and_container_session_do_not_mask_recovery_or_child_errors(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Agent_Client_Protocol import stdio_client

    h = _harness()
    with pytest.raises(h.RuntimeRecoveryRequired, match="^socket_cleanup_unverified$"):
        with h._protocol_phase("runner_prompt_failed"):
            raise h.RuntimeRecoveryRequired("socket_cleanup_unverified")

    docker = FakeDocker(tmp_path)
    docker.binary = Path("/trusted/docker")
    docker.args = []
    (tmp_path / "assets").mkdir()
    monkeypatch.setattr(h, "_validate_assets", lambda _assets: {})

    class Client:
        def __init__(self, **_kwargs):
            self.is_running = True

        def set_stderr_handler(self, _handler):
            pass

        async def start(self):
            pass

        async def close(self):
            pass

        async def call(self, method, _params, **_kwargs):
            if method == "initialize":
                return SimpleNamespace(
                    result={
                        "protocolVersion": 1,
                        "agentInfo": {"name": "tldw-agent-runner", "version": "0.1.0"},
                        "agentCapabilities": {"mcpCapabilities": {"http": False, "sse": False}},
                    }
                )
            if method == "session/new":
                return SimpleNamespace(result={"sessionId": "sess-mask"})
            return SimpleNamespace(result={})

    monkeypatch.setattr(stdio_client, "ACPStdioClient", Client)
    state = h._ProofRunState()
    with pytest.raises(h.RuntimeRecoveryRequired, match="^socket_cleanup_unverified$"):
        async with h._container_session(tmp_path, docker, state.observations, role="parent", state=state):
            raise h.RuntimeRecoveryRequired("socket_cleanup_unverified")
    assert state.failure_phase is None
    assert state.recovery_required is True

    child_err_state = h._ProofRunState()
    (tmp_path / "parent-runtime.json").unlink()
    (tmp_path / "parent-container-id").unlink()
    with pytest.raises(h.ProofBlocked, match="^proof_job_mismatch$"):
        async with h._container_session(
            tmp_path, docker, child_err_state.observations, role="parent", state=child_err_state
        ):
            raise h.ProofBlocked("proof_job_mismatch")
    assert child_err_state.failure_phase == "proof_job_mismatch"
    assert child_err_state.recovery_required is False


def test_consume_runner_stderr_handles_deep_json_recursion_without_crashing():
    b = _bridge()
    canary = "d" * 64
    deep_json = ('{"a":' * 2500) + "1" + ("}" * 2500)
    raw = (f"{acp_proof_isolation.EVIDENCE_PREFIX}{canary} {deep_json}\nunstructured runner log line\n").encode()
    emitted: list[dict[str, object]] = []
    b._consume_runner_stderr(
        io.BytesIO(raw),
        canary,
        acp_proof_isolation.parse_isolation_evidence,
        emitted.append,
    )
    assert emitted == [{"event": "isolation_error"}]


def _install_minimal_parent_child_doubles(
    root: Path,
    monkeypatch,
    *,
    fail_wrong_user_with_401: bool = False,
):
    from tldw_Server_API.tests.Chat_Macros.acp_proof_auth import _cleanup_socket_dir

    h = _harness()
    b = _bridge()
    docker = FakeDocker(root)
    docker.binary = Path("/trusted/docker")
    (root / "assets").mkdir(exist_ok=True)
    monkeypatch.setattr(h, "_validate_assets", lambda _assets: {})
    monkeypatch.setattr(h.Docker, "from_environment", lambda _root: docker)

    class MiniClient:
        def __init__(self, *, command, args, cwd, rpc_timeout_sec=25):
            cid = args[-1]
            self.cid = cid
            self.role = str(docker.containers[cid]["role"])
            self.token = str(docker.containers[cid]["bridge_token"])
            self.stderr_handler = None
            self.notif_handler = None
            self.is_running = False

        def set_stderr_handler(self, handler):
            self.stderr_handler = handler

        def set_notification_handler(self, handler):
            self.notif_handler = handler

        def set_request_handler(self, _handler):
            pass

        def _emit(self, payload: dict[str, object]) -> None:
            if self.stderr_handler is not None:
                self.stderr_handler(_bridge_line(self.token, payload))

        async def start(self):
            self.is_running = True
            docker.containers[self.cid]["running"] = True

        async def close(self):
            self.is_running = False
            docker.containers[self.cid]["running"] = False

        async def call(self, method: str, params: dict[str, object], *, on_response_received=None, **_kwargs):
            if method == "initialize":
                return SimpleNamespace(
                    result={
                        "protocolVersion": 1,
                        "agentInfo": {"name": "tldw-agent-runner", "version": "0.1.0"},
                        "agentCapabilities": {"mcpCapabilities": {"http": False, "sse": False}},
                    }
                )
            if method == "session/new":
                if params.get("mcpServers") or "promptOnly" in params:
                    raise stdio_client.ACPResponseError("rejected", code=-32602)
                self._emit({"event": "isolation", "evidence": _valid_isolation_evidence(8)})
                return SimpleNamespace(result={"sessionId": f"{self.role}-sess"})
            if method == "session/close":
                return SimpleNamespace(result=None)
            if method == "session/prompt" and self.role == "parent":
                for c in b.PARENT_TURN1_CHUNKS:
                    await self.notif_handler(
                        SimpleNamespace(
                            method="session/update",
                            params={
                                "sessionId": "parent-sess",
                                "update": {
                                    "sessionUpdate": "agent_message_chunk",
                                    "content": {"type": "text", "text": c},
                                },
                            },
                        )
                    )
                on_response_received()
                self._emit({"event": "parent_turn", "turn": 1, "tools_offered": False, "child_leakage": False})
                return SimpleNamespace(result={"stopReason": "end_turn"})
            return SimpleNamespace(result={})

    monkeypatch.setattr(stdio_client, "ACPStdioClient", MiniClient)

    @asynccontextmanager
    async def real_socket_fake_api_probe(
        probe_root,
        session_id,
        *,
        dispatch,
        current_owner,
        owner_id="proof-worker",
        generation=1,
        epoch=1,
        deadline=None,
        socket_receipt_path=None,
    ):
        assert socket_receipt_path is not None
        # Mirror Scope B: acpa-* dir under realpath("/tmp") deleted on __aexit__, sockets.json stays.
        short_tmp = "/tmp"  # nosec B108
        sock_dir = Path(os.path.realpath(short_tmp)) / f"acpa-test-{secrets.token_hex(6)}"
        sock_dir.mkdir(mode=0o700)
        (sock_dir / "api").write_text("", encoding="ascii")
        (sock_dir / "owner").write_text("", encoding="ascii")
        socket_receipt_path.write_text(
            json.dumps({"socket_dir": str(sock_dir), "sockets": ["api", "owner"]}),
            encoding="ascii",
        )

        class ProbeAPI:
            api_pid = os.getpid() + 7
            owner_user_id = 1

            def issue_access(self, *, other_user: bool = False):
                return "alt-user-ctx" if other_user else "owner-ctx"

            async def request(self, method, *, operation_id, params=None, access_token=None, epoch=1):
                if access_token == "alt-user-ctx" and fail_wrong_user_with_401:  # nosec B105
                    raise ProbeRequestError("authentication_required", 401)
                cmd = OwnerCommand(
                    owner_id=owner_id,
                    session_id=session_id,
                    generation=generation,
                    epoch=epoch,
                    operation_id=operation_id,
                    method=method,
                    params=params or {},
                    delegation="signed",
                )
                if not await current_owner(1, cmd):
                    raise ProbeRequestError("inaccessible_owner", 403)
                return await dispatch(cmd)

        try:
            yield ProbeAPI()
        finally:
            _cleanup_socket_dir(sock_dir)

    monkeypatch.setattr("tldw_Server_API.tests.Chat_Macros.acp_proof_auth.api_probe", real_socket_fake_api_probe)
    return docker


def test_child_probe_failure_still_cleans_and_verifies_sockets_preserving_primary_phase(tmp_path, monkeypatch):
    h = _harness()
    source = tmp_path / "source"
    source.mkdir()
    (source / "tldw-agent-acp").write_bytes(b"runner-bytes")
    runner_sha = hashlib.sha256(b"runner-bytes").hexdigest()
    docker_bin = tmp_path / "docker"
    docker_bin.write_text("#!/bin/sh\nexit 0\n", encoding="ascii")
    docker_bin.chmod(0o755)

    # macOS $TMPDIR exceeds AF_UNIX's 104-byte path limit; /tmp keeps socket path short.
    short_tmp = "/tmp"  # nosec B108
    with tempfile.TemporaryDirectory(prefix="acp-dsock3-", dir=short_tmp) as sock_dir:
        docker_sock = Path(sock_dir) / "docker.sock"
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.bind(str(docker_sock))
        finally:
            sock.close()

        monkeypatch.setenv(h.ASSETS_ENV, str(source))
        monkeypatch.setenv(h.DOCKER_ENV, str(docker_bin))
        monkeypatch.setenv(h.SOCKET_ENV, str(docker_sock))
        monkeypatch.setenv(h.RUNNER_PIN_ENV, runner_sha)

        def fake_worker(root: Path) -> None:
            _install_minimal_parent_child_doubles(root, monkeypatch, fail_wrong_user_with_401=True)
            asyncio.run(h.run_proof_worker(root))

        monkeypatch.setattr(h, "_run_worker_process", fake_worker)
        evidence_path = tmp_path / "evidence.json"
        checks = h.run_runtime_proof("opencode", evidence_path)

    assert checks == dict.fromkeys(REQUIRED_CHECKS, False)
    worker_result = json.loads((tmp_path / "evidence.json.work" / "worker-result.json").read_text(encoding="utf-8"))
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    for payload in (worker_result, evidence):
        assert payload["status"] == "blocked"
        assert payload["observations"]["sockets_absent"] is True
        assert payload["recovery_required"] is False
        assert payload["failure_phase"] == "owner_api_probe_failed"
        assert payload["reason"] == "owner_api_probe_failed"


@pytest.mark.parametrize("use_custom_session", [False, True])
async def test_job_mismatch_records_sanitized_failure_without_raw_error(
    tmp_path, monkeypatch, use_custom_session: bool
):
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    h = _harness()
    _install_minimal_parent_child_doubles(tmp_path, monkeypatch)

    orig_create = JobManager.create_job

    def mismatched_create(self, *args, **kwargs):
        created = orig_create(self, *args, **kwargs)
        return {**created, "uuid": "mismatched-job-uuid"}

    monkeypatch.setattr(JobManager, "create_job", mismatched_create)

    probe = (lambda _c, _s: asyncio.sleep(0)) if use_custom_session else None
    await h.run_proof_worker(tmp_path, on_session=probe)

    worker_result = json.loads((tmp_path / "worker-result.json").read_text(encoding="utf-8"))
    assert worker_result["status"] == "blocked"
    assert worker_result["reason"] == "proof_job_mismatch"
    assert worker_result["failure_phase"] == "proof_job_mismatch"
    assert worker_result["recovery_required"] is False
    assert worker_result["observations"]["jobs_completed"] is False

    with sqlite3.connect(tmp_path / "jobs.db") as conn:
        row = conn.execute("SELECT status, error_message FROM jobs LIMIT 1").fetchone()
    assert row == ("failed", "proof_job_mismatch")


@pytest.mark.parametrize(
    ("exc_factory", "expected_phase"),
    [
        ("proof_liveness", "parent_liveness_failed"),
        ("raw_runtime", "runtime_probe_failed"),
    ],
)
async def test_parent_post_check_failure_sanitizes_jobs_db_and_preserves_phase(
    tmp_path, monkeypatch, exc_factory: str, expected_phase: str
):
    h = _harness()
    _install_minimal_parent_child_doubles(tmp_path, monkeypatch)

    async def fake_child_ok(_root, _docker, _jm, _acq, _state):
        return None

    secret_marker = "secret parent context " + "sk-hidden-99999"

    async def failing_parent_post(*_args, **_kwargs):
        if exc_factory == "proof_liveness":
            raise h.ProofBlocked("parent_liveness_failed")
        raise RuntimeError(secret_marker)

    monkeypatch.setattr(h, "_run_child_live_proof", fake_child_ok)
    monkeypatch.setattr(h, "_run_parent_post_check", failing_parent_post)

    await h.run_proof_worker(tmp_path)

    raw_report = (tmp_path / "worker-result.json").read_text(encoding="utf-8")
    assert secret_marker not in raw_report
    assert "sk-hidden-99999" not in raw_report
    worker_result = json.loads(raw_report)
    assert worker_result["status"] == "blocked"
    assert worker_result["reason"] == expected_phase
    assert worker_result["failure_phase"] == expected_phase
    assert worker_result["recovery_required"] is False
    assert worker_result["observations"]["jobs_completed"] is False

    raw_db = (tmp_path / "jobs.db").read_bytes()
    assert secret_marker.encode("utf-8") not in raw_db
    assert b"sk-hidden-99999" not in raw_db
    with sqlite3.connect(tmp_path / "jobs.db") as conn:
        row = conn.execute("SELECT status, error_message FROM jobs LIMIT 1").fetchone()
    assert row == ("failed", expected_phase)


def test_docker_run_uses_pinned_timeout_and_cli_hints_without_leaking_host_env(tmp_path, monkeypatch):
    h = _harness()
    assert h.DOCKER_COMMAND_TIMEOUT_SECONDS == 45.0
    assert h.WORKER_RUN_TIMEOUT_SECONDS == 180.0
    assert h.WORKER_PROCESS_TIMEOUT_SECONDS == 210.0
    assert h.WORKER_LEASE_SECONDS == 120

    monkeypatch.setenv("HOST_DOCKER_ENV_SHOULD_DROP", "leaked")
    monkeypatch.setenv("DOCKER_CONTEXT", "leaked-context")
    monkeypatch.setenv("DOCKER_CLI_HINTS", "true")

    captured: dict[str, object] = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured.update(kwargs)
        return SimpleNamespace(stdout=b"ok\n")

    monkeypatch.setattr(h.subprocess, "run", fake_run)
    docker = h.Docker(tmp_path, Path("/trusted/docker"), tmp_path / "docker.sock")
    assert docker.run("image", "inspect", "img") == "ok"
    assert captured["timeout"] == h.DOCKER_COMMAND_TIMEOUT_SECONDS
    assert captured["env"] == {
        "PATH": h.os.defpath,
        "HOME": str(tmp_path),
        "DOCKER_CLI_HINTS": "false",
    }
    assert "HOST_DOCKER_ENV_SHOULD_DROP" not in captured["env"]
    assert "DOCKER_CONTEXT" not in captured["env"]


def test_bridge_runner_timeout_exceeds_worker_run_timeout():
    h = _harness()
    b = _bridge()
    default_timeout = inspect.signature(b.run_bridge).parameters["runner_timeout"].default
    assert default_timeout > h.WORKER_RUN_TIMEOUT_SECONDS
    assert default_timeout < h.WORKER_PROCESS_TIMEOUT_SECONDS


async def test_worker_timeout_error_records_worker_timeout_reason(tmp_path, monkeypatch):
    h = _harness()
    _install_minimal_parent_child_doubles(tmp_path, monkeypatch)

    async def slow_child(_root, _docker, _jm, _acq, _state):
        await asyncio.sleep(1.0)

    monkeypatch.setattr(h, "WORKER_RUN_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(h, "_run_child_live_proof", slow_child)

    await h.run_proof_worker(tmp_path)

    worker_result = json.loads((tmp_path / "worker-result.json").read_text(encoding="utf-8"))
    assert worker_result["status"] == "blocked"
    assert worker_result["reason"] == "worker_timeout"
    assert worker_result["failure_phase"] is None
    assert worker_result["recovery_required"] is False
    assert worker_result["observations"]["jobs_completed"] is False
