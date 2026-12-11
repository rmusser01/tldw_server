"""Persistent reattachable PTY terminal manager with strict User-CLI vs Agent-Shell authority (W05-W06)."""
from __future__ import annotations

import asyncio
import os
import select
import signal
import struct
import subprocess  # nosec B404 - interactive local PTY shell explicitly requested by authenticated owner
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import fcntl
    import pty
    import termios
except ImportError:
    fcntl = pty = termios = None  # type: ignore[assignment]

VALID_AUTHORITY_LANES = frozenset({"user_cli", "agent_shell"})
MAX_SCROLLBACK_CHUNKS = 2000
DEFAULT_MAX_PTY_PER_USER = 8
DEFAULT_MAX_PTY_GLOBAL = 32
HOST_PTY_UNAVAILABLE = "Workspace host PTY terminals are not supported on this platform."


def host_pty_supported() -> bool:
    """Return whether the host provides the existing POSIX terminal backend."""
    return pty is not None


class PTYQuotaExceededError(RuntimeError):
    """Raised when per-user or global workspace PTY session quotas are exceeded."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _read_positive_int_env(name: str, default: int) -> int:
    raw = str(os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
        return max(1, parsed)
    except ValueError:
        return default


@dataclass
class PTYChunk:
    seq: int
    data: str
    timestamp: float = field(default_factory=time.time)


@dataclass
class ManagedPTYSession:
    terminal_id: str
    user_id: int
    workspace_id: str
    cwd: str
    authority_lane: str  # "user_cli" | "agent_shell"
    master_fd: int
    process: subprocess.Popen[bytes]
    cols: int = 120
    rows: int = 32
    created_at: float = field(default_factory=time.time)
    exited: bool = False
    exit_code: int | None = None
    seq: int = 0
    scrollback: deque[PTYChunk] = field(default_factory=lambda: deque(maxlen=MAX_SCROLLBACK_CHUNKS))
    subscribers: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    fd_lock: threading.Lock = field(default_factory=threading.Lock)
    fd_closed: bool = False
    closing_event: threading.Event = field(default_factory=threading.Event)
    reader_thread: threading.Thread | None = None

    def to_metadata(self) -> dict[str, Any]:
        return {
            "terminal_id": self.terminal_id,
            "workspace_id": self.workspace_id,
            "cwd": self.cwd,
            "authority_lane": self.authority_lane,
            "cols": self.cols,
            "rows": self.rows,
            "running": not self.exited,
            "exit_code": self.exit_code,
            "last_seq": self.seq,
            "created_at": self.created_at,
        }


class PTYSessionManager:
    """Owns persistent interactive PTY sessions across view/WebSocket disconnects."""

    def __init__(
        self,
        *,
        max_sessions_per_user: int | None = None,
        max_total_sessions: int | None = None,
    ) -> None:
        self._sessions: dict[str, ManagedPTYSession] = {}
        self._lock = threading.Lock()
        self._max_sessions_per_user = max_sessions_per_user
        self._max_total_sessions = max_total_sessions

    def _effective_limits(self) -> tuple[int, int]:
        per_user = (
            max(1, int(self._max_sessions_per_user))
            if self._max_sessions_per_user is not None
            else _read_positive_int_env("WORKSPACE_PTY_MAX_PER_USER", DEFAULT_MAX_PTY_PER_USER)
        )
        global_max = (
            max(1, int(self._max_total_sessions))
            if self._max_total_sessions is not None
            else _read_positive_int_env("WORKSPACE_PTY_MAX_TOTAL", DEFAULT_MAX_PTY_GLOBAL)
        )
        return per_user, global_max

    def _enforce_quotas_locked(self, user_id: int) -> None:
        per_user_limit, global_limit = self._effective_limits()
        active_sessions = [s for s in self._sessions.values() if not s.exited and not s.fd_closed]
        if len(active_sessions) >= global_limit:
            raise PTYQuotaExceededError(
                "pty_global_quota_exceeded",
                f"Global active workspace PTY limit ({global_limit}) reached.",
            )
        user_active = sum(1 for s in active_sessions if s.user_id == int(user_id))
        if user_active >= per_user_limit:
            raise PTYQuotaExceededError(
                "pty_user_quota_exceeded",
                f"Per-user active workspace PTY limit ({per_user_limit}) reached.",
            )

    def create_terminal(
        self,
        *,
        user_id: int,
        workspace_id: str,
        cwd: str | Path,
        authority_lane: str = "user_cli",
        cols: int = 120,
        rows: int = 32,
        shell: str | None = None,
    ) -> dict[str, Any]:
        if pty is None:
            raise NotImplementedError(HOST_PTY_UNAVAILABLE)
        lane = str(authority_lane or "user_cli").strip().lower()
        if lane not in VALID_AUTHORITY_LANES:
            raise ValueError("authority_lane must be 'user_cli' or 'agent_shell'")
        resolved_cwd = Path(cwd).resolve(strict=True)
        if not resolved_cwd.is_dir():
            raise ValueError("cwd must be an existing directory")

        with self._lock:
            self._enforce_quotas_locked(int(user_id))

        shell_bin = shell or os.environ.get("SHELL") or "/bin/sh"
        if not Path(shell_bin).exists():
            shell_bin = "/bin/sh"

        master_fd, slave_fd = pty.openpty()
        self._apply_winsize(master_fd, cols=cols, rows=rows)
        # Allowlist minimal non-secret terminal environment variables so server
        # credentials (API keys, DB URLs, JWT secrets) never leak into user shells.
        safe_env_keys = (
            "PATH",
            "HOME",
            "LANG",
            "LC_ALL",
            "LC_CTYPE",
            "TERM",
            "USER",
            "LOGNAME",
            "TMPDIR",
            "COLORTERM",
        )
        env = {k: os.environ[k] for k in safe_env_keys if k in os.environ}
        env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
        env.setdefault("TERM", "xterm-256color")
        env["SHELL"] = shell_bin

        try:
            proc = subprocess.Popen(  # nosec B603 - explicit shell binary list, no shell=True
                [shell_bin],
                cwd=str(resolved_cwd),
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                env=env,
                start_new_session=True,
                close_fds=True,
            )
        except Exception:
            os.close(master_fd)
            os.close(slave_fd)
            raise
        os.close(slave_fd)

        term_id = f"pty_{uuid.uuid4().hex[:14]}"
        session = ManagedPTYSession(
            terminal_id=term_id,
            user_id=int(user_id),
            workspace_id=str(workspace_id),
            cwd=str(resolved_cwd),
            authority_lane=lane,
            master_fd=master_fd,
            process=proc,
            cols=max(20, int(cols)),
            rows=max(5, int(rows)),
        )
        reader = threading.Thread(target=self._read_loop, args=(session,), daemon=True)
        session.reader_thread = reader
        try:
            with self._lock:
                self._enforce_quotas_locked(int(user_id))
                self._sessions[term_id] = session
        except Exception:
            try:
                if proc.poll() is None:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    proc.wait(timeout=1.0)
            except Exception:
                pass
            try:
                os.close(master_fd)
            except OSError:
                pass
            raise
        reader.start()
        return session.to_metadata()

    @staticmethod
    def _apply_winsize(fd: int, *, cols: int, rows: int) -> None:
        if fcntl is None or termios is None:
            raise NotImplementedError(HOST_PTY_UNAVAILABLE)
        packed = struct.pack("HHHH", max(5, int(rows)), max(20, int(cols)), 0, 0)
        try:
            fcntl.ioctl(fd, termios.TIOCSWINSZ, packed)
        except OSError:
            pass

    def _read_loop(self, session: ManagedPTYSession) -> None:
        try:
            while not session.closing_event.is_set():
                with session.fd_lock:
                    if session.fd_closed:
                        break
                    fd = session.master_fd
                try:
                    readable, _, _ = select.select([fd], [], [], 0.15)
                except (OSError, ValueError):
                    break
                if not readable:
                    if session.process.poll() is not None:
                        # Process exited; check one final non-blocking read below if readable.
                        try:
                            readable, _, _ = select.select([fd], [], [], 0.0)
                        except (OSError, ValueError):
                            break
                        if not readable:
                            break
                    else:
                        continue
                with session.fd_lock:
                    if session.fd_closed:
                        break
                    try:
                        raw = os.read(session.master_fd, 4096)
                    except OSError:
                        break
                if not raw:
                    break
                text = raw.decode("utf-8", errors="replace")
                with session.lock:
                    session.seq += 1
                    chunk = PTYChunk(seq=session.seq, data=text)
                    session.scrollback.append(chunk)
                    frame = {
                        "type": "output",
                        "terminal_id": session.terminal_id,
                        "seq": chunk.seq,
                        "data": chunk.data,
                    }
                    subs = list(session.subscribers.values())
                for loop, q in subs:
                    loop.call_soon_threadsafe(self._safe_put, q, frame)
        finally:
            code = session.process.poll()
            if code is None:
                try:
                    code = session.process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    code = None
            with session.lock:
                session.exited = True
                session.exit_code = code
                exit_frame = {
                    "type": "exited",
                    "terminal_id": session.terminal_id,
                    "exit_code": code,
                    "seq": session.seq,
                }
                subs = list(session.subscribers.values())
            for loop, q in subs:
                loop.call_soon_threadsafe(self._safe_put, q, exit_frame)

    @staticmethod
    def _safe_put(q: asyncio.Queue[dict[str, Any]], item: dict[str, Any]) -> None:
        try:
            q.put_nowait(item)
        except asyncio.QueueFull:
            pass

    def _require_owned(
        self,
        terminal_id: str,
        user_id: int,
        *,
        workspace_id: str | None = None,
    ) -> ManagedPTYSession:
        with self._lock:
            sess = self._sessions.get(str(terminal_id))
        if sess is None or sess.user_id != int(user_id):
            raise KeyError(f"Terminal '{terminal_id}' not found")
        if workspace_id is not None and sess.workspace_id != str(workspace_id):
            raise KeyError(f"Terminal '{terminal_id}' not found")
        return sess

    def list_terminals(self, *, user_id: int, workspace_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            sessions = list(self._sessions.values())
        return [
            s.to_metadata()
            for s in sessions
            if s.user_id == int(user_id) and (workspace_id is None or s.workspace_id == workspace_id)
        ]

    def subscribe(
        self,
        *,
        terminal_id: str,
        user_id: int,
        workspace_id: str | None = None,
        from_seq: int = 0,
    ) -> tuple[str, asyncio.Queue[dict[str, Any]], dict[str, Any]]:
        """Attach an observer with scrollback replay from from_seq without affecting PTY lifetime."""
        sess = self._require_owned(terminal_id, user_id, workspace_id=workspace_id)
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1000)
        sub_id = f"sub_{uuid.uuid4().hex[:12]}"
        with sess.lock:
            for chunk in sess.scrollback:
                if chunk.seq > int(from_seq):
                    self._safe_put(
                        q,
                        {
                            "type": "output",
                            "terminal_id": sess.terminal_id,
                            "seq": chunk.seq,
                            "data": chunk.data,
                        },
                    )
            sess.subscribers[sub_id] = (loop, q)
            meta = sess.to_metadata()
        return sub_id, q, meta

    def unsubscribe(
        self,
        *,
        terminal_id: str,
        user_id: int,
        subscriber_id: str,
        workspace_id: str | None = None,
    ) -> None:
        """Detach observer only — PTY process continues running for later reattach (W06)."""
        try:
            sess = self._require_owned(terminal_id, user_id, workspace_id=workspace_id)
        except KeyError:
            return
        with sess.lock:
            sess.subscribers.pop(subscriber_id, None)

    def write_input(
        self,
        *,
        terminal_id: str,
        user_id: int,
        data: str,
        caller_lane: str = "user_cli",
        workspace_id: str | None = None,
    ) -> None:
        """Write bytes to PTY while strictly isolating user_cli from model/agent_shell callers (W05)."""
        sess = self._require_owned(terminal_id, user_id, workspace_id=workspace_id)
        if sess.authority_lane == "user_cli" and caller_lane != "user_cli":
            raise PermissionError("agent_cannot_write_user_cli")
        with sess.fd_lock:
            if sess.fd_closed or sess.exited:
                raise RuntimeError("terminal_exited")
            os.write(sess.master_fd, data.encode("utf-8"))

    def resize(
        self,
        *,
        terminal_id: str,
        user_id: int,
        cols: int,
        rows: int,
        workspace_id: str | None = None,
    ) -> dict[str, Any]:
        sess = self._require_owned(terminal_id, user_id, workspace_id=workspace_id)
        sess.cols = max(20, int(cols))
        sess.rows = max(5, int(rows))
        with sess.fd_lock:
            if not sess.fd_closed:
                self._apply_winsize(sess.master_fd, cols=sess.cols, rows=sess.rows)
        return sess.to_metadata()

    def send_signal(
        self,
        *,
        terminal_id: str,
        user_id: int,
        sig_name: str,
        workspace_id: str | None = None,
    ) -> None:
        sess = self._require_owned(terminal_id, user_id, workspace_id=workspace_id)
        sig_map = {"SIGINT": signal.SIGINT, "SIGTERM": signal.SIGTERM}
        sig = sig_map.get(str(sig_name or "").upper())
        if sig is None:
            raise ValueError("Unsupported signal (allowed: SIGINT, SIGTERM)")
        if sess.process.poll() is None:
            try:
                os.killpg(os.getpgid(sess.process.pid), sig)
            except OSError:
                sess.process.send_signal(sig)

    def close_terminal(
        self,
        *,
        terminal_id: str,
        user_id: int,
        workspace_id: str | None = None,
    ) -> dict[str, Any]:
        """Explicitly close PTY process and honestly report incomplete cleanup if kill fails (W06)."""
        sess = self._require_owned(terminal_id, user_id, workspace_id=workspace_id)
        sess.closing_event.set()
        cleanup_complete = True
        warning: str | None = None
        if sess.process.poll() is None:
            try:
                os.killpg(os.getpgid(sess.process.pid), signal.SIGTERM)
                sess.process.wait(timeout=1.5)
            except Exception:
                try:
                    os.killpg(os.getpgid(sess.process.pid), signal.SIGKILL)
                    sess.process.wait(timeout=1.0)
                except Exception as exc:
                    cleanup_complete = False
                    warning = f"Process cleanup incomplete: {exc}"
        reader = sess.reader_thread
        if reader is not None and reader.is_alive() and reader is not threading.current_thread():
            reader.join(timeout=2.0)
            if reader.is_alive():
                cleanup_complete = False
                warning = warning or "PTY reader thread did not terminate before FD teardown"
        with sess.fd_lock:
            if not sess.fd_closed:
                sess.fd_closed = True
                try:
                    os.close(sess.master_fd)
                except OSError:
                    pass
        with self._lock:
            self._sessions.pop(str(terminal_id), None)
        return {
            "terminal_id": terminal_id,
            "closed": True,
            "cleanup_complete": cleanup_complete,
            "warning": warning,
        }


_PTY_MANAGER = PTYSessionManager()


def get_pty_session_manager() -> PTYSessionManager:
    return _PTY_MANAGER
