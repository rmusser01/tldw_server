from __future__ import annotations

import asyncio
import contextlib
import os
import secrets
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker
from tldw_Server_API.app.core.Local_LLM.handler_utils import build_base_url, is_port_free, resolve_client_host

from .omnivoice_sidecar_protocol import X_TLDW_SIDECAR_TOKEN_HEADER, build_sidecar_auth_headers
from .omnivoice_sidecar_server import validate_loopback_host


_READY_OR_REACHABLE_HEALTH_STATUSES = {
    "idle_stopped",
    "model_unavailable",
    "runtime_missing",
    "degraded",
}


def create_sidecar_async_client(*, timeout: float | None = None) -> httpx.AsyncClient:
    """Create an httpx client dedicated to loopback sidecar traffic."""
    kwargs: dict[str, Any] = {"trust_env": False}
    if timeout is not None:
        kwargs["timeout"] = timeout
    return httpx.AsyncClient(**kwargs)


class OmniVoiceSidecarSupervisor:
    """Own the lifecycle of the process-local OmniVoice sidecar."""

    def __init__(self, provider_config: dict[str, Any], repo_root: Path | None = None) -> None:
        self._provider_config = dict(provider_config or {})
        self._extra_params = dict(self._provider_config.get("extra_params") or {})
        self._repo_root = Path(repo_root or Path.cwd()).resolve()
        self._host = validate_loopback_host(self._extra_params.get("host"))
        self._start_port = int(self._coalesce_extra_param("port", 8039))
        self._autoselect_port = bool(self._extra_params.get("autoselect_port", True))
        self._port_probe_max = max(0, int(self._coalesce_extra_param("port_probe_max", 10)))
        self._healthcheck_timeout_seconds = float(self._coalesce_extra_param("healthcheck_timeout_seconds", 10.0))
        self._healthcheck_interval_seconds = float(self._coalesce_extra_param("healthcheck_interval_seconds", 0.25))
        self._startup_backoff_seconds = float(self._coalesce_extra_param("startup_backoff_seconds", 5.0))
        self._idle_shutdown_seconds = float(self._coalesce_extra_param("idle_shutdown_seconds", 900.0))
        self._model = self._resolve_non_empty_value(self._provider_config.get("model"))
        self._model_path = self._resolve_optional_path(self._extra_params.get("model_path"))
        self._runtime_path = self._resolve_optional_path(self._extra_params.get("runtime_path"))
        scratch_dir = self._resolve_optional_path(self._extra_params.get("scratch_dir"))
        if scratch_dir is None and self._runtime_path is not None:
            scratch_dir = self._runtime_path / "scratch"
        self._scratch_dir = scratch_dir
        self._device_map = self._resolve_non_empty_value(self._extra_params.get("device_map"))
        self._dtype = self._resolve_non_empty_value(self._extra_params.get("dtype"))
        self._closing = False
        self._token = secrets.token_urlsafe(32)
        self._client: httpx.AsyncClient | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._port: int | None = None
        self._base_url: str | None = None
        self._last_failure_at: float | None = None
        self._last_activity_at: float | None = None
        self._lock = asyncio.Lock()
        self._startup: asyncio.Task[str] | None = None
        self._readiness: asyncio.Task[None] | None = None
        self._shutdown: asyncio.Task[None] | None = None
        self._idle_task: asyncio.Task[None] | None = None
        self._active_syntheses = 0

    def _coalesce_extra_param(self, key: str, default: Any) -> Any:
        value = self._extra_params.get(key)
        return default if value is None else value

    @staticmethod
    def _resolve_non_empty_value(value: Any) -> str | None:
        if value is None:
            return None
        resolved = str(value).strip()
        return resolved or None

    def _resolve_optional_path(self, value: Any) -> Path | None:
        resolved = self._resolve_non_empty_value(value)
        if resolved is None:
            return None
        path = Path(resolved).expanduser()
        if not path.is_absolute():
            path = self._repo_root / path
        return path.resolve()

    def _resolve_interpreter(self) -> str:
        configured = self._extra_params.get("python_path") or self._extra_params.get("interpreter_path")
        if configured:
            candidate = Path(str(configured)).expanduser()
            if not candidate.is_absolute():
                # Resolving a venv Python symlink here would launch the base interpreter.
                candidate = Path(os.path.normpath(self._repo_root / candidate))
            if candidate.exists():
                return str(candidate)
            logger.warning("Configured OmniVoice interpreter does not exist: {}", candidate)
        return sys.executable

    @property
    def scratch_dir(self) -> Path | None:
        """Directory shared with the child process for staged clone recordings."""
        return self._scratch_dir

    @property
    def sidecar_token(self) -> str:
        return self._token

    @property
    def port(self) -> int | None:
        return self._port

    @property
    def last_failure_at(self) -> float | None:
        return self._last_failure_at

    def mark_closing(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._cancel_idle_timer()
        # Let an in-flight spawn hand us its child. Only interrupt health polling,
        # where the supervisor already owns the handle and can safely reap it.
        if self._readiness is not None:
            self._readiness.cancel()

    @contextlib.contextmanager
    def active_synthesis(self) -> Iterator[None]:
        """Keep the child available until the last admitted synthesis leaves."""
        if self._closing:
            raise RuntimeError("OmniVoice sidecar supervisor is closing")
        self._active_syntheses += 1
        self._cancel_idle_timer()
        try:
            yield
        finally:
            self._active_syntheses -= 1
            self._schedule_idle_retirement()

    async def ensure_started(self) -> str:
        async with self._lock:
            if self._closing:
                raise RuntimeError("OmniVoice sidecar supervisor is closing")
            startup = self._startup
            if startup is None:
                if self._is_process_running() and self._base_url and not await self._shutdown_if_idle_locked():
                    self._schedule_idle_retirement()
                    return self._base_url
                if (
                    self._last_failure_at is not None
                    and time.time() - self._last_failure_at < self._startup_backoff_seconds
                ):
                    raise RuntimeError("OmniVoice sidecar startup is backing off after a recent failure")
                self._clear_process_state()
                startup = self._startup = asyncio.create_task(self._start_sidecar())
                startup.add_done_callback(self._startup_finished)
        base_url = await asyncio.shield(startup)
        if self._closing:
            raise RuntimeError("OmniVoice sidecar supervisor is closing")
        if self._base_url == base_url and not self._is_process_running():
            self._clear_process_state()
        if self._base_url != base_url:
            raise RuntimeError("OmniVoice sidecar is no longer ready")
        return base_url

    def _startup_finished(self, startup: asyncio.Task[str]) -> None:
        if self._startup is startup:
            self._startup = None
        if not startup.cancelled():
            startup.exception()  # The last waiter may already have cancelled.

    async def _start_sidecar(self) -> str:
        """Own this spawn and publish its URL only after authenticated readiness."""
        if self._closing:
            raise RuntimeError("OmniVoice sidecar supervisor is closing")
        self._rotate_token()
        port = self._select_port()
        self._process = await self._spawn_sidecar(port)
        self._port = port
        base_url = build_base_url(resolve_client_host(self._host), port)
        if not self._closing:
            self._readiness = asyncio.create_task(self._wait_for_ready(base_url))
            try:
                await self._readiness
                if not self._is_process_running():
                    raise RuntimeError("OmniVoice sidecar exited during startup")
            except asyncio.CancelledError:
                if not self._closing:
                    await self._stop_process_locked()
                    raise
            except Exception as exc:
                self._record_failure()
                await self._stop_process_locked()
                raise RuntimeError("OmniVoice sidecar did not reach /health") from exc
            finally:
                self._readiness = None
        if self._closing:
            await self._stop_process_locked()
            raise RuntimeError("OmniVoice sidecar supervisor is closing")
        self._base_url = base_url
        self._schedule_idle_retirement()
        return base_url

    async def get_http_client(self, *, timeout: float | None = None) -> httpx.AsyncClient:
        if self._closing:
            raise RuntimeError("OmniVoice sidecar supervisor is closing")
        if self._client is None or self._client_is_closed(self._client):
            self._client = create_sidecar_async_client(timeout=timeout)
        return self._client

    async def shutdown(self) -> None:
        self.mark_closing()
        if self._shutdown is None:
            self._shutdown = asyncio.create_task(self._finish_shutdown())
        await asyncio.shield(self._shutdown)

    async def _finish_shutdown(self) -> None:
        if self._startup is not None:
            await asyncio.gather(self._startup, return_exceptions=True)
        async with self._lock:
            await self._stop_process_locked()
            client = self._client
            self._client = None
        if client is not None and not self._client_is_closed(client):
            await client.aclose()

    @staticmethod
    def _client_is_closed(client: httpx.AsyncClient) -> bool:
        return bool(getattr(client, "is_closed", False))

    def _is_process_running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    def _cancel_idle_timer(self) -> None:
        if self._idle_task is not None:
            self._idle_task.cancel()
            self._idle_task = None

    def _schedule_idle_retirement(self) -> None:
        if self._closing or self._active_syntheses or not self._base_url or not self._is_process_running():
            return
        self._cancel_idle_timer()
        self._last_activity_at = asyncio.get_running_loop().time()
        if self._idle_shutdown_seconds > 0:
            deadline = self._last_activity_at + self._idle_shutdown_seconds
            self._idle_task = asyncio.create_task(self._retire_at(deadline))

    async def _retire_at(self, deadline: float) -> None:
        loop = asyncio.get_running_loop()
        while (remaining := deadline - loop.time()) > 0:
            await asyncio.sleep(remaining)
        async with self._lock:
            if self._idle_task is asyncio.current_task():
                self._idle_task = None
                await self._shutdown_if_idle_locked()

    def _rotate_token(self) -> None:
        self._token = secrets.token_urlsafe(32)

    def _build_subprocess_env(self, *, port: int) -> dict[str, str]:
        env = os.environ.copy()
        existing_pythonpath = env.get("PYTHONPATH")
        repo_pythonpath = str(self._repo_root)
        env["PYTHONPATH"] = (
            os.pathsep.join([repo_pythonpath, existing_pythonpath])
            if existing_pythonpath
            else repo_pythonpath
        )
        env.update(
            {
                "OMNIVOICE_SIDECAR_TOKEN": self._token,
                "OMNIVOICE_SIDECAR_HOST": self._host,
                "OMNIVOICE_SIDECAR_PORT": str(port),
            }
        )
        optional_env_values = {
            "OMNIVOICE_MODEL": self._model,
            "OMNIVOICE_MODEL_PATH": str(self._model_path) if self._model_path is not None else None,
            "OMNIVOICE_RUNTIME_PATH": str(self._runtime_path) if self._runtime_path is not None else None,
            "OMNIVOICE_SCRATCH_DIR": str(self._scratch_dir) if self._scratch_dir is not None else None,
            "OMNIVOICE_DEVICE_MAP": self._device_map,
            "OMNIVOICE_DTYPE": self._dtype,
        }
        env.update({key: value for key, value in optional_env_values.items() if value})
        return env

    def _prepare_runtime_directories(self) -> None:
        for directory in (self._runtime_path, self._scratch_dir):
            if directory is not None:
                directory.mkdir(parents=True, exist_ok=True)

    async def shutdown_if_idle(self) -> bool:
        async with self._lock:
            return await self._shutdown_if_idle_locked()

    async def _shutdown_if_idle_locked(self) -> bool:
        if self._active_syntheses or self._idle_shutdown_seconds <= 0:
            return False
        if self._last_activity_at is None:
            return False
        if asyncio.get_running_loop().time() < self._last_activity_at + self._idle_shutdown_seconds:
            return False
        if self._process is None or self._process.returncode is not None:
            self._clear_process_state()
            return False
        await await_owned_worker(self._stop_process_locked())
        return True

    def _record_failure(self) -> None:
        self._last_failure_at = time.time()

    def _select_port(self) -> int:
        if not self._autoselect_port:
            if not is_port_free(self._host, self._start_port):
                raise RuntimeError(f"OmniVoice sidecar port {self._start_port} is unavailable")
            return self._start_port

        for offset in range(self._port_probe_max + 1):
            candidate = self._start_port + offset
            if is_port_free(self._host, candidate):
                return candidate

        raise RuntimeError(
            f"OmniVoice sidecar could not find a free port in range "
            f"{self._start_port}-{self._start_port + self._port_probe_max}"
        )

    async def _spawn_sidecar(self, port: int) -> asyncio.subprocess.Process:
        self._prepare_runtime_directories()
        env = self._build_subprocess_env(port=port)
        logger.debug("Starting OmniVoice sidecar on {}:{}", self._host, port)
        return await asyncio.create_subprocess_exec(
            self._resolve_interpreter(),
            "-m",
            "tldw_Server_API.app.core.TTS.adapters.omnivoice_sidecar_server",
            cwd=str(self._repo_root),
            env=env,
        )

    async def _wait_for_ready(self, base_url: str) -> None:
        deadline = asyncio.get_running_loop().time() + self._healthcheck_timeout_seconds
        headers = build_sidecar_auth_headers(self._token)
        client = await self.get_http_client(timeout=self._healthcheck_interval_seconds)
        last_http_error: httpx.HTTPError | None = None

        while asyncio.get_running_loop().time() < deadline:
            if self._process is not None and self._process.returncode is not None:
                raise RuntimeError(
                    f"OmniVoice sidecar exited during startup with code {self._process.returncode}"
                )
            try:
                response = await client.get(
                    f"{base_url.rstrip('/')}/health",
                    headers=headers,
                    timeout=self._healthcheck_interval_seconds,
                )
                if response.status_code == 200:
                    payload = response.json()
                    if bool(payload.get("ready")) or payload.get("status") in _READY_OR_REACHABLE_HEALTH_STATUSES:
                        return
            except httpx.HTTPError as exc:
                last_http_error = exc
            await asyncio.sleep(self._healthcheck_interval_seconds)

        if last_http_error is not None:
            logger.debug(
                "OmniVoice sidecar health polling failed; last HTTP error: {}",
                last_http_error,
            )
            raise RuntimeError("OmniVoice sidecar did not reach /health") from last_http_error
        raise RuntimeError("OmniVoice sidecar did not reach /health")

    def _clear_process_state(self, process: asyncio.subprocess.Process | None = None) -> None:
        if process is not None and self._process is not None and self._process is not process:
            return
        self._cancel_idle_timer()
        self._process = None
        self._base_url = None
        self._port = None
        self._last_activity_at = None

    async def _stop_process(self) -> None:
        async with self._lock:
            await self._stop_process_locked()

    async def _stop_process_locked(self) -> None:
        process = self._process
        if process is None:
            self._clear_process_state()
            return
        if process.returncode is not None:
            self._clear_process_state(process)
            return
        with contextlib.suppress(ProcessLookupError):
            process.terminate()
        try:
            await asyncio.wait_for(process.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            with contextlib.suppress(Exception):
                await process.wait()
        finally:
            self._clear_process_state(process)


__all__ = ["OmniVoiceSidecarSupervisor", "X_TLDW_SIDECAR_TOKEN_HEADER"]
