# Ollama_Handler.py
# Description: Handler for Ollama LLM backend.
#
# Imports
#
# Third-party Imports
import asyncio
import os
import shutil
from contextlib import suppress
from typing import Any, Optional

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    psutil = None  # type: ignore
    PSUTIL_AVAILABLE = False

from tldw_Server_API.app.core.exceptions import NetworkError, RetryExhaustedError
from tldw_Server_API.app.core.Local_LLM import handler_utils, http_utils
from tldw_Server_API.app.core.Local_LLM.LLM_Base_Handler import BaseLLMHandler
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import InferenceError, ModelDownloadError, ServerError
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Schemas import OllamaConfig

_OLLAMA_NONCRITICAL_EXCEPTIONS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
    ConnectionError,
    TimeoutError,
)

_OLLAMA_REQUEST_EXCEPTIONS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
    ConnectionError,
    TimeoutError,
    NetworkError,
    RetryExhaustedError,
)

_OLLAMA_PSUTIL_EXCEPTIONS = _OLLAMA_NONCRITICAL_EXCEPTIONS
if PSUTIL_AVAILABLE:
    _OLLAMA_PSUTIL_EXCEPTIONS = _OLLAMA_NONCRITICAL_EXCEPTIONS + (psutil.Error,)


def create_async_client(*args, **kwargs):
    """Proxy AsyncClient factory so tests can patch either module."""
    return http_utils.create_async_client(*args, **kwargs)


async def request_json(
    client, method: str, url: str, *, json: dict[str, Any], timeout: float | None = None
) -> dict[str, Any]:
    """Read one Ollama reply, preserving its status and keeping recovery on this origin."""
    response = await http_utils.afetch(
        method=method, url=url, client=client, json=json,
        retry=http_utils.RetryPolicy(attempts=1), allow_redirects=False, timeout=timeout,
    )
    try:
        try:
            result = response.json()
        except ValueError:
            result = None
        status = response.status_code
        if not 200 <= status < 300:
            detail = result.get("error") if isinstance(result, dict) else None
            model = json["model"]
            missing_messages = ("model not found", f"model '{model}' not found", f'model "{model}" not found')
            if status == 404 and isinstance(detail, str) and detail.split(",", 1)[0].strip() in missing_messages:
                raise _ModelMissing("Model not found on the selected Ollama server.")
            raise InferenceError(f"Ollama API error ({status})")
        if not isinstance(result, dict) or result.get("error"):
            raise InferenceError("Ollama returned an invalid or unsuccessful response.")
        return result
    finally:
        await response.aclose()


class _ModelMissing(InferenceError):
    """The selected server reported that the requested model is absent."""


async def wait_for_http_ready(base_url: str, timeout_total: float = 30.0, interval: float = 0.5):
    """Ollama readiness uses general HTTP readiness with Ollama-friendly paths."""
    return await http_utils.wait_for_http_ready(
        base_url,
        paths=("/api/version", "/api/tags"),
        timeout_total=timeout_total,
        interval=interval,
    )


#######################################################################################################################
#
# Functions:

class OllamaHandler(BaseLLMHandler):
    def __init__(self, config: OllamaConfig, global_app_config: dict[str, Any]):
        super().__init__(config, global_app_config)
        self.config: OllamaConfig  # For type hinting
        self._serve_process: Optional[asyncio.subprocess.Process] = None
        self._serve_host: Optional[str] = None
        self._serve_port: Optional[int] = None
        self._serve_stream_tasks: list[asyncio.Task] = []
        self._serve_lock = asyncio.Lock()
        self._serve_loop: asyncio.AbstractEventLoop | None = None
        self._closing = False
        self._serve_stderr = bytearray()

    @staticmethod
    async def _drain_stream(stream, tail: bytearray | None = None) -> None:
        """Continuously drain a pipe, optionally retaining its last 4 KiB."""
        if stream is not None:
            while chunk := await stream.read(4096):
                if tail is not None:
                    tail.extend(chunk)
                    del tail[:-4096]

    def _start_stream_drainers(self, process: asyncio.subprocess.Process) -> None:
        self._serve_stream_tasks = [
            asyncio.create_task(self._drain_stream(process.stdout)),
            asyncio.create_task(self._drain_stream(process.stderr, self._serve_stderr)),
        ]

    async def _clear_serve_process(self) -> None:
        for task in self._serve_stream_tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*self._serve_stream_tasks, return_exceptions=True)
        self._serve_stream_tasks = []
        self._serve_process = None
        self._serve_host = None
        self._serve_port = None
        self._serve_stderr.clear()

    async def is_ollama_installed(self) -> bool:
        """Checks if the 'ollama' executable is available."""
        return await asyncio.to_thread(shutil.which, 'ollama') is not None

    async def list_models(self) -> list[str]:
        """Retrieves available Ollama models."""
        if not await self.is_ollama_installed():
            self.logger.error("Ollama executable not found.")
            return []
        try:
            stdout, _ = await self._run_subprocess(['ollama', 'list'])
            models = stdout.strip().split('\n')
            if not models or models[0].strip().upper().startswith("NAME"):  # Skip header
                models = models[1:]
            model_names = [model.split()[0] for model in models if model.strip()]
            self.logger.debug(f"Available Ollama models: {model_names}")
            return model_names
        except ServerError as e:  # Catching generic server error from _run_subprocess
            self.logger.exception(f"Error executing Ollama 'list': {e}")
            return []
        except _OLLAMA_NONCRITICAL_EXCEPTIONS as e:
            self.logger.exception(f"Unexpected error in get_ollama_models: {e}")
            return []

    async def is_model_available(self, model_name: str) -> bool:
        models = await self.list_models()
        return model_name in models

    async def pull_model(self, model_name: str, timeout: int = 300) -> str:
        """Pulls the specified Ollama model."""
        if not await self.is_ollama_installed():
            msg = "Ollama is not installed."
            self.logger.error(msg)
            raise ModelDownloadError(msg)

        self.logger.info(f"Pulling Ollama model: {model_name}")
        process: asyncio.subprocess.Process | None = None
        waiter: asyncio.Task[int] | None = None
        drain: asyncio.Task[None] | None = None
        stderr = bytearray()

        def adopt(child: asyncio.subprocess.Process) -> None:
            nonlocal process, waiter, drain
            process = child
            waiter = asyncio.create_task(child.wait())
            drain = asyncio.create_task(self._drain_stream(child.stderr, stderr))

        try:
            adopt(await handler_utils.spawn_owned(
                ["ollama", "pull", model_name],
                {"stdout": asyncio.subprocess.DEVNULL, "stderr": asyncio.subprocess.PIPE},
                adopt,
            ))
            if process is None or waiter is None or drain is None:
                raise ModelDownloadError("Ollama pull process was not adopted.")
            async with asyncio.timeout(timeout):
                await asyncio.shield(waiter)
                await asyncio.shield(drain)
            if process.returncode != 0:
                detail = stderr.decode(errors="replace").strip() or "Unknown error"
                raise ModelDownloadError(f"Failed to pull model '{model_name}': {detail}")
            return f"Successfully pulled model: {model_name}"
        except TimeoutError:
            raise ModelDownloadError(f"Failed to pull model '{model_name}': Operation timed out.") from None
        except _OLLAMA_NONCRITICAL_EXCEPTIONS as exc:
            raise ModelDownloadError(f"Failed to pull model '{model_name}': {exc}") from exc
        finally:
            if process is not None:
                async def finish_pull():
                    try:
                        if process.returncode is None:
                            await self._terminate_managed_process(process, waiter)
                    finally:
                        if drain is not None:
                            if not drain.done():
                                drain.cancel()
                            await asyncio.gather(drain, return_exceptions=True)

                await handler_utils.await_owned_worker(finish_pull())

    async def serve_model(self, model_name: str, port: Optional[int] = None, host: str = "127.0.0.1") -> dict[str, Any]:
        """
        Serves the specified Ollama model.
        Ollama's `ollama serve` command starts a general server, not specific to one model.
        It will load models on demand. The `ollama run <model>` or API calls will use the served models.
        This function will ensure `ollama serve` is running.
        Returns a dictionary with server status and PID if started.
        """
        loop = asyncio.get_running_loop()
        if (self._serve_lock.locked() or self._serve_process is not None) and self._serve_loop is not loop:
            raise ServerError("Managed Ollama server belongs to another event loop.")
        self._serve_loop = loop
        async with self._serve_lock:
            if self._closing:
                raise ServerError("Ollama manager is shutting down.")
            port = port or self.config.default_port
            if self._serve_process is not None:
                if self._serve_process.returncode is None:
                    if (self._serve_host, self._serve_port) != (host, port):
                        raise ServerError("A managed Ollama server is already running on another address.")
                    return {"status": "already_running", "pid": self._serve_process.pid, "host": host, "port": port}
                await self._release_server()
            return await self._start_server(host, port)

    async def _start_server(self, host: str, port: int) -> dict[str, Any]:
        if not await self.is_ollama_installed():
            msg = "Ollama is not installed."
            self.logger.error(msg)
            raise ServerError(msg)

        client_host = handler_utils.resolve_client_host(host)
        ollama_env = os.environ.copy()
        ollama_env["OLLAMA_HOST"] = f"{handler_utils.format_host_for_url(host)}:{port}"

        # Check if ollama serve is already running with the specified host/port
        # Use retry loop to handle race conditions in port detection
        if not PSUTIL_AVAILABLE:
            self.logger.warning("psutil not available; skipping port check before starting server")
        else:
            max_port_check_retries = getattr(self.config, "port_check_retries", 3)
            for attempt in range(max_port_check_retries):
                try:
                    port_in_use = await asyncio.to_thread(psutil.net_connections)
                    for conn in port_in_use:
                        if conn.status == psutil.CONN_LISTEN and conn.laddr.port == int(port):
                            # Port is in use - check if it's ollama or another process
                            try:
                                proc = psutil.Process(conn.pid)
                                if "ollama" in proc.name().lower():
                                    self.logger.warning(
                                        f"Ollama server seems to be already running on port {port} (PID: {conn.pid}).")
                                    return {"status": "already_running", "pid": conn.pid, "host": host, "port": port}
                                else:
                                    # Non-ollama process is using the port
                                    self.logger.warning(f"Port {port} is already in use by another process ({proc.name()}).")
                                    return {"status": "port_in_use", "pid": conn.pid, "host": host, "port": port}
                            except (psutil.NoSuchProcess, psutil.AccessDenied):
                                # Couldn't get process info, but port is still in use
                                self.logger.warning(f"Port {port} is already in use (couldn't identify process).")
                                return {"status": "port_in_use",
                                        "pid": conn.pid if hasattr(conn, 'pid') else None, "host": host,
                                        "port": port}
                    # Port appears free, break out of retry loop
                    break
                except _OLLAMA_PSUTIL_EXCEPTIONS as e:
                    self.logger.warning(f"Could not check port status (attempt {attempt + 1}): {e}")
                    if attempt < max_port_check_retries - 1:
                        await asyncio.sleep(0.5 * (attempt + 1))  # Backoff

        self.logger.info(f"Starting Ollama server on {host}:{port}. Models will be loaded on demand.")

        def adopt(process):
            self._serve_process = process
            self._serve_host = host
            self._serve_port = port
            self._start_stream_drainers(process)

        started = False
        try:
            process = await handler_utils.spawn_owned(
                ["ollama", "serve"],
                {"env": ollama_env, "stdout": asyncio.subprocess.PIPE, "stderr": asyncio.subprocess.PIPE},
                adopt,
            )
            adopt(process)
            ready = await wait_for_http_ready(handler_utils.build_base_url(client_host, port))
            if process.returncode is not None:
                detail = self._serve_stderr.decode(errors="replace").strip()
                raise ServerError(f"Ollama server exited during startup ({process.returncode}): {detail}")
            if not ready:
                raise ServerError("Ollama server did not become ready in time.")
            started = True
            return {"status": "started", "pid": process.pid, "host": host, "port": port}
        except FileNotFoundError:
            raise ServerError("Ollama executable not found.") from None
        except _OLLAMA_NONCRITICAL_EXCEPTIONS as exc:
            raise ServerError(f"Error starting Ollama server: {exc}") from exc
        finally:
            if not started and self._serve_process is not None:
                await handler_utils.await_owned_worker(self._release_server())

    async def _release_server(self) -> None:
        if self._serve_process is not None:
            await self._terminate_managed_process(self._serve_process)
            await self._clear_serve_process()

    async def shutdown_owned(self) -> None:
        """Finish startup, then reap the owned server on its subprocess event loop."""
        self._closing = True
        async with self._serve_lock:
            await handler_utils.await_owned_worker(self._release_server())

    def cleanup_on_exit(self) -> asyncio.Task | None:
        """Bridge the application's synchronous shutdown worker to the subprocess loop."""
        self._closing = True
        loop = self._serve_loop
        if loop is None or (self._serve_process is None and not self._serve_lock.locked()):
            return None
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None
        if current_loop is loop:
            return loop.create_task(self.shutdown_owned())
        if loop.is_running():
            asyncio.run_coroutine_threadsafe(self.shutdown_owned(), loop).result()
        elif not loop.is_closed():
            loop.run_until_complete(self.shutdown_owned())
        else:
            raise ServerError("Close the managed Ollama server before closing its event loop.")
        return None

    async def stop_server(self, pid: Optional[int] = None, port: Optional[int] = None) -> str:
        """
        Stops the Ollama server.
        PID and port stops are limited to the process started by this handler.
        External Ollama services should be managed by their owning service manager.
        """
        async with self._serve_lock:
            process = self._serve_process
            if pid:
                if process is None or process.pid != pid:
                    return f"No managed Ollama server found with PID {pid}"
                target = f"PID {pid}"
                success = f"Attempted to stop Ollama server with PID {pid}"
            elif port:
                if process is None or self._serve_port != int(port):
                    return f"No managed Ollama server found on port {port}"
                target = f"on port {port}"
                success = f"Attempted to stop Ollama server (PID {process.pid}) on port {port}"
            else:
                return "General 'ollama stop' for a server is not a standard command. Please provide PID or manage via system services."
            try:
                await handler_utils.await_owned_worker(self._release_server())
            except _OLLAMA_NONCRITICAL_EXCEPTIONS:
                self.logger.exception(f"Error stopping Ollama server {target}")
                return f"Error stopping Ollama server {target}"
            return success

    async def _terminate_managed_process(
        self, process: asyncio.subprocess.Process, waiter: asyncio.Task | None = None,
    ) -> None:
        """Terminate and reap the subprocess while its output drains."""
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.terminate()
        if waiter is None:
            waiter = asyncio.create_task(process.wait())
        try:
            await asyncio.wait_for(asyncio.shield(waiter), timeout=5)
        except TimeoutError:
            with suppress(ProcessLookupError):
                process.kill()
            await waiter

    async def inference(self, model_name: str, prompt: str, system_message: Optional[str] = None,
                        port: Optional[int] = None, host: str = "127.0.0.1",
                        options: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """
        Performs inference using a model served by Ollama.
        Assumes `ollama serve` is running or starts it.
        Uses the Ollama REST API.
        """
        port = port or self.config.default_port
        client_host = handler_utils.resolve_client_host(host)
        base_url = handler_utils.build_base_url(client_host, port)
        api_url = f"{base_url}/api/generate"
        payload = {
            "model": model_name,
            "prompt": prompt,
            "stream": False  # For non-streaming response
        }
        if system_message:
            payload["system"] = system_message
        if options:
            payload["options"] = options

        prompt_len = len(prompt) if isinstance(prompt, str) else 0
        options_keys = list(options.keys()) if isinstance(options, dict) else []
        self.logger.debug(
            f"Sending Ollama inference request to {api_url} (model={model_name}, prompt_len={prompt_len}, "
            f"system={'yes' if system_message else 'no'}, options_keys={options_keys})"
        )
        async with create_async_client() as client:
            started = False
            pulled = False
            while True:
                try:
                    return await request_json(client, "POST", api_url, json=payload)
                except _ModelMissing:
                    if pulled:
                        raise
                    pulled = True
                    try:
                        async with asyncio.timeout(300):
                            pull = await request_json(
                                client, "POST", f"{base_url}/api/pull",
                                json={"model": model_name, "stream": False}, timeout=300,
                            )
                            if pull.get("status") != "success":
                                raise InferenceError("Ollama did not confirm the model pull.")
                    except (InferenceError, *_OLLAMA_REQUEST_EXCEPTIONS) as exc:
                        raise InferenceError(f"Could not pull model '{model_name}' on the selected server.") from exc
                except (NetworkError, RetryExhaustedError) as exc:
                    status = http_utils.get_http_status_from_exception(exc)
                    if status or started or pulled:
                        raise InferenceError(f"Ollama inference failed: {exc}") from exc
                    started = True
                    try:
                        server = await self.serve_model(model_name, port=port, host=host)
                        if server["status"] == "port_in_use":
                            raise InferenceError("Ollama port is occupied by another service.")
                        if server["status"] == "already_running" and not await wait_for_http_ready(base_url):
                            raise InferenceError("Ollama server did not become ready in time")
                    except ServerError as start_error:
                        raise InferenceError(f"Could not start or connect to Ollama server: {start_error}") from start_error


#
# End of Ollama_Handler.py
#######################################################################################################################
