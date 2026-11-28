"""Bounded, killable evaluations workers; never abandon an SQLite writer."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from threading import Event
from typing import Any

from tldw_Server_API.app.core.Evaluations.rate_limit_config_models import (
    AppliedConfigWrite,
    ConfigSnapshot,
    ConfigStoreError,
    EvaluationLimitChange,
    RateLimitConfig,
    ReservedConfigWrite,
    StaleConfigWriteError,
)

_UNREAPED_WORKER = Event()


class ConfigProcessError(ConfigStoreError):
    """Sanitized worker failure suitable for required-effect handling."""


class ConfigWorkerUnreaped(BaseException):
    """Fatal ownership failure, not an ordinary failed tier upgrade."""


def workers_ready() -> bool:
    """Expose fatal worker readiness to the composition owner."""
    return not _UNREAPED_WORKER.is_set()


def fatal_worker_exit() -> None:
    """Exit immediately so the supervisor can terminate the process group."""
    os._exit(70)


class ConfigProcessRunner:
    """Own each child until exit, including repeated request cancellation."""

    def __init__(
        self,
        *,
        timeout: float = 5.0,
        terminate_timeout: float = 0.25,
        kill_timeout: float = 1.0,
        process_factory: Callable[..., Any] = subprocess.Popen,
        fatal_callback: Callable[[], None] = fatal_worker_exit,
    ) -> None:
        if not all(0 < value < float("inf") for value in (timeout, terminate_timeout, kill_timeout)):
            raise ValueError("Worker deadlines must be finite and positive")
        self.timeout = timeout
        self.terminate_timeout = terminate_timeout
        self.kill_timeout = kill_timeout
        self._process_factory = process_factory
        self._fatal_callback = fatal_callback

    async def _wait(self, process: Any, timeout: float) -> bool:
        """Poll waitpid without blocking the event loop; poll confirms reap."""
        deadline = asyncio.get_running_loop().time() + timeout
        while self._poll(process) is None:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return False
            await asyncio.sleep(min(0.01, remaining))
        return True

    @staticmethod
    def _poll(process: Any) -> int | None:
        """A waitpid error is not confirmation of reap."""
        try:
            return process.poll()
        except OSError:
            return None

    async def _stop(self, process: Any) -> None:
        """Escalate termination, then fail fatally if reap is unconfirmed."""
        try:
            process.terminate()
        except OSError:
            pass
        if await self._wait(process, self.terminate_timeout):
            return
        try:
            process.kill()
        except OSError:
            pass
        if await self._wait(process, self.kill_timeout):
            return
        _UNREAPED_WORKER.set()
        self._fatal_callback()
        raise ConfigWorkerUnreaped("Evaluations worker reap unconfirmed")

    async def _cleanup(self, process: Any) -> None:
        """Shield ownership cleanup, remembering any additional cancellation."""
        cleanup = asyncio.create_task(self._stop(process))
        cancelled = False
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                cancelled = True
        cleanup.result()
        if cancelled:
            raise asyncio.CancelledError

    async def run(self, operation: str, payload: dict[str, Any]) -> Any:
        """Return a sanitized committed child result only after confirmed reap."""
        if not workers_ready():
            raise ConfigProcessError("Evaluations workers unavailable")
        process = None
        # Files avoid pipe backpressure and keep sensitive input off argv.
        with tempfile.TemporaryFile() as request, tempfile.TemporaryFile() as response:
            try:
                request.write(json.dumps({"operation": operation, "payload": payload}).encode())
                request.seek(0)
                process = self._process_factory(
                    [sys.executable, "-m", __name__, "--worker"],
                    stdin=request,
                    stdout=response,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                )
                if not await self._wait(process, self.timeout):
                    raise ConfigProcessError("Evaluations worker deadline exceeded")
                if self._poll(process) != 0:
                    raise ConfigProcessError("Evaluations worker failed")
                response.seek(0)
                result = json.loads(response.read(1_048_576))
                if isinstance(result, dict) and result.get("error") == "stale":
                    raise StaleConfigWriteError("Evaluations configuration reservation superseded")
                if not isinstance(result, dict) or result.get("ok") is not True:
                    raise ConfigProcessError("Evaluations worker failed")
                return result["value"]
            except BaseException as error:
                if process is not None and self._poll(process) is None:
                    await self._cleanup(process)
                if isinstance(error, (OSError, ValueError, TypeError, KeyError)):
                    raise ConfigProcessError("Evaluations worker failed") from None
                raise


def _worker_main() -> None:
    """Child entry point; exceptions never cross stderr or the result channel."""
    from tldw_Server_API.app.core.Evaluations.rate_limit_config_repo import run_config_operation

    try:
        request = json.load(sys.stdin)
        value = run_config_operation(request["operation"], request["payload"])
        result = {"ok": True, "value": value}
    except StaleConfigWriteError:
        result = {"ok": False, "error": "stale"}
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        result = {"ok": False}
    json.dump(result, sys.stdout)


class ConfigWriteGateway:
    """Bounded per-store capability; construction does no I/O or provisioning."""

    def __init__(
        self,
        db_path: str,
        *,
        evict: Callable[[str], None],
        runner: ConfigProcessRunner | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self._evict = evict
        self._runner = runner or ConfigProcessRunner()

    async def verify_ready(self) -> None:
        """Read-only preflight for the composition owner; never ensures schema."""
        await self._runner.run("verify", {"db_path": self.db_path})

    async def read(self, user_id: str) -> ConfigSnapshot:
        """Read one bounded paired snapshot without leaving any writer behind."""
        from tldw_Server_API.app.core.Evaluations.rate_limit_config_repo import decode_config

        data = await self._runner.run("read", {"db_path": self.db_path, "user_id": user_id})
        return ConfigSnapshot(
            decode_config(data["config"]) if data["config"] else None,
            data["reserved_generation"],
            data["applied_generation"],
            data["expires_at"],
        )

    async def reserve(self, user_id: str, changes: tuple[EvaluationLimitChange, ...]) -> ReservedConfigWrite:
        """Run the short committed reservation in its own killable child."""
        from dataclasses import asdict

        changes = tuple(changes)
        generation = await self._runner.run(
            "reserve",
            {
                "db_path": self.db_path,
                "user_id": user_id,
                "changes": [asdict(change) for change in changes],
            },
        )
        return ReservedConfigWrite(user_id, generation, changes)

    async def apply(
        self,
        reserved: ReservedConfigWrite,
        *,
        intent: str,
        config: RateLimitConfig,
        expires_at: str | None = None,
    ) -> AppliedConfigWrite:
        """Report committed success only after child reap and local eviction."""
        from dataclasses import asdict

        from tldw_Server_API.app.core.Evaluations.rate_limit_config_repo import decode_config, encode_config

        data = await self._runner.run(
            "apply",
            {
                "db_path": self.db_path,
                "user_id": reserved.user_id,
                "generation": reserved.generation,
                "changes": [asdict(change) for change in reserved.changes],
                "intent": intent,
                "config": encode_config(config),
                "expires_at": expires_at,
            },
        )
        self._evict(reserved.user_id)
        return AppliedConfigWrite(data["generation"], decode_config(data["config"]))

    async def write(
        self,
        user_id: str,
        *,
        intent: str,
        config: RateLimitConfig,
        changes: tuple[EvaluationLimitChange, ...] = (),
        expires_at: str | None = None,
    ) -> AppliedConfigWrite:
        """One ordered request consumes one token and one complete apply."""
        reserved = await self.reserve(user_id, changes)
        return await self.apply(reserved, intent=intent, config=config, expires_at=expires_at)


if __name__ == "__main__":
    _worker_main()
