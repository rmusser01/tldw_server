"""Bounded, owned child processes for SQLite entitlement mutations."""

import asyncio
import json
import math
import os
import sys
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path
from threading import BoundedSemaphore
from typing import Any, NoReturn

from tldw_Server_API.app.core.DB_Management.evaluation_rate_limit_config_repo import (
    ConfigState,
    RateLimitConfigRepository,
    StoredRateLimitConfig,
)

_PACKAGE_ROOT = Path(__file__).resolve().parents[4]
_slots = BoundedSemaphore(8)
_ready = True


class ConfigProcessError(RuntimeError):
    """The worker did not confirm a durable result."""


def workers_ready() -> bool:
    return _ready


def _fatal() -> NoReturn:
    global _ready
    _ready = False
    os._exit(70)
    raise ConfigProcessError("Worker ownership lost")


class ConfigProcessRunner:
    """Retain ownership through spawn, cancellation and confirmed process exit."""

    def __init__(self, *, timeout: float = 5, terminate_timeout: float = 0.25, kill_timeout: float = 1):
        if not all(math.isfinite(t) and t > 0 for t in (timeout, terminate_timeout, kill_timeout)):
            raise ValueError("Invalid worker deadline")
        self.timeout = timeout
        self.terminate_timeout = terminate_timeout
        self.kill_timeout = kill_timeout

    async def _stop(self, child: asyncio.subprocess.Process) -> None:
        for signal, delay in ((child.terminate, self.terminate_timeout), (child.kill, self.kill_timeout)):
            if child.returncode is not None:
                return
            with suppress(OSError):
                signal()
            try:
                await asyncio.wait_for(child.wait(), delay)
                return
            except (asyncio.TimeoutError, OSError):
                continue
        _fatal()

    async def _cleanup(self, launch: asyncio.Task) -> None:
        try:
            child = await asyncio.wait_for(asyncio.shield(launch), self.kill_timeout)
        except asyncio.TimeoutError:
            _fatal()
        except OSError:
            return
        await self._stop(child)

    async def run(self, operation: str, payload: dict[str, Any]) -> Any:
        data = json.dumps([operation, payload], allow_nan=False).encode()
        if not workers_ready() or not _slots.acquire(blocking=False):
            raise ConfigProcessError("Configuration worker unavailable")
        try:
            launch = asyncio.create_task(
                asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "tldw_Server_API.app.core.Evaluations.rate_limit_config_process",
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    cwd=str(_PACKAGE_ROOT),
                )
            )
            try:

                async def exchange() -> Any:
                    child = await asyncio.shield(launch)
                    output, _ = await child.communicate(data)
                    if child.returncode != 0:
                        raise ConfigProcessError("Configuration worker failed")
                    return json.loads(output)

                return await asyncio.wait_for(exchange(), self.timeout)
            except (OSError, ValueError, asyncio.TimeoutError):
                raise ConfigProcessError("Configuration result unavailable") from None
            finally:
                cleanup = asyncio.create_task(self._cleanup(launch))
                cancelled = False
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        cancelled = True
                if cleanup.cancelled():
                    _fatal()
                cleanup.result()
                if cancelled:
                    raise asyncio.CancelledError
        finally:
            _slots.release()


class ConfigWriteGateway:
    """Only read-only calls may outlive the awaiting coroutine."""

    def __init__(self, db_path: str, *, runner: ConfigProcessRunner | None = None):
        self.repo = RateLimitConfigRepository(db_path)
        self.runner = runner or ConfigProcessRunner()

    async def verify_ready(self) -> None:
        await asyncio.wait_for(asyncio.to_thread(self.repo.verify_ready), self.runner.timeout)

    async def read(self, user_id: str) -> ConfigState:
        return await asyncio.wait_for(asyncio.to_thread(self.repo.read, user_id), self.runner.timeout)

    async def _commit(self, user_id: str, config: StoredRateLimitConfig, n: int | None) -> ConfigState | None:
        result = await self.runner.run(
            "ensure" if n is None else "apply",
            {"path": self.repo.db_path, "user": user_id, "config": asdict(config), "token": n},
        )
        if result is None:
            return None
        try:
            state = ConfigState(
                StoredRateLimitConfig(**result["config"]), result["reserved_generation"], result["applied_generation"]
            )
            if (
                type(state.applied_generation) is int
                and type(state.reserved_generation) is int
                and 0 <= state.applied_generation <= state.reserved_generation
            ):
                if n is None or (state.applied_generation == state.reserved_generation == n and state.config == config):
                    return state
        except (KeyError, TypeError):
            pass
        raise ConfigProcessError("Invalid committed configuration")

    async def write(self, user_id: str, config: StoredRateLimitConfig) -> ConfigState | None:
        n = await self.runner.run("reserve", {"path": self.repo.db_path, "user": user_id})
        if type(n) is not int or n <= 0:
            raise ConfigProcessError("Invalid reservation")
        return await self._commit(user_id, config, n)

    async def ensure(self, user_id: str, free: StoredRateLimitConfig) -> ConfigState | None:
        return await self._commit(user_id, free, None)


def _worker() -> None:
    op, args = json.load(sys.stdin)
    repo = RateLimitConfigRepository(args["path"])
    user = args["user"]
    if op == "reserve":
        json.dump(repo.reserve(user), sys.stdout)
        return
    config = StoredRateLimitConfig(**args["config"])
    if op == "apply":
        state = repo.apply(user, args["token"], config)
    elif op == "ensure":
        state = repo.ensure(user, config)
    else:
        raise ValueError("Unknown operation")
    json.dump(asdict(state) if state else None, sys.stdout)


if __name__ == "__main__":
    _worker()
