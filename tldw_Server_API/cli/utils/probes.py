"""Bound diagnostics in the short-lived evaluations CLI."""

import math
from collections.abc import Callable
from concurrent.futures import Future
from contextvars import copy_context
from threading import Thread
from typing import Any, TypeVar

import click

from tldw_Server_API.cli.utils.config import get_config_value

_T = TypeVar("_T")


def probe_timeout(config: dict[str, Any]) -> float:
    """Read the deployment health budget and reject disabled or unbounded waits."""
    try:
        timeout = float(get_config_value(config, "monitoring.health_checks.timeout_seconds", 5))
    except (ValueError, TypeError, OverflowError):
        timeout = math.nan
    if not math.isfinite(timeout) or timeout <= 0:
        raise click.ClickException("monitoring.health_checks.timeout_seconds must be positive and finite")
    return min(timeout, 30.0)


def bounded(probe: Callable[[], _T], timeout: float) -> _T:
    """Bound even synchronous driver calls that cannot be interrupted by asyncio.

    A daemon worker lets the CLI exit on timeout. The worker owns all handles
    through cleanup, even if the caller has already reported a timeout.
    """
    result: Future[_T] = Future()
    context = copy_context()

    def run() -> None:
        try:
            result.set_result(context.run(probe))
        except BaseException as exc:  # noqa: BLE001 - forward cancellation and errors to the caller
            result.set_exception(exc)

    Thread(target=run, daemon=True, name="evals-cli-probe").start()
    return result.result(timeout=timeout)
