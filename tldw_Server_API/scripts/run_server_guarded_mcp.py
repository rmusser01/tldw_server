"""Production launcher for Uvicorn's guarded MCP WebSocket protocol."""

from __future__ import annotations

import argparse
import asyncio
import os
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import uvicorn


class GuardedWebSocket(asyncio.Protocol):
    """Defer MCP imports until after Uvicorn starts the spawned worker heartbeat."""

    def __new__(cls, *args: Any, **kwargs: Any):
        from tldw_Server_API.app.core.MCP_unified.transport.guarded_slides_websocket import (
            GuardedSlidesWebSocketProtocol,
        )

        return GuardedSlidesWebSocketProtocol(*args, **kwargs)


guarded_websocket = GuardedWebSocket


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--host",
        default=os.getenv("HOST", "0.0.0.0"),  # nosec
    )
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.getenv("UVICORN_WORKERS", "1")),
    )
    parser.add_argument("--log-level", default=os.getenv("LOG_LEVEL", "info"))
    parser.add_argument(
        "--proxy-headers",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--forwarded-allow-ips",
        default=os.getenv("FORWARDED_ALLOW_IPS", "127.0.0.1"),
    )
    return parser


@contextmanager
def _shared_metrics_dir(workers: int) -> Iterator[None]:
    """Give several workers one private directory to add up their Prometheus counters (ADR-375)."""
    name = "TLDW_METRICS_WORKER_DIR"  # worker_snapshots.WORKER_DIR_ENV; importing it here would load the app
    if workers < 2 or os.getenv(name):
        yield
        return
    with tempfile.TemporaryDirectory(prefix="tldw-metrics-", ignore_cleanup_errors=True) as directory:
        os.environ[name] = directory
        try:
            yield
        finally:
            del os.environ[name]


def main(argv: Sequence[str] | None = None) -> None:
    """Parse supported deployment options and start the guarded server."""

    args = _parser().parse_args(argv)
    with _shared_metrics_dir(args.workers):
        _run(args)


def _run(args: argparse.Namespace) -> None:
    uvicorn.run(
        "tldw_Server_API.app.main:app",
        host=args.host,
        port=args.port,
        workers=args.workers,
        # A failed lifespan must not be mistaken for an application without one.
        lifespan="on",
        log_level=args.log_level,
        proxy_headers=args.proxy_headers,
        forwarded_allow_ips=args.forwarded_allow_ips,
        ws=guarded_websocket,
        ws_per_message_deflate=False,
    )


if __name__ == "__main__":
    main()
