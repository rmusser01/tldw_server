"""Optional database health check for MCP content modules."""

import asyncio
import os
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeVar

from loguru import logger

_DB = TypeVar("_DB")


async def check_ephemeral_database(
    checks: dict[str, bool],
    *,
    client_id: str,
    factory: Callable[..., _DB],
    read: Callable[[_DB], object],
    errors: tuple[type[Exception], ...],
    close: Callable[[_DB], None],
) -> None:
    """Run the entire probe on one thread, including cleanup if the caller leaves."""
    if os.getenv("MCP_HEALTHCHECK_DB_WRITE_TEST", "").lower() not in {"1", "true", "yes"}:
        return

    def probe() -> None:
        # SQLite can create WAL and SHM files alongside the database.
        with TemporaryDirectory(prefix="mcp_health_") as directory:
            db = factory(db_path=str(Path(directory) / "probe.db"), client_id=client_id)
            try:
                read(db)
            finally:
                close(db)

    try:
        await asyncio.to_thread(probe)
    except errors as exc:
        logger.warning("MCP ephemeral database probe failed ({})", type(exc).__name__)
        checks["ephemeral_db_ok"] = False
    else:
        checks["ephemeral_db_ok"] = True
