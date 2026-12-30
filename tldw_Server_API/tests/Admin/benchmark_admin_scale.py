"""Measure local admin request latency and traced Python allocations on disposable SQLite.

From the checkout with the project venv activated, run one size per process:
PYTHONPATH="$PWD:$PWD/apps/mcp-unified/src" python tldw_Server_API/tests/Admin/benchmark_admin_scale.py 1000
PYTHONPATH="$PWD:$PWD/apps/mcp-unified/src" python tldw_Server_API/tests/Admin/benchmark_admin_scale.py 10001
"""

import argparse
import asyncio
import csv
import gc
import io
import json
import os
import secrets
import sqlite3
import statistics
import sys
import tempfile
import time
import tracemalloc
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from loguru import logger


def seed(path: Path, size: int) -> tuple[int, int, int]:
    """Extend AuthNZ_SQLite/test_admin_api_key_inventory.py with usage and audit rows."""
    with closing(sqlite3.connect(path)) as db, db:
        owners = [
            db.execute(
                "INSERT INTO users(username,email,password_hash) VALUES (?,?,'fixture')",
                (f"owner{i:05}", f"user{i}@example.test"),
            ).lastrowid
            for i in range(size + 1)
        ]
        org, other = [
            db.execute(
                "INSERT INTO organizations(name,slug,owner_user_id) VALUES (?,?,?)", (name, name, owner)
            ).lastrowid
            for name, owner in (("scope-a", owners[0]), ("scope-b", owners[-1]))
        ]
        db.executemany(
            "INSERT INTO org_members(org_id,user_id) VALUES (?,?)",
            ((org if i < size else other, u) for i, u in enumerate(owners)),
        )
        keys = [
            db.execute(
                "INSERT INTO api_keys(user_id,key_hash,key_prefix,scope,status) VALUES (?,?,?,'read','active')",
                (u, f"fixture-hash-{u}", f"prefix-{u:05}"),
            ).lastrowid
            for u in owners
        ]
        db.executemany(
            "INSERT INTO llm_usage_log(user_id,key_id,total_tokens,total_cost_usd) VALUES (?,?,7,0.12)",
            ((u, k) for u, k in zip(owners, keys) for _ in range(10)),
        )
        db.executemany(
            "INSERT INTO audit_logs(user_id,action,details) VALUES (?,'selected',?)",
            ((u, '{"detail":"' + ("x" * 128) + '"}') for u in owners for _ in range(10)),
        )
        return owners[0], org, other


async def measure(
    client: httpx.AsyncClient, name: str, request: dict, check: Callable[[httpx.Response], None], samples: int = 5
) -> None:
    """Keep validation, GC and allocation tracing outside the latency samples."""

    async def once(profile: bool = False) -> tuple[float, int, int]:
        if profile:
            gc.collect()
            tracemalloc.start()
        try:
            start = time.perf_counter()
            response = await client.request(**request)
            elapsed = (time.perf_counter() - start) * 1000
            peak = tracemalloc.get_traced_memory()[1] if profile else 0
        finally:
            if profile:
                tracemalloc.stop()
        response.raise_for_status()
        check(response)
        return round(elapsed, 2), len(response.content), peak

    warm = await once()
    times = [(await once())[0] for _ in range(samples)]
    peaks = [(await once(True))[2] for _ in range(min(3, samples))]
    print(
        json.dumps(
            {
                "case": name,
                "warmup_ms": warm[0],
                "times_ms": times,
                "median_ms": statistics.median(times),
                "peak_mib": round(max(peaks) / 1048576, 3),
                "response_bytes": warm[1],
            }
        ),
        flush=True,
    )


def check_export(response: httpx.Response, fmt: str, total: int, limit: int) -> None:
    """Verify the download format, total and unique row count outside measurement."""
    if f'.{fmt}"' not in response.headers["Content-Disposition"]:
        raise ValueError("Unexpected file extension")
    if fmt == "json":
        page = response.json()
        if page["total"] != total:
            raise ValueError("Unexpected scoped total")
        rows = page["items"]
    else:
        rows = list(csv.DictReader(io.StringIO(response.text)))
    if len(rows) != limit or len({row["id"] for row in rows}) != limit:
        raise ValueError("Missing or duplicate IDs")


async def exercise(client: httpx.AsyncClient, size: int, actor: int, org: int, other: int) -> None:
    """Use UI page sizes and request shapes with a known outside organization."""
    from functools import partial

    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool

    def inventory(response: httpx.Response) -> None:
        page = response.json()
        if page["total"] != size or len(page["items"]) != 20 or len(page["usage"]) != 20:
            raise ValueError("Unexpected key inventory")
        if any(v["total_tokens"] != 70 for v in page["usage"].values()):
            raise ValueError("Unexpected key usage")

    await measure(
        client,
        "inventory",
        {
            "method": "GET",
            "url": "/api/v1/admin/api-keys/inventory",
            "params": {"org_id": org, "page": 1, "limit": 20, "include_usage": True},
        },
        inventory,
    )

    def audiences(response: httpx.Response) -> None:
        rows = response.json()["items"]
        if [(x["users"], x["requests_24h"]) for x in rows[1:4]] != [(size, 10 * size), (1, 10), (1, 10)]:
            raise ValueError("Unexpected audience totals")

    scopes = [("global", ""), ("org", org), ("org", other), ("user", actor), ("role", "user")]
    body = {"audiences": [{"scope": scope, "scope_id": str(value)} for scope, value in scopes]}
    await measure(
        client, "audiences", {"method": "POST", "url": "/api/v1/resource-governor/audiences", "json": body}, audiences
    )

    for kind, total in [("audit-log", 10 * size), ("users", size)]:
        for fmt, limit in [("json", 1), ("csv", 1000), ("json", 1000)]:
            request = {
                "method": "GET",
                "url": f"/api/v1/admin/{kind}/export",
                "params": {"format": fmt, "org_id": org, "limit": limit, "offset": 0},
            }
            await measure(
                client,
                f"{kind}-{fmt}-{limit}",
                request,
                partial(check_export, fmt=fmt, total=total, limit=limit),
                samples=1 if kind == "users" and limit == 1000 else 5,
            )

    # Count actual reads separately, without replacing the storage implementation.
    calls = 0

    def counted(read):
        async def count(pool, query, *args):
            nonlocal calls
            if "native_chat_quota_reservations" in query:
                calls += 1
            return await read(pool, query, *args)

        return count

    with (
        patch.object(DatabasePool, "fetchone", counted(DatabasePool.fetchone)),
        patch.object(DatabasePool, "fetchall", counted(DatabasePool.fetchall)),
    ):
        for limit in (1, 100, 500, 1000):
            calls = 0
            response = await client.get(
                "/api/v1/admin/users/export", params={"format": "json", "org_id": org, "limit": limit, "offset": 0}
            )
            response.raise_for_status()
            check_export(response, "json", size, limit)
            print(json.dumps({"user_export_rows": limit, "native_ledger_reads": calls}), flush=True)


async def run(path: Path, size: int) -> None:
    """Mount only the admin and Governor routers with an injected fixture principal."""
    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
    from tldw_Server_API.app.api.v1.endpoints import admin, resource_governor
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    reset_settings()
    try:
        pool = await get_db_pool()
        if Path(pool.db_path).resolve() != path:
            raise ValueError("Refusing to seed outside the disposable database")
        ensure_authnz_tables(path)
        actor, org, other = seed(path, size)
        app = FastAPI()
        app.include_router(admin.router, prefix="/api/v1")
        app.include_router(resource_governor.router, prefix="/api/v1")
        principal = AuthPrincipal(kind="user", user_id=actor, roles=["admin"])
        app.dependency_overrides[get_auth_principal] = lambda: principal
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            await exercise(client, size, actor, org, other)
    finally:
        await reset_db_pool()


def main() -> None:
    """Isolate database paths before the application loads its configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owners", type=int, choices=(1000, 10001))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        path = root / "admin.db"
        os.environ.update(
            DATABASE_URL=f"sqlite:///{path}",
            OTEL_SDK_DISABLED="true",
            TEST_MODE="1",
            AUTH_MODE="multi_user",
            JWT_SECRET_KEY=secrets.token_urlsafe(48),
            SYSTEM_OPS_STORE_PATH=str(root / "ops.json"),
            USER_DB_BASE_DIR=str(root / "users"),
            CIRCUIT_BREAKER_REGISTRY_DB_PATH=str(root / "circuit.db"),
            AUDIT_SHARED_DB_PATH=str(root / "audit.db"),
            TLDW_DATA_DIR=str(root),
            LOGURU_LEVEL="ERROR",
        )
        from tldw_Server_API.app.core.Utils import Utils

        with patch.object(Utils, "get_database_dir", return_value=str(root)):
            asyncio.run(run(path, args.owners))


if __name__ == "__main__":
    main()
