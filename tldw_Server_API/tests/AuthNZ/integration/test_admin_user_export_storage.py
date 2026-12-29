"""Standalone admin exports read the native ledger in bounded batches on both backends."""

import csv
import io
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import UUID

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import (
    NativeQuotaOwner,
    NativeQuotaReservationStore,
    NativeQuotaUnavailableError,
)
from tldw_Server_API.app.core.Usage import quota_resolver
from tldw_Server_API.app.services import admin_users_service as admin
from tldw_Server_API.app.services import storage_quota_service as storage

MB = 1 << 20


async def _seed_users(pool: DatabasePool) -> list[int]:
    """Include a filtered-out account and native allocations spanning two batches."""
    writer = VersionedUserWriteGateway("postgres" if pool.pool is not None else "sqlite")
    ids = []
    async with pool.transaction() as conn:
        for i in range(1003):
            name = f"export{i}" if i != 1002 else "unrelated"
            result = await writer.insert_user(
                conn,
                values={
                    "uuid": str(UUID(int=i + 1)),
                    "username": name,
                    "email": f"{name}@example.test",
                    "password_hash": f"fixture-{i}",
                    "role": "admin" if i == 1001 else "user",
                    "is_active": i != 1000,
                    "storage_used_mb": 3 if i in (1, 3) else 0,
                },
            )
            ids.append(result.affected_user_ids[0])
    ledger = NativeQuotaReservationStore(pool)
    for i in (2, 3, 999):
        owner = NativeQuotaOwner(ids[i], "fixture", str(UUID(int=i + 1)))
        await ledger.insert(owner, "part-one", MB)
        await ledger.insert(owner, "part-two", MB // 2)
        await ledger.insert(owner, "released", MB)
        await ledger.release(owner, "released")
    await ledger.insert(NativeQuotaOwner(ids[0], "old", "previous-account"), "stale", MB)
    return ids[:1000]


async def _check_export(pool: DatabasePool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare actual serialized rows with single-account totals and count ledger reads."""
    ids = await _seed_users(pool)
    repo = AuthnzUsersRepo(pool)
    monkeypatch.setattr(AuthnzUsersRepo, "from_pool", AsyncMock(return_value=repo))
    monkeypatch.setattr(storage, "_storage_service", storage.StorageQuotaService(pool))
    monkeypatch.setattr(quota_resolver, "_cache", {})
    monkeypatch.setattr(quota_resolver, "usage_quotas_enabled", lambda: True)

    async def limits(user_id: int) -> dict[str, int]:
        """Simulate distinct effective quotas, including unlimited and zero."""
        return {} if user_id == ids[0] else {storage.STORAGE_QUOTA_KEY: user_id - ids[1]}

    monkeypatch.setattr(quota_resolver, "_load_limits", limits)
    principal = AuthPrincipal(kind="user", user_id=ids[0], roles=["admin"])
    filters = {"role": "user", "is_active": True, "search": "export", "offset": 0}
    users, total = await repo.list_users(**filters, limit=1000)
    assert total == 1000  # nosec B101
    reference = {
        row["id"]: await storage.with_resolved_storage_quota(row) for row in users if row["id"] in (*ids[:4], ids[-1])
    }
    assert [reference[uid]["storage_used_mb"] for uid in ids[:4]] == [0, 3, 1.5, 4.5]  # nosec B101
    assert [reference[uid]["storage_quota_mb"] for uid in ids[:4]] == [None, 0, 1, 2]  # nosec B101
    for fmt in ("csv", "json"):
        for limit, expected_reads in ((1, 1), (1000, 2)):
            with (
                patch.object(pool, "fetchone", wraps=pool.fetchone) as single,
                patch.object(pool, "fetchall", wraps=pool.fetchall) as many,
            ):
                content, _, _ = await admin.export_users(principal, **filters, org_id=None, format=fmt, limit=limit)
            reads = [
                call
                for call in single.call_args_list + many.call_args_list
                if "native_chat_quota_reservations" in call.args[0]
            ]
            assert len(reads) == expected_reads  # nosec B101
            if fmt == "json":
                page = json.loads(content)
                assert page["total"] == total  # nosec B101
                rows = page["items"]
            else:
                rows = list(csv.DictReader(io.StringIO(content)))
            assert [int(row["id"]) for row in rows] == [row["id"] for row in users[:limit]]  # nosec B101
            for row in rows:
                expected = reference.get(int(row["id"]))
                if expected:
                    assert float(row["storage_used_mb"]) == expected["storage_used_mb"]  # nosec B101
                    quota = row["storage_quota_mb"]
                    assert (None if quota in (None, "") else int(quota)) == expected["storage_quota_mb"]  # nosec B101
                    if fmt == "json":
                        for key in ("legacy_storage_used_mb", "native_storage_used_mb"):
                            assert row[key] == expected[key]  # nosec B101

    ledger_read = pool.fetchall

    async def unavailable(query: str, *params: object) -> list:
        """Fail only the ledger query, allowing user selection to finish."""
        if "native_chat_quota_reservations" in query:
            raise RuntimeError("ledger unavailable")
        return await ledger_read(query, *params)

    monkeypatch.setattr(pool, "fetchall", unavailable)
    with pytest.raises(HTTPException) as error:
        await admin.export_users(principal, **filters, org_id=None, format="json", limit=1)
    assert error.value.status_code == 500  # nosec B101
    assert isinstance(error.value.__cause__, NativeQuotaUnavailableError)  # nosec B101

    monkeypatch.setattr(admin.admin_scope_service, "get_admin_org_ids", AsyncMock(return_value=[7]))
    content, _, _ = await admin.export_users(principal, **filters, org_id=8, format="json", limit=1)
    assert json.loads(content)["items"] == []  # nosec B101


@pytest.mark.unit
@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"user_id": 1, "bytes": -1, "count": 1}],
        [{"user_id": 1, "bytes": 0.5, "count": 1}],
        [{"user_id": 1, "bytes": 1, "count": None}],
    ],
)
async def test_incomplete_or_invalid_ledger_is_unavailable(rows: list[dict]) -> None:
    """A missing or malformed aggregate must never turn into a zero total."""
    pool = AsyncMock(spec=DatabasePool)
    pool.fetchall.return_value = rows
    with pytest.raises(NativeQuotaUnavailableError):
        await NativeQuotaReservationStore(pool).usage_by_user([1])


@pytest.mark.integration
async def test_sqlite_export_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the SQLite AuthNZ pool and the export service."""
    pool = DatabasePool(Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{tmp_path}/users.db"))
    await pool.initialize()
    try:
        await _check_export(pool, monkeypatch)
    finally:
        await pool.close()


@pytest.mark.integration
@pytest.mark.postgres
async def test_postgres_export_storage(test_db_pool: DatabasePool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise PostgreSQL UUID matching and decimal aggregates."""
    await _check_export(test_db_pool, monkeypatch)
