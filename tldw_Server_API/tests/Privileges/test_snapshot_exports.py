"""Bounded privilege exports and stable snapshot identities on both AuthNZ stores."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import weakref
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
from uuid import UUID

import pytest
import pytest_asyncio
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from tldw_Server_API.app.api.v1.endpoints import privileges
from tldw_Server_API.app.api.v1.schemas.privileges import PrivilegeSnapshotCreateRequest
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.exceptions import TransactionError
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.PrivilegeMaps import snapshots
from tldw_Server_API.app.services.privilege_snapshot_worker import process_snapshot_job

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
_HEADER = {
    "snapshot_id": "snap-20250115-101010",
    "generated_at": datetime(2025, 1, 15, 10, 10, 10, tzinfo=timezone.utc),
    "generated_by": "auditor",
    "target_scope": "org",
    "org_id": "org-a",
    "catalog_version": "test",
    "summary": {"users": 2, "scopes": 1},
}
_EXPORTS = {"json": privileges.export_privilege_snapshot_json, "csv": privileges.export_privilege_snapshot_csv}


@pytest_asyncio.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
async def pool(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[DatabasePool]:
    if request.param == "postgres":
        settings = Settings(AUTH_MODE="multi_user", DATABASE_URL=request.getfixturevalue("pg_temp_db")["dsn"])
    else:
        settings = Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{tmp_path / 'users.db'}")
    database = DatabasePool(settings)
    await database.initialize()
    try:
        assert (database.pool is not None) == (request.param == "postgres")  # nosec B101
        yield database
    finally:
        await database.close()


def _detail(i: int) -> dict[str, Any]:
    return {
        "endpoint": f"/path/{i}",
        "user_id": f"user-{i}",
        "method": "GET",
        "summary": 'café, "東京"\r\nnext line',
        "tags": ["one", "two"],
        "dependencies": [{"id": "a", "module": "m"}, {"id": "b", "module": "n"}],
    }


async def _body(response: StreamingResponse) -> str:
    chunks = [item if isinstance(item, str) else bytes(item).decode() async for item in response.body_iterator]
    return "".join(chunks)


async def _damaged_snapshot(pool: DatabasePool, page_size: int):
    store = snapshots.PrivilegeSnapshotStore(pool)
    sid = _HEADER["snapshot_id"]
    details = [_detail(i) for i in range(8 * page_size + 5)]
    await store.add_snapshot(_HEADER, details)
    legacy = await store.get_snapshot(snapshot_id=sid, page=1, page_size=1)
    assert legacy["snapshot_id"] == sid and legacy["detail"]["items"] == [details[0]]  # nosec B101
    # Skip an entire page, a scalar and a physical gap without losing later records.
    invalid = range(page_size, 2 * page_size)
    scalar, gap = 4 * page_size - 2, 5 * page_size + 3
    await pool.execute(
        "UPDATE privilege_snapshot_details SET row_json = ? WHERE snapshot_id = ? AND row_index BETWEEN ? AND ?",
        ("bad", sid, invalid.start, invalid.stop - 1),
    )
    await pool.execute(
        "UPDATE privilege_snapshot_details SET row_json = ? WHERE snapshot_id = ? AND row_index = ?",
        ("[]", sid, scalar),
    )
    await pool.execute("DELETE FROM privilege_snapshot_details WHERE snapshot_id = ? AND row_index = ?", (sid, gap))
    excluded = {*invalid, scalar, gap}
    return store, [item for i, item in enumerate(details) if i not in excluded]


@pytest.mark.parametrize("pool", [pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
async def test_pre_16_count_pages_over_invalid_snapshot_rows(pool: DatabasePool, monkeypatch: pytest.MonkeyPatch):
    store, expected = await _damaged_snapshot(pool, 7)
    monkeypatch.setattr(snapshots, "EXPORT_PAGE_SIZE", 7)
    fetch = pool.fetchall
    pages = []

    async def track_fetch(query: str, *args: Any) -> list[Any]:
        rows = await fetch(query, *args)
        if "privilege_snapshot_details" in query:
            assert "LIMIT" in query and "OFFSET" not in query
            pages.append(len(rows))
        return rows

    async def server_version(query: str) -> str:
        assert query == "SELECT current_setting('server_version_num')"
        return "150000"

    monkeypatch.setattr(pool, "fetchall", track_fetch)
    monkeypatch.setattr(pool, "fetchval", server_version)
    fallback = await store.prepare_export(snapshot_id=_HEADER["snapshot_id"])
    assert fallback["total_items"] == len(expected)
    assert pages == [7] * 8 + [4]


@pytest.mark.parametrize("fmt", _EXPORTS)
async def test_bounded_ordered_export_skips_invalid_rows(
    pool: DatabasePool, monkeypatch: pytest.MonkeyPatch, fmt: str
) -> None:
    page_size = snapshots.EXPORT_PAGE_SIZE
    assert 5 <= page_size <= 250
    store, expected = await _damaged_snapshot(pool, page_size)
    sid = _HEADER["snapshot_id"]
    fetch = pool.fetchall
    acquire = pool.acquire
    decode = store._decode_detail_json
    pages = []
    active = 0
    live: weakref.WeakValueDictionary[int, Any] = weakref.WeakValueDictionary()

    class Tracked(dict):
        pass

    @asynccontextmanager
    async def track_acquire(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        nonlocal active
        async with acquire(*args, **kwargs) as conn:
            active += 1
            try:
                yield conn
            finally:
                active -= 1

    async def track_fetch(query: str, *args: Any) -> list[Any]:
        rows = await fetch(query, *args)
        if "privilege_snapshot_details" in query:
            assert "LIMIT" in query and "OFFSET" not in query  # nosec B101
            assert len(rows) <= page_size
            pages.append(len(rows))
        return rows

    def track_decode(raw: str) -> dict[str, Any] | None:
        obj = decode(raw)
        if obj is None:
            return None
        result = Tracked(obj)
        live[id(result)] = result
        assert len(live) <= 8  # nosec B101
        return result

    monkeypatch.setattr(pool, "acquire", track_acquire)
    monkeypatch.setattr(pool, "fetchall", track_fetch)
    monkeypatch.setattr(store, "_decode_detail_json", track_decode)
    response = await _EXPORTS[fmt](snapshot_id=sid, principal=None, store=store)
    assert isinstance(response, StreamingResponse)  # nosec B101
    assert response.headers["etag"] == f'W/"{sid}-v{len(expected)}"'  # nosec B101
    assert response.headers["content-disposition"] == f'attachment; filename="privilege-snapshot-{sid}.{fmt}"'  # nosec B101
    before_body = len(pages)
    if pool.pool is None or int(await pool.fetchval("SELECT current_setting('server_version_num')")) >= 160000:
        assert before_body == 0  # nosec B101
    chunks = []
    async for chunk in response.body_iterator:
        if not chunks:
            assert len(pages) == before_body  # nosec B101
        assert active == 0  # nosec B101
        chunks.append(chunk if isinstance(chunk, str) else bytes(chunk).decode())
    assert len(pages) - before_body >= 9 and len(chunks) > 2  # nosec B101
    body = "".join(chunks)
    assert pages[before_body:] == [page_size] * 8 + [4]
    if fmt == "json":
        data = json.loads(body)
        assert data["detail_items"] == expected  # nosec B101
        assert data["total_items"] == len(expected) and data["summary"] == _HEADER["summary"]  # nosec B101
        assert data["generated_at"] == _HEADER["generated_at"].isoformat()  # nosec B101
        assert datetime.fromisoformat(data["metadata"]["exported_at"]).tzinfo  # nosec B101
    else:
        rows = list(csv.DictReader(io.StringIO(body, newline="")))
        assert ",".join(rows[0]) == (  # nosec B101
            "snapshot_id,catalog_version,generated_at,generated_by,target_scope,org_id,team_id,user_id,"
            "endpoint,method,privilege_scope_id,status,blocked_reason,feature_flag_id,sensitivity_tier,"
            "ownership_predicates,dependencies,dependency_modules,rate_limit_class,rate_limit_resources,"
            "source_module,summary,tags"
        )
        assert [row["endpoint"] for row in rows] == [item["endpoint"] for item in expected]  # nosec B101
        assert rows[0]["summary"] == expected[0]["summary"]
        assert (rows[0]["tags"], rows[0]["dependencies"], rows[0]["dependency_modules"]) == ("one;two", "a;b", "m;n")  # nosec B101


@pytest.mark.parametrize("fmt", _EXPORTS)
async def test_export_missing_and_empty(pool: DatabasePool, fmt: str) -> None:
    store = snapshots.PrivilegeSnapshotStore(pool)
    with pytest.raises(HTTPException) as error:
        await _EXPORTS[fmt](snapshot_id="missing", principal=None, store=store)
    assert error.value.status_code == 404  # nosec B101
    await store.add_snapshot(_HEADER, [])
    response = await _EXPORTS[fmt](snapshot_id=_HEADER["snapshot_id"], principal=None, store=store)
    assert response.headers["etag"] == f'W/"{_HEADER["snapshot_id"]}-v0"'  # nosec B101
    body = await _body(response)
    if fmt == "json":
        data = json.loads(body)
        assert data["total_items"] == 0 and data["detail_items"] == []  # nosec B101
    else:
        assert len(body.splitlines()) == 1 and body.startswith("snapshot_id,catalog_version,generated_at,")  # nosec B101


@pytest.mark.parametrize("fmt", _EXPORTS)
async def test_cancelling_detail_read_releases_lease(
    pool: DatabasePool, monkeypatch: pytest.MonkeyPatch, fmt: str
) -> None:
    store = snapshots.PrivilegeSnapshotStore(pool)
    await store.add_snapshot(_HEADER, [_detail(1)])
    response = await _EXPORTS[fmt](snapshot_id=_HEADER["snapshot_id"], principal=None, store=store)
    entered, released = asyncio.Event(), asyncio.Event()

    async def slow_read(*args: Any, **kwargs: Any) -> list[Any]:
        try:
            async with pool.acquire():
                entered.set()
                await asyncio.Event().wait()
        finally:
            released.set()
        return []

    monkeypatch.setattr(pool, "fetchall", slow_read)
    task = asyncio.create_task(_body(response))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert released.is_set()  # nosec B101


async def test_frozen_clock_snapshots_keep_independent_records_and_exports(
    pool: DatabasePool, frozen_snapshot_clock
) -> None:
    store = snapshots.PrivilegeSnapshotStore(pool)
    service = SimpleNamespace(
        catalog=SimpleNamespace(version="test"),
        build_snapshot_summary=AsyncMock(side_effect=[({"users": n, "scopes": n}, [n]) for n in (1, 2)]),
        build_snapshot_detail=lambda users, **kwargs: [_detail(users[0])],
    )
    records = []
    for scope in ("org", "team"):
        records.append(
            await privileges.create_privilege_snapshot(
                payload=PrivilegeSnapshotCreateRequest(target_scope=scope, **{f"{scope}_id": scope}),
                principal=SimpleNamespace(user_id=1),
                service=service,
                store=store,
                request=None,
            )
        )
    assert records[0].generated_at == records[1].generated_at  # nosec B101
    assert records[0].snapshot_id != records[1].snapshot_id  # nosec B101
    for n, record in enumerate(records, 1):
        sid = record.snapshot_id
        assert UUID(sid.removeprefix("snap-")).version == 4  # nosec B101
        saved = await store.get_snapshot(snapshot_id=sid, page=1, page_size=10)
        assert saved["target_scope"] == record.target_scope and saved["summary"]["users"] == n  # nosec B101
        assert saved["detail"]["items"] == [_detail(n)]  # nosec B101
        data = await _body(
            await privileges.export_privilege_snapshot_json(snapshot_id=sid, principal=None, store=store)
        )
        assert json.loads(data)["detail_items"] == [_detail(n)]  # nosec B101
        csv_data = await _body(
            await privileges.export_privilege_snapshot_csv(snapshot_id=sid, principal=None, store=store)
        )
        assert list(csv.DictReader(io.StringIO(csv_data)))[0]["user_id"] == f"user-{n}"  # nosec B101


async def test_worker_redelivery_preserves_the_first_committed_snapshot(pool: DatabasePool) -> None:
    store = snapshots.PrivilegeSnapshotStore(pool)
    service = SimpleNamespace(
        catalog=SimpleNamespace(version="test"),
        build_snapshot_summary=AsyncMock(side_effect=[({"users": n, "scopes": n}, [n]) for n in (1, 2)]),
        build_snapshot_detail=lambda users, **kwargs: [_detail(users[0])],
    )
    payload = {"snapshot_id": "snap-original-job", "target_scope": "org", "org_id": "org-a"}
    sid = await process_snapshot_job(payload=payload, store=store, service=service)
    first = await store.export_snapshot(snapshot_id=sid)
    retry = await process_snapshot_job(payload=payload, store=store, service=service)
    service.build_snapshot_summary.assert_awaited_once()
    assert retry == sid == payload["snapshot_id"]  # nosec B101
    assert await store.export_snapshot(snapshot_id=sid) == first  # nosec B101


async def test_late_worker_cannot_replace_the_first_delivery(pool: DatabasePool) -> None:
    store = snapshots.PrivilegeSnapshotStore(pool)
    sid = _HEADER["snapshot_id"]

    async def finish_first_delivery(**kwargs: Any) -> tuple[dict[str, int], list[int]]:
        await store.add_snapshot(_HEADER, [_detail(1)])
        return {"users": 9, "scopes": 9}, [9]

    service = SimpleNamespace(
        catalog=SimpleNamespace(version="test"),
        build_snapshot_summary=finish_first_delivery,
        build_snapshot_detail=lambda users, **kwargs: [_detail(users[0])],
    )
    payload = {"snapshot_id": sid, "target_scope": "org", "org_id": "org-a"}
    assert await process_snapshot_job(payload=payload, store=store, service=service) == sid  # nosec B101
    committed = await store.export_snapshot(snapshot_id=sid)
    assert committed["detail_items"] == [_detail(1)] and committed["summary"] == _HEADER["summary"]  # nosec B101


async def test_worker_retries_after_detail_failure_rolls_back_header(
    pool: DatabasePool, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = snapshots.PrivilegeSnapshotStore(pool)
    service = SimpleNamespace(
        catalog=SimpleNamespace(version="test"),
        build_snapshot_summary=AsyncMock(return_value=({"users": 1, "scopes": 1}, [1])),
        build_snapshot_detail=lambda users, **kwargs: [_detail(users[0])],
    )
    sid = "snap-recovery"
    payload = {"snapshot_id": sid, "target_scope": "org", "org_id": "org-a"}
    with monkeypatch.context() as fault:
        fault.setattr(store, "_insert_snapshot_details", AsyncMock(side_effect=RuntimeError("injected failure")))
        with pytest.raises(TransactionError):
            await process_snapshot_job(payload=payload, store=store, service=service)
    assert await store.get_snapshot_header(snapshot_id=sid) is None  # nosec B101
    assert await process_snapshot_job(payload=payload, store=store, service=service) == sid  # nosec B101
    saved = await store.export_snapshot(snapshot_id=sid)
    assert saved["detail_items"] == [_detail(1)]  # nosec B101
