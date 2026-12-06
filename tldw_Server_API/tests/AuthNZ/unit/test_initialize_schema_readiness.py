from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.AuthNZ import initialize, rbac_seed

pytestmark = pytest.mark.unit


def _reset_schema_ensure_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(initialize, "_SCHEMA_ENSURED_KEYS", set())
    monkeypatch.setattr(initialize, "_SCHEMA_ENSURE_LOCK", asyncio.Lock())


@pytest.mark.asyncio
async def test_sqlite_schema_readiness_failure_propagates_without_caching(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "readiness-failure.db"
    pool = SimpleNamespace(pool=None, _sqlite_fs_path=db_path)
    calls: list[Path] = []
    _reset_schema_ensure_state(monkeypatch)

    async def _get_db_pool() -> object:
        return pool

    def _fail_readiness(path: Path) -> None:
        calls.append(path)
        raise RuntimeError("profile_version readiness validation failed")

    monkeypatch.setattr(initialize, "get_db_pool", _get_db_pool)
    monkeypatch.setattr(initialize, "ensure_authnz_tables", _fail_readiness)

    with pytest.raises(RuntimeError, match="profile_version"):
        await initialize.ensure_authnz_schema_ready_once()

    assert calls == [db_path]
    assert str(db_path) not in initialize._SCHEMA_ENSURED_KEYS


@pytest.mark.asyncio
async def test_sqlite_schema_readiness_retries_then_caches_only_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "readiness-retry.db"

    # Since da2fb8e3b7 the key is only cached once the baseline RBAC seed also
    # succeeds, so the fake pool must support the seed's transaction.
    @contextlib.asynccontextmanager
    async def _transaction():
        yield SimpleNamespace()

    async def _noop_seed(*_args, **_kwargs) -> None:
        return None

    pool = SimpleNamespace(pool=None, _sqlite_fs_path=db_path, transaction=_transaction)
    calls: list[Path] = []
    _reset_schema_ensure_state(monkeypatch)
    monkeypatch.setattr(rbac_seed, "ensure_baseline_rbac_seed", _noop_seed)

    async def _get_db_pool() -> object:
        return pool

    def _ensure_on_retry(path: Path) -> None:
        calls.append(path)
        if len(calls) == 1:
            raise RuntimeError("profile_version readiness validation failed")

    monkeypatch.setattr(initialize, "get_db_pool", _get_db_pool)
    monkeypatch.setattr(initialize, "ensure_authnz_tables", _ensure_on_retry)

    with pytest.raises(RuntimeError, match="profile_version"):
        await initialize.ensure_authnz_schema_ready_once()
    await asyncio.gather(*(initialize.ensure_authnz_schema_ready_once() for _ in range(4)))

    assert calls == [db_path, db_path]
    assert str(db_path) in initialize._SCHEMA_ENSURED_KEYS

    second_path = tmp_path / "second.db"
    pool._sqlite_fs_path = second_path
    await initialize.ensure_authnz_schema_ready_once()
    assert calls == [db_path, db_path, second_path]

    pool.pool = object()
    pool._sqlite_fs_path = tmp_path / "postgres-placeholder.db"
    await initialize.ensure_authnz_schema_ready_once()
    pool.pool = None
    pool._sqlite_fs_path = ":memory:"
    with pytest.raises(RuntimeError, match="in-memory"):
        await initialize.ensure_authnz_schema_ready_once()
    expected_paths = {str(db_path), str(second_path)}
    assert expected_paths == initialize._SCHEMA_ENSURED_KEYS
    assert calls == [db_path, db_path, second_path]


@pytest.mark.asyncio
async def test_schema_pool_acquisition_failure_propagates_without_caching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _reset_schema_ensure_state(monkeypatch)

    async def _fail_pool_acquisition() -> object:
        raise RuntimeError("pool is not configured yet")

    monkeypatch.setattr(initialize, "get_db_pool", _fail_pool_acquisition)

    with pytest.raises(RuntimeError, match="pool is not configured yet"):
        await initialize.ensure_authnz_schema_ready_once()

    assert set() == initialize._SCHEMA_ENSURED_KEYS


@pytest.mark.asyncio
async def test_schema_target_inspection_failure_propagates_without_caching(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "inspection-retry.db"
    _reset_schema_ensure_state(monkeypatch)

    class _InspectionFailurePool:
        _sqlite_fs_path = db_path

        @property
        def pool(self) -> object:
            raise RuntimeError("backend inspection unavailable")

    async def _get_db_pool() -> object:
        return _InspectionFailurePool()

    monkeypatch.setattr(initialize, "get_db_pool", _get_db_pool)

    with pytest.raises(RuntimeError, match="backend inspection unavailable"):
        await initialize.ensure_authnz_schema_ready_once()

    assert str(db_path) not in initialize._SCHEMA_ENSURED_KEYS


@pytest.mark.asyncio
async def test_sqlite_schema_readiness_rejects_missing_database_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _reset_schema_ensure_state(monkeypatch)

    async def _get_db_pool() -> object:
        return SimpleNamespace(pool=None)

    monkeypatch.setattr(initialize, "get_db_pool", _get_db_pool)

    with pytest.raises(RuntimeError, match="database target"):
        await initialize.ensure_authnz_schema_ready_once()

    assert set() == initialize._SCHEMA_ENSURED_KEYS
