"""Reload regressions exercising the AuthNZ policy reader and legacy store shape."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.Resource_Governance import authnz_policy_store
from tldw_Server_API.app.core.Resource_Governance.authnz_policy_store import AuthNZPolicyStore
from tldw_Server_API.app.core.Resource_Governance.policy_admin import AuthNZPolicyAdmin
from tldw_Server_API.app.core.Resource_Governance.policy_loader import PolicyLoader
from tldw_Server_API.app.core.Resource_Governance.seed_helpers import (
    seed_rg_policies_postgres,
    seed_rg_policies_sqlite,
)

pytestmark = pytest.mark.asyncio


@pytest.fixture
async def sqlite_pool(tmp_path: Path) -> AsyncIterator[DatabasePool]:
    settings = get_settings().model_copy(
        update={"AUTH_MODE": "single_user", "DATABASE_URL": f"sqlite:///{tmp_path / 'policies.db'}"}
    )
    pool = DatabasePool(settings=settings)
    try:
        await pool.initialize()
        yield pool
    finally:
        await pool.close()


async def _exercise_polling(pool: DatabasePool, path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seed = seed_rg_policies_postgres if pool.pool is not None else seed_rg_policies_sqlite
    now = datetime.now(timezone.utc)
    await seed(
        pool,
        [
            {"id": "high", "version": 100, "updated_at": now, "payload": {"value": "x" * 50000}},
            {"id": "low", "version": 1, "updated_at": now, "payload": {"rpm": 4}},
            {"id": "route_map", "updated_at": now, "payload": {"by_tag": {"a": "low", "b": "high"}}},
        ],
    )
    path.write_text("route_map: {by_tag: {a: high}}", encoding="utf-8")
    os.utime(path, (2_000_000_000, 2_000_000_000))
    store = AuthNZPolicyStore(pool)
    loader = PolicyLoader(path, store=store)
    reads = AsyncMock(wraps=pool.fetchall)
    monkeypatch.setattr(pool, "fetchall", reads)
    initial = await loader.load_once()
    assert initial.route_map["by_tag"] == {"a": "high", "b": "high"}
    reads.reset_mock()
    await loader._maybe_reload()
    assert loader.get_snapshot() is initial
    reads.assert_not_awaited()
    assert len(await store.get_policy_revision()) == 32

    # Neither the highest version nor the YAML timestamp changes.
    admin = AuthNZPolicyAdmin(db_pool=pool)
    await admin.upsert_policy("low", {"rpm": 9})
    await loader._maybe_reload()
    assert loader.get_policy("low") == {"rpm": 9}
    reads.assert_awaited_once()
    await admin.delete_policy("low")
    await loader._maybe_reload()
    assert loader.get_policy("low") is None

    # Replace and remove the overlay with the database clock ahead of it.
    reads.reset_mock()
    path.write_text("route_map: {by_tag: {a: file}}", encoding="utf-8")
    os.utime(path, (10, 10))
    await loader._maybe_reload()
    assert loader.get_snapshot().route_map["by_tag"] == {"a": "file", "b": "high"}
    reads.assert_not_awaited()
    path.unlink()
    await loader._maybe_reload()
    assert loader.get_snapshot().route_map["by_tag"] == {"a": "low", "b": "high"}
    reads.assert_not_awaited()

    await admin.delete_policy("high")
    await admin.delete_policy("route_map")
    await loader._maybe_reload()
    empty = loader.get_snapshot()
    assert empty.policies == empty.route_map == {}
    await loader._maybe_reload()
    assert loader.get_snapshot() is empty


async def test_sqlite_reloads_only_changed_inputs(
    sqlite_pool: DatabasePool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _exercise_polling(sqlite_pool, tmp_path / "policy.yaml", monkeypatch)


async def test_postgres_reloads_only_changed_inputs(
    test_db_pool: DatabasePool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _exercise_polling(test_db_pool, tmp_path / "policy.yaml", monkeypatch)


@pytest.mark.parametrize("failure", ["pool", "rows"])
async def test_failed_read_keeps_snapshot_and_retries(
    sqlite_pool: DatabasePool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    admin = AuthNZPolicyAdmin(db_pool=sqlite_pool)
    await admin.upsert_policy("route_map", {"by_tag": {"a": "low"}})
    await admin.upsert_policy("low", {"rpm": 1})
    monkeypatch.setattr(authnz_policy_store, "get_db_pool", AsyncMock(return_value=sqlite_pool))
    loader = PolicyLoader(tmp_path / "none", store=AuthNZPolicyStore())
    published = []
    loader.add_on_change(published.append)
    original = await loader.load_once()
    await admin.upsert_policy("low", {"rpm": 2})
    with monkeypatch.context() as ctx:
        broken = AsyncMock(side_effect=ConnectionError("temporarily unavailable"))
        if failure == "pool":
            ctx.setattr(authnz_policy_store, "get_db_pool", broken)
        else:
            ctx.setattr(sqlite_pool, "fetchall", broken)
        await loader._maybe_reload()
        assert loader.get_snapshot() is original
        assert published == [original]
        with pytest.raises(ConnectionError):
            await loader.load_once()
    await loader._maybe_reload()
    assert loader.get_policy("low") == {"rpm": 2}
    assert len(published) == 2


async def test_legacy_store_publishes_the_observed_change_once(tmp_path: Path) -> None:
    class Legacy:
        async def get_latest_policy(self):
            return await read()

    read = AsyncMock(side_effect=[(1, {}, {}, 7.0), (2, {"a": {}}, {}, 7.0)])
    loader = PolicyLoader(tmp_path / "none", store=Legacy())
    await loader.load_once()
    await loader._maybe_reload()
    assert read.await_count == 2
    assert loader.get_policy("a") == {}


async def test_unseeded_sqlite_can_start_but_losing_a_live_table_keeps_policies(
    sqlite_pool: DatabasePool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "overlay.yaml"
    path.write_text("route_map: {by_tag: {a: low}}", encoding="utf-8")
    loader = PolicyLoader(path, store=AuthNZPolicyStore(sqlite_pool))
    initial = await loader.load_once()
    assert initial.route_map == {"by_tag": {"a": "low"}}
    await AuthNZPolicyAdmin(db_pool=sqlite_pool).upsert_policy("low", {"rpm": 3})
    await loader._maybe_reload()
    published = loader.get_snapshot()
    assert published.policies == {"low": {"rpm": 3}}
    monkeypatch.setattr(
        authnz_policy_store,
        "read_policy_revision",
        AsyncMock(side_effect=sqlite3.OperationalError("no such table: rg_policies")),
    )
    await loader._maybe_reload()
    assert loader.get_snapshot() is published


async def test_invalid_overlay_does_not_acknowledge_db_update(sqlite_pool: DatabasePool, tmp_path: Path) -> None:
    admin = AuthNZPolicyAdmin(db_pool=sqlite_pool)
    await admin.upsert_policy("low", {"rpm": 1})
    path = tmp_path / "overlay.yaml"
    loader = PolicyLoader(path, store=AuthNZPolicyStore(sqlite_pool))
    initial = await loader.load_once()
    await admin.upsert_policy("low", {"rpm": 2})
    path.write_text("route_map: [", encoding="utf-8")
    await loader._maybe_reload()
    assert loader.get_snapshot() is initial
    path.unlink()
    await loader._maybe_reload()
    assert loader.get_policy("low") == {"rpm": 2}


async def test_policy_change_between_revision_and_read_is_not_cached_under_old_revision(tmp_path: Path) -> None:
    class ChangingStore:
        revision = b"initial"
        body: dict[str, dict] = {"first": {}}
        replace_during_read = False

        async def get_policy_revision(self) -> bytes:
            return self.revision

        async def get_latest_policy(self):
            if self.replace_during_read:
                self.replace_during_read = False
                self.revision = b"replacement"
                self.body = {"second": {}}
            return 1, self.body, {}, 10.0

    store = ChangingStore()
    loader = PolicyLoader(tmp_path / "none", store=store)
    await loader.load_once()
    store.revision = b"empty"
    store.replace_during_read = True
    await loader._maybe_reload()
    # The temporary new row was removed before the following tick.
    store.revision = b"empty"
    store.body = {}
    await loader._maybe_reload()
    assert loader.get_snapshot().policies == {}


async def test_forced_reload_retries_and_publishes_fresh_policy_on_concurrent_write(tmp_path: Path) -> None:
    class RacingStore:
        def __init__(self, *, always_race: bool = False) -> None:
            self.revision = b"v1"
            self.body: dict[str, dict] = {"first": {}}
            self.race_once = not always_race
            self.always_race = always_race
            self.counter = 1

        async def get_policy_revision(self) -> bytes:
            return self.revision

        async def get_latest_policy(self):
            if self.always_race or self.race_once:
                self.race_once = False
                self.counter += 1
                self.revision = f"v{self.counter}".encode()
                self.body = {f"p{self.counter}": {}}
            return 1, dict(self.body), {}, 10.0

    # Transient concurrent write: load_once retries and publishes fresh policy with cached revision.
    transient = RacingStore(always_race=False)
    loader = PolicyLoader(tmp_path / "none", store=transient)
    await loader.load_once()
    assert loader.get_snapshot().policies == {"p2": {}}
    transient.race_once = True
    snap = await loader.load_once()
    assert snap.policies == {"p3": {}}

    # Persistent concurrent writes: load_once still publishes fresh data rather than stale snapshot.
    persistent = RacingStore(always_race=True)
    loader2 = PolicyLoader(tmp_path / "none", store=persistent)
    first = await loader2.load_once()
    second = await loader2.load_once()
    assert second is not first
    assert second.policies != first.policies


async def test_db_and_yaml_errors_wrap_as_noncritical_for_endpoint_and_startup_callers(
    sqlite_pool: DatabasePool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Raw DB driver and YAML errors wrap into RuntimeError/ValueError caught by callers."""
    import asyncpg

    from tldw_Server_API.app.api.v1.endpoints.resource_governor import _RG_ENDPOINT_NONCRITICAL_EXCEPTIONS
    from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError as AuthNZDatabaseError
    from tldw_Server_API.app.services.startup_resource_governor import (
        _IMPORT_EXCEPTIONS,
        _STARTUP_GUARD_EXCEPTIONS,
    )

    store = AuthNZPolicyStore(sqlite_pool)
    for err in (
        sqlite3.OperationalError("database is locked"),
        asyncpg.PostgresError("pg unavailable"),
        asyncpg.InterfaceError("connection closed"),
        AuthNZDatabaseError("pool failed"),
    ):
        with monkeypatch.context() as ctx:
            ctx.setattr(authnz_policy_store, "read_policy_revision", AsyncMock(side_effect=err))
            with pytest.raises(RuntimeError) as exc_info:
                await store.get_policy_revision()
            assert isinstance(exc_info.value, _RG_ENDPOINT_NONCRITICAL_EXCEPTIONS)
            assert isinstance(exc_info.value, _STARTUP_GUARD_EXCEPTIONS)
            assert isinstance(exc_info.value, _IMPORT_EXCEPTIONS)

        with monkeypatch.context() as ctx:
            ctx.setattr(sqlite_pool, "fetchall", AsyncMock(side_effect=err))
            with pytest.raises(RuntimeError) as exc_info:
                await store.get_latest_policy()
            assert isinstance(exc_info.value, _RG_ENDPOINT_NONCRITICAL_EXCEPTIONS)
            assert isinstance(exc_info.value, _STARTUP_GUARD_EXCEPTIONS)
            assert isinstance(exc_info.value, _IMPORT_EXCEPTIONS)

    # Also verify AuthNZPolicyStore() with no injected pool wraps get_db_pool() failures.
    default_store = AuthNZPolicyStore()
    with monkeypatch.context() as ctx:
        ctx.setattr(
            authnz_policy_store,
            "get_db_pool",
            AsyncMock(side_effect=AuthNZDatabaseError("pool init failed")),
        )
        with pytest.raises(RuntimeError) as exc_info:
            await default_store.get_policy_revision()
        assert isinstance(exc_info.value, _RG_ENDPOINT_NONCRITICAL_EXCEPTIONS)
        with pytest.raises(RuntimeError) as exc_info:
            await default_store.get_latest_policy()
        assert isinstance(exc_info.value, _RG_ENDPOINT_NONCRITICAL_EXCEPTIONS)

    bad_yaml = tmp_path / "broken.yaml"
    bad_yaml.write_text("route_map: [", encoding="utf-8")
    loader = PolicyLoader(bad_yaml, store=AuthNZPolicyStore(sqlite_pool))
    with pytest.raises(ValueError) as exc_info:
        await loader.load_once()
    assert isinstance(exc_info.value, _RG_ENDPOINT_NONCRITICAL_EXCEPTIONS)
    assert isinstance(exc_info.value, _STARTUP_GUARD_EXCEPTIONS)
    assert isinstance(exc_info.value, _IMPORT_EXCEPTIONS)
