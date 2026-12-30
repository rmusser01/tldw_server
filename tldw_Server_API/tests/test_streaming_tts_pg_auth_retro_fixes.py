"""Regression tests for retro Important findings in PRs #5234, #5461, #4800, and #4786."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.AuthNZ.workspace_integration_schema import (
    _WORKSPACE_INTEGRATION_COLUMNS,
    _WORKSPACE_INTEGRATION_INDEXES,
    _WORKSPACE_INTEGRATION_UNIQUE_KEYS,
    validate_workspace_integration_schema_pg,
)
from tldw_Server_API.app.core.Chat import streaming_utils
from tldw_Server_API.app.core.DB_Management.admin_storage import validate_admin_storage_pg
from tldw_Server_API.app.core.exceptions import SchemaReadinessError
from tldw_Server_API.app.core.Infrastructure.provider_registry import ProviderRegistryBase
from tldw_Server_API.app.core.TTS.adapter_registry import TTSAdapterRegistry
from tldw_Server_API.app.core.TTS.adapters.base import (
    AudioFormat,
    ProviderStatus,
    TTSAdapter,
    TTSCapabilities,
    TTSRequest,
    TTSResponse,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# PR #5234: streaming_utils resistant-reader settlement, drain headroom, _close_once
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resistant_reader_timeout_saves_partial_and_emits_message_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(streaming_utils, "STREAM_TASK_CANCEL_DRAIN_SECONDS", 0.02)
    monkeypatch.setattr(streaming_utils, "STREAM_CLEANUP_TIMEOUT_SECONDS", 0.02)

    release_reader = asyncio.Event()
    saved_partials: list[str] = []

    class _ResistantAsyncStream:
        def __init__(self) -> None:
            self._emitted = False

        def __aiter__(self) -> _ResistantAsyncStream:
            return self

        async def __anext__(self) -> str:
            if not self._emitted:
                self._emitted = True
                return 'data: {"choices":[{"delta":{"content":"hello partial"}}]}\n\n'
            # Resist cancellation so the watchdog hits the resistant-reader branch.
            while not release_reader.is_set():
                try:
                    await asyncio.sleep(0.05)
                except asyncio.CancelledError:
                    await asyncio.sleep(0.2)
            raise StopAsyncIteration

        async def aclose(self) -> None:
            return None

    async def _partial_save(text: str, *, generation: Any = None) -> str:
        saved_partials.append(text)
        return "msg-partial-5234"

    frames: list[str] = []
    try:
        async for frame in streaming_utils.create_streaming_response_with_timeout(
            _ResistantAsyncStream(),
            conversation_id="conv-5234",
            model_name="test-model",
            idle_timeout=0.04,
            heartbeat_interval=0,
            partial_save_callback=_partial_save,
        ):
            frames.append(frame)
    finally:
        release_reader.set()

    assert saved_partials == ["hello partial"]
    end_frames = [f for f in frames if "event: stream_end" in f]
    assert len(end_frames) == 1
    data_line = next(line for line in end_frames[0].splitlines() if line.startswith("data: "))
    payload = json.loads(data_line[len("data: ") :])
    assert payload.get("tldw_message_id") == "msg-partial-5234"


@pytest.mark.asyncio
async def test_cooperative_slow_aclose_not_misclassified_as_resistant(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(streaming_utils, "STREAM_TASK_CANCEL_DRAIN_SECONDS", 0.02)
    monkeypatch.setattr(streaming_utils, "STREAM_CLEANUP_TIMEOUT_SECONDS", 0.06)

    aclose_finished = asyncio.Event()
    saved_partials: list[str] = []
    handler_cancel_called = False
    orig_cancel = streaming_utils.StreamingResponseHandler.cancel

    def _spy_cancel(self: Any) -> Any:
        nonlocal handler_cancel_called
        handler_cancel_called = True
        return orig_cancel(self)

    monkeypatch.setattr(streaming_utils.StreamingResponseHandler, "cancel", _spy_cancel)

    class _SlowCooperativeStream:
        def __init__(self) -> None:
            self._emitted = False

        def __aiter__(self) -> _SlowCooperativeStream:
            return self

        async def __anext__(self) -> str:
            if not self._emitted:
                self._emitted = True
                return 'data: {"choices":[{"delta":{"content":"coop"}}]}\n\n'
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                # Cooperative unwind before aclose: 0.045s + 0.05s aclose = 0.095s
                # (> old DRAIN+CLEANUP=0.08s, < new DRAIN+2*CLEANUP=0.14s).
                await asyncio.sleep(0.045)
                raise
            raise StopAsyncIteration

        async def aclose(self) -> None:
            await asyncio.sleep(0.05)
            aclose_finished.set()

    async def _partial_save(text: str, *, generation: Any = None) -> str:
        saved_partials.append(text)
        return "msg-coop-5234"

    frames: list[str] = []
    async for frame in streaming_utils.create_streaming_response_with_timeout(
        _SlowCooperativeStream(),
        conversation_id="conv-coop-5234",
        model_name="test-model",
        idle_timeout=0.04,
        heartbeat_interval=0,
        partial_save_callback=_partial_save,
    ):
        frames.append(frame)

    assert aclose_finished.is_set()
    assert handler_cancel_called is False
    assert saved_partials == ["coop"]
    end_frames = [f for f in frames if "event: stream_end" in f]
    assert len(end_frames) == 1
    assert "msg-coop-5234" in end_frames[0]


@pytest.mark.asyncio
async def test_bridged_sync_generator_wrapper_closes_after_generator_already_executing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(streaming_utils, "STREAM_CLEANUP_TIMEOUT_SECONDS", 0.25)

    in_next = threading.Event()
    release_next = threading.Event()
    generator_closed = threading.Event()

    def _raw_gen():
        try:
            yield 'data: {"choices":[{"delta":{"content":"first"}}]}\n\n'
            in_next.set()
            release_next.wait(timeout=1.0)
            yield 'data: {"choices":[{"delta":{"content":"second"}}]}\n\n'
        finally:
            generator_closed.set()

    class _GeneratorWrapper:
        """Non-generator wrapper whose close() raises ValueError while next() is executing."""

        def __init__(self, gen: Any) -> None:
            self._gen = gen

        def __iter__(self) -> _GeneratorWrapper:
            return self

        def __next__(self) -> str:
            return next(self._gen)

        def close(self) -> None:
            self._gen.close()

    wrapper = _GeneratorWrapper(_raw_gen())
    bridge = streaming_utils._async_iter_sync_stream(wrapper)
    first = await bridge.__anext__()
    assert "first" in first

    # Wait until the worker thread is actively inside _raw_gen's next().
    deadline = time.monotonic() + 1.0
    while not in_next.is_set() and time.monotonic() < deadline:
        await asyncio.sleep(0.005)
    assert in_next.is_set()

    # Release the generator shortly after aclose() triggers sync-stream-interrupt.
    async def _release_soon() -> None:
        await asyncio.sleep(0.03)
        release_next.set()

    releaser = asyncio.create_task(_release_soon())
    try:
        await bridge.aclose()
        await releaser
    finally:
        release_next.set()

    assert generator_closed.wait(timeout=1.0), "Wrapped generator was never closed after ValueError(generator already executing)"


# ---------------------------------------------------------------------------
# PR #5461: ProviderRegistryBase sync/async disposal & TTSAdapterRegistry wiring
# ---------------------------------------------------------------------------


def test_provider_registry_sync_get_adapter_disposes_on_post_materialization_and_live_disable() -> None:
    disposed: list[tuple[str, Any]] = []
    enabled = {"flag": True}

    def _materialize(name: str, _spec: Any) -> dict[str, Any]:
        adapter = {"name": name, "closed": False}
        # Disable provider while materialization is in progress.
        enabled["flag"] = False
        return adapter

    def _dispose(name: str, adapter: dict[str, Any]) -> None:
        adapter["closed"] = True
        disposed.append((name, adapter))

    registry: ProviderRegistryBase[dict[str, Any]] = ProviderRegistryBase(
        adapter_materializer=_materialize,
        adapter_disposer=_dispose,
        provider_enabled_callback=lambda _k: enabled["flag"],
    )
    registry.register_adapter("demo", object)

    assert registry.get_adapter("demo") is None
    assert len(disposed) == 1
    assert disposed[0][0] == "demo"
    assert disposed[0][1]["closed"] is True

    # Also test live-disable eviction of a previously cached adapter.
    disposed.clear()
    enabled["flag"] = True
    registry2: ProviderRegistryBase[dict[str, Any]] = ProviderRegistryBase(
        adapter_materializer=lambda name, _spec: {"name": name, "closed": False},
        adapter_disposer=_dispose,
        provider_enabled_callback=lambda _k: enabled["flag"],
    )
    registry2.register_adapter("demo", object)
    cached = registry2.get_adapter("demo")
    assert cached is not None
    enabled["flag"] = False
    assert registry2.get_adapter("demo") is None
    assert len(disposed) == 1
    assert disposed[0][1] is cached
    assert cached["closed"] is True


class _DummyTTSAdapter(TTSAdapter):
    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config or {})
        self.closed = False
        self.close_count = 0

    async def initialize(self) -> bool:
        self._initialized = True
        self._status = ProviderStatus.AVAILABLE
        return True

    async def generate(self, request: TTSRequest) -> TTSResponse:
        raise NotImplementedError

    async def get_capabilities(self) -> TTSCapabilities:
        return TTSCapabilities(
            provider_name="dummy",
            supported_languages={"en"},
            supported_voices=[],
            supported_formats={AudioFormat.MP3},
            max_text_length=1000,
            supports_streaming=False,
        )

    async def close(self) -> None:
        self.closed = True
        self.close_count += 1
        self._initialized = False
        self._status = ProviderStatus.NOT_CONFIGURED


@pytest.mark.asyncio
async def test_tts_adapter_registry_disposes_cached_and_in_flight_adapters_on_live_disable() -> None:
    cfg: dict[str, Any] = {
        "providers": {
            "openai": {"enabled": True},
            "pocket_tts": {"enabled": True},
        }
    }
    registry = TTSAdapterRegistry(config=cfg, include_defaults=False)
    registry.register_adapter("openai", _DummyTTSAdapter)
    registry.register_adapter("pocket_tts", _DummyTTSAdapter)

    adapter = await registry.get_adapter("openai")
    assert isinstance(adapter, _DummyTTSAdapter)
    assert "openai" in registry._adapters
    assert adapter.close_count == 0

    # Live-disable in config; next get_adapter must evict, close once, and remove stale _adapters entry.
    cfg["providers"]["openai"]["enabled"] = False
    assert await registry.get_adapter("openai") is None
    assert adapter.close_count == 1
    assert "openai" not in registry._adapters
    assert "openai" not in registry._initialized_providers

    # Underscore-named provider must resolve hyphenated base key back to pocket_tts and close once.
    pocket_adapter = await registry.get_adapter("pocket_tts")
    assert isinstance(pocket_adapter, _DummyTTSAdapter)
    assert "pocket_tts" in registry._adapters
    cfg["providers"]["pocket_tts"]["enabled"] = False
    assert await registry.get_adapter("pocket_tts") is None
    assert pocket_adapter.close_count == 1
    assert "pocket_tts" not in registry._adapters
    assert "pocket_tts" not in registry._initialized_providers

    # In-flight disable during materialization must also dispose the newly created adapter once.
    cfg["providers"]["openai"]["enabled"] = True
    created_in_flight: list[_DummyTTSAdapter] = []

    class _DisableMidInitAdapter(_DummyTTSAdapter):
        async def initialize(self) -> bool:
            created_in_flight.append(self)
            cfg["providers"]["openai"]["enabled"] = False
            return await super().initialize()

    registry.register_adapter("openai", _DisableMidInitAdapter)
    assert await registry.get_adapter("openai") is None
    assert len(created_in_flight) == 1
    assert created_in_flight[0].close_count == 1
    assert "openai" not in registry._adapters


def test_sync_provider_registry_reenable_race_does_not_raise_unbound_local() -> None:
    calls = 0

    def _toggle_enabled(_name: str) -> bool:
        nonlocal calls
        calls += 1
        # Disabled on first check, re-enabled if checked again without honoring disabled_before_init.
        return calls > 1

    registry: ProviderRegistryBase[object] = ProviderRegistryBase(
        adapter_materializer=lambda _name, _spec: object(),
        provider_enabled_callback=_toggle_enabled,
    )
    registry.register_adapter("demo", object)
    assert registry.get_adapter("demo") is None
    assert calls == 1


# ---------------------------------------------------------------------------
# PR #4800 & #4786: non-owner PG serving schema validation
# ---------------------------------------------------------------------------


class _FakeCatalogConn:
    def __init__(self, columns: list[dict[str, Any]], indexes: list[dict[str, Any]]) -> None:
        self._columns = columns
        self._indexes = indexes

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        if "pg_index" in sql:
            return self._indexes
        return self._columns


def _admin_storage_catalog(
    *,
    drop_health_table: bool = False,
    drop_settings_table: bool = False,
    drop_index: bool = False,
    drop_settings_unique: bool = False,
    partial_index: bool = False,
    health_checked_at_type: str = "timestamptz",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cols: list[dict[str, Any]] = []
    if not drop_health_table:
        for col, dtype in (
            ("id", "int8"),
            ("service_name", "text"),
            ("status", "text"),
            ("latency_ms", "int4"),
            ("error_message", "text"),
            ("checked_at", health_checked_at_type),
        ):
            cols.append({"table_name": "admin_dependency_health_history", "column_name": col, "data_type": dtype})
    if not drop_settings_table:
        for col in ("setting_key", "value_json", "updated_at"):
            cols.append({"table_name": "admin_settings", "column_name": col, "data_type": "text"})
    idxs: list[dict[str, Any]] = []
    if not drop_index:
        idxs.append(
            {
                "table_name": "admin_dependency_health_history",
                "index_name": "idx_admin_dep_health_service_checked",
                "ready": True,
                "is_unique": False,
                "predicate": "status IS NOT NULL" if partial_index else None,
                "columns": ["service_name", "checked_at"],
            }
        )
    if not drop_settings_unique:
        idxs.append(
            {
                "table_name": "admin_settings",
                "index_name": "admin_settings_pkey",
                "ready": True,
                "is_unique": True,
                "predicate": None,
                "columns": ["setting_key"],
            }
        )
    return cols, idxs


@pytest.mark.asyncio
async def test_validate_admin_storage_pg_validates_tables_and_index() -> None:
    cols, idxs = _admin_storage_catalog()
    await validate_admin_storage_pg(_FakeCatalogConn(cols, idxs))

    for kwargs in (
        {"drop_health_table": True},
        {"drop_settings_table": True},
        {"drop_index": True},
        {"drop_settings_unique": True},
        {"partial_index": True},
        {"health_checked_at_type": "timestamp"},
    ):
        bad_cols, bad_idxs = _admin_storage_catalog(**kwargs)
        with pytest.raises(SchemaReadinessError):
            await validate_admin_storage_pg(_FakeCatalogConn(bad_cols, bad_idxs))


@pytest.mark.asyncio
async def test_startup_auth_validate_pg_serving_schema_fails_when_admin_storage_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.services import startup_auth

    class _FakeConn:
        async def fetchval(self, _sql: str, *_args: Any) -> bool:
            return False  # non-owner serving role

    class _FakePool:
        @asynccontextmanager
        async def transaction(self):
            yield _FakeConn()

    monkeypatch.setattr(
        "tldw_Server_API.app.core.AuthNZ.postgres_runtime_schema.validate_postgres_startup_timestamps",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.AuthNZ.postgres_runtime_schema.validate_postgres_startup_core",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.AuthNZ.postgres_runtime_schema.validate_postgres_org_stt_runtime",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.admin_storage.validate_admin_storage_pg",
        AsyncMock(side_effect=SchemaReadinessError("missing admin storage")),
    )

    with pytest.raises(startup_auth.AuthStartupError, match="AUTHNZ_PG_ADMIN_STORAGE_NOT_READY"):
        await startup_auth._validate_pg_serving_schema(_FakePool())  # type: ignore[arg-type]  # minimal pool stub


def _workspace_integration_catalog(
    *,
    drop_table: str | None = None,
    drop_index: str | None = None,
    unready_index: str | None = None,
    partial_index: str | None = None,
    drop_unique_table: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cols: list[dict[str, Any]] = []
    for table, col_set in _WORKSPACE_INTEGRATION_COLUMNS.items():
        if table == drop_table:
            continue
        for col in col_set:
            cols.append({"table_name": table, "column_name": col, "data_type": "text"})
    idxs: list[dict[str, Any]] = []
    for idx_name, (table, idx_cols) in _WORKSPACE_INTEGRATION_INDEXES.items():
        if idx_name == drop_index:
            continue
        idxs.append(
            {
                "index_name": idx_name,
                "table_name": table,
                "ready": idx_name != unready_index,
                "is_unique": False,
                "predicate": "id > 0" if idx_name == partial_index else None,
                "columns": list(idx_cols),
            }
        )
    for table, uq_cols in _WORKSPACE_INTEGRATION_UNIQUE_KEYS.items():
        if table == drop_unique_table:
            continue
        idxs.append(
            {
                "index_name": f"uq_{table}",
                "table_name": table,
                "ready": True,
                "is_unique": True,
                "predicate": None,
                "columns": list(uq_cols),
            }
        )
    return cols, idxs


@pytest.mark.asyncio
async def test_validate_workspace_integration_schema_pg_checks_all_5_tables_and_8_indexes() -> None:
    cols, idxs = _workspace_integration_catalog()
    await validate_workspace_integration_schema_pg(_FakeCatalogConn(cols, idxs))

    for table in _WORKSPACE_INTEGRATION_COLUMNS:
        bad_cols, bad_idxs = _workspace_integration_catalog(drop_table=table)
        with pytest.raises(SchemaReadinessError, match=table):
            await validate_workspace_integration_schema_pg(_FakeCatalogConn(bad_cols, bad_idxs))

    for idx_name in _WORKSPACE_INTEGRATION_INDEXES:
        bad_cols, bad_idxs = _workspace_integration_catalog(drop_index=idx_name)
        with pytest.raises(SchemaReadinessError, match=idx_name):
            await validate_workspace_integration_schema_pg(_FakeCatalogConn(bad_cols, bad_idxs))

        unready_cols, unready_idxs = _workspace_integration_catalog(unready_index=idx_name)
        with pytest.raises(SchemaReadinessError, match=idx_name):
            await validate_workspace_integration_schema_pg(_FakeCatalogConn(unready_cols, unready_idxs))

        partial_cols, partial_idxs = _workspace_integration_catalog(partial_index=idx_name)
        with pytest.raises(SchemaReadinessError, match=idx_name):
            await validate_workspace_integration_schema_pg(_FakeCatalogConn(partial_cols, partial_idxs))

    for table in _WORKSPACE_INTEGRATION_UNIQUE_KEYS:
        bad_cols, bad_idxs = _workspace_integration_catalog(drop_unique_table=table)
        with pytest.raises(SchemaReadinessError, match=table):
            await validate_workspace_integration_schema_pg(_FakeCatalogConn(bad_cols, bad_idxs))


@pytest.mark.asyncio
async def test_database_pool_non_owner_pg_path_calls_workspace_integration_validator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.AuthNZ import (
        database as auth_db,
        postgres_runtime_schema,
        workspace_integration_schema,
    )
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError

    calls: list[str] = []

    async def _noop_auth_runtime(_conn: Any) -> None:
        calls.append("auth_runtime")

    async def _noop_profile_version(_conn: Any) -> None:
        calls.append("profile_version")

    async def _noop_profile_candidate(_conn: Any) -> None:
        calls.append("profile_candidate")

    async def _fail_workspace(_conn: Any) -> None:
        calls.append("workspace_integration")
        raise SchemaReadinessError("workspace_integration_not_ready")

    monkeypatch.setattr(postgres_runtime_schema, "validate_postgres_auth_runtime", _noop_auth_runtime)
    monkeypatch.setattr(auth_db, "validate_postgres_profile_version_on_connection", _noop_profile_version)
    monkeypatch.setattr(auth_db, "validate_postgres_profile_candidate_schema", _noop_profile_candidate)
    monkeypatch.setattr(workspace_integration_schema, "validate_workspace_integration_schema_pg", _fail_workspace)

    async def _fetchval(sql: str) -> bool:
        return "information_schema.tables" in sql

    @asynccontextmanager
    async def _tx() -> Any:
        yield

    @asynccontextmanager
    async def _acquire() -> Any:
        yield SimpleNamespace(fetchval=_fetchval, transaction=_tx)

    pool = DatabasePool.__new__(DatabasePool)
    pool.pool = SimpleNamespace(acquire=_acquire)  # type: ignore[assignment]  # fake asyncpg pool for non-owner wiring test

    with pytest.raises(DatabaseError) as exc_info:
        await pool._create_postgresql_schema()

    assert exc_info.value.__cause__ is None
    assert "workspace_integration_not_ready" not in str(exc_info.value)
    assert calls == ["auth_runtime", "profile_version", "profile_candidate", "workspace_integration"]
