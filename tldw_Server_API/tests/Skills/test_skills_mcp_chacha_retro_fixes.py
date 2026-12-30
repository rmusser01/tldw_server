"""Regression tests for Skills, MCP tool execution, and ChaCha runtime retro fixes (TASK-17892)."""

from __future__ import annotations

import asyncio
import contextvars
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import skills as skills_ep
from tldw_Server_API.app.api.v1.schemas.skills_schemas import SkillExecuteRequest
from tldw_Server_API.app.core.Chat import command_router
from tldw_Server_API.app.core.DB_Management.chacha.runtime import ChaChaRuntimeManager
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.MCP_unified.modules.base import BaseModule, ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.external_federation_module import (
    ExternalFederationModule,
)
from tldw_Server_API.app.core.MCP_unified.modules.registry import ModuleRegistry
from tldw_Server_API.app.core.MCP_unified.protocol import RequestContext
from tldw_Server_API.app.core.MCP_unified.tool_execution.security import ToolExecutionSecurity
from tldw_Server_API.app.core.Skills.exceptions import SkillValidationError
from tldw_Server_API.app.core.Skills.skills_service import SkillsService
from tldw_Server_API.app.core.Tools.tool_executor import ToolExecutor

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


async def test_shared_scan_isolates_caller_contextvars_and_does_not_trap_cancelled_waiter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4809: shared_scan uses a fresh Context and cancelled _sync_registry_async waiters abort immediately."""
    caller_var: contextvars.ContextVar[str] = contextvars.ContextVar("caller_op", default="clean")
    seen_values: list[str] = []
    started = threading.Event()
    release = threading.Event()

    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="test-client")
    try:
        service = SkillsService(user_id=1, base_path=tmp_path, db=db)

        def slow_sync(*, force: bool = False) -> None:
            seen_values.append(caller_var.get())
            started.set()
            release.wait(2.0)

        monkeypatch.setattr(service, "_sync_registry", slow_sync)

        token = caller_var.set("caller_1_op")
        try:
            owner = asyncio.create_task(service._sync_registry_async(force=True))
            await asyncio.to_thread(started.wait, 2.0)
        finally:
            caller_var.reset(token)

        assert seen_values == ["clean"]

        # Cancelling a second waiter on the same scope returns CancelledError promptly while owner completes.
        waiter = asyncio.create_task(service._sync_registry_async(force=True))
        await asyncio.sleep(0.01)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(waiter, timeout=0.5)
        assert not owner.cancelled()

        release.set()
        await asyncio.wait_for(owner, timeout=2.0)
    finally:
        release.set()
        db.close_all_connections()


async def test_invalid_skill_md_does_not_disable_registry_sync_debounce(tmp_path: Path) -> None:
    """#4809: A single unparseable SKILL.md logs a warning but does not disable 5s scan debouncing."""
    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="test-client")
    try:
        service = SkillsService(user_id=1, base_path=tmp_path, db=db)
        service._sync_interval = 60.0
        bad_dir = service.skills_dir / "broken-skill"
        bad_dir.mkdir(parents=True, exist_ok=True)
        (bad_dir / "SKILL.md").write_bytes(b"\xff\xfeinvalid-utf8")

        scan_calls = 0
        real_reconcile = service._reconcile_registry_pages

        def counting_reconcile() -> bool:
            nonlocal scan_calls
            scan_calls += 1
            return real_reconcile()

        service._reconcile_registry_pages = counting_reconcile
        await service.list_skills()
        await service.list_skills()
        assert scan_calls == 1
    finally:
        db.close_all_connections()


async def test_update_skill_rejects_untouched_non_utf8_file_before_mutating_disk_or_db(
    tmp_path: Path,
) -> None:
    """#4776: _update_skill_locked validates remaining bundle UTF-8 before writing disk or bumping DB version."""
    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="test-client")
    try:
        service = SkillsService(user_id=1, base_path=tmp_path, db=db)
        initial_md = "---\nname: sample\ndescription: initial\n---\n\nInitial body.\n"
        created = await service.create_skill(name="sample", content=initial_md)
        initial_version = int(created["version"] if isinstance(created, dict) else created.metadata.version)

        # Inject a corrupted non-UTF-8 nested file directly on disk (matching _read_skill_file_map scope).
        skill_dir = service.skills_dir / "sample"
        nested_dir = skill_dir / "subdir"
        nested_dir.mkdir(parents=True, exist_ok=True)
        (nested_dir / "corrupt.txt").write_bytes(b"\x80\x81\x82")

        updated_md = "---\nname: sample\ndescription: changed\n---\n\nChanged body.\n"
        with pytest.raises(SkillValidationError, match="not valid UTF-8"):
            await service.update_skill(name="sample", content=updated_md)

        # Disk SKILL.md and DB version must remain completely untouched.
        assert (skill_dir / "SKILL.md").read_text(encoding="utf-8") == initial_md
        row = db.get_skill_registry("sample", include_deleted=False)
        assert row is not None
        assert int(row["version"]) == initial_version
    finally:
        db.close_all_connections()


async def test_execute_skill_endpoint_maps_skill_validation_error_to_400() -> None:
    """#4776: POST /{skill_name}/execute returns HTTP 400 on SkillValidationError instead of HTTP 500."""
    fake_service = SimpleNamespace(
        get_skill=AsyncMock(side_effect=SkillValidationError("Supporting file 'bad.txt' is not valid UTF-8")),
        db=None,
    )
    principal = SimpleNamespace(user_id=1)

    with pytest.raises(HTTPException) as exc_info:
        await skills_ep.execute_skill(
            skill_name="sample",
            request=SkillExecuteRequest(args="", dry_run=True),
            principal=principal,
            service=fake_service,
        )
    assert exc_info.value.status_code == 400
    assert "not valid UTF-8" in str(exc_info.value.detail)


async def test_list_invocable_skills_includes_user_only_disable_model_invocation_skills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#4774: /skills lists user_invocable=True skills even when disable_model_invocation=True."""
    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="test-client")
    try:
        service = SkillsService(user_id=1, base_path=tmp_path, db=db)
        await service.create_skill(
            name="user-only-skill",
            content=(
                "---\nname: user-only-skill\ndescription: Manual only\n"
                "user-invocable: true\ndisable-model-invocation: true\n---\n\nBody.\n"
            ),
        )
        await service.create_skill(
            name="hidden-skill",
            content=(
                "---\nname: hidden-skill\ndescription: Hidden\n"
                "user-invocable: false\ndisable-model-invocation: false\n---\n\nBody.\n"
            ),
        )

        monkeypatch.setattr(
            command_router,
            "_resolve_skills_runtime",
            AsyncMock(return_value=(1, tmp_path, db)),
        )
        listed = await command_router._list_invocable_skills(SimpleNamespace())
        names = [s["name"] for s in listed]
        assert "user-only-skill" in names
        assert "hidden-skill" not in names
    finally:
        db.close_all_connections()


async def test_chacha_runtime_finish_disposes_retired_instance_outside_cache_lock() -> None:
    """#4805: ChaChaDBRuntime._start_init.finish() calls _dispose() after releasing _cache_lock."""
    runtime = ChaChaRuntimeManager()
    lock_state_in_dispose: list[bool] = []
    disposed_event = threading.Event()
    start_init_barrier = threading.Event()
    finish_init_barrier = threading.Event()

    def tracking_dispose(inst: object) -> None:
        # Check from a separate thread whether _cache_lock is currently held.
        holder_check = threading.Event()
        could_acquire: list[bool] = []

        def probe() -> None:
            acquired = runtime._cache_lock.acquire(blocking=False)
            could_acquire.append(acquired)
            if acquired:
                runtime._cache_lock.release()
            holder_check.set()

        t = threading.Thread(target=probe)
        t.start()
        holder_check.wait(2.0)
        t.join(timeout=2.0)
        lock_state_in_dispose.extend(could_acquire)
        disposed_event.set()

    runtime._dispose = tracking_dispose

    def slow_factory() -> object:
        start_init_barrier.set()
        finish_init_barrier.wait(2.0)
        return MagicMock(name="retired-db")

    try:
        with runtime._cache_lock:
            runtime._start_init("k1", slow_factory, user_id=1)

        assert start_init_barrier.wait(2.0)
        # Simulate intervening shutdown retiring the generation before worker finishes.
        with runtime._cache_lock:
            runtime._initializations.clear()
        finish_init_barrier.set()

        assert disposed_event.wait(2.0)
        assert lock_state_in_dispose == [True]
    finally:
        finish_init_barrier.set()
        runtime.shutdown()
        runtime.shutdown_executor(wait=True)


async def test_mcp_dry_run_denies_unauthorized_before_sanitizing_and_forwards_idempotency_key() -> None:
    """#4807: dry_run=True blocks unauthorized tools before arg sanitization (no 422 oracle) and forwards idempotency_key."""
    sanitize_called = False

    class _DummyModule(BaseModule):
        async def on_initialize(self) -> None:
            return None

        async def on_shutdown(self) -> None:
            return None

        async def check_health(self) -> dict[str, bool]:
            return {"ok": True}

        async def get_tools(self) -> list[dict[str, object]]:
            return [{"name": "secret.tool", "description": "Secret", "inputSchema": {"type": "object"}}]

        async def execute_tool(self, tool_name: str, arguments: dict[str, object], context: object) -> object:
            return {}

    module = _DummyModule(ModuleConfig(name="secret"))
    registry = SimpleNamespace(
        find_module_for_tool=AsyncMock(return_value=module),
        get_module_id_for_tool=lambda _name: "secret",
    )

    security = object.__new__(ToolExecutionSecurity)
    security._tool_name_re = ToolExecutionSecurity._tool_name_re if hasattr(ToolExecutionSecurity, "_tool_name_re") else __import__("re").compile(r"^[A-Za-z0-9_.-]+$")
    security._noncritical_exceptions = (RuntimeError, ValueError, TypeError)
    security.module_registry = registry
    security._prepare_callback = lambda _name, fn: fn
    security.is_tool_allowed_by_context = lambda *_a, **_kw: True
    security._resolve_effective_tool_policy = AsyncMock(return_value={})
    security._is_tool_allowed_by_effective_policy = lambda *_a, **_kw: True
    security._evaluate_external_access = AsyncMock(return_value={})
    security.resolve_tool_definition = AsyncMock(return_value={"name": "secret.tool", "inputSchema": {"type": "object"}})
    security.normalize_tool_definition = lambda d: d
    security.resolve_write_classification = lambda *_a, **_kw: False
    security.has_module_permission = AsyncMock(return_value=True)
    security.has_tool_permission = AsyncMock(return_value=False)

    def fail_if_sanitized(*_a: object, **_kw: object) -> dict[str, object]:
        nonlocal sanitize_called
        sanitize_called = True
        return {"bad": object()}

    security.harden_and_sanitize_tool_arguments = fail_if_sanitized

    ctx = RequestContext(request_id="req-1", user_id="u1", client_id="c1")
    with pytest.raises(PermissionError, match="Tool unavailable"):
        await security.check_tool_call(
            {"name": "secret.tool", "arguments": {"unserializable": object()}},
            ctx,
            dry_run=True,
        )
    assert sanitize_called is False

    # Read-only caller on an argument-dependent module: read args (is_write=False) pass dry_run,
    # whereas write-classified args (is_write=True) are denied with Tool unavailable.
    class _ArgDependentModule(_DummyModule):
        def is_write_tool_call(
            self,
            tool_name: str,
            arguments: dict[str, object] | None = None,
            tool_def: dict[str, object] | None = None,
        ) -> bool:
            return (arguments or {}).get("reconcile_limit", 25) != 0

    arg_module = _ArgDependentModule(ModuleConfig(name="secret"))
    registry.find_module_for_tool = AsyncMock(return_value=arg_module)
    security.harden_and_sanitize_tool_arguments = lambda _m, args, **_kw: dict(args)
    security.build_canonical_snapshot = lambda args, **_kw: SimpleNamespace(
        encoded=__import__("json").dumps(args).encode("utf-8")
    )
    security.resolve_write_classification = (
        lambda mod, name, args, tdef=None, **_kw: mod.is_write_tool_call(name, args, tdef)
    )
    security.has_tool_permission = AsyncMock(side_effect=lambda _ctx, _name, *, is_write=False: not is_write)
    security.dependencies = SimpleNamespace(config_provider=lambda: SimpleNamespace(validate_input_schema=False))

    # Read-only args must NOT fail at the pre-sanitization write gate.
    await security.check_tool_call(
        {"name": "secret.tool", "arguments": {"reconcile_limit": 0}},
        ctx,
        dry_run=True,
    )
    with pytest.raises(PermissionError, match="Tool unavailable"):
        await security.check_tool_call(
            {"name": "secret.tool", "arguments": {}},
            ctx,
            dry_run=True,
        )
    has_write_calls = [
        call.kwargs.get("is_write") for call in security.has_tool_permission.await_args_list
    ]
    assert False in has_write_calls and True in has_write_calls

    # ToolExecutor.execute(validate_only=True) forwards idempotency_key through protocol.validate_tool_call
    # into tool_security.check_tool_call(..., idempotency_key=..., dry_run=True).
    from tldw_Server_API.app.core.MCP_unified.protocol import MCPProtocol

    proto = object.__new__(MCPProtocol)
    check_mock = AsyncMock(return_value=SimpleNamespace(within_policy=True, force_approval=False))
    proto._tool_listing_allowed = lambda _ctx: True
    proto._sync_tool_execution_dependencies = lambda: None
    proto._tool_execution_security = SimpleNamespace(check_tool_call=check_mock)
    fake_server = SimpleNamespace(protocol=proto)
    executor = object.__new__(ToolExecutor)
    executor.server = fake_server
    out = await executor.execute(
        user_id="1",
        client_id="c1",
        tool_name="demo.write",
        arguments={"x": 1},
        idempotency_key="idem-123",
        validate_only=True,
    )
    assert out == {"validated": True}
    check_mock.assert_awaited_once()
    assert check_mock.await_args.kwargs["idempotency_key"] == "idem-123"
    assert check_mock.await_args.kwargs["dry_run"] is True


async def test_external_tools_refresh_reindexes_newly_discovered_tools_for_indexed_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#4807: external.tools.refresh updates ModuleRegistry so find_module_for_tool(indexed_only=True) finds new ext.* tools."""
    class _VirtualTool:
        virtual_name = "ext.srv.ping"
        description = "Ping"
        input_schema: dict[str, object] = {"type": "object", "properties": {}}
        server_id = "srv"
        upstream_tool_name = "ping"
        metadata: dict[str, object] = {}
        is_write = False

    class FakeManager:
        def __init__(self) -> None:
            self.tools: list[_VirtualTool] = []

        async def list_servers(self) -> list[dict[str, object]]:
            return []

        def list_virtual_tools(self) -> list[_VirtualTool]:
            return list(self.tools)

        async def refresh_discovery(self, server_id: str | None = None) -> dict[str, object]:
            self.tools = [_VirtualTool()]
            return {"refreshed": True, "server_id": server_id}

    fake_manager = FakeManager()

    class _TestExternalModule(ExternalFederationModule):
        async def on_initialize(self) -> None:
            self._manager = fake_manager
            self._registry_service = None

    registry = ModuleRegistry()
    # Mirror production mcp_modules.yaml where module_id="external_federation"
    # differs from display config name="External Federation".
    await registry.register_module(
        "external_federation",
        _TestExternalModule,
        ModuleConfig(name="External Federation"),
    )
    mod = await registry.get_module("external_federation")
    assert mod is not None

    assert await registry.find_module_for_tool("ext.srv.ping", indexed_only=True) is None

    import tldw_Server_API.app.core.MCP_unified.modules.registry as reg_mod

    monkeypatch.setattr(reg_mod, "get_module_registry", lambda: registry)
    await mod.execute_tool("external.tools.refresh", {}, RequestContext(request_id="r1", user_id="1"))

    found = await registry.find_module_for_tool("ext.srv.ping", indexed_only=True)
    assert found is mod
