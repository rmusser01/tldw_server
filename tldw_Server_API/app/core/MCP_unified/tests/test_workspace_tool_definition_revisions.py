import asyncio
import hashlib
import json
from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from tldw_Server_API.app.core.MCP_unified.modules import registry as registry_module
from tldw_Server_API.app.core.MCP_unified.modules.base import BaseModule, ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations import media_module
from tldw_Server_API.app.core.MCP_unified.modules.implementations.media_module import MediaModule
from tldw_Server_API.app.core.MCP_unified.modules.implementations.notes_module import NotesModule
from tldw_Server_API.app.core.MCP_unified.modules.registry import ModuleRegistry

MEDIA = ("media", "media.search")
NOTES = ("notes", "notes.search")


@pytest.fixture
def native_modules(monkeypatch: pytest.MonkeyPatch) -> dict[str, type[BaseModule]]:
    async def noop(_self: BaseModule) -> None:
        pass

    async def healthy(_self: BaseModule) -> dict[str, bool]:
        return {"local": True}

    for cls in (MediaModule, NotesModule):
        monkeypatch.setattr(cls, "on_initialize", noop)
        monkeypatch.setattr(cls, "on_shutdown", noop)
        monkeypatch.setattr(cls, "check_health", healthy)
    return {"media": MediaModule, "notes": NotesModule}


async def register(registry: ModuleRegistry, module_id: str, cls: type[BaseModule]) -> BaseModule:
    await registry.register_module(module_id, cls, ModuleConfig(name=module_id))
    module = await registry.get_module(module_id)
    assert module is not None
    return module


@pytest.mark.asyncio
async def test_native_publication_is_full_canonical_and_callback_free(native_modules, monkeypatch):
    registry = ModuleRegistry()
    media = await register(registry, "media", native_modules["media"])
    notes = await register(registry, "notes", native_modules["notes"])
    definitions = {
        (module.name, definition["name"]): definition
        for module in (media, notes)
        for definition in await module.get_tools()
    }

    async def unexpected_call(*_args: Any) -> Any:
        pytest.fail("Evidence read called a module")

    for module in (media, notes):
        monkeypatch.setattr(module, "get_tools", unexpected_call)
        monkeypatch.setattr(module, "has_tool", unexpected_call)
        monkeypatch.setattr(module, "health_check", unexpected_call)

    snapshot = await registry.snapshot_workspace_tool_definition_revisions()
    assert set(snapshot) == {MEDIA, NOTES, ("media", "media.get"), ("notes", "notes.get")}
    for pair, revision in snapshot.items():
        encoded = json.dumps(
            definitions[pair], sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
        ).encode()
        assert revision.definition_sha256 == hashlib.sha256(encoded).hexdigest()
    with pytest.raises(FrozenInstanceError):
        snapshot[MEDIA].token = snapshot[NOTES].token
    snapshot.pop(MEDIA)
    assert MEDIA in await registry.snapshot_workspace_tool_definition_revisions()


@pytest.mark.asyncio
async def test_worker_must_create_its_own_registry_to_publish_evidence(native_modules, monkeypatch):
    parent_pid = 101
    worker_pid = 102
    monkeypatch.setattr(registry_module, "getpid", lambda: parent_pid, raising=False)
    inherited = ModuleRegistry()
    media = await register(inherited, "media", native_modules["media"])
    parent = (await inherited.snapshot_workspace_tool_definition_revisions())[MEDIA]

    with monkeypatch.context() as child:
        child.setattr(registry_module, "getpid", lambda: worker_pid)
        assert await inherited.snapshot_workspace_tool_definition_revisions() == {}
        async with inherited._lock:
            assert await asyncio.wait_for(inherited.snapshot_workspace_tool_definition_revisions(), 1) == {}
        assert await inherited.find_module_for_tool(MEDIA[1]) is media
        assert await inherited.refresh_module_registries("media")
        assert await inherited.snapshot_workspace_tool_definition_revisions() == {}

        fresh = ModuleRegistry()
        await register(fresh, "media", native_modules["media"])
        worker = (await fresh.snapshot_workspace_tool_definition_revisions())[MEDIA]
        assert worker.definition_sha256 == parent.definition_sha256
        assert worker.token != parent.token

    # A modeled refresh in the child must not have minted any parent evidence.
    assert await inherited.snapshot_workspace_tool_definition_revisions() == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid", ["class", "duplicate", "mapping_duplicate", "write", "management", "nonfinite", "oversize", "cyclic", "schema"],
)
async def test_unverified_definition_has_no_evidence(native_modules, monkeypatch, invalid):
    registry = ModuleRegistry()
    get_tools = MediaModule.get_tools

    async def changed(module: BaseModule) -> list[dict[str, Any]]:
        tools = await get_tools(module)
        definition = next(tool for tool in tools if tool["name"] == MEDIA[1])
        if invalid == "duplicate":
            tools.append(definition.copy())
        elif invalid == "mapping_duplicate":
            class NoncanonicalDict(dict):
                pass

            tools.append(NoncanonicalDict(definition))
        elif invalid == "write":
            definition["metadata"]["readOnlyHint"] = 1
        elif invalid == "management":
            definition["metadata"]["category"] = "management"
        elif invalid == "nonfinite":
            definition["inputSchema"]["properties"]["query"]["default"] = float("inf")
        elif invalid == "oversize":
            definition["description"] = "a" * 1_000_001
        elif invalid == "cyclic":
            definition["metadata"]["cycle"] = definition
        elif invalid == "schema":
            definition["inputSchema"]["properties"] = []
        return tools

    class OtherMedia(MediaModule):
        pass

    monkeypatch.setattr(MediaModule, "get_tools", changed)
    await register(registry, "media", OtherMedia if invalid == "class" else native_modules["media"])
    assert MEDIA not in await registry.snapshot_workspace_tool_definition_revisions()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transition", ["cache", "health", "local_health", "eviction", "shadow", "register", "shutdown"],
)
async def test_publication_never_reuses_evidence_after_a_lifetime_change(native_modules, monkeypatch, transition):
    registry = ModuleRegistry()
    media = await register(registry, "media", native_modules["media"])

    async def revision():
        return (await registry.snapshot_workspace_tool_definition_revisions()).get(MEDIA)

    before = await revision()
    assert before is not None
    if transition == "cache":
        media.invalidate_capability_caches()
    elif transition in ("health", "local_health"):
        healthy = False

        async def health():
            return {"local": healthy}

        monkeypatch.setattr(media, "check_health", health)
        for next_health in (False, True):
            healthy = next_health
            media._health.last_check = None
            if transition == "health":
                await registry.check_all_health()
            else:
                await media.health_check()
            assert await revision() is None
    elif transition == "eviction":
        async def absent(_name: str) -> bool:
            return False

        with monkeypatch.context() as patch:
            patch.setattr(media, "has_tool", absent)
            assert await registry.find_module_for_tool(MEDIA[1]) is None
        assert await registry.find_module_for_tool(MEDIA[1]) is media
    elif transition == "shadow":
        class Shadow(NotesModule):
            async def get_tools(self):
                return [{"name": MEDIA[1]}]

        await register(registry, "alias", Shadow)
        await registry.unregister_module("alias")
        assert await registry.find_module_for_tool(MEDIA[1]) is media
    elif transition == "register":
        await registry.unregister_module("media")
        assert await revision() is None
        await register(registry, "media", native_modules["media"])
    elif transition == "shutdown":
        await registry.shutdown_all()
        assert await revision() is None
        registry = ModuleRegistry()
        await register(registry, "media", native_modules["media"])

    current = await revision()
    if transition not in ("register", "shutdown"):
        assert current is None
        assert await registry.refresh_module_registries("media")
        current = await revision()
    assert current is not None
    assert current.token != before.token
    assert current.definition_sha256 == before.definition_sha256


@pytest.mark.asyncio
async def test_operational_health_changes_preserve_definition_evidence(native_modules, monkeypatch):
    registry = ModuleRegistry()
    media = await register(registry, "media", native_modules["media"])
    initial = await registry.snapshot_workspace_tool_definition_revisions()

    async def degraded():
        return {"a": True, "b": False}

    monkeypatch.setattr(media, "check_health", degraded)
    media._health.last_check = None
    await registry.check_all_health()
    assert await registry.snapshot_workspace_tool_definition_revisions() == initial


@pytest.mark.asyncio
async def test_stale_health_result_is_reported_without_affecting_replacement(native_modules, monkeypatch):
    registry = ModuleRegistry()
    media = await register(registry, "media", native_modules["media"])
    entered = asyncio.Event()
    release = asyncio.Event()

    async def unhealthy():
        entered.set()
        await release.wait()
        return {"local": False}

    monkeypatch.setattr(media, "check_health", unhealthy)
    media._health.last_check = None
    check = asyncio.create_task(registry.check_all_health())
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        await registry.unregister_module("media")
        replacement = await register(registry, "media", native_modules["media"])
        current = await registry.snapshot_workspace_tool_definition_revisions()
        assert MEDIA in current
    finally:
        release.set()
        health = await asyncio.wait_for(check, timeout=2)

    assert not health["media"].is_operational
    assert await registry.get_module("media") is replacement
    assert await registry.snapshot_workspace_tool_definition_revisions() == current


@pytest.mark.asyncio
async def test_snapshot_rejects_a_class_replaced_by_reload(native_modules, monkeypatch):
    registry = ModuleRegistry()
    await register(registry, "media", native_modules["media"])
    assert MEDIA in await registry.snapshot_workspace_tool_definition_revisions()

    class ReloadedMediaModule(MediaModule):
        pass

    monkeypatch.setattr(media_module, "MediaModule", ReloadedMediaModule)
    assert await registry.snapshot_workspace_tool_definition_revisions() == {}


@pytest.mark.asyncio
async def test_disabled_native_module_cannot_publish(native_modules):
    registry = ModuleRegistry()
    await registry.register_module("media", native_modules["media"], ModuleConfig(name="media", enabled=False))
    assert await registry.snapshot_workspace_tool_definition_revisions() == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["new_refresh", "changed_mappings", "invalidation", "replacement", "shutdown"])
async def test_suspended_refresh_cannot_publish_stale_evidence(native_modules, monkeypatch, interruption):
    registry = ModuleRegistry()
    media = await register(registry, "media", native_modules["media"])
    initial = (await registry.snapshot_workspace_tool_definition_revisions())[MEDIA]
    entered = asyncio.Event()
    release = asyncio.Event()
    original = media.get_tools

    async def gated():
        result = await original()
        if not entered.is_set():
            if interruption == "changed_mappings":
                result = [tool for tool in result if tool["name"] != "media.get"]
            entered.set()
            await release.wait()
        return result

    monkeypatch.setattr(media, "get_tools", gated)
    slow = asyncio.create_task(registry.refresh_module_registries("media"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        assert MEDIA not in await registry.snapshot_workspace_tool_definition_revisions()
        if interruption in ("new_refresh", "changed_mappings"):
            assert await registry.refresh_module_registries("media")
        elif interruption == "invalidation":
            media.invalidate_capability_caches()
        elif interruption == "replacement":
            await registry.unregister_module("media")
            await register(registry, "media", native_modules["media"])
        else:
            await registry.shutdown_all()
        current = await registry.snapshot_workspace_tool_definition_revisions()
        assert current.get(MEDIA) != initial
    finally:
        release.set()
        refreshed = await asyncio.wait_for(slow, timeout=2)
    assert refreshed == (interruption not in ("replacement", "shutdown"))
    if interruption == "changed_mappings":
        current.pop(("media", "media.get"))
        assert registry.get_module_id_for_tool("media.get") is None
    assert await registry.snapshot_workspace_tool_definition_revisions() == current


@pytest.mark.asyncio
async def test_native_fallback_during_refresh_vetoes_evidence_not_ordinary_maps(native_modules, monkeypatch):
    registry = ModuleRegistry()
    media = await register(registry, "media", native_modules["media"])
    entered = asyncio.Event()
    release = asyncio.Event()
    get_tools = media.get_tools
    cached = True

    async def gated_tools():
        tools = await get_tools()
        entered.set()
        await release.wait()
        return [*tools, {"name": "media.refreshed"}]

    async def has_tool(_name):
        nonlocal cached
        if cached:
            cached = False
            return False
        return True

    async def resources():
        return [{"uri": "media://refreshed"}]

    async def prompts():
        return [{"name": "media.refreshed_prompt"}]

    monkeypatch.setattr(media, "get_tools", gated_tools)
    monkeypatch.setattr(media, "has_tool", has_tool)
    monkeypatch.setattr(media, "get_resources", resources)
    monkeypatch.setattr(media, "get_prompts", prompts)
    refresh = asyncio.create_task(registry.refresh_module_registries("media"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        assert await registry.find_module_for_tool(MEDIA[1]) is media
    finally:
        release.set()
        committed = await asyncio.wait_for(refresh, timeout=2)

    assert committed
    assert registry.get_module_id_for_tool("media.refreshed") == "media"
    assert registry.get_module_id_for_resource("media://refreshed") == "media"
    assert registry.get_module_id_for_prompt("media.refreshed_prompt") == "media"
    assert await registry.snapshot_workspace_tool_definition_revisions() == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("replace", [False, True])
async def test_old_lookup_cannot_evict_a_new_native_publication(native_modules, monkeypatch, replace):
    registry = ModuleRegistry()
    media = await register(registry, "media", native_modules["media"])
    entered = asyncio.Event()
    release = asyncio.Event()
    has_tool = media.has_tool

    async def delayed_absence(name):
        if entered.is_set():
            return await has_tool(name)
        entered.set()
        await release.wait()
        return False

    monkeypatch.setattr(media, "has_tool", delayed_absence)
    lookup = asyncio.create_task(registry.find_module_for_tool(MEDIA[1]))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        if replace:
            await registry.unregister_module("media")
            media = await register(registry, "media", native_modules["media"])
        else:
            assert await registry.refresh_module_registries("media")
        current = await registry.snapshot_workspace_tool_definition_revisions()
        assert MEDIA in current
    finally:
        release.set()
        resolved = await asyncio.wait_for(lookup, timeout=2)

    assert resolved is media
    assert await registry.snapshot_workspace_tool_definition_revisions() == current


@pytest.mark.asyncio
async def test_failed_refresh_does_not_reveal_old_evidence(native_modules, monkeypatch):
    registry = ModuleRegistry()
    media = await register(registry, "media", native_modules["media"])
    assert MEDIA in await registry.snapshot_workspace_tool_definition_revisions()

    async def fail():
        raise ValueError("Tool publication failed")

    monkeypatch.setattr(media, "get_tools", fail)
    assert not await registry.refresh_module_registries("media")
    assert await registry.snapshot_workspace_tool_definition_revisions() == {}
