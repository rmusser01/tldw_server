"""MCP's optional content probes own their temporary database and sidecars."""

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations import (
    characters_module,
    chats_module,
    notes_module,
    prompts_module,
)


@pytest.fixture(
    params=[characters_module, chats_module, notes_module, prompts_module],
    ids=["characters", "chats", "notes", "prompts"],
)
def content(request):
    module = request.param
    name = module.__name__.split(".")[-1].removesuffix("_module")
    cls = getattr(module, name.title() + "Module")
    return module, cls(ModuleConfig(name=name)), name


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [None, "read", "close"])
async def test_health_probe_owns_handle_on_worker_thread(content, monkeypatch, failure):
    module, instance, name = content
    monkeypatch.setenv("MCP_HEALTHCHECK_DB_WRITE_TEST", "YES")
    steps = []
    files = []
    loop = asyncio.get_running_loop()
    main_thread = threading.get_ident()
    heartbeat = threading.Event()

    def record(step):
        steps.append((step, threading.get_ident()))
        if step == failure:
            raise RuntimeError("probe failed")

    def read(*args, **kwargs):
        record("read")
        assert (args, kwargs) == {
            "chats": (("ping",), {"conversation_id": None, "limit": 1}),
            "characters": ((-1,), {}),
            "notes": (("nonexistent",), {}),
            "prompts": (("nonexistent",), {}),
        }[name]

    def open_db(*, db_path, client_id):
        record("open")
        assert client_id == f"mcp_{name}_{name}"
        loop.call_soon_threadsafe(heartbeat.set)
        if threading.get_ident() != main_thread:
            assert heartbeat.wait(5)
        files.extend([Path(db_path), Path(str(db_path) + "-wal")])
        for path in files:
            path.touch()
        method = {
            "characters": "get_character_card_by_id",
            "chats": "search_messages_by_content",
            "notes": "get_note_by_id",
            "prompts": "get_prompt_by_name",
        }[name]
        close = "close_connection" if name == "prompts" else "close_all_connections"
        return SimpleNamespace(**{method: read, close: lambda: record("close")})

    monkeypatch.setattr(module, "PromptsDatabase" if name == "prompts" else "CharactersRAGDB", open_db)
    checks = await instance.check_health()
    assert checks["ephemeral_db_ok"] is (failure is None)
    assert [s for s, _ in steps] == ["open", "read", "close"]
    assert len({thread for _, thread in steps}) == 1
    assert steps[0][1] != main_thread
    assert heartbeat.is_set()
    assert not any(path.exists() for path in files)


@pytest.mark.asyncio
async def test_health_probe_disabled_by_default(content, monkeypatch):
    module, instance, name = content
    monkeypatch.delenv("MCP_HEALTHCHECK_DB_WRITE_TEST", raising=False)
    monkeypatch.setattr(
        module, "PromptsDatabase" if name == "prompts" else "CharactersRAGDB", lambda **kw: pytest.fail("opened DB")
    )
    assert set(await instance.check_health()) == {"initialized", "driver_available", "disk_space"}


@pytest.mark.asyncio
async def test_health_probe_real_facade(content, monkeypatch):
    _, instance, _ = content
    monkeypatch.setenv("MCP_HEALTHCHECK_DB_WRITE_TEST", "1")
    assert (await instance.check_health())["ephemeral_db_ok"]
