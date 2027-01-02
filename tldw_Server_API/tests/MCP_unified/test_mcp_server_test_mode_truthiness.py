import threading
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.MCP_unified.server import MCPServer

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_register_default_modules_auto_enables_media_with_test_mode_y(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_MODE", "y")
    monkeypatch.setenv("TLDW_TEST_MODE", "0")
    monkeypatch.delenv("MCP_ENABLE_MEDIA_MODULE", raising=False)
    monkeypatch.setenv("MCP_ENABLE_SANDBOX_MODULE", "0")
    monkeypatch.setenv("MCP_MODULES_CONFIG", "/tmp/tldw-does-not-exist.yaml")  # nosec B108
    monkeypatch.delenv("MCP_MODULES", raising=False)

    import importlib

    fake_module = SimpleNamespace(MediaModule=type("MediaModule", (), {}))
    loop_thread = threading.get_ident()
    imports = []

    def load(path):
        imports.append(threading.get_ident())
        return fake_module

    monkeypatch.setattr(importlib, "import_module", load)

    server = MCPServer()
    registered: list[str] = []

    async def _fake_register_module(module_id: str, cls, cfg) -> None:
        assert threading.get_ident() == loop_thread  # nosec B101 -- Registration stays on the owning loop.
        registered.append(module_id)

    monkeypatch.setattr(server.module_registry, "register_module", _fake_register_module)

    await server._register_default_modules()

    assert imports and loop_thread not in imports  # nosec B101 -- Synchronous imports run off-loop.
    assert "media" in registered
