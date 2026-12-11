"""Check the configuration seen by startup, diagnostics and explicit TTS clients."""

from importlib.resources import files
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import yaml

from tldw_Server_API.app.api.v1.endpoints.config_admin import get_effective_config
from tldw_Server_API.app.core import config, config_paths
from tldw_Server_API.app.core.TTS import adapter_registry, circuit_breaker, tts_config, tts_service_v2, voice_manager
from tldw_Server_API.app.services.startup_heavy_init import _init_tts_service


@pytest.fixture
def external_config(tmp_path, monkeypatch):
    """Run outside the checkout with independent singleton and config state."""
    for name in ("TLDW_CONFIG_PATH", "TLDW_CONFIG_FILE"):
        monkeypatch.delenv(name, raising=False)
    directory = tmp_path / "configuration"
    directory.mkdir()
    (directory / "config.txt").write_text("[General]\n", encoding="utf-8")
    monkeypatch.setenv("TLDW_CONFIG_DIR", str(directory))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tts_service_v2, "_service_instance", None)
    monkeypatch.setattr(adapter_registry, "_factory_instance", None)
    monkeypatch.setattr(circuit_breaker, "_circuit_manager", None)
    monkeypatch.setattr(tts_config, "_config_manager", None)
    return directory / "tts_providers_config.yaml"


@pytest.mark.asyncio
async def test_startup_and_diagnostics_read_configured_provider_order(external_config, monkeypatch):
    external_config.write_text(
        "provider_priority: [kokoro, openai]\nproviders:\n  openai:\n    enabled: false\n", encoding="utf-8"
    )
    initialize_voices = AsyncMock()
    monkeypatch.setattr(voice_manager, "init_voice_manager", initialize_voices)

    await _init_tts_service(deferred=False)
    initialize_voices.assert_awaited_once()
    service = await tts_service_v2.get_tts_service_v2()
    diagnostics = await get_effective_config(sections=["tts"], include_defaults=True)

    assert Path(diagnostics.module_yaml["tts"]) == external_config
    order = [diagnostics.values["tts"][f"provider_priority[{i}]"].value for i in range(2)]
    assert order == ["kokoro", "openai"]
    assert service.factory.registry.config["provider_priority"] == order
    assert service.circuit_manager.config["provider_priority"] == order
    assert diagnostics.values["tts"]["providers.openai.enabled"].value is False
    assert service.circuit_manager.config["openai_enabled"] is False


def test_installed_default_uses_packaged_provider_order(external_config, monkeypatch):
    monkeypatch.delenv("TLDW_CONFIG_DIR")
    monkeypatch.setattr(config_paths, "_find_repo_root", lambda: None)
    monkeypatch.setattr(config_paths, "_user_config_dir", lambda: external_config.parent / "absent")
    resource = files("tldw_Server_API").joinpath("Config_Files", "tts_providers_config.yaml")
    packaged = yaml.safe_load(resource.read_text(encoding="utf-8"))

    assert config.load_tts_config()["provider_priority"] == packaged["provider_priority"]


@pytest.mark.parametrize("content", [None, "providers: [", "- not a mapping"])
def test_missing_or_invalid_yaml_uses_builtin_defaults(external_config, content):
    if content is not None:
        external_config.write_text(content, encoding="utf-8")

    assert config.load_tts_config() == config._get_default_tts_config()


@pytest.mark.asyncio
async def test_explicit_singleton_configuration_overrides_yaml(external_config):
    external_config.write_text("provider_priority: [kokoro]\n", encoding="utf-8")
    override = {"provider_priority": ["openai"], "circuit_failure_threshold": 9}

    service = await tts_service_v2.get_tts_service_v2(override)

    assert service.factory.registry.config["provider_priority"] == ["openai"]
    assert service.circuit_manager.default_config["failure_threshold"] == 9
