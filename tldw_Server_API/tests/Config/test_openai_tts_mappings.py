"""Compatibility aliases are available without reading the optional TTS JSON."""

from __future__ import annotations

import builtins
import io
import json
import runpy
from pathlib import Path

import pytest

from tldw_Server_API.app.core import config

pytestmark = pytest.mark.unit
MAPPING = Path(config.__file__).resolve().parents[2] / "Config_Files" / "openai_tts_mappings.json"


def test_config_import_uses_shipped_aliases_without_reading_json(monkeypatch: pytest.MonkeyPatch) -> None:
    shipped = json.loads(MAPPING.read_text(encoding="utf-8"))
    original_open = builtins.open
    reads = []

    def observe(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file).name == MAPPING.name:
            reads.append(file)
            return io.StringIO('{"models": {"custom": "local"}, "voices": {}}')
        return original_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", observe)
    monkeypatch.setattr(io, "open", observe)
    namespace = runpy.run_path(config.__file__, run_name="tldw_Server_API.app.core._config_probe")
    assert reads == []
    assert namespace["openai_tts_mappings"] == shipped
    assert namespace["load_openai_mappings"]() == {"models": {"custom": "local"}, "voices": {}}
    assert namespace["openai_tts_mappings"] == shipped


def test_explicit_mapping_loader_keeps_missing_file_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(file, *args, **kwargs):
        raise FileNotFoundError(file)

    monkeypatch.setattr(config, "open", missing, raising=False)
    assert config.load_openai_mappings() == {
        "models": {"tts-1": "openai_official_tts-1"},
        "voices": {"alloy": "alloy"},
    }
