"""Operator settings require explicit enablement and never echo invalid values."""

import traceback

import pytest


@pytest.fixture(autouse=True)
def clean_config(monkeypatch, tmp_path):
    monkeypatch.delenv("MCP_ENABLE_IMAGE_SEARCH_MODULE", raising=False)
    monkeypatch.delenv("IMAGE_SEARCH_CONFIG", raising=False)
    monkeypatch.setenv("MCP_MODULES_CONFIG", str(tmp_path / "absent.yaml"))


def test_settings_do_not_enable_module(monkeypatch):
    from tldw_Server_API.app.core.Image_Search.config import load_image_search_settings

    monkeypatch.setenv("IMAGE_SEARCH_CONFIG", '{"single_worker":true}')
    assert load_image_search_settings() is None


@pytest.mark.parametrize("yaml_body", ["[", "- legacy-module", "modules: null", "modules: []"])
def test_dormant_configuration_does_not_block_startup(monkeypatch, tmp_path, yaml_body):
    from tldw_Server_API.app.core.Image_Search.config import load_image_search_settings

    path = tmp_path / "modules.yaml"
    path.write_text(yaml_body, encoding="utf-8")
    monkeypatch.setenv("MCP_MODULES_CONFIG", str(path))
    monkeypatch.setenv("IMAGE_SEARCH_CONFIG", "malformed-dormant-settings")

    assert load_image_search_settings() is None


def test_enabled_yaml_rejects_invalid_image_override(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.Image_Search.config import load_image_search_settings

    path = tmp_path / "modules.yaml"
    path.write_text("modules:\n  - id: image_search\n    enabled: true\n", encoding="utf-8")
    monkeypatch.setenv("MCP_MODULES_CONFIG", str(path))
    monkeypatch.setenv("IMAGE_SEARCH_CONFIG", "malformed-private-settings")

    with pytest.raises(ValueError, match="^Invalid image search configuration$"):
        load_image_search_settings()


@pytest.mark.parametrize("name,maximum", [("max_image_bytes", 3145728), ("max_image_pixels", 16000000)])
def test_global_limits_can_only_be_lowered(name, maximum):
    from pydantic import ValidationError

    from tldw_Server_API.app.core.Image_Search.config import ImageSearchSettings

    assert getattr(ImageSearchSettings(**{name: 1}), name) == 1
    for invalid in (0, True, "1", maximum + 1):
        with pytest.raises(ValidationError):
            ImageSearchSettings(**{name: invalid})


def test_env_enable_uses_strict_settings(monkeypatch):
    from tldw_Server_API.app.core.Image_Search.config import load_image_search_settings

    monkeypatch.setenv("MCP_ENABLE_IMAGE_SEARCH_MODULE", "true")
    monkeypatch.setenv("IMAGE_SEARCH_CONFIG", '{"single_worker":true}')
    assert load_image_search_settings().single_worker is True


@pytest.mark.parametrize("raw", ['{"single_worker":"true"}', '{"private_secret":"do-not-log"}', "broken-do-not-log"])
def test_bad_settings_errors_exclude_original_values(monkeypatch, raw):
    from tldw_Server_API.app.core.Image_Search.config import load_image_search_settings

    monkeypatch.setenv("MCP_ENABLE_IMAGE_SEARCH_MODULE", "true")
    monkeypatch.setenv("IMAGE_SEARCH_CONFIG", raw)
    with pytest.raises(ValueError) as exc:
        load_image_search_settings()
    assert "do-not-log" not in "".join(traceback.format_exception(exc.value))


def test_explicit_yaml_and_env_precedence(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.Image_Search.config import load_image_search_settings

    path = tmp_path / "modules.yaml"
    path.write_text("modules:\n  - id: image_search\n    enabled: true\n    settings:\n      single_worker: true\n")
    monkeypatch.setenv("MCP_MODULES_CONFIG", str(path))
    assert load_image_search_settings().single_worker is True
    monkeypatch.setenv("IMAGE_SEARCH_CONFIG", '{"single_worker":false}')
    assert load_image_search_settings().single_worker is False
    monkeypatch.setenv("MCP_ENABLE_IMAGE_SEARCH_MODULE", "false")
    assert load_image_search_settings() is None
