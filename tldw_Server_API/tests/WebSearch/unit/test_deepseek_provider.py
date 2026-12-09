from __future__ import annotations

import configparser
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def test_search_support_exports_validation_error_and_redacts_deepseek_keys() -> None:
    from tldw_Server_API.app.core.exceptions import JSONDecodeError as CoreJSONDecodeError
    from tldw_Server_API.app.core.Web_Scraping.search_support import (
        _WEBSEARCH_NONCRITICAL_EXCEPTIONS,
        WebSearchValidationError,
        _redact_websearch_log_value,
    )

    err = WebSearchValidationError("query too long")
    assert isinstance(err, ValueError)
    assert CoreJSONDecodeError in _WEBSEARCH_NONCRITICAL_EXCEPTIONS

    redacted = _redact_websearch_log_value(
        {
            "deepseek_api_key": "sk-secret-llm",
            "deepseek_search_api_key": "sk-secret-search",
            "Authorization": "Bearer sk-secret-header",
            "query": "deepseek_search_api_key=sk-secret-inline",
        }
    )
    assert redacted["deepseek_api_key"] == "[REDACTED]"
    assert redacted["deepseek_search_api_key"] == "[REDACTED]"
    assert redacted["Authorization"] == "[REDACTED]"
    assert "sk-secret-inline" not in redacted["query"]


def test_config_txt_leaves_deepseek_search_key_blank_and_defaults_need_content_false() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    cfg_path = repo_root / "tldw_Server_API" / "Config_Files" / "config.txt"
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(cfg_path, encoding="utf-8")

    assert parser.get("Search-Engines", "search_engine_api_key_deepseek") == ""
    assert parser.get("Search-Engines", "search_engine_api_url_deepseek") == (
        "https://api.deepseek.com/v1/tools/search"
    )
    assert parser.get("Search-Engines", "search_engine_deepseek_need_content").lower() == "false"


def test_provider_key_migration_maps_deepseek_search_key() -> None:
    from tldw_Server_API.Config_Files.provider_key_migration import _SEARCH

    assert _SEARCH["search_engine_api_key_deepseek"] == "DEEPSEEK_SEARCH_API_KEY"


def test_load_and_log_configs_populates_deepseek_search_settings() -> None:
    from tldw_Server_API.app.core.config import clear_config_cache, load_and_log_configs

    clear_config_cache()
    default_cfg = load_and_log_configs(environment={})
    assert default_cfg is not None
    default_search = default_cfg["search_engines"]
    assert default_search["deepseek_search_api_key"] == ""
    assert default_search["deepseek_search_api_url"] == "https://api.deepseek.com/v1/tools/search"
    assert default_search["deepseek_search_need_content"].lower() == "false"

    override_cfg = load_and_log_configs(
        environment={
            "DEEPSEEK_SEARCH_API_KEY": "sk-ds-primary",
            "SEARCH_ENGINE_API_KEY_DEEPSEEK": "sk-ds-fallback",
            "DEEPSEEK_SEARCH_API_URL": "https://example.test/v1/tools/search",
            "DEEPSEEK_SEARCH_NEED_CONTENT": "true",
        }
    )
    assert override_cfg is not None
    override_search = override_cfg["search_engines"]
    assert override_search["deepseek_search_api_key"] == "sk-ds-primary"
    assert override_search["deepseek_search_api_url"] == "https://example.test/v1/tools/search"
    assert override_search["deepseek_search_need_content"] == "true"

    alias_cfg = load_and_log_configs(
        environment={"SEARCH_ENGINE_API_KEY_DEEPSEEK": "sk-ds-alias"}
    )
    assert alias_cfg is not None
    assert alias_cfg["search_engines"]["deepseek_search_api_key"] == "sk-ds-alias"

