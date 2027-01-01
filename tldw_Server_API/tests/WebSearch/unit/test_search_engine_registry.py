from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_registry_surface_allowlists_preserve_existing_sets_and_include_deepseek() -> None:
    from tldw_Server_API.app.core.Web_Scraping.search.registry import (
        SEARCH_ENGINE_ALIASES,
        SEARCH_ENGINE_REGISTRY,
        get_engines_for_surface,
        get_workflow_schema_engine_values,
        normalize_search_engine_name,
    )

    assert "deepseek" in SEARCH_ENGINE_REGISTRY
    assert SEARCH_ENGINE_REGISTRY["deepseek"].status == "implemented"
    assert SEARCH_ENGINE_ALIASES == {"searxng": "searx"}
    assert normalize_search_engine_name("  SEARXNG ") == "searx"
    assert normalize_search_engine_name(" DeepSeek ") == "deepseek"

    assert set(get_engines_for_surface("rest")) == {
        "google", "duckduckgo", "brave", "kagi", "tavily", "searx",
        "exa", "firecrawl", "deepseek", "baidu", "bing", "yandex",
        "sogou", "startpage", "stract", "serper", "4chan",
    }
    assert set(get_engines_for_surface("mcp")) == {
        "google", "duckduckgo", "brave", "kagi", "serper", "tavily",
        "exa", "firecrawl", "deepseek", "searx", "yandex", "baidu",
    }
    assert set(get_engines_for_surface("deep_research")) == {
        "duckduckgo", "brave", "google", "kagi", "serper", "tavily",
        "searx", "bing", "yandex", "deepseek",
    }
    assert set(get_engines_for_surface("workflow")) == {
        "google", "duckduckgo", "brave", "kagi", "tavily", "searx",
        "exa", "firecrawl", "deepseek", "baidu", "bing", "yandex",
        "sogou", "startpage", "stract", "serper",
    }
    assert set(get_engines_for_surface("global")) == set(get_engines_for_surface("workflow"))
    assert "searxng" in get_workflow_schema_engine_values()
    assert "deepseek" in get_workflow_schema_engine_values()


def test_all_backend_surfaces_derive_from_canonical_registry() -> None:
    from tldw_Server_API.app.api.v1.schemas.websearch_schemas import (
        SUPPORTED_WEBSEARCH_ENGINES,
        WEBSEARCH_ENGINE_ALIASES,
    )
    from tldw_Server_API.app.core.MCP_unified.modules.implementations.web_search_module import (
        _ALLOWED_ENGINES,
    )
    from tldw_Server_API.app.core.Research.providers.config import _VALID_WEB_ENGINES
    from tldw_Server_API.app.core.Utils import search_registry as utils_registry
    from tldw_Server_API.app.core.Utils.Utils import global_search_engines
    from tldw_Server_API.app.core.Web_Scraping.search import registry as web_registry
    from tldw_Server_API.app.core.Web_Scraping.search.registry import (
        SEARCH_ENGINE_ALIASES,
        get_engines_for_surface,
    )
    from tldw_Server_API.app.core.Workflows.adapters.rag._config import WebSearchConfig

    assert web_registry.SEARCH_ENGINE_REGISTRY is utils_registry.SEARCH_ENGINE_REGISTRY
    assert web_registry.get_engines_for_surface is utils_registry.get_engines_for_surface
    assert set(get_engines_for_surface("rest")) == SUPPORTED_WEBSEARCH_ENGINES
    assert dict(SEARCH_ENGINE_ALIASES) == WEBSEARCH_ENGINE_ALIASES
    assert frozenset(get_engines_for_surface("mcp")) == _ALLOWED_ENGINES
    assert set(_VALID_WEB_ENGINES) == set(get_engines_for_surface("deep_research"))
    assert set(global_search_engines) == set(get_engines_for_surface("global"))

    cfg = WebSearchConfig(query="hello", engine="deepseek")
    assert cfg.engine == "deepseek"
    alias_cfg = WebSearchConfig(query="hello", engine="searxng")
    assert alias_cfg.engine == "searx"
