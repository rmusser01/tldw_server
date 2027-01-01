"""Canonical backend search-engine capability catalog and surface allowlists.

This module intentionally uses only Python standard-library imports so foundation
and higher layers (Utils, REST schemas, MCP, Deep Research, Workflows, and
Web_Scraping dispatch) can import it without circular dependencies, layering
violations, or startup configuration I/O.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

SearchEngineStatus = Literal["implemented", "stub", "deprecated"]
SearchEngineSurface = Literal["rest", "mcp", "deep_research", "workflow", "global"]


@dataclass(frozen=True, slots=True)
class SearchEngineSpec:
    """Declarative capability metadata for one backend web-search engine."""

    name: str
    aliases: tuple[str, ...] = ()
    status: SearchEngineStatus = "implemented"
    rest_allowed: bool = True
    mcp_allowed: bool = False
    deep_research_allowed: bool = False
    workflow_allowed: bool = True
    global_catalog: bool = True


_ENGINE_SPECS: tuple[SearchEngineSpec, ...] = (
    SearchEngineSpec(
        name="baidu",
        status="stub",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=False,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="bing",
        status="deprecated",
        rest_allowed=True,
        mcp_allowed=False,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="brave",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="deepseek",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="duckduckgo",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="exa",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=False,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="firecrawl",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=False,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="google",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="kagi",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="searx",
        aliases=("searxng",),
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="serper",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="tavily",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="yandex",
        status="stub",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="sogou",
        status="stub",
        rest_allowed=True,
        mcp_allowed=False,
        deep_research_allowed=False,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="startpage",
        status="stub",
        rest_allowed=True,
        mcp_allowed=False,
        deep_research_allowed=False,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="stract",
        status="stub",
        rest_allowed=True,
        mcp_allowed=False,
        deep_research_allowed=False,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="4chan",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=False,
        deep_research_allowed=False,
        workflow_allowed=False,
        global_catalog=False,
    ),
)

SEARCH_ENGINE_REGISTRY: Mapping[str, SearchEngineSpec] = MappingProxyType(
    {spec.name: spec for spec in _ENGINE_SPECS}
)

SEARCH_ENGINE_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        alias: spec.name
        for spec in _ENGINE_SPECS
        for alias in spec.aliases
    }
)

_SURFACE_ATTRS: Mapping[SearchEngineSurface, str] = MappingProxyType(
    {
        "rest": "rest_allowed",
        "mcp": "mcp_allowed",
        "deep_research": "deep_research_allowed",
        "workflow": "workflow_allowed",
        "global": "global_catalog",
    }
)


def normalize_search_engine_name(value: str) -> str:
    """Normalize whitespace/case and resolve configured search-engine aliases."""
    normalized = str(value).strip().lower()
    return SEARCH_ENGINE_ALIASES.get(normalized, normalized)


def get_engines_for_surface(surface: SearchEngineSurface) -> tuple[str, ...]:
    """Return canonical engine names enabled for the requested backend surface."""
    attr = _SURFACE_ATTRS.get(surface)
    if attr is None:
        raise ValueError(f"Unknown search engine surface: {surface!r}")
    return tuple(spec.name for spec in _ENGINE_SPECS if getattr(spec, attr))


def get_workflow_schema_engine_values() -> tuple[str, ...]:
    """Return canonical workflow engines plus their aliases for schema enum metadata."""
    values: list[str] = []
    for spec in _ENGINE_SPECS:
        if not spec.workflow_allowed:
            continue
        values.append(spec.name)
        values.extend(spec.aliases)
    return tuple(values)


__all__ = [
    "SEARCH_ENGINE_ALIASES",
    "SEARCH_ENGINE_REGISTRY",
    "SearchEngineSpec",
    "SearchEngineStatus",
    "SearchEngineSurface",
    "get_engines_for_surface",
    "get_workflow_schema_engine_values",
    "normalize_search_engine_name",
]
