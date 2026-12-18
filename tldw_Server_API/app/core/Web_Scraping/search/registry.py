"""Domain re-export shim for the canonical backend search-engine registry.

The stdlib-only implementation lives in
``tldw_Server_API.app.core.Utils.search_registry`` so foundation modules such
as ``core.Utils.Utils`` can import it without violating layering boundaries.
"""

from __future__ import annotations

from tldw_Server_API.app.core.Utils.search_registry import (
    SEARCH_ENGINE_ALIASES,
    SEARCH_ENGINE_REGISTRY,
    SearchEngineSpec,
    SearchEngineStatus,
    SearchEngineSurface,
    get_engines_for_surface,
    get_workflow_schema_engine_values,
    normalize_search_engine_name,
)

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
